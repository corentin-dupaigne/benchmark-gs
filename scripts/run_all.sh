#!/usr/bin/env bash
# Benchmark complet méthode × scène, sans interaction, reprenable.
#
#   scripts/run_all.sh            # lance (ou reprend) le benchmark
#   DRY_RUN=1 scripts/run_all.sh  # affiche les commandes et fait les vérifications, n'exécute rien
#
# Ordre : toutes les méthodes sur office, puis delivery_area, puis terrains (même ordre de méthodes).
# Reprise : une combinaison est « terminée » si son dossier contient results-*.json ET un checkpoint-*.
#           Un dossier incomplet (run interrompu/échoué) est renommé en <dossier>.failed-<date> puis relancé.
# Échecs : notés dans ~/runs/bench_status.tsv et ~/runs/logs/failures.log ; on passe à la suivante.
#
# Variables surchargeables : DATA_ROOT, RUNS, TRAIN_TIMEOUT, INSTALL_TIMEOUT, METHODS, SCENES.

set -uo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRY_RUN="${DRY_RUN:-0}"
DATA_ROOT="${DATA_ROOT:-$HOME/benchmark-data/eth3d}"
RUNS="${RUNS:-$HOME/runs}"
LOGDIR="$RUNS/logs"
STATUS="$RUNS/bench_status.tsv"
FAILURES="$LOGDIR/failures.log"
TRAIN_TIMEOUT="${TRAIN_TIMEOUT:-4h}"     # garde-fou anti-blocage (3DGS office : 35 min)
INSTALL_TIMEOUT="${INSTALL_TIMEOUT:-90m}"

# Noms exacts NerfBaselines, ordre de priorité (méthodes géométriques d'abord).
# gaussian-splatting en dernier : déjà fait sur office (sauté automatiquement), référence ailleurs.
read -r -a METHODS <<< "${METHODS:-2d-gaussian-splatting pgsr gaussian-opacity-fields 3dgs-mcmc scaffold-gs mip-splatting gsplat gaussian-splatting}"
read -r -a SCENES  <<< "${SCENES:-office delivery_area terrains}"

# Paramètres non-défaut, identiques pour toutes les scènes (documentés dans le README).
declare -A EXTRA_ARGS=(
  # cap_max vaut -1 en amont (= obligatoire) ; les presets NerfBaselines ne couvrent que mipnerf360/blender.
  [3dgs-mcmc]="--set cap_max=1000000"
)

# ----------------------------------------------------------------------------- utilitaires
mkdir -p "$LOGDIR"
ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] $*" | tee -a "$LOGDIR/run_all.log"; }
record() {  # scene method status reason
  [ "$DRY_RUN" = 1 ] && return
  [ -f "$STATUS" ] || printf 'time\tscene\tmethod\tstatus\treason\n' > "$STATUS"
  printf '%s\t%s\t%s\t%s\t%s\n' "$(ts)" "$1" "$2" "$3" "${4//$'\t'/ }" >> "$STATUS"
  [ "$3" = OK ] || [ "$3" = RUNNING ] || echo "[$(ts)] $1 / $2 : $3 — $4" >> "$FAILURES"
}
run() {  # exécute ou affiche
  if [ "$DRY_RUN" = 1 ]; then printf '    $'; printf ' %q' "$@"; echo; else "$@"; fi
}
is_done() { compgen -G "$1/results-*.json" >/dev/null && compgen -G "$1/checkpoint-*" >/dev/null; }

failure_reason() {  # logfile exit_code
  local f=$1 rc=$2
  # timeout(1) : 124 = délai dépassé ; 137 = tué par SIGKILL (--kill-after, ou OOM-killer du noyau)
  if [ "$rc" = 124 ]; then echo "timeout (> $TRAIN_TIMEOUT)"; return; fi
  if [ "$rc" = 137 ]; then echo "tué par SIGKILL (timeout forcé ou manque de RAM)"; return; fi
  if grep -qiE "out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation" "$f"; then
    echo "OOM (VRAM) : $(grep -iE -m1 'out of memory|OutOfMemoryError|ALLOC_FAILED|MemoryAllocation' "$f" | tr -d '\r' | cut -c1-160)"; return; fi
  if grep -qE "^Killed|exit code -9|SIGKILL" "$f"; then echo "processus tué (RAM ?)"; return; fi
  if grep -q "libcuda.so: cannot open" "$f"; then echo "libcuda.so introuvable (LD_LIBRARY_PATH / env.sh)"; return; fi
  local last
  last=$(tr '\r' '\n' < "$f" | grep -E "Error|Exception|error:" | grep -vE "^\s+File |Traceback" | tail -1 | cut -c1-200)
  echo "exit $rc : ${last:-voir $f}"
}

# ----------------------------------------------------------------------------- environnement
if [ "$DRY_RUN" != 1 ]; then
  exec 9>"$RUNS/.run_all.lock"
  flock -n 9 || { echo "run_all.sh tourne déjà (verrou $RUNS/.run_all.lock)" >&2; exit 1; }
fi
# shellcheck disable=SC1091
source "$BENCH_DIR/scripts/env.sh" >/dev/null
exec </dev/null   # aucune lecture clavier possible

log "=== run_all.sh start (DRY_RUN=$DRY_RUN) methods=[${METHODS[*]}] scenes=[${SCENES[*]}]"
log "python=$(command -v python) conda=$(command -v conda) LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
log "nerfbaselines $(python -c 'import nerfbaselines; print(nerfbaselines.__version__)')  GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"

declare -A INSTALL_STATE=()   # méthode -> ok | "fail:<raison>"

ensure_installed() {  # method
  local m=$1 ilog="$LOGDIR/install-$1.log"
  [ -n "${INSTALL_STATE[$m]:-}" ] && return
  if [ "$DRY_RUN" = 1 ]; then
    run timeout "$INSTALL_TIMEOUT" nerfbaselines install --method "$m" --backend conda
    INSTALL_STATE[$m]=ok; return
  fi
  local attempt rc
  for attempt in 1 2; do
    log "  install $m (tentative $attempt) -> $ilog"
    echo "===== $(ts) tentative $attempt" >> "$ilog"
    timeout "$INSTALL_TIMEOUT" nerfbaselines install --method "$m" --backend conda >> "$ilog" 2>&1
    rc=$?
    if [ $rc = 0 ]; then INSTALL_STATE[$m]=ok; log "  install $m OK"; return; fi
  done
  local why
  if [ $rc = 124 ]; then why="timeout install (> $INSTALL_TIMEOUT)"
  else why=$(grep -E "error|Error|ERROR" "$ilog" | grep -vE "^\s+File |Traceback|CalledProcessError" | tail -1 | cut -c1-200); fi
  INSTALL_STATE[$m]="fail:installation de l'env : ${why:-exit $rc, voir $ilog}"
  log "  install $m ÉCHEC : ${INSTALL_STATE[$m]#fail:}"
}

check_split() {  # scene -> 0 si identique à benchmark/splits
  local s=$1 d="$DATA_ROOT/${1}_x4"
  [ -d "$d/images" ] && [ -f "$d/sparse/0/cameras.txt" ] || return 1
  cmp -s "$d/train_list.txt" "$BENCH_DIR/splits/$s/train_list.txt" && cmp -s "$d/test_list.txt" "$BENCH_DIR/splits/$s/test_list.txt"
}

# ----------------------------------------------------------------------------- boucle principale
n_total=0; n_skip=0; n_ok=0; n_fail=0
for scene in "${SCENES[@]}"; do
  data="$DATA_ROOT/${scene}_x4"
  if ! check_split "$scene"; then
    log "!! $scene : dataset absent ou split différent de benchmark/splits/$scene — scène sautée"
    for m in "${METHODS[@]}"; do record "$scene" "$m" FAIL "dataset absent ou split différent de benchmark/splits"; done
    continue
  fi
  for m in "${METHODS[@]}"; do
    n_total=$((n_total+1))
    out="$RUNS/${scene}_x4/$m"
    tag="${scene}_x4-$m"
    if is_done "$out"; then
      log "-- $scene / $m : déjà terminé, sauté"; n_skip=$((n_skip+1)); continue
    fi
    log ">> $scene / $m"
    ensure_installed "$m"
    if [[ "${INSTALL_STATE[$m]}" == fail:* ]]; then
      record "$scene" "$m" FAIL "${INSTALL_STATE[$m]#fail:}"; n_fail=$((n_fail+1)); continue
    fi
    if [ -e "$out" ]; then
      bak="$out.failed-$(date +%Y%m%d-%H%M%S)"
      log "  dossier incomplet existant -> $bak"
      [ "$DRY_RUN" = 1 ] || mv "$out" "$bak"
    fi
    [ "$DRY_RUN" = 1 ] || mkdir -p "$(dirname "$out")"
    # shellcheck disable=SC2086
    if [ "$DRY_RUN" = 1 ]; then
      run "$BENCH_DIR/scripts/run_with_vram.sh" "$LOGDIR/$tag" \
          timeout --kill-after=2m "$TRAIN_TIMEOUT" nerfbaselines train --method "$m" --backend conda \
          --data "$data" --output "$out" ${EXTRA_ARGS[$m]:-}
      echo "      (sortie -> $LOGDIR/$tag.log)"
      continue
    fi
    record "$scene" "$m" RUNNING "démarré ; si aucune ligne ne suit : arrêt brutal (reboot, crash WSL)"
    t0=$(date +%s)
    "$BENCH_DIR/scripts/run_with_vram.sh" "$LOGDIR/$tag" \
      timeout --kill-after=2m "$TRAIN_TIMEOUT" nerfbaselines train --method "$m" --backend conda \
      --data "$data" --output "$out" ${EXTRA_ARGS[$m]:-} > "$LOGDIR/$tag.log" 2>&1
    rc=$?
    dt=$(( $(date +%s) - t0 ))
    if [ $rc = 0 ] && is_done "$out"; then
      log "  OK en $((dt/60)) min"; record "$scene" "$m" OK ""; n_ok=$((n_ok+1))
    else
      why=$(failure_reason "$LOGDIR/$tag.log" "$rc")
      [ $rc = 0 ] && why="exit 0 mais pas de results-*.json/checkpoint"
      log "  ÉCHEC ($((dt/60)) min) : $why"; record "$scene" "$m" FAIL "$why"; n_fail=$((n_fail+1))
    fi
    # Laisser la VRAM se libérer avant le run suivant (worker conda qui se termine).
    for _ in $(seq 30); do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
      [ "$used" -lt 3000 ] && break; sleep 2
    done
  done
done
log "=== fin : $n_total combinaisons, $n_skip déjà faites, $n_ok OK, $n_fail échecs (DRY_RUN=$DRY_RUN)"
[ "$DRY_RUN" = 1 ] || python -I "$BENCH_DIR/scripts/summarize.py" --runs "$RUNS" | tee -a "$LOGDIR/run_all.log"
