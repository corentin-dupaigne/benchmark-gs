#!/usr/bin/env bash
# Télécharge et extrait les 3 scènes ETH3D high-res (training) utilisées par le benchmark.
#   ./download_eth3d.sh [DEST]      (défaut : ~/benchmark-data/raw)
# Arborescence produite (celle attendue par scripts/prepare_eth3d.py) :
#   DEST/<scene>/<scene>_dslr_undistorted/<scene>/{images/dslr_images_undistorted, dslr_calibration_undistorted}
#   DEST/<scene>/<scene>_dslr_scan_eval/<scene>/dslr_scan_eval/{scan1.ply, scan2.ply, scan_alignment.mlp}
# Requiert : curl, sha256sum, 7z (sudo apt install p7zip-full). ~1,65 Go à télécharger.
set -euo pipefail

DEST="${1:-$HOME/benchmark-data/raw}"
ARCHIVES="${ARCHIVES:-$DEST/_archives}"
BASE_URL="https://www.eth3d.net/data"

# SHA-256 des archives utilisées pour les résultats du benchmark (vérifiées le 2026-11-26).
declare -A SHA256=(
  [office_dslr_undistorted.7z]=316c0c10c79cc173e4b5c26102fed3caedbde7e1865fd896ae15423f0f8cf04c
  [office_dslr_scan_eval.7z]=25ff6d0f2d421896e8391ad0484ad918a1fab597c6dc37c85cfaa6675c5ece88
  [delivery_area_dslr_undistorted.7z]=9acf5efec4b99a69b89ebb87b403259730756c1a510307c92e5f2ce2d22658f3
  [delivery_area_dslr_scan_eval.7z]=8e07f7a7956a41c1ecc18ca8a61d3fff274c080050301a1b7dff12a3ca5ed5d2
  [terrains_dslr_undistorted.7z]=10b57fba67dd644646497263c83e57fd81a6f2954774f670a597a40f0dc43e9d
  [terrains_dslr_scan_eval.7z]=5770b66a49aa249c880272c4cab2e701800f30eee876c8c1215b49ad42293b2c
)
# Les 6 URL :
URLS=(
  "$BASE_URL/office_dslr_undistorted.7z"
  "$BASE_URL/office_dslr_scan_eval.7z"
  "$BASE_URL/delivery_area_dslr_undistorted.7z"
  "$BASE_URL/delivery_area_dslr_scan_eval.7z"
  "$BASE_URL/terrains_dslr_undistorted.7z"
  "$BASE_URL/terrains_dslr_scan_eval.7z"
)

command -v 7z >/dev/null || { echo "7z introuvable : sudo apt install p7zip-full" >&2; exit 1; }
mkdir -p "$ARCHIVES"

for url in "${URLS[@]}"; do
  f=$(basename "$url")
  scene=${f%_dslr_*}
  kind=${f#"${scene}"_}; kind=${kind%.7z}          # dslr_undistorted | dslr_scan_eval
  if [ ! -f "$ARCHIVES/$f" ]; then
    echo "==> téléchargement $f"
    curl -fL --retry 3 -o "$ARCHIVES/$f.part" "$url"
    mv "$ARCHIVES/$f.part" "$ARCHIVES/$f"
  fi
  echo "${SHA256[$f]}  $ARCHIVES/$f" | sha256sum -c --quiet - || { echo "SHA-256 invalide pour $f" >&2; exit 1; }
  out="$DEST/$scene/${scene}_${kind}"
  if [ -d "$out/$scene" ]; then
    echo "    déjà extrait : $out"
  else
    echo "==> extraction $f -> $out"
    mkdir -p "$out"
    7z x -y -bso0 -bsp0 "$ARCHIVES/$f" -o"$out"
  fi
done

# Contrôle de l'arborescence attendue
ok=1
for scene in office delivery_area terrains; do
  for p in "${scene}_dslr_undistorted/$scene/dslr_calibration_undistorted/cameras.txt" \
           "${scene}_dslr_scan_eval/$scene/dslr_scan_eval/scan_alignment.mlp"; do
    [ -f "$DEST/$scene/$p" ] || { echo "MANQUANT : $DEST/$scene/$p" >&2; ok=0; }
  done
  n=$(find "$DEST/$scene/${scene}_dslr_undistorted" -name '*.JPG' 2>/dev/null | wc -l)
  echo "$scene : $n images"
done
if [ $ok = 1 ]; then
  echo "OK — données prêtes dans $DEST (attendu : office 26, delivery_area 44, terrains 42 images)"
else
  echo "ÉCHEC — arborescence incomplète (structure interne des archives différente ?)" >&2
  exit 1
fi
