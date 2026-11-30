# Environnement du benchmark — à SOURCER à chaque nouvelle session :
#   source scripts/env.sh
# Variables surchargeables : NB_VENV (défaut ~/nb), CONDA_ROOT (défaut ~/miniforge3).

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "Ce script doit être sourcé : source ${0}" >&2
    exit 1
fi

NB_VENV="${NB_VENV:-$HOME/nb}"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniforge3}"

# 1. conda dans le PATH : le backend conda de NerfBaselines appelle `conda shell.bash hook`
#    et `conda develop` (fourni par conda-build, à installer dans l'env base).
if [ -x "$CONDA_ROOT/bin/conda" ]; then
    case ":$PATH:" in *":$CONDA_ROOT/bin:"*) ;; *) export PATH="$CONDA_ROOT/bin:$PATH" ;; esac
else
    echo "[env.sh] conda introuvable dans $CONDA_ROOT (installer Miniforge)" >&2
fi

# 2. WSL2 : cuDNN 8 charge `libcuda.so` (sans version), que ldconfig ne référence pas sous WSL.
#    Sans ça, le worker meurt au premier calcul LPIPS et NerfBaselines affiche juste `ConnectionError`.
if [ -d /usr/lib/wsl/lib ]; then
    case ":${LD_LIBRARY_PATH:-}:" in *":/usr/lib/wsl/lib:"*) ;;
        *) export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;; esac
fi

# 3. venv orchestrateur (nerfbaselines + open3d)
if [ -f "$NB_VENV/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$NB_VENV/bin/activate"
else
    echo "[env.sh] venv introuvable : $NB_VENV (python3 -m venv $NB_VENV && pip install -r requirements.txt)" >&2
fi

export NERFBASELINES_BACKEND="${NERFBASELINES_BACKEND:-conda}"
echo "[env.sh] python=$(command -v python) conda=$(command -v conda) backend=$NERFBASELINES_BACKEND LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
