# Benchmark Gaussian Splatting — salles intérieures (ETH3D)

Comparaison de méthodes de Gaussian Splatting pour reconstruire des salles d'opération vides à partir de vidéo
(projet « AI Reco. of Medical Rooms »).

Critère couvert par ce dépôt : **qualité visuelle** en synthèse de nouvelles vues — PSNR, SSIM, LPIPS,
plus temps d'entraînement et VRAM — via [NerfBaselines](https://github.com/nerfbaselines/nerfbaselines).
L'évaluation géométrique contre le scan laser est en préparation.

## Données

ETH3D *High-res multi-view*, training set, 3 scènes intérieures : `office` (26 images), `delivery_area` (44), `terrains` (42).
Images DSLR non distordues (~6200×4140, caméra PINHOLE) + calibration COLMAP. Les archives contiennent aussi le scan laser
`dslr_scan_eval` (réservé à l'évaluation géométrique). Les poses COLMAP fournies sont utilisées telles quelles :
pas de COLMAP à relancer. La version « rig » (low-res, niveaux de gris, fisheye) est écartée.

## Protocole (identique pour toutes les méthodes)

| | |
|---|---|
| Résolution | images réduites ×4 (~1555×1036) à cause des 8 Go de VRAM. Si une méthode ne tient pas, on baisse la résolution **pour toutes**, ou on change de machine. |
| Intrinsèques | mises à l'échelle par axe : `sx = W'/W`, `sy = H'/H` (`W' = round(W/4)`) ; `fx·sx, fy·sy, cx·sx, cy·sy` (convention COLMAP, origine au coin du pixel). Les points 2D de `images.txt` aussi. Poses inchangées. |
| Images | PNG sans perte (pas de double compression JPEG sur la vérité terrain). |
| Split | 1 image sur 8 en test (LLFF hold 8 sur les noms triés), figé dans [`splits/`](splits/). ETH3D n'a pas de split NVS officiel. |
| Hyperparamètres | défauts de chaque méthode. Les presets NerfBaselines ne s'appliquent qu'aux datasets connus (mipnerf360, blender, …), donc aucun ne s'applique ici. Seule exception : `3dgs-mcmc` (voir ci-dessous). |
| Itérations | celles de chaque méthode (30 000 pour la plupart). |

Ne pas comparer nos PSNR à ceux des articles (protocole et résolution différents).

| scène | images | train / test | résolution ×4 |
|---|---|---|---|
| office | 26 | 22 / 4 | 1555×1036 |
| delivery_area | 44 | 38 / 6 | 1552×1034 |
| terrains | 42 | 36 / 6 | cam0 1554×1037, cam1 1556×1037 |

### Méthodes

Noms exacts NerfBaselines, dans l'ordre d'exécution de `scripts/run_all.sh` :

`2d-gaussian-splatting`, `pgsr`, `gaussian-opacity-fields`, `3dgs-mcmc`, `scaffold-gs`, `mip-splatting`, `gsplat`, `gaussian-splatting`

- **`3dgs-mcmc` : `--set cap_max=1000000`** pour toutes les scènes. En amont, `cap_max` vaut -1 (= paramètre obligatoire) et
  NerfBaselines ne fournit des valeurs que pour les scènes mipnerf360/blender. 1 M ≈ ordre de grandeur de 3DGS sur office (686 k gaussiennes).
- PGSR et GOF risquent de manquer de VRAM sur 8 Go : l'échec est alors noté (OOM), on ne baisse pas la résolution pour une seule méthode.

## Installation

Testé sous Windows + WSL2 (Ubuntu 22.04, Python 3.10.12), RTX 3070 8 Go.

```bash
# 1. venv orchestrateur (nerfbaselines 1.2.12, versions exactes)
python3 -m venv ~/nb && ~/nb/bin/pip install -r requirements.txt

# 2. conda (Miniforge) + conda-build DANS L'ENV BASE (voir piège n°1)
curl -fsSL -o Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3.sh -b -p ~/miniforge3
~/miniforge3/bin/conda install -n base -y -c conda-forge conda-build

# 3. environnement de session (à refaire dans chaque nouveau shell)
source scripts/env.sh

# 4. env de chaque méthode (compile les extensions CUDA, ~10-20 min la première fois ; run_all.sh le fait aussi)
nerfbaselines install --method gaussian-splatting --backend conda
```

### Pièges rencontrés

1. **`conda: error: argument COMMAND: invalid choice: 'develop'`** pendant `nerfbaselines install`.
   Le script d'installation appelle `conda develop`, fourni par **conda-build**. Il est bien installé dans l'env de la méthode,
   mais c'est le `conda` de **base** qui est exécuté. Solution : `conda install -n base -c conda-forge conda-build`.
2. **`ConnectionError` à l'itération 2000** (première évaluation), sous WSL2. Le vrai message est plus haut dans le log :
   `Could not load library libcudnn_cnn_infer.so.8. Error: libcuda.so: cannot open shared object file`.
   cuDNN 8 (convolutions du réseau LPIPS) charge `libcuda.so` sans version ; WSL le fournit dans `/usr/lib/wsl/lib`
   mais ldconfig n'y référence que `libcuda.so.1`. Le worker meurt et le client ne voit qu'une `ConnectionError`.
   L'entraînement seul n'utilise pas cuDNN, d'où le crash tardif.
   Solution : `export LD_LIBRARY_PATH=/usr/lib/wsl/lib` (fait par `scripts/env.sh`).
3. **VRAM non mesurée sous WSL2** : NerfBaselines lit la VRAM par processus (`nvidia-smi --query-compute-apps`), ce que WSL
   ne fournit pas (`gpu_memory: 0`). `scripts/run_with_vram.sh` échantillonne la VRAM totale chaque seconde et rapporte
   pic − valeur de base (±300 Mo : l'affichage Windows occupe 1 à 2,4 Go et fluctue).
4. **Windows Update coupe les runs longs** : l'installation automatique d'un pilote NVIDIA coupe le GPU et tue la VM WSL,
   puis Windows redémarre. **Suspendre Windows Update** (Paramètres → Windows Update → Suspendre) avant un benchmark de plusieurs heures.
   Vérifier aussi que la veille sur secteur est désactivée.
5. **Pas d'option de split** dans `nerfbaselines train` : le loader COLMAP lit `train_list.txt` / `test_list.txt`
   à la racine du dataset (sinon LLFF hold 8 par défaut). Le log « using LLFF split with N training images »
   s'affiche aussi pour le split test, mais le test utilise bien `test_list.txt`.
6. VRAM : fermer les applis qui utilisent le GPU (overlays, launchers, NVIDIA Broadcast…) ; il reste ~6 Go utiles.
   WSL2 ne voit que 50 % de la RAM par défaut (`%UserProfile%\.wslconfig` → `[wsl2] memory=24GB`).
7. `metrics_raw` dans `results-*.json` : tableaux float32 encodés en base64 (une valeur par image de test).

## Utilisation

```bash
source scripts/env.sh

# Données
./download_eth3d.sh ~/benchmark-data/raw
for s in office delivery_area terrains; do
  python -I scripts/prepare_eth3d.py ~/benchmark-data/raw/$s $s ~/benchmark-data/eth3d/${s}_x4
  python -I scripts/verify_dataset.py ~/benchmark-data/eth3d/${s}_x4 \
         ~/benchmark-data/raw/$s/${s}_dslr_undistorted/$s/dslr_calibration_undistorted
  diff ~/benchmark-data/eth3d/${s}_x4/test_list.txt splits/$s/test_list.txt   # doit être vide
done
```

### Benchmark complet (sans surveillance, reprenable)

```bash
DRY_RUN=1 scripts/run_all.sh                       # affiche les commandes, vérifie données et splits
tmux new-session -d -s bench "bash -c '$PWD/scripts/run_all.sh; exec bash'"
```

- Ordre : toutes les méthodes sur office, puis delivery_area, puis terrains.
- Chaque run : même dataset ×4, split vérifié identique à `splits/`, `env.sh`, VRAM via `run_with_vram.sh`, checkpoints conservés.
- Garde-fous : timeout 4 h par entraînement et 90 min par installation (2 tentatives), verrou anti-double lancement, stdin fermé.
- En cas d'échec (OOM, installation, timeout, autre), la raison est notée et on passe à la suivante.
- **Reprise** : relancer le script. Il saute les combinaisons terminées (`results-*.json` + `checkpoint-*`), renomme les dossiers
  incomplets en `<dossier>.failed-<date>` et les relance. Sous-ensemble : `METHODS="pgsr" SCENES="office" scripts/run_all.sh`.

Suivi :

```bash
tmux attach -t bench                      # console (détacher : Ctrl-b puis d)
tail -f ~/runs/logs/run_all.log           # journal principal
cat ~/runs/bench_status.tsv               # statut par combinaison (RUNNING / OK / FAIL + raison)
cat ~/runs/logs/failures.log              # échecs uniquement
python -I scripts/summarize.py            # tableau méthode × scène : PSNR, SSIM, LPIPS, temps, VRAM, statut
```

Un statut `RUNNING` sans suite dans `bench_status.tsv` (« interrompu » dans le tableau) signale un arrêt brutal (reboot, crash WSL).

### Un seul run

```bash
M=gaussian-splatting; S=office
scripts/run_with_vram.sh ~/runs/logs/${S}_x4-$M \
  nerfbaselines train --method $M --backend conda \
    --data ~/benchmark-data/eth3d/${S}_x4 --output ~/runs/${S}_x4/$M > ~/runs/logs/${S}_x4-$M.log 2>&1
#  -> ~/runs/${S}_x4/$M/results-30000.json  (metrics, nb_info.total_train_time)
#  -> ~/runs/logs/${S}_x4-$M.summary.txt     (VRAM pic − base, temps wall)
```

## Résultats

### office ×4 — 3DGS (`gaussian-splatting`, 30k itérations, défauts, pilote NVIDIA 581.29)

| PSNR | SSIM | LPIPS | entraînement | VRAM pic | gaussiennes |
|---|---|---|---|---|---|
| 17,41 | 0,827 | 0,371 | 1833 s (30,6 min) | ~3,8 Go | 686 072 |

PSNR train ≈ 41,5 vs test 17,4 : sur-apprentissage en vues éparses (22 vues espacées, 3 461 points SfM, murs sans texture),
plus des variations d'exposition entre photos. Sur ETH3D office, le benchmark mesure donc surtout la robustesse aux vues éparses.

Les autres runs seront faits avec le pilote 610.88 (mis à jour par Windows Update) : effet attendu négligeable sur les métriques,
possible sur les temps.

## Contenu du dépôt

```
README.md                  ce fichier
requirements.txt           venv orchestrateur (versions exactes)
download_eth3d.sh          téléchargement + SHA-256 + extraction des 6 archives ETH3D
splits/<scene>/            train_list.txt / test_list.txt figés
scripts/env.sh             environnement de session (conda, LD_LIBRARY_PATH WSL, venv)
scripts/prepare_eth3d.py   conversion ETH3D → dataset COLMAP NerfBaselines ×4
scripts/verify_dataset.py  contrôles du dataset converti (tailles, reprojection, loader)
scripts/run_with_vram.sh   lance une commande en mesurant temps et VRAM
scripts/run_all.sh         benchmark méthode × scène sans surveillance, reprenable
scripts/summarize.py       tableau récapitulatif méthode × scène
```

## Prochaines étapes

Benchmark complet des 8 méthodes sur les 3 scènes ; évaluation géométrique contre le scan laser ;
test des 2–3 meilleures méthodes sur la vraie capture vidéo de la salle.
