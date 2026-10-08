#!/bin/bash -l
# Installation de l'environnement sur Raven (MPCDF). A lancer UNE FOIS, sur le noeud de login
# (les noeuds de calcul n'ont pas acces a Internet) :
#     bash ~/NNFT_moment_matching/cluster/setup_raven.sh
# Verifier d'abord le nom du module Python disponible :  module avail python
set -e
module purge
module load python-waterboa/2025.06

python -m venv ~/venvs/nnft
source ~/venvs/nnft/bin/activate
pip install --upgrade pip
# Wheel CUDA 12.6 (celui que recommande la doc MPCDF pour les A100) ; il embarque ses
# bibliotheques CUDA, aucun module cuda n'est necessaire.
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install numpy scipy tqdm matplotlib

python -c "import torch, numpy, scipy; print('torch', torch.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__)"
mkdir -p /ptmp/$USER/nnft/logs
echo "OK. Tester ensuite sur la partition gpudev :  sbatch --partition=gpudev --time=00:15:00 cluster/test_gpu.sbatch"
