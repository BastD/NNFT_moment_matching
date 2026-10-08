# Prologue commun a tous les jobs (source par les scripts sbatch).
module purge
module load python-waterboa/2025.06
source ~/venvs/nnft/bin/activate
export OMP_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
export PYTHONUNBUFFERED=1

CODE=~/NNFT_moment_matching          # depot (home /u, sauvegarde)
OUT=/ptmp/$USER/nnft                 # sorties (pas de sauvegarde, purge apres 12 semaines)
cd "$CODE"
mkdir -p "$OUT"

# Plante tout de suite si le GPU n'est pas vu, au lieu de tourner 24 h sur CPU
python -c "import torch; assert torch.cuda.is_available(), 'GPU non visible'; print('GPU :', torch.cuda.get_device_name(0), '| torch', torch.__version__)"
