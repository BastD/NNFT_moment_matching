# Prologue commun aux jobs CPU (scan HMC) : comme common.sh, sans le test du GPU.
module purge
module load python-waterboa/2025.06
source ~/venvs/nnft/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
export PYTHONUNBUFFERED=1
export LC_ALL=C                      # decimales avec un point (awk, printf)

CODE=~/NNFT_moment_matching          # depot (home /u, sauvegarde)
OUT=/ptmp/$USER/nnft                 # sorties (pas de sauvegarde, purge apres 12 semaines)
cd "$CODE"
mkdir -p "$OUT"
