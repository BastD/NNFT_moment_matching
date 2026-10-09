#!/bin/bash -l
# Preparation des runs pres du point critique (m2 = M2, defaut -1.9 ; L = 6, N = 3, lambda = 0.5) :
#   1. calibration du critique contre la gaussienne de Hartree de CE point (10 000 pas : la
#      divergence de depart y est 36 fois celle de m2 = 1, J* = 4.15 contre 0.115) ;
#   2. pre-entrainement de la SIREN sur cette gaussienne, graines 0 et 1 (10 000 pas chacun).
# Hartree a m2 < 0 : racine positive par bissection (calibrate_fisher_hartree.HartreeReference).
# Les etapes deja faites sont sautees. Ensuite : critical_runs.sbatch (dependance afterok).
#     JOB=$(sbatch --parsable cluster/critical_prep.sbatch)
#     sbatch --dependency=afterok:$JOB cluster/critical_runs.sbatch
#     (autre point : --export=ALL,M2=-1.0 sur les deux commandes)
#SBATCH -J nnft_crit_prep
#SBATCH -o /ptmp/%u/nnft/logs/crit_prep.%j.out
#SBATCH -e /ptmp/%u/nnft/logs/crit_prep.%j.err
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=04:00:00

source ~/NNFT_moment_matching/cluster/common.sh
M2=${M2:--1.9}; L=6; N=3
TAG=m2_${M2}_L${L}_N${N}
CAL=$OUT/critical/$TAG/critic_hartree
mkdir -p $OUT/critical/$TAG

if [ ! -f $CAL/critic_best.pt ]; then
  srun python -u calibrate_fisher_hartree.py --space_dim 2 --n_modes $N --L $L --m2=$M2 --lam 0.5 \
      --batch_size 4096 --n_steps 10000 --hidden 128 128 --activation silu --penalty 1 --lr 1e-3 \
      --grad_clip 10 --threads 4 --device cuda --seed 0 --outdir $CAL
fi
for SEED in 0 1; do
  PRE=$OUT/critical/$TAG/SIREN_pretrain_s$SEED
  if [ ! -f $PRE/siren_pretrained.pt ]; then
    srun python -u pretrain_siren_hartree.py --space_dim 2 --n_modes $N --L $L --m2=$M2 --lam 0.5 \
        --siren_hidden 16 --hyper_hidden 64 --hyper_depth 2 --proj_grid 52 \
        --omega0_first 6 --omega0_hidden 1 --sw_weight 10 --n_slices 64 \
        --batch_size 4096 --n_steps 10000 --lr 1e-3 --lr_min_factor 0.05 --grad_clip 10 \
        --eval_every 500 --threads 4 --device cuda --seed $SEED --outdir $PRE
  fi
done
