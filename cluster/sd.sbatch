#!/bin/bash -l
# Sondes fixes (Cos-net), graines 0-4, l'une apres l'autre sur un GPU (~10 min chacune).
# Memes arguments que le run final local output_mm/SD_B_65536.
#     sbatch cluster/sd.sbatch
#SBATCH -J nnft_sd
#SBATCH -o /ptmp/%u/nnft/logs/sd.%j.out
#SBATCH -e /ptmp/%u/nnft/logs/sd.%j.err
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=03:00:00

source ~/NNFT_moment_matching/cluster/common.sh

for SEED in 0 1 2 3 4; do
  srun python -u moment_matching_phi4.py --space_dim 2 --L 6 --n_modes 3 --m2 1 --lam 0.5 \
      --model mlp --hidden_dim 64 --depth 2 --loss sd --w4 1 --w6 1 --cubic_norm_samples 65536 \
      --sd_drop_r1 --z2 --init_hartree --batch_size 65536 --n_epochs 10000 --lr 1e-3 \
      --lr_schedule constant --warmup 500 --grad_clip 10 --print_every 250 --n_val_samples 500000 \
      --device cuda --seed $SEED --outdir $OUT/SD_B_65536_s$SEED
done
