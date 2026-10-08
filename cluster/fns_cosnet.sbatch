#!/bin/bash -l
# FNS, Cos-net, graines 0-4 en job array, avec le MEME protocole que la SIREN
# (siren.sbatch) : n_c = 5, lr 5e-5 (generateur) / 3e-3 (critique), constants jusqu'a
# 100 000 pas puis cosinus jusqu'a 5 %, EMA 0.9998, clip 1 (generateur) / 10 (critique).
# Seules differences avec la SIREN : l'architecture et l'initialisation (Hartree exact).
# L'ancien protocole (n_c = 20, lr 1e-4 / 1e-3 constants) est le run local
# output_mm/FNS_E_200000_B_4096_C_20, garde comme reference.
#     sbatch cluster/fns_cosnet.sbatch
#SBATCH -J nnft_fns
#SBATCH -o /ptmp/%u/nnft/logs/fns.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/fns.%A_%a.err
#SBATCH --array=0-4
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=12:00:00

source ~/NNFT_moment_matching/cluster/common.sh
SEED=$SLURM_ARRAY_TASK_ID
RUN=$OUT/FNS_COSNET_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s$SEED

# Reprise automatique si un checkpoint existe deja (job relance apres une interruption)
if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"
else START="--critic_init out_fisher_hartree/critic_best.pt"; fi

srun python -u train_fisher_phi4.py $START \
    --space_dim 2 --n_modes 3 --L 6 --m2 1 --lam 0.5 --generator mlp --hidden 64 --depth 2 \
    --batch_size 4096 --n_steps 200000 --n_critic 5 --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 \
    --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 128 128 --critic_activation silu \
    --ema_decay 0.9998 --lr_schedule cosine --lr_decay_start 100000 --lr_min_factor 0.05 \
    --print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --threads 4 --device cuda --seed $SEED --outdir $RUN
