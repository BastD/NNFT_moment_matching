#!/bin/bash -l
# FNS Cos-net avec un critique HYBRIDE : MLP sur les modes (le critique calibre habituel)
# + terme local sigma_a w sum_x e_a(x) psi(phi(x + r)), psi petit reseau (32 x 32) applique
# en chaque point de la grille (fisher_critic.HybridCritic, divergence exacte).
# Motivation : le Cos-net viole surtout les identites locales phi^5, phi^7, que le MLP sur
# les modes represente mal. Le terme local part de zero : le critique de depart est
# exactement le critique calibre. Protocole commun de fns_cosnet.sbatch par ailleurs.
#   0, 1 : gabarit 1 (psi voit phi(x))            graines 0, 1
#   2, 3 : gabarit 3 (psi voit phi(x) et voisins)  graines 0, 1
#     sbatch cluster/fns_cosnet_hybrid.sbatch
#SBATCH -J nnft_fns_hyb
#SBATCH -o /ptmp/%u/nnft/logs/fns_hyb.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/fns_hyb.%A_%a.err
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=08:00:00

source ~/NNFT_moment_matching/cluster/common.sh
STENCILS=(1 1 3 3)
STENCIL=${STENCILS[$SLURM_ARRAY_TASK_ID]}
SEED=$((SLURM_ARRAY_TASK_ID % 2))
RUN=$OUT/FNS_COSNET_HYB${STENCIL}_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s$SEED
echo "critique hybride, gabarit $STENCIL, graine $SEED -> $RUN"

if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"
else START="--critic_init out_fisher_hartree/critic_best.pt"; fi

srun python -u train_fisher_phi4.py $START \
    --space_dim 2 --n_modes 3 --L 6 --m2 1 --lam 0.5 --generator mlp --hidden 64 --depth 2 \
    --batch_size 4096 --n_steps 200000 --n_critic 5 --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 \
    --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 128 128 --critic_activation silu \
    --critic_local_hidden 32 32 --critic_local_stencil $STENCIL \
    --ema_decay 0.9998 --lr_schedule cosine --lr_decay_start 100000 --lr_min_factor 0.05 \
    --print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --threads 4 --device cuda --seed $SEED --outdir $RUN
