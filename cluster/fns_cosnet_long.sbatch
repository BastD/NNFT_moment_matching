#!/bin/bash -l
# Test de convergence du FNS Cos-net : meme protocole que fns_cosnet.sbatch, mais phase a taux
# constants allongee (300 000 pas au lieu de 100 000) et 400 000 pas au total. Graines 0 et 1.
# Question : le deficit de U4_loc (-3.8 %) des runs a 200 000 pas vient-il d'un manque de
# convergence (U4_loc rejoint HMC) ou d'un biais du protocole (plafond vers 0.050) ?
# ~4 h par graine sur A100 (2 h pour 200 000 pas).
#     sbatch cluster/fns_cosnet_long.sbatch
#SBATCH -J nnft_fns_long
#SBATCH -o /ptmp/%u/nnft/logs/fns_long.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/fns_long.%A_%a.err
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=08:00:00

source ~/NNFT_moment_matching/cluster/common.sh
SEED=$SLURM_ARRAY_TASK_ID
RUN=$OUT/FNS_COSNET_E_400000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos300k_clipG1_s$SEED

# Reprise automatique si un checkpoint existe deja (job relance apres une interruption)
if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"
else START="--critic_init out_fisher_hartree/critic_best.pt"; fi

srun python -u train_fisher_phi4.py $START \
    --space_dim 2 --n_modes 3 --L 6 --m2 1 --lam 0.5 --generator mlp --hidden 64 --depth 2 \
    --batch_size 4096 --n_steps 400000 --n_critic 5 --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 \
    --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 128 128 --critic_activation silu \
    --ema_decay 0.9998 --lr_schedule cosine --lr_decay_start 300000 --lr_min_factor 0.05 \
    --print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --threads 4 --device cuda --seed $SEED --outdir $RUN
