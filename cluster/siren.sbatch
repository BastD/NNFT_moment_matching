#!/bin/bash -l
# Projected SIREN, graines 0-4 en job array : pre-entrainement sur Hartree (propre a chaque
# graine), puis FNS. ~11 h par graine sur A100.
# Memes arguments que les runs finaux SIREN_pretrain_hartree_sw et
# FNS_SIREN_sw_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1 (runs locaux).
# Le protocole FNS est identique a celui de fns_cosnet.sbatch.
#     sbatch cluster/siren.sbatch
#SBATCH -J nnft_siren
#SBATCH -o /ptmp/%u/nnft/logs/siren.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/siren.%A_%a.err
#SBATCH --array=0-4
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=20:00:00

source ~/NNFT_moment_matching/cluster/common.sh
SEED=$SLURM_ARRAY_TASK_ID
PRE=$OUT/SIREN_pretrain_hartree_sw_s$SEED
RUN=$OUT/FNS_SIREN_sw_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s$SEED

# 1. Pre-entrainement (saute s'il est deja fait)
if [ ! -f $PRE/siren_pretrained.pt ]; then
  srun python -u pretrain_siren_hartree.py --space_dim 2 --n_modes 3 --L 6 --m2 1 --lam 0.5 \
      --siren_hidden 16 --hyper_hidden 64 --hyper_depth 2 --proj_grid 52 \
      --omega0_first 6 --omega0_hidden 1 --sw_weight 10 --n_slices 64 \
      --batch_size 4096 --n_steps 10000 --lr 1e-3 --lr_min_factor 0.05 --grad_clip 10 \
      --eval_every 500 --threads 4 --device cuda --seed $SEED --outdir $PRE
fi

# 2. FNS (reprise automatique si un checkpoint existe)
if [ -f $RUN/training_latest.pt ]; then
  START="--resume $RUN/training_latest.pt"
else
  START="--critic_init out_fisher_hartree/critic_best.pt --generator_init $PRE/siren_pretrained.pt"
fi
srun python -u train_fisher_phi4.py $START \
    --space_dim 2 --n_modes 3 --L 6 --m2 1 --lam 0.5 \
    --generator siren --siren_hidden 16 --siren_latent 49 --hyper_hidden 64 --hyper_depth 2 \
    --proj_grid 52 --omega0_first 6 --omega0_hidden 1 \
    --batch_size 4096 --n_steps 200000 --n_critic 5 --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 \
    --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 128 128 --critic_activation silu \
    --ema_decay 0.9998 --lr_schedule cosine --lr_decay_start 100000 --lr_min_factor 0.05 \
    --print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --threads 4 --device cuda --seed $SEED --outdir $RUN
