#!/bin/bash -l
# FNS Cos-net avec des batchs de 65 536 configurations pour le critique ET le generateur
# (16 fois le protocole commun). Motivation : la violation residuelle (sondes locales phi^5,
# phi^7) a une taille d'effet ~1e-2 par echantillon, soit ~0.6 sigma par batch de 4096 et
# ~2.6 sigma par batch de 65 536. Tout le reste est le protocole commun de fns_cosnet.sbatch
# (memes taux, n_c = 5, decroissance cosinus a mi-parcours, EMA, clip 1 / 10).
# N_STEPS (defaut 200 000) fixe la longueur ; la decroissance commence a N_STEPS/2.
#   Mesure du temps par pas (1000 pas, graine 0) :
#     sbatch --array=0 --time=00:45:00 --export=ALL,N_STEPS=1000 cluster/fns_cosnet_b65536.sbatch
#   Puis deux graines :
#     sbatch cluster/fns_cosnet_b65536.sbatch
# Un job interrompu (limite de 24 h) reprend avec la meme commande.
#SBATCH -J nnft_fns_b64k
#SBATCH -o /ptmp/%u/nnft/logs/fns_b64k.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/fns_b64k.%A_%a.err
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120000
#SBATCH --time=24:00:00

source ~/NNFT_moment_matching/cluster/common.sh
SEED=$SLURM_ARRAY_TASK_ID
N_STEPS=${N_STEPS:-200000}
DECAY=$((N_STEPS / 2))
RUN=$OUT/FNS_COSNET_B65536_E_${N_STEPS}_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s$SEED

if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"
else START="--critic_init out_fisher_hartree/critic_best.pt"; fi

srun python -u train_fisher_phi4.py $START \
    --space_dim 2 --n_modes 3 --L 6 --m2 1 --lam 0.5 --generator mlp --hidden 64 --depth 2 \
    --batch_size 65536 --n_steps $N_STEPS --n_critic 5 --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 \
    --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 128 128 --critic_activation silu \
    --ema_decay 0.9998 --lr_schedule cosine --lr_decay_start $DECAY --lr_min_factor 0.05 \
    --print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --threads 4 --device cuda --seed $SEED --outdir $RUN
