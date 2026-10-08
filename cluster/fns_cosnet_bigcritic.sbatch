#!/bin/bash -l
# Test de l'expressivite du critique pour le FNS Cos-net. Meme protocole que fns_cosnet.sbatch
# (200 000 pas, n_c = 5, batch 4096, lr 5e-5 / 3e-3, decroissance cosinus apres 100 000, EMA,
# clip 1 / 10), mais avec un critique 512x512 au lieu de 128x128. Deux generateurs, deux graines
# chacun (array 0-3) :
#   G64  : generateur 64x2  (protocole commun ; controle : 5 graines a U4_loc -3.8 %)
#   G256 : generateur 256x2 (graine 0 avec le critique 128x128 : U4_loc -3.6 % malgre J ~ 1e-4)
# Question : le plancher de U4_loc vient-il de ce que la classe de critiques 128x128 ne voit
# pas la violation restante ?
# Le critique calibre (128x128) ne peut pas etre charge dans un critique 512x512 : on part d'un
# critique neuf, echauffe 5000 pas contre le generateur initial (Hartree exact) avant
# l'entrainement conjoint, ce qui joue le role de la calibration.
#     sbatch cluster/fns_cosnet_bigcritic.sbatch
#SBATCH -J nnft_fns_bigC
#SBATCH -o /ptmp/%u/nnft/logs/fns_bigC.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/fns_bigC.%A_%a.err
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=08:00:00

source ~/NNFT_moment_matching/cluster/common.sh

# element de l'array -> (generateur, graine) : 0,1 -> 64x2 ; 2,3 -> 256x2
HIDDENS=(64 64 256 256)
HIDDEN=${HIDDENS[$SLURM_ARRAY_TASK_ID]}
SEED=$((SLURM_ARRAY_TASK_ID % 2))
RUN=$OUT/FNS_COSNET_H${HIDDEN}_D2_CRIT512_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s$SEED
echo "generateur ${HIDDEN}x2, critique 512x512, graine $SEED -> $RUN"

# Pas de --critic_init : critique neuf de la taille demandee, echauffe avant l'entrainement
if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"
else START="--critic_warmup_steps 5000"; fi

srun python -u train_fisher_phi4.py $START \
    --space_dim 2 --n_modes 3 --L 6 --m2 1 --lam 0.5 --generator mlp --hidden $HIDDEN --depth 2 \
    --batch_size 4096 --n_steps 200000 --n_critic 5 --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 \
    --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 512 512 --critic_activation silu \
    --ema_decay 0.9998 --lr_schedule cosine --lr_decay_start 100000 --lr_min_factor 0.05 \
    --print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --threads 4 --device cuda --seed $SEED --outdir $RUN
