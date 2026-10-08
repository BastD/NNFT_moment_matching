#!/bin/bash -l
# Test de capacite du generateur Cos-net. Meme protocole que fns_cosnet.sbatch (200 000 pas,
# n_c = 5, batch 4096, lr 5e-5 / 3e-3, decroissance cosinus apres 100 000, EMA, clip 1 / 10) ;
# seule la taille du MLP generateur change. Deux graines par taille (array 0-3) :
#   W : --hidden 256 --depth 2   (103 827 parametres)
#   D : --hidden 256 --depth 3   (169 619 parametres)
# Controle : les 5 graines de fns_cosnet.sbatch (--hidden 64 --depth 2, 13 779 parametres,
# U4_loc a -3.8 %). La SIREN a 31 714 parametres. Le generateur demarre toujours exactement a
# Hartree (derniere couche initialisee a zero).
# Question : le plancher de U4_loc (~ -2 % meme avec plus de pas ou un critique moins bruite)
# vient-il de la capacite du generateur Cos-net ?
#     sbatch cluster/fns_cosnet_bigger.sbatch
#SBATCH -J nnft_fns_big
#SBATCH -o /ptmp/%u/nnft/logs/fns_big.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/fns_big.%A_%a.err
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=06:00:00

source ~/NNFT_moment_matching/cluster/common.sh

# element de l'array -> (taille, graine) : 0,1 -> W ; 2,3 -> D
SIZES=(W W D D)
SIZE=${SIZES[$SLURM_ARRAY_TASK_ID]}
SEED=$((SLURM_ARRAY_TASK_ID % 2))
case $SIZE in
  W) HIDDEN=256; DEPTH=2 ;;
  D) HIDDEN=256; DEPTH=3 ;;
esac
RUN=$OUT/FNS_COSNET_H${HIDDEN}_D${DEPTH}_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s$SEED
echo "generateur ${HIDDEN}x${DEPTH}, graine $SEED -> $RUN"

if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"
else START="--critic_init out_fisher_hartree/critic_best.pt"; fi

srun python -u train_fisher_phi4.py $START \
    --space_dim 2 --n_modes 3 --L 6 --m2 1 --lam 0.5 --generator mlp --hidden $HIDDEN --depth $DEPTH \
    --batch_size 4096 --n_steps 200000 --n_critic 5 --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 \
    --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 128 128 --critic_activation silu \
    --ema_decay 0.9998 --lr_schedule cosine --lr_decay_start 100000 --lr_min_factor 0.05 \
    --print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --threads 4 --device cuda --seed $SEED --outdir $RUN
