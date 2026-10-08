#!/bin/bash -l
# Diagnostic de la dynamique critique / generateur du FNS Cos-net. Meme protocole que
# fns_cosnet.sbatch (200 000 pas, lr 5e-5 / 3e-3, decroissance cosinus apres 100 000, EMA,
# clip 1 / 10), un seul facteur change par variante, deux graines chacune (array 0-3) :
#   A : --n_critic 20          plus de pas du critique, meme bruit par pas
#   B : --batch_size_critic 16384   critique seul moins bruite (batch 16 384 en une passe),
#                                   memes pas ; batch du generateur inchange (4096)
# Controle : les 5 graines de fns_cosnet.sbatch (n_c = 5, batch 4096, U4_loc a -3.8 %).
#     sbatch cluster/fns_cosnet_factorial.sbatch
#SBATCH -J nnft_fns_fact
#SBATCH -o /ptmp/%u/nnft/logs/fns_fact.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/fns_fact.%A_%a.err
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=12:00:00

source ~/NNFT_moment_matching/cluster/common.sh

# element de l'array -> (variante, graine) : 0,1 -> A ; 2,3 -> B
VARIANTS=(A A B B)
VAR=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
SEED=$((SLURM_ARRAY_TASK_ID % 2))
NC=5; BATCH=4096; BATCH_C=4096
case $VAR in
  A) NC=20;        TAG=C_20 ;;
  B) BATCH_C=16384; TAG=C_5_BC16384 ;;
esac
RUN=$OUT/FNS_COSNET_FACT_${VAR}_E_200000_${TAG}_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s$SEED
echo "variante $VAR, graine $SEED : n_critic=$NC batch_critic=$BATCH_C batch_gen=$BATCH -> $RUN"

if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"
else START="--critic_init out_fisher_hartree/critic_best.pt"; fi

srun python -u train_fisher_phi4.py $START \
    --space_dim 2 --n_modes 3 --L 6 --m2 1 --lam 0.5 --generator mlp --hidden 64 --depth 2 \
    --batch_size $BATCH --batch_size_critic $BATCH_C --n_steps 200000 --n_critic $NC \
    --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 \
    --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 128 128 --critic_activation silu \
    --ema_decay 0.9998 --lr_schedule cosine --lr_decay_start 100000 --lr_min_factor 0.05 \
    --print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --threads 4 --device cuda --seed $SEED --outdir $RUN
