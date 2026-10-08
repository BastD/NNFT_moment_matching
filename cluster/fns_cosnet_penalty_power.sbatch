#!/bin/bash -l
# Ponderation spectrale des identites pour le FNS Cos-net : penalite par mode
#     gamma_a = gamma (sigma_a / sigma_0)^p      (option --penalty_power p)
# dans les coordonnees blanchies. La divergence de Fisher optimale devient
#     4 J* = < sum_a (s_p - s_q)_a^2 / gamma_a >,
# donc p > 0 donne plus de poids aux modes de haut k, que le blanchiment de Hartree
# (p = 0, protocole actuel) ponderait par sigma_a^2. p = 2 equivaut a un entrainement sans
# blanchiment (tous les modes au meme poids en coordonnees c) ; p = 1 est intermediaire.
# Le mode zero garde gamma. La cible et les zeros des identites ne changent pas.
# Meme protocole que fns_cosnet.sbatch (generateur 64x2, critique calibre 128x128, 200 000 pas,
# n_c = 5, lr 5e-5 / 3e-3, decroissance cosinus apres 100 000, EMA, clip 1 / 10).
# Controle : les 5 graines de fns_cosnet.sbatch (p = 0). Deux graines par valeur (array 0-3) :
#   0, 1 -> p = 2 ;  2, 3 -> p = 1
# Attention : les valeurs de J ne sont pas comparables entre valeurs de p (normalisation differente).
#     sbatch cluster/fns_cosnet_penalty_power.sbatch
#SBATCH -J nnft_fns_pp
#SBATCH -o /ptmp/%u/nnft/logs/fns_pp.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/fns_pp.%A_%a.err
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=03:30:00

source ~/NNFT_moment_matching/cluster/common.sh

POWERS=(2 2 1 1)
PP=${POWERS[$SLURM_ARRAY_TASK_ID]}
SEED=$((SLURM_ARRAY_TASK_ID % 2))
RUN=$OUT/FNS_COSNET_PP${PP}_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s$SEED
echo "penalty_power=$PP, graine $SEED -> $RUN"

if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"
else START="--critic_init out_fisher_hartree/critic_best.pt"; fi

srun python -u train_fisher_phi4.py $START \
    --space_dim 2 --n_modes 3 --L 6 --m2 1 --lam 0.5 --generator mlp --hidden 64 --depth 2 \
    --batch_size 4096 --n_steps 200000 --n_critic 5 --lr_gen 5e-5 --lr_critic 3e-3 \
    --penalty 1 --penalty_power $PP \
    --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 128 128 --critic_activation silu \
    --ema_decay 0.9998 --lr_schedule cosine --lr_decay_start 100000 --lr_min_factor 0.05 \
    --print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --threads 4 --device cuda --seed $SEED --outdir $RUN
