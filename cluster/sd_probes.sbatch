#!/bin/bash -l
# Sondes fixes etendues. Le generateur (Cos-net 64x2, depart Hartree) est entraine sur les
# sondes fixes SEULES (train_fisher_phi4.py --objective probes) :
#   CTRL (0, 1) : les residus SD des runs a sondes fixes (R2, R4, R6 ; --probe_sd r246), rien
#                 d'autre. Controle : doit reproduire les runs SD_B_65536_s* du papier.
#   EXT  (2, 3) : les memes + les familles L5, B12, Ma00, M5 de probes.py, chacune normalisee
#                 par son bruit sous Hartree (--probe_families).
# Familles laissees de cote pour tester la generalisation : L7, B21, M0aa (proches mais
# differentes), evaluees ensuite par probe_sd_residuals.py avec tout le catalogue.
# Memes reglages que les runs SD du papier : batchs de 65 536 (deux par pas, estimateur
# croise sans biais), lr 1e-3 constant, 10 000 pas, clip 10, pas d'EMA. Le critique calibre
# est entraine a cote (1 pas par pas, batch 4096) comme simple TEMOIN : il ne touche pas le
# generateur, mais donne J et l'audit final, comparables aux runs FNS.
#     sbatch cluster/sd_probes.sbatch
#SBATCH -J nnft_sdx
#SBATCH -o /ptmp/%u/nnft/logs/sdx.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/sdx.%A_%a.err
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=04:00:00

source ~/NNFT_moment_matching/cluster/common.sh
VARIANTS=(CTRL CTRL EXT EXT)
VAR=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
SEED=$((SLURM_ARRAY_TASK_ID % 2))
FAMILIES=""
[ $VAR = EXT ] && FAMILIES="--probe_families L5 B12 Ma00 M5"
RUN=$OUT/SDPROBES_${VAR}_E_10000_B_65536_s$SEED
echo "sondes fixes $VAR, graine $SEED -> $RUN ($FAMILIES)"

if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"
else START="--critic_init out_fisher_hartree/critic_best.pt"; fi

srun python -u train_fisher_phi4.py $START \
    --space_dim 2 --n_modes 3 --L 6 --m2 1 --lam 0.5 --generator mlp --hidden 64 --depth 2 \
    --objective probes --probe_sd r246 $FAMILIES --probe_norm_samples 65536 \
    --batch_size_gen 65536 --batch_size_critic 4096 --n_steps 10000 --n_critic 1 \
    --lr_gen 1e-3 --lr_critic 3e-3 --penalty 1 --lr_schedule constant \
    --grad_clip_gen 10 --grad_clip_critic 10 --critic_hidden 128 128 --critic_activation silu \
    --print_every 250 --save_every 250 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --threads 4 --device cuda --seed $SEED --outdir $RUN
