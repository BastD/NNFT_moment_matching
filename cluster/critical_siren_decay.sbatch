#!/bin/bash -l
# Prolongation des runs SIREN critiques (m2 = M2, L = 6 par defaut) : reprise a la fin de la phase
# a taux constants (E_${CONST_STEPS}) et decroissance cosinus des deux taux sur DECAY_STEPS pas,
# jusqu'a 5 %. A taux constants la SIREN est stationnaire des ~2000 pas, son critique plafonne vers
# 10 000 pas, puis le generateur instantane erre de +-1 a 2 % : la decroissance le fige au centre.
# Ecrit dans un NOUVEAU dossier (..._decay${DECAY_STEPS}) : le run a taux constants reste intact.
#     sbatch --array=0,1 cluster/critical_siren_decay.sbatch       (graines 0 et 1)
#SBATCH -J nnft_crit_dec
#SBATCH -o /ptmp/%u/nnft/logs/crit_dec.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/crit_dec.%A_%a.err
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=06:00:00

source ~/NNFT_moment_matching/cluster/common.sh
M2=${M2:--1.9}; L=${L:-6}; N=${N:-$((L / 2))}
CONST_STEPS=${CONST_STEPS:-20000}; DECAY_STEPS=${DECAY_STEPS:-5000}
SEED=$SLURM_ARRAY_TASK_ID
BASE=$OUT/critical/m2_${M2}_L${L}_N${N}
SRC=$BASE/FNS_SIREN_const_lrG_5e-5_B65536_E_${CONST_STEPS}_s$SEED
RUN=$BASE/FNS_SIREN_const_lrG_5e-5_B65536_E_${CONST_STEPS}_decay${DECAY_STEPS}_s$SEED
TOTAL=$((CONST_STEPS + DECAY_STEPS))
echo "SIREN graine $SEED : reprise de $SRC au pas $CONST_STEPS, decroissance jusqu'au pas $TOTAL -> $RUN"

# Premiere fois : reprise du run a taux constants ; relance : reprise de ce dossier
if [ -f $RUN/training_latest.pt ]; then START=$RUN/training_latest.pt; else START=$SRC/training_latest.pt; fi
srun python -u train_fisher_phi4.py --resume $START --reschedule \
    --n_steps $TOTAL --lr_schedule cosine --lr_decay_start $CONST_STEPS --lr_min_factor 0.05 \
    --print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --threads 4 --device cuda --outdir $RUN
