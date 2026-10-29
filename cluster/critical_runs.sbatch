#!/bin/bash -l
# Runs pres du point critique (m2 = M2, defaut -1.9 ; L = 6, N = L/2 par defaut, variables L, N,
# HIDDEN pour la largeur du Cos-net ; lambda = 0.5), apres
# critical_prep.sbatch. Protocoles issus des tests a m2 = 1 (notes, annexe E) :
#   0, 1 : FNS Cos-net, taux CONSTANTS (pas de decroissance, qui figeait les runs), lr_G 1e-4
#          (comme l'ancien run qui convergeait le plus vite), lr_C 3e-3, n_c = 5, EMA, clip 1 / 10,
#          batchs de 65 536 (critique et generateur : moins de bruit, convergence plus rapide a m2 = 1)
#   2, 3 : FNS SIREN, memes taux que le protocole actuel (5e-5 / 3e-3), constants, EMA ; on
#          montre le generateur instantane et l'EMA (decroissance retiree : a tester ici) ;
#          batchs EFFECTIFS de 65 536 = 4 microbatchs de 16 384 (--accum_gen/--accum_critic 4 :
#          65 536 SIREN d'un coup sur la grille 52^2 ne tiennent pas dans 40 Go)
#   4, 5 : sondes fixes, controle R2/R4/R6 (--objective probes), 10 000 pas, batchs 65 536
#   6, 7 : sondes fixes etendues : + L5 B12 Ma00 M0aa M5 (Ma00 et M0aa : correlations avec le
#          mode zero, central pres de la transition)
# Graines : element pair -> 0, impair -> 1. Reprise automatique si un checkpoint existe.
#   Autres graines : SEED=<s> impose la graine a tous les elements, ex. Cos-net, SDctl, SDext graine 2 :
#     sbatch --array=0,4,6 --export=ALL,SEED=2,LR_SD=1e-4,SD_STEPS=30000 cluster/critical_runs.sbatch
# N_STEPS (defaut 200 000) fixe la longueur des runs FNS ; il entre dans le nom du dossier.
#   SIREN : N_STEPS_SIREN (defaut 15 000) et SIREN_DECAY (defaut 5000 derniers pas en decroissance).
#   SIREN_MICRO : microbatch SIREN (defaut 16 384 ; 4096 a L = 12, grille 100^2).
# SNAPSHOT_EVERY=K : copie figee generateur (EMA) + critique tous les K pas dans <run>/snapshots/ (defaut 0 : non).
#   Mesure du temps par pas de la SIREN (1000 pas, graine 0), une fois critical_prep termine :
#     sbatch --array=2 --time=02:00:00 --export=ALL,N_STEPS_SIREN=1000,SIREN_DECAY=0 cluster/critical_runs.sbatch
#   Puis tous les runs :
#     sbatch --dependency=afterok:<job de critical_prep> cluster/critical_runs.sbatch
# Autres tailles (ralentissement critique), meme m2, N = L/2 :
#     JOB=$(sbatch --parsable --export=ALL,L=12,SKIP_SIREN=1 cluster/critical_prep.sbatch)
#     sbatch --dependency=afterok:$JOB --array=0,1 --export=ALL,L=12,HIDDEN=128 cluster/critical_runs.sbatch
#SBATCH -J nnft_crit
#SBATCH -o /ptmp/%u/nnft/logs/crit.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/crit.%A_%a.err
#SBATCH --array=0-7
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=24:00:00

source ~/NNFT_moment_matching/cluster/common.sh
M2=${M2:--1.9}; L=${L:-6}; N=${N:-$((L / 2))}        # cutoff fixe Lambda = 2 pi N / L = pi
HIDDEN=${HIDDEN:-64}                                  # largeur du generateur Cos-net
PROJ=$((4 * (4 * N + 1)))                             # grille de projection SIREN (52 pour N = 3)
TAG=m2_${M2}_L${L}_N${N}
D=$(((2 * N + 1) ** 2))                               # nombre de modes
HYPER_HIDDEN=${HYPER_HIDDEN:-$([ $D -le 64 ] && echo 64 || echo 256)}   # comme critical_prep.sbatch
PRE_TAG=SIREN_pretrain; [ "$HYPER_HIDDEN" != 64 ] && PRE_TAG=SIREN_pretrain_h$HYPER_HIDDEN
BASE=$OUT/critical/$TAG
CRITIC_WIDTH=${CRITIC_WIDTH:-128}                     # critique a deux couches de cette largeur
CRITIC_HIDDEN="$CRITIC_WIDTH $CRITIC_WIDTH"
CAL_DIR=critic_hartree; [ "$CRITIC_WIDTH" != 128 ] && CAL_DIR=critic_hartree_h$CRITIC_WIDTH
CAL=$BASE/$CAL_DIR/critic_best.pt
SEED=${SEED:-$((SLURM_ARRAY_TASK_ID % 2))}            # SEED=<s> : impose la graine (graines >= 2)
N_STEPS=${N_STEPS:-200000}
PHYS="--space_dim 2 --n_modes $N --L $L --m2=$M2 --lam 0.5"
EVAL="--print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
      --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
      --threads 4 --device cuda --seed $SEED --snapshot_every ${SNAPSHOT_EVERY:-0}"

case $SLURM_ARRAY_TASK_ID in
  0|1) RUN=$BASE/FNS_COSNET_const_lrG_1e-4_B65536_E_${N_STEPS}_s$SEED
       INIT="--critic_init $CAL"
       ARGS="--generator mlp --hidden $HIDDEN --depth 2 --batch_size 65536 --n_steps $N_STEPS --n_critic 5 \
             --lr_gen 1e-4 --lr_critic 3e-3 --penalty 1 --lr_schedule constant --ema_decay 0.9998 \
             --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden $CRITIC_HIDDEN --critic_activation silu" ;;
  2|3) # Protocole SIREN (lecon de L = 6) : taux constants, puis decroissance cosinus sur les
       # SIREN_DECAY derniers pas (defaut 5000) ; N_STEPS defaut 15 000 pour la SIREN.
       # SIREN_DECAY=0 : taux constants sur tout le run (protocole des runs E_20000 de L = 6).
       N_SIREN=${N_STEPS_SIREN:-15000}; SIREN_DECAY=${SIREN_DECAY:-5000}
       if [ "$SIREN_DECAY" -gt 0 ]; then
         SCHED="--lr_schedule cosine --lr_decay_start $((N_SIREN - SIREN_DECAY)) --lr_min_factor 0.05"
         RUN=$BASE/FNS_SIREN_lrG_5e-5_B65536_E_${N_SIREN}_decay${SIREN_DECAY}_s$SEED
       else
         SCHED="--lr_schedule constant"
         RUN=$BASE/FNS_SIREN_const_lrG_5e-5_B65536_E_${N_SIREN}_s$SEED
       fi
       INIT="--critic_init $CAL --generator_init $BASE/${PRE_TAG}_s$SEED/siren_pretrained.pt"
       # SIREN_MICRO : microbatch (defaut 16 384) ; batch effectif toujours 65 536 par accumulation.
       # Grands L : la grille de projection croit comme (4(4N+1))^2 (100^2 a L = 12) -> 4096.
       MICRO=${SIREN_MICRO:-16384}; ACC=$((65536 / MICRO))
       ARGS="--batch_size $MICRO --accum_gen $ACC --accum_critic $ACC --n_steps $N_SIREN --n_critic 5 \
             --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 $SCHED --ema_decay 0.9998 \
             --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden $CRITIC_HIDDEN --critic_activation silu" ;;
  4|5|6|7)
       if [ $SLURM_ARRAY_TASK_ID -le 5 ]; then VAR=CTRL; FAM=""; else VAR=EXT; FAM="--probe_families L5 B12 Ma00 M0aa M5"; fi
       # LR_SD, SD_STEPS : taux et longueur des runs a sondes fixes (defauts 1e-3, 10 000) ; des
       # valeurs non standard entrent dans le nom du dossier (relance stable : LR_SD=1e-4 SD_STEPS=30000)
       LR_SD=${LR_SD:-1e-3}; SD_STEPS=${SD_STEPS:-10000}
       SUFFIX=""; [ "$LR_SD" != 1e-3 ] || [ "$SD_STEPS" != 10000 ] && SUFFIX="_lr${LR_SD}_E${SD_STEPS}"
       RUN=$BASE/SDPROBES_${VAR}${SUFFIX}_s$SEED
       INIT="--critic_init $CAL"
       ARGS="--generator mlp --hidden 64 --depth 2 --objective probes --probe_sd r246 $FAM \
             --probe_norm_samples 65536 --batch_size_gen 65536 --batch_size_critic 4096 --n_steps $SD_STEPS \
             --n_critic 1 --lr_gen $LR_SD --lr_critic 3e-3 --penalty 1 --lr_schedule constant \
             --grad_clip_gen 10 --grad_clip_critic 10 --critic_hidden $CRITIC_HIDDEN --critic_activation silu" ;;
esac
echo "element $SLURM_ARRAY_TASK_ID, m2 = $M2, graine $SEED -> $RUN"
if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"; else START="$INIT"; fi
srun python -u train_fisher_phi4.py $START $PHYS $ARGS $EVAL --outdir $RUN
