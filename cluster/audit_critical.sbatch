#!/bin/bash -l
# Audit commun (audit_critic.py, MEME protocole pour tous) des generateurs pres du point critique
# (m2 = M2, L, N = L/2 ; defauts -1.9, 6, 3), et des sondes fixes du papier a m2 = 1.
# But : (i) comparer SD, SD etendu, Cos-net et SIREN par une borne inferieure commune de la
# divergence de Fisher ; (ii) verifier que le critique d'entrainement n'est PAS en retard
# (critere d'arret par plateau de J : le J du critique 'training' doit etre proche de celui
# d'un critique reentraine sur l'ensemble fige).
# Elements du tableau (un GPU chacun) :
#   0 : controles. Hartree (J* connu : fraction recuperee par le protocole) ; HMC (J* = 0, niveau
#       zero) si $OUT/hmc_critical/L${L}_N${N}/m2_<M2 a 4 decimales>/hmc_configs.npy existe. A copier depuis
#       le local (output_mm/hmc_critical/...).
#   1 : sondes fixes au point critique (SDPROBES_*, toutes variantes presentes, y compris les
#       relances stables _lr1e-4_E30000) : critiques training, hartree
#   2 : FNS au point critique (Cos-net, SIREN : tous les dossiers FNS_* presents) : training,
#       hartree ; critique large (wide) sur la graine 0
#   3 : sondes fixes du papier a m2 = 1 (SD_B_65536_s0..4, sans critique d'entrainement) :
#       hartree, fresh ; wide sur la graine 0
# Les audits deja faits (audit_common/audit_<which>.json present) sont sautes.
#     sbatch cluster/audit_critical.sbatch                 # tout
#     sbatch --array=1,2 cluster/audit_critical.sbatch     # seulement les generateurs critiques
#SBATCH -J nnft_audit_crit
#SBATCH -o /ptmp/%u/nnft/logs/audit_crit.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/audit_crit.%A_%a.err
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=24:00:00

source ~/NNFT_moment_matching/cluster/common.sh
M2=${M2:--1.9}; L=${L:-6}; N=${N:-$((L / 2))}
BASE=$OUT/critical/m2_${M2}_L${L}_N${N}
CAL=$BASE/critic_hartree/critic_best.pt
CAL1=out_fisher_hartree/critic_best.pt                 # critique calibre a m2 = 1

audit_run() {   # audit_run <dossier> <critique Hartree> <critiques...>
  local RUN=$1 HC=$2; shift 2
  [ -f $RUN/model_latest.pt ] || { echo "manquant : $RUN"; return; }
  if ls $RUN/audit_common/audit_*.json >/dev/null 2>&1; then echo "deja fait : $RUN"; return; fi
  echo "=== $RUN ($*)"
  srun python -u audit_critic.py --source run --run $RUN --hartree_critic $HC --critics "$@" --device cuda
}

case $SLURM_ARRAY_TASK_ID in
  0) A=$BASE/audit_common
     srun python -u audit_critic.py --source hartree --hartree_critic $CAL --critics fresh wide \
         --n_modes $N --L $L --m2=$M2 --lam 0.5 --device cuda --outdir $A
     H=$OUT/hmc_critical/L${L}_N${N}/$(LC_ALL=C printf 'm2_%.4f' $M2)/hmc_configs.npy
     if [ -f $H ]; then
       srun python -u audit_critic.py --source hmc --hmc_configs $H --hartree_critic $CAL \
           --critics hartree fresh --n_modes $N --L $L --m2=$M2 --lam 0.5 --device cuda --outdir $A
     else
       echo "pas de configurations HMC : $H"
     fi ;;
  1) for RUN in $BASE/SDPROBES_*; do audit_run $RUN $CAL training hartree; done ;;
  2) for RUN in $BASE/FNS_*; do
       if [[ $RUN == *_s0 ]]; then audit_run $RUN $CAL training hartree wide
       else audit_run $RUN $CAL training hartree; fi
     done ;;
  3) for SEED in 0 1 2 3 4; do
       EXTRA=""; [ $SEED -eq 0 ] && EXTRA="wide"
       audit_run $OUT/SD_B_65536_s$SEED $CAL1 hartree fresh $EXTRA
     done ;;
esac
