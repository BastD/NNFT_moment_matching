#!/bin/bash -l
# Audit commun (audit_critic.py, reglages par defaut) en UN SEUL job, un job step srun par ensemble,
# comme le conseille le support MPCDF (pas de tableau de jobs). Meme contenu que
# audit_critical.sbatch, restreint aux runs utiles, du plus au moins prioritaire :
#   controles a m2 = -1.9 (Hartree, HMC), Cos-net graines 0-4, sondes fixes stables graines 0-4
#   (controle et etendues), puis sondes fixes du papier a m2 = 1.
# Exclus : SIREN 52^2 (remplacee par la 13^2 de Fabian), SDPROBES_*_s0/s1 instables (lr 1e-3),
# SDPROBES_*_E100000 (copies des runs a 30 000 pas).
# Environ 25 s par critique sur A100, 46 critiques : moins de 1 h ; 2 h de limite (job court, backfill).
# Relancer est sans risque : les audits deja faits sont sautes. Un echec n'arrete pas les suivants.
#     sbatch cluster/audit_critical_pack.sbatch
#SBATCH -J nnft_audit_pack
#SBATCH -o /ptmp/%u/nnft/logs/audit_pack.%j.out
#SBATCH -e /ptmp/%u/nnft/logs/audit_pack.%j.err
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=02:00:00

source ~/NNFT_moment_matching/cluster/common.sh
M2=-1.9; L=6; N=3
BASE=$OUT/critical/m2_${M2}_L${L}_N${N}
CAL=$BASE/critic_hartree/critic_best.pt
CAL1=out_fisher_hartree/critic_best.pt                 # critique calibre a m2 = 1
FAILED=0

step() {   # step <commande...> : un job step ; compte les echecs sans arreter le paquet
  srun --ntasks=1 "$@" || { echo "ECHEC : $*"; FAILED=$((FAILED + 1)); }
}

audit_run() {   # audit_run <dossier> <critique Hartree> <critiques...>
  local RUN=$1 HC=$2; shift 2
  [ -f $RUN/model_latest.pt ] || { echo "manquant : $RUN"; FAILED=$((FAILED + 1)); return; }
  if ls $RUN/audit_common/audit_*.json >/dev/null 2>&1; then echo "deja fait : $RUN"; return; fi
  echo "=== $RUN ($*)"
  step python -u audit_critic.py --source run --run $RUN --hartree_critic $HC --critics "$@" --device cuda
}

# Controles : J* connu (Hartree), J* = 0 (HMC)
A=$BASE/audit_common
PHYS="--n_modes $N --L $L --m2=$M2 --lam 0.5 --device cuda --outdir $A"
[ -f $A/audit_hartree.json ] || step python -u audit_critic.py --source hartree --hartree_critic $CAL \
    --critics fresh wide $PHYS
H=$OUT/hmc_critical/L${L}_N${N}/m2_-1.9000/hmc_configs.npy
if [ ! -f $H ]; then
  echo "ECHEC : pas de configurations HMC : $H"; FAILED=$((FAILED + 1))
elif [ ! -f $A/audit_hmc.json ]; then
  step python -u audit_critic.py --source hmc --hmc_configs $H --hartree_critic $CAL \
      --critics hartree fresh $PHYS
fi

for SEED in 0 1 2 3 4; do
  EXTRA=""; [ $SEED -eq 0 ] && EXTRA="wide"
  audit_run $BASE/FNS_COSNET_const_lrG_1e-4_B65536_E_200000_s$SEED $CAL training hartree $EXTRA
done
for SEED in 0 1 2 3 4; do
  audit_run $BASE/SDPROBES_CTRL_lr1e-4_E30000_s$SEED $CAL training hartree
  audit_run $BASE/SDPROBES_EXT_lr1e-4_E30000_s$SEED $CAL training hartree
done
for SEED in 0 1 2 3 4; do
  EXTRA=""; [ $SEED -eq 0 ] && EXTRA="wide"
  audit_run $OUT/SD_B_65536_s$SEED $CAL1 hartree fresh $EXTRA
done
echo "Paquet termine ; $FAILED echec(s)"
exit $FAILED
