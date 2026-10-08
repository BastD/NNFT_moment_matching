#!/bin/bash -l
# Audit commun (audit_critic.py) une fois les runs FNS termines. Un seul GPU, tout a la suite.
# Ordre : calibration du protocole sur Hartree, controle nul HMC, puis chaque generateur final.
#     sbatch cluster/audit.sbatch
# Le controle nul demande les configurations HMC : copier output_mm/hmc_v2 vers $OUT/hmc_v2.
#SBATCH -J nnft_audit
#SBATCH -o /ptmp/%u/nnft/logs/audit.%j.out
#SBATCH -e /ptmp/%u/nnft/logs/audit.%j.err
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=20:00:00

source ~/NNFT_moment_matching/cluster/common.sh
A=$OUT/audit_common
CRITIC=out_fisher_hartree/critic_best.pt

# 1. Calibration du protocole (J* connu) et controle nul (J* = 0)
srun python -u audit_critic.py --source hartree --hartree_critic $CRITIC --critics fresh wide \
    --device cuda --outdir $A
if ls $OUT/hmc_v2/s*/hmc_configs.npy >/dev/null 2>&1; then
  srun python -u audit_critic.py --source hmc --hmc_configs $OUT/hmc_v2/s*/hmc_configs.npy \
      --hartree_critic $CRITIC --critics hartree fresh --device cuda --outdir $A
fi

# 2. Generateurs finaux ; critique large sur la graine 0 seulement (test de capacite)
for SEED in 0 1 2 3 4; do
  EXTRA=""; [ $SEED -eq 0 ] && EXTRA="wide"
  for RUN in $OUT/FNS_COSNET_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s$SEED \
             $OUT/FNS_SIREN_sw_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s$SEED; do
    [ -f $RUN/fisher_training_results.json ] || { echo "manquant : $RUN"; continue; }
    srun python -u audit_critic.py --source run --run $RUN --hartree_critic $CRITIC \
        --critics training hartree $EXTRA --device cuda
  done
done
