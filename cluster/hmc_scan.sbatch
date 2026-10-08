#!/bin/bash -l
# Scan HMC en m2 pour localiser la transition de phi^4 2D (croisement du Binder U4 entre
# tailles), a lambda = 0.5 et cutoff fixe Lambda = 2 pi N / L = pi (N = L/2).
# Un processus hmc_scan.py par couple (taille, m2), 16 chaines chacun, un coeur chacun,
# tous sur un noeud CPU complet (72 coeurs). Le mini-scan local donne m2* ~ -1.85.
#   tailles : (L, N) = (6,3) (8,4) (10,5) (12,6) (16,8)   D = 49, 81, 121, 169, 289
#             (L = 16 ne sert qu'a HMC, pour le bras de levier en taille finie)
#   m2      : -2.6 a -1.0 par pas de 0.1 (17 valeurs), reponderation possible entre points
# Reprise : les points deja termines (hmc_results.json present) sont sautes.
# Sorties : $OUT/hmc_scan/L<L>_N<N>/m2_<valeur>/ ; journaux dans $OUT/hmc_scan/logs/.
#     sbatch cluster/hmc_scan.sbatch
#SBATCH -J nnft_hmc_scan
#SBATCH -o /ptmp/%u/nnft/logs/hmc_scan.%j.out
#SBATCH -e /ptmp/%u/nnft/logs/hmc_scan.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=240000
#SBATCH --time=06:00:00

source ~/NNFT_moment_matching/cluster/common_cpu.sh

SCAN=$OUT/hmc_scan
mkdir -p $SCAN/logs
export LC_ALL=C
SIZES="6:3 8:4 10:5 12:6 16:8"
M2S=$(awk 'BEGIN { for (i = 0; i <= 16; i++) printf "%.2f\n", -2.6 + 0.1 * i }')
NCPU=${SLURM_CPUS_PER_TASK:-8}

# Liste des taches "L N m2 graine", les plus grosses tailles d'abord (meilleur remplissage)
TASKS=$SCAN/tasks.$$.txt
: > $TASKS
SEED=0
for LN in $(echo $SIZES | tr ' ' '\n' | sort -t: -k1 -n -r); do
  L=${LN%%:*}; N=${LN##*:}
  for M2 in $M2S; do
    SEED=$((SEED + 1))
    D=$(printf "%s/L%s_N%s/m2_%+.4f" $SCAN $L $N $M2)
    [ -f $D/hmc_results.json ] && continue
    echo "$L $N $M2 $SEED" >> $TASKS
  done
done
echo "$(wc -l < $TASKS) points a calculer sur $NCPU coeurs"

run_point() {
  L=$1; N=$2; M2=$3; SEED=$4
  python -u hmc_scan.py --L $L --n_modes $N --lam 0.5 --m2=$M2 --n_chains 16 \
      --n_steps 200000 --n_therm 5000 --seed $SEED --threads 1 \
      --outdir $SCAN/L${L}_N${N} > $SCAN/logs/L${L}_m2${M2}.log 2>&1 \
    && echo "fini   L=$L m2=$M2" || echo "ECHEC  L=$L m2=$M2 (voir $SCAN/logs/L${L}_m2${M2}.log)"
}
export -f run_point
export SCAN
xargs -P $NCPU -n 4 bash -c 'run_point "$@"' _ < $TASKS
rm -f $TASKS
grep -h "^m2 =" $SCAN/logs/*.log | sort | head -100
