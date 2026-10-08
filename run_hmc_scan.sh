#!/bin/bash
# Scan HMC en m2 pour localiser la transition de phi^4 2D (croisement du Binder U4 entre
# tailles), a lambda = 0.5 et cutoff fixe Lambda = 2 pi N / L = pi (N = L/2). Version sans
# gestionnaire de files (machine ou cluster sans SLURM) ; cluster/hmc_scan.sbatch fait la
# meme chose sous SLURM.
#
# Un processus hmc_scan.py par couple (taille, m2), 16 chaines chacun, un coeur chacun,
# NCPU processus en parallele :
#   tailles : (L, N) = (6,3) (8,4) (10,5) (12,6) (16,8)   D = 49, 81, 121, 169, 289
#             (L = 16 ne sert qu'a HMC, pour le bras de levier en taille finie)
#   m2      : -2.6 a -1.0 par pas de 0.1 (17 valeurs) ; le mini-scan donne m2* ~ -1.85
# 85 points ; ~30 min par point a L = 16 sur un coeur recent, moins pour les petites tailles.
# Memoire : < 300 Mo par processus.
# Reprise : relancer la meme commande saute les points termines (hmc_results.json present).
#
# Usage, depuis la racine du depot, dans l'environnement Python du projet (torch, numpy) :
#   NCPU=64 nohup bash run_hmc_scan.sh > hmc_scan.log 2>&1 &
# Variables : NCPU (defaut : tous les coeurs), SCAN (defaut : output_mm/hmc_scan),
#             PYTHON (defaut : python3).
set -u
export LC_ALL=C                      # decimales avec un point (awk, printf)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"

NCPU=${NCPU:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
SCAN=${SCAN:-output_mm/hmc_scan}
PYTHON=${PYTHON:-python3}
SIZES="16:8 12:6 10:5 8:4 6:3"      # les plus grosses tailles d'abord (meilleur remplissage)
M2S=$(awk 'BEGIN { for (i = 0; i <= 16; i++) printf "%.2f\n", -2.6 + 0.1 * i }')
mkdir -p "$SCAN/logs"

TASKS=$(mktemp)
SEED=0
for LN in $SIZES; do
  L=${LN%%:*}; N=${LN##*:}
  for M2 in $M2S; do
    SEED=$((SEED + 1))
    D=$(printf "%s/L%s_N%s/m2_%+.4f" "$SCAN" "$L" "$N" "$M2")
    [ -f "$D/hmc_results.json" ] && continue
    echo "$L $N $M2 $SEED" >> "$TASKS"
  done
done
echo "$(date '+%F %T') : $(wc -l < "$TASKS") points a calculer sur $NCPU coeurs -> $SCAN"

run_point() {
  L=$1; N=$2; M2=$3; SEED=$4
  "$PYTHON" -u hmc_scan.py --L "$L" --n_modes "$N" --lam 0.5 --m2="$M2" --n_chains 16 \
      --n_steps 200000 --n_therm 5000 --seed "$SEED" --threads 1 \
      --outdir "$SCAN/L${L}_N${N}" > "$SCAN/logs/L${L}_m2${M2}.log" 2>&1 \
    && echo "$(date '+%T') fini   L=$L m2=$M2" \
    || echo "$(date '+%T') ECHEC  L=$L m2=$M2 (voir $SCAN/logs/L${L}_m2${M2}.log)"
}
export -f run_point
export SCAN PYTHON
xargs -P "$NCPU" -n 4 bash -c 'run_point "$@"' _ < "$TASKS"
rm -f "$TASKS"
echo "$(date '+%F %T') : termine"
grep -h "^m2 =" "$SCAN"/logs/*.log | sort -t'|' -k1,1 | head -100
