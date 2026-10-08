#!/bin/bash
# Catalogue de sondes SD (probe_sd_residuals.py) sur une machine sans gestionnaire de files :
# un processus par (methode, graine), en parallele, puis un resume qui relit tous les blocs.
# 16 processus (HMC + 3 methodes x 5 graines), ~1 Go et ~5-15 min chacun (SIREN plus lente).
#
# Il faut sur la machine, depuis la racine du depot :
#   output_mm/hmc_v2/s*/hmc_configs.npy                       (controle nul)
#   output_mm/raven/<run>/model_{latest,ema}.pt et model_latest_config.json   (generateurs)
# Usage :
#   NCPU=16 nohup bash run_probe_residuals.sh > probe_residuals.log 2>&1 &
# Variables : NCPU (defaut 16), N_SAMPLES (defaut 4194304), OUTDIR, PYTHON, RAVEN_DIR.
#   EXTRA : runs supplementaires, "NOM=dossier1,dossier2 NOM2=dossier3" (un processus par dossier),
#   ex. EXTRA="SDext=output_mm/raven/SDPROBES_EXT_s0,output_mm/raven/SDPROBES_EXT_s1".
#   Les blocs deja calcules (HMC, SD, FNS, SIREN du papier) sont relus, pas recalcules.
set -u
export LC_ALL=C OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
NCPU=${NCPU:-16}
N_SAMPLES=${N_SAMPLES:-4194304}
OUTDIR=${OUTDIR:-output_mm/probe_residuals}
PYTHON=${PYTHON:-python3}
RAVEN_DIR=${RAVEN_DIR:-output_mm/raven}
EXTRA=${EXTRA:-}
mkdir -p "$OUTDIR/logs"

TASKS=$(mktemp)
echo "HMC 0" > "$TASKS"
for M in SIREN FNS SD; do for S in 0 1 2 3 4; do echo "$M $S" >> "$TASKS"; done; done
for SPEC in $EXTRA; do
  NAME=${SPEC%%=*}
  for D in $(echo "${SPEC#*=}" | tr ',' ' '); do echo "EXTRA $NAME=$D" >> "$TASKS"; done
done

run_one() {
  if [ "$1" = EXTRA ]; then
    LOG="$OUTDIR/logs/$(echo "$2" | tr '/=' '__').log"
    "$PYTHON" -u probe_sd_residuals.py --methods --runs "$2" --n_samples "$N_SAMPLES" \
        --threads 1 --outdir "$OUTDIR" > "$LOG" 2>&1 \
      && echo "$(date '+%T') fini  $2" || echo "$(date '+%T') ECHEC $2 (voir $LOG)"
    return
  fi
  "$PYTHON" -u probe_sd_residuals.py --methods "$1" --seeds "$2" --n_samples "$N_SAMPLES" \
      --threads 1 --raven_dir "$RAVEN_DIR" --outdir "$OUTDIR" > "$OUTDIR/logs/$1_s$2.log" 2>&1 \
    && echo "$(date '+%T') fini  $1 s$2" || echo "$(date '+%T') ECHEC $1 s$2 (voir $OUTDIR/logs/$1_s$2.log)"
}
export -f run_one
export N_SAMPLES RAVEN_DIR OUTDIR PYTHON
xargs -P "$NCPU" -n 2 bash -c 'run_one "$@"' _ < "$TASKS"
rm -f "$TASKS"
# Resume : relit tous les blocs calcules ci-dessus
"$PYTHON" -u probe_sd_residuals.py --n_samples "$N_SAMPLES" --raven_dir "$RAVEN_DIR" \
    --outdir "$OUTDIR" --top 20 ${EXTRA:+--runs $EXTRA} | tee "$OUTDIR/summary.txt"
