#!/bin/bash
# Calibration du critique contre la gaussienne de Hartree pres du point critique, sur CPU et sans
# gestionnaire de files : meme commande que cluster/critical_prep.sbatch (etape 1), pour plusieurs
# tailles et largeurs de critique. But : choisir une largeur qui atteigne >= 95 % de J* a toutes
# les tailles de l'etude de scaling (128 x 128 sature a 83 % a L = 12).
#
# Un processus calibrate_fisher_hartree.py par couple (taille, largeur), THREADS coeurs chacun,
# NPROC processus en parallele. Sorties : $OUT/m2_<M2>_L<L>_N<N>/critic_hartree (largeur 128) ou
# critic_hartree_h<W> (autres largeurs), memes noms que sur Raven : le dossier se copie tel quel
# dans /ptmp/$USER/nnft/critical/ pour critical_runs.sbatch (CRITIC_WIDTH=<W>).
# Reprise : relancer la meme commande saute les calibrations terminees (critic_best.pt present).
#
# Usage, depuis la racine du depot, dans l'environnement Python du projet :
#   nohup bash run_calibrations.sh > calibrations.log 2>&1 &
# Variables : SIZES (defaut "6:3 8:4 12:6"), WIDTHS (defaut "256 512"), M2 (defaut -1.9),
#             CAL_STEPS (defaut 10000), THREADS (defaut 8), NPROC (defaut : coeurs / THREADS),
#             OUT (defaut output_mm/critical_cal), PYTHON (defaut python3).
# Memoire : < 2 Go par processus.
set -u
export LC_ALL=C
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"

SIZES=${SIZES:-"6:3 8:4 12:6"}
WIDTHS=${WIDTHS:-"256 512"}
M2=${M2:--1.9}
CAL_STEPS=${CAL_STEPS:-10000}
THREADS=${THREADS:-8}
NCORES=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
NPROC=${NPROC:-$(( NCORES / THREADS > 0 ? NCORES / THREADS : 1 ))}
OUT=${OUT:-output_mm/critical_cal}
PYTHON=${PYTHON:-python3}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS

calibrate() {   # calibrate <L> <N> <largeur>
  local L=$1 N=$2 W=$3
  local DIR=$OUT/m2_${M2}_L${L}_N${N}/critic_hartree
  [ "$W" != 128 ] && DIR=${DIR}_h$W
  if [ -f "$DIR/critic_best.pt" ]; then echo "deja fait : $DIR"; return; fi
  mkdir -p "$DIR"
  echo "$(date +%T) debut L=$L N=$N largeur $W -> $DIR"
  $PYTHON -u calibrate_fisher_hartree.py --space_dim 2 --n_modes $N --L $L --m2=$M2 --lam 0.5 \
      --batch_size 4096 --n_steps $CAL_STEPS --hidden $W $W --activation silu --penalty 1 --lr 1e-3 \
      --grad_clip 10 --threads $THREADS --device cpu --seed 0 --outdir "$DIR" > "$DIR/calibration.log" 2>&1 \
    && echo "$(date +%T) fin L=$L largeur $W" || echo "$(date +%T) ECHEC L=$L largeur $W (voir $DIR/calibration.log)"
}

echo "$NPROC processus de $THREADS coeurs ; tailles $SIZES ; largeurs $WIDTHS ; m2 = $M2 ; $CAL_STEPS pas"
for SN in $SIZES; do
  for W in $WIDTHS; do
    while [ "$(jobs -rp | wc -l)" -ge "$NPROC" ]; do sleep 5; done
    calibrate ${SN%%:*} ${SN##*:} $W &
  done
done
wait

# Resume : fraction de J* recuperee sur le jeu de test (critere : >= 0.95), alignement avec f*
$PYTHON - "$OUT" <<'EOF'
import glob, json, os, sys
print(f"\n{'calibration':52s} {'J*':>8s} {'fraction':>9s} {'alignement':>11s} {'meilleur pas':>13s} {'temps':>8s}")
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*', 'critic_hartree*', 'calibration_results.json'))):
    r = json.load(open(f)); x = r['final']
    g = lambda v, w: format(v, f'{w}.3f') if v is not None else 'n/a'.rjust(w)   # critique nul : non defini
    print(f"{os.path.relpath(os.path.dirname(f), sys.argv[1]):52s} {g(x['optimum_mc']['mean'], 8)} "
          f"{g(x['fraction_optimum_oracle'], 9)} {g(x['alignment'], 11)} {str(r['best_step']):>13s} "
          f"{r['elapsed_seconds'] / 60:7.1f}m")
EOF
