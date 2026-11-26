#!/bin/bash
# L = 12, m2 = -1.9, SIREN de largeur 256, n_c = 15 : meme run que cluster/l12_nc.sbatch, hors Slurm
# (machine avec un GPU). A lancer depuis le dossier du code (l'archive l12_nc_local.tar.gz).
#   bash local_l12.sh test        # 30 pas : memoire et cadence ; ne garde rien
#   bash local_l12.sh run         # run complet en arriere-plan (nohup), reprise automatique
#   bash local_l12.sh status      # cadence, dernier pas, J, alerte cycle limite
# Variables : SEED (0), N_CRITIC (15), MICRO (microbatch, defaut 4096 ; batch effectif toujours
# 65 536 par accumulation, donc meme statistique que sur A100 avec 16 384), GPU (0), OUT (./runs).
# MICRO : 16 384 tient dans 40 Go ; la memoire suit a peu pres MICRO, prendre 4096 pour ~10-12 Go,
# 2048 pour ~6 Go. Verifier avec "test" (pic memoire affiche a la fin).
set -u
MODE=${1:-status}
SEED=${SEED:-0}; NC=${N_CRITIC:-15}; MICRO=${MICRO:-4096}; ACC=$((65536 / MICRO))
OUT=${OUT:-$PWD/runs}; IN=$PWD/fabian_h256
RUN=$OUT/FNS_siren25_h256_nc${NC}_s$SEED
LOG=$OUT/l12_nc${NC}_s$SEED.log
PY=${PY:-python}
export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p $OUT

ARGS="--space_dim 2 --n_modes 6 --L 12 --m2=-1.9 --lam 0.5 \
  --n_critic $NC --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 --ema_decay 0.9998 \
  --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 512 512 --critic_activation silu \
  --batch_size $MICRO --accum_gen $ACC --accum_critic $ACC \
  --save_every 250 --snapshot_every 1000 --n_diag_samples 20000 --eval_batch_size 2048 \
  --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 --threads 4 --device cuda --seed $SEED"
INIT="--critic_init $IN/critic_hartree_h512/critic_best.pt \
  --generator_init $IN/pretrain_siren25_h256_s$SEED/siren_pretrained.pt"

case $MODE in
test)
  T=$OUT/test_s$SEED; rm -rf $T
  $PY -c "import torch; assert torch.cuda.is_available(), 'GPU non visible'; p=torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory/2**30,1), 'Go')" || exit 1
  $PY -u train_fisher_phi4.py $INIT $ARGS --n_steps 30 --lr_schedule constant --print_every 10 --n_val_samples 20000 \
      --outdir $T 2>&1 | tr '\r' '\n' | grep -E "^\s*\[|Fisher: +100%|Error|error|Traceback|Temps"
  $PY - $T <<'EOF'
import json, sys
r = json.load(open(sys.argv[1] + '/fisher_training_results.json'))
print(f"temps total {r['elapsed_seconds']:.0f} s (evaluations comprises) pour 30 pas")
EOF
  echo "Cadence : lire la barre 'Fisher' (s/step) ci-dessus ; temps estime = 25 000 x s/step."
  echo "Pic memoire : nvidia-smi pendant le test, ou relancer avec MICRO plus petit si 'out of memory'."
  rm -rf $T ;;
run)
  if $PY -c "import json,sys; sys.exit(json.load(open('$RUN/fisher_training_results.json')).get('status') != 'completed')" 2>/dev/null; then
    echo "deja fini : $RUN"; exit 0; fi
  if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"; else START="$INIT"; fi
  nohup $PY -u train_fisher_phi4.py $START $ARGS --n_steps 25000 --lr_schedule cosine --lr_decay_start 20000 --lr_min_factor 0.05 --print_every 1000 \
      --n_val_samples 500000 --outdir $RUN >> $LOG 2>&1 &
  echo $! > $OUT/l12_nc${NC}_s$SEED.pid
  echo "lance (pid $!) -> $RUN ; log $LOG"
  echo "suivi : bash local_l12.sh status   |   arret propre (reprise possible) : kill -INT \$(cat $OUT/l12_nc${NC}_s$SEED.pid)" ;;
status)
  [ -f $LOG ] || { echo "pas de log : $LOG"; exit 1; }
  echo "== barre de progression"; tr '\r' '\n' < $LOG | grep "^Fisher" | tail -1
  echo "== derniers affichages (tous les 1000 pas)"; tr '\r' '\n' < $LOG | grep -E "^\s*\[[0-9]+\] train" | tail -4
  echo "== diagnostics (chi2 HMC = 34.134)"; tr '\r' '\n' < $LOG | grep -E "^\s*\[[0-9]+( EMA)?\] chi2" | tail -2
  $PY - $RUN <<'EOF'
import json, sys, statistics as st
try:
    t = json.load(open(sys.argv[1] + '/fisher_training_results.json'))['training']
except Exception as e:
    sys.exit(f"pas encore de resultats ({e})")
if not t:
    sys.exit("pas encore d'historique (ecrit a la premiere sauvegarde, pas 250)")
g = [s['generator']['grad_norm'] for s in t[-200:]]
J = [s['generator']['J'] for s in t[-200:]]
print(f"pas {t[-1]['step']} : grad_G median (200 derniers) {st.median(g):.2f}, max {max(g):.1f} ; "
      f"J_G median {st.median(J):.3e}")
print("ALERTE : grad_G ~ 30, signature du cycle limite (n_c = 5 : ~3 en regime stable)"
      if st.median(g) > 15 and t[-1]['step'] > 2000 else "regime stable (cycle limite : grad_G passe de ~3 a ~30)")
EOF
  ls $RUN/snapshots 2>/dev/null | tr '\n' ' '; echo ;;
*) echo "usage : bash local_l12.sh test|run|status" ;;
esac
