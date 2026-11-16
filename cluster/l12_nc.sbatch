#!/bin/bash -l
# L = 12, m2 = -1.9, SIREN de largeur 256 : test du cycle limite critique-generateur avec plus de pas
# du critique par pas du generateur (N_CRITIC, defaut 15 ; les runs de F. avaient n_c = 5).
# Protocole de la premiere tentative de F. (README de for_bastien.zip) : lr_G 5e-5, 25 000 pas,
# taux constants jusqu'a 20 000 puis decroissance cosinus jusqu'a 5 %, lr_C 3e-3, critique 512 x 512
# silu, batch 4 x 16 384 pour les deux reseaux, EMA 0.9998, clip 1 / 10. Avec n_c = 5 le cycle
# demarrait vers 9 500 pas dans les deux graines : un run encore stable a 25 000 pas est un resultat net.
# Depart : SIREN pre-entrainees de F. (pretrain_siren25_h256_s<graine>) et critique Hartree calibre
# (critic_hartree_h512), copies dans $IN (voir cluster/README.md, section L = 12).
# Instantanes generateur (EMA) + critique tous les SNAPSHOT_EVERY pas (defaut 1000), auditables apres coup.
# (python lance sans srun pour que timeout lui envoie SIGINT directement.)
# Element du tableau = graine. Reprise automatique depuis training_latest.pt ; la phase d'entrainement
# s'arrete proprement (SIGINT) avant la fin du temps alloue, et un second job enchaine la reprise :
#     J=$(sbatch --parsable cluster/l12_nc.sbatch)
#     sbatch --dependency=afterany:$J cluster/l12_nc.sbatch
# Puis audit commun (critiques training, hartree, fresh, 512 x 512) dans le job qui finit l'entrainement.
# Cout : 0.945 s/pas a n_c = 5 (23 625 s pour 25 000 pas, A100) ; estime 1.9 a 2.5 s/pas a n_c = 15,
# soit 13 a 18 h : verifier la cadence au premier affichage (pas 1000) dans le log.
#SBATCH -J nnft_l12nc
#SBATCH -o /ptmp/%u/nnft/logs/l12nc.%A_%a.out
#SBATCH -e /ptmp/%u/nnft/logs/l12nc.%A_%a.err
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=24:00:00

source ~/NNFT_moment_matching/cluster/common.sh
SEED=${SEED:-$SLURM_ARRAY_TASK_ID}
NC=${N_CRITIC:-15}
BASE=$OUT/critical/m2_-1.9_L12_N6
IN=$BASE/fabian_h256                                   # entrees de F. (critique, SIREN pre-entrainees)
CAL=$IN/critic_hartree_h512/critic_best.pt
PRE=$IN/pretrain_siren25_h256_s$SEED/siren_pretrained.pt
RUN=$BASE/FNS_siren25_h256_nc${NC}_s$SEED
PHYS="--space_dim 2 --n_modes 6 --L 12 --m2=-1.9 --lam 0.5"
TRAIN_LIMIT=${TRAIN_LIMIT:-79200}                      # 22 h d'entrainement par job, 2 h pour l'audit
for f in $CAL $PRE; do [ -f $f ] || { echo "manquant : $f"; exit 1; }; done
echo "graine $SEED, n_c $NC -> $RUN"

if [ ! -f $RUN/.done ]; then
  if [ -f $RUN/training_latest.pt ]; then START="--resume $RUN/training_latest.pt"
  else START="--critic_init $CAL --generator_init $PRE"; fi
  T0=$(date +%s)
  timeout --signal=INT --kill-after=600 $TRAIN_LIMIT python -u train_fisher_phi4.py $START $PHYS \
      --n_critic $NC --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 --ema_decay 0.9998 \
      --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 512 512 --critic_activation silu \
      --batch_size 16384 --accum_gen 4 --accum_critic 4 \
      --n_steps 25000 --lr_schedule cosine --lr_decay_start 20000 --lr_min_factor 0.05 \
      --print_every 1000 --save_every 250 --snapshot_every ${SNAPSHOT_EVERY:-1000} \
      --n_diag_samples 20000 --n_val_samples 500000 --eval_batch_size 2048 --jackknife_blocks 20 \
      --audit_steps 500 --n_audit_samples 65536 --threads 4 --device cuda --seed $SEED --outdir $RUN
  RC=$?
  STATUS=$(python -c "import json; print(json.load(open('$RUN/fisher_training_results.json')).get('status'))" 2>/dev/null)
  echo "segment : rc=$RC, $(( $(date +%s) - T0 )) s, statut $STATUS"
  [ "$STATUS" = completed ] && echo "fini $(date -Is) sur $(hostname)" > $RUN/.done
fi

if [ -f $RUN/.done ] && ! ls $RUN/audit_common/audit_*.json >/dev/null 2>&1; then
  srun python -u audit_critic.py --source run --run $RUN --hartree_critic $CAL \
      --critics training hartree fresh --hidden 512 512 --device cuda
fi
