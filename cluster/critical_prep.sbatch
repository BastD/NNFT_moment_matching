#!/bin/bash -l
# Preparation des runs pres du point critique (m2 = M2, defaut -1.9 ; L = 6 et N = L/2 par defaut,
# variables L, N ; lambda = 0.5) :
#   1. calibration du critique contre la gaussienne de Hartree de CE point (10 000 pas : la
#      divergence de depart y est 36 fois celle de m2 = 1, J* = 4.15 contre 0.115) ;
#   2. pre-entrainement de la SIREN sur cette gaussienne, graines 0 et 1 (10 000 pas chacun).
# Hartree a m2 < 0 : racine positive par bissection (calibrate_fisher_hartree.HartreeReference).
# Les etapes deja faites sont sautees. Ensuite : critical_runs.sbatch (dependance afterok).
#     JOB=$(sbatch --parsable cluster/critical_prep.sbatch)
#     sbatch --dependency=afterok:$JOB cluster/critical_runs.sbatch
#     (autre point : --export=ALL,M2=-1.0 sur les deux commandes)
#     Autre taille, calibration seule (a verifier avant les runs) : --export=ALL,L=12,SKIP_SIREN=1
#     Duree de calibration : CAL_STEPS (defaut 10 000). Pour la refaire plus longue, supprimer
#     d'abord $OUT/critical/<tag>/critic_hartree (une calibration terminee est sautee).
#     Critique plus large (grands L : a L = 12, 128x128 sature a 83 % de J*, 256x256 a 94.5 %,
#     512x512 atteint 97.4 %) : CRITIC_WIDTH=512, calibration dans critic_hartree_h512 ; passer la
#     meme valeur a critical_runs.sbatch.
#       sbatch --export=ALL,L=12,CRITIC_WIDTH=512 cluster/critical_prep.sbatch
#     HYPER_HIDDEN : largeur de l'hypernetwork SIREN (defaut 64 si D <= 64, 256 sinon ; doit etre
#     >= D) ; une valeur autre que 64 entre dans le nom du dossier (SIREN_pretrain_h<W>_s<graine>).
#SBATCH -J nnft_crit_prep
#SBATCH -o /ptmp/%u/nnft/logs/crit_prep.%j.out
#SBATCH -e /ptmp/%u/nnft/logs/crit_prep.%j.err
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=04:00:00

source ~/NNFT_moment_matching/cluster/common.sh
M2=${M2:--1.9}; L=${L:-6}; N=${N:-$((L / 2))}        # cutoff fixe Lambda = 2 pi N / L = pi
HIDDEN=${HIDDEN:-64}                                  # largeur du generateur Cos-net
PROJ=$((4 * (4 * N + 1)))                             # grille de projection SIREN (52 pour N = 3)
D=$(((2 * N + 1) ** 2))                               # nombre de modes (49 pour N = 3, 169 pour N = 6)
# Largeur de l'hypernetwork SIREN : >= D, sinon rang(dc/deps) < D et la loi n'a pas de densite
# (L = 12 avec 64 < 169 : chi2 +9 %, non vu par le temoin). Defaut 64 si D <= 64, 256 sinon.
HYPER_HIDDEN=${HYPER_HIDDEN:-$([ $D -le 64 ] && echo 64 || echo 256)}
PRE_TAG=SIREN_pretrain; [ "$HYPER_HIDDEN" != 64 ] && PRE_TAG=SIREN_pretrain_h$HYPER_HIDDEN
TAG=m2_${M2}_L${L}_N${N}
CRITIC_WIDTH=${CRITIC_WIDTH:-128}                     # critique a deux couches de cette largeur
CRITIC_HIDDEN="$CRITIC_WIDTH $CRITIC_WIDTH"
CAL_DIR=critic_hartree; [ "$CRITIC_WIDTH" != 128 ] && CAL_DIR=critic_hartree_h$CRITIC_WIDTH
CAL=$OUT/critical/$TAG/$CAL_DIR
mkdir -p $OUT/critical/$TAG

if [ ! -f $CAL/critic_best.pt ]; then
  srun python -u calibrate_fisher_hartree.py --space_dim 2 --n_modes $N --L $L --m2=$M2 --lam 0.5 \
      --batch_size 4096 --n_steps ${CAL_STEPS:-10000} --hidden $CRITIC_HIDDEN --activation silu --penalty 1 --lr 1e-3 \
      --grad_clip 10 --threads 4 --device cuda --seed 0 --outdir $CAL
fi
# SKIP_SIREN=1 : pas de pre-entrainement SIREN (runs Cos-net seuls, par exemple a L = 8 ou 12)
for SEED in $([ "${SKIP_SIREN:-0}" = 1 ] || echo 0 1); do
  PRE=$OUT/critical/$TAG/${PRE_TAG}_s$SEED
  if [ ! -f $PRE/siren_pretrained.pt ]; then
    srun python -u pretrain_siren_hartree.py --space_dim 2 --n_modes $N --L $L --m2=$M2 --lam 0.5 \
        --siren_hidden 16 --hyper_hidden $HYPER_HIDDEN --hyper_depth 2 --proj_grid $PROJ \
        --omega0_first 6 --omega0_hidden 1 --sw_weight 10 --n_slices 64 \
        --batch_size 4096 --n_steps 10000 --lr 1e-3 --lr_min_factor 0.05 --grad_clip 10 \
        --eval_every 500 --threads 4 --device cuda --seed $SEED --outdir $PRE
  fi
done
