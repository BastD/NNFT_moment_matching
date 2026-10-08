# Phase B sur Raven (MPCDF)

Graines 0 a 4 pour les trois methodes, tout refait sur le nouveau materiel. Sondes fixes et SIREN :
memes arguments que les runs finaux du papier. FNS Cos-net : MEME protocole que la SIREN (n_c = 5,
lr 5e-5 / 3e-3, decroissance cosinus apres 100 000 pas, EMA 0.9998, clip 1 / 10), pour une
comparaison a protocole egal ; l'ancien protocole (n_c = 20) reste le run local de reference.

| Script | Contenu | GPU | Duree estimee |
|---|---|---|---|
| `sd.sbatch` | sondes fixes, 5 graines a la suite | 1 A100 | ~1 h |
| `fns_cosnet.sbatch` | FNS Cos-net, protocole SIREN, array 0-4 | 1 A100 par graine | ~2 h |
| `siren.sbatch` | pre-entrainement + FNS SIREN, array 0-4 | 1 A100 par graine | ~11 h |
| `audit.sbatch` | audit commun (apres les runs) | 1 A100 | quelques heures |

Sorties : `/ptmp/$USER/nnft/<run>_s<graine>` ; logs : `/ptmp/$USER/nnft/logs/`.
`/ptmp` n'est pas sauvegarde et purge les fichiers non lus depuis 12 semaines : rapatrier.

## 1. Envoyer le code (depuis le Mac)

Avec le `~/.ssh/config` (alias `raven`, ProxyJump `gate`) :

```bash
cd ~/Documents/Recherche/NNFT_moment_matching
rsync -av --exclude output_mm --exclude .venv --exclude papier --exclude '__pycache__' \
      --exclude '.ipynb_checkpoints' --exclude '*.ipynb' ./ raven:NNFT_moment_matching/
```

Le critique calibre `out_fisher_hartree/critic_best.pt` est inclus (il est dans le depot).

## 2. Une seule fois, sur le noeud de login

```bash
ssh raven
module avail python                          # verifier le nom du module (python-waterboa/...)
bash ~/NNFT_moment_matching/cluster/setup_raven.sh
```

## 3. Tester (partition gpudev, 15 min)

```bash
cd ~/NNFT_moment_matching
sbatch --partition=gpudev --time=00:15:00 cluster/test_gpu.sbatch
squeue -u $USER
tail /ptmp/$USER/nnft/logs/test.*.out        # doit finir par "TEST OK"
```

## 4. Lancer

```bash
sbatch cluster/sd.sbatch
sbatch cluster/fns_cosnet.sbatch
sbatch cluster/siren.sbatch
squeue -u $USER
tail -f /ptmp/$USER/nnft/logs/siren.<jobid>_1.out
```

Un job interrompu (limite de temps, panne) se relance avec la meme commande : les scripts
FNS reprennent depuis `training_latest.pt`, et le pre-entrainement deja fait est saute.
Pour relancer une seule graine : `sbatch --array=2 cluster/siren.sbatch`.

## 5. Audit, puis rapatrier

```bash
rsync -av ~/Documents/Recherche/NNFT_moment_matching/output_mm/hmc_v2 raven:/ptmp/<login>/nnft/  # depuis le Mac
sbatch cluster/audit.sbatch                                                                    # sur Raven
rsync -av raven:/ptmp/<login>/nnft/ ~/Documents/Recherche/NNFT_moment_matching/output_mm/raven/  # depuis le Mac
```

(`fisher_training_results.json` fait ~140 Mo par run SIREN.)

## 6. Scan HMC en m2 (transition, CPU)

`hmc_scan.py` : HMC par lots de chaines, acceleration de Fourier, renversement phi -> -phi ;
valide contre `output_mm/hmc_v2` au point du papier (L = 6, m2 = 1). `hmc_scan.sbatch` lance
5 tailles (L = 6, 8, 10, 12, 16 avec N = L/2) x 17 valeurs de m2 (-2.6 a -1.0) sur un
noeud CPU complet, ~2 h. Relancer la meme commande saute les points termines.

```bash
sbatch cluster/hmc_scan.sbatch                                                                  # sur Raven
rsync -av raven:/ptmp/<login>/nnft/hmc_scan ~/Documents/Recherche/NNFT_moment_matching/output_mm/  # depuis le Mac
```
