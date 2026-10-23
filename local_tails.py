"""Queues de la loi locale de phi(x) : generateurs contre HMC (Fig. 2b de la lettre).
=====================================================================================
Version autonome de la section 15 de Data_analysis.ipynb. Pour chaque run et pour HMC : phi sur la
grille (4N+1)^d de l'action, tous les points mis en commun (invariance par translation), en unites
de s = sqrt(<phi^2>_HMC). On mesure
    r_2n = <phi^2n> / <phi^2>^n   (n = 2, 3, 4 ; gaussienne : 3, 15, 105)
    P(|phi| > k s)                (k = 2, 3, 4, 5).
Erreurs : jackknife sur les blocs (HMC : blocs consecutifs de chaque chaine ; generateurs : blocs de
--batch tirages), puis, pour plusieurs graines d'une methode, max(erreur combinee, dispersion entre
graines / sqrt(n)).

Sorties dans --outdir : tails_<nom>.npz (moments par bloc, relus au lieu d'etre recalcules ; --recompute
pour forcer) et tails_summary.json (valeurs, erreurs et ecarts relatifs a HMC par methode).

Usage (m2 = -1.9, L = 6 ; HMC de hmc_scan.py, un seul fichier de 16 chaines concatenees) :
  python local_tails.py --m2=-1.9 --L 6 --n_modes 3 \\
      --hmc_configs output_mm/hmc_scan/L6_N3/m2_-1.9000/hmc_configs.npy --hmc_chains 16 \\
      --runs SIREN=runs/siren_s0,runs/siren_s1 FNS=runs/cosnet_s0,runs/cosnet_s1 \\
      --outdir output_mm/local_tails_critical
Chaque dossier de run contient model_latest_config.json et model_ema.pt (pris s'il existe) ou
model_latest.pt ; --which latest force le generateur instantane.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moment_matching_phi4 import FourierBasis, MLPSampler, theta_to_phi_grid  # noqa: E402
from siren_sampler import SirenSampler  # noqa: E402

TAIL_K = (2, 3, 4, 5)
LABELS = ['r4', 'r6', 'r8'] + [f'P(|phi|>{k}s)' for k in TAIL_K]


def load_generator(run_dir, basis, which=None):
    """Generateur d'un run train_fisher_phi4.py : SIREN (ou controle direct) si la config en decrit
    une, Cos-net sinon ; EMA si model_ema.pt existe, sauf --which."""
    cfg = json.load(open(os.path.join(run_dir, 'model_latest_config.json')))
    if which is None:
        which = 'ema' if os.path.exists(os.path.join(run_dir, 'model_ema.pt')) else 'latest'
    if cfg.get('siren'):
        model = SirenSampler(basis, **{k: v for k, v in cfg['siren'].items() if k != 'generator_init'})
    else:
        model = MLPSampler(basis.dim, cfg.get('hidden', cfg.get('hidden_dim')), cfg['depth'],
                           z2=cfg.get('z2', True))
    model.load_state_dict(torch.load(os.path.join(run_dir, f'model_{which}.pt'), map_location='cpu'))
    return model.eval(), which


@torch.no_grad()
def tail_blocks(batches, basis, s_loc):
    """Par bloc : <x^2>, <x^4>, <x^6>, <x^8>, P(|x| > k), x = phi(x)/s_loc sur tous les points."""
    rows = []
    for c in batches:
        phi, _ = theta_to_phi_grid(c.float(), basis)
        x2 = (phi.reshape(-1).double() / s_loc) ** 2
        rows.append([float(x2.mean()), float((x2 ** 2).mean()), float((x2 ** 3).mean()),
                     float((x2 ** 4).mean())] + [float((x2 > k * k).double().mean()) for k in TAIL_K])
    return np.array(rows)


def tail_stats(blocks):
    """Rapports r4, r6, r8 et probabilites : valeur (rapports des moyennes) et erreur jackknife."""
    def ratios(u):
        return np.array([u[1] / u[0] ** 2, u[2] / u[0] ** 3, u[3] / u[0] ** 4] + list(u[4:]))
    nb = len(blocks)
    loo = np.array([ratios((blocks.sum(0) - blocks[i]) / (nb - 1)) for i in range(nb)])
    return ratios(blocks.mean(0)), np.sqrt((nb - 1) / nb * ((loo - loo.mean(0)) ** 2).sum(0))


def cached_blocks(path, s_loc, compute, recompute):
    """Blocs relus dans path s'ils ont ete calcules avec la meme echelle s_loc."""
    if os.path.exists(path) and not recompute:
        data = np.load(path)
        if abs(float(data['s_loc']) - s_loc) <= 1e-12 * s_loc:
            return data['blocks']
        print(f'  {path} : autre echelle s, recalcul')
    blocks = compute()
    np.savez(path, blocks=blocks, s_loc=s_loc)
    return blocks


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--runs', nargs='+', default=[], metavar='NOM=DOSSIER[,DOSSIER...]',
                   help='une methode par argument, une graine par dossier')
    p.add_argument('--hmc_dir', default=None, help='dossier de chaines s*/hmc_configs.npy (hmc_phi4.py)')
    p.add_argument('--hmc_configs', default=None,
                   help='un seul hmc_configs.npy de hmc_scan.py (--hmc_chains chaines concatenees)')
    p.add_argument('--hmc_chains', type=int, default=16)
    p.add_argument('--hmc_blocks_per_chain', type=int, default=10)
    p.add_argument('--n_samples', type=int, default=2_097_152, help='tirages par run')
    p.add_argument('--batch', type=int, default=65536,
                   help='taille des blocs des generateurs (SIREN : --siren_batch)')
    p.add_argument('--siren_batch', type=int, default=8192,
                   help='blocs SIREN (65 536 sur la grille 52^2 occuperaient ~11 Go)')
    p.add_argument('--which', choices=('latest', 'ema'), default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--recompute', action='store_true')
    p.add_argument('--outdir', default='output_mm/local_tails')
    p.add_argument('--space_dim', type=int, default=2)
    p.add_argument('--n_modes', type=int, default=3)
    p.add_argument('--L', type=float, default=6.0)
    p.add_argument('--m2', type=float, default=1.0)
    p.add_argument('--lam', type=float, default=0.5)
    a = p.parse_args()
    if (a.hmc_dir is None) == (a.hmc_configs is None):
        p.error('donner --hmc_dir ou --hmc_configs (exactement un)')
    torch.set_num_threads(a.threads)
    os.makedirs(a.outdir, exist_ok=True)
    basis = FourierBasis(a.n_modes, a.L, a.space_dim)

    # HMC : blocs consecutifs de chaque chaine (erreurs robustes a l'autocorrelation)
    if a.hmc_configs:
        allc = np.load(a.hmc_configs, mmap_mode='r')
        per = len(allc) // a.hmc_chains
        chains = [allc[i * per:(i + 1) * per] for i in range(a.hmc_chains)]
    else:
        chains = sorted(glob.glob(os.path.join(a.hmc_dir, 's*', 'hmc_configs.npy')))
    assert len(chains), 'pas de configurations HMC'
    for ch in chains:
        assert (np.load(ch, mmap_mode='r') if isinstance(ch, str) else ch).shape[1] == basis.dim, \
            f'configurations HMC de dimension differente de D = {basis.dim}'

    def hmc_batches():
        for ch in chains:
            cfg = np.load(ch) if isinstance(ch, str) else np.asarray(ch)
            for blk in np.array_split(cfg, a.hmc_blocks_per_chain):
                yield torch.from_numpy(np.ascontiguousarray(blk))

    # Echelle s = sqrt(<phi^2>_HMC) : premiere passe a s = 1 (colonne <x^2>)
    hmc_raw = cached_blocks(os.path.join(a.outdir, 'tails_hmc_raw.npz'), 1.0,
                            lambda: tail_blocks(hmc_batches(), basis, 1.0), a.recompute)
    s_loc = math.sqrt(hmc_raw[:, 0].mean())
    print(f'D = {basis.dim}, grille {4 * a.n_modes + 1}^{a.space_dim} ; s = sqrt(<phi^2>_HMC) = {s_loc:.6f}')
    hmc = cached_blocks(os.path.join(a.outdir, 'tails_hmc.npz'), s_loc,
                        lambda: tail_blocks(hmc_batches(), basis, s_loc), a.recompute)
    results = {'HMC': dict(zip(('value', 'error'), (x.tolist() for x in tail_stats(hmc))), n_blocks=len(hmc))}

    for spec in a.runs:
        name, dirs = spec.split('=', 1)
        per = []
        for d in dirs.split(','):
            model, which = load_generator(d, basis, a.which)
            b = a.siren_batch if isinstance(model, SirenSampler) else a.batch

            def batches(model=model, b=b):
                torch.manual_seed(a.seed)
                for _ in range(a.n_samples // b):
                    yield model.sample(b)
            tag = os.path.basename(os.path.normpath(d))
            blocks = cached_blocks(os.path.join(a.outdir, f'tails_{name}_{tag}_{which}.npz'), s_loc,
                                   lambda: tail_blocks(batches(), basis, s_loc), a.recompute)
            per.append(tail_stats(blocks))
            print(f'  {name} {tag} ({which}) : {len(blocks)} blocs')
        v = np.array([x[0] for x in per]); e = np.array([x[1] for x in per])
        err = np.sqrt((e ** 2).sum(0)) / len(v)
        if len(v) > 1:
            err = np.maximum(err, v.std(0, ddof=1) / math.sqrt(len(v)))
        results[name] = dict(value=v.mean(0).tolist(), error=err.tolist(), per_seed=v.tolist(),
                             runs=dirs.split(','))

    hv, he = (np.array(results['HMC'][k]) for k in ('value', 'error'))
    for name, r in results.items():
        if name != 'HMC':
            v, e = np.array(r['value']), np.array(r['error'])
            r['deviation_percent'] = (100 * (v / hv - 1)).tolist()
            r['deviation_percent_error'] = (100 * np.hypot(e / hv, v * he / hv ** 2)).tolist()
            r['z'] = ((v - hv) / np.hypot(e, he)).tolist()

    print('Gaussienne : r4 = 3, r6 = 15, r8 = 105')
    print(f"{'':8s}" + ''.join(f'{lab:>22s}' for lab in LABELS))
    print(f"{'HMC':8s}" + ''.join(f'{v:>14.5g} +-{e:.1g}' for v, e in zip(hv, he)))
    for name, r in results.items():
        if name != 'HMC':
            print(f'{name:8s}' + ''.join(f'{d:+9.2f}% ({z:+5.1f})'.rjust(22)
                                         for d, z in zip(r['deviation_percent'], r['z'])))
    out = dict(theory=dict(space_dim=a.space_dim, n_modes=a.n_modes, L=a.L, m2=a.m2, lam=a.lam),
               s_loc=s_loc, labels=LABELS, n_samples=a.n_samples, methods=results)
    with open(os.path.join(a.outdir, 'tails_summary.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(f"-> {os.path.join(a.outdir, 'tails_summary.json')}")


if __name__ == '__main__':
    main()
