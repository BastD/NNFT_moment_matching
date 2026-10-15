"""Quelles identites de Schwinger-Dyson les generateurs violent-ils ? Catalogue de sondes.
==========================================================================================
Pour une direction h et une observable O(c), l'identite SD exacte de la theorie regularisee
s'ecrit
    R_h[O] = < O (h . grad_c S) - h . grad_c O > = 0,
avec S l'action de moment_matching_phi4.py (exacte sur la grille 4N+1) et c les coefficients
dans la base orthonormee e_a. On l'evalue sur les tirages de chaque generateur, et sur les
configurations HMC comme controle nul, pour un catalogue de sondes bien plus large que celles
de la perte SD (moments d'ordre 2 et cubiques) :

  Familles locales, h = P_Lambda delta_y (sonde ponctuelle projetee), moyennees sur y :
    L1, L3, L5, L7 : O = phi(y+r)^n
        T1 = < phi(y+r)^n g(y) >,  T2 = n K(r) < phi^(n-1) >
    B12 : O = phi(y) phi(y+r)^2
        T1 = < phi(y) phi(y+r)^2 g(y) >,  T2 = K(0) <phi^2> + 2 K(r) < phi(y) phi(y+r) >
    B21 : O = phi(y)^2 phi(y+r)
        T1 = < phi(y)^2 phi(y+r) g(y) >,  T2 = 2 K(0) < phi(y) phi(y+r) > + K(r) <phi^2>
  avec g(x) = sum_a e_a(x) dS/dc_a la derivee fonctionnelle projetee et K(r) = sum_a e_a(0) e_a(r)
  le noyau du projecteur P_Lambda. Les separations r de la grille sont regroupees par classes
  de symetrie du carre (|dx|, |dy| periodiques, ordonnes) : 28 classes pour N = 3.
  Familles en modes, h = e_a, regroupees par couches de k^2 :
    M1, M3, M5 : O = c_a^n          T1 = < c_a^n dS/dc_a >,      T2 = n < c_a^(n-1) >
    Ma00       : O = c_a c_0^2 (a!=0), h = e_a :  T1 = < c_a c_0^2 dS/dc_a >,  T2 = < c_0^2 >
    M0aa       : O = c_0 c_a^2 (a!=0), h = e_0 :  T1 = < c_0 c_a^2 dS/dc_0 >,  T2 = < c_a^2 >

Toutes les sondes sont impaires sous phi -> -phi (les paires sont trivialement nulles pour des
generateurs Z2-symetriques). Pour chaque sonde : R = T1 - T2, son erreur (dispersion entre blocs
de tirages / sqrt(n_blocs) ; blocs consecutifs de chaque chaine pour HMC), z = R / erreur, la
violation relative R / T2 et la taille d'effet R / std(A) par echantillon. On regroupe ensuite
les graines : moyenne de R, erreur = max(dispersion entre graines / sqrt(n), erreur stat).

L'action et son gradient sont recalcules ici en float64 (le gradient analytique est verifie
contre l'autograd de compute_action) : l'action de la source passe par des FFT en complex64.

Sorties dans --outdir : probes_<methode>_s<graine>.npz (moyennes par bloc), probe_summary.json
(par methode et par sonde), et un resume imprime des sondes les plus violees.

Usage :
  python probe_sd_residuals.py --n_samples 4194304 --outdir output_mm/probe_residuals
Les blocs de chaque (methode, graine) deja calcules dans --outdir sont relus au lieu d'etre
recalcules (--recompute pour forcer) : on peut lancer chaque (methode, graine) dans un processus
separe, puis une derniere fois sur tout pour le resume (voir run_probe_residuals.sh).
Memoire : ~1 Go par processus avec --batch 16384.
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import zlib

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moment_matching_phi4 import FourierBasis, MLPSampler  # noqa: E402
from probes import Probes  # noqa: E402  (le catalogue de sondes lui-meme)
from siren_sampler import SirenSampler  # noqa: E402

THEORY = dict(space_dim=2, n_modes=3, L=6.0, m2=1.0, lam=0.5)
RAVEN = 'output_mm/raven'
PATTERNS = {
    'SD':    'SD_B_65536_s{}',
    'FNS':   'FNS_COSNET_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s{}',
    'SIREN': 'FNS_SIREN_sw_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1_s{}',
}
WHICH = {'SD': 'latest', 'FNS': 'ema', 'SIREN': 'ema'}     # generateurs du papier


def load_generator(method, run_dir, basis):
    """Generateur d'un run. Methode connue : poids du papier (WHICH). Run quelconque
    (--runs) : SIREN si la config en decrit une, EMA si model_ema.pt existe."""
    cfg = json.load(open(os.path.join(run_dir, 'model_latest_config.json')))
    if method not in WHICH:
        method = 'SIREN' if cfg.get('siren') else 'MLP'
        which = 'ema' if os.path.exists(os.path.join(run_dir, 'model_ema.pt')) else 'latest'
    else:
        which = WHICH[method]
    if method == 'SIREN':
        kwargs = {k: v for k, v in cfg['siren'].items() if k != 'generator_init'}
        model = SirenSampler(basis, **kwargs)
    else:
        model = MLPSampler(basis.dim, cfg.get('hidden', cfg.get('hidden_dim')), cfg['depth'],
                           z2=cfg.get('z2', True))
    state = torch.load(os.path.join(run_dir, f'model_{which}.pt'), map_location='cpu')
    model.load_state_dict(state)
    return model.eval()


def accumulate(probes, batches):
    """Moyennes par bloc de A = T1 - T2, A^2, T1, T2 ; un bloc par element de `batches`."""
    out = {k: [] for k in ('A', 'A2', 'T1', 'T2')}
    for c in batches:
        T1, T2 = probes.evaluate(c)
        A = T1 - T2
        out['A'].append(A.mean(0).numpy())
        out['A2'].append((A ** 2).mean(0).numpy())
        out['T1'].append(T1.mean(0).numpy())
        out['T2'].append(T2.mean(0).numpy())
    return {k: np.array(v) for k, v in out.items()}


def summarize(blocks):
    nb = len(blocks['A'])
    R = blocks['A'].mean(0)
    err = blocks['A'].std(0, ddof=1) / math.sqrt(nb)
    T2 = blocks['T2'].mean(0)
    std_A = np.sqrt(np.maximum(blocks['A2'].mean(0) - R ** 2, 0))
    return dict(R=R, err=err, z=R / err, T1=blocks['T1'].mean(0), T2=T2,
                rel=np.where(np.abs(T2) > 1e-12, R / np.where(np.abs(T2) > 1e-12, T2, 1), np.nan),
                effect=R / std_A, std_A=std_A)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--methods', nargs='*', default=['HMC', 'SD', 'FNS', 'SIREN'])
    p.add_argument('--runs', nargs='+', default=[], metavar='NOM=DOSSIER[,DOSSIER...]',
                   help='runs quelconques, une graine par dossier (ex. SDX=out/a_s0,out/a_s1) ; '
                        'traites comme des methodes supplementaires')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--n_samples', type=int, default=1_000_000)
    p.add_argument('--batch', type=int, default=16384)
    p.add_argument('--hmc_dir', default='output_mm/hmc_v2')
    p.add_argument('--raven_dir', default=RAVEN, help='dossier des runs SD / FNS / SIREN')
    p.add_argument('--recompute', action='store_true', help='ignore les blocs deja calcules')
    p.add_argument('--hmc_blocks_per_chain', type=int, default=10)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--outdir', default='output_mm/probe_residuals')
    p.add_argument('--top', type=int, default=15)
    p.add_argument('--m2', type=float, default=THEORY['m2'])
    p.add_argument('--lam', type=float, default=THEORY['lam'])
    p.add_argument('--L', type=float, default=THEORY['L'])
    p.add_argument('--n_modes', type=int, default=THEORY['n_modes'])
    p.add_argument('--hmc_configs', default=None,
                   help='un seul hmc_configs.npy de hmc_scan.py (--hmc_chains chaines concatenees), '
                        'au lieu de --hmc_dir/s*/hmc_configs.npy')
    p.add_argument('--hmc_chains', type=int, default=16)
    a = p.parse_args()
    THEORY.update(m2=a.m2, lam=a.lam, L=a.L, n_modes=a.n_modes)
    torch.set_num_threads(a.threads)
    os.makedirs(a.outdir, exist_ok=True)

    basis = FourierBasis(THEORY['n_modes'], THEORY['L'], THEORY['space_dim'])
    probes = Probes(basis, THEORY['m2'], THEORY['lam'])
    print(f'{len(probes.names)} sondes ; erreur de Gram {probes.gram_err:.1e} ; '
          f'gradient analytique vs autograd (float32) : {probes.check_gradient():.1e}', flush=True)

    extra = {}
    for item in a.runs:
        name, dirs = item.split('=', 1)
        extra[name] = dirs.split(',')
    per_method = {}
    for method in list(a.methods) + list(extra):
        runs = {}
        if method == 'HMC':
            if a.hmc_configs:
                allc = np.load(a.hmc_configs, mmap_mode='r')
                per = len(allc) // a.hmc_chains
                chains = [allc[i * per:(i + 1) * per] for i in range(a.hmc_chains)]
            else:
                chains = sorted(glob.glob(os.path.join(a.hmc_dir, 's*', 'hmc_configs.npy')))
            assert len(chains), f'pas de configurations HMC dans {a.hmc_dir}'

            def hmc_batches():
                # Blocs consecutifs de chaque chaine : erreurs robustes a l'autocorrelation
                for f in chains:
                    cfg = np.load(f) if isinstance(f, str) else np.asarray(f)
                    for blk in np.array_split(cfg, a.hmc_blocks_per_chain):
                        yield torch.from_numpy(blk.astype(np.float64))
            runs['all'] = hmc_batches
        elif method in extra:
            for d in extra[method]:                     # cle = nom du dossier (cache unique)
                runs[os.path.basename(os.path.normpath(d))] = d
        else:
            for seed in a.seeds:
                d = os.path.join(a.raven_dir, PATTERNS[method].format(seed))
                if os.path.exists(os.path.join(d, 'model_latest_config.json')):
                    runs[seed] = d
        per_seed = []
        for seed, src in runs.items():
            t0 = time.time()
            cache = os.path.join(a.outdir, f'probes_{method}_s{seed}.npz')
            if os.path.exists(cache) and not a.recompute:
                with np.load(cache) as f:
                    blocks = {k: f[k] for k in f.files}
                assert blocks['A'].shape[1] == len(probes.names), f'{cache} : autre catalogue de sondes'
            elif method == 'HMC':
                blocks = accumulate(probes, src())
            else:
                model = load_generator(method, src, basis)
                # graine des tirages : numero de graine, ou nom du dossier pour --runs
                torch.manual_seed(1000 + seed if isinstance(seed, int)
                                  else zlib.crc32(seed.encode()) % 2 ** 31)

                def gen_batches():
                    with torch.no_grad():
                        for _ in range(a.n_samples // a.batch):
                            yield model.sample(a.batch).detach()
                blocks = accumulate(probes, gen_batches())
            if not os.path.exists(cache) or a.recompute:
                np.savez_compressed(cache, **blocks)
            s = summarize(blocks)
            per_seed.append(s)
            worst = np.argsort(-np.abs(s['z']))[:3]
            print(f'{method:5s} s{seed} : {len(blocks["A"])} blocs, {time.time() - t0:.0f} s ; |z| max '
                  + ', '.join(f'{probes.names[i]} {s["z"][i]:+.1f}' for i in worst), flush=True)
        if not per_seed:
            print(f'{method} : aucun run trouve, ignore', flush=True)
            continue
        # Combinaison des graines
        R = np.array([s['R'] for s in per_seed])
        E = np.array([s['err'] for s in per_seed])
        n = len(R)
        Rm = R.mean(0)
        err = np.sqrt((E ** 2).sum(0)) / n
        if n > 1:
            err = np.maximum(err, R.std(0, ddof=1) / math.sqrt(n))
        T2 = np.mean([s['T2'] for s in per_seed], 0)
        per_method[method] = dict(
            n_runs=n, R=Rm, err=err, z=Rm / err,
            rel=np.where(np.abs(T2) > 1e-12, Rm / np.where(np.abs(T2) > 1e-12, T2, 1), np.nan),
            effect=Rm / np.mean([s['std_A'] for s in per_seed], 0), T2=T2,
            z_per_seed=np.array([s['z'] for s in per_seed]))

    # Resume : sondes les plus violees par methode, avec la valeur HMC en regard
    json.dump(dict(names=probes.names, theory=THEORY, n_samples=a.n_samples,
                   methods={m: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
                            for m, r in per_method.items()}),
              open(os.path.join(a.outdir, 'probe_summary.json'), 'w'))
    if 'HMC' in per_method:
        zh = per_method['HMC']['z']
        print(f'\nControle nul HMC : |z| max = {np.abs(zh).max():.1f}, rms(z) = {np.sqrt(np.mean(zh ** 2)):.2f}, '
              f'{(np.abs(zh) > 3).sum()} sondes a |z| > 3 sur {len(zh)}')
    for m, r in per_method.items():
        if m == 'HMC':
            continue
        print(f'\n=== {m} ({r["n_runs"]} graines) : rms(z) = {np.sqrt(np.mean(r["z"] ** 2)):.1f}, '
              f'{(np.abs(r["z"]) > 5).sum()} sondes a |z| > 5')
        fams = sorted({nm.split()[0] for nm in probes.names}, key=lambda f: probes.names.index(
            next(x for x in probes.names if x.split()[0] == f)))
        print('  par famille, |z| max (rel. a cette sonde) : ' + ' ; '.join(
            f'{f} {max(abs(r["z"][i]) for i, x in enumerate(probes.names) if x.split()[0] == f):.0f}'
            for f in fams))
        print(f'  {"sonde":20s} {"z":>7s} {"R/T2":>9s} {"effet":>8s} {"z HMC":>7s}')
        for i in np.argsort(-np.abs(r['z']))[:a.top]:
            zh_i = per_method['HMC']['z'][i] if 'HMC' in per_method else float('nan')
            print(f'  {probes.names[i]:20s} {r["z"][i]:+7.1f} {100 * r["rel"][i]:+8.2f}% '
                  f'{r["effect"][i]:+8.4f} {zh_i:+7.1f}')


if __name__ == '__main__':
    main()
