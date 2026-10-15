"""Les identites des sondes fixes (R2, R4, R6) sont-elles satisfaites sur des tirages frais ?
==========================================================================================
Les runs a sondes fixes minimisent ||R2||^2 + ||R4||^2 + ||R6||^2 (sd_residuals de
moment_matching_phi4.py, R1 omis sous Z2). On reevalue ces trois matrices 49 x 49 sur des
tirages independants du generateur final, par blocs, et sur des configurations HMC comme
controle nul. Pour chaque matrice : la norme carree non biaisee sum(R^2 - err^2) (la valeur
de population de la perte), rms(z), max|z|, le nombre d'entrees a |z| > 5 et la taille
d'effet maximale |R|/std(A) par echantillon. R est lineaire dans les moyennes du batch, donc
la moyenne des residus par bloc est le residu de l'ensemble.

sigma = sigma_H (Hartree, racine positive par bissection si m2 <= 0) et n3 = cubic_probe_scale,
comme dans les runs. Usage :
  python check_fixed_probes.py --m2=-1.9 --hmc output_mm/hmc_critical/L6_N3/m2_-1.9000/hmc_configs.npy \
      --hmc_chains 32 --runs SD=dir1,dir2 FNS=dir3 --out output_mm/fixed_probes_critical.json
Memoire : ~1 Go avec --batch 8192 (grille 13^2) ; une SIREN projette sur 52^2 : garder 8192.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moment_matching_phi4 as source  # noqa: E402
from calibrate_fisher_hartree import positive_hartree_meff  # noqa: E402
from probe_sd_residuals import load_generator  # noqa: E402

KEYS = ('R2', 'R4', 'R6')


def hartree_sigma(basis, m2, lam):
    k2 = basis.k2_vec.cpu()
    V = basis.L ** basis.space_dim
    meff, ok = source.hartree_meff(k2, V, m2, lam)
    if not ok or not math.isfinite(meff) or meff <= 0:
        meff = positive_hartree_meff(k2, V, m2, lam)
    return (basis.k2_vec + meff).rsqrt(), float(meff)


def block_residuals(theta, basis, m2, lam, sigma, eye, n3):
    theta = theta.float().requires_grad_(True)
    Pi, D, T, P2x = source.field_probes(theta, basis, m2, lam, want_cubic=True, create_graph=False)
    _, R2, R4, R6 = source.sd_residuals(Pi.detach(), D.detach(), sigma, eye, want_quartic=True,
                                        T=T.detach(), phi2_proj=P2x.detach(), cubic_scale=n3, basis=basis)
    return np.concatenate([R.detach().double().reshape(-1).numpy() for R in (R2, R4, R6)])


def summarize(blocks, batch):
    """blocks : (n_blocs, 3 dim^2). Statistiques par matrice."""
    nb = len(blocks)
    R = blocks.mean(0)
    err = blocks.std(0, ddof=1) / math.sqrt(nb)
    z = R / err
    std_A = err * math.sqrt(nb * batch)          # ecart-type par echantillon
    n = blocks.shape[1] // 3
    out = {}
    for i, k in enumerate(KEYS):
        s = slice(i * n, (i + 1) * n)
        out[k] = dict(norm2=float((R[s] ** 2 - err[s] ** 2).sum()), norm2_noise=float((err[s] ** 2).sum()),
                      rms_z=float(np.sqrt(np.mean(z[s] ** 2))), max_z=float(np.abs(z[s]).max()),
                      n_z5=int((np.abs(z[s]) > 5).sum()), max_effect=float(np.abs(R[s] / std_A[s]).max()))
    return out, R, err


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--m2', type=float, default=1.0)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--L', type=float, default=6.0)
    p.add_argument('--n_modes', type=int, default=3)
    p.add_argument('--runs', nargs='*', default=[], metavar='NOM=DOSSIER[,DOSSIER...]')
    p.add_argument('--hmc', default=None, help='hmc_configs.npy (chaines concatenees), ou f1,f2,... (une chaine par fichier)')
    p.add_argument('--hmc_chains', type=int, default=10, help='nombre de chaines dans --hmc')
    p.add_argument('--hmc_blocks_per_chain', type=int, default=10)
    p.add_argument('--n_samples', type=int, default=1_048_576)
    p.add_argument('--batch', type=int, default=8192)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    basis = source.FourierBasis(space_dim=2, n_modes=a.n_modes, L=a.L)
    sigma, meff = hartree_sigma(basis, a.m2, a.lam)
    n3 = source.cubic_probe_scale(basis, sigma, a.m2, a.lam, n_samples=65536)
    eye = torch.eye(basis.dim)
    print(f'm2 = {a.m2}, lam = {a.lam}, L = {a.L}, N = {a.n_modes} ; m2_eff Hartree = {meff:.4f}')

    results = {}

    def report(name, blocks, batch):
        stats, R, err = summarize(blocks, batch)
        results[name] = dict(stats=stats, n_blocks=len(blocks), batch=batch)
        print(f'{name:28s}' + ''.join(
            f"  {k}: |R|^2={s['norm2']:9.2e} (bruit {s['norm2_noise']:.1e}) rms z={s['rms_z']:5.2f} "
            f"max|z|={s['max_z']:5.1f} n5={s['n_z5']:4d} eff={s['max_effect']:.4f}" for k, s in stats.items()), flush=True)
        return R, err

    if a.hmc:
        # Un fichier contenant --hmc_chains chaines, ou plusieurs fichiers d'une chaine chacun
        files = a.hmc.split(',')
        chains = []
        for fn in files:
            cfg = np.load(fn, mmap_mode='r')
            nc = a.hmc_chains if len(files) == 1 else 1
            per = len(cfg) // nc
            chains += [cfg[c * per:(c + 1) * per] for c in range(nc)]
        blocks = []
        for ch in chains:
            for blk in np.array_split(np.arange(len(ch)), a.hmc_blocks_per_chain):
                blocks.append(block_residuals(torch.from_numpy(np.asarray(ch[blk])), basis, a.m2, a.lam,
                                              sigma, eye, n3))
        report('HMC', np.array(blocks), len(chains[0]) // a.hmc_blocks_per_chain)

    for spec in a.runs:
        name, dirs = spec.split('=', 1)
        combined = []
        for d in dirs.split(','):
            t0 = time.time()
            model = load_generator(None, d, basis)
            torch.manual_seed(12345)
            blocks = []
            for _ in range(a.n_samples // a.batch):
                with torch.no_grad():
                    th = model.sample(a.batch)
                blocks.append(block_residuals(th, basis, a.m2, a.lam, sigma, eye, n3))
            blocks = np.array(blocks)
            R, err = report(f'{name}/{os.path.basename(d.rstrip("/"))}', blocks, a.batch)
            combined.append((R, err))
            print(f'   ({time.time() - t0:.0f} s)', flush=True)
        if len(combined) > 1:
            # Graines regroupees : moyenne des residus, erreur = max(dispersion / sqrt(n), stat)
            Rs = np.array([c[0] for c in combined]); Es = np.array([c[1] for c in combined])
            R = Rs.mean(0)
            err = np.maximum(Rs.std(0, ddof=1) / math.sqrt(len(Rs)), np.sqrt((Es ** 2).sum(0)) / len(Rs))
            n = len(R) // 3
            stats = {k: dict(norm2=float((R[i*n:(i+1)*n] ** 2 - err[i*n:(i+1)*n] ** 2).sum()),
                             rms_z=float(np.sqrt(np.mean((R[i*n:(i+1)*n] / err[i*n:(i+1)*n]) ** 2))),
                             max_z=float(np.abs(R[i*n:(i+1)*n] / err[i*n:(i+1)*n]).max()))
                     for i, k in enumerate(KEYS)}
            results[f'{name} (combined)'] = dict(stats=stats, n_seeds=len(Rs))
            print(f'{name + " (graines)":28s}' + ''.join(
                f"  {k}: |R|^2={s['norm2']:9.2e} rms z={s['rms_z']:5.2f} max|z|={s['max_z']:5.1f}"
                for k, s in stats.items()), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(dict(theory=dict(m2=a.m2, lam=a.lam, L=a.L, n_modes=a.n_modes, m2_eff_hartree=meff),
                       n_samples=a.n_samples, results=results), f, indent=1)
    print(f'-> {a.out}')


if __name__ == '__main__':
    main()
