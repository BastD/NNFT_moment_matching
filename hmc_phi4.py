"""Chaine HMC de reference pour phi^4, avec propagateurs C_a et distribution de m.
===========================================================================
Meme dynamique que hmc_reference() de moment_matching_phi4.py (HMC sur les
coefficients theta = c, action exacte sur la grille 4N+1, leapfrog, Metropolis),
dont ce script est une copie instrumentee. Il n'en modifie pas la source : son
SHA-256 est verifie par train_fisher_phi4.py --resume.

Ce qui est enregistre en plus de la version d'origine :
  * C_a = <c_a^2> pour chaque mode (propagateurs), avec erreurs par blocs ;
  * la serie complete, une valeur par trajectoire, de
        m     = c_0 / sqrt(V)              (magnetisation, pour p(m))
        phi2  = V^-1 int phi^2             (densite, pour p(m, phi2))
        phi4  = V^-1 int phi^4
    en float32 (12 Mo pour 10^6 trajectoires) : histogrammes, distribution
    jointe, temps d'autocorrelation se font a l'analyse ;
  * des erreurs JACKKNIFE par blocs sur chi2, U4 et U4loc, qui tiennent compte
    de la covariance entre moments (l'original propageait les erreurs sans
    cette covariance) ;
  * le temps d'autocorrelation integre de m^2 et de phi2 (fenetre automatique
    de Sokal), pour verifier que les blocs sont assez longs.

Conventions de U4loc : comme l'original, rapport des moyennes spatiales
1 - <phi^4>/(3 <phi^2>^2), identique a la normalisation point par point
dans la limite de population puisque la cible est invariante par translation.

Sorties dans --outdir :
  hmc_results.json   resume (memes cles que hmc_reference + C_a, jackknife, tau)
  hmc_series.npz     m, phi2, phi4 par trajectoire ; C_a par bloc ; accept
  hmc_configs.npy    configurations c completes toutes les --save_every trajectoires
                     (10^5 x 49 float32 = 20 Mo par defaut) : controle nul de l'audit
  hmc_last.pt        derniere configuration (pour prolonger la chaine)

Usage (une chaine par coeur, CPU) :
  python hmc_phi4.py --seed 0 --outdir output_mm/hmc_v2/s0
  python hmc_phi4.py --seed 1 --outdir output_mm/hmc_v2/s1   (etc.)
Scan en m2 (phase C) : meme commande avec --m2 <valeur>.
"""
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from calibrate_fisher_hartree import load_source


def autocorr_time(x, c=5.0):
    """Temps d'autocorrelation integre, fenetre de Sokal (M >= c tau)."""
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    tau = 2.0 * np.cumsum(acf) - 1.0
    for M in range(1, n):
        if M >= c * tau[M]:
            return float(tau[M])
    return float(tau[-1])


def jackknife(block_means, fn):
    """block_means : (n_blocks, k). fn : moyennes (k,) -> scalaire."""
    b = np.asarray(block_means, dtype=np.float64)
    nb = len(b)
    full = fn(b.mean(0))
    loo = np.array([fn((b.sum(0) - b[i]) / (nb - 1)) for i in range(nb)])
    err = math.sqrt((nb - 1) / nb * ((loo - loo.mean()) ** 2).sum())
    return float(full), err


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--source', default='moment_matching_phi4.py')
    p.add_argument('--n_modes', type=int, default=3)
    p.add_argument('--L', type=float, default=6.0)
    p.add_argument('--space_dim', type=int, default=2)
    p.add_argument('--m2', type=float, default=1.0)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--n_steps', type=int, default=1_000_000)
    p.add_argument('--n_therm', type=int, default=3000)
    p.add_argument('--dt', type=float, default=0.06)
    p.add_argument('--n_lf', type=int, default=20)
    p.add_argument('--n_blocks', type=int, default=50)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--save_every', type=int, default=10,
                   help='Sauve la configuration c complete toutes les k trajectoires '
                        '(hmc_configs.npy, float32) : controle nul de l\'audit du critique. '
                        '0 pour desactiver.')
    p.add_argument('--outdir', required=True)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.outdir, exist_ok=True)
    src, src_path = load_source(a.source)
    sha = hashlib.sha256(open(src_path, 'rb').read()).hexdigest()
    basis = src.FourierBasis(a.n_modes, a.L, a.space_dim)
    dim = basis.dim
    V = a.L ** a.space_dim
    S = lambda t: src.compute_action(t, basis, a.m2, a.lam)

    def grad_S(t):
        t = t.detach().requires_grad_(True)
        g, = torch.autograd.grad(S(t).sum(), t)
        return g

    def step(t):
        # Identique a hmc_reference : leapfrog de n_lf pas, puis Metropolis.
        pm = torch.randn_like(t)
        H0 = S(t).squeeze() + 0.5 * (pm ** 2).sum()
        tn = t.clone()
        pm = pm - 0.5 * a.dt * grad_S(tn)
        for _ in range(a.n_lf - 1):
            tn = tn + a.dt * pm
            pm = pm - a.dt * grad_S(tn)
        tn = tn + a.dt * pm
        pm = pm - 0.5 * a.dt * grad_S(tn)
        H1 = S(tn).squeeze() + 0.5 * (pm ** 2).sum()
        if torch.rand(1).item() < math.exp(min(0.0, float(H0 - H1))):
            return tn, 1
        return t, 0

    t0 = time.time()
    th = torch.randn(1, dim) * 0.3
    for _ in range(a.n_therm):
        th, _ = step(th)

    n = a.n_steps
    m_ser = np.empty(n, np.float32)
    p2_ser = np.empty(n, np.float32)
    p4_ser = np.empty(n, np.float32)
    blen = n // a.n_blocks
    Ca_blk = np.zeros((a.n_blocks, dim))
    Ca_cnt = np.zeros(a.n_blocks)
    acc = 0
    configs = (np.empty((n // a.save_every, dim), np.float32) if a.save_every > 0 else None)
    report = max(1, n // 20)
    for i in range(n):
        th, ok = step(th)
        acc += ok
        c = th[0].detach()
        with torch.no_grad():
            phi, _ = src.theta_to_phi_grid(th.detach(), basis)
        phi = phi.reshape(-1)
        m_ser[i] = float(c[0]) / math.sqrt(V)
        p2_ser[i] = float((phi ** 2).mean())
        p4_ser[i] = float((phi ** 4).mean())
        b = min(i // blen, a.n_blocks - 1)
        Ca_blk[b] += (c.double() ** 2).numpy()
        Ca_cnt[b] += 1
        if configs is not None and (i + 1) % a.save_every == 0 and (i + 1) // a.save_every <= len(configs):
            configs[(i + 1) // a.save_every - 1] = c.numpy()
        if (i + 1) % report == 0:
            el = time.time() - t0
            print(f'  {i + 1}/{n}  acc={acc / (i + 1):.3f}  {el:.0f} s', flush=True)
    Ca_blk /= Ca_cnt[:, None]

    # Moyennes par bloc des moments utilises par les cumulants.
    idx = np.minimum(np.arange(n) // blen, a.n_blocks - 1)
    def bmean(x):
        return np.bincount(idx, weights=x.astype(np.float64)) / np.bincount(idx)
    m64 = m_ser.astype(np.float64)
    B = np.stack([bmean(m64 ** 2), bmean(m64 ** 4), bmean(p2_ser), bmean(p4_ser)], 1)
    chi2, chi2_err = jackknife(B, lambda u: V * u[0])
    U4, U4_err = jackknife(B, lambda u: 1.0 - u[1] / (3.0 * u[0] ** 2))
    U4loc, U4loc_err = jackknife(B, lambda u: 1.0 - u[3] / (3.0 * u[2] ** 2))
    phi2, phi2_err = jackknife(B, lambda u: u[2])
    Ca = Ca_blk.mean(0)
    Ca_err = Ca_blk.std(0, ddof=1) / math.sqrt(a.n_blocks)
    k2 = basis.k2_vec.numpy().astype(np.float64)

    tau_m2 = autocorr_time(m64 ** 2)
    tau_p2 = autocorr_time(p2_ser)
    res = dict(
        chi2=chi2, chi2_err=chi2_err, U4=U4, U4_err=U4_err,
        U4loc=U4loc, U4loc_err=U4loc_err, phi2=phi2, phi2_err=phi2_err,
        acceptance=acc / n,
        C_a=Ca.tolist(), C_a_err=Ca_err.tolist(), k2=k2.tolist(),
        tau_int_m2=tau_m2, tau_int_phi2=tau_p2, block_length=blen,
        abs_m=float(np.abs(m64).mean()),
        errors='jackknife over blocks (chi2, U4, U4loc, phi2); block std for C_a',
        args=vars(a), source_sha256=sha, seconds=time.time() - t0,
    )
    json.dump(res, open(os.path.join(a.outdir, 'hmc_results.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(a.outdir, 'hmc_series.npz'), m=m_ser, phi2=p2_ser,
                        phi4=p4_ser, C_a_blocks=Ca_blk, k2=k2)
    if configs is not None:
        np.save(os.path.join(a.outdir, 'hmc_configs.npy'), configs)
    torch.save(th.detach(), os.path.join(a.outdir, 'hmc_last.pt'))
    print(f"chi2 = {chi2:.5f} +/- {chi2_err:.5f} | U4 = {U4:.5f} +/- {U4_err:.5f} | "
          f"U4loc = {U4loc:.5f} +/- {U4loc_err:.5f} | phi2 = {phi2:.5f} +/- {phi2_err:.5f}")
    print(f"acceptance = {acc / n:.3f} | tau_int(m^2) = {tau_m2:.1f}, tau_int(phi2) = {tau_p2:.1f} "
          f"trajectoires (blocs de {blen}) | {time.time() - t0:.0f} s")
    if blen < 20 * max(tau_m2, tau_p2):
        print('ATTENTION : blocs plus courts que 20 tau_int, erreurs sous-estimees.')


if __name__ == '__main__':
    main()
