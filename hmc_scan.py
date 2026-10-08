"""Scan HMC en m2 pour localiser la transition de phi^4 2D (croisement du cumulant de Binder).
=========================================================================================
Meme theorie et meme action que moment_matching_phi4.py (compute_action, exacte sur la
grille 4N+1), dont la source n'est pas modifiee. Par rapport a hmc_phi4.py :

  * plusieurs chaines independantes en parallele dans un seul batch (--n_chains), pour
    chacune des valeurs de --m2 : le cout d'un batch de 16 chaines est proche de celui
    d'une seule, l'evaluation de l'action etant dominee par le surcout Python/FFT ;
  * acceleration de Fourier : impulsions p_a ~ N(0, M_a) avec M_a = k_a^2 + mu^2, et
    mu^2 = m2_eff de Hartree par defaut. Tous les modes oscillent alors a la meme frequence,
    ce qui reduit le ralentissement critique des modes de bas k. Toute matrice de masse
    positive laisse la loi cible exactement invariante ;
  * longueur de trajectoire fixee (--traj_len, pi/2 par defaut : un quart de periode des
    modes accelerees, ce qui decorrele c_a et c_a^2 en une trajectoire), pas de temps ajuste
    pendant la thermalisation pour atteindre l'acceptance --target_acc, puis fige ; le
    nombre de pas de chaque valeur de m2 est ceil(traj_len/dt). La longueur est tiree
    uniformement dans [0.9, 1.1] traj_len a chaque trajectoire (evite les resonances,
    reste exact) ;
  * renversement global phi -> -phi avec probabilite 1/2 apres chaque trajectoire
    (symetrie exacte de l'action, toujours accepte) : rend l'echantillonnage du signe de m
    ergodique meme quand l'effet tunnel est supprime. Les observables etudiees sont paires.

Le terme de masse est lineaire en m2 : S(c; m2) = S(c; 0) + m2/2 sum_a c_a^2 (base
orthonormee). Toutes les valeurs de --m2 partagent donc un seul appel a compute_action.

Mesures pour chaque m2 (moyennes sur toutes les chaines, erreurs jackknife sur les blocs
chaine x bloc, qui tiennent compte de la covariance entre moments) :
  chi     = V <m^2>,  m = c_0 / sqrt(V)               (susceptibilite, convention du papier)
  U4      = 1 - <m^4> / (3 <m^2>^2)                    (Binder du mode zero ; 0 pour une gaussienne)
  abs_m   = <|m|>
  xi_L    = xi_2nd / L,  xi_2nd^2 = (C(0)/C(k_min) - 1) / k_min^2
            avec C(0) = <c_0^2> et C(k_min) moyenne des <c_a^2> des modes de k^2 minimal
  U4loc, phi2                                          (comme hmc_phi4.py)
  C_a = <c_a^2>                                        (propagateurs)
et le temps d'autocorrelation integre de m^2, |m| et phi2 (fenetre de Sokal, moyenne sur
les chaines).

Sorties dans --outdir, une sous-dossier par m2 (m2_<valeur>) :
  hmc_results.json   meme format de cles que hmc_phi4.py (+ xi_L, abs_m, tau, dt)
  hmc_series.npz     series m (float32), phi2 (float64), phi4 (float32) par chaine,
                     une trajectoire sur --thin : reponderation en m2 a l'analyse,
                     puisque dS/dm2 = V phi2 / 2
  hmc_configs.npy    configurations c toutes les --save_every trajectoires (0 : aucune)

Usage :
  python hmc_scan.py --L 6 --n_modes 3 --m2 -1 -1.5 -2 --outdir output_mm/hmc_scan/L6_N3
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
    if not np.any(x):
        return 0.0
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    tau = 2.0 * np.cumsum(acf) - 1.0
    for M in range(1, n):
        if M >= c * tau[M]:
            return float(tau[M])
    return float(tau[-1])


def hartree_meff_positive(k2, V, m2, lam, prefactor=12.0):
    """Solution positive de m2_eff = m2 + p lam G(m2_eff), G = (1/V) sum_a 1/(k_a^2+m2_eff).

    En volume fini, x - m2 - p lam G(x) croit strictement de -inf (terme 1/(V x) du mode
    zero) a +inf sur x > 0 : la racine positive existe et est unique pour tout m2, y compris
    m2 < 0. La version de moment_matching_phi4.py part de m2_eff = m2 et echoue des que
    m2 <= 0 ; on resout ici par bissection, sans modifier la source.
    """
    k2 = np.asarray(k2, dtype=np.float64)
    f = lambda x: x - m2 - prefactor * lam * (1.0 / (k2 + x)).sum() / V
    lo, hi = 1e-12, max(1.0, abs(m2)) + prefactor * lam * len(k2) / V + 1.0
    assert f(lo) < 0 < f(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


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
    p.add_argument('--m2', type=float, nargs='+', required=True)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--n_chains', type=int, default=16, help='chaines independantes par valeur de m2')
    p.add_argument('--n_steps', type=int, default=200_000, help='trajectoires mesurees par chaine')
    p.add_argument('--n_therm', type=int, default=5000)
    p.add_argument('--dt', type=float, default=0.3, help='pas initial (ajuste pendant la thermalisation)')
    p.add_argument('--traj_len', type=float, default=math.pi / 2, help='longueur d\'une trajectoire')
    p.add_argument('--target_acc', type=float, default=0.8)
    p.add_argument('--mu2', type=float, default=None,
                   help='masse de l\'acceleration de Fourier (defaut : m2_eff de Hartree pour chaque m2) ; '
                        '0 et --no_fourier pour retrouver la dynamique de hmc_phi4.py')
    p.add_argument('--mu2_min', type=float, default=0.25,
                   help='plancher de mu2 : pres de la transition, m2_eff de Hartree tend vers 0 alors que '
                        'la courbure reelle du mode zero ne s\'annule pas')
    p.add_argument('--no_fourier', action='store_true', help='M_a = 1 (pas d\'acceleration de Fourier)')
    p.add_argument('--no_flip', action='store_true', help='pas de renversement global phi -> -phi')
    p.add_argument('--n_blocks', type=int, default=20, help='blocs par chaine pour le jackknife')
    p.add_argument('--thin', type=int, default=5, help='une trajectoire sur thin dans hmc_series.npz')
    p.add_argument('--save_every', type=int, default=0,
                   help='sauve les configurations toutes les k trajectoires (chaine 0 a n_chains-1)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--outdir', required=True)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    src, src_path = load_source(a.source)
    sha = hashlib.sha256(open(src_path, 'rb').read()).hexdigest()
    basis = src.FourierBasis(a.n_modes, a.L, a.space_dim)
    D = basis.dim
    V = a.L ** a.space_dim
    k2 = basis.k2_vec.float()
    n_m2, nc = len(a.m2), a.n_chains
    B = n_m2 * nc                                             # chaines au total
    m2_vec = torch.tensor(a.m2, dtype=torch.float32).repeat_interleave(nc)   # (B,)

    # Matrice de masse diagonale (acceleration de Fourier), une par chaine
    meff = [hartree_meff_positive(basis.k2_vec.double().numpy(), V, m2, a.lam) for m2 in a.m2]
    if a.no_fourier:
        M = torch.ones(B, D)
    else:
        mu2 = torch.tensor([a.mu2 if a.mu2 is not None else max(me, a.mu2_min) for me in meff],
                           dtype=torch.float32).repeat_interleave(nc)
        assert bool((mu2 > 0).all()), 'mu2 doit etre strictement positif'
        M = k2.unsqueeze(0) + mu2.unsqueeze(1)
    sqrtM = M.sqrt()

    def action(t):
        # S(c; m2) = S(c; 0) + m2/2 sum c^2, un seul appel a l'action de la source
        return src.compute_action(t, basis, 0.0, a.lam) + 0.5 * m2_vec * (t ** 2).sum(1)

    def grad_S(t):
        t = t.detach().requires_grad_(True)
        g, = torch.autograd.grad(action(t).sum(), t)
        return g

    dt = torch.full((B,), a.dt)                               # pas vise par chaine (ajuste par valeur de m2)

    def trajectory(t):
        """Une trajectoire HMC par chaine ; renvoie (nouvel etat, acceptations (B,)).

        Chaque chaine fait n_c = ceil(traj_len/dt) pas de longueur h = traj_len'/n_c. Les
        chaines qui ont moins de pas que le maximum du batch font des pas nuls (identite)
        pour les pas en trop : le batch reste commun sans changer la dynamique.
        """
        length = a.traj_len * (0.9 + 0.2 * torch.rand(B))      # longueur tiree dans [0.9, 1.1] traj_len
        n_c = torch.ceil(a.traj_len / dt).clamp(min=1)
        h = (length / n_c).unsqueeze(1)
        n_max = int(n_c.max())
        pm = torch.randn(B, D) * sqrtM
        H0 = action(t) + 0.5 * (pm ** 2 / M).sum(1)
        tn = t.clone()
        pm = pm - 0.5 * h * grad_S(tn)
        for k in range(n_max - 1):
            hk = h * (k < n_c - 1).float().unsqueeze(1)
            tn = tn + hk * pm / M
            pm = pm - hk * grad_S(tn)
        tn = tn + h * pm / M
        pm = pm - 0.5 * h * grad_S(tn)
        H1 = action(tn) + 0.5 * (pm ** 2 / M).sum(1)
        dH = (H1 - H0).double()
        acc = torch.rand(B, dtype=torch.float64) < torch.exp(torch.clamp(-dH, max=0.0))
        acc = acc & torch.isfinite(dH)
        t = torch.where(acc.unsqueeze(1), tn, t).detach()
        if not a.no_flip:
            flip = torch.rand(B) < 0.5
            t = torch.where(flip.unsqueeze(1), -t, t)
        return t, acc

    t0 = time.time()
    # Depart desordonne autour de Hartree
    th = torch.randn(B, D) / torch.sqrt(k2.unsqueeze(0) + torch.tensor(
        meff, dtype=torch.float32).repeat_interleave(nc).unsqueeze(1))
    # Thermalisation : ajustement de dt par valeur de m2 pendant les 3/4 premiers, puis fige
    window, acc_w = 100, torch.zeros(B)
    n_adapt = (3 * a.n_therm) // 4
    for i in range(a.n_therm):
        th, acc = trajectory(th)
        acc_w += acc.float()
        if (i + 1) % window == 0:
            if i < n_adapt:
                rate = acc_w.view(n_m2, nc).mean(1) / window                # par valeur de m2
                fac = torch.exp(0.7 * (rate - a.target_acc)).repeat_interleave(nc)
                dt = (dt * fac).clamp(1e-3, a.traj_len)
            acc_w.zero_()
    dt_final = (a.traj_len / torch.ceil(a.traj_len / dt)).view(n_m2, nc)[:, 0].tolist()
    print(f'thermalisation : {a.n_therm} trajectoires, {time.time() - t0:.0f} s ; dt = '
          + ', '.join(f'{x:.3f}' for x in dt_final), flush=True)

    n = a.n_steps
    blen = n // a.n_blocks
    n_keep = n // a.thin
    m_ser = np.empty((B, n), np.float64)
    p2_ser = np.empty((B, n), np.float64)
    p4_ser = np.empty((B, n), np.float64)
    Ca_blk = np.zeros((B, a.n_blocks, D))
    acc_tot = torch.zeros(B)
    n_cfg = n // a.save_every if a.save_every > 0 else 0
    configs = np.empty((B, n_cfg, D), np.float32) if n_cfg else None
    report = max(1, n // 20)
    for i in range(n):
        th, acc = trajectory(th)
        acc_tot += acc.float()
        with torch.no_grad():
            phi, _ = src.theta_to_phi_grid(th, basis)
        phi = phi.reshape(B, -1).double()
        c = th.double()
        m_ser[:, i] = (c[:, 0] / math.sqrt(V)).numpy()
        p2_ser[:, i] = (phi ** 2).mean(1).numpy()
        p4_ser[:, i] = (phi ** 4).mean(1).numpy()
        Ca_blk[:, min(i // blen, a.n_blocks - 1)] += (c ** 2).numpy()
        if n_cfg and (i + 1) % a.save_every == 0 and (i + 1) // a.save_every <= n_cfg:
            configs[:, (i + 1) // a.save_every - 1] = th.numpy()
        if (i + 1) % report == 0:
            r = (acc_tot / (i + 1)).view(n_m2, nc).mean(1)
            print(f'  {i + 1}/{n}  acc = ' + ', '.join(f'{x:.2f}' for x in r.tolist())
                  + f'  {time.time() - t0:.0f} s', flush=True)
    counts = np.full(a.n_blocks, blen, dtype=np.float64)
    counts[-1] += n - blen * a.n_blocks
    Ca_blk /= counts[None, :, None]

    # Modes de k^2 minimal non nul (longueur de correlation de second moment)
    k2_np = basis.k2_vec.double().numpy()
    kmin2 = k2_np[k2_np > 1e-9].min()
    kmin_modes = np.where(np.abs(k2_np - kmin2) < 1e-9)[0]
    idx = np.minimum(np.arange(n) // blen, a.n_blocks - 1)

    def bmean(x):
        return np.bincount(idx, weights=x) / np.bincount(idx)

    for j, m2 in enumerate(a.m2):
        ch = slice(j * nc, (j + 1) * nc)
        # Blocs (chaine, bloc) -> moments : m^2, m^4, |m|, phi2, phi4, C_0, C_kmin
        rows = []
        for b in range(j * nc, (j + 1) * nc):
            mb = m_ser[b]
            cols = [bmean(mb ** 2), bmean(mb ** 4), bmean(np.abs(mb)), bmean(p2_ser[b]), bmean(p4_ser[b]),
                    Ca_blk[b, :, 0], Ca_blk[b][:, kmin_modes].mean(1)]
            rows.append(np.stack(cols, 1))
        Bm = np.concatenate(rows, 0)
        chi, chi_err = jackknife(Bm, lambda u: V * u[0])
        U4, U4_err = jackknife(Bm, lambda u: 1.0 - u[1] / (3.0 * u[0] ** 2))
        absm, absm_err = jackknife(Bm, lambda u: u[2])
        U4loc, U4loc_err = jackknife(Bm, lambda u: 1.0 - u[4] / (3.0 * u[3] ** 2))
        phi2, phi2_err = jackknife(Bm, lambda u: u[3])
        xi_L, xi_L_err = jackknife(
            Bm, lambda u: math.sqrt(max(u[5] / u[6] - 1.0, 0.0) / kmin2) / a.L)
        Ca_all = Ca_blk[ch].reshape(-1, D)
        Ca = Ca_all.mean(0)
        Ca_err = Ca_all.std(0, ddof=1) / math.sqrt(len(Ca_all))
        taus = {name: float(np.mean([autocorr_time(s) for s in series]))
                for name, series in (('m2', m_ser[ch] ** 2), ('abs_m', np.abs(m_ser[ch])),
                                     ('phi2', p2_ser[ch]))}
        acc_rate = float((acc_tot[ch] / n).mean())
        res = dict(
            m2=m2, lam=a.lam, L=a.L, n_modes=a.n_modes, dim=D, V=V,
            chi2=chi, chi2_err=chi_err, U4=U4, U4_err=U4_err, abs_m=absm, abs_m_err=absm_err,
            xi_L=xi_L, xi_L_err=xi_L_err, U4loc=U4loc, U4loc_err=U4loc_err, phi2=phi2, phi2_err=phi2_err,
            acceptance=acc_rate, dt=dt_final[j], m2_eff_hartree=meff[j],
            C_a=Ca.tolist(), C_a_err=Ca_err.tolist(), k2=k2_np.tolist(),
            tau_int_m2=taus['m2'], tau_int_abs_m=taus['abs_m'], tau_int_phi2=taus['phi2'],
            n_chains=nc, block_length=blen, n_blocks_total=len(Bm),
            errors='jackknife over (chain, block) pairs; C_a: std over (chain, block) / sqrt(n)',
            args=vars(a), source_sha256=sha, seconds=time.time() - t0,
        )
        out = os.path.join(a.outdir, f'm2_{m2:+.4f}')
        os.makedirs(out, exist_ok=True)
        json.dump(res, open(os.path.join(out, 'hmc_results.json'), 'w'), indent=1)
        np.savez_compressed(os.path.join(out, 'hmc_series.npz'),
                            m=m_ser[ch, ::a.thin].astype(np.float32), phi2=p2_ser[ch, ::a.thin],
                            phi4=p4_ser[ch, ::a.thin].astype(np.float32), thin=a.thin,
                            C_a_blocks=Ca_blk[ch], k2=k2_np)
        if configs is not None:
            np.save(os.path.join(out, 'hmc_configs.npy'), configs[ch].reshape(-1, D))
        warn = '  ATTENTION : blocs < 20 tau_int' if blen < 20 * max(taus.values()) else ''
        print(f'm2 = {m2:+.3f} | U4 = {U4:.4f}({U4_err:.4f}) xi/L = {xi_L:.4f}({xi_L_err:.4f}) '
              f'chi = {chi:.3f}({chi_err:.3f}) |m| = {absm:.4f} | acc = {acc_rate:.2f} dt = {dt_final[j]:.3f} '
              f'| tau(m2, |m|, phi2) = {taus["m2"]:.1f}, {taus["abs_m"]:.1f}, {taus["phi2"]:.1f}{warn}',
              flush=True)
    print(f'total : {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
