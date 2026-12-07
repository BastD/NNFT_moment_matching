#!/usr/bin/env python3
"""Repondération exacte d'un generateur SIREN par sa densite, apres entrainement.

    eps ~ N(0, I_D),  c = G(eps)  (SANS le signe Z2),  D = latent = dim
    log q_G(c) = log N(eps) - log |det dc/deps|     (si G est injective)
    log w      = -S(c) - log q_G(c)                 (a une constante pres)
    <O>_p      = sum w O / sum w

La proposition est q_G (generateur non symetrise) et non q_Z2(c) = [q_G(c) + q_G(-c)] / 2 :
S et les observables mesurees sont paires, et l'echantillonnage d'importance n'exige que
q_G > 0 la ou p > 0. Si G ne couvre qu'un signe de c0, la cible est restreinte a ce
demi-espace (meme moyenne pour les observables paires) : voir --half.

Diagnostics sans reference : ESS / N, plus grand poids normalise, Var(log w) / 2 (~ KL pour
de petits ecarts), queue des poids. Test d'injectivite : --n_invert tirages sont inverses
(Levenberg-Marquardt) depuis des points de depart aleatoires ; un antecedent different de eps
signale que G n'est pas injective et que log q_G est faux.

RESULTAT (28 nov. 2026) : NE S'APPLIQUE PAS A LA SIREN PROJETEE. Pour les generateurs L = 12
largeur 256 (pre-entraine et final), l'application eps -> c se replie : le long de la direction
la plus etiree (valeur singuliere blanchie 70 a 110), un segment de longueur 2 en eps fait 5 a 8
allers-retours dans l'espace des champs. G n'est donc pas injective, q_G est une somme sur de tres
nombreux antecedents, et log|det| d'une seule branche donne des poids faux (ESS/N ~ 2e-3,
log det blanchi moyen -335 pour un generateur pre-entraine de variance ~ Hartree). Le script reste
valable pour un generateur injectif (flow).

Exemple (depuis la racine du depot) :
    python reweight_logq.py --run output_mm/l12_fabian/archive/for_bastien/out/runs/m2_-1.9_L12_N6/FNS_siren25_h256_s0 \
        --n 20000 --hmc output_mm/hmc_critical/L12_N6/m2_-1.9000/hmc_configs.npy
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch.func import jacfwd, vmap

from calibrate_fisher_hartree import HartreeReference, load_source
from hunt_critic_outliers import build_generator


def load(run, which, device, src_path):
    args = json.loads((run / 'fisher_training_config.json').read_text())['arguments']
    source, _ = load_source(src_path)
    ph = HartreeReference(source, args['n_modes'], args['L'], args['space_dim'], args['m2'], args['lam'], device)
    gen = build_generator(source, ph, args, device)
    gen.load_state_dict(torch.load(run / f'model_{which}.pt', map_location=device))
    gen.eval()
    return gen, ph, source, args


def jac_logdet(gen, eps):
    """c (n, D) et log|det dc/deps| (n,), en double precision."""
    f = lambda e: gen.field_coefficients(e.unsqueeze(0)).squeeze(0)
    J = vmap(jacfwd(f))(eps)                                  # (n, D, D)
    sign, logabs = torch.linalg.slogdet(J)
    with torch.no_grad():
        c = gen.field_coefficients(eps)
    return c, logabs, J


def invert(gen, target, eps0, iters=60, lam0=1e-2):
    """Levenberg-Marquardt : eps tel que G(eps) = target. Renvoie eps, residu relatif."""
    f = lambda e: gen.field_coefficients(e.unsqueeze(0)).squeeze(0)
    e, lam = eps0.clone(), lam0
    r = f(e) - target
    for _ in range(iters):
        J = jacfwd(f)(e)
        A = J.T @ J + lam * torch.eye(len(e), dtype=e.dtype)
        step = torch.linalg.solve(A, -J.T @ r)
        r_new = f(e + step) - target
        if r_new.norm() < r.norm():
            e, r, lam = e + step, r_new, max(lam / 3, 1e-9)
        else:
            lam *= 4
        if r.norm() / target.norm() < 1e-9:
            break
    return e, float(r.norm() / target.norm())


def jackknife(fn, w, obs, blocks=20):
    n = len(w) // blocks * blocks
    w, obs = w[:n], {k: v[:n] for k, v in obs.items()}
    full = fn(w, obs)
    idx = np.arange(n).reshape(blocks, -1)
    jk = []
    for b in range(blocks):
        keep = np.delete(idx, b, 0).ravel()
        jk.append(fn(w[keep], {k: v[keep] for k, v in obs.items()}))
    jk = np.array(jk)
    return full, np.sqrt((blocks - 1) * ((jk - jk.mean(0)) ** 2).mean(0))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', required=True)
    p.add_argument('--which', default='ema', choices=('ema', 'latest'))
    p.add_argument('--source', default='moment_matching_phi4.py')
    p.add_argument('--n', type=int, default=20000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--n_invert', type=int, default=0, help='tirages a inverser (test d\'injectivite)')
    p.add_argument('--starts', type=int, default=4, help='departs aleatoires par inversion')
    p.add_argument('--half', choices=('auto', 'yes', 'no'), default='auto',
                   help='restreindre au demi-espace c0 du signe majoritaire de G')
    p.add_argument('--hmc', help='hmc_configs.npy : valeurs de reference et seuil de P0')
    p.add_argument('--device', default='cpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', help='fichier json de sortie (defaut : <run>/reweight_logq.json)')
    a = p.parse_args()
    torch.manual_seed(a.seed)
    run = Path(a.run)
    gen, ph, source, args = load(run, a.which, a.device, a.source)
    gen.double()
    D, V = ph.dim, args['L'] ** args['space_dim']
    print(f"{run.name} ({a.which}) : D={D}, latent={gen.latent_dim}, rang max {gen.max_rank}")
    if gen.latent_dim != D:
        raise SystemExit('latent != D : pas de densite par changement de variables simple')

    t0 = time.time()
    E, C, LD = [], [], []
    for i in range(0, a.n, a.batch):
        eps = torch.randn(min(a.batch, a.n - i), D, dtype=torch.float64, device=a.device)
        with torch.no_grad():
            c, ld, _ = jac_logdet(gen, eps)
        E.append(eps.cpu()); C.append(c.cpu()); LD.append(ld.cpu())
        if i == 0:
            print(f"  {a.batch} jacobiennes en {time.time() - t0:.1f} s")
    eps, c, logdet = torch.cat(E), torch.cat(C), torch.cat(LD)
    print(f"  {a.n} tirages en {time.time() - t0:.0f} s")
    S = source.compute_action(c, ph.basis.double() if hasattr(ph.basis, 'double') else ph.basis,
                              args['m2'], args['lam']).double()
    logq = -0.5 * (eps ** 2).sum(1) - 0.5 * D * math.log(2 * math.pi) - logdet
    logw = (-S - logq).numpy()
    c = c.numpy(); c0 = c[:, 0]

    frac_pos = float((c0 > 0).mean())
    half = a.half == 'yes' or (a.half == 'auto' and min(frac_pos, 1 - frac_pos) < 0.02)
    print(f"  G sans Z2 : fraction c0 > 0 = {frac_pos:.4f} -> {'demi-espace' if half else 'espace entier'}")
    keep = (np.sign(c0) == (1 if frac_pos > 0.5 else -1)) if half else np.ones(len(c0), bool)
    logw, c, c0 = logw[keep], c[keep], c0[keep]

    lw = logw - logw.max(); w = np.exp(lw); wn = w / w.sum()
    ess = 1.0 / (wn ** 2).sum() / len(w)
    kl_est = 0.5 * np.var(logw)
    qs = np.quantile(wn * len(w), [0.5, 0.9, 0.99, 0.999, 1.0])
    print(f"  ESS/N = {ess:.3f} ; Var(log w)/2 = {kl_est:.3f} ; poids normalises (x N) "
          f"mediane {qs[0]:.2f}, q90 {qs[1]:.2f}, q99 {qs[2]:.2f}, q99.9 {qs[3]:.2f}, max {qs[4]:.1f}")

    thr = None
    ref = {}
    if a.hmc:
        h = np.load(a.hmc).astype(np.float64)
        thr = float(np.quantile(np.abs(h[:, 0]), 0.25))
        h0 = h[:, 0]; Ph = (h[:, 1:] ** 2).sum(1) / V
        ref = dict(chi2=(h0 ** 2).mean(), U4_0=1 - (h0 ** 4).mean() / (3 * (h0 ** 2).mean() ** 2),
                   P0=0.25, phi_perp2=Ph.mean())
    obs = dict(c0=c0, phi_perp2=(c[:, 1:] ** 2).sum(1) / V)

    def stats(w, o):
        w = w / w.sum(); x2 = (w * o['c0'] ** 2).sum(); x4 = (w * o['c0'] ** 4).sum()
        out = [x2, 1 - x4 / (3 * x2 ** 2), (w * o['phi_perp2']).sum()]
        if thr is not None:
            out.append((w * (np.abs(o['c0']) < thr)).sum())
        return np.array(out)

    names = ['chi2', 'U4_0', 'phi_perp2'] + (['P0'] if thr is not None else [])
    raw, raw_e = jackknife(stats, np.ones_like(w), obs)
    rw, rw_e = jackknife(stats, w, obs)
    res = dict(run=str(run), which=a.which, n=int(len(w)), half=bool(half), frac_c0_pos=frac_pos,
               ess_frac=float(ess), half_var_logw=float(kl_est), weight_quantiles=qs.tolist(), obs={})
    print(f"  {'':10s} {'brut':>20s} {'repondere':>20s} {'HMC':>10s}")
    for k, n_ in enumerate(names):
        r = ref.get(n_)
        print(f"  {n_:10s} {raw[k]:12.4f} ± {raw_e[k]:.4f} {rw[k]:12.4f} ± {rw_e[k]:.4f}"
              + (f" {r:10.4f}" if r is not None else ''))
        res['obs'][n_] = dict(raw=float(raw[k]), raw_err=float(raw_e[k]), reweighted=float(rw[k]),
                              reweighted_err=float(rw_e[k]), hmc=None if r is None else float(r))

    if a.n_invert:
        print(f"  injectivite : {a.n_invert} tirages, {a.starts} departs aleatoires chacun")
        found, dists = 0, []
        for i in range(a.n_invert):
            target = torch.from_numpy(c[i]).double()
            e_true = eps[np.flatnonzero(keep)[i]]
            for s in range(a.starts):
                e, rel = invert(gen, target, torch.randn(D, dtype=torch.float64))
                if rel < 1e-6:
                    d = float((e - e_true).norm())
                    dists.append(d)
                    if d > 1e-3:
                        found += 1
        conv = len(dists)
        print(f"  {conv}/{a.n_invert * a.starts} inversions convergees ; antecedents DIFFERENTS de eps : {found}")
        res['injectivity'] = dict(n=a.n_invert, starts=a.starts, converged=conv, other_preimages=found,
                                  distances=dists)
    out = Path(a.out) if a.out else run / 'reweight_logq.json'
    out.write_text(json.dumps(res, indent=1))
    print('->', out)


if __name__ == '__main__':
    main()
