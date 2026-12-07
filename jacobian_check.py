"""Jacobien compose K = dc/deps (D x D) des generateurs finaux : perte de dimension ?
===========================================================================
Le generateur va du latent eps (dimension D) aux coefficients c (dimension D).
Si K est de rang plein presque partout, la loi generee a une densite sur
l'espace regularise ; si ses plus petites valeurs singulieres s'effondrent,
la loi se concentre pres d'une sous-variete de dimension < D, et la divergence
de Fisher n'est pas definie (ou mal conditionnee).

Pour chaque configuration (latent tire au hasard, signe Z2 exclu : il ne change
pas |det K|), on calcule les valeurs singulieres de K. On rapporte, sur
n_config configurations : la plus petite et la plus grande valeur singuliere,
le conditionnement, log|det K|, et la fraction de configurations dont la plus
petite valeur singuliere est sous des seuils relatifs a sa mediane.
Unites : c en unites de Hartree (z = c / sigma), pour que K soit adimensionne et
comparable a l'identite (Hartree exact : K = diag(sigma)/sigma = I).

Sortie : <run>/jacobian_check.json. Usage : python jacobian_check.py
"""
import json
import os
import statistics as st

import numpy as np
import torch

import siren_sampler as ss
from calibrate_fisher_hartree import HartreeReference, load_source

torch.set_num_threads(4)
N_CONFIG = 512
SEED = 2026
RUNS = {
    'SIREN (EMA, clip 1)': ('output_mm/FNS_SIREN_sw_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1', 'siren'),
    'Cos-net FNS (n_c = 20)': ('output_mm/FNS_E_200000_B_4096_C_20', 'mlp'),
}

source, _ = load_source('moment_matching_phi4.py')
ph = HartreeReference(source, 3, 6.0, 2, 1.0, 0.5, 'cpu')
sigma = ph.sigma.double()


def generator_map(run, kind):
    """Renvoie (latent_dim, fonction eps -> z = c/sigma sans signe Z2)."""
    cfg = json.load(open(os.path.join(run, 'model_latest_config.json')))
    if kind == 'siren':
        kw = {k: v for k, v in cfg['siren'].items() if k != 'generator_init'}
        g = ss.SirenSampler(ph.basis, **kw)
        g.load_state_dict(torch.load(os.path.join(run, 'model_ema.pt'), map_location='cpu'))
        g.eval()
        return g.latent_dim, lambda e: g.field_coefficients(e).squeeze(0) / sigma.float()
    g = source.MLPSampler(ph.dim, cfg['hidden'], cfg['depth'], z2=True)
    g.load_state_dict(torch.load(os.path.join(run, 'model_latest.pt'), map_location='cpu'))
    g.eval()

    def f(e):
        h = g.net(e)
        theta = (e * (1.0 + h[:, :g.dim]) + h[:, g.dim:]) * g.log_scale.exp()
        return theta.squeeze(0) / sigma.float()
    return g.dim, f


out = {}
gen = torch.Generator().manual_seed(SEED)
for name, (run, kind) in RUNS.items():
    latent, f = generator_map(run, kind)
    smin, smax, cond, logdet = [], [], [], []
    for _ in range(N_CONFIG):
        e = torch.randn(1, latent, generator=gen)
        K = torch.autograd.functional.jacobian(f, e).reshape(ph.dim, latent).double()
        s = torch.linalg.svdvals(K)
        smin.append(float(s.min())); smax.append(float(s.max()))
        cond.append(float(s.max() / s.min())); logdet.append(float(s.log().sum()))
    smin_a = np.array(smin)
    med = float(np.median(smin_a))
    q = lambda v, p: float(np.percentile(v, p))
    out[name] = dict(
        n_config=N_CONFIG, latent_dim=latent,
        sigma_min=dict(median=med, q01=q(smin, 1), min=min(smin)),
        sigma_max=dict(median=float(np.median(smax)), q99=q(smax, 99), max=max(smax)),
        condition=dict(median=float(np.median(cond)), q99=q(cond, 99), max=max(cond)),
        logabsdet=dict(median=float(np.median(logdet)), sd=float(np.std(logdet)),
                       min=min(logdet), max=max(logdet)),
        fraction_sigma_min_below=dict({f'{t}x median': float((smin_a < t * med).mean())
                                       for t in (0.1, 0.01, 0.001)}),
    )
    r = out[name]
    print(f"{name}: sigma_min mediane {r['sigma_min']['median']:.3f} (q1% {r['sigma_min']['q01']:.3f}, "
          f"min {r['sigma_min']['min']:.3f}) | sigma_max mediane {r['sigma_max']['median']:.2f} "
          f"(max {r['sigma_max']['max']:.2f}) | conditionnement mediane {r['condition']['median']:.1f} "
          f"(q99 {r['condition']['q99']:.1f}, max {r['condition']['max']:.1f}) | log|det K| "
          f"{r['logabsdet']['median']:+.2f} +/- {r['logabsdet']['sd']:.2f} | "
          f"frac sigma_min < 0.1 x med: {r['fraction_sigma_min_below']['0.1x median']:.3f}")
json.dump(out, open('output_mm/FNS_SIREN_sw_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1/jacobian_check.json', 'w'), indent=1)
print('-> jacobian_check.json')
