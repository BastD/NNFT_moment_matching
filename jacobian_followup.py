"""Suite de jacobian_check.py : la loi SIREN est-elle vraiment de dimension D ?
===========================================================================
jacobian_check.py trouve K = dz/deps de rang plein mais tres anisotrope
(valeurs singulieres de ~20 a ~5e-4, log|det K| ~ -50) alors que var(z) ~ 1.
Hypothese : le generateur replie l'espace latent (non injectif). Trois tests :

 1. Dimension du nuage : spectre de Cov(z) (D x D) et dimension intrinseque
    TwoNN (Facco et al. 2017), comparee a un echantillon gaussien de meme taille.
 2. Injectivite : pour des cibles c* = c(eps*), on cherche d'autres antecedents
    en minimisant |z(eps) - z*|^2 depuis des eps0 aleatoires.
 3. Lien avec les outliers du critique : sigma_min(K) aux configurations ou
    |f(z)|^2 est le plus grand, contre des configurations au hasard
    (generateur instantane + critic_latest, la paire vue a l'entrainement).

Sortie : <run>/jacobian_followup.json. Usage : python jacobian_followup.py
"""
import json, os, time
import numpy as np
import torch
import siren_sampler as ss
from calibrate_fisher_hartree import HartreeReference, load_source
from fisher_critic import load_critic_checkpoint

torch.set_num_threads(4)
RUN = 'output_mm/FNS_SIREN_sw_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos_clipG1'
source, _ = load_source('moment_matching_phi4.py')
ph = HartreeReference(source, 3, 6.0, 2, 1.0, 0.5, 'cpu')
sig = ph.sigma.float()
D = ph.dim
cfg = json.load(open(os.path.join(RUN, 'model_latest_config.json')))
kw = {k: v for k, v in cfg['siren'].items() if k != 'generator_init'}


def load(which):
    g = ss.SirenSampler(ph.basis, **kw)
    g.load_state_dict(torch.load(os.path.join(RUN, f'model_{which}.pt'), map_location='cpu'))
    return g.eval()


def zmap(g):
    return lambda e: g.field_coefficients(e) / sig


def sample_z(g, n, gen, bs=2048):
    eps, z = [], []
    with torch.no_grad():
        for i in range(0, n, bs):
            e = torch.randn(min(bs, n - i), g.latent_dim, generator=gen)
            s = (2 * torch.randint(0, 2, (e.shape[0], 1), generator=gen) - 1).float()
            eps.append(e); z.append(s * zmap(g)(e))
    return torch.cat(eps), torch.cat(z)


def twonn(x, chunk=1000):
    """Dimension intrinseque TwoNN : d = N / sum log(r2/r1)."""
    x = x.double(); mu = []
    for i in range(0, len(x), chunk):
        d = torch.cdist(x[i:i + chunk], x)
        d[torch.arange(d.shape[0]), torch.arange(i, i + d.shape[0])] = float('inf')
        r = d.topk(2, largest=False).values
        mu.append(r[:, 1] / r[:, 0])
    mu = torch.cat(mu)
    return float(len(mu) / mu.log().sum())


def svals(f, e):
    K = torch.autograd.functional.jacobian(lambda x: f(x.unsqueeze(0)).squeeze(0), e)
    return torch.linalg.svdvals(K.reshape(D, D).double())


out = {}
gen = torch.Generator().manual_seed(7)
g = load('ema'); f = zmap(g)

# ---- 1. dimension du nuage
t0 = time.time()
_, z = sample_z(g, 100_000, gen)
ev = torch.linalg.eigvalsh(torch.cov(z.T.double()))
n_id = 20_000
d_siren = twonn(z[:n_id])
d_gauss = twonn(torch.randn(n_id, D, generator=gen))
out['cloud'] = dict(n_cov=len(z), cov_eigen_min=float(ev.min()), cov_eigen_max=float(ev.max()),
                    cov_eigen=[float(v) for v in ev], n_twonn=n_id,
                    twonn_siren=d_siren, twonn_gaussian_same_n=d_gauss)
print(f'[1] Cov(z) : valeurs propres dans [{ev.min():.3f}, {ev.max():.3f}] | TwoNN SIREN = {d_siren:.1f}, '
      f'gaussienne D=49 meme N = {d_gauss:.1f}  ({time.time()-t0:.0f} s)', flush=True)

# ---- 2. injectivite
t0 = time.time()
N_TARGET, N_START, N_STEP = 6, 32, 1500
inj = []
for t in range(N_TARGET):
    e_star = torch.randn(1, D, generator=gen)
    with torch.no_grad():
        z_star = f(e_star)
    e = torch.randn(N_START, D, generator=gen).requires_grad_(True)
    opt = torch.optim.Adam([e], lr=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, N_STEP)
    for _ in range(N_STEP):
        opt.zero_grad()
        loss = (f(e) - z_star).square().sum(1)
        loss.sum().backward(); opt.step(); sched.step()
    with torch.no_grad():
        res = (f(e) - z_star).square().sum(1).sqrt() / z_star.norm()
        dist = (e - e_star).norm(dim=1)
    ok = res < 1e-3
    far = ok & (dist > 1.0)
    inj.append(dict(z_star_norm=float(z_star.norm()), rel_residual=[float(v) for v in res],
                    eps_distance=[float(v) for v in dist],
                    n_converged=int(ok.sum()), n_converged_to_other_preimage=int(far.sum())))
    print(f'[2] cible {t}: {int(ok.sum())}/{N_START} convergent (residu rel. < 1e-3), dont '
          f'{int(far.sum())} vers un autre antecedent (|eps-eps*| > 1) ; residu median {res.median():.1e}, '
          f'distances des convergents : {np.round(dist[ok].numpy(), 2).tolist()}  ({time.time()-t0:.0f} s)',
          flush=True)
out['injectivity'] = inj

# ---- 3. outliers du critique vs sigma_min
t0 = time.time()
gl = load('latest'); fl = zmap(gl)
critic, _ = load_critic_checkpoint(os.path.join(RUN, 'critic_latest.pt'))
critic.eval()
eps, z = sample_z(gl, 200_000, gen)
with torch.no_grad():
    n2 = torch.cat([critic(z[i:i + 8192]).square().sum(1) for i in range(0, len(z), 8192)])
top = n2.topk(40).indices
rnd = torch.randperm(len(z), generator=gen)[:300]
rows = {}
for name, idx in (('top40', top), ('random300', rnd)):
    smin, lcond, ld = [], [], []
    for i in idx:
        s = svals(fl, eps[i])
        smin.append(float(s.min())); lcond.append(float((s.max() / s.min()).log10())); ld.append(float(s.log().sum()))
    rows[name] = dict(norm2=[float(n2[i]) for i in idx], sigma_min=smin, log10_cond=lcond, logabsdet=ld)
from scipy.stats import spearmanr
rr = rows['random300']
rho = spearmanr(rr['norm2'], rr['sigma_min'])
out['critic_outliers'] = dict(n_samples=len(z), norm2_median=float(n2.median()), **rows,
                              spearman_norm2_vs_sigmamin_random=dict(rho=float(rho.correlation), p=float(rho.pvalue)))
med = lambda v: float(np.median(v))
print(f"[3] |f|^2 mediane {n2.median():.2e}, top40 de {n2[top].min():.2e} a {n2[top].max():.2e}")
for name in rows:
    r = rows[name]
    print(f"    {name}: sigma_min mediane {med(r['sigma_min']):.2e}, log10 cond mediane {med(r['log10_cond']):.2f}, "
          f"log|det| mediane {med(r['logabsdet']):.1f}")
print(f"    Spearman(|f|^2, sigma_min) sur random300 : rho={rho.correlation:+.2f} (p={rho.pvalue:.2g})  ({time.time()-t0:.0f} s)")
json.dump(out, open(os.path.join(RUN, 'jacobian_followup.json'), 'w'), indent=1)
print('-> jacobian_followup.json')
