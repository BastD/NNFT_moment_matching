"""
Moment matching pour phi^4 : sondes fixes (SD) OU divergence de Stein (KSD)
===========================================================================
Extension de moment_matching_phi4.py. Nouveautes :

  --loss {sd, ksd, both}   choix de la fonction de perte
  --hmc_ref N              chaine HMC interne de reference (la verite)
  diagnostic chi2_dev_hartree, qui est le VRAI signal (voir plus bas)

Convention d'action : S = int [ 1/2 (d phi)^2 + 1/2 m^2 phi^2 + lambda phi^4 ]

---------------------------------------------------------------------------
POURQUOI LA KSD
---------------------------------------------------------------------------
Les sondes fixes R1, R2 ne contraignent que les deux premiers moments. Or la
contrainte SD elle-meme relie le second moment au QUATRE-points :

    <D_0 theta_0> = m^2 <theta_0^2> + 4 lambda <theta_0 int e_0 phi^3> = 1

Deux mesures avec des quatre-points differents satisfont donc cette equation
avec des chi2 differents. Mesure a lambda=0.5, L=6, n_modes=3, m2=1 :

    HMC (verite)      chi2 = 0.4996 +/- 0.0016     U4 = +0.016
    Hartree           chi2 = 0.4852                U4 = 0 (par construction)
    sondes SD fixes   chi2 = 0.4828 +/- 0.0010     U4 = -0.002

L'optimisation converge vers la solution gaussienne (Hartree), a 9 sigma de
la verite. C'est structurel, pas un defaut d'optimisation.

La KSD remplace la liste finie de sondes par le sup sur la boule unite d'un
RKHS, c'est-a-dire une famille INFINIE de sondes, en forme close.

---------------------------------------------------------------------------
DIAGNOSTIC : chi2_dev_hartree
---------------------------------------------------------------------------
Puisque (R2 = 0) + (gaussianite) => Hartree identiquement, l'ecart a Hartree
EST la mesure de la non-gaussianite apprise. C'est ce nombre qui a detecte
l'echec des sondes fixes, la ou val_residual_quartic (moments d'ordre 6,
variance enorme) etait noye dans son bruit et n'a rien vu.

    attendu (HMC, lam=0.5) : +2.9 %
    obtenu (sondes fixes)  : -0.5 %

---------------------------------------------------------------------------
LIMITE CONNUE DE LA KSD
---------------------------------------------------------------------------
KSD^2 est O(eps^2) pres de la solution, alors que son bruit est O(1/n). A
d=49, mesure sur des gaussiennes de covariance perturbee de eps :

    eps = 1.7 %, n=2048 :  KSD^2 = -0.0004 +/- 0.0005   (non detecte)
    eps = 5.0 %, n=2048 :  KSD^2 = +0.0040 +/- 0.0005   (8 sigma)

Donc la KSD ne sert PAS de diagnostic ici : le gradient peut rester utile
(SGD moyenne sur des milliers de pas) mais la valeur ne tranche rien.
Juge sur chi2_dev_hartree et sur la comparaison HMC.

Le BLANCHIMENT est en revanche indispensable. Noyau RBF isotrope a d=49,
q = p exactement, n=512 :
    sur theta brut     : KSD^2 = +0.0521 +/- 0.0304
    sur theta blanchi  : KSD^2 = +0.0005 +/- 0.0026
soit ~100x moins de variance. On blanchit donc par sigma_a = 1/sqrt(k_a^2+m^2)
(theorie libre : fixe, connu, sans cout).

Usage :
    python moment_matching_phi4_ksd.py --lam 0.5 --loss ksd --hmc_ref 100000
    python moment_matching_phi4_ksd.py --lam 0.5 --loss both --ksd_weight 1.0
"""

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


# =============================================================================
# 1. Base de Fourier orthonormee
# =============================================================================

class FourierBasis(nn.Module):
    def __init__(self, n_modes, L, space_dim):
        super().__init__()
        self.n_modes, self.L, self.space_dim = n_modes, L, space_dim
        self.dim_1d = 1 + 2 * n_modes
        self.dim = self.dim_1d ** space_dim
        d1 = self.dim_1d
        f = (2 * math.pi / L) ** 2
        k2 = []
        if space_dim == 1:
            for i1 in range(d1):
                k2.append(f * ((i1 + 1) // 2) ** 2)
        elif space_dim == 2:
            for i2 in range(d1):
                for i1 in range(d1):
                    k2.append(f * (((i1 + 1) // 2) ** 2 + ((i2 + 1) // 2) ** 2))
        elif space_dim == 3:
            for i3 in range(d1):
                for i2 in range(d1):
                    for i1 in range(d1):
                        k2.append(f * (((i1 + 1) // 2) ** 2 + ((i2 + 1) // 2) ** 2
                                       + ((i3 + 1) // 2) ** 2))
        else:
            raise ValueError("space_dim must be 1, 2 or 3")
        self.register_buffer('k2_vec', torch.tensor(k2, dtype=torch.float32))

        N = n_modes
        M = torch.zeros(2 * N + 1, d1, dtype=torch.cfloat)
        s2L = math.sqrt(2.0 / L) / 2.0
        M[N, 0] = 1.0 / math.sqrt(L)
        for j in range(1, N + 1):
            M[N + j, 2 * j - 1] = s2L
            M[N + j, 2 * j] = -1j * s2L
            M[N - j, 2 * j - 1] = s2L
            M[N - j, 2 * j] = 1j * s2L
        self.register_buffer('_M_1d', M)
        self.n_fft = 2 * N + 1


def theta_to_phi_grid(theta, basis):
    """n_pad = 4N+1 : seuil MINIMAL pour une somme de Riemann exacte (phi^4 et
    e_a phi^3 ont des modes jusqu'a 4N). Verifie : 3N+1 -> 23% d'erreur."""
    d = basis.space_dim
    n_pad = 4 * basis.n_modes + 1
    batch, d1, M = theta.shape[0], basis.dim_1d, basis._M_1d
    arr = theta.view(*([batch] + [d1] * d)).to(torch.cfloat)
    for mu in range(d):
        arr = torch.tensordot(arr, M.T, dims=([mu + 1], [0]))
        nd = arr.ndim
        arr = arr.permute(*(list(range(mu + 1)) + [nd - 1] + list(range(mu + 1, nd - 1))))
    if n_pad > basis.n_fft:
        pt = n_pad - basis.n_fft
        arr = torch.nn.functional.pad(arr, [pt // 2, pt - pt // 2] * d)
    fd = tuple(range(1, d + 1))
    return torch.fft.ifftn(torch.fft.ifftshift(arr, dim=fd), dim=fd).real * (n_pad ** d), n_pad


def compute_action(theta, basis, m2, lam):
    d = basis.space_dim
    V = basis.L ** d
    S = 0.5 * ((basis.k2_vec.unsqueeze(0) + m2) * theta ** 2).sum(1)
    if lam == 0.0:
        return S
    phi, n_pad = theta_to_phi_grid(theta, basis)
    return S + lam * (phi ** 4).sum(dim=tuple(range(1, d + 1))) * (V / n_pad ** d)


def score_and_probes(theta, basis, m2, lam, create_graph=True):
    """Pi_a = theta_a  et  D_a = dS/d(theta_a) = int e_a dS/dphi.

    L'egalite D_a = dS/d(theta_a) n'est vraie que parce que l'architecture est
    une isometrie. Pour un reseau general il faudra evaluer les deux
    projections explicitement ; tout le reste du fichier est inchange.
    Le score de la cible est s = -D.
    """
    if lam == 0.0:
        return theta, (basis.k2_vec.unsqueeze(0) + m2) * theta
    S = compute_action(theta, basis, m2, lam).sum()
    D, = torch.autograd.grad(S, theta, create_graph=create_graph)
    return theta, D


# =============================================================================
# 2. Perte 1 : residus de Schwinger-Dyson sur sondes fixes
# =============================================================================

def sd_residuals(Pi, D, w_sqrt, eye, want_quartic=False):
    n = Pi.shape[0]
    R1 = D.mean(0) / w_sqrt
    R2 = (D.T @ Pi) / n - eye
    R4 = None
    if want_quartic:
        R4 = (D.T @ (Pi ** 3)) / n - 3.0 * eye * (Pi ** 2).mean(0)[None, :]
    return R1, R2, R4


def sd_loss(model, batch_size, basis, m2, lam, w_sqrt, eye):
    """Estimateur NON BIAISE de sum R^2 : produit de deux batches independants.
    (E[R_hat^2] = R^2 + Var(R_hat) recompenserait la concentration.)"""
    out = []
    for _ in range(2):
        th = model.sample(batch_size)
        Pi, D = score_and_probes(th, basis, m2, lam)
        #out.append(sd_residuals(Pi, D, w_sqrt, eye))
        out.append(sd_residuals(Pi, D, w_sqrt, eye, want_quartic=True))
    #(R1a, R2a, _), (R1b, R2b, _) = out
    (R1a, R2a, R4a), (R1b, R2b, R4b) = out
    #return (R1a * R1b).sum() + (R2a * R2b).sum()
    return (R1a*R1b).sum() + (R2a*R2b).sum() + w4*(R4a*R4b).sum()


# =============================================================================
# 3. Perte 2 : Kernelized Stein Discrepancy
# =============================================================================

def ksd_u_statistic(z, s, bandwidth=None):
    """KSD^2 par U-statistique (deja non biaisee, pas besoin d'appariement).

    Noyau RBF k(x,y) = exp(-|x-y|^2 / 2h^2). L'operateur de Stein donne

      u_p(x,y) = k * [ s(x).s(y) + s(x).(x-y)/h^2 + s(y).(y-x)/h^2
                       + d/h^2 - |x-y|^2/h^4 ]

    et KSD^2 = (1/n(n-1)) sum_{i != j} u_p(z_i, z_j).

    z et s doivent etre donnes en coordonnees BLANCHIES (voir ksd_loss).
    Aucun tenseur (n,n,d) n'est materialise : tout passe par des produits
    scalaires n x n.
    """
    n, d = z.shape
    zz = (z * z).sum(1)
    r2 = (zz.unsqueeze(1) + zz.unsqueeze(0) - 2.0 * (z @ z.T)).clamp_min(0.0)

    if bandwidth is None:
        with torch.no_grad():
            off = r2[~torch.eye(n, dtype=torch.bool, device=z.device)]
            h2 = 0.5 * torch.median(off).clamp_min(1e-8)
    else:
        h2 = torch.as_tensor(bandwidth ** 2, device=z.device, dtype=z.dtype)

    k = torch.exp(-r2 / (2.0 * h2))
    sz = (s * z).sum(1)
    ss = s @ s.T
    sd = sz.unsqueeze(1) - s @ z.T          # s(z_i) . (z_i - z_j)
    ds = z @ s.T - sz.unsqueeze(0)          # s(z_j) . (z_i - z_j)
    u = k * (ss + sd / h2 - ds / h2 + d / h2 - r2 / h2 ** 2)
    mask = ~torch.eye(n, dtype=torch.bool, device=z.device)
    return u[mask].sum() / (n * (n - 1))


def ksd_loss(model, batch_size, basis, m2, lam, sigma_free, bandwidth=None):
    """KSD en coordonnees blanchies z = theta / sigma_free.

    Le blanchiment n'est pas cosmetique : a d=49 avec un RBF isotrope sur
    theta brut, la variance de l'estimateur est ~100x plus grande (les modes
    IR, de grande variance, dominent completement le noyau).

    Sous z = theta / sigma, la densite cible a pour score s_z = s_theta * sigma
    ... attention : z = A theta avec A = diag(1/sigma), donc
    grad_z log p_z = A^{-T} grad_theta log p_theta = sigma * (-D).
    """
    th = model.sample(batch_size)
    _, D = score_and_probes(th, basis, m2, lam)
    z = th / sigma_free
    s = -D * sigma_free
    return ksd_u_statistic(z, s, bandwidth)


# =============================================================================
# 4. Generateurs
# =============================================================================

class DiagGauss(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.log_std = nn.Parameter(torch.zeros(dim))

    def sample(self, n):
        return torch.randn(n, self.log_std.numel(),
                           device=self.log_std.device) * self.log_std.exp()


class MLPSampler(nn.Module):
    """Pousse une gaussienne a travers un MLP. PAS un flow : le moment matching
    n'a besoin ni de densite, ni de log-det, ni d'inversibilite.

    Le log_scale separe donne une voie DIRECTE vers la partie diagonale de la
    solution. (Un RealNVP echoue ici : avec des permutations aleatoires, une
    dimension sur ~2^n_layers n'est jamais transformee et reste bloquee a la
    valeur du prior.)
    """

    def __init__(self, dim, hidden=64, depth=2):
        super().__init__()
        layers, d = [], dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, dim)]
        self.net = nn.Sequential(*layers)
        self.log_scale = nn.Parameter(torch.zeros(dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def sample(self, n):
        eps = torch.randn(n, self.log_scale.numel(), device=self.log_scale.device)
        return (eps + self.net(eps)) * self.log_scale.exp()


# =============================================================================
# 5. References : Hartree (1 boucle) et HMC (verite)
# =============================================================================

def hartree_meff(k2, V, m2, lam, prefactor=12.0, n_iter=300):
    meff = float(m2)
    for _ in range(n_iter):
        d = k2 + meff
        if (d <= 0).any():
            return meff, False
        new = m2 + prefactor * lam * float((1.0 / d).sum()) / V
        if abs(new - meff) < 1e-12:
            return new, True
        meff = new
    return meff, False


def hmc_reference(basis, m2, lam, n_steps, n_therm=3000, dt=0.06, n_lf=20,
                  device="cpu", n_blocks=50):
    """Chaine HMC sur theta avec l'action exacte. Renvoie chi2, U4 et leurs
    barres d'erreur par blocs. C'est la VERITE contre laquelle juger."""
    dim = basis.dim
    V = basis.L ** basis.space_dim
    th = torch.randn(1, dim, device=device) * 0.3

    def grad_S(t):
        t = t.detach().requires_grad_(True)
        S = compute_action(t, basis, m2, lam).sum()
        g, = torch.autograd.grad(S, t)
        return g

    def step(t):
        p = torch.randn_like(t)
        H0 = compute_action(t, basis, m2, lam).squeeze() + 0.5 * (p ** 2).sum()
        tn = t.clone()
        p = p - 0.5 * dt * grad_S(tn)
        for _ in range(n_lf - 1):
            tn = tn + dt * p
            p = p - dt * grad_S(tn)
        tn = tn + dt * p
        p = p - 0.5 * dt * grad_S(tn)
        H1 = compute_action(tn, basis, m2, lam).squeeze() + 0.5 * (p ** 2).sum()
        if torch.rand(1).item() < math.exp(min(0.0, float(H0 - H1))):
            return tn, 1
        return t, 0

    for _ in tqdm(range(n_therm), desc="HMC therm", leave=False):
        th, _ = step(th)
    rec, acc = [], 0
    for _ in tqdm(range(n_steps), desc="HMC", leave=False):
        th, a = step(th)
        acc += a
        m = float(th[0, 0]) / math.sqrt(V)
        rec.append((m * m, m ** 4))
    rec = np.array(rec)

    def blk(x):
        b = np.array_split(x, n_blocks)
        mu = np.array([bi.mean() for bi in b])
        return mu.mean(), mu.std(ddof=1) / math.sqrt(n_blocks)

    m2m, e2 = blk(rec[:, 0])
    m4m, e4 = blk(rec[:, 1])
    chi2, echi = V * m2m, V * e2
    U4 = 1.0 - m4m / (3.0 * m2m ** 2)
    eU = math.sqrt((e4 / (3 * m2m ** 2)) ** 2 + (2 * m4m * e2 / (3 * m2m ** 3)) ** 2)
    return {'chi2': chi2, 'chi2_err': echi, 'U4': U4, 'U4_err': eU,
            'acceptance': acc / n_steps}


# =============================================================================
# 6. Diagnostics (par blocs : pas de graphe autograd, pas de pic de RAM)
# =============================================================================

def diagnostics(model, basis, m2, lam, w_sqrt, eye, sigma_free,
                n_samples, batch_size, chi2_hartree=None, sigma_ref=None,
                ksd_batch=0, bandwidth=None):
    model.eval()
    dim = basis.dim
    dev = w_sqrt.device
    accD = torch.zeros(dim, device=dev)
    accDpi = torch.zeros(dim, dim, device=dev)
    accDpi3 = torch.zeros(dim, dim, device=dev)
    accPi2 = torch.zeros(dim, device=dev)
    sm2 = sm4 = sabs = 0.0
    n_done = 0
    while n_done < n_samples:
        nb = min(batch_size, n_samples - n_done)
        with torch.no_grad():
            th = model.sample(nb)
        th = th.detach().requires_grad_(lam != 0.0)
        Pi, D = score_and_probes(th, basis, m2, lam, create_graph=False)
        Pi, D = Pi.detach(), D.detach()
        accD += D.sum(0)
        accDpi += D.T @ Pi
        accDpi3 += D.T @ (Pi ** 3)
        accPi2 += (Pi ** 2).sum(0)
        m = Pi[:, 0]
        sm2 += float((m ** 2).sum())
        sm4 += float((m ** 4).sum())
        sabs += float(m.abs().sum())
        n_done += nb

    n = n_done
    V = basis.L ** basis.space_dim
    R1 = accD / n / w_sqrt
    R2 = accDpi / n - eye
    R4 = accDpi3 / n - 3.0 * eye * (accPi2 / n)[None, :]
    m2m, m4m = sm2 / n, sm4 / n
    chi2 = m2m          # chi2 = V<mbar^2> = <theta_0^2>
    out = {
        'train_residual': float((R1 ** 2).sum() + (R2 ** 2).sum()),
        'val_residual_quartic': float((R4 ** 2).sum()),
        'chi2': chi2,
        'chi2_err': chi2 * math.sqrt(2.0 / n),
        'abs_m': sabs / n / math.sqrt(V),
        'binder_mode0': (1.0 - m4m / (3.0 * m2m ** 2)) if m2m > 1e-15 else float('nan'),
        'binder_err': math.sqrt(96.0) / 3.0 / math.sqrt(n),
        'phi2_density': float(accPi2.sum()) / n / V,
    }
    if chi2_hartree is not None:
        out['chi2_dev_hartree'] = 100.0 * (chi2 - chi2_hartree) / chi2_hartree
    if sigma_ref is not None:
        sig = torch.sqrt(accPi2 / n)
        rel = (sig - sigma_ref).abs() / sigma_ref
        out['sigma_rel_err_max'] = float(rel.max())
        out['sigma_rel_err_mean'] = float(rel.mean())
    if ksd_batch > 0:
        with torch.no_grad():
            th = model.sample(ksd_batch)
        th = th.detach().requires_grad_(lam != 0.0)
        _, D = score_and_probes(th, basis, m2, lam, create_graph=False)
        out['ksd2'] = float(ksd_u_statistic((th / sigma_free).detach(),
                                            (-D * sigma_free).detach(),
                                            bandwidth))
    model.train()
    return out


# =============================================================================
# 7. Main
# =============================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--space_dim", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--L", type=float, default=6.0)
    p.add_argument("--n_modes", type=int, default=3)
    p.add_argument("--m2", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.5,
                   help="Convention S = ... + lam*phi^4 (PAS lam/4!).")
    p.add_argument("--model", choices=["diag_gauss", "mlp"], default="mlp")
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--loss", choices=["sd", "ksd", "both"], default="ksd",
                   help="sd = sondes fixes R1,R2 (converge vers Hartree en "
                        "interaction). ksd = divergence de Stein kernelisee. "
                        "both = somme ponderee par --ksd_weight.")
    p.add_argument("--ksd_weight", type=float, default=1.0,
                   help="Poids de la KSD dans --loss both. Les deux pertes "
                        "n'ont PAS la meme echelle : regle-le en regardant les "
                        "deux contributions au premier pas.")
    p.add_argument("--ksd_bandwidth", type=float, default=None,
                   help="h du noyau RBF (coords BLANCHIES). Defaut : heuristique "
                        "de la mediane, h^2 = median(|z_i-z_j|^2)/2.")
    p.add_argument("--batch_size", type=int, default=512,
                   help="La KSD est O(batch^2) en temps et memoire.")
    p.add_argument("--n_epochs", type=int, default=10000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--n_val_samples", type=int, default=500000)
    p.add_argument("--ksd_val_batch", type=int, default=2048)
    p.add_argument("--print_every", type=int, default=250)
    p.add_argument("--hmc_ref", type=int, default=0,
                   help="Si >0, lance une chaine HMC de ce nombre de pas AVANT "
                        "l'entrainement pour obtenir la reference exacte.")
    p.add_argument("--outdir", type=str, default="output_mm")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    dev = ("cuda:0" if torch.cuda.is_available() else "cpu") \
        if a.device == "auto" else a.device
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.outdir, exist_ok=True)

    basis = FourierBasis(a.n_modes, a.L, a.space_dim).to(dev)
    w = basis.k2_vec + a.m2
    dim = w.numel()
    eye = torch.eye(dim, device=dev)
    w_sqrt = torch.sqrt(w)
    sigma_free = 1.0 / w_sqrt          # blanchiment (theorie libre, fixe)
    V = a.L ** a.space_dim

    print(f"Device: {dev}")
    print(f"{a.space_dim}D phi^4, m2={a.m2}, lam={a.lam}, n_modes={a.n_modes}, "
          f"dim={dim}, n_pad={4*a.n_modes+1}")
    print(f"Perte: {a.loss}")

    chi2_hartree, sigma_ref = None, None
    if a.lam == 0.0:
        chi2_hartree = 1.0 / a.m2
        sigma_ref = sigma_free
        print(f"Reference EXACTE (theorie libre) : chi2 = {chi2_hartree:.5f}")
    else:
        meff, ok = hartree_meff(basis.k2_vec.cpu(), V, a.m2, a.lam)
        if ok and meff > 0:
            chi2_hartree = 1.0 / meff
            sigma_ref = 1.0 / torch.sqrt(basis.k2_vec + meff)
            print(f"Reference HARTREE (1 boucle) : m2_eff={meff:.5f}, "
                  f"chi2={chi2_hartree:.5f}")
            print("  chi2_dev_hartree est le VRAI signal : (R2=0)+(gaussianite)")
            print("  => Hartree identiquement, donc l'ecart mesure la "
                  "non-gaussianite apprise.")

    hmc = None
    if a.hmc_ref > 0:
        print(f"\nReference HMC ({a.hmc_ref} pas)...")
        hmc = hmc_reference(basis, a.m2, a.lam, a.hmc_ref, device=dev)
        print(f"  acceptance {hmc['acceptance']:.1%}")
        print(f"  chi2 = {hmc['chi2']:.5f} +/- {hmc['chi2_err']:.5f}")
        print(f"  U4   = {hmc['U4']:+.5f} +/- {hmc['U4_err']:.5f}")
        if chi2_hartree:
            print(f"  ecart HMC/Hartree = "
                  f"{100*(hmc['chi2']-chi2_hartree)/chi2_hartree:+.2f} %  "
                  f"<- c'est CA que le modele doit reproduire")

    model = (DiagGauss(dim) if a.model == "diag_gauss"
             else MLPSampler(dim, a.hidden_dim, a.depth)).to(dev)
    print(f"\nModele: {a.model}, params: {sum(q.numel() for q in model.parameters())}")

    def total_loss():
        if a.loss == "sd":
            return sd_loss(model, a.batch_size, basis, a.m2, a.lam, w_sqrt, eye), None
        k = ksd_loss(model, a.batch_size, basis, a.m2, a.lam, sigma_free,
                     a.ksd_bandwidth)
        if a.loss == "ksd":
            return k, float(k.item())
        s = sd_loss(model, a.batch_size, basis, a.m2, a.lam, w_sqrt, eye)
        return s + a.ksd_weight * k, float(k.item())

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: 0.5 * (1 + np.cos(np.pi * e / max(a.n_epochs, 1))))

    hist = {'loss': [], 'diag': []}
    for epoch in (pbar := tqdm(range(a.n_epochs), desc="MM", unit="ep")):
        opt.zero_grad()
        loss, kval = total_loss()
        if not torch.isfinite(loss):
            print(f"\n[{epoch+1}] loss non finie, arret.")
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step()
        sched.step()
        hist['loss'].append(float(loss.item()))

        if (epoch + 1) % a.print_every == 0 or epoch == 0:
            dg = diagnostics(model, basis, a.m2, a.lam, w_sqrt, eye, sigma_free,
                             20000, a.batch_size, chi2_hartree, sigma_ref,
                             ksd_batch=a.ksd_val_batch,
                             bandwidth=a.ksd_bandwidth)
            hist['diag'].append((epoch + 1, dg))
            devs = (f" dev_H={dg['chi2_dev_hartree']:+.2f}%"
                    if 'chi2_dev_hartree' in dg else "")
            pbar.write(f"  [{epoch+1}] loss={loss.item():+.4e} "
                       f"KSD2={dg.get('ksd2', float('nan')):+.4e} "
                       f"chi2={dg['chi2']:.5f}{devs} "
                       f"U4={dg['binder_mode0']:+.4f}")
        pbar.set_postfix_str(f"loss={loss.item():+.2e}")

    print("\nValidation finale...")
    df = diagnostics(model, basis, a.m2, a.lam, w_sqrt, eye, sigma_free,
                     a.n_val_samples, a.batch_size, chi2_hartree, sigma_ref,
                     ksd_batch=a.ksd_val_batch, bandwidth=a.ksd_bandwidth)
    print("=" * 66)
    for k, v in df.items():
        print(f"  {k:24s} = {v:+.6e}")
    print("=" * 66)

    if hmc is not None:
        d_hmc = 100.0 * (df['chi2'] - hmc['chi2']) / hmc['chi2']
        sig = math.sqrt(df['chi2_err'] ** 2 + hmc['chi2_err'] ** 2)
        nsig = abs(df['chi2'] - hmc['chi2']) / sig if sig > 0 else float('nan')
        print(f"\n  COMPARAISON A LA VERITE (HMC)")
        print(f"    chi2 : modele {df['chi2']:.5f}  HMC {hmc['chi2']:.5f}  "
              f"ecart {d_hmc:+.2f} %  ({nsig:.1f} sigma)")
        print(f"    U4   : modele {df['binder_mode0']:+.5f}  "
              f"HMC {hmc['U4']:+.5f}")
        if chi2_hartree:
            print(f"    Rappel : Hartree donne {chi2_hartree:.5f}. Si le modele "
                  f"colle a Hartree\n    plutot qu'a HMC, les sondes ne "
                  f"contraignent que les 2 premiers moments.")
    else:
        print("\n  Sans --hmc_ref, juge sur chi2_dev_hartree : une valeur proche")
        print("  de 0 signale une solution gaussienne, donc un echec.")

    res = {'config': vars(a), 'dim': dim, 'final': df,
           'hartree_chi2': chi2_hartree, 'hmc': hmc, 'history': hist}
    jp = os.path.join(a.outdir, f"mm_ksd_{a.space_dim}d_m2{a.m2}_lam{a.lam}"
                                f"_nm{a.n_modes}_{a.model}_{a.loss}.json")
    with open(jp, 'w') as f:
        json.dump(res, f, indent=2)
    print(f"\nResultats -> {jp}")


if __name__ == "__main__":
    main()
