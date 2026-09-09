"""
Moment matching via Schwinger-Dyson residuals — ETAPE 1
========================================================
Champ libre (lambda = 0), architecture spectrale (lineaire en theta).

Ce qu'on apprend : p_beta(theta), la densite sur les PARAMETRES.
Ce qui est gele  : l'architecture F(x;theta) = sum_a theta_a e_a(x).

La cible exacte est connue : p(theta) gaussienne centree de variance
    sigma_a^2 = 1 / (k_a^2 + m^2)
ce qui donne le test de sanite du pipeline. Si --model diag_gauss ne
converge pas vers ces sigma_a, c'est un bug et non une limitation.

Aucun determinant induit sqrt(det G) n'apparait : la perte ne fait
intervenir que des ESPERANCES d'observables, jamais une densite en espace
des champs. C'est precisement ce qui rendra l'architecture libre a
l'etape 4.

Residus de Schwinger-Dyson utilises (w_a = k_a^2 + m^2) :
    R1_a   = w_a <theta_a>                                    (sonde O = 1)
    R2_ab  = w_a <theta_a theta_b> - delta_ab                  (sonde O = Pi_b)
    R4_ab  = w_a <theta_a theta_b^3> - 3 delta_ab <theta_b^2>  (sonde O = Pi_b^3)

R1 et R2 servent a l'entrainement, R4 est tenu HORS de la perte et sert de
validation croisee. C'est le diagnostic principal en l'absence d'ESS.

Estimateur non biaise : R^2 est estime par le PRODUIT de deux mini-batches
independants. L'estimateur naif E[R_hat^2] = R^2 + Var(R_hat) recompense la
reduction de variance autant que la reduction du residu.

Usage :
    python moment_matching_free.py --space_dim 2 --n_modes 3 --m2 1.0
    python moment_matching_free.py --model flow --n_epochs 4000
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
# 1. Spectre : w_a = k_a^2 + m^2
# =============================================================================

def build_k2(n_modes, L, space_dim):
    """|k|^2 par mode, meme convention d'indexation que FourierBasis :
    indice 1D 0 -> constante, 2j-1 -> cos(2 pi j x / L), 2j -> sin(...)."""
    d1 = 1 + 2 * n_modes
    f = (2.0 * math.pi / L) ** 2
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
    return torch.tensor(k2, dtype=torch.float32)


# =============================================================================
# 2. Generateurs p_beta(theta)
# =============================================================================

class DiagGauss(nn.Module):
    """Gaussienne diagonale centree. La solution exacte du champ libre est
    DANS cette famille, donc c'est le modele du test de sanite."""

    def __init__(self, dim, init_log_std=0.0):
        super().__init__()
        self.log_std = nn.Parameter(torch.full((dim,), float(init_log_std)))

    def sample(self, n):
        eps = torch.randn(n, self.log_std.numel(), device=self.log_std.device)
        return eps * self.log_std.exp()

    @torch.no_grad()
    def std(self):
        return self.log_std.exp().detach()


class AffineCoupling(nn.Module):
    def __init__(self, dim, hidden, mask_even):
        super().__init__()
        self.dim, self.mask_even = dim, mask_even
        h = dim // 2
        o = dim - h
        inp, out = (h, 2 * o) if mask_even else (o, 2 * h)
        self.net = nn.Sequential(
            nn.Linear(inp, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, out))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        h = self.dim // 2
        z1, z2 = z[:, :h], z[:, h:]
        cond = z1 if self.mask_even else z2
        ls, t = self.net(cond).chunk(2, 1)
        ls = torch.tanh(ls) * 0.5
        if self.mask_even:
            return torch.cat([z1, z2 * torch.exp(ls) + t], 1)
        return torch.cat([z1 * torch.exp(ls) + t, z2], 1)

class MLPSampler(nn.Module):
    def __init__(self, dim, hidden=256, depth=3):
        super().__init__()
        layers, d = [], dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, dim)]
        self.net = nn.Sequential(*layers)
        self.log_scale = nn.Parameter(torch.zeros(dim))   # voie directe pour le rescaling
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def sample(self, n):
        eps = torch.randn(n, self.log_scale.numel(), device=self.log_scale.device)
        return (eps + self.net(eps)) * self.log_scale.exp()

class FlowModel(nn.Module):
    """RealNVP affine. On n'utilise QUE l'echantillonnage : aucun log-det
    n'est requis par le moment matching (contrairement a la reverse-KL)."""

    def __init__(self, dim, n_layers=8, hidden=128, base_std=None):
        super().__init__()
        self.dim = dim
        if base_std is None:
            base_std = torch.ones(dim)
        self.register_buffer("base_std", base_std.float())
        self.layers = nn.ModuleList(
            [AffineCoupling(dim, hidden, mask_even=(i % 2 == 0))
             for i in range(n_layers)])
        for i in range(n_layers):
            perm = torch.randperm(dim)
            self.register_buffer(f"perm_{i}", perm)
            self.register_buffer(f"inv_{i}", torch.argsort(perm))

    def sample(self, n):
        x = torch.randn(n, self.dim, device=self.base_std.device) * self.base_std
        for i, layer in enumerate(self.layers):
            x = x[:, getattr(self, f"perm_{i}")]
            x = layer(x)
            x = x[:, getattr(self, f"inv_{i}")]
        return x


# =============================================================================
# 3. Residus de Schwinger-Dyson
# =============================================================================
#
# Architecture spectrale : Pi_a[phi] = theta_a et D_a[phi] = w_a theta_a.
# Pour une architecture generale, seules ces deux quantites changent ; toute
# la machinerie ci-dessous est inchangee. C'est le point d'extension.

def sd_residuals(theta, w, eye, want_quartic=False):
    """Renvoie (R1, R2, R4) estimes sur le batch theta (n, dim).

    R1 : (dim,)      w_a <theta_a>
    R2 : (dim, dim)  w_a <theta_a theta_b> - delta_ab
    R4 : (dim, dim)  w_a <theta_a theta_b^3> - 3 delta_ab <theta_b^2>
    """
    n = theta.shape[0]
    mu = theta.mean(0)
    C = theta.T @ theta / n
    R1 = torch.sqrt(w) * mu 
    R2 = w[:, None] * C - eye
    R4 = None
    if want_quartic:
        M = theta.T @ (theta ** 3) / n
        var = torch.diagonal(C)
        R4 = w[:, None] * M - 3.0 * eye * var[None, :]
    return R1, R2, R4


def paired_loss(model, batch_size, w, eye, omega):
    """Perte non biaisee : produit de deux batches independants.

    E[R_hat^(1) * R_hat^(2)] = R^2 exactement, alors que E[R_hat^2] serait
    surestime de Var(R_hat) et recompenserait la concentration.
    """
    th_a = model.sample(batch_size)
    th_b = model.sample(batch_size)
    R1a, R2a, _ = sd_residuals(th_a, w, eye)
    R1b, R2b, _ = sd_residuals(th_b, w, eye)
    loss_1 = (omega * R1a * R1b).sum()
    loss_2 = (omega[:, None] * R2a * R2b).sum()
    return loss_1 + loss_2, th_a


# =============================================================================
# 4. Diagnostics
# =============================================================================

@torch.no_grad()
def diagnostics(model, w, eye, omega, n_samples, batch_size, sigma_exact):
    """Residus d'entrainement, residu de VALIDATION (quartique, hors perte),
    et ecart aux sigma exacts."""
    model.eval()
    chunks = []
    done = 0
    while done < n_samples:
        nb = min(batch_size, n_samples - done)
        chunks.append(model.sample(nb))
        done += nb
    theta = torch.cat(chunks)
    R1, R2, R4 = sd_residuals(theta, w, eye, want_quartic=True)

    train_res = float((omega * R1 ** 2).sum() + (omega[:, None] * R2 ** 2).sum())
    val_res = float((omega[:, None] * R4 ** 2).sum())

    sigma = theta.std(0)
    rel = (sigma - sigma_exact).abs() / sigma_exact
    # cumulant de Binder du mode zero : detecte une derive non gaussienne
    t0 = theta[:, 0]
    m2 = float((t0 ** 2).mean())
    u4 = 1.0 - float((t0 ** 4).mean()) / (3.0 * m2 ** 2) if m2 > 1e-15 else float('nan')

    model.train()
    return {
        'train_residual': train_res,
        'val_residual_quartic': val_res,
        'sigma_rel_err_max': float(rel.max()),
        'sigma_rel_err_mean': float(rel.mean()),
        'binder_mode0': u4,
    }


# =============================================================================
# 5. Entrainement
# =============================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--space_dim", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--L", type=float, default=6.0)
    p.add_argument("--n_modes", type=int, default=3)
    p.add_argument("--m2", type=float, default=1.0,
                   help="Masse au carre. DOIT etre > 0 : a lambda=0 la theorie "
                        "libre n'est definie que pour m2 > 0 (le mode zero a "
                        "k^2 = 0, donc variance 1/m2).")
    p.add_argument("--model", choices=["diag_gauss", "flow"], default="diag_gauss")
    p.add_argument("--n_flow_layers", type=int, default=8)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--n_epochs", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--init_log_std", type=float, default=0.0,
                   help="Init des log-sigma (diag_gauss). 0.0 = sigma=1, "
                        "volontairement LOIN de la solution.")
    p.add_argument("--n_val_samples", type=int, default=50000)
    p.add_argument("--print_every", type=int, default=250)
    p.add_argument("--outdir", type=str, default="output_mm")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    if a.m2 <= 0:
        raise SystemExit("--m2 doit etre > 0 pour la theorie libre (mode zero).")

    dev = ("cuda:0" if torch.cuda.is_available() else "cpu") \
        if a.device == "auto" else a.device
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.outdir, exist_ok=True)

    k2 = build_k2(a.n_modes, a.L, a.space_dim).to(dev)
    w = k2 + a.m2                      # w_a = k_a^2 + m^2
    dim = w.numel()
    eye = torch.eye(dim, device=dev)
    #omega = 1.0 / w                    # preconditionnement : sinon les grands k dominent
    omega = torch.ones_like(w)  
    sigma_exact = 1.0 / torch.sqrt(w)  # LA reponse, utilisee seulement en diagnostic

    print(f"Device: {dev}")
    print(f"{a.space_dim}D champ libre, m2={a.m2}, n_modes={a.n_modes}, dim={dim}")
    print(f"sigma exact dans [{sigma_exact.min():.4f}, {sigma_exact.max():.4f}]")
    print(f"Modele: {a.model}")

    if a.model == "diag_gauss":
        model = DiagGauss(dim, a.init_log_std).to(dev)
    else:
        #model = FlowModel(dim, a.n_flow_layers, a.hidden_dim).to(dev)
        model = MLPSampler(dim, a.n_flow_layers, a.hidden_dim).to(dev)
    print(f"Params: {sum(q.numel() for q in model.parameters())}")

    d0 = diagnostics(model, w, eye, omega, a.n_val_samples, a.batch_size, sigma_exact)
    print(f"Init: train_res={d0['train_residual']:.4e} "
          f"val_res={d0['val_residual_quartic']:.4e} "
          f"sigma_err_max={d0['sigma_rel_err_max']:.4f}")

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: 0.5 * (1 + np.cos(np.pi * e / max(a.n_epochs, 1))))

    hist = {'loss': [], 'train_residual': [], 'val_residual_quartic': [],
            'sigma_rel_err_max': []}

    for epoch in (pbar := tqdm(range(a.n_epochs), desc="MM", unit="ep")):
        opt.zero_grad()
        loss, _ = paired_loss(model, a.batch_size, w, eye, omega)
        if not torch.isfinite(loss):
            print(f"\n[{epoch+1}] loss non finie, arret.")
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step()
        sched.step()

        hist['loss'].append(float(loss.item()))
        if (epoch + 1) % a.print_every == 0 or epoch == 0:
            d = diagnostics(model, w, eye, omega, 20000, a.batch_size, sigma_exact)
            for k in ('train_residual', 'val_residual_quartic', 'sigma_rel_err_max'):
                hist[k].append((epoch + 1, d[k]))
            pbar.write(
                f"  [{epoch+1}] loss={loss.item():+.4e} "
                f"train_res={d['train_residual']:.4e} "
                f"VAL_res={d['val_residual_quartic']:.4e} "
                f"sigma_err max={d['sigma_rel_err_max']:.4f} "
                f"mean={d['sigma_rel_err_mean']:.4f} U4={d['binder_mode0']:+.4f}")
        pbar.set_postfix_str(f"loss={loss.item():+.2e}")

    print("\nValidation finale...")
    df = diagnostics(model, w, eye, omega, a.n_val_samples, a.batch_size, sigma_exact)
    print("=" * 62)
    for k, v in df.items():
        print(f"  {k:24s} = {v:+.6e}")
    print("=" * 62)

    with torch.no_grad():
        th = torch.cat([model.sample(min(a.batch_size, a.n_val_samples))
                        for _ in range(max(a.n_val_samples // a.batch_size, 1))])
        sig = th.std(0).cpu().numpy()
    sig_ex = sigma_exact.cpu().numpy()
    order = np.argsort(-sig_ex)[:8]
    print("\n  mode |   sigma appris |    sigma exact |  err rel")
    for i in order:
        print(f"  {i:4d} | {sig[i]:14.6f} | {sig_ex[i]:14.6f} | "
              f"{abs(sig[i]-sig_ex[i])/sig_ex[i]:8.4f}")

    ok = df['sigma_rel_err_max'] < 0.05
    print(f"\n  -> {'PASS' if ok else 'FAIL'} : le moment matching "
          f"{'retrouve' if ok else 'NE retrouve PAS'} la solution exacte "
          f"(critere: err rel max < 5%).")
    print("     Le residu de validation (quartique) n'a jamais ete optimise ;")
    print("     s'il ne chute pas avec le residu d'entrainement, les sondes")
    print("     retenues sont insuffisantes.")

    res = {'config': vars(a), 'dim': dim, 'final': df,
           'sigma_learned': sig.tolist(), 'sigma_exact': sig_ex.tolist(),
           'history': hist}
    jp = os.path.join(a.outdir,
                      f"mm_free_{a.space_dim}d_m2{a.m2}_nm{a.n_modes}_{a.model}.json")
    with open(jp, 'w') as f:
        json.dump(res, f, indent=2)
    print(f"\nResultats -> {jp}")


if __name__ == "__main__":
    main()
