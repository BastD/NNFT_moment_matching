"""Catalogue de sondes de Schwinger-Dyson pour phi^4 regularise (base de Fourier).
==================================================================================
Pour une direction h et une observable O(c), l'identite SD exacte de la theorie regularisee
    R_h[O] = < O (h . grad_c S) - h . grad_c O > = 0
avec S l'action de moment_matching_phi4.py (exacte sur la grille 4N+1) et c les coefficients
dans la base orthonormee e_a. Ce module ne contient que les sondes ; il sert
  * au diagnostic (probe_sd_residuals.py : z-scores sur les generateurs entraines, HMC en
    controle nul) ;
  * a l'entrainement (train_fisher_phi4.py --objective probes / fisher+probes : residus
    differentiables par rapport aux echantillons, normalises par leur bruit).

Familles (toutes impaires sous phi -> -phi : les paires sont trivialement nulles pour un
generateur Z2-symetrique) :
  Locales, h = P_Lambda delta_y (sonde ponctuelle projetee), moyennees sur y :
    L1, L3, L5, L7 : O = phi(y+r)^n
        T1 = < phi(y+r)^n g(y) >,  T2 = n K(r) < phi^(n-1) >
    B12 : O = phi(y) phi(y+r)^2
        T1 = < phi(y) phi(y+r)^2 g(y) >,  T2 = K(0) <phi^2> + 2 K(r) < phi(y) phi(y+r) >
    B21 : O = phi(y)^2 phi(y+r)
        T1 = < phi(y)^2 phi(y+r) g(y) >,  T2 = 2 K(0) < phi(y) phi(y+r) > + K(r) <phi^2>
  avec g(x) = sum_a e_a(x) dS/dc_a la derivee fonctionnelle projetee et K(r) = sum_a e_a(0) e_a(r)
  le noyau du projecteur P_Lambda. Les separations r de la grille sont regroupees par classes
  de symetrie du carre (|dx|, |dy| periodiques, ordonnes) : 28 classes pour N = 3.
  En modes, h = e_a, regroupees par couches de k^2 :
    M1, M3, M5 : O = c_a^n          T1 = < c_a^n dS/dc_a >,      T2 = n < c_a^(n-1) >
    Ma00       : O = c_a c_0^2 (a!=0), h = e_a :  T1 = < c_a c_0^2 dS/dc_a >,  T2 = < c_0^2 >
    M0aa       : O = c_0 c_a^2 (a!=0), h = e_0 :  T1 = < c_0 c_a^2 dS/dc_0 >,  T2 = < c_a^2 >
Pour chaque echantillon, A = T1 - T2 a une moyenne nulle sous la vraie loi.

L'action et son gradient sont recalcules en interne (verifie contre l'autograd de
compute_action par check_gradient) : pas de passe autograd, et la precision (float64 pour le
diagnostic, float32 pour l'entrainement) est choisie par dtype.
"""
import math

import numpy as np
import torch

from moment_matching_phi4 import compute_action, theta_to_phi_grid

FAMILIES = ('L1', 'L3', 'L5', 'L7', 'B12', 'B21', 'M1', 'M3', 'M5', 'Ma00', 'M0aa')


class Probes:
    """Evalue toutes les sondes sur un batch de coefficients c (B, D).

    Toutes les operations sont differentiables par rapport a c : evaluate() peut entrer
    dans une perte d'entrainement (gradients a travers les echantillons du generateur).
    """

    def __init__(self, basis, m2, lam, device='cpu', dtype=torch.float64):
        self.basis, self.m2, self.lam = basis, m2, lam
        self.device, self.dtype = torch.device(device), dtype
        d = basis.space_dim
        assert d == 2, 'catalogue ecrit pour la dimension 2'
        self.D = basis.dim
        self.V = basis.L ** d
        self.n = 4 * basis.n_modes + 1
        with torch.no_grad():
            E, _ = theta_to_phi_grid(torch.eye(self.D, device=basis.k2_vec.device), basis)
        self.E = E.to(self.device, dtype)                     # (D, n, n) : e_a(x) sur la grille
        self.w = self.V / self.n ** d                         # poids de quadrature
        gram = torch.einsum('axy,bxy->ab', self.E.double(), self.E.double()) * self.w
        self.gram_err = float((gram - torch.eye(self.D, dtype=torch.float64, device=self.device)).abs().max())
        self.k2 = basis.k2_vec.to(self.device, dtype)
        self.K = torch.einsum('a,axy->xy', self.E[:, 0, 0], self.E)   # noyau K(r), r = (x, y)
        # Classes de separations : (min(|dx|,|dy|), max(|dx|,|dy|)) periodiques
        idx = np.arange(self.n)
        dper = np.minimum(idx, self.n - idx)
        keys = {}
        cls = np.zeros((self.n, self.n), dtype=int)
        for i in range(self.n):
            for j in range(self.n):
                key = (min(dper[i], dper[j]), max(dper[i], dper[j]))
                cls[i, j] = keys.setdefault(key, len(keys))
        self.r_keys = sorted(keys, key=lambda k: keys[k])
        self.r_cls = torch.tensor(cls.reshape(-1), device=self.device)
        self.n_cls = len(keys)
        self.r_count = torch.bincount(self.r_cls, minlength=self.n_cls).to(dtype)
        # Couches de k^2 pour les familles en modes
        k2r = np.round(basis.k2_vec.detach().cpu().double().numpy(), 8)
        self.shells, shell_of = np.unique(k2r, return_inverse=True)
        self.shell_of = torch.tensor(shell_of, device=self.device)
        self.n_sh = len(self.shells)
        self.sh_count = torch.bincount(self.shell_of, minlength=self.n_sh).to(dtype)
        self.names = self._names()
        self.family = np.array([nm.split()[0] for nm in self.names])

    def _names(self):
        names = []
        for fam in ('L1', 'L3', 'L5', 'L7', 'B12', 'B21'):
            names += [f'{fam} r=({a},{b})' for a, b in self.r_keys]
        for fam in ('M1', 'M3', 'M5'):
            names += [f'{fam} k2={k:.2f}' for k in self.shells]
        names += [f'Ma00 k2={k:.2f}' for k in self.shells[1:]]
        names += [f'M0aa k2={k:.2f}' for k in self.shells[1:]]
        return names

    def mask(self, families):
        """Masque booleen (n_probes,) des sondes appartenant a `families`."""
        unknown = set(families) - set(FAMILIES)
        if unknown:
            raise ValueError(f'familles inconnues : {sorted(unknown)} (disponibles : {FAMILIES})')
        return torch.tensor(np.isin(self.family, list(families)), device=self.device)

    def grad_S(self, c):
        """phi sur la grille et dS/dc_a : (k_a^2 + m2) c_a + 4 lam w sum_x phi^3 e_a."""
        phi = torch.einsum('ba,axy->bxy', c, self.E)
        return phi, (self.k2 + self.m2) * c + 4 * self.lam * self.w * torch.einsum(
            'bxy,axy->ba', phi ** 3, self.E)

    def check_gradient(self):
        """Ecart relatif max entre grad_S et l'autograd de compute_action (float32)."""
        c = torch.randn(64, self.D) * 0.5
        t = c.clone().requires_grad_(True)
        basis_dev = self.basis.k2_vec.device
        ref, = torch.autograd.grad(compute_action(t.to(basis_dev), self.basis, self.m2, self.lam).sum(), t)
        _, mine = self.grad_S(c.to(self.device, self.dtype))
        return float((mine.cpu().double() - ref.double()).abs().max() / ref.abs().max())

    def _corr(self, F, G):
        """mean_y F(y + r) G(y) pour toutes les separations r : (B, n, n)."""
        return torch.fft.ifft2(torch.fft.fft2(F) * torch.fft.fft2(G).conj()).real / self.n ** 2

    def _by_class(self, X):
        """(B, n, n) -> (B, n_cls) : moyenne sur chaque classe de separations."""
        B = X.shape[0]
        out = torch.zeros(B, self.n_cls, dtype=X.dtype, device=X.device).index_add(
            1, self.r_cls, X.reshape(B, -1))
        return out / self.r_count

    def _by_shell(self, X):
        B = X.shape[0]
        out = torch.zeros(B, self.n_sh, dtype=X.dtype, device=X.device).index_add(
            1, self.shell_of, X)
        return out / self.sh_count

    def evaluate(self, c):
        """Renvoie (T1, T2), chacun (B, n_probes), dans le dtype du catalogue."""
        c = c.to(self.device, self.dtype)
        phi, dS = self.grad_S(c)
        g = torch.einsum('ba,axy->bxy', dS, self.E)
        K = self.K.unsqueeze(0)
        T1, T2 = [], []
        for p in (1, 3, 5, 7):
            T1.append(self._corr(phi ** p, g))
            T2.append(p * K * (phi ** (p - 1)).mean((1, 2), keepdim=True))
        phi2m = (phi ** 2).mean((1, 2), keepdim=True)
        cphi = self._corr(phi, phi)                               # < phi(y + r) phi(y) >
        T1.append(self._corr(phi ** 2, phi * g))                  # B12
        T2.append(self.K[0, 0] * phi2m + 2 * K * cphi)
        T1.append(self._corr(phi, phi ** 2 * g))                  # B21
        T2.append(2 * self.K[0, 0] * cphi + K * phi2m)
        T1 = [self._by_class(x) for x in T1]
        T2 = [self._by_class(x) for x in T2]
        for p in (1, 3, 5):                                       # modes
            T1.append(self._by_shell(c ** p * dS))
            T2.append(self._by_shell(p * c ** (p - 1)))
        c0sq = c[:, :1] ** 2
        T1.append(self._by_shell(c * c0sq * dS)[:, 1:])           # Ma00
        T2.append(self._by_shell(c0sq.expand_as(c))[:, 1:])
        T1.append(self._by_shell(c[:, :1] * c ** 2 * dS[:, :1])[:, 1:])   # M0aa
        T2.append(self._by_shell(c ** 2)[:, 1:])
        return torch.cat(T1, 1), torch.cat(T2, 1)

    def residuals(self, c, mask=None):
        """A = T1 - T2 par echantillon, restreint a `mask` : (B, n_selectionnees)."""
        T1, T2 = self.evaluate(c)
        A = T1 - T2
        return A if mask is None else A[:, mask]

    @torch.no_grad()
    def noise_scale(self, sampler, n_samples=65536, batch=8192, mask=None):
        """Ecart-type par echantillon de A sous `sampler(n) -> c`, pour normaliser les residus.

        Estime UNE fois (par exemple sous la gaussienne de Hartree de depart) puis fige :
        une normalisation qui suivrait le generateur deplacerait les zeros de la perte.
        """
        s1 = s2 = None
        done = 0
        while done < n_samples:
            nb = min(batch, n_samples - done)
            A = self.residuals(sampler(nb), mask).double()
            s1 = A.sum(0) if s1 is None else s1 + A.sum(0)
            s2 = (A ** 2).sum(0) if s2 is None else s2 + (A ** 2).sum(0)
            done += nb
        var = (s2 / done - (s1 / done) ** 2).clamp_min(0.0)
        scale = var.sqrt()
        if not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError('normalisation des sondes non exploitable')
        return scale.to(self.dtype)
