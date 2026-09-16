"""Moment matching pour la theorie phi^4 : identites de Schwinger-Dyson ou KSD.
===========================================================================
ORGANISATION DU FICHIER
===========================================================================
  1. Base de Fourier, action, sondes de champ      -> tout ce qui touche phi
  2. Residus SD et perte associee                  -> R1, R2, R4, R6
  3. KSD (noyau, U-statistique, symetrie Z2)
  4. Generateurs p_beta(theta)
  5. References : Hartree (1 boucle) et HMC (verite)
  6. Diagnostics a haute statistique
  7. Signal et bruit du gradient a parametres fixes
  8. Main : options, boucle d'entrainement, sorties
===========================================================================
CONVENTIONS
===========================================================================
Action :
    S = int dx [ 1/2 (d phi)^2 + 1/2 m^2 phi^2 + lambda phi^4 ]
et NON lambda phi^4 / 4. Une chaine HMC comparee avec l'autre convention
echantillonne une theorie differente d'un facteur 24 sur le couplage.
Le champ est parametre par ses modes de Fourier reels dans une base
ORTHONORMEE {e_a} sur [0,L]^d :
    phi(x) = sum_a theta_a e_a(x),      int e_a e_b = delta_ab.
Deux consequences utilisees partout :
  * Pi_a := int e_a phi = theta_a exactement ;
  * D_a  := int e_a dS/dphi = dS/dtheta_a exactement.
C'est vrai UNIQUEMENT parce que la parametrisation est une isometrie. Pour
un reseau general il faudrait projeter explicitement les deux quantites, et
c'est le seul endroit du fichier a changer.
Le score de la cible est s = -D, sans constante de normalisation.
===========================================================================
IDENTITES DE SCHWINGER-DYSON
===========================================================================
Pour toute sonde O(theta) reguliere, l'integration par parties dans
l'integrale de chemin donne exactement
    < D_a O > = < dO / dtheta_a >.                                    (*)
Le fichier en implemente quatre niveaux, tous ecrits en coordonnees
BLANCHIES z_a = Pi_a / sigma_a et Dz_a = sigma_a D_a, avec sigma FIXE
(covariance de Hartree si elle existe, covariance libre sinon). Le
blanchiment est un changement de coordonnees a sigma constant : il ne
remplace pas la cible par Hartree et ne deplace aucun zero de (*).
    O = 1            ->  R1_a  = <Dz_a>
    O = z_b          ->  R2_ab = <Dz_a z_b> - delta_ab
    O = H3(z_b)      ->  R4_ab = <Dz_a H3(z_b)> - 3 delta_ab <z_b^2 - 1>
                         avec H3(z) = z^3 - 3z
    O_b = T_b / n3_b ->  R6_ab = <Dz_a O_b> - 3 sigma_a W_ab / n3_b
                         T_b = int e_b phi^3, pour TOUS les modes b
                         W_ab = int e_a e_b <phi^2>
POURQUOI R6. Hartree satisfait R2=0 mais ne satisfait en general pas ces
identites cubiques a lambda>0. Elles sondent des correlations jusqu'a six
points avec melange des modes. Une hierarchie SD tronquee ne garantit
cependant pas a elle seule l'identification de toute la distribution.
La derivee de la sonde est exactement :
    dT_b/dtheta_a = 3 int e_a e_b phi^2.
Avec e_0 = 1/sqrt(V), la colonne b=0 contient l'ancienne sonde mono-mode :
    T_0 = (int phi^3)/sqrt(V),
    dT_0/dtheta_a = (3/sqrt(V)) int e_a phi^2.
n3_b est l'ecart-type de T_b sous la reference gaussienne. Le vecteur n3
est estime UNE SEULE FOIS, puis fige. La variable cubic_scale contient
desormais ce vecteur de DENOMINATEURS, et non l'ancien multiplicateur c3.
Verification independante de la projection, pour chaque mode b :
    4 lambda T_b = D_b - (k_b^2 + m^2) theta_b.
La base sur la grille est obtenue par theta_to_phi_grid(I), puis les
projections T_b et W_ab par contractions. W est lineaire en phi^2 : on
moyenne la grille avant de contracter, sans tenseur (batch, dim, dim).
R6 est maintenant une matrice (dim, dim). Le poids --w6 multiplie la SOMME
sur toutes ses composantes ; son echelle differe de la version mono-mode.
===========================================================================
ESTIMATEURS
===========================================================================
||R||^2 calcule sur un seul echantillon de n tirages est biaise vers le
haut de tr Cov(R_hat) = N_comp * sigma^2 / n. Pour R4, N_comp = 2401 et
sigma ~ sqrt(6) : a n = 1e6 ce biais vaut ~0.02, du meme ordre que le
signal cherche, et il derive avec les parametres du modele, donc il
fabrique de fausses tendances. sd_loss croise donc DEUX batches
independants :
    E[ R_a . R_b ] = ||R||^2   exactement.
Meme logique pour la KSD, qui est une U-statistique excluant i = j.
===========================================================================
OPTIONS QUI CHANGENT LA PHYSIQUE DU RUN
===========================================================================
--w4 / --w6 : poids de ||R4||^2 et ||R6||^2. A --w4 0 --w6 0 la perte se
  reduit a R1 et R2, dont Hartree est solution exacte : le run ne peut
  alors RIEN trouver d'autre que Hartree.
--z2 : chaque configuration recoit un signe GLOBAL aleatoire. La
  distribution echantillonnee devient q_sym = (q + q_reflechie)/2, ce qui
  est exact puisque la cible est paire. Deux consequences :
    * la KSD moyenne analytiquement sur les signes (Rao-Blackwell) ;
    * E[R1] = 0 devient une identite exacte (sonde impaire, cible paire),
      donc le terme R1 de la perte SD n'apporte plus que de la variance.
      --sd_drop_r1 le retire.
--accum K : K sous-batches accumules avant opt.step(). Outil de MEMOIRE.
  Pour une U-statistique, K sous-batches de B ont
      Var = 4 zeta1 / (KB) + K * 2 zeta2 / (KB)^2
  contre 4 zeta1 / N + 2 zeta2 / N^2 pour un unique batch de N = KB :
  jamais mieux. La perte SD etant lineaire en B, K > 1 ne s'y justifie
  jamais ; la KSD etant en O(B^2) memoire, c'est parfois la seule voie.
--grad_diag_batches : mesure signal et bruit du gradient a parametres
  GELES. Ne fait aucun pas d'optimisation et restaure l'etat aleatoire.
  Le SNR du pas reel vaut snr_per_batch * sqrt(accum).
Reprise d'un checkpoint : --init_from out/model_latest.pt, en redonnant
les MEMES options d'action et d'architecture (elles sont conservees dans
out/model_latest_config.json ; le .pt ne contient que les poids).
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
# 1. Base de Fourier, action, sondes de champ
# =============================================================================
class FourierBasis(nn.Module):
    """Base de Fourier reelle orthonormee sur [0,L]^d.
    Indexation 1D :  0     -> 1/sqrt(L)                     (mode constant)
                     2j-1  -> sqrt(2/L) cos(2 pi j x / L)
                     2j    -> sqrt(2/L) sin(2 pi j x / L)
    En dimension d, la base est le produit tensoriel de d copies, indexee en
    ordre C : l'indice global 0 est donc le mode constant, e_0 = 1/sqrt(V),
    et k2_vec[0] = 0. Les deux faits sont utilises par la sonde R6.
    Buffers :
      k2_vec  (dim,)          -> k_a^2 pour chaque mode
      _M_1d   (2N+1, dim_1d)  -> passage base reelle cos/sin -> modes de
                                 Fourier complexes, par axe
    """
    def __init__(self, n_modes, L, space_dim):
        super().__init__()
        self.n_modes, self.L, self.space_dim = n_modes, L, space_dim
        self.dim_1d = 1 + 2 * n_modes      # modes par axe
        self.dim = self.dim_1d ** space_dim
        d1 = self.dim_1d
        f = (2 * math.pi / L) ** 2
        k2 = []
        # (i+1)//2 convertit l'indice reel en numero d'harmonique : les
        # indices 2j-1 (cos) et 2j (sin) partagent le meme |k|.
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
        # cos_j = (e^{ijx} + e^{-ijx})/2, sin_j = (e^{ijx} - e^{-ijx})/(2i),
        # avec le facteur sqrt(2/L) de normalisation.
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
    """theta -> phi evalue sur une grille (n_pad)^d, avec n_pad = 4N+1.
    n_pad = 4N+1 est le SEUIL MINIMAL pour que la somme de Riemann soit
    exacte : phi a des modes jusqu'a N, donc phi^4 et e_a phi^3 jusqu'a 4N,
    et il faut n_pad > 4N pour eviter le repliement. Verifie numeriquement :
    3N+1 -> 23 % d'erreur, 4N+1 -> erreur machine (5.7e-16).
    Renvoie (phi, n_pad). Le facteur n_pad^d compense la normalisation 1/n^d
    de torch.fft.ifftn, de sorte que phi(x) = sum_k A_k exp(2i pi k x / n).
    """
    d = basis.space_dim
    n_pad = 4 * basis.n_modes + 1
    batch, d1, M = theta.shape[0], basis.dim_1d, basis._M_1d
    arr = theta.view(*([batch] + [d1] * d)).to(torch.cfloat)
    # Un tensordot par axe : base reelle -> modes complexes. La permutation
    # remet l'axe transforme a sa place, les suivants restent alignes.
    for mu in range(d):
        arr = torch.tensordot(arr, M.T, dims=([mu + 1], [0]))
        nd = arr.ndim
        arr = arr.permute(*(list(range(mu + 1)) + [nd - 1]
                            + list(range(mu + 1, nd - 1))))
    if n_pad > basis.n_fft:
        pt = n_pad - basis.n_fft
        arr = torch.nn.functional.pad(arr, [pt // 2, pt - pt // 2] * d)
    fd = tuple(range(1, d + 1))
    phi = torch.fft.ifftn(torch.fft.ifftshift(arr, dim=fd), dim=fd).real
    return phi * (n_pad ** d), n_pad

def compute_action(theta, basis, m2, lam):
    """S(theta), exacte (pas d'erreur de discretisation) grace a n_pad=4N+1."""
    d = basis.space_dim
    V = basis.L ** d
    S = 0.5 * ((basis.k2_vec.unsqueeze(0) + m2) * theta ** 2).sum(1)
    if lam == 0.0:
        return S
    phi, n_pad = theta_to_phi_grid(theta, basis)
    return S + lam * (phi ** 4).sum(dim=tuple(range(1, d + 1))) * (V / n_pad ** d)

def field_probes(theta, basis, m2, lam, want_cubic=False, create_graph=True):
    """Un seul passage sur la grille pour tout ce dont les pertes ont besoin.
    Renvoie (Pi, D, T, P2x) :
        Pi_a       = int e_a phi      = theta_a          (base orthonormee)
        D_a        = int e_a dS/dphi  = dS/dtheta_a
        T_b        = int e_b phi^3 dx, forme (batch, dim)
        P2x        = phi^2 sur la grille aplatie, forme (batch, n_pad^d)
    T et P2x valent None si want_cubic=False. La projection utilise la base
    echantillonnee par la meme synthese FFT que le champ. La derivee de T_b
    est 3 int e_a e_b phi^2 ; sd_residuals la contracte apres moyenne du batch.
    create_graph=True est necessaire quand le resultat entre dans une perte
    dont on derivera par rapport aux parametres du modele (double backward).
    Les diagnostics utilisent False et detachent les sorties a chaque bloc.
    """
    d = basis.space_dim
    if lam == 0.0 and not want_cubic:
        # Theorie libre : D est analytique, la grille est inutile.
        return theta, (basis.k2_vec.unsqueeze(0) + m2) * theta, None, None
    V = basis.L ** d
    axes = tuple(range(1, d + 1))
    phi, n_pad = theta_to_phi_grid(theta, basis)
    meas = V / n_pad ** d                    # poids de la somme de Riemann
    S = 0.5 * ((basis.k2_vec.unsqueeze(0) + m2) * theta ** 2).sum(1)
    if lam != 0.0:
        S = S + lam * (phi ** 4).sum(axes) * meas
    D, = torch.autograd.grad(S.sum(), theta,
                             create_graph=create_graph,
                             retain_graph=(create_graph or want_cubic))
    if not want_cubic:
        return theta, D, None, None
    E, _ = basis_on_grid(basis)
    flat = phi.reshape(phi.shape[0], -1)
    T = (flat ** 3) @ E.T * meas          # (n, dim) : T_b = int e_b phi^3
    P2x = (flat ** 2)                     # (n, n_pad^d) : phi^2(x)
    return theta, D, T, P2x

def score_and_probes(theta, basis, m2, lam, create_graph=True):
    """(Pi, D) seuls. Conserve pour la KSD et les appels historiques."""
    Pi, D, _, _ = field_probes(theta, basis, m2, lam, want_cubic=False,
                               create_graph=create_graph)
    return Pi, D
@torch.no_grad()
def cubic_probe_scale(basis, sigma_ref, m2, lam, n_samples=65536,
                      device="cpu", seed=20240917):
    """n3_b = ecart-type de T_b = int e_b phi^3 sous la gaussienne de
    covariance sigma_ref. Renvoie le vecteur n3 (dim,), fige."""
    if n_samples < 2:
        raise ValueError("La normalisation cubique demande au moins 2 tirages.")
    E, meas = basis_on_grid(basis)
    gen = torch.Generator(device='cpu').manual_seed(seed)
    s1 = torch.zeros(basis.dim, device=device)
    s2 = torch.zeros(basis.dim, device=device)
    done, bs = 0, 8192
    while done < n_samples:
        nb = min(bs, n_samples - done)
        eps = torch.randn(nb, basis.dim, generator=gen).to(device)
        with torch.no_grad():
            phi, _ = theta_to_phi_grid(eps * sigma_ref.unsqueeze(0), basis)
            T = (phi.reshape(nb, -1) ** 3) @ E.T * meas
            s1 += T.sum(0)
            s2 += (T ** 2).sum(0)
        done += nb
    var = (s2 / done - (s1 / done) ** 2).clamp_min(0.0)
    n3 = torch.sqrt(var)
    if not torch.isfinite(n3).all() or (n3 <= 0).any():
        raise SystemExit("Normalisation de la sonde cubique non exploitable.")
    return n3.detach()
def basis_on_grid(basis):
    """E de forme (dim, n_pad^d) : les e_a evaluees sur la grille, plus la
    mesure de quadrature. Mise en cache sur l'objet basis.
    On passe par theta_to_phi_grid plutot que de reconstruire les cos/sin a
    la main : la projection est alors l'adjoint EXACT de la synthese, donc
    aucune erreur possible de convention FFT, d'ifftshift ou de facteur.
    """
    if getattr(basis, '_E_grid', None) is None:
        with torch.no_grad():
            E, n_pad = theta_to_phi_grid(
                torch.eye(basis.dim, device=basis.k2_vec.device), basis)
            basis._E_grid = E.reshape(basis.dim, -1)
            basis._meas = (basis.L ** basis.space_dim) / n_pad ** basis.space_dim
    return basis._E_grid, basis._meas
# =============================================================================
# 2. Residus de Schwinger-Dyson et perte associee
# =============================================================================

def _cubic_residual_from_moments(DzY_mean, phi2_mean, basis,
                                 sigma_probe, cubic_scale):
    """Meme contraction R6 pour l'entrainement et les diagnostics.

    DzY_mean : <Dz_a T_b/n3_b>, forme (dim, dim).
    phi2_mean : <phi^2(x)>, sur la grille aplatie.
    cubic_scale : vecteur FIXE n3_b, forme (dim,).
    """
    E, meas = basis_on_grid(basis)
    W = (E * phi2_mean.unsqueeze(0)) @ E.T * meas
    return (DzY_mean
            - 3.0 * sigma_probe.unsqueeze(1) * W / cubic_scale.unsqueeze(0))

def sd_residuals(Pi, D, sigma_probe, eye, want_quartic=False,
                 T=None, phi2_proj=None, cubic_scale=None, basis=None):
    """Residus SD en coordonnees blanchies, moyennes sur le batch.
    Avec z_a = Pi_a / sigma_a et Dz_a = sigma_a D_a :
        R1_a  = <Dz_a>
        R2_ab = <Dz_a z_b> - delta_ab
        R4_ab = <Dz_a H3(z_b)> - 3 delta_ab <z_b^2 - 1>,  H3(z) = z^3 - 3z
        R6_ab = <Dz_a T_b/n3_b> - 3 sigma_a <int e_a e_b phi^2> / n3_b
    sigma_probe est FIXE et ne recoit pas de gradient : le blanchiment ne
    deplace donc aucun zero des identites SD.
    R4 et R6 sont des matrices (dim, dim). Pour R6, le nom historique
    phi2_proj designe desormais P2x, la grille phi^2 non projetee, et
    cubic_scale designe le vecteur n3 des ecarts-types de reference.
    """
    n = Pi.shape[0]
    sigma = sigma_probe.unsqueeze(0)
    z = Pi / sigma
    Dz = D * sigma
    R1 = Dz.mean(0)
    R2 = (Dz.T @ z) / n - eye
    R4 = None
    if want_quartic:
        H3 = z.pow(3) - 3.0 * z
        H2_mean = (z.square() - 1.0).mean(0)
        R4 = (Dz.T @ H3) / n - 3.0 * eye * H2_mean.unsqueeze(0)
    R6 = None
    if T is not None:
        if basis is None or phi2_proj is None or cubic_scale is None:
            raise ValueError("R6 demande basis, la grille phi^2 et le vecteur n3.")
        if T.shape != Pi.shape or cubic_scale.shape != (Pi.shape[1],):
            raise ValueError("R6 : T doit avoir la forme (batch, dim), n3 (dim,).")
        Y = T / cubic_scale.unsqueeze(0)
        R6 = _cubic_residual_from_moments(
            (Dz.T @ Y) / n, phi2_proj.mean(0), basis, sigma_probe, cubic_scale)
    return R1, R2, R4, R6

def sd_loss(model, batch_size, basis, m2, lam, sigma_probe, eye, w4=0.0,
            w6=0.0, cubic_scale=None, drop_r1=False):
    """Estimateur NON BIAISE de ||R1||^2 + ||R2||^2 + w4 ||R4||^2 + w6 ||R6||^2.
    Deux batches independants sont croises : E[R_a . R_b] = ||R||^2
    exactement. La version naive ||R_hat||^2 sur un seul batch est biaisee
    vers le haut de tr Cov(R_hat) = N_comp * sigma^2 / B, un terme du meme
    ordre que le signal cherche et qui DERIVE avec les parametres du modele,
    donc capable de fabriquer un minimum la ou il n'y en a pas.
    Consequence pratique : un pas consomme 2 * batch_size tirages.
    drop_r1 : a n'utiliser qu'avec un echantillonneur Z2, ou E[R1] = 0 est
    une identite exacte (sonde impaire, cible paire). Le terme croise
    R1a . R1b y a une moyenne nulle et n'apporte que de la variance.
    Renvoie (total, loss12, loss4, loss6) : les trois derniers separement
    pour que les diagnostics puissent suivre leurs contributions.
    """
    want_cubic = (w6 > 0.0)
    out = []
    for _ in range(2):
        th = model.sample(batch_size)
        Pi, D, T, P2x = field_probes(th, basis, m2, lam, want_cubic=want_cubic)
        out.append(sd_residuals(Pi, D, sigma_probe, eye,
                                want_quartic=(w4 > 0.0),
                                T=T, phi2_proj=P2x, cubic_scale=cubic_scale,
                                basis=basis))
    (R1a, R2a, R4a, R6a), (R1b, R2b, R4b, R6b) = out
    loss12 = (R2a * R2b).sum()
    if not drop_r1:
        loss12 = loss12 + (R1a * R1b).sum()
    loss4 = loss12.new_zeros(())
    if w4 > 0.0:
        loss4 = w4 * (R4a * R4b).sum()
    loss6 = loss12.new_zeros(())
    if w6 > 0.0:
        loss6 = w6 * (R6a * R6b).sum()
    return loss12 + loss4 + loss6, loss12, loss4, loss6

# =============================================================================
# 3. Kernelized Stein Discrepancy
# =============================================================================
def ksd_u_statistic(z, s, bandwidth=None, kernel="imq", c=1.0, beta=-0.5,
                    z2=False):
    """KSD^2 par U-statistique, avec moyenne Z2 analytique optionnelle.
        u_p(x,y) = s(x).s(y) k + s(x).grad_y k + s(y).grad_x k + div_x div_y k
        KSD^2    = sum_{i != j} u_p(z_i, z_j) / (n (n-1))
    z et s sont en coordonnees BLANCHIES (cf. ksd_loss). Aucun tenseur
    (n,n,d) n'est materialise : tout passe par des produits scalaires n x n,
    d'ou un cout memoire O(n^2) et non O(n^2 d).
    Notation : g est le scalaire tel que grad_y k = g (x-y), donc
    grad_x k = -g (x-y).
      rbf : k = exp(-r^2/2h^2),   g = k/h^2,
                                  div.div k = g (D - r^2/h^2)
      imq : k = (c^2+r^2)^beta,   g = -2 beta (c^2+r^2)^(beta-1),
                                  div.div k = g (D + 2(beta-1) r^2/(c^2+r^2))
    Avec z2=True, la cible doit etre paire et son score impair. On moyenne
    alors u(x,y) et u(x,-y) : c'est une Rao-Blackwellisation sur le signe
    global, qui supprime la variance due au tirage des signes. Les quatre
    combinaisons se reduisent a deux car s(-z) = -s(z). Aucune paire issue
    du meme tirage n'est incluse, ni (i,i) ni (i,-i).
    Le noyau doit etre FIXE pour que l'U-statistique reste non biaisee.
    L'heuristique de mediane du RBF ne l'est pas ; elle n'est conservee que
    hors mode Z2, et l'IMQ garde c et beta fixes dans tous les cas.
    """
    n, D = z.shape
    if n < 2 or s.shape != z.shape:
        raise ValueError("KSD : au moins deux points et un score par point.")
    if kernel not in ("rbf", "imq"):
        raise ValueError(f"noyau inconnu: {kernel}")
    if kernel == "imq" and (c <= 0 or not -1 < beta < 0):
        raise ValueError("IMQ : c>0 et -1<beta<0 requis.")
    zz = (z * z).sum(1)
    base = zz.unsqueeze(1) + zz.unsqueeze(0)
    dot = z @ z.T
    r2 = (base - 2.0 * dot).clamp_min(0.0)          # ||z_i - z_j||^2
    mask = ~torch.eye(n, dtype=torch.bool, device=z.device)
    h2 = None
    if kernel == "rbf":
        if bandwidth is None:
            if z2:
                raise ValueError("KSD Z2/RBF : fournir une largeur fixe.")
            with torch.no_grad():
                h2 = 0.5 * torch.median(r2[mask]).clamp_min(1e-8)
        else:
            if bandwidth <= 0:
                raise ValueError("La largeur RBF doit etre positive.")
            h2 = torch.as_tensor(bandwidth ** 2, device=z.device, dtype=z.dtype)
    def radial_terms(distance2):
        if kernel == "rbf":
            k = torch.exp(-distance2 / (2.0 * h2))
            g = k / h2
            tr = g * (D - distance2 / h2)
        else:
            u = c * c + distance2
            k = u ** beta
            g = -2.0 * beta * u ** (beta - 1.0)
            tr = g * (D + 2.0 * (beta - 1.0) * distance2 / u)
        return k, g, tr
    sz = (s * z).sum(1)
    ss = s @ s.T
    sxz = s @ z.T
    cross_base = sz.unsqueeze(1) + sz.unsqueeze(0)
    k, g, tr = radial_terms(r2)
    up = k * ss + g * (cross_base - sxz - sxz.T) + tr
    value = up[mask].sum() / (n * (n - 1))
    if not z2:
        return value
    # y -> -y et s(y) -> -s(y). Le signe est GLOBAL : les reflexions mode par
    # mode ne sont pas une symetrie de l'interaction phi^4 generale.
    # ||z_i + z_j||^2 remplace ||z_i - z_j||^2, d'ou r2_plus.
    r2_plus = (base + 2.0 * dot).clamp_min(0.0)
    kp, gp, trp = radial_terms(r2_plus)
    up_reflected = -kp * ss + gp * (cross_base + sxz + sxz.T) + trp
    reflected_value = up_reflected[mask].sum() / (n * (n - 1))
    return 0.5 * (value + reflected_value)

def ksd_loss(model, batch_size, basis, m2, lam, sigma_free,
             bandwidth=None, kernel="imq", c=1.0, beta=-0.5, z2=None):
    """KSD en coordonnees blanchies z = theta / sigma_free.
    Le blanchiment n'est pas cosmetique. Noyau isotrope a d=49, q = p
    exactement, n = 512 :
        theta brut    : KSD^2 = +0.0521 +/- 0.0304
        theta blanchi : KSD^2 = +0.0005 +/- 0.0026
    soit ~100x moins de variance. Une seule echelle ne peut pas couvrir des
    sigma_a allant de 0.22 a 1.00 : les modes IR mangent tout le budget.
    Transformation du score : z = A theta avec A = diag(1/sigma), donc
    grad_z log p_z = A^{-T} grad_theta log p_theta = sigma * (-D).
    Verification : pour p = N(0, diag(sigma^2)), D = theta/sigma^2 et
    s_z = -theta/sigma = -z, bien le score de N(0,1).
    """
    th = model.sample(batch_size)
    _, D = score_and_probes(th, basis, m2, lam)
    z = th / sigma_free
    s = -D * sigma_free
    if z2 is None:
        z2 = bool(getattr(model, 'z2_symmetry', False))
    return ksd_u_statistic(z, s, bandwidth, kernel, c, beta, z2=z2)

# =============================================================================
# 4. Generateurs p_beta(theta)
# =============================================================================
def random_global_sign(theta):
    """Un signe independant par configuration, commun a tous ses modes.
    La forme (batch, 1) est essentielle : c'est phi(x) -> -phi(x), la vraie
    symetrie Z2 de l'action. Un signe par mode ne serait pas une symetrie de
    l'interaction quartique.
    """
    signs = 2 * torch.randint(0, 2, (theta.shape[0], 1), device=theta.device) - 1
    return theta * signs.to(dtype=theta.dtype)

class DiagGauss(nn.Module):
    """Gaussienne diagonale. Sert de temoin : elle ne peut atteindre que la
    solution de Hartree, qui est solution EXACTE de R2 = 0."""
    def __init__(self, dim, z2=False):
        super().__init__()
        self.z2_symmetry = bool(z2)
        self.log_std = nn.Parameter(torch.zeros(dim))
    def sample(self, n):
        theta = torch.randn(n, self.log_std.numel(),
                            device=self.log_std.device) * self.log_std.exp()
        return random_global_sign(theta) if self.z2_symmetry else theta

class MLPSampler(nn.Module):
    """Pousse une gaussienne a travers un MLP. PAS un flow : le moment
    matching n'a besoin ni de densite, ni de log-det, ni d'inversibilite.
    log_scale separe donne une voie DIRECTE vers la partie diagonale de la
    solution ; le MLP ne s'occupe alors que des correlations inter-modes et
    de la non-gaussianite. La derniere couche est initialisee a zero, donc
    le modele demarre exactement sur la gaussienne diag(exp(log_scale)).
    (Un RealNVP echoue ici de facon insidieuse : chaque couche de couplage ne
    transforme qu'une moitie des coordonnees, donc avec n_L couches et des
    permutations aleatoires, une dimension sur 2^n_L n'est JAMAIS transformee
    et reste bloquee a la valeur du prior. A dim=49 et n_L=8 on en attend 0.2 ;
    on en a observe exactement une, avec sigma_appris/sigma_exact = 3.1 et un
    sigma_err_max identique a six chiffres entre deux runs.)
    """
    def __init__(self, dim, hidden=64, depth=2, z2=False):
        super().__init__()
        self.z2_symmetry = bool(z2)
        self.dim = dim                          # <-- necessaire dans sample()
        layers, d = [], dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, 2 * dim)]       # <-- 2*dim : echelle + decalage
        self.net = nn.Sequential(*layers)
        self.log_scale = nn.Parameter(torch.zeros(dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def sample(self, n):
        eps = torch.randn(n, self.log_scale.numel(), device=self.log_scale.device)
        #theta = (eps + self.net(eps)) * self.log_scale.exp()
        h = self.net(eps)
        theta = (eps * (1.0 + h[:, :self.dim]) + h[:, self.dim:]) * self.log_scale.exp()
        return random_global_sign(theta) if self.z2_symmetry else theta

# =============================================================================
# 5. References : Hartree (1 boucle) et HMC (verite)
# =============================================================================
def hartree_meff(k2, V, m2, lam, prefactor=12.0, n_iter=300):
    """Point fixe m2_eff = m2 + p lam G(m2_eff), G = (1/V) sum_a 1/(k_a^2+m2_eff).
    Le prefacteur 12 correspond a l'action en lam phi^4 (et non lam phi^4/4).
    Rappel : la gaussienne de covariance 1/(k^2+m2_eff) est solution EXACTE
    de l'identite SD du second moment. C'est la raison d'etre de R6.
    """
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
    """Chaine HMC sur theta avec l'action exacte : la VERITE contre laquelle
    juger. Barres d'erreur par blocs. Reference obtenue a lam=0.5 sur trois
    graines : 0.49912, 0.50001, 0.50053 (acceptance ~98 %)."""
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
        p = p - 0.5 * dt * grad_S(tn)               # leapfrog : demi-pas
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
        # phi sur la grille : le cumulant LOCAL moyenne sur les n_pad^d
        # points, d'ou une resolution ~13x meilleure que le mode zero seul.
        with torch.no_grad():
            phi, _ = theta_to_phi_grid(th, basis)
        phi = phi.reshape(-1)
        rec.append((m * m, m ** 4,
                    float((phi ** 2).mean()), float((phi ** 4).mean())))
    rec = np.array(rec)
    def blk(x):
        b = np.array_split(x, n_blocks)
        mu = np.array([bi.mean() for bi in b])
        return mu.mean(), mu.std(ddof=1) / math.sqrt(n_blocks)
    m2m, e2 = blk(rec[:, 0])
    m4m, e4 = blk(rec[:, 1])
    p2m, ep2 = blk(rec[:, 2])
    p4m, ep4 = blk(rec[:, 3])
    U4loc = 1.0 - p4m / (3.0 * p2m ** 2)
    eU4loc = math.sqrt((ep4 / (3 * p2m ** 2)) ** 2
                       + (2 * p4m * ep2 / (3 * p2m ** 3)) ** 2)
    chi2, echi = V * m2m, V * e2
    U4 = 1.0 - m4m / (3.0 * m2m ** 2)
    eU = math.sqrt((e4 / (3 * m2m ** 2)) ** 2
                   + (2 * m4m * e2 / (3 * m2m ** 3)) ** 2)
    return {'chi2': chi2, 'chi2_err': echi, 'U4': U4, 'U4_err': eU,
            'U4loc': U4loc, 'U4loc_err': eU4loc,
            'phi2': p2m, 'phi2_err': ep2,
            'acceptance': acc / n_steps}

# =============================================================================
# 6. Diagnostics a haute statistique
# =============================================================================
def diagnostics(model, basis, m2, lam, w_sqrt, eye, sigma_free,
                sigma_probe, n_samples, batch_size, chi2_hartree=None,
                sigma_ref=None, ksd_batch=0, bandwidth=None, kernel="imq",
                c=1.0, beta=-0.5, z2=None, cubic_scale=None):
    """Observables et residus sur n_samples tirages, par blocs.
    Aucun graphe autograd n'est conserve (create_graph=False), donc pas de
    pic de RAM meme a 500k echantillons. Les residus sont accumules sous
    forme de sommes brutes puis combines a la fin : c'est algebriquement
    identique a sd_residuals, sur un seul echantillon.
    ATTENTION : les normes ||R||^2 renvoyees ici sont calculees sur UN seul
    echantillon et sont donc biaisees vers le haut de N_comp sigma^2 / n. A
    n = 5e5 et N_comp = 2401 pour R4, ce biais est de l'ordre de 0.04 : ces
    chiffres servent a SUIVRE une tendance, pas a affirmer qu'un residu est
    nul. Pour une valeur non biaisee, croiser deux moities independantes
    (c'est ce que fait sd_loss).
    """
    model.eval()
    dim = basis.dim
    dev = sigma_probe.device
    want_cubic = cubic_scale is not None
    ng_tot = (4 * basis.n_modes + 1) ** basis.space_dim
    accDz = torch.zeros(dim, device=dev)
    accDzz = torch.zeros(dim, dim, device=dev)
    accDzH3 = torch.zeros(dim, dim, device=dev)
    accZ2 = torch.zeros(dim, device=dev)
    accPi2 = torch.zeros(dim, device=dev)
    accDzY = torch.zeros(dim, dim, device=dev) if want_cubic else None
    accPhi2 = torch.zeros(ng_tot, device=dev) if want_cubic else None
    sm2 = sm4 = sabs = 0.0
    sp2 = [torch.zeros(ng_tot, device=dev), torch.zeros(ng_tot, device=dev)]
    sp4 = [torch.zeros(ng_tot, device=dev), torch.zeros(ng_tot, device=dev)]
    n_half = [0, 0]
    blk_idx = 0
    n_done = 0
    while n_done < n_samples:
        nb = min(batch_size, n_samples - n_done)
        with torch.no_grad():
            th = model.sample(nb)
        # requires_grad permet de calculer D=dS/dtheta. Les sondes cubiques
        # utilisent ensuite une projection explicite sur la grille.
        th = th.detach().requires_grad_(lam != 0.0 or want_cubic)
        Pi, D, T, P2x = field_probes(th, basis, m2, lam, want_cubic=want_cubic,
                                     create_graph=False)
        Pi, D = Pi.detach(), D.detach()
        with torch.no_grad():
            g_grid, _ = theta_to_phi_grid(Pi, basis)
            g_grid = g_grid.reshape(g_grid.shape[0], -1)
            h = blk_idx % 2
            sp2[h] += (g_grid ** 2).sum(0)
            sp4[h] += (g_grid ** 4).sum(0)
            n_half[h] += g_grid.shape[0]
        blk_idx += 1
        sigma = sigma_probe.unsqueeze(0)
        z = Pi / sigma
        Dz = D * sigma
        H3 = z.pow(3) - 3.0 * z
        accDz += Dz.sum(0)
        accDzz += Dz.T @ z
        accDzH3 += Dz.T @ H3
        accZ2 += z.square().sum(0)
        accPi2 += Pi.square().sum(0)
        if want_cubic:
            Y = T.detach() / cubic_scale.unsqueeze(0)
            accDzY += Dz.T @ Y
            accPhi2 += P2x.detach().sum(0)
        m = Pi[:, 0]                      # mode constant : mbar = theta_0/sqrt(V)
        sm2 += float((m ** 2).sum())
        sm4 += float((m ** 4).sum())
        sabs += float(m.abs().sum())
        n_done += nb
    n = n_done
    V = basis.L ** basis.space_dim
    R1 = accDz / n
    R2 = accDzz / n - eye
    H2_mean = accZ2 / n - 1.0
    R4 = accDzH3 / n - 3.0 * eye * H2_mean.unsqueeze(0)
    m2m, m4m = sm2 / n, sm4 / n
    chi2 = m2m                            # chi2 = V <mbar^2> = <theta_0^2>
    def _u4loc(s2, s4, nh):
        p2x, p4x = s2 / nh, s4 / nh
        # Normalisation POINT PAR POINT avant de moyenner. La version naive
        # 1 - <phi^4>_x/(3<phi^2>_x^2) est biaisee vers le bas par Jensen des
        # que <phi^2(x)> depend de x : mesure sur un champ gaussien non
        # invariant par translation, elle donne -0.048 au lieu de 0.
        return float(1.0 - (p4x / (3.0 * p2x.clamp_min(1e-30) ** 2)).mean()), p2x
    out = {
        # Noms historiques conserves pour ne pas casser l'analyse des JSON.
        'train_residual': float(R1.square().sum() + R2.square().sum()),
        'val_residual_quartic': float(R4.square().sum()),
        'chi2': chi2,
        'chi2_err': chi2 * math.sqrt(2.0 / n),
        'abs_m': sabs / n / math.sqrt(V),
        'binder_mode0': (1.0 - m4m / (3.0 * m2m ** 2)) if m2m > 1e-15 else float('nan'),
        'binder_err': math.sqrt(96.0) / 3.0 / math.sqrt(n),
        'phi2_density': float(accPi2.sum()) / n / V,
    }
    if n_half[0] > 0 and n_half[1] > 0:
        u0, _ = _u4loc(sp2[0], sp4[0], n_half[0])
        u1, _ = _u4loc(sp2[1], sp4[1], n_half[1])
        uT, p2x = _u4loc(sp2[0] + sp2[1], sp4[0] + sp4[1], n)
        out['U4_local'] = uT
        # Une seule realisation : l'erreur fluctue elle-meme d'un facteur ~2.
        # Passer a quatre blocs si le chiffre doit etre cite.
        out['U4_local_err'] = 0.5 * abs(u0 - u1)
        out['phi2_local'] = float(p2x.mean())
        # Invariance par translation. Si ce nombre n'est pas petit, la version
        # naive serait biaisee ET le modele brise une symetrie qu'aucune des
        # sondes R2, R4, R6 ne contraint.
        out['phi2_x_spread'] = float(p2x.std() / p2x.mean().clamp_min(1e-30))
    if want_cubic:
        R6 = _cubic_residual_from_moments(
            accDzY / n, accPhi2 / n, basis, sigma_probe, cubic_scale)
        out['val_residual_cubic'] = float(R6.square().sum())
        out['r6_absmax'] = float(R6.abs().max())
    if chi2_hartree is not None:
        # Ecart du deux-points a Hartree. Ne teste PAS a lui seul la
        # gaussianite jointe : comparer aussi U4 et les residus.
        out['chi2_dev_hartree'] = 100.0 * (chi2 - chi2_hartree) / chi2_hartree
    if sigma_ref is not None:
        sig = torch.sqrt(accPi2 / n)
        rel = (sig - sigma_ref).abs() / sigma_ref
        out['sigma_rel_err_max'] = float(rel.max())
        out['sigma_rel_err_mean'] = float(rel.mean())
    if ksd_batch > 0:
        if z2 is None:
            z2 = bool(getattr(model, 'z2_symmetry', False))
        with torch.no_grad():
            th = model.sample(ksd_batch)
        th = th.detach().requires_grad_(lam != 0.0)
        _, D = score_and_probes(th, basis, m2, lam, create_graph=False)
        out['ksd2'] = float(ksd_u_statistic((th / sigma_free).detach(),
                                            (-D * sigma_free).detach(),
                                            bandwidth, kernel, c, beta, z2=z2))
    model.train()
    return out

# =============================================================================
# 7. Signal et bruit du gradient a parametres fixes
# =============================================================================
def summarize_gradient_replicates(gradients, losses):
    """Statistiques de K gradients independants d'un MEME modele.
    G est de forme (K, n_parametres). Pour gbar = mean(G) :
        noise_sq  = sum ||g_i - gbar||^2 / (K-1)        estime tr Cov(g_batch)
        signal_sq = ||gbar||^2 - noise_sq / K
                  = sum_{i != j} g_i . g_j / (K (K-1))
    La seconde forme montre pourquoi signal_sq est NON BIAISE : c'est encore
    un estimateur croise. ||gbar||^2 seul surestime le signal a K fini.
    signal_sq peut etre negatif ; on conserve sa valeur et on ne conclut pas
    a g = 0.
    Le SNR renvoye concerne UN batch, avant clipping et avant la
    transformation par Adam. Le SNR du pas reel vaut snr * sqrt(accum).
    """
    G = np.asarray(gradients, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    if G.ndim != 2 or len(G) < 4 or losses.shape != (len(G),):
        raise ValueError("Il faut au moins 4 gradients et autant de pertes.")
    if not np.isfinite(G).all() or not np.isfinite(losses).all():
        raise FloatingPointError("Gradient ou perte non fini dans le diagnostic.")
    k = len(G)
    mean = G.mean(axis=0)
    centered = G - mean
    noise_sq = float(np.square(centered).sum() / (k - 1))
    mean_sq = float(mean @ mean)
    signal_sq = mean_sq - noise_sq / k
    # Jackknife leave-one-batch-out : les K(K-1) produits scalaires ne sont
    # PAS independants, une erreur naive les traiterait comme tels.
    gram = G @ G.T
    np.fill_diagonal(gram, 0.0)
    pair_sum = float(gram.sum())
    leave_one_out = (pair_sum - 2.0 * gram.sum(axis=1)) / ((k - 1) * (k - 2))
    signal_sq_se = float(np.sqrt(
        (k - 1) / k * np.square(leave_one_out - leave_one_out.mean()).sum()
    ))
    resolved = bool(signal_sq > 0.0 and signal_sq > 2.0 * signal_sq_se)
    signal_norm = math.sqrt(signal_sq) if signal_sq > 0.0 else None
    snr = math.sqrt(signal_sq / noise_sq) if signal_sq > 0 and noise_sq > 0 else None
    return {
        'n_batches': k,
        'n_parameters': G.shape[1],
        'batch_grad_norm_mean': float(np.linalg.norm(G, axis=1).mean()),
        'mean_gradient_norm_raw': math.sqrt(mean_sq),
        'noise_rms_per_batch': math.sqrt(noise_sq),
        'noise_rms_of_mean': math.sqrt(noise_sq / k),
        'signal_sq_unbiased': signal_sq,
        'signal_sq_se_jackknife': signal_sq_se,
        'signal_norm_estimate': signal_norm,
        'signal_resolved_approx': resolved,
        'snr_per_batch_estimate': snr,
        'snr_of_mean_estimate': snr * math.sqrt(k) if snr is not None else None,
        'loss_mean': float(losses.mean()),
        'loss_se': float(losses.std(ddof=1) / math.sqrt(k)),
    }

def gradient_noise_diagnostic(model, loss_fn, n_batches=32, seed=123456):
    """Evalue loss_fn() n_batches fois sans rien modifier.
    Poids, champs .grad, buffers et etat du generateur aleatoire sont tous
    restaures. loss_fn doit tirer de NOUVEAUX batches a chaque appel et
    renvoyer un scalaire differentiable. Un seul graphe autograd vit a la
    fois ; les gradients sont copies sur CPU en float64 pour les statistiques.
    Ne pas entourer cet appel de torch.inference_mode().
    """
    if n_batches < 4:
        raise ValueError("n_batches doit etre >= 4.")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Le modele n'a aucun parametre entrainable.")
    device = params[0].device
    cuda_devices = [device.index] if device.type == 'cuda' else []
    modes = [(module, module.training) for module in model.modules()]
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    samples, losses = [], []
    try:
        # Ce MLP ne contient ni dropout ni batchnorm : eval() est identique a
        # train() pour sa distribution et son gradient.
        model.eval()
        with torch.random.fork_rng(devices=cuda_devices), torch.enable_grad():
            torch.random.default_generator.manual_seed(seed)
            if cuda_devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            for _ in range(n_batches):
                value = loss_fn()
                if not torch.isfinite(value).all():
                    raise FloatingPointError("Perte non finie pendant le diagnostic.")
                grads = torch.autograd.grad(value, params, allow_unused=True)
                flat = torch.cat([
                    (g.detach() if g is not None else torch.zeros_like(p)).reshape(-1)
                    for p, g in zip(params, grads)
                ])
                samples.append(flat.to(device='cpu', dtype=torch.float64).numpy())
                losses.append(float(value.detach().item()))
                del value, grads, flat
    finally:
        with torch.no_grad():
            for buffer, saved in buffers:
                buffer.copy_(saved)
        for module, mode in modes:
            module.training = mode
    return summarize_gradient_replicates(np.stack(samples), losses)

# =============================================================================
# 8. Main
# =============================================================================
def main():
    p = argparse.ArgumentParser()
    # --- theorie -----------------------------------------------------------
    p.add_argument("--space_dim", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--L", type=float, default=6.0)
    p.add_argument("--n_modes", type=int, default=3)
    p.add_argument("--m2", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.5,
                   help="Convention S = ... + lam*phi^4 (PAS lam/4!). "
                        "0.0 redonne la theorie libre, avec solution exacte.")
    # --- modele ------------------------------------------------------------
    p.add_argument("--model", choices=["diag_gauss", "mlp"], default="mlp")
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=2)
    # --- perte -------------------------------------------------------------
    p.add_argument("--loss", choices=["sd", "ksd", "both"], default="ksd",
                   help="sd = residus SD blanchis R1, R2, plus H3 si --w4>0 "
                        "et la sonde cubique si --w6>0. ksd = divergence de "
                        "Stein kernelisee. both = somme ponderee par "
                        "--ksd_weight.")
    p.add_argument("--w4", type=float, default=0.0,
                   help="Poids de ||R4||^2 (sonde H3 blanchie, mono-mode). "
                        "Apres blanchiment, commencer par --w4 1.")
    p.add_argument("--w6", type=float, default=0.0,
                   help="Poids de la somme des carres de R6_ab, avec "
                        "T_b=int e_b phi^3 pour TOUS les modes b. "
                        "R6 contient dim*dim composantes ; le poids n'a "
                        "plus l'echelle de l'ancienne sonde mono-mode.")
    p.add_argument("--cubic_norm_samples", type=int, default=65536,
                   help="Tirages pour estimer, une seule fois, l'echelle de "
                        "normalisation n3_b de chaque sonde cubique.")
    p.add_argument("--sd_drop_r1", action="store_true",
                   help="Retire R1 de la perte SD. Demande --z2 : E[R1]=0 y "
                        "est exact (sonde impaire, cible paire), donc le terme "
                        "croise R1a.R1b n'apporte que de la variance.")
    p.add_argument("--ksd_weight", type=float, default=1.0,
                   help="Poids de la KSD dans --loss both. Les deux pertes "
                        "n'ont PAS la meme echelle : regle-le en regardant "
                        "les deux contributions au premier pas.")
    p.add_argument("--ksd_kernel", choices=["rbf", "imq"], default="imq")
    p.add_argument("--imq_c", type=float, default=1.0)
    p.add_argument("--imq_beta", type=float, default=-0.5,
                   help="Doit etre dans (-1,0).")
    p.add_argument("--ksd_bandwidth", type=float, default=None,
                   help="h du RBF blanchi. Sans --z2 : mediane du batch par "
                        "defaut (estimateur alors biaise). Avec --z2 : largeur "
                        "fixe de reference. Ignore pour IMQ.")
    p.add_argument("--z2", action="store_true",
                   help="Signe GLOBAL aleatoire par configuration + moyenne "
                        "analytique de la KSD sur les signes.")
    # --- optimisation ------------------------------------------------------
    p.add_argument("--batch_size", type=int, default=4096,
                   help="Tirages independants par sous-batch. La KSD est "
                        "O(B^2) en temps et memoire ; la perte SD est "
                        "lineaire en B mais en consomme 2B (estimateur "
                        "apparie).")
    p.add_argument("--accum", type=int, default=1,
                   help="Sous-batches accumules avant opt.step(). Outil de "
                        "MEMOIRE : a nombre de tirages egal, accum>1 n'est "
                        "jamais meilleur qu'un unique gros batch.")
    p.add_argument("--n_epochs", type=int, default=10000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr_schedule", choices=["cosine", "constant"],
                   default="constant",
                   help="constant (warmup puis plat) : evite de GELER le "
                        "modele a un point arbitraire quand le paysage est "
                        "plat. cosine = ancien comportement.")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--threads", type=int, default=0,
                   help="Threads torch intra-op. 0 = ne touche a rien, "
                        "1 = mono-thread.")
    # --- initialisation ----------------------------------------------------
    p.add_argument("--init_hartree", action="store_true",
                   help="Initialise l'echelle diagonale avec la covariance de "
                        "Hartree. Incompatible avec --init_from.")
    p.add_argument("--init_from", type=str, default=None)
    # --- sorties et diagnostics -------------------------------------------
    p.add_argument("--n_val_samples", type=int, default=500000)
    p.add_argument("--ksd_val_batch", type=int, default=2048)
    p.add_argument("--print_every", type=int, default=250)
    p.add_argument("--hmc_ref", type=int, default=0,
                   help="Si >0, lance une chaine HMC de ce nombre de pas AVANT "
                        "l'entrainement pour obtenir la reference exacte.")
    p.add_argument("--grad_diag_batches", type=int, default=0,
                   help="0 desactive ; >=4 mesure le gradient sur ce nombre "
                        "de batches independants a parametres fixes.")
    p.add_argument("--grad_diag_every", type=int, default=1000)
    p.add_argument("--grad_diag_batch_sizes", type=int, nargs='+', default=None,
                   help="Tailles a comparer sur le MEME modele, par ex. "
                        "1024 2048 4096 8192 : la pente de log(bruit) contre "
                        "log(B) dit si l'U-statistique est degeneree.")
    p.add_argument("--grad_diag_compare_z2", action="store_true",
                   help="Avec --z2 --loss ksd, compare les estimateurs "
                        "standard et Z2 du MEME modele sur les MEMES tirages.")
    p.add_argument("--outdir", type=str, default="output_mm")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    # --- validations -------------------------------------------------------
    if not (-1.0 < a.imq_beta < 0.0):
        raise SystemExit("--imq_beta doit etre dans (-1, 0).")
    if a.w4 < 0.0 or a.w6 < 0.0:
        raise SystemExit("--w4 et --w6 doivent etre positifs ou nuls.")
    if a.grad_clip <= 0.0:
        raise SystemExit("--grad_clip doit etre strictement positif.")
    if a.init_from and a.init_hartree:
        raise SystemExit("Choisir soit --init_from, soit --init_hartree.")
    if a.grad_diag_batches not in (0,) and a.grad_diag_batches < 4:
        raise SystemExit("--grad_diag_batches doit valoir 0 ou au moins 4.")
    if a.grad_diag_every < 0 or a.n_epochs < 0:
        raise SystemExit("--grad_diag_every et --n_epochs doivent etre >=0.")
    if a.grad_diag_batch_sizes and min(a.grad_diag_batch_sizes) < 2:
        raise SystemExit("Les tailles de batch du diagnostic doivent etre >=2.")
    if a.batch_size < 2 or a.ksd_val_batch == 1 or a.ksd_val_batch < 0:
        raise SystemExit("--batch_size>=2 ; --ksd_val_batch=0 ou >=2.")
    if a.accum < 1:
        raise SystemExit("--accum doit etre >= 1.")
    if a.cubic_norm_samples < 1024:
        raise SystemExit("--cubic_norm_samples doit etre >= 1024.")
    if a.n_val_samples < 1 or a.print_every < 1:
        raise SystemExit("--n_val_samples et --print_every doivent etre >=1.")
    if a.imq_c <= 0 or (a.ksd_bandwidth is not None and a.ksd_bandwidth <= 0):
        raise SystemExit("Les echelles de noyau doivent etre positives.")
    if a.sd_drop_r1 and not a.z2:
        raise SystemExit("--sd_drop_r1 demande --z2 : sans symetrisation, "
                         "E[R1] n'est pas nul et le terme porte du signal.")
    if a.sd_drop_r1 and a.loss == 'ksd':
        raise SystemExit("--sd_drop_r1 est sans effet avec --loss ksd.")
    if a.w6 > 0.0 and a.loss == 'ksd':
        raise SystemExit("--w6 est un terme de la perte SD : utiliser "
                         "--loss sd ou --loss both.")
    if a.grad_diag_compare_z2 and not (a.z2 and a.loss == 'ksd'
                                       and a.grad_diag_batches >= 4):
        raise SystemExit("--grad_diag_compare_z2 demande --z2 --loss ksd "
                         "et --grad_diag_batches>=4.")
    if a.threads > 0:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(var, str(a.threads))
        torch.set_num_threads(a.threads)
        try:
            torch.set_num_interop_threads(a.threads)
        except RuntimeError:
            pass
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
    sigma_free = 1.0 / w_sqrt        # blanchiment KSD (theorie libre, gratuit)
    V = a.L ** a.space_dim
    print(f"Device: {dev}, threads intra-op: {torch.get_num_threads()}")
    print(f"{a.space_dim}D phi^4, m2={a.m2}, lam={a.lam}, n_modes={a.n_modes}, "
          f"dim={dim}, n_pad={4*a.n_modes+1}")
    print(f"Perte: {a.loss}" + (f", noyau: {a.ksd_kernel}"
                                if a.loss in ("ksd", "both") else ""))
    if a.loss in ("ksd", "both") and a.ksd_kernel == "imq":
        print(f"  IMQ c={a.imq_c}, beta={a.imq_beta} (--ksd_bandwidth ignore)")
    if a.accum > 1:
        draws = a.accum * a.batch_size * (2 if a.loss in ("sd", "both") else 1)
        print(f"Accumulation : {a.accum} sous-batches de {a.batch_size} "
              f"-> {draws} tirages par pas, memoire d'un sous-batch.")
    # --- references --------------------------------------------------------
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
            print(f"Reference HARTREE : m2_eff={meff:.5f}, chi2={chi2_hartree:.5f}")
            print("  Rappel : cette gaussienne est solution EXACTE de R2=0.")
        else:
            print("Pas de point fixe Hartree positif (phase brisee ?) : "
                  "comparer chi2 et U4 a un run HMC.")
    # Echelle fixe des sondes SD. Hartree n'est ici qu'un preconditionneur :
    # la cible et les identites SD restent celles de l'action exacte.
    if sigma_ref is not None:
        sigma_probe = sigma_ref.detach().clone()
        probe_source = "Hartree" if a.lam != 0.0 else "theorie libre exacte"
    else:
        sigma_probe = sigma_free.detach().clone()
        probe_source = "theorie libre"
    if (not torch.isfinite(sigma_probe).all()) or (sigma_probe <= 0.0).any():
        raise SystemExit("sigma_probe non positive ou non finie.")
    print(f"Sondes SD blanchies avec : {probe_source}.")
    # --- normalisation de la sonde cubique --------------------------------
    cubic_scale = None
    if a.w6 > 0.0:
        cubic_scale = cubic_probe_scale(
            basis, sigma_probe, a.m2, a.lam,
            n_samples=a.cubic_norm_samples, device=dev, seed=a.seed + 777)
        print(f"Sondes cubiques T_b=int e_b phi^3 actives pour les {dim} modes, "
              f"poids w6={a.w6}.")
        print(f"  R6 : matrice {dim}x{dim}, soit {dim * dim} composantes.")
        print(f"  Normalisation fixe n3_b=std(T_b)_ref : "
              f"min={cubic_scale.min().item():.6g}, "
              f"max={cubic_scale.max().item():.6g}, "
              f"mode 0={cubic_scale[0].item():.6g}.")
        print("  R6_ab = <Dz_a T_b/n3_b> - 3 sigma_a <int e_a e_b phi^2>/n3_b.")
    if a.loss in ("sd", "both") and a.w4 == 0.0 and a.w6 == 0.0:
        print("ATTENTION : --w4 0 et --w6 0. La perte se reduit a R1,R2, dont "
              "la gaussienne de Hartree est solution exacte. Ce run ne peut "
              "pas trouver autre chose que Hartree.")
    if a.z2:
        print("Z2 active : un signe global independant par configuration.")
        if a.loss in ('ksd', 'both'):
            print("  KSD : moyenne analytique sur les signes ; paires i=j exclues.")
        if a.loss in ('sd', 'both') and not a.sd_drop_r1:
            print("  SD : E[R1]=0 est exact sous Z2 ; --sd_drop_r1 retire ce "
                  "terme, qui n'apporte que du bruit.")
    if a.z2 and a.ksd_kernel == 'rbf' and a.ksd_bandwidth is None:
        # Fixe avant tout echantillonnage d'entrainement : aucune adaptation
        # au batch, ni dependance aux signes ou aux parametres du modele.
        a.ksd_bandwidth = float(torch.sqrt((sigma_probe / sigma_free).square().sum()))
        print(f"  Largeur RBF fixe de reference : h={a.ksd_bandwidth:.6g}")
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
    # --- modele ------------------------------------------------------------
    model = (DiagGauss(dim, z2=a.z2) if a.model == "diag_gauss"
             else MLPSampler(dim, a.hidden_dim, a.depth, z2=a.z2)).to(dev)
    print(f"\nModele: {a.model}, "
          f"params: {sum(q.numel() for q in model.parameters())}")
    if a.init_from:
        model.load_state_dict(torch.load(a.init_from, map_location=dev))
        model.to(dev)
        print(f"Initialise depuis {a.init_from}")
    elif a.init_hartree:
        if sigma_ref is None:
            raise SystemExit("--init_hartree demande un point fixe Hartree positif.")
        with torch.no_grad():
            if isinstance(model, DiagGauss):
                model.log_std.copy_(sigma_ref.log())
            else:
                model.log_scale.copy_(sigma_ref.log())
        print("Echelle diagonale initialisee avec la covariance de Hartree.")
    params_trainable = [q for q in model.parameters() if q.requires_grad]
    def total_loss(batch_size=None, ksd_z2=None):
        """Renvoie (total, kval, loss12, loss4, loss6).
        kval est la valeur numerique de la KSD quand elle est presente, pour
        le journal ; les trois derniers sont les termes SD, differentiables,
        utilises par le suivi de gradient.
        """
        bs = a.batch_size if batch_size is None else batch_size
        if a.loss == "sd":
            sd_total, l12, l4, l6 = sd_loss(
                model, bs, basis, a.m2, a.lam, sigma_probe, eye,
                a.w4, a.w6, cubic_scale, drop_r1=a.sd_drop_r1)
            return sd_total, None, l12, l4, l6
        k = ksd_loss(model, bs, basis, a.m2, a.lam, sigma_free,
                     a.ksd_bandwidth, a.ksd_kernel, a.imq_c, a.imq_beta,
                     z2=a.z2 if ksd_z2 is None else ksd_z2)
        if a.loss == "ksd":
            return k, float(k.detach().item()), None, None, None
        sd_total, l12, l4, l6 = sd_loss(
            model, bs, basis, a.m2, a.lam, sigma_probe, eye,
            a.w4, a.w6, cubic_scale, drop_r1=a.sd_drop_r1)
        return sd_total + a.ksd_weight * k, float(k.detach().item()), l12, l4, l6
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    if a.lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: 0.5 * (1 + np.cos(np.pi * e / max(a.n_epochs, 1))))
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: min(1.0, (e + 1) / max(a.warmup, 1)))
    def diag(n_samples):
        return diagnostics(model, basis, a.m2, a.lam, w_sqrt, eye, sigma_free,
                           sigma_probe, n_samples, a.batch_size,
                           chi2_hartree, sigma_ref,
                           ksd_batch=a.ksd_val_batch,
                           bandwidth=a.ksd_bandwidth, kernel=a.ksd_kernel,
                           c=a.imq_c, beta=a.imq_beta, z2=a.z2,
                           cubic_scale=cubic_scale)
    hist = {
        'loss': [], 'loss12': [], 'loss4_weighted': [], 'loss6_weighted': [],
        'total_grad_norm': [], 'r4_grad_norm_weighted': [],
        'diag': [], 'gradient_diagnostics': [], 'gradient_comparisons': [],
    }
    if a.grad_diag_batches:
        initial_params = torch.cat([
            q.detach().reshape(-1).to(device='cpu', dtype=torch.float64)
            for q in params_trainable
        ]).clone()
    def save_checkpoint():
        # Les cles du state_dict restent compatibles avec les anciens .pt ;
        # les options (z2, w4, w6, ...) sont sauvegardees a cote, car le .pt
        # ne contient que les poids.
        checkpoint_path = os.path.join(a.outdir, 'model_latest.pt')
        torch.save(model.state_dict(), checkpoint_path + '.tmp')
        os.replace(checkpoint_path + '.tmp', checkpoint_path)
        config_path = os.path.join(a.outdir, 'model_latest_config.json')
        with open(config_path + '.tmp', 'w', encoding='utf-8') as handle:
            json.dump(vars(a), handle, indent=2, allow_nan=False)
        os.replace(config_path + '.tmp', config_path)
    def run_gradient_diagnostics(epoch):
        if not a.grad_diag_batches:
            return
        current = torch.cat([
            q.detach().reshape(-1).to(device='cpu', dtype=torch.float64)
            for q in params_trainable
        ])
        delta = float(torch.linalg.vector_norm(current - initial_params).item())
        initial_norm = float(torch.linalg.vector_norm(initial_params).item())
        for bs in dict.fromkeys(a.grad_diag_batch_sizes or [a.batch_size]):
            flags = [False, True] if a.grad_diag_compare_z2 else [a.z2]
            rows = {}
            for use_z2 in flags:
                label = 'sd' if a.loss == 'sd' else ('z2' if use_z2 else 'standard')
                tqdm.write(f"  [grad diag {epoch}, {label}] "
                           f"{a.grad_diag_batches} batches de {bs}, "
                           f"parametres fixes...")
                # Meme seed dans les deux appels : memes bruits latents ET
                # memes signes. Seul l'estimateur KSD change, donc les deux
                # objectifs moyens sont identiques.
                row = gradient_noise_diagnostic(
                    model, lambda: total_loss(bs, ksd_z2=use_z2)[0],
                    n_batches=a.grad_diag_batches,
                    seed=a.seed + 10000019 + epoch)
                snr = row['snr_per_batch_estimate']
                row.update({
                    'epoch': epoch, 'batch_size': bs, 'accum': a.accum,
                    # Le diagnostic mesure UN sous-batch ; le pas reel en
                    # moyenne accum, d'ou le sqrt(accum).
                    'snr_per_step_estimate': (snr * math.sqrt(a.accum)
                                              if snr is not None else None),
                    'loss_type': a.loss, 'ksd_estimator': label,
                    'sampler_z2': a.z2, 'sd_drop_r1': a.sd_drop_r1,
                    'w4': a.w4, 'w6': a.w6,
                    'parameter_change_l2_since_start': delta,
                    'parameter_change_relative_since_start': (
                        delta / initial_norm if initial_norm > 0 else None),
                })
                hist['gradient_diagnostics'].append(row)
                rows[use_z2] = row
                if row['signal_resolved_approx'] and snr is not None:
                    snr_text = f"{snr:.3g}"
                elif row['signal_resolved_approx']:
                    snr_text = "bruit nul"
                else:
                    snr_text = "non_resolu"
                step_text = ""
                if a.accum > 1 and row['snr_per_step_estimate'] is not None:
                    step_text = f" SNR_pas={row['snr_per_step_estimate']:.3g}"
                tqdm.write(
                    f"  [grad diag {epoch}, B={bs}, {label}] "
                    f"norme_moyenne={row['mean_gradient_norm_raw']:.3e} "
                    f"bruit_batch={row['noise_rms_per_batch']:.3e} "
                    f"SNR_batch={snr_text}{step_text} "
                    f"signal2={row['signal_sq_unbiased']:+.3e} "
                    f"+/-{row['signal_sq_se_jackknife']:.2e} "
                    f"loss_moy={row['loss_mean']:+.3e} +/-{row['loss_se']:.2e} "
                    f"delta_params={delta:.3e}")
            if a.grad_diag_compare_z2:
                noise_std = rows[False]['noise_rms_per_batch']
                noise_z2 = rows[True]['noise_rms_per_batch']
                ratio = noise_std / noise_z2 if noise_z2 > 0 else None
                hist['gradient_comparisons'].append({
                    'epoch': epoch, 'batch_size': bs,
                    'noise_rms_standard': noise_std, 'noise_rms_z2': noise_z2,
                    'noise_ratio_standard_over_z2': ratio,
                    'same_symmetric_sampler': True, 'same_random_draws': True})
                ratio_text = f"{ratio:.2f}" if ratio is not None else 'indefini'
                tqdm.write(f"  [comparaison Z2 {epoch}, B={bs}] "
                           f"bruit_standard/bruit_Z2={ratio_text}")
        # Ecriture immediate : le diagnostic survit a une interruption.
        gradient_path = os.path.join(a.outdir, 'gradient_diagnostics.json')
        with open(gradient_path + '.tmp', 'w', encoding='utf-8') as handle:
            json.dump({'config': vars(a),
                       'diagnostics': hist['gradient_diagnostics'],
                       'comparisons': hist['gradient_comparisons']},
                      handle, indent=2, allow_nan=False)
        os.replace(gradient_path + '.tmp', gradient_path)
        save_checkpoint()
    run_gradient_diagnostics(0)
    total_grad_count = total_clip_count = 0
    total_grad_norm_sum = total_grad_norm_max = 0.0
    r4_grad_count = r4_above_clip_count = 0
    r4_grad_norm_sum = r4_grad_norm_max = 0.0
    # ----------------------------------------------------------------------
    # Boucle d'entrainement
    # ----------------------------------------------------------------------
    for epoch in (pbar := tqdm(range(a.n_epochs), desc="MM", unit="ep")):
        opt.zero_grad(set_to_none=True)
        # Accumulation : chaque sous-batch construit son graphe, l'utilise, et
        # le libere par son propre backward. La memoire de pointe est celle de
        # UN sous-batch quel que soit accum. Les pertes journalisees sont les
        # MOYENNES sur les sous-batches, pas la valeur du dernier : sinon la
        # colonne serait sqrt(accum) fois plus bruitee que le gradient qu'elle
        # est censee decrire.
        loss_val = 0.0
        loss12_val = loss4_val = loss6_val = None
        r4_accum = None
        diverged = False
        for _ in range(a.accum):
            loss, _kval, l12, l4, l6 = total_loss()
            if not torch.isfinite(loss):
                print(f"\n[{epoch+1}] loss non finie, arret.")
                diverged = True
                break
            # Norme du gradient du seul terme w4*||R4||^2, accumulee comme le
            # gradient total. Mesuree AVANT le backward global et n'ecrit rien
            # dans les champs .grad. (Le terme w6 n'est pas suivi separement.)
            if l4 is not None and a.w4 > 0.0:
                grads4 = torch.autograd.grad(l4 / a.accum, params_trainable,
                                             retain_graph=True, allow_unused=True)
                if r4_accum is None:
                    r4_accum = [torch.zeros_like(q) for q in params_trainable]
                for buffer4, grad4 in zip(r4_accum, grads4):
                    if grad4 is not None:
                        buffer4.add_(grad4.detach())
            (loss / a.accum).backward()
            loss_val += float(loss.detach().item()) / a.accum
            if l12 is not None:
                loss12_val = (loss12_val or 0.0) + float(l12.detach().item()) / a.accum
            if l4 is not None:
                loss4_val = (loss4_val or 0.0) + float(l4.detach().item()) / a.accum
            if l6 is not None:
                loss6_val = (loss6_val or 0.0) + float(l6.detach().item()) / a.accum
            del loss, l12, l4, l6
        if diverged:
            break
        r4_grad_norm = None
        if r4_accum is not None:
            r4_grad_norm = float(torch.sqrt(
                sum(b.square().sum() for b in r4_accum)).item())
            r4_grad_count += 1
            r4_grad_norm_sum += r4_grad_norm
            r4_grad_norm_max = max(r4_grad_norm_max, r4_grad_norm)
            if r4_grad_norm > a.grad_clip:
                r4_above_clip_count += 1
            del r4_accum
        # clip_grad_norm_ renvoie la norme AVANT clipping, sur le gradient
        # DEJA moyenne sur les sous-batches : sa partie bruit est donc divisee
        # par sqrt(accum), et le seuil devient d'autant plus inatteignable.
        total_grad_norm = float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), a.grad_clip).item())
        total_grad_count += 1
        total_grad_norm_sum += total_grad_norm
        total_grad_norm_max = max(total_grad_norm_max, total_grad_norm)
        if total_grad_norm > a.grad_clip:
            total_clip_count += 1
        opt.step()
        sched.step()
        hist['loss'].append(loss_val)
        hist['loss12'].append(loss12_val)
        hist['loss4_weighted'].append(loss4_val)
        hist['loss6_weighted'].append(loss6_val)
        hist['total_grad_norm'].append(total_grad_norm)
        hist['r4_grad_norm_weighted'].append(r4_grad_norm)
        if (epoch + 1) % a.print_every == 0 or epoch == 0:
            dg = diag(20000)
            hist['diag'].append((epoch + 1, dg))
            devs = (f" dev_H={dg['chi2_dev_hartree']:+.2f}%"
                    if 'chi2_dev_hartree' in dg else "")
            total_clip_pct = 100.0 * total_clip_count / total_grad_count
            r4_string = ""
            if r4_grad_count > 0:
                r4_string = (f" R4grad={r4_grad_norm:.2e}"
                             f" R4>clip="
                             f"{100.0*r4_above_clip_count/r4_grad_count:.1f}%")
            loss_parts = ""
            if loss12_val is not None:
                loss_parts += f" L12={loss12_val:+.3e}"
            if loss4_val is not None:
                loss_parts += f" L4={loss4_val:+.3e}"
            if loss6_val is not None:
                loss_parts += f" L6={loss6_val:+.3e}"
            r6_string = (f" R6={dg['val_residual_cubic']:.3e}"
                         if 'val_residual_cubic' in dg else "")
            pbar.write(
                f"  [{epoch+1}] loss={loss_val:+.4e}{loss_parts} "
                f"KSD2={dg.get('ksd2', float('nan')):+.4e} "
                f"chi2={dg['chi2']:.5f}{devs} "
                f"U4={dg['binder_mode0']:+.4f}{r6_string} "
                f"grad={total_grad_norm:.2e} clip={total_clip_pct:.1f}%"
                f"{r4_string}")
        pbar.set_postfix_str(f"loss={loss_val:+.2e}")
        if a.grad_diag_batches and a.grad_diag_every \
                and (epoch + 1) % a.grad_diag_every == 0:
            run_gradient_diagnostics(epoch + 1)
    if a.grad_diag_batches \
            and hist['gradient_diagnostics'][-1]['epoch'] != len(hist['loss']):
        run_gradient_diagnostics(len(hist['loss']))
    save_checkpoint()
    gradient_stats = {
        'clip_threshold': a.grad_clip, 'accum': a.accum,
        'total_steps': total_grad_count,
        'total_clipped_steps': total_clip_count,
        'total_clip_fraction': (total_clip_count / total_grad_count
                                if total_grad_count else None),
        'total_grad_norm_mean': (total_grad_norm_sum / total_grad_count
                                 if total_grad_count else None),
        'total_grad_norm_max': total_grad_norm_max if total_grad_count else None,
        'r4_steps': r4_grad_count,
        # R4 n'est pas clippe separement : on compte les steps ou son gradient
        # pondere, pris seul, depasserait le seuil.
        'r4_above_clip_steps': r4_above_clip_count,
        'r4_above_clip_fraction': (r4_above_clip_count / r4_grad_count
                                   if r4_grad_count else None),
        'r4_grad_norm_mean_weighted': (r4_grad_norm_sum / r4_grad_count
                                       if r4_grad_count else None),
        'r4_grad_norm_max_weighted': (r4_grad_norm_max if r4_grad_count else None),
    }
    print("\nStatistiques de gradient :")
    if total_grad_count:
        print(f"  total : {total_clip_count}/{total_grad_count} steps clippes "
              f"({100.0 * total_clip_count / total_grad_count:.2f} %)")
    if r4_grad_count:
        print(f"  R4 seul : {r4_above_clip_count}/{r4_grad_count} gradients "
              f"au-dessus du seuil "
              f"({100.0 * r4_above_clip_count / r4_grad_count:.2f} %)")
    print("\nValidation finale...")
    df = diag(a.n_val_samples)
    print("=" * 66)
    for k, v in df.items():
        print(f"  {k:24s} = {v:+.6e}")
    print("=" * 66)
    # Moyenne des derniers diagnostics : le paysage est plat, la valeur finale
    # seule fluctue de +/- 0.005 sur chi2 d'un point a l'autre.
    tail = [d['chi2'] for _, d in hist['diag'][-20:]]
    if len(tail) >= 3 and chi2_hartree:
        mt = float(np.mean(tail))
        print(f"\n  chi2 moyen sur les {len(tail)} derniers diagnostics : "
              f"{mt:.5f}  (dev_H = {100*(mt-chi2_hartree)/chi2_hartree:+.2f} %)")
    if hmc is not None:
        d_hmc = 100.0 * (df['chi2'] - hmc['chi2']) / hmc['chi2']
        sig = math.sqrt(df['chi2_err'] ** 2 + hmc['chi2_err'] ** 2)
        nsig = abs(df['chi2'] - hmc['chi2']) / sig if sig > 0 else float('nan')
        print("\n  COMPARAISON A LA VERITE (HMC)")
        print(f"    chi2 : modele {df['chi2']:.5f}  HMC {hmc['chi2']:.5f}  "
              f"ecart {d_hmc:+.2f} %  ({nsig:.1f} sigma)")
        print(f"    U4   : modele {df['binder_mode0']:+.5f}  HMC {hmc['U4']:+.5f}")
        if chi2_hartree:
            print(f"    Hartree donne {chi2_hartree:.5f}. Un ecart persistant a")
            print("    HMC ne distingue pas a lui seul bruit, optimisation "
                  "et limitation des sondes.")
        if 'U4loc' in hmc and 'U4_local' in df:
            dm, dh = df['U4_local'], hmc['U4loc']
            s = math.sqrt(df.get('U4_local_err', 0.0) ** 2
                          + hmc['U4loc_err'] ** 2)
            ns = abs(dm - dh) / s if s > 0 else float('nan')
            print(f"    U4loc: modele {dm:+.5f}  HMC {dh:+.5f} "
                  f"+/- {hmc['U4loc_err']:.5f}   ({ns:.1f} sigma)")
            print("           (zero pour toute gaussienne, donc pour Hartree)")
    else:
        print("\n  Un chi2 proche de Hartree ne prouve pas la gaussianite.")
        print("  Comparer chi2, U4 et les residus a une reference HMC.")
        if (a.space_dim, a.L, a.n_modes, a.m2, a.lam) == (2, 6.0, 3, 1.0, 0.5):
            print("  Reference HMC historique pour ces parametres : chi2=0.50053.")
    res = {
        'config': vars(a), 'dim': dim,
        'sampler_symmetry': 'global_z2' if a.z2 else 'unconstrained',
        'ksd_estimator': 'z2_pair_average' if a.z2 else 'standard_u_statistic',
        'probe_whitening': probe_source,
        'cubic_probe_scale': (cubic_scale.detach().cpu().tolist()
                              if cubic_scale is not None else None),
        'cubic_probe_kind': 'all_fourier_modes' if cubic_scale is not None else None,
        'cubic_probe_scale_convention': ('std_T_b_denominator'
                                         if cubic_scale is not None else None),
        'final': df, 'gradient_stats': gradient_stats,
        'hartree_chi2': chi2_hartree, 'hmc': hmc, 'history': hist,
    }
    jp = os.path.join(a.outdir,
                      f"mm_{a.space_dim}d_m2{a.m2}_lam{a.lam}_nm{a.n_modes}"
                      f"_{a.model}_{a.loss}_{a.ksd_kernel}"
                      f"{'_z2' if a.z2 else ''}.json")
    with open(jp, 'w') as f:
        json.dump(res, f, indent=2)
    print(f"\nResultats -> {jp}")

if __name__ == "__main__":
    main()
