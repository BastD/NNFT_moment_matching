"""Generateur NNFT hypernetwork : une loi sur les POIDS d'un SIREN, projetee.
===========================================================================
CE QUE CE FICHIER FOURNIT
===========================================================================
Un module SirenSampler qui respecte EXACTEMENT le meme contrat que
MLPSampler de moment_matching_phi4.py :

    model.sample(n) -> (n, dim)   coefficients c_a dans la base orthonormee

Tout le reste du pipeline (residus SD, FNS, diagnostics, HMC de reference)
est donc inchange. C'est le point de la colonne 2 du tableau du papier :
seule la GEOMETRIE du generateur change, la cible et la reference non.

===========================================================================
POURQUOI UN HYPERNETWORK ET PAS UN SIREN MODULE
===========================================================================
NNFT definit une theorie par le couple (architecture, loi sur les poids).
Ici la loi porte bien sur les POIDS du SIREN :

    eps ~ N(0, I_D)   ->   omega = g_beta(eps)   ->   psi_omega(x)

omega n'est JAMAIS un parametre : c'est une variable aleatoire. Les
parametres entrainables sont ceux de l'hypernetwork g_beta. Chaque
configuration du batch possede son propre SIREN complet (W1,b1,W2,b2,a,b3).

Par defaut g_beta est D -> 64 -> 64 -> P (SiLU), avec la MEME loi latente
N(0, I_D) que le generateur MLP du benchmark (D=49 : 49 -> 64 -> 64 -> 98).
Seule la derniere couche differe : elle sort les P poids du SIREN au lieu
des 2D vecteurs (u, v). Le latent doit avoir au moins D composantes : sinon
l'image de eps -> c est une sous-variete de dimension < D, la loi de c n'a
pas de densite et la divergence de Fisher n'est pas definie.

Un SIREN "module" (poids partages, eps en entree) definirait aussi un champ
aleatoire, mais la loi porterait sur des entrees, pas sur des poids.

===========================================================================
PLONGEMENT PERIODIQUE : psi_omega VIT SUR LE TORE
===========================================================================
Le SIREN ne recoit PAS x mais gamma(x) = (cos 2 pi x_i / L, sin 2 pi x_i / L)
pour chaque axe, soit 2d entrees. Avec x brut, les lignes de W1 sont des
vecteurs d'onde reels quelconques : psi n'est pas L-periodique, il saute au
bord du tore, ses coefficients decroissent en 1/k (Gibbs) et la quadrature
ne converge qu'en 1/M. Mesure : a M=52, erreur ~0.2-0.4 sigma_H sur le pire
mode, sans plateau.

Avec gamma(x), W1 joue le role d'une AMPLITUDE et non d'une frequence :
sin(A cos u + ...) = somme de Bessel J_j(A) sur les harmoniques ENTIERES j.
Les frequences sont donc automatiquement dans (2 pi / L) Z^d, psi est
periodique pour tout omega, et le contenu harmonique reste appris.

===========================================================================
LE PROJECTEUR P_Lambda ET LE REPLIEMENT
===========================================================================
psi_omega n'est PAS a bande limitee : sin(A sin(u)) = 2 sum_j J_{2j+1}(A)
sin((2j+1)u), donc toutes les harmoniques impaires sont presentes, avec des
amplitudes de Bessel qui ne decroissent qu'au-dela de 2j+1 ~ A.

Consequence : la quadrature qui calcule c_a = <e_a, psi> doit etre PLUS FINE
que celle qui evalue l'action. Sur une grille de M points par axe, une
harmonique a la frequence M-p est indistinguable de -p : elle se replie sur
c_p, y compris sur le mode zero qui porte chi2 et le Binder.

D'ou DEUX grilles distinctes, qui n'ont aucune raison de coincider :
  * grille de PROJECTION, M = proj_grid points par axe, M > 4N+1.
    Sert uniquement a calculer c_a = sum_x e_a(x) psi(x) * mes_M.
  * grille d'ACTION, 4N+1 points par axe, geree par le code existant.
    Exacte pour phi^4 des lors que phi est dans H_Lambda, ce qui est le
    cas APRES projection.

aliasing_diagnostic() mesure ||c(M) - c(2M)|| : c'est le controle a citer
dans le papier, pas une hypothese. Grace au plongement periodique la
convergence en M est exponentielle ; pour N=3, d=2, h=16 ou 32 et des poids
a l'echelle d'initialisation, M = 2(4N+1) = 26 donne une erreur ~1e-4 sigma_H
(mode zero ~1e-5). A REVERIFIER sur le modele entraine : si W1 grandit,
le contenu ultraviolet grandit aussi.

===========================================================================
SIREN PUR ET PRE-ENTRAINEMENT A HARTREE
===========================================================================
    c = P_Lambda psi_{g_beta(eps)}        (+ signe Z2)

Il n'y a PAS de branche gaussienne. Une version anterieure ajoutait
sigma_H * eps_res avec eps_res independant de eps et initialisait a zero la
tete de l'hypernetwork ET la derniere couche a du SIREN. Deux defauts :
  * point selle : psi = a . h2, donc d c / d(W1,b1,W2,b2) = 0 tant que a = 0 ;
    les couches sinus ne recevaient aucun gradient (verifie, run FNS 5000
    pas sur GPU : rien d'appris, c_siren ~ 1% de sigma_H) ;
  * convolution : Hartree + bruit independant ne peut qu'elargir la loi.
Ici toutes les couches sont initialisees normalement, et le depart a Hartree
s'obtient par un PRE-ENTRAINEMENT separe (pretrain_siren_hartree.py), dont le
checkpoint se charge dans train_fisher_phi4.py par --generator_init.

===========================================================================
SYMETRIE Z2
===========================================================================
Comme dans le code existant, un signe GLOBAL par configuration, applique au
vecteur c final. C'est phi -> -phi, la vraie symetrie de l'action. Un signe
par mode n'en serait pas une.
"""
import math
import os
import warnings

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

# Budget memoire d'UN tenseur d'activation (chunk, G, h) en octets. Sans
# decoupage, siren_forward materialise n*G*h flottants par couche : pour
# n=2e5, G=52^2, h=32 cela fait 69 Go par tenseur. On decoupe le batch.
ACTIVATION_BYTES = 256 * 2 ** 20


# =============================================================================
# 1. Grille de projection et matrice du projecteur P_Lambda
# =============================================================================
def projection_grid(basis, n_side):
    """Points de la grille de projection, convention IDENTIQUE au code source.

    Le code existant synthetise phi par ifftn sur n_pad points, ce qui place
    les points en x_j = j * L / n_side, j = 0..n_side-1, l'axe -1 variant le
    plus vite (ordre C). Verifie contre basis_on_grid : meme convention.

    Renvoie (coords, mesure) avec coords de forme (n_side^d, d).
    """
    d, L = basis.space_dim, basis.L
    axis = torch.arange(n_side, dtype=torch.float64) * (L / n_side)
    grids = torch.meshgrid(*([axis] * d), indexing='ij')
    coords = torch.stack([g.reshape(-1) for g in grids], dim=-1)
    return coords, (L ** d) / (n_side ** d)


def periodic_embedding(coords, L):
    """gamma(x) : (G, d) -> (G, 2d), [cos 2 pi x/L, sin 2 pi x/L] par axe.

    Seule l'harmonique fondamentale de la boite : les autres sont engendrees
    par les sinus du SIREN, toujours a des frequences entieres.
    """
    u = (2.0 * math.pi / L) * coords
    return torch.cat([torch.cos(u), torch.sin(u)], dim=-1)


def basis_on_projection_grid(basis, n_side):
    """E_proj (dim, n_side^d) : les e_a evaluees sur la grille de projection.

    Reconstruites analytiquement, et non par la FFT du code source, car
    n_side n'est pas contraint a valoir 4N+1. La convention d'indexation 1D
    est celle de FourierBasis :
        0    -> 1/sqrt(L)
        2j-1 -> sqrt(2/L) cos(2 pi j x / L)
        2j   -> sqrt(2/L) sin(2 pi j x / L)
    et l'indice global est le produit tensoriel en ordre C.
    """
    d, L, d1 = basis.space_dim, basis.L, basis.dim_1d
    axis = torch.arange(n_side, dtype=torch.float64) * (L / n_side)
    # u de forme (d1, n_side) : les fonctions 1D sur l'axe
    u = torch.empty(d1, n_side, dtype=torch.float64)
    u[0] = 1.0 / math.sqrt(L)
    for j in range(1, basis.n_modes + 1):
        arg = 2.0 * math.pi * j * axis / L
        u[2 * j - 1] = math.sqrt(2.0 / L) * torch.cos(arg)
        u[2 * j] = math.sqrt(2.0 / L) * torch.sin(arg)
    if d == 1:
        E = u
    elif d == 2:
        # index global a = i1 * d1 + i2, ordre C : l'axe -1 varie le plus vite
        E = (u.unsqueeze(1).unsqueeze(-1) * u.unsqueeze(0).unsqueeze(-2))
        E = E.reshape(d1 * d1, n_side * n_side)
    elif d == 3:
        E = torch.einsum('ap,bq,cr->abcpqr', u, u, u)
        E = E.reshape(d1 ** 3, n_side ** 3)
    else:
        raise ValueError("space_dim doit valoir 1, 2 ou 3")
    return E


def projector_matrix(basis, n_side, device, dtype=torch.float32):
    """Matrice (n_side^d, dim) telle que c = psi_grid @ Pmat.

    c_a = integrale e_a psi ~ somme_x e_a(x) psi(x) * mes.  La matrice
    absorbe la mesure de quadrature. Calculee en double puis convertie.
    """
    E = basis_on_projection_grid(basis, n_side)
    _, meas = projection_grid(basis, n_side)
    return (E.T * meas).to(device=device, dtype=dtype).contiguous()


def check_projector(basis, n_side, tol=5e-5):
    """Orthonormalite de la base SUR LA GRILLE DE PROJECTION.

    Condition necessaire pour que P_Lambda soit un vrai projecteur : il faut
    que la quadrature integre exactement e_a e_b, ce qui demande
    n_side > 2N. Sinon la base elle-meme est repliee et tout le reste est
    faux. On echoue bruyamment plutot que de produire des c_a silencieusement
    biaises.
    """
    if n_side <= 2 * basis.n_modes:
        raise ValueError(
            f"n_side={n_side} <= 2N={2*basis.n_modes} : la base n'est meme pas "
            "orthonormee sur cette grille.")
    E = basis_on_projection_grid(basis, n_side)
    _, meas = projection_grid(basis, n_side)
    gram = (E @ E.T) * meas
    err = float((gram - torch.eye(basis.dim, dtype=torch.float64)).abs().max())
    if err > tol:
        raise ValueError(f"Gram non orthonormee sur la grille {n_side}: {err:.3e}")
    return err


# =============================================================================
# 2. SIREN evalue en BATCH DE POIDS
# =============================================================================
class SirenSpec:
    """Decoupage du vecteur de poids omega en tenseurs SIREN.

    Un SIREN 2d -> h -> h -> 1 (entree : plongement periodique gamma(x)) a
    pour poids
        W1 (h,2d) b1 (h)   W2 (h,h) b2 (h)   a (h) b3 (1)
    soit P = 2hd + h + h*h + h + h + 1 scalaires PAR CONFIGURATION.
    """

    def __init__(self, space_dim, hidden, n_layers=2):
        if n_layers != 2:
            raise ValueError("Seul n_layers=2 est implemente.")
        self.space_dim, self.hidden, self.n_layers = space_dim, hidden, n_layers
        d, h = 2 * space_dim, hidden          # entree : gamma(x), 2d composantes
        self.shapes = [('W1', (h, d)), ('b1', (h,)), ('W2', (h, h)),
                       ('b2', (h,)), ('a', (h,)), ('b3', (1,))]
        self.sizes = [int(torch.tensor(s).prod()) for _, s in self.shapes]
        self.n_weights = sum(self.sizes)

    def split(self, omega):
        """(n, P) -> dict de tenseurs (n, ...) selon shapes."""
        out, i = {}, 0
        for (name, shape), size in zip(self.shapes, self.sizes):
            out[name] = omega[:, i:i + size].reshape(omega.shape[0], *shape)
            i += size
        return out


def siren_forward(weights, coords, omega0_first, omega0_hidden):
    """psi_omega(x) pour un BATCH DE POIDS. Aucun poids n'est partage.

    weights : dict de tenseurs (n, ...) issus de SirenSpec.split
    coords  : (G, 2d) plongement periodique gamma(x) de la grille, partage
    Renvoie (n, G).

    Les facteurs omega0 sont la convention SIREN de Sitzmann et al. : ils
    fixent l'echelle de frequence, sans laquelle un sinus d'argument petit
    est quasi lineaire et le reseau ne represente rien d'oscillant.
    ATTENTION : omega0_first controle DIRECTEMENT le contenu ultraviolet du
    champ brut, donc la severite du repliement. C'est un bouton physique,
    pas un detail d'optimisation.
    """
    # coords (G,2d) -> (n,G,2d) ; W1 (n,h,2d) -> bmm (n,G,2d)x(n,2d,h)
    n = weights['W1'].shape[0]
    x = coords.unsqueeze(0).expand(n, -1, -1)                 # (n,G,2d)
    h1 = torch.bmm(x, weights['W1'].transpose(1, 2))          # (n,G,h)
    h1 = torch.sin(omega0_first * (h1 + weights['b1'].unsqueeze(1)))
    h2 = torch.bmm(h1, weights['W2'].transpose(1, 2))         # (n,G,h)
    h2 = torch.sin(omega0_hidden * (h2 + weights['b2'].unsqueeze(1)))
    psi = torch.bmm(h2, weights['a'].unsqueeze(-1)).squeeze(-1)   # (n,G)
    return psi + weights['b3']


def chunk_size(n_points, hidden, budget=ACTIVATION_BYTES):
    """Nombre de configurations par chunk pour tenir le budget memoire."""
    return max(1, int(budget // (n_points * hidden * 4)))


def project_weights(spec, omega, coords, Pmat, omega0_first, omega0_hidden,
                    chunk=None):
    """omega (n,P) -> c (n,dim) par chunks : psi n'est jamais materialise en
    entier. Avec gradient, chaque chunk est recalcule au backward
    (checkpoint), donc la memoire ne croit pas avec n."""
    if chunk is None:
        chunk = chunk_size(coords.shape[0], spec.hidden)

    def one(w):
        psi = siren_forward(spec.split(w), coords, omega0_first, omega0_hidden)
        return psi @ Pmat

    out = []
    for w in omega.split(chunk):
        if torch.is_grad_enabled() and w.requires_grad:
            out.append(checkpoint(one, w, use_reentrant=False))
        else:
            out.append(one(w))
    return torch.cat(out)


# =============================================================================
# 3. Le generateur
# =============================================================================
class SirenSampler(nn.Module):
    """Loi sur les poids d'un SIREN, projetee sur la base orthonormee.

        eps      ~ N(0, I_D)
        omega    = g_beta(eps)                 poids SIREN, ALEATOIRES
        psi      = siren_forward(omega, x)     sur la grille de projection
        c        = P_Lambda psi  (+ Z2)        coefficients

    Contrat identique a MLPSampler : sample(n) -> (n, dim).
    Ne demarre PAS a Hartree : pre-entrainer avec pretrain_siren_hartree.py.

    direct=True : generateur de CONTROLE, meme hypernetwork (latent -> hidden^depth)
    mais la tete sort directement les D coefficients, c = b + head(hyper(eps)),
    sans SIREN ni projection. Il isole l'effet de la couche SIREN de celui du
    generateur (forme simple, sans le terme multiplicatif de MLPSampler).
    """

    def __init__(self, basis, latent_dim=None, hyper_hidden=64,
                 hyper_depth=2, siren_hidden=16, proj_grid=None,
                 omega0_first=6.0, omega0_hidden=1.0, z2=False,
                 device='cpu', direct=False):
        super().__init__()
        self.direct = bool(direct)
        self.z2_symmetry = bool(z2)
        self.basis, self.dim = basis, basis.dim
        if latent_dim is None:
            latent_dim = basis.dim
        if latent_dim < basis.dim:
            raise ValueError(f"latent_dim={latent_dim} < D={basis.dim} : la loi de c "
                             "n'aurait pas de densite.")
        self.latent_dim = int(latent_dim)
        self.hyper_hidden, self.hyper_depth = int(hyper_hidden), int(hyper_depth)
        self.omega0_first, self.omega0_hidden = omega0_first, omega0_hidden
        # Grille de projection : par defaut 2x la grille d'action. Suffisant
        # grace au plongement periodique (voir aliasing_diagnostic).
        if proj_grid is None:
            proj_grid = 2 * (4 * basis.n_modes + 1)
        self.proj_grid = int(proj_grid)
        check_projector(basis, self.proj_grid)
        coords, _ = projection_grid(basis, self.proj_grid)
        coords = periodic_embedding(coords, basis.L)
        self.register_buffer('coords', coords.to(device=device,
                                                 dtype=torch.float32))
        self.register_buffer('Pmat', projector_matrix(basis, self.proj_grid,
                                                      device))
        self.spec = SirenSpec(basis.space_dim, siren_hidden)
        layers, d = [], latent_dim
        for _ in range(hyper_depth):
            layers += [nn.Linear(d, hyper_hidden), nn.SiLU()]
            d = hyper_hidden
        self.hyper = nn.Sequential(*layers)
        # Rang maximal de dc/deps : la plus petite largeur traversee (latent, couches
        # cachees, omega pour la SIREN). En dessous de D, les tirages vivent sur une
        # sous-variete : pas de densite, et le critique ne le voit pas (L = 12 avec
        # hyper_hidden 64 < D = 169 : rang 64, chi2 +9 % a J/J* ~ 2e-3).
        widths = [self.latent_dim] + [hyper_hidden] * hyper_depth
        if not self.direct:
            widths.append(self.spec.n_weights)
        self.max_rank = min(widths)
        if self.max_rank < basis.dim:
            warnings.warn(f'SirenSampler : rang de dc/deps <= {self.max_rank} < D = {basis.dim} '
                          '(hyper_hidden trop petit) : la loi de c n\'a pas de densite.')
        # Init PyTorch standard (non nulle) : chaque eps donne son propre SIREN
        # et tous les blocs de omega recoivent un gradient des le depart.
        if self.direct:
            # Controle : la tete donne c directement ; centre de la loi en 0.
            self.head = nn.Linear(d, basis.dim)
            self.base_weights = nn.Parameter(torch.zeros(basis.dim))
        else:
            self.head = nn.Linear(d, self.spec.n_weights)
            # Poids de base, entrainables, ajoutes a la sortie de l'hypernetwork :
            # centre de la loi sur omega, a la convention SIREN standard.
            self.base_weights = nn.Parameter(self._initial_weights(siren_hidden))
        self.to(device)

    def config(self):
        """Arguments du constructeur (hors basis/device), pour les checkpoints."""
        return dict(latent_dim=self.latent_dim, hyper_hidden=self.hyper_hidden,
                    hyper_depth=self.hyper_depth, siren_hidden=self.spec.hidden,
                    proj_grid=self.proj_grid, omega0_first=self.omega0_first,
                    omega0_hidden=self.omega0_hidden, z2=self.z2_symmetry, direct=self.direct)

    def _initial_weights(self, hidden):
        """Initialisation SIREN de Sitzmann et al."""
        d = 2 * self.basis.space_dim          # fan-in : gamma(x)
        parts = []
        # Premiere couche : U(-1/d, 1/d), l'echelle d'amplitude est omega0.
        parts.append(torch.empty(hidden, d).uniform_(-1.0 / d, 1.0 / d))
        parts.append(torch.empty(hidden).uniform_(-1.0 / d, 1.0 / d))
        # Couches cachees : U(-sqrt(6/h)/omega0, +idem), preserve la variance.
        bound = math.sqrt(6.0 / hidden) / max(self.omega0_hidden, 1e-8)
        parts.append(torch.empty(hidden, hidden).uniform_(-bound, bound))
        parts.append(torch.empty(hidden).uniform_(-bound, bound))
        # Derniere couche : meme loi que les couches cachees.
        parts.append(torch.empty(hidden).uniform_(-bound, bound))
        parts.append(torch.zeros(1))
        return torch.cat([p.reshape(-1) for p in parts])

    def weights_from_latent(self, eps):
        """eps (n, latent) -> omega (n, P). Les poids SIREN sont ici."""
        return self.base_weights.unsqueeze(0) + self.head(self.hyper(eps))

    def field_coefficients(self, eps):
        """eps -> c (n, dim), sans le signe Z2."""
        if self.direct:
            return self.weights_from_latent(eps)      # la tete sort deja c
        omega = self.weights_from_latent(eps)
        return project_weights(self.spec, omega, self.coords, self.Pmat,
                               self.omega0_first, self.omega0_hidden)

    def sample(self, n):
        dev = self.Pmat.device
        eps = torch.randn(n, self.latent_dim, device=dev)
        c = self.field_coefficients(eps)
        if self.z2_symmetry:
            signs = 2 * torch.randint(0, 2, (n, 1), device=dev) - 1
            c = c * signs.to(dtype=c.dtype)
        return c

    def raw_field(self, eps, n_side=None):
        """psi_omega brut sur une grille, SANS projection. Pour diagnostics."""
        if n_side is None or n_side == self.proj_grid:
            coords = self.coords
        else:
            coords, _ = projection_grid(self.basis, n_side)
            coords = periodic_embedding(coords, self.basis.L)
            coords = coords.to(device=self.coords.device, dtype=self.coords.dtype)
        omega = self.weights_from_latent(eps)
        return siren_forward(self.spec.split(omega), coords,
                             self.omega0_first, self.omega0_hidden)


PHYSICS_KEYS = ('space_dim', 'n_modes', 'L', 'm2', 'lam')


def save_pretrained(path, model, physics, extra=None):
    """Checkpoint autonome : poids + architecture + physique de la cible."""
    payload = dict(kind='siren_pretrained', format_version=1,
                   siren_config=model.config(), physics=dict(physics),
                   state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})
    if extra:
        payload.update(extra)
    tmp = str(path) + '.tmp'
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_pretrained(path, basis, physics=None, device='cpu'):
    """Reconstruit un SirenSampler pre-entraine. Si physics est donne,
    verifie que (d, N, L, m2, lam) coincident : un SIREN pre-entraine sur
    une autre Hartree ne demarrerait pas au bon endroit."""
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('kind') != 'siren_pretrained':
        raise ValueError(f"{path} n'est pas un checkpoint SIREN pre-entraine.")
    if physics is not None:
        saved = payload['physics']
        bad = [k for k in PHYSICS_KEYS
               if not math.isclose(float(saved[k]), float(physics[k]), rel_tol=1e-9)]
        if bad:
            raise ValueError('Physique differente du pre-entrainement : ' +
                             ', '.join(f'{k}={saved[k]} (ckpt) vs {physics[k]}' for k in bad))
    config = dict(payload['siren_config'])
    # 'skip' : option locale de F. (generateur de controle), absente ici ; False est sans effet
    if config.pop('skip', False):
        raise ValueError(f"{path} : skip=True (generateur de controle) n'est pas pris en charge ici.")
    model = SirenSampler(basis, device=device, **config)
    model.load_state_dict(payload['state_dict'])
    return model, payload


# =============================================================================
# 4. Diagnostics : repliement et metrique tiree en arriere
# =============================================================================
@torch.no_grad()
def aliasing_diagnostic(model, n_samples=256, grids=None, seed=12345):
    """Erreur de projection en fonction de la finesse de la quadrature.

    Calcule c_a sur plusieurs grilles et compare chacune a la plus fine.
    Si le SIREN etait a bande limitee, toutes les grilles au-dela de 2N
    donneraient le MEME resultat. L'ecart mesure directement le repliement
    des harmoniques du SIREN sur les modes retenus.

    A citer dans le papier : la grille retenue doit etre dans le plateau.
    """
    if getattr(model, 'direct', False):
        return dict(rows=[], direct=True)              # pas de SIREN : pas de repliement
    basis = model.basis
    if grids is None:
        base = 4 * basis.n_modes + 1
        grids = [base, 2 * base, 4 * base, 8 * base]
    grids = sorted(set(int(g) for g in grids))
    gen = torch.Generator(device='cpu').manual_seed(seed)
    eps = torch.randn(n_samples, model.latent_dim, generator=gen)
    eps = eps.to(model.Pmat.device)
    omega = model.weights_from_latent(eps)
    coeffs = {}
    for g in grids:
        check_projector(basis, g)
        coords, _ = projection_grid(basis, g)
        coords = periodic_embedding(coords, basis.L)
        coords = coords.to(device=model.Pmat.device, dtype=torch.float32)
        Pmat = projector_matrix(basis, g, model.Pmat.device)
        coeffs[g] = project_weights(model.spec, omega, coords, Pmat,
                                    model.omega0_first, model.omega0_hidden)
    finest = coeffs[grids[-1]]
    scale = float(finest.abs().max().clamp_min(1e-30))
    rows = []
    for g in grids:
        diff = (coeffs[g] - finest).abs()
        rows.append(dict(
            n_side=g,
            max_abs_error=float(diff.max()),
            rel_error_max=float(diff.max()) / scale,
            rel_error_rms=float(diff.square().mean().sqrt()) / scale,
            # Le mode zero porte chi2 et le Binder : il merite sa colonne.
            mode0_abs_error=float(diff[:, 0].max()),
        ))
    return dict(reference_grid=grids[-1], coefficient_scale=scale, rows=rows)


@torch.no_grad()
def siren_health(model, sigma, n_samples=256, seed=424242):
    """Controle du repliement PENDANT l'entrainement, en unites physiques.

    Compare c sur la grille de projection M (celle du modele) a c sur 2M,
    pour n_samples configurations a latents FIXES (generateur local : le
    flux aleatoire de l'entrainement n'est pas touche). Erreurs divisees par
    sigma (Hartree), donc comparables aux fluctuations de chaque mode.
    Renvoie aussi l'amplitude de la premiere couche |omega0 W1|, qui pilote
    le contenu ultraviolet : sa croissance precede le repliement.
    """
    if getattr(model, 'direct', False):
        return None                                   # pas de SIREN : pas de repliement
    dev = model.Pmat.device
    gen = torch.Generator(device='cpu').manual_seed(seed)
    eps = torch.randn(n_samples, model.latent_dim, generator=gen).to(dev)
    omega = model.weights_from_latent(eps)
    fine = 2 * model.proj_grid
    coords, _ = projection_grid(model.basis, fine)
    coords = periodic_embedding(coords, model.basis.L).to(device=dev, dtype=torch.float32)
    c_fine = project_weights(model.spec, omega, coords,
                             projector_matrix(model.basis, fine, dev),
                             model.omega0_first, model.omega0_hidden)
    c_grid = project_weights(model.spec, omega, model.coords, model.Pmat,
                             model.omega0_first, model.omega0_hidden)
    err = (c_grid - c_fine).abs() / sigma.to(dev)
    amp = (model.omega0_first * model.spec.split(omega)['W1']).abs()
    return dict(grid=model.proj_grid, reference_grid=fine,
                alias_max_over_sigma=float(err.max()),
                alias_rms_over_sigma=float(err.square().mean().sqrt()),
                alias_mode0_max_over_sigma=float(err[:, 0].max()),
                w1_amp_max=float(amp.max()),
                w1_amp_q99=float(amp.flatten().quantile(0.99)))


def pullback_metric(model, eps=None, n_config=8, seed=999):
    """Spectre de G_ij = sum_a (dc_a/domega_i)(dc_a/domega_j).

    G est la metrique tiree en arriere de la Section 2.2 du papier, evaluee
    dans les POIDS SIREN omega (pas dans les parametres beta). Avec
    P >> dim elle est necessairement singuliere : son rang est au plus dim.
    C'est ce chiffre qui rend concret le cas P > D, ou J^T J est singuliere
    et ou HMC naif dans les poids n'echantillonne pas la mesure voulue.

    Renvoie le spectre des valeurs propres non nulles, le rang effectif et
    le conditionnement, moyennes sur n_config configurations.
    """
    dev = model.Pmat.device
    if eps is None:
        gen = torch.Generator(device='cpu').manual_seed(seed)
        eps = torch.randn(n_config, model.latent_dim, generator=gen).to(dev)
    out = []
    for i in range(eps.shape[0]):
        omega = model.weights_from_latent(eps[i:i + 1]).detach().requires_grad_(True)
        psi = siren_forward(model.spec.split(omega), model.coords,
                            model.omega0_first, model.omega0_hidden)
        c = (psi @ model.Pmat).squeeze(0)               # (dim,)
        # J de forme (dim, P) : une ligne par coefficient.
        J = torch.stack([
            torch.autograd.grad(c[a], omega, retain_graph=True)[0].reshape(-1)
            for a in range(c.numel())
        ])
        # G = J^T J est (P,P) de rang <= dim ; son spectre non nul est celui
        # de J J^T, qui est (dim,dim). On diagonalise le petit.
        small = J @ J.T
        evals = torch.linalg.eigvalsh(small.double()).clamp_min(0.0)
        positive = evals[evals > evals.max() * 1e-12]
        out.append(dict(
            n_weights=int(omega.numel()),
            dim=int(c.numel()),
            rank_effective=int(positive.numel()),
            eig_max=float(evals.max()),
            eig_min_positive=float(positive.min()) if positive.numel() else 0.0,
            condition_number=(float(evals.max() / positive.min())
                              if positive.numel() else float('inf')),
            log_det_positive=float(positive.log().sum()),
        ))
    keys = ('rank_effective', 'eig_max', 'eig_min_positive',
            'condition_number', 'log_det_positive')
    mean = {k: float(sum(r[k] for r in out) / len(out)) for k in keys}
    return dict(n_weights=out[0]['n_weights'], dim=out[0]['dim'],
                per_config=out, mean=mean)
