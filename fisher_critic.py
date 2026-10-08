"""Reusable Fisher--Stein critic (PyTorch >= 2.0).

No phi^4-specific physics lives here. The caller supplies configurations x
and the TARGET score s_p(x) = grad_x log p(x), in the SAME coordinates.

    J(f, q) = E_q[div f + s_p . f - penalty * ||f||^2]

The critic MAXIMIZES J (minimize -J); a future generator MINIMIZES J.
The penalty is unrelated to the physical coupling lambda.

Critic update:
    x = generator.sample(B).detach().requires_grad_(True)
    score = target_score(x).detach()
    critic_optimizer.zero_grad(set_to_none=True)
    (-fisher_objective(critic, x, score, penalty=1.)['objective']).backward()
    critic_optimizer.step()

Generator update (the target score must retain its input derivative):
    generator_optimizer.zero_grad(set_to_none=True)
    with frozen_critic(critic):
        x = generator.sample(B)
        score = target_score(x, create_graph=True)
        fisher_objective(critic, x, score, penalty=1.)['objective'].backward()
    generator_optimizer.step()

Do NOT detach x/score or use no_grad for the generator update. Its gradient
includes both the score derivative and the derivative of div f.

FisherCritic evaluates its divergence exactly by matrix contractions. There
is no Hutchinson noise and no B x B kernel matrix. A generic autograd-based
exact divergence is also provided for other pointwise critics. BatchNorm,
cross-sample attention and other batch-coupled maps are NOT supported by
the generic batch-sum trick.

Reference: Hu et al., Stein Neural Sampler, section 4,
https://arxiv.org/abs/1810.03545
"""

from contextlib import contextmanager
from typing import Callable, Dict, Sequence, Union

import torch
from torch import Tensor, nn


class FisherCritic(nn.Module):
    """Smooth vector critic R^D -> R^D with one or two hidden layers.

    With odd=True, f(x) = [g(x) - g(-x)] / 2 exactly. This is appropriate
    for the globally Z2-symmetric Hartree/phi^4 calibration. Set odd=False
    for targets/distributions that do not have this symmetry.

    The final layer starts at zero by default: the initial critic is zero,
    with no analytic Hartree information built into the neural network.
    """

    def __init__(self, dim: int, hidden_sizes: Sequence[int] = (128, 128),
                 activation: str = "silu", odd: bool = True,
                 zero_init: bool = True):
        super().__init__()
        hidden_sizes = tuple(int(h) for h in hidden_sizes)
        if dim < 1 or len(hidden_sizes) not in (1, 2) or min(hidden_sizes) < 1:
            raise ValueError("dim > 0 and one or two positive hidden widths required")
        if activation not in ("silu", "tanh"):
            raise ValueError("activation must be 'silu' or 'tanh'")
        self.dim = int(dim)
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.odd = bool(odd)
        sizes = (self.dim,) + hidden_sizes
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        # An output bias would cancel identically under odd symmetrization.
        self.output = nn.Linear(hidden_sizes[-1], self.dim, bias=not self.odd)
        for layer in self.hidden:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        if zero_init:
            nn.init.zeros_(self.output.weight)
            if self.output.bias is not None:
                nn.init.zeros_(self.output.bias)

    def configuration(self) -> dict:
        return dict(dim=self.dim, hidden_sizes=list(self.hidden_sizes),
                    activation=self.activation, odd=self.odd)

    def _activation(self, u: Tensor):
        if self.activation == "tanh":
            value = torch.tanh(u)
            return value, 1.0 - value.square()
        sig = torch.sigmoid(u)
        return u * sig, sig * (1.0 + u * (1.0 - sig))

    def _raw(self, x: Tensor, with_divergence: bool):
        h, d1 = self._activation(self.hidden[0](x))
        d2 = None
        if len(self.hidden) == 2:
            h, d2 = self._activation(self.hidden[1](h))
        f = self.output(h)
        if not with_divergence:
            return f, None
        w1, wout = self.hidden[0].weight, self.output.weight
        if d2 is None:
            div = (d1 * (w1 * wout.T).sum(1)).sum(1)
        else:
            # tr(Wout diag(d2) W2 diag(d1) W1), evaluated without
            # materializing a per-sample D x D or H x D Jacobian.
            contraction = self.hidden[1].weight * (w1 @ wout).T
            div = (d2 * (d1 @ contraction.T)).sum(1)
        return f, div

    def _evaluate(self, x: Tensor, with_divergence: bool):
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"Expected (batch, {self.dim}) configurations")
        if not self.odd:
            return self._raw(x, with_divergence)
        f, div = self._raw(torch.cat((x, -x), dim=0), with_divergence)
        fp, fm = f.chunk(2, dim=0)
        if div is None:
            return 0.5 * (fp - fm), None
        dp, dm = div.chunk(2, dim=0)
        # The input derivative of -g(-x) has a PLUS sign.
        return 0.5 * (fp - fm), 0.5 * (dp + dm)

    def forward(self, x: Tensor) -> Tensor:
        return self._evaluate(x, False)[0]

    def forward_with_divergence(self, x: Tensor):
        """Return (f(x), div f(x)), fully differentiable in x and weights."""
        return self._evaluate(x, True)


class HybridCritic(nn.Module):
    """Global MLP critic plus a local term built on the field grid.

        f_a(z) = mlp_a(z) + sigma_a w sum_x e_a(x) psi(phi(x + r_1), ..., phi(x + r_s))

    z are the whitened coordinates, c = sigma z the field coefficients and
    phi(x) = sum_a c_a e_a(x) the field on the quadrature grid of the action
    (E holds e_a(x), w is the quadrature weight). psi is a small odd network
    applied with the SAME weights at every grid point, i.e. a periodic
    convolution with a stencil of side 1 (phi(x) only) or 3 (phi(x) and its
    neighbours). The sigma_a w sum_x e_a(x) u(x) projection is the structure of
    the target score itself, s_z,a = -sigma_a w sum_x e_a(x) dS/dphi(x).

    The divergence of the local term is exact and cheap:
        div f_loc = w sum_k sum_x dpsi/dv_k(x) K_k(x),
        K_k(x) = sum_a sigma_a^2 e_a(x) e_a(x + r_k),
    with dpsi/dv computed analytically (no autograd, no Hutchinson noise).
    The last layer of psi starts at zero, so a hybrid critic starts EXACTLY at
    its MLP part: a calibrated FisherCritic can be wrapped without changing J.
    """

    def __init__(self, mlp: FisherCritic, E: Tensor, sigma: Tensor, measure: float,
                 grid_shape: Sequence[int], local_hidden: Sequence[int] = (32, 32),
                 stencil: int = 1, activation: str = "silu"):
        super().__init__()
        grid_shape = tuple(int(n) for n in grid_shape)
        local_hidden = tuple(int(h) for h in local_hidden)
        if stencil not in (1, 3):
            raise ValueError("stencil must be 1 or 3")
        if len(local_hidden) not in (1, 2) or min(local_hidden) < 1:
            raise ValueError("local_hidden requires one or two positive widths")
        if activation not in ("silu", "tanh"):
            raise ValueError("activation must be 'silu' or 'tanh'")
        n_grid = 1
        for n in grid_shape:
            n_grid *= n
        if E.shape != (mlp.dim, n_grid) or sigma.shape != (mlp.dim,):
            raise ValueError("E must be (dim, prod(grid_shape)) and sigma (dim,)")
        self.mlp = mlp
        self.dim = mlp.dim
        self.grid_shape = grid_shape
        self.local_hidden = local_hidden
        self.stencil = int(stencil)
        self.local_activation = activation
        self.measure = float(measure)
        half = self.stencil // 2
        offsets = [()]
        for _ in grid_shape:
            offsets = [o + (d,) for o in offsets for d in range(-half, half + 1)]
        self.offsets = offsets                                   # r_k, k = 0..s-1
        self.register_buffer("E", E.detach().clone().float())
        self.register_buffer("sigma", sigma.detach().clone().float())
        # K_k(x) = sum_a sigma_a^2 e_a(x) e_a(x + r_k), shape (s, n_grid)
        Eg = self.E.reshape(self.dim, *grid_shape)
        dims = tuple(range(1, 1 + len(grid_shape)))
        kern = [((self.sigma.square()[:, None] * self.E)
                 * self._shift(Eg, r, dims).reshape(self.dim, -1)).sum(0) for r in offsets]
        self.register_buffer("K", torch.stack(kern))
        sizes = (len(offsets),) + local_hidden
        self.local = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.local_out = nn.Linear(local_hidden[-1], 1, bias=False)
        for layer in self.local:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.local_out.weight)

    @staticmethod
    def _shift(field: Tensor, r, dims):
        """field(x + r) on the periodic grid (torch.roll moves values by +shift)."""
        return torch.roll(field, shifts=tuple(-d for d in r), dims=dims)

    def configuration(self) -> dict:
        return dict(kind="hybrid", mlp=self.mlp.configuration(), grid_shape=list(self.grid_shape),
                    measure=self.measure, local_hidden=list(self.local_hidden),
                    stencil=self.stencil, activation=self.local_activation)

    @classmethod
    def from_configuration(cls, config: dict):
        """Empty shell with the right buffer shapes; load_state_dict fills them."""
        mlp = FisherCritic(**config["mlp"])
        n_grid = 1
        for n in config["grid_shape"]:
            n_grid *= int(n)
        return cls(mlp, torch.zeros(mlp.dim, n_grid), torch.ones(mlp.dim), config["measure"],
                   config["grid_shape"], config["local_hidden"], config["stencil"],
                   config["activation"])

    def _act(self, u: Tensor):
        if self.local_activation == "tanh":
            value = torch.tanh(u)
            return value, 1.0 - value.square()
        sig = torch.sigmoid(u)
        return u * sig, sig * (1.0 + u * (1.0 - sig))

    def _psi(self, v: Tensor):
        """psi_0(v) and its input gradient dpsi_0/dv, v of shape (..., s)."""
        h, derivs = v, []
        for layer in self.local:
            h, d = self._act(layer(h))
            derivs.append(d)
        value = self.local_out(h).squeeze(-1)
        g = self.local_out.weight[0].expand_as(h)                # back-propagated by hand
        for layer, d in zip(reversed(self.local), reversed(derivs)):
            g = (g * d) @ layer.weight
        return value, g

    def _local(self, x: Tensor, with_divergence: bool):
        b = x.shape[0]
        phi = (x * self.sigma) @ self.E                          # (B, n_grid)
        phig = phi.reshape(b, *self.grid_shape)
        dims = tuple(range(1, 1 + len(self.grid_shape)))
        v = torch.stack([self._shift(phig, r, dims).reshape(b, -1) for r in self.offsets], -1)
        vp, gp = self._psi(v)
        vm, gm = self._psi(-v)
        u = 0.5 * (vp - vm)                                      # odd: psi(-v) = -psi(v)
        f = self.measure * self.sigma * (u @ self.E.T)
        if not with_divergence:
            return f, None
        grad = 0.5 * (gp + gm)                                   # d psi_odd / dv, (B, n_grid, s)
        div = self.measure * torch.einsum("bxk,kx->b", grad, self.K)
        return f, div

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x) + self._local(x, False)[0]

    def forward_with_divergence(self, x: Tensor):
        f, div = self.mlp.forward_with_divergence(x)
        fl, dl = self._local(x, True)
        return f + fl, div + dl


def build_critic(config: dict) -> nn.Module:
    """Critic from its configuration(): FisherCritic or HybridCritic shell."""
    if config.get("kind") == "hybrid":
        return HybridCritic.from_configuration(config)
    return FisherCritic(**config)


def exact_divergence(values: Tensor, x: Tensor,
                     create_graph: bool = True) -> Tensor:
    """Exact autograd trace for a pointwise field values=f(x), shape (B,D).

    No sample may depend on another sample. With create_graph=True, the
    result retains the derivatives needed for critic AND generator updates.
    """
    if x.ndim != 2 or values.shape != x.shape or not x.requires_grad:
        raise ValueError("values and x must have shape (B,D); x must require grad")
    div = x.sum(1) * 0.0
    if values.requires_grad:
        for a in range(x.shape[1]):
            grad, = torch.autograd.grad(values[:, a].sum(), x,
                                       create_graph=create_graph,
                                       retain_graph=True, allow_unused=True)
            if grad is not None:
                div = div + grad[:, a]
    return div


def fisher_objective(critic: nn.Module, samples: Tensor,
                     target_score: Union[Tensor, Callable[[Tensor], Tensor]],
                     penalty: Union[float, Tensor] = 1.0,
                     create_graph: bool = True) -> Dict[str, Tensor]:
    """Compute J and per-configuration diagnostics; no optimizer is invoked.

    penalty is either a scalar gamma or a vector (gamma_a), one positive value per
    coordinate: the penalty term is then sum_a gamma_a f_a^2, and the optimum is
    f*_a = (s_p - s_q)_a / (2 gamma_a), J* = <sum_a (s_p - s_q)_a^2 / (4 gamma_a)>.
    A per-coordinate penalty reweights the identities without changing their zeros.

    target_score may be a tensor or a differentiable callable. It is NEVER
    detached internally during training. create_graph=False is evaluation
    only: all returned tensors are detached. Norms are SUMS over coordinates,
    so the same penalty convention must be used for an analytic reference.
    """
    if torch.is_tensor(penalty):
        if penalty.ndim != 1 or not bool((penalty > 0).all()) or not bool(torch.isfinite(penalty).all()):
            raise ValueError("penalty vector must be one-dimensional, finite and positive")
    elif penalty <= 0 or not torch.isfinite(torch.tensor(penalty)):
        raise ValueError("penalty must be finite and positive")
    if samples.ndim != 2 or samples.shape[0] == 0:
        raise ValueError("samples must have nonempty shape (B,D)")
    with torch.enable_grad():
        x = samples if samples.requires_grad else samples.detach().requires_grad_(True)
        score = target_score(x) if callable(target_score) else target_score
        if score.shape != x.shape:
            raise ValueError("target_score must have the same shape as samples")
        if hasattr(critic, "forward_with_divergence"):
            values, div = critic.forward_with_divergence(x)
        else:
            values = critic(x)
            div = exact_divergence(values, x, create_graph=create_graph)
        if values.shape != x.shape or div.shape != (x.shape[0],):
            raise ValueError("Invalid critic output/divergence shape")
        norm2 = values.square().sum(1)
        stein = div + (score * values).sum(1)
        if torch.is_tensor(penalty):
            if penalty.shape != (x.shape[1],):
                raise ValueError("penalty vector must have one entry per coordinate")
            pen = (values.square() * penalty.to(values)).sum(1)
        else:
            pen = penalty * norm2
        objective = stein - pen
        result = dict(objective=objective.mean(), stein=stein.mean(),
                      penalty=pen.mean(), norm2=norm2.mean(),
                      objective_per_sample=objective, stein_per_sample=stein,
                      norm2_per_sample=norm2, values=values, divergence=div)
    if not create_graph:
        result = {key: value.detach() for key, value in result.items()}
    return result


@contextmanager
def frozen_critic(critic: nn.Module):
    """Freeze critic WEIGHTS, preserving derivatives with respect to inputs."""
    params = list(critic.parameters())
    states = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(False)
        yield critic
    finally:
        for p, state in zip(params, states):
            p.requires_grad_(state)


def load_critic_checkpoint(path, device="cpu"):
    """Load a calibration checkpoint; return (critic, full_metadata).

    Before reuse, check metadata['physics'] and sigma_probe: a critic learned
    in Hartree-whitened coordinates must be fed the same coordinates.
    """
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported Fisher critic checkpoint format")
    critic = build_critic(payload["critic_config"]).to(device)
    critic.load_state_dict(payload["critic_state_dict"])
    return critic, payload
