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
    critic = FisherCritic(**payload["critic_config"]).to(device)
    critic.load_state_dict(payload["critic_state_dict"])
    return critic, payload
