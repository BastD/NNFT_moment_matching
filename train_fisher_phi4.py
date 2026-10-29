#!/usr/bin/env python3
"""Alternating Fisher--Stein training for the existing Fourier phi^4 sampler.

Keep this file beside fisher_critic.py, calibrate_fisher_hartree.py and your
moment_matching_phi4.py. The existing files are imported, not modified.

Start from the calibrated critic and a Hartree-initialized generator:

  python train_fisher_phi4.py --source moment_matching_phi4.py \
      --critic_init out_fisher_hartree/critic_best.pt --lam 0.5 \
      --batch_size 4096 --n_critic 5 --n_steps 5000 \
      --lr_gen 1e-4 --lr_critic 1e-3 --outdir out_fisher_alternating

Resume a complete joint checkpoint (n_steps is a TOTAL number of generator
updates, not an additional number; 0 evaluates the checkpoint only):

  python train_fisher_phi4.py --resume out_fisher_alternating/training_latest.pt \
      --n_steps 10000 --outdir out_fisher_alternating

Resume restores physics, training hyperparameters, both Adam states and RNG.
Keep the same source implementation. Evaluation settings can be changed.
Explicit conflicting training flags on --resume are rejected.

Objective, in FIXED coordinates z=theta/sigma_H:
    J = E_q[div f(z) + s_p(z).f(z) - gamma ||f(z)||^2]
    s_p(z) = -grad_z S(sigma_H*z).
Each outer step maximizes J in the critic n_critic times, then minimizes J
in the generator once, using independent fresh batches. The generator step
differentiates through the score, the critic and its divergence, INCLUDING
the penalty. Freezing critic weights does not freeze its input derivatives.

The generator is the source's MLPSampler, with its exact global Z2 sampling,
or with --generator siren the SirenSampler of siren_sampler.py (hypernetwork
-> random SIREN weights -> P_Lambda projection). The pure SIREN does not start
at Hartree by itself: pass --generator_init siren_pretrained.pt, produced by
pretrain_siren_hartree.py (implies --generator siren, restores its architecture).
It starts at Hartree; sigma_H used by the objective NEVER adapts afterwards.
Without --critic_init, a 3000-step critic-only warmup is run by default.
Loaded critic weights start with a fresh Adam optimizer; joint resume restores
the optimizers. --accum_gen/--accum_critic average independent microbatches
before ONE update, and clipping is applied AFTER accumulation.

Diagnostics are independent of training and do not consume its RNG stream.
They report the CURRENT critic objective, NOT the maximized Fisher divergence.
A small/negative J can mean an under-trained critic. The Hartree oracle and
its fraction_optimum are deliberately NOT evaluated on a changing generator.
chi2, mode Binder, and pointwise-normalized U4_local use the original physical
conventions. Errors use a balanced-block jackknife over independent complete
configurations (not over spatial sites), conditional on the trained model.

Critic: --critic_local_hidden H [H] adds to the MLP critic a local term
    sigma_a w sum_x e_a(x) psi(phi(x + r)), psi applied at every grid point
(stencil 1 or 3, --critic_local_stencil), with an exact cheap divergence
(fisher_critic.HybridCritic). Its last layer starts at zero, so a calibrated
--critic_init critic is wrapped unchanged.

Objective: --objective fisher (default) trains the generator against the critic;
--objective probes trains it on FIXED Schwinger-Dyson probes only: the source's
SD residuals (--probe_sd r246 = R2, R4, R6 as in the fixed-probe runs; r2; none)
plus families of probes.py (--probe_families, each residual divided by its
per-sample noise under the initial Hartree ensemble, frozen), with the unbiased
paired estimator over two independent batches. The critic is then only a
monitor (--n_critic 0 allowed). --objective fisher+probes adds the probe loss,
times --probe_weight, to the Fisher objective of the generator.

Plateau stop (--plateau_window W > 0): at constant rates, the training critic's
J is averaged over the last W updates and over the W before; the plateau is
declared when the two means agree within --plateau_tol (relative) or within two
standard errors (blocks, linear trend removed), --plateau_patience checks in a
row (checked every W/10 updates, not before --plateau_min_step). With
--plateau_window_frac f, W = max(W, f * step): the test then bears on the slope of
J in log-time, which a fixed window misses when J decays slowly as a power law. A cosine decay of both rates then runs
for --plateau_decay_steps updates (or --plateau_decay_frac times the plateau
step), down to --lr_min_factor, and the run ends there: --n_steps is only the
maximum length of the constant phase (if no plateau is found by then, the decay
starts at n_steps, flagged as forced). Full copies of the run are kept in
plateau_step<s>/ (when the decay starts) and final_step<e>/ (at the end); each
is a run directory readable by audit_critic.py. No reference enters the test.

At the end, --audit_steps 500 trains a COPY of the critic with the generator
fixed, and evaluates it independently before/after. This does not alter the
trained pair. Set --audit_steps 0 to omit this additional diagnostic.

Outputs:
  fisher_training_results.json : training history and validation/test results
  training_latest.pt           : authoritative joint, resumable checkpoint
  model_latest.pt              : generator state_dict, as in the original code
  model_latest_config.json     : generator/physics settings
  critic_latest.pt             : loadable by load_critic_checkpoint
  critic_audit.pt              : final diagnostic critic copy, if requested
  plateau_step<s>/, final_step<e>/ : frozen copies of the run (plateau stop only)

Only COMPLETE updates are checkpointed, atomically. On interruption, resume
the last saved checkpoint (at most save_every outer steps can be lost).
There is no automatic 'best generator' selection by J: critics change and a
small J alone is not a valid generator-selection criterion. No HMC samples or
reference observables enter the training objective.
"""

import argparse
from contextlib import contextmanager
import copy
import hashlib
import math
from pathlib import Path
import shutil
import sys
import time

import torch
from tqdm import tqdm

from fisher_critic import (FisherCritic, HybridCritic, build_critic, fisher_objective,
                           frozen_critic, load_critic_checkpoint)
from calibrate_fisher_hartree import (HartreeReference, RunningMoments,
                                     load_source, write_json)


TRAINING_KEYS = (
    'space_dim', 'n_modes', 'L', 'm2', 'lam', 'hidden', 'depth', 'batch_size',
    'n_critic', 'lr_gen', 'lr_critic', 'penalty', 'penalty_power', 'accum_gen', 'accum_critic',
    'batch_size_critic', 'batch_size_gen',
    'grad_clip_gen', 'grad_clip_critic', 'seed', 'critic_warmup_steps',
    'critic_hidden', 'critic_activation', 'generator', 'siren_hidden',
    'siren_latent', 'hyper_hidden', 'hyper_depth', 'proj_grid', 'omega0_first',
    'omega0_hidden', 'siren_direct', 'ema_decay', 'lr_schedule', 'lr_decay_start', 'lr_min_factor',
    'critic_local_hidden', 'critic_local_stencil', 'critic_local_activation',
    'objective', 'probe_sd', 'probe_families', 'probe_weight', 'probe_norm_samples',
    'plateau_window', 'plateau_tol', 'plateau_patience', 'plateau_min_step',
    'plateau_decay_steps', 'plateau_decay_frac', 'plateau_window_frac')


SCHEDULE_KEYS = ('lr_schedule', 'lr_decay_start', 'lr_min_factor',
                 'plateau_window', 'plateau_tol', 'plateau_patience', 'plateau_min_step',
                 'plateau_decay_steps', 'plateau_decay_frac', 'plateau_window_frac')


def lr_factor(step, a):
    """Multiplier of both base learning rates at outer step `step`.

    Constant, or cosine from 1 at lr_decay_start down to lr_min_factor at
    n_steps. A pure function of the step, so resuming reproduces it exactly.
    """
    if a.lr_schedule == 'constant' or step <= a.lr_decay_start:
        return 1.
    t = min(1., (step - a.lr_decay_start) / max(1, a.n_steps - a.lr_decay_start))
    return a.lr_min_factor + (1. - a.lr_min_factor) * 0.5 * (1. + math.cos(math.pi * t))


def plateau_check(J, window, n_blocks=10):
    """Compare the means of J over the last `window` updates and the `window` before.

    Returns (mean_previous, mean_last, standard error of the difference), the errors
    from n_blocks contiguous blocks per window (J is autocorrelated along the run),
    after removing a linear trend of the block means: otherwise, while J still
    falls, the trend itself would pass for noise and trigger a false plateau.
    """
    prev, last = J[-2 * window:-window], J[-window:]
    out = []
    t = [i - (n_blocks - 1) / 2 for i in range(n_blocks)]
    stt = sum(u * u for u in t)
    for x in (prev, last):
        b = len(x) // n_blocks
        means = [sum(x[i * b:(i + 1) * b]) / b for i in range(n_blocks)]
        m = sum(means) / n_blocks
        slope = sum(u * (y - m) for u, y in zip(t, means)) / stt
        var = sum((y - m - slope * u) ** 2 for u, y in zip(t, means)) / (n_blocks - 2) / n_blocks
        out.append((m, var))
    (m1, v1), (m2, v2) = out
    return m1, m2, math.sqrt(v1 + v2)


def apply_plateau_schedule(a, plateau):
    """Cosine decay from the plateau step to its end; lr_factor stays a pure function."""
    a.lr_schedule = 'cosine'
    a.lr_decay_start = plateau['step']
    a.n_steps = plateau['end_step']


@torch.no_grad()
def update_ema(ema, model, decay):
    """ema <- decay * ema + (1 - decay) * model, parameters only."""
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1. - decay)


@contextmanager
def diagnostic_rng(seed):
    """The source sampler uses torch's global RNG; isolate diagnostic draws."""
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield


def capture_rng():
    return dict(cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    torch.set_rng_state(state['cpu'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        if len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('GPU count differs from checkpoint; exact RNG resume is unavailable.')
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


# A configuration whose critic penalty |f(z)|^2 exceeds this many batch
# medians is recorded (step, value, z) in results['outliers'].
OUTLIER_FACTOR = 100.
MAX_OUTLIERS = 2000


def batch_extremes(z, out):
    """Per-batch tails, measured BEFORE any gradient clipping.

    Off the support of the generated law nothing constrains the critic, so a
    rare configuration can carry a huge |f|^2 and dominate the batch mean.
    """
    norm2 = out['norm2_per_sample'].detach()
    i = int(norm2.argmax())
    med = float(norm2.median())
    item = dict(norm2_max=float(norm2[i]), norm2_median=med,
                z_absmax=float(z.detach().abs().max()))
    if item['norm2_max'] > OUTLIER_FACTOR * max(med, 1e-12):
        item['outlier'] = dict(norm2=item['norm2_max'], norm2_median=med,
                               objective=float(out['objective_per_sample'][i].detach()),
                               stein=float(out['stein_per_sample'][i].detach()),
                               z=[round(float(v), 4) for v in z[i].detach().cpu()])
    return item


def merge_extremes(items):
    """Max over microbatches; outliers are kept individually."""
    return dict(norm2_max=max(x['norm2_max'] for x in items),
                norm2_median=sum(x['norm2_median'] for x in items) / len(items),
                z_absmax=max(x['z_absmax'] for x in items),
                outliers=[x['outlier'] for x in items if 'outlier' in x])


def critic_step(model, critic, physics, optimizer, batch_size, penalty,
                accum=1, grad_clip=10.):
    """One critic ascent update. No generator graph is built."""
    optimizer.zero_grad(set_to_none=True)
    values, extremes = [], []
    for _ in range(accum):
        with torch.no_grad():
            z = model.sample(batch_size) / physics.sigma
        score = physics.score(z, create_graph=False)
        out = fisher_objective(critic, z, score, penalty)
        if not torch.isfinite(out['objective']):
            raise FloatingPointError('Non-finite critic objective')
        (-out['objective'] / accum).backward()
        values.append((float(out['objective'].detach()), float(out['stein'].detach())))
        extremes.append(batch_extremes(z, out))
    norm = float(torch.nn.utils.clip_grad_norm_(
        critic.parameters(), grad_clip, error_if_nonfinite=True))
    optimizer.step()
    return dict(J=sum(v[0] for v in values) / accum,
                Stein=sum(v[1] for v in values) / accum,
                grad_norm=norm, clipped=norm > grad_clip, **merge_extremes(extremes))


class ProbeObjective:
    """Fixed Schwinger-Dyson probes as a generator loss (unbiased paired estimator).

    loss = sum R2^A R2^B + sum R4^A R4^B + sum R6^A R6^B          (source SD, if probe_sd)
         + weight * sum_h (R_h^A / s_h) (R_h^B / s_h)              (probes.py families)
    A and B are two independent batches, so E[loss] is exactly the sum of squared
    population residuals. The SD residuals are those of the fixed-probe runs
    (source.field_probes / sd_residuals, R1 omitted under the Z2 symmetry, w4 = w6 = 1);
    s_h is the per-sample standard deviation of probe h under the INITIAL Hartree
    ensemble, computed once and frozen, so that every identity counts in units of its
    own noise without moving the zeros of the loss.
    """

    def __init__(self, source, physics, sd, families, weight, norm_samples, device):
        self.source, self.physics = source, physics
        self.sd, self.weight = sd, float(weight)
        self.families = list(families)
        self.eye = torch.eye(physics.dim, device=device)
        self.cubic_scale = None
        if sd == 'r246':
            self.cubic_scale = source.cubic_probe_scale(
                physics.basis, physics.sigma, physics.m2, physics.lam,
                n_samples=norm_samples, device=device)
        self.probes = self.mask = self.scale = None
        if self.families:
            from probes import Probes
            self.probes = Probes(physics.basis, physics.m2, physics.lam, device, torch.float32)
            self.mask = self.probes.mask(self.families)
            gen = torch.Generator(device='cpu').manual_seed(20261008)

            def hartree(n):
                return (torch.randn(n, physics.dim, generator=gen).to(device) * physics.sigma)
            self.scale = self.probes.noise_scale(hartree, norm_samples, mask=self.mask)

    def description(self):
        return dict(sd=self.sd, families=self.families, weight=self.weight,
                    n_family_probes=int(self.mask.sum()) if self.mask is not None else 0,
                    family_noise_scale=(self.scale.cpu().tolist() if self.scale is not None else None),
                    probe_names=([n for n, m in zip(self.probes.names, self.mask.tolist()) if m]
                                 if self.probes is not None else None))

    def _residuals(self, theta):
        out = {}
        if self.sd != 'none':
            r246 = self.sd == 'r246'
            Pi, D, T, P2x = self.source.field_probes(theta, self.physics.basis, self.physics.m2,
                                                     self.physics.lam, want_cubic=r246)
            _, R2, R4, R6 = self.source.sd_residuals(
                Pi, D, self.physics.sigma, self.eye, want_quartic=r246, T=T, phi2_proj=P2x,
                cubic_scale=self.cubic_scale, basis=self.physics.basis)
            out.update(R2=R2, R4=R4, R6=R6)
        if self.probes is not None:
            out['probes'] = self.probes.residuals(theta, self.mask).mean(0) / self.scale
        return out

    def loss(self, model, batch_size):
        """Differentiable paired loss on two fresh batches, and its parts as floats."""
        ra = self._residuals(model.sample(batch_size))
        rb = self._residuals(model.sample(batch_size))
        parts = {}
        for key in ('R2', 'R4', 'R6'):
            if ra.get(key) is not None:
                parts[key] = (ra[key] * rb[key]).sum()
        if 'probes' in ra:
            parts['probes'] = self.weight * (ra['probes'] * rb['probes']).sum()
        total = sum(parts.values())
        return total, {f'loss_{k}': float(v.detach()) for k, v in parts.items()}


def generator_step(model, critic, physics, optimizer, batch_size, penalty,
                   accum=1, grad_clip=10., use_fisher=True, probe_objective=None):
    """One generator descent update, including Hessian-of-action terms.

    use_fisher: descend the Fisher objective J of the frozen critic.
    probe_objective: add the fixed-probe loss (ProbeObjective), or use it alone.
    """
    optimizer.zero_grad(set_to_none=True)
    values, extremes, probe_parts = [], [], []
    with frozen_critic(critic):
        for _ in range(accum):
            loss = 0.
            if use_fisher:
                # These tensors MUST NOT be detached: the target score must retain
                # its input derivatives as well as the critic/divergence/penalty.
                z = model.sample(batch_size) / physics.sigma
                score = physics.score(z, create_graph=True)
                out = fisher_objective(critic, z, score, penalty, create_graph=True)
                if not torch.isfinite(out['objective']):
                    raise FloatingPointError('Non-finite generator objective')
                loss = out['objective']
                values.append((float(out['objective'].detach()), float(out['stein'].detach())))
                extremes.append(batch_extremes(z, out))
            if probe_objective is not None:
                ploss, parts = probe_objective.loss(model, batch_size)
                if not torch.isfinite(ploss):
                    raise FloatingPointError('Non-finite probe loss')
                loss = loss + ploss
                probe_parts.append(dict(loss_probe_total=float(ploss.detach()), **parts))
            (loss / accum).backward()
    norm = float(torch.nn.utils.clip_grad_norm_(
        model.parameters(), grad_clip, error_if_nonfinite=True))
    optimizer.step()
    if values:
        item = dict(J=sum(v[0] for v in values) / accum, Stein=sum(v[1] for v in values) / accum,
                    **merge_extremes(extremes))
    else:
        # Pas de critique dans la perte : rien a mesurer (None, et non NaN, pour le JSON)
        item = dict(J=None, Stein=None, norm2_max=0., norm2_median=1., z_absmax=None, outliers=[])
    if probe_parts:
        item.update({k: sum(p[k] for p in probe_parts) / len(probe_parts) for k in probe_parts[0]})
    return dict(grad_norm=norm, clipped=norm > grad_clip, **item)


def observables_from_sums(sums, n, ng, volume):
    mu = sums / n
    m2, m4, absm = mu[:3]
    p2, p4 = mu[3:3 + ng], mu[3 + ng:]
    if m2 <= 1e-25 or (p2 <= 1e-25).any():
        raise FloatingPointError('Degenerate generated variance: Binder ratios undefined.')
    return torch.stack((m2, 1. - m4 / (3. * m2.square()),
                        (1. - p4 / (3. * p2.square())).mean(),
                        absm / math.sqrt(volume), p2.mean(),
                        p2.std(unbiased=False) / p2.mean()))


def block_jackknife(blocks, counts, ng, volume):
    """Weighted delete-group pseudovalues; balanced groups differ by <=1 draw.

    Spatial correlations are retained inside each block. Point estimates
    use all samples; the jackknife estimates errors, not a bias correction.
    """
    total = blocks.sum(0)
    n = int(counts.sum())
    full = observables_from_sums(total, n, ng, volume)
    pseudovalues = []
    for block, count in zip(blocks, counts):
        ni = int(count)
        loo = observables_from_sums(total - block, n - ni, ng, volume)
        pseudovalues.append((n * full - (n - ni) * loo) / ni)
    pseudo = torch.stack(pseudovalues)
    weights = counts.double() / n
    center = (weights[:, None] * pseudo).sum(0)
    variance = (weights[:, None] * (pseudo - center).square()).sum(0) / (len(counts) - 1)
    names = ('chi2', 'binder_mode0', 'U4_local', 'abs_m', 'phi2_density', 'phi2_x_spread')
    out = {name: float(value) for name, value in zip(names, full)}
    out.update({name + '_err': float(err) for name, err in zip(names, variance.sqrt())})
    return out


def evaluate(model, critic, physics, penalty, n_samples, batch_size,
             n_blocks, seed):
    """Evaluate a fixed pair; preserve modes, parameter flags and training RNG."""
    previous = model.training, critic.training
    model.eval()
    critic.eval()
    ng = physics.E.shape[1]
    blocks = torch.zeros(n_blocks, 3 + 2 * ng, dtype=torch.float64)
    counts = torch.full((n_blocks,), n_samples // n_blocks, dtype=torch.int64)
    counts[:n_samples % n_blocks] += 1
    statistics = RunningMoments()
    try:
        with diagnostic_rng(seed), frozen_critic(critic):
            for i, size in enumerate(counts.tolist()):
                for start in range(0, size, batch_size):
                    nb = min(batch_size, size - start)
                    with torch.no_grad():
                        theta = model.sample(nb)
                        z = theta / physics.sigma
                        phi, _ = physics.source.theta_to_phi_grid(theta, physics.basis)
                        phi = phi.reshape(nb, -1).double()
                        t0 = theta[:, 0].double()
                        moment_sum = torch.cat((torch.stack((t0.square().sum(),
                                                            t0.pow(4).sum(),
                                                            t0.abs().sum())),
                                                phi.square().sum(0), phi.pow(4).sum(0)))
                        if not torch.isfinite(moment_sum).all():
                            raise FloatingPointError('Non-finite generated field moments')
                        blocks[i] += moment_sum.cpu()
                    score = physics.score(z, create_graph=False)
                    out = fisher_objective(critic, z, score, penalty, create_graph=False)
                    statistics.add(objective=out['objective_per_sample'],
                                   stein=out['stein_per_sample'], norm2=out['norm2_per_sample'])
    finally:
        model.train(previous[0])
        critic.train(previous[1])
    physical = block_jackknife(blocks, counts, ng, physics.volume)
    physical['chi2_dev_hartree'] = 100. * (physical['chi2'] * physics.meff - 1.)
    physical['chi2_dev_hartree_err'] = 100. * physical['chi2_err'] * physics.meff
    return dict(n_samples=n_samples, physical=physical, fisher=statistics.summary(),
                observable_error_method=f'balanced-block jackknife, {n_blocks} blocks',
                objective_is_optimized_divergence=False)


def check_critic_metadata(payload, physics, args):
    expected = dict(space_dim=args.space_dim, n_modes=args.n_modes,
                    L=args.L, m2=args.m2, lam=args.lam, dim=physics.dim)
    found = payload.get('physics', {})
    for name, value in expected.items():
        if name not in found or not math.isclose(float(found[name]), float(value),
                                                 rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError(f'Critic checkpoint has incompatible {name}: '
                             f'{found.get(name)} (requested {value})')
    sigma = payload.get('sigma_probe')
    if sigma is None or sigma.shape != physics.sigma.shape or not torch.allclose(
            sigma.to(physics.sigma), physics.sigma, rtol=2e-6, atol=1e-7):
        raise ValueError('Critic checkpoint uses different whitening coordinates.')
    if not math.isclose(float(payload.get('penalty', -1)), args.penalty, rel_tol=1e-9):
        raise ValueError('Use the same --penalty as in the critic calibration.')


def cpu_state(module):
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


def atomic_torch_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def critic_payload(critic, config, physics, step):
    return dict(format_version=1, step=step, step_unit='generator_update',
                critic_config=critic.configuration(), critic_state_dict=cpu_state(critic),
                physics=config['physics'], sigma_probe=physics.sigma.cpu(),
                penalty=config['arguments']['penalty'], config=config)


def print_evaluation(label, result):
    p, f = result['physical'], result['fisher']
    if result.get('siren'):            # None pour le generateur direct (pas de SIREN)
        h = result['siren']
        tqdm.write(f"  [{label}] SIREN repliement {h['grid']}^2 vs {h['reference_grid']}^2 : "
                   f"max={h['alias_max_over_sigma']:.2e} sigma_H, "
                   f"rms={h['alias_rms_over_sigma']:.1e}, "
                   f"mode0={h['alias_mode0_max_over_sigma']:.1e} ; "
                   f"|omega0 W1| max={h['w1_amp_max']:.2f} q99={h['w1_amp_q99']:.2f}")
    tqdm.write(f"  [{label}] chi2={p['chi2']:.6f} +/- {p['chi2_err']:.2e} "
          f"dev_H={p['chi2_dev_hartree']:+.2f}% "
          f"U4_0={p['binder_mode0']:+.5f} +/- {p['binder_mode0_err']:.2e}\n"
          f"       U4_local={p['U4_local']:+.5f} +/- {p['U4_local_err']:.2e} "
          f"phi2={p['phi2_density']:.6f}\n"
          f"       J={f['objective']['mean']:+.4e} +/- {f['objective']['stderr']:.2e} "
          f"Stein={f['stein']['mean']:+.4e} +/- {f['stein']['stderr']:.2e}")


   # print(f"  [{label}] chi2={p['chi2']:.6f} +/- {p['chi2_err']:.2e} "
   #       f"dev_H={p['chi2_dev_hartree']:+.2f}% "
   #       f"U4_0={p['binder_mode0']:+.5f} +/- {p['binder_mode0_err']:.2e}\n"
   #       f"       U4_local={p['U4_local']:+.5f} +/- {p['U4_local_err']:.2e} "
   #       f"phi2={p['phi2_density']:.6f}\n"
   #       f"       J={f['objective']['mean']:+.4e} +/- {f['objective']['stderr']:.2e} "
   #       f"Stein={f['stein']['mean']:+.4e} +/- {f['stein']['stderr']:.2e}", flush=True)


def audit_critic(model, critic, physics, args, step):
    """A diagnostic copy adapts to the frozen current generator; never replaces f."""
    previous = model.training
    model.eval()
    try:
        with diagnostic_rng(args.seed + 9000003 + step):
            probe = copy.deepcopy(critic).train()
            optimizer = torch.optim.Adam(probe.parameters(), lr=args.lr_critic)
            test_seed = args.seed + 9100003 + step
            before = evaluate(model, probe, physics, physics.penalty_term, args.n_audit_samples,
                              args.eval_batch_size, args.jackknife_blocks, test_seed)
            for j in range(args.audit_steps):
                critic_step(model, probe, physics, optimizer, args.batch_size_critic,
                            physics.penalty_term, args.accum_critic, args.grad_clip_critic)
                if (j + 1) % 250 == 0:
                    print(f'  Audit critique: {j + 1}/{args.audit_steps}', flush=True)
            # Same independent test configurations for before/after. They do
            # not enter audit training or checkpoint selection.
            after = evaluate(model, probe, physics, physics.penalty_term, args.n_audit_samples,
                             args.eval_batch_size, args.jackknife_blocks, test_seed)
    finally:
        model.train(previous)
    return probe, dict(steps=args.audit_steps, before=before, after=after,
                        updates_main_pair=False, comparison_uses_same_test_draws=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', default='moment_matching_phi4.py')
    choice = p.add_mutually_exclusive_group()
    choice.add_argument('--critic_init', help='Calibrated critic_best.pt; generator starts at Hartree')
    choice.add_argument('--resume', help='Joint training_latest.pt, NOT model_latest.pt')
    p.add_argument('--space_dim', type=int, choices=(1, 2, 3), default=2)
    p.add_argument('--n_modes', type=int, default=3)
    p.add_argument('--L', type=float, default=6.)
    p.add_argument('--m2', type=float, default=1.)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--hidden', type=int, default=64, help='Generator hidden width')
    p.add_argument('--depth', type=int, default=2, help='Generator hidden layers')
    p.add_argument('--generator', choices=('mlp', 'siren'), default='mlp',
                   help='mlp: source MLPSampler; siren: SirenSampler (siren_sampler.py)')
    p.add_argument('--siren_hidden', type=int, default=16, help='SIREN width (2 sine layers)')
    p.add_argument('--siren_latent', type=int, default=None,
                   help='Hypernetwork latent dimension (default D)')
    p.add_argument('--hyper_hidden', type=int, default=64, help='Hypernetwork width')
    p.add_argument('--hyper_depth', type=int, default=2, help='Hypernetwork hidden layers')
    p.add_argument('--proj_grid', type=int, default=None,
                   help='P_Lambda quadrature points per axis (default 2*(4N+1))')
    p.add_argument('--siren_direct', action='store_true',
                   help='Control generator: the hypernetwork outputs the coefficients c directly '
                        '(no SIREN, no projection); pretrain with pretrain_siren_hartree.py --direct')
    p.add_argument('--omega0_first', type=float, default=6.)
    p.add_argument('--omega0_hidden', type=float, default=1.)
    p.add_argument('--generator_init', default=None,
                   help='siren_pretrained.pt from pretrain_siren_hartree.py (SIREN at Hartree)')
    p.add_argument('--batch_size', type=int, default=4096)
    p.add_argument('--batch_size_critic', type=int, default=None,
                   help='Batch of each critic update (and of the audit); default: --batch_size')
    p.add_argument('--batch_size_gen', type=int, default=None,
                   help='Batch of each generator update; default: --batch_size')
    p.add_argument('--n_steps', '--n_epochs', dest='n_steps', type=int, default=5000)
    p.add_argument('--n_critic', type=int, default=5, help='Critic updates per generator update')
    p.add_argument('--lr_gen', type=float, default=1e-4)
    p.add_argument('--lr_critic', type=float, default=1e-3)
    p.add_argument('--penalty', type=float, default=1.)
    p.add_argument('--penalty_power', type=float, default=0.,
                   help='Per-mode penalty gamma_a = penalty * (sigma_a/sigma_0)^p in the whitened '
                        'coordinates. p=0: uniform (default). p=2: equivalent to training without the '
                        'Hartree whitening, i.e. all modes weighted equally in the Fisher divergence; '
                        'the zero mode keeps gamma. Reweights the identities, not the target.')
    p.add_argument('--accum_gen', type=int, default=1)
    p.add_argument('--accum_critic', type=int, default=1)
    p.add_argument('--grad_clip_gen', type=float, default=10.)
    p.add_argument('--grad_clip_critic', type=float, default=10.)
    p.add_argument('--critic_hidden', type=int, nargs='+', default=[128, 128])
    p.add_argument('--critic_activation', choices=('silu', 'tanh'), default='silu')
    p.add_argument('--critic_local_hidden', type=int, nargs='+', default=None,
                   help='Add a local term psi(phi(x+r)) to the critic (HybridCritic); widths of psi '
                        '(one or two layers, e.g. 32 32). Default: MLP critic only')
    p.add_argument('--critic_local_stencil', type=int, choices=(1, 3), default=1,
                   help='psi sees phi(x) only (1) or phi(x) and its neighbours (3)')
    p.add_argument('--critic_local_activation', choices=('silu', 'tanh'), default='silu')
    p.add_argument('--objective', choices=('fisher', 'probes', 'fisher+probes'), default='fisher',
                   help='Generator loss: Fisher objective of the critic, fixed SD probes, or both')
    p.add_argument('--probe_sd', choices=('r246', 'r2', 'none'), default='r246',
                   help='Source SD residuals in the probe loss: R2, R4, R6 (fixed-probe runs), R2, none')
    p.add_argument('--probe_families', nargs='*', default=[],
                   help='Additional probes.py families in the probe loss (e.g. L3 L5 B12 Ma00)')
    p.add_argument('--probe_weight', type=float, default=1.,
                   help='Weight of the noise-normalized probes.py families in the probe loss')
    p.add_argument('--probe_norm_samples', type=int, default=65536,
                   help='Hartree draws for the frozen probe normalizations')
    p.add_argument('--critic_warmup_steps', type=int, default=None,
                   help='Default 0 with --critic_init, 3000 without a calibrated critic')
    p.add_argument('--ema_decay', type=float, default=0.,
                   help='Exponential moving average of the generator weights, evaluated '
                        'and audited alongside the raw generator (0: off; 0.9995 ~ 2000 steps)')
    p.add_argument('--lr_schedule', choices=('constant', 'cosine'), default='constant',
                   help='cosine: both learning rates decay from lr_decay_start to n_steps')
    p.add_argument('--lr_decay_start', type=int, default=0,
                   help='Outer step at which the cosine decay starts')
    p.add_argument('--reschedule', action='store_true',
                   help='With --resume: allow explicit --lr_schedule, --lr_decay_start, --lr_min_factor and --plateau_* '
                        'to replace the saved schedule (e.g. a final decay after a constant-rate phase)')
    p.add_argument('--lr_min_factor', type=float, default=0.05,
                   help='Final learning rates = lr_min_factor * base values')
    p.add_argument('--plateau_window', type=int, default=0,
                   help='Plateau stop: window W of training-critic J (updates); 0 = off. Requires '
                        'constant rates; --n_steps is then the maximum constant phase')
    p.add_argument('--plateau_window_frac', type=float, default=0.,
                   help='Window grows with the run: W = max(plateau_window, frac * step), i.e. a test '
                        'of the slope of J in log-time (0: fixed window)')
    p.add_argument('--plateau_tol', type=float, default=0.05,
                   help='Plateau if |mean(last W) - mean(previous W)| <= tol * |mean(last W)| '
                        'or <= 2 standard errors')
    p.add_argument('--plateau_patience', type=int, default=3,
                   help='Consecutive positive checks (every W/10 updates) required')
    p.add_argument('--plateau_min_step', type=int, default=None, help='Default 2 W')
    p.add_argument('--plateau_decay_steps', type=int, default=None,
                   help='Length of the final cosine decay after the plateau (updates)')
    p.add_argument('--plateau_decay_frac', type=float, default=None,
                   help='Or: decay length = frac * plateau step')
    p.add_argument('--print_every', type=int, default=250)
    p.add_argument('--save_every', type=int, default=100)
    p.add_argument('--snapshot_every', type=int, default=0,
                   help='Every K updates, frozen copy of the generator (EMA if any) and critic in '
                        'snapshots/step<K>, readable by audit_critic.py (~3 MB at hyper_hidden 256); 0: off')
    p.add_argument('--n_diag_samples', type=int, default=20000)
    p.add_argument('--n_val_samples', type=int, default=500000, help='Final independent test size')
    p.add_argument('--eval_batch_size', type=int, default=2048)
    p.add_argument('--jackknife_blocks', type=int, default=20)
    p.add_argument('--audit_steps', type=int, default=500, help='Final fixed-generator critic audit; 0 skips it')
    p.add_argument('--n_audit_samples', type=int, default=65536)
    p.add_argument('--outdir', default='out_fisher_alternating')
    a = p.parse_args()
    explicit = {token.split('=')[0] for token in sys.argv[1:] if token.startswith('--')}
    if a.generator_init:
        if a.resume:
            p.error('--generator_init starts a new run; --resume restores the generator itself')
        if '--generator' in explicit and a.generator != 'siren':
            p.error('--generator_init requires --generator siren')
        a.generator = 'siren'
        saved = torch.load(a.generator_init, map_location='cpu', weights_only=False)
        if saved.get('kind') != 'siren_pretrained':
            p.error(f'{a.generator_init} is not a pretrain_siren_hartree.py checkpoint')
        # The architecture is that of the checkpoint; explicit conflicts are errors.
        for key, arg in (('latent_dim', 'siren_latent'), ('hyper_hidden', 'hyper_hidden'),
                         ('hyper_depth', 'hyper_depth'), ('siren_hidden', 'siren_hidden'),
                         ('proj_grid', 'proj_grid'), ('omega0_first', 'omega0_first'),
                         ('omega0_hidden', 'omega0_hidden'), ('direct', 'siren_direct')):
            value = saved['siren_config'].get(key, False if key == 'direct' else None)
            if '--' + arg in explicit and getattr(a, arg) != value:
                p.error(f'--{arg}={getattr(a, arg)} conflicts with --generator_init ({value})')
            setattr(a, arg, value)
    if a.reschedule and not a.resume:
        p.error('--reschedule only applies with --resume')
    resumed = None
    if a.resume:
        resumed = torch.load(a.resume, map_location='cpu', weights_only=True)
        if resumed.get('kind') != 'fisher_phi4_joint' or resumed.get('format_version') != 1:
            p.error('--resume requires this script\'s training_latest.pt')
        saved = resumed['config']['arguments']
        for key in TRAINING_KEYS:
            if key not in saved:
                # Option added after this checkpoint was written: the run never
                # used it, so an explicit value applies from the resume step on.
                continue
            if a.reschedule and key in SCHEDULE_KEYS and '--' + key in explicit:
                continue        # nouveau calendrier des taux, a partir du pas de reprise
            if '--' + key in explicit and getattr(a, key) != saved[key]:
                p.error(f'--resume restores --{key}={saved[key]}; conflicting override')
            setattr(a, key, saved[key])
        # Provenance only: the generator itself comes from the joint checkpoint.
        a.generator_init = saved.get('generator_init')
    elif a.critic_warmup_steps is None:
        a.critic_warmup_steps = 0 if a.critic_init else 3000
    # Separate critic / generator batches; None means --batch_size (previous behaviour).
    if a.batch_size_critic is None:
        a.batch_size_critic = a.batch_size
    if a.batch_size_gen is None:
        a.batch_size_gen = a.batch_size
    for name in ('siren_hidden', 'siren_latent', 'hyper_hidden', 'hyper_depth'):
        if getattr(a, name) is not None and getattr(a, name) < 1:
            p.error(f'--{name} must be positive')
    if a.n_critic < (0 if a.objective == 'probes' else 1):
        p.error('--n_critic must be positive (0 is allowed only with --objective probes)')
    if a.objective != 'fisher' and a.probe_sd == 'none' and not a.probe_families:
        p.error('--objective with probes needs --probe_sd r2/r246 or --probe_families')
    if a.objective == 'fisher' and (a.probe_families or '--probe_sd' in explicit):
        p.error('--probe_* options require --objective probes or fisher+probes')
    if a.critic_local_hidden is not None and (len(a.critic_local_hidden) not in (1, 2)
                                              or min(a.critic_local_hidden) < 1):
        p.error('--critic_local_hidden requires one or two positive widths')
    for name in ('hidden', 'depth', 'batch_size', 'batch_size_critic', 'batch_size_gen',
                 'accum_gen', 'accum_critic',
                 'print_every', 'save_every', 'eval_batch_size'):
        if getattr(a, name) < 1:
            p.error(f'--{name} must be positive')
    if a.jackknife_blocks < 2:
        p.error('--jackknife_blocks must be >= 2')
    for name in ('n_diag_samples', 'n_val_samples', 'n_audit_samples'):
        if getattr(a, name) < 2 * a.jackknife_blocks:
            p.error(f'--{name} must be >= 2 * jackknife_blocks')
    for name in ('n_steps', 'n_modes', 'threads', 'seed', 'audit_steps', 'critic_warmup_steps',
                 'snapshot_every'):
        if getattr(a, name) < 0:
            p.error(f'--{name} must be nonnegative')
    # m2 <= 0 est permis (pres de la transition) : Hartree a toujours une racine positive si lam > 0
    if not math.isfinite(a.m2) or (a.m2 <= 0 and not a.lam > 0):
        p.error('--m2 must be finite, and m2 <= 0 requires --lam > 0')
    for name in ('L', 'penalty', 'lr_gen', 'lr_critic', 'grad_clip_gen', 'grad_clip_critic',
                 'probe_weight'):
        value = getattr(a, name)
        if not math.isfinite(value) or value <= 0:
            p.error(f'--{name} must be finite and positive')
    if not math.isfinite(a.lam) or a.lam < 0:
        p.error('--lam must be finite and nonnegative')
    if not 0. <= a.ema_decay < 1.:
        p.error('--ema_decay must be in [0, 1)')
    if not 0. < a.lr_min_factor <= 1.:
        p.error('--lr_min_factor must be in (0, 1]')
    if a.lr_schedule == 'cosine' and a.n_steps and not 0 <= a.lr_decay_start < a.n_steps:
        p.error('--lr_decay_start must be in [0, n_steps)')
    if len(a.critic_hidden) not in (1, 2) or min(a.critic_hidden) < 1:
        p.error('--critic_hidden requires one or two positive widths')
    if a.plateau_window:
        if a.plateau_window < 20:
            p.error('--plateau_window must be >= 20 (10 blocks per window)')
        if a.lr_schedule != 'constant':
            p.error('--plateau_window requires --lr_schedule constant (the decay is triggered by the plateau)')
        if a.n_critic < 1:
            p.error('--plateau_window uses the training critic: --n_critic must be >= 1')
        if (a.plateau_decay_steps is None) == (a.plateau_decay_frac is None):
            p.error('--plateau_window requires exactly one of --plateau_decay_steps, --plateau_decay_frac')
        if a.plateau_decay_steps is not None and a.plateau_decay_steps < 1:
            p.error('--plateau_decay_steps must be positive')
        if a.plateau_decay_frac is not None and not 0. < a.plateau_decay_frac:
            p.error('--plateau_decay_frac must be positive')
        if not 0. <= a.plateau_window_frac < 0.5:
            p.error('--plateau_window_frac must be in [0, 0.5)')
        if not 0. < a.plateau_tol or a.plateau_patience < 1:
            p.error('--plateau_tol must be positive and --plateau_patience >= 1')
        if a.plateau_min_step is None:
            a.plateau_min_step = 2 * a.plateau_window
        if a.plateau_min_step < 2 * a.plateau_window:
            p.error('--plateau_min_step must be >= 2 * plateau_window')
    triggered = bool(resumed and resumed['results'].get('plateau'))
    if resumed and a.n_steps and a.n_steps < resumed['step'] and not triggered:
        p.error('--n_steps is a TOTAL count and must be >= the saved step (or 0 for evaluation)')
    return a, resumed


def main():
    a, resumed = arguments()
    if a.threads:
        torch.set_num_threads(a.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    if torch.device(device).type not in ('cpu', 'cuda'):
        raise ValueError('Use cpu or cuda for the source FFT operations.')
    source, source_path = load_source(a.source)
    if not hasattr(source, 'MLPSampler'):
        raise ValueError('Source must provide MLPSampler(dim, hidden, depth, z2).')
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if resumed and source_hash != resumed['config']['source_sha256']:
        raise ValueError('Source implementation changed since the joint checkpoint; use the original source.')
    torch.manual_seed(a.seed)
    physics = HartreeReference(source, a.n_modes, a.L, a.space_dim, a.m2, a.lam, device)
    # Penalite par mode : gamma_a = gamma (sigma_a/sigma_0)^p (p = 0 : scalaire, comme avant)
    if a.penalty_power:
        physics.penalty_term = (a.penalty * (physics.sigma / physics.sigma[0]) ** a.penalty_power).detach()
    else:
        physics.penalty_term = a.penalty
    checks = physics.check_source(a.seed + 404)
    if a.generator == 'siren':
        from siren_sampler import SirenSampler, load_pretrained, siren_health
        if a.generator_init and not resumed:
            # Pretrained at the Hartree of the SAME (d, N, L, m2, lam): checked.
            model, _ = load_pretrained(
                a.generator_init, physics.basis, device=device,
                physics=dict(space_dim=a.space_dim, n_modes=a.n_modes, L=a.L,
                             m2=a.m2, lam=a.lam))
            if not model.z2_symmetry:
                raise ValueError('Pretrained SIREN lacks the global Z2 symmetry.')
        else:
            model = SirenSampler(physics.basis, latent_dim=a.siren_latent,
                                 hyper_hidden=a.hyper_hidden, hyper_depth=a.hyper_depth,
                                 siren_hidden=a.siren_hidden, proj_grid=a.proj_grid,
                                 omega0_first=a.omega0_first, omega0_hidden=a.omega0_hidden,
                                 z2=True, device=device, direct=a.siren_direct)
            if not resumed:
                print('ATTENTION : SIREN non pre-entraine, le depart n\'est PAS Hartree '
                      '(utiliser --generator_init).', flush=True)
        if not resumed and model.max_rank < physics.dim:
            raise SystemExit(f'rank(dc/deps) <= {model.max_rank} < D = {physics.dim}: use --hyper_hidden >= D '
                    '(the generated law would have no density)')
        generator_class = 'siren_sampler.SirenSampler'
    else:
        model = source.MLPSampler(physics.dim, hidden=a.hidden, depth=a.depth, z2=True).to(device)
        if not hasattr(model, 'log_scale') or not getattr(model, 'z2_symmetry', False):
            raise ValueError('Expected source MLPSampler with log_scale and global Z2 symmetry.')
        with torch.no_grad():
            model.log_scale.copy_(physics.sigma.log())
        generator_class = 'source.MLPSampler'
    def with_local_term(mlp):
        # MLP critic -> HybridCritic if requested; the local term starts at zero.
        if a.critic_local_hidden is None:
            return mlp
        return HybridCritic(mlp, physics.E, physics.sigma, physics.measure,
                            (physics.n_pad,) * a.space_dim, a.critic_local_hidden,
                            a.critic_local_stencil, a.critic_local_activation).to(device)

    if resumed:
        critic = build_critic(resumed['critic_config']).to(device)
        model.load_state_dict(resumed['generator_state_dict'])
        critic.load_state_dict(resumed['critic_state_dict'])
        check_critic_metadata(resumed, physics, a)
    elif a.critic_init:
        critic, metadata = load_critic_checkpoint(a.critic_init, device)
        check_critic_metadata(metadata, physics, a)
        if isinstance(critic, HybridCritic):
            if a.critic_local_hidden is not None:
                raise ValueError('--critic_init is already a hybrid critic: drop --critic_local_*')
        else:
            critic = with_local_term(critic)
        cal_hash = metadata.get('config', {}).get('source_sha256')
        if cal_hash and cal_hash != source_hash:
            print('NOTE: source modifiee depuis la calibration; parametres, blanchiment et action controles.\n'
                  '      Verifier aussi que l\'ordre des coefficients Fourier est reste identique.', flush=True)
    else:
        critic = with_local_term(
            FisherCritic(physics.dim, a.critic_hidden, a.critic_activation, odd=True).to(device))
    probe_objective = None
    if a.objective != 'fisher':
        probe_objective = ProbeObjective(source, physics, a.probe_sd, a.probe_families,
                                         a.probe_weight, a.probe_norm_samples, device)
    gen_optimizer = torch.optim.Adam(model.parameters(), lr=a.lr_gen)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=a.lr_critic)
    if resumed:
        gen_optimizer.load_state_dict(resumed['generator_optimizer'])
        critic_optimizer.load_state_dict(resumed['critic_optimizer'])

    ema, ema_start = None, None
    if a.ema_decay:
        ema = copy.deepcopy(model).requires_grad_(False).eval()
        if resumed and resumed.get('ema_state_dict') is not None:
            ema.load_state_dict(resumed['ema_state_dict'])
            ema_start = resumed['ema_start_step']
        else:
            # Starts from the current generator (fresh run, or a run resumed
            # from a checkpoint written without EMA).
            ema_start = resumed['step'] if resumed else 0

    # Copie : la decroissance declenchee par le plateau modifie a, pas les arguments sauvegardes
    config = dict(arguments=dict(vars(a)), source=str(source_path), source_sha256=source_hash,
                  torch_version=str(torch.__version__), critic_config=critic.configuration(),
                  generator_class=generator_class, global_z2=True, source_checks=checks,
                  physics=dict(space_dim=a.space_dim, n_modes=a.n_modes, L=a.L, m2=a.m2,
                               lam=a.lam, dim=physics.dim, n_pad=physics.n_pad,
                               interaction='lambda * integral(phi^4)',
                               whitening='z=theta/sigma_H; fixed Hartree scales',
                               m2_eff=physics.meff, sigma_probe=physics.sigma.cpu().tolist()),
                  probe_objective=probe_objective.description() if probe_objective else None)
    outdir = Path(a.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(outdir / 'fisher_training_config.json', config)
    results = (resumed['results'] if resumed else
               dict(training=[], diagnostics=[], warmup=[], final=None, audit=None))
    results['config'] = config
    results['status'] = 'running'
    results['final'] = None
    results['final_ema'] = None
    results.setdefault('outliers', [])
    results['audit'] = None
    results['ema_start_step'] = ema_start
    if a.plateau_window:
        results.setdefault('plateau_checks', [])
        if results.get('plateau'):
            # Decay already triggered before the interruption: same calendar, same end.
            apply_plateau_schedule(a, results['plateau'])
    plateau_streak = 0
    step = resumed['step'] if resumed else 0
    warmup_done = resumed['warmup_done'] if resumed else 0
    critic_updates = resumed['critic_updates'] if resumed else 0
    elapsed_before = resumed.get('elapsed_seconds', 0.) if resumed else 0.
    start_time = time.perf_counter()
    if resumed:
        restore_rng(resumed['rng'])
    print(f'Device: {device}; threads={torch.get_num_threads()}; dim={physics.dim}\n'
          f'Action source: {source_path}\n'
          f'Blanchiment Hartree FIXE: m2_eff={physics.meff:.8f}, chi2_H={1/physics.meff:.8f}\n'
          f'Generateur: {generator_class}, {sum(p.numel() for p in model.parameters())} parametres; Z2 globale\n'
          f'Critique: {type(critic).__name__}, {sum(p.numel() for p in critic.parameters())} parametres; '
          f'divergence exacte'
          f"{'' if not isinstance(critic, HybridCritic) else f' (terme local {critic.local_hidden}, gabarit {critic.stencil})'}\n"
          f'Objectif du generateur: {a.objective}'
          f"{'' if probe_objective is None else f' (SD {a.probe_sd}, familles {a.probe_families or []}, poids {a.probe_weight:g})'}\n"
          f'Alternance: {a.n_critic} pas critique / 1 pas generateur; '
          f'lr_C={a.lr_critic:g}, lr_G={a.lr_gen:g}, gamma={a.penalty:g}'
          f"{'' if not a.penalty_power else f' x (sigma_a/sigma_0)^{a.penalty_power:g} (de {float(physics.penalty_term.min()):.3g} a {float(physics.penalty_term.max()):.3g})'}\n"
          f'Batch effectif par update: C={a.batch_size_critic*a.accum_critic}, G={a.batch_size_gen*a.accum_gen}\n'
          f'Critique initial: {a.critic_init or a.resume or "nouveau"}; depart au pas {step}', flush=True)
    if a.lr_schedule == 'cosine':
        print(f'lr: cosinus de x1 au pas {a.lr_decay_start} a x{a.lr_min_factor:g} au pas {a.n_steps}',
              flush=True)
    if a.plateau_window:
        print(f"Arret au plateau de J: fenetre {a.plateau_window}, tolerance {a.plateau_tol:g} ou 2 sigma, "
              f"{a.plateau_patience} controles, pas >= {a.plateau_min_step}; puis decroissance cosinus de "
              + (f'{a.plateau_decay_steps} pas' if a.plateau_decay_steps else f'{a.plateau_decay_frac:g} x le pas du plateau')
              + f" jusqu'a x{a.lr_min_factor:g}; "
              + (f"decroissance deja declenchee au pas {results['plateau']['step']}, fin au pas {a.n_steps}"
                 if results.get('plateau') else f"phase constante d'au plus {a.n_steps} pas"), flush=True)
    if ema is not None:
        print(f'EMA du generateur: decay={a.ema_decay:g} (~{1 / (1 - a.ema_decay):.0f} pas), '
              f'depuis le pas {ema_start}; diagnostics, validation finale et audit sur l\'EMA',
              flush=True)
    print('J est mesure avec le critique courant : sa baisse seule ne prouve pas la convergence.', flush=True)

    def save():
        results['elapsed_seconds'] = elapsed_before + time.perf_counter() - start_time
        payload = dict(kind='fisher_phi4_joint', format_version=1, step=step,
                       warmup_done=warmup_done, critic_updates=critic_updates,
                       config=config, results=results, rng=capture_rng(),
                       physics=config['physics'], sigma_probe=physics.sigma.cpu(), penalty=a.penalty,
                       critic_config=critic.configuration(),
                       generator_state_dict=cpu_state(model), critic_state_dict=cpu_state(critic),
                       generator_optimizer=gen_optimizer.state_dict(),
                       critic_optimizer=critic_optimizer.state_dict(),
                       ema_state_dict=cpu_state(ema) if ema is not None else None,
                       ema_start_step=ema_start,
                       elapsed_seconds=results['elapsed_seconds'])
        atomic_torch_save(payload, outdir / 'training_latest.pt')
        atomic_torch_save(cpu_state(model), outdir / 'model_latest.pt')
        if ema is not None:
            atomic_torch_save(cpu_state(ema), outdir / 'model_ema.pt')
        atomic_torch_save(critic_payload(critic, config, physics, step), outdir / 'critic_latest.pt')
        write_json(outdir / 'model_latest_config.json',
                   dict(model=a.generator, hidden=a.hidden, depth=a.depth, z2=True,
                        siren=(dict(model.config(), generator_init=a.generator_init)
                               if a.generator == 'siren' else None),
                        space_dim=a.space_dim, n_modes=a.n_modes, L=a.L, m2=a.m2,
                        lam=a.lam, loss=a.objective, source=str(source_path)))
        write_json(outdir / 'fisher_training_results.json', results)

    def snapshot(name, light=False):
        """Frozen copy of the run directory files (a run readable by audit_critic.py).
        light : generateur (EMA s'il existe) + critique + configs, sans etat d'optimiseur."""
        target = outdir / name
        target.mkdir(parents=True, exist_ok=True)
        files = (('model_ema.pt' if ema is not None else 'model_latest.pt', 'critic_latest.pt',
                  'model_latest_config.json', 'fisher_training_config.json') if light else
                 ('training_latest.pt', 'model_latest.pt', 'model_ema.pt', 'critic_latest.pt',
                  'model_latest_config.json', 'fisher_training_config.json', 'fisher_training_results.json'))
        for f in files:
            if (outdir / f).exists():
                shutil.copy2(outdir / f, target / f)
        print(f'Copie figee du run -> {target}', flush=True)

    def plateau_trigger(current_step, forced, check=None):
        decay = (a.plateau_decay_steps if a.plateau_decay_steps is not None
                 else max(1, round(a.plateau_decay_frac * current_step)))
        results['plateau'] = dict(step=current_step, forced=forced, decay_steps=decay,
                                  end_step=current_step + decay, check=check)
        apply_plateau_schedule(a, results['plateau'])
        pbar.total = a.n_steps
        pbar.refresh()
        tqdm.write(f"  [{current_step}] {'Pas de plateau avant n_steps : decroissance forcee' if forced else 'Plateau de J detecte'}"
                   f" ; decroissance cosinus sur {decay} pas, fin au pas {a.n_steps}")
        diagnostic(current_step)
        save()
        snapshot(f'plateau_step{current_step}')

    def measure(generator, n_samples, seed, n_health):
        out = evaluate(generator, critic, physics, physics.penalty_term, n_samples,
                       a.eval_batch_size, a.jackknife_blocks, seed)
        if a.generator == 'siren':
            out['siren'] = siren_health(generator, physics.sigma, n_samples=n_health)
        return out

    def diagnostic(current_step):
        seed = a.seed + 1000003 + current_step
        entry = dict(step=current_step, metrics=measure(model, a.n_diag_samples, seed, 256))
        print_evaluation(current_step, entry['metrics'])
        if ema is not None:
            # Same seed: raw and EMA differ by the weights only.
            entry['metrics_ema'] = measure(ema, a.n_diag_samples, seed, 256)
            print_evaluation(f'{current_step} EMA', entry['metrics_ema'])
        results['diagnostics'].append(entry)

    # Establish a resumable initial state before any optimizer update.
    save()
    try:
        if a.n_steps:
            while warmup_done < a.critic_warmup_steps:
                item = critic_step(model, critic, physics, critic_optimizer, a.batch_size_critic,
                                   physics.penalty_term, a.accum_critic, a.grad_clip_critic)
                warmup_done += 1
                critic_updates += 1
                if warmup_done % a.print_every == 0 or warmup_done == a.critic_warmup_steps:
                    results['warmup'].append(dict(step=warmup_done, **item))
                    print(f"  Warmup critique {warmup_done}/{a.critic_warmup_steps}: J={item['J']:+.3e}",
                          flush=True)
                if warmup_done % a.save_every == 0 or warmup_done == a.critic_warmup_steps:
                    save()
        if not resumed or a.n_steps == 0:
            diagnostic(step)
            save()
        pbar = tqdm(initial=step, total=a.n_steps, desc='Fisher', unit='step')
        while step < a.n_steps:
            next_step = step + 1
            model.train()
            critic.train()
            factor = lr_factor(next_step, a)
            for optimizer, base in ((gen_optimizer, a.lr_gen), (critic_optimizer, a.lr_critic)):
                for group in optimizer.param_groups:
                    group['lr'] = base * factor
            gen_optimizer.zero_grad(set_to_none=True)
            cstats = []
            for _ in range(a.n_critic):
                cstats.append(critic_step(model, critic, physics, critic_optimizer,
                                          a.batch_size_critic, physics.penalty_term, a.accum_critic,
                                          a.grad_clip_critic))
                critic_updates += 1
            critic_optimizer.zero_grad(set_to_none=True)
            gstats = generator_step(model, critic, physics, gen_optimizer, a.batch_size_gen,
                                    physics.penalty_term, a.accum_gen, a.grad_clip_gen,
                                    use_fisher=(a.objective != 'probes'),
                                    probe_objective=probe_objective)
            if ema is not None:
                update_ema(ema, model, a.ema_decay)
            step = next_step
            if cstats:
                cmean = {name: sum(c[name] for c in cstats) / len(cstats)
                         for name in ('J', 'Stein', 'grad_norm', 'norm2_median')}
                cmean['clipped_count'] = sum(c['clipped'] for c in cstats)
                cmean['norm2_max'] = max(c['norm2_max'] for c in cstats)
                cmean['z_absmax'] = max(c['z_absmax'] for c in cstats)
            else:   # --objective probes --n_critic 0 : pas de critique entraine
                cmean = dict(J=None, Stein=None, grad_norm=0., norm2_median=None,
                             clipped_count=0, norm2_max=None, z_absmax=None)
            for source, found in [('critic', o) for c in cstats for o in c.pop('outliers')] + \
                                 [('generator', o) for o in gstats.pop('outliers')]:
                if len(results['outliers']) < MAX_OUTLIERS:
                    results['outliers'].append(dict(step=next_step, source=source, **found))
                results['outlier_count'] = results.get('outlier_count', 0) + 1
            fmt = lambda x, spec: 'n/a' if x is None else format(x, spec)
            pbar.set_postfix(J_C=fmt(cmean['J'], '+.2e'), J_G=fmt(gstats['J'], '+.2e'))
            results['training'].append(dict(step=step, critic=cmean, generator=gstats,
                                            lr_factor=factor))
            if step == 1 or step % a.print_every == 0 or step == a.n_steps:
                tqdm.write(f"  [{step}] train J_C={fmt(cmean['J'], '+.3e')}, J_G={fmt(gstats['J'], '+.3e')}, "
                           f"grad_C={cmean['grad_norm']:.3e}, grad_G={gstats['grad_norm']:.3e}, "
                           f"|f|^2 max/med G={gstats['norm2_max'] / max(gstats['norm2_median'], 1e-12):.0f}, "
                           f"outliers cumules={results.get('outlier_count', 0)}"
                           + ('' if probe_objective is None else ', sondes ' + ', '.join(
                               f"{k[5:]}={v:+.3e}" for k, v in gstats.items() if k.startswith('loss_'))))
                #print(f"  [{step}] train J_C={cmean['J']:+.3e}, J_G={gstats['J']:+.3e}, "
                #      f"grad_C={cmean['grad_norm']:.3e}, grad_G={gstats['grad_norm']:.3e}", flush=True)
                diagnostic(step)
            snap = a.snapshot_every and step % a.snapshot_every == 0
            if snap or step % a.save_every == 0 or step % a.print_every == 0 or step == a.n_steps:
                save()
            if snap:    # etat AVANT une eventuelle instabilite (L = 12, largeur 256)
                snapshot(f'snapshots/step{step}', light=True)
            pbar.update(1)
            if a.plateau_window and not results.get('plateau'):
                every = max(1, a.plateau_window // 10)
                window = max(a.plateau_window, int(a.plateau_window_frac * step))
                if step >= max(a.plateau_min_step, 2 * window) and step % every == 0:
                    J = [t['critic']['J'] for t in results['training'][-2 * window:]]
                    if len(J) == 2 * window:
                        m1, m2, se = plateau_check(J, window)
                        ok = abs(m2 - m1) <= max(a.plateau_tol * abs(m2), 2. * se)
                        plateau_streak = plateau_streak + 1 if ok else 0
                        check = dict(step=step, window=window, J_previous=m1, J_last=m2, stderr=se, ok=ok,
                                     streak=plateau_streak)
                        results['plateau_checks'].append(check)
                        if plateau_streak >= a.plateau_patience:
                            plateau_trigger(step, False, check)
                if not results.get('plateau') and step == a.n_steps:
                    plateau_trigger(step, True)
        pbar.close()

        print('Validation finale independante...', flush=True)
        final_seed = a.seed + 7000003 + step
        results['final'] = measure(model, a.n_val_samples, final_seed, 1024)
        print_evaluation('final', results['final'])
        if ema is not None:
            results['final_ema'] = measure(ema, a.n_val_samples, final_seed, 1024)
            print_evaluation('final EMA', results['final_ema'])
        save()
        if a.audit_steps:
            audited = ema if ema is not None else model
            print(f'Audit final: {a.audit_steps} mises a jour d\'une copie du critique, '
                  f'generateur fige ({"EMA" if ema is not None else "brut"})...', flush=True)
            probe, audit = audit_critic(audited, critic, physics, a, step)
            audit['generator'] = 'ema' if ema is not None else 'raw'
            results['audit'] = audit
            atomic_torch_save(critic_payload(probe, config, physics, step), outdir / 'critic_audit.pt')
            for label in ('before', 'after'):
                j = audit[label]['fisher']['objective']
                print(f"  Audit {label}: J={j['mean']:+.5e} +/- {j['stderr']:.2e}", flush=True)
        results['status'] = 'completed'
        save()
        if a.plateau_window and results.get('plateau'):
            snapshot(f'final_step{step}')
    except KeyboardInterrupt:
        print('\nInterrompu : le dernier checkpoint complet est conserve. '
              f'Reprendre avec --resume {outdir / "training_latest.pt"}', flush=True)
        return
    except (FloatingPointError, RuntimeError):
        print('\nEchec numerique : le dernier checkpoint complet est conserve dans '
              f'{outdir / "training_latest.pt"}', flush=True)
        raise
    print(f"Resultats -> {outdir / 'fisher_training_results.json'}\n"
          f"Checkpoint complet -> {outdir / 'training_latest.pt'}\n"
          f"Temps cumule : {results['elapsed_seconds']:.1f} s", flush=True)


if __name__ == '__main__':
    main()

