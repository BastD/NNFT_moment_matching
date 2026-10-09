#!/usr/bin/env python3
"""Calibrate a learned Fisher--Stein critic on a FIXED Hartree ensemble.

Put this file and fisher_critic.py beside moment_matching_phi4.py, then run:

  python calibrate_fisher_hartree.py --source moment_matching_phi4.py \
      --lam 0.5 --batch_size 4096 --n_steps 3000 --outdir out_fisher_hartree

Requires PyTorch >= 2.0 and the dependencies of the imported source script.
No generator is trained and no HMC is run. Source code is imported, not
executed as a command. Only FourierBasis, theta_to_phi_grid, compute_action,
and hartree_meff are required from the source, so the test also works before
the all-mode R6 patch. The source action must use lambda * integral(phi^4).

TRAINING (no analytic teacher):
    z ~ N(0,I), theta = sigma_H * z, s_p(z) = -grad_z S(theta)
    maximize E[div f(z) + s_p(z).f(z) - gamma ||f(z)||^2]
Only the critic weights move. The known Hartree score -z is NOT used in
the training loss. Critic divergence is exact, without stochastic traces.

VALIDATION (independent fresh samples at every evaluation):
    delta(z) = s_p(z) + z
    f_star(z) = delta(z)/(2 gamma)
    J_star = E||delta||^2/(4 gamma)
    J_oracle(f) = E[delta.f - gamma||f||^2]
The oracle is DIAGNOSTIC ONLY. It has the same population expectation as
the Stein objective and often less noise. Its gap has the exact identity
    J_star - J_oracle(f) = gamma E||f-f_star||^2.
The best checkpoint is selected using the ordinary validation Stein
objective, not oracle MSE. Final testing uses a separate random stream.

For phi^4/Hartree, delta_a=-4 lambda sigma_a(T_a-3 v_H theta_a).
Wick's theorem gives the population reference in these whitened coordinates:
    J_star = (24 lambda^2/gamma) integral dx dy C_H(x,y)^4.
Translation invariance reduces this to V integral dy C_H(0,y)^4; the
source's 4N+1 grid integrates it exactly up to floating-point roundoff.

Outputs:
    calibration_config.json  : action, source hash, architecture, RNG seeds
    calibration_results.json : histories, independent final test, errors
    critic_latest.pt         : latest critic + optimizer + RNG states
    critic_best.pt           : best ordinary validation Stein objective

J may be negative at finite batch size. A positive held-out Stein residual
is evidence of a detected mismatch, not evidence that a GENERATOR can learn
to remove it. fraction_optimum_oracle=1-relative_l2_error_sq; this is not
the signal/noise ratio of a future generator's gradient. HMC control samples
are intentionally left for a separate experiment.
"""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import torch

from fisher_critic import (FisherCritic, exact_divergence, fisher_objective,
                           frozen_critic, load_critic_checkpoint)


def load_source(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Script source introuvable : {path}")
    spec = importlib.util.spec_from_file_location("phi4_fisher_source", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Import impossible : {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    for name in ("FourierBasis", "compute_action", "theta_to_phi_grid", "hartree_meff"):
        if not hasattr(module, name):
            raise ValueError(f"Le script source doit definir {name}.")
    return module, path


def positive_hartree_meff(k2, volume, m2, lam, prefactor=12.0):
    """Racine positive de x = m2 + prefactor lam (1/V) sum_a 1/(k_a^2 + x), par bissection.

    Valable pour tout m2, y compris m2 <= 0 (voir HartreeReference) ; identique a hmc_scan.py.
    """
    k2 = [float(v) for v in k2]
    f = lambda x: x - m2 - prefactor * lam * sum(1.0 / (k + x) for k in k2) / volume
    lo, hi = 1e-12, max(1.0, abs(m2)) + prefactor * lam * len(k2) / volume + 1.0
    if not f(lo) < 0 < f(hi):
        raise ValueError("Bissection Hartree : intervalle initial invalide.")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


class HartreeReference:
    """Fixed Gaussian and exact source-action score in z=theta/sigma_H."""

    def __init__(self, source, n_modes, L, space_dim, m2, lam, device):
        self.source, self.m2, self.lam = source, m2, lam
        self.device = torch.device(device)
        self.basis = source.FourierBasis(n_modes, L, space_dim).to(device)
        self.dim = self.basis.dim
        self.volume = L ** space_dim
        # Solve with double precision, even though the supplied FFT code
        # explicitly uses complex64 for synthesis.
        k2 = self.basis.k2_vec.detach().cpu().double()
        self.meff, ok = source.hartree_meff(k2, self.volume, m2, lam)
        self.hartree_solver = "source"
        if not ok or not math.isfinite(self.meff) or self.meff <= 0:
            # Le solveur de la source part de m2_eff = m2 et echoue des que m2 <= 0. En volume
            # fini, x - m2 - 12 lam G(x) croit strictement de -inf (terme 1/(V x) du mode zero)
            # a +inf sur x > 0 : la racine positive existe et est unique ; bissection.
            self.meff = positive_hartree_meff(k2, self.volume, m2, lam)
            self.hartree_solver = "bisection"
        if not math.isfinite(self.meff) or self.meff <= 0:
            raise ValueError("Pas de solution Hartree positive convergee pour ces parametres.")
        self.sigma = (self.basis.k2_vec + self.meff).rsqrt().detach()
        self.variance = float((1.0 / (k2 + self.meff)).sum() / self.volume)
        self.gap_error = abs(self.meff - m2 - 12.0 * lam * self.variance)
        with torch.no_grad():
            fields, self.n_pad = source.theta_to_phi_grid(
                torch.eye(self.dim, device=device), self.basis)
            self.E = fields.reshape(self.dim, -1).detach()
            self.measure = self.volume / self.n_pad ** space_dim
            gram = self.measure * (self.E.double() @ self.E.double().T)
            self.gram_error = float((gram - torch.eye(self.dim, device=device)).abs().max())
            if self.gram_error > 5e-5:
                raise ValueError(f"Base non orthonormee : erreur Gram={self.gram_error:.3e}")
            self.variance_grid = (self.sigma[:, None].square() * self.E.square()).sum(0)
            self.variance_grid_error = float((self.variance_grid - self.variance).abs().max())
            if self.variance_grid_error > 5e-5 * max(1., self.variance):
                raise ValueError("La covariance Hartree n'est pas spatialement constante.")
            self.free_hessian_trace = float(
                (self.sigma.square() * (self.basis.k2_vec + m2)).sum())
            ed = self.E.double()
            # Use double-precision covariance for the Wick reference.
            covariance0 = ((1.0 / (k2.to(device) + self.meff)) * ed[:, 0]) @ ed
            self.wick_fisher = float(96.0 * lam ** 2 * self.volume * self.measure
                                     * covariance0.pow(4).sum())

    def draw(self, n, generator):
        return torch.randn(n, self.dim, device=self.device, generator=generator)

    def score(self, z, create_graph=False):
        """Action differentiation from SOURCE, including its exact conventions."""
        with torch.enable_grad():
            x = z if z.requires_grad else z.detach().requires_grad_(True)
            action = self.source.compute_action(x * self.sigma, self.basis,
                                                self.m2, self.lam)
            grad, = torch.autograd.grad(action.sum(), x, create_graph=create_graph)
        return -grad if create_graph else -grad.detach()

    @torch.no_grad()
    def analytic_reference(self, z, score, penalty):
        delta = score + z
        optimum = delta / (2.0 * penalty)
        phi, _ = self.source.theta_to_phi_grid(z * self.sigma, self.basis)
        p2 = phi.reshape(z.shape[0], -1).square()
        trace_hessian = self.free_hessian_trace + 12.0 * self.lam * self.measure * (
            p2 * self.variance_grid).sum(1)
        div_optimum = (self.dim - trace_hessian) / (2.0 * penalty)
        return delta, optimum, div_optimum

    def check_source(self, seed):
        """Catch changed quartic conventions and incorrect analytic traces."""
        gen = torch.Generator(device=self.device).manual_seed(seed)
        z = self.draw(3, gen).requires_grad_(True)
        score = self.score(z, create_graph=True)
        with torch.no_grad():
            theta = z * self.sigma
            phi, _ = self.source.theta_to_phi_grid(theta, self.basis)
            t = phi.reshape(z.shape[0], -1).pow(3) @ self.E.T * self.measure
            expected = -self.sigma * ((self.basis.k2_vec + self.m2) * theta
                                       + 4.0 * self.lam * t)
            error = float((score.detach() - expected).abs().max())
            scale = max(1., float(expected.abs().max()))
        if error > 5e-5 * scale:
            raise ValueError("L'action source ne correspond pas a lambda * int(phi^4).")
        exact = self.dim + exact_divergence(score, z, create_graph=False)
        _, _, div_reference = self.analytic_reference(z.detach(), score.detach(), 0.5)
        trace_error = float((exact.detach() - div_reference).abs().max())
        if trace_error > 2e-4 * max(1., float(exact.detach().abs().max())):
            raise ValueError(f"Trace analytique incoherente : {trace_error:.3e}")
        return dict(action_score_max_abs_error=error,
                    analytic_trace_max_abs_error=trace_error,
                    gram_max_abs_error=self.gram_error,
                    variance_grid_max_abs_error=self.variance_grid_error,
                    hartree_gap_abs_error=self.gap_error)


class RunningMoments:
    """Streaming means and standard errors over iid configurations, in float64."""

    def __init__(self):
        self.data = {}

    def add(self, **vectors):
        for name, vector in vectors.items():
            v = vector.detach().double().reshape(-1)
            if not torch.isfinite(v).all():
                raise FloatingPointError(f"Diagnostic non fini : {name}")
            count = v.numel()
            mean = float(v.mean())
            m2 = float((v - mean).square().sum())
            n, oldmean, oldm2 = self.data.get(name, (0, 0., 0.))
            delta = mean - oldmean
            total = n + count
            self.data[name] = (total, oldmean + delta * count / total,
                               oldm2 + m2 + delta ** 2 * n * count / total)

    def summary(self):
        result = {}
        for name, (n, mean, m2) in self.data.items():
            std = math.sqrt(max(0., m2 / (n - 1))) if n > 1 else 0.
            se = std / math.sqrt(n)
            result[name] = dict(mean=mean, stderr=se, std_per_sample=std, n=n,
                                significance=mean / se if se > 0 else None)
        return result


def evaluate(critic, reference, penalty, n_samples, batch_size, generator):
    stats = RunningMoments()
    was_training = critic.training
    critic.eval()
    try:
        with frozen_critic(critic):
            for start in range(0, n_samples, batch_size):
                z = reference.draw(min(batch_size, n_samples - start), generator)
                score = reference.score(z)
                out = fisher_objective(critic, z, score, penalty, create_graph=False)
                with torch.no_grad():
                    delta, fstar, divstar = reference.analytic_reference(z, score, penalty)
                    f = out['values']
                    norm2star = fstar.square().sum(1)
                    optimum = penalty * norm2star
                    ref_stein = divstar + (score * fstar).sum(1)
                    oracle_stein = (delta * f).sum(1)
                    oracle = oracle_stein - penalty * out['norm2_per_sample']
                    error2 = (f - fstar).square().sum(1)
                    stats.add(
                        stein=out['stein_per_sample'],
                        objective_stein=out['objective_per_sample'],
                        norm2=out['norm2_per_sample'],
                        objective_oracle=oracle,
                        optimum_mc=optimum,
                        analytic_stein=ref_stein,
                        analytic_objective_stein=ref_stein - optimum,
                        analytic_norm2=norm2star,
                        critic_error2=error2,
                        critic_reference_dot=(f * fstar).sum(1),
                        ibp_difference=out['objective_per_sample'] - oracle,
                        analytic_ibp_difference=ref_stein - 2.0 * optimum,
                        oracle_gap_identity_error=optimum - oracle - penalty * error2)
    finally:
        critic.train(was_training)
    out = stats.summary()
    optimal_norm2 = out['analytic_norm2']['mean']
    denom = out['optimum_mc']['mean']
    usable = optimal_norm2 > 1e-12
    out['relative_l2_error_sq'] = out['critic_error2']['mean'] / optimal_norm2 if usable else None
    out['fraction_optimum_oracle'] = out['objective_oracle']['mean'] / denom if usable else None
    norm_product = out['norm2']['mean'] * optimal_norm2
    out['alignment'] = (out['critic_reference_dot']['mean'] / math.sqrt(norm_product)
                        if norm_product > 1e-24 else None)
    out['optimum_population_wick'] = reference.wick_fisher / (4.0 * penalty)
    return out


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    tmp.replace(path)


def save_checkpoint(path, critic, optimizer, config, reference, step, validation,
                    train_rng, val_rng):
    payload = dict(format_version=1, step=step, critic_config=critic.configuration(),
                   critic_state_dict={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                   optimizer_state_dict=optimizer.state_dict(),
                   physics=config['physics'], sigma_probe=reference.sigma.cpu(),
                   penalty=config['penalty'], config=config, validation=validation,
                   train_rng_state=train_rng.get_state(),
                   validation_rng_state=val_rng.get_state(),
                   torch_rng_state=torch.get_rng_state())
    tmp = Path(str(path) + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def number(x, fmt='.3e'):
    return 'n/a' if x is None else format(x, fmt)


def report(step, result):
    st, obj = result['stein'], result['objective_stein']
    ref = result['optimum_mc']
    ref_st = result['analytic_stein']
    print(f"  [{step}] Stein={st['mean']:+.3e} +/- {st['stderr']:.2e} "
          f"J={obj['mean']:+.3e} +/- {obj['stderr']:.2e}\n"
          f"       J_ref={ref['mean']:.3e} +/- {ref['stderr']:.2e} "
          f"fraction_oracle={number(result['fraction_optimum_oracle'], '.3f')} "
          f"erreur_L2_relative_carree={number(result['relative_l2_error_sq'], '.3f')} "
          f"alignement={number(result['alignment'], '.3f')}\n"
          f"       Stein_ref={ref_st['mean']:+.3e} +/- {ref_st['stderr']:.2e}", flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', default='moment_matching_phi4.py')
    p.add_argument('--space_dim', type=int, choices=(1, 2, 3), default=2)
    p.add_argument('--n_modes', type=int, default=3)
    p.add_argument('--L', type=float, default=6.)
    p.add_argument('--m2', type=float, default=1.)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--device', default='auto', help='auto, cpu, cuda or cuda:0')
    p.add_argument('--threads', type=int, default=4, help='CPU intra-op threads; 0 keeps default')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--batch_size', type=int, default=4096)
    p.add_argument('--n_steps', '--n_epochs', dest='n_steps', type=int, default=3000)
    p.add_argument('--hidden', type=int, nargs='+', default=[128, 128])
    p.add_argument('--activation', choices=('silu', 'tanh'), default='silu')
    p.add_argument('--no_z2', action='store_true', help='Disable exact odd critic')
    p.add_argument('--penalty', type=float, default=1., help='Fisher penalty gamma, NOT physical lambda')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--grad_clip', type=float, default=10.)
    p.add_argument('--eval_every', type=int, default=250)
    p.add_argument('--n_val_samples', type=int, default=65536)
    p.add_argument('--n_test_samples', type=int, default=500000)
    p.add_argument('--eval_batch_size', type=int, default=2048)
    p.add_argument('--outdir', default='out_fisher_hartree')
    a = p.parse_args()
    for name in ('batch_size', 'eval_every', 'eval_batch_size'):
        if getattr(a, name) < 1:
            p.error(f'--{name} must be positive')
    if a.n_val_samples < 2 or a.n_test_samples < 2:
        p.error('Validation and test need at least two samples')
    if a.n_steps < 0 or a.n_modes < 0 or a.threads < 0 or a.seed < 0:
        p.error('n_steps, n_modes, threads and seed must be nonnegative')
    # m2 <= 0 est permis (pres de la transition) : Hartree a toujours une racine positive si lam > 0
    if not math.isfinite(a.m2) or (a.m2 <= 0 and not a.lam > 0):
        p.error('--m2 must be finite, and m2 <= 0 requires --lam > 0')
    for name in ('L', 'penalty', 'lr', 'grad_clip'):
        if not math.isfinite(getattr(a, name)) or getattr(a, name) <= 0:
            p.error(f'--{name} must be finite and positive')
    if not math.isfinite(a.lam) or a.lam < 0:
        p.error('This Hartree calibration requires finite --lam >= 0')
    if len(a.hidden) not in (1, 2) or min(a.hidden) < 1:
        p.error('--hidden expects one or two positive widths')
    return a


def main():
    a = arguments()
    if a.threads:
        torch.set_num_threads(a.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    if torch.device(device).type not in ('cpu', 'cuda'):
        raise ValueError('Use cpu or cuda (the source uses complex FFT operations).')
    source, source_path = load_source(a.source)
    torch.manual_seed(a.seed)
    reference = HartreeReference(source, a.n_modes, a.L, a.space_dim, a.m2, a.lam, device)
    seeds = dict(initialization=a.seed, train=a.seed + 101, validation=a.seed + 202,
                 test=a.seed + 303, source_check=a.seed + 404)
    rng = {name: torch.Generator(device=device).manual_seed(seed)
           for name, seed in seeds.items() if name in ('train', 'validation', 'test')}
    critic = FisherCritic(reference.dim, a.hidden, a.activation, odd=not a.no_z2).to(device)
    optimizer = torch.optim.Adam(critic.parameters(), lr=a.lr)
    outdir = Path(a.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    print(f'Device: {device}; threads={torch.get_num_threads()}; dim={reference.dim}', flush=True)
    print(f'Action source: {source_path}\n'
          f'Hartree FIXE: m2_eff={reference.meff:.8f}, chi2={1/reference.meff:.8f}\n'
          f'Critique: hidden={a.hidden}, {a.activation}, Z2={not a.no_z2}; '
          f'{sum(p.numel() for p in critic.parameters())} parametres\n'
          f'Divergence exacte; penalty={a.penalty}; cible lambda={a.lam}\n'
          'Entrainement: objectif Stein uniquement. Reference analytique: diagnostic uniquement.',
          flush=True)
    checks = reference.check_source(seeds['source_check'])
    print(f"Verification de l'action et de la trace: OK. "
          f"Optimum population (Wick) J*={reference.wick_fisher/(4*a.penalty):.6e}", flush=True)
    config = dict(format_version=1, arguments=vars(a), source=str(source_path),
                  source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                  torch_version=str(torch.__version__), seeds=seeds, penalty=a.penalty,
                  critic_config=critic.configuration(),
                  physics=dict(space_dim=a.space_dim, n_modes=a.n_modes, L=a.L,
                               m2=a.m2, lam=a.lam, dim=reference.dim, n_pad=reference.n_pad,
                               interaction='lambda * integral(phi^4)',
                               whitening='z=theta/sigma_H; fixed Hartree scales',
                               m2_eff=reference.meff, v_hartree=reference.variance,
                               sigma_probe=reference.sigma.cpu().tolist()),
                  selection='maximum independent-validation objective_stein.mean',
                  source_checks=checks)
    write_json(outdir / 'calibration_config.json', config)
    results = dict(config=config, training=[], validation=[], final=None,
                   status='running', best_step=0)
    start = time.perf_counter()
    best_value = -math.inf
    latest_validation = None
    clipped = 0
    step = 0

    def validate(current_step):
        nonlocal best_value, latest_validation
        latest_validation = evaluate(critic, reference, a.penalty, a.n_val_samples,
                                     a.eval_batch_size, rng['validation'])
        results['validation'].append(dict(step=current_step, metrics=latest_validation))
        report(current_step, latest_validation)
        value = latest_validation['objective_stein']['mean']
        if value > best_value:
            best_value = value
            results['best_step'] = current_step
            save_checkpoint(outdir / 'critic_best.pt', critic, optimizer, config,
                            reference, current_step, latest_validation,
                            rng['train'], rng['validation'])
        save_checkpoint(outdir / 'critic_latest.pt', critic, optimizer, config,
                        reference, current_step, latest_validation,
                        rng['train'], rng['validation'])
        results['elapsed_seconds'] = time.perf_counter() - start
        write_json(outdir / 'calibration_results.json', results)

    try:
        validate(0)
        for step in range(1, a.n_steps + 1):
            critic.train()
            z = reference.draw(a.batch_size, rng['train'])
            # The physics score is fixed for a critic step. No Hartree score,
            # analytic f_star or oracle criterion enters this training loss.
            score = reference.score(z)
            optimizer.zero_grad(set_to_none=True)
            objective = fisher_objective(critic, z, score, a.penalty)['objective']
            if not torch.isfinite(objective):
                raise FloatingPointError(f'Objectif non fini au pas {step}')
            (-objective).backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                critic.parameters(), a.grad_clip, error_if_nonfinite=True))
            clipped += int(grad_norm > a.grad_clip)
            optimizer.step()
            results['training'].append(dict(step=step, objective=float(objective.detach()),
                                             grad_norm=grad_norm, clipped=grad_norm > a.grad_clip))
            if step % a.eval_every == 0 or step == a.n_steps:
                validate(step)
    except KeyboardInterrupt:
        # Save the actual number of completed optimizer updates.
        completed = len(results['training'])
        save_checkpoint(outdir / 'critic_latest.pt', critic, optimizer, config,
                        reference, completed, latest_validation, rng['train'], rng['validation'])
        results['status'] = 'interrupted'
        results['elapsed_seconds'] = time.perf_counter() - start
        write_json(outdir / 'calibration_results.json', results)
        print(f'\nInterrompu. Critique sauvegarde apres {completed} mises a jour : {outdir}')
        return

    print(f"Test final independant du meilleur checkpoint (pas {results['best_step']})...", flush=True)
    best, _ = load_critic_checkpoint(outdir / 'critic_best.pt', device)
    final = evaluate(best, reference, a.penalty, a.n_test_samples,
                     a.eval_batch_size, rng['test'])
    results['final'] = final
    results['status'] = 'completed'
    results['elapsed_seconds'] = time.perf_counter() - start
    results['gradient_clipping'] = dict(count=clipped, steps=len(results['training']))
    write_json(outdir / 'calibration_results.json', results)
    report(f"test, best={results['best_step']}", final)
    discrepancy = final['ibp_difference']
    print(f"  Coherence Stein/oracle : {discrepancy['mean']:+.3e} "
          f"+/- {discrepancy['stderr']:.2e}\n"
          f"  Temps total : {results['elapsed_seconds']:.1f} s\n"
          '  Si J*>0 : fraction_oracle proche de 1 et erreur_L2_relative_carree proche de 0\n'
          '  indiquent un critique proche de f*. Si J*=0, ces ratios ne sont pas definis.\n'
          '  Une faible fraction indique un apprentissage incomplet du critique.\n'
          '  La significativite de Stein et les erreurs sont dans le JSON.\n'
          f'Resultats -> {outdir / "calibration_results.json"}', flush=True)


if __name__ == '__main__':
    main()
