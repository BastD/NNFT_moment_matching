"""Pre-entrainement d'un SirenSampler PUR sur la gaussienne de Hartree.
===========================================================================
POURQUOI
===========================================================================
SirenSampler n'a pas de branche gaussienne : c = P_Lambda psi_{g_beta(eps)}.
Pour que le FNS demarre a Hartree, comme le generateur MLP du benchmark, on
entraine d'abord g_beta a reproduire la loi de Hartree, une fois pour toutes
par jeu (d, N, L, m2, lam). Le checkpoint se charge ensuite dans
train_fisher_phi4.py avec --generator_init.

===========================================================================
PERTE : DISTANCE D'ENERGIE + WASSERSTEIN TRANCHEE, COORDONNEES BLANCHIES
===========================================================================
Hartree s'echantillonne exactement : z_ref ~ N(0, I_D) en z = c / sigma_H.
On minimise la distance d'energie entre z_gen et z_ref,

    ED = 2 E|X - Y| - E|X - X'| - E|Y - Y'|,

estimee par U-statistiques (diagonales exclues) sur deux batches frais.
ED >= 0, = 0 ssi les lois coincident (MMD a noyau distance, caracteristique).
Pas de critique, pas d'adversaire, pas de largeur de noyau a regler. Le
blanchiment donne le meme poids a tous les modes.

L'ED seule est AVEUGLE aux queues en dimension D=49 : un mode de kurtosis
+0.44 laisse l'ED au niveau du bruit (mesure), et un pre-entrainement ED
seul finit avec une kurtosis en exces > 0.1 sur les 49 modes (U4_0 ~ -0.1).
On ajoute donc la distance de Wasserstein-2 TRANCHEE :

    SW2 = moyenne_u  (1/n) sum_i ( sort(u.z_gen)_i - q_i )^2,

sur les D axes (chaque mode, donc chaque marge) et n_slices directions
aleatoires unitaires tirees a chaque pas. Pour tout u unitaire, u.z_ref ~
N(0,1) exactement : on compare aux quantiles EXACTS q_i = Phi^-1((i-1/2)/n),
sans echantillon de reference. En 1D, W2 compare les quantiles, donc les
queues. Perte totale : ED + sw_weight * SW2.

===========================================================================
VALIDATION
===========================================================================
Sur n_eval configurations independantes : variance de chaque z_a (1 attendu),
correlations croisees (0), kurtosis en exces par mode (0), Binder du mode 0
(0), chi2 = <c_0^2> contre 1/m2_eff, ED contre une reference fraiche avec
son plancher de bruit (ED entre deux references independantes), et a la fin
le repliement aliasing_diagnostic sur le modele entraine.

Sorties (outdir) :
  siren_pretrained.pt          : checkpoint pour --generator_init
  pretrain_results.json        : historique, validations, configuration
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from tqdm import tqdm

from calibrate_fisher_hartree import HartreeReference, load_source, write_json
import siren_sampler as ss


def pairwise_distance(x, y):
    """|x_i - y_j| sans cdist : clamp avant sqrt, gradient fini partout."""
    d2 = (x.square().sum(1, keepdim=True) + y.square().sum(1).unsqueeze(0)
          - 2.0 * x @ y.T)
    return d2.clamp_min(1e-12).sqrt()


def gaussian_quantiles(n, device):
    """q_i = Phi^-1((i - 1/2)/n), quantiles exacts de N(0,1)."""
    return torch.special.ndtri((torch.arange(n, device=device, dtype=torch.float64) + 0.5) / n).float()


def slice_directions(dim, n_slices, device):
    """Les dim axes puis n_slices directions unitaires aleatoires, (dim, K)."""
    u = torch.randn(dim, n_slices, device=device)
    return torch.cat([torch.eye(dim, device=device), u / u.norm(dim=0, keepdim=True)], 1)


def sliced_w2(z, directions, quantiles):
    """W2^2 de chaque projection u.z contre N(0,1), (K,). z : (n, dim)."""
    proj = (z @ directions).sort(0).values
    return (proj - quantiles.unsqueeze(1)).square().mean(0)


def energy_distance(x, y):
    """ED non biaisee (U-statistiques). Renvoie (ED, E|X-Y|, E|X-X'|, E|Y-Y'|)."""
    n, m = x.shape[0], y.shape[0]
    xy = pairwise_distance(x, y).mean()
    xx = pairwise_distance(x, x)
    yy = pairwise_distance(y, y)
    xx = (xx.sum() - xx.diagonal().sum()) / (n * (n - 1))
    yy = (yy.sum() - yy.diagonal().sum()) / (m * (m - 1))
    return 2.0 * xy - xx - yy, xy, xx, yy


@torch.no_grad()
def validate(model, physics, n_eval, n_ed, seed):
    """Moments de la loi generee en z = c/sigma_H, comparee a N(0, I)."""
    dev = physics.device
    state = torch.get_rng_state(), (torch.cuda.get_rng_state_all()
                                    if torch.cuda.is_available() else None)
    torch.manual_seed(seed)
    try:
        c = torch.cat([model.sample(min(4096, n_eval - i)) for i in range(0, n_eval, 4096)])
        z = (c / physics.sigma).double()
        var = z.var(0)
        mean = z.mean(0)
        corr = torch.corrcoef(z.T)
        off = corr - torch.diag(torch.diag(corr))
        z2m, z4m = z.square().mean(0), z.pow(4).mean(0)
        kurt = z4m / z2m.square() - 3.0
        binder0 = 1.0 - float(z4m[0]) / (3.0 * float(z2m[0]) ** 2)
        chi2 = float(c[:, 0].double().square().mean())
        zg = z[:n_ed].float()
        ref1 = torch.randn(n_ed, physics.dim, device=dev)
        ref2 = torch.randn(n_ed, physics.dim, device=dev)
        ed = float(energy_distance(zg, ref1)[0])
        floor = float(energy_distance(ref2, ref1)[0])
        # Marges : W2 de chaque mode, sur TOUS les echantillons de validation.
        q = gaussian_quantiles(n_eval, dev)
        eye = torch.eye(physics.dim, device=dev)
        w2_axes = sliced_w2(z.float(), eye, q)
        w2_floor = sliced_w2(torch.randn(n_eval, physics.dim, device=dev), eye, q)
    finally:
        torch.set_rng_state(state[0])
        if state[1] is not None:
            torch.cuda.set_rng_state_all(state[1])
    n = z.shape[0]
    return dict(
        n_samples=n,
        var_z_min=float(var.min()), var_z_max=float(var.max()),
        var_z_max_abs_dev=float((var - 1).abs().max()),
        var_z_stat_err=math.sqrt(2.0 / n),
        mean_z_max_abs=float(mean.abs().max()),
        corr_offdiag_max_abs=float(off.abs().max()),
        corr_stat_err=1.0 / math.sqrt(n),
        excess_kurtosis_max_abs=float(kurt.abs().max()),
        excess_kurtosis_mode0=float(kurt[0]),
        excess_kurtosis_stat_err=math.sqrt(24.0 / n),
        binder_mode0=binder0,
        chi2=chi2, chi2_hartree=1.0 / physics.meff,
        chi2_dev_hartree_percent=100.0 * (chi2 * physics.meff - 1.0),
        energy_distance=ed, energy_distance_noise_floor=floor,
        w2_axes_mean=float(w2_axes.mean()), w2_axes_max=float(w2_axes.max()),
        w2_axes_worst_mode=int(w2_axes.argmax()),
        w2_axes_noise_floor_max=float(w2_floor.max()),
    )


def print_validation(step, v):
    tqdm.write(
        f"  [{step}] ED={v['energy_distance']:.2e} (plancher {v['energy_distance_noise_floor']:+.1e})"
        f"  W2marges max={v['w2_axes_max']:.1e} (plancher {v['w2_axes_noise_floor_max']:.1e})"
        f"  var(z) in [{v['var_z_min']:.3f}, {v['var_z_max']:.3f}]"
        f"  |corr|max={v['corr_offdiag_max_abs']:.3f}"
        f"  |kurt|max={v['excess_kurtosis_max_abs']:.3f}"
        f"  U4_0={v['binder_mode0']:+.4f}"
        f"  chi2={v['chi2']:.5f} (H {v['chi2_hartree']:.5f})")


def arguments():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--source', default='moment_matching_phi4.py')
    p.add_argument('--space_dim', type=int, choices=(1, 2, 3), default=2)
    p.add_argument('--n_modes', type=int, default=3)
    p.add_argument('--L', type=float, default=6.)
    p.add_argument('--m2', type=float, default=1.)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--siren_hidden', type=int, default=16)
    p.add_argument('--siren_latent', type=int, default=None, help='Defaut : D')
    p.add_argument('--hyper_hidden', type=int, default=64)
    p.add_argument('--hyper_depth', type=int, default=2)
    p.add_argument('--proj_grid', type=int, default=None, help='Defaut : 2*(4N+1)')
    p.add_argument('--omega0_first', type=float, default=6.)
    p.add_argument('--omega0_hidden', type=float, default=1.)
    p.add_argument('--direct', action='store_true',
                   help='Generateur de controle : l\'hypernetwork sort directement les c (pas de SIREN)')
    p.add_argument('--sw_weight', type=float, default=10.,
                   help='Poids de la Wasserstein tranchee (0 : ED seule)')
    p.add_argument('--n_slices', type=int, default=64,
                   help='Directions aleatoires par pas, en plus des D axes')
    p.add_argument('--batch_size', type=int, default=2048)
    p.add_argument('--n_steps', type=int, default=5000)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--lr_min_factor', type=float, default=0.05,
                   help='Decroissance cosinus de lr a lr*lr_min_factor')
    p.add_argument('--grad_clip', type=float, default=10.)
    p.add_argument('--eval_every', type=int, default=500)
    p.add_argument('--n_eval', type=int, default=20000)
    p.add_argument('--n_ed_eval', type=int, default=4096)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--outdir', default='output_mm/SIREN_pretrain_hartree')
    a = p.parse_args()
    for name in ('batch_size', 'n_steps', 'eval_every', 'n_eval', 'n_ed_eval'):
        if getattr(a, name) < 1:
            p.error(f'--{name} must be positive')
    if a.sw_weight < 0 or a.n_slices < 0:
        p.error('--sw_weight and --n_slices must be nonnegative')
    if a.batch_size < 2 or a.n_ed_eval < 2:
        p.error('energy distance needs at least 2 samples')
    return a


def main():
    a = arguments()
    if a.threads:
        torch.set_num_threads(a.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    torch.manual_seed(a.seed)
    source, source_path = load_source(a.source)
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    physics = HartreeReference(source, a.n_modes, a.L, a.space_dim, a.m2, a.lam, device)
    phys = dict(space_dim=a.space_dim, n_modes=a.n_modes, L=a.L, m2=a.m2, lam=a.lam,
                dim=physics.dim, m2_eff=physics.meff,
                sigma_hartree=physics.sigma.cpu().tolist())
    model = ss.SirenSampler(physics.basis, latent_dim=a.siren_latent,
                            hyper_hidden=a.hyper_hidden, hyper_depth=a.hyper_depth,
                            siren_hidden=a.siren_hidden, proj_grid=a.proj_grid,
                            omega0_first=a.omega0_first, omega0_hidden=a.omega0_hidden,
                            z2=True, device=device, direct=a.direct)
    if model.max_rank < physics.dim:
        raise SystemExit(f'rank(dc/deps) <= {model.max_rank} < D = {physics.dim}: use --hyper_hidden >= D '
                '(the generated law would have no density)')
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.n_steps,
                                                       eta_min=a.lr * a.lr_min_factor)
    outdir = Path(a.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    config = dict(arguments=vars(a), source=str(source_path), source_sha256=source_hash,
                  torch_version=str(torch.__version__), siren_config=model.config(),
                  physics=phys, target='Hartree N(0, I) en z = c/sigma_H',
                  loss=f'energy distance (U-statistique) + {a.sw_weight:g} * sliced W2 '
                       f'(D axes + {a.n_slices} directions aleatoires, quantiles exacts)')
    results = dict(config=config, training=[], validation=[], final=None,
                   aliasing=None, status='running')
    n_par = sum(p.numel() for p in model.parameters())
    print(f"Device: {device}; D={physics.dim}; m2_eff={physics.meff:.8f}; chi2_H={1/physics.meff:.8f}\n"
          f"SIREN pur : latent {model.latent_dim} -> {a.hyper_hidden}x{a.hyper_depth} -> "
          f"P={model.spec.n_weights} ; SIREN {2*a.space_dim}->{a.siren_hidden}->{a.siren_hidden}->1 ; "
          f"grille de projection {model.proj_grid}^{a.space_dim} ; {n_par} parametres", flush=True)

    def save(status):
        results['status'] = status
        results['elapsed_seconds'] = time.perf_counter() - start
        ss.save_pretrained(outdir / 'siren_pretrained.pt', model, phys,
                           extra=dict(config=config, step=step,
                                      validation=results['validation'][-1:] or None,
                                      final=results['final'], status=status))
        write_json(outdir / 'pretrain_results.json', results)

    quantiles = gaussian_quantiles(a.batch_size, device)
    start, step = time.perf_counter(), 0
    v = validate(model, physics, a.n_eval, a.n_ed_eval, a.seed + 1000003)
    results['validation'].append(dict(step=0, **v))
    print_validation(0, v)
    for step in (pbar := tqdm(range(1, a.n_steps + 1), desc='Pretrain', unit='step')):
        opt.zero_grad(set_to_none=True)
        z = model.sample(a.batch_size) / physics.sigma
        ref = torch.randn(a.batch_size, physics.dim, device=device)
        ed, xy, xx, yy = energy_distance(z, ref)
        sw = sliced_w2(z, slice_directions(physics.dim, a.n_slices, device), quantiles).mean()
        loss = ed + a.sw_weight * sw
        if not torch.isfinite(loss):
            save('failed')
            raise FloatingPointError('Perte non finie')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip))
        opt.step()
        sched.step()
        results['training'].append(dict(step=step, loss=float(loss), energy_distance=float(ed),
                                        sliced_w2=float(sw), grad_norm=norm,
                                        lr=sched.get_last_lr()[0]))
        pbar.set_postfix(ED=f'{float(ed):.2e}', SW2=f'{float(sw):.2e}')
        if step % a.eval_every == 0 or step == a.n_steps:
            v = validate(model, physics, a.n_eval, a.n_ed_eval, a.seed + 1000003 + step)
            results['validation'].append(dict(step=step, **v))
            print_validation(step, v)
            save('running')

    print('Validation finale et repliement...', flush=True)
    results['final'] = validate(model, physics, max(a.n_eval, 100000), a.n_ed_eval,
                                a.seed + 7000003)
    print_validation('final', results['final'])
    results['aliasing'] = ss.aliasing_diagnostic(model)
    for row in results['aliasing'].get('rows', []):
        print(f"  repliement grille {row['n_side']:3d}: rel_err_max={row['rel_error_max']:.2e}"
              f" mode0={row['mode0_abs_error']:.2e}", flush=True)
    save('completed')
    print(f"Checkpoint -> {outdir / 'siren_pretrained.pt'}\n"
          f"Resultats  -> {outdir / 'pretrain_results.json'}\n"
          f"Temps : {results['elapsed_seconds']:.1f} s", flush=True)


if __name__ == '__main__':
    main()
