"""Metrique tiree en arriere du P_Lambda SIREN entraine, et cout d'un HMC dans ses poids.
===========================================================================
Pour un generateur SIREN sauvegarde (par defaut le modele EMA du run de
reference), ce script mesure :

1. le spectre de G = J^T J, J = dc/domega (D x P), sur n_config
   configurations : rang effectif, valeurs propres non nulles, conditionnement,
   log pdet G (siren_sampler.pullback_metric) ;
2. le temps, pour UNE configuration (comme dans une chaine HMC), de
     - la force de l'action en c        : dS/dc                    (HMC de reference)
     - la force de l'action en omega    : dS(c(omega))/domega
     - le jacobien J (D passes arriere)
     - le gradient de 1/2 log pdet G     : terme de volume de la force HMC en omega
3. l'extrapolation au budget du HMC de reference : n_traj trajectoires x
   n_leapfrog pas, une force par pas.

Les temps dependent de la machine : ils sont a comparer entre eux, sur la
meme machine, et non au temps mur du HMC de reference (autre processeur).

Sortie : <run>/siren_pullback_cost.json
Usage  : python siren_pullback_cost.py [--run DIR] [--which ema|latest]
"""
import argparse
import json
from pathlib import Path
import platform
import statistics as st
import time

import torch

import siren_sampler as ss
from calibrate_fisher_hartree import HartreeReference, load_source


def timed(fn, reps):
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', default='output_mm/FNS_SIREN_sw_E_200000_B_4096_C_5_lrC_3e-3_lrG_5e-5_ema_cos')
    p.add_argument('--which', choices=('ema', 'latest'), default='ema')
    p.add_argument('--source', default='moment_matching_phi4.py')
    p.add_argument('--n_config', type=int, default=64)
    p.add_argument('--reps', type=int, default=20)
    p.add_argument('--n_traj', type=float, default=1e6)
    p.add_argument('--n_leapfrog', type=int, default=20)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=999)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    run = Path(a.run)
    args = json.loads((run / 'fisher_training_config.json').read_text())['arguments']
    source, _ = load_source(a.source)
    ph = HartreeReference(source, args['n_modes'], args['L'], args['space_dim'],
                          args['m2'], args['lam'], 'cpu')
    g = ss.SirenSampler(ph.basis, latent_dim=args['siren_latent'], hyper_hidden=args['hyper_hidden'],
                        hyper_depth=args['hyper_depth'], siren_hidden=args['siren_hidden'],
                        proj_grid=args['proj_grid'], omega0_first=args['omega0_first'],
                        omega0_hidden=args['omega0_hidden'], z2=True)
    g.load_state_dict(torch.load(run / f'model_{a.which}.pt', map_location='cpu'))
    g.eval()

    # ------------------------------------------------------------ 1. spectre
    t0 = time.perf_counter()
    pm = ss.pullback_metric(g, n_config=a.n_config, seed=a.seed)
    t_spectrum = time.perf_counter() - t0
    per = pm['per_config']
    spectrum = dict(P=pm['n_weights'], D=pm['dim'], n_config=len(per),
                    rank_threshold='eigenvalue > 1e-12 * max',
                    rank_min=min(x['rank_effective'] for x in per),
                    rank_max=max(x['rank_effective'] for x in per))
    for key in ('eig_max', 'eig_min_positive', 'condition_number', 'log_det_positive'):
        v = sorted(x[key] for x in per)
        spectrum[key] = dict(median=st.median(v), min=v[0], max=v[-1])

    # ------------------------------------------------------------ 2. temps
    gen = torch.Generator().manual_seed(a.seed)
    eps = torch.randn(1, g.latent_dim, generator=gen)
    omega0 = g.weights_from_latent(eps).detach()

    def coeffs(omega):
        psi = ss.siren_forward(g.spec.split(omega), g.coords, g.omega0_first, g.omega0_hidden)
        return psi @ g.Pmat                                    # (1, D)

    def action_c(c):
        return source.compute_action(c, ph.basis, args['m2'], args['lam']).sum()

    c0 = coeffs(omega0).detach()

    def force_c():
        c = c0.clone().requires_grad_(True)
        torch.autograd.grad(action_c(c), c)

    def force_action_omega():
        w = omega0.clone().requires_grad_(True)
        torch.autograd.grad(action_c(coeffs(w)), w)

    def jacobian():
        torch.autograd.functional.jacobian(lambda w: coeffs(w).squeeze(0), omega0)

    def force_volume_omega():
        w = omega0.clone().requires_grad_(True)
        J = torch.autograd.functional.jacobian(lambda x: coeffs(x).squeeze(0), w,
                                               create_graph=True).reshape(g.dim, -1)
        half_logpdet = 0.5 * torch.linalg.eigvalsh(J @ J.T).clamp_min(1e-30).log().sum()
        torch.autograd.grad(half_logpdet, w)

    times = dict(force_action_in_c=timed(force_c, a.reps * 10),
                 force_action_in_omega=timed(force_action_omega, a.reps),
                 jacobian_J=timed(jacobian, a.reps),
                 force_volume_half_logpdet_in_omega=timed(force_volume_omega, a.reps))
    times['force_total_in_omega'] = times['force_action_in_omega'] + times['force_volume_half_logpdet_in_omega']
    times['ratio_omega_over_c'] = times['force_total_in_omega'] / times['force_action_in_c']

    # ------------------------------------------------------------ 3. extrapolation
    n_forces = a.n_traj * a.n_leapfrog
    extrapolation = dict(n_traj=a.n_traj, n_leapfrog=a.n_leapfrog, n_forces=n_forces,
                         seconds_in_c=n_forces * times['force_action_in_c'],
                         seconds_in_omega=n_forces * times['force_total_in_omega'])
    extrapolation['days_in_omega'] = extrapolation['seconds_in_omega'] / 86400

    out = dict(run=str(run), which=a.which, machine=platform.platform(),
               processor=platform.processor(), threads=a.threads,
               torch_version=str(torch.__version__), spectrum=spectrum,
               spectrum_wall_seconds=t_spectrum, seconds_per_call_one_configuration=times,
               hmc_extrapolation=extrapolation)
    path = run / 'siren_pullback_cost.json'
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f'-> {path}')


if __name__ == '__main__':
    main()
