"""Chasse hors ligne aux configurations ou le critique explose.
===========================================================================
POURQUOI
===========================================================================
Dans les runs FNS du SIREN, J_G fait des pics isoles (un seul pas, p. ex.
J_G = -1.57, ||grad_G|| = 433) ou c'est la PENALITE gamma <|f|^2> qui
explose, pas le terme de Stein, alors que le critique, qui voit 5 autres
batches du meme generateur, ne remarque rien. Hypothese : le generateur
produit tres rarement (~1/10^6-10^7) une configuration hors du support ou
le critique a ete entraine ; rien n'y contraint f, |f|^2 y est enorme et
domine a elle seule la moyenne du batch.

Ce script teste l'hypothese sur une paire (generateur, critique) SAUVEGARDEE,
sans entrainement : il tire n_samples configurations, calcule |f(z)|^2 pour
chacune (forward du critique seulement), et caracterise la queue.

Sorties : resume a l'ecran et <run>/critic_outliers_<which>.json.
Usage (GPU conseille pour 10^7 tirages) :
    python hunt_critic_outliers.py --run <outdir FNS> --which latest --n_samples 10000000
"""
import argparse
import json
from pathlib import Path
import time

import torch

from calibrate_fisher_hartree import HartreeReference, load_source
from fisher_critic import fisher_objective, load_critic_checkpoint


def build_generator(source, physics, args, device):
    if args.get('generator', 'mlp') == 'siren':
        from siren_sampler import SirenSampler
        return SirenSampler(physics.basis, latent_dim=args['siren_latent'],
                            hyper_hidden=args['hyper_hidden'], hyper_depth=args['hyper_depth'],
                            siren_hidden=args['siren_hidden'], proj_grid=args['proj_grid'],
                            omega0_first=args['omega0_first'], omega0_hidden=args['omega0_hidden'],
                            z2=True, device=device, direct=args.get('siren_direct', False))
    return source.MLPSampler(physics.dim, hidden=args['hidden'], depth=args['depth'],
                             z2=True).to(device)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', required=True, help='Dossier de sortie d\'un run train_fisher_phi4.py')
    p.add_argument('--which', choices=('latest', 'ema'), default='latest',
                   help='model_latest.pt (instantane) ou model_ema.pt')
    p.add_argument('--source', default='moment_matching_phi4.py')
    p.add_argument('--n_samples', type=int, default=10_000_000)
    p.add_argument('--batch', type=int, default=16384)
    p.add_argument('--train_batch', type=int, default=4096,
                   help='Taille de batch de l\'entrainement, pour convertir en taux par batch')
    p.add_argument('--top', type=int, default=20)
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    run = Path(a.run)
    cfg = json.loads((run / 'fisher_training_config.json').read_text())
    args = cfg['arguments']
    source, _ = load_source(a.source)
    physics = HartreeReference(source, args['n_modes'], args['L'], args['space_dim'],
                               args['m2'], args['lam'], device)
    gen = build_generator(source, physics, args, device)
    gen.load_state_dict(torch.load(run / f'model_{a.which}.pt', map_location=device))
    gen.eval()
    critic, _ = load_critic_checkpoint(run / 'critic_latest.pt', device)
    critic.eval()
    torch.manual_seed(a.seed)

    norm2_all, zmax_all = [], []
    top_n2 = torch.empty(0, device=device)
    top_z = torch.empty(0, physics.dim, device=device)
    t0, done = time.perf_counter(), 0
    with torch.no_grad():
        while done < a.n_samples:
            n = min(a.batch, a.n_samples - done)
            z = gen.sample(n) / physics.sigma
            n2 = critic(z).square().sum(1)
            norm2_all.append(n2.float().cpu())
            zmax_all.append(z.abs().max(1).values.float().cpu())
            # Keep the global top-K across batches.
            cand_n2 = torch.cat([top_n2, n2])
            cand_z = torch.cat([top_z, z])
            k = min(a.top, cand_n2.numel())
            idx = cand_n2.topk(k).indices
            top_n2, top_z = cand_n2[idx], cand_z[idx]
            done += n
            if done // a.batch % 100 == 0 or done == a.n_samples:
                print(f'  {done}/{a.n_samples} ({time.perf_counter() - t0:.0f} s)', flush=True)
    norm2 = torch.cat(norm2_all)
    zmax = torch.cat(zmax_all)
    med = float(norm2.median())
    qs = [0.5, 0.99, 0.9999, 0.999999]
    qv = [float(norm2.kthvalue(max(1, int(q * norm2.numel()))).values) for q in qs]
    counts = {f'>{f}x_median': int((norm2 > f * med).sum()) for f in (10, 100, 1000, 10000)}

    # Full per-sample objective (critic divergence + action score) for the top-K.
    zt = top_z.detach().clone()
    out = fisher_objective(critic, zt, physics.score, args['penalty'], create_graph=False)
    k2 = physics.basis.k2_vec.detach().cpu()
    top = []
    for j in range(zt.shape[0]):
        zj = zt[j].cpu()
        a_star = int(zj.abs().argmax())
        top.append(dict(norm2=float(top_n2[j]), ratio_to_median=float(top_n2[j]) / med,
                        penalty_on_train_batch_mean=args['penalty'] * float(top_n2[j]) / a.train_batch,
                        objective=float(out['objective_per_sample'][j]),
                        stein=float(out['stein_per_sample'][j]),
                        z_absmax=float(zj.abs().max()), z_norm=float(zj.norm()),
                        mode_of_absmax=a_star, k2_of_mode=float(k2[a_star]),
                        z=[round(float(v), 4) for v in zj]))
    n = norm2.numel()
    summary = dict(run=str(run), which=a.which, n_samples=n, norm2_median=med,
                   norm2_quantiles=dict(zip([str(q) for q in qs], qv)), norm2_max=float(norm2.max()),
                   counts=counts,
                   rate_per_train_batch={key: c / n * a.train_batch for key, c in counts.items()},
                   z_absmax_quantiles={str(q): float(zmax.kthvalue(max(1, int(q * n))).values)
                                       for q in qs},
                   z_absmax_max=float(zmax.max()), top=top)
    path = run / f'critic_outliers_{a.which}.json'
    path.write_text(json.dumps(summary, indent=1))

    print(f"\n{n} configurations, generateur {a.which}, critique critic_latest.pt")
    print(f"|f|^2 : mediane={med:.3e}  " + '  '.join(f'q{q}={v:.3e}' for q, v in zip(qs, qv))
          + f"  max={float(norm2.max()):.3e}")
    print('au-dela de k x mediane : ' + ', '.join(f'{key}: {c} ({c / n * a.train_batch:.2e} par batch de '
                                                    f'{a.train_batch})' for key, c in counts.items()))
    print(f"max|z| : mediane={summary['z_absmax_quantiles']['0.5']:.2f}  "
          f"q0.999999={summary['z_absmax_quantiles']['0.999999']:.2f}  max={summary['z_absmax_max']:.2f}")
    print(f'top {len(top)} (|f|^2, x mediane, penalite ajoutee a un batch de {a.train_batch}, '
          'objectif, max|z|, |z|, mode du max, k^2) :')
    for t in top:
        print(f"  {t['norm2']:.3e}  x{t['ratio_to_median']:.0f}  +{t['penalty_on_train_batch_mean']:.3f}  "
              f"obj={t['objective']:+.2e}  max|z|={t['z_absmax']:.2f}  |z|={t['z_norm']:.1f}  "
              f"mode {t['mode_of_absmax']} (k2={t['k2_of_mode']:.2f})")
    print(f'-> {path}')


if __name__ == '__main__':
    main()
