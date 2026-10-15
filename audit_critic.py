"""Audit commun des generateurs FNS par des critiques entraines contre un ensemble FIGE.
===========================================================================
POURQUOI
===========================================================================
Le J mesure a la fin d'un entrainement FNS depend de l'histoire du critique
(taux, n_c, decroissance) : l'audit de 500 pas de train_fisher_phi4.py n'est
pas comparable d'un run a l'autre (voir la SIREN, dont l'audit fait BAISSER J
parce que son lr est 20 fois celui du critique final). Ce script applique le
MEME protocole a tous les ensembles :

  * la source de configurations est figee : un generateur FNS (EMA si
    disponible), l'ensemble de Hartree exact, ou des configurations HMC ;
  * trois jeux separes : des tirages frais a chaque pas pour entrainer le
    critique ; un jeu de VALIDATION fixe, qui choisit le point d'arret ; un
    jeu de TEST independant, qui donne la valeur rapportee. Aucune decision
    n'est prise sur le jeu de test ;
  * plusieurs critiques, entraines avec les memes reglages :
      training   copie du critique d'entrainement du run (premier temoin)
      hartree    critique calibre sur Hartree, IDENTIQUE pour tous les
                 ensembles : ne depend pas de l'histoire du run
      fresh      critique neuf (sortie nulle)
      wide       critique neuf plus large (--wide_hidden) : test de capacite
    Adam, lr constant puis decroissance cosinus jusqu'a --lr_min_factor.

Tout critique f FIXE donne, sur un jeu de test independant, un estimateur
sans biais de J(f) <= J* = Fisher/(4 gamma) : la valeur au meilleur point de
validation est donc une borne inferieure honnete.

CONTROLES A LANCER AVEC LE MEME PROTOCOLE
  --source hartree   J* connu analytiquement (0.1146 aux parametres du papier) :
                     fraction de J* recuperee par le protocole ; c'est sur ce
                     controle, et pas sur les generateurs, qu'on choisit lr et steps.
  --source hmc       J* = 0 exactement : niveau zero du test (bruit, biais de
                     selection). Utilise hmc_configs.npy de hmc_phi4.py. Le pool
                     est fini : il est coupe en train/val/test disjoints.

DIAGNOSTIC D'OPTIMALITE
A l'optimum du critique, Stein = 2 J et gamma <|f|^2> = J. Le rapport
stein / penalty tend vers 2 ; tres au-dessus, le critique est encore petit
devant f* (sous-entraine) ; la courbe de J_val dit s'il a sature.

SORTIE : <outdir>/audit_<label>.json (une entree par critique : J initial et
final sur le test, au meilleur point de validation, courbe, rapport S/P).

USAGE (GPU conseille pour la SIREN, CPU possible pour la Cos-net) :
  python audit_critic.py --source run --run output_mm/FNS_E_200000_B_4096_C_20
  python audit_critic.py --source run --run output_mm/FNS_SIREN_..._clipG1 --critics training hartree wide
  python audit_critic.py --source hartree --hartree_critic out_fisher_hartree/critic_best.pt
  python audit_critic.py --source hmc --hmc_configs output_mm/hmc_v2/s*/hmc_configs.npy
"""
import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from calibrate_fisher_hartree import HartreeReference, load_source
from fisher_critic import FisherCritic, fisher_objective, load_critic_checkpoint
from hunt_critic_outliers import build_generator


# -----------------------------------------------------------------------------
# Sources de configurations (toujours en coordonnees blanchies z = c / sigma_H)
# -----------------------------------------------------------------------------
def run_physics(run):
    """Arguments physiques d'un run : train_fisher_phi4.py (fisher_training_config.json) ou
    moment_matching_phi4.py (model_latest_config.json, runs a sondes fixes du papier)."""
    if (run / 'fisher_training_config.json').exists():
        return json.loads((run / 'fisher_training_config.json').read_text())['arguments']
    return json.loads((run / 'model_latest_config.json').read_text())


def generator_source(run, which, source, physics, device):
    args = run_physics(run)
    if (run / 'fisher_training_config.json').exists():
        gen = build_generator(source, physics, args, device)
    else:
        if args.get('model', 'mlp') != 'mlp':
            raise ValueError(f"{run} : seul le generateur mlp de moment_matching_phi4.py est pris en charge")
        gen = source.MLPSampler(physics.dim, args['hidden_dim'], args['depth'], z2=args.get('z2', True)).to(device)
    if which == 'auto':
        which = 'ema' if (run / 'model_ema.pt').exists() else 'latest'
    gen.load_state_dict(torch.load(run / f'model_{which}.pt', map_location=device))
    gen.eval()

    @torch.no_grad()
    def draw(n):
        out, done = [], 0
        while done < n:
            k = min(4096, n - done)
            out.append(gen.sample(k) / physics.sigma)
            done += k
        return torch.cat(out)
    return draw, dict(kind='generator', run=str(run), which=which,
                      generator=args.get('generator', 'mlp')), args


def hartree_source(physics, penalty):
    def draw(n):
        return torch.randn(n, physics.dim, device=physics.device)
    # wick_fisher = E|s_p - s_H|^2 (Wick), donc J* = wick_fisher / (4 gamma).
    return draw, dict(kind='hartree', J_star=physics.wick_fisher / (4.0 * penalty))


def hmc_pool(paths, physics, n_val, n_test, device):
    """Pool fini de configurations HMC, signe Z2 aleatoire, coupe en trois."""
    c = np.concatenate([np.load(p) for p in paths]).astype(np.float32)
    z = torch.from_numpy(c).to(device) / physics.sigma
    z = z[torch.randperm(len(z), device=device)]
    z = z * (2 * torch.randint(0, 2, (len(z), 1), device=device) - 1)
    if len(z) < n_val + n_test + 4096:
        raise ValueError(f'{len(z)} configurations HMC : trop peu pour val={n_val} + test={n_test}.')
    val, test, train = z[:n_val], z[n_val:n_val + n_test], z[n_val + n_test:]

    def draw(n):
        return train[torch.randint(0, len(train), (n,), device=device)]
    return draw, val, test, dict(kind='hmc', files=[str(p) for p in paths], n_pool=len(z),
                                 n_train_pool=len(train), J_star=0.0)


# -----------------------------------------------------------------------------
# Evaluation et entrainement
# -----------------------------------------------------------------------------
def evaluate(critic, z, physics, penalty, chunk=8192):
    obj, stein, pen = [], [], []
    for i in range(0, len(z), chunk):
        zi = z[i:i + chunk]
        out = fisher_objective(critic, zi, lambda x: physics.score(x), penalty, create_graph=False)
        obj.append(out['objective_per_sample'].double())
        stein.append(out['stein_per_sample'].double())
        pen.append(penalty * out['norm2_per_sample'].double())
    obj, stein, pen = torch.cat(obj), torch.cat(stein), torch.cat(pen)
    n = len(obj)
    J = float(obj.mean())
    err = float(obj.std() / math.sqrt(n))
    return dict(J=J, J_err=err, significance=J / err if err > 0 else None,
                stein=float(stein.mean()), penalty=float(pen.mean()),
                stein_over_penalty=float(stein.mean() / pen.mean()) if float(pen.mean()) > 0 else None)


def train_critic(critic, draw, val, physics, a):
    opt = torch.optim.Adam(critic.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: schedule(k, a))
    curve = []
    best = dict(J=-float('inf'), step=0, state=copy.deepcopy(critic.state_dict()))
    v = evaluate(critic, val, physics, a.penalty)
    curve.append(dict(step=0, J_val=v['J'], J_val_err=v['J_err']))
    best.update(J=v['J'])
    for k in range(1, a.steps + 1):
        z = draw(a.batch_size)
        out = fisher_objective(critic, z, lambda x: physics.score(x), a.penalty)
        opt.zero_grad(set_to_none=True)
        (-out['objective']).backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), a.grad_clip)
        opt.step()
        sched.step()
        if k % a.eval_every == 0 or k == a.steps:
            v = evaluate(critic, val, physics, a.penalty)
            curve.append(dict(step=k, J_val=v['J'], J_val_err=v['J_err'],
                              J_train_batch=float(out['objective'].detach()),
                              lr=opt.param_groups[0]['lr']))
            if v['J'] > best['J']:
                best = dict(J=v['J'], step=k, state=copy.deepcopy(critic.state_dict()))
    return curve, best


def schedule(k, a):
    """Constant pendant --lr_const_frac des pas, puis cosinus jusqu'a lr_min_factor."""
    k0 = int(a.lr_const_frac * a.steps)
    if k <= k0:
        return 1.0
    t = (k - k0) / max(1, a.steps - k0)
    return a.lr_min_factor + (1 - a.lr_min_factor) * 0.5 * (1 + math.cos(math.pi * t))


def make_critic(name, a, run_dir, dim, device):
    if name == 'training':
        if run_dir is None:
            raise ValueError("Le critique 'training' demande --source run.")
        critic, _ = load_critic_checkpoint(run_dir / 'critic_latest.pt', device)
    elif name == 'hartree':
        if a.hartree_critic is None:
            raise ValueError("Le critique 'hartree' demande --hartree_critic <critic_best.pt>.")
        critic, _ = load_critic_checkpoint(a.hartree_critic, device)
    elif name == 'fresh':
        critic = FisherCritic(dim, a.hidden).to(device)
    elif name == 'wide':
        critic = FisherCritic(dim, a.wide_hidden).to(device)
    else:
        raise ValueError(name)
    return critic


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--source', choices=('run', 'hartree', 'hmc'), required=True)
    p.add_argument('--run', help='Dossier d\'un run train_fisher_phi4.py (--source run)')
    p.add_argument('--which', choices=('auto', 'ema', 'latest'), default='auto',
                   help='auto : model_ema.pt s\'il existe, sinon model_latest.pt')
    p.add_argument('--hmc_configs', nargs='+', help='hmc_configs.npy de hmc_phi4.py (--source hmc)')
    p.add_argument('--hartree_critic', help='Critique calibre sur Hartree (critic_best.pt)')
    p.add_argument('--critics', nargs='+', default=None,
                   help='Parmi training, hartree, fresh, wide. Defaut : training hartree '
                        '(run) ou hartree fresh (controles)')
    p.add_argument('--source_script', default='moment_matching_phi4.py')
    p.add_argument('--space_dim', type=int, default=2)
    p.add_argument('--n_modes', type=int, default=3)
    p.add_argument('--L', type=float, default=6.0)
    p.add_argument('--m2', type=float, default=1.0)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--penalty', type=float, default=None, help='Defaut : celle du run, sinon 1')
    p.add_argument('--hidden', type=int, nargs=2, default=(128, 128))
    p.add_argument('--wide_hidden', type=int, nargs=2, default=(512, 512))
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--batch_size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--lr_const_frac', type=float, default=0.5)
    p.add_argument('--lr_min_factor', type=float, default=0.02)
    p.add_argument('--grad_clip', type=float, default=10.0)
    p.add_argument('--eval_every', type=int, default=250)
    p.add_argument('--n_val', type=int, default=None,
                   help='Defaut : 65536 (run, hartree) ; 10%% du pool (hmc)')
    p.add_argument('--n_test', type=int, default=None,
                   help='Defaut : 262144 (run, hartree) ; 40%% du pool (hmc)')
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--outdir', default=None, help='Defaut : <run>/audit_common ou output_mm/audit_common')
    p.add_argument('--label', default=None)
    a = p.parse_args()

    device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    torch.set_num_threads(a.threads)
    source, _ = load_source(a.source_script)
    run_dir = Path(a.run) if a.run else None

    if a.source == 'run':
        cfg = run_physics(run_dir)
        for key in ('space_dim', 'n_modes', 'L', 'm2', 'lam'):
            setattr(a, key, cfg[key])
        if a.penalty is None:
            a.penalty = cfg.get('penalty', 1.0)
    a.penalty = 1.0 if a.penalty is None else a.penalty
    physics = HartreeReference(source, a.n_modes, a.L, a.space_dim, a.m2, a.lam, device)
    physics.check_source(a.seed)

    torch.manual_seed(a.seed)
    if a.source == 'run':
        draw, info, _ = generator_source(run_dir, a.which, source, physics, device)
    elif a.source == 'hartree':
        draw, info = hartree_source(physics, a.penalty)
    else:
        n_pool = sum(len(np.load(f, mmap_mode='r')) for f in a.hmc_configs)
        a.n_val = a.n_val or int(0.1 * n_pool)
        a.n_test = a.n_test or int(0.4 * n_pool)
        draw, val, test, info = hmc_pool(a.hmc_configs, physics, a.n_val, a.n_test, device)
    if a.source != 'hmc':
        a.n_val = a.n_val or 65536
        a.n_test = a.n_test or 262144
        # Jeux fixes tires avec des graines distinctes, avant tout entrainement.
        torch.manual_seed(a.seed + 1)
        val = draw(a.n_val)
        torch.manual_seed(a.seed + 2)
        test = draw(a.n_test)
    torch.manual_seed(a.seed + 3)

    critics = a.critics or (['training', 'hartree'] if a.source == 'run' else ['hartree', 'fresh'])
    label = a.label or (f"{info.get('which', '')}" if a.source == 'run' else a.source)
    outdir = Path(a.outdir) if a.outdir else ((run_dir / 'audit_common') if run_dir
                                              else Path('output_mm/audit_common'))
    outdir.mkdir(parents=True, exist_ok=True)

    results = dict(source=info, protocol=dict(
        steps=a.steps, batch_size=a.batch_size, lr=a.lr, lr_const_frac=a.lr_const_frac,
        lr_min_factor=a.lr_min_factor, grad_clip=a.grad_clip, eval_every=a.eval_every,
        n_val=a.n_val, n_test=a.n_test, penalty=a.penalty, seed=a.seed,
        hidden=list(a.hidden), wide_hidden=list(a.wide_hidden),
        selection='best J on the validation set; reported value on the independent test set'),
        critics={})
    t_all = time.time()
    for name in critics:
        t0 = time.time()
        critic = make_critic(name, a, run_dir, physics.dim, device)
        initial = evaluate(critic, test, physics, a.penalty)
        curve, best = train_critic(critic, draw, val, physics, a)
        final = evaluate(critic, test, physics, a.penalty)
        critic.load_state_dict(best['state'])
        at_best = evaluate(critic, test, physics, a.penalty)
        results['critics'][name] = dict(test_initial=initial, test_final=final, test_at_best_val=at_best,
                                        best_val_step=best['step'], curve=curve,
                                        seconds=time.time() - t0)
        torch.save(dict(critic_config=critic.configuration(), critic_state_dict=best['state'],
                        format_version=1), outdir / f'critic_{label}_{name}.pt')
        fmt = lambda v, f: 'n/a' if v is None else format(v, f)
        print(f"[{name}] J_test initial {initial['J']:+.3e} +/- {initial['J_err']:.1e} | "
              f"au meilleur point de validation (pas {best['step']}) {at_best['J']:+.3e} +/- "
              f"{at_best['J_err']:.1e} ({fmt(at_best['significance'], '.1f')} sigma), S/P = "
              f"{fmt(at_best['stein_over_penalty'], '.2f')} | final {final['J']:+.3e} | "
              f"{time.time() - t0:.0f} s", flush=True)
    if 'J_star' in info:
        print(f"J* de reference = {info['J_star']:.5f}")
    results['seconds'] = time.time() - t_all
    path = outdir / f'audit_{label}.json'
    path.write_text(json.dumps(results, indent=1))
    print(f'-> {path}')


if __name__ == '__main__':
    main()
