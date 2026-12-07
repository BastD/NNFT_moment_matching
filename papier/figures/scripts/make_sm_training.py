"""Courbes d'apprentissage du SM (sec. training histories), style de la lettre (make_prl_critical.py).

Lance depuis la racine du dépôt :  .venv/bin/python papier/figures/scripts/make_sm_training.py
Écrit papier/figures/sm/training_L6.pdf (+ .png) et papier/figures/sm/training_L12.pdf (+ .png).

Sources (output_mm/, non suivi par git) :
  L = 6, m2 = -1.9 : raven/critical/m2_-1.9_L6_N3/
      SDPROBES_CTRL_lr1e-4_E30000_s{0..4}  sondes fixes (protocole du tableau des protocoles)
      SDPROBES_EXT_lr1e-4_E30000_s{0..4}   sondes fixes étendues
      FNS_COSNET_const_lrG_1e-4_B65536_E_200000_s{0..4}
    SIREN 13^2 : runs de F. (RTX 4090), pas encore ici. Déposer les fisher_training_results.json dans
      fabian_l6_siren13/s{0..4}/ ; le panneau est alors rempli, sinon il porte un TODO.
  L = 12, m2 = -1.9, largeur 256 :
      l12_fabian/archive/for_bastien/out/runs/m2_-1.9_L12_N6/FNS_siren25_h256{,_lr3.1e-5_n55k}_s{0,1}  (n_c = 5, F.)
      l12_nc_local/runs/FNS_siren25_h256_nc15_s{0,1}                                         (n_c = 15, GB10)
    Largeur 64 (F.) : pas d'historique ici ; déposer dans l12_fabian/width64/s{0..5}/ pour ajouter une colonne.
Courbes : par mise à jour, gradient du générateur et objectif J du pas générateur (médiane glissante) ;
toutes les 1000 mises à jour (250 pour les sondes fixes à m2 = 1), chi2 sur 2e4 configurations, générateur
courant (trait plein) et moyenne des poids (tirets) ; symboles en fin de run : évaluation finale sur 5e5.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
OUT = os.path.join(ROOT, 'papier', 'figures', 'sm')
MM = os.path.join(ROOT, 'output_mm')

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
C = {'SD': '#1baf7a', 'FNS': '#eb6834', 'SIREN': '#2a78d6', 'HMC': '#c9a800'}
SEED2 = '#8a8a86'   # deuxième graine à L = 12
plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'lines.linewidth': 1.2,
})
WIDTH = 6.75


def load(path):
    f = os.path.join(path, 'fisher_training_results.json')
    return json.load(open(f)) if os.path.exists(f) else None


def per_update(d, net, key):
    st = np.array([x['step'] for x in d['training']])
    v = np.array([x[net][key] for x in d['training']], dtype=float)
    return st, v


def rolling_median(v, w):
    """Médiane glissante centrée par blocs (rapide) : une valeur par bloc de w mises à jour."""
    n = len(v) // w
    return np.median(v[:n * w].reshape(n, w), axis=1)


def chi2_track(d, chi2_hmc, ema=False):
    key = 'metrics_ema' if ema else 'metrics'
    pts = [(x['step'], x[key]['physical']['chi2']) for x in d['diagnostics'] if x.get(key) and x['step'] > 0]
    st, c = map(np.array, zip(*pts))
    return st, 100 * (c / chi2_hmc - 1)


def final_err(d, chi2_hmc, ema=False):
    f = d.get('final_ema' if ema else 'final')
    return None if not f else 100 * (f['physical']['chi2'] / chi2_hmc - 1)


def kfmt(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: '0' if x == 0 else (f'{x/1000:.0f}k' if x < 1e5 else f'{x/1000:.0f}k')))


def todo(ax, text):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha='center', va='center', color='#b01c2e', fontsize=8,
            bbox=dict(fc='white', ec='#b01c2e', lw=0.6))


# ---------------------------------------------------------------------------
# L = 6, m2 = -1.9
# ---------------------------------------------------------------------------
L6 = os.path.join(MM, 'raven', 'critical', 'm2_-1.9_L6_N3')
H6 = 11.1626
sd = [load(os.path.join(L6, f'SDPROBES_CTRL_lr1e-4_E30000_s{s}')) for s in range(5)]
sdx = [load(os.path.join(L6, f'SDPROBES_EXT_lr1e-4_E30000_s{s}')) for s in range(5)]
cos = [load(os.path.join(L6, f'FNS_COSNET_const_lrG_1e-4_B65536_E_200000_s{s}')) for s in range(5)]
sir = [load(os.path.join(MM, 'fabian_l6_siren13', f's{s}')) for s in range(5)]
sir = [d for d in sir if d is not None]

fig, axs = plt.subplots(2, 3, figsize=(WIDTH, 3.9), sharex='col',
                        gridspec_kw=dict(hspace=0.12, wspace=0.32, height_ratios=(1.25, 1)))
# (a) sondes fixes et étendues
ax, axg = axs[0, 0], axs[1, 0]
for runs, ls, lab in ((sd, '-', 'fixed probes'), (sdx, ':', 'extended')):
    for s, d in enumerate(runs):
        st, e = chi2_track(d, H6)
        lw = 1.0 if s != 3 else 0.8
        col = C['SD'] if s != 3 else INK2
        ax.plot(st, e, ls=ls, color=col, lw=lw, label=lab if s == 0 else (f'{lab}, seed 3' if s == 3 else None))
        stg, g = per_update(d, 'generator', 'grad_norm')
        axg.plot(stg[::100] if False else np.arange(len(rolling_median(g, 100))) * 100 + 50,
                 rolling_median(g, 100), ls=ls, color=col, lw=lw)
ax.set_title('(a) fixed probes, Cos-net', loc='left')
ax.set_ylim(-30, 15)
axg.set_yscale('log')
axg.set_xlim(0, 30000)
# (b) Cos-net FNS
ax, axg = axs[0, 1], axs[1, 1]
for s, d in enumerate(cos):
    st, e = chi2_track(d, H6)
    ax.plot(st, e, color=C['FNS'], lw=0.9, label='live' if s == 0 else None)
    st, e = chi2_track(d, H6, ema=True)
    ax.plot(st, e, color=C['FNS'], lw=0.9, ls='--', alpha=0.7, label='weight average' if s == 0 else None)
    stg, g = per_update(d, 'generator', 'grad_norm')
    axg.plot(np.arange(len(rolling_median(g, 500))) * 500 + 250, rolling_median(g, 500), color=C['FNS'], lw=0.9)
ax.set_title('(b) FNS, Cos-net', loc='left')
ax.set_ylim(-30, 25)
axg.set_yscale('log')
axg.set_xlim(0, 200000)
axg.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
axg.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
# (c) SIREN 13^2 (F.)
ax, axg = axs[0, 2], axs[1, 2]
if sir:
    for s, d in enumerate(sir):
        st, e = chi2_track(d, H6)
        ax.plot(st, e, color=C['SIREN'], lw=0.9, label='live' if s == 0 else None)
        st, e = chi2_track(d, H6, ema=True)
        ax.plot(st, e, color=C['SIREN'], lw=0.9, ls='--', alpha=0.7, label='weight average' if s == 0 else None)
        stg, g = per_update(d, 'generator', 'grad_norm')
        axg.plot(np.arange(len(rolling_median(g, 100))) * 100 + 50, rolling_median(g, 100), color=C['SIREN'], lw=0.9)
    axg.set_yscale('log')
else:
    todo(ax, 'TODO (Fabian):\nhistories of the five\n$13^2$ SIREN runs')
    todo(axg, 'TODO (Fabian)')
    axg.set_xlim(0, 25000)
    axg.set_yticks([])
ax.set_title(r'(c) FNS, projected SIREN ($13^2$)', loc='left')
ax.set_ylim(-30, 25)
for a in axs[0]:
    a.axhline(0, color=C['HMC'], lw=1.2, zorder=0)
    a.legend(loc='lower right', handlelength=1.8)
for a in axs[1]:
    a.set_xlabel('generator updates')
    kfmt(a)
axs[0, 0].set_ylabel(r'error on $\chi_2$ (%)')
axs[1, 0].set_ylabel('generator gradient norm')
fig.savefig(os.path.join(OUT, 'training_L6.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT, 'training_L6.png'), dpi=200, bbox_inches='tight')
plt.close(fig)
print('-> training_L6')

# ---------------------------------------------------------------------------
# L = 12, m2 = -1.9, largeur 256 (n_c = 5 et 15) [+ largeur 64 si disponible]
# ---------------------------------------------------------------------------
H12 = 34.134
F = os.path.join(MM, 'l12_fabian', 'archive', 'for_bastien', 'out', 'runs', 'm2_-1.9_L12_N6')
cols = [
    (r'(a) $n_c=5$, rate $5\times10^{-5}$', [load(os.path.join(F, f'FNS_siren25_h256_s{s}')) for s in (0, 1)], 20000),
    (r'(b) $n_c=5$, rate $3.1\times10^{-5}$', [load(os.path.join(F, f'FNS_siren25_h256_lr3.1e-5_n55k_s{s}'))
                                               for s in (0, 1)], 50000),
    (r'(c) $n_c=15$, rate $5\times10^{-5}$', [load(os.path.join(MM, 'l12_nc_local', 'runs', f'FNS_siren25_h256_nc15_s{s}'))
                                             for s in (0, 1)], 20000),
]
w64 = [load(os.path.join(MM, 'l12_fabian', 'width64', f's{s}')) for s in range(6)]
w64 = [d for d in w64 if d is not None]
if w64:
    cols.insert(0, ('width 64', w64, 20000))

fig, axs = plt.subplots(3, len(cols), figsize=(WIDTH, 5.6), sharex='col', sharey='row',
                        gridspec_kw=dict(hspace=0.12, wspace=0.12, height_ratios=(1, 1, 1.25)))
seed_col = [C['SIREN'], SEED2]
for j, (title, runs, decay) in enumerate(cols):
    a_g, a_j, a_c = axs[0, j], axs[1, j], axs[2, j]
    for s, d in enumerate(runs):
        col = seed_col[s % 2] if len(runs) == 2 else C['SIREN']
        st, g = per_update(d, 'generator', 'grad_norm')
        w = 100
        x = np.arange(len(g) // w) * w + w / 2
        a_g.plot(x, rolling_median(g, w), color=col, lw=0.9, label=f'seed {s}')
        st, J = per_update(d, 'generator', 'J')
        # amplitude du cycle : écart-type de J sur des fenêtres de 100 mises à jour, rapporté à sa médiane
        n = len(J) // w
        blk = J[:n * w].reshape(n, w)
        a_j.plot(x, blk.std(axis=1) / np.abs(np.median(blk, axis=1)), color=col, lw=0.9)
        st, e = chi2_track(d, H12)
        a_c.plot(st, e, color=col, lw=1.0, marker='o', ms=1.8)
        st, e = chi2_track(d, H12, ema=True)
        a_c.plot(st, e, color=col, lw=1.0, ls='--')
        fl, fe = final_err(d, H12), final_err(d, H12, ema=True)
        xe = st[-1] * 1.0
        if fl is not None:
            a_c.plot([xe], [fl], marker='o', ms=5, mfc=col, mec=INK, mew=0.5, zorder=5)
        if fe is not None:
            a_c.plot([xe], [fe], marker='s', ms=4.5, mfc='white', mec=col, mew=1.0, zorder=5)
    for a in (a_g, a_j, a_c):
        a.axvline(decay, color=INK2, lw=0.7, ls=':')
    a_g.set_title(title, loc='left')
    a_c.axhline(0, color=C['HMC'], lw=1.2, zorder=0)
    a_c.set_xlabel('generator updates')
    kfmt(a_c)
axs[0, 0].set_yscale('log')
axs[1, 0].set_yscale('log')
axs[2, 0].set_ylim(-60, 15)
axs[0, 0].set_ylabel('generator\ngradient norm')
axs[1, 0].set_ylabel('spread of $J$ over\n100 updates / median')
axs[2, 0].set_ylabel(r'error on $\chi_2$ (%)')
h = [matplotlib.lines.Line2D([], [], color=seed_col[0], lw=1.4, label='seed 0'),
     matplotlib.lines.Line2D([], [], color=seed_col[1], lw=1.4, label='seed 1'),
     matplotlib.lines.Line2D([], [], color=INK2, marker='o', ms=1.8, lw=1.0, label='live, every $10^3$ updates'),
     matplotlib.lines.Line2D([], [], color=INK2, ls='--', lw=1.0, label='weight average'),
     matplotlib.lines.Line2D([], [], color=INK2, marker='o', ms=5, mfc='white', mec=INK, lw=0,
                             label=r'final, $5\times10^5$ draws (live: filled, average: open square)')]
fig.legend(handles=h, loc='lower center', ncol=5, fontsize=7.5, columnspacing=1.2, handlelength=2.0, bbox_to_anchor=(0.5, -0.035))
# le TODO largeur 64 est dans la légende LaTeX de la figure, pas dans l'image
fig.savefig(os.path.join(OUT, 'training_L12.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT, 'training_L12.png'), dpi=200, bbox_inches='tight')
plt.close(fig)
print('-> training_L12')
