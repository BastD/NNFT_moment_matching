"""Figures L = 12 pour l'exposé AnLy (style sombre de make_talk_figures.py).

Lance depuis la racine du dépôt :  .venv/bin/python presentation_figs/make_talk_l12.py
Écrit :
  summary_witness_l12.png  témoin J/J* contre l'erreur sur chi2, avec les runs L = 12 (moyenne des poids / live, n_c = 5 / 15)
  l12_nc15_history.png     chi2 live et moyenne des poids pendant l'entraînement (n_c = 15) + poids des classes de |m|
  l12_tilt_cost.png        coût du tilt e^{alpha int phi_perp^2} en J/J* contre l'erreur sur chi2
Sources : papier/figures/data/summary_points_fr.csv (L = 6), runs GB10 n_c = 15 (output_mm/l12_nc_local),
valeurs live n_c = 5 de F. (courriel du 3 déc. 2026), table du tilt du SM (sec. L12tilt).
"""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = 'presentation_figs'
DATA = 'papier/figures/data'
RUNS = 'output_mm/l12_nc_local/runs'
ANA = 'output_mm/l12_nc15_analysis'
BG, CREAM, BLUE, GREY, DIM = '#222222', '#EFE6D2', '#5B9CF2', '#8C8A85', '#3A3A3A'
ORANGE = '#E39A62'
plt.rcParams.update({
    'font.family': 'Avenir', 'font.size': 15, 'mathtext.fontset': 'cm',
    'text.color': CREAM, 'axes.labelcolor': CREAM, 'axes.edgecolor': GREY,
    'xtick.color': GREY, 'ytick.color': GREY, 'axes.facecolor': 'none',
    'figure.facecolor': 'none', 'savefig.transparent': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'legend.frameon': False, 'lines.linewidth': 2.0,
})
CHI2_HMC = 34.134


def save(fig, name):
    fig.savefig(os.path.join(OUT, f'{name}.png'), dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print('->', name)


# ---------------------------------------------------------------------------
# 1. Témoin contre erreur : L = 6 comme avant, L = 12 séparé en moyenne des poids / live
# ---------------------------------------------------------------------------
rows = []
with open(os.path.join(DATA, 'summary_points_fr.csv')) as fh:
    rows += list(csv.DictReader(l for l in fh if not l.startswith('#')))
with open(os.path.join(DATA, 'summary_points_bd.csv')) as fh:
    rows += list(csv.DictReader(l for l in fh if not l.startswith('#')))
for r in rows:
    r['err'] = 100 * (float(r['chi2']) / float(r['chi2_hmc']) - 1); r['JJ'] = float(r['JJ'])
L6 = [r for r in rows if r['L'] == '6']
groups6 = [
    (lambda r: r['method'] == 'SD', GREY, 'o', True, 'fixed probes'),
    (lambda r: r['method'] == 'SDext', GREY, 'D', False, 'extended fixed probes'),
    (lambda r: r['method'] == 'FNS', ORANGE, 's', True, 'Cos-net'),
    (lambda r: r['method'] == 'SIREN', BLUE, '^', True, r'SIREN, $L=6$'),
]
w64 = [r for r in rows if r['L'] == '12' and r['variant'] == 'width 64']
nc5_avg = [r for r in rows if r['L'] == '12' and r['variant'].startswith('width 256')]
# live n_c = 5 (F., 3 déc.) : erreur sur chi2 (%) et J/J* de l'audit commun
nc5_live = [(-5.2, 7.5e-4), (-3.6, 7.0e-4), (-21.4, 1.30e-3), (-18.2, 0.89e-3)]
nc15 = []
with open(os.path.join(ANA, 'summary_points_nc15.csv')) as fh:
    for r in csv.DictReader(l for l in fh if not l.startswith('#')):
        if r['variant'].endswith('live'):
            nc15.append((100 * (float(r['chi2']) / CHI2_HMC - 1), float(r['JJ'])))

fig, ax = plt.subplots(figsize=(8.0, 4.6))
ax.axvline(0, color=DIM, lw=1)
for sel, col, mk, full, lab in groups6:
    pts = [r for r in L6 if sel(r) and not r['flag']]
    ax.scatter([r['err'] for r in pts], [r['JJ'] for r in pts], marker=mk, s=60, label=lab,
               facecolors=col if full else 'none', edgecolors=col, linewidths=1.6)
    bad = [r for r in L6 if sel(r) and r['flag']]
    if bad:
        ax.scatter([r['err'] for r in bad], [r['JJ'] for r in bad], marker=mk, s=60,
                   facecolors=col if full else 'none', edgecolors=col, linewidths=1.6)
        ax.scatter([r['err'] for r in bad], [r['JJ'] for r in bad], marker='x', s=140, color=CREAM, linewidths=1.6)
ax.scatter([], [], marker='x', s=90, color=CREAM, linewidths=1.6, label='diverged, flagged')
ax.scatter([r['err'] for r in w64], [r['JJ'] for r in w64], marker='v', s=60, facecolors='none',
           edgecolors=CREAM, linewidths=1.6, label=r'$L=12$, width 64 (rank < 169)')
ax.scatter([r['err'] for r in nc5_avg], [r['JJ'] for r in nc5_avg], marker='s', s=55, facecolors='none',
           edgecolors=CREAM, linewidths=1.4, alpha=0.6, label=r'$L=12$, $n_c=5$, weight average')
ax.scatter(*zip(*nc5_live), marker='s', s=60, color=CREAM, label=r'$L=12$, $n_c=5$, live')
ax.scatter(*zip(*nc15), marker='*', s=220, color=CREAM, edgecolors=BG, linewidths=0.6,
           label=r'$L=12$, $n_c=15$, live')
ax.set_xscale('symlog', linthresh=1, linscale=0.6); ax.set_yscale('log')
ax.set_xlim(-50, 30); ax.set_ylim(4e-4, 150)
ax.set_xticks([-30, -10, -3, -1, 0, 1, 3, 10])
ax.set_xticklabels(['−30', '−10', '−3', '−1', '0', '1', '3', '10'])
ax.minorticks_off()
ax.set_xlabel(r'error on $\chi_2$ vs HMC (%)'); ax.set_ylabel(r'witness $J/J^*$')
ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.02), fontsize=12, labelspacing=0.45)
save(fig, 'summary_witness_l12')

# ---------------------------------------------------------------------------
# 2. n_c = 15 : chi2 pendant l'entraînement (live / moyenne des poids) et poids des classes de |m|
# ---------------------------------------------------------------------------
fig, (ax, axb) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.32))
ax.axhspan(-1, 1, color=DIM, lw=0)
ax.axhline(0, color=GREY, lw=1)
ax.axvline(2e4, color=GREY, lw=1, ls=':')
ax.text(2.04e4, 9.2, 'rate decay', color=GREY, fontsize=12, va='top')
for s, col in ((0, BLUE), (1, CREAM)):
    d = json.load(open(os.path.join(RUNS, f'FNS_siren25_h256_nc15_s{s}', 'fisher_training_results.json')))
    st = np.array([x['step'] for x in d['diagnostics']])
    live = np.array([x['metrics']['physical']['chi2'] for x in d['diagnostics']])
    ema = np.array([x['metrics_ema']['physical']['chi2'] for x in d['diagnostics']])
    k = st >= 1000
    ax.plot(st[k], 100 * (live[k] / CHI2_HMC - 1), color=col, lw=2.2, label=f'seed {s}, live generator')
    ax.plot(st[k], 100 * (ema[k] / CHI2_HMC - 1), color=col, lw=1.6, ls='--', alpha=0.8,
            label=f'seed {s}, weight average')
ax.set_ylim(-16, 10); ax.set_xlim(0, 25500)
ax.set_xticks([0, 5000, 10000, 15000, 20000, 25000]); ax.set_xticklabels(['0', '5k', '10k', '15k', '20k', '25k'])
ax.set_xlabel('generator updates'); ax.set_ylabel(r'error on $\chi_2$ (%)')
ax.legend(loc='lower right', fontsize=11, ncol=2, columnspacing=1.0)
# poids des classes de |m| (quartiles de HMC), générateurs live
P = {}
for s in (0, 1):
    P[s] = json.load(open(os.path.join(ANA, f'FNS_siren25_h256_nc15_s{s}_model_latest_classes.json')))['runs'][0]['P']
xb = np.arange(4)
axb.axhline(0.25, color=GREY, lw=1.2)
axb.text(3.5, 0.25, ' HMC', color=GREY, fontsize=12, va='center', ha='left', clip_on=False)
axb.bar(xb - 0.19, P[0], width=0.36, color=BLUE, label='seed 0')
axb.bar(xb + 0.19, P[1], width=0.36, color=CREAM, label='seed 1')
axb.set_ylim(0.19, 0.30)
axb.set_xticks(xb); axb.set_xticklabels(['centre', '', '', 'wells'])
axb.set_xlabel(r'quarter of HMC in $|m|$'); axb.set_ylabel('weight of the quarter')
axb.legend(loc='upper right', fontsize=11)
save(fig, 'l12_nc15_history')

# ---------------------------------------------------------------------------
# 3. Coût du tilt : HMC repondéré par e^{alpha int phi_perp^2}, alpha ajusté sur P_0 (table du SM)
# ---------------------------------------------------------------------------
tilt = np.array([(+12.1, 7.3e-4), (+10.0, 5.0e-4), (+7.9, 3.2e-4), (+5.7, 1.6e-4), (-6.8, 2.6e-4),
                 (-23.8, 3.6e-3), (-28.3, 5.4e-3), (-34.1, 8.4e-3)])
c = np.median(tilt[:, 1] / tilt[:, 0] ** 2)
xs = np.linspace(-36, 14, 400)
fig, ax = plt.subplots(figsize=(8.0, 4.4))
ax.axhspan(1.5e-3, 1.9e-3, color=BLUE, alpha=0.25, lw=0)
ax.text(13.5, 2.15e-3, r'witness of the accurate $L=6$ SIREN ensembles', color=BLUE, fontsize=12, ha='right')
ax.plot(xs, c * xs ** 2, color=GREY, lw=1.4, ls='--')
ax.scatter(tilt[:, 0], tilt[:, 1], s=55, color=CREAM, zorder=3, label=r'HMC reweighted by $e^{\alpha\int\phi_\perp^2}$')
ax.scatter([e for e, _ in nc15], [j for _, j in nc15], marker='*', s=230, color=BLUE, zorder=4,
           edgecolors=BG, linewidths=0.6, label=r'$n_c=15$ generators (witness)')
for (e, j) in nc15:
    ax.annotate('', xy=(e, c * e ** 2 * 1.15), xytext=(e, j * 0.85),
                arrowprops=dict(arrowstyle='->', color=GREY, lw=1.2))
ax.text(0, 3.2e-4, r'5 to 10$\times$', color=GREY, fontsize=12, ha='center', bbox=dict(fc=BG, ec='none', pad=1))
ax.axvline(0, color=DIM, lw=1)
ax.set_yscale('log'); ax.set_ylim(5e-5, 2e-2); ax.set_xlim(-36, 14)
ax.set_xlabel(r'error on $\chi_2$ (%)'); ax.set_ylabel(r'cost of the tilt, $J/J^*$')
ax.legend(loc='upper center', bbox_to_anchor=(0.62, 1.0), fontsize=12)
save(fig, 'l12_tilt_cost')
