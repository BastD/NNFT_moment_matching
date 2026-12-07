"""Summary figure of the letter (prl_summary): witness J/J* of the common audit against the error in
chi2, one point per weight-averaged generator, colored by the amplification factor A, Eq. (eq:A).

Reads every figures/data/summary_points_*.csv (same columns; _fr: SIREN runs, others can add the
Cos-net and fixed-probe seeds). Columns: L, m2, method (SIREN, Cos-net, fixed, extended fixed; or
SD, SDext, FNS), variant, seed, chi2, U40, phi2, JJ, chi2_hmc, chi2_hmc_err, flag.
Writes figures/prl/prl_summary.pdf (+ .png), 3.375 x 2.11 in (width/height 1.6).
"""
import csv
import glob
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
OUT = os.path.join(HERE, '..', 'prl')
LAM = 0.5
N_GEN = 5e5                                   # configurations per generator estimate

# Style of the letter (Data_analysis.ipynb, cell 3)
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
})
MARKERS = {'fixed': 'o', 'extended fixed': 'D', 'Cos-net': 's', 'SIREN': '^'}
ALIASES = {'SD': 'fixed', 'SDext': 'extended fixed', 'FNS': 'Cos-net'}
# A is a magnitude: one hue, light to dark (purple, not used for any method), low end kept visible
CMAP = LinearSegmentedColormap.from_list('A', plt.get_cmap('Purples')(np.linspace(0.35, 1.0, 256)))
NORM = LogNorm(vmin=0.4, vmax=120)


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, 'summary_points_*.csv'))):
        with open(f) as fh:
            for r in csv.DictReader(line for line in fh if not line.startswith('#')):
                L, m2 = float(r['L']), float(r['m2'])
                chi2, hmc, herr = float(r['chi2']), float(r['chi2_hmc']), float(r['chi2_hmc_err'])
                u40, phi2 = float(r['U40']), float(r['phi2'])
                pp = phi2 - chi2 / L ** 2                       # <phi_perp^2>
                a2 = 0.5 * m2 + 6 * LAM * pp
                var_rel = max(3 * (1 - u40) - 1, 0) / N_GEN     # Var(c0^2)/<c0^2>^2 over N iid draws
                rows.append(dict(
                    L=L, m2=m2, method=ALIASES.get(r['method'], r['method']), variant=r['variant'],
                    err=100 * (chi2 / hmc - 1),
                    xerr=100 * chi2 / hmc * math.sqrt(var_rel + (herr / hmc) ** 2),
                    JJ=float(r['JJ']), A=6 * LAM * pp / abs(a2), flag=r.get('flag', '') or ''))
    return rows


rows = load()
fig, ax = plt.subplots(figsize=(3.375, 3.375 / 1.6), layout='constrained')
fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
ax.axvline(0, color=INK2, lw=0.7, zorder=1)
for r in rows:
    ax.errorbar(r['err'], r['JJ'], xerr=r['xerr'], fmt='none', ecolor=INK2, elinewidth=0.6, capsize=0, zorder=2)
methods = [m for m in MARKERS if any(r['method'] == m for r in rows)]
for m in methods:
    sel = [r for r in rows if r['method'] == m]
    sc = ax.scatter([r['err'] for r in sel], [r['JJ'] for r in sel], c=[r['A'] for r in sel], cmap=CMAP,
                    norm=NORM, marker=MARKERS[m], s=24, edgecolors='white', linewidths=0.5, zorder=3)

# Selective direct labels for the groups of generators
LABEL_POS = {   # (L, m2, variant prefix) -> text, x, y, ha
    (6, 1, ''): (r'$L=6$, $m^2=1$', -0.75, 7.5e-3, 'right'),
    (6, -1.9, ''): (r'$L=6$, $m^2=-1.9$', -0.55, 1.65e-3, 'right'),
    (12, -1.9, 'width 64'): (r'$L=12$, width $64$', 5.0, 4.6e-3, 'center'),
    (12, -1.9, 'width 256'): (r'$L=12$, width $256$', -29, 3.0e-2, 'center'),
}
for (L, m2, pre), (text, x, y, ha) in LABEL_POS.items():
    if any(r['L'] == L and r['m2'] == m2 and r['variant'].startswith(pre) and not r['flag'] for r in rows):
        ax.text(x, y, text, ha=ha, va='center', fontsize=6.5, color=INK2)
# One label for all diverged generators (excluded by the audit rule), above the highest of them
div = [r for r in rows if r['flag'] == 'diverged']
if div:
    top = max(div, key=lambda r: r['JJ'])
    ax.annotate('diverged', (top['err'], top['JJ']), xytext=(0, 7), textcoords='offset points',
                ha='center', va='bottom', fontsize=6.5, color=INK2)

ax.set_xscale('symlog', linthresh=1, linscale=0.6)
ax.set_xlim(-50, 30)
ax.set_xticks([-30, -3, -1, 0, 1, 3, 10])
ax.set_xticklabels(['$-30$', '$-3$', '$-1$', '$0$', '$1$', '$3$', '$10$'])
ax.minorticks_off()
ax.set_yscale('log')
ax.set_ylim(7e-4, 150)
ax.set_xlabel(r'error in $\chi_2$ (%)')
ax.set_ylabel(r'$J/J^*$')
cb = fig.colorbar(sc, ax=ax, pad=0.01, fraction=0.05, aspect=22)
cb.set_label(r'$A$', labelpad=1)
cb.set_ticks([0.5, 1, 3, 10, 30, 100])
cb.set_ticklabels(['0.5', '1', '3', '10', '30', '100'])
cb.ax.tick_params(labelsize=7)
cb.outline.set_edgecolor(INK2)
cb.outline.set_linewidth(0.6)
if len(methods) > 1:
    handles = [Line2D([], [], ls='none', marker=MARKERS[m], ms=4.5, mfc=INK2, mec='white', mew=0.5, label=m)
               for m in methods]
    ax.legend(handles=handles, loc='center right', ncol=2, handletextpad=0.2, columnspacing=0.8)   # empty region
os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'prl_summary.{ext}'), dpi=300)
print(f'{len(rows)} points, methods {methods} -> {OUT}/prl_summary.pdf')
for r in rows:
    print(f"  L={r['L']:.0f} m2={r['m2']:+.1f} {r['method']:8s} {r['variant']:22s} err {r['err']:+6.2f}"
          f" +- {r['xerr']:.2f}%  J/J* {r['JJ']:.2e}  A {r['A']:6.2f} {r['flag']}")
