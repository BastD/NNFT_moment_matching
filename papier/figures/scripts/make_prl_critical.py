"""Near-critical figure of the letter (prl_critical), as in cell 88 of Data_analysis.ipynb: distribution
of m = c0/sqrt(V) at L=6, m2=-1.9 (top) and its difference from HMC for the FNS ensembles (bottom).

Inputs in figures/data/:
  hmc_series_<tag>.npz    array m (chains, draws), from hmc_scan.py   (default tag: L6_m2-1.9_ryzen)
  hmc_results_<tag>.json  m2_eff_hartree for the Hartree Gaussian
  m_samples_<METHOD>.npz  array m (seeds pooled, 5e5 draws per seed), METHOD in SD, SDext, FNS, SIREN
Writes figures/prl/prl_critical.pdf (+ .png) if all four methods are present, otherwise
prl_critical_preview.pdf (+ .png), so that the figure in the letter is not replaced by an incomplete one.
Usage: python make_prl_critical.py [hmc_tag]
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
OUT = os.path.join(HERE, '..', 'prl')
TAG = sys.argv[1] if len(sys.argv) > 1 else 'L6_m2-1.9_ryzen'
L = 6.0

# Style of the letter (Data_analysis.ipynb, cells 3 and 47)
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
COLORS = {'HMC': '#ffde38', 'SD': '#1baf7a', 'FNS': '#eb6834', 'SIREN': '#2a78d6'}
plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'lines.linewidth': 1.4,
})
PRL_WIDTH = 3.375
STYLE = {'SD': dict(color=COLORS['SD'], ls='-', label='fixed probes'),
         'SDext': dict(color=COLORS['SD'], ls=':', label='extended fixed probes'),
         'FNS': dict(color=COLORS['FNS'], ls='-', label='FNS, Cos-net'),
         'SIREN': dict(color=COLORS['SIREN'], ls='-', label=r'FNS, $P_\Lambda$SIREN')}

m_chains = np.load(os.path.join(DATA, f'hmc_series_{TAG}.npz'))['m'].astype(float)
meff = json.load(open(os.path.join(DATA, f'hmc_results_{TAG}.json')))['m2_eff_hartree']
samples = {}
for m in STYLE:
    f = os.path.join(DATA, f'm_samples_{m}.npz')
    if os.path.exists(f):
        samples[m] = np.load(f)['m'].astype(float)

bins = np.linspace(-1.2, 1.2, 61)
centres = 0.5 * (bins[1:] + bins[:-1])
width = bins[1] - bins[0]
h_ch = np.array([np.histogram(c, bins, density=True)[0] for c in m_chains])
hh = np.histogram(m_chains.ravel(), bins, density=True)[0]
hh_err = h_ch.std(0, ddof=1) / math.sqrt(len(h_ch))          # dispersion between HMC chains

fig, (ax, axr) = plt.subplots(2, 1, figsize=(PRL_WIDTH, 3.3), sharex=True,
                              gridspec_kw=dict(height_ratios=(2, 1), hspace=0.06))
ax.fill_between(centres, hh, step='mid', color=COLORS['HMC'], alpha=0.8, lw=0, label='HMC')
sig_h = 1 / math.sqrt(L ** 2 * meff)
xs = np.linspace(-1.2, 1.2, 400)
ax.plot(xs, np.exp(-xs ** 2 / (2 * sig_h ** 2)) / math.sqrt(2 * math.pi) / sig_h, color=INK2, lw=1, ls='--',
        label='Hartree')
for m, x in samples.items():
    hm = np.histogram(x, bins, density=True)[0]
    ax.step(centres, hm, where='mid', lw=1.1, **STYLE[m])
    if m in ('FNS', 'SIREN'):
        # independent draws of the generator (Poisson), combined with the HMC band below
        cnt = np.histogram(x, bins)[0]
        e_gen = np.sqrt(np.maximum(cnt, 1)) / (len(x) * width)
        axr.step(centres, hm - hh, where='mid', lw=1.1, color=STYLE[m]['color'])
        axr.fill_between(centres, hm - hh - e_gen, hm - hh + e_gen, step='mid', color=STYLE[m]['color'],
                         alpha=0.25, lw=0)
axr.fill_between(centres, -hh_err, hh_err, step='mid', color=COLORS['HMC'], alpha=0.8, lw=0)
axr.axhline(0, color=INK2, lw=0.7)
ax.set_ylabel(r'$p(m)$')
axr.set_ylabel(r'$p-p_{\rm HMC}$')
axr.set_xlabel(r'$m=c_0/\sqrt{V}$')
ax.set_xlim(-1.2, 1.2)
axr.yaxis.set_major_locator(MaxNLocator(3))
ax.legend(loc='upper center', fontsize=6.5, ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.3))
fig.subplots_adjust(left=0.17, right=0.97, top=0.85, bottom=0.13)

name = 'prl_critical' if len(samples) == len(STYLE) else 'prl_critical_preview'
os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300, bbox_inches='tight', pad_inches=0.02)
print(f'methods {list(samples)}, HMC {TAG} ({m_chains.shape[0]} chains) -> {OUT}/{name}.pdf')
for m, x in samples.items():
    hm = np.histogram(x, bins, density=True)[0]
    i0 = np.argmin(np.abs(centres))
    print(f'  {m:6s} chi2 = V<m^2> = {L ** 2 * (x ** 2).mean():.3f}, p(0)/p(peak) = {hm[i0] / hm.max():.3f}'
          f' (HMC {hh[i0] / hh.max():.3f}), max |p - p_HMC| / err = '
          f'{np.max(np.abs(hm - hh) / np.hypot(np.sqrt(np.maximum(np.histogram(x, bins)[0], 1)) / (len(x) * width), hh_err)):.1f}')
