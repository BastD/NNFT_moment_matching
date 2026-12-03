"""Coût du tilt e^{alpha Phi}, Phi = sum_{a!=0} c_a^2, à déplacement égal de chi2 (L = 6 et L = 12, m2 = -1.9).

Script de Codex (relecture du 3 déc. 2026), conservé tel quel, vérifié : mêmes valeurs à la réexécution.
Lance depuis la racine du dépôt :  .venv/bin/python check_tilt.py
Sorties : pente d log chi2 / d alpha en alpha = 0 (Cov(c0^2, Phi)/<c0^2>), et pour chi2 décalé de -5 % / +5 % :
alpha, KL(q_alpha || p), F_z (Fisher en coordonnées blanchies par Hartree), ESS ; erreurs jackknife par chaîne.
"""
import json
from pathlib import Path
import numpy as np

def load(l,n):
    p=Path(f'output_mm/hmc_critical/L{l}_N{n}/m2_-1.9000')
    x=np.load(p/'hmc_configs.npy', mmap_mode='r')
    meta=json.loads((p/'hmc_results.json').read_text())
    k2=np.array(meta['k2'])
    sigma2=1/(k2+meta['m2_eff_hartree'])
    chain=meta['n_chains']
    y=x[:,0].astype(float)**2
    phi=np.empty_like(y); h=np.empty_like(y)
    for i in range(0,len(y),10000):
        sq=x[i:i+10000,1:].astype(float)**2
        phi[i:i+10000]=sq.sum(axis=1)
        h[i:i+10000]=(sq*sigma2[1:]).sum(axis=1)
    return [v.reshape(chain,-1) for v in (y,phi,h)]

def evaluate(y,phi,h,a):
    w=np.exp(a*phi)
    norm=w.mean()
    delta=(w*y).mean()/norm/y.mean()-1
    kl=(w*(a*phi)).mean()/norm-np.log(norm)
    fisher=4*a*a*(w*h).mean()/norm
    ess=norm**2/(w*w).mean()
    return delta,kl,fisher,ess

def fit(y,phi,h,goal):
    low,high=-.05,.05
    for _ in range(25):
        a=(low+high)*.5
        w=np.exp(a*phi)
        if (w*y).mean()/w.mean()/y.mean()-1 > goal:
            low=a
        else:
            high=a
    return (a,*evaluate(y,phi,h,a)[1:])

def slope(y,phi):
    return ((y-y.mean())*(phi-phi.mean())).mean()/y.mean()

for L,N in ((6,3),(12,6)):
    Y,P,H=load(L,N)
    keep=np.arange(len(Y))
    def eval_subset(indices):
        y,phi,h=(val[indices].ravel() for val in (Y,P,H))
        return np.array([slope(y,phi),*fit(y,phi,h,-.05),*fit(y,phi,h,.05)])
    central=eval_subset(keep)
    jk=np.array([eval_subset(keep[keep!=b]) for b in keep])
    se=np.sqrt((len(jk)-1)*np.mean(np.square(jk-jk.mean(axis=0)),axis=0))
    print(L)
    for key,v,e in zip(('slope','alpha -5%','KL -5%','F -5%','ESS -5%','alpha +5%','KL +5%','F +5%','ESS +5%'),central,se):
        print(f'{key}: {v:.9g} ± {e:.3g}')
