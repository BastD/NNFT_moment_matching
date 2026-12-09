# Numerical neural network field theory from Schwinger–Dyson identities

Code for the paper

> B. Duboeuf and F. Ruehle, *Numerical neural network field theory from Schwinger–Dyson identities*,
> [arXiv:2612.13464](https://arxiv.org/abs/2612.13464) [hep-th].

In neural network field theory (NNFT), a field theory is defined by an ensemble of networks. This
repository constructs such ensembles numerically for an interacting theory, φ⁴ in two dimensions, by
imposing Schwinger–Dyson (SD) identities in field space.

A generator network produces samples of the coefficients `c_a` of the field in a truncated Fourier basis
(the regulated space, `D = (2N+1)^2` modes, cutoff `Λ = 2πN/L = π` with `N = L/2`). It is trained to
satisfy the SD identities of the regulated action. A second network, the critic, supplies learned probes,
and the objective is a Fisher divergence ("Fisher neural sampling", FNS). The generator never needs a
density, so it does not have to be invertible. The same identities give a self-diagnosis of the trained
ensemble (the witness `J`, a catalogue of explicit identities) that does not require an independent
simulation. HMC is used only as a reference.

## Installation

Python ≥ 3.10, and:

```bash
git clone https://github.com/BastD/NNFT_moment_matching.git
cd NNFT_moment_matching
pip install torch numpy scipy tqdm matplotlib
```

A GPU is strongly recommended for the SIREN generator. Everything also runs on CPU (`--device cpu`),
just slowly. The notebook is stored without outputs; to keep it that way when you commit, activate the
filter once per clone: `git config filter.nbstrip.clean "python3 nbstrip.py"`.

## Quick start: one run at L = 6 near the critical point

All runs use `--lam 0.5`; `--m2=-1.9` is near the critical point. Write negative values as `--m2=-1.9`,
not `--m2 -1.9`.

**1. Calibrate the critic** against the exact Hartree Gaussian of the target point (once per
`(L, N, m2)`; about 1 min on an A100):

```bash
python calibrate_fisher_hartree.py --space_dim 2 --n_modes 3 --L 6 --m2=-1.9 --lam 0.5 \
    --batch_size 4096 --n_steps 10000 --hidden 128 128 --activation silu --penalty 1 --lr 1e-3 \
    --grad_clip 10 --device cuda --seed 0 --outdir runs/L6/critic_hartree
```

Check `fraction_optimum_oracle` in `calibration_results.json` (key `final`): it should be ≥ 0.95.
It is 0.99 at L = 6 with width 128, but only 0.83 at L = 12 (0.945 with 256, 0.974 with 512).
At L = 12 use `--hidden 512 512`, and pass the same width to the training below (`--critic_hidden`).

**2. Pretrain the generator on Hartree** (SIREN or direct control; not needed for the Cos-net):

```bash
# projected SIREN; --proj_grid is the number of points per axis on which the SIREN is evaluated
python pretrain_siren_hartree.py --space_dim 2 --n_modes 3 --L 6 --m2=-1.9 --lam 0.5 \
    --siren_hidden 16 --hyper_hidden 64 --hyper_depth 2 --proj_grid 13 \
    --omega0_first 6 --omega0_hidden 1 --sw_weight 10 --n_slices 64 \
    --batch_size 4096 --n_steps 10000 --lr 1e-3 --lr_min_factor 0.05 --grad_clip 10 \
    --eval_every 500 --device cuda --seed 0 --outdir runs/L6/pretrain_siren13_s0

# control (Cos-net with a hypernetwork-type generator): same command with --direct
# (--hyper_hidden 64 or 135; --proj_grid is unused)
python pretrain_siren_hartree.py ... --direct --hyper_hidden 135 --outdir runs/L6/pretrain_direct135_s0
```

The final validation lines should show `var(z)` close to 1, small `|corr|max` and `|kurt|max`, and
`chi2` close to the Hartree value printed as `H`.

**3. Train with FNS** (the SIREN protocol of the paper: constant rates for 20 000 updates, then a
cosine decay over 5 000; effective batches of 65 536):

```bash
python train_fisher_phi4.py --space_dim 2 --n_modes 3 --L 6 --m2=-1.9 --lam 0.5 \
    --critic_init runs/L6/critic_hartree/critic_best.pt \
    --generator_init runs/L6/pretrain_siren13_s0/siren_pretrained.pt \
    --batch_size 16384 --accum_gen 4 --accum_critic 4 --n_critic 5 \
    --lr_gen 5e-5 --lr_critic 3e-3 --penalty 1 --ema_decay 0.9998 \
    --grad_clip_gen 1 --grad_clip_critic 10 --critic_hidden 128 128 --critic_activation silu \
    --n_steps 25000 --lr_schedule cosine --lr_decay_start 20000 --lr_min_factor 0.05 \
    --print_every 1000 --save_every 1000 --n_diag_samples 20000 --n_val_samples 500000 \
    --eval_batch_size 2048 --jackknife_blocks 20 --audit_steps 500 --n_audit_samples 65536 \
    --device cuda --seed 0 --outdir runs/L6/FNS_siren13_s0
```

The architecture (SIREN or direct, grid, widths) is read from the `--generator_init` checkpoint.
With the 13² grid, `--batch_size 65536 --accum_gen 1 --accum_critic 1` probably fits in GPU memory
and is faster; the result is the same. For the Cos-net, use `--generator mlp --hidden 64 --depth 2`
without `--generator_init`.

**Interrupted run.** Resume with `--resume <outdir>/training_latest.pt` plus the same command.
`--n_steps` is a total, not an increment.

**4. Common audit** of a finished run (the same protocol for every generator): fresh critics are
retrained against the frozen generator, which gives the witness `J` used in the paper.

```bash
python audit_critic.py --source run --run runs/L6/FNS_siren13_s0 \
    --hartree_critic runs/L6/critic_hartree/critic_best.pt --critics training hartree --device cuda
```

## Reading the results

`<outdir>/fisher_training_results.json`:

- `final_ema.physical` (weight-averaged generator) or `final.physical` (live generator), evaluated on
  500 000 draws: `chi2`, `binder_mode0` (U₄,₀), `U4_local` (U₄^loc), `phi2_density`, each with its `_err`.
- `training[i].critic.J`: the training critic's `J` at each update.
- `audit`: `J` of a copy of the critic retrained for 500 steps against the frozen generator.

HMC reference at L = 6, m² = −1.9 (16 chains of 2×10⁵ trajectories):
χ₂ = 11.163(7), U₄,₀ = 0.5027(2), U₄^loc = 0.3113(1), V⁻¹∫⟨φ²⟩ = 0.5416(1).

## Files

| File | Role |
|---|---|
| `moment_matching_phi4.py` | **The "source"**: Fourier basis, action, grids, Hartree, HMC, the Cos-net generator (`MLPSampler`). **Do not edit it.** Its SHA-256 is stored in every checkpoint, and `--resume` refuses a modified source. |
| `moment_matching_free.py` | First step of the project: SD moment matching for the free theory. |
| `calibrate_fisher_hartree.py` | Trains the critic against the exact Hartree Gaussian of the target point (known optimum, so its quality is measured). |
| `siren_sampler.py` | The projected SIREN generator (hypernetwork → SIREN weights → field on a grid → projection on the modes), and the control generator (`direct=True`): the same hypernetwork outputs the `c_a` directly, i.e. the Cos-net architecture with a hypernetwork-type generator. |
| `pretrain_siren_hartree.py` | Pretrains the SIREN or direct generator on the Hartree Gaussian, so that FNS starts from Hartree like the Cos-net. |
| `train_fisher_phi4.py` | FNS training (critic and generator), with checkpoints, diagnostics, final evaluation and a short audit. |
| `fisher_critic.py` | The critic and the objective `J`. |
| `audit_critic.py` | Common audit: retrains fresh critics against a frozen generator (lower bound on the Fisher divergence). |
| `probes.py`, `probe_sd_residuals.py` | Catalogue of explicit SD identities (216 at L = 6, 679 at L = 12), evaluated on a generator or on HMC as a null test. |
| `check_fixed_probes.py` | The fixed-probe identities (R2, R4, R6) on fresh samples. |
| `local_tails.py` | Tails of the local distribution of φ(x), generators against HMC. |
| `hmc_phi4.py`, `hmc_scan.py` | HMC references: a single point, and a Fourier-accelerated scan in m² with many chains in parallel (location of the critical point). |
| `check_tilt.py` | Cost of the tilt exp(αΦ) at a given error in χ₂, L = 6 against L = 12. |
| `reweight_logq.py`, `jacobian_check.py`, `jacobian_followup.py`, `siren_pullback_cost.py` | Studies of the SIREN generator: reweighting by its density, rank of the Jacobian, pulled-back metric and cost of HMC in its weights. |
| `hunt_critic_outliers.py` | Offline search for configurations where the critic blows up. |
| `run_calibrations.sh`, `run_hmc_scan.sh`, `run_probe_residuals.sh` | The same jobs as the SLURM scripts, on a machine without a batch system. |
| `cluster/` | SLURM scripts used on Raven (MPCDF); `cluster/common.sh` has the cluster-specific module and paths. `cluster/local_l12.sh` runs the L = 12 training on a single GPU without SLURM. |
| `Data_analysis.ipynb` | Analysis notebook behind the numbers of the paper. |
| `papier/figures/scripts/` | Scripts that produce the figures of the letter and of the Supplemental Material. |

Comments in the code are mostly in French.

## Runs of the paper

At L = 6 (`--seed` in both the pretraining and the training), the projected SIREN on the 13² grid, the
Cos-net, and two controls that separate the generator from the architecture:

- `--direct --hyper_hidden 64`: the same trunk as the SIREN hypernetwork (49 → 64 → 64), 10 594 parameters;
- `--direct --hyper_hidden 135`: the same number of trainable parameters as the SIREN generator,
  31 823 against 31 714.

The SIREN layer has no parameters of its own: all its weights come from the hypernetwork.

At L = 12 (`--n_modes 6 --L 12`, `D = 169`):

- critic calibrated at width 512, and `--critic_hidden 512 512` in the training;
- the grid of the same density, `--proj_grid 25` (= 4N+1);
- `--hyper_hidden 256` in the pretraining and the training. The hypernetwork width must be at least
  `D`: with width 64 < 169, rank(dc/dε) ≤ 64 and the generated law has no density. The scripts refuse
  `hyper_hidden < D` for a new run.

An alternative schedule, not used in the paper, stops the constant phase when `J` plateaus and then
decays automatically: `--n_steps 40000 --plateau_window 2000 --plateau_tol 0.05 --plateau_patience 3
--plateau_decay_steps 5000`. Copies of the run are kept in `plateau_step<s>/` and `final_step<e>/`.

## Citation

If you use this code, please cite:

```bibtex
@article{Duboeuf:2026nnftsd,
    author = "Duboeuf, Bastien and Ruehle, Fabian",
    title = "{Numerical neural network field theory from Schwinger-Dyson identities}",
    eprint = "2612.13464",
    archivePrefix = "arXiv",
    primaryClass = "hep-th",
    month = "12",
    year = "2026"
}
```

## License

MIT, see [LICENSE](LICENSE).

## Contact

Questions and bug reports: please open an issue on this repository.
