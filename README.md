# Phoenix

PHase-space Optimization and EstimatioN In JAX

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub Workflow Status](https://img.shields.io/github/actions/workflow/status/anschaible/phoenix/ci.yml?branch=main)](https://github.com/anschaible/phoenix/actions/workflows/ci.yml)

<p align="center">
  <img src="phoenix_logo.png" alt="PHOENIX" width="200"/>
</p>

Phoenix builds dynamical models of disk galaxies and fits them to integral-field kinematics.
A galaxy is a potential (NFW halo + Miyamoto-Nagai disk + Isochrone bulge) and two
action-based distribution functions (a quasi-isothermal disk and a double-power-law bulge).
Tracers are importance-sampled in action space and mapped to positions and velocities by a
neural-network surrogate of the torus map; their mass, line-of-sight velocity and dispersion
maps are differentiable in all parameters, so the model is fitted by gradient descent or
variational inference, with an optional penalty for self-consistency (the tracers' density
should be the density that sources the baryonic potential).

## Installation

Phoenix is not on PyPI (`pip install phoenix` installs an unrelated package). Install it from
the repository:

```
git clone https://github.com/anschaible/phoenix.git
cd phoenix
python -m pip install --editable ".[tests]"
```

Python >= 3.11. This installs JAX for the CPU; to run on a GPU, install the matching JAX build
(see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)).
Extras: `[surrogate]` (Agama, h5py, scipy, autocvd; to make the surrogate's training data,
train and validate it, and for the notebooks that compare with Agama), `[notebooks]`
(matplotlib, h5py, ipykernel), `[docs]` (Sphinx).

On a CPU host with many cores, restrict JAX to some of them (e.g. `taskset -c 0-15 jupyter lab`):
the JAX CPU backend sizes its thread pool from every core it sees and can fail part-way through
long runs with spurious `RESOURCE_EXHAUSTED` errors.

## Quick start

```python
from phoenix.surrogate import PhoenixMapper
from phoenix.optimization.pipeline import make_observation, fit

mapper = PhoenixMapper()
pot = {"M_halo": 1e12, "a_halo": 20.0, "M_disk": 5e10, "a_disk": 3.0, "b_disk": 0.3,
       "M_bulge": 1e10, "a_bulge": 1.0}
disk = {"Rd": 3.0, "RsigR": 6.0, "RsigZ": 6.0,
        "sigmaR0_R0": 35.0, "sigmaz0_R0": 20.0}       # Sigma0 follows from M_disk
bulge = {"J0_spheroid": 100.0, "Gamma_spheroid": 1.5, "Beta_spheroid": 4.5,
         "eta_spheroid": 1.0}                         # N0 follows from M_bulge
start = {k: 1.2 * v for k, v in pot.items()}          # a guess 20% off

# A noise-free mock made of the tracers the fit uses (same seed, numbers and importance
# proposals), so the fit can find the truth exactly: a test of the optimizer.
obs = make_observation(mapper, pot, disk, bulge, N_disk=8_000, N_bulge=8_000, grid_size=20,
                       prng_seed=123, proposal_params=(start, disk, bulge))
result = fit(mapper, obs, start, disk, bulge, N_disk=8_000, N_bulge=8_000, grid_size=20,
             prng_seed=123, loss_weights=(1.0, 1.0, 1.0, 0.0), n_steps=600)
print(result["pot_params"])                           # within ~3% of pot
```

This takes a few minutes on a CPU. `fit` also returns the history of the loss and the
parameters, and `fit_vi` approximates the posterior around a fit with a Gaussian (variational
inference).

The fourth loss weight is that of the Poisson self-consistency penalty (0.1 by default). The
galaxy above is not self-consistent (its DFs do not reproduce the density of its potential), so
the penalty pulls the fit away from it, here mostly in the disk thickness `b_disk`; use it for a
galaxy made self-consistent with `pipeline.make_self_consistent_truth`, or as a prior.

A mock with Monte Carlo noise of its own, and real data, need the per-pixel errors of the maps
(`fit(..., error_maps=..., extra_mask=...)`, the first map in dex, the kinematics in km/s), so the
data terms are chi^2 values rather than residuals scaled by fixed reference values.
`pipeline.observational_errors` and `pipeline.add_observational_noise` give photon-noise errors
and noisy realisations for mock observations; the error budget of the toy notebook adds the Monte
Carlo noise of the model maps to them (`toy_galaxy.error_budget`).

`notebooks/optimization_toy_example.ipynb` walks through a complete twin experiment:
a self-consistent galaxy, its likelihood, gradient checks, a noise-free twin fit, and an
ensemble of fits to noisy mocks compared with the errors the likelihood predicts.

## Package layout

| module | contents |
|---|---|
| `phoenix.potentials.potentials` | analytic potentials: NFW, Miyamoto-Nagai, Isochrone, Plummer, logarithmic, harmonic |
| `phoenix.potentials.combined` | the galaxy potential, its seven parameters (`POTENTIAL_PARAM_NAMES`) and the surrogate's input convention |
| `phoenix.distribution_functions.disk` | the quasi-isothermal disk DF and its importance-sampling proposal |
| `phoenix.distribution_functions.spheroid` | the double-power-law bulge DF, its normalisation to the bulge mass and a proposal exactly proportional to it |
| `phoenix.distribution_functions.frequencies` | circular velocity, Omega, kappa, nu and the guiding radius R_c(L_z), by automatic differentiation |
| `phoenix.distribution_functions.sampling` | importance sampling of a DF in action space, effective sample size |
| `phoenix.surrogate.model`, `.mapper` | the network's architecture; `PhoenixMapper` loads the trained weights |
| `phoenix.surrogate.data`, `.train`, `.validate` | training data made with Agama, training, comparison with Agama and mocks sampled by Agama |
| `phoenix.optimization.observables` | tracers -> projected maps: mass (or light) per pixel, mean line-of-sight velocity, dispersion |
| `phoenix.optimization.poisson_penalty` | the Poisson self-consistency penalty |
| `phoenix.optimization.pipeline` | mock observations and their errors, the loss, `fit`, `fit_multistart`, `make_self_consistent_truth`, `fit_vi` |

## Notebooks

The notebooks in `notebooks/` are saved with their outputs. They use the toy galaxy of the quick
start, whose configuration (and a command-line ensemble of fits to noisy mocks) is in
`notebooks/toy_galaxy.py`.

| notebook | contents |
|---|---|
| `distribution_function_disk.ipynb` | the disk DF and the stars sampled from it |
| `distribution_function_bulge.ipynb` | the bulge DF and the stars sampled from it |
| `distribution_function_disk_bulge.ipynb` | both components, sampled as the pipeline does, seen along three lines of sight |
| `importance_sampling.ipynb` | importance sampling: theory, a 1D example with an analytic answer, the pipeline's proposals |
| `observables.ipynb` | the differentiable maps of a model galaxy |
| `observables_example.ipynb` | the steps from a model to its maps one at a time: light weighting, inclination, seeing, gradients; a particle file for RUBIX |
| `optimization_toy_example.ipynb` | twin experiment: self-consistency, likelihood, gradient checks, fits, an ensemble of noisy mocks (needs Agama) |
| `surrogate_evaluation.ipynb` | accuracy of the surrogate against Agama; the figures and tables of the paper's appendix (needs Agama) |
| `results_paper.ipynb` | the figures, tables and numbers of the paper's Results section (needs Agama) |

With the environment variable `TOY_QUICK=1`, `optimization_toy_example.ipynb` runs every cell in
a few minutes with tiny settings, to check the code rather than the results.

## The surrogate

The network (`phoenix/surrogate/model.py`) maps actions, angles and the seven potential
parameters to phase space. The symmetries of the problem are built into the architecture:
axisymmetry, L_z = J_phi, retrograde orbits as mirror images, the midplane reflection and time
reversal hold for any weights, and the network learns corrections to the epicyclic
approximation in units of the epicycle amplitudes. `PhoenixMapper()` loads
`phoenix/surrogate/weights/phoenix_surrogate.{msgpack,json}`: a 256 x 6-block network trained
on 15 M points from 8192 potentials. Against Agama at the toy galaxy's potential it is
0.002 kpc / 0.14 km/s off for disk orbits and 0.003 kpc / 0.5 km/s for bulge orbits (median),
the actions Agama recovers from its points are within 0.2-0.5%, and its fits to a mock sampled
by Agama agree with fits to its own mock within the noise.

Training a network:

```
# 1. Training data with Agama (CPU, ~5 min on 48 cores for 8192 potentials, ~15 M points)
python -m phoenix.surrogate.data --out data/surrogate/phoenix_surrogate_data.h5 --processes 48

# 2. Training on a GPU (autocvd picks a free one); --install makes it the package default
scripts/train_surrogate.sh data/surrogate/phoenix_surrogate_data.h5 runs/surrogate_v2
#    or on CPUs (~2.3 min per epoch on 32 cores, 40 epochs):
python -m phoenix.surrogate.train --data data/surrogate/phoenix_surrogate_data.h5 \
    --out runs/surrogate_v2 --gpus 0 --install

# 3. Comparison with Agama: positions, velocities, recovered actions, energy, phase-space volume
python -m phoenix.surrogate.validate --out runs/surrogate_v2/validation.json
```

The potentials of the training set are drawn log-uniformly in a box
(`phoenix.surrogate.data.DEFAULT_BOX`); fits bound the potential to that box by default
(`mapper.training_bounds`), since the network extrapolates outside it, and `PhoenixMapper` warns
when it is asked for a potential outside the box. Actions beyond `mapper.j_max` are cut from the
DFs.

## Model conventions

- Units: kpc, km/s, Msun; G = 4.30091727e-6 kpc (km/s)^2 / Msun, as in Agama.
- `M_halo` is the NFW mass parameter 4 pi rho_s a^3 (Agama's convention), not a virial mass:
  M_200 = M_halo [ln(1 + c) - c / (1 + c)].
- The bulge DF is normalised to the bulge mass of the potential: its amplitude is
  N0 = eta M_bulge / B((3 - Gamma) / eta, (Beta - 3) / eta), with B the Euler beta function
  (`spheroid.double_power_law_N0`), so the DF is determined by `J0_spheroid`,
  `Gamma_spheroid`, `Beta_spheroid` and `eta_spheroid`.
- The disk DF is normalised to the disk mass of the potential: its surface density is
  Sigma(R_c) = M_disk exp(-R_c / Rd) / (2 pi Rd^2) (`disk.Sigma_exp`), so the DF is determined
  by `Rd`, `RsigR`, `RsigZ`, `sigmaR0_R0` and `sigmaz0_R0` (`disk.DISK_DF_PARAMS`). The
  dispersions are quoted at the fixed reference radius R0 = 8 kpc (moving it would only
  rescale them), and counter-rotating orbits are suppressed with the fixed L0 = 10 kpc km/s
  (`disk.R0`, `disk.L0`).
- The DFs thus have no redundant parameters, and fits hold none fixed by default
  (`pipeline.DEFAULT_FROZEN_PARAMS` is empty). The tracer weights are normalised to M_disk
  and M_bulge.
- Self-consistency is a soft penalty: the potential is a parametric family, so the density of
  the DF-sampled tracers can match the density sourcing the baryonic potential only
  approximately (~0.1 dex at best for an exponential disk against a Miyamoto-Nagai disk).

## Documentation

Every module, class and function is documented in its docstring, e.g.
`help(phoenix.optimization.pipeline.fit)`. The API reference and the toy-example notebook build
into HTML with Sphinx (nbsphinx also needs [pandoc](https://pandoc.org/installing.html)):

```
python -m pip install --editable ".[docs]"
sphinx-build -b html doc doc/_build/html
```

## Tests

```
python -m pytest
```

Tests that need Agama are skipped when it is not installed; the accuracy test of the surrogate
runs once a trained network is installed.

## License

MIT, see [LICENSE](LICENSE).

## Acknowledgments

This repository was set up using the [SSC Cookiecutter for Python Packages](https://github.com/ssciwr/cookiecutter-python-package).
