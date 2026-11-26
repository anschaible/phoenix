# Welcome to phoenix

PHase-space Optimization and EstimatioN In JAX

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub Workflow Status](https://img.shields.io/github/actions/workflow/status/anschaible/phoenix/ci.yml?branch=main)](https://github.com/anschaible/phoenix/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/phoenix/badge/)](https://phoenix.readthedocs.io/)
[![codecov](https://codecov.io/gh/anschaible/phoenix/branch/main/graph/badge.svg)](https://codecov.io/gh/anschaible/phoenix)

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

Phoenix is not on PyPI. Install it from the repository:

```
git clone https://github.com/anschaible/phoenix.git
cd phoenix
python -m pip install --editable .[tests]
```

Extras: `[surrogate]` (Agama, h5py, scipy, autocvd; to make the surrogate's training data,
train and validate it), `[notebooks]` (matplotlib), `[docs]`. Python >= 3.11.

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

obs = make_observation(mapper, pot, disk, bulge, N_disk=20_000, N_bulge=20_000, grid_size=20)
start = {k: 1.2 * v for k, v in pot.items()}          # a guess 20% off
result = fit(mapper, obs, start, disk, bulge, N_disk=8_000, N_bulge=8_000, grid_size=20)
print(result["pot_params"])
```

For real data pass the per-pixel errors of the maps (`fit(..., error_maps=...)`, the first map in
dex, the kinematics in km/s), so the data terms are chi^2 values rather than residuals scaled by
fixed reference values; `pipeline.observational_errors` and `pipeline.add_observational_noise`
give photon-noise errors and noisy realisations for mock observations.

`notebooks/optimization_toy_example.ipynb` walks through a complete twin experiment:
a self-consistent galaxy, its likelihood, gradient checks, a noise-free twin fit, and an
ensemble of fits to noisy mocks compared with the errors the likelihood predicts.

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
by Agama agree with fits to its own mock within the noise. The first network
(`weights/legacy/`, ~0.5 kpc / ~15 km/s off) is kept for comparison; `PhoenixMapper` falls back
to it, with a warning, only if no trained network is installed.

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
(`mapper.training_bounds`), since the network extrapolates outside it. Actions beyond
`mapper.j_max` are cut from the DFs.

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

## Tests

```
python -m pytest
```

Tests that need Agama are skipped when it is not installed; the accuracy test of the surrogate
runs once a trained network is installed.

## Acknowledgments

This repository was set up using the [SSC Cookiecutter for Python Packages](https://github.com/ssciwr/cookiecutter-python-package).
