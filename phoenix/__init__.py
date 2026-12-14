"""
Phoenix: PHase-space Optimization and EstimatioN In JAX.

Dynamical models of disk galaxies from action-based distribution functions, mapped to phase
space by a neural-network surrogate of the torus map, and fitted to kinematic maps by gradient
descent. Subpackages:

- `phoenix.potentials`: the galaxy potential (NFW halo + Miyamoto-Nagai disk + Isochrone bulge).
- `phoenix.distribution_functions`: quasi-isothermal disk and double-power-law spheroid DFs,
  epicyclic frequencies and importance sampling.
- `phoenix.surrogate`: the network (J, theta, potential) -> (x, v), its training data, training
  and validation against Agama.
- `phoenix.optimization`: observables (mass, v_los and sigma maps), the Poisson self-consistency
  penalty, fits and variational inference.
"""
from importlib import metadata

__version__ = metadata.version(__package__)
del metadata
