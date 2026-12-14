"""
Fitting a model galaxy to kinematic maps.

- `observables`: differentiable maps of a model (mass or light per pixel, mean line-of-sight
  velocity, line-of-sight velocity dispersion).
- `poisson_penalty`: the Poisson self-consistency penalty between the tracers' density and the
  density that sources the potential.
- `pipeline`: mock observations and their errors, the loss, gradient-descent fits and
  variational inference of the posterior.
"""
