"""
The combined galaxy potential used throughout Phoenix: an NFW halo + a
Miyamoto-Nagai disk + an Isochrone bulge, the potential the surrogate is trained in.

It is defined once here and imported wherever it is needed (DF evaluation, the
surrogate, the Poisson penalty, the optimization pipeline).

The seven parameters, in the order used everywhere (`POTENTIAL_PARAM_NAMES`):

- `M_halo`, `a_halo`: NFW mass parameter and scale radius. As in Agama,
  Phi = -G M_halo ln(1 + r/a_halo) / r, so `M_halo` = 4 pi rho_s a_halo^3 is the NFW
  scale mass, not a virial mass: M_200 = M_halo [ln(1 + c) - c / (1 + c)] with
  c = r_200 / a_halo (about 1.5 M_halo for c = 10).
- `M_disk`, `a_disk`, `b_disk`: Miyamoto-Nagai mass, radial and vertical scale.
- `M_bulge`, `a_bulge`: Isochrone mass and scale radius.

Masses in Msun, lengths in kpc.
"""
import jax.numpy as jnp

from phoenix.potentials.potentials import (
    nfw_potential,
    isochrone_potential,
    miyamoto_nagai_potential,
)

POTENTIAL_PARAM_NAMES = ("M_halo", "a_halo", "M_disk", "a_disk", "b_disk", "M_bulge", "a_bulge")

# The surrogate takes the potential as a 7-vector with the masses in units of 1e11 Msun.
NETWORK_INPUT_SCALE = (1e11, 1.0, 1e11, 1.0, 1.0, 1e11, 1.0)


def total_potential_raw(x, y, z, M_halo, a_halo, M_disk, a_disk, b_disk, M_bulge, a_bulge):
    """Combined NFW halo + Miyamoto-Nagai disk + Isochrone bulge potential, in (km/s)^2, at
    positions (x, y, z) in kpc.

    Parameters are passed positionally (not via a dict) so this can be handed
    directly to routines that call ``potential_fn(x, y, z, *params)``.
    """
    return (nfw_potential(x, y, z, M_halo, a_halo) +
            miyamoto_nagai_potential(x, y, z, M_disk, a_disk, b_disk) +
            isochrone_potential(x, y, z, M_bulge, a_bulge))


def baryonic_potential_raw(x, y, z, M_halo, a_halo, M_disk, a_disk, b_disk, M_bulge, a_bulge):
    """The disk + bulge (baryonic) part of the combined potential only, with the same
    positional signature as `total_potential_raw` so it is a drop-in for
    `compute_poisson_penalty`.

    This is the correct potential for the Poisson self-consistency check. The tracer
    population sampled from the disk and bulge DFs carries a total mass of
    M_disk + M_bulge, so its density can only ever match the density sourcing the
    *baryonic* components. Comparing it against the total potential additionally
    demands that it reproduce the dark halo's density -- and the halo dominates the
    mass budget (e.g. M_halo = 1e12 against 6e10 in tracers), so that comparison can
    never be satisfied and biases the penalty even at the true parameters.

    `M_halo` and `a_halo` are accepted but unused, to keep the signature identical.
    """
    return (miyamoto_nagai_potential(x, y, z, M_disk, a_disk, b_disk) +
            isochrone_potential(x, y, z, M_bulge, a_bulge))


def pot_params_to_tuple(pot_params: dict) -> tuple:
    """The potential parameter dict as a tuple in `POTENTIAL_PARAM_NAMES` order."""
    return tuple(pot_params[k] for k in POTENTIAL_PARAM_NAMES)


def galaxy_potential(pot_params: dict):
    """The galaxy's potential Phi(x, y, z) for a dict of potential parameters."""
    params = pot_params_to_tuple(pot_params)

    def total_potential(x, y, z):
        """Phi in (km/s)^2 at (x, y, z) in kpc."""
        return total_potential_raw(x, y, z, *params)
    return total_potential


def network_potential_vector(pot_params: dict):
    """The potential as the surrogate takes it: the 7 parameters, masses in 1e11 Msun."""
    return jnp.stack([jnp.asarray(pot_params[k]) / s
                      for k, s in zip(POTENTIAL_PARAM_NAMES, NETWORK_INPUT_SCALE)])
