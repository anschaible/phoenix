"""
The double-power-law distribution function of the bulge and an importance-sampling proposal
exactly proportional to it.

The DF is Agama's DoublePowerLaw with unit action coefficients, a function of the total action
J_R + J_z + |J_phi| alone; it does not depend on the potential. Its amplitude follows from the
bulge mass (`double_power_law_N0`), so its free parameters are J0_spheroid, Gamma_spheroid,
Beta_spheroid and eta_spheroid.
"""
import jax
import jax.numpy as jnp
from jax.scipy.special import betaln
from jax.typing import ArrayLike
from jaxtyping import Array, Float
from typing import Dict, Callable

from phoenix.distribution_functions.sampling import exponential_proposal

# ==============================================================================
# SPHEROID / HALO DISTRIBUTION FUNCTIONS
# ==============================================================================
@jax.jit
def double_power_law_N0(params: Dict, mass: ArrayLike) -> Float[Array, "..."]:
    """
    Normalisation N0 of the double power law with total mass `mass`.

    The transformation to action-angle coordinates is canonical and each angle ranges over
    2 pi, so the mass is (2 pi)^3 times the integral of f over J_R, J_z >= 0 and all J_phi:

        M = N0 / eta * B((3 - Gamma) / eta, (Beta - 3) / eta),

    with B the Euler beta function. It does not depend on the potential and, owing to the
    prefactor (2 pi J0)^-3 of f, not on J0 either. It is finite only for Gamma < 3 < Beta.
    The two shapes are floored at 0.02, as in `double_power_law_proposal`, so N0 stays finite
    and positive outside that range (e.g. at the first step of a fit started outside the
    parameter bounds); there f does not integrate to `mass`. The default bounds
    (`pipeline.DEFAULT_PARAM_BOUNDS`) keep both shapes at 0.04 or above.

    Parameters
    ----------
    params : dict
        Double power law parameters (same dictionary as for ``f_double_power_law``).
    mass : ArrayLike
        Total mass of the component.

    Returns
    -------
    N0 : ArrayLike
        The amplitude N0 of ``f_double_power_law``.
    """
    eta = params.get("eta_spheroid", 1.0)
    a = jnp.maximum((3.0 - params["Gamma_spheroid"]) / eta, 0.02)
    b = jnp.maximum((params["Beta_spheroid"] - 3.0) / eta, 0.02)
    return eta * mass * jnp.exp(-betaln(a, b))


@jax.jit
def f_double_power_law(Jr: ArrayLike, Jz: ArrayLike, Jphi: ArrayLike, params: Dict,
                       mass: ArrayLike) -> Float[Array, "..."]:
    """
    Double power-law distribution function in action space (Agama standard), normalised to
    the total mass `mass`. Used for spheroidal components like dark matter halos or stellar bulges.

    Parameters
    ----------
    Jr, Jz, Jphi : ArrayLike
        The orbital actions (Radial, Vertical, Azimuthal), in kpc km/s.
    params : dict
        Dictionary of physical parameters. Must contain:
        - 'J0_spheroid': Transition action scale (kpc km/s)
        - 'Gamma_spheroid': Inner logarithmic slope (< 3)
        - 'Beta_spheroid': Outer logarithmic slope (> 3)
        - 'eta_spheroid' (optional): Sharpness of the transition (default: 1.0)
    mass : ArrayLike
        Total mass of the component, (2 pi)^3 times the integral of f over the actions
        (e.g. M_bulge of the potential). It sets the amplitude N0 (``double_power_law_N0``).

    Returns
    -------
    f_J : ArrayLike
        The phase-space density at the given actions.
    """
    Jr, Jz, Jphi = jnp.asarray(Jr), jnp.asarray(Jz), jnp.asarray(Jphi)

    J0 = params["J0_spheroid"]
    Gamma = params["Gamma_spheroid"]
    Beta = params["Beta_spheroid"]
    eta = params.get("eta_spheroid", 1.0)

    # Total action, the argument of both power laws (Agama's h(J) = g(J) with unit coefficients)
    Jtot = Jr + Jz + jnp.abs(Jphi)

    # Agama mathematical formulation, with N0 set by the mass
    factor = double_power_law_N0(params, mass) / ((2.0 * jnp.pi * J0)**3)
    inner = (1.0 + (J0 / Jtot)**eta)**(Gamma / eta)
    outer = (1.0 + (Jtot / J0)**eta)**(-Beta / eta)

    return factor * inner * outer


# ==============================================================================
# IMPORTANCE SAMPLING PROPOSAL FOR THE DOUBLE POWER LAW
# ==============================================================================
def double_power_law_proposal(params: Dict, x_min: float = 1e-6, x_max: float = 1e8) -> Callable:
    """
    Importance-sampling proposal that is exactly proportional to the double power law.

    The DF depends on the actions only through Jtot = J_R + J_z + |J_phi|. The candidates
    have J_phi >= 0, and in that octant the surface Jtot = const has area Jtot^2 / 2, so
    Jtot is distributed as Jtot^2 f(Jtot). With x = Jtot / J0 this is

        Jtot^2 f  ∝  x^(2 - Gamma) * (1 + x^eta)^((Gamma - Beta) / eta),

    the density of x when x^eta follows a beta-prime distribution with shapes
    a = (3 - Gamma) / eta and b = (Beta - 3) / eta. The proposal draws x that way and splits
    Jtot uniformly over the three actions (a flat Dirichlet), so f/q is the same for every
    candidate. Independent exponentials in the actions have a lighter tail than the DF's
    power law, which makes the variance of the weights infinite.

    The shapes are positive only for Gamma < 3 < Beta, where the DF has finite mass. Outside
    that range (e.g. at the first step of a fit started outside the parameter bounds) the
    proposal falls back to independent exponentials with mean J0 / 2 per action.

    The proposal is a fixed reference density: ``params`` enter through ``stop_gradient``,
    so gradients of the weights with respect to the DF parameters come only from the DF.
    In a fit, build it once (or every few hundred steps) rather than from the current
    parameters at every step: for a fixed key its tail candidates move strongly with Beta
    and Gamma (the shapes enter the gamma draws), and that movement is invisible to the
    gradient. The fit functions in ``optimization.pipeline`` hold the proposals fixed by
    default (``fit(proposal_refresh=None)``).

    Parameters
    ----------
    params : dict
        Double power law parameters (same dictionary as for ``f_double_power_law``).
    x_min, x_max : float, optional
        Range of Jtot / J0 drawn. Draws outside it are moved to the nearest end, which keeps
        f finite in float32 for steep cusps and very heavy tails. Because f/q is constant,
        the moved candidates still carry the right total weight; they are only placed at
        Jtot = x_min * J0 (or x_max * J0, far outside the surrogate's action range).

    Returns
    -------
    proposal : Callable
        Function (key, n) -> (candidates (n, 3) as (Jr, Jz, Jphi), log_q (n,)).
        Only J_phi >= 0 is proposed.
    """
    params = {k: jax.lax.stop_gradient(jnp.asarray(v)) for k, v in params.items()}
    J0 = params["J0_spheroid"]
    eta = params.get("eta_spheroid", jnp.asarray(1.0))
    a_raw = (3.0 - params["Gamma_spheroid"]) / eta
    b_raw = (params["Beta_spheroid"] - 3.0) / eta
    finite_mass = (a_raw > 0.02) & (b_raw > 0.02)
    # Clamped so the unused branch stays finite when the fallback is selected
    a, b = jnp.maximum(a_raw, 0.02), jnp.maximum(b_raw, 0.02)

    def sample(key: jax.Array, n: int):
        """n candidate actions (J_R, J_z, J_phi >= 0), shape (n, 3), and their log proposal density."""
        k_a, k_b, k_u, k_exp = jax.random.split(key, 4)
        # log of a beta-prime variate G_a / G_b; log-gamma draws stay accurate for small shapes
        log_y = jax.random.loggamma(k_a, a, shape=(n,)) - jax.random.loggamma(k_b, b, shape=(n,))
        log_x = jnp.clip(log_y / eta, jnp.log(x_min), jnp.log(x_max))
        Jtot = J0 * jnp.exp(log_x)
        J = Jtot[:, None] * jax.random.dirichlet(k_u, jnp.ones(3), shape=(n,))

        # Density of x, then of Jtot = J0 * x, then q(J) = 2 p(Jtot) / Jtot^2 on the octant
        # (the flat Dirichlet has density 2 on the simplex, and dJ^3 = Jtot^2 dJtot dsimplex).
        log_p_x = (jnp.log(eta) + (eta * a - 1.0) * log_x
                   - (a + b) * jax.nn.softplus(eta * log_x) - betaln(a, b))
        log_q = jnp.log(2.0) + log_p_x - jnp.log(J0) - 2.0 * jnp.log(Jtot)

        # Fallback without finite mass: exponentials with mean J0 / 2 per action
        J_exp, log_q_exp = exponential_proposal((0.5 * J0,) * 3)(k_exp, n)

        return jnp.where(finite_mass, J, J_exp), jnp.where(finite_mass, log_q, log_q_exp)

    return sample