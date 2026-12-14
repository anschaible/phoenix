"""
The quasi-isothermal distribution function (qDF) of the disk (Binney & McMillan 2011) and its
importance-sampling proposal.

The qDF is a function of the actions (J_R, J_z, J_phi) in kpc km/s. It depends on the potential
through the guiding radius R_c(|J_phi|) and the epicyclic frequencies there
(`phoenix.distribution_functions.frequencies`), and is normalised to the disk mass, so it has
five free parameters (`DISK_DF_PARAMS`): the scale length of the surface density, the scale
lengths of the radial and vertical dispersions, and the two dispersions at R0.
"""
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Float
from typing import Dict, Callable
import functools
from jax.scipy.stats import gamma as gamma_dist

from phoenix.distribution_functions.frequencies import Omega, kappa, nu, Rc_from_Lz, vcirc

# ==============================================================================
# PARAMETERS AND FIXED QUANTITIES OF THE DISK DF
# ==============================================================================
# The qDF has five free parameters. The rest of Binney & McMillan's parametrisation is
# derived or fixed:
# - Sigma0, the amplitude of the surface density, follows from the disk mass (`Sigma_exp`);
# - R0 is the reference radius at which the dispersion amplitudes sigmaR0_R0 and sigmaz0_R0
#   are quoted. It only enters as sigma0 * exp(R0 / Rsigma), so moving it rescales them;
# - L0 sets the share of counter-rotating orbits, which live at |J_phi| <~ L0 in the very
#   centre (0.09% of the disk mass of the README's galaxy);
# - RC_INIT is the starting radius of the Newton solve for R_c(|J_phi|).
DISK_DF_PARAMS = ("Rd", "RsigR", "RsigZ", "sigmaR0_R0", "sigmaz0_R0")
R0 = 8.0        # kpc
L0 = 10.0       # kpc km/s
RC_INIT = 8.0   # kpc


def _check_disk_df_params(params: Dict) -> None:
    """The disk DF takes exactly the parameters of DISK_DF_PARAMS."""
    if set(params) != set(DISK_DF_PARAMS):
        raise ValueError(
            f"The disk DF takes the parameters {DISK_DF_PARAMS}, got {tuple(params)}. "
            "Sigma0 follows from the disk mass, and R0, L0 and the start of the R_c solve are "
            "fixed (disk.R0, disk.L0, disk.RC_INIT).")


# ==============================================================================
# DISK RADIAL PROFILES
# ==============================================================================
@jax.jit
def Sigma_exp(Rc: ArrayLike, Rd: ArrayLike, mass: ArrayLike) -> Float[Array, "..."]:
    """Exponential surface density of a disk of mass `mass`, Sigma(Rc) = mass / (2 pi Rd^2)
    * exp(-Rc/Rd), in Msun / kpc^2 for Rc, Rd in kpc and mass in Msun; its value at R0 is
    Sigma0 = mass * exp(-R0/Rd) / (2 pi Rd^2)."""
    Rc, Rd, mass = map(jnp.asarray, (Rc, Rd, mass))
    Rd = jnp.clip(Rd, 1e-12)
    return mass / (2.0 * jnp.pi * Rd**2) * jnp.exp(-Rc / Rd)

@jax.jit
def sigmaR_of_Rc(Rc: ArrayLike, RsigR: ArrayLike, sigmaR0_R0: ArrayLike) -> Float[Array, "..."]:
    """Radial velocity dispersion profile sigmaR(Rc) = sigmaR0_R0 * exp((R0-Rc)/RsigR) in km/s,
    with sigmaR0_R0 its value at the reference radius R0; floored at 1e-3 km/s."""
    Rc, RsigR, sigmaR0_R0 = map(jnp.asarray, (Rc, RsigR, sigmaR0_R0))
    sigmaR_val = sigmaR0_R0 * jnp.exp((R0 - Rc) / jnp.clip(RsigR, 1e-3))
    return jnp.clip(sigmaR_val, 1e-3)

@jax.jit
def sigmaz_of_Rc(Rc: ArrayLike, RsigZ: ArrayLike, sigmaz0_R0: ArrayLike) -> Float[Array, "..."]:
    """Vertical velocity dispersion profile sigmaz(Rc) = sigmaz0_R0 * exp((R0-Rc)/RsigZ) in km/s,
    with sigmaz0_R0 its value at the reference radius R0; floored at 1e-3 km/s."""
    Rc, RsigZ, sigmaz0_R0 = map(jnp.asarray, (Rc, RsigZ, sigmaz0_R0))
    sigmaz_val = sigmaz0_R0 * jnp.exp((R0 - Rc) / jnp.clip(RsigZ, 1e-3))
    return jnp.clip(sigmaz_val, 1e-3)

@jax.jit
def sigma_age(sigma_ref: ArrayLike, tau: ArrayLike, tau1: ArrayLike, taum: ArrayLike, beta: ArrayLike) -> Float[Array, "..."]:
    """Age-velocity dispersion relation sigma(tau) = sigma_ref * ((tau + tau1) / (taum + tau1))**beta
    of stars of age tau, with sigma_ref the dispersion at the age taum; not used by the
    single-population qDF of the pipeline."""
    sigma_ref, tau, tau1, taum, beta = map(jnp.asarray, (sigma_ref, tau, tau1, taum, beta))
    return sigma_ref * ((tau + tau1) / jnp.clip(taum + tau1, 1e-5))**beta


# ==============================================================================
# DISK DISTRIBUTION FUNCTIONS (qDF)
# ==============================================================================
@functools.partial(jax.jit, static_argnums=(3,))
def quasi_isothermal_df(
    JR: ArrayLike, Jz: ArrayLike, Jphi: ArrayLike,
    Phi_xyz: Callable, *theta: ArrayLike,
    Rd: ArrayLike, RsigR: ArrayLike, RsigZ: ArrayLike,
    sigmaR0_R0: ArrayLike, sigmaz0_R0: ArrayLike,
    mass: ArrayLike,
) -> Float[Array, "..."]:
    """
    Quasi-isothermal distribution function in action space (Binney & McMillan 2011),
    normalised to the disk mass `mass`:

        f = Omega Sigma nu / (2 pi^2 sigma_R^2 sigma_z^2 kappa) exp(-kappa J_R / sigma_R^2)
            exp(-nu J_z / sigma_z^2) (1 + tanh(J_phi / L0)) / 2,

    with every quantity taken at the guiding radius R_c(|J_phi|) and the frequencies
    computed from the potential. Its guiding centres carry the surface density
    Sigma(R_c) = mass / (2 pi Rd^2) exp(-R_c / Rd), so (2 pi)^3 times the integral of f
    over the actions is `mass`. The dispersions are quoted at the reference radius R0, and
    L0 is fixed (module constants).
    """
    JR, Jz, Jphi = jnp.asarray(JR), jnp.asarray(Jz), jnp.asarray(Jphi)
    Rd, RsigR, RsigZ = jnp.asarray(Rd), jnp.asarray(RsigR), jnp.asarray(RsigZ)
    sigmaR0_R0, sigmaz0_R0 = jnp.asarray(sigmaR0_R0), jnp.asarray(sigmaz0_R0)
    mass = jnp.asarray(mass)
    theta = tuple(jnp.asarray(t) for t in theta)

    # Guiding radius of |J_phi|: retrograde orbits have the guiding radius of their
    # prograde mirror image (their weight is suppressed by the tanh factor below).
    Rc  = Rc_from_Lz(Phi_xyz, jnp.abs(Jphi), RC_INIT, *theta)
    Om  = Omega(Phi_xyz, Rc, *theta)
    kap = kappa(Phi_xyz, Rc, *theta)
    nv  = nu(Phi_xyz, Rc, *theta)

    Sigma = Sigma_exp(Rc, Rd, mass)
    sigR  = sigmaR_of_Rc(Rc, RsigR, sigmaR0_R0)
    sigZ  = sigmaz_of_Rc(Rc, RsigZ, sigmaz0_R0)

    # Binney & McMillan (2011): the vertical factor nu/(2 pi sigz^2) exp(-nu Jz/sigz^2)
    # needs nu to be normalised. Without it the guiding centres follow Sigma/nu, which
    # empties the centre of the disk, instead of Sigma. The factor 1/2 on the rotation term
    # makes it 1 for prograde orbits, so the disk mass is the integral of Sigma (as in Agama).
    pref = (Om * Sigma * nv) / (2.0 * jnp.pi**2 * sigR**2 * sigZ**2 * kap)
    eR   = jnp.exp(- kap * JR / sigR**2)
    eZ   = jnp.exp(- nv  * Jz / sigZ**2)
    # (1 + tanh(J_phi / L0)) / 2, written as a sigmoid
    rot  = jax.nn.sigmoid(2.0 * Jphi / L0)

    return pref * eR * eZ * rot

@functools.partial(jax.jit, static_argnums=(3,))
def f_disc_from_params(Jr: ArrayLike, Jz: ArrayLike, Jphi: ArrayLike, Phi_xyz: Callable, theta: tuple,
                       params: Dict, mass: ArrayLike):
    """
    The quasi-isothermal disk DF (`quasi_isothermal_df`) from a parameter dictionary with
    exactly the five free parameters DISK_DF_PARAMS, normalised to the disk mass `mass`
    (e.g. M_disk of the potential), which sets the amplitude of the surface density.
    """
    _check_disk_df_params(params)
    return quasi_isothermal_df(
        Jr, Jz, Jphi,
        Phi_xyz, *theta,
        Rd=params["Rd"], RsigR=params["RsigR"], RsigZ=params["RsigZ"],
        sigmaR0_R0=params["sigmaR0_R0"], sigmaz0_R0=params["sigmaz0_R0"],
        mass=mass,
    )


# ==============================================================================
# IMPORTANCE SAMPLING PROPOSAL FOR THE qDF
# ==============================================================================
def qdf_proposal(Phi_xyz: Callable, theta: tuple, params: Dict,
                 Lz_shape: float = 2.0, Lz_scale: ArrayLike = None) -> Callable:
    """
    Importance-sampling proposal that follows the conditional structure of the quasi-isothermal DF.

        |Lz|        ~ Gamma(Lz_shape, Lz_scale)
        sign(Lz)    = -1 with probability (1 - tanh(|Lz| / L0)) / 2, else +1
        J_R | Lz    ~ Exponential(mean = sigma_R(Rc)^2 / kappa(Rc))
        J_z | Lz    ~ Exponential(mean = sigma_z(Rc)^2 / nu(Rc))

    with Rc = Rc(|Lz|). The sign is retrograde with the qDF's own probability at that |Lz|, so
    the rotation factor and the exponential factors of the qDF cancel in f/q: the importance
    weights depend only on |Lz| and stay close to uniform (high effective sample size).
    Retrograde orbits are part of the qDF (all at |Lz| <~ L0, in the centre of the disk): they
    carry 0.09% of the disk mass in the README's toy galaxy, 3% for a compact disk (Rd = 0.5
    kpc) in its halo and disk potential without the bulge. A proposal without them leaves them
    out of every map.

    The proposal is a fixed reference density: ``params`` and ``theta`` enter through
    ``stop_gradient``, so gradients of the weights with respect to the DF parameters come only
    from the DF itself. Rebuild the proposal when the parameters change a lot (e.g. every few
    optimisation steps) to keep the sampling efficient.

    Parameters
    ----------
    Phi_xyz : Callable
        Potential function ``Phi(x, y, z, *theta)``.
    theta : tuple
        Additional parameters for the potential.
    params : dict
        qDF parameters (same dictionary as for ``f_disc_from_params``).
    Lz_shape : float, optional
        Shape of the Gamma proposal for Lz. Default 2 (an exponential disk in a flat rotation
        curve has Lz ~ Gamma(2, Rd * vc)).
    Lz_scale : float, optional
        Scale of the Gamma proposal for |Lz|. By default it is set so that the proposal has
        the same mean |Lz| as the DF, using the |Lz| marginal of the qDF (both senses of
        rotation together), 4 pi Omega Sigma / kappa^2 at R_c(|Lz|), on a grid up to
        10 * Rd * vc(R0).

    Returns
    -------
    proposal : Callable
        Function (key, n) -> (candidates (n, 3) as (Jr, Jz, Lz), log_q (n,)).
    """
    _check_disk_df_params(params)
    params = {k: jax.lax.stop_gradient(jnp.asarray(v)) for k, v in params.items()}
    theta = tuple(jax.lax.stop_gradient(jnp.asarray(t)) for t in theta)
    Rd = params["Rd"]

    def action_scales(Lz):
        """Mean J_R and J_z of the qDF at fixed Lz (the exponential scales)."""
        Rc = Rc_from_Lz(Phi_xyz, Lz, RC_INIT, *theta)
        scale_R = sigmaR_of_Rc(Rc, params["RsigR"], params["sigmaR0_R0"]) ** 2 / kappa(Phi_xyz, Rc, *theta)
        scale_z = sigmaz_of_Rc(Rc, params["RsigZ"], params["sigmaz0_R0"]) ** 2 / nu(Phi_xyz, Rc, *theta)
        # sigma(Rc)^2 overflows float32 for far-off parameters (R0 - Rc >~ 40 RsigR), and an
        # infinite scale makes log_q NaN. Any finite scale is a valid proposal.
        return jnp.minimum(scale_R, 1e8), jnp.minimum(scale_z, 1e8)

    if Lz_scale is None:
        # Match the mean |Lz| of the qDF. Its |Lz| marginal, (2 pi)^3 int f dJ_R dJ_z summed
        # over both senses of rotation, is 4 pi Omega Sigma / kappa^2 at R_c(|Lz|): the
        # exponentials integrate to sigma_R^2 / kappa and sigma_z^2 / nu, and the two rotation
        # factors add up to 1. The disk mass cancels in the mean.
        vc0 = vcirc(Phi_xyz, R0, *theta)
        Lz_grid = jnp.linspace(0.0, 10.0 * Rd * vc0, 513)[1:]
        Rc_grid = Rc_from_Lz(Phi_xyz, Lz_grid, RC_INIT, *theta)
        marginal = (Omega(Phi_xyz, Rc_grid, *theta) * Sigma_exp(Rc_grid, Rd, 1.0)
                    / kappa(Phi_xyz, Rc_grid, *theta) ** 2)
        Lz_scale = jnp.sum(marginal * Lz_grid) / jnp.sum(marginal) / Lz_shape
        # A marginal that under- or overflows on the whole grid leaves 0/0. Fall back to an
        # exponential disk in a flat rotation curve, whose mean Lz is 2 * Rd * vc.
        Lz_scale = jnp.where(jnp.isfinite(Lz_scale) & (Lz_scale > 0.0),
                             Lz_scale, 2.0 * Rd * vc0 / Lz_shape)

    def sample(key: jax.Array, n: int):
        """n candidate actions (J_R, J_z, L_z), shape (n, 3), and their log proposal density."""
        # The first three keys are those of split(key, 3), so |Lz|, J_R and J_z are the draws
        # the proposal made before it drew the sense of rotation.
        k_L, k_R, k_z, k_s = jax.random.split(key, 4)
        L = Lz_scale * jax.random.gamma(k_L, Lz_shape, shape=(n,))
        scale_R, scale_z = action_scales(L)

        JR = scale_R * jax.random.exponential(k_R, shape=(n,))
        Jz = scale_z * jax.random.exponential(k_z, shape=(n,))

        # Retrograde with the qDF's probability (1 - tanh(|Lz| / L0)) / 2 = sigmoid(-2 |Lz| / L0)
        retro = jax.random.uniform(k_s, shape=(n,)) < jax.nn.sigmoid(-2.0 * L / L0)
        log_p_sign = jax.nn.log_sigmoid(jnp.where(retro, -2.0, 2.0) * L / L0)

        log_q = (gamma_dist.logpdf(L, Lz_shape, scale=Lz_scale) + log_p_sign
                 - jnp.log(scale_R) - JR / scale_R
                 - jnp.log(scale_z) - Jz / scale_z)
        return jnp.stack([JR, Jz, jnp.where(retro, -L, L)], axis=1), log_q

    return sample
