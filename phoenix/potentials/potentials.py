"""
Analytic gravitational potentials Phi(x, y, z), as defined in Agama's reference
(https://github.com/GalacticDynamics-Oxford/Agama/blob/master/doc/reference.pdf).

Units: positions and scale lengths in kpc, masses in Msun, velocities in km/s, so Phi is in
(km/s)^2 with G = `phoenix.constants.G`. The galaxy model uses `nfw_potential`,
`miyamoto_nagai_potential` and `isochrone_potential` (combined in
`phoenix.potentials.combined`); the other profiles serve tests.
"""
import jax
import jax.numpy as jnp

from phoenix.constants import G


@jax.jit
def plummer_potential(x, y, z, M, a):
    """
    Plummer potential in 3D, Phi = -G M / sqrt(r^2 + a^2).

    Parameters
    ----------
    x, y, z : float or array
        Cartesian coordinates (kpc)
    M : float
        Mass (Msun)
    a : float
        Scale radius (kpc)

    Returns
    -------
    Phi : float or array
        Gravitational potential at (x, y, z), in (km/s)^2
    """
    r2 = x**2 + y**2 + z**2
    return -G * M / jnp.sqrt(a**2 + r2)

@jax.jit
def isochrone_potential(x, y, z, M, a):
    """
    Isochrone potential in 3D, Phi = -G M / (a + sqrt(r^2 + a^2)).

    Parameters
    ----------
    x, y, z : float or array
        Cartesian coordinates (kpc)
    M : float
        Mass (Msun)
    a : float
        Scale radius (kpc)

    Returns
    -------
    Phi : float or array
        Gravitational potential at (x, y, z), in (km/s)^2
    """
    r2 = x**2 + y**2 + z**2
    return -G * M / (a + jnp.sqrt(r2 + a**2))

@jax.jit
def nfw_potential(x, y, z, M, a):
    """
    Navarro-Frenk-White potential in 3D, Phi = -G M ln(1 + r/a) / r.

    Parameters
    ----------
    x, y, z : float or array
        Cartesian coordinates (kpc)
    M : float
        Mass parameter (Msun), see the notes
    a : float
        Scale radius (kpc)

    Returns
    -------
    Phi : float or array
        Gravitational potential at (x, y, z), in (km/s)^2

    Notes
    -----
    M is the NFW mass parameter 4 pi rho_s a^3 (Agama's convention), not a virial mass.
    The potential is evaluated as -G M / a * ln(1 + s) / s with s = r / a, and for s < 1e-2
    with the Taylor series of ln(1 + s) / s. The closed form loses its precision there in
    float32, and its derivative (the force, which autodiff takes from it) is a difference of
    two nearly equal terms: at r = 1 pc it came out ~6 times too large.
    """
    r = jnp.sqrt(x**2 + y**2 + z**2 + 1e-30)   # finite gradient at the origin
    s = r / a
    small = s < 1e-2
    s_big = jnp.where(small, 1e-2, s)          # keeps the unused branch finite
    closed = jnp.log1p(s_big) / s_big
    series = 1.0 - s / 2.0 + s**2 / 3.0 - s**3 / 4.0 + s**4 / 5.0
    return -G * M / a * jnp.where(small, series, closed)

@jax.jit
def miyamoto_nagai_potential(x, y, z, M, a, b):
    """
    Miyamoto-Nagai potential in 3D, Phi = -G M / sqrt(R^2 + (a + sqrt(z^2 + b^2))^2).

    Parameters
    ----------
    x, y, z : float or array
        Cartesian coordinates (kpc)
    M : float
        Mass (Msun)
    a : float
        Radial scale length (kpc)
    b : float
        Vertical scale height (kpc)

    Returns
    -------
    Phi : float or array
        Gravitational potential at (x, y, z), in (km/s)^2
    """
    R2 = x**2 + y**2
    B = jnp.sqrt(z**2 + b**2)
    denom = jnp.sqrt(R2 + (a + B)**2)
    return -G * M / denom

@jax.jit
def logarithmic_potential(x, y, z, v0, rcore, p, q):
    """
    Logarithmic potential in 3D with axis ratios,
    Phi = v0^2 / 2 ln(rcore^2 + x^2 + (y/p)^2 + (z/q)^2).

    Parameters
    ----------
    x, y, z : float or array
        Cartesian coordinates (kpc)
    v0 : float
        Asymptotic circular velocity (km/s)
    rcore : float
        Core radius (kpc)
    p : float
        Axis ratio (y-axis)
    q : float
        Axis ratio (z-axis)

    Returns
    -------
    Phi : float or array
        Gravitational potential at (x, y, z), in (km/s)^2
    """
    rtilde2 = x**2 + (y / p)**2 + (z / q)**2
    return 0.5 * v0**2 * jnp.log(rcore**2 + rtilde2)


@jax.jit
def harmonic_potential(x, y, z, Omega, p, q):
    """
    Harmonic potential in 3D with axis ratios, Phi = Omega^2 / 2 (x^2 + (y/p)^2 + (z/q)^2).

    Parameters
    ----------
    x, y, z : float or array
        Cartesian coordinates (kpc)
    Omega : float
        Oscillation frequency along x (km/s/kpc)
    p : float
        Axis ratio (y-axis)
    q : float
        Axis ratio (z-axis)

    Returns
    -------
    Phi : float or array
        Gravitational potential at (x, y, z), in (km/s)^2
    """
    rtilde2 = x**2 + (y / p)**2 + (z / q)**2
    return 0.5 * Omega**2 * rtilde2
