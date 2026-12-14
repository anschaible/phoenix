"""
Circular velocity, angular frequency, epicyclic frequencies and guiding radius of an
axisymmetric potential, by automatic differentiation of the potential (following Binney &
Tremaine, Galactic Dynamics, Sec. 3.2.3):

    v_c^2 = R dPhi/dR,   Omega = v_c / R,   kappa^2 = R dOmega^2/dR + 4 Omega^2,
    nu^2 = d^2Phi/dz^2 at z = 0,   R_c(L_z): R_c v_c(R_c) = L_z.

Every function takes a potential `Phi_xyz(x, y, z, *theta)` and its parameters `theta`, and
evaluates it at y = 0, so the potential must be axisymmetric and symmetric about its midplane.
The scalar cores `_*_scalar` take one radius; the public functions vmap them over arrays.
Units: R in kpc, velocities in km/s, frequencies in km/s/kpc, L_z in kpc km/s.
"""
from typing import Callable
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Float

# ---------- axisymmetric Phi(R,z) wrapper ----------
def Phi_Rz_from_xyz(Phi_xyz: Callable, R: ArrayLike, z: ArrayLike, *theta: ArrayLike) -> Float[Array, "..."]:
    """
    Wrapper to evaluate an axisymmetric potential Phi(R,z) from a 3D potential Phi(x,y,z).

    Parameters
    ----------
    Phi_xyz : Callable
        Gravitational potential function ``Phi(x, y, z, *theta)``
    R : float or array
        Cylindrical radius  
    z : float or array
        Vertical height
    theta : tuple of float or array
        Additional parameters for the potential

    Returns
    -------
    Phi_Rz : float or array
        Potential evaluated at (R, z)
    """
    R, z = jnp.asarray(R), jnp.asarray(z)
    theta = tuple(jnp.asarray(t) for t in theta)
    return Phi_xyz(R, 0.0, z, *theta)

# ---------- scalar cores (R is scalar) ----------
def _vcirc_scalar(Phi_xyz: Callable, R: Float[Array, ""], *theta: Array) -> Float[Array, ""]:
    """
    Circular velocity vc at radius R (scalar core).
    
    Parameters
    ----------
    Phi_xyz : Callable
        Gravitational potential function ``Phi(x, y, z, *theta)``
    R : float
        Cylindrical radius
    theta : tuple of float
        Additional parameters for the potential
        
    Returns
    -------
    vcirc : float
        Circular velocity at radius R
    """
    dPhi_dR = jax.grad(lambda Rp: Phi_Rz_from_xyz(Phi_xyz, Rp, 0.0, *theta))(R)
    vc2 = jnp.clip(R, 1e-12) * dPhi_dR
    return jnp.sqrt(jnp.clip(vc2, 1e-20))

def _Omega_scalar(Phi_xyz: Callable, R: Float[Array, ""], *theta: Array) -> Float[Array, ""]:
    """
    Circular frequency Omega at radius R (scalar core).

    Parameters
    ----------
    Phi_xyz : Callable
        Gravitational potential function ``Phi(x, y, z, *theta)``
    R : float
        Cylindrical radius
    theta : tuple of float
        Additional parameters for the potential
        
    Returns
    -------
    Omega : float
        Circular frequency at radius R
    """
    return _vcirc_scalar(Phi_xyz, R, *theta) / jnp.clip(R, 1e-12)

def _kappa_scalar(Phi_xyz: Callable, R: Float[Array, ""], *theta: Array) -> Float[Array, ""]:
    """
    Radial epicyclic frequency kappa at radius R (scalar core).
    
    Parameters
    ----------
    Phi_xyz : Callable
        Gravitational potential function ``Phi(x, y, z, *theta)``
    R : float
        Cylindrical radius
    theta : tuple of float  
        Additional parameters for the potential
    
    Returns
    -------
    kappa : float
        Radial epicyclic frequency at radius R
    """
    Omega2 = lambda Rp: _Omega_scalar(Phi_xyz, Rp, *theta) ** 2
    dOm2_dR = jax.grad(Omega2)(R)
    om = _Omega_scalar(Phi_xyz, R, *theta)
    kap2 = jnp.clip(R, 1e-12) * dOm2_dR + 4.0 * om * om
    return jnp.sqrt(jnp.clip(kap2, 1e-20))

def _nu_scalar(Phi_xyz: Callable, R: Float[Array, ""], *theta: Array) -> Float[Array, ""]:
    """
    Vertical epicyclic frequency nu at radius R (scalar core).
    
    Parameters
    ----------
    Phi_xyz : Callable
        Gravitational potential function ``Phi(x, y, z, *theta)``
    R : float
        Cylindrical radius
    theta : tuple of float
        Additional parameters for the potential
    
    Returns
    -------
    nu : float
        Vertical epicyclic frequency at radius R
    """
    dPhi_dz  = jax.grad(lambda z: Phi_Rz_from_xyz(Phi_xyz, R, z, *theta))
    d2Phi_dz2 = jax.grad(dPhi_dz)(jnp.asarray(0.0))
    return jnp.sqrt(jnp.clip(d2Phi_dz2, 1e-20))

# ---------- public, vectorized wrappers ----------
def vcirc(Phi_xyz: Callable, R: ArrayLike, *theta: ArrayLike) -> Float[Array, "..."]:
    """
    Circular velocity vc at radius R.

    Parameters
    ----------
    Phi_xyz : Callable
        Gravitational potential function ``Phi(x, y, z, *theta)``
    R : float or array
        Cylindrical radius
    theta : tuple of float or array
        Additional parameters for the potential 
    
    Returns
    -------
    vcirc : float or array
        Circular velocity at radius R
    """
    R = jnp.asarray(R); theta = tuple(jnp.asarray(t) for t in theta)
    f = lambda r: _vcirc_scalar(Phi_xyz, r, *theta)
    return jax.vmap(f)(R) if R.ndim else f(R)

def Omega(Phi_xyz: Callable, R: ArrayLike, *theta: ArrayLike) -> Float[Array, "..."]:
    """
    Circular frequency Omega at radius R.

    Parameters
    ----------
    Phi_xyz : Callable
        Gravitational potential function ``Phi(x, y, z, *theta)``
    R : float or array
        Cylindrical radius 
    theta : tuple of float or array
        Additional parameters for the potential
        
    Returns
    -------
    Omega : float or array
        Circular frequency at radius R
    """
    R = jnp.asarray(R); theta = tuple(jnp.asarray(t) for t in theta)
    f = lambda r: _Omega_scalar(Phi_xyz, r, *theta)
    return jax.vmap(f)(R) if R.ndim else f(R)

def kappa(Phi_xyz: Callable, R: ArrayLike, *theta: ArrayLike) -> Float[Array, "..."]:
    """
    Radial epicyclic frequency kappa at radius R.

    Parameters
    ----------
    Phi_xyz : Callable
        Gravitational potential function ``Phi(x, y, z, *theta)``
    R : float or array
        Cylindrical radius
    theta : tuple of float or array
        Additional parameters for the potential
        
    Returns
    -------
    kappa : float or array
        Radial epicyclic frequency at radius R
    """
    R = jnp.asarray(R); theta = tuple(jnp.asarray(t) for t in theta)
    f = lambda r: _kappa_scalar(Phi_xyz, r, *theta)
    return jax.vmap(f)(R) if R.ndim else f(R)

def nu(Phi_xyz: Callable, R: ArrayLike, *theta: ArrayLike) -> Float[Array, "..."]:
    """
    Vertical epicyclic frequency nu at radius R.

    Parameters
    ----------
    Phi_xyz : Callable
        Gravitational potential function ``Phi(x, y, z, *theta)``
    R : float or array
        Cylindrical radius
    theta : tuple of float or array
        Additional parameters for the potential 

    Returns
    -------
    nu : float or array
        Vertical epicyclic frequency at radius R
    """
    R = jnp.asarray(R); theta = tuple(jnp.asarray(t) for t in theta)
    f = lambda r: _nu_scalar(Phi_xyz, r, *theta)
    return jax.vmap(f)(R) if R.ndim else f(R)

# ---------- Newton solve for Rc(Lz) ----------
def _Rc_scalar(Phi_xyz: Callable, Lz: Float[Array, ""], R_init: Float[Array, ""], *theta: Array) -> Float[Array, ""]:
    """
    Guiding center radius for one Lz (scalar core of `Rc_from_Lz`): 30 damped Newton steps on
    R * vc(R) = Lz, starting from R_init.

    The potential parameters `theta` are scalars here, so the function can be vmapped over
    Lz and theta together when every point has its own potential.
    """
    R0 = jnp.clip(R_init, 1e-2)
    g = jax.value_and_grad(lambda Rs: Rs * _vcirc_scalar(Phi_xyz, Rs, *theta) - Lz)

    def body(_, R):
        """One damped Newton step: 70% of the step to the clipped Newton update."""
        gR, dgR = g(R)
        Rn = jnp.clip(R - gR / jnp.clip(dgR, 1e-12), 1e-3, 1e3 * jnp.maximum(1.0, R0))
        return 0.7 * Rn + 0.3 * R

    return jax.lax.fori_loop(0, 30, body, R0)


def Rc_from_Lz(Phi_xyz: Callable, Lz: ArrayLike, R_init: ArrayLike, *theta: ArrayLike) -> Float[Array, "..."]:
    """
    The guiding center radius Rc corresponding to angular momentum Lz, the radius of the
    circular orbit with Rc * vc(Rc) = Lz (30 damped Newton steps, see `_Rc_scalar`).

    Parameters
    ----------
    Phi_xyz : Callable
        Gravitational potential function ``Phi(x, y, z, *theta)``
    Lz : float or array
        Angular momentum along z (kpc km/s), positive
    R_init : float or array
        Initial guess for Rc (kpc); broadcast against Lz
    theta : tuple of float or array
        Additional parameters for the potential

    Returns
    -------
    Rc : float or array
        Guiding center radius corresponding to Lz (kpc), with the broadcast shape of Lz and
        R_init
    """
    Lz = jnp.asarray(Lz); R_init = jnp.asarray(R_init)
    theta = tuple(jnp.asarray(t) for t in theta)

    # Broadcast to common shape, then flatten to (N,) so vmap always sees axis 0
    shape = jnp.broadcast_shapes(Lz.shape, R_init.shape)
    Lz_b = jnp.broadcast_to(Lz, shape).ravel()
    R_b = jnp.broadcast_to(R_init, shape).ravel()

    R_sol = jax.vmap(lambda L, R: _Rc_scalar(Phi_xyz, L, R, *theta))(Lz_b, R_b)
    return R_sol.reshape(shape)                       # back to original broadcast shape
