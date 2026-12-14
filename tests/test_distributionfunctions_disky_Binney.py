"""Tests of the quasi-isothermal disk DF (phoenix.distribution_functions.disk).

The radial profiles, the DF against its analytic form in a harmonic potential, its normalisation
to the disk mass, its parameter checks, jit and gradients, and the retrograde orbits.
"""
import pytest
import numpy as np
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from phoenix.distribution_functions.disk import (
    Sigma_exp,
    sigmaR_of_Rc,
    sigmaz_of_Rc,
    sigma_age,
    f_disc_from_params,
    R0,
    L0,
)

# Disk mass handed to the DF
MASS = 5.0e10

# --- Helpers for Real Physics Testing ---

def harmonic_potential(x, y, z, omega0, nu0):
    """
    Simple Harmonic Oscillator Potential.
    Phi = 0.5 * omega0^2 * R^2 + 0.5 * nu0^2 * z^2
    
    Analytic properties for Phoenix to find:
    - Omega = omega0
    - kappa = 2 * omega0
    - nu    = nu0
    - Rc    = sqrt(Lz / omega0)
    """
    R2 = x**2 + y**2
    return 0.5 * (omega0**2) * R2 + 0.5 * (nu0**2) * z**2

@pytest.fixture
def harmonic_params():
    """
    Parameters for the harmonic potential. 
    We set omega0=1, nu0=1 for simplicity.
    """
    return (1.0, 1.0) # omega0, nu0

@pytest.fixture
def disk_params():
    """Standard Milky Way-ish disk parameters (dispersions quoted at R0 = 8 kpc)."""
    return {
        "Rd": 2.5,
        "RsigR": 4.0,
        "RsigZ": 4.0,
        "sigmaR0_R0": 30.0,
        "sigmaz0_R0": 20.0,
    }

# ==========================================
# 1. Tests for Radial Profiles (Unit Tests)
# ==========================================

def test_Sigma_exp():
    """Test exponential surface density: its amplitude follows from the disk mass."""
    Rd = 2.5

    # Central value and mass: the surface density integrates to the mass
    assert jnp.isclose(Sigma_exp(0.0, Rd, MASS), MASS / (2 * jnp.pi * Rd**2))
    R = np.linspace(0.0, 40 * Rd, 200_001)
    mass = np.trapezoid(2 * np.pi * R * np.asarray(Sigma_exp(R, Rd, MASS), dtype=np.float64), R)
    assert np.isclose(mass, MASS, rtol=1e-5)

    # Check scale length decay
    val_at_scale = Sigma_exp(R0 + Rd, Rd, MASS)
    assert jnp.isclose(val_at_scale, Sigma_exp(R0, Rd, MASS) * jnp.exp(-1.0))

def test_sigma_profiles():
    """Test velocity dispersion profiles."""
    Rsig, sig0 = 4.0, 30.0

    # Normalization at the reference radius R0
    assert jnp.isclose(sigmaR_of_Rc(R0, Rsig, sig0), sig0)
    assert jnp.isclose(sigmaz_of_Rc(R0, Rsig, sig0), sig0)

    # Gradient check: inner galaxy (R < R0) should be hotter
    assert sigmaR_of_Rc(4.0, Rsig, sig0) > sig0
    # Outer galaxy (R > R0) should be cooler
    assert sigmaR_of_Rc(12.0, Rsig, sig0) < sig0

def test_sigma_age():
    """Test the age-velocity dispersion relation (AVR)."""
    # sigma ~ t^beta
    tau = jnp.array([1.0, 8.0]) # 1 Gyr and 8 Gyr
    beta = 0.3
    sig_ref = 20.0
    taum = 8.0 # Reference age
    tau1 = 0.0 # Simplify
    
    vals = sigma_age(sig_ref, tau, tau1, taum, beta)
    
    # Old stars (8 Gyr) should match reference
    assert jnp.isclose(vals[1], sig_ref)
    
    # Young stars (1 Gyr) should be dynamically colder
    assert vals[0] < vals[1]

# ==========================================
# 2. Tests for DF Logic (Integration Tests)
# ==========================================

def test_df_runnable(harmonic_params, disk_params):
    """
    Basic sanity check: does the function run with the REAL Phoenix library
    and return the correct shape?
    """
    Jr = jnp.array([1.0, 2.0, 3.0])
    Jz = jnp.array([1.0, 1.0, 1.0])
    Jphi = jnp.array([10.0, 10.0, 10.0]) # Lz
    
    val = f_disc_from_params(
        Jr, Jz, Jphi, 
        harmonic_potential, harmonic_params, 
        disk_params, MASS
    )
    
    assert val.shape == (3,)
    assert jnp.all(jnp.isfinite(val))
    assert jnp.all(val > 0.0)

def test_df_analytic_harmonic(harmonic_params, disk_params):
    """
    Strict mathematical check using the Harmonic Oscillator.
    We know exactly what Omega, kappa, and Rc should be.
    """
    omega0, nu0 = harmonic_params
    
    # Inputs
    Jphi = 16.0  # Lz
    Jr = 0.0     # Cold orbit
    Jz = 0.0     # Cold orbit
    
    # 1. Calculate EXPECTED Physics for Harmonic Potential
    # For Phi = 0.5*w^2*R^2, Vc = w*R. 
    # Lz = R*Vc = w*R^2 -> R_c = sqrt(Lz/w)
    Rc_expected = jnp.sqrt(Jphi / omega0) # sqrt(16/1) = 4.0
    
    Om_expected = omega0            # 1.0
    kappa_expected = 2.0 * omega0   # 2.0
    nu_expected = nu0               # 1.0
    
    # 2. Calculate EXPECTED Profiles at Rc=4.0
    # Params from fixture: Rd=2.5, Rsig=4.0, dispersions quoted at R0=8.0
    Sigma_expected = MASS / (2 * jnp.pi * disk_params['Rd']**2) * jnp.exp(-Rc_expected / disk_params['Rd'])
    sigR_expected  = disk_params['sigmaR0_R0'] * jnp.exp((R0 - Rc_expected)/disk_params['RsigR'])
    sigZ_expected  = disk_params['sigmaz0_R0'] * jnp.exp((R0 - Rc_expected)/disk_params['RsigZ'])
    
    # 3. Calculate EXPECTED DF
    # prefactor = (Omega * Sigma * nu) / (2 pi^2 sigR^2 sigZ^2 kappa)
    # rot = 0.5 * (1 + tanh(Jphi/L0))
    # exp terms = 1.0 (since Jr=Jz=0)
    
    prefactor = (Om_expected * Sigma_expected * nu_expected) / (
        2 * jnp.pi**2 * sigR_expected**2 * sigZ_expected**2 * kappa_expected
    )
    rot_factor = 0.5 * (1.0 + jnp.tanh(Jphi / L0))
    
    expected_val = prefactor * rot_factor
    
    # 4. Run Actual Function
    calculated_val = f_disc_from_params(
        Jr, Jz, Jphi, 
        harmonic_potential, harmonic_params, 
        disk_params, MASS
    )
    
    # Check with reasonable tolerance
    # This verifies that Phoenix found the correct frequencies AND your DF combined them correctly
    assert jnp.isclose(calculated_val, expected_val, rtol=1e-4)

@pytest.mark.parametrize("nu0", [1.0, 3.0])
def test_df_guiding_centres_follow_Sigma(disk_params, nu0):
    """
    Integrated over J_R, J_z and the angles, the qDF must put its guiding centres on
    the surface density Sigma(Rc) (times the tanh rotation factor), whatever the
    vertical frequency:

        (2 pi)^3 f(0, 0, Lz) (sigR^2 / kappa) (sigZ^2 / nu) dLz/dRc = 2 pi Rc Sigma(Rc) rot

    This needs the nu(Rc) factor of Binney & McMillan (2011) in the prefactor;
    without it the left side is Sigma / nu, which a nu0 != 1 harmonic potential exposes.
    """
    omega0 = 1.0
    Rc = jnp.array([2.0, 4.0, 8.0])
    Lz = omega0 * Rc**2
    dLz_dRc = 2.0 * omega0 * Rc

    f0 = jax.vmap(lambda L: f_disc_from_params(0.0, 0.0, L, harmonic_potential, (omega0, nu0),
                                                disk_params, MASS))(Lz)

    Sigma = MASS / (2 * jnp.pi * disk_params['Rd']**2) * jnp.exp(-Rc / disk_params['Rd'])
    sigR = disk_params['sigmaR0_R0'] * jnp.exp((R0 - Rc) / disk_params['RsigR'])
    sigZ = disk_params['sigmaz0_R0'] * jnp.exp((R0 - Rc) / disk_params['RsigZ'])
    rot = 0.5 * (1.0 + jnp.tanh(Lz / L0))

    dM_dRc = (2 * jnp.pi)**3 * f0 * sigR**2 / (2.0 * omega0) * sigZ**2 / nu0 * dLz_dRc
    assert jnp.allclose(dM_dRc, 2 * jnp.pi * Rc * Sigma * rot, rtol=1e-3)

def test_df_carries_the_disk_mass(disk_params):
    """
    (2 pi)^3 times the integral of the qDF over the actions is the mass it is handed:
    J_R and J_z integrate analytically (sigma_R^2 / kappa, sigma_z^2 / nu), and the
    prograde and retrograde orbits at |J_phi| together carry 2 pi Rc Sigma(Rc) dRc.
    """
    omega0, nu0 = 1.0, 3.0
    Rc = jnp.linspace(1e-3, 16 * disk_params['Rd'], 20_000)    # 2e-6 of the mass lies beyond
    Lz = omega0 * Rc**2

    f = lambda L: f_disc_from_params(0.0, 0.0, L, harmonic_potential, (omega0, nu0), disk_params, MASS)
    f_both = jax.vmap(lambda L: f(L) + f(-L))(Lz)
    sigR = disk_params['sigmaR0_R0'] * jnp.exp((R0 - Rc) / disk_params['RsigR'])
    sigZ = disk_params['sigmaz0_R0'] * jnp.exp((R0 - Rc) / disk_params['RsigZ'])
    dM_dRc = (2 * jnp.pi)**3 * f_both * sigR**2 / (2.0 * omega0) * sigZ**2 / nu0 * 2.0 * omega0 * Rc

    mass = np.trapezoid(np.asarray(dM_dRc, dtype=np.float64), np.asarray(Rc, dtype=np.float64))
    assert np.isclose(mass, MASS, rtol=1e-3)

@pytest.mark.parametrize("extra", ["R0", "Sigma0", "L0", "Rinit_for_Rc"])
def test_df_rejects_the_former_parameters(harmonic_params, disk_params, extra):
    """Sigma0 follows from the mass and R0, L0 and the start of the R_c solve are fixed, so a
    dictionary that still sets them must fail rather than be silently ignored."""
    with pytest.raises(ValueError, match="takes the parameters"):
        f_disc_from_params(1.0, 1.0, 10.0, harmonic_potential, harmonic_params,
                           dict(disk_params, **{extra: 8.0}), MASS)
    incomplete = {k: v for k, v in disk_params.items() if k != "Rd"}
    with pytest.raises(ValueError, match="takes the parameters"):
        f_disc_from_params(1.0, 1.0, 10.0, harmonic_potential, harmonic_params, incomplete, MASS)

def test_df_jit_compatible(harmonic_params, disk_params):
    """Ensure the function can be JIT compiled (crucial for performance)."""
    
    # Wrap in JIT. 
    # Note: 'Phi_xyz' is a function, so it must be static or a PyTree. 
    # 'params' is a dict, which JAX handles if values are arrays/floats.
    
    # We define a partial to bake in the potential function 
    # so we don't have to mark it static manually in this test.
    import functools
    
    func_to_jit = functools.partial(f_disc_from_params, Phi_xyz=harmonic_potential)
    jitted_func = jax.jit(func_to_jit)
    
    Jr, Jz, Jphi = 1.0, 1.0, 10.0
    
    # First run (compilation)
    res1 = jitted_func(Jr, Jz, Jphi, theta=harmonic_params, params=disk_params, mass=MASS)
    
    # Second run (cached)
    res2 = jitted_func(Jr, Jz, Jphi, theta=harmonic_params, params=disk_params, mass=MASS)
    
    assert jnp.isclose(res1, res2)

def test_autodiff_gradients(harmonic_params, disk_params):
    """Ensure we can take gradients w.r.t actions (e.g. for Hamiltonian sampling)."""
    
    def df_wrapper(actions):
        Jr, Jz, Jphi = actions
        return f_disc_from_params(
            Jr, Jz, Jphi, 
            harmonic_potential, harmonic_params, 
            disk_params, MASS
        )
    
    # Actions: Jr, Jz, Jphi
    actions = jnp.array([1.0, 1.0, 10.0])
    
    # Gradient of DF w.r.t actions
    grad_fn = jax.grad(df_wrapper)
    grads = grad_fn(actions)
    
    # Gradients for Jr and Jz should be negative (DF decreases as random energy increases)
    assert grads[0] < 0  # dDF/dJr
    assert grads[1] < 0  # dDF/dJz
    assert jnp.all(jnp.isfinite(grads))

def test_df_retrograde_orbits_use_the_guiding_radius_of_abs_jphi(harmonic_params, disk_params):
    """A retrograde orbit has the guiding radius of its prograde mirror image, so the qDF at
    -J_phi differs from the one at +J_phi only by the rotation factor (1 + tanh(J_phi / L0)) / 2."""
    L = 30.0
    f_pro = f_disc_from_params(5.0, 2.0, L, harmonic_potential, harmonic_params, disk_params, MASS)
    f_retro = f_disc_from_params(5.0, 2.0, -L, harmonic_potential, harmonic_params, disk_params, MASS)
    expected = (1.0 - jnp.tanh(L / L0)) / (1.0 + jnp.tanh(L / L0))
    assert jnp.isclose(f_retro / f_pro, expected, rtol=1e-4)
