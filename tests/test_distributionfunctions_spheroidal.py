"""Tests of the double-power-law DF (phoenix.distribution_functions.spheroid).

Shapes, the formula, its asymptotic slopes, jit and gradients, the dependence on |J_phi|, and
the normalisation N0 to the bulge mass.
"""
import pytest
import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from phoenix.distribution_functions.spheroid import f_double_power_law, double_power_law_N0

# --- Fixtures and Helpers ---

# Total mass handed to the DF
MASS = 1.0e10

@pytest.fixture
def standard_params():
    """Standard parameters for the DF."""
    return {
        "J0_spheroid": 100.0,
        "Gamma_spheroid": 2.0,  # Inner slope
        "Beta_spheroid": 5.0,   # Outer slope
        "eta_spheroid": 1.0
    }

# --- Tests ---

def test_scalar_output_shape(standard_params):
    """Test that scalar inputs produce scalar outputs."""
    Jr, Jz, Jphi = 10.0, 10.0, 10.0

    val = f_double_power_law(Jr, Jz, Jphi, standard_params, MASS)
    
    assert jnp.ndim(val) == 0
    assert not jnp.isnan(val)
    assert val > 0

def test_vectorization_shape(standard_params):
    """Test that the function handles JAX arrays (batching) correctly."""
    n_particles = 100
    Jr = jnp.ones(n_particles) * 10.0
    Jz = jnp.ones(n_particles) * 5.0
    Jphi = jnp.ones(n_particles) * 2.0
    
    val = f_double_power_law(Jr, Jz, Jphi, standard_params, MASS)
    
    assert val.shape == (n_particles,)
    # All values should be identical since inputs are identical
    assert_allclose(val, val[0])

def test_manual_calculation():
    """
    Verify the math against a hand-calculated known value.
    We choose Jtot = J0 to simplify the algebra.
    """
    params = {
        "J0_spheroid": 1.0,
        "Gamma_spheroid": 2.0,
        "Beta_spheroid": 4.0,
        "eta_spheroid": 1.0
    }
    # Both shapes of the mass integral are 1 and B(1, 1) = 1, so N0 = eta * M = M;
    # the mass is chosen to cancel the prefactor
    mass = (2.0 * np.pi)**3

    # Set inputs so Jr + Jz + |Jphi| = J0 = 1.0
    Jr, Jz, Jphi = 0.5, 0.0, 0.5

    # Expected Logic:
    # Factor = N0 / (2pi J0)^3 = 1.0
    # Jtot = 1.0, J0 = 1.0
    # Inner = (1 + (1/1)^1)^(2/1) = 2^2 = 4
    # Outer = (1 + (1/1)^1)^(-4/1) = 2^-4 = 1/16
    # Result = 1 * 4 * (1/16) = 0.25

    val = f_double_power_law(Jr, Jz, Jphi, params, mass)
    
    assert_allclose(val, 0.25, rtol=1e-5)

def test_asymptotic_inner_slope(standard_params):
    """
    Test behavior when J_tot << J0.
    The function should scale roughly as J_tot^(-Gamma).
    """
    J0 = standard_params["J0_spheroid"]
    Gamma = standard_params["Gamma_spheroid"]
    
    # Very small actions compared to J0
    J_small = J0 * 1e-4
    J_very_small = J_small / 2.0
    
    # Pass as Jr, set others to 0
    val1 = f_double_power_law(J_small, 0., 0., standard_params, MASS)
    val2 = f_double_power_law(J_very_small, 0., 0., standard_params, MASS)
    
    # Since J halved, and f ~ J^-Gamma:
    # ratio should be (1/2)^-Gamma = 2^Gamma
    expected_ratio = 2.0**Gamma
    calculated_ratio = val2 / val1
    
    # Allow some tolerance because it's an asymptotic approximation, not exact
    assert_allclose(calculated_ratio, expected_ratio, rtol=1e-3)

def test_asymptotic_outer_slope(standard_params):
    """
    Test behavior when J_tot >> J0.
    The function should scale roughly as J_tot^(-Beta).
    """
    J0 = standard_params["J0_spheroid"]
    Beta = standard_params["Beta_spheroid"]
    
    # Very large actions
    J_large = J0 * 1e4
    J_very_large = J_large * 2.0
    
    val1 = f_double_power_law(J_large, 0., 0., standard_params, MASS)
    val2 = f_double_power_law(J_very_large, 0., 0., standard_params, MASS)
    
    # Since J doubled, and f ~ J^-Beta:
    # ratio should be 2^-Beta
    expected_ratio = 2.0**(-Beta)
    calculated_ratio = val2 / val1
    
    assert_allclose(calculated_ratio, expected_ratio, rtol=1e-3)

def test_eta_default(standard_params):
    """Test that eta defaults to 1.0 if not provided."""
    params_no_eta = standard_params.copy()
    del params_no_eta["eta_spheroid"]
    
    params_eta_1 = standard_params.copy()
    params_eta_1["eta_spheroid"] = 1.0
    
    Jr, Jz, Jphi = 10.0, 10.0, 10.0
    
    val_default = f_double_power_law(Jr, Jz, Jphi, params_no_eta, MASS)
    val_explicit = f_double_power_law(Jr, Jz, Jphi, params_eta_1, MASS)
    
    assert_allclose(val_default, val_explicit)

def test_jit_compilation(standard_params):
    """Ensure the function can be JIT compiled."""
    # `params` is a plain dict, i.e. a pytree, so nothing needs to be static.
    jit_f = jax.jit(f_double_power_law)
    
    Jr, Jz, Jphi = jnp.array([10.0]), jnp.array([5.0]), jnp.array([2.0])
    
    # Run once to compile
    res1 = jit_f(Jr, Jz, Jphi, standard_params, MASS)
    # Run again
    res2 = jit_f(Jr, Jz, Jphi, standard_params, MASS)
    
    assert_allclose(res1, res2)

def test_gradient_wrt_actions(standard_params):
    """Test that the function is differentiable with respect to actions."""
    Jr = 10.0
    Jz = 10.0
    Jphi = 10.0
    
    # Define a wrapper to take grad w.r.t first arg (Jr)
    grad_func = jax.grad(f_double_power_law, argnums=0)
    
    d_dJr = grad_func(Jr, Jz, Jphi, standard_params, MASS)
    
    assert not jnp.isnan(d_dJr)
    # Since DF decreases as J increases, gradient should be negative
    assert d_dJr < 0

def test_absolute_value_Jphi(standard_params):
    """Test that the function uses abs(Jphi) (symmetric in angular momentum)."""
    Jr, Jz = 10.0, 5.0
    Jphi_pos = 5.0
    Jphi_neg = -5.0
    
    val_pos = f_double_power_law(Jr, Jz, Jphi_pos, standard_params, MASS)
    val_neg = f_double_power_law(Jr, Jz, Jphi_neg, standard_params, MASS)
    
    assert_allclose(val_pos, val_neg)

@pytest.mark.parametrize("J0, Gamma, Beta, eta", [
    (100.0, 2.0, 5.0, 1.0),
    (10.0, 0.5, 6.0, 2.0),
    (500.0, 2.5, 3.5, 0.5),
    (60.0, 0.0, 12.0, 4.0),
])
def test_total_mass_is_the_mass_handed_to_the_df(J0, Gamma, Beta, eta):
    """
    (2 pi)^3 times the integral of f over J_R, J_z >= 0 and all J_phi is the mass, for any J0.
    f depends on Jtot = J_R + J_z + |J_phi| only, and over both signs of J_phi the surface
    Jtot = const has area Jtot^2, so the mass is (2 pi)^3 int Jtot^3 f d ln Jtot.
    """
    params = {"J0_spheroid": J0, "Gamma_spheroid": Gamma, "Beta_spheroid": Beta,
              "eta_spheroid": eta}
    # The integrand falls as Jtot^(3 - Gamma) inwards and Jtot^(3 - Beta) outwards
    log_x = np.linspace(-40.0 / (3.0 - Gamma), 40.0 / (Beta - 3.0), 40_001)
    Jtot = J0 * np.exp(log_x)
    with jax.enable_x64(True):
        f = np.asarray(f_double_power_law(Jtot, 0.0, 0.0, params, MASS))
    mass = (2.0 * np.pi)**3 * np.trapezoid(Jtot**3 * f, log_x)

    assert_allclose(mass, MASS, rtol=1e-8)


def test_N0_of_the_mass():
    """For Gamma = 1.5, Beta = 4.5 and eta = 1 both shapes are 3/2, and B(3/2, 3/2) = pi/8."""
    params = {"J0_spheroid": 100.0, "Gamma_spheroid": 1.5, "Beta_spheroid": 4.5,
              "eta_spheroid": 1.0}

    assert_allclose(double_power_law_N0(params, MASS), 8.0 * MASS / np.pi, rtol=1e-6)


def test_df_is_proportional_to_the_mass(standard_params):
    Jr, Jz, Jphi = 10.0, 20.0, -30.0

    assert_allclose(f_double_power_law(Jr, Jz, Jphi, standard_params, 3.0 * MASS),
                    3.0 * f_double_power_law(Jr, Jz, Jphi, standard_params, MASS), rtol=1e-6)


@pytest.mark.parametrize("Gamma, Beta", [(3.0, 4.5), (3.4, 4.5), (1.5, 3.0), (1.5, 2.5)])
def test_finite_without_finite_mass(Gamma, Beta):
    """Outside Gamma < 3 < Beta there is no finite mass to normalise to (a fit may start
    there); f and its gradient must stay finite, and f positive."""
    params = {"J0_spheroid": 100.0, "Gamma_spheroid": Gamma, "Beta_spheroid": Beta,
              "eta_spheroid": 1.0}
    f = f_double_power_law(jnp.array([1.0, 100.0, 1e4]), 0.0, 0.0, params, MASS)
    grad = jax.grad(lambda g, b: f_double_power_law(
        100.0, 0.0, 0.0, dict(params, Gamma_spheroid=g, Beta_spheroid=b), MASS),
        argnums=(0, 1))(Gamma, Beta)

    assert np.all(np.isfinite(f)) and np.all(f > 0)
    assert np.all(np.isfinite(grad))
