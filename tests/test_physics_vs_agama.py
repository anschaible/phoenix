"""
Phoenix's physics against Agama, an independent implementation of the same model: the combined
potential, its force and density, the epicycle frequencies and circular radii, and the two
distribution functions. Skipped when Agama is not installed.

The comparisons run in float64, so a wrong factor anywhere shows far above the rounding error.
The qDF tolerance is the accuracy of the interpolation tables Agama's QuasiIsothermal uses for
R_c(L_z) and the epicycle frequencies (~1e-5); everything else agrees to rounding.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

agama = pytest.importorskip("agama")

from phoenix.constants import G
from phoenix.distribution_functions.disk import R0, f_disc_from_params
from phoenix.distribution_functions.frequencies import Omega, Rc_from_Lz, kappa, nu, vcirc
from phoenix.distribution_functions.spheroid import double_power_law_N0, f_double_power_law
from phoenix.optimization.poisson_penalty import get_density_from_potential
from phoenix.potentials.combined import (
    POTENTIAL_PARAM_NAMES, galaxy_potential, pot_params_to_tuple, total_potential_raw,
)
from phoenix.surrogate.data import agama_potential

# The toy galaxy of the README, and a corner of the surrogate's training box (massive extended
# halo, light thick disk, compact massive bulge)
POTENTIALS = [
    {"M_halo": 1e12, "a_halo": 20.0, "M_disk": 5e10, "a_disk": 3.0, "b_disk": 0.3,
     "M_bulge": 1e10, "a_bulge": 1.0},
    {"M_halo": 4e12, "a_halo": 45.0, "M_disk": 4e9, "a_disk": 7.0, "b_disk": 1.5,
     "M_bulge": 7e10, "a_bulge": 0.2},
]
DISK = {"Rd": 3.0, "RsigR": 6.0, "RsigZ": 6.0, "sigmaR0_R0": 35.0, "sigmaz0_R0": 20.0}


@pytest.fixture(autouse=True)
def float64():
    """Runs every test of this module in float64."""
    with jax.enable_x64(True):
        yield


def _agama(pot_params):
    """Agama's version of the galaxy potential `pot_params` (units Msun, kpc, km/s)."""
    agama.setUnits(mass=1, length=1, velocity=1)
    return agama_potential([pot_params[k] for k in POTENTIAL_PARAM_NAMES])


def test_G_is_agamas():
    agama.setUnits(mass=1, length=1, velocity=1)
    assert G == pytest.approx(agama.G, rel=1e-14)


@pytest.mark.parametrize("pot_params", POTENTIALS)
def test_potential_force_and_density_match_agama(pot_params):
    """Phi, the acceleration -grad Phi and the density Laplace(Phi) / (4 pi G) that the Poisson
    penalty compares the tracers with."""
    pa = _agama(pot_params)
    rng = np.random.default_rng(0)
    xyz = np.column_stack([rng.normal(0, 6, 300), rng.normal(0, 6, 300), rng.normal(0, 2, 300)])
    Phi = galaxy_potential(pot_params)
    phi = jax.vmap(lambda q: Phi(q[0], q[1], q[2]))(jnp.asarray(xyz))
    acc = -jax.vmap(jax.grad(lambda q: Phi(q[0], q[1], q[2])))(jnp.asarray(xyz))
    rho_fn = get_density_from_potential(total_potential_raw)
    params = pot_params_to_tuple(pot_params)
    rho = jax.vmap(lambda q: rho_fn(q[0], q[1], q[2], *params))(jnp.asarray(xyz))

    phi_a, acc_a = pa.eval(xyz, pot=True, acc=True)
    np.testing.assert_allclose(np.asarray(phi), phi_a, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(acc), acc_a, rtol=1e-9,
                               atol=1e-9 * np.abs(acc_a).max())
    np.testing.assert_allclose(np.asarray(rho), pa.density(xyz), rtol=1e-9)


@pytest.mark.parametrize("pot_params", POTENTIALS)
def test_epicycle_frequencies_match_agama(pot_params):
    """v_c, Omega, kappa and nu in the midplane, from Agama's analytic force derivatives:
    Omega^2 = Phi_R / R, kappa^2 = Phi_RR + 3 Phi_R / R, nu^2 = Phi_zz. (Within r = 0.01 a_halo
    the NFW potential is a Taylor series, accurate to ~1e-8 in the force: float32 precision.)"""
    pa = _agama(pot_params)
    R = np.geomspace(0.05, 60.0, 60)
    acc, der = pa.eval(np.column_stack([R, 0 * R, 0 * R]), acc=True, der=True)
    Phi_R, Phi_RR, Phi_zz = -acc[:, 0], -der[:, 0], -der[:, 2]

    Phi = galaxy_potential(pot_params)
    Rj = jnp.asarray(R)
    np.testing.assert_allclose(np.asarray(vcirc(Phi, Rj)), np.sqrt(R * Phi_R), rtol=1e-7)
    np.testing.assert_allclose(np.asarray(Omega(Phi, Rj)), np.sqrt(Phi_R / R), rtol=1e-7)
    np.testing.assert_allclose(np.asarray(kappa(Phi, Rj)), np.sqrt(Phi_RR + 3 * Phi_R / R),
                               rtol=1e-7)
    np.testing.assert_allclose(np.asarray(nu(Phi, Rj)), np.sqrt(Phi_zz), rtol=1e-7)


@pytest.mark.parametrize("pot_params", POTENTIALS)
def test_circular_radius_matches_agama(pot_params):
    """R_c(L_z), the guiding radius of the qDF and of the surrogate's epicycles."""
    pa = _agama(pot_params)
    L = np.geomspace(1.0, 2e4, 60)
    Rc = Rc_from_Lz(galaxy_potential(pot_params), jnp.asarray(L), 8.0)
    np.testing.assert_allclose(np.asarray(Rc), pa.Rcirc(L=L), rtol=1e-6)


@pytest.mark.parametrize("pot_params", POTENTIALS)
def test_qdf_matches_agamas_quasi_isothermal(pot_params):
    """For prograde orbits Phoenix's qDF is Agama's QuasiIsothermal with the guiding radius of
    J_phi alone (coefJr = coefJz = 0), exponential sigma_z(R_c) and no dispersion floor: both are
    Omega Sigma nu / (2 pi^2 kappa sigma_R^2 sigma_z^2) exp(-kappa J_R / sigma_R^2 - nu J_z /
    sigma_z^2) at R_c. Phoenix's surface density carries the disk mass, so Agama's central
    Sigma0 is M_disk / (2 pi Rd^2). (They suppress retrograde orbits differently: Phoenix with
    the tanh of Binney & McMillan 2011, Agama with exp(2 Omega J_phi / sigma_R^2).)"""
    pa = _agama(pot_params)
    d = DISK
    dfa = agama.DistributionFunction(
        type="QuasiIsothermal", potential=pa,
        Sigma0=pot_params["M_disk"] / (2 * np.pi * d["Rd"] ** 2), Rdisk=d["Rd"],
        sigmar0=d["sigmaR0_R0"] * np.exp(R0 / d["RsigR"]), Rsigmar=d["RsigR"],
        sigmaz0=d["sigmaz0_R0"] * np.exp(R0 / d["RsigZ"]), Rsigmaz=d["RsigZ"],
        coefJr=0.0, coefJz=0.0, sigmamin=0.0)
    rng = np.random.default_rng(1)
    # J_phi >> L0, where the rotation factor is 1 to float64 precision
    J = np.column_stack([rng.exponential(30, 400), rng.exponential(15, 400),
                         rng.uniform(300, 4000, 400)])
    f = f_disc_from_params(J[:, 0], J[:, 1], J[:, 2], galaxy_potential(pot_params), (),
                           {k: jnp.asarray(v) for k, v in d.items()}, pot_params["M_disk"])
    np.testing.assert_allclose(np.asarray(f), dfa(J), rtol=1e-4)


@pytest.mark.parametrize("Gamma, Beta, eta", [(1.5, 4.5, 1.0), (1.5, 4.5, 0.6), (1.5, 4.5, 2.5),
                                              (0.3, 7.0, 1.5), (2.6, 3.4, 0.8)])
def test_double_power_law_matches_agama(Gamma, Beta, eta):
    """The bulge DF is Agama's DoublePowerLaw with unit action coefficients,
    h(J) = g(J) = J_R + J_z + |J_phi|, for either sense of rotation, and its mass is the mass
    it is handed: Agama's total mass of the DF with Phoenix's N0."""
    p = {"J0_spheroid": 100.0, "Gamma_spheroid": Gamma, "Beta_spheroid": Beta,
         "eta_spheroid": eta}
    mass = 1e10
    dfa = agama.DistributionFunction(
        type="DoublePowerLaw", norm=float(double_power_law_N0(p, mass)), J0=p["J0_spheroid"],
        slopeIn=p["Gamma_spheroid"], slopeOut=p["Beta_spheroid"], steepness=eta,
        coefJrIn=1.0, coefJzIn=1.0, coefJrOut=1.0, coefJzOut=1.0)
    assert dfa.totalMass() == pytest.approx(mass, rel=1e-6)
    rng = np.random.default_rng(2)
    J = np.column_stack([rng.exponential(100, 400), rng.exponential(100, 400),
                         rng.normal(0, 300, 400)])
    f = f_double_power_law(J[:, 0], J[:, 1], J[:, 2], {k: jnp.asarray(v) for k, v in p.items()},
                           mass)
    np.testing.assert_allclose(np.asarray(f), dfa(J), rtol=1e-10)
