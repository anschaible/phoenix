"""Tests of the action-space samplers (phoenix.distribution_functions.sampling) and of the
proposals of the disk and bulge DFs: the soft-acceptance sampler, importance sampling (weights,
unbiasedness, gradients where the DF underflows), the effective sample size, and the qDF and
double-power-law proposals (efficiency, retrograde orbits, exact proportionality, gradients).
"""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from phoenix.distribution_functions.sampling import (
    soft_acceptance,
    sample_df_potential,
    sample_df_importance,
    effective_sample_size,
    exponential_proposal,
)
from phoenix.distribution_functions.disk import (
    f_disc_from_params, qdf_proposal, sigmaR_of_Rc, sigmaz_of_Rc, RC_INIT,
)
from phoenix.distribution_functions.frequencies import Rc_from_Lz, kappa, nu
from phoenix.distribution_functions.spheroid import f_double_power_law, double_power_law_proposal
from phoenix.potentials.potentials import nfw_potential, miyamoto_nagai_potential
from jax import random, vmap
from jax.scipy.special import betainc


def _simple_df(jr, jz, lz, Phi_xyz, theta, params):
    """A simple, deterministic DF: a linear combination of the actions."""
    return jr + 2.0 * jz + 0.1 * lz


def test_soft_acceptance_bounds():
    df = jnp.array([0.0, 0.5, 1.0])
    rand = jnp.array([0.2, 0.5, 0.8])
    env = 1.0
    out = soft_acceptance(df, rand, env)
    arr = np.asarray(out)
    assert np.all(arr >= 0.0) and np.all(arr <= 1.0)


def test_soft_acceptance_midpoint():
    env = 2.0
    rand = jnp.array([0.3])
    df = env * rand
    out = soft_acceptance(df, rand, env)
    val = float(np.asarray(out).item())
    assert np.isclose(val, 0.5)


def test_soft_acceptance_extremes():
    df = jnp.array([2.0])
    rand = jnp.array([0.0])
    env = 1.0
    out = soft_acceptance(df, rand, env, tau=1e-6)
    val = float(np.asarray(out).item())
    assert val > 0.999


def test_soft_acceptance_tau_effect():
    df = jnp.array([0.75])
    rand = jnp.array([0.25])
    env = 1.0
    out_small = float(np.asarray(soft_acceptance(df, rand, env, tau=0.01)).item())
    out_large = float(np.asarray(soft_acceptance(df, rand, env, tau=2.0)).item())
    assert out_small > out_large
    assert abs(out_large - 0.5) < abs(out_small - 0.5)


def test_sample_df_potential_shapes_and_ranges():
    key = random.PRNGKey(0)
    n = 8
    env = 1000.0
    candidates, soft = sample_df_potential(_simple_df, key, {}, None, (), n, env, tau=0.1)
    assert candidates.shape == (n, 3)
    assert soft.shape == (n,)
    arr_soft = np.asarray(soft)
    assert np.all(arr_soft >= 0.0) and np.all(arr_soft <= 1.0)


def test_sample_df_potential_respects_the_action_bounds():
    key = random.PRNGKey(1)
    n = 64
    J_bounds = (50.0, 30.0, 1500.0)
    candidates, _ = sample_df_potential(_simple_df, key, {}, None, (), n, 1000.0,
                                        J_bounds=J_bounds)
    arr = np.asarray(candidates)
    for i, upper in enumerate(J_bounds):
        assert np.all(arr[:, i] >= 0.0)
        assert np.all(arr[:, i] <= upper)


def test_sample_df_potential_reproducible_and_consistent():
    key = random.PRNGKey(42)
    n = 5
    env = 500.0
    tau = 0.05

    # call function under test
    candidates, soft = sample_df_potential(_simple_df, key, {}, None, (), n, env, tau=tau)

    # reproduce the internal random draws deterministically
    _, kr, kz, kphi, krand = random.split(key, 5)
    Jr = random.uniform(kr, shape=(n,), minval=0.0, maxval=200.0)
    Jz = random.uniform(kz, shape=(n,), minval=0.0, maxval=200.0)
    Lz = random.uniform(kphi, shape=(n,), minval=0.0, maxval=6000.0)
    expected_candidates = jnp.stack([Jr, Jz, Lz], axis=1)

    rand_vals = random.uniform(krand, shape=(n,))

    # compute df values and expected soft weights
    df_vals = vmap(lambda c: _simple_df(c[0], c[1], c[2], None, (), {}))(expected_candidates)
    expected_soft = soft_acceptance(df_vals, rand_vals, env, tau)

    np.testing.assert_allclose(np.asarray(candidates), np.asarray(expected_candidates))
    np.testing.assert_allclose(np.asarray(soft), np.asarray(expected_soft))


def test_sample_df_potential_is_deterministic_in_the_key():
    n = 16
    args = (_simple_df, random.PRNGKey(3), {}, None, (), n, 1000.0)
    c1, s1 = sample_df_potential(*args)
    c2, s2 = sample_df_potential(*args)
    c3, s3 = sample_df_potential(_simple_df, random.PRNGKey(4), {}, None, (), n, 1000.0)
    np.testing.assert_array_equal(np.asarray(c1), np.asarray(c2))
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
    assert not np.allclose(np.asarray(c1), np.asarray(c3))


def test_sample_df_potential_auto_calibrates_the_envelope():
    """`envelope_max=None` uses the candidates' own maximum DF value, which is what
    keeps the sampler well-behaved when the DF parameters move during a fit."""
    key = random.PRNGKey(7)
    n = 32
    candidates, soft = sample_df_potential(_simple_df, key, {}, None, (), n,
                                           envelope_max=None, tau=0.05)
    df_vals = vmap(lambda c: _simple_df(c[0], c[1], c[2], None, (), {}))(candidates)
    expected_env = jnp.maximum(jnp.max(df_vals), 1e-30)
    rand_vals = random.uniform(random.split(key, 5)[4], shape=(n,))
    expected_soft = soft_acceptance(df_vals, rand_vals, expected_env, 0.05)
    np.testing.assert_allclose(np.asarray(soft), np.asarray(expected_soft), rtol=1e-6)
    arr = np.asarray(soft)
    assert np.all(arr >= 0.0) and np.all(arr <= 1.0)


def test_sample_df_potential_auto_envelope_survives_a_vanishing_df():
    """A DF that is identically zero must not produce NaNs (the 1e-30 floor)."""
    zero_df = lambda jr, jz, lz, Phi_xyz, theta, params: 0.0 * jr
    _, soft = sample_df_potential(zero_df, random.PRNGKey(0), {}, None, (), 8,
                                  envelope_max=None)
    assert np.all(np.isfinite(np.asarray(soft)))


# ==============================================================================
# sample_df_importance
# ==============================================================================
def _flat_potential(x, y, z):
    """Trivial potential; `sample_df_importance` only passes it through to the DF."""
    return jnp.zeros_like(jnp.asarray(x) + jnp.asarray(y) + jnp.asarray(z))


def test_sample_df_importance_weights_track_the_df():
    """The whole point of importance weighting: w must be proportional to f/q, so a
    DF whose scale changes must move the weighted action distribution. The
    soft-acceptance sampler fails this (it returned bit-identical populations for
    J0 25 vs 400), which is why this sampler exists."""
    def df(Jr, Jz, Jphi, Phi, theta, params):
        # Exponential in total action with scale params['J0'].
        return jnp.exp(-(Jr + Jz + Jphi) / params['J0'])

    means = []
    for J0 in (10.0, 50.0, 200.0):
        cand, w = sample_df_importance(
            df=df, key=random.PRNGKey(0), params={'J0': J0},
            Phi_xyz=_flat_potential, theta=(), n_candidates=20_000,
            J_scales=(J0, J0, J0),
        )
        Jtot = jnp.sum(cand, axis=1)
        means.append(float(jnp.sum(w * Jtot) / jnp.sum(w)))

    # For f ~ exp(-Jtot/J0) over three actions, <Jtot> = 3*J0.
    for J0, got in zip((10.0, 50.0, 200.0), means):
        assert 0.75 * 3 * J0 < got < 1.25 * 3 * J0, (J0, got)
    assert means[0] < means[1] < means[2]


def test_sample_df_importance_gradients_finite_when_df_underflows():
    """Regression test for a silent NaN-gradient bug.

    log(f) was guarded with `jnp.maximum(f, 1e-300)`, but JAX defaults to float32
    whose smallest denormal is ~1e-45, so the clamp was a no-op: tail candidates with
    f underflowing to exactly 0 produced log(0) = -inf and a NaN gradient. Because
    `pipeline.fit` zeroes non-finite gradients, this silently froze every parameter
    the DF depends on and still looked like a converged fit. The DF here underflows
    hard on purpose, so the weights must still be finite AND differentiable.
    """
    def df(Jr, Jz, Jphi, Phi, theta, params):
        # Underflows to exactly 0.0 in float32 well inside the sampled range.
        return jnp.exp(-(Jr + Jz + Jphi) * params['rate'])

    def total(rate):
        _, w = sample_df_importance(
            df=df, key=random.PRNGKey(1), params={'rate': rate},
            Phi_xyz=_flat_potential, theta=(), n_candidates=4_000,
            J_scales=(50.0, 50.0, 50.0),
        )
        return jnp.sum(w)

    # Confirm the premise: some candidates really do underflow to zero.
    cand, w = sample_df_importance(
        df=df, key=random.PRNGKey(1), params={'rate': 5.0},
        Phi_xyz=_flat_potential, theta=(), n_candidates=4_000,
        J_scales=(50.0, 50.0, 50.0))
    f = jnp.exp(-jnp.sum(cand, axis=1) * 5.0)
    assert jnp.any(f == 0.0), "premise: the DF must underflow for this to be a test"

    assert jnp.isfinite(total(5.0)), "forward pass must stay finite"
    g = jax.grad(total)(5.0)
    assert jnp.isfinite(g), f"gradient must be finite through DF underflow, got {g}"


def test_sample_df_importance_is_unbiased_against_known_mean():
    """Importance weighting must be unbiased, with no temperature to tune: for
    f ~ exp(-J/s) the weighted mean of J_r is the analytic s, whatever proposal
    scale is used (a deliberately mismatched one included)."""
    s_true = 30.0

    def df(Jr, Jz, Jphi, Phi, theta, params):
        return jnp.exp(-Jr / params['s']) * jnp.exp(-Jz) * jnp.exp(-Jphi)

    for proposal in (10.0, 30.0, 90.0):
        cand, w = sample_df_importance(
            df=df, key=random.PRNGKey(3), params={'s': s_true},
            Phi_xyz=_flat_potential, theta=(), n_candidates=60_000,
            J_scales=(proposal, 1.0, 1.0),
        )
        got = float(jnp.sum(w * cand[:, 0]) / jnp.sum(w))
        assert abs(got - s_true) / s_true < 0.15, (proposal, got)


# ==============================================================================
# sample_df_importance with a custom proposal, effective_sample_size
# ==============================================================================
def _exponential_proposal(scale):
    """Independent exponentials with mean `scale` in each action, as a proposal function."""
    def sample(key, n):
        J = random.exponential(key, shape=(n, 3)) * scale
        return J, jnp.sum(-J / scale - jnp.log(scale), axis=1)
    return sample


def test_sample_df_importance_needs_scales_or_proposal():
    with pytest.raises(ValueError):
        sample_df_importance(df=_simple_df, key=random.PRNGKey(0), params={},
                             Phi_xyz=_flat_potential, theta=(), n_candidates=10)


def test_exponential_proposal_reproduces_the_original_J_scales_draws():
    """Results made with `J_scales` before the proposal was factored out must stay
    reproducible: same key splitting, same draws, same log density."""
    scales = (30.0, 6.0, 660.0)
    key, n = random.PRNGKey(0), 1000
    cand, log_q = exponential_proposal(scales)(key, n)
    kr, kz, kphi = random.split(key, 3)
    expected = jnp.stack([random.exponential(k, shape=(n,)) * s
                          for k, s in zip((kr, kz, kphi), scales)], axis=1)
    np.testing.assert_array_equal(np.asarray(cand), np.asarray(expected))
    s = jnp.asarray(scales)
    np.testing.assert_allclose(np.asarray(log_q),
                               np.asarray(jnp.sum(-expected / s - jnp.log(s), axis=1)), rtol=1e-6)


def test_sample_df_importance_custom_proposal_is_unbiased():
    """A custom proposal is used as given (it overrides J_scales) and the weighted mean
    of J_r recovers the analytic value, as for the built-in exponential proposal."""
    s_true = 30.0

    def df(Jr, Jz, Jphi, Phi, theta, params):
        return jnp.exp(-Jr / params['s']) * jnp.exp(-Jz) * jnp.exp(-Jphi)

    proposal = _exponential_proposal(40.0)
    cand, w = sample_df_importance(
        df=df, key=random.PRNGKey(3), params={'s': s_true},
        Phi_xyz=_flat_potential, theta=(), n_candidates=60_000,
        J_scales=(1.0, 1.0, 1.0), proposal=proposal,
    )
    np.testing.assert_allclose(cand, proposal(random.PRNGKey(3), 60_000)[0])
    got = float(jnp.sum(w * cand[:, 0]) / jnp.sum(w))
    assert abs(got - s_true) / s_true < 0.15, got


def test_effective_sample_size_limits():
    assert np.isclose(float(effective_sample_size(jnp.ones(100))), 100.0)
    assert np.isclose(float(effective_sample_size(jnp.array([0.0, 0.0, 5.0]))), 1.0)


# ==============================================================================
# disk.qdf_proposal
# ==============================================================================
def _disk_potential(x, y, z):
    """NFW halo + Miyamoto-Nagai disk of the toy galaxy, without the bulge."""
    return nfw_potential(x, y, z, 1e12, 20.0) + miyamoto_nagai_potential(x, y, z, 5e10, 3.0, 0.3)


# Parameters of notebooks/distribution_function_disk.ipynb
QDF_PARAMS = dict(Rd=3.0, RsigR=6.0, RsigZ=6.0, sigmaR0_R0=35.0, sigmaz0_R0=20.0)
QDF_MASS = 5e10


def _disk_df(jr, jz, jphi, Phi_xyz, theta, params):
    """The qDF of mass QDF_MASS, with the samplers' signature."""
    return f_disc_from_params(jr, jz, jphi, Phi_xyz, theta, params, QDF_MASS)


def test_qdf_proposal_is_efficient_and_consistent():
    """The qDF-shaped proposal keeps the weights close to uniform (high ESS), and two
    different Lz proposals must give the same weighted mean Lz."""
    n = 20_000
    means = []
    for shape in (1.5, 2.0):
        proposal = qdf_proposal(_disk_potential, (), QDF_PARAMS, Lz_shape=shape)
        cand, log_q = proposal(random.PRNGKey(3), n)
        assert np.all(np.isfinite(np.asarray(log_q)))
        assert np.all(np.asarray(cand[:, :2]) > 0.0)
        cand, w = sample_df_importance(
            df=_disk_df, key=random.PRNGKey(3), params=QDF_PARAMS,
            Phi_xyz=_disk_potential, theta=(), n_candidates=n, proposal=proposal)
        assert float(effective_sample_size(w)) / n > 0.5
        means.append(float(jnp.sum(w * cand[:, 2]) / jnp.sum(w)))
    assert np.isclose(means[0], means[1], rtol=0.02), means


def test_qdf_proposal_samples_the_retrograde_orbits():
    """The qDF gives orbits with J_phi < 0 the weight (1 - tanh(|J_phi| / L0)) / 2. They live at
    |J_phi| <~ L0, in the very centre, so in a compact disk (Rd = 0.5 kpc) they hold a few per
    cent of the disk mass, and the importance-sampled share must match a quadrature of the
    qDF's L_z marginal f(0, 0, L_z) sigma_R^2 / kappa sigma_z^2 / nu. A proposal without
    retrograde orbits gives 0."""
    p = dict(QDF_PARAMS, Rd=0.5)

    def lz_marginal(L):
        Rc = Rc_from_Lz(_disk_potential, jnp.abs(L), RC_INIT)
        sR = sigmaR_of_Rc(Rc, p["RsigR"], p["sigmaR0_R0"])
        sZ = sigmaz_of_Rc(Rc, p["RsigZ"], p["sigmaz0_R0"])
        return (_disk_df(0.0, 0.0, L, _disk_potential, (), p)
                * sR**2 / kappa(_disk_potential, Rc) * sZ**2 / nu(_disk_potential, Rc))

    L = jnp.logspace(-3, 4.5, 4000)
    pro, ret = (np.asarray(vmap(lz_marginal)(s * L)) for s in (1.0, -1.0))
    L = np.asarray(L)
    expected = np.trapezoid(ret, L) / (np.trapezoid(ret, L) + np.trapezoid(pro, L))
    assert 0.01 < expected < 0.1, expected

    # The compact disk lives in the rising part of the rotation curve, where its |L_z|
    # marginal is closer to an exponential than to the default Gamma(2)
    n = 100_000
    cand, w = sample_df_importance(
        df=_disk_df, key=random.PRNGKey(6), params=p, Phi_xyz=_disk_potential,
        theta=(), n_candidates=n, proposal=qdf_proposal(_disk_potential, (), p, Lz_shape=1.0))
    retro = np.asarray(cand[:, 2] < 0.0)
    got = float(jnp.sum(jnp.where(retro, w, 0.0)) / jnp.sum(w))
    assert retro.sum() > 1000
    assert abs(got / expected - 1.0) < 0.1, (got, expected)
    # the rotation factor cancels in f/q: retrograde candidates are not down-weighted
    assert float(effective_sample_size(w)) / n > 0.5


def test_qdf_proposal_gradient_matches_finite_difference():
    """The proposal is held fixed, so the gradient of a weighted moment flows through
    the DF only and must match a finite difference."""
    proposal = qdf_proposal(_disk_potential, (), QDF_PARAMS)

    def mean_Lz(Rd):
        p = dict(QDF_PARAMS, Rd=Rd)
        cand, w = sample_df_importance(
            df=_disk_df, key=random.PRNGKey(4), params=p,
            Phi_xyz=_disk_potential, theta=(), n_candidates=20_000, proposal=proposal)
        return jnp.sum(w * cand[:, 2]) / jnp.sum(w)

    grad = float(jax.grad(mean_Lz)(3.0))
    fd = float((mean_Lz(3.05) - mean_Lz(2.95)) / 0.1)
    assert np.isfinite(grad)
    assert np.isclose(grad, fd, rtol=1e-2), (grad, fd)


# ==============================================================================
# spheroid.double_power_law_proposal
# ==============================================================================
DPL_MASS = 1e10


def _spheroid_df(jr, jz, jphi, Phi_xyz, theta, params):
    """The double power law of mass DPL_MASS, with the samplers' signature."""
    return f_double_power_law(jr, jz, jphi, params, DPL_MASS)


# Parameters of notebooks/distribution_function_bulge.ipynb
DPL_PARAMS = dict(J0_spheroid=100.0, Gamma_spheroid=1.5, Beta_spheroid=4.5, eta_spheroid=1.0)


@pytest.mark.parametrize("update", [
    {},
    dict(Gamma_spheroid=0.5, Beta_spheroid=6.0, eta_spheroid=2.0),
    dict(Gamma_spheroid=2.5, Beta_spheroid=3.5, eta_spheroid=0.5),
])
def test_double_power_law_proposal_is_exactly_proportional_to_the_df(update):
    """f/q must equal the integral of f over the octant J_phi >= 0 for every candidate,
    M / (2 (2 pi)^3) for a DF of mass M, so every candidate gets the same weight."""
    p = dict(DPL_PARAMS, **update)
    cand, log_q = double_power_law_proposal(p)(random.PRNGKey(0), 20_000)
    assert np.all(np.asarray(cand) >= 0.0)
    f = f_double_power_law(cand[:, 0], cand[:, 1], cand[:, 2], p, DPL_MASS)
    mass = DPL_MASS / (2.0 * (2.0 * np.pi) ** 3)
    np.testing.assert_allclose(np.asarray(f / jnp.exp(log_q)), mass, rtol=1e-4)


def test_double_power_law_proposal_samples_its_own_density():
    """The draws must follow the density that log_q describes: (Jtot/J0)^eta is beta-prime,
    so P(Jtot < J0) = I_{1/2}(a, b), and the flat Dirichlet gives J_R / Jtot ~ Beta(1, 2)."""
    p = dict(DPL_PARAMS, Gamma_spheroid=0.5, Beta_spheroid=6.0, eta_spheroid=2.0)
    n = 100_000
    cand, _ = double_power_law_proposal(p)(random.PRNGKey(1), n)
    Jtot = np.asarray(cand.sum(axis=1))
    a, b = 2.5 / 2.0, 3.0 / 2.0
    tol = 4.0 / np.sqrt(n)
    assert abs(np.mean(Jtot < p["J0_spheroid"]) - float(betainc(a, b, 0.5))) < tol
    assert abs(np.mean(np.asarray(cand[:, 0]) / Jtot < 0.5) - 0.75) < tol


def test_double_power_law_proposal_falls_back_without_finite_mass():
    """For Beta <= 3 (e.g. a fit started outside the bounds) there is no beta-prime law;
    the exponential fallback must still give finite candidates and usable weights."""
    p = dict(J0_spheroid=10.0, Gamma_spheroid=0.15, Beta_spheroid=0.45, eta_spheroid=0.1)
    proposal = double_power_law_proposal(p)
    cand, log_q = proposal(random.PRNGKey(2), 5_000)
    assert np.all(np.isfinite(np.asarray(cand))) and np.all(np.isfinite(np.asarray(log_q)))
    _, w = sample_df_importance(df=_spheroid_df, key=random.PRNGKey(2), params=p,
                                Phi_xyz=None, theta=(), n_candidates=5_000, proposal=proposal)
    assert np.all(np.isfinite(np.asarray(w))) and float(jnp.sum(w)) > 0.0


def test_double_power_law_proposal_gradient_matches_finite_difference():
    """The proposal is held fixed, so the gradient of a weighted moment flows through
    the DF only and must match a finite difference."""
    proposal = double_power_law_proposal(DPL_PARAMS)

    def mean_capped_Jtot(beta):
        p = dict(DPL_PARAMS, Beta_spheroid=beta)
        cand, w = sample_df_importance(df=_spheroid_df, key=random.PRNGKey(5), params=p,
                                       Phi_xyz=None, theta=(), n_candidates=50_000,
                                       proposal=proposal)
        return jnp.sum(w * jnp.minimum(cand.sum(axis=1), 1500.0)) / jnp.sum(w)

    grad = float(jax.grad(mean_capped_Jtot)(4.5))
    fd = float((mean_capped_Jtot(4.55) - mean_capped_Jtot(4.45)) / 0.1)
    assert np.isfinite(grad)
    assert np.isclose(grad, fd, rtol=1e-2), (grad, fd)
