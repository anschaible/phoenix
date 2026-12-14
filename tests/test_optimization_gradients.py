r"""Gradient checks for the fit objective, through every stage of the model.

`fit` descends the gradient of `make_loss_fn`'s loss, which reaches the parameters along
these paths:

    DF parameters --------> f(J) --> importance weights w = f/q --+--> KDE maps --> data loss
    potential parameters -> R_c, Omega, kappa, nu inside f(J) ----+
                       \--> surrogate: (J, theta, Phi) -> (x, v) -+--> tracer density --+
                        \-> analytic density Laplace(Phi)/(4 pi G) ---------------------+--> Poisson penalty

The tests check that this gradient is the true derivative of the objective (central finite
differences in float64), that reverse mode (what `fit` uses) equals forward mode, and that
each path above actually carries gradient. The trained surrogate is replaced by the
analytic `FakeMapper` from `conftest.py`.

The importance proposals enter through `stop_gradient`, so the gradient is the derivative
of the loss at fixed candidate actions. By default the proposals are rebuilt from the
parameters being evaluated, and a finite difference of that loss also sees the candidates
move (a different Monte Carlo draw at theta +- h). The finite-difference checks therefore
pass `proposal_log`, which builds the proposals from fixed parameters: the loss is then a
fixed function whose exact derivative the gradient must be.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from phoenix.distribution_functions.disk import DISK_DF_PARAMS
from phoenix.optimization.observables import bin_maps, sample_and_map_particles
from phoenix.optimization.pipeline import (
    baryonic_potential_raw,
    fit,
    make_loss_fn,
    make_observation,
    params_to_log,
    log_to_params,
    pot_params_to_tuple,
)
from phoenix.optimization.poisson_penalty import compute_poisson_penalty

N_DISK, N_BULGE = 300, 200
CFG = dict(N_disk=N_DISK, N_bulge=N_BULGE, grid_size=8)
POISSON_KW = dict(grid_size=8, match_kernel=True, n_quad=3)
# The observation uses a different seed than the model, so the loss and its gradient are
# not trivially zero at the base point.
OBS_SEED, MODEL_SEED = 11, 5


def _loss_setup(fake_mapper, all_params, loss_weights=(1.0, 1.0, 1.0, 0.5)):
    """The loss of a mock of `all_params` (other sampling seed) and the true log-parameters."""
    pot, disk, bulge = all_params
    obs = make_observation(fake_mapper, pot, disk, bulge, prng_seed=OBS_SEED, **CFG)
    loss_fn = make_loss_fn(fake_mapper, obs, prng_seed=MODEL_SEED, loss_weights=loss_weights,
                           poisson_kwargs=POISSON_KW, **CFG)
    return loss_fn, params_to_log(pot, disk, bulge)


def _as_float64(params_log):
    """The log-parameter pytree in float64, for finite differences."""
    return jax.tree_util.tree_map(lambda v: jnp.asarray(v, dtype=jnp.float64), params_log)


# ==============================================================================
# END TO END
# ==============================================================================
def test_loss_gradient_matches_finite_differences(fake_mapper, all_params):
    """Every one of the 16 parameter gradients equals a central finite difference of the
    full objective (data terms + Poisson penalty), with the proposals held fixed."""
    with jax.enable_x64(True):
        loss_fn, params_log = _loss_setup(fake_mapper, all_params)
        params_log = _as_float64(params_log)
        vec0, unravel = ravel_pytree(params_log)

        def loss(v):
            return loss_fn(unravel(v), proposal_log=params_log)[0]

        grad = np.asarray(jax.grad(loss)(vec0))
        h = 1e-6
        fd = np.array([(float(loss(vec0.at[i].add(h))) - float(loss(vec0.at[i].add(-h))))
                       / (2 * h) for i in range(vec0.size)])

    assert np.all(np.isfinite(grad))
    # Every parameter carries gradient (the DF amplitudes follow from the masses and are no
    # parameters); atol only guards the smallest entries, ~1e-3 of the largest, against rounding.
    np.testing.assert_allclose(grad, fd, rtol=1e-4, atol=1e-6 * np.max(np.abs(fd)))


def test_gradient_is_the_same_with_or_without_fixed_proposals(fake_mapper, all_params):
    """At the point the proposals are built from, fixing them changes nothing: the
    gradient never flows through the proposals. Compared in float64, because the two
    graphs compile differently and float32 rounding alone reaches ~1e-4 in a few
    components; a different proposal would change the gradient at the percent level."""
    with jax.enable_x64(True):
        loss_fn, params_log = _loss_setup(fake_mapper, all_params)
        params_log = _as_float64(params_log)
        adaptive = jax.grad(lambda p: loss_fn(p)[0])(params_log)
        fixed = jax.grad(lambda p: loss_fn(p, proposal_log=params_log)[0])(params_log)
        a, _ = ravel_pytree(adaptive)
        b, _ = ravel_pytree(fixed)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-8,
                               atol=1e-10 * float(jnp.max(jnp.abs(b))))


def test_finite_differences_of_the_adaptive_loss_differ_by_the_proposal_movement(
        fake_mapper, all_params):
    """With proposals rebuilt from the evaluated parameters (the default), a finite
    difference also differentiates the change of Monte Carlo draw, which the gradient
    leaves out. This is why the check above fixes the proposals, and why `fit` offers
    `proposal_refresh`: the two differ by far more than that check's tolerance."""
    with jax.enable_x64(True):
        loss_fn, params_log = _loss_setup(fake_mapper, all_params)
        params_log = _as_float64(params_log)

        def with_rd(log_rd):
            p = {g: dict(v) for g, v in params_log.items()}
            p['disk']['Rd'] = log_rd
            return p

        x0 = params_log['disk']['Rd']
        grad = float(jax.grad(lambda x: loss_fn(with_rd(x))[0])(x0))
        h = 1e-6
        fd_adaptive = (float(loss_fn(with_rd(x0 + h))[0])
                       - float(loss_fn(with_rd(x0 - h))[0])) / (2 * h)
        fd_fixed = (float(loss_fn(with_rd(x0 + h), proposal_log=params_log)[0])
                    - float(loss_fn(with_rd(x0 - h), proposal_log=params_log)[0])) / (2 * h)

    assert np.isclose(grad, fd_fixed, rtol=1e-4)
    assert not np.isclose(grad, fd_adaptive, rtol=1e-3)


def test_reverse_mode_gradient_equals_forward_mode(fake_mapper, all_params):
    """`fit` uses reverse mode. A `jnp.where` whose untaken branch has an infinite
    derivative is NaN in reverse mode only, so the two modes must be compared directly."""
    loss_fn, params_log = _loss_setup(fake_mapper, all_params)
    vec0, unravel = ravel_pytree(params_log)

    def loss(v):
        return loss_fn(unravel(v))[0]

    rev = np.asarray(jax.grad(loss)(vec0))
    fwd = np.asarray(jax.jacfwd(loss)(vec0))
    assert np.all(np.isfinite(rev))
    np.testing.assert_allclose(rev, fwd, rtol=1e-3, atol=1e-5 * np.max(np.abs(fwd)))


class _FarAwayMapper:
    """`FakeMapper` with every tracer moved 200 kpc along x, off both grids."""

    def __init__(self, inner):
        self.inner = inner

    def map_to_phase_space(self, actions, angles, potentials):
        """The inner mapper's phase space, shifted by 200 kpc in x."""
        return self.inner.map_to_phase_space(actions, angles, potentials).at[:, 0].add(200.0)


def test_gradient_is_finite_when_the_population_misses_the_grids(fake_mapper, all_params):
    """Far outside its training range the trained surrogate maps every tracer tens of kpc
    away (seen at a start with 5x the true potential scales), off both the map grid and
    the Poisson grid. The gradient must stay finite there, or `fit` silently zeroes it."""
    pot, disk, bulge = all_params
    obs = make_observation(fake_mapper, pot, disk, bulge, prng_seed=OBS_SEED, **CFG)
    loss_fn = make_loss_fn(_FarAwayMapper(fake_mapper), obs, prng_seed=MODEL_SEED,
                           poisson_kwargs=POISSON_KW, **CFG)
    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(
        params_to_log(pot, disk, bulge))
    assert np.isfinite(float(loss))
    assert float(aux['poisson_penalty']) == 0.0
    for g in jax.tree_util.tree_leaves(grads):
        assert np.isfinite(float(g))


# ==============================================================================
# THE INDIVIDUAL PATHS
# ==============================================================================
def _tracers(fake_mapper, params_log):
    """The tracer population (x, y, z, vx, vy, vz, w) at `params_log`."""
    pot, disk, bulge = log_to_params(params_log)
    return sample_and_map_particles(fake_mapper, pot, disk, bulge, prng_seed=MODEL_SEED,
                                    N_disk=N_DISK, N_bulge=N_BULGE)


def _jacobian_norms(fake_mapper, all_params, output):
    """|d output / d log p| for every parameter, as {group: {name: norm}}."""
    params_log = params_to_log(*all_params)
    jac = jax.jacfwd(lambda p: output(_tracers(fake_mapper, p)))(params_log)
    return {g: {k: float(jnp.linalg.norm(v)) for k, v in grp.items()} for g, grp in jac.items()}


def test_df_parameters_reach_the_tracers_through_the_weights_only(fake_mapper, all_params):
    """The candidate actions come from the (stop_gradient) proposal, and the bulge's sense
    of rotation is drawn independently of the DF, so the DF parameters move the weights
    but never the positions or velocities."""
    weights = _jacobian_norms(fake_mapper, all_params, lambda t: t[6] / 1e10)
    phase_space = _jacobian_norms(fake_mapper, all_params, lambda t: jnp.stack(t[:6]))

    assert set(weights['disk']) == set(DISK_DF_PARAMS)
    for k in DISK_DF_PARAMS:
        assert weights['disk'][k] > 0.0, k
    for k in ('J0_spheroid', 'Gamma_spheroid', 'Beta_spheroid', 'eta_spheroid'):
        assert weights['bulge'][k] > 0.0, k
    for g in ('disk', 'bulge'):
        for k, v in phase_space[g].items():
            assert v == 0.0, k


def test_potential_parameters_reach_the_tracers_through_the_df_and_the_mapping(
        fake_mapper, all_params):
    """The potential enters the disk DF (R_c, Omega, kappa, nu), the mass normalisation
    and the surrogate's input. The halo and bulge-shape parameters reach the weights only
    through the disk DF, so this checks the frequencies are differentiated."""
    pot, disk, bulge = all_params
    params_log = params_to_log(pot, disk, bulge)

    def disk_weights(p):
        return _tracers(fake_mapper, p)[6][:N_DISK] / 1e10

    jac = jax.jacfwd(disk_weights)(params_log)['pot']
    for k in ('M_halo', 'a_halo', 'a_disk', 'b_disk', 'a_bulge'):
        assert float(jnp.linalg.norm(jac[k])) > 0.0, k

    # FakeMapper's radii scale with a_disk and its circular speed with M_halo and M_disk;
    # the surrogate input must carry those gradients to the positions and velocities.
    positions = _jacobian_norms(fake_mapper, all_params, lambda t: jnp.stack(t[:3]))
    velocities = _jacobian_norms(fake_mapper, all_params, lambda t: jnp.stack(t[3:6]))
    assert positions['pot']['a_disk'] > 0.0
    for k in ('M_halo', 'M_disk', 'a_disk'):
        assert velocities['pot'][k] > 0.0, k


def test_bin_maps_gradient_matches_finite_differences():
    """The observing stage: the maps are differentiable in positions, velocities and
    weights, including the ratio maps v_rot and sigma. Only populated pixels are scored,
    as in the loss: in a pixel holding just kernel tails the variance E[v^2] - E[v]^2 is
    pure cancellation roundoff, and so is a finite difference of its sigma."""
    rng = np.random.default_rng(0)
    n = 400
    with jax.enable_x64(True):
        x = jnp.asarray(rng.normal(0.0, 4.0, n))
        z = jnp.asarray(rng.normal(0.0, 1.5, n))
        v = jnp.asarray(rng.normal(100.0, 60.0, n))
        w = jnp.asarray(rng.uniform(0.5, 1.5, n)) * 1e8
        dirs = [jnp.asarray(rng.normal(size=n)) for _ in range(4)]

        def maps(t):
            return bin_maps(x + t * dirs[0], z + t * dirs[1], v + 10.0 * t * dirs[2],
                            w * (1.0 + 0.1 * t * dirs[3]), grid_size=10, soft_bin_h=0.8)

        m0 = maps(0.0)['mass']
        populated = m0 > 1e-3 * jnp.max(m0)

        def scalar(t):
            m = maps(t)
            return jnp.sum(jnp.where(populated, jnp.log10(m['mass']) + m['v_rot'] / 100.0
                                     + m['sigma'] / 100.0, 0.0))

        grad = float(jax.grad(scalar)(0.0))
        h = 1e-6
        fd = (float(scalar(h)) - float(scalar(-h))) / (2 * h)
    assert np.isclose(grad, fd, rtol=1e-6), (grad, fd)


def test_poisson_penalty_gradient_matches_finite_differences(fake_mapper, all_params):
    """The self-consistency stage: the penalty is differentiable in the tracers (density
    side) and in the potential parameters (analytic side, a Laplacian of Phi)."""
    pot, disk, bulge = all_params
    tracers = _tracers(fake_mapper, params_to_log(pot, disk, bulge))
    with jax.enable_x64(True):
        x, y, z, _, _, _, w = (jnp.asarray(a, dtype=jnp.float64) for a in tracers)
        rng = np.random.default_rng(1)
        dx = jnp.asarray(rng.normal(size=x.shape))
        dw = jnp.asarray(rng.normal(size=w.shape))
        args = jnp.asarray(pot_params_to_tuple(pot), dtype=jnp.float64)
        dlog_args = jnp.asarray(rng.normal(size=args.shape))

        def penalty(t):
            return compute_poisson_penalty(
                x + t * dx, y, z, w * (1.0 + 0.1 * t * dw), baryonic_potential_raw,
                tuple(args * jnp.exp(0.1 * t * dlog_args)), **POISSON_KW)

        grad = float(jax.grad(penalty)(0.0))
        h = 1e-6
        fd = (float(penalty(h)) - float(penalty(-h))) / (2 * h)
    assert grad != 0.0
    assert np.isclose(grad, fd, rtol=1e-5), (grad, fd)


# ==============================================================================
# OPTIMIZATION
# ==============================================================================
def test_proposal_params_default_to_the_sampled_parameters(fake_mapper, all_params):
    pot, disk, bulge = all_params
    kw = dict(prng_seed=MODEL_SEED, N_disk=N_DISK, N_bulge=N_BULGE)
    default = sample_and_map_particles(fake_mapper, pot, disk, bulge, **kw)
    explicit = sample_and_map_particles(fake_mapper, pot, disk, bulge,
                                        proposal_params=(pot, disk, bulge), **kw)
    for a, b in zip(default, explicit):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_fixed_proposal_params_keep_the_candidate_actions(fake_mapper, all_params):
    """With the proposals built from fixed parameters, a DF parameter changes only the
    weights. With the default (proposals rebuilt from the sampled parameters) the
    candidate actions, and so the positions, change as well: a different Monte Carlo draw."""
    pot, disk, bulge = all_params
    kw = dict(prng_seed=MODEL_SEED, N_disk=N_DISK, N_bulge=N_BULGE)
    hotter = dict(disk, Rd=1.2 * disk['Rd'], sigmaR0_R0=1.2 * disk['sigmaR0_R0'])
    base = sample_and_map_particles(fake_mapper, pot, disk, bulge, **kw)
    fixed = sample_and_map_particles(fake_mapper, pot, hotter, bulge,
                                     proposal_params=(pot, disk, bulge), **kw)
    rebuilt = sample_and_map_particles(fake_mapper, pot, hotter, bulge, **kw)

    np.testing.assert_array_equal(np.asarray(base[0]), np.asarray(fixed[0]))
    assert not np.array_equal(np.asarray(base[6]), np.asarray(fixed[6]))
    assert not np.array_equal(np.asarray(base[0][:N_DISK]), np.asarray(rebuilt[0][:N_DISK]))


@pytest.mark.parametrize("refresh", [0, -3])
def test_fit_rejects_a_non_positive_proposal_refresh(fake_mapper, all_params, refresh):
    pot, disk, bulge = all_params
    obs = make_observation(fake_mapper, pot, disk, bulge, prng_seed=MODEL_SEED, **CFG)
    with pytest.raises(ValueError):
        fit(fake_mapper, obs, pot, disk, bulge, n_steps=1, proposal_refresh=refresh, **CFG)


def test_fit_with_fixed_proposals_recovers_the_truth(fake_mapper, all_params):
    """Noise-free twin experiment: the mock is drawn through the same proposals and seed the
    fit uses, so the data terms vanish at the truth and nowhere else. From 25% off in a
    disk-DF and a potential parameter, the fit must come back to the truth."""
    pot, disk, bulge = all_params
    free = ('Rd', 'M_disk')
    frozen = tuple(k for grp in (pot, disk, bulge) for k in grp if k not in free)
    pot0, disk0 = dict(pot, M_disk=1.25 * pot['M_disk']), dict(disk, Rd=1.25 * disk['Rd'])
    obs = make_observation(fake_mapper, pot, disk, bulge, prng_seed=MODEL_SEED,
                           proposal_params=(pot0, disk0, bulge), **CFG)
    res = fit(fake_mapper, obs, pot0, disk0, bulge, prng_seed=MODEL_SEED,
              loss_weights=(1.0, 1.0, 1.0, 0.0), learning_rate=0.02, n_steps=150,
              frozen_params=frozen, proposal_refresh=None, **CFG)

    assert res['nan_steps'] == 0
    assert res['history']['loss'][-1] < 1e-3 * res['history']['loss'][0]
    for got, true in ((res['pot_params']['M_disk'], pot['M_disk']),
                      (res['disk_df_params']['Rd'], disk['Rd'])):
        assert abs(np.log(float(got) / true)) < 0.1 * np.log(1.25), (got, true)
