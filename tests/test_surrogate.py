"""Tests of the Phoenix surrogate (phoenix.surrogate).

The symmetry tests use random weights: the symmetries are built into the architecture, so they
must hold for any network. The accuracy test runs only once a trained network is installed.
"""
import json
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.serialization import to_bytes

from phoenix.distribution_functions.frequencies import Rc_from_Lz
from phoenix.potentials.combined import total_potential_raw
from phoenix.surrogate import model
from phoenix.surrogate.mapper import DEFAULT_WEIGHTS, PhoenixMapper

POT = jnp.array([10.0, 20.0, 0.5, 3.0, 0.3, 0.1, 1.0])     # network convention (1e11 Msun)
POT_PHYS = (1e12, 20.0, 5e10, 3.0, 0.3, 1e10, 1.0)


def random_params(hidden=32, blocks=2, seed=0):
    """A small CoefficientNet with random weights, including a non-zero output layer."""
    net = model.CoefficientNet(hidden=hidden, blocks=blocks)
    params = dict(net.init(jax.random.PRNGKey(seed), jnp.zeros((1, model.N_FEATURES)))["params"])
    last = sorted(k for k in params if k.startswith("Dense"))[-1]   # zero-initialised output
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed + 1))
    params[last] = {"kernel": 0.3 * jax.random.normal(k1, params[last]["kernel"].shape),
                    "bias": 0.3 * jax.random.normal(k2, params[last]["bias"].shape)}
    return net, params


@pytest.fixture(scope="module")
def surrogate():
    """The full map (J, theta, potential) -> (x, v) with random weights, jitted."""
    net, params = random_params()
    mean, std = jnp.zeros(model.N_FEATURES), jnp.ones(model.N_FEATURES)
    return jax.jit(lambda J, th, p: model.forward(net, params, mean, std, J, th, p))


@pytest.fixture(scope="module")
def orbits():
    """300 random orbits, prograde and retrograde: actions, angles and the potential POT."""
    rng = np.random.default_rng(0)
    n = 300
    J = jnp.asarray(np.column_stack([rng.exponential(50, n), rng.exponential(20, n),
                                     rng.uniform(-3000, 3000, n)]))
    th = jnp.asarray(rng.uniform(0, 2 * np.pi, (n, 3)))
    return J, th, jnp.tile(POT, (n, 1))


def test_lz_equals_jphi(surrogate, orbits):
    J, th, p = orbits
    xv = surrogate(J, th, p)
    Lz = xv[:, 0] * xv[:, 4] - xv[:, 1] * xv[:, 3]
    np.testing.assert_allclose(Lz, J[:, 2], rtol=1e-4, atol=1e-3)


def test_axisymmetry(surrogate, orbits):
    J, th, p = orbits
    a = 0.9
    xv, xv2 = surrogate(J, th, p), surrogate(J, th.at[:, 2].add(a), p)
    c, s = np.cos(a), np.sin(a)
    rot = jnp.column_stack([c * xv[:, 0] - s * xv[:, 1], s * xv[:, 0] + c * xv[:, 1], xv[:, 2],
                            c * xv[:, 3] - s * xv[:, 4], s * xv[:, 3] + c * xv[:, 4], xv[:, 5]])
    np.testing.assert_allclose(xv2, rot, atol=2e-3)


def test_retrograde_orbits_are_mirror_images(surrogate, orbits):
    J, th, p = orbits
    xv = surrogate(J, th, p)
    mirrored = surrogate(J.at[:, 2].multiply(-1), th.at[:, 2].multiply(-1), p)
    np.testing.assert_allclose(mirrored, xv * jnp.array([1, -1, 1, 1, -1, 1]), atol=1e-4)


def test_midplane_reflection(surrogate, orbits):
    J, th, p = orbits
    xv = surrogate(J, th, p)
    np.testing.assert_allclose(surrogate(J, th.at[:, 1].add(np.pi), p),
                               xv * jnp.array([1, 1, -1, 1, 1, -1]), atol=2e-3)


def test_time_reversal_mirror(surrogate, orbits):
    J, th, p = orbits
    xv = surrogate(J, th, p)
    thT = jnp.column_stack([-th[:, 0], np.pi - th[:, 1], -th[:, 2]])
    np.testing.assert_allclose(surrogate(J, thT, p), xv * jnp.array([1, -1, 1, -1, 1, -1]), atol=2e-3)


def test_circular_and_planar_orbits_are_exact(surrogate, orbits):
    J, th, p = orbits
    xc = surrogate(J.at[:, 0].set(0.0).at[:, 1].set(0.0), th, p)
    R = jnp.hypot(xc[:, 0], xc[:, 1])
    Rc = Rc_from_Lz(total_potential_raw, jnp.abs(J[:, 2]), 8.0, *POT_PHYS)
    np.testing.assert_allclose(R, Rc, rtol=1e-4, atol=1e-3)
    v_rad = (xc[:, 0] * xc[:, 3] + xc[:, 1] * xc[:, 4]) / R
    np.testing.assert_allclose(v_rad, 0.0, atol=1e-2)
    assert float(jnp.abs(xc[:, 2]).max()) == 0.0 and float(jnp.abs(xc[:, 5]).max()) == 0.0
    xp = surrogate(J.at[:, 1].set(0.0), th, p)
    assert float(jnp.abs(xp[:, 2]).max()) == 0.0 and float(jnp.abs(xp[:, 5]).max()) == 0.0


def test_untrained_network_is_the_epicyclic_approximation(orbits):
    """A zero output layer gives the epicycle: R = R_c - a_R cos(theta_R), z = a_z sin(theta_z)."""
    J, th, p = orbits
    net = model.CoefficientNet(hidden=16, blocks=1)
    params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, model.N_FEATURES)))["params"]
    cold = jnp.column_stack([jnp.full(len(J), 1.0), jnp.full(len(J), 0.5), jnp.abs(J[:, 2]) + 500.0])
    xv = model.forward(net, params, jnp.zeros(model.N_FEATURES), jnp.ones(model.N_FEATURES), cold, th, p)
    phys = model.orbit_physics(cold, model.potential_to_physical(p))
    np.testing.assert_allclose(xv[:, 2], phys["a_z"] * jnp.sin(th[:, 1]), rtol=1e-4, atol=1e-6)
    R = jnp.hypot(xv[:, 0], xv[:, 1])
    X0 = phys["Rc"] - phys["a_R"] * jnp.cos(th[:, 0])
    Y0 = 2 * phys["Omega"] / phys["kappa"] * phys["a_R"] * jnp.sin(th[:, 0])
    np.testing.assert_allclose(R, jnp.hypot(X0, Y0), rtol=1e-4)


def test_training_targets_invert_the_output_transform(orbits):
    """physical_to_frame (training targets) is the inverse of frame_to_physical (inference)."""
    J, th, _ = orbits
    frame = jnp.asarray(np.random.default_rng(1).normal(size=(len(J), 6)))
    xv = model.frame_to_physical(frame, J, th)
    np.testing.assert_allclose(model.physical_to_frame(xv, J, th), frame, atol=1e-5)


def test_gradients_are_finite(surrogate, orbits):
    J, th, _ = orbits
    g = jax.grad(lambda pv: jnp.sum(surrogate(J, th, jnp.tile(pv, (len(J), 1))) ** 2))(POT)
    assert np.all(np.isfinite(g)) and np.any(g != 0)
    gJ = jax.grad(lambda JJ: jnp.sum(surrogate(JJ, th, jnp.tile(POT, (len(J), 1))) ** 2))(J)
    assert np.all(np.isfinite(gJ))


def _write(tmp_path, net, params, hidden, blocks, training_box=None):
    """Saves `params` with metadata claiming `hidden` x `blocks` and the potential box
    `training_box` (default: an M_halo range only); returns the msgpack path."""
    path = tmp_path / "net.msgpack"
    path.write_bytes(to_bytes(params))
    meta = {"architecture": model.ARCHITECTURE, "hidden": hidden, "blocks": blocks,
            "feature_mean": [0.0] * model.N_FEATURES, "feature_std": [1.0] * model.N_FEATURES,
            "j_max": [2500.0, 2500.0, 7000.0],
            "training_box": training_box or {"M_halo": [3e11, 5e12]}}
    path.with_suffix(".json").write_text(json.dumps(meta))
    return path


def test_mapper_loads_saved_weights(tmp_path, orbits):
    net, params = random_params(hidden=32, blocks=2)
    mapper = PhoenixMapper(_write(tmp_path, net, params, 32, 2))
    J, th, p = orbits
    direct = model.forward(net, params, jnp.zeros(model.N_FEATURES), jnp.ones(model.N_FEATURES), J, th, p)
    np.testing.assert_allclose(mapper.map_to_phase_space(J, th, p), direct, rtol=1e-5, atol=1e-4)
    assert mapper.architecture == model.ARCHITECTURE
    assert mapper.j_max == (2500.0, 2500.0, 7000.0)
    assert mapper.training_bounds["M_halo"] == (3e11, 5e12)


def test_mapper_rejects_weights_of_another_architecture(tmp_path):
    net, params = random_params(hidden=32, blocks=2)
    path = _write(tmp_path, net, params, 64, 2)     # metadata says hidden=64
    with pytest.raises(ValueError, match="do not match"):
        PhoenixMapper(path)


def test_mapper_rejects_an_unknown_architecture(tmp_path):
    """Metadata of any architecture but the symmetric network are rejected."""
    net, params = random_params(hidden=32, blocks=2)
    path = _write(tmp_path, net, params, 32, 2)
    meta = json.loads(path.with_suffix(".json").read_text())
    path.with_suffix(".json").write_text(json.dumps(dict(meta, architecture="plain_mlp")))
    with pytest.raises(ValueError, match="Unknown surrogate architecture"):
        PhoenixMapper(path)


def test_mapper_without_an_installed_network_says_how_to_train_one(tmp_path, monkeypatch):
    """Without installed weights there is nothing to fall back to: a clear error instead."""
    from phoenix.surrogate import mapper as mapper_module
    monkeypatch.setattr(mapper_module, "DEFAULT_WEIGHTS", tmp_path / "missing.msgpack")
    with pytest.raises(FileNotFoundError, match="phoenix.surrogate.train --install"):
        PhoenixMapper()
    with pytest.raises(FileNotFoundError, match="phoenix.surrogate.train --install"):
        mapper_module.installed_metadata()


def test_data_generation_and_training_end_to_end(tmp_path):
    """phoenix.surrogate.data writes a file that phoenix.surrogate.train can fit, and the result loads."""
    pytest.importorskip("agama")
    pytest.importorskip("scipy")
    from phoenix.surrogate import data, train
    out = tmp_path / "data.h5"
    data.generate(str(out), n_potentials=8, counts={"disk": 150, "spheroid": 100, "broad": 50},
                  processes=2, seed=3)
    d, attrs = train.load_data(out)
    assert np.all(np.isfinite(d["xv"])) and len(d["xv"]) > 1000
    assert np.all(np.abs(d["actions"]) <= np.asarray(attrs["j_max"]))
    # every potential in its own split, train/val/test drawn per potential
    d["split"][:] = [0, 0, 0, 0, 0, 0, 1, 2]
    import h5py
    with h5py.File(out, "a") as f:
        f["split"][:] = d["split"]
    run = tmp_path / "run"
    train.main(["--data", str(out), "--out", str(run), "--epochs", "1", "--batch", "256",
                "--hidden", "16", "--blocks", "1", "--gpus", "0", "--warmup", "5"])
    meta = json.loads((run / "phoenix_surrogate.json").read_text())
    assert meta["architecture"] == model.ARCHITECTURE and len(meta["feature_mean"]) == model.N_FEATURES
    mapper = PhoenixMapper(run / "phoenix_surrogate.msgpack")
    xv = mapper.map_to_phase_space(d["actions"][:50], d["angles"][:50], jnp.tile(POT, (50, 1)))
    assert np.all(np.isfinite(xv))


@pytest.mark.skipif(not DEFAULT_WEIGHTS.exists(), reason="no trained surrogate installed yet")
def test_installed_surrogate_matches_agama():
    """The installed network against Agama at the toy galaxy's potential (not a training potential)."""
    pytest.importorskip("agama")
    from phoenix.surrogate.validate import compare_with_agama
    mapper = PhoenixMapper()
    rep = compare_with_agama(mapper, n_disk=1000, n_spheroid=1000, n_jacobian=200)
    assert rep["disk"]["dx_kpc"]["median"] < 0.05 and rep["disk"]["dv_kms"]["median"] < 3.0
    assert rep["bulge"]["dx_kpc"]["median"] < 0.05 and rep["bulge"]["dv_kms"]["median"] < 6.0
    for comp in ("disk", "bulge"):
        assert rep[comp]["round_trip_rel"]["JR"]["median"] < 0.05
        assert rep[comp]["round_trip_rel"]["Jz"]["median"] < 0.05
        assert rep[comp]["abs_log10_det"]["median"] < 0.03


def test_mapper_warns_outside_the_training_box(tmp_path):
    """A potential outside `training_bounds` (here no bulge) is extrapolation: warn, for
    concrete inputs; inside jit or a gradient there is nothing to check."""
    net, params = random_params(hidden=32, blocks=2)
    box = {"M_halo": [5e11, 3e12], "M_bulge": [2.5e8, 6e10]}
    mapper = PhoenixMapper(_write(tmp_path, net, params, 32, 2, training_box=box))
    J, th = jnp.ones((3, 3)) * 100.0, jnp.ones((3, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mapper.map_to_phase_space(J, th, jnp.tile(POT, (3, 1)))        # inside: silent
    with pytest.warns(UserWarning, match="M_bulge"):
        mapper.map_to_phase_space(J, th, jnp.tile(POT.at[5].set(0.0), (3, 1)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        jax.grad(lambda p: jnp.sum(mapper.map_to_phase_space(J, th, jnp.tile(p, (3, 1)))))(POT)
