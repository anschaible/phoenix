"""
Loading and running the trained Phoenix surrogate.

A surrogate is a pair of files: `<name>.msgpack` (the flax weights) and `<name>.json` (the
metadata: architecture, feature normalisation, the potential box and the action range it was
trained on). `PhoenixMapper()` loads `weights/phoenix_surrogate.*` from this directory, which
`python -m phoenix.surrogate.train --install` writes. Until a network has been trained there it
falls back to the first network (`weights/legacy/`), with a warning: that network does not
conserve L_z, energy or phase-space volume and is ~0.5 kpc / ~15 km/s off Agama.
"""
import json
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import msgpack_restore

from phoenix.potentials.combined import NETWORK_INPUT_SCALE, POTENTIAL_PARAM_NAMES
from phoenix.surrogate import model

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_WEIGHTS = WEIGHTS_DIR / "phoenix_surrogate.msgpack"
LEGACY_WEIGHTS = WEIGHTS_DIR / "legacy" / "phoenix_weights.msgpack"


def _shapes(tree):
    return jax.tree_util.tree_map(lambda a: tuple(np.shape(a)), tree)


def installed_metadata():
    """Metadata of the surrogate `PhoenixMapper()` loads, read without loading the network."""
    path = DEFAULT_WEIGHTS if DEFAULT_WEIGHTS.exists() else LEGACY_WEIGHTS
    return json.loads(path.with_suffix(".json").read_text())


class PhoenixMapper:
    """
    The Phoenix surrogate: maps actions, angles and potential parameters to phase space.

    Args:
        weights_path: msgpack file with the network weights; the metadata are read from the JSON
            file of the same name. Default: the trained surrogate in phoenix/surrogate/weights/,
            or the legacy network if none has been trained yet.
        verbose: print which network is loaded.

    Attributes:
        architecture: 'symmetric_mlp' (see `phoenix.surrogate.model`) or 'legacy_mlp'.
        j_max: (J_R, J_z, |J_phi|) range of the training data (kpc km/s); outside it the
            network extrapolates.
        training_bounds: {potential parameter: (lo, hi)} box of the training potentials.
        meta: the full metadata dict.
    """

    def __init__(self, weights_path=None, verbose=False):
        if weights_path is None:
            weights_path = DEFAULT_WEIGHTS
            if not weights_path.exists():
                warnings.warn(
                    f"No trained surrogate at {DEFAULT_WEIGHTS}; using the legacy network, which is "
                    "~0.5 kpc / ~15 km/s off Agama and breaks L_z, energy and phase-space volume. "
                    "Train one with `python -m phoenix.surrogate.train --install`.",
                    UserWarning, stacklevel=2)
                weights_path = LEGACY_WEIGHTS
        self.weights_path = Path(weights_path)
        meta_path = self.weights_path.with_suffix(".json")
        self.meta = json.loads(meta_path.read_text())
        self.architecture = self.meta["architecture"]

        if self.architecture == model.ARCHITECTURE:
            net = model.CoefficientNet(hidden=self.meta["hidden"], blocks=self.meta["blocks"])
            template = net.init(jax.random.PRNGKey(0), jnp.zeros((1, model.N_FEATURES)))["params"]
            mean = jnp.asarray(self.meta["feature_mean"])
            std = jnp.asarray(self.meta["feature_std"])

            def fn(params, actions, angles, potentials):
                return model.forward(net, params, mean, std, actions, angles, potentials)
        elif self.architecture == "legacy_mlp":
            net = model.LegacySurrogate(hidden_features=self.meta["hidden"],
                                        num_blocks=self.meta["blocks"])
            template = net.init(jax.random.PRNGKey(0), jnp.zeros((1, 16)))["params"]
            stats = np.load(self.weights_path.parent / self.meta["norm_stats"])
            in_mu, in_std, out_mu, out_std = (jnp.asarray(stats[k])
                                              for k in ("in_mu", "in_std", "out_mu", "out_std"))

            def fn(params, actions, angles, potentials):
                inputs = jnp.hstack([actions, jnp.sin(angles), jnp.cos(angles), potentials])
                return net.apply({"params": params}, (inputs - in_mu) / in_std) * out_std + out_mu
        else:
            raise ValueError(f"Unknown surrogate architecture {self.architecture!r} in {meta_path}.")

        params = msgpack_restore(self.weights_path.read_bytes())
        if (jax.tree_util.tree_structure(params) != jax.tree_util.tree_structure(template)
                or _shapes(params) != _shapes(template)):
            raise ValueError(f"The weights in {self.weights_path} do not match the "
                             f"{self.architecture!r} architecture described in {meta_path}.")
        self.params = jax.tree_util.tree_map(jnp.asarray, params)
        self._fn = jax.jit(fn)
        self.j_max = tuple(float(v) for v in self.meta["j_max"])
        self.training_bounds = {k: (float(lo), float(hi))
                                for k, (lo, hi) in self.meta["training_box"].items()}
        # the box in the network's input convention (masses in 1e11 Msun), for the range check
        self._box = {i: (self.training_bounds[k][0] / s, self.training_bounds[k][1] / s)
                     for i, (k, s) in enumerate(zip(POTENTIAL_PARAM_NAMES, NETWORK_INPUT_SCALE))
                     if k in self.training_bounds}
        if verbose:
            print(f"Phoenix surrogate: {self.architecture} from {self.weights_path}")

    def __repr__(self):
        return f"PhoenixMapper(architecture={self.architecture!r}, weights={str(self.weights_path)!r})"

    def map_to_phase_space(self, actions, angles, potentials):
        """
        Maps actions and angles in a potential to phase-space coordinates.

        Args:
            actions: (N, 3) array (J_R, J_z, J_phi) in kpc km/s.
            angles: (N, 3) array (theta_R, theta_z, theta_phi).
            potentials: (N, 7) potential parameters in `POTENTIAL_PARAM_NAMES` order with the
                masses in 1e11 Msun (`phoenix.potentials.combined.network_potential_vector`).

        Returns:
            (N, 6) array (x, y, z, vx, vy, vz) in kpc and km/s. Differentiable in all inputs.

        A potential outside the training box (`training_bounds`) raises a warning when the
        inputs are concrete arrays (not inside jit or a gradient): the network extrapolates
        there, and a zero mass gives NaN.
        """
        self._check_potentials(potentials)
        return self._fn(self.params, jnp.asarray(actions), jnp.asarray(angles), jnp.asarray(potentials))

    def _check_potentials(self, potentials):
        try:
            p = np.asarray(potentials, dtype=float).reshape(-1, len(POTENTIAL_PARAM_NAMES))
        except Exception:          # traced values (jit, grad): not checkable here
            return
        outside = []
        for i, (lo, hi) in self._box.items():
            if p[:, i].min() < lo * (1 - 1e-6) or p[:, i].max() > hi * (1 + 1e-6):
                s = NETWORK_INPUT_SCALE[i]
                outside.append(f"{POTENTIAL_PARAM_NAMES[i]} in [{p[:, i].min() * s:.3g}, "
                               f"{p[:, i].max() * s:.3g}] vs [{lo * s:.3g}, {hi * s:.3g}]")
        if outside:
            warnings.warn("Potential outside the surrogate's training box (the network "
                          "extrapolates; a zero mass gives NaN): " + "; ".join(outside),
                          UserWarning, stacklevel=3)
