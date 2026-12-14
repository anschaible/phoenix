"""
Loading and running the trained Phoenix surrogate.

A surrogate is a pair of files: `<name>.msgpack` (the flax weights) and `<name>.json` (the
metadata: architecture, feature normalisation, the potential box and the action range it was
trained on). `PhoenixMapper()` loads `weights/phoenix_surrogate.*` from this directory, which
`python -m phoenix.surrogate.train --install` writes.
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


def _shapes(tree):
    """The array shapes of a pytree, to check saved weights against an architecture."""
    return jax.tree_util.tree_map(lambda a: tuple(np.shape(a)), tree)


def _installed_weights():
    """The weights `PhoenixMapper()` loads (`DEFAULT_WEIGHTS`); an error if none are installed."""
    if not DEFAULT_WEIGHTS.exists():
        raise FileNotFoundError(
            f"No trained surrogate at {DEFAULT_WEIGHTS}. Train one with "
            "`python -m phoenix.surrogate.train --install` (see the README).")
    return DEFAULT_WEIGHTS


def installed_metadata():
    """Metadata of the surrogate `PhoenixMapper()` loads, read without loading the network."""
    return json.loads(_installed_weights().with_suffix(".json").read_text())


class PhoenixMapper:
    """
    The Phoenix surrogate: maps actions, angles and potential parameters to phase space.

    Args:
        weights_path: msgpack file with the network weights; the metadata are read from the JSON
            file of the same name. Default: the trained surrogate in phoenix/surrogate/weights/
            (`DEFAULT_WEIGHTS`).
        verbose: print which network is loaded.

    Attributes:
        architecture: 'symmetric_mlp', the architecture of `phoenix.surrogate.model`.
        j_max: (J_R, J_z, |J_phi|) range of the training data (kpc km/s); outside it the
            network extrapolates.
        training_bounds: {potential parameter: (lo, hi)} box of the training potentials.
        meta: the full metadata dict.
    """

    def __init__(self, weights_path=None, verbose=False):
        """Loads the weights and metadata and compiles the map; see the class docstring."""
        self.weights_path = Path(_installed_weights() if weights_path is None else weights_path)
        meta_path = self.weights_path.with_suffix(".json")
        self.meta = json.loads(meta_path.read_text())
        self.architecture = self.meta["architecture"]
        if self.architecture != model.ARCHITECTURE:
            raise ValueError(f"Unknown surrogate architecture {self.architecture!r} in {meta_path}; "
                             f"PhoenixMapper loads {model.ARCHITECTURE!r} networks.")

        net = model.CoefficientNet(hidden=self.meta["hidden"], blocks=self.meta["blocks"])
        template = net.init(jax.random.PRNGKey(0), jnp.zeros((1, model.N_FEATURES)))["params"]
        mean = jnp.asarray(self.meta["feature_mean"])
        std = jnp.asarray(self.meta["feature_std"])

        def fn(params, actions, angles, potentials):
            """The surrogate: (N, 3) actions and angles, (N, 7) potentials -> (N, 6)."""
            return model.forward(net, params, mean, std, actions, angles, potentials)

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
        """The architecture and the weights file of the loaded network."""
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
        """Warns if concrete `potentials` (N, 7) lie outside the training box; traced values
        (inside jit or a gradient) cannot be checked and are skipped."""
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
