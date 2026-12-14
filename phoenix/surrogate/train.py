"""
Training of the Phoenix surrogate on data made by `phoenix.surrogate.data`.

Usage (on a GPU machine; `autocvd` picks a free GPU):

    eval $(autocvd -n 1) python -m phoenix.surrogate.train \\
        --data data/surrogate/phoenix_surrogate_data.h5 --out runs/surrogate_v2

or let the script call autocvd itself (`--gpus 1`, the default, does so when
CUDA_VISIBLE_DEVICES is not set and autocvd is installed). `scripts/train_surrogate.sh` wraps this.

The network (`phoenix.surrogate.model`) is fitted in the prograde frame of each orbit, with the
residuals of (X, Y, z, VX, VY, Vz) measured in units of the orbit's epicycle amplitudes (Huber
loss), so cold and hot orbits get the same relative accuracy. Validation uses potentials that are
not in the training set. The run writes `<out>/phoenix_surrogate.msgpack` and
`<out>/phoenix_surrogate.json` (the best epoch by validation loss); `--install` also copies them
into phoenix/surrogate/weights/, which makes them the default `PhoenixMapper()`.
"""
import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def _select_gpus(n):
    """Pick n free GPUs with autocvd unless CUDA_VISIBLE_DEVICES is already set."""
    if n <= 0 or "CUDA_VISIBLE_DEVICES" in os.environ:
        return
    try:
        from autocvd import autocvd
    except ImportError:
        print("autocvd is not installed; JAX uses whatever GPU it finds "
              "(pip install autocvd, or run `eval $(autocvd -n 1) python -m ...`).", flush=True)
        return
    try:
        autocvd(num_gpus=n)
    except OSError as e:          # no GPUs installed
        print(f"autocvd: {e} Training on the CPU.", flush=True)


def load_data(path, max_potentials=None):
    """
    The training file as numpy arrays (float32), with its attributes.

    Args:
        path: HDF5 file written by `phoenix.surrogate.data`.
        max_potentials: Keep only the points of the first `max_potentials` potentials.

    Returns:
        (d, attrs): `d` holds the per-point 'actions', 'angles', 'xv', 'component', 'pot_id'
        and the per-potential 'potentials' and 'split'; `attrs` the file's attributes.
    """
    import h5py
    import numpy as np
    with h5py.File(path, "r") as f:
        pot_id = f["pot_id"][:]
        keep = slice(None)
        if max_potentials is not None:
            keep = pot_id < max_potentials
            pot_id = pot_id[keep]
        d = {k: f[k][:][keep].astype(np.float32) for k in ("actions", "angles", "xv")}
        d["component"] = f["component"][:][keep]
        d["pot_id"] = pot_id
        d["potentials"] = f["potentials"][:]
        d["split"] = f["split"][:]
        attrs = {k: f.attrs[k] for k in f.attrs}
    return d, attrs


def preprocess(actions, angles, xv, pot_phys, chunk=65536):
    """
    Features, frame quantities, targets and loss scales of every row (numpy float32).

    Args:
        actions, angles, xv: (N, 3), (N, 3) and (N, 6) arrays of the training points.
        pot_phys: (N, 7) potential of each point, in physical units.
        chunk: Rows per jitted batch (the last one is padded, so there is one compilation).

    Returns:
        [features (N, N_FEATURES), aux (N, 2 + len(AUX_KEYS)): theta_R, theta_z and the
        orbit quantities of AUX_KEYS, targets (N, 6) in the prograde frame, loss scales (N, 6)].
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    from phoenix.surrogate import model

    @jax.jit
    def one(a, t, x, p):
        """The four outputs for one chunk of rows."""
        phys = model.orbit_physics(a, p)
        aux = jnp.column_stack([t[:, 0], t[:, 1]] + [phys[k] for k in AUX_KEYS])
        return (model.features(t, p, phys), aux,
                model.physical_to_frame(x, a, t), model.loss_scales(phys))

    n = len(actions)
    outs = [[], [], [], []]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        pad = chunk - (e - s)        # fixed shapes: one compilation
        args = [np.concatenate([a[s:e], np.repeat(a[e - 1:e], pad, axis=0)]) for a in
                (actions, angles, xv, pot_phys)]
        for o, r in zip(outs, one(*args)):
            o.append(np.asarray(r)[:e - s])
    return [np.concatenate(o).astype(np.float32) for o in outs]


# Columns 2.. of the aux array; columns 0, 1 are theta_R and theta_z.
AUX_KEYS = ("Rc", "Rf", "Omega", "kappa", "nu", "a_R", "a_z", "s_R", "s_v", "Lp")


def _phys_from_aux(aux):
    """The orbit quantities `model.frame_prediction` needs, from columns 2.. of the aux array."""
    return {k: aux[:, i + 2] for i, k in enumerate(AUX_KEYS)}


def _git_commit():
    """Short hash of the checked-out commit, recorded in the metadata (None outside git)."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=Path(__file__).parent, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main(argv=None):
    """
    Trains a network on a training file and writes it with its metadata (see the module
    docstring); `python -m phoenix.surrogate.train --help` lists the options.
    """
    ap = argparse.ArgumentParser(description="Train the Phoenix surrogate.")
    ap.add_argument("--data", required=True, help="HDF5 file from phoenix.surrogate.data")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3, help="peak learning rate")
    ap.add_argument("--warmup", type=int, default=2000, help="warm-up steps")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--huber", type=float, default=0.1, help="Huber delta in units of the epicycle amplitude")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpus", type=int, default=1, help="GPUs to pick with autocvd (0: do not call it)")
    ap.add_argument("--max-potentials", type=int, default=None, help="use only the first N potentials (tests)")
    ap.add_argument("--val-max-rows", type=int, default=400_000)
    ap.add_argument("--patience", type=int, default=0, help="stop after N epochs without improvement (0: never)")
    ap.add_argument("--matmul-precision", default="highest", choices=("default", "high", "highest"),
                    help="'highest' avoids TF32 on Ampere GPUs, which limits the accuracy")
    ap.add_argument("--install", action="store_true",
                    help="copy the result into phoenix/surrogate/weights/ (the package default)")
    args = ap.parse_args(argv)

    _select_gpus(args.gpus)

    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax.serialization import to_bytes

    import phoenix
    from phoenix.surrogate import model
    from phoenix.surrogate.mapper import WEIGHTS_DIR

    jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    print(f"JAX devices: {jax.devices()}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    t0 = time.time()
    d, attrs = load_data(args.data, args.max_potentials)
    pot_phys = d["potentials"][d["pot_id"]].astype(np.float32)
    feats, aux, target, scale = preprocess(d["actions"], d["angles"], d["xv"], pot_phys)
    split = d["split"][d["pot_id"]]
    good = np.isfinite(feats).all(1) & np.isfinite(aux).all(1) & np.isfinite(target).all(1)
    idx = {name: np.flatnonzero((split == s) & good) for s, name in enumerate(("train", "val", "test"))}
    print(f"{len(feats):,} rows ({(~good).sum()} non-finite dropped): "
          + ", ".join(f"{k} {len(v):,}" for k, v in idx.items())
          + f"; preprocessing {time.time() - t0:.0f} s", flush=True)
    if len(idx["train"]) == 0 or len(idx["val"]) == 0:
        raise SystemExit("Need training and validation potentials; use more potentials.")

    feat_mean = feats[idx["train"]].mean(0)
    feat_std = np.maximum(feats[idx["train"]].std(0), 1e-6)
    feats = (feats - feat_mean) / feat_std
    component = d["component"]
    comp_names = json.loads(attrs["components"])

    rng = np.random.default_rng(args.seed)
    val_rows = idx["val"] if len(idx["val"]) <= args.val_max_rows else np.sort(
        rng.choice(idx["val"], args.val_max_rows, replace=False))

    dev = {k: jax.device_put(v) for k, v in (("feats", feats), ("aux", aux), ("target", target),
                                              ("scale", scale))}
    train_idx = jax.device_put(idx["train"].astype(np.int32))

    # ----------------------------------------------------------------- model
    net = model.CoefficientNet(hidden=args.hidden, blocks=args.blocks)
    params = net.init(jax.random.PRNGKey(args.seed), jnp.zeros((1, model.N_FEATURES)))["params"]
    steps_per_epoch = len(idx["train"]) // args.batch
    if steps_per_epoch == 0:
        raise SystemExit("Batch larger than the training set.")
    total = steps_per_epoch * args.epochs
    schedule = optax.warmup_cosine_decay_schedule(0.0, args.lr, min(args.warmup, total // 10 + 1),
                                                  total, end_value=args.lr * 1e-3)
    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adamw(schedule, weight_decay=args.weight_decay))
    opt_state = opt.init(params)

    def residuals(params, f, a, t, s):
        """Residuals of the prograde-frame prediction: absolute, and in units of the loss scales."""
        coeffs = net.apply({"params": params}, f)
        frame = model.frame_prediction(coeffs, a[:, :2], _phys_from_aux(a))
        return frame - t, (frame - t) / s

    def loss_fn(params, f, a, t, s):
        """Mean Huber loss of the scaled residuals, in units of the Huber delta."""
        _, r = residuals(params, f, a, t, s)
        return jnp.mean(optax.huber_loss(r, delta=args.huber)) / args.huber

    @jax.jit
    def train_step(params, opt_state, perm, i, feats, aux, target, scale):
        """One optimizer step on batch i of the permutation `perm`."""
        rows = jax.lax.dynamic_slice(perm, (i * args.batch,), (args.batch,))
        loss, grads = jax.value_and_grad(loss_fn)(params, feats[rows], aux[rows], target[rows], scale[rows])
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def eval_chunk(params, f, a, t, s):
        """Per-row loss, position error (kpc) and velocity error (km/s)."""
        diff, r = residuals(params, f, a, t, s)
        loss = jnp.mean(optax.huber_loss(r, delta=args.huber), axis=1) / args.huber
        return loss, jnp.linalg.norm(diff[:, :3], axis=1), jnp.linalg.norm(diff[:, 3:], axis=1)

    def evaluate(params, rows, chunk=65536):
        """Mean loss and, per component, median and 90th-percentile errors over `rows`."""
        losses, dx, dv = [], [], []
        for s in range(0, len(rows), chunk):
            r = rows[s:s + chunk]
            l, x, v = eval_chunk(params, feats[r], aux[r], target[r], scale[r])
            losses.append(np.asarray(l)); dx.append(np.asarray(x)); dv.append(np.asarray(v))
        losses, dx, dv = np.concatenate(losses), np.concatenate(dx), np.concatenate(dv)
        metrics = {"loss": float(losses.mean())}
        for c, name in enumerate(comp_names):
            sel = component[rows] == c
            if sel.any():
                metrics[name] = {
                    "dx_median_kpc": float(np.median(dx[sel])), "dx_p90_kpc": float(np.quantile(dx[sel], 0.9)),
                    "dv_median_kms": float(np.median(dv[sel])), "dv_p90_kms": float(np.quantile(dv[sel], 0.9)),
                }
        return metrics

    def summary(m):
        """The median errors of `evaluate` per component, as one line."""
        return " | ".join(f"{n}: {m[n]['dx_median_kpc']:.3f} kpc {m[n]['dv_median_kms']:.2f} km/s"
                          for n in comp_names if n in m)

    m0 = evaluate(params, val_rows)
    print(f"epicyclic approximation (untrained): val loss {m0['loss']:.4f} | {summary(m0)}", flush=True)

    # ---------------------------------------------------------------- train
    history, best, best_loss, stale = [], None, np.inf, 0
    key = jax.random.PRNGKey(args.seed + 1)
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        key, sub = jax.random.split(key)
        perm = jax.random.permutation(sub, train_idx)
        train_loss = 0.0
        for i in range(steps_per_epoch):
            params, opt_state, loss = train_step(params, opt_state, perm, i, dev["feats"], dev["aux"],
                                                 dev["target"], dev["scale"])
            train_loss += loss
        train_loss = float(train_loss) / steps_per_epoch
        if not np.isfinite(train_loss):
            raise SystemExit(f"Non-finite training loss in epoch {epoch}.")
        m = evaluate(params, val_rows)
        history.append({"epoch": epoch, "train_loss": train_loss, "val": m, "seconds": time.time() - t_ep})
        improved = m["loss"] < best_loss
        if improved:
            best_loss, best, stale = m["loss"], jax.device_get(params), 0
        else:
            stale += 1
        print(f"epoch {epoch:3d}/{args.epochs}  train {train_loss:.5f}  val {m['loss']:.5f}"
              f"{' *' if improved else '  '}  {summary(m)}  ({time.time() - t_ep:.0f} s)", flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=1))
        if args.patience and stale >= args.patience:
            print(f"No improvement for {args.patience} epochs; stopping.", flush=True)
            break

    test = evaluate(best, idx["test"]) if len(idx["test"]) else None
    if test is not None:
        print(f"test (unseen potentials): loss {test['loss']:.5f} | {summary(test)}", flush=True)

    # ----------------------------------------------------------------- save
    box = json.loads(attrs["box"])
    meta = {
        "architecture": model.ARCHITECTURE,
        "hidden": args.hidden, "blocks": args.blocks,
        "feature_names": list(model.FEATURE_NAMES),
        "feature_mean": feat_mean.tolist(), "feature_std": feat_std.tolist(),
        "j_max": [float(v) for v in attrs["j_max"]],
        "r_max": float(attrs["r_max"]),
        "training_box": {k: [float(lo), float(hi)] for k, (lo, hi) in box.items()},
        "data": {"file": str(Path(args.data).resolve()), "rows": int(len(feats)),
                 "potentials": int(len(np.unique(d["pot_id"]))),
                 "train_rows": int(len(idx["train"])), "val_rows": int(len(idx["val"])),
                 "test_rows": int(len(idx["test"]))},
        "training": {k: v for k, v in vars(args).items() if k not in ("data", "out", "install")},
        "untrained_val": m0, "best_val": min(history, key=lambda h: h["val"]["loss"])["val"],
        "test": test,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phoenix_version": phoenix.__version__, "git_commit": _git_commit(),
    }
    (out / "phoenix_surrogate.msgpack").write_bytes(to_bytes(best))
    (out / "phoenix_surrogate.json").write_text(json.dumps(meta, indent=1))
    print(f"Saved {out / 'phoenix_surrogate.msgpack'} and its metadata.", flush=True)
    if args.install:
        for suffix in (".msgpack", ".json"):
            shutil.copy(out / f"phoenix_surrogate{suffix}", WEIGHTS_DIR / f"phoenix_surrogate{suffix}")
        print(f"Installed as the default surrogate in {WEIGHTS_DIR}.", flush=True)


if __name__ == "__main__":
    main()
