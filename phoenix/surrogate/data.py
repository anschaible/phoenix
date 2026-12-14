"""
Training data for the Phoenix surrogate, made with Agama.

For each of many potentials (NFW halo + Miyamoto-Nagai disk + Isochrone bulge, the seven
parameters drawn log-uniformly and independently in a box, as a scrambled Sobol sequence),
phase-space points are sampled from three distribution functions in that potential:

- 'disk': a quasi-isothermal disk with random scale length, scale height and dispersions,
- 'spheroid': a double power law with J0 = 10-500 kpc km/s (bulge-like orbits),
- 'broad': a double power law with J0 = 300-3000 kpc km/s (hot orbits up to the action limit).

Their actions and angles are computed with Agama's Staeckel-fudge action finder. Starting from
phase space covers every bound orbit, including the low-L_z, eccentric bulge orbits on which
torus mapping fails, and each orbit family is sampled uniformly in angle. Points with an action
beyond `j_max` or a radius beyond `r_max` are dropped.

Usage (CPU, needs Agama):

    python -m phoenix.surrogate.data --out data/surrogate/phoenix_surrogate_data.h5 --processes 32

The HDF5 file holds one row per point ('actions', 'angles', 'xv' = (x, y, z, vx, vy, vz),
'pot_id', 'component') and one row per potential ('potentials', physical units, and 'split':
0 train, 1 validation, 2 test). Splitting by potential makes the validation measure how the
network generalises to potentials it has not seen. Agama's units: Msun, kpc, km/s.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from datetime import datetime, timezone

import numpy as np

from phoenix.potentials.combined import POTENTIAL_PARAM_NAMES

# Log-uniform box of the training potentials (Msun, kpc). The stellar masses are independent of
# the halo, so a fit bounded to this box stays inside the training data.
DEFAULT_BOX = {
    "M_halo": (3e11, 5e12), "a_halo": (8.0, 50.0),
    "M_disk": (3e9, 2e11), "a_disk": (1.0, 8.0), "b_disk": (0.1, 2.0),
    "M_bulge": (1e8, 8e10), "a_bulge": (0.2, 4.0),
}
DEFAULT_J_MAX = (2500.0, 2500.0, 7000.0)   # J_R, J_z, |J_phi| in kpc km/s
DEFAULT_R_MAX = 100.0                      # kpc
DEFAULT_COUNTS = {"disk": 1000, "spheroid": 700, "broad": 300}
COMPONENTS = ("disk", "spheroid", "broad")
SPLIT_FRACTIONS = (0.9, 0.05, 0.05)        # train, validation, test (per potential)


def sample_potentials(n, box=None, seed=0):
    """(n, 7) potential parameters, log-uniform in `box` (scrambled Sobol sequence)."""
    from scipy.stats import qmc
    box = box or DEFAULT_BOX
    u = qmc.Sobol(d=len(POTENTIAL_PARAM_NAMES), scramble=True, seed=seed).random(n)
    lo = np.log([box[k][0] for k in POTENTIAL_PARAM_NAMES])
    hi = np.log([box[k][1] for k in POTENTIAL_PARAM_NAMES])
    return np.exp(lo + u * (hi - lo))


def agama_potential(params):
    """Agama's version of `phoenix.potentials.combined.total_potential_raw` (Agama must have
    its units set to Msun, kpc, km/s)."""
    import agama
    p = dict(zip(POTENTIAL_PARAM_NAMES, (float(v) for v in params)))
    return agama.Potential(
        agama.Potential(type="NFW", mass=p["M_halo"], scaleRadius=p["a_halo"]),
        agama.Potential(type="MiyamotoNagai", mass=p["M_disk"], scaleRadius=p["a_disk"],
                        scaleHeight=p["b_disk"]),
        agama.Potential(type="Isochrone", mass=p["M_bulge"], scaleRadius=p["a_bulge"]))


def _log_uniform(rng, lo, hi):
    """One number drawn log-uniformly between lo and hi."""
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def random_dfs(pot, rng):
    """The three sampling DFs with random parameters: {component: DistributionFunction}."""
    import agama
    Rdisk = _log_uniform(rng, 1.0, 8.0)
    disk = agama.DistributionFunction(
        type="QuasiIsothermal", potential=pot, Sigma0=1.0, Rdisk=Rdisk,
        Hdisk=_log_uniform(rng, 0.08, 1.5), sigmar0=_log_uniform(rng, 20.0, 300.0),
        Rsigmar=Rdisk * rng.uniform(1.0, 3.0), sigmamin=1.0)

    def dpl(J0, slope_in, slope_out, steepness, aniso):
        """Agama's DoublePowerLaw; aniso = (coefJrIn, coefJzIn, coefJrOut, coefJzOut)."""
        return agama.DistributionFunction(
            type="DoublePowerLaw", norm=1.0, J0=J0, slopeIn=slope_in, slopeOut=slope_out,
            steepness=steepness, coefJrIn=aniso[0], coefJzIn=aniso[1], coefJrOut=aniso[2],
            coefJzOut=aniso[3])

    spheroid = dpl(_log_uniform(rng, 10.0, 500.0), rng.uniform(0.0, 2.5), rng.uniform(3.2, 7.0),
                   _log_uniform(rng, 0.5, 4.0), rng.uniform(0.7, 1.3, 4))
    broad = dpl(_log_uniform(rng, 300.0, 3000.0), rng.uniform(0.0, 1.5), rng.uniform(3.2, 5.0),
                1.0, np.ones(4))
    return {"disk": disk, "spheroid": spheroid, "broad": broad}


def generate_potential(task):
    """
    Samples the points of one potential.

    Args:
        task: (index, potential parameters, seed, counts per component, j_max, r_max).

    Returns:
        (index, dict of arrays or None, message)
    """
    i, params, seed, counts, j_max, r_max = task
    import agama
    agama.setUnits(mass=1, length=1, velocity=1)
    rng = np.random.default_rng(seed)
    try:
        pot = agama_potential(params)
        af = agama.ActionFinder(pot, interp=False)
        dfs = random_dfs(pot, rng)
    except Exception as e:     # Agama raises RuntimeError for unusable potentials
        return i, None, f"potential {i}: setup failed ({e})"

    out = {k: [] for k in ("actions", "angles", "xv", "component")}
    notes = []
    for c, name in enumerate(COMPONENTS):
        if counts[name] <= 0:
            continue
        try:
            xv, _ = agama.GalaxyModel(pot, dfs[name], af).sample(int(counts[name]))
            J, th, _ = af(xv, angles=True)
        except Exception as e:
            notes.append(f"{name} failed ({e})")
            continue
        r = np.linalg.norm(xv[:, :3], axis=1)
        ok = (np.isfinite(J).all(1) & np.isfinite(th).all(1) & np.isfinite(xv).all(1)
              & np.all(np.abs(J) <= np.asarray(j_max), axis=1) & (r <= r_max))
        out["actions"].append(J[ok])
        out["angles"].append(np.mod(th[ok], 2.0 * np.pi))
        out["xv"].append(xv[ok])
        out["component"].append(np.full(ok.sum(), c, dtype=np.int8))
    if not out["actions"]:
        return i, None, f"potential {i}: no samples ({'; '.join(notes)})"
    arrays = {k: np.concatenate(v) for k, v in out.items()}
    return i, arrays, "; ".join(notes)


def _init_worker():
    """Initialises a pool worker with one OpenMP thread: the parallelism comes from the pool."""
    os.environ["OMP_NUM_THREADS"] = "1"


def generate(out, n_potentials=8192, counts=None, j_max=DEFAULT_J_MAX, r_max=DEFAULT_R_MAX,
             box=None, processes=8, seed=0):
    """
    Writes the training set to `out` (HDF5); see the module docstring for its content.

    Args:
        out: Path of the HDF5 file; its directory is created if needed.
        n_potentials: Number of potentials, drawn log-uniformly in `box` (Sobol sequence).
        counts: Points per potential of each component, {'disk': n, 'spheroid': n,
            'broad': n}; default `DEFAULT_COUNTS`. Points beyond `j_max` or `r_max` are
            dropped afterwards, so a potential contributes fewer.
        j_max: Largest (J_R, J_z, |J_phi|) kept, in kpc km/s.
        r_max: Largest radius kept, in kpc.
        box: {parameter: (lo, hi)} box of the potentials; default `DEFAULT_BOX`.
        processes: Worker processes (one potential at a time each).
        seed: Seed of the potentials, of the train/validation/test split and of the DF
            parameters. Agama's sampling of the points is not seeded by it (Agama has its
            own random number generator).

    Returns:
        The path `out`.
    """
    import h5py
    counts = dict(DEFAULT_COUNTS if counts is None else counts)
    box = box or DEFAULT_BOX
    pots = sample_potentials(n_potentials, box, seed)
    split = np.random.default_rng(seed + 1).choice(3, size=n_potentials, p=SPLIT_FRACTIONS)
    tasks = [(i, pots[i], seed * 1_000_003 + i, counts, tuple(j_max), r_max)
             for i in range(n_potentials)]

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    import agama
    t0, n_rows, failed = time.time(), 0, []
    with h5py.File(out, "w") as f:
        dsets = {
            "actions": f.create_dataset("actions", (0, 3), maxshape=(None, 3), dtype="f4", chunks=(65536, 3)),
            "angles": f.create_dataset("angles", (0, 3), maxshape=(None, 3), dtype="f4", chunks=(65536, 3)),
            "xv": f.create_dataset("xv", (0, 6), maxshape=(None, 6), dtype="f4", chunks=(65536, 6)),
            "component": f.create_dataset("component", (0,), maxshape=(None,), dtype="i1", chunks=(65536,)),
            "pot_id": f.create_dataset("pot_id", (0,), maxshape=(None,), dtype="i4", chunks=(65536,)),
        }
        f.create_dataset("potentials", data=pots)
        f.create_dataset("split", data=split.astype(np.int8))
        f.attrs.update({
            "pot_keys": json.dumps(POTENTIAL_PARAM_NAMES), "box": json.dumps(box),
            "j_max": np.asarray(j_max, dtype=float), "r_max": float(r_max),
            "counts": json.dumps(counts), "components": json.dumps(COMPONENTS),
            "seed": int(seed), "agama_version": str(getattr(agama, "__version__", "unknown")),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes, initializer=_init_worker) as pool:
            for done, (i, arrays, note) in enumerate(pool.imap_unordered(generate_potential, tasks, chunksize=4), 1):
                if arrays is None:
                    failed.append(i)
                    print(f"  skipped: {note}", flush=True)
                    continue
                n = len(arrays["actions"])
                for k in ("actions", "angles", "xv", "component"):
                    d = dsets[k]
                    d.resize(n_rows + n, axis=0)
                    d[n_rows:n_rows + n] = arrays[k]
                dsets["pot_id"].resize(n_rows + n, axis=0)
                dsets["pot_id"][n_rows:n_rows + n] = i
                n_rows += n
                if note:
                    print(f"  potential {i}: {note}", flush=True)
                if done % 256 == 0 or done == n_potentials:
                    print(f"{done}/{n_potentials} potentials, {n_rows:,} points, "
                          f"{time.time() - t0:.0f} s", flush=True)
        f.attrs["failed_potentials"] = np.asarray(failed, dtype=np.int64)
    print(f"Wrote {n_rows:,} points from {n_potentials - len(failed)} potentials to {out} "
          f"({len(failed)} failed) in {time.time() - t0:.0f} s.")
    return out


def main(argv=None):
    """Command line of `generate`; `python -m phoenix.surrogate.data --help` lists the options."""
    ap = argparse.ArgumentParser(description="Make the Phoenix surrogate's training data with Agama.")
    ap.add_argument("--out", required=True, help="output HDF5 file")
    ap.add_argument("--n-potentials", type=int, default=8192)
    ap.add_argument("--disk", type=int, default=DEFAULT_COUNTS["disk"], help="disk points per potential")
    ap.add_argument("--spheroid", type=int, default=DEFAULT_COUNTS["spheroid"])
    ap.add_argument("--broad", type=int, default=DEFAULT_COUNTS["broad"])
    ap.add_argument("--j-max", type=float, nargs=3, default=DEFAULT_J_MAX, metavar=("JR", "JZ", "JPHI"))
    ap.add_argument("--r-max", type=float, default=DEFAULT_R_MAX)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    generate(args.out, n_potentials=args.n_potentials,
             counts={"disk": args.disk, "spheroid": args.spheroid, "broad": args.broad},
             j_max=tuple(args.j_max), r_max=args.r_max, processes=args.processes, seed=args.seed)


if __name__ == "__main__":
    main()
