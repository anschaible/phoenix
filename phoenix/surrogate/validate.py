"""
Validation of the Phoenix surrogate against Agama, and mock galaxies made without it.

- `compare_with_agama(mapper, pot_params)`: for disk- and bulge-like orbits sampled by Agama, the
  network's positions and velocities at the same actions and angles, the actions Agama recovers
  from the network's points (round trip), L_z, the energy along tori and the phase-space volume
  (|det d(x, v) / d(J, theta)| = 1 for a canonical map).
- `agama_population(...)` / `make_agama_observation(...)`: a tracer population, or its maps,
  sampled by Agama from Phoenix's own DFs. It does not use the network, so a twin experiment
  whose mock comes from here exposes the surrogate's errors instead of sharing them.

Command line (needs Agama):

    python -m phoenix.surrogate.validate [--weights path.msgpack] [--n-random 4] [--out report.json]
"""
import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from phoenix.distribution_functions.frequencies import Rc_from_Lz, kappa, nu
from phoenix.potentials.combined import (
    POTENTIAL_PARAM_NAMES, galaxy_potential, network_potential_vector,
)
from phoenix.surrogate.data import agama_potential

# The toy galaxy of notebooks/optimization_toy_example.ipynb
NOMINAL_POTENTIAL = {"M_halo": 1e12, "a_halo": 20.0, "M_disk": 5e10, "a_disk": 3.0, "b_disk": 0.3,
                     "M_bulge": 1e10, "a_bulge": 1.0}


def _agama():
    """The agama module, with its units set to Msun, kpc, km/s."""
    import agama
    agama.setUnits(mass=1, length=1, velocity=1)
    return agama


def _quantiles(a):
    """Median, 90th and 99th percentile of |a| over its finite entries."""
    a = np.abs(np.asarray(a, dtype=float))
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"median": float("nan"), "p90": float("nan"), "p99": float("nan")}
    return {"median": float(np.median(a)), "p90": float(np.quantile(a, 0.9)),
            "p99": float(np.quantile(a, 0.99))}


def _map(mapper, actions, angles, pot_params):
    """The surrogate's (N, 6) phase-space points (float64 numpy) at actions and angles in one potential."""
    p = jnp.tile(network_potential_vector(pot_params), (len(actions), 1))
    return np.asarray(mapper.map_to_phase_space(jnp.asarray(actions, jnp.float32),
                                                jnp.asarray(angles, jnp.float32), p), dtype=float)


def reference_orbits(pot_params, n_disk=2000, n_spheroid=2000, seed=0, j_max=None):
    """Phase-space points of a disk and a bulge sampled by Agama, with their actions and angles.

    The disk is a quasi-isothermal DF with Rdisk = a_disk, Hdisk = b_disk and sigma_R = 100 km/s
    at the centre, the bulge a double power law with J0 = 100 kpc km/s and slopes 1.5 and 4.5.
    `seed` seeds numpy only; Agama's sampler has its own random number generator
    (`agama.setRandomSeed`), so the points depend on Agama's earlier draws in the process,
    not on `seed`.

    Returns {component: (xv, actions, angles)}; points beyond `j_max` are dropped.
    """
    agama = _agama()
    pot = agama_potential([pot_params[k] for k in POTENTIAL_PARAM_NAMES])
    af = agama.ActionFinder(pot, interp=False)
    dfs = {
        "disk": (agama.DistributionFunction(type="QuasiIsothermal", potential=pot, Sigma0=1.0,
                                            Rdisk=pot_params["a_disk"], Hdisk=pot_params["b_disk"],
                                            sigmar0=100.0, Rsigmar=2.0 * pot_params["a_disk"],
                                            sigmamin=1.0), n_disk),
        "bulge": (agama.DistributionFunction(type="DoublePowerLaw", norm=1.0, J0=100.0, slopeIn=1.5,
                                             slopeOut=4.5, steepness=1.0), n_spheroid),
    }
    out = {}
    np.random.seed(seed)        # numpy only: Agama's sampler has its own random number generator
    for name, (df, n) in dfs.items():
        xv, _ = agama.GalaxyModel(pot, df, af).sample(n)
        J, th, _ = af(xv, angles=True)
        ok = np.isfinite(J).all(1)
        if j_max is not None:
            ok &= np.all(np.abs(J) <= np.asarray(j_max), axis=1)
        out[name] = (xv[ok], J[ok], np.mod(th[ok], 2 * np.pi))
    return out


def compare_with_agama(mapper, pot_params=None, n_disk=2000, n_spheroid=2000, n_tori=20,
                       n_angles=64, n_jacobian=300, seed=0):
    """
    Accuracy of the surrogate against Agama in one potential.

    Returns a dict with, per component ('disk', 'bulge'): position and velocity errors (kpc,
    km/s), |dx| / r, L_z - J_phi, the relative errors of the actions Agama finds at the network's
    points, and |det d(x, v) / d(J, theta)|; and for disk tori the spread of the energy over
    `n_angles` angles (km/s)^2, next to the spread of the epicyclic energy kappa J_R + nu J_z.
    """
    agama = _agama()
    pot_params = dict(pot_params or NOMINAL_POTENTIAL)
    pot = agama_potential([pot_params[k] for k in POTENTIAL_PARAM_NAMES])
    af = agama.ActionFinder(pot, interp=False)
    ref = reference_orbits(pot_params, n_disk, n_spheroid, seed, j_max=mapper.j_max)
    rng = np.random.default_rng(seed)
    report = {"potential": pot_params, "architecture": mapper.architecture}

    pvec = network_potential_vector(pot_params)

    def single(Jth):
        """The surrogate at one (J, theta) 6-vector, for the Jacobian."""
        return mapper.map_to_phase_space(Jth[None, :3], Jth[None, 3:], pvec[None, :])[0]

    jac = jax.jit(jax.vmap(jax.jacfwd(single)))

    for name, (xv, J, th) in ref.items():
        pred = _map(mapper, J, th, pot_params)
        r = np.linalg.norm(xv[:, :3], axis=1)
        dx = np.linalg.norm(pred[:, :3] - xv[:, :3], axis=1)
        dv = np.linalg.norm(pred[:, 3:] - xv[:, 3:], axis=1)
        Lz = pred[:, 0] * pred[:, 4] - pred[:, 1] * pred[:, 3]
        J_back = af(pred)
        rel = np.abs(J_back - J) / np.maximum(np.abs(J), 1.0)
        k = min(n_jacobian, len(J))
        Jth = jnp.asarray(np.column_stack([J[:k], th[:k]]), jnp.float32)
        det = np.linalg.det(np.asarray(jac(Jth), dtype=float))
        report[name] = {
            "n": int(len(J)), "median_r_kpc": float(np.median(r)),
            "dx_kpc": _quantiles(dx), "dv_kms": _quantiles(dv),
            "dx_over_r": _quantiles(dx / np.maximum(r, 1e-3)),
            "Lz_minus_Jphi": _quantiles(Lz - J[:, 2]),
            "round_trip_rel": {n_: _quantiles(rel[:, i]) for i, n_ in enumerate(("JR", "Jz", "Jphi"))},
            "abs_log10_det": _quantiles(np.log10(np.abs(det))),
            # a canonical map (J, theta) -> (x, v) has det = -1 in this ordering
            "det_wrong_sign_frac": float(np.mean(det > 0)),
        }

    # energy along disk tori, next to their epicyclic energy kappa J_R + nu J_z at R_c(J_phi)
    xv, J, th = ref["disk"]
    tori = J[rng.choice(len(J), min(n_tori, len(J)), replace=False)]
    spread = []
    for j in tori:
        angs = rng.uniform(0, 2 * np.pi, (n_angles, 3))
        p = _map(mapper, np.tile(j, (n_angles, 1)), angs, pot_params)
        E = pot.potential(p[:, :3]) + 0.5 * np.sum(p[:, 3:] ** 2, axis=1)
        spread.append(np.std(E))
    Phi = galaxy_potential(pot_params)
    Rc = Rc_from_Lz(Phi, jnp.abs(jnp.asarray(tori[:, 2])), 8.0)
    epi = np.asarray(kappa(Phi, Rc)) * tori[:, 0] + np.asarray(nu(Phi, Rc)) * tori[:, 1]
    report["disk_tori"] = {"energy_std_kms2": _quantiles(spread), "epicyclic_energy_kms2": _quantiles(epi)}
    return report


def _bucketed(fn):
    """Wraps a vectorised JAX function of an (N, 3) array for Agama: pads N to a power of two
    so a sampler that calls with many different N compiles only a few shapes."""
    def call(J):
        """fn at the actions J (one row per point), as float64 numpy."""
        J = np.atleast_2d(np.asarray(J, dtype=np.float32))
        n = len(J)
        m = 1 << max(10, int(np.ceil(np.log2(max(n, 1)))))
        pad = np.concatenate([J, np.repeat(J[-1:], m - n, axis=0)]) if m > n else J
        return np.asarray(fn(jnp.asarray(pad)), dtype=np.float64)[:n]
    return call


def agama_population(pot_params, disk_df_params, bulge_df_params, N_disk=100_000, N_bulge=100_000,
                     seed=0, spheroid_corotation=0.5, j_max=None):
    """
    A tracer population sampled by Agama from Phoenix's disk and bulge DFs in Phoenix's potential.

    The counterpart of `observables.sample_and_map_particles` that does not use the surrogate:
    Agama samples phase space directly from the same DFs. Each component carries its mass
    (M_disk, M_bulge) in equal-mass particles. With `j_max` (e.g. `mapper.j_max`) particles with
    an action beyond it get weight 0 before the normalisation, as in the pipeline.
    `spheroid_corotation` is the fraction of bulge orbits with J_phi > 0, as in the pipeline.
    `seed` seeds numpy only: Agama's sampler has its own random number generator
    (`agama.setRandomSeed`), so two calls with different seeds in fresh processes give the same
    population.

    Returns:
        (x, y, z, vx, vy, vz, weights) as numpy arrays, disk particles first.
    """
    from phoenix.distribution_functions.disk import f_disc_from_params
    from phoenix.distribution_functions.spheroid import f_double_power_law

    agama = _agama()
    pot = agama_potential([pot_params[k] for k in POTENTIAL_PARAM_NAMES])
    af = agama.ActionFinder(pot, interp=False)
    Phi = galaxy_potential(pot_params)
    disk = {k: jnp.asarray(v) for k, v in disk_df_params.items()}
    bulge = {k: jnp.asarray(v) for k, v in bulge_df_params.items()}

    f_disk = jax.jit(lambda J: f_disc_from_params(J[:, 0], J[:, 1], J[:, 2], Phi, (), disk,
                                                  pot_params["M_disk"]))

    @jax.jit
    def f_bulge(J):
        """The bulge DF at (N, 3) actions, its prograde (J_phi >= 0) half weighted by
        2 * spheroid_corotation and its retrograde half by 2 * (1 - spheroid_corotation)."""
        rot = jnp.where(J[:, 2] >= 0.0, 2.0 * spheroid_corotation, 2.0 * (1.0 - spheroid_corotation))
        return f_double_power_law(J[:, 0], J[:, 1], J[:, 2], bulge, pot_params["M_bulge"]) * rot

    np.random.seed(seed)        # numpy only: Agama's sampler has its own random number generator
    parts, weights = [], []
    for df, n, mass in ((f_disk, N_disk, pot_params["M_disk"]), (f_bulge, N_bulge, pot_params["M_bulge"])):
        xv, _ = agama.GalaxyModel(pot, _bucketed(df), af).sample(int(n))
        w = np.ones(len(xv))
        if j_max is not None:
            J = af(xv)
            w = np.where(np.all(np.abs(J) <= np.asarray(j_max), axis=1), w, 0.0)
        parts.append(xv)
        weights.append(w / w.sum() * float(mass))
    xv = np.vstack(parts)
    return (*(xv[:, i] for i in range(6)), np.concatenate(weights))


def make_agama_observation(pot_params, disk_df_params, bulge_df_params, N_disk=100_000,
                           N_bulge=100_000, grid_size=30, extent_x=15.0, extent_z=10.0, seed=0,
                           inclination_deg=90.0, ml_ratios=None, spheroid_corotation=0.5,
                           soft_bin_h=None, j_max=None):
    """The maps of `agama_population`, binned like `pipeline.make_observation`.

    The arguments are those of `agama_population` and `pipeline.make_observation`
    (`soft_bin_h` is the binning bandwidth, default as in `observables.bin_maps`); the result
    has the keys of `observables.bin_maps`.
    """
    from phoenix.optimization.observables import apply_mass_to_light, bin_maps, project_to_sky
    x, y, z, vx, vy, vz, w = agama_population(pot_params, disk_df_params, bulge_df_params,
                                              N_disk, N_bulge, seed, spheroid_corotation, j_max)
    w = apply_mass_to_light(jnp.asarray(w), N_disk, ml_ratios) if ml_ratios is not None else jnp.asarray(w)
    xs, zs, vl = project_to_sky(*(jnp.asarray(a) for a in (x, y, z, vx, vy, vz)), inclination_deg)
    maps = bin_maps(xs, zs, vl, w, grid_size=grid_size, extent_x=extent_x, extent_z=extent_z,
                    soft_bin_h=soft_bin_h)
    return {k: jnp.asarray(v) for k, v in maps.items()}


def _random_potentials(bounds, n, seed):
    """n potentials ({parameter: value}) drawn log-uniformly in the box `bounds`."""
    rng = np.random.default_rng(seed)
    lo = np.log([bounds[k][0] for k in POTENTIAL_PARAM_NAMES])
    hi = np.log([bounds[k][1] for k in POTENTIAL_PARAM_NAMES])
    return [dict(zip(POTENTIAL_PARAM_NAMES, np.exp(rng.uniform(lo, hi)).tolist())) for _ in range(n)]


def summary_line(label, rep):
    """The main numbers of a `compare_with_agama` report as one line."""
    parts = [label]
    for name in ("disk", "bulge"):
        r = rep[name]
        parts.append(f"{name}: dx {r['dx_kpc']['median']:.3f} kpc, dv {r['dv_kms']['median']:.2f} km/s, "
                     f"JR {r['round_trip_rel']['JR']['median']:.1%}, Jz {r['round_trip_rel']['Jz']['median']:.1%}, "
                     f"|log det| {r['abs_log10_det']['median']:.3f}")
    parts.append(f"E spread {rep['disk_tori']['energy_std_kms2']['median']:.0f} (km/s)^2")
    return " | ".join(parts)


def main(argv=None):
    """Command line: the surrogate against Agama at NOMINAL_POTENTIAL and `--n-random` potentials
    drawn from its training box; `python -m phoenix.surrogate.validate --help` lists the options."""
    from phoenix.surrogate.mapper import PhoenixMapper
    ap = argparse.ArgumentParser(description="Compare the Phoenix surrogate with Agama.")
    ap.add_argument("--weights", default=None, help="msgpack weights (default: the installed surrogate)")
    ap.add_argument("--n-random", type=int, default=4, help="random potentials from the training box")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the full report as JSON")
    args = ap.parse_args(argv)

    mapper = PhoenixMapper(args.weights)
    print(mapper)
    pots = [("nominal", NOMINAL_POTENTIAL)] + [
        (f"random {i}", p) for i, p in enumerate(_random_potentials(mapper.training_bounds, args.n_random, args.seed))]
    reports = []
    for label, p in pots:
        rep = compare_with_agama(mapper, p, seed=args.seed)
        reports.append(rep)
        print(summary_line(label, rep), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(reports, f, indent=1)


if __name__ == "__main__":
    main()
