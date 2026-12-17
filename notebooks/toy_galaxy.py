"""
The toy galaxies of `optimization_toy_example.ipynb` ("disk") and
`optimization_toy_example_bulge.ipynb` ("bulge", with a larger bulge): their configuration, error
model, mock observations and fits, shared by the notebooks and by the ensembles of noise
realisations. The environment variable TOY_GALAXY selects the galaxy (default "disk").

The ensemble is run in parallel processes from the command line (the notebook calls it):

    python toy_galaxy.py --setup output/toy_setup.json --out output/toy_ensemble \\
        --realisations 24 --seed-refits 8 --workers 12 --cores-per-worker 16 --first-core 16

`--setup` is the JSON the notebook writes in Section 2 (the truth, the start and the error
budget; `output/toy_bulge_setup.json` for the second galaxy, whose workers it selects). Each
worker is a separate process pinned to its own cores (the JAX CPU backend sizes its thread pool
from every core it can see); finished realisations are skipped, so an interrupted run resumes
where it stopped.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------------------
N = 8_000                       # model tracers per component
SEED = 0                        # model sampling seed of the noise-free twin
MAP_KW = dict(grid_size=20, extent_x=15.0, extent_z=10.0)
POISSON_KW = dict(grid_size=20, match_kernel=True, n_quad=3)
N_STEPS, LR = 1000, 0.03        # Adam steps and initial learning rate (cosine decay to 2%)

SN_PEAK, SN_MIN = 50.0, 3.0     # S/N of the brightest pixel; pixels below SN_MIN are not observed
N_MOCK = 200_000                # tracers per component of a mock (and of the error model's render)
TAU = 0.1                       # self-consistency tolerance of the Poisson prior (dex)
N_REALISATIONS = 24             # noise realisations of the ensemble
N_SEED_REFITS = 8               # realisation 0 refitted with this many other model sampling seeds
SOLVE_STEPS = (300, 600)        # self-consistency solves: baryonic potential, every fitted parameter
# Fits to independent data rebuild the importance proposals every PROPOSAL_REFRESH steps, so the
# last ones are built near the solution (with proposals from a start 30% off, the outer disk's
# importance weights have infinite variance at the truth and the model's sigma map is biased low)
PROPOSAL_REFRESH = 250

if os.environ.get("TOY_QUICK"):  # a few-minute run of every cell, to check the code, not the results
    N, N_STEPS, N_MOCK, N_REALISATIONS, SOLVE_STEPS, PROPOSAL_REFRESH = 2_000, 3, 20_000, 2, (3, 3), 2
    N_SEED_REFITS = 1

# The toy galaxies (nominal parameters, and those fitted): "disk" is the galaxy of
# optimization_toy_example.ipynb, "bulge" that of optimization_toy_example_bulge.ipynb, which differs
# only in the break action J0 of the bulge DF (3x larger: a larger bulge). The environment variable
# TOY_GALAXY selects one (default "disk"); the ensemble's workers get it from the setup file.
GALAXIES = {
    "disk": dict(
        pot={"M_halo": 1e12, "a_halo": 20.0, "M_disk": 5e10, "a_disk": 3.0, "b_disk": 0.3,
             "M_bulge": 1e10, "a_bulge": 1.0},
        disk={"Rd": 3.0, "RsigR": 6.0, "RsigZ": 6.0, "sigmaR0_R0": 35.0, "sigmaz0_R0": 20.0},
        bulge={"J0_spheroid": 100.0, "Gamma_spheroid": 1.5, "Beta_spheroid": 4.5, "eta_spheroid": 1.0},
        free=("M_halo", "a_halo", "M_disk", "a_disk", "b_disk", "M_bulge",
              "Rd", "RsigR", "RsigZ", "sigmaR0_R0", "sigmaz0_R0", "J0_spheroid", "Beta_spheroid")),
}
GALAXIES["bulge"] = dict(GALAXIES["disk"], bulge=dict(GALAXIES["disk"]["bulge"], J0_spheroid=300.0))
GALAXY = os.environ.get("TOY_GALAXY", "disk")
if GALAXY not in GALAXIES:
    raise ValueError(f"TOY_GALAXY={GALAXY!r}: not one of {sorted(GALAXIES)}")
POT_NOMINAL, DISK_NOMINAL, BULGE_NOMINAL = (GALAXIES[GALAXY][g] for g in ("pot", "disk", "bulge"))
GROUPS = (tuple(POT_NOMINAL), tuple(DISK_NOMINAL), tuple(BULGE_NOMINAL))

# The baryonic potential is solved for self-consistency; the FREE parameters are fitted.
SOLVE = ("M_disk", "a_disk", "b_disk", "M_bulge", "a_bulge")
FREE = GALAXIES[GALAXY]["free"]
FROZEN = tuple(k for g in GROUPS for k in g if k not in FREE)
# The start: every free parameter a factor 1.3 or 1/1.3 off, alternating
FACTOR = {k: (1.3 if i % 2 == 0 else 1 / 1.3) for i, k in enumerate(FREE)}


def split(flat):
    """A flat {name: value} dict as the (pot, disk, bulge) dicts the pipeline takes."""
    return tuple({k: float(flat[k]) for k in g} for g in GROUPS)


def merge(*groups):
    """The (pot, disk, bulge) dicts (or a fit result's) as one flat {name: float} dict."""
    return {k: float(v) for g in groups for k, v in g.items()}


def start_point(truth):
    """The fits' starting point: every free parameter of the flat `truth` moved by FACTOR."""
    return {k: v * FACTOR.get(k, 1.0) for k, v in truth.items()}


# ------------------------------------------------------------------------------------------
# Error model, mocks and fits
# ------------------------------------------------------------------------------------------
def error_model(mapper, truth):
    """Photon-noise errors of the observation (`pipeline.observational_errors`), computed from
    a render of the truth with N_MOCK tracers per component, so they reflect the galaxy and the
    instrument rather than the Monte Carlo noise of one draw."""
    from phoenix.optimization.observables import render_maps_batched
    from phoenix.optimization.pipeline import observational_errors
    ref = render_maps_batched(mapper, *split(truth), N_disk=N_MOCK, N_bulge=N_MOCK, prng_seed=7,
                              **MAP_KW)
    return ref, observational_errors(ref, sn_peak=SN_PEAK, sn_min=SN_MIN)


def model_noise(mapper, params, proposal, seeds=range(1, 17)):
    """Per-pixel Monte Carlo noise of the model maps at `params` with N tracers per component
    and the importance proposals built at `proposal`: the scatter over sampling seeds of
    log10(mass) (dex), v_rot and sigma (km/s)."""
    from phoenix.optimization.observables import generate_edge_on_maps
    maps = [generate_edge_on_maps(mapper, *split(params), N_disk=N, N_bulge=N, prng_seed=s,
                                  proposal_params=split(proposal), **MAP_KW) for s in seeds]
    stack = lambda key, f: np.array([f(np.asarray(m[key], dtype=float)) for m in maps])
    return {"mass": np.std(stack("mass", lambda a: np.log10(np.maximum(a, 1e-30))), axis=0),
            "v_rot": np.std(stack("v_rot", lambda a: a), axis=0),
            "sigma": np.std(stack("sigma", lambda a: a), axis=0)}


def error_budget(obs_errors, mc_noise):
    """Total per-pixel error: the observational errors and the Monte Carlo noise of the model
    and of the mock (N_MOCK tracers, so its noise is the model's times sqrt(N / N_MOCK)), added
    in quadrature. Unobserved pixels keep an infinite error."""
    return {k: np.sqrt(np.asarray(obs_errors[k], dtype=float) ** 2
                       + (1.0 + N / N_MOCK) * np.asarray(mc_noise[k]) ** 2)
            for k in ("mass", "v_rot", "sigma")}


def noisy_mock(mapper, truth, obs_errors, k):
    """Realisation k of the observation: a render of the truth with N_MOCK tracers per component
    (sampling seed 1000 + k) plus photon noise (`pipeline.add_observational_noise`, seed 2000 + k)."""
    from phoenix.optimization.observables import render_maps_batched
    from phoenix.optimization.pipeline import add_observational_noise
    clean = render_maps_batched(mapper, *split(truth), N_disk=N_MOCK, N_bulge=N_MOCK,
                                prng_seed=1000 + k, **MAP_KW)
    return add_observational_noise(clean, obs_errors, seed=2000 + k)


def fit_kwargs(budget, mask, mass_floor, w_poisson, prng_seed=SEED, n_steps=N_STEPS,
               proposal_refresh=None):
    """The settings every fit of the notebook shares: the chi^2 data terms of `budget` over the
    observed pixels `mask`, plus `w_poisson` times the Poisson penalty. The importance proposals
    are held fixed (`proposal_refresh=None`, the noise-free twin) or rebuilt every
    `proposal_refresh` steps (fits to independent data)."""
    import optax
    return dict(N_disk=N, N_bulge=N, prng_seed=prng_seed, poisson_kwargs=POISSON_KW,
                loss_weights=(1.0, 1.0, 1.0, w_poisson), n_steps=n_steps,
                learning_rate=optax.cosine_decay_schedule(LR, n_steps, alpha=0.02),
                frozen_params=FROZEN, mass_floor=mass_floor, extra_mask=~np.asarray(mask),
                error_maps=budget, proposal_refresh=proposal_refresh, **MAP_KW)


def fit_realisation(mapper, setup, k, prior, model_seed=None):
    """Fits realisation k from the common start, with model sampling seed `model_seed` (default
    100 + k) and the proposals rebuilt every PROPOSAL_REFRESH steps, without (prior=False) or with
    the Poisson prior. Returns the fitted flat parameters and diagnostics."""
    model_seed = 100 + k if model_seed is None else model_seed
    from phoenix.optimization.observables import generate_edge_on_maps
    from phoenix.optimization.pipeline import data_fit_loss, fit
    truth, init = setup["truth"], setup["init"]
    budget = {key: np.asarray(v) for key, v in setup["budget"].items()}
    mask = np.asarray(setup["mask"])
    obs = noisy_mock(mapper, truth, setup["obs_errors"], k)
    t0 = time.time()
    res = fit(mapper, obs, *split(init),
              **fit_kwargs(budget, mask, setup["mass_floor"], setup["w_poisson"] if prior else 0.0,
                           prng_seed=model_seed, proposal_refresh=PROPOSAL_REFRESH))
    h = res["history"]
    # chi^2 / n per map of the true parameters (same model seed, proposals at the truth): the
    # calibration of the error budget
    at_truth = generate_edge_on_maps(mapper, *split(truth), N_disk=N, N_bulge=N, prng_seed=model_seed,
                                     proposal_params=split(truth), **MAP_KW)
    chi2_truth = [float(t) for t in data_fit_loss(at_truth, obs, mass_floor=setup["mass_floor"],
                                                  mask=mask, error_maps=budget)]
    return {"k": k, "prior": prior, "model_seed": model_seed,
            "fit": merge(res["pot_params"], res["disk_df_params"],
                                                 res["bulge_df_params"]),
            "chi2_fit": [h["mass_loss"][-1], h["vrot_loss"][-1], h["sigma_loss"][-1]],
            "chi2_truth": chi2_truth,
            "chi2_per_pixel": (h["mass_loss"][-1] + h["vrot_loss"][-1] + h["sigma_loss"][-1]) / 3.0,
            "poisson_penalty": h["poisson_penalty"][-1], "nan_steps": res["nan_steps"],
            "seconds": time.time() - t0}


def save_setup(path, truth, init, obs_errors, budget, mask, mass_floor, w_poisson):
    """Writes what the ensemble needs (inf errors of unobserved pixels are stored as None)."""
    to_list = lambda a: [[None if not np.isfinite(x) else float(x) for x in row] for row in np.asarray(a)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # the configuration is part of the file, so changing it changes setup_hash and the ensemble reruns
    config = dict(N=N, N_STEPS=N_STEPS, LR=LR, PROPOSAL_REFRESH=PROPOSAL_REFRESH, N_MOCK=N_MOCK,
                  SN_PEAK=SN_PEAK, SN_MIN=SN_MIN, TAU=TAU, MAP_KW=MAP_KW, POISSON_KW=POISSON_KW)
    if GALAXY != "disk":     # (the first galaxy's files predate GALAXY and stay as they were)
        config["GALAXY"] = GALAXY
    Path(path).write_text(json.dumps({
        "config": config,
        "truth": truth, "init": init, "mass_floor": float(mass_floor), "w_poisson": float(w_poisson),
        "mask": np.asarray(mask).astype(bool).tolist(),
        "obs_errors": {k: to_list(obs_errors[k]) for k in ("mass", "v_rot", "sigma")},
        "budget": {k: to_list(budget[k]) for k in ("mass", "v_rot", "sigma")},
    }))


def load_setup(path):
    """Reads a file written by `save_setup`, with the error maps as arrays (None -> inf)."""
    raw = json.loads(Path(path).read_text())
    to_array = lambda rows: np.array([[np.inf if x is None else x for x in row] for row in rows])
    raw["obs_errors"] = {k: to_array(v) for k, v in raw["obs_errors"].items()}
    raw["budget"] = {k: to_array(v) for k, v in raw["budget"].items()}
    return raw


def setup_hash(path):
    """Fingerprint of a setup file; every ensemble result records the one it was computed from."""
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_ensemble(out_dir, setup_path):
    """The finished realisations in `out_dir` computed from the setup at `setup_path`."""
    h = setup_hash(setup_path)
    results = [json.loads(p.read_text()) for p in sorted(Path(out_dir).glob("real_*.json"))]
    return [r for r in results if r.get("setup") == h]


# ------------------------------------------------------------------------------------------
# Command line: the ensemble of noise realisations
# ------------------------------------------------------------------------------------------
def ensemble_jobs(n_realisations, n_seed_refits):
    """(realisation, prior, model seed) of every fit: each realisation with and without the prior
    and its own model seed 100 + k, then realisation 0 (likelihood) with the seeds 200, 300, ..."""
    jobs = [(k, prior, 100 + k) for k in range(n_realisations) for prior in (False, True)]
    return jobs + [(0, False, 100 * (j + 2)) for j in range(n_seed_refits)]


def _job_path(out, k, prior, seed):
    """Result file of one fit: real_<k>_<data|prior>[_seed<seed>].json in `out`."""
    return Path(out) / (f"real_{k:03d}_{'prior' if prior else 'data'}"
                        + ("" if seed == 100 + k else f"_seed{seed}") + ".json")


def _worker(args):
    """Worker mode: runs the fits `args.jobs` ("k,prior,seed") in turn, skipping those whose
    result for this setup exists."""
    from phoenix.surrogate import PhoenixMapper
    mapper, setup, h = PhoenixMapper(), load_setup(args.setup), setup_hash(args.setup)
    if setup["config"].get("GALAXY", "disk") != GALAXY:
        raise RuntimeError(f"{args.setup} is a setup of galaxy {setup['config'].get('GALAXY', 'disk')!r}, "
                           f"this worker runs {GALAXY!r}")
    for job in args.jobs:
        k, prior, seed = (int(v) for v in job.split(","))
        path = _job_path(args.out, k, bool(prior), seed)
        if path.exists() and json.loads(path.read_text()).get("setup") == h:
            continue
        result = dict(fit_realisation(mapper, setup, k, bool(prior), model_seed=seed), setup=h)
        path.write_text(json.dumps(result))
        print(f"realisation {k} ({'prior' if prior else 'data'}, model seed {seed}): "
              f"{result['seconds']:.0f} s, chi2/pixel {result['chi2_per_pixel']:.2f}", flush=True)


def main(argv=None):
    """Command line: spreads the ensemble's fits over `--workers` processes, each pinned to its
    own cores, and waits for them. Returns 1 if a worker failed, else 0."""
    ap = argparse.ArgumentParser(description="Ensemble of noise realisations of the toy galaxy.")
    ap.add_argument("--setup", required=True, help="JSON written by the notebook (Section 3)")
    ap.add_argument("--out", required=True, help="directory for one JSON per realisation and fit")
    ap.add_argument("--realisations", type=int, default=N_REALISATIONS)
    ap.add_argument("--seed-refits", type=int, default=N_SEED_REFITS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cores-per-worker", type=int, default=16)
    ap.add_argument("--first-core", type=int, default=0, help="first core of the first worker")
    ap.add_argument("--jobs", nargs="*", help=argparse.SUPPRESS)   # worker mode: "k,prior,seed"
    args = ap.parse_args(argv)
    if args.jobs is not None:
        return _worker(args)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    jobs = [f"{k},{int(prior)},{seed}" for k, prior, seed in ensemble_jobs(args.realisations, args.seed_refits)]
    chunks = [jobs[w::args.workers] for w in range(args.workers)]
    taskset = shutil.which("taskset")
    # the workers run the galaxy the setup was made for
    env = dict(os.environ, TOY_GALAXY=json.loads(Path(args.setup).read_text())["config"].get("GALAXY", "disk"))
    procs = []
    for w, chunk in enumerate(c for c in chunks if c):
        cmd = [sys.executable, os.path.abspath(__file__), "--setup", args.setup, "--out", args.out,
               "--jobs", *chunk]
        first = args.first_core + w * args.cores_per_worker
        if taskset and first + args.cores_per_worker <= os.cpu_count():
            cmd = [taskset, "-c", f"{first}-{first + args.cores_per_worker - 1}"] + cmd
        procs.append(subprocess.Popen(cmd, env=env))
    failed = sum(p.wait() != 0 for p in procs)
    print(f"{len(load_ensemble(args.out, args.setup))} fits in {args.out}"
          + (f"; {failed} workers failed" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
