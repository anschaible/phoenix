"""
Differentiable observables of a model galaxy: the maps an integral-field observation gives,
computed from the potential and DF parameters.

The chain is `sample_and_map_particles` (actions importance-sampled from the disk and bulge DFs,
random angles, and the surrogate's map to positions and velocities) -> `apply_mass_to_light`
(optional per-component mass-to-light ratios) -> `project_to_sky` (any inclination) ->
`bin_maps` (each tracer spread over the pixels as a small Gaussian). The result is the mass (or
light) per pixel, the mean line-of-sight velocity 'v_rot' and the line-of-sight velocity
dispersion 'sigma', all differentiable in every parameter. `generate_edge_on_maps` runs the
whole chain, `render_maps_batched` does the same for large tracer numbers in chunks, and
`blur_maps` smooths maps to a coarser resolution.
"""
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm

from phoenix.distribution_functions.sampling import sample_df_potential, sample_df_importance
from phoenix.distribution_functions.disk import f_disc_from_params, qdf_proposal
from phoenix.distribution_functions.spheroid import f_double_power_law, double_power_law_proposal
from phoenix.potentials.combined import galaxy_potential, network_potential_vector  # noqa: F401
from phoenix.surrogate.mapper import installed_metadata


# HELPER FUNCTIONS
def disk_df_wrapper(mass):
    """The quasi-isothermal DF normalised to `mass`, as a DF with the samplers' signature
    df(Jr, Jz, Jphi, Phi_xyz, theta, params)."""
    def df(Jr, Jz, Jphi, Phi_xyz, theta, params):
        """The qDF at the actions, in the potential Phi_xyz(x, y, z, *theta)."""
        return f_disc_from_params(Jr, Jz, Jphi, Phi_xyz, theta, params, mass)
    return df


def spheroid_df_wrapper(mass):
    """The double power law normalised to `mass`, as a DF with the samplers' signature
    df(Jr, Jz, Jphi, Phi_xyz, theta, params); it does not depend on the potential."""
    def df(Jr, Jz, Jphi, Phi_xyz, theta, params):
        """The double power law at the actions; Phi_xyz and theta are ignored."""
        return f_double_power_law(Jr, Jz, Jphi, params, mass)
    return df


# Action range (J_R, J_z, |J_phi|, kpc km/s) of the surrogate `PhoenixMapper()` loads. Outside
# it the network extrapolates. `sample_and_map_particles` uses the range of the mapper it is
# given (`mapper.j_max`); this is the default for calls without a mapper.
NETWORK_J_MAX = tuple(float(v) for v in installed_metadata()["j_max"])


def truncate_to_network_range(candidates, weights, j_max=None):
    """
    Sets the weight of candidate actions outside the surrogate's training range to zero.

    This truncates the DF to the part of action space the mapping is valid on; once the
    weights are normalised to the component mass, that mass is spread over the inside.

    Args:
        candidates (Array): Actions (J_R, J_z, J_phi), shape (N, 3).
        weights (Array): Their weights, shape (N,).
        j_max (tuple, optional): (J_R, J_z, |J_phi|) limits; default `NETWORK_J_MAX`.

    Returns:
        Array: The weights, with 0 wherever any |J| exceeds `j_max`.
    """
    j_max = NETWORK_J_MAX if j_max is None else j_max
    inside = jnp.all(jnp.abs(candidates) <= jnp.asarray(j_max), axis=1)
    return jnp.where(inside, weights, 0.0)


def sample_and_map_particles(
    mapper,
    pot_params: dict,
    disk_df_params: dict,
    bulge_df_params: dict,
    N_disk: int = 100_000,
    N_bulge: int = 100_000,
    prng_seed: int = 42,
    spheroid_corotation: float = 0.5,
    sampler: str = "importance",
    proposal_params: tuple = None,
):
    """
    Samples the disk and bulge distribution functions (DFs) in the given gravitational
    potential and maps the resulting actions to 3D phase space via the Phoenix surrogate.

    The actions are importance-sampled (a weight f/q per candidate), the bulge orbits get
    their sense of rotation, and the neural network maps actions and random angles to
    phase-space coordinates. Everything is differentiable in the parameters.

    Args:
        mapper: The Phoenix neural network surrogate used to map actions to phase space.
        pot_params (dict): Gravitational potential parameters. Expected keys:
            'M_halo', 'a_halo', 'M_disk', 'a_disk', 'b_disk', 'M_bulge', 'a_bulge'.
        disk_df_params (dict): Parameters governing the disk's distribution function
            (Rd, RsigR, RsigZ, sigmaR0_R0, sigmaz0_R0). Its surface density follows from M_disk.
        bulge_df_params (dict): Parameters governing the bulge's distribution function
            (J0, Gamma, Beta, eta). Its normalisation N0 follows from M_bulge.
        N_disk (int, optional): Number of disk candidates to sample. Defaults to 100,000.
        N_bulge (int, optional): Number of bulge candidates to sample. Defaults to 100,000.
        prng_seed (int, optional): Seed for the JAX pseudo-random number generator. Defaults to 42.
        spheroid_corotation (float, optional): Fraction of bulge/spheroid orbits that are
            PROGRADE (co-rotating with the disk). The double power law depends on |J_phi|
            only, so the bulge candidates are drawn with J_phi >= 0 and each gets the sign
            +1 with this probability, -1 otherwise, before it is mapped; the surrogate maps
            a retrograde orbit as the mirror image of the prograde one.

            - 0.5 (default) => Equal prograde/retrograde => Non-rotating, pressure-supported.
            - 1.0 => Fully co-rotating central component.
        sampler (str, optional): How action-space candidates are turned into weights.

            - 'importance' (default): importance sampling with a proposal matched
              to each DF's own action scales (`sample_df_importance`). Unbiased and
              tuning-free. The disk uses `disk.qdf_proposal`, the bulge
              `spheroid.double_power_law_proposal`; at the proposal parameters the
              disk weights are close to uniform and the bulge weights are equal.
            - 'soft': the original soft-acceptance relaxation
              (`sample_df_potential`). Only for reproducing results made before the
              default changed; see the warning below.

            With either sampler, candidates outside the surrogate's training range
            (`mapper.j_max`, or `NETWORK_J_MAX` for a mapper without one) get weight 0
            before the weights are normalised to the component masses.

            WARNING: 'soft' does not faithfully represent the DF for these models.
            Its temperature tau = 0.05 is far larger than the typical f/f_max over
            the sampled action box (median ~8e-6 for the spheroid), so the weight
            degenerates to a function of the uniform random draw alone. Measured
            consequences: the spheroid's DF parameters (J0, Beta) have NO effect on
            the sampled population at all, and the disk is realized at
            sigma_R ~ 80 km/s regardless of the requested sigmaR0_R0 (60 or 12).
            That washes out exactly the fine structure the observables depend on --
            the central velocity gradient and the central-to-disk dispersion
            contrast -- while leaving the gross rotation dipole intact.
            Use 'importance' for anything quantitative.
        proposal_params (tuple, optional): `(pot_params, disk_df_params, bulge_df_params)`
            to build the importance proposals from. `None` (default) builds them from the
            parameters being sampled. The proposals always enter through `stop_gradient`,
            but when they are rebuilt from the parameters, the candidate actions (the Monte
            Carlo draw) change with every parameter change, and the gradient does not see
            that change. A fit then follows a gradient that is not the derivative of the
            objective it evaluates. With fixed `proposal_params` the population is a smooth
            function of the parameters at fixed candidates, and autodiff returns its exact
            derivative. See `pipeline.fit`'s `proposal_refresh`. Ignored by the soft sampler.

    Returns:
        tuple: A fully differentiable tracer population containing (x, y, z, vx, vy, vz, weights),
            each of shape (N_disk + N_bulge,), the disk tracers first.

            - x, y, z (Array): 3D spatial coordinates (kpc).
            - vx, vy, vz (Array): Velocities (km/s), as mapped.
            - all_weights (Array): Particle masses (Msun): the disk weights sum to M_disk and
              the bulge weights to M_bulge.
    """
    # 1. Unpack Potential Parameters
    M_disk, M_bulge = pot_params['M_disk'], pot_params['M_bulge']
    j_max = getattr(mapper, "j_max", NETWORK_J_MAX)

    # 2. Define the Local Potential
    total_potential = galaxy_potential(pot_params)
    if proposal_params is None:
        proposal_params = (pot_params, disk_df_params, bulge_df_params)
    proposal_pot, proposal_disk, proposal_bulge = proposal_params
    # 3. Differentiable Sampling
    key = jax.random.PRNGKey(prng_seed)

    # Disk
    # The qDF carries the disk mass of the potential, which sets its surface density
    disk_df = disk_df_wrapper(M_disk)
    # envelope_max=None -> the sampler auto-calibrates the rejection envelope from
    # the candidates' own max DF value. This is essential for optimization from
    # far-off starts: a fixed envelope computed at a single hard-coded action point
    # underflows to zero when the DF parameters move, dividing by zero and poisoning
    # everything with NaNs. Auto-calibration tracks the DF as the parameters change.
    key, subkey = jax.random.split(key)
    if sampler == "importance":
        # Proposal that follows the qDF: L_z from a Gamma matched to the DF's L_z
        # marginal, then J_R and J_z exponential with the DF's own scales sigma^2/kappa
        # and sigma_z^2/nu at the guiding radius R_c(L_z). Most of the DF cancels in f/q.
        # Independent exponentials with fixed scales at R0 gave an ESS of 0.1-3% of N,
        # with single cold outer-disk orbits carrying up to 85% of the disk mass.
        cand_disk, w_disk = sample_df_importance(
            df=disk_df, key=subkey, params=disk_df_params,
            Phi_xyz=total_potential, theta=(), n_candidates=N_disk,
            proposal=qdf_proposal(galaxy_potential(proposal_pot), (), proposal_disk),
        )
    else:
        cand_disk, w_disk = sample_df_potential(
            df=disk_df, key=subkey, params=disk_df_params, Phi_xyz=total_potential,
            theta=(), n_candidates=N_disk, envelope_max=None,
            J_bounds=(100.0, 50.0, 3000.0), tau=0.05
        )
    key, subkey = jax.random.split(key)
    angles_disk = jax.random.uniform(subkey, shape=(N_disk, 3), minval=0.0, maxval=2*jnp.pi)

    # Bulge
    # The double power law carries the bulge mass of the potential, which sets its N0
    bulge_df = spheroid_df_wrapper(M_bulge)
    key, subkey = jax.random.split(key)
    if sampler == "importance":
        # Proposal exactly proportional to the double power law: Jtot from a beta-prime
        # law, split uniformly over the three actions, so at the proposal parameters every
        # candidate has the same weight. Independent exponentials with mean 0.5*J0 per
        # action have a lighter tail than the DF, and their ESS was ~10% of N at
        # N ~ 10^4, falling with N. The beta-prime candidates move strongly with Beta and
        # Gamma, so fits keep `proposal_params` fixed (see `pipeline.fit`).
        cand_bulge, w_bulge = sample_df_importance(
            df=bulge_df, key=subkey, params=bulge_df_params,
            Phi_xyz=total_potential, theta=(), n_candidates=N_bulge,
            proposal=double_power_law_proposal(proposal_bulge),
        )
    else:
        cand_bulge, w_bulge = sample_df_potential(
            df=bulge_df, key=subkey, params=bulge_df_params, Phi_xyz=total_potential,
            theta=(), n_candidates=N_bulge, envelope_max=None,
            J_bounds=(500.0, 500.0, 500.0), tau=0.05
        )
    key, subkey = jax.random.split(key)
    angles_bulge = jax.random.uniform(subkey, shape=(N_bulge, 3), minval=0.0, maxval=2*jnp.pi)

    # 4. Combine and Format Weights
    # The surrogate is only valid on its training range, so the DFs are truncated to it.
    # (A no-op for the soft sampler, whose action boxes lie inside the range.)
    w_disk = truncate_to_network_range(cand_disk, w_disk, j_max)
    w_bulge = truncate_to_network_range(cand_bulge, w_bulge, j_max)
    w_disk_scaled = w_disk / jnp.sum(w_disk) * M_disk
    w_bulge_scaled = w_bulge / jnp.sum(w_bulge) * M_bulge
    all_weights = jnp.concatenate([w_disk_scaled, w_bulge_scaled])

    # 5. Sense of rotation of the bulge orbits
    # Prograde (+1) with probability `spheroid_corotation`, retrograde (-1) otherwise. The
    # double power law is even in J_phi, so the weights are unchanged; the surrogate maps
    # J_phi < 0 to the mirror image of the prograde orbit.
    key, subkey = jax.random.split(key)
    u = jax.random.uniform(subkey, shape=(N_bulge,))
    sense = jnp.where(u < spheroid_corotation, 1.0, -1.0)
    cand_bulge = cand_bulge.at[:, 2].multiply(sense)

    all_candidates = jnp.vstack([cand_disk, cand_bulge])
    all_angles = jnp.vstack([angles_disk, angles_bulge])
    potentials_batch = jnp.tile(network_potential_vector(pot_params), (N_disk + N_bulge, 1))

    # 6. Network Mapping
    phase_space = mapper.map_to_phase_space(all_candidates, all_angles, potentials_batch)
    return (phase_space[:, 0], phase_space[:, 1], phase_space[:, 2],
            phase_space[:, 3], phase_space[:, 4], phase_space[:, 5], all_weights)



def apply_mass_to_light(all_weights, n_disk: int, ml_ratios=None):
    """
    Converts per-particle MASS weights into per-particle LUMINOSITY weights.

    A real integral-field observation measures surface brightness, not surface
    density, and its kinematics are light-weighted rather than mass-weighted. The
    two differ whenever the stellar populations do: an old, metal-rich bulge has a
    mass-to-light ratio several times that of a younger disk, so it contributes far
    less light per unit mass than the disk does.

    The conversion is per component, `L_i = M_i / Upsilon_component`, applied to the
    particle weights *before* binning. Because every map `bin_maps` produces is a
    weighted sum over particles, dividing the weights turns the density map into a
    surface-brightness map and simultaneously turns the first and second velocity
    moments into light-weighted ones -- which is what an observation actually gives.

    IMPORTANT: only the *observables* should use these weights. The Poisson
    self-consistency penalty is a statement about mass sourcing the potential, so it
    must keep the mass weights; passing luminosity weights there would ask the light
    to generate the gravity.

    Note that a spatially CONSTANT Upsilon is a no-op for a fit: the first map enters
    the loss as a log-space residual and the kinematic maps are ratios of weighted
    sums, so a common factor cancels on both sides. Only a component-dependent
    Upsilon changes the objective. (`bin_maps` zeroes the kinematics of pixels below
    a fixed FRACTION of the map's total weight, `EMPTY_PIXEL_FRAC`, so the empty-pixel
    mask is unaffected by a constant Upsilon as well, apart from the float32 guard
    `EMPTY_PIXEL_FLOOR` = 1e-18, which no realistic pixel comes near.)

    Args:
        all_weights (Array): Particle mass weights as returned by
            `sample_and_map_particles`, disk particles first.
        n_disk (int): Number of leading entries belonging to the disk; the remainder
            are the bulge/spheroid.
        ml_ratios (tuple, optional): `(Upsilon_disk, Upsilon_bulge)` in solar units
            (M_sun / L_sun). `None` (default) returns the weights unchanged, i.e. the
            maps stay mass-weighted and every existing caller is unaffected.

    Returns:
        Array: Luminosity weights, same shape as `all_weights`.
    """
    if ml_ratios is None:
        return all_weights
    ml_disk, ml_bulge = ml_ratios
    n_bulge = all_weights.shape[0] - n_disk
    upsilon = jnp.concatenate([
        jnp.full((n_disk,), ml_disk),
        jnp.full((n_bulge,), ml_bulge),
    ])
    # Floor guards against a zero/negative M/L making the weights blow up or flip sign.
    return all_weights / jnp.maximum(upsilon, 1e-6)

def project_to_sky(x, y, z, vx, vy, vz, inclination_deg: float = 90.0):
    """
    Projects a tracer population onto the sky plane for an arbitrary inclination.

    The model galaxy has its symmetry axis along z and its disk in the x-y plane.
    For an inclination `i` (0 = face-on, 90 = edge-on) the line of sight is
    n_hat = (0, sin i, cos i), which gives

        v_los = v_y sin i + v_z cos i
        x_sky = x                        (kinematic major axis)
        z_sky = -y cos i + z sin i       (kinematic minor axis)

    At i = 90 this reduces exactly to (x, z, v_y), the edge-on convention the rest
    of this module was written against, so the default leaves every existing
    caller's behaviour unchanged.

    Args:
        x, y, z: Particle positions (kpc).
        vx, vy, vz: Particle velocities (km/s). `vx` is accepted for a uniform
            signature but does not enter: the line of sight lies in the y-z plane,
            so v_x is always in the plane of the sky.
        inclination_deg: Inclination in degrees. 90 = edge-on (default).

    Returns:
        tuple: (x_sky, z_sky, v_los) — the two sky coordinates and the
        line-of-sight velocity, ready to hand to `bin_maps`.
    """
    i = jnp.deg2rad(inclination_deg)
    si, ci = jnp.sin(i), jnp.cos(i)
    return x, -y * ci + z * si, vy * si + vz * ci


# Pixels holding less than this fraction of the map's total weight are treated as
# empty: their kinematics are set to zero. The threshold is relative so it means the
# same for mass weights (~1e11 Msun), light weights or normalised weights; for a
# 1e11 Msun galaxy it equals the absolute 1e-5 Msun used previously.
EMPTY_PIXEL_FRAC = 1e-16

# Absolute floor on top of the relative threshold. The derivative of momentum / mass
# contains 1 / mass^2, which overflows float32 for mass < ~1e-19 and turns every
# gradient NaN. That happens when no particle lands in the grid (e.g. a far-off start
# of a fit) and the map holds only kernel tails. A pixel this light is irrelevant for
# any realistic weighting; it only bites when the whole map's weight is below ~1e-2.
EMPTY_PIXEL_FLOOR = 1e-18


def _moments_to_maps(mass_map, momentum_map, v2_momentum_map):
    """
    Combines the weighted moment sums of a map into mean velocity and dispersion.

    Args:
        mass_map: sum_i w_i K_i per pixel.
        momentum_map: sum_i w_i K_i v_i per pixel.
        v2_momentum_map: sum_i w_i K_i v_i^2 per pixel.

    Returns:
        tuple: (v_rot_map, sigma_map). Both are zero in pixels below
        `EMPTY_PIXEL_FRAC` of the total weight or below `EMPTY_PIXEL_FLOOR`
        (sigma is floored at 1e-6).
    """
    # Protect against Division-by-Zero in empty pixels during gradient calculations:
    # the masked-out branch divides by 1, so its (discarded) gradient stays finite.
    filled = ((mass_map > EMPTY_PIXEL_FRAC * jnp.sum(mass_map))
              & (mass_map > EMPTY_PIXEL_FLOOR))
    mass_safe = jnp.where(filled, mass_map, 1.0)

    # First Moment: Mean
    v_rot_map = jnp.where(filled, momentum_map / mass_safe, 0.0)

    # Second Moment: Variance = E[v^2] - (E[v])^2 -> Sigma
    v2_map = jnp.where(filled, v2_momentum_map / mass_safe, 0.0)
    sigma_map = jnp.sqrt(jnp.maximum(v2_map - v_rot_map**2, 1e-12))
    return v_rot_map, sigma_map


def _grid(grid_size, extent_x, extent_z, soft_bin_h):
    """Pixel edges of the map grid and the bandwidth (default: a quarter of the larger pixel side)."""
    dx = 2.0 * extent_x / grid_size
    dz = 2.0 * extent_z / grid_size
    if soft_bin_h is None:
        soft_bin_h = jnp.maximum(dx, dz) * 0.25
    return (jnp.linspace(-extent_x, extent_x, grid_size + 1),
            jnp.linspace(-extent_z, extent_z, grid_size + 1), soft_bin_h)


def _pixel_fractions(coord, edges, h):
    """(n_pixels, N) fraction of a Gaussian of width h around each particle in each pixel."""
    cdf = norm.cdf((edges[:, None] - coord[None, :]) / h)
    return cdf[1:] - cdf[:-1]


def _binned_moments(x, z, v, w, x_edges, z_edges, h):
    """The weighted moment sums sum_i w_i K_i (1, v_i, v_i^2) per pixel, (grid_z, grid_x) each.

    K_i is particle i's Gaussian integrated over the pixel, a product of one factor per axis.
    """
    Kx = _pixel_fractions(x, x_edges, h)
    Kz = _pixel_fractions(z, z_edges, h)
    wKz = Kz * w[None, :]
    return (wKz @ Kx.T, (wKz * v[None, :]) @ Kx.T, (wKz * (v**2)[None, :]) @ Kx.T)


def bin_maps(
    x, z, vy, all_weights,
    grid_size: int = 30,
    extent_x: float = 15.0,
    extent_z: float = 10.0,
    soft_bin_h: float = None,
):
    """
    Bins a tracer population into differentiable, edge-on observable maps using
    Gaussian soft-binning.

    Instead of dropping particles into hard discrete bins (which breaks gradients),
    each particle is smeared into a 2D Gaussian of width `soft_bin_h`, and each pixel
    receives the part of that Gaussian that falls inside it (a difference of normal
    CDFs per axis). A particle therefore adds exactly its weight to the grid wherever it
    sits, also when `soft_bin_h` is smaller than a pixel. (Sampling the Gaussian at the
    pixel centres instead, as before, counted a particle 0.38-1.8 times depending on its
    position within a pixel at the default bandwidth.) The kernel is separable, so the
    cost is O((grid_x + grid_z) N) per moment.

    Args:
        x: Array of particle x-coordinates (shape: [N]).
        z: Array of particle z-coordinates (shape: [N]).
        vy: Array of particle line-of-sight velocities (shape: [N]).
        all_weights: Array of particle masses/weights (shape: [N]).
        grid_size: Number of pixels along one spatial dimension (grid is N x N).
        extent_x: Physical half-width of the grid (from -extent_x to +extent_x).
        extent_z: Physical half-height of the grid (from -extent_z to +extent_z).
        soft_bin_h: Gaussian bandwidth (smoothing scale). If None, defaults to 
            0.25x the pixel width.

    Returns:
        dict: Containing the smoothed 2D maps and the grid edges:

            - 'mass': the weight PER PIXEL (e.g. Msun per pixel, not Msun/kpc^2);
              divide by the pixel area dx*dz for a surface density. Summed over the
              grid it recovers the weight that falls inside the grid.
            - 'v_rot': weighted mean of `vy` per pixel (first moment).
            - 'sigma': weighted dispersion of `vy` per pixel.
            - 'x_edges', 'z_edges': grid edges for plotting.

            Pixels below `EMPTY_PIXEL_FRAC` of the total weight (or below the
            float32 guard `EMPTY_PIXEL_FLOOR`) have v_rot = 0 and
            sigma ~ 0.
    """
    
    x_edges, z_edges, soft_bin_h = _grid(grid_size, extent_x, extent_z, soft_bin_h)
    mass_map, momentum_map, v2_momentum_map = _binned_moments(
        x, z, vy, all_weights, x_edges, z_edges, soft_bin_h)

    # Mean velocity and dispersion; negligible-weight pixels are zeroed to prevent
    # numerical instability.
    v_rot_map, sigma_map = _moments_to_maps(mass_map, momentum_map, v2_momentum_map)

    return {
        'mass': mass_map,
        'v_rot': v_rot_map,
        'sigma': sigma_map,
        'x_edges': x_edges,
        'z_edges': z_edges
    }


def render_maps_batched(
    mapper,
    pot_params: dict,
    disk_df_params: dict,
    bulge_df_params: dict,
    N_disk: int = 200_000,
    N_bulge: int = 200_000,
    grid_size: int = 30,
    extent_x: float = 15.0,
    extent_z: float = 10.0,
    prng_seed: int = 42,
    soft_bin_h: float = None,
    spheroid_corotation: float = 0.5,
    inclination_deg: float = 90.0,
    sampler: str = "importance",
    ml_ratios=None,
    chunk: int = 15_000,
    proposal_params: tuple = None,
):
    """
    Renders edge-on maps with a large tracer count, binning in chunks to bound memory.

    `bin_maps` holds a (grid, N_particles) kernel array per axis, so a high-tracer render
    (hundreds of thousands of particles, needed to get maps as smooth as Voronoi-binned
    observations) is memory-bound. Here the particles are sampled once and then binned in
    batches of `chunk`, accumulating the raw moment sums, which is mathematically
    identical because every map is a plain weighted sum over particles:

        mass      = sum_i w_i K_i
        momentum  = sum_i w_i K_i v_i
        second    = sum_i w_i K_i v_i^2

    The moments are combined only after all batches are accumulated. This is a
    rendering helper for display and diagnostics, not for use inside a gradient step.

    Args:
        mapper: The Phoenix neural network surrogate.
        pot_params, disk_df_params, bulge_df_params (dict): Model parameters.
        N_disk, N_bulge (int): Tracer counts. Large values are the point of this
            function.
        grid_size (int): Output map resolution.
        extent_x, extent_z (float): Physical half-width/half-height of the grid (kpc).
        prng_seed (int): Sampling seed.
        soft_bin_h (float, optional): KDE bandwidth. Pass the bandwidth the fit
            converged to (the final annealing value) so the render is comparable to
            what the loss actually saw; `None` uses `bin_maps`' default.
        spheroid_corotation (float): Bulge prograde fraction.
        inclination_deg (float): Viewing inclination in degrees; 90 = edge-on
            (default). See `project_to_sky`.
        sampler (str): 'importance' (default) or 'soft'; see `sample_and_map_particles`.
        ml_ratios (tuple, optional): `(Upsilon_disk, Upsilon_bulge)`; renders surface
            brightness and light-weighted kinematics instead of mass. See
            `apply_mass_to_light`.
        chunk (int): Particles binned per batch.
        proposal_params (tuple, optional): `(pot_params, disk_df_params,
            bulge_df_params)` to build the importance proposals from; see
            `sample_and_map_particles`. Default: the parameters being rendered.

    Returns:
        dict: Same keys as `bin_maps` ('mass', 'v_rot', 'sigma', 'x_edges', 'z_edges').
    """
    x, y, z, vx, vy, vz, all_weights = sample_and_map_particles(
        mapper, pot_params, disk_df_params, bulge_df_params,
        N_disk=N_disk, N_bulge=N_bulge, prng_seed=prng_seed,
        spheroid_corotation=spheroid_corotation, sampler=sampler,
        proposal_params=proposal_params,
    )
    all_weights = apply_mass_to_light(all_weights, N_disk, ml_ratios)
    x, z, vy = project_to_sky(x, y, z, vx, vy, vz, inclination_deg)

    x_edges, z_edges, soft_bin_h = _grid(grid_size, extent_x, extent_z, soft_bin_h)
    chunk_sums = jax.jit(_binned_moments)

    n_total = x.shape[0]
    mass_map = jnp.zeros((grid_size, grid_size))
    momentum_map = jnp.zeros((grid_size, grid_size))
    v2_momentum_map = jnp.zeros((grid_size, grid_size))
    for start in range(0, n_total, chunk):
        stop = min(start + chunk, n_total)
        m, p, q = chunk_sums(x[start:stop], z[start:stop], vy[start:stop],
                             all_weights[start:stop], x_edges, z_edges, soft_bin_h)
        mass_map = mass_map + m
        momentum_map = momentum_map + p
        v2_momentum_map = v2_momentum_map + q

    # Identical moment combination to bin_maps, applied once to the totals.
    v_rot_map, sigma_map = _moments_to_maps(mass_map, momentum_map, v2_momentum_map)

    return {
        'mass': mass_map,
        'v_rot': v_rot_map,
        'sigma': sigma_map,
        'x_edges': x_edges,
        'z_edges': z_edges,
    }


def blur_maps(
    maps: dict,
    blur_h,
    grid_size: int = 30,
    extent_x: float = 15.0,
    extent_z: float = 10.0,
):
    """
    Blurs a set of observable maps with a Gaussian of width `blur_h` (kpc).

    This is what makes bandwidth annealing a valid coarse-to-fine scheme. The
    model maps are produced by `bin_maps` at the current annealing bandwidth h,
    while an observation is binned once at its own (sharp) bandwidth h_obs. If
    only the model is smoothed, the objective is no longer minimized at the true
    parameters, and the optimizer is actively pulled away from them during the
    wide-bandwidth stages. Blurring the observation to the same effective
    resolution removes that bias.

    For Gaussian soft-binning the correction is exact in the continuum, because
    Gaussians compose: a KDE at bandwidth h_obs convolved with a Gaussian of width
    `blur_h = sqrt(h**2 - h_obs**2)` is exactly the KDE at bandwidth h. The
    kinematic maps are blurred as mass-weighted moments (the same way a real
    instrument's PSF acts on surface-brightness-weighted kinematics), which is
    likewise exact since the underlying momentum maps are linear in the kernel.
    On the pixel grid it is approximate in two ways: the convolution is a discrete
    sum over pixel centres, and near the grid edges the weight that would flow in
    from outside the grid is unknown. The 1D kernels are normalized per output
    pixel, which keeps a uniform field fixed and stands in for that missing
    inflow; as a result the total weight is NOT exactly conserved (it changes by
    ~0.1% for a 1.5 kpc blur of an edge-on disk that fills a 30 x 20 kpc grid).

    Args:
        maps (dict): Maps to blur, with keys 'mass', 'v_rot', 'sigma' (extra keys
            such as the grid edges are passed through untouched).
        blur_h: Gaussian width to convolve with, in kpc. Values <= 0 return the
            maps unchanged (the observation cannot be sharpened below its own
            resolution).
        grid_size (int): Resolution of the maps (must match how they were binned).
        extent_x (float): Physical half-width of the grid (kpc).
        extent_z (float): Physical half-height of the grid (kpc).

    Returns:
        dict: The blurred maps, same keys as the input.
    """
    dx = 2.0 * extent_x / grid_size
    dz = 2.0 * extent_z / grid_size
    X_centers = jnp.linspace(-extent_x + dx/2, extent_x - dx/2, grid_size)
    Z_centers = jnp.linspace(-extent_z + dz/2, extent_z - dz/2, grid_size)

    # Floor the width so the kernels stay finite when blur_h -> 0; with a width
    # far below the pixel scale the normalized kernel becomes the identity, which
    # is exactly the desired "no blurring" limit.
    h = jnp.maximum(blur_h, 1e-6)

    # Separable 1D kernels, normalized per output pixel (rows) so a uniform field is
    # left unchanged; see the docstring for what this does at the grid edges.
    Kx = jnp.exp(-0.5 * (X_centers[:, None] - X_centers[None, :])**2 / h**2)
    Kx = Kx / jnp.sum(Kx, axis=1, keepdims=True)
    Kz = jnp.exp(-0.5 * (Z_centers[:, None] - Z_centers[None, :])**2 / h**2)
    Kz = Kz / jnp.sum(Kz, axis=1, keepdims=True)

    def _smooth(M):
        """A (grid_z, grid_x) map convolved with the separable kernel."""
        return Kz @ M @ Kx.T

    mass = maps['mass']
    # Blur the mass-weighted moments, then divide back out (PSF-like convolution).
    momentum = mass * maps['v_rot']
    second = mass * (maps['v_rot']**2 + maps['sigma']**2)

    mass_b = _smooth(mass)
    v_rot_b, sigma_b = _moments_to_maps(mass_b, _smooth(momentum), _smooth(second))

    out = dict(maps)
    out['mass'] = mass_b
    out['v_rot'] = v_rot_b
    out['sigma'] = sigma_b
    return out


def generate_edge_on_maps(
    mapper,
    pot_params: dict,
    disk_df_params: dict,
    bulge_df_params: dict,
    N_disk: int = 100_000,
    N_bulge: int = 100_000,
    grid_size: int = 30,
    extent_x: float = 15.0,
    extent_z: float = 10.0,
    prng_seed: int = 42,
    soft_bin_h: float = None, # Configurable smoothing bandwidth
    spheroid_corotation: float = 0.5,
    inclination_deg: float = 90.0,
    sampler: str = "importance",
    ml_ratios=None,
    proposal_params: tuple = None,
):
    """
    End-to-end pipeline for generating fully differentiable edge-on observable kinematic maps
    of a galaxy model using Gaussian Soft-Binning (KDE).

    This function combines two steps:

    1. Samples tracer particles from the combined disk and bulge distribution 
       functions and maps them to 3D phase space via the Phoenix neural network.
    2. Projects these particles into an edge-on view (x-z plane with line-of-sight 
       velocity vy) and bins them into mass and kinematic maps using Gaussian 
       soft-binning (KDE) to preserve differentiability.

    Args:
        mapper: The Phoenix neural network surrogate used to map actions to phase space.
        pot_params (dict): Gravitational potential parameters (halo, disk, and bulge masses/scales).
        disk_df_params (dict): Parameters governing the disk's distribution function.
        bulge_df_params (dict): Parameters governing the bulge's distribution function.
        N_disk (int, optional): Number of disk particles to sample. Defaults to 100,000.
        N_bulge (int, optional): Number of bulge particles to sample. Defaults to 100,000.
        grid_size (int, optional): The resolution of the output 2D grids (grid_size x grid_size). Defaults to 30.
        extent_x (float, optional): Physical half-width of the spatial grid in the x-direction (kpc). Defaults to 15.0.
        extent_z (float, optional): Physical half-height of the spatial grid in the z-direction (kpc). Defaults to 10.0.
        prng_seed (int, optional): Seed for the JAX pseudo-random number generator. Defaults to 42.
        soft_bin_h (float, optional): Gaussian smoothing bandwidth for KDE. If None, 
            auto-calculates to 0.25x the pixel width.
        spheroid_corotation (float, optional): Fraction of bulge orbits assigned as 
            prograde (co-rotating). 0.5 = non-rotating bulge, 1.0 = fully co-rotating. Defaults to 0.5.
        inclination_deg (float, optional): Viewing inclination in degrees. 90 (default)
            is edge-on and reproduces the original behaviour exactly; lower values tilt
            the model toward face-on. See `project_to_sky`.
        sampler (str, optional): 'importance' (default) or 'soft'; see
            `sample_and_map_particles`. 'importance' is required for the DF
            parameters to actually shape the sampled population.
        ml_ratios (tuple, optional): `(Upsilon_disk, Upsilon_bulge)` mass-to-light
            ratios in solar units. When given, the particle weights are divided by
            their component's Upsilon before binning, so the returned maps are a
            surface-BRIGHTNESS map and LIGHT-weighted kinematics -- what an
            integral-field observation actually measures. `None` (default) keeps the
            maps mass-weighted. See `apply_mass_to_light`.
        proposal_params (tuple, optional): `(pot_params, disk_df_params,
            bulge_df_params)` to build the importance proposals from; see
            `sample_and_map_particles`. `None` (default) uses the parameters themselves.

    Returns:
        dict: A dictionary containing the smoothed edge-on maps and grid edges:
            - 'mass' (Array): 2D map of the projected binning weight PER PIXEL --
              mass by default, luminosity when `ml_ratios` is given; divide by the
              pixel area for a surface density. The key name
              is kept so that every downstream consumer (the loss, `blur_maps`, the
              plotting helpers) works unchanged for either weighting.
            - 'v_rot' (Array): 2D map of line-of-sight rotational velocity.
            - 'sigma' (Array): 2D map of line-of-sight velocity dispersion.
            - 'x_edges' (Array): 1D array of spatial bin edges along the x-axis.
            - 'z_edges' (Array): 1D array of spatial bin edges along the z-axis.
    """
    x, y, z, vx, vy, vz, all_weights = sample_and_map_particles(
        mapper, pot_params, disk_df_params, bulge_df_params,
        N_disk=N_disk, N_bulge=N_bulge, prng_seed=prng_seed,
        spheroid_corotation=spheroid_corotation, sampler=sampler,
        proposal_params=proposal_params,
    )
    bin_weights = apply_mass_to_light(all_weights, N_disk, ml_ratios)
    x_sky, z_sky, v_los = project_to_sky(x, y, z, vx, vy, vz, inclination_deg)
    return bin_maps(x_sky, z_sky, v_los, bin_weights, grid_size=grid_size, extent_x=extent_x,
                     extent_z=extent_z, soft_bin_h=soft_bin_h)

