import jax
import jax.numpy as jnp

from phoenix.distribution_functions.sampling import sample_df_potential, sample_df_importance
from phoenix.distribution_functions.disk import f_disc_from_params, qdf_proposal
from phoenix.distribution_functions.spheroid import f_double_power_law, double_power_law_proposal
from phoenix.potentials.potentials import nfw_potential, isochrone_potential, miyamoto_nagai_potential



# HELPER FUNCTIONS
def spheroid_df_wrapper(Jr, Jz, Jphi, Phi_xyz, theta, params):
    return f_double_power_law(Jr, Jz, Jphi, params)


def galaxy_potential(pot_params: dict):
    """
    The galaxy's potential Phi(x, y, z) for a dict of potential parameters.

    NFW halo + Miyamoto-Nagai disk + Isochrone bulge: the potential the surrogate was
    trained in (torus_mapping_agama/create_data_different_potentials_h5.py), so the DFs
    are evaluated in the potential whose orbits the network returns.
    """
    def total_potential(x, y, z):
        return (nfw_potential(x, y, z, pot_params['M_halo'], pot_params['a_halo']) +
                miyamoto_nagai_potential(x, y, z, pot_params['M_disk'], pot_params['a_disk'],
                                         pot_params['b_disk']) +
                isochrone_potential(x, y, z, pot_params['M_bulge'], pot_params['a_bulge']))
    return total_potential


# Action range the Phoenix surrogate was trained on: J_R, J_z and |J_phi| in kpc km/s
# (see phoenix/torus_mapping_agama/create_data_different_potentials_h5.py). Outside it
# the network extrapolates.
NETWORK_J_MAX = (1500.0, 1500.0, 5000.0)


def truncate_to_network_range(candidates, weights):
    """
    Sets the weight of candidate actions outside the surrogate's training range to zero.

    This truncates the DF to the part of action space the mapping is valid on; once the
    weights are normalised to the component mass, that mass is spread over the inside.

    Args:
        candidates (Array): Actions (J_R, J_z, J_phi), shape (N, 3).
        weights (Array): Their weights, shape (N,).

    Returns:
        Array: The weights, with 0 wherever any |J| exceeds `NETWORK_J_MAX`.
    """
    inside = jnp.all(jnp.abs(candidates) <= jnp.asarray(NETWORK_J_MAX), axis=1)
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

    This function performs differentiable rejection sampling of the actions, queries the 
    neural network to obtain phase-space coordinates, and applies a dynamic net-rotation 
    correction to the bulge population.

    Args:
        mapper: The Phoenix neural network surrogate used to map actions to phase space.
        pot_params (dict): Gravitational potential parameters. Expected keys:
            'M_halo', 'a_halo', 'M_disk', 'a_disk', 'b_disk', 'M_bulge', 'a_bulge'.
        disk_df_params (dict): Parameters governing the disk's distribution function.
        bulge_df_params (dict): Parameters governing the bulge's distribution function.
        N_disk (int, optional): Number of disk candidates to sample. Defaults to 100,000.
        N_bulge (int, optional): Number of bulge candidates to sample. Defaults to 100,000.
        prng_seed (int, optional): Seed for the JAX pseudo-random number generator. Defaults to 42.
        spheroid_corotation (float, optional): Fraction of bulge/spheroid orbits assigned 
            as PROGRADE (co-rotating with the disk). Because the spheroid DF is even in J_phi, 
            a sign must be manually assigned to its azimuthal motion. 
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
            (`NETWORK_J_MAX`) get weight 0 before the weights are normalised to the
            component masses.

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
        tuple: A fully differentiable tracer population containing (x, y, z, vx, vy, vz, weights).
            - x, y, z (Array): 3D spatial coordinates (kpc).
            - vx, vy (Array): In-plane velocities (km/s). For the bulge the azimuthal
              component, measured about the bulge's centroid (the unweighted mean
              position of the bulge particles that carry weight), carries the
              prograde/retrograde sign; disk velocities are returned as mapped.
            - vz (Array): Vertical velocities (km/s).
            - all_weights (Array): Particle weights, properly scaled by M_disk and M_bulge.
    """
    # 1. Unpack Potential Parameters
    M_halo, a_halo = pot_params['M_halo'], pot_params['a_halo']
    M_disk, a_disk, b_disk = pot_params['M_disk'], pot_params['a_disk'], pot_params['b_disk']
    M_bulge, a_bulge = pot_params['M_bulge'], pot_params['a_bulge']

    # 2. Define the Local Potential
    total_potential = galaxy_potential(pot_params)
    if proposal_params is None:
        proposal_params = (pot_params, disk_df_params, bulge_df_params)
    proposal_pot, proposal_disk, proposal_bulge = proposal_params
    # 3. Differentiable Sampling
    key = jax.random.PRNGKey(prng_seed)

    # Disk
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
            df=f_disc_from_params, key=subkey, params=disk_df_params,
            Phi_xyz=total_potential, theta=(), n_candidates=N_disk,
            proposal=qdf_proposal(galaxy_potential(proposal_pot), (), proposal_disk),
        )
    else:
        cand_disk, w_disk = sample_df_potential(
            df=f_disc_from_params, key=subkey, params=disk_df_params, Phi_xyz=total_potential,
            theta=(), n_candidates=N_disk, envelope_max=None,
            J_bounds=(100.0, 50.0, 3000.0), tau=0.05
        )
    key, subkey = jax.random.split(key)
    angles_disk = jax.random.uniform(subkey, shape=(N_disk, 3), minval=0.0, maxval=2*jnp.pi)

    # Bulge
    key, subkey = jax.random.split(key)
    if sampler == "importance":
        # Proposal exactly proportional to the double power law: Jtot from a beta-prime
        # law, split uniformly over the three actions, so at the proposal parameters every
        # candidate has the same weight. Independent exponentials with mean 0.5*J0 per
        # action have a lighter tail than the DF, and their ESS was ~10% of N at
        # N ~ 10^4, falling with N. The beta-prime candidates move strongly with Beta and
        # Gamma, so fits keep `proposal_params` fixed (see `pipeline.fit`).
        cand_bulge, w_bulge = sample_df_importance(
            df=spheroid_df_wrapper, key=subkey, params=bulge_df_params,
            Phi_xyz=total_potential, theta=(), n_candidates=N_bulge,
            proposal=double_power_law_proposal(proposal_bulge),
        )
    else:
        cand_bulge, w_bulge = sample_df_potential(
            df=spheroid_df_wrapper, key=subkey, params=bulge_df_params, Phi_xyz=total_potential,
            theta=(), n_candidates=N_bulge, envelope_max=None,
            J_bounds=(500.0, 500.0, 500.0), tau=0.05
        )
    key, subkey = jax.random.split(key)
    angles_bulge = jax.random.uniform(subkey, shape=(N_bulge, 3), minval=0.0, maxval=2*jnp.pi)

    # 4. Combine and Format Weights
    # The surrogate is only valid on its training range, so the DFs are truncated to it.
    # (A no-op for the soft sampler, whose action boxes lie inside the range.)
    w_disk = truncate_to_network_range(cand_disk, w_disk)
    w_bulge = truncate_to_network_range(cand_bulge, w_bulge)
    w_disk_scaled = w_disk / jnp.sum(w_disk) * M_disk
    w_bulge_scaled = w_bulge / jnp.sum(w_bulge) * M_bulge
    all_weights = jnp.concatenate([w_disk_scaled, w_bulge_scaled])

    all_candidates = jnp.vstack([cand_disk, cand_bulge])
    all_angles = jnp.vstack([angles_disk, angles_bulge])

    # Scale potential params for the network
    nn_potentials = jnp.array([M_halo/1e11, a_halo, M_disk/1e11, a_disk, b_disk, M_bulge/1e11, a_bulge])
    potentials_batch = jnp.tile(nn_potentials, (N_disk + N_bulge, 1))

    # 5. Network Mapping
    phase_space = mapper.map_to_phase_space(all_candidates, all_angles, potentials_batch)
    x_raw, y_raw, z_raw = phase_space[:, 0], phase_space[:, 1], phase_space[:, 2]
    vx_raw, vy_raw, vz_raw = phase_space[:, 3], phase_space[:, 4], phase_space[:, 5]

    # 6. Bulge retro-flip (Using JAX random)
    # Assign each bulge orbit prograde (+1) with probability `spheroid_corotation`,
    # retrograde (-1) otherwise.
    key, subkey = jax.random.split(key)
    u = jax.random.uniform(subkey, shape=(N_bulge,))
    bulge_flip_mask = jnp.where(u < spheroid_corotation, 1.0, -1.0)

    # The azimuthal direction is taken about the bulge's own centroid, not the origin:
    # the surrogate places the galaxy ~1 kpc off the origin, and flipping about the
    # wrong axis mixes v_R into v_phi and gives the bulge a spurious bulk motion
    # (~25 km/s at spheroid_corotation = 0).
    # The centroid is the UNWEIGHTED mean position of the bulge particles that carry
    # weight (candidates outside the network's range are left out: their positions are
    # extrapolations). It follows a rigid shift of the galaxy exactly (the surrogate's
    # offset moves with the potential), so such a shift does not leak into the
    # velocities. Unweighted, the axis does not depend on the importance weights, so
    # the DF parameters cannot move it through weight noise, and the gradient is the
    # exact derivative of the forward map (a stop_gradient on weights would not be).
    # It is also the less noisy estimate: the bulge's ESS is only a few % of N.
    xb, yb = x_raw[N_disk:], y_raw[N_disk:]
    carries_weight = w_bulge_scaled > 0.0
    n_carrying = jnp.maximum(jnp.sum(carries_weight), 1)
    dxb = xb - jnp.sum(jnp.where(carries_weight, xb, 0.0)) / n_carrying
    dyb = yb - jnp.sum(jnp.where(carries_weight, yb, 0.0)) / n_carrying
    # Exact unit vectors at every radius; the double `where` keeps the gradient of
    # the square root finite for a particle exactly on the axis (where e_phi = 0).
    R2 = dxb**2 + dyb**2
    R = jnp.sqrt(jnp.where(R2 > 0.0, R2, 1.0))
    e_phi_x, e_phi_y = -dyb / R, dxb / R
    v_phi = vx_raw[N_disk:] * e_phi_x + vy_raw[N_disk:] * e_phi_y

    # 7. Reverse only the azimuthal component: v -> v + (s - 1) v_phi e_phi.
    # Disk particles and the bulge's v_R and v_z are left exactly as mapped.
    dv_phi = (bulge_flip_mask - 1.0) * v_phi
    vx_new = vx_raw.at[N_disk:].add(dv_phi * e_phi_x)
    vy_new = vy_raw.at[N_disk:].add(dv_phi * e_phi_y)

    return x_raw, y_raw, z_raw, vx_new, vy_new, vz_raw, all_weights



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


def bin_maps(
    x, z, vy, all_weights,
    grid_size: int = 30,
    extent_x: float = 15.0,
    extent_z: float = 10.0,
    soft_bin_h: float = None,
):
    """
    Bins a tracer population into differentiable, edge-on observable maps using 
    Gaussian Soft-Binning (Kernel Density Estimation).

    Instead of dropping particles into hard discrete bins (which breaks gradients), 
    each particle is smeared into a 2D Gaussian blob. The grid evaluates the sum 
    of all blobs at each pixel center.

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
            Pixels below `EMPTY_PIXEL_FRAC` of the total weight (or below the
            float32 guard `EMPTY_PIXEL_FLOOR`) have v_rot = 0 and
            sigma ~ 0.
            - 'x_edges', 'z_edges': grid edges for plotting.
    """
    
    # 1. Grid Definition
    dx = 2.0 * extent_x / grid_size
    dz = 2.0 * extent_z / grid_size

    # Set default smoothing scale (bandwidth)
    if soft_bin_h is None:
        soft_bin_h = jnp.maximum(dx, dz) * 0.25

    # 1D arrays of pixel centers
    X_centers = jnp.linspace(-extent_x + dx/2, extent_x - dx/2, grid_size)
    Z_centers = jnp.linspace(-extent_z + dz/2, extent_z - dz/2, grid_size)

    # 2. Distance Matrix Calculation via Broadcasting
    # We reshape the arrays to create a 3D matrix of shape: (grid_z, grid_x, N_particles)
    # This calculates the distance from EVERY grid pixel to EVERY particle simultaneously.
    
    # Shape: (grid_z, 1, 1) - (1, 1, N_particles) -> (grid_z, 1, N_particles)
    dz_arr = Z_centers[:, None, None] - z[None, None, :]
    
    # Shape: (1, grid_x, 1) - (1, 1, N_particles) -> (1, grid_x, N_particles)
    dx_arr = X_centers[None, :, None] - x[None, None, :]

    # Sum of squared distances. Shape becomes: (grid_z, grid_x, N_particles)
    dist_sq = dx_arr**2 + dz_arr**2

    # 3. Gaussian Kernel Application
    # Calculate the normalized 2D Gaussian density. We multiply by pixel area (dx * dz)
    # so that integrating over the grid recovers the exact original particle mass.
    normalization = (dx * dz) / (2.0 * jnp.pi * soft_bin_h**2)
    kernel = normalization * jnp.exp(-0.5 * dist_sq / soft_bin_h**2)

    # Scale the kernel by the mass/weight of each particle
    w_kernel = all_weights[None, None, :] * kernel

    # 4. Map Construction
    # Sum across the particle axis (-1) to collapse down to a 2D map: (grid_z, grid_x)
    mass_map = jnp.sum(w_kernel, axis=-1)
    momentum_map = jnp.sum(w_kernel * vy[None, None, :], axis=-1)
    v2_momentum_map = jnp.sum(w_kernel * (vy**2)[None, None, :], axis=-1)

    # Mean velocity and dispersion; negligible-weight pixels are zeroed to prevent
    # numerical instability.
    v_rot_map, sigma_map = _moments_to_maps(mass_map, momentum_map, v2_momentum_map)

    # 5. Output Packaging
    x_edges = jnp.linspace(-extent_x, extent_x, grid_size + 1)
    z_edges = jnp.linspace(-extent_z, extent_z, grid_size + 1)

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

    `bin_maps` builds a dense (grid_z, grid_x, N_particles) kernel array, so a
    high-tracer render (hundreds of thousands of particles, needed to get maps as
    smooth as Voronoi-binned observations) would allocate tens of gigabytes. Here the
    particles are sampled once and then binned in batches of `chunk`, accumulating the
    raw moment sums, which is mathematically identical because every map is a plain
    weighted sum over particles:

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

    dx = 2.0 * extent_x / grid_size
    dz = 2.0 * extent_z / grid_size
    if soft_bin_h is None:
        soft_bin_h = jnp.maximum(dx, dz) * 0.25

    X_centers = jnp.linspace(-extent_x + dx/2, extent_x - dx/2, grid_size)
    Z_centers = jnp.linspace(-extent_z + dz/2, extent_z - dz/2, grid_size)
    normalization = (dx * dz) / (2.0 * jnp.pi * soft_bin_h**2)

    @jax.jit
    def _chunk_sums(xc, zc, vc, wc):
        dz_arr = Z_centers[:, None, None] - zc[None, None, :]
        dx_arr = X_centers[None, :, None] - xc[None, None, :]
        kernel = normalization * jnp.exp(
            -0.5 * (dx_arr**2 + dz_arr**2) / soft_bin_h**2
        )
        w_kernel = wc[None, None, :] * kernel
        return (jnp.sum(w_kernel, axis=-1),
                jnp.sum(w_kernel * vc[None, None, :], axis=-1),
                jnp.sum(w_kernel * (vc**2)[None, None, :], axis=-1))

    n_total = x.shape[0]
    mass_map = jnp.zeros((grid_size, grid_size))
    momentum_map = jnp.zeros((grid_size, grid_size))
    v2_momentum_map = jnp.zeros((grid_size, grid_size))
    for start in range(0, n_total, chunk):
        stop = min(start + chunk, n_total)
        m, p, q = _chunk_sums(x[start:stop], z[start:stop],
                              vy[start:stop], all_weights[start:stop])
        mass_map = mass_map + m
        momentum_map = momentum_map + p
        v2_momentum_map = v2_momentum_map + q

    # Identical moment combination to bin_maps, applied once to the totals.
    v_rot_map, sigma_map = _moments_to_maps(mass_map, momentum_map, v2_momentum_map)

    return {
        'mass': mass_map,
        'v_rot': v_rot_map,
        'sigma': sigma_map,
        'x_edges': jnp.linspace(-extent_x, extent_x, grid_size + 1),
        'z_edges': jnp.linspace(-extent_z, extent_z, grid_size + 1),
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

