"""
Architecture of the Phoenix surrogate, the map (J, theta, potential) -> (x, v).

The map is built so that the symmetries of orbits in an axisymmetric potential that is
symmetric about its midplane hold exactly, whatever the network weights are:

- axisymmetry: the network describes the orbit in the frame rotated by -theta_phi, and the
  result is rotated by theta_phi;
- L_z = J_phi: the tangential velocity is set to |J_phi| / R;
- retrograde orbits are mirror images of prograde ones: (J_phi, theta_phi) -> (-J_phi, -theta_phi)
  maps (y, v_y) -> (-y, -v_y);
- midplane reflection: theta_z -> theta_z + pi maps (z, v_z) -> (-z, -v_z);
- time reversal combined with the mirror: (theta_R, theta_z, theta_phi) ->
  (-theta_R, pi - theta_z, -theta_phi) maps (x, y, z, v_x, v_y, v_z) -> (x, -y, z, -v_x, v_y, -v_z).

These are the conventions of Agama's action-angle variables (checked against
`agama.ActionFinder`, which `phoenix.surrogate.data` uses to make the training set). The last two
are imposed by giving the network only angle features that are invariant under them and
multiplying its outputs with functions of the angles that have the parity of each coordinate.

The network learns corrections to the epicyclic approximation, in units of the epicycle
amplitudes. In the prograde frame (theta_phi = 0):

    X  = R_c - a_R cos(theta_R)            + s_R  c_0
    Y  = (2 Omega / kappa) a_R sin(theta_R)  + s_R  (c_1 sin(theta_R) + c_2 sin(2 theta_z))
    z  = a_z sin(theta_z)                  + a_z  ((c_3 sin(theta_R) + c_4 sin(2 theta_z)) cos(theta_z) + c_5 sin(theta_z))
    VX = a_R sin(theta_R) (kappa - 2 Omega^2 / kappa) + s_v (c_6 sin(theta_R) + c_7 sin(2 theta_z))
    VY = |J_phi| / R_f                     + s_v  c_8
    Vz = a_z nu cos(theta_z)               + a_z nu (c_9 cos(theta_z) + (c_10 sin(theta_R) + c_11 sin(2 theta_z)) sin(theta_z))

with a_R = sqrt(2 J_R / kappa), a_z = sqrt(2 J_z / nu), s_R = sqrt(a_R^2 + a_z^2),
s_v = sqrt(2 J_R kappa + 2 J_z nu), R_c = R_c(|J_phi|), and the frequencies taken at
R_f = R_c(|J_phi| + J_R + J_z), the circular radius of an orbit of about the same size (equal to
R_c for circular orbits, but finite and representative for radial ones). Circular orbits
(J_R = J_z = 0) are therefore exact, planar orbits (J_z = 0) stay exactly in the plane, and the
corrections c_k are of order one for cold and hot orbits alike.
"""
import flax.linen as nn
import jax
import jax.numpy as jnp

from phoenix.distribution_functions.frequencies import (
    _Rc_scalar, _Omega_scalar, _kappa_scalar, _nu_scalar,
)
from phoenix.potentials.combined import total_potential_raw, NETWORK_INPUT_SCALE

ARCHITECTURE = "symmetric_mlp"
N_COEFFS = 12

FEATURE_NAMES = (
    "log1p_JR", "log1p_Jz", "log1p_Jphi",
    "log_Rc", "log_Rf", "log_Omega", "log_kappa_over_Omega", "log_nu_over_Omega",
    "log_M_halo", "log_a_halo", "log_M_disk", "log_a_disk", "log_b_disk", "log_M_bulge", "log_a_bulge",
    "cos_thR", "cos_2thz", "sin_thR_sin_2thz",
)
N_FEATURES = len(FEATURE_NAMES)

# Smallest angular momentum used for a circular radius (kpc km/s): J_phi = 0 has R_c = 0.
L_MIN = 1e-2
# Softening of R in the exact-L_z step (kpc); L_z = J_phi (1 - EPS_R^2 / R^2).
EPS_R = 1e-6
# Floors of the loss scales of (X, Y, z, VX, VY, Vz): kpc and km/s. The model itself has no
# floors; these only keep near-zero amplitudes from turning tiny data errors into huge residuals.
LOSS_SCALE_FLOORS = (0.01, 0.01, 0.005, 1.0, 1.0, 0.5)


def potential_to_physical(potentials):
    """The surrogate's potential input (masses in 1e11 Msun) in physical units."""
    return potentials * jnp.asarray(NETWORK_INPUT_SCALE)


def orbit_physics(actions, pot):
    """
    Epicyclic quantities of each orbit in its own potential.

    Args:
        actions: (N, 3) actions (J_R, J_z, J_phi) in kpc km/s.
        pot: (N, 7) potential parameters in physical units (Msun, kpc).

    Returns:
        dict of (N,) arrays: Lp = |J_phi|, Rc, Rf, Omega, kappa, nu (at Rf), the amplitudes
        a_R, a_z and the scales s_R, s_v.
    """
    Jr = jnp.maximum(actions[:, 0], 0.0)
    Jz = jnp.maximum(actions[:, 1], 0.0)
    Lp = jnp.abs(actions[:, 2])

    def single(jr, jz, lp, p):
        p = tuple(p[i] for i in range(7))
        Rc = _Rc_scalar(total_potential_raw, jnp.maximum(lp, L_MIN), 8.0, *p)
        Rf = _Rc_scalar(total_potential_raw, jnp.maximum(lp + jr + jz, L_MIN), 8.0, *p)
        return (Rc, Rf,
                _Omega_scalar(total_potential_raw, Rf, *p),
                _kappa_scalar(total_potential_raw, Rf, *p),
                _nu_scalar(total_potential_raw, Rf, *p))

    Rc, Rf, Om, kap, nuz = jax.vmap(single)(Jr, Jz, Lp, pot)
    a_R = jnp.sqrt(2.0 * Jr / kap)
    a_z = jnp.sqrt(2.0 * Jz / nuz)
    return {
        "Jr": Jr, "Jz": Jz, "Lp": Lp, "Rc": Rc, "Rf": Rf,
        "Omega": Om, "kappa": kap, "nu": nuz,
        "a_R": a_R, "a_z": a_z,
        "s_R": jnp.sqrt(a_R**2 + a_z**2),
        "s_v": jnp.sqrt(2.0 * Jr * kap + 2.0 * Jz * nuz),
    }


def features(angles, pot, phys):
    """The (N, N_FEATURES) network inputs, before standardisation (see `FEATURE_NAMES`).

    Only angle features invariant under the midplane reflection and the time-reversal mirror
    enter, so the network output cannot break those symmetries.
    """
    th_r, th_z = angles[:, 0], angles[:, 1]
    Om = phys["Omega"]
    return jnp.column_stack([
        jnp.log1p(phys["Jr"]), jnp.log1p(phys["Jz"]), jnp.log1p(phys["Lp"]),
        jnp.log(phys["Rc"]), jnp.log(phys["Rf"]),
        jnp.log(Om), jnp.log(phys["kappa"] / Om), jnp.log(phys["nu"] / Om),
        jnp.log(pot / jnp.asarray(NETWORK_INPUT_SCALE)),
        jnp.cos(th_r), jnp.cos(2.0 * th_z), jnp.sin(th_r) * jnp.sin(2.0 * th_z),
    ])


def frame_prediction(coeffs, angles, phys):
    """
    The orbit in the prograde frame (theta_phi = 0) from the network's coefficients.

    Returns (N, 6) = (X, Y, z, VX, VY, Vz); the tangential velocity is |J_phi| / R exactly.
    """
    c = coeffs
    th_r, th_z = angles[:, 0], angles[:, 1]
    sr, cr = jnp.sin(th_r), jnp.cos(th_r)
    sz, cz = jnp.sin(th_z), jnp.cos(th_z)
    s2z = jnp.sin(2.0 * th_z)
    Om, kap, nuz = phys["Omega"], phys["kappa"], phys["nu"]
    a_R, a_z, s_R, s_v = phys["a_R"], phys["a_z"], phys["s_R"], phys["s_v"]
    q = 2.0 * Om / kap

    X = phys["Rc"] - a_R * cr + s_R * c[:, 0]
    Y = q * a_R * sr + s_R * (c[:, 1] * sr + c[:, 2] * s2z)
    z = a_z * (sz + (c[:, 3] * sr + c[:, 4] * s2z) * cz + c[:, 5] * sz)
    VX = a_R * sr * (kap - q * Om) + s_v * (c[:, 6] * sr + c[:, 7] * s2z)
    VY = phys["Lp"] / phys["Rf"] + s_v * c[:, 8]
    Vz = a_z * nuz * (cz + c[:, 9] * cz + (c[:, 10] * sr + c[:, 11] * s2z) * sz)

    # Exact L_z: keep the radial part of the in-plane velocity, set the tangential part.
    R2 = X**2 + Y**2 + EPS_R**2
    R = jnp.sqrt(R2)
    v_rad = (X * VX + Y * VY) / R
    v_tan = phys["Lp"] / R
    VX = (v_rad * X - v_tan * Y) / R
    VY = (v_rad * Y + v_tan * X) / R
    return jnp.column_stack([X, Y, z, VX, VY, Vz])


def frame_to_physical(frame, actions, angles):
    """Mirror retrograde orbits and rotate the frame by theta_phi: (N, 6) -> (x, y, z, vx, vy, vz)."""
    s = jnp.where(actions[:, 2] < 0.0, -1.0, 1.0)
    X, Y, z, VX, VY, Vz = (frame[:, i] for i in range(6))
    Y, VY = s * Y, s * VY
    c, sn = jnp.cos(angles[:, 2]), jnp.sin(angles[:, 2])
    return jnp.column_stack([c * X - sn * Y, sn * X + c * Y, z, c * VX - sn * VY, sn * VX + c * VY, Vz])


def physical_to_frame(xv, actions, angles):
    """Inverse of `frame_to_physical`: the training targets in the prograde frame."""
    s = jnp.where(actions[:, 2] < 0.0, -1.0, 1.0)
    x, y, z, vx, vy, vz = (xv[:, i] for i in range(6))
    c, sn = jnp.cos(angles[:, 2]), jnp.sin(angles[:, 2])
    X, Y = c * x + sn * y, -sn * x + c * y
    VX, VY = c * vx + sn * vy, -sn * vx + c * vy
    return jnp.column_stack([X, s * Y, z, VX, s * VY, vz])


def loss_scales(phys):
    """(N, 6) residual scales of (X, Y, z, VX, VY, Vz): the epicycle amplitudes, floored."""
    a_z = phys["a_z"]
    scales = jnp.column_stack([phys["s_R"], phys["s_R"], a_z, phys["s_v"], phys["s_v"], a_z * phys["nu"]])
    return jnp.maximum(scales, jnp.asarray(LOSS_SCALE_FLOORS))


class CoefficientNet(nn.Module):
    """Residual MLP from the invariant features to the 12 coefficients c_k."""
    hidden: int = 256
    blocks: int = 6

    @nn.compact
    def __call__(self, f):
        h = nn.silu(nn.Dense(self.hidden)(f))
        for _ in range(self.blocks):
            r = h
            h = nn.silu(nn.Dense(self.hidden)(h))
            h = nn.Dense(self.hidden)(h)
            h = nn.silu(h + r)
        # Zero-initialised output: an untrained network is the epicyclic approximation.
        return nn.Dense(N_COEFFS, kernel_init=nn.initializers.zeros)(h)


def forward(net, params, feat_mean, feat_std, actions, angles, potentials):
    """
    The full surrogate: actions (N, 3), angles (N, 3) and the potential in the network
    convention (N, 7; masses in 1e11 Msun) -> (N, 6) phase-space coordinates.
    """
    pot = potential_to_physical(potentials)
    phys = orbit_physics(actions, pot)
    f = (features(angles, pot, phys) - feat_mean) / feat_std
    coeffs = net.apply({"params": params}, f)
    return frame_to_physical(frame_prediction(coeffs, angles, phys), actions, angles)


class LegacySurrogate(nn.Module):
    """The first Phoenix network (weights of 2026-11-09): a plain MLP on
    (J, sin theta, cos theta, potential) -> (x, v) without any built-in physics."""
    hidden_features: int = 256
    num_blocks: int = 4
    output_features: int = 6

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.hidden_features)(x)
        x = nn.silu(x)
        for i in range(self.num_blocks):
            # explicit names: the saved weights use the original class name
            x = _LegacyResidualBlock(features=self.hidden_features, name=f"ResidualBlock_{i}")(x)
        return nn.Dense(self.output_features)(x)


class _LegacyResidualBlock(nn.Module):
    features: int

    @nn.compact
    def __call__(self, x):
        residual = x
        x = nn.Dense(self.features)(x)
        x = nn.silu(x)
        x = nn.Dense(self.features)(x)
        return nn.silu(x + residual)
