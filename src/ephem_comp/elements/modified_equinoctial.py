"""Non-singular modified equinoctial orbital element conversions in SI units.

Conventions (Walker, Ireland & Owens, 1985; prograde I = +1):
    elements = [p, f, g, h, k, L]
    p = a * (1 - e^2) = |r x v|^2 / mu   (semi-latus rectum, m)
    f = e * cos(Omega + omega)
    g = e * sin(Omega + omega)
    h = tan(i / 2) * cos(Omega)
    k = tan(i / 2) * sin(Omega)
    L = Omega + omega + nu               (true longitude, rad)

Unlike classical equinoctial elements (Broucke & Cefola, 1972), modified equinoctial
elements remain nonsingular for parabolic (e = 1) and hyperbolic (e > 1) trajectories
and recover Cartesian position and osculating velocity in closed algebraic form without
solving Kepler's equation.
"""

from __future__ import annotations

import numpy as np

MEE_ELEMENT_NAMES: tuple[str, ...] = ("p", "f", "g", "h", "k", "L")
_TWO_PI = 2.0 * np.pi


def _mee_frame(h: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute equinoctial basis unit vectors ``f_hat`` and ``g_hat``, shape ``(N, 3)``."""
    h2 = h * h
    k2 = k * k
    hk2 = 2.0 * h * k
    inv_s2 = 1.0 / (1.0 + h2 + k2)

    f_hat = np.stack(
        [
            (1.0 + h2 - k2) * inv_s2,
            hk2 * inv_s2,
            (-2.0 * k) * inv_s2,
        ],
        axis=-1,
    )
    g_hat = np.stack(
        [
            hk2 * inv_s2,
            (1.0 - h2 + k2) * inv_s2,
            (2.0 * h) * inv_s2,
        ],
        axis=-1,
    )
    return f_hat, g_hat


def cartesian_to_modified_equinoctial(
    positions_m: np.ndarray,
    velocities_mps: np.ndarray,
    mu_m3s2: float,
    unwrap_true_longitude: bool = True,
) -> np.ndarray:
    """Convert Cartesian states ``(r, v)`` in SI units to modified equinoctial elements.

    Args:
        positions_m: Position vectors in meters, shape ``(N, 3)`` or ``(3,)``.
        velocities_mps: Velocity vectors in m/s, shape ``(N, 3)`` or ``(3,)``.
        mu_m3s2: Gravitational parameter in ``m^3/s^2``.
        unwrap_true_longitude: If True and input is a trajectory ``(N, 3)``, unwrap
            true longitude ``L`` continuously across ``2*pi`` boundaries.

    Returns:
        Array of modified equinoctial elements ``[p, f, g, h, k, L]`` with shape
        ``(N, 6)`` or ``(6,)`` matching the input dimensionality.
    """
    if mu_m3s2 <= 0.0:
        raise ValueError(f"mu_m3s2 must be positive, got {mu_m3s2}")

    r = np.asarray(positions_m, dtype=np.float64)
    v = np.asarray(velocities_mps, dtype=np.float64)
    single_input = r.ndim == 1
    if single_input:
        r = r[np.newaxis, :]
        v = v[np.newaxis, :]

    if r.shape != v.shape or r.ndim != 2 or r.shape[1] != 3:
        raise ValueError(
            "Expected matching shapes (N, 3) or (3,), got "
            f"{positions_m.shape} & {velocities_mps.shape}"
        )

    r_norm = np.linalg.norm(r, axis=1)
    if np.any(r_norm <= 0.0):
        raise ValueError("Degenerate zero position vector encountered.")

    w_vec = np.cross(r, v)
    w_sq = np.sum(w_vec * w_vec, axis=1)
    if np.any(w_sq <= 0.0):
        raise ValueError("Degenerate angular momentum vector encountered.")
    w_norm = np.sqrt(w_sq)
    w_hat = w_vec / w_norm[:, np.newaxis]

    denom = 1.0 + w_hat[:, 2]
    if np.any(denom <= 1e-14):
        raise ValueError("Retrograde equatorial singularity (i ~ 180 deg) encountered.")

    p = w_sq / mu_m3s2
    h = -w_hat[:, 1] / denom
    k = w_hat[:, 0] / denom

    f_hat, g_hat = _mee_frame(h, k)

    e_vec = np.cross(v, w_vec) / mu_m3s2 - r / r_norm[:, np.newaxis]
    f = np.sum(e_vec * f_hat, axis=1)
    g = np.sum(e_vec * g_hat, axis=1)

    x1 = np.sum(r * f_hat, axis=1)
    y1 = np.sum(r * g_hat, axis=1)
    true_lon = np.mod(np.arctan2(y1, x1), _TWO_PI)

    if unwrap_true_longitude and len(true_lon) > 1:
        true_lon = np.unwrap(true_lon)

    elements = np.column_stack([p, f, g, h, k, true_lon])
    return elements[0] if single_input else elements


def modified_equinoctial_to_cartesian(
    elements: np.ndarray,
    mu_m3s2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert modified equinoctial elements ``[p, f, g, h, k, L]`` to Cartesian ``(r, v)``.

    Both position and osculating velocity are evaluated in closed algebraic form with
    zero Kepler-equation iterations.

    Args:
        elements: Array of shape ``(N, 6)`` or ``(6,)``.
        mu_m3s2: Gravitational parameter in ``m^3/s^2``.

    Returns:
        Tuple ``(positions_m, velocities_mps)`` with shapes matching input.
    """
    if mu_m3s2 <= 0.0:
        raise ValueError(f"mu_m3s2 must be positive, got {mu_m3s2}")

    elem = np.asarray(elements, dtype=np.float64)
    single_input = elem.ndim == 1
    if single_input:
        elem = elem[np.newaxis, :]

    if elem.ndim != 2 or elem.shape[1] != 6:
        raise ValueError(f"Expected shape (N, 6) or (6,), got {elements.shape}")

    p = elem[:, 0]
    f = elem[:, 1]
    g = elem[:, 2]
    h = elem[:, 3]
    k = elem[:, 4]
    true_lon = elem[:, 5]

    if np.any(p <= 0.0):
        raise ValueError("Semi-latus rectum p must be positive.")

    cos_l = np.cos(true_lon)
    sin_l = np.sin(true_lon)
    w_q = 1.0 + f * cos_l + g * sin_l
    if np.any(w_q <= 0.0):
        raise ValueError("Non-physical orbital radius factor (1 + f*cos(L) + g*sin(L) <= 0).")

    r = p / w_q
    x1 = r * cos_l
    y1 = r * sin_l

    sqrt_mu_p = np.sqrt(mu_m3s2 / p)
    vx1 = -sqrt_mu_p * (sin_l + g)
    vy1 = sqrt_mu_p * (cos_l + f)

    f_hat, g_hat = _mee_frame(h, k)
    positions_m = x1[:, np.newaxis] * f_hat + y1[:, np.newaxis] * g_hat
    velocities_mps = vx1[:, np.newaxis] * f_hat + vy1[:, np.newaxis] * g_hat

    if single_input:
        return positions_m[0], velocities_mps[0]
    return positions_m, velocities_mps
