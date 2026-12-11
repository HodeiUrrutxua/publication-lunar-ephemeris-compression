"""Non-singular prograde equinoctial orbital element conversions in SI units.

Conventions (Broucke & Cefola, 1972):
    elements = [a, h, k, p, q, lam]
    h = e * sin(Omega + omega)
    k = e * cos(Omega + omega)
    p = tan(i / 2) * sin(Omega)
    q = tan(i / 2) * cos(Omega)
    lam = Omega + omega + M
"""

from __future__ import annotations

import numpy as np

ELEMENT_NAMES: tuple[str, ...] = ("a", "h", "k", "p", "q", "lam")
_TWO_PI = 2.0 * np.pi


def _equinoctial_frame(
    p: np.ndarray, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute equinoctial basis unit vectors ``f_hat`` and ``g_hat``, shape ``(N, 3)``."""
    p2 = p * p
    q2 = q * q
    pq2 = 2.0 * p * q
    inv_s2 = 1.0 / (1.0 + p2 + q2)

    f_hat = np.stack(
        [
            (1.0 - p2 + q2) * inv_s2,
            pq2 * inv_s2,
            (-2.0 * p) * inv_s2,
        ],
        axis=-1,
    )
    g_hat = np.stack(
        [
            pq2 * inv_s2,
            (1.0 + p2 - q2) * inv_s2,
            (2.0 * q) * inv_s2,
        ],
        axis=-1,
    )
    return f_hat, g_hat


def cartesian_to_equinoctial(
    positions_m: np.ndarray,
    velocities_mps: np.ndarray,
    mu_m3s2: float,
    unwrap_lambda: bool = True,
) -> np.ndarray:
    """Convert Cartesian states ``(r, v)`` in SI units to equinoctial elements.

    Args:
        positions_m: Position vectors in meters, shape ``(N, 3)`` or ``(3,)``.
        velocities_mps: Velocity vectors in m/s, shape ``(N, 3)`` or ``(3,)``.
        mu_m3s2: Gravitational parameter in ``m^3/s^2``.
        unwrap_lambda: If True and input is a trajectory ``(N, 3)``, unwrap mean
            longitude ``lam`` continuously across ``2*pi`` boundaries.

    Returns:
        Array of equinoctial elements ``[a, h, k, p, q, lam]`` with shape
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
    v_sq = np.sum(v * v, axis=1)
    inv_a = 2.0 / r_norm - v_sq / mu_m3s2
    if np.any(inv_a <= 0.0):
        raise ValueError("Non-elliptic state encountered (semi-major axis <= 0).")
    a = 1.0 / inv_a

    w_vec = np.cross(r, v)
    w_norm = np.linalg.norm(w_vec, axis=1)
    if np.any(w_norm <= 0.0):
        raise ValueError("Degenerate angular momentum vector encountered.")
    w_hat = w_vec / w_norm[:, np.newaxis]

    denom = 1.0 + w_hat[:, 2]
    if np.any(denom <= 1e-14):
        raise ValueError("Retrograde equatorial singularity (i ~ 180 deg) encountered.")

    p = w_hat[:, 0] / denom
    q = -w_hat[:, 1] / denom

    f_hat, g_hat = _equinoctial_frame(p, q)

    e_vec = np.cross(v, w_vec) / mu_m3s2 - r / r_norm[:, np.newaxis]
    k = np.sum(e_vec * f_hat, axis=1)
    h = np.sum(e_vec * g_hat, axis=1)

    e_sq = h * h + k * k
    if np.any(e_sq >= 1.0):
        raise ValueError("Non-elliptic eccentricity (e >= 1) encountered.")

    x1 = np.sum(r * f_hat, axis=1)
    y1 = np.sum(r * g_hat, axis=1)
    eta = np.sqrt(1.0 - e_sq)
    beta = 1.0 / (1.0 + eta)

    inv_a_eta = 1.0 / (a * eta)
    cos_F = k + ((1.0 - k * k * beta) * x1 - h * k * beta * y1) * inv_a_eta
    sin_F = h + ((1.0 - h * h * beta) * y1 - h * k * beta * x1) * inv_a_eta

    F = np.arctan2(sin_F, cos_F)
    lam = np.mod(F - k * sin_F + h * cos_F, _TWO_PI)

    if unwrap_lambda and len(lam) > 1:
        lam = np.unwrap(lam)

    elements = np.column_stack([a, h, k, p, q, lam])
    return elements[0] if single_input else elements


def _solve_generalized_kepler(
    h: np.ndarray,
    k: np.ndarray,
    lam_mod: np.ndarray,
    tol: float = 1e-14,
    max_iter: int = 20,
) -> np.ndarray:
    """Solve ``F - k*sin(F) + h*cos(F) = lam_mod`` for ``F`` using Halley's method."""
    F = lam_mod + k * np.sin(lam_mod) - h * np.cos(lam_mod)
    for _ in range(max_iter):
        sin_F = np.sin(F)
        cos_F = np.cos(F)
        g = F - k * sin_F + h * cos_F - lam_mod
        if np.max(np.abs(g)) < tol:
            break
        gp = 1.0 - k * cos_F - h * sin_F
        gpp = k * sin_F - h * cos_F
        F = F - (2.0 * g * gp) / (2.0 * gp * gp - g * gpp)
    return F


def equinoctial_to_cartesian(
    elements: np.ndarray,
    mu_m3s2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert equinoctial elements ``[a, h, k, p, q, lam]`` to Cartesian ``(r, v)`` in SI.

    Velocity is computed analytically from the osculating elements ("velocity for free").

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

    a = elem[:, 0]
    h = elem[:, 1]
    k = elem[:, 2]
    p = elem[:, 3]
    q = elem[:, 4]
    lam = elem[:, 5]

    if np.any(a <= 0.0):
        raise ValueError("Semi-major axis must be positive.")
    e_sq = h * h + k * k
    if np.any(e_sq >= 1.0):
        raise ValueError("Eccentricity must satisfy h^2 + k^2 < 1.")

    lam_mod = np.mod(lam, _TWO_PI)
    F = _solve_generalized_kepler(h, k, lam_mod)
    sin_F = np.sin(F)
    cos_F = np.cos(F)

    eta = np.sqrt(1.0 - e_sq)
    beta = 1.0 / (1.0 + eta)
    hk_beta = h * k * beta

    x1 = a * ((1.0 - h * h * beta) * cos_F + hk_beta * sin_F - k)
    y1 = a * (hk_beta * cos_F + (1.0 - k * k * beta) * sin_F - h)

    r = a * (1.0 - k * cos_F - h * sin_F)
    n = np.sqrt(mu_m3s2 / (a * a * a))
    factor = (n * a * a) / r

    vx1 = factor * (hk_beta * cos_F - (1.0 - h * h * beta) * sin_F)
    vy1 = factor * ((1.0 - k * k * beta) * cos_F - hk_beta * sin_F)

    f_hat, g_hat = _equinoctial_frame(p, q)
    positions_m = x1[:, np.newaxis] * f_hat + y1[:, np.newaxis] * g_hat
    velocities_mps = vx1[:, np.newaxis] * f_hat + vy1[:, np.newaxis] * g_hat

    if single_input:
        return positions_m[0], velocities_mps[0]
    return positions_m, velocities_mps
