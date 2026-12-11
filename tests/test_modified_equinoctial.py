"""Unit tests for Walker et al. (1985) modified equinoctial element conversions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ephem_comp.elements.equinoctial import (
    cartesian_to_equinoctial,
    equinoctial_to_cartesian,
)
from ephem_comp.elements.modified_equinoctial import (
    cartesian_to_modified_equinoctial,
    modified_equinoctial_to_cartesian,
)

_MU_MOON = 4.90279996708864e12


def _keplerian_to_cartesian(
    a: float, e: float, inc: float, raan: float, argp: float, nu: float, mu: float
) -> tuple[np.ndarray, np.ndarray]:
    """Reference Keplerian-to-Cartesian conversion for elliptic & hyperbolic orbits."""
    p = a * (1.0 - e * e)
    r_mag = p / (1.0 + e * math.cos(nu))
    r_pqw = np.array([r_mag * math.cos(nu), r_mag * math.sin(nu), 0.0])
    v_fac = math.sqrt(mu / p)
    v_pqw = np.array([-v_fac * math.sin(nu), v_fac * (e + math.cos(nu)), 0.0])

    cO, sO = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inc), math.sin(inc)
    cw, sw = math.cos(argp), math.sin(argp)
    rot = np.array(
        [
            [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
            [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
            [sw * si, cw * si, ci],
        ],
        dtype=np.float64,
    )
    return rot @ r_pqw, rot @ v_pqw


@pytest.mark.parametrize(
    ("a", "e", "inc_deg", "raan_deg", "argp_deg", "nu_deg"),
    [
        (3_870e3, 0.0, 89.986, 45.0, 0.0, 120.0),  # circular polar
        (6_541.4e3, 0.60, 62.94, 15.0, 90.0, 35.0),  # 12 h ELFO
        (9_748.14e3, 0.70, 50.638, 210.0, 270.0, 180.0),  # 24 h ELFO apolune
        (11_315.94e3, 0.692, 59.373, 300.0, 90.0, 0.0),  # 30 h ELFO perilune
        (40_858e3, 0.948, 88.0, 110.0, 270.0, 250.0),  # Gateway NRHO
        (10_000e3, 0.0, 0.0, 0.0, 0.0, 72.0),  # circular equatorial
        (12_000e3, 0.85, 170.0, 33.0, 145.0, 290.0),  # high-inclination retrograde
        (-15_000e3, 1.50, 42.0, 80.0, 120.0, 60.0),  # hyperbolic escape!
    ],
)
def test_mee_roundtrip_all_regimes(
    a: float, e: float, inc_deg: float, raan_deg: float, argp_deg: float, nu_deg: float
) -> None:
    """Verify machine-precision round-trip across circular, eccentric, NRHO, and hyperbolic."""
    r, v = _keplerian_to_cartesian(
        a,
        e,
        math.radians(inc_deg),
        math.radians(raan_deg),
        math.radians(argp_deg),
        math.radians(nu_deg),
        _MU_MOON,
    )
    mee = cartesian_to_modified_equinoctial(r, v, _MU_MOON)
    assert mee.shape == (6,)
    assert math.isclose(mee[0], a * (1.0 - e * e), rel_tol=1e-12)
    assert math.isclose(math.hypot(mee[1], mee[2]), e, abs_tol=1e-12)

    r_rec, v_rec = modified_equinoctial_to_cartesian(mee, _MU_MOON)
    assert np.linalg.norm(r_rec - r) / np.linalg.norm(r) < 1e-13
    assert np.linalg.norm(v_rec - v) / np.linalg.norm(v) < 1e-13


def test_mee_consistency_with_classical_equinoctial() -> None:
    """Verify exact mathematical identities linking MEE and Broucke-Cefola elements."""
    rng = np.random.default_rng(42)
    n_pts = 500
    a_arr = rng.uniform(3_500e3, 50_000e3, n_pts)
    e_arr = rng.uniform(0.0, 0.95, n_pts)
    inc_arr = rng.uniform(0.0, math.radians(175.0), n_pts)
    raan_arr = rng.uniform(0.0, 2.0 * math.pi, n_pts)
    argp_arr = rng.uniform(0.0, 2.0 * math.pi, n_pts)
    nu_arr = rng.uniform(0.0, 2.0 * math.pi, n_pts)

    rs = np.empty((n_pts, 3))
    vs = np.empty((n_pts, 3))
    for i in range(n_pts):
        rs[i], vs[i] = _keplerian_to_cartesian(
            a_arr[i], e_arr[i], inc_arr[i], raan_arr[i], argp_arr[i], nu_arr[i], _MU_MOON
        )

    ce = cartesian_to_equinoctial(rs, vs, _MU_MOON, unwrap_lambda=False)
    mee = cartesian_to_modified_equinoctial(rs, vs, _MU_MOON, unwrap_true_longitude=False)

    # Exact relations: p = a*(1-e^2), f = k_ce, g = h_ce, h = q_ce, k = p_ce
    e_sq = ce[:, 1] ** 2 + ce[:, 2] ** 2
    np.testing.assert_allclose(mee[:, 0], ce[:, 0] * (1.0 - e_sq), rtol=1e-12)
    np.testing.assert_allclose(mee[:, 1], ce[:, 2], atol=1e-12)
    np.testing.assert_allclose(mee[:, 2], ce[:, 1], atol=1e-12)
    np.testing.assert_allclose(mee[:, 3], ce[:, 4], atol=1e-12)
    np.testing.assert_allclose(mee[:, 4], ce[:, 3], atol=1e-12)

    r_ce, v_ce = equinoctial_to_cartesian(ce, _MU_MOON)
    r_mee, v_mee = modified_equinoctial_to_cartesian(mee, _MU_MOON)
    assert np.max(np.linalg.norm(r_mee - r_ce, axis=1) / np.linalg.norm(rs, axis=1)) < 1e-12
    assert np.max(np.linalg.norm(v_mee - v_ce, axis=1) / np.linalg.norm(vs, axis=1)) < 1e-12


def test_mee_unwrapped_trajectory_and_velocity_derivative() -> None:
    """Verify continuous L unwrapping and analytical velocity vs central finite difference."""
    a, e, inc, raan, argp = 9_748.14e3, 0.70, math.radians(50.638), 0.7, 4.71
    n = math.sqrt(_MU_MOON / (a**3))
    dt = 60.0
    ts = np.arange(0.0, 2.5 * (2.0 * math.pi / n), dt)

    # Solve Kepler's equation along exact two-body orbit
    M = n * ts
    E = M.copy()
    for _ in range(15):
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    nu = 2.0 * np.arctan2(
        math.sqrt(1.0 + e) * np.sin(0.5 * E),
        math.sqrt(1.0 - e) * np.cos(0.5 * E),
    )

    rs = np.empty((len(ts), 3))
    vs = np.empty((len(ts), 3))
    for i in range(len(ts)):
        rs[i], vs[i] = _keplerian_to_cartesian(a, e, inc, raan, argp, float(nu[i]), _MU_MOON)

    mee = cartesian_to_modified_equinoctial(rs, vs, _MU_MOON, unwrap_true_longitude=True)
    # L must be strictly increasing across >2 revolutions
    assert np.all(np.diff(mee[:, 5]) > 0.0)
    assert mee[-1, 5] - mee[0, 5] > 4.0 * math.pi

    r_rec, v_rec = modified_equinoctial_to_cartesian(mee, _MU_MOON)
    # Central finite difference check on smooth interior points
    h_fd = 1.0  # 1 s
    t_mid = ts[50]
    def _eval_r(t_val: float) -> np.ndarray:
        m_val = n * t_val
        e_val = m_val
        for _ in range(15):
            e_val -= (e_val - e * math.sin(e_val) - m_val) / (1.0 - e * math.cos(e_val))
        nu_val = 2.0 * math.atan2(
            math.sqrt(1.0 + e) * math.sin(0.5 * e_val),
            math.sqrt(1.0 - e) * math.cos(0.5 * e_val),
        )
        return _keplerian_to_cartesian(a, e, inc, raan, argp, nu_val, _MU_MOON)[0]

    v_fd = (_eval_r(t_mid + h_fd) - _eval_r(t_mid - h_fd)) / (2.0 * h_fd)
    assert np.linalg.norm(v_rec[50] - v_fd) < 1e-4
    assert np.max(np.linalg.norm(r_rec - rs, axis=1) / np.linalg.norm(rs, axis=1)) < 1e-13
    assert np.max(np.linalg.norm(v_rec - vs, axis=1) / np.linalg.norm(vs, axis=1)) < 1e-13


def test_mee_error_validation() -> None:
    """Verify clear ValueErrors on invalid inputs."""
    with pytest.raises(ValueError, match="positive"):
        cartesian_to_modified_equinoctial(
            np.array([1e7, 0.0, 0.0]), np.array([0.0, 1e3, 0.0]), -1.0
        )
    with pytest.raises(ValueError, match="Semi-latus rectum"):
        modified_equinoctial_to_cartesian(np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), _MU_MOON)
    with pytest.raises(ValueError, match="Non-physical orbital radius"):
        modified_equinoctial_to_cartesian(np.array([1e7, 2.0, 0.0, 0.0, 0.0, math.pi]), _MU_MOON)
