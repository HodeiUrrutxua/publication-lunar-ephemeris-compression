"""Tests for non-singular equinoctial element conversions and secular reference."""

from __future__ import annotations

import numpy as np
import pytest

from ephem_comp.elements.equinoctial import (
    cartesian_to_equinoctial,
    equinoctial_to_cartesian,
)
from ephem_comp.elements.reference import fit_secular_reference
from ephem_comp.truth.spice_loader import (
    DEFAULT_KERNEL_DIR,
    DEFAULT_KERNELS,
    sample_spice_trajectory,
)

_MU_MOON = 4.902800066e12
_DAYS_TO_S = 86_400.0


def _classical_to_cartesian(
    a: float,
    e: float,
    inc: float,
    raan: float,
    argp: float,
    nu: float,
    mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    p_semi = a * (1.0 - e * e)
    r_mag = p_semi / (1.0 + e * np.cos(nu))
    r_pf = np.array([r_mag * np.cos(nu), r_mag * np.sin(nu), 0.0])
    factor = np.sqrt(mu / p_semi)
    v_pf = np.array([-factor * np.sin(nu), factor * (e + np.cos(nu)), 0.0])

    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(inc), np.sin(inc)
    cw, sw = np.cos(argp), np.sin(argp)

    rot = np.array(
        [
            [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
            [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
            [sw * si, cw * si, ci],
        ]
    )
    return rot @ r_pf, rot @ v_pf


@pytest.mark.parametrize(
    ("name", "a", "e", "inc_deg", "raan_deg", "argp_deg", "nu_deg"),
    [
        ("circular_equatorial", 4.0e6, 0.0, 0.0, 0.0, 0.0, 42.0),
        ("near_circular", 4.0e6, 1e-8, 1e-8, 35.0, 120.0, 215.0),
        ("polar_low", 3.87e6, 0.001, 89.986, 34.191, 67.166, 7.026),
        ("elfo_high_ecc", 1.131594e7, 0.692, 59.373, 321.019, 92.494, 137.0),
    ],
)
def test_equinoctial_round_trip_regimes(
    name: str,
    a: float,
    e: float,
    inc_deg: float,
    raan_deg: float,
    argp_deg: float,
    nu_deg: float,
) -> None:
    del name
    r, v = _classical_to_cartesian(
        a,
        e,
        np.deg2rad(inc_deg),
        np.deg2rad(raan_deg),
        np.deg2rad(argp_deg),
        np.deg2rad(nu_deg),
        _MU_MOON,
    )
    elem = cartesian_to_equinoctial(r, v, _MU_MOON)
    assert elem.shape == (6,)
    assert np.isclose(elem[0], a, rtol=1e-13)
    assert np.isclose(np.hypot(elem[1], elem[2]), e, atol=1e-13, rtol=1e-12)

    r_rec, v_rec = equinoctial_to_cartesian(elem, _MU_MOON)
    assert np.linalg.norm(r_rec - r) / np.linalg.norm(r) < 1e-13
    assert np.linalg.norm(v_rec - v) / np.linalg.norm(v) < 1e-13


def test_equinoctial_round_trip_de440_moon_and_secular_ref() -> None:
    if any(not (DEFAULT_KERNEL_DIR / k).exists() for k in DEFAULT_KERNELS):
        pytest.skip("SPICE kernels not downloaded.")

    traj = sample_spice_trajectory(
        target="MOON",
        observer="EARTH",
        frame="J2000",
        start_utc="2027-01-01T00:00:00",
        duration_s=365.25 * _DAYS_TO_S,
        n_samples=1462,
        mu_mode="sum",
        sampling="uniform",
    )
    elems = cartesian_to_equinoctial(
        traj.positions_m, traj.velocities_mps, traj.mu_m3s2, unwrap_lambda=True
    )
    assert elems.shape == (1462, 6)
    # Mean longitude must be strictly increasing across the year.
    assert np.all(np.diff(elems[:, 5]) > 0.0)

    r_rec, v_rec = equinoctial_to_cartesian(elems, traj.mu_m3s2)
    rel_pos = np.max(
        np.linalg.norm(r_rec - traj.positions_m, axis=1) / np.linalg.norm(traj.positions_m, axis=1)
    )
    rel_vel = np.max(
        np.linalg.norm(v_rec - traj.velocities_mps, axis=1)
        / np.linalg.norm(traj.velocities_mps, axis=1)
    )
    assert rel_pos < 1e-13
    assert rel_vel < 1e-13

    ref = fit_secular_reference(traj.times_et, elems, slow_degree=1)
    residuals = ref.residuals(traj.times_et, elems)
    assert np.max(np.abs(residuals[:, 5])) < 0.5
