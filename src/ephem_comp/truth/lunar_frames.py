"""Lunar reference frame transforms (MCI, PA, PAI) and propagated SPK loaders in SI units."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import spiceypy

from ephem_comp.truth.spice_loader import TrajectoryData, spice_kernels

# Exact gravitational parameter and reference radius from GMAT's grgm900c.cof (converted to SI).
GRGM900C_MU_M3S2 = 4.90279996708864e12
GRGM900C_RADIUS_M = 1_738_000.0

LunarFrame = Literal["MCI", "PA", "PAI"]
_TWO_PI = 2.0 * np.pi


def keplerian_to_cartesian(
    a_m: float,
    ecc: float,
    inc_rad: float,
    raan_rad: float,
    aop_rad: float,
    ta_rad: float,
    mu_m3s2: float = GRGM900C_MU_M3S2,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert classical elliptic Keplerian elements to Cartesian ``(r, v)`` in SI units."""
    if a_m <= 0.0:
        raise ValueError(f"Semi-major axis must be positive, got {a_m}")
    if ecc < 0.0 or ecc >= 1.0:
        raise ValueError(f"Eccentricity must satisfy 0 <= ecc < 1, got {ecc}")
    if mu_m3s2 <= 0.0:
        raise ValueError(f"mu_m3s2 must be positive, got {mu_m3s2}")

    p_m = a_m * (1.0 - ecc * ecc)
    cos_nu = float(np.cos(ta_rad))
    sin_nu = float(np.sin(ta_rad))
    r_norm = p_m / (1.0 + ecc * cos_nu)

    r_pqw = np.array([r_norm * cos_nu, r_norm * sin_nu, 0.0], dtype=np.float64)
    vel_scale = np.sqrt(mu_m3s2 / p_m)
    v_pqw = vel_scale * np.array([-sin_nu, ecc + cos_nu, 0.0], dtype=np.float64)

    c_raan = float(np.cos(raan_rad))
    s_raan = float(np.sin(raan_rad))
    c_inc = float(np.cos(inc_rad))
    s_inc = float(np.sin(inc_rad))
    c_aop = float(np.cos(aop_rad))
    s_aop = float(np.sin(aop_rad))

    rot = np.array(
        [
            [
                c_raan * c_aop - s_raan * s_aop * c_inc,
                -c_raan * s_aop - s_raan * c_aop * c_inc,
                s_raan * s_inc,
            ],
            [
                s_raan * c_aop + c_raan * s_aop * c_inc,
                -s_raan * s_aop + c_raan * c_aop * c_inc,
                -c_raan * s_inc,
            ],
            [s_aop * s_inc, c_aop * s_inc, c_inc],
        ],
        dtype=np.float64,
    )
    return rot @ r_pqw, rot @ v_pqw


def cartesian_to_keplerian(
    r_m: np.ndarray,
    v_mps: np.ndarray,
    mu_m3s2: float = GRGM900C_MU_M3S2,
) -> tuple[float, float, float, float, float, float]:
    """Convert single Cartesian ``(r, v)`` state in SI units to Keplerian elements.

    Returns ``(a_m, ecc, inc_rad, raan_rad, aop_rad, ta_rad)`` with angles in ``[0, 2*pi)``
    except inclination in ``[0, pi]``. For circular orbits (``ecc <= 1e-12``), sets
    ``aop_rad = 0.0`` and places the argument of latitude in ``ta_rad``.
    """
    r = np.asarray(r_m, dtype=np.float64)
    v = np.asarray(v_mps, dtype=np.float64)
    if r.shape != (3,) or v.shape != (3,):
        raise ValueError(f"Expected 1D vectors of shape (3,), got {r.shape} and {v.shape}")
    if mu_m3s2 <= 0.0:
        raise ValueError(f"mu_m3s2 must be positive, got {mu_m3s2}")

    r_norm = float(np.linalg.norm(r))
    v_sq = float(np.dot(v, v))
    inv_a = 2.0 / r_norm - v_sq / mu_m3s2
    if inv_a <= 0.0:
        raise ValueError("Non-elliptic orbit encountered (semi-major axis <= 0).")
    a_m = 1.0 / inv_a

    h_vec = np.cross(r, v)
    h_norm = float(np.linalg.norm(h_vec))
    if h_norm <= 0.0:
        raise ValueError("Degenerate angular momentum vector encountered.")
    inc_rad = float(np.arccos(np.clip(h_vec[2] / h_norm, -1.0, 1.0)))

    k_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_vec = np.cross(k_hat, h_vec)
    n_norm = float(np.linalg.norm(n_vec))

    e_vec = np.cross(v, h_vec) / mu_m3s2 - r / r_norm
    ecc = float(np.linalg.norm(e_vec))
    if ecc >= 1.0:
        raise ValueError(f"Non-elliptic eccentricity encountered: ecc={ecc}")

    if n_norm > 1e-12:
        raan_rad = float(np.arctan2(n_vec[1], n_vec[0]) % _TWO_PI)
    else:
        raan_rad = 0.0

    if ecc > 1e-12:
        if n_norm > 1e-12:
            cos_aop = float(np.clip(np.dot(n_vec, e_vec) / (n_norm * ecc), -1.0, 1.0))
            aop_rad = float(np.arccos(cos_aop))
            if e_vec[2] < 0.0:
                aop_rad = _TWO_PI - aop_rad
        else:
            aop_rad = float(np.arctan2(e_vec[1], e_vec[0]) % _TWO_PI)
            if h_vec[2] < 0.0:
                aop_rad = (_TWO_PI - aop_rad) % _TWO_PI

        cos_ta = float(np.clip(np.dot(e_vec, r) / (ecc * r_norm), -1.0, 1.0))
        ta_rad = float(np.arccos(cos_ta))
        if float(np.dot(r, v)) < 0.0:
            ta_rad = _TWO_PI - ta_rad
        aop_rad %= _TWO_PI
        ta_rad %= _TWO_PI
    else:
        ecc = 0.0
        aop_rad = 0.0
        if n_norm > 1e-12:
            cos_u = float(np.clip(np.dot(n_vec, r) / (n_norm * r_norm), -1.0, 1.0))
            u_rad = float(np.arccos(cos_u))
            if r[2] < 0.0:
                u_rad = _TWO_PI - u_rad
            ta_rad = u_rad % _TWO_PI
        else:
            ta_rad = float(np.arctan2(r[1], r[0]) % _TWO_PI)
            if h_vec[2] < 0.0:
                ta_rad = (_TWO_PI - ta_rad) % _TWO_PI

    return a_m, ecc, inc_rad, raan_rad, aop_rad, ta_rad


def _prepare_state_inputs(
    times_et: np.ndarray | float,
    r_m: np.ndarray,
    v_mps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    r_arr = np.asarray(r_m, dtype=np.float64)
    v_arr = np.asarray(v_mps, dtype=np.float64)
    single = r_arr.ndim == 1
    if single:
        if r_arr.shape != (3,) or v_arr.shape != (3,):
            raise ValueError(f"Expected (3,) state vectors, got {r_arr.shape} and {v_arr.shape}")
        r_2d = r_arr[np.newaxis, :]
        v_2d = v_arr[np.newaxis, :]
        t_arr = np.atleast_1d(np.asarray(times_et, dtype=np.float64))
        if len(t_arr) != 1:
            raise ValueError("Expected scalar or length-1 times_et for single state input.")
        return t_arr, r_2d, v_2d, True

    t_arr = np.asarray(times_et, dtype=np.float64)
    if r_arr.shape != v_arr.shape or r_arr.ndim != 2 or r_arr.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {r_arr.shape} and {v_arr.shape}")
    if t_arr.shape != (r_arr.shape[0],):
        raise ValueError(
            f"times_et shape {t_arr.shape} does not match state count {r_arr.shape[0]}"
        )
    return t_arr, r_arr, v_arr, False


def _apply_sxform(
    from_frame: str,
    to_frame: str,
    times_et: np.ndarray | float,
    r_m: np.ndarray,
    v_mps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    t_arr, r_2d, v_2d, single = _prepare_state_inputs(times_et, r_m, v_mps)
    n_pts = len(t_arr)
    r_out = np.empty((n_pts, 3), dtype=np.float64)
    v_out = np.empty((n_pts, 3), dtype=np.float64)
    states = np.hstack([r_2d, v_2d])
    for idx, et in enumerate(t_arr):
        xform = np.asarray(spiceypy.sxform(from_frame, to_frame, float(et)), dtype=np.float64)
        st_out = xform @ states[idx]
        r_out[idx] = st_out[:3]
        v_out[idx] = st_out[3:6]
    if single:
        return r_out[0], v_out[0]
    return r_out, v_out


def _apply_pxform(
    from_frame: str,
    to_frame: str,
    times_et: np.ndarray | float,
    r_m: np.ndarray,
    v_mps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    t_arr, r_2d, v_2d, single = _prepare_state_inputs(times_et, r_m, v_mps)
    n_pts = len(t_arr)
    r_out = np.empty((n_pts, 3), dtype=np.float64)
    v_out = np.empty((n_pts, 3), dtype=np.float64)
    for idx, et in enumerate(t_arr):
        rot = np.asarray(spiceypy.pxform(from_frame, to_frame, float(et)), dtype=np.float64)
        r_out[idx] = rot @ r_2d[idx]
        v_out[idx] = rot @ v_2d[idx]
    if single:
        return r_out[0], v_out[0]
    return r_out, v_out


def transform_mci_to_pa(
    times_et: np.ndarray | float,
    r_mci_m: np.ndarray,
    v_mci_mps: np.ndarray,
    *,
    pa_frame: str = "MOON_PA",
) -> tuple[np.ndarray, np.ndarray]:
    """Transform MCI (J2000) states to rotating Lunar Principal Axes (PA) in SI units.

    Requires LSK and lunar PA kernels loaded in SPICE.
    """
    return _apply_sxform("J2000", pa_frame, times_et, r_mci_m, v_mci_mps)


def transform_pa_to_mci(
    times_et: np.ndarray | float,
    r_pa_m: np.ndarray,
    v_pa_mps: np.ndarray,
    *,
    pa_frame: str = "MOON_PA",
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse transform from rotating Lunar Principal Axes (PA) to MCI (J2000) in SI."""
    return _apply_sxform(pa_frame, "J2000", times_et, r_pa_m, v_pa_mps)


def transform_mci_to_pai(
    times_et: np.ndarray | float,
    r_mci_m: np.ndarray,
    v_mci_mps: np.ndarray,
    *,
    pa_frame: str = "MOON_PA",
) -> tuple[np.ndarray, np.ndarray]:
    """Transform MCI states to Principal Axis Inertial (PAI: instantaneous PA axes, zero spin)."""
    return _apply_pxform("J2000", pa_frame, times_et, r_mci_m, v_mci_mps)


def transform_pai_to_mci_epoch(
    et: float,
    r_pai_m: np.ndarray,
    v_pai_mps: np.ndarray,
    *,
    pa_frame: str = "MOON_PA",
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a single epoch PAI state to MCI (J2000) using instantaneous PA orientation."""
    return _apply_pxform(pa_frame, "J2000", float(et), r_pai_m, v_pai_mps)


def get_spk_coverage_et(spk_path: Path | str, naif_id: int) -> tuple[float, float]:
    """Return earliest start and latest end TDB seconds covered in ``spk_path`` for ``naif_id``."""
    path = Path(spk_path)
    if not path.exists():
        raise FileNotFoundError(f"SPK file not found: {path}")
    cell = spiceypy.spkcov(str(path), int(naif_id))
    count = int(spiceypy.wncard(cell))
    if count < 1:
        raise ValueError(f"No SPK coverage found for NAIF ID {naif_id} in {path}")
    start_et, _ = spiceypy.wnfetd(cell, 0)
    _, end_et = spiceypy.wnfetd(cell, count - 1)
    return float(start_et), float(end_et)


def sample_satellite_spk(
    spk_path: Path | str,
    naif_id: int,
    times_et: np.ndarray,
    *,
    frame: LunarFrame = "MCI",
    mu_m3s2: float = GRGM900C_MU_M3S2,
    pa_frame: str = "MOON_PA",
    kernel_dir: Path | str | None = None,
    target_name: str | None = None,
) -> TrajectoryData:
    """Sample Moon-centered satellite states from a GMAT-generated SPK file in SI units."""
    if frame not in ("MCI", "PA", "PAI"):
        raise ValueError(f"Unsupported lunar frame: {frame!r}")
    t = np.asarray(times_et, dtype=np.float64)
    if t.ndim != 1 or len(t) == 0:
        raise ValueError("times_et must be a non-empty 1D array.")

    spk = Path(spk_path)
    if not spk.exists():
        raise FileNotFoundError(f"SPK file not found: {spk}")

    target_str = str(int(naif_id))
    with spice_kernels(kernel_paths=kernel_dir, extra_kernels=[spk]):
        states_km = np.empty((len(t), 6), dtype=np.float64)
        for idx, et in enumerate(t):
            st, _ = spiceypy.spkezr(target_str, float(et), "J2000", "NONE", "MOON")
            states_km[idx] = st

        r_mci = states_km[:, :3] * 1_000.0
        v_mci = states_km[:, 3:6] * 1_000.0

        if frame == "MCI":
            r_out, v_out = r_mci, v_mci
        elif frame == "PA":
            r_out, v_out = transform_mci_to_pa(t, r_mci, v_mci, pa_frame=pa_frame)
        else:
            r_out, v_out = transform_mci_to_pai(t, r_mci, v_mci, pa_frame=pa_frame)

        epoch_utc = str(spiceypy.et2utc(float(t[0]), "ISOC", 3))

    return TrajectoryData(
        times_et=t.copy(),
        positions_m=r_out,
        velocities_mps=v_out,
        mu_m3s2=float(mu_m3s2),
        target=target_name or target_str,
        observer="MOON",
        frame=frame,
        epoch_utc=epoch_utc,
    )
