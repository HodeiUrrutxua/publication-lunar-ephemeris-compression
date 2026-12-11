"""Iiyama & Gao (2026) LunaNet baseline ephemeris representation and least-squares fitter.

Reference:
    Iiyama, K., and Gao, G., "Ephemeris and Almanac Design for Lunar Navigation
    Satellites," arXiv:2510.25161v3, Feb. 2026 (Algorithms 1, Sec. 3, 5.1, 5.2, Table 2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ephem_comp.elements.reference import (
    chebyshev_basis,
    chebyshev_derivative_basis,
    normalize_time,
)
from ephem_comp.truth.lunar_frames import GRGM900C_MU_M3S2, cartesian_to_keplerian

LUNAR_ROTATION_RATE_RAD_S = 2.6617e-6
_TWO_PI = 2.0 * math.pi

IiyamaGaoMode = Literal["cheby_only", "oe_cheby", "oe_cheby_fourier"]

# P95 accuracy targets in Sec. 6.1-6.2: (position m, velocity mm/s).
IIYAMA_GAO_TARGETS: dict[str, tuple[float, float]] = {
    "elfo_30h_lcrns": (3.0, 0.25),
    "elfo_24h_lcns": (10.0, 2.5),
    "elfo_12h_lnss": (10.0, 2.5),
    "polar_6h": (10.0, 2.5),
}

LUNANET_LNIS_V5_LIMITS: dict[str, float | int] = {
    "pos_p95_m": 40.0,
    "vel_p95_mms": 10.0,
    "max_bits": 900,
}


@dataclass(frozen=True)
class Table2RefEntry:
    """Reference result from Table 2 of Iiyama & Gao (2026) within a 900-bit budget."""

    pos_p95_m: float
    vel_p95_mms: float
    bits: int
    order: int
    mode: IiyamaGaoMode


# Exact Table 2 reference entries from Iiyama & Gao (2026), arXiv:2510.25161v3.
IIYAMA_GAO_TABLE2_REF: dict[tuple[str, int], Table2RefEntry] = {
    ("elfo_30h_lcrns", 120): Table2RefEntry(1.12e-4, 1.86e-2, 654, 19, "oe_cheby"),
    ("elfo_30h_lcrns", 240): Table2RefEntry(5.02e-3, 2.68e-2, 893, 18, "oe_cheby_fourier"),
    ("elfo_30h_lcrns", 360): Table2RefEntry(3.17e-1, 6.98e-1, 893, 13, "oe_cheby_fourier"),
    ("elfo_24h_lcns", 120): Table2RefEntry(5.37e-4, 2.80e-2, 816, 19, "oe_cheby_fourier"),
    ("elfo_24h_lcns", 240): Table2RefEntry(5.53e-2, 2.12e-1, 893, 17, "oe_cheby_fourier"),
    ("elfo_24h_lcns", 360): Table2RefEntry(7.63e-1, 1.63e0, 882, 13, "oe_cheby_fourier"),
    ("elfo_12h_lnss", 120): Table2RefEntry(1.30e-2, 1.00e-1, 882, 16, "oe_cheby_fourier"),
    ("elfo_12h_lnss", 240): Table2RefEntry(2.44e-1, 9.01e-1, 893, 15, "oe_cheby_fourier"),
    ("elfo_12h_lnss", 360): Table2RefEntry(2.28e0, 5.32e0, 888, 12, "oe_cheby_fourier"),
    ("polar_6h", 120): Table2RefEntry(7.41e-5, 1.60e-2, 579, 17, "oe_cheby"),
    ("polar_6h", 240): Table2RefEntry(8.32e-5, 1.61e-2, 837, 29, "oe_cheby"),
    ("polar_6h", 360): Table2RefEntry(2.06e-1, 4.43e-1, 889, 17, "oe_cheby"),
}


def kepler_eccentric_anomaly(
    mean_anomaly_rad: np.ndarray,
    ecc: float,
    *,
    tol: float = 1e-14,
    max_iter: int = 15,
) -> np.ndarray:
    """Solve Kepler's equation ``E - ecc * sin(E) = M`` for elliptic orbits."""
    e = float(ecc)
    if e < 0.0 or e >= 1.0:
        raise ValueError(f"Eccentricity must satisfy 0 <= ecc < 1, got {ecc}")

    m_arr = np.asarray(mean_anomaly_rad, dtype=np.float64)
    if e == 0.0:
        return m_arr.copy()

    m_wrapped = np.mod(m_arr + math.pi, _TWO_PI) - math.pi
    shift = m_arr - m_wrapped
    ecc_anom = m_wrapped + e * np.sin(m_wrapped)
    for _ in range(max_iter):
        res = ecc_anom - e * np.sin(ecc_anom) - m_wrapped
        deriv = 1.0 - e * np.cos(ecc_anom)
        delta = res / deriv
        ecc_anom = ecc_anom - delta
        if float(np.max(np.abs(delta))) < tol:
            break
    return shift + ecc_anom


def extract_osculating_oe_mid(
    r_pai_m: np.ndarray,
    v_pai_mps: np.ndarray,
    mu_m3s2: float = GRGM900C_MU_M3S2,
) -> np.ndarray:
    """Extract osculating ``[a0, e0, i0, lam0, w0, M0]`` in SI units from a PAI midpoint state."""
    a0, e0, i0, lam0, w0, nu0 = cartesian_to_keplerian(r_pai_m, v_pai_mps, mu_m3s2=mu_m3s2)
    e0_anom = 2.0 * math.atan2(
        math.sqrt(1.0 - e0) * math.sin(0.5 * nu0),
        math.sqrt(1.0 + e0) * math.cos(0.5 * nu0),
    )
    m0 = (e0_anom - e0 * math.sin(e0_anom)) % _TWO_PI
    return np.array(
        [a0, e0, i0, lam0 % _TWO_PI, w0 % _TWO_PI, m0],
        dtype=np.float64,
    )


def propagate_nominal_oe_pa(
    times_et: np.ndarray,
    t0: float,
    oe_mid: np.ndarray,
    *,
    mu_m3s2: float = GRGM900C_MU_M3S2,
    omega_b_rad_s: float = LUNAR_ROTATION_RATE_RAD_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Propagate nominal two-body motion into rotating PA frame (Iiyama & Gao Alg. 1, lines 1-6).

    Returns ``(r_pa_m, v_pa_mps, u_rad, udot_rad_s)``.
    """
    oe = np.asarray(oe_mid, dtype=np.float64)
    if oe.shape != (6,):
        raise ValueError(f"Expected oe_mid of shape (6,), got {oe.shape}")
    if mu_m3s2 <= 0.0:
        raise ValueError(f"mu_m3s2 must be positive, got {mu_m3s2}")

    a0, e0, i0, lam0, w0, m0 = (float(val) for val in oe)
    if a0 <= 0.0:
        raise ValueError(f"Semi-major axis must be positive, got {a0}")
    if e0 < 0.0 or e0 >= 1.0:
        raise ValueError(f"Eccentricity must satisfy 0 <= e < 1, got {e0}")

    t = np.asarray(times_et, dtype=np.float64)
    if t.ndim != 1 or len(t) == 0:
        raise ValueError("times_et must be a non-empty 1D array.")

    dt = t - float(t0)
    n_mean = math.sqrt(mu_m3s2 / (a0**3))
    mean_anom = m0 + n_mean * dt
    ecc_anom = kepler_eccentric_anomaly(mean_anom, e0)

    cos_e = np.cos(ecc_anom)
    sin_e = np.sin(ecc_anom)
    one_me_cose = 1.0 - e0 * cos_e
    sqrt_1me2 = math.sqrt(1.0 - e0 * e0)

    nu = 2.0 * np.arctan2(
        math.sqrt(1.0 + e0) * np.sin(0.5 * ecc_anom),
        math.sqrt(1.0 - e0) * np.cos(0.5 * ecc_anom),
    )
    radius = a0 * one_me_cose
    u_rad = w0 + nu
    cos_u = np.cos(u_rad)
    sin_u = np.sin(u_rad)
    xp = radius * cos_u
    yp = radius * sin_u

    lam = lam0 - omega_b_rad_s * dt
    cos_lam = np.cos(lam)
    sin_lam = np.sin(lam)
    cos_i = math.cos(i0)
    sin_i = math.sin(i0)

    x_pa = xp * cos_lam - yp * cos_i * sin_lam
    y_pa = xp * sin_lam + yp * cos_i * cos_lam
    z_pa = yp * sin_i

    e_dot = n_mean / one_me_cose
    r_dot = a0 * e0 * sin_e * e_dot
    udot = e_dot * sqrt_1me2 / one_me_cose
    xp_dot = r_dot * cos_u - radius * sin_u * udot
    yp_dot = r_dot * sin_u + radius * cos_u * udot
    lam_dot = -omega_b_rad_s

    vx_pa = (
        (-xp * sin_lam - yp * cos_i * cos_lam) * lam_dot
        + xp_dot * cos_lam
        - yp_dot * cos_i * sin_lam
    )
    vy_pa = (
        (xp * cos_lam - yp * cos_i * sin_lam) * lam_dot
        + xp_dot * sin_lam
        + yp_dot * cos_i * cos_lam
    )
    vz_pa = yp_dot * sin_i

    return (
        np.column_stack([x_pa, y_pa, z_pa]),
        np.column_stack([vx_pa, vy_pa, vz_pa]),
        u_rad,
        udot,
    )


def chebyshev_lobatto_epochs(t_start: float, t_end: float, n_intervals: int) -> np.ndarray:
    """Return ``n_intervals + 1`` monotonically increasing Chebyshev-Lobatto epochs."""
    if t_end <= t_start:
        raise ValueError(f"Expected t_end > t_start, got [{t_start}, {t_end}]")
    if n_intervals < 1:
        raise ValueError(f"n_intervals must be >= 1, got {n_intervals}")
    idx = np.arange(n_intervals + 1, dtype=np.float64)
    tau = -np.cos(math.pi * idx / float(n_intervals))
    mid = 0.5 * (t_start + t_end)
    half_span = 0.5 * (t_end - t_start)
    return mid + half_span * tau


def build_iiyama_gao_design_matrix(
    times_et: np.ndarray,
    t_start: float,
    t_end: float,
    cheby_order: int,
    mode: IiyamaGaoMode,
    *,
    u_rad: np.ndarray | None = None,
    udot_rad_s: np.ndarray | None = None,
    fourier_harmonic: int = 2,
    include_derivatives: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Assemble the Chebyshev(+Fourier) design matrix and optional time derivative."""
    tau = normalize_time(times_et, t_start, t_end)
    half_span = 0.5 * (t_end - t_start)
    t_mat = chebyshev_basis(tau, cheby_order)
    dt_mat = (
        chebyshev_derivative_basis(tau, cheby_order) / half_span if include_derivatives else None
    )

    if mode != "oe_cheby_fourier":
        return t_mat, dt_mat

    if u_rad is None:
        raise ValueError("u_rad must be supplied for mode='oe_cheby_fourier'.")
    arg = float(fourier_harmonic) * np.asarray(u_rad, dtype=np.float64)
    cos_u = np.cos(arg)
    sin_u = np.sin(arg)
    design = np.column_stack([t_mat, cos_u, sin_u])
    if not include_derivatives:
        return design, None

    if udot_rad_s is None:
        raise ValueError("udot_rad_s must be supplied when include_derivatives=True.")
    assert dt_mat is not None
    kappa_udot = float(fourier_harmonic) * np.asarray(udot_rad_s, dtype=np.float64)
    d_design = np.column_stack([dt_mat, -sin_u * kappa_udot, cos_u * kappa_udot])
    return design, d_design


@dataclass(frozen=True)
class IiyamaGaoEphemerisModel:
    """Iiyama & Gao (2026) hybrid PA ephemeris model (OE + Chebyshev + Fourier residual)."""

    mode: IiyamaGaoMode
    t_start: float
    t_end: float
    cheby_order: int
    coeffs: np.ndarray
    oe_mid: np.ndarray | None
    mu_m3s2: float = GRGM900C_MU_M3S2
    omega_b_rad_s: float = LUNAR_ROTATION_RATE_RAD_S
    fourier_harmonic: int = 2
    condition_number: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in ("cheby_only", "oe_cheby", "oe_cheby_fourier"):
            raise ValueError(f"Unsupported Iiyama-Gao mode: {self.mode!r}")
        if self.t_end <= self.t_start:
            raise ValueError(f"Expected t_end > t_start, got [{self.t_start}, {self.t_end}]")
        if self.cheby_order < 0:
            raise ValueError(f"cheby_order must be >= 0, got {self.cheby_order}")
        if self.fourier_harmonic < 1:
            raise ValueError(f"fourier_harmonic must be >= 1, got {self.fourier_harmonic}")

        c_arr = np.asarray(self.coeffs, dtype=np.float64)
        n_basis = self.cheby_order + 1 + (2 if self.mode == "oe_cheby_fourier" else 0)
        if c_arr.shape != (n_basis, 3):
            raise ValueError(f"Expected coeffs shape {(n_basis, 3)}, got {c_arr.shape}")
        object.__setattr__(self, "coeffs", c_arr)

        if self.mode == "cheby_only":
            if self.oe_mid is not None:
                raise ValueError("oe_mid must be None when mode='cheby_only'.")
        else:
            if self.oe_mid is None:
                raise ValueError(f"oe_mid is required for mode={self.mode!r}.")
            oe_arr = np.asarray(self.oe_mid, dtype=np.float64)
            if oe_arr.shape != (6,):
                raise ValueError(f"Expected oe_mid shape (6,), got {oe_arr.shape}")
            object.__setattr__(self, "oe_mid", oe_arr)

    @property
    def t_mid(self) -> float:
        """Arc midpoint epoch ``t0``."""
        return 0.5 * (self.t_start + self.t_end)

    @property
    def half_span(self) -> float:
        """Half of the fitting interval duration."""
        return 0.5 * (self.t_end - self.t_start)

    def total_parameters(self, include_frequencies: bool = True) -> int:
        """Return total number of broadcast scalar parameters."""
        del include_frequencies
        n_oe = 0 if self.mode == "cheby_only" else 6
        return n_oe + int(self.coeffs.size)

    def evaluate_cartesian(self, times_et: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate PA position (m) and velocity (m/s) at ``times_et``."""
        t = np.asarray(times_et, dtype=np.float64)
        if self.mode == "cheby_only":
            design, d_design = build_iiyama_gao_design_matrix(
                t,
                self.t_start,
                self.t_end,
                self.cheby_order,
                "cheby_only",
                include_derivatives=True,
            )
            assert d_design is not None
            return design @ self.coeffs, d_design @ self.coeffs

        assert self.oe_mid is not None
        r_oe, v_oe, u_rad, udot = propagate_nominal_oe_pa(
            t,
            self.t_mid,
            self.oe_mid,
            mu_m3s2=self.mu_m3s2,
            omega_b_rad_s=self.omega_b_rad_s,
        )
        design, d_design = build_iiyama_gao_design_matrix(
            t,
            self.t_start,
            self.t_end,
            self.cheby_order,
            self.mode,
            u_rad=u_rad,
            udot_rad_s=udot,
            fourier_harmonic=self.fourier_harmonic,
            include_derivatives=True,
        )
        assert d_design is not None
        return r_oe + design @ self.coeffs, v_oe + d_design @ self.coeffs

    def eval_ops_count(self) -> dict[str, int]:
        """Unified single-epoch scalar FLOPs count for PA position + velocity evaluation."""
        harmonics = (self.fourier_harmonic,) if self.mode == "oe_cheby_fourier" else ()
        return count_pa_residual_flops(
            poly_order=self.cheby_order,
            harmonics=harmonics,
            amp_order=0,
            reference_mode="oe_u" if self.mode != "cheby_only" else "none",
        )


def count_pa_residual_flops(
    *,
    poly_order: int,
    harmonics: tuple[int, ...] | list[int],
    amp_order: int,
    reference_mode: Literal["oe_u", "oe_mean", "eccentric", "time", "none"],
) -> dict[str, int]:
    """Unified IEEE-style scalar FLOPs count (1 mul = 1, 1 add = 1, 1 trig = 1).

    Shared across ``IiyamaGaoEphemerisModel`` and ``CartesianModulatedEphemerisModel``
    so equivalent configurations yield identical counts. Excludes the iterative
    Kepler-equation loop (~35-45 FLOPs for 3-4 Halley iterations), which is identical
    for all midpoint-OE models.
    """
    n_harm = len(harmonics)
    max_deg = max(poly_order, amp_order if n_harm > 0 else 0, 0)
    n_basis = (poly_order + 1) + 2 * n_harm * (amp_order + 1)

    # 1) Nominal Keplerian propagation + PAI->PA rotation (or carrier setup).
    if reference_mode in ("oe_u", "oe_mean"):
        nom_muls, nom_adds, nom_trigs = 35, 20, 8
    elif reference_mode == "eccentric" and n_harm > 0:
        nom_muls, nom_adds, nom_trigs = 9, 4, 2
    elif reference_mode == "time" and n_harm > 0:
        nom_muls, nom_adds, nom_trigs = 2, 1, 0
    else:
        nom_muls, nom_adds, nom_trigs = 0, 0, 0

    # 2) Shared normalized time tau and Chebyshev basis T_m(tau), T_m'(tau) once across 3 axes.
    #    tau = (t - t_mid) * s (1 sub + 1 mul); 2*tau (1 mul if max_deg >= 2);
    #    T_m = (2*tau)*T_{m-1} - T_{m-2} (1 mul + 1 add per m>=2);
    #    U_{m-1} recurrence (1 mul + 1 add per m>=3), T_m' = m*U_{m-1} (1 mul per m>=2).
    cheb_muls = 1 + (1 if max_deg >= 2 else 0) + 2 * max(0, max_deg - 1) + max(0, max_deg - 2)
    cheb_adds = 1 + max(0, max_deg - 1) + max(0, max_deg - 2)

    # 3) Harmonics cos(k*phi), sin(k*phi) via multiple-angle recurrence + derivatives & envelopes.
    harm_muls = 0
    harm_adds = 0
    harm_trigs = 0
    if n_harm > 0:
        max_k = max(abs(int(k)) for k in harmonics)
        # For oe_u, cos(u) & sin(u) are already computed in the nominal OE propagation;
        # other carrier modes compute base cos(phi), sin(phi) once (2 trigs).
        if reference_mode != "oe_u":
            harm_trigs += 2
        # Multiple-angle recurrence up to max_k:
        # k=2: cos(2u)=2*c^2-1 (2 muls, 1 add), sin(2u)=2*s*c (2 muls) -> 4 muls, 1 add
        if max_k >= 2:
            harm_muls += 4
            harm_adds += 1
        # k>=3: 2*c*cos((k-1)u) - cos((k-2)u) & 2*c*sin((k-1)u) - sin((k-2)u)
        if max_k >= 3:
            harm_muls += 1 + 2 * (max_k - 2)  # 2*c once + 2 muls per step
            harm_adds += 2 * (max_k - 2)
        # Derivatives (-k*phidot*sin, +k*phidot*cos) per active harmonic
        for k in harmonics:
            harm_muls += 2 if abs(int(k)) == 1 else 3
        # Chebyshev amplitude-modulation products for m = 1..amp_order
        if amp_order > 0:
            harm_muls += n_harm * amp_order * 6
            harm_adds += n_harm * amp_order * 2

    # 4) Linear combinations across 3 Cartesian axes for position and velocity
    #    (T_0'=0 -> n_basis-1 vel terms; +3 muls for 2/T_arc; +6 adds for OE reference).
    lin_muls = 3 * n_basis + 3 * max(0, n_basis - 1) + (3 if max_deg >= 1 else 0)
    lin_adds = (
        3 * max(0, n_basis - 1)
        + 3 * max(0, n_basis - 2)
        + (6 if reference_mode in ("oe_u", "oe_mean") else 0)
    )

    muls = nom_muls + cheb_muls + harm_muls + lin_muls
    adds = nom_adds + cheb_adds + harm_adds + lin_adds
    trigs = nom_trigs + harm_trigs
    return {
        "muls": muls,
        "adds": adds,
        "trigs": trigs,
        "total": muls + adds + trigs,
    }


def fit_iiyama_gao(
    times_fit_et: np.ndarray,
    r_pa_fit_m: np.ndarray,
    *,
    mode: IiyamaGaoMode = "oe_cheby_fourier",
    cheby_order: int = 13,
    oe_mid: np.ndarray | None = None,
    r_pai_mid_m: np.ndarray | None = None,
    v_pai_mid_mps: np.ndarray | None = None,
    t_start: float | None = None,
    t_end: float | None = None,
    mu_m3s2: float = GRGM900C_MU_M3S2,
    omega_b_rad_s: float = LUNAR_ROTATION_RATE_RAD_S,
    fourier_harmonic: int = 2,
    rcond: float | None = 1e-6,
) -> IiyamaGaoEphemerisModel:
    """Fit Iiyama & Gao (2026) PA ephemeris over a fitting interval."""
    if mode not in ("cheby_only", "oe_cheby", "oe_cheby_fourier"):
        raise ValueError(f"Unsupported Iiyama-Gao mode: {mode!r}")

    t = np.asarray(times_fit_et, dtype=np.float64)
    r_pa = np.asarray(r_pa_fit_m, dtype=np.float64)
    if t.ndim != 1 or len(t) == 0:
        raise ValueError("times_fit_et must be a non-empty 1D array.")
    if r_pa.shape != (len(t), 3):
        raise ValueError(f"Expected r_pa_fit_m shape {(len(t), 3)}, got {r_pa.shape}")

    t0_start = float(t[0]) if t_start is None else float(t_start)
    t0_end = float(t[-1]) if t_end is None else float(t_end)
    t_mid = 0.5 * (t0_start + t0_end)

    if mode == "cheby_only":
        oe_vec = None
        target = r_pa
        u_fit = None
    else:
        if oe_mid is not None:
            oe_vec = np.asarray(oe_mid, dtype=np.float64).copy()
        elif r_pai_mid_m is not None and v_pai_mid_mps is not None:
            oe_vec = extract_osculating_oe_mid(r_pai_mid_m, v_pai_mid_mps, mu_m3s2=mu_m3s2)
        else:
            raise ValueError(
                "Either oe_mid or (r_pai_mid_m, v_pai_mid_mps) must be provided "
                f"when mode={mode!r}."
            )
        r_oe_fit, _, u_fit, _ = propagate_nominal_oe_pa(
            t,
            t_mid,
            oe_vec,
            mu_m3s2=mu_m3s2,
            omega_b_rad_s=omega_b_rad_s,
        )
        target = r_pa - r_oe_fit

    design, _ = build_iiyama_gao_design_matrix(
        t,
        t0_start,
        t0_end,
        cheby_order,
        mode,
        u_rad=u_fit,
        fourier_harmonic=fourier_harmonic,
        include_derivatives=False,
    )
    cond = float(np.linalg.cond(design))
    coeffs, _, _, _ = np.linalg.lstsq(design, target, rcond=rcond)

    return IiyamaGaoEphemerisModel(
        mode=mode,
        t_start=t0_start,
        t_end=t0_end,
        cheby_order=int(cheby_order),
        coeffs=coeffs,
        oe_mid=oe_vec,
        mu_m3s2=float(mu_m3s2),
        omega_b_rad_s=float(omega_b_rad_s),
        fourier_harmonic=int(fourier_harmonic),
        condition_number=cond,
    )
