"""Sundman eccentric-anomaly Chebyshev-modulated Fourier basis for eccentric lunar orbits.

Replacing uniform mean motion ``n_bar * t`` with the mean-reference eccentric anomaly
``E_bar(t)`` (solving a single scalar Kepler equation for all 6 elements) eliminates the
slow Hansen ``O(e^k)`` harmonic tail on high-eccentricity ELFOs (``e = 0.60..0.70``) and
reduces smoothly to the uniform-time modulated basis when ``e_bar -> 0``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ephem_comp.elements.equinoctial import (
    cartesian_to_equinoctial,
    equinoctial_to_cartesian,
)
from ephem_comp.elements.reference import chebyshev_basis, normalize_time
from ephem_comp.fitting.iiyama_gao import kepler_eccentric_anomaly
from ephem_comp.truth.spice_loader import TrajectoryData

LUNAR_SIDEREAL_PERIOD_S = 27.321661 * 86_400.0
LUNAR_HALF_SIDEREAL_OMEGA = 4.0 * math.pi / LUNAR_SIDEREAL_PERIOD_S
_TWO_PI = 2.0 * math.pi
_EQ_TO_CART_OPS = 65

CarrierType = Literal["eccentric", "mean", "true"]


@dataclass(frozen=True)
class EccentricCarrier:
    """Shared 4-parameter Keplerian carrier defining ``E_bar(t)`` across all 6 elements."""

    e_bar: float
    pomega_bar_rad: float
    lam0_bar_rad: float
    n_bar_rad_s: float
    w_slow_rad_s: float = LUNAR_HALF_SIDEREAL_OMEGA

    def __post_init__(self) -> None:
        if self.e_bar < 0.0 or self.e_bar >= 1.0:
            raise ValueError(f"Expected 0 <= e_bar < 1, got {self.e_bar}")
        if self.n_bar_rad_s <= 0.0:
            raise ValueError(f"n_bar_rad_s must be positive, got {self.n_bar_rad_s}")

    def evaluate_anomaly(self, times_et: np.ndarray, t_mid: float) -> np.ndarray:
        """Evaluate mean eccentric anomaly ``E_bar(t)`` (reduces to ``M(t)`` at ``e_bar=0``)."""
        t = np.asarray(times_et, dtype=np.float64)
        mean_anom = (self.lam0_bar_rad - self.pomega_bar_rad) + self.n_bar_rad_s * (t - t_mid)
        return kepler_eccentric_anomaly(mean_anom, self.e_bar)

    def evaluate_true_anomaly(self, times_et: np.ndarray, t_mid: float) -> np.ndarray:
        """Evaluate continuous unwrapped true anomaly ``nu_bar(t)`` for carrier ablation."""
        ecc_anom = self.evaluate_anomaly(times_et, t_mid)
        if self.e_bar == 0.0:
            return ecc_anom
        beta = self.e_bar / (1.0 + math.sqrt(1.0 - self.e_bar * self.e_bar))
        return ecc_anom + 2.0 * np.arctan2(
            beta * np.sin(ecc_anom), 1.0 - beta * np.cos(ecc_anom)
        )


def build_anomaly_design_matrix(
    x_norm: np.ndarray,
    phi_fast: np.ndarray,
    dt_mid: np.ndarray,
    poly_order: int,
    harmonics_e: np.ndarray,
    harmonics_slow: np.ndarray,
    amp_orders: np.ndarray,
    w_slow_rad_s: float,
) -> np.ndarray:
    """Assemble polynomial + Chebyshev-modulated ``(k_E * phi + k_s * w_s * dt)`` columns."""
    h_e = np.asarray(harmonics_e, dtype=np.int64)
    h_s = np.asarray(harmonics_slow, dtype=np.int64)
    m_a = np.asarray(amp_orders, dtype=np.int64)
    if not (h_e.shape == h_s.shape == m_a.shape and h_e.ndim == 1):
        raise ValueError("harmonics_e, harmonics_slow, and amp_orders must be matching 1D arrays.")

    max_amp = int(np.max(m_a)) if len(m_a) > 0 else 0
    max_deg = max(poly_order, max_amp, 0)
    t_basis = chebyshev_basis(x_norm, max_deg)
    cols: list[np.ndarray] = [t_basis[:, : poly_order + 1]]

    for j in range(len(h_e)):
        phase = float(h_e[j]) * phi_fast + (float(h_s[j]) * w_slow_rad_s) * dt_mid
        cos_p = np.cos(phase)
        sin_p = np.sin(phase)
        for deg in range(int(m_a[j]) + 1):
            t_col = t_basis[:, deg]
            cols.append(t_col * cos_p)
            cols.append(t_col * sin_p)

    return np.column_stack(cols)


@dataclass(frozen=True)
class AnomalyModulatedElementSeries:
    """Single equinoctial element series modulated over Chebyshev time + fast anomaly."""

    t_start: float
    t_end: float
    poly_order: int
    poly_coeffs: np.ndarray
    harmonics_e: np.ndarray
    harmonics_slow: np.ndarray
    amp_orders: np.ndarray
    cos_coeffs: list[np.ndarray]
    sin_coeffs: list[np.ndarray]
    carrier_type: CarrierType = "eccentric"

    def __post_init__(self) -> None:
        if self.t_end <= self.t_start:
            raise ValueError(f"Expected t_end > t_start, got [{self.t_start}, {self.t_end}]")
        if self.poly_order < 0:
            raise ValueError(f"poly_order must be >= 0, got {self.poly_order}")

        p_arr = np.asarray(self.poly_coeffs, dtype=np.float64)
        h_e = np.asarray(self.harmonics_e, dtype=np.int64)
        h_s = np.asarray(self.harmonics_slow, dtype=np.int64)
        a_ord = np.asarray(self.amp_orders, dtype=np.int64)
        if p_arr.shape != (self.poly_order + 1,):
            raise ValueError(
                f"Expected poly_coeffs shape {(self.poly_order + 1,)}, got {p_arr.shape}"
            )
        if not (h_e.shape == h_s.shape == a_ord.shape and h_e.ndim == 1):
            raise ValueError("harmonics_e, harmonics_slow, and amp_orders must match in 1D.")
        if np.any(a_ord < 0):
            raise ValueError("All amp_orders must be >= 0.")
        n_terms = len(h_e)
        if len(self.cos_coeffs) != n_terms or len(self.sin_coeffs) != n_terms:
            raise ValueError("cos_coeffs and sin_coeffs lengths must equal len(harmonics_e).")

        cos_clean: list[np.ndarray] = []
        sin_clean: list[np.ndarray] = []
        for j, m_a in enumerate(a_ord):
            c_j = np.asarray(self.cos_coeffs[j], dtype=np.float64)
            s_j = np.asarray(self.sin_coeffs[j], dtype=np.float64)
            exp_len = int(m_a) + 1
            if c_j.shape != (exp_len,) or s_j.shape != (exp_len,):
                raise ValueError(
                    f"Term {j} expects envelope length {exp_len}, got {c_j.shape} / {s_j.shape}"
                )
            cos_clean.append(c_j)
            sin_clean.append(s_j)

        object.__setattr__(self, "poly_coeffs", p_arr)
        object.__setattr__(self, "harmonics_e", h_e)
        object.__setattr__(self, "harmonics_slow", h_s)
        object.__setattr__(self, "amp_orders", a_ord)
        object.__setattr__(self, "cos_coeffs", cos_clean)
        object.__setattr__(self, "sin_coeffs", sin_clean)

    def n_parameters(self) -> int:
        """Number of scalar linear coefficients for this element."""
        return (self.poly_order + 1) + sum(2 * (int(m_a) + 1) for m_a in self.amp_orders)

    def evaluate_with_phase(
        self,
        x_norm: np.ndarray,
        phi_fast: np.ndarray,
        dt_mid: np.ndarray,
        w_slow_rad_s: float,
    ) -> np.ndarray:
        """Evaluate scalar element using precomputed normalized time and carrier phase."""
        max_amp = int(np.max(self.amp_orders)) if len(self.amp_orders) > 0 else 0
        max_deg = max(self.poly_order, max_amp, 0)
        t_basis = chebyshev_basis(x_norm, max_deg)
        out = t_basis[:, : self.poly_order + 1] @ self.poly_coeffs
        for j, m_a in enumerate(self.amp_orders):
            width = int(m_a) + 1
            phase = (
                float(self.harmonics_e[j]) * phi_fast
                + (float(self.harmonics_slow[j]) * w_slow_rad_s) * dt_mid
            )
            c_env = t_basis[:, :width] @ self.cos_coeffs[j]
            s_env = t_basis[:, :width] @ self.sin_coeffs[j]
            out = out + c_env * np.cos(phase) + s_env * np.sin(phase)
        return out


@dataclass(frozen=True)
class AnomalyModulatedEphemerisModel:
    """Six-element equinoctial ephemeris driven by a shared Sundman-anomaly carrier."""

    carrier: EccentricCarrier
    element_models: tuple[AnomalyModulatedElementSeries, ...]
    mu_m3s2: float
    max_condition_number: float
    carrier_type: CarrierType = "eccentric"

    def __post_init__(self) -> None:
        if len(self.element_models) != 6:
            raise ValueError(f"Expected 6 element_models, got {len(self.element_models)}")
        if self.mu_m3s2 <= 0.0:
            raise ValueError(f"mu_m3s2 must be positive, got {self.mu_m3s2}")
        t0 = self.element_models[0].t_start
        t1 = self.element_models[0].t_end
        for m in self.element_models[1:]:
            if abs(m.t_start - t0) > 1e-9 or abs(m.t_end - t1) > 1e-9:
                raise ValueError("All 6 element models must share identical [t_start, t_end].")

    @property
    def t_start(self) -> float:
        return self.element_models[0].t_start

    @property
    def t_end(self) -> float:
        return self.element_models[0].t_end

    @property
    def t_mid(self) -> float:
        return 0.5 * (self.t_start + self.t_end)

    @property
    def half_span(self) -> float:
        return 0.5 * (self.t_end - self.t_start)

    def evaluate_carrier_phase(self, times_et: np.ndarray) -> np.ndarray:
        """Evaluate fast carrier angle at ``times_et`` according to ``carrier_type``."""
        if self.carrier_type == "eccentric":
            return self.carrier.evaluate_anomaly(times_et, self.t_mid)
        if self.carrier_type == "true":
            return self.carrier.evaluate_true_anomaly(times_et, self.t_mid)
        if self.carrier_type == "mean":
            t = np.asarray(times_et, dtype=np.float64)
            return (
                self.carrier.lam0_bar_rad - self.carrier.pomega_bar_rad
            ) + self.carrier.n_bar_rad_s * (t - self.t_mid)
        raise ValueError(f"Unsupported carrier_type: {self.carrier_type!r}")

    def evaluate_elements(self, times_et: np.ndarray) -> np.ndarray:
        """Evaluate ``[a, h, k, p, q, lam]`` across all epochs ``times_et``."""
        t = np.asarray(times_et, dtype=np.float64)
        x_norm = normalize_time(t, self.t_start, self.t_end)
        dt_mid = t - self.t_mid
        phi_fast = self.evaluate_carrier_phase(t)
        cols = [
            m.evaluate_with_phase(x_norm, phi_fast, dt_mid, self.carrier.w_slow_rad_s)
            for m in self.element_models
        ]
        return np.column_stack(cols)

    def evaluate_cartesian(self, times_et: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate position (m) and exact free osculating velocity (m/s) in SI units."""
        elements = self.evaluate_elements(times_et)
        return equinoctial_to_cartesian(elements, self.mu_m3s2)

    def total_parameters(self, include_frequencies: bool = True) -> int:
        """Total number of scalar parameters across 6 elements + 4 shared carrier params."""
        lin_params = sum(m.n_parameters() for m in self.element_models)
        return lin_params + (4 if include_frequencies else 0)

    def eval_ops_count(self) -> dict[str, int]:
        """Analytical single-epoch operation count (Chebyshev + 1 Kepler + recurrences)."""
        max_poly = max(m.poly_order for m in self.element_models)
        max_amp = max(
            (int(np.max(m.amp_orders)) for m in self.element_models if len(m.amp_orders) > 0),
            default=0,
        )
        max_deg = max(max_poly, max_amp, 0)
        # Shared Chebyshev T_0..T_{max_deg}: normalize (2m, 2a) + recurrence.
        muls = 2 + max(max_deg - 1, 0)
        adds = 2 + max(max_deg - 1, 0)
        trigs = 0

        # Shared carrier phase E_bar(t) solved once per epoch + Chebyshev harmonic recurrence.
        k_max = max(
            (int(np.max(np.abs(m.harmonics_e))) for m in self.element_models if len(m.harmonics_e)),
            default=0,
        )
        s_nonzero = any(
            np.any(m.harmonics_slow != 0) for m in self.element_models if len(m.harmonics_slow)
        )
        if self.carrier_type in ("eccentric", "true") and self.carrier.e_bar > 0.0:
            muls += 24
            adds += 16
            trigs += 3 if self.carrier_type == "eccentric" else 4
        else:
            muls += 1
            adds += 1

        if k_max > 0:
            trigs += 2  # cos(phi_fast), sin(phi_fast)
            muls += 4 * max(k_max - 1, 0)
            adds += 2 * max(k_max - 1, 0)
        if s_nonzero:
            trigs += 2

        for m in self.element_models:
            muls += m.poly_order + 1
            adds += m.poly_order
            for m_a in m.amp_orders:
                width = int(m_a) + 1
                muls += 2 * width + 2
                adds += 2 * int(m_a) + 2

        return {
            "muls": muls,
            "adds": adds,
            "trigs": trigs,
            "total": muls + adds + trigs + _EQ_TO_CART_OPS,
        }


def canonicalize_anomaly_model(
    model: AnomalyModulatedEphemerisModel,
) -> AnomalyModulatedEphemerisModel:
    """Wrap ``lam_poly_0`` and shared carrier angles into ``[0, 2*pi)``."""
    from dataclasses import replace

    wrapped_carrier = replace(
        model.carrier,
        pomega_bar_rad=float(model.carrier.pomega_bar_rad % _TWO_PI),
        lam0_bar_rad=float(model.carrier.lam0_bar_rad % _TWO_PI),
    )
    lam_mod = model.element_models[5]
    poly_w = lam_mod.poly_coeffs.copy()
    poly_w[0] = float(np.mod(poly_w[0], _TWO_PI))
    elem_list = list(model.element_models)
    elem_list[5] = replace(lam_mod, poly_coeffs=poly_w)
    return replace(model, carrier=wrapped_carrier, element_models=tuple(elem_list))


def _resolve_per_element_harmonics(
    harmonics_e: Sequence[int] | Sequence[Sequence[int]],
    harmonics_slow: Sequence[int] | Sequence[Sequence[int]] | None,
    amp_orders: int | Sequence[int] | Sequence[Sequence[int]],
    poly_order: int | Sequence[int],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[int]]:
    is_nested_h = len(harmonics_e) > 0 and isinstance(harmonics_e[0], Sequence)
    if is_nested_h:
        if len(harmonics_e) != 6:
            raise ValueError(f"Expected 6 per-element harmonic lists, got {len(harmonics_e)}")
        h_e_list = [np.asarray(row, dtype=np.int64) for row in harmonics_e]  # type: ignore[arg-type]
    else:
        shared_e = np.asarray(harmonics_e, dtype=np.int64)
        h_e_list = [shared_e.copy() for _ in range(6)]

    if harmonics_slow is None:
        h_s_list = [np.zeros_like(arr) for arr in h_e_list]
    elif len(harmonics_slow) > 0 and isinstance(harmonics_slow[0], Sequence):
        if len(harmonics_slow) != 6:
            raise ValueError(f"Expected 6 harmonics_slow lists, got {len(harmonics_slow)}")
        h_s_list = [np.asarray(row, dtype=np.int64) for row in harmonics_slow]  # type: ignore[arg-type]
    else:
        shared_s = np.asarray(harmonics_slow, dtype=np.int64)
        h_s_list = [shared_s.copy() for _ in range(6)]

    if isinstance(amp_orders, (int, np.integer)):
        a_list = [np.full(len(arr), int(amp_orders), dtype=np.int64) for arr in h_e_list]
    elif len(amp_orders) > 0 and isinstance(amp_orders[0], Sequence):
        if len(amp_orders) != 6:
            raise ValueError(f"Expected 6 amp_orders lists, got {len(amp_orders)}")
        a_list = [np.asarray(row, dtype=np.int64) for row in amp_orders]  # type: ignore[arg-type]
    else:
        flat_a = np.asarray(amp_orders, dtype=np.int64)
        if not is_nested_h and len(flat_a) == len(h_e_list[0]):
            a_list = [flat_a.copy() for _ in range(6)]
        elif len(flat_a) == 6:
            a_list = [np.full(len(h_e_list[c]), int(flat_a[c]), dtype=np.int64) for c in range(6)]
        else:
            raise ValueError("amp_orders length does not match terms or elements.")

    if isinstance(poly_order, (int, np.integer)):
        p_list = [int(poly_order)] * 6
    else:
        p_list = [int(v) for v in poly_order]
        if len(p_list) != 6:
            raise ValueError(f"Expected 6 poly_order values, got {len(p_list)}")

    for c in range(6):
        if not (len(h_e_list[c]) == len(h_s_list[c]) == len(a_list[c])):
            raise ValueError(f"Mismatched harmonic/order array lengths at element {c}.")

    return h_e_list, h_s_list, a_list, p_list


def fit_equinoctial_anomaly_modulated(
    traj: TrajectoryData,
    *,
    harmonics_e: Sequence[int] | Sequence[Sequence[int]],
    harmonics_slow: Sequence[int] | Sequence[Sequence[int]] | None = None,
    amp_orders: int | Sequence[int] | Sequence[Sequence[int]] = 2,
    poly_order: int | Sequence[int] = 8,
    carrier_type: CarrierType = "eccentric",
    w_slow_rad_s: float = LUNAR_HALF_SIDEREAL_OMEGA,
    rcond: float | None = 1e-12,
) -> AnomalyModulatedEphemerisModel:
    """Fit all 6 equinoctial elements using Chebyshev-modulated Sundman-anomaly Fourier series."""
    h_e_list, h_s_list, a_list, p_list = _resolve_per_element_harmonics(
        harmonics_e, harmonics_slow, amp_orders, poly_order
    )

    times = np.asarray(traj.times_et, dtype=np.float64)
    t_start = float(times[0])
    t_end = float(times[-1])
    t_mid = 0.5 * (t_start + t_end)
    x_norm = normalize_time(times, t_start, t_end)
    dt_mid = times - t_mid

    elements = cartesian_to_equinoctial(
        traj.positions_m, traj.velocities_mps, traj.mu_m3s2, unwrap_lambda=True
    )

    # Extract shared 4-parameter Keplerian carrier directly from the equinoctial orbit.
    c_lam = np.polyfit(dt_mid, elements[:, 5], 1)
    n_bar = float(c_lam[0])
    lam0_bar = float(c_lam[1] % _TWO_PI)
    if carrier_type == "mean":
        e_bar = 0.0
        pomega_bar = 0.0
    else:
        h_bar = float(np.mean(elements[:, 1]))
        k_bar = float(np.mean(elements[:, 2]))
        e_bar = min(math.hypot(h_bar, k_bar), 0.9999)
        pomega_bar = float(math.atan2(h_bar, k_bar) % _TWO_PI) if e_bar > 0.0 else 0.0

    carrier = EccentricCarrier(
        e_bar=e_bar,
        pomega_bar_rad=pomega_bar,
        lam0_bar_rad=lam0_bar,
        n_bar_rad_s=n_bar,
        w_slow_rad_s=float(w_slow_rad_s),
    )

    if carrier_type == "eccentric":
        phi_fast = carrier.evaluate_anomaly(times, t_mid)
    elif carrier_type == "true":
        phi_fast = carrier.evaluate_true_anomaly(times, t_mid)
    elif carrier_type == "mean":
        phi_fast = (carrier.lam0_bar_rad - carrier.pomega_bar_rad) + carrier.n_bar_rad_s * dt_mid
    else:
        raise ValueError(f"Unsupported carrier_type: {carrier_type!r}")

    sigs = [
        (
            p_list[c],
            tuple(h_e_list[c].tolist()),
            tuple(h_s_list[c].tolist()),
            tuple(a_list[c].tolist()),
        )
        for c in range(6)
    ]

    max_cond = 1.0
    coeff_cols: list[np.ndarray] = [np.empty(0)] * 6
    if len(set(sigs)) == 1:
        design = build_anomaly_design_matrix(
            x_norm,
            phi_fast,
            dt_mid,
            p_list[0],
            h_e_list[0],
            h_s_list[0],
            a_list[0],
            float(w_slow_rad_s),
        )
        max_cond = float(np.linalg.cond(design))
        sol, _, _, _ = np.linalg.lstsq(design, elements, rcond=rcond)
        for col in range(6):
            coeff_cols[col] = sol[:, col]
    else:
        for col in range(6):
            design = build_anomaly_design_matrix(
                x_norm,
                phi_fast,
                dt_mid,
                p_list[col],
                h_e_list[col],
                h_s_list[col],
                a_list[col],
                float(w_slow_rad_s),
            )
            max_cond = max(max_cond, float(np.linalg.cond(design)))
            sol, _, _, _ = np.linalg.lstsq(design, elements[:, col], rcond=rcond)
            coeff_cols[col] = sol

    elem_models: list[AnomalyModulatedElementSeries] = []
    for col in range(6):
        vec = coeff_cols[col]
        p_ord = p_list[col]
        cursor = p_ord + 1
        poly_c = vec[:cursor].copy()
        cos_list: list[np.ndarray] = []
        sin_list: list[np.ndarray] = []
        for m_a in a_list[col]:
            width = int(m_a) + 1
            pair_slice = vec[cursor : cursor + 2 * width]
            cos_list.append(pair_slice[0::2].copy())
            sin_list.append(pair_slice[1::2].copy())
            cursor += 2 * width
        elem_models.append(
            AnomalyModulatedElementSeries(
                t_start=t_start,
                t_end=t_end,
                poly_order=p_ord,
                poly_coeffs=poly_c,
                harmonics_e=h_e_list[col],
                harmonics_slow=h_s_list[col],
                amp_orders=a_list[col],
                cos_coeffs=cos_list,
                sin_coeffs=sin_list,
                carrier_type=carrier_type,
            )
        )

    raw_model = AnomalyModulatedEphemerisModel(
        carrier=carrier,
        element_models=tuple(elem_models),
        mu_m3s2=float(traj.mu_m3s2),
        max_condition_number=max_cond,
        carrier_type=carrier_type,
    )
    return canonicalize_anomaly_model(raw_model)
