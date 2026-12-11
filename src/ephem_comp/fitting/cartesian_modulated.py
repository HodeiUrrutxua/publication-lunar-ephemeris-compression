"""Short-arc Cartesian Chebyshev-modulated Fourier ephemeris model.

Supports both nominal-orbital-element residual modulation in Moon Principal Axis (PA)
frames (generalizing Iiyama & Gao's ``oe_cheby_fourier`` with arbitrary harmonics and
Chebyshev-modulated Fourier envelopes) and pure Cartesian modulated expansions without a
Keplerian reference trajectory (using either a uniform time rate or a 4-parameter Sundman
eccentric-anomaly carrier ``EccentricCarrier``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from ephem_comp.elements.equinoctial import cartesian_to_equinoctial
from ephem_comp.elements.reference import (
    chebyshev_basis,
    chebyshev_derivative_basis,
    normalize_time,
)
from ephem_comp.fitting.anomaly_modulated import EccentricCarrier
from ephem_comp.fitting.iiyama_gao import (
    LUNAR_ROTATION_RATE_RAD_S,
    count_pa_residual_flops,
    extract_osculating_oe_mid,
    propagate_nominal_oe_pa,
)
from ephem_comp.quantization.coding import decode_fixed_length, encode_fixed_length
from ephem_comp.quantization.parameters import ParameterSpec
from ephem_comp.quantization.sensitivity import compute_ensemble_bit_allocation
from ephem_comp.truth.lunar_frames import GRGM900C_MU_M3S2

_TWO_PI = 2.0 * math.pi
CartesianCarrierMode = Literal["oe_u", "oe_mean", "eccentric", "time"]

_OE_PARAM_META: tuple[tuple[str, bool, bool, float | None], ...] = (
    ("a_mid_m", False, True, None),
    ("e_mid", True, True, 1.0),
    ("i_mid_rad", True, True, math.pi),
    ("lam_mid_rad", True, True, _TWO_PI),
    ("w_mid_rad", True, True, _TWO_PI),
    ("M_mid_rad", True, True, _TWO_PI),
)

_ECC_CARRIER_META: tuple[tuple[str, bool, bool, float | None], ...] = (
    ("e_bar", True, True, 1.0),
    ("pomega_bar_rad", True, True, _TWO_PI),
    ("lam0_bar_rad", True, True, _TWO_PI),
    ("n_bar_rad_s", False, True, None),
)


def build_cartesian_modulated_design(
    times_et: np.ndarray,
    t_start: float,
    t_end: float,
    *,
    poly_order: int,
    harmonics: Sequence[int],
    amp_order: int,
    phi_rad: np.ndarray | None = None,
    dphi_rad_s: np.ndarray | None = None,
    include_derivatives: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Assemble Cartesian polynomial + Chebyshev-modulated Fourier basis and derivative."""
    t = np.asarray(times_et, dtype=np.float64)
    x = normalize_time(t, t_start, t_end)
    half_span = 0.5 * (t_end - t_start)
    harms = np.asarray(harmonics, dtype=np.int64)
    max_deg = max(int(poly_order), int(amp_order) if len(harms) > 0 else 0, 0)

    t_mat = chebyshev_basis(x, max_deg)
    cols: list[np.ndarray] = [t_mat[:, : poly_order + 1]]

    dt_mat: np.ndarray | None = None
    dcols: list[np.ndarray] = []
    if include_derivatives:
        dt_mat = chebyshev_derivative_basis(x, max_deg) / half_span
        dcols.append(dt_mat[:, : poly_order + 1])

    if len(harms) > 0:
        if phi_rad is None:
            raise ValueError("phi_rad is required when harmonics is non-empty.")
        phi = np.asarray(phi_rad, dtype=np.float64)
        if include_derivatives and dphi_rad_s is None:
            raise ValueError("dphi_rad_s is required when include_derivatives=True.")
        dphi = (
            np.asarray(dphi_rad_s, dtype=np.float64)
            if include_derivatives and dphi_rad_s is not None
            else np.empty(0, dtype=np.float64)
        )
        for k_val in harms:
            kf = float(k_val)
            arg = kf * phi
            cos_p = np.cos(arg)
            sin_p = np.sin(arg)
            if include_derivatives:
                assert dt_mat is not None
                k_dphi = kf * dphi
                dcos_p = -k_dphi * sin_p
                dsin_p = k_dphi * cos_p
            for deg in range(amp_order + 1):
                t_col = t_mat[:, deg]
                cols.append(t_col * cos_p)
                cols.append(t_col * sin_p)
                if include_derivatives:
                    assert dt_mat is not None
                    dt_col = dt_mat[:, deg]
                    dcols.append(dt_col * cos_p + t_col * dcos_p)
                    dcols.append(dt_col * sin_p + t_col * dsin_p)

    design = np.column_stack(cols)
    d_design = np.column_stack(dcols) if include_derivatives else None
    return design, d_design


@dataclass(frozen=True)
class CartesianModulatedEphemerisModel:
    """Short-arc Cartesian Chebyshev-modulated Fourier ephemeris in Moon PA frame."""

    carrier_mode: CartesianCarrierMode
    t_start: float
    t_end: float
    poly_order: int
    harmonics: np.ndarray
    amp_order: int
    coeffs: np.ndarray
    oe_mid: np.ndarray | None = None
    ecc_carrier: EccentricCarrier | None = None
    time_omega_rad_s: float | None = None
    mu_m3s2: float = GRGM900C_MU_M3S2
    omega_b_rad_s: float = LUNAR_ROTATION_RATE_RAD_S
    condition_number: float = 1.0

    def __post_init__(self) -> None:
        if self.t_end <= self.t_start:
            raise ValueError(f"Expected t_end > t_start, got [{self.t_start}, {self.t_end}]")
        if self.poly_order < 0:
            raise ValueError(f"poly_order must be >= 0, got {self.poly_order}")
        if self.amp_order < 0:
            raise ValueError(f"amp_order must be >= 0, got {self.amp_order}")

        harms = np.asarray(self.harmonics, dtype=np.int64)
        if harms.ndim != 1:
            raise ValueError(f"Expected 1D harmonics array, got shape {harms.shape}")
        object.__setattr__(self, "harmonics", harms)

        n_basis = self.poly_order + 1 + 2 * len(harms) * (self.amp_order + 1)
        c_arr = np.asarray(self.coeffs, dtype=np.float64)
        if c_arr.shape != (n_basis, 3):
            raise ValueError(f"Expected coeffs shape {(n_basis, 3)}, got {c_arr.shape}")
        object.__setattr__(self, "coeffs", c_arr)

        if self.carrier_mode in ("oe_u", "oe_mean"):
            if self.oe_mid is None:
                raise ValueError(f"oe_mid is required for carrier_mode={self.carrier_mode!r}.")
            oe_arr = np.asarray(self.oe_mid, dtype=np.float64)
            if oe_arr.shape != (6,):
                raise ValueError(f"Expected oe_mid shape (6,), got {oe_arr.shape}")
            object.__setattr__(self, "oe_mid", oe_arr)
        elif self.carrier_mode == "eccentric":
            if len(harms) > 0 and self.ecc_carrier is None:
                raise ValueError("ecc_carrier is required for 'eccentric' with harmonics.")
        elif self.carrier_mode == "time":
            if len(harms) > 0 and (
                self.time_omega_rad_s is None or self.time_omega_rad_s <= 0.0
            ):
                raise ValueError("Positive time_omega_rad_s is required for 'time' with harmonics.")
        else:
            raise ValueError(f"Unsupported carrier_mode: {self.carrier_mode!r}")

    @property
    def t_mid(self) -> float:
        """Arc midpoint epoch ``t0``."""
        return 0.5 * (self.t_start + self.t_end)

    @property
    def half_span(self) -> float:
        """Half duration of the arc in seconds."""
        return 0.5 * (self.t_end - self.t_start)

    @property
    def n_basis(self) -> int:
        """Number of scalar basis columns per Cartesian axis."""
        return int(self.coeffs.shape[0])

    def _carrier_count(self, include_carrier: bool) -> int:
        if not include_carrier:
            return 0
        if self.carrier_mode in ("oe_u", "oe_mean"):
            return 6
        if len(self.harmonics) == 0:
            return 0
        if self.carrier_mode == "eccentric":
            return 4
        return 1

    def total_parameters(self, include_carrier: bool = True) -> int:
        """Return total number of broadcast scalar parameters."""
        return self._carrier_count(include_carrier) + 3 * self.n_basis

    def eval_ops_count(self) -> dict[str, int]:
        """Unified single-epoch scalar FLOPs count (identical rule to Iiyama & Gao)."""
        return count_pa_residual_flops(
            poly_order=self.poly_order,
            harmonics=self.harmonics,
            amp_order=self.amp_order,
            reference_mode=self.carrier_mode,
        )

    def _nominal_and_carrier(
        self, times_et: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t = np.asarray(times_et, dtype=np.float64)
        n_pts = len(t)
        if self.carrier_mode in ("oe_u", "oe_mean"):
            assert self.oe_mid is not None
            r_nom, v_nom, u_rad, udot = propagate_nominal_oe_pa(
                t,
                self.t_mid,
                self.oe_mid,
                mu_m3s2=self.mu_m3s2,
                omega_b_rad_s=self.omega_b_rad_s,
            )
            if self.carrier_mode == "oe_u":
                return r_nom, v_nom, u_rad, udot
            a0 = float(self.oe_mid[0])
            m0 = float(self.oe_mid[5])
            n0 = math.sqrt(self.mu_m3s2 / (a0**3))
            phi = m0 + n0 * (t - self.t_mid)
            dphi = np.full(n_pts, n0, dtype=np.float64)
            return r_nom, v_nom, phi, dphi

        r_nom = np.zeros((n_pts, 3), dtype=np.float64)
        v_nom = np.zeros((n_pts, 3), dtype=np.float64)
        if len(self.harmonics) == 0:
            return r_nom, v_nom, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

        if self.carrier_mode == "eccentric":
            assert self.ecc_carrier is not None
            e_anom = self.ecc_carrier.evaluate_anomaly(t, self.t_mid)
            de_dt = self.ecc_carrier.n_bar_rad_s / (1.0 - self.ecc_carrier.e_bar * np.cos(e_anom))
            return r_nom, v_nom, e_anom, de_dt

        assert self.time_omega_rad_s is not None
        phi = self.time_omega_rad_s * (t - self.t_mid)
        dphi = np.full(n_pts, self.time_omega_rad_s, dtype=np.float64)
        return r_nom, v_nom, phi, dphi

    def evaluate_cartesian(self, times_et: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate rotating Moon PA position (m) and velocity (m/s)."""
        t = np.asarray(times_et, dtype=np.float64)
        r_nom, v_nom, phi, dphi = self._nominal_and_carrier(t)
        design, d_design = build_cartesian_modulated_design(
            t,
            self.t_start,
            self.t_end,
            poly_order=self.poly_order,
            harmonics=self.harmonics,
            amp_order=self.amp_order,
            phi_rad=phi if len(self.harmonics) > 0 else None,
            dphi_rad_s=dphi if len(self.harmonics) > 0 else None,
            include_derivatives=True,
        )
        assert d_design is not None
        pos = r_nom + design @ self.coeffs
        vel = v_nom + d_design @ self.coeffs
        return pos, vel


def _fit_pa_eccentric_carrier(
    times_et: np.ndarray,
    r_pa_m: np.ndarray,
    v_pa_mps: np.ndarray,
    t_mid: float,
    mu_m3s2: float,
    omega_b_rad_s: float,
) -> EccentricCarrier:
    """Extract a smoothed two-body ``EccentricCarrier`` directly from PA state vectors."""
    # Add Coriolis transport term (+omega_b x r) for inertial velocity in PA axes.
    v_inert = v_pa_mps.copy()
    v_inert[:, 0] -= omega_b_rad_s * r_pa_m[:, 1]
    v_inert[:, 1] += omega_b_rad_s * r_pa_m[:, 0]
    elements = cartesian_to_equinoctial(r_pa_m, v_inert, mu_m3s2, unwrap_lambda=True)
    dt_mid = times_et - t_mid
    c_lam = np.polyfit(dt_mid, elements[:, 5], 1)
    n_bar = float(max(abs(c_lam[0]), 1e-12))
    lam0_bar = float(c_lam[1] % _TWO_PI)
    h_bar = float(np.mean(elements[:, 1]))
    k_bar = float(np.mean(elements[:, 2]))
    e_bar = min(math.hypot(h_bar, k_bar), 0.9999)
    pomega_bar = float(math.atan2(h_bar, k_bar) % _TWO_PI) if e_bar > 0.0 else 0.0
    return EccentricCarrier(
        e_bar=e_bar,
        pomega_bar_rad=pomega_bar,
        lam0_bar_rad=lam0_bar,
        n_bar_rad_s=n_bar,
    )


def fit_cartesian_modulated(
    times_et: np.ndarray,
    r_pa_m: np.ndarray,
    *,
    carrier_mode: CartesianCarrierMode,
    poly_order: int,
    harmonics: Sequence[int] = (),
    amp_order: int = 0,
    r_pai_mid_m: np.ndarray | None = None,
    v_pai_mid_mps: np.ndarray | None = None,
    v_pa_mps: np.ndarray | None = None,
    time_omega_rad_s: float | None = None,
    mu_m3s2: float = GRGM900C_MU_M3S2,
    omega_b_rad_s: float = LUNAR_ROTATION_RATE_RAD_S,
    rcond: float | None = 1e-6,
) -> CartesianModulatedEphemerisModel:
    """Fit a short-arc Cartesian Chebyshev-modulated Fourier ephemeris in Moon PA frame."""
    t = np.asarray(times_et, dtype=np.float64)
    rp = np.asarray(r_pa_m, dtype=np.float64)
    if t.ndim != 1 or len(t) < 2:
        raise ValueError("times_et must be a 1D array with at least 2 points.")
    if rp.shape != (len(t), 3):
        raise ValueError(f"Expected r_pa_m shape {(len(t), 3)}, got {rp.shape}")

    t_start = float(t[0])
    t_end = float(t[-1])
    t_mid = 0.5 * (t_start + t_end)
    harms = np.asarray(harmonics, dtype=np.int64)

    oe_mid: np.ndarray | None = None
    ecc_carrier: EccentricCarrier | None = None
    omega_time: float | None = None

    if carrier_mode in ("oe_u", "oe_mean"):
        if r_pai_mid_m is None or v_pai_mid_mps is None:
            raise ValueError("r_pai_mid_m and v_pai_mid_mps are required for OE nominal mode.")
        oe_mid = extract_osculating_oe_mid(r_pai_mid_m, v_pai_mid_mps, mu_m3s2=mu_m3s2)
        r_nom, _, u_rad, _ = propagate_nominal_oe_pa(
            t, t_mid, oe_mid, mu_m3s2=mu_m3s2, omega_b_rad_s=omega_b_rad_s
        )
        if carrier_mode == "oe_u":
            phi = u_rad
        else:
            n0 = math.sqrt(mu_m3s2 / (float(oe_mid[0]) ** 3))
            phi = float(oe_mid[5]) + n0 * (t - t_mid)
    elif carrier_mode == "eccentric":
        r_nom = np.zeros_like(rp)
        if len(harms) > 0:
            if v_pa_mps is not None:
                ecc_carrier = _fit_pa_eccentric_carrier(
                    t, rp, np.asarray(v_pa_mps, dtype=np.float64), t_mid, mu_m3s2, omega_b_rad_s
                )
            elif r_pai_mid_m is not None and v_pai_mid_mps is not None:
                oe0 = extract_osculating_oe_mid(r_pai_mid_m, v_pai_mid_mps, mu_m3s2=mu_m3s2)
                n0 = math.sqrt(mu_m3s2 / (float(oe0[0]) ** 3))
                ecc_carrier = EccentricCarrier(
                    e_bar=float(oe0[1]),
                    pomega_bar_rad=float(oe0[4]),
                    lam0_bar_rad=float((oe0[4] + oe0[5]) % _TWO_PI),
                    n_bar_rad_s=n0,
                )
            else:
                raise ValueError(
                    "Provide v_pa_mps or midpoint (r_pai_mid_m, v_pai_mid_mps) for eccentric."
                )
            phi = ecc_carrier.evaluate_anomaly(t, t_mid)
        else:
            phi = np.empty(0, dtype=np.float64)
    elif carrier_mode == "time":
        r_nom = np.zeros_like(rp)
        if len(harms) > 0:
            if time_omega_rad_s is None:
                if r_pai_mid_m is None or v_pai_mid_mps is None:
                    raise ValueError(
                        "Provide time_omega_rad_s or midpoint state for time carrier."
                    )
                oe0 = extract_osculating_oe_mid(r_pai_mid_m, v_pai_mid_mps, mu_m3s2=mu_m3s2)
                omega_time = math.sqrt(mu_m3s2 / (float(oe0[0]) ** 3))
            else:
                omega_time = float(time_omega_rad_s)
            phi = omega_time * (t - t_mid)
        else:
            phi = np.empty(0, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported carrier_mode: {carrier_mode!r}")

    design, _ = build_cartesian_modulated_design(
        t,
        t_start,
        t_end,
        poly_order=poly_order,
        harmonics=harms,
        amp_order=amp_order,
        phi_rad=phi if len(harms) > 0 else None,
        include_derivatives=False,
    )
    residual = rp - r_nom
    coeffs, _, _, svals = np.linalg.lstsq(design, residual, rcond=rcond)
    cond = float(svals[0] / svals[-1]) if len(svals) > 0 and svals[-1] > 0.0 else float("inf")

    return CartesianModulatedEphemerisModel(
        carrier_mode=carrier_mode,
        t_start=t_start,
        t_end=t_end,
        poly_order=poly_order,
        harmonics=harms,
        amp_order=amp_order,
        coeffs=coeffs,
        oe_mid=oe_mid,
        ecc_carrier=ecc_carrier,
        time_omega_rad_s=omega_time,
        mu_m3s2=mu_m3s2,
        omega_b_rad_s=omega_b_rad_s,
        condition_number=cond,
    )


def _cartesian_parameter_specs(
    model: CartesianModulatedEphemerisModel,
    *,
    include_carrier: bool = True,
) -> tuple[np.ndarray, list[ParameterSpec]]:
    """Flatten ``CartesianModulatedEphemerisModel`` with physical range metadata."""
    vals: list[float] = []
    specs: list[ParameterSpec] = []
    idx = 0

    if include_carrier:
        if model.carrier_mode in ("oe_u", "oe_mean"):
            assert model.oe_mid is not None
            for col, (nm, b_flag, nn_flag, p_rng) in enumerate(_OE_PARAM_META):
                vals.append(float(model.oe_mid[col]))
                specs.append(
                    ParameterSpec(
                        index=idx,
                        name=nm,
                        group="ig_oe",
                        element_idx=col,
                        term_idx=-1,
                        order_idx=0,
                        segment_idx=0,
                        is_bounded=b_flag,
                        is_nonnegative=nn_flag,
                        physical_range=p_rng,
                    )
                )
                idx += 1
        elif model.carrier_mode == "eccentric" and len(model.harmonics) > 0:
            assert model.ecc_carrier is not None
            c_vals = (
                model.ecc_carrier.e_bar,
                model.ecc_carrier.pomega_bar_rad,
                model.ecc_carrier.lam0_bar_rad,
                model.ecc_carrier.n_bar_rad_s,
            )
            for col, ((nm, b_flag, nn_flag, p_rng), v) in enumerate(
                zip(_ECC_CARRIER_META, c_vals, strict=True)
            ):
                vals.append(float(v))
                specs.append(
                    ParameterSpec(
                        index=idx,
                        name=nm,
                        group="anom_carrier",
                        element_idx=col,
                        term_idx=-1,
                        order_idx=0,
                        segment_idx=0,
                        is_bounded=b_flag,
                        is_nonnegative=nn_flag,
                        physical_range=p_rng,
                    )
                )
                idx += 1
        elif model.carrier_mode == "time" and len(model.harmonics) > 0:
            assert model.time_omega_rad_s is not None
            vals.append(float(model.time_omega_rad_s))
            specs.append(
                ParameterSpec(
                    index=idx,
                    name="time_omega_rad_s",
                    group="freq",
                    element_idx=0,
                    term_idx=0,
                    order_idx=0,
                    segment_idx=0,
                    is_bounded=False,
                    is_nonnegative=True,
                )
            )
            idx += 1

    lin_group = "ig_cheb" if model.carrier_mode in ("oe_u", "oe_mean") else "cheb"
    harm_group = "ig_fourier" if model.carrier_mode in ("oe_u", "oe_mean") else "cos"
    for axis in range(3):
        for j in range(model.n_basis):
            vals.append(float(model.coeffs[j, axis]))
            grp = lin_group if j <= model.poly_order else harm_group
            specs.append(
                ParameterSpec(
                    index=idx,
                    name=f"c_{axis}_{j}",
                    group=grp,
                    element_idx=axis,
                    term_idx=-1,
                    order_idx=j,
                    segment_idx=0,
                    is_bounded=False,
                    is_nonnegative=False,
                )
            )
            idx += 1

    return np.asarray(vals, dtype=np.float64), specs


def _unflatten_cartesian_model(
    template: CartesianModulatedEphemerisModel,
    values: np.ndarray,
    *,
    include_carrier: bool = True,
) -> CartesianModulatedEphemerisModel:
    vals = np.asarray(values, dtype=np.float64)
    cursor = 0
    oe_mid = template.oe_mid
    ecc_c = template.ecc_carrier
    t_om = template.time_omega_rad_s

    if include_carrier:
        if template.carrier_mode in ("oe_u", "oe_mean"):
            oe_mid = vals[cursor : cursor + 6].copy()
            cursor += 6
        elif template.carrier_mode == "eccentric" and len(template.harmonics) > 0:
            ecc_c = EccentricCarrier(
                e_bar=float(vals[cursor]),
                pomega_bar_rad=float(vals[cursor + 1]),
                lam0_bar_rad=float(vals[cursor + 2]),
                n_bar_rad_s=float(vals[cursor + 3]),
            )
            cursor += 4
        elif template.carrier_mode == "time" and len(template.harmonics) > 0:
            t_om = float(vals[cursor])
            cursor += 1

    nb = template.n_basis
    coeffs = np.column_stack(
        [vals[cursor : cursor + nb], vals[cursor + nb : cursor + 2 * nb], vals[cursor + 2 * nb :]]
    )
    return replace(
        template,
        coeffs=coeffs,
        oe_mid=oe_mid,
        ecc_carrier=ecc_c,
        time_omega_rad_s=t_om,
    )


def _sensitivity_k_for_cartesian_model(
    model: CartesianModulatedEphemerisModel,
    times_et: np.ndarray,
    delta_pos_m: float,
    *,
    perturbation_scale: float = 0.5,
    k_min: int = -60,
    k_max: int = 80,
) -> np.ndarray:
    """Allocate per-parameter sensitivity binary exponents ``k_i`` in PA frame."""
    t = np.asarray(times_et, dtype=np.float64)
    vals, specs = _cartesian_parameter_specs(model, include_carrier=True)
    n_params = len(vals)
    res_k = np.empty(n_params, dtype=np.int64)

    r_nom, _ = model.evaluate_cartesian(t)
    _, _, phi, _ = model._nominal_and_carrier(t)
    design, _ = build_cartesian_modulated_design(
        t,
        model.t_start,
        model.t_end,
        poly_order=model.poly_order,
        harmonics=model.harmonics,
        amp_order=model.amp_order,
        phi_rad=phi if len(model.harmonics) > 0 else None,
        include_derivatives=False,
    )
    col_max = np.max(np.abs(design), axis=0)

    def _refine_nonlinear(eval_err, k_init: int) -> int:
        k = int(np.clip(k_init, k_min, k_max))
        err = eval_err(k)
        if not np.isfinite(err) or err >= delta_pos_m:
            while k < k_max and (not np.isfinite(err) or err >= delta_pos_m):
                k += 1
                err = eval_err(k)
        else:
            while k > k_min:
                err_prev = eval_err(k - 1)
                if np.isfinite(err_prev) and err_prev < delta_pos_m:
                    k -= 1
                else:
                    break
        return k

    for spec in specs:
        idx = spec.index
        if spec.group in ("ig_cheb", "ig_fourier", "cheb", "cos"):
            sp = float(col_max[spec.order_idx])
            req = (sp * perturbation_scale) / delta_pos_m
            k = k_min if req <= 1e-30 else int(math.ceil(math.log2(req)))
            while k > k_min and math.ldexp(perturbation_scale, -int(k - 1)) * sp < delta_pos_m:
                k -= 1
            while k < k_max and math.ldexp(perturbation_scale, -int(k)) * sp >= delta_pos_m:
                k += 1
            res_k[idx] = k
            continue

        # Direct finite-difference sensitivity for nonlinear OE / carrier scalars.
        base_v = float(vals[idx])
        if spec.group == "ig_oe":
            eps = 1.0 if spec.element_idx == 0 else 1e-6
        elif spec.group == "anom_carrier":
            eps = min(1e-8, 1e-3 * abs(base_v)) if spec.element_idx == 3 else 1e-6
        else:
            eps = min(1e-8, 1e-3 * abs(base_v))

        is_ecc_near_zero = (
            (spec.group == "ig_oe" and spec.element_idx == 1)
            or (spec.group == "anom_carrier" and spec.element_idx == 0)
        ) and base_v <= 1e-12

        def _pert_err(
            k_val: int,
            *,
            p_idx: int = idx,
            b_val: float = base_v,
            one_sided: bool = is_ecc_near_zero,
            s_spec: ParameterSpec = spec,
        ) -> float:
            step = math.ldexp(perturbation_scale, -int(k_val))
            signs = (1.0,) if one_sided else (-1.0, 1.0)
            max_p = 0.0
            for sgn in signs:
                nv = b_val + sgn * step
                if s_spec.physical_range is not None and s_spec.is_nonnegative:
                    if (
                        s_spec.group == "ig_oe"
                        and s_spec.element_idx == 1
                        and not (0.0 <= nv < 1.0)
                    ):
                        return float("inf")
                    if (
                        s_spec.group == "anom_carrier"
                        and s_spec.element_idx == 0
                        and not (0.0 <= nv < 1.0)
                    ):
                        return float("inf")
                if (s_spec.name in ("a_mid_m", "n_bar_rad_s", "time_omega_rad_s")) and nv <= 0.0:
                    return float("inf")
                v_new = vals.copy()
                v_new[p_idx] = nv
                rp, _ = _unflatten_cartesian_model(model, v_new).evaluate_cartesian(t)
                max_p = max(max_p, float(np.max(np.linalg.norm(rp - r_nom, axis=1))))
            return max_p

        if is_ecc_near_zero:
            v_p = vals.copy()
            v_p[idx] = base_v + eps
            rp_s, _ = _unflatten_cartesian_model(model, v_p).evaluate_cartesian(t)
            sp = float(np.max(np.linalg.norm(rp_s - r_nom, axis=1)) / eps)
        else:
            v_p = vals.copy()
            v_m = vals.copy()
            v_p[idx] = base_v + eps
            v_m[idx] = base_v - eps
            rp_s, _ = _unflatten_cartesian_model(model, v_p).evaluate_cartesian(t)
            rm_s, _ = _unflatten_cartesian_model(model, v_m).evaluate_cartesian(t)
            sp = float(np.max(np.linalg.norm(rp_s - rm_s, axis=1)) / (2.0 * eps))

        req = (sp * perturbation_scale) / delta_pos_m
        k_init = k_min if req <= 1e-30 else int(math.ceil(math.log2(req)))
        res_k[idx] = _refine_nonlinear(_pert_err, k_init)

    return res_k


def quantize_evaluate_cartesian_modulated_ensemble(
    models: Sequence[CartesianModulatedEphemerisModel],
    sens_times_list: Sequence[np.ndarray],
    *,
    delta_pos_m: float,
    margin_bits_unbounded: int = 1,
) -> tuple[list[CartesianModulatedEphemerisModel], int, int, np.ndarray]:
    """Quantize, encode/decode bit-exact fixed-length bitstreams, and return decoded models."""
    if not models:
        raise ValueError("models must be non-empty.")

    k_rows = [
        _sensitivity_k_for_cartesian_model(m, t_s, delta_pos_m=delta_pos_m)
        for m, t_s in zip(models, sens_times_list, strict=True)
    ]
    k_max = np.max(np.vstack(k_rows), axis=0)
    _, specs = _cartesian_parameter_specs(models[0], include_carrier=True)
    alpha_rows = np.vstack(
        [_cartesian_parameter_specs(m, include_carrier=True)[0] for m in models]
    )
    q_rows = [
        [int(round(math.ldexp(float(a), int(k)))) for a, k in zip(row, k_max, strict=True)]
        for row in alpha_rows
    ]
    alloc = compute_ensemble_bit_allocation(
        q_rows,
        alpha_rows,
        k_max,
        specs,
        margin_bits_unbounded=margin_bits_unbounded,
        use_physical_bounds=True,
    )

    decoded: list[CartesianModulatedEphemerisModel] = []
    for mod, q_int in zip(models, q_rows, strict=True):
        bs = encode_fixed_length(q_int, alloc.offset_fixed_spec)
        if bs.n_bits != alloc.offset_total_bits:
            raise AssertionError("Fixed-length bitstream length mismatch.")
        q_dec = decode_fixed_length(bs, alloc.offset_fixed_spec)
        if q_dec != q_int:
            raise AssertionError("Fixed-length lossless decode mismatch.")
        vals = np.array(
            [math.ldexp(float(q), -int(k)) for q, k in zip(q_dec, k_max, strict=True)],
            dtype=np.float64,
        )
        decoded.append(_unflatten_cartesian_model(mod, vals, include_carrier=True))

    return decoded, int(alloc.iiyama_gao_total_bits), int(alloc.offset_total_bits), k_max
