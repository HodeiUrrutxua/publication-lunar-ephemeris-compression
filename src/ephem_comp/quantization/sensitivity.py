"""Sensitivity-based resolution allocation and fixed-length ensemble bit budgets."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from ephem_comp.basis.modulated import ModulatedFourierSeries, PoissonSeries, monomial_basis
from ephem_comp.elements.equinoctial import equinoctial_to_cartesian
from ephem_comp.elements.reference import (
    chebyshev_basis,
    chebyshev_derivative_basis,
    normalize_time,
)
from ephem_comp.fitting.anomaly_modulated import (
    AnomalyModulatedEphemerisModel,
    build_anomaly_design_matrix,
)
from ephem_comp.fitting.baselines import (
    EquinoctialEphemerisModel,
    PiecewiseCartesianChebyshevModel,
)
from ephem_comp.fitting.iiyama_gao import (
    IiyamaGaoEphemerisModel,
    build_iiyama_gao_design_matrix,
    propagate_nominal_oe_pa,
)
from ephem_comp.quantization.coding import FixedLengthSpec
from ephem_comp.quantization.parameters import (
    EphemerisModel,
    ParameterSpec,
    flatten_model,
    unflatten_model,
)


@dataclass(frozen=True)
class SensitivityAllocation:
    """Result of sensitivity-based binary resolution allocation per parameter."""

    resolutions_k: np.ndarray
    sensitivities_pos_m: np.ndarray
    sensitivities_vel_mps: np.ndarray
    worst_pos_perturb_m: np.ndarray
    worst_vel_perturb_mps: np.ndarray
    delta_pos_m: float
    delta_vel_mps: float | None
    perturbation_scale: float
    specs: tuple[ParameterSpec, ...]


@dataclass(frozen=True)
class QuantizedModelResult:
    """Quantized ephemeris model paired with integer and binary-grid parameter vectors."""

    quantized_model: EphemerisModel
    quantized_ints: list[int]
    quantized_values: np.ndarray
    resolutions_k: np.ndarray


@dataclass(frozen=True)
class EnsembleBitAllocation:
    """Multi-arc fixed-length broadcast bit tables and Iiyama-Gao formula totals."""

    offset_fixed_spec: FixedLengthSpec
    signed_fixed_spec: FixedLengthSpec
    iiyama_gao_bits_per_param: np.ndarray
    iiyama_gao_total_bits: int
    offset_total_bits: int
    signed_total_bits: int
    q_min: list[int]
    q_max: list[int]


def quantize_value(val: float, k: int) -> tuple[int, float]:
    """Quantize scalar ``val`` onto uniform step ``2^(-k)`` via round-to-nearest."""
    k_int = int(k)
    scaled = math.ldexp(float(val), k_int)
    q = int(round(scaled))
    val_hat = math.ldexp(float(q), -k_int)
    return q, val_hat


def quantize_model(
    model: EphemerisModel,
    resolutions_k: np.ndarray,
    include_frequencies: bool = True,
) -> QuantizedModelResult:
    """Quantize every parameter of ``model`` using binary exponents ``resolutions_k``."""
    values, specs = flatten_model(model, include_frequencies=include_frequencies)
    k_arr = np.asarray(resolutions_k, dtype=np.int64)
    if k_arr.shape != values.shape:
        raise ValueError(
            f"resolutions_k shape {k_arr.shape} does not match parameter count {len(values)}"
        )

    q_ints: list[int] = []
    q_vals = np.empty_like(values)
    for idx, val in enumerate(values):
        q_i, val_hat = quantize_value(float(val), int(k_arr[idx]))
        q_ints.append(q_i)
        q_vals[idx] = val_hat

    q_model = unflatten_model(model, q_vals, include_frequencies=include_frequencies)
    return QuantizedModelResult(
        quantized_model=q_model,
        quantized_ints=q_ints,
        quantized_values=q_vals,
        resolutions_k=k_arr.copy(),
    )


def _element_cartesian_jacobian_norms(
    elem_nom: np.ndarray,
    mu_m3s2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``||dr/de_c||_2`` and ``||dv/de_c||_2`` across all 6 elements and epochs."""
    n_pts = elem_nom.shape[0]
    dr_norm = np.empty((6, n_pts), dtype=np.float64)
    dv_norm = np.empty((6, n_pts), dtype=np.float64)

    a_scale = max(1e-6 * float(np.mean(np.abs(elem_nom[:, 0]))), 1.0)
    base_steps = [a_scale, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7]

    for col in range(6):
        h = base_steps[col]
        for attempt in range(5):
            try:
                ep = elem_nom.copy()
                em = elem_nom.copy()
                ep[:, col] += h
                em[:, col] -= h
                rp, vp = equinoctial_to_cartesian(ep, mu_m3s2)
                rm, vm = equinoctial_to_cartesian(em, mu_m3s2)
                dr_norm[col] = np.linalg.norm((rp - rm) / (2.0 * h), axis=1)
                dv_norm[col] = np.linalg.norm((vp - vm) / (2.0 * h), axis=1)
                break
            except ValueError:
                h *= 0.1
                if attempt == 4:
                    raise
    return dr_norm, dv_norm


def _perturb_element_series(
    elem_model: ModulatedFourierSeries | PoissonSeries,
    spec: ParameterSpec,
    delta: float,
) -> ModulatedFourierSeries | PoissonSeries:
    """Create a perturbed copy of one scalar element model for a nonlinear parameter."""
    if spec.group == "freq":
        new_freqs = elem_model.frequencies.copy()
        new_freqs[spec.term_idx] += delta
        return replace(elem_model, frequencies=new_freqs)
    if spec.group == "phase" and isinstance(elem_model, ModulatedFourierSeries):
        new_phase = [arr.copy() for arr in elem_model.phase_coeffs]
        new_phase[spec.term_idx][spec.order_idx - 2] += delta
        return replace(elem_model, phase_coeffs=new_phase)
    raise ValueError(f"Unsupported nonlinear parameter group: {spec.group!r}")


def _refine_k_for_param(
    eval_fn,
    k_init: int,
    delta_pos_m: float,
    delta_vel_mps: float | None,
    k_min: int,
    k_max: int,
) -> tuple[int, float, float]:
    """Iteratively adjust ``k`` by +-1 until exact worst perturbation meets tolerances."""
    cache: dict[int, tuple[float, float]] = {}

    def _eval(k_val: int) -> tuple[float, float]:
        if k_val not in cache:
            cache[k_val] = eval_fn(k_val)
        return cache[k_val]

    def _passes(pos_err: float, vel_err: float) -> bool:
        if not np.isfinite(pos_err) or pos_err >= delta_pos_m:
            return False
        if delta_vel_mps is not None and (not np.isfinite(vel_err) or vel_err >= delta_vel_mps):
            return False
        return True

    k = int(np.clip(k_init, k_min, k_max))
    pos_err, vel_err = _eval(k)
    if not _passes(pos_err, vel_err):
        while k < k_max and not _passes(pos_err, vel_err):
            k += 1
            pos_err, vel_err = _eval(k)
    else:
        while k > k_min:
            pos_prev, vel_prev = _eval(k - 1)
            if _passes(pos_prev, vel_prev):
                k -= 1
                pos_err, vel_err = pos_prev, vel_prev
            else:
                break
    return k, float(pos_err), float(vel_err)


def _allocate_equinoctial_resolutions(
    model: EquinoctialEphemerisModel,
    times_et: np.ndarray,
    delta_pos_m: float,
    delta_vel_mps: float | None,
    include_frequencies: bool,
    perturbation_scale: float,
    k_min: int,
    k_max: int,
) -> SensitivityAllocation:
    _, specs = flatten_model(model, include_frequencies=include_frequencies)
    n_params = len(specs)
    t = np.asarray(times_et, dtype=np.float64)

    elem_nom = model.evaluate_elements(t)
    r_nom, v_nom = equinoctial_to_cartesian(elem_nom, model.mu_m3s2)
    dr_norm, dv_norm = _element_cartesian_jacobian_norms(elem_nom, model.mu_m3s2)

    # Precompute exact basis columns (for linear params) and tangent derivatives (for nonlinear).
    linear_cols: dict[int, np.ndarray] = {}
    deriv_cols: dict[int, np.ndarray] = {}

    elem_specs: list[list[ParameterSpec]] = [[] for _ in range(6)]
    for spec in specs:
        elem_specs[spec.element_idx].append(spec)

    for col, elem_model in enumerate(model.element_models):
        x = normalize_time(t, elem_model.t_start, elem_model.t_end)
        half_span = 0.5 * (elem_model.t_end - elem_model.t_start)
        max_amp = int(np.max(elem_model.amp_orders)) if len(elem_model.amp_orders) > 0 else 0

        if isinstance(elem_model, ModulatedFourierSeries):
            max_phase = (
                int(np.max(elem_model.phase_orders)) + 1 if len(elem_model.phase_orders) > 0 else 0
            )
            max_deg = max(elem_model.poly_order, max_amp, max_phase, 1)
            B = chebyshev_basis(x, max_deg)
            n_terms = len(elem_model.amp_orders)
            if n_terms > 0:
                if elem_model.phase_mode == "per_term":
                    phi = np.empty((len(t), n_terms), dtype=np.float64)
                    for j in range(n_terms):
                        p = (half_span * elem_model.frequencies[j]) * x
                        m_phi = int(elem_model.phase_orders[j])
                        if m_phi > 0:
                            p = p + B[:, 2 : 2 + m_phi] @ elem_model.phase_coeffs[j]
                        phi[:, j] = p
                else:
                    assert elem_model.freq_combinations is not None
                    n_fund = len(elem_model.frequencies)
                    psi = np.empty((len(t), n_fund), dtype=np.float64)
                    for r in range(n_fund):
                        p = (half_span * elem_model.frequencies[r]) * x
                        m_phi = int(elem_model.phase_orders[r])
                        if m_phi > 0:
                            p = p + B[:, 2 : 2 + m_phi] @ elem_model.phase_coeffs[r]
                        psi[:, r] = p
                    phi = psi @ elem_model.freq_combinations.T
            else:
                phi = np.empty((len(t), 0), dtype=np.float64)
        else:
            max_deg = max(elem_model.poly_order, max_amp, 0)
            B = monomial_basis(x, max_deg)
            n_terms = len(elem_model.amp_orders)
            phi = (
                np.outer(x, half_span * elem_model.frequencies)
                if n_terms > 0
                else np.empty((len(t), 0), dtype=np.float64)
            )

        cos_phi = np.cos(phi) if n_terms > 0 else np.empty((len(t), 0), dtype=np.float64)
        sin_phi = np.sin(phi) if n_terms > 0 else np.empty((len(t), 0), dtype=np.float64)
        dy_dphi = np.empty((len(t), n_terms), dtype=np.float64)
        for j in range(n_terms):
            m_a = int(elem_model.amp_orders[j])
            b_amp = B[:, : m_a + 1]
            c_env = b_amp @ elem_model.cos_coeffs[j]
            s_env = b_amp @ elem_model.sin_coeffs[j]
            dy_dphi[:, j] = -c_env * sin_phi[:, j] + s_env * cos_phi[:, j]

        is_fundamental = isinstance(elem_model, ModulatedFourierSeries) and (
            elem_model.phase_mode == "fundamental"
        )
        comb_mat = elem_model.freq_combinations if is_fundamental else None

        for spec in elem_specs[col]:
            idx = spec.index
            if spec.group == "poly":
                col_vec = B[:, spec.order_idx]
                linear_cols[idx] = col_vec
                deriv_cols[idx] = col_vec
            elif spec.group == "cos":
                col_vec = B[:, spec.order_idx] * cos_phi[:, spec.term_idx]
                linear_cols[idx] = col_vec
                deriv_cols[idx] = col_vec
            elif spec.group == "sin":
                col_vec = B[:, spec.order_idx] * sin_phi[:, spec.term_idx]
                linear_cols[idx] = col_vec
                deriv_cols[idx] = col_vec
            elif spec.group == "phase":
                if is_fundamental:
                    assert comb_mat is not None
                    d_term = dy_dphi @ comb_mat[:, spec.term_idx]
                else:
                    d_term = dy_dphi[:, spec.term_idx]
                deriv_cols[idx] = B[:, spec.order_idx] * d_term
            elif spec.group == "freq":
                if is_fundamental:
                    assert comb_mat is not None
                    d_term = dy_dphi @ comb_mat[:, spec.term_idx]
                else:
                    d_term = dy_dphi[:, spec.term_idx]
                deriv_cols[idx] = (half_span * x) * d_term
            else:
                raise ValueError(f"Unexpected parameter group {spec.group!r} in equinoctial model.")

    res_k = np.empty(n_params, dtype=np.int64)
    sens_pos = np.empty(n_params, dtype=np.float64)
    sens_vel = np.empty(n_params, dtype=np.float64)
    worst_pos = np.empty(n_params, dtype=np.float64)
    worst_vel = np.empty(n_params, dtype=np.float64)

    for spec in specs:
        idx = spec.index
        col = spec.element_idx
        deriv = np.abs(deriv_cols[idx])
        s_pos = float(np.max(dr_norm[col] * deriv))
        s_vel = float(np.max(dv_norm[col] * deriv))
        sens_pos[idx] = s_pos
        sens_vel[idx] = s_vel

        req = (s_pos * perturbation_scale) / delta_pos_m
        if delta_vel_mps is not None:
            req = max(req, (s_vel * perturbation_scale) / delta_vel_mps)
        k_init = k_min if req <= 1e-30 else int(math.ceil(math.log2(req)))

        elem_model = model.element_models[col]
        is_linear = idx in linear_cols
        phi_col = linear_cols.get(idx)

        def _eval_pert(
            k_val: int,
            *,
            col_idx: int = col,
            sp: ParameterSpec = spec,
            em: ModulatedFourierSeries | PoissonSeries = elem_model,
            lin: bool = is_linear,
            basis_vec: np.ndarray | None = phi_col,
        ) -> tuple[float, float]:
            step = math.ldexp(perturbation_scale, -int(k_val))
            max_p = 0.0
            max_v = 0.0
            for sign in (-1.0, 1.0):
                delta = sign * step
                elem_pert = elem_nom.copy()
                if lin:
                    assert basis_vec is not None
                    elem_pert[:, col_idx] = elem_nom[:, col_idx] + delta * basis_vec
                else:
                    pert_series = _perturb_element_series(em, sp, delta)
                    elem_pert[:, col_idx] = pert_series.evaluate(t)
                try:
                    rp, vp = equinoctial_to_cartesian(elem_pert, model.mu_m3s2)
                except ValueError:
                    return float("inf"), float("inf")
                p_err = float(np.max(np.linalg.norm(rp - r_nom, axis=1)))
                v_err = float(np.max(np.linalg.norm(vp - v_nom, axis=1)))
                max_p = max(max_p, p_err)
                max_v = max(max_v, v_err)
            return max_p, max_v

        k_best, wp, wv = _refine_k_for_param(
            _eval_pert, k_init, delta_pos_m, delta_vel_mps, k_min, k_max
        )
        res_k[idx] = k_best
        worst_pos[idx] = wp
        worst_vel[idx] = wv

    return SensitivityAllocation(
        resolutions_k=res_k,
        sensitivities_pos_m=sens_pos,
        sensitivities_vel_mps=sens_vel,
        worst_pos_perturb_m=worst_pos,
        worst_vel_perturb_mps=worst_vel,
        delta_pos_m=float(delta_pos_m),
        delta_vel_mps=float(delta_vel_mps) if delta_vel_mps is not None else None,
        perturbation_scale=float(perturbation_scale),
        specs=tuple(specs),
    )


def _allocate_cartesian_chebyshev_resolutions(
    model: PiecewiseCartesianChebyshevModel,
    times_et: np.ndarray,
    delta_pos_m: float,
    delta_vel_mps: float | None,
    perturbation_scale: float,
    k_min: int,
    k_max: int,
) -> SensitivityAllocation:
    _, specs = flatten_model(model, include_frequencies=False)
    n_params = len(specs)
    t = np.asarray(times_et, dtype=np.float64)

    seg_ids = np.searchsorted(model.segment_edges[1:-1], t, side="right")
    seg_pos_max: list[np.ndarray] = []
    seg_vel_max: list[np.ndarray] = []
    for seg_idx in range(model.n_segments):
        mask = seg_ids == seg_idx
        if not np.any(mask):
            seg_pos_max.append(np.zeros(model.degree + 1, dtype=np.float64))
            seg_vel_max.append(np.zeros(model.degree + 1, dtype=np.float64))
            continue
        t0 = float(model.segment_edges[seg_idx])
        t1 = float(model.segment_edges[seg_idx + 1])
        half_span = 0.5 * (t1 - t0)
        x = normalize_time(t[mask], t0, t1)
        T = chebyshev_basis(x, model.degree)
        dT = chebyshev_derivative_basis(x, model.degree) / half_span
        seg_pos_max.append(np.max(np.abs(T), axis=0))
        seg_vel_max.append(np.max(np.abs(dT), axis=0))

    res_k = np.empty(n_params, dtype=np.int64)
    sens_pos = np.empty(n_params, dtype=np.float64)
    sens_vel = np.empty(n_params, dtype=np.float64)
    worst_pos = np.empty(n_params, dtype=np.float64)
    worst_vel = np.empty(n_params, dtype=np.float64)

    for spec in specs:
        idx = spec.index
        s_pos = float(seg_pos_max[spec.segment_idx][spec.order_idx])
        s_vel = float(seg_vel_max[spec.segment_idx][spec.order_idx])
        sens_pos[idx] = s_pos
        sens_vel[idx] = s_vel

        req = (s_pos * perturbation_scale) / delta_pos_m
        if delta_vel_mps is not None:
            req = max(req, (s_vel * perturbation_scale) / delta_vel_mps)
        k_init = k_min if req <= 1e-30 else int(math.ceil(math.log2(req)))

        def _eval_cart(k_val: int, sp: float = s_pos, sv: float = s_vel) -> tuple[float, float]:
            step = math.ldexp(perturbation_scale, -int(k_val))
            return step * sp, step * sv

        k_best, wp, wv = _refine_k_for_param(
            _eval_cart, k_init, delta_pos_m, delta_vel_mps, k_min, k_max
        )
        res_k[idx] = k_best
        worst_pos[idx] = wp
        worst_vel[idx] = wv

    return SensitivityAllocation(
        resolutions_k=res_k,
        sensitivities_pos_m=sens_pos,
        sensitivities_vel_mps=sens_vel,
        worst_pos_perturb_m=worst_pos,
        worst_vel_perturb_mps=worst_vel,
        delta_pos_m=float(delta_pos_m),
        delta_vel_mps=float(delta_vel_mps) if delta_vel_mps is not None else None,
        perturbation_scale=float(perturbation_scale),
        specs=tuple(specs),
    )


def _allocate_iiyama_gao_resolutions(
    model: IiyamaGaoEphemerisModel,
    times_et: np.ndarray,
    delta_pos_m: float,
    delta_vel_mps: float | None,
    perturbation_scale: float,
    k_min: int,
    k_max: int,
) -> SensitivityAllocation:
    _, specs = flatten_model(model, include_frequencies=False)
    n_params = len(specs)
    t = np.asarray(times_et, dtype=np.float64)

    if model.mode == "cheby_only":
        r_nom = np.empty((len(t), 3), dtype=np.float64)
        v_nom = np.empty((len(t), 3), dtype=np.float64)
        design, d_design = build_iiyama_gao_design_matrix(
            t,
            model.t_start,
            model.t_end,
            model.cheby_order,
            "cheby_only",
            include_derivatives=True,
        )
    else:
        assert model.oe_mid is not None
        r_nom, v_nom = model.evaluate_cartesian(t)
        _, _, u_rad, udot = propagate_nominal_oe_pa(
            t,
            model.t_mid,
            model.oe_mid,
            mu_m3s2=model.mu_m3s2,
            omega_b_rad_s=model.omega_b_rad_s,
        )
        design, d_design = build_iiyama_gao_design_matrix(
            t,
            model.t_start,
            model.t_end,
            model.cheby_order,
            model.mode,
            u_rad=u_rad,
            udot_rad_s=udot,
            fourier_harmonic=model.fourier_harmonic,
            include_derivatives=True,
        )

    assert d_design is not None
    col_max_pos = np.max(np.abs(design), axis=0)
    col_max_vel = np.max(np.abs(d_design), axis=0)

    res_k = np.empty(n_params, dtype=np.int64)
    sens_pos = np.empty(n_params, dtype=np.float64)
    sens_vel = np.empty(n_params, dtype=np.float64)
    worst_pos = np.empty(n_params, dtype=np.float64)
    worst_vel = np.empty(n_params, dtype=np.float64)

    for spec in specs:
        idx = spec.index
        if spec.group == "ig_oe":
            assert model.oe_mid is not None
            col = spec.element_idx
            oe0 = model.oe_mid
            eps = 1.0 if col == 0 else 1e-6
            if col == 1 and oe0[1] < eps:
                oe_p = oe0.copy()
                oe_p[col] += eps
                rp, vp = replace(model, oe_mid=oe_p).evaluate_cartesian(t)
                s_pos = float(np.max(np.linalg.norm(rp - r_nom, axis=1)) / eps)
                s_vel = float(np.max(np.linalg.norm(vp - v_nom, axis=1)) / eps)
            else:
                oe_p = oe0.copy()
                oe_m = oe0.copy()
                oe_p[col] += eps
                oe_m[col] -= eps
                rp, vp = replace(model, oe_mid=oe_p).evaluate_cartesian(t)
                rm, vm = replace(model, oe_mid=oe_m).evaluate_cartesian(t)
                s_pos = float(np.max(np.linalg.norm(rp - rm, axis=1)) / (2.0 * eps))
                s_vel = float(np.max(np.linalg.norm(vp - vm, axis=1)) / (2.0 * eps))

            req = (s_pos * perturbation_scale) / delta_pos_m
            if delta_vel_mps is not None:
                req = max(req, (s_vel * perturbation_scale) / delta_vel_mps)
            k_init = k_min if req <= 1e-30 else int(math.ceil(math.log2(req)))

            def _eval_oe_pert(
                k_val: int,
                *,
                col_idx: int = col,
                base_oe: np.ndarray = oe0,
            ) -> tuple[float, float]:
                step = math.ldexp(perturbation_scale, -int(k_val))
                signs = (1.0,) if (col_idx == 1 and base_oe[1] <= 1e-12) else (-1.0, 1.0)
                max_p = 0.0
                max_v = 0.0
                for sign in signs:
                    oe_pert = base_oe.copy()
                    oe_pert[col_idx] += sign * step
                    if col_idx == 1 and (oe_pert[1] < 0.0 or oe_pert[1] >= 1.0):
                        return float("inf"), float("inf")
                    if col_idx == 0 and oe_pert[0] <= 0.0:
                        return float("inf"), float("inf")
                    rp, vp = replace(model, oe_mid=oe_pert).evaluate_cartesian(t)
                    max_p = max(max_p, float(np.max(np.linalg.norm(rp - r_nom, axis=1))))
                    max_v = max(max_v, float(np.max(np.linalg.norm(vp - v_nom, axis=1))))
                return max_p, max_v

            k_best, wp, wv = _refine_k_for_param(
                _eval_oe_pert, k_init, delta_pos_m, delta_vel_mps, k_min, k_max
            )
        else:
            basis_idx = (
                spec.order_idx
                if spec.group == "ig_cheb"
                else (model.cheby_order + 1 + spec.order_idx)
            )
            s_pos = float(col_max_pos[basis_idx])
            s_vel = float(col_max_vel[basis_idx])
            req = (s_pos * perturbation_scale) / delta_pos_m
            if delta_vel_mps is not None:
                req = max(req, (s_vel * perturbation_scale) / delta_vel_mps)
            k_init = k_min if req <= 1e-30 else int(math.ceil(math.log2(req)))

            def _eval_lin_pert(
                k_val: int, sp: float = s_pos, sv: float = s_vel
            ) -> tuple[float, float]:
                step = math.ldexp(perturbation_scale, -int(k_val))
                return step * sp, step * sv

            k_best, wp, wv = _refine_k_for_param(
                _eval_lin_pert, k_init, delta_pos_m, delta_vel_mps, k_min, k_max
            )

        res_k[idx] = k_best
        sens_pos[idx] = s_pos
        sens_vel[idx] = s_vel
        worst_pos[idx] = wp
        worst_vel[idx] = wv

    return SensitivityAllocation(
        resolutions_k=res_k,
        sensitivities_pos_m=sens_pos,
        sensitivities_vel_mps=sens_vel,
        worst_pos_perturb_m=worst_pos,
        worst_vel_perturb_mps=worst_vel,
        delta_pos_m=float(delta_pos_m),
        delta_vel_mps=float(delta_vel_mps) if delta_vel_mps is not None else None,
        perturbation_scale=float(perturbation_scale),
        specs=tuple(specs),
    )


def _allocate_anomaly_modulated_resolutions(
    model: AnomalyModulatedEphemerisModel,
    times_et: np.ndarray,
    delta_pos_m: float,
    delta_vel_mps: float | None,
    include_frequencies: bool,
    perturbation_scale: float,
    k_min: int,
    k_max: int,
) -> SensitivityAllocation:
    _, specs = flatten_model(model, include_frequencies=include_frequencies)
    n_params = len(specs)
    t = np.asarray(times_et, dtype=np.float64)

    elem_nom = model.evaluate_elements(t)
    r_nom, v_nom = equinoctial_to_cartesian(elem_nom, model.mu_m3s2)
    dr_norm, dv_norm = _element_cartesian_jacobian_norms(elem_nom, model.mu_m3s2)

    x_norm = normalize_time(t, model.t_start, model.t_end)
    dt_mid = t - model.t_mid
    phi_fast = model.evaluate_carrier_phase(t)

    design_cache: dict[
        tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]], np.ndarray
    ] = {}
    linear_cols: dict[int, np.ndarray] = {}
    for col, elem_model in enumerate(model.element_models):
        sig = (
            elem_model.poly_order,
            tuple(elem_model.harmonics_e.tolist()),
            tuple(elem_model.harmonics_slow.tolist()),
            tuple(elem_model.amp_orders.tolist()),
        )
        if sig not in design_cache:
            design_cache[sig] = build_anomaly_design_matrix(
                x_norm,
                phi_fast,
                dt_mid,
                elem_model.poly_order,
                elem_model.harmonics_e,
                elem_model.harmonics_slow,
                elem_model.amp_orders,
                model.carrier.w_slow_rad_s,
            )
        design = design_cache[sig]
        term_starts = [elem_model.poly_order + 1]
        for m_a in elem_model.amp_orders[:-1]:
            term_starts.append(term_starts[-1] + 2 * (int(m_a) + 1))

        for spec in specs:
            if spec.group == "anom_carrier" or spec.element_idx != col:
                continue
            if spec.group == "poly":
                linear_cols[spec.index] = design[:, spec.order_idx]
            elif spec.group == "cos":
                c_col = term_starts[spec.term_idx] + 2 * spec.order_idx
                linear_cols[spec.index] = design[:, c_col]
            elif spec.group == "sin":
                s_col = term_starts[spec.term_idx] + 2 * spec.order_idx + 1
                linear_cols[spec.index] = design[:, s_col]
            else:
                raise ValueError(f"Unexpected group {spec.group!r} in AnomalyModulated model.")

    res_k = np.empty(n_params, dtype=np.int64)
    sens_pos = np.empty(n_params, dtype=np.float64)
    sens_vel = np.empty(n_params, dtype=np.float64)
    worst_pos = np.empty(n_params, dtype=np.float64)
    worst_vel = np.empty(n_params, dtype=np.float64)
    carrier_fields = ("e_bar", "pomega_bar_rad", "lam0_bar_rad", "n_bar_rad_s")

    for spec in specs:
        idx = spec.index
        if spec.group == "anom_carrier":
            col_c = spec.element_idx
            field_name = carrier_fields[col_c]
            base_val = float(getattr(model.carrier, field_name))
            eps = min(1e-8, 1e-3 * abs(base_val)) if col_c == 3 else 1e-6

            if col_c == 0 and base_val < eps:
                c_p = replace(model.carrier, e_bar=base_val + eps)
                rp, vp = replace(model, carrier=c_p).evaluate_cartesian(t)
                s_pos = float(np.max(np.linalg.norm(rp - r_nom, axis=1)) / eps)
                s_vel = float(np.max(np.linalg.norm(vp - v_nom, axis=1)) / eps)
            else:
                c_p = replace(model.carrier, **{field_name: base_val + eps})
                c_m = replace(model.carrier, **{field_name: base_val - eps})
                rp, vp = replace(model, carrier=c_p).evaluate_cartesian(t)
                rm, vm = replace(model, carrier=c_m).evaluate_cartesian(t)
                s_pos = float(np.max(np.linalg.norm(rp - rm, axis=1)) / (2.0 * eps))
                s_vel = float(np.max(np.linalg.norm(vp - vm, axis=1)) / (2.0 * eps))

            req = (s_pos * perturbation_scale) / delta_pos_m
            if delta_vel_mps is not None:
                req = max(req, (s_vel * perturbation_scale) / delta_vel_mps)
            k_init = k_min if req <= 1e-30 else int(math.ceil(math.log2(req)))

            def _eval_carrier_pert(
                k_val: int,
                *,
                c_col: int = col_c,
                f_name: str = field_name,
                b_val: float = base_val,
            ) -> tuple[float, float]:
                step = math.ldexp(perturbation_scale, -int(k_val))
                signs = (1.0,) if (c_col == 0 and b_val <= 1e-12) else (-1.0, 1.0)
                max_p = 0.0
                max_v = 0.0
                for sign in signs:
                    new_v = b_val + sign * step
                    if c_col == 0 and (new_v < 0.0 or new_v >= 1.0):
                        return float("inf"), float("inf")
                    if c_col == 3 and new_v <= 0.0:
                        return float("inf"), float("inf")
                    c_pert = replace(model.carrier, **{f_name: new_v})
                    rp, vp = replace(model, carrier=c_pert).evaluate_cartesian(t)
                    max_p = max(max_p, float(np.max(np.linalg.norm(rp - r_nom, axis=1))))
                    max_v = max(max_v, float(np.max(np.linalg.norm(vp - v_nom, axis=1))))
                return max_p, max_v

            k_best, wp, wv = _refine_k_for_param(
                _eval_carrier_pert, k_init, delta_pos_m, delta_vel_mps, k_min, k_max
            )
        else:
            col = spec.element_idx
            basis_vec = linear_cols[idx]
            abs_b = np.abs(basis_vec)
            s_pos = float(np.max(dr_norm[col] * abs_b))
            s_vel = float(np.max(dv_norm[col] * abs_b))

            req = (s_pos * perturbation_scale) / delta_pos_m
            if delta_vel_mps is not None:
                req = max(req, (s_vel * perturbation_scale) / delta_vel_mps)
            k_init = k_min if req <= 1e-30 else int(math.ceil(math.log2(req)))

            def _eval_elem_pert(
                k_val: int,
                *,
                col_idx: int = col,
                b_vec: np.ndarray = basis_vec,
            ) -> tuple[float, float]:
                step = math.ldexp(perturbation_scale, -int(k_val))
                max_p = 0.0
                max_v = 0.0
                for sign in (-1.0, 1.0):
                    elem_pert = elem_nom.copy()
                    elem_pert[:, col_idx] = elem_nom[:, col_idx] + (sign * step) * b_vec
                    try:
                        rp, vp = equinoctial_to_cartesian(elem_pert, model.mu_m3s2)
                    except ValueError:
                        return float("inf"), float("inf")
                    max_p = max(max_p, float(np.max(np.linalg.norm(rp - r_nom, axis=1))))
                    max_v = max(max_v, float(np.max(np.linalg.norm(vp - v_nom, axis=1))))
                return max_p, max_v

            k_best, wp, wv = _refine_k_for_param(
                _eval_elem_pert, k_init, delta_pos_m, delta_vel_mps, k_min, k_max
            )

        res_k[idx] = k_best
        sens_pos[idx] = s_pos
        sens_vel[idx] = s_vel
        worst_pos[idx] = wp
        worst_vel[idx] = wv

    return SensitivityAllocation(
        resolutions_k=res_k,
        sensitivities_pos_m=sens_pos,
        sensitivities_vel_mps=sens_vel,
        worst_pos_perturb_m=worst_pos,
        worst_vel_perturb_mps=worst_vel,
        delta_pos_m=float(delta_pos_m),
        delta_vel_mps=float(delta_vel_mps) if delta_vel_mps is not None else None,
        perturbation_scale=float(perturbation_scale),
        specs=tuple(specs),
    )


def allocate_sensitivity_resolutions(
    model: EphemerisModel,
    times_et: np.ndarray,
    delta_pos_m: float,
    *,
    delta_vel_mps: float | None = None,
    include_frequencies: bool = True,
    perturbation_scale: float = 1.0,
    k_min: int = -60,
    k_max: int = 80,
) -> SensitivityAllocation:
    """Allocate binary quantization exponents ``k_i`` by per-parameter sensitivity.

    Follows Iiyama & Gao (2026) Sec. 5.2: estimates initial ``k_i`` from coordinate
    sensitivities and refines iteratively by +-1 until the exact single-parameter
    perturbation ``perturbation_scale * 2^(-k_i)`` satisfies ``< delta_pos_m``
    (and ``< delta_vel_mps`` when given) across all evaluation epochs ``times_et``.
    """
    if delta_pos_m <= 0.0:
        raise ValueError(f"delta_pos_m must be positive, got {delta_pos_m}")
    if delta_vel_mps is not None and delta_vel_mps <= 0.0:
        raise ValueError(f"delta_vel_mps must be positive when set, got {delta_vel_mps}")
    if perturbation_scale <= 0.0:
        raise ValueError(f"perturbation_scale must be positive, got {perturbation_scale}")
    if k_min > k_max:
        raise ValueError(f"Expected k_min <= k_max, got [{k_min}, {k_max}]")

    if isinstance(model, EquinoctialEphemerisModel):
        return _allocate_equinoctial_resolutions(
            model=model,
            times_et=times_et,
            delta_pos_m=delta_pos_m,
            delta_vel_mps=delta_vel_mps,
            include_frequencies=include_frequencies,
            perturbation_scale=perturbation_scale,
            k_min=k_min,
            k_max=k_max,
        )
    if isinstance(model, PiecewiseCartesianChebyshevModel):
        return _allocate_cartesian_chebyshev_resolutions(
            model=model,
            times_et=times_et,
            delta_pos_m=delta_pos_m,
            delta_vel_mps=delta_vel_mps,
            perturbation_scale=perturbation_scale,
            k_min=k_min,
            k_max=k_max,
        )
    if isinstance(model, IiyamaGaoEphemerisModel):
        return _allocate_iiyama_gao_resolutions(
            model=model,
            times_et=times_et,
            delta_pos_m=delta_pos_m,
            delta_vel_mps=delta_vel_mps,
            perturbation_scale=perturbation_scale,
            k_min=k_min,
            k_max=k_max,
        )
    if isinstance(model, AnomalyModulatedEphemerisModel):
        return _allocate_anomaly_modulated_resolutions(
            model=model,
            times_et=times_et,
            delta_pos_m=delta_pos_m,
            delta_vel_mps=delta_vel_mps,
            include_frequencies=include_frequencies,
            perturbation_scale=perturbation_scale,
            k_min=k_min,
            k_max=k_max,
        )
    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def compute_ensemble_bit_allocation(
    q_ensemble: Sequence[Sequence[int]],
    alpha_ensemble: np.ndarray,
    resolutions_k: np.ndarray,
    specs: Sequence[ParameterSpec],
    *,
    margin_bits_unbounded: int = 1,
    min_freq_range_rad_s: float | None = None,
    use_physical_bounds: bool = False,
) -> EnsembleBitAllocation:
    """Compute fixed-length broadcast bit specs and Iiyama-Gao Sec. 5.2 bit budgets."""
    n_arcs = len(q_ensemble)
    n_params = len(specs)
    if n_arcs < 1:
        raise ValueError("q_ensemble must contain at least one arc.")
    if margin_bits_unbounded < 0:
        raise ValueError("margin_bits_unbounded must be >= 0.")

    alphas = np.asarray(alpha_ensemble, dtype=np.float64)
    k_arr = np.asarray(resolutions_k, dtype=np.int64)
    if alphas.shape != (n_arcs, n_params):
        raise ValueError(
            f"alpha_ensemble shape {alphas.shape} != expected ({n_arcs}, {n_params})"
        )
    if k_arr.shape != (n_params,):
        raise ValueError(f"resolutions_k shape {k_arr.shape} != expected ({n_params},)")
    if any(len(row) != n_params for row in q_ensemble):
        raise ValueError("All rows of q_ensemble must have length equal to len(specs).")

    off_offsets: list[int] = []
    off_widths: list[int] = []
    sig_offsets: list[int] = []
    sig_widths: list[int] = []
    ig_bits = np.empty(n_params, dtype=np.int64)
    q_mins: list[int] = []
    q_maxs: list[int] = []

    for i, spec in enumerate(specs):
        q_col = [int(q_ensemble[e][i]) for e in range(n_arcs)]
        q_min = min(q_col)
        q_max = max(q_col)
        q_mins.append(q_min)
        q_maxs.append(q_max)

        span = q_max - q_min
        k_i = int(k_arr[i])
        b_m = 0 if spec.is_bounded else margin_bits_unbounded
        b_s = 0 if (spec.is_nonnegative and float(np.min(alphas[:, i])) >= 0.0) else 1

        q_min_eff = q_min
        q_max_eff = q_max
        span_eff = span
        r_i = float(np.max(alphas[:, i]) - np.min(alphas[:, i]))

        if spec.group == "freq" and span == 0 and min_freq_range_rad_s is not None:
            band_q = int(math.ceil(math.ldexp(float(min_freq_range_rad_s), k_i)))
            q_min_eff = min(q_min, 0)
            q_max_eff = max(q_max, band_q)
            span_eff = q_max_eff - q_min_eff
            r_i = max(float(min_freq_range_rad_s), float(np.max(np.abs(alphas[:, i]))))
        elif use_physical_bounds and spec.physical_range is not None:
            band_q = int(math.ceil(math.ldexp(float(spec.physical_range), k_i)))
            q_min_eff = min(q_min, 0)
            q_max_eff = max(q_max, band_q)
            span_eff = q_max_eff - q_min_eff
            r_i = max(float(spec.physical_range), r_i)

        # 1) Shifted offset fixed-length field covering [q_min_eff, q_max_eff] + b_m margin.
        w_off = max(span_eff.bit_length(), 1) + b_m
        slack = (1 << w_off) - 1 - span_eff
        if spec.is_nonnegative and q_min_eff >= 0:
            offset_off = q_min_eff
        else:
            offset_off = q_min_eff - (slack // 2)
        off_offsets.append(offset_off)
        off_widths.append(w_off)

        # 2) Zero-centered signed/unsigned fixed-length field without ICD offset.
        max_abs = max(abs(q_min_eff), abs(q_max_eff))
        if spec.is_nonnegative and q_min_eff >= 0:
            w_sig = max(max_abs.bit_length(), 1) + b_m
            offset_sig = 0
        else:
            w_sig = max(max_abs.bit_length(), 1) + 1 + b_m
            offset_sig = -(1 << (w_sig - 1))
        sig_offsets.append(offset_sig)
        sig_widths.append(w_sig)

        # 3) Iiyama & Gao (2026) Sec. 5.2 bit formula.
        if r_i <= 0.0:
            raw_ig = 1
        else:
            raw_ig = max(int(math.ceil(math.log2(r_i) + k_i)), 1)
        ig_bits[i] = raw_ig + b_s + b_m

    offset_spec = FixedLengthSpec(offsets=tuple(off_offsets), bit_widths=tuple(off_widths))
    signed_spec = FixedLengthSpec(offsets=tuple(sig_offsets), bit_widths=tuple(sig_widths))
    return EnsembleBitAllocation(
        offset_fixed_spec=offset_spec,
        signed_fixed_spec=signed_spec,
        iiyama_gao_bits_per_param=ig_bits,
        iiyama_gao_total_bits=int(np.sum(ig_bits)),
        offset_total_bits=offset_spec.total_bits,
        signed_total_bits=signed_spec.total_bits,
        q_min=q_mins,
        q_max=q_maxs,
    )
