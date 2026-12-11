"""Phase 5B: Replicate Iiyama & Gao (2026) LunaNet baseline on 36-day GMAT R2026a SPKs.

Evaluates `cheby_only`, `oe_cheby`, and `oe_cheby_fourier` across all 4 Table-1 orbits
(`elfo_30h_lcrns`, `elfo_24h_lcns`, `elfo_12h_lnss`, `polar_6h`), 5 fit durations
(60, 120, 240, 360, 480 min), and Chebyshev degrees N = 4..30 at 1 pt/min Chebyshev-Lobatto
fitting and 1 pt/s uniform evaluation, reporting BOTH unquantized Table-2 fit metrics and
end-to-end quantized + bit-decoded metrics under fixed-length sensitivity budgets.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import spiceypy

from ephem_comp.elements.reference import chebyshev_basis, chebyshev_derivative_basis
from ephem_comp.fitting.iiyama_gao import (
    IIYAMA_GAO_TABLE2_REF,
    IIYAMA_GAO_TARGETS,
    LUNANET_LNIS_V5_LIMITS,
    LUNAR_ROTATION_RATE_RAD_S,
    IiyamaGaoEphemerisModel,
    IiyamaGaoMode,
    chebyshev_lobatto_epochs,
    extract_osculating_oe_mid,
    fit_iiyama_gao,
    propagate_nominal_oe_pa,
)
from ephem_comp.quantization.coding import decode_fixed_length, encode_fixed_length
from ephem_comp.quantization.parameters import flatten_model, unflatten_model
from ephem_comp.quantization.sensitivity import (
    allocate_sensitivity_resolutions,
    compute_ensemble_bit_allocation,
    quantize_model,
)
from ephem_comp.truth.gmat_runner import DEFAULT_GMAT_OUT_DIR, IIYAMA_GAO_ORBITS, LunarOrbitSpec
from ephem_comp.truth.lunar_frames import (
    GRGM900C_MU_M3S2,
    get_spk_coverage_et,
    transform_mci_to_pa,
    transform_mci_to_pai,
)
from ephem_comp.truth.spice_loader import spice_kernels

_ORBIT_ORDER = ("elfo_30h_lcrns", "elfo_24h_lcns", "elfo_12h_lnss", "polar_6h")
_ORBIT_LABELS = {
    "elfo_30h_lcrns": "30 h ELFO (LCRNS)",
    "elfo_24h_lcns": "24 h ELFO (LCNS)",
    "elfo_12h_lnss": "12 h ELFO (LNSS)",
    "polar_6h": "6 h Polar",
}
_FIT_DURATIONS_MIN = (60, 120, 240, 360, 480)
_MODES: tuple[IiyamaGaoMode, ...] = ("cheby_only", "oe_cheby", "oe_cheby_fourier")
_ORDERS = tuple(range(4, 31))
_N_ARCS = 30
_DELTA_X_M = 0.01
_DAYS_TO_S = 86_400.0
_LUNAR_SIDEREAL_DAYS = 27.321661
_OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "lunanet"


@dataclass
class OrbitCache:
    """In-memory PA 1-Hz grid and pre-sampled fit/midpoint states for one SPK."""

    orbit: LunarOrbitSpec
    spk_path: Path
    t_cov0: float
    t_cov1: float
    t_kep_s: float
    step_s: int
    r_pa_1hz: np.ndarray
    v_pa_1hz: np.ndarray
    fit_data_by_min: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]
    # Each tuple: (starts_idx, r_pa_fit (30, fit_min+1, 3), oe_mids (30, 6))


def _sample_mci(naif_id: int, times_et: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target = str(int(naif_id))
    states_km = np.empty((len(times_et), 6), dtype=np.float64)
    for idx, et in enumerate(times_et):
        st, _ = spiceypy.spkezr(target, float(et), "J2000", "NONE", "MOON")
        states_km[idx] = st
    return states_km[:, :3] * 1_000.0, states_km[:, 3:6] * 1_000.0


def _load_orbit_cache(orbit: LunarOrbitSpec) -> OrbitCache:
    spk_path = DEFAULT_GMAT_OUT_DIR / f"{orbit.name}.bsp"
    if not spk_path.exists():
        raise FileNotFoundError(f"Missing GMAT SPK file: {spk_path}")

    t_kep_s = 2.0 * math.pi * math.sqrt(((orbit.a_km * 1_000.0) ** 3) / GRGM900C_MU_M3S2)
    step_s = int(round(t_kep_s / _N_ARCS))
    max_eval_s = max(_FIT_DURATIONS_MIN) * 60
    total_1hz = (_N_ARCS - 1) * step_s + max_eval_s + 1

    with spice_kernels(extra_kernels=[spk_path]):
        t_cov0, t_cov1 = get_spk_coverage_et(spk_path, orbit.naif_id)
        t_grid = t_cov0 + np.arange(total_1hz, dtype=np.float64)
        if t_grid[-1] > t_cov1 + 1e-6:
            raise ValueError(f"SPK {spk_path} coverage too short for 30-arc 1-Hz sweep.")

        r_mci_1hz, v_mci_1hz = _sample_mci(orbit.naif_id, t_grid)
        r_pa_1hz, v_pa_1hz = transform_mci_to_pa(t_grid, r_mci_1hz, v_mci_1hz)

        fit_data_by_min: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        start_offsets = np.arange(_N_ARCS, dtype=np.int64) * step_s
        for fit_min in _FIT_DURATIONS_MIN:
            dur_s = fit_min * 60.0
            n_fit = fit_min + 1
            r_fit_all = np.empty((_N_ARCS, n_fit, 3), dtype=np.float64)
            oe_mids = np.empty((_N_ARCS, 6), dtype=np.float64)

            t_mids = t_cov0 + start_offsets + 0.5 * dur_s
            r_mci_mid, v_mci_mid = _sample_mci(orbit.naif_id, t_mids)
            r_pai_mid, v_pai_mid = transform_mci_to_pai(t_mids, r_mci_mid, v_mci_mid)

            t_fit_concat = np.concatenate(
                [
                    chebyshev_lobatto_epochs(t_cov0 + off, t_cov0 + off + dur_s, fit_min)
                    for off in start_offsets
                ]
            )
            r_mci_fit, v_mci_fit = _sample_mci(orbit.naif_id, t_fit_concat)
            r_pa_fit, _ = transform_mci_to_pa(t_fit_concat, r_mci_fit, v_mci_fit)
            r_fit_all[:] = r_pa_fit.reshape(_N_ARCS, n_fit, 3)

            for arc_idx in range(_N_ARCS):
                oe_mids[arc_idx] = extract_osculating_oe_mid(
                    r_pai_mid[arc_idx], v_pai_mid[arc_idx], mu_m3s2=GRGM900C_MU_M3S2
                )
            fit_data_by_min[fit_min] = (start_offsets, r_fit_all, oe_mids)

    return OrbitCache(
        orbit=orbit,
        spk_path=spk_path,
        t_cov0=t_cov0,
        t_cov1=t_cov1,
        t_kep_s=t_kep_s,
        step_s=step_s,
        r_pa_1hz=r_pa_1hz,
        v_pa_1hz=v_pa_1hz,
        fit_data_by_min=fit_data_by_min,
    )


def _compute_oe_k_bounds(
    cache: OrbitCache,
    fit_min: int,
    rep_models: list[IiyamaGaoEphemerisModel],
    perturbation_scale: float,
) -> np.ndarray:
    """Compute max k_i[0..5] across all 30 arcs for OE midpoint parameters on 1pt/min grid."""
    k_oe = np.full(6, -60, dtype=np.int64)
    start_offsets, _, _ = cache.fit_data_by_min[fit_min]
    dur_s = fit_min * 60.0
    for arc_idx, mod in enumerate(rep_models):
        t_s = chebyshev_lobatto_epochs(
            cache.t_cov0 + float(start_offsets[arc_idx]),
            cache.t_cov0 + float(start_offsets[arc_idx]) + dur_s,
            fit_min,
        )
        alloc = allocate_sensitivity_resolutions(
            mod,
            t_s,
            delta_pos_m=_DELTA_X_M,
            perturbation_scale=perturbation_scale,
        )
        k_oe = np.maximum(k_oe, alloc.resolutions_k[:6])
    return k_oe


def _build_resolutions_vector(
    mode: IiyamaGaoMode,
    order: int,
    k_oe: np.ndarray | None,
    k_lin: int,
) -> np.ndarray:
    n_basis = order + 1 + (2 if mode == "oe_cheby_fourier" else 0)
    k_body = np.full(3 * n_basis, k_lin, dtype=np.int64)
    if mode == "cheby_only":
        return k_body
    assert k_oe is not None
    return np.concatenate([k_oe, k_body])


def _quantize_from_k_and_decode(
    models: list[IiyamaGaoEphemerisModel],
    resolutions_k: np.ndarray,
    *,
    margin_bits_unbounded: int,
    use_physical_bounds: bool,
) -> tuple[list[IiyamaGaoEphemerisModel], int, int]:
    _, specs = flatten_model(models[0])
    alpha_rows = np.vstack([flatten_model(m)[0] for m in models])
    q_rows = [quantize_model(m, resolutions_k).quantized_ints for m in models]
    alloc = compute_ensemble_bit_allocation(
        q_rows,
        alpha_rows,
        resolutions_k,
        specs,
        margin_bits_unbounded=margin_bits_unbounded,
        use_physical_bounds=use_physical_bounds,
    )
    decoded_models: list[IiyamaGaoEphemerisModel] = []
    for mod, q_int in zip(models, q_rows, strict=True):
        bs = encode_fixed_length(q_int, alloc.offset_fixed_spec)
        q_dec = decode_fixed_length(bs, alloc.offset_fixed_spec)
        if q_dec != q_int:
            raise AssertionError("Bit-exact fixed-length decode mismatch.")
        vals = np.array(
            [math.ldexp(float(q), -int(k)) for q, k in zip(q_dec, resolutions_k, strict=True)],
            dtype=np.float64,
        )
        decoded_models.append(unflatten_model(mod, vals))
    return decoded_models, alloc.iiyama_gao_total_bits, alloc.offset_total_bits


def _exact_end_to_end_eval(
    cache: OrbitCache,
    fit_min: int,
    models: list[IiyamaGaoEphemerisModel],
    *,
    perturbation_scale: float,
    margin_bits_unbounded: int,
    use_physical_bounds: bool,
) -> dict[str, Any]:
    """Run full 30-arc exact sensitivity allocation, lossless coding, and 1-Hz evaluation."""
    start_offsets, _, _ = cache.fit_data_by_min[fit_min]
    n_eval = fit_min * 60 + 1

    k_vecs = [
        allocate_sensitivity_resolutions(
            mod,
            chebyshev_lobatto_epochs(mod.t_start, mod.t_end, fit_min),
            delta_pos_m=_DELTA_X_M,
            perturbation_scale=perturbation_scale,
        ).resolutions_k
        for mod in models
    ]
    k_max = np.max(np.vstack(k_vecs), axis=0)
    _, specs = flatten_model(models[0])
    alpha_rows = np.vstack([flatten_model(m)[0] for m in models])
    q_rows = [quantize_model(m, k_max).quantized_ints for m in models]
    alloc = compute_ensemble_bit_allocation(
        q_rows,
        alpha_rows,
        k_max,
        specs,
        margin_bits_unbounded=margin_bits_unbounded,
        use_physical_bounds=use_physical_bounds,
    )

    pos_q_all = np.empty(_N_ARCS * n_eval, dtype=np.float64)
    vel_q_all = np.empty(_N_ARCS * n_eval, dtype=np.float64)
    for arc_idx, (mod, q_int) in enumerate(zip(models, q_rows, strict=True)):
        bs = encode_fixed_length(q_int, alloc.offset_fixed_spec)
        if bs.n_bits != alloc.offset_total_bits:
            raise AssertionError("Bitstream bit count mismatch.")
        q_dec = decode_fixed_length(bs, alloc.offset_fixed_spec)
        if q_dec != q_int:
            raise AssertionError("Lossless decode failed.")
        vals = np.array(
            [math.ldexp(float(q), -int(k)) for q, k in zip(q_dec, k_max, strict=True)],
            dtype=np.float64,
        )
        mod_dec = unflatten_model(mod, vals)
        s0 = int(start_offsets[arc_idx])
        t_ev = cache.t_cov0 + s0 + np.arange(n_eval, dtype=np.float64)
        r_hat, v_hat = mod_dec.evaluate_cartesian(t_ev)
        r_true = cache.r_pa_1hz[s0 : s0 + n_eval]
        v_true = cache.v_pa_1hz[s0 : s0 + n_eval]
        i0 = arc_idx * n_eval
        i1 = i0 + n_eval
        pos_q_all[i0:i1] = np.linalg.norm(r_hat - r_true, axis=1)
        vel_q_all[i0:i1] = np.linalg.norm(v_hat - v_true, axis=1)

    return {
        "k_max": k_max,
        "specs": specs,
        "alloc": alloc,
        "ig_bits": int(alloc.iiyama_gao_total_bits),
        "offset_bits": int(alloc.offset_total_bits),
        "quant_pos_p95_m": float(np.percentile(pos_q_all, 95)),
        "quant_vel_p95_mms": float(np.percentile(vel_q_all, 95) * 1e3),
    }


def _sweep_orbit(cache: OrbitCache) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run vectorized 1-Hz sweep across durations, modes, and orders for one orbit."""
    orb_name = cache.orbit.name
    pareto_orb: dict[str, Any] = {}
    best900_orb: dict[str, Any] = {}
    max_order = max(_ORDERS)
    pos_tgt, vel_tgt_mms = IIYAMA_GAO_TARGETS[orb_name]

    # Exact linear resolution for Chebyshev basis (max|T_d| = 1):
    # perturbation_scale * 2^(-k) < 0.01 -> k=6 for scale=0.5, k=7 for scale=1.0.
    k_lin_primary = 6
    k_lin_secondary = 7

    for fit_min in _FIT_DURATIONS_MIN:
        start_offsets, r_fit_all, oe_mids = cache.fit_data_by_min[fit_min]
        dur_s = fit_min * 60.0
        half_span = 0.5 * dur_s
        n_fit = fit_min + 1
        n_eval = fit_min * 60 + 1

        # Precompute shared Chebyshev bases up to max_order.
        tau_fit = -np.cos(math.pi * np.arange(n_fit, dtype=np.float64) / float(fit_min))
        tau_ev = np.linspace(-1.0, 1.0, n_eval, dtype=np.float64)
        t_fit_full = chebyshev_basis(tau_fit, max_order)
        t_ev_full = chebyshev_basis(tau_ev, max_order)
        dt_ev_full = chebyshev_derivative_basis(tau_ev, max_order) / half_span

        # Slice 1-Hz truth (30, n_eval, 3) -> transpose to (n_eval, 30, 3) for contiguous matmuls.
        r_ev_true = np.stack(
            [cache.r_pa_1hz[int(s0) : int(s0) + n_eval] for s0 in start_offsets], axis=1
        )
        v_ev_true = np.stack(
            [cache.v_pa_1hz[int(s0) : int(s0) + n_eval] for s0 in start_offsets], axis=1
        )

        # Precompute nominal two-body predictions for fit and 1-Hz eval grids.
        t0_rel = half_span
        t_fit_rel = t0_rel + half_span * tau_fit
        t_ev_rel = np.arange(n_eval, dtype=np.float64)

        r_oe_fit = np.empty((_N_ARCS, n_fit, 3), dtype=np.float64)
        u_fit = np.empty((_N_ARCS, n_fit), dtype=np.float64)
        r_oe_ev = np.empty((n_eval, _N_ARCS, 3), dtype=np.float64)
        v_oe_ev = np.empty((n_eval, _N_ARCS, 3), dtype=np.float64)
        u_ev = np.empty((n_eval, _N_ARCS), dtype=np.float64)
        udot_ev = np.empty((n_eval, _N_ARCS), dtype=np.float64)

        for arc_idx in range(_N_ARCS):
            rf, _, uf, _ = propagate_nominal_oe_pa(t_fit_rel, t0_rel, oe_mids[arc_idx])
            re, ve, ue, ude = propagate_nominal_oe_pa(t_ev_rel, t0_rel, oe_mids[arc_idx])
            r_oe_fit[arc_idx] = rf
            u_fit[arc_idx] = uf
            r_oe_ev[:, arc_idx, :] = re
            v_oe_ev[:, arc_idx, :] = ve
            u_ev[:, arc_idx] = ue
            udot_ev[:, arc_idx] = ude

        dr_fit = r_fit_all - r_oe_fit
        dr_ev_true = r_ev_true - r_oe_ev
        dv_ev_true = v_ev_true - v_oe_ev
        cos2u_fit = np.cos(2.0 * u_fit)
        sin2u_fit = np.sin(2.0 * u_fit)
        cos2u_ev = np.cos(2.0 * u_ev)
        sin2u_ev = np.sin(2.0 * u_ev)
        dcos2u_ev = -2.0 * sin2u_ev * udot_ev
        dsin2u_ev = 2.0 * cos2u_ev * udot_ev

        # Compute k_OE once per (orbit, duration, oe-mode) on representative middle degree N=16.
        k_oe_cache: dict[tuple[str, float], np.ndarray] = {}
        for mode in ("oe_cheby", "oe_cheby_fourier"):
            rep_models: list[IiyamaGaoEphemerisModel] = []
            for arc_idx in range(_N_ARCS):
                t_s = cache.t_cov0 + float(start_offsets[arc_idx])
                rep_models.append(
                    fit_iiyama_gao(
                        t_s + t_fit_rel,
                        r_fit_all[arc_idx],
                        mode=mode,
                        cheby_order=16,
                        oe_mid=oe_mids[arc_idx],
                        t_start=t_s,
                        t_end=t_s + dur_s,
                        rcond=1e-6,
                    )
                )
            for sc in (0.5, 1.0):
                k_oe_cache[(mode, sc)] = _compute_oe_k_bounds(cache, fit_min, rep_models, sc)

        # Also precompute quantized nominal 1-Hz OE states once per (mode, scale=0.5).
        r_oe_q_ev_cache: dict[str, tuple[np.ndarray, ...]] = {}
        for mode in ("oe_cheby", "oe_cheby_fourier"):
            k_oe_p = k_oe_cache[(mode, 0.5)]
            rq = np.empty((n_eval, _N_ARCS, 3), dtype=np.float64)
            vq = np.empty((n_eval, _N_ARCS, 3), dtype=np.float64)
            uq = np.empty((n_eval, _N_ARCS), dtype=np.float64)
            udq = np.empty((n_eval, _N_ARCS), dtype=np.float64)
            for arc_idx in range(_N_ARCS):
                oe_q = np.array(
                    [
                        math.ldexp(round(math.ldexp(float(v), int(k))), -int(k))
                        for v, k in zip(oe_mids[arc_idx], k_oe_p, strict=True)
                    ],
                    dtype=np.float64,
                )
                re, ve, ue, ude = propagate_nominal_oe_pa(t_ev_rel, t0_rel, oe_q)
                rq[:, arc_idx, :] = re
                vq[:, arc_idx, :] = ve
                uq[:, arc_idx] = ue
                udq[:, arc_idx] = ude
            c2q = np.cos(2.0 * uq)
            s2q = np.sin(2.0 * uq)
            r_oe_q_ev_cache[mode] = (
                r_ev_true - rq,
                v_ev_true - vq,
                c2q,
                s2q,
                -2.0 * s2q * udq,
                2.0 * c2q * udq,
                k_oe_p,
            )

        dur_curves: dict[str, list[dict[str, Any]]] = {}
        mode_models_by_order: dict[tuple[str, int], list[IiyamaGaoEphemerisModel]] = {}

        for mode in _MODES:
            entries: list[dict[str, Any]] = []
            for order in _ORDERS:
                t_c = t_fit_full[:, : order + 1]
                t_e = t_ev_full[:, : order + 1]
                dt_e = dt_ev_full[:, : order + 1]
                n_basis = order + 1 + (2 if mode == "oe_cheby_fourier" else 0)
                c_all = np.empty((_N_ARCS, n_basis, 3), dtype=np.float64)
                conds = np.empty(_N_ARCS, dtype=np.float64)

                models_o: list[IiyamaGaoEphemerisModel] = []
                for arc_idx in range(_N_ARCS):
                    if mode == "cheby_only":
                        design = t_c
                        tgt = r_fit_all[arc_idx]
                        oe_arg = None
                    elif mode == "oe_cheby":
                        design = t_c
                        tgt = dr_fit[arc_idx]
                        oe_arg = oe_mids[arc_idx]
                    else:
                        design = np.column_stack([t_c, cos2u_fit[arc_idx], sin2u_fit[arc_idx]])
                        tgt = dr_fit[arc_idx]
                        oe_arg = oe_mids[arc_idx]

                    cond_i = float(np.linalg.cond(design))
                    c_i, _, _, _ = np.linalg.lstsq(design, tgt, rcond=1e-6)
                    c_all[arc_idx] = c_i
                    conds[arc_idx] = cond_i
                    t_s = cache.t_cov0 + float(start_offsets[arc_idx])
                    models_o.append(
                        IiyamaGaoEphemerisModel(
                            mode=mode,
                            t_start=t_s,
                            t_end=t_s + dur_s,
                            cheby_order=order,
                            coeffs=c_i,
                            oe_mid=oe_arg,
                            mu_m3s2=GRGM900C_MU_M3S2,
                            omega_b_rad_s=LUNAR_ROTATION_RATE_RAD_S,
                            fourier_harmonic=2,
                            condition_number=cond_i,
                        )
                    )
                mode_models_by_order[(mode, order)] = models_o

                # Vectorized 1-Hz unquantized error evaluation across all 30 arcs simultaneously.
                c_cheb_flat = c_all[:, : order + 1, :].transpose(1, 0, 2).reshape(order + 1, 90)
                pos_cheb = (t_e @ c_cheb_flat).reshape(n_eval, _N_ARCS, 3)
                vel_cheb = (dt_e @ c_cheb_flat).reshape(n_eval, _N_ARCS, 3)

                if mode == "cheby_only":
                    pos_err = np.linalg.norm(pos_cheb - r_ev_true, axis=2)
                    vel_err = np.linalg.norm(vel_cheb - v_ev_true, axis=2)
                elif mode == "oe_cheby":
                    pos_err = np.linalg.norm(pos_cheb - dr_ev_true, axis=2)
                    vel_err = np.linalg.norm(vel_cheb - dv_ev_true, axis=2)
                else:
                    c_cos = c_all[:, order + 1, :]
                    c_sin = c_all[:, order + 2, :]
                    pos_f = cos2u_ev[:, :, None] * c_cos[None, :, :] + (
                        sin2u_ev[:, :, None] * c_sin[None, :, :]
                    )
                    vel_f = dcos2u_ev[:, :, None] * c_cos[None, :, :] + (
                        dsin2u_ev[:, :, None] * c_sin[None, :, :]
                    )
                    pos_err = np.linalg.norm(pos_cheb + pos_f - dr_ev_true, axis=2)
                    vel_err = np.linalg.norm(vel_cheb + vel_f - dv_ev_true, axis=2)

                unq_pos_p95 = float(np.percentile(pos_err, 95))
                unq_vel_p95_mms = float(np.percentile(vel_err, 95) * 1e3)

                # Primary & secondary bit budgets.
                k_oe_p = None if mode == "cheby_only" else k_oe_cache[(mode, 0.5)]
                k_oe_s = None if mode == "cheby_only" else k_oe_cache[(mode, 1.0)]
                k_vec_p = _build_resolutions_vector(mode, order, k_oe_p, k_lin_primary)
                k_vec_s = _build_resolutions_vector(mode, order, k_oe_s, k_lin_secondary)

                _, specs = flatten_model(models_o[0])
                alpha_rows = np.vstack([flatten_model(m)[0] for m in models_o])
                q_rows_p = [quantize_model(m, k_vec_p).quantized_ints for m in models_o]
                q_rows_s = [quantize_model(m, k_vec_s).quantized_ints for m in models_o]

                alloc_p = compute_ensemble_bit_allocation(
                    q_rows_p,
                    alpha_rows,
                    k_vec_p,
                    specs,
                    margin_bits_unbounded=1,
                    use_physical_bounds=True,
                )
                alloc_s = compute_ensemble_bit_allocation(
                    q_rows_s,
                    alpha_rows,
                    k_vec_s,
                    specs,
                    margin_bits_unbounded=0,
                    use_physical_bounds=False,
                )

                # Vectorized 1-Hz quantized error using precomputed quantized OE states.
                cq_scale = 2.0**k_lin_primary
                c_all_q = np.rint(c_all * cq_scale) / cq_scale
                cq_flat = c_all_q[:, : order + 1, :].transpose(1, 0, 2).reshape(order + 1, 90)
                pos_cq = (t_e @ cq_flat).reshape(n_eval, _N_ARCS, 3)
                vel_cq = (dt_e @ cq_flat).reshape(n_eval, _N_ARCS, 3)

                if mode == "cheby_only":
                    q_pos_err = np.linalg.norm(pos_cq - r_ev_true, axis=2)
                    q_vel_err = np.linalg.norm(vel_cq - v_ev_true, axis=2)
                elif mode == "oe_cheby":
                    dr_q, dv_q, *_ = r_oe_q_ev_cache["oe_cheby"]
                    q_pos_err = np.linalg.norm(pos_cq - dr_q, axis=2)
                    q_vel_err = np.linalg.norm(vel_cq - dv_q, axis=2)
                else:
                    dr_q, dv_q, c2q, s2q, dc2q, ds2q, _ = r_oe_q_ev_cache["oe_cheby_fourier"]
                    cq_cos = c_all_q[:, order + 1, :]
                    cq_sin = c_all_q[:, order + 2, :]
                    pos_fq = c2q[:, :, None] * cq_cos[None, :, :] + (
                        s2q[:, :, None] * cq_sin[None, :, :]
                    )
                    vel_fq = dc2q[:, :, None] * cq_cos[None, :, :] + (
                        ds2q[:, :, None] * cq_sin[None, :, :]
                    )
                    q_pos_err = np.linalg.norm(pos_cq + pos_fq - dr_q, axis=2)
                    q_vel_err = np.linalg.norm(vel_cq + vel_fq - dv_q, axis=2)

                entries.append(
                    {
                        "order": order,
                        "n_params": models_o[0].total_parameters(),
                        "unquant_pos_p95_m": unq_pos_p95,
                        "unquant_vel_p95_mms": unq_vel_p95_mms,
                        "quant_pos_p95_m": float(np.percentile(q_pos_err, 95)),
                        "quant_vel_p95_mms": float(np.percentile(q_vel_err, 95) * 1e3),
                        "primary_ig_bits": int(alloc_p.iiyama_gao_total_bits),
                        "primary_offset_bits": int(alloc_p.offset_total_bits),
                        "secondary_ig_bits": int(alloc_s.iiyama_gao_total_bits),
                        "secondary_offset_bits": int(alloc_s.offset_total_bits),
                        "max_cond": float(np.max(conds)),
                    }
                )
            dur_curves[mode] = entries

        pareto_orb[str(fit_min)] = dur_curves

        # Select best candidates <= 900 bits and re-verify exact end-to-end quantization + coding.
        max_bits = int(LUNANET_LNIS_V5_LIMITS["max_bits"])
        all_pts = [
            {"mode": m, **pt}
            for m, pts in dur_curves.items()
            for pt in pts
        ]

        def _pick_and_verify(
            bit_key: str,
            pts: list[dict[str, Any]],
            *,
            f_min: int = fit_min,
            m_map: dict[tuple[str, int], list[IiyamaGaoEphemerisModel]] = mode_models_by_order,
            b_lim: int = max_bits,
            p_tgt: float = pos_tgt,
            v_tgt: float = vel_tgt_mms,
        ) -> dict[str, Any] | None:
            eligible = [p for p in pts if p[bit_key] <= b_lim]
            if not eligible:
                return None
            # Prefer minimum combined normalized error against orbit targets (pos vs vel).
            winner = min(
                eligible,
                key=lambda p: max(
                    p["unquant_pos_p95_m"] / p_tgt,
                    p["unquant_vel_p95_mms"] / v_tgt,
                ),
            )
            models_w = m_map[(winner["mode"], winner["order"])]
            ex_p = _exact_end_to_end_eval(
                cache,
                f_min,
                models_w,
                perturbation_scale=0.5,
                margin_bits_unbounded=1,
                use_physical_bounds=True,
            )
            ex_s = _exact_end_to_end_eval(
                cache,
                f_min,
                models_w,
                perturbation_scale=1.0,
                margin_bits_unbounded=0,
                use_physical_bounds=False,
            )
            lnis_pos = float(LUNANET_LNIS_V5_LIMITS["pos_p95_m"])
            lnis_vel = float(LUNANET_LNIS_V5_LIMITS["vel_p95_mms"])
            return {
                "mode": winner["mode"],
                "order": winner["order"],
                "n_params": winner["n_params"],
                "unquant_pos_p95_m": winner["unquant_pos_p95_m"],
                "unquant_vel_p95_mms": winner["unquant_vel_p95_mms"],
                "quant_pos_p95_m": ex_p["quant_pos_p95_m"],
                "quant_vel_p95_mms": ex_p["quant_vel_p95_mms"],
                "primary_ig_bits": ex_p["ig_bits"],
                "primary_offset_bits": ex_p["offset_bits"],
                "secondary_ig_bits": ex_s["ig_bits"],
                "secondary_offset_bits": ex_s["offset_bits"],
                "max_cond": winner["max_cond"],
                "meets_orbit_target_unquant": bool(
                    winner["unquant_pos_p95_m"] <= p_tgt
                    and winner["unquant_vel_p95_mms"] <= v_tgt
                ),
                "meets_orbit_target_quant": bool(
                    ex_p["quant_pos_p95_m"] <= p_tgt
                    and ex_p["quant_vel_p95_mms"] <= v_tgt
                ),
                "meets_lnis_v5_unquant": bool(
                    winner["unquant_pos_p95_m"] <= lnis_pos
                    and winner["unquant_vel_p95_mms"] <= lnis_vel
                ),
                "meets_lnis_v5_quant": bool(
                    ex_p["quant_pos_p95_m"] <= lnis_pos
                    and ex_p["quant_vel_p95_mms"] <= lnis_vel
                ),
            }

        best_by_mode: dict[str, Any] = {}
        for m in _MODES:
            best_by_mode[m] = _pick_and_verify(
                "primary_ig_bits", [p for p in all_pts if p["mode"] == m]
            )

        best900_orb[str(fit_min)] = {
            "by_ig_bits_primary": _pick_and_verify("primary_ig_bits", all_pts),
            "by_offset_bits_primary": _pick_and_verify("primary_offset_bits", all_pts),
            "by_mode": best_by_mode,
        }

    return pareto_orb, best900_orb


def _run_table2_comparison(caches: dict[str, OrbitCache]) -> dict[str, Any]:
    """Run exact order-matched comparison for all 12 Table 2 reference configurations."""
    out: dict[str, Any] = {}
    for (orb_name, fit_min), ref in IIYAMA_GAO_TABLE2_REF.items():
        cache = caches[orb_name]
        start_offsets, r_fit_all, oe_mids = cache.fit_data_by_min[fit_min]
        dur_s = fit_min * 60.0
        n_eval = fit_min * 60 + 1

        models: list[IiyamaGaoEphemerisModel] = []
        pos_u = np.empty(_N_ARCS * n_eval, dtype=np.float64)
        vel_u = np.empty(_N_ARCS * n_eval, dtype=np.float64)
        conds = []
        for arc_idx in range(_N_ARCS):
            s0 = int(start_offsets[arc_idx])
            t_s = cache.t_cov0 + float(s0)
            t_fit = chebyshev_lobatto_epochs(t_s, t_s + dur_s, fit_min)
            mod = fit_iiyama_gao(
                t_fit,
                r_fit_all[arc_idx],
                mode=ref.mode,
                cheby_order=ref.order,
                oe_mid=oe_mids[arc_idx],
                t_start=t_s,
                t_end=t_s + dur_s,
                fourier_harmonic=2,
                rcond=1e-6,
            )
            models.append(mod)
            conds.append(mod.condition_number)
            t_ev = t_s + np.arange(n_eval, dtype=np.float64)
            r_hat, v_hat = mod.evaluate_cartesian(t_ev)
            i0 = arc_idx * n_eval
            pos_u[i0 : i0 + n_eval] = np.linalg.norm(
                r_hat - cache.r_pa_1hz[s0 : s0 + n_eval], axis=1
            )
            vel_u[i0 : i0 + n_eval] = np.linalg.norm(
                v_hat - cache.v_pa_1hz[s0 : s0 + n_eval], axis=1
            )

        ex_p = _exact_end_to_end_eval(
            cache,
            fit_min,
            models,
            perturbation_scale=0.5,
            margin_bits_unbounded=1,
            use_physical_bounds=True,
        )
        ex_emp = _exact_end_to_end_eval(
            cache,
            fit_min,
            models,
            perturbation_scale=0.5,
            margin_bits_unbounded=1,
            use_physical_bounds=False,
        )
        ex_s = _exact_end_to_end_eval(
            cache,
            fit_min,
            models,
            perturbation_scale=1.0,
            margin_bits_unbounded=0,
            use_physical_bounds=False,
        )
        unq_pos = float(np.percentile(pos_u, 95))
        unq_vel = float(np.percentile(vel_u, 95) * 1e3)
        out[f"{orb_name}_{fit_min}m"] = {
            "orbit": orb_name,
            "fit_min": fit_min,
            "mode": ref.mode,
            "order": ref.order,
            "ref_pos_p95_m": ref.pos_p95_m,
            "ref_vel_p95_mms": ref.vel_p95_mms,
            "ref_bits": ref.bits,
            "unquant_pos_p95_m": unq_pos,
            "unquant_vel_p95_mms": unq_vel,
            "quant_pos_p95_m": ex_p["quant_pos_p95_m"],
            "quant_vel_p95_mms": ex_p["quant_vel_p95_mms"],
            "primary_ig_bits": ex_p["ig_bits"],
            "primary_offset_bits": ex_p["offset_bits"],
            "empirical_half_lsb_ig_bits": ex_emp["ig_bits"],
            "empirical_half_lsb_offset_bits": ex_emp["offset_bits"],
            "secondary_ig_bits": ex_s["ig_bits"],
            "secondary_offset_bits": ex_s["offset_bits"],
            "pos_ratio_unquant_vs_ref": unq_pos / ref.pos_p95_m,
            "vel_ratio_unquant_vs_ref": unq_vel / ref.vel_p95_mms,
            "bit_diff_primary_ig_vs_ref": ex_p["ig_bits"] - ref.bits,
            "bit_diff_empirical_half_lsb_vs_ref": ex_emp["ig_bits"] - ref.bits,
            "max_cond": float(max(conds)),
        }
    return out


def _eval_30arc_config(
    cache: OrbitCache,
    fit_min: int,
    order: int,
    mode: IiyamaGaoMode,
    *,
    fourier_harmonic: int = 2,
    rcond: float | None = 1e-6,
) -> dict[str, Any]:
    """Fit 30 arcs cleanly and compute exact quantization, breakdown, and 1-Hz metrics."""
    start_offsets, r_fit_all, oe_mids = cache.fit_data_by_min[fit_min]
    dur_s = fit_min * 60.0
    n_eval = fit_min * 60 + 1

    models: list[IiyamaGaoEphemerisModel] = []
    pos_u = np.empty(_N_ARCS * n_eval, dtype=np.float64)
    vel_u = np.empty(_N_ARCS * n_eval, dtype=np.float64)
    conds = []
    max_cheb_c = 0.0
    max_four_c = 0.0

    for arc_idx in range(_N_ARCS):
        s0 = int(start_offsets[arc_idx])
        t_s = cache.t_cov0 + float(s0)
        t_fit = chebyshev_lobatto_epochs(t_s, t_s + dur_s, fit_min)
        mod = fit_iiyama_gao(
            t_fit,
            r_fit_all[arc_idx],
            mode=mode,
            cheby_order=order,
            oe_mid=oe_mids[arc_idx],
            t_start=t_s,
            t_end=t_s + dur_s,
            fourier_harmonic=fourier_harmonic,
            rcond=rcond,
        )
        models.append(mod)
        conds.append(mod.condition_number)
        max_cheb_c = max(max_cheb_c, float(np.max(np.abs(mod.coeffs[: order + 1]))))
        if mode == "oe_cheby_fourier":
            max_four_c = max(max_four_c, float(np.max(np.abs(mod.coeffs[order + 1 :]))))
        t_ev = t_s + np.arange(n_eval, dtype=np.float64)
        r_hat, v_hat = mod.evaluate_cartesian(t_ev)
        i0 = arc_idx * n_eval
        pos_u[i0 : i0 + n_eval] = np.linalg.norm(
            r_hat - cache.r_pa_1hz[s0 : s0 + n_eval], axis=1
        )
        vel_u[i0 : i0 + n_eval] = np.linalg.norm(
            v_hat - cache.v_pa_1hz[s0 : s0 + n_eval], axis=1
        )

    ex = _exact_end_to_end_eval(
        cache,
        fit_min,
        models,
        perturbation_scale=0.5,
        margin_bits_unbounded=1,
        use_physical_bounds=True,
    )
    alloc = ex["alloc"]
    specs = ex["specs"]
    k_max = ex["k_max"]
    group_totals_ig: dict[str, int] = defaultdict(int)
    group_totals_off: dict[str, int] = defaultdict(int)
    per_param = []
    for sp, k_v, bi_ig, bi_off in zip(
        specs,
        k_max,
        alloc.iiyama_gao_bits_per_param,
        alloc.offset_fixed_spec.bit_widths,
        strict=True,
    ):
        group_totals_ig[sp.group] += int(bi_ig)
        group_totals_off[sp.group] += int(bi_off)
        per_param.append(
            {
                "name": sp.name,
                "group": sp.group,
                "element_idx": sp.element_idx,
                "order_idx": sp.order_idx,
                "k": int(k_v),
                "bits_ig_primary": int(bi_ig),
                "bits_offset_primary": int(bi_off),
            }
        )

    return {
        "mode": mode,
        "order": order,
        "fourier_harmonic": fourier_harmonic,
        "rcond": rcond,
        "unquant_pos_p95_m": float(np.percentile(pos_u, 95)),
        "unquant_vel_p95_mms": float(np.percentile(vel_u, 95) * 1e3),
        "quant_pos_p95_m": ex["quant_pos_p95_m"],
        "quant_vel_p95_mms": ex["quant_vel_p95_mms"],
        "primary_ig_bits": ex["ig_bits"],
        "primary_offset_bits": ex["offset_bits"],
        "max_cond": float(max(conds)),
        "median_cond": float(np.median(conds)),
        "max_abs_cheb_coeff": max_cheb_c,
        "max_abs_four_coeff": max_four_c,
        "group_bits_ig": dict(group_totals_ig),
        "group_bits_offset": dict(group_totals_off),
        "per_param": per_param,
    }


def _run_lunar_month_spread(caches: dict[str, OrbitCache]) -> dict[str, Any]:
    """Compare 1-orbit vs 27.32-day lunar-month arc spread on all 12 Table-2 configs."""
    out: dict[str, Any] = {}
    for (orb_name, fit_min), ref in IIYAMA_GAO_TABLE2_REF.items():
        cache = caches[orb_name]
        dur_s = fit_min * 60.0
        n_fit = fit_min + 1
        n_eval = fit_min * 60 + 1
        n_orbs = max(1, int(round(_LUNAR_SIDEREAL_DAYS * _DAYS_TO_S / cache.t_kep_s)))
        t_kep_int = int(round(cache.t_kep_s))
        starts_s = np.array(
            [((i * n_orbs) // _N_ARCS) * t_kep_int + i * cache.step_s for i in range(_N_ARCS)],
            dtype=np.float64,
        )

        with spice_kernels(extra_kernels=[cache.spk_path]):
            t0_cov, t1_cov = cache.t_cov0, cache.t_cov1
            if t0_cov + starts_s[-1] + dur_s > t1_cov + 1e-6:
                raise ValueError(f"SPK {orb_name} coverage insufficient for 27.3-day spread.")

            t_mids = t0_cov + starts_s + 0.5 * dur_s
            r_mci_m, v_mci_m = _sample_mci(cache.orbit.naif_id, t_mids)
            r_pai_m, v_pai_m = transform_mci_to_pai(t_mids, r_mci_m, v_mci_m)

            models: list[IiyamaGaoEphemerisModel] = []
            pos_u = np.empty(_N_ARCS * n_eval, dtype=np.float64)
            vel_u = np.empty(_N_ARCS * n_eval, dtype=np.float64)
            pos_q = np.empty(_N_ARCS * n_eval, dtype=np.float64)
            vel_q = np.empty(_N_ARCS * n_eval, dtype=np.float64)
            eval_truth: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

            for arc_idx, s0 in enumerate(starts_s):
                t_s = t0_cov + float(s0)
                t_fit = chebyshev_lobatto_epochs(t_s, t_s + dur_s, fit_min)
                t_ev = t_s + np.arange(n_eval, dtype=np.float64)

                rm_f, vm_f = _sample_mci(cache.orbit.naif_id, t_fit)
                rp_f, _ = transform_mci_to_pa(t_fit, rm_f, vm_f)
                rm_e, vm_e = _sample_mci(cache.orbit.naif_id, t_ev)
                rp_e, vp_e = transform_mci_to_pa(t_ev, rm_e, vm_e)
                eval_truth.append((t_ev, rp_e, vp_e))

                mod = fit_iiyama_gao(
                    t_fit,
                    rp_f,
                    mode=ref.mode,
                    cheby_order=ref.order,
                    r_pai_mid_m=r_pai_m[arc_idx],
                    v_pai_mid_mps=v_pai_m[arc_idx],
                    rcond=1e-6,
                )
                models.append(mod)
                rh, vh = mod.evaluate_cartesian(t_ev)
                i0 = arc_idx * n_eval
                pos_u[i0 : i0 + n_eval] = np.linalg.norm(rh - rp_e, axis=1)
                vel_u[i0 : i0 + n_eval] = np.linalg.norm(vh - vp_e, axis=1)

        k_vecs = [
            allocate_sensitivity_resolutions(
                mod,
                chebyshev_lobatto_epochs(mod.t_start, mod.t_end, fit_min),
                delta_pos_m=_DELTA_X_M,
                perturbation_scale=0.5,
            ).resolutions_k
            for mod in models
        ]
        k_max = np.max(np.vstack(k_vecs), axis=0)
        dec_models, ig_b, off_b = _quantize_from_k_and_decode(
            models, k_max, margin_bits_unbounded=1, use_physical_bounds=True
        )
        for arc_idx, (mod_q, (t_ev, rp_e, vp_e)) in enumerate(
            zip(dec_models, eval_truth, strict=True)
        ):
            rh, vh = mod_q.evaluate_cartesian(t_ev)
            i0 = arc_idx * n_eval
            pos_q[i0 : i0 + n_eval] = np.linalg.norm(rh - rp_e, axis=1)
            vel_q[i0 : i0 + n_eval] = np.linalg.norm(vh - vp_e, axis=1)

        out[f"{orb_name}_{fit_min}m"] = {
            "span_days": float((starts_s[-1] + dur_s) / _DAYS_TO_S),
            "n_fit": n_fit,
            "unquant_pos_p95_m": float(np.percentile(pos_u, 95)),
            "unquant_vel_p95_mms": float(np.percentile(vel_u, 95) * 1e3),
            "quant_pos_p95_m": float(np.percentile(pos_q, 95)),
            "quant_vel_p95_mms": float(np.percentile(vel_q, 95) * 1e3),
            "primary_ig_bits": ig_b,
            "primary_offset_bits": off_b,
        }
    return out


def _plot_lcrns_pareto(pareto_30h: dict[str, Any], out_path: Path) -> None:
    fig, (ax_p, ax_v) = plt.subplots(1, 2, figsize=(13.5, 5.6), constrained_layout=True)
    mode_colors = {
        "cheby_only": "#1f77b4",
        "oe_cheby": "#2ca02c",
        "oe_cheby_fourier": "#d62728",
    }
    mode_names = {
        "cheby_only": "Chebyshev only",
        "oe_cheby": "Chebyshev + OE",
        "oe_cheby_fourier": "Chebyshev + OE + Fourier",
    }
    dur_markers = {60: "v", 120: "s", 240: "o", 360: "^", 480: "D"}

    for mode in _MODES:
        color = mode_colors[mode]
        for fit_min in _FIT_DURATIONS_MIN:
            pts = pareto_30h[str(fit_min)][mode]
            bits = [p["primary_ig_bits"] for p in pts]
            pos = [p["unquant_pos_p95_m"] for p in pts]
            vel = [p["unquant_vel_p95_mms"] for p in pts]
            alpha = 0.35 + 0.13 * _FIT_DURATIONS_MIN.index(fit_min)
            lbl = f"{mode_names[mode]} ({fit_min}m)" if fit_min in (120, 360) else None
            ax_p.plot(
                bits,
                pos,
                color=color,
                marker=dur_markers[fit_min],
                markersize=3.5,
                linewidth=1.3,
                alpha=alpha,
                label=lbl,
            )
            ax_v.plot(
                bits,
                vel,
                color=color,
                marker=dur_markers[fit_min],
                markersize=3.5,
                linewidth=1.3,
                alpha=alpha,
            )
            if mode == "oe_cheby_fourier" and fit_min in (120, 240, 360):
                q_pos = [p["quant_pos_p95_m"] for p in pts]
                q_vel = [p["quant_vel_p95_mms"] for p in pts]
                ax_p.plot(
                    bits,
                    q_pos,
                    color="black",
                    linestyle="--",
                    linewidth=0.9,
                    alpha=0.7,
                    label="Quantized (delta_x=1cm)" if fit_min == 120 else None,
                )
                ax_v.plot(bits, q_vel, color="black", linestyle="--", linewidth=0.9, alpha=0.7)

    # Overlay Table 2 reference stars for 30h ELFO.
    for fit_min in (120, 240, 360):
        ref = IIYAMA_GAO_TABLE2_REF[("elfo_30h_lcrns", fit_min)]
        ax_p.scatter(
            [ref.bits],
            [ref.pos_p95_m],
            marker="*",
            s=140,
            color="gold",
            edgecolors="black",
            zorder=6,
            label="Iiyama & Gao Table 2" if fit_min == 120 else None,
        )
        ax_v.scatter(
            [ref.bits],
            [ref.vel_p95_mms],
            marker="*",
            s=140,
            color="gold",
            edgecolors="black",
            zorder=6,
        )

    for ax, tgt, title, ylab in (
        (ax_p, 3.0, "30 h ELFO (LCRNS): Position P95 vs. Message Size", "Position P95 (m)"),
        (ax_v, 0.25, "30 h ELFO (LCRNS): Velocity P95 vs. Message Size", "Velocity P95 (mm/s)"),
    ):
        ax.axvline(900, color="0.25", linestyle="--", linewidth=1.2, label="900-bit limit")
        ax.axhline(tgt, color="navy", linestyle=":", linewidth=1.2, label="LCRNS target")
        ax.set_yscale("log")
        ax.set_xlim(350, 1450)
        ax.set_xlabel("Broadcast Message Size (bits)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.25)

    ax_p.legend(fontsize=7.5, loc="upper right", ncol=2)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_all_orbits_grid(pareto_all: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    mode_colors = {
        "cheby_only": "#1f77b4",
        "oe_cheby": "#2ca02c",
        "oe_cheby_fourier": "#d62728",
    }
    mode_short = {"cheby_only": "Cheby", "oe_cheby": "OE+Cheby", "oe_cheby_fourier": "OE+Cheby+F"}

    for col_idx, orb_name in enumerate(_ORBIT_ORDER):
        pos_tgt, vel_tgt = IIYAMA_GAO_TARGETS[orb_name]
        ax_p = axes[0, col_idx]
        ax_v = axes[1, col_idx]
        for mode in _MODES:
            for fit_min in (120, 240, 360, 480):
                pts = pareto_all[orb_name][str(fit_min)][mode]
                bits = [p["primary_ig_bits"] for p in pts]
                pos = [p["unquant_pos_p95_m"] for p in pts]
                vel = [p["unquant_vel_p95_mms"] for p in pts]
                lbl = mode_short[mode] if (col_idx == 0 and fit_min == 240) else None
                ax_p.plot(bits, pos, color=mode_colors[mode], linewidth=1.1, alpha=0.65, label=lbl)
                ax_v.plot(bits, vel, color=mode_colors[mode], linewidth=1.1, alpha=0.65)

        for fit_min in (120, 240, 360):
            ref = IIYAMA_GAO_TABLE2_REF[(orb_name, fit_min)]
            ax_p.scatter(
                [ref.bits],
                [ref.pos_p95_m],
                marker="*",
                s=110,
                color="gold",
                edgecolors="black",
                zorder=6,
                label="Table 2 Ref" if (col_idx == 0 and fit_min == 120) else None,
            )
            ax_v.scatter(
                [ref.bits],
                [ref.vel_p95_mms],
                marker="*",
                s=110,
                color="gold",
                edgecolors="black",
                zorder=6,
            )

        ax_p.axvline(900, color="0.25", linestyle="--", linewidth=1.0)
        ax_v.axvline(900, color="0.25", linestyle="--", linewidth=1.0)
        ax_p.axhline(pos_tgt, color="navy", linestyle=":", linewidth=1.0)
        ax_v.axhline(vel_tgt, color="navy", linestyle=":", linewidth=1.0)
        ax_p.set_yscale("log")
        ax_v.set_yscale("log")
        ax_p.set_xlim(350, 1400)
        ax_v.set_xlim(350, 1400)
        ax_p.set_title(_ORBIT_LABELS[orb_name])
        ax_v.set_xlabel("Broadcast Size (bits)")
        if col_idx == 0:
            ax_p.set_ylabel("Position P95 (m)")
            ax_v.set_ylabel("Velocity P95 (mm/s)")
        ax_p.grid(True, which="both", alpha=0.25)
        ax_v.grid(True, which="both", alpha=0.25)

    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle(
        "Iiyama & Gao (2026) Baseline Replication Across 4 LunaNet Orbits (120-480 min)",
        fontsize=13,
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_bits_breakdown_360m(
    bd_oe_cheb: dict[str, Any],
    bd_reg: dict[str, Any],
    bd_unreg: dict[str, Any],
    out_path: Path,
) -> None:
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [2.2, 1.0]}, constrained_layout=True
    )

    p_reg = bd_reg["per_param"]
    p_unreg = bd_unreg["per_param"]
    idx = np.arange(len(p_reg))
    b_reg = [p["bits_ig_primary"] for p in p_reg]
    b_unreg = [p["bits_ig_primary"] for p in p_unreg]

    ax_l.bar(idx - 0.18, b_reg, width=0.36, color="#2ca02c", label="OE+Cheb+F (rcond=1e-6)")
    ax_l.bar(
        idx + 0.18,
        b_unreg,
        width=0.36,
        color="#d62728",
        alpha=0.65,
        label="OE+Cheb+F (rcond=None, collinear)",
    )
    ax_l.axvline(5.5, color="0.3", linestyle="--", linewidth=0.9)
    ax_l.text(2.5, max(b_unreg) + 1.0, "OE (6)", ha="center", fontsize=8.5)
    ax_l.text(
        29.0,
        max(b_unreg) + 1.0,
        "Chebyshev + Fourier per axis (x, y, z)",
        ha="center",
        fontsize=8.5,
    )
    ax_l.set_xlabel("Broadcast Parameter Index (0..53)")
    ax_l.set_ylabel("Bits per Parameter (Eq. 11)")
    ax_l.set_title("30 h ELFO (360 min, Order 13): Per-Parameter Bit Breakdown")
    ax_l.set_ylim(0, max(b_unreg) + 4)
    ax_l.grid(True, axis="y", alpha=0.25)
    ax_l.legend(fontsize=8.5, loc="upper right")

    labels = ["OE+Cheb\n(ord=13)", "OE+Cheb+F\n(rcond=1e-6)", "OE+Cheb+F\n(rcond=None)"]
    cats = ("ig_oe", "ig_cheb", "ig_fourier")
    cat_labels = {"ig_oe": "OE", "ig_cheb": "Chebyshev", "ig_fourier": "Fourier (cos/sin)"}
    cat_colors = {"ig_oe": "#4c72b0", "ig_cheb": "#55a868", "ig_fourier": "#c44e52"}

    bottoms = np.zeros(3, dtype=np.float64)
    configs = (bd_oe_cheb, bd_reg, bd_unreg)
    x_pos = np.arange(3)
    for cat in cats:
        vals = np.array([cfg["group_bits_ig"].get(cat, 0) for cfg in configs], dtype=np.float64)
        ax_r.bar(
            x_pos,
            vals,
            bottom=bottoms,
            width=0.52,
            color=cat_colors[cat],
            label=cat_labels[cat],
        )
        bottoms += vals

    for x_i, cfg in enumerate(configs):
        ax_r.text(
            x_i,
            bottoms[x_i] + 18,
            f"{cfg['primary_ig_bits']}b\n(off:{cfg['primary_offset_bits']}b)",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax_r.axhline(900, color="0.2", linestyle="--", linewidth=1.2, label="900-bit limit")
    ax_r.set_xticks(x_pos, labels, fontsize=8.5)
    ax_r.set_ylabel("Total Broadcast Size (bits)")
    ax_r.set_title("Group Budget & Collinearity Impact")
    ax_r.set_ylim(0, max(bottoms) + 140)
    ax_r.grid(True, axis="y", alpha=0.25)
    ax_r.legend(fontsize=8, loc="upper left")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    t_wall0 = time.perf_counter()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading 36-day GMAT R2026a SPKs and pre-sampling 1-Hz PA truth grids...")
    caches: dict[str, OrbitCache] = {}
    for orb_name in _ORBIT_ORDER:
        t0 = time.perf_counter()
        caches[orb_name] = _load_orbit_cache(IIYAMA_GAO_ORBITS[orb_name])
        dt = time.perf_counter() - t0
        c = caches[orb_name]
        print(
            f"  Loaded {orb_name:14s}: T_kep={c.t_kep_s / 3600.0:.4f} h, "
            f"1Hz_pts={len(c.r_pa_1hz):6d} ({dt:.2f} s)"
        )

    pareto_all: dict[str, Any] = {}
    best900_all: dict[str, Any] = {}
    for orb_name in _ORBIT_ORDER:
        t0 = time.perf_counter()
        p_orb, b_orb = _sweep_orbit(caches[orb_name])
        pareto_all[orb_name] = p_orb
        best900_all[orb_name] = b_orb
        dt_sweep = time.perf_counter() - t0
        print(f"  Swept {orb_name:14s} (5 durations x 3 modes x 27 orders, {dt_sweep:.2f} s)")

    print("\nRunning exact Table 2 comparison (12 configurations)...")
    table2_comp = _run_table2_comparison(caches)
    for key, row in table2_comp.items():
        print(
            f"  {key:20s} ({row['mode']:16s} ord={row['order']:2d}): "
            f"Pos={row['unquant_pos_p95_m']:.2e} vs {row['ref_pos_p95_m']:.2e} m "
            f"(q={row['quant_pos_p95_m']:.2e}), "
            f"Vel={row['unquant_vel_p95_mms']:.2e} vs {row['ref_vel_p95_mms']:.2e} mm/s, "
            f"Bits={row['primary_ig_bits']:3d} (off={row['primary_offset_bits']:3d}) "
            f"vs {row['ref_bits']:3d}"
        )

    print("\nRunning manuscript diagnostic checks (kappa=1 vs 2, rcond, 27.3d spread)...")
    c30 = caches["elfo_30h_lcrns"]
    kappa_diag = {
        "240m_ord18_kappa2": _eval_30arc_config(
            c30, 240, 18, "oe_cheby_fourier", fourier_harmonic=2, rcond=1e-6
        ),
        "240m_ord18_kappa1": _eval_30arc_config(
            c30, 240, 18, "oe_cheby_fourier", fourier_harmonic=1, rcond=1e-6
        ),
        "360m_ord13_kappa2": _eval_30arc_config(
            c30, 360, 13, "oe_cheby_fourier", fourier_harmonic=2, rcond=1e-6
        ),
        "360m_ord13_kappa1": _eval_30arc_config(
            c30, 360, 13, "oe_cheby_fourier", fourier_harmonic=1, rcond=1e-6
        ),
    }
    bd_oe_cheb = _eval_30arc_config(c30, 360, 13, "oe_cheby", rcond=1e-6)
    bd_reg = kappa_diag["360m_ord13_kappa2"]
    bd_unreg = _eval_30arc_config(
        c30, 360, 13, "oe_cheby_fourier", fourier_harmonic=2, rcond=None
    )
    spread_27d = _run_lunar_month_spread(caches)

    for cfg in (kappa_diag["240m_ord18_kappa2"], kappa_diag["240m_ord18_kappa1"]):
        cfg.pop("per_param", None)

    collinearity_diag = {
        "rcond_1e6": {k: v for k, v in bd_reg.items() if k != "per_param"},
        "rcond_none": {k: v for k, v in bd_unreg.items() if k != "per_param"},
    }
    kappa_summary = {
        k: {kk: vv for kk, vv in v.items() if kk != "per_param"} for k, v in kappa_diag.items()
    }

    fig1 = _OUT_DIR / "fig_ig_pareto_lcrns_30h.png"
    fig2 = _OUT_DIR / "fig_ig_pareto_all_orbits.png"
    fig3 = _OUT_DIR / "fig_ig_bits_breakdown_360m.png"
    _plot_lcrns_pareto(pareto_all["elfo_30h_lcrns"], fig1)
    _plot_all_orbits_grid(pareto_all, fig2)
    _plot_bits_breakdown_360m(bd_oe_cheb, bd_reg, bd_unreg, fig3)

    payload = {
        "metadata": {
            "source_spks": {k: str(v.spk_path) for k, v in caches.items()},
            "keplerian_periods_h": {k: float(v.t_kep_s / 3600.0) for k, v in caches.items()},
            "step_seconds": {k: int(v.step_s) for k, v in caches.items()},
            "n_arcs": _N_ARCS,
            "delta_x_m": _DELTA_X_M,
            "fit_durations_min": list(_FIT_DURATIONS_MIN),
            "orders": list(_ORDERS),
            "runtime_seconds": time.perf_counter() - t_wall0,
        },
        "table2_exact_comparison": table2_comp,
        "best_within_900_bits": best900_all,
        "pareto_curves": pareto_all,
        "diagnostics": {
            "kappa_comparison": kappa_summary,
            "collinearity_rcond_comparison": collinearity_diag,
            "bit_breakdown_360m_lcrns": {
                "oe_cheby_ord13": bd_oe_cheb,
                "oe_cheby_fourier_rcond1e6": bd_reg,
                "oe_cheby_fourier_rcond_none": bd_unreg,
            },
            "lunar_month_spread_27d": spread_27d,
        },
    }

    json_path = _OUT_DIR / "iiyama_gao_baseline.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    dt_total = time.perf_counter() - t_wall0
    print(f"\nDone in {dt_total:.2f} s. Wrote:\n  {json_path}\n  {fig1}\n  {fig2}\n  {fig3}")


if __name__ == "__main__":
    main()
