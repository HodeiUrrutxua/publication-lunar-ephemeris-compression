"""Phase 5E pre-manuscript validation: 27.32-day sidereal-month spread and SVD ``rcond`` sweep.

Verifies two potential reviewer questions for short-arc ``OE+Cart-Four-u`` ephemerides:
1. SVD pseudoinverse threshold ``rcond`` sensitivity across ``1e-7 .. 1e-3`` at 360 min on
   all three ELFO orbits (both 1-orbit and 27.32166-day sidereal-month 30-arc ensembles),
   evaluating PA position/velocity P95, condition numbers, and quantized fixed-length bits at
   both ``delta_pos = 0.01 m`` and ``0.02 m`` against the ``<= 900 b`` LNIS target.
2. Full 27.32166-day sidereal-month validation across ``240 / 360 / 480 min`` on all four
   Table-1 LunaNet orbits (6 h Polar, 12 h LNSS, 24 h LCNS, 30 h LCRNS), comparing
   ``Iiyama & Gao (2026)`` against equal-parameter and LNIS-budget ``OE+Cart-Four-u``.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_lunanet_methods import (  # noqa: E402
    OrbitTruthCache,
    _eval_models_in_pa,
    _load_orbit_truth,
    _quantize_encode_decode_models,
    _sample_mci_states,
)
from study_refinements_nrho_shortarc import _eval_cart_models_in_pa  # noqa: E402

from ephem_comp.fitting.cartesian_modulated import (  # noqa: E402
    fit_cartesian_modulated,
    quantize_evaluate_cartesian_modulated_ensemble,
)
from ephem_comp.fitting.iiyama_gao import (  # noqa: E402
    IiyamaGaoEphemerisModel,
    IiyamaGaoMode,
    chebyshev_lobatto_epochs,
    fit_iiyama_gao,
)
from ephem_comp.truth.lunar_frames import (  # noqa: E402
    GRGM900C_MU_M3S2,
    transform_mci_to_pa,
    transform_mci_to_pai,
)
from ephem_comp.truth.spice_loader import spice_kernels  # noqa: E402

_N_ARCS = 30
_LUNAR_SIDEREAL_DAYS = 27.321661
_RCOND_VALUES: tuple[float, ...] = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
_ELFO_ORBITS: tuple[str, ...] = ("elfo_12h_lnss", "elfo_24h_lcns", "elfo_30h_lcrns")
_TABLE1_ORBITS: tuple[str, ...] = ("polar_6h", "elfo_12h_lnss", "elfo_24h_lcns", "elfo_30h_lcrns")
_ORBIT_LABELS: dict[str, str] = {
    "polar_6h": "6 h Polar",
    "elfo_12h_lnss": "12 h LNSS",
    "elfo_24h_lcns": "24 h LCNS",
    "elfo_30h_lcrns": "30 h LCRNS",
}
# Strongest Iiyama & Gao (2026) order fitting strictly within <= 900 fixed bits
# over the full 27.32-day sidereal month at dx = 0.02 m (aligns with or exceeds Table I).
_IG_BASELINE_SPECS: dict[str, tuple[IiyamaGaoMode, int]] = {
    "polar_6h": ("oe_cheby", 21),
    "elfo_12h_lnss": ("oe_cheby_fourier", 13),
    "elfo_24h_lcns": ("oe_cheby_fourier", 13),
    "elfo_30h_lcrns": ("oe_cheby_fourier", 15),
}
_OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "lunanet"


def _build_windows(
    cache: OrbitTruthCache,
    fit_min: int,
    *,
    sidereal: bool,
) -> list[tuple[int, int]]:
    """Build 30 start/end minute windows over 1 orbit or 1 lunar sidereal month."""
    t_kep_s = 2.0 * math.pi * math.sqrt(((cache.orbit.a_km * 1_000.0) ** 3) / GRGM900C_MU_M3S2)
    step_1orb_m = max(1, int(round(t_kep_s / (30.0 * 60.0))))
    if not sidereal:
        wins = [(i * step_1orb_m, i * step_1orb_m + fit_min) for i in range(_N_ARCS)]
    else:
        n_orbs = max(1, int(round(_LUNAR_SIDEREAL_DAYS * 86_400.0 / t_kep_s)))
        t_kep_m = t_kep_s / 60.0
        wins = []
        for i in range(_N_ARCS):
            start_m = int(round(((i * n_orbs) // _N_ARCS) * t_kep_m + i * step_1orb_m))
            wins.append((start_m, start_m + fit_min))
    max_end = max(w1 for _, w1 in wins)
    if max_end >= len(cache.t_grid_1m):
        raise ValueError(
            f"Window end {max_end} min exceeds cached truth {len(cache.t_grid_1m) - 1} min."
        )
    return wins


def _sample_arc_inputs(
    cache: OrbitTruthCache,
    windows: list[tuple[int, int]],
    fit_min: int,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    list[np.ndarray],
]:
    """Sample Chebyshev-Lobatto PA fit trajectories and PAI midpoints for an arc ensemble."""
    arc_inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    sens_ts: list[np.ndarray] = []
    n_samp = min(fit_min, 1_440)
    with spice_kernels(extra_kernels=[cache.spk_path]):
        for w0, w1 in windows:
            ts, te = float(cache.t_grid_1m[w0]), float(cache.t_grid_1m[w1])
            tm = 0.5 * (ts + te)
            t_fit = chebyshev_lobatto_epochs(ts, te, n_samp)
            rm_f, vm_f = _sample_mci_states(cache.orbit.naif_id, t_fit)
            rp_f, vp_f = transform_mci_to_pa(t_fit, rm_f, vm_f)
            rm_m, vm_m = _sample_mci_states(cache.orbit.naif_id, np.array([tm]))
            rpai_m, vpai_m = transform_mci_to_pai(np.array([tm]), rm_m, vm_m)
            arc_inputs.append((t_fit, rp_f, vp_f, rpai_m[0], vpai_m[0]))
            sens_ts.append(t_fit[:: max(1, len(t_fit) // 120)])
    return arc_inputs, sens_ts


def _eval_ig_row(
    cache: OrbitTruthCache,
    windows: list[tuple[int, int]],
    arc_inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    sens_ts: list[np.ndarray],
    *,
    ig_mode: IiyamaGaoMode,
    ig_order: int,
    dx_values: tuple[float, ...],
    rcond: float = 1e-5,
) -> dict[str, Any]:
    """Fit IG baseline once and evaluate quantized performance across delta_pos values."""
    ig_mods: list[IiyamaGaoEphemerisModel] = [
        fit_iiyama_gao(
            t_f,
            rp_f,
            mode=ig_mode,
            cheby_order=ig_order,
            r_pai_mid_m=rpai_m,
            v_pai_mid_mps=vpai_m,
            rcond=rcond,
        )
        for t_f, rp_f, _, rpai_m, vpai_m in arc_inputs
    ]
    up, uv, _, _ = _eval_models_in_pa(cache, ig_mods, windows, is_pa_native=True)  # type: ignore[arg-type]
    quant_by_dx: dict[str, dict[str, Any]] = {}
    for dx in dx_values:
        dec_ig, ig_b, off_b, rice_b, _ = _quantize_encode_decode_models(
            ig_mods,  # type: ignore[arg-type]
            sens_ts,
            delta_pos_m=dx,
            include_frequencies=True,
            use_physical_bounds=True,
        )
        qp, qv, _, _ = _eval_models_in_pa(cache, dec_ig, windows, is_pa_native=True)
        quant_by_dx[f"{dx:.2f}"] = {
            "quant_pos_p95_m": qp,
            "quant_vel_p95_mms": qv,
            "ig_bits": ig_b,
            "offset_bits": off_b,
            "rice_bits": rice_b,
        }
    return {
        "scheme": f"IG ({ig_mode} o={ig_order})",
        "rcond": rcond,
        "n_params": ig_mods[0].total_parameters(),
        "eval_ops": ig_mods[0].eval_ops_count()["total"],
        "max_cond": max(m.condition_number for m in ig_mods),
        "unquant_pos_p95_m": up,
        "unquant_vel_p95_mms": uv,
        "quant_by_dx": quant_by_dx,
    }


def _eval_oecart_row(
    cache: OrbitTruthCache,
    windows: list[tuple[int, int]],
    arc_inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    sens_ts: list[np.ndarray],
    *,
    label: str,
    poly_order: int,
    harmonics: list[int],
    amp_order: int,
    rcond: float,
    dx_values: tuple[float, ...],
) -> dict[str, Any]:
    """Fit OE+Cart-Four-u once and evaluate quantized performance across delta_pos values."""
    c_mods = [
        fit_cartesian_modulated(
            t_f,
            rp_f,
            carrier_mode="oe_u",
            poly_order=poly_order,
            harmonics=harmonics,
            amp_order=amp_order,
            r_pai_mid_m=rpai_m,
            v_pai_mid_mps=vpai_m,
            v_pa_mps=vp_f,
            rcond=rcond,
        )
        for t_f, rp_f, vp_f, rpai_m, vpai_m in arc_inputs
    ]
    up, uv = _eval_cart_models_in_pa(cache, c_mods, windows)
    quant_by_dx: dict[str, dict[str, Any]] = {}
    for dx in dx_values:
        dec_c, ig_b, off_b, _ = quantize_evaluate_cartesian_modulated_ensemble(
            c_mods, sens_ts, delta_pos_m=dx
        )
        qp, qv = _eval_cart_models_in_pa(cache, dec_c, windows)
        quant_by_dx[f"{dx:.2f}"] = {
            "quant_pos_p95_m": qp,
            "quant_vel_p95_mms": qv,
            "ig_bits": ig_b,
            "offset_bits": off_b,
        }
    return {
        "scheme": label,
        "poly_order": poly_order,
        "harmonics": harmonics,
        "amp_order": amp_order,
        "rcond": rcond,
        "n_params": c_mods[0].total_parameters(True),
        "eval_ops": c_mods[0].eval_ops_count()["total"],
        "max_cond": max(m.condition_number for m in c_mods),
        "unquant_pos_p95_m": up,
        "unquant_vel_p95_mms": uv,
        "quant_by_dx": quant_by_dx,
    }


def _oecart_configs_for_orbit(orb_name: str, ig_order: int) -> list[dict[str, Any]]:
    """Return canonical equal-P and LNIS-budget OE+Cart-Four-u configs for an orbit."""
    if orb_name == "polar_6h":
        # IG-Cheb (o=21) has P = 6 + 3*(21+1) = 72; p=15, K={1,2,3}, mA=0 also has P=72.
        p_match = ig_order - 6
        n_match = 6 + 3 * (p_match + 1 + 6)
        p_lnis = p_match - 2
        n_lnis = 6 + 3 * (p_lnis + 1 + 6)
        return [
            {
                "key": "equal_p",
                "label": f"OE+Cart-Four-u (p={p_match} k=[1,2,3] mA=0, P={n_match})",
                "poly_order": p_match,
                "harmonics": [1, 2, 3],
                "amp_order": 0,
            },
            {
                "key": "lnis_budget",
                "label": f"OE+Cart-Four-u (p={p_lnis} k=[1,2,3] mA=0, P={n_lnis})",
                "poly_order": p_lnis,
                "harmonics": [1, 2, 3],
                "amp_order": 0,
            },
        ]
    p_match = ig_order - 4
    # Highest polynomial degree fitting strictly within <= 900 fixed bits at 360 min (dx=0.02 m)
    p_lnis_6h = {"elfo_12h_lnss": 8, "elfo_24h_lcns": 7, "elfo_30h_lcrns": 8}[orb_name]
    # Compact degree for 480-min (8 h) arcs within/near <= 900 fixed bits (dx=0.02 m)
    p_lnis_8h = {"elfo_12h_lnss": 6, "elfo_24h_lcns": 6, "elfo_30h_lcrns": 7}[orb_name]
    n_match = 6 + 3 * (p_match + 1 + 6)
    n_lnis_6h = 6 + 3 * (p_lnis_6h + 1 + 6)
    n_lnis_8h = 6 + 3 * (p_lnis_8h + 1 + 6)
    return [
        {
            "key": "equal_p",
            "label": f"OE+Cart-Four-u (p={p_match} k=[1,2,3] mA=0, P={n_match})",
            "poly_order": p_match,
            "harmonics": [1, 2, 3],
            "amp_order": 0,
        },
        {
            "key": "lnis_6h",
            "label": f"OE+Cart-Four-u (p={p_lnis_6h} k=[1,2,3] mA=0, P={n_lnis_6h})",
            "poly_order": p_lnis_6h,
            "harmonics": [1, 2, 3],
            "amp_order": 0,
        },
        {
            "key": "lnis_8h",
            "label": f"OE+Cart-Four-u (p={p_lnis_8h} k=[1,2,3] mA=0, P={n_lnis_8h})",
            "poly_order": p_lnis_8h,
            "harmonics": [1, 2, 3],
            "amp_order": 0,
        },
    ]


def _run_experiment_1_rcond_and_spread(
    caches: dict[str, OrbitTruthCache],
    sample_cache: dict[tuple[str, str, int], tuple[list[tuple[int, int]], Any, Any]],
) -> dict[str, Any]:
    """Experiment 1: rcond sweep (1e-7..1e-3) on 360-min ELFOs (1-orbit vs 27.32 d)."""
    out: dict[str, Any] = {}
    fit_min = 360
    for orb_name in _ELFO_ORBITS:
        c = caches[orb_name]
        ig_mode, ig_ord = _IG_BASELINE_SPECS[orb_name]
        cfgs = _oecart_configs_for_orbit(orb_name, ig_ord)
        orb_out: dict[str, Any] = {}

        for spread_key, is_sidereal, dx_vals in (
            ("one_orbit", False, (0.01,)),
            ("sidereal_27d", True, (0.01, 0.02)),
        ):
            wins = _build_windows(c, fit_min, sidereal=is_sidereal)
            arc_inputs, sens_ts = _sample_arc_inputs(c, wins, fit_min)
            sample_cache[(orb_name, spread_key, fit_min)] = (wins, arc_inputs, sens_ts)

            ig_row = _eval_ig_row(
                c,
                wins,
                arc_inputs,
                sens_ts,
                ig_mode=ig_mode,
                ig_order=ig_ord,
                dx_values=dx_vals,
            )
            rcond_sweeps: dict[str, list[dict[str, Any]]] = {cfg["key"]: [] for cfg in cfgs}
            for cfg in cfgs:
                for rc in _RCOND_VALUES:
                    row = _eval_oecart_row(
                        c,
                        wins,
                        arc_inputs,
                        sens_ts,
                        label=cfg["label"],
                        poly_order=cfg["poly_order"],
                        harmonics=cfg["harmonics"],
                        amp_order=cfg["amp_order"],
                        rcond=rc,
                        dx_values=dx_vals,
                    )
                    rcond_sweeps[cfg["key"]].append(row)

            orb_out[spread_key] = {
                "window_span_days": float((wins[-1][1] - wins[0][0]) / 1_440.0),
                "ig_baseline": ig_row,
                "rcond_sweeps": rcond_sweeps,
            }
        out[orb_name] = orb_out
    return out


def _run_experiment_2_sidereal_suite(
    caches: dict[str, OrbitTruthCache],
    sample_cache: dict[tuple[str, str, int], tuple[list[tuple[int, int]], Any, Any]],
) -> dict[str, Any]:
    """Experiment 2: 27.32-day sidereal-month validation at 240/360/480 min across all 4 orbits."""
    out: dict[str, Any] = {}
    dx_vals = (0.01, 0.02)
    rcond_fixed = 1e-5
    for orb_name in _TABLE1_ORBITS:
        c = caches[orb_name]
        ig_mode, ig_ord = _IG_BASELINE_SPECS[orb_name]
        cfgs = _oecart_configs_for_orbit(orb_name, ig_ord)
        orb_out: dict[str, Any] = {}
        for fit_min in (240, 360, 480):
            cache_key = (orb_name, "sidereal_27d", fit_min)
            if cache_key in sample_cache:
                wins, arc_inputs, sens_ts = sample_cache[cache_key]
            else:
                wins = _build_windows(c, fit_min, sidereal=True)
                arc_inputs, sens_ts = _sample_arc_inputs(c, wins, fit_min)

            ig_row = _eval_ig_row(
                c,
                wins,
                arc_inputs,
                sens_ts,
                ig_mode=ig_mode,
                ig_order=ig_ord,
                dx_values=dx_vals,
            )
            cart_rows = [
                _eval_oecart_row(
                    c,
                    wins,
                    arc_inputs,
                    sens_ts,
                    label=cfg["label"],
                    poly_order=cfg["poly_order"],
                    harmonics=cfg["harmonics"],
                    amp_order=cfg["amp_order"],
                    rcond=rcond_fixed,
                    dx_values=dx_vals,
                )
                for cfg in cfgs
            ]
            # Also evaluate pure Cart-Mod-E (negative PoC without nominal OE) on the same
            # 27.32-day 360-min ELFO ensembles so Fig. 2(a) is 100% consistent.
            cart_no_oe_row: dict[str, Any] | None = None
            if orb_name in _ELFO_ORBITS and fit_min == 360:
                c_no_oe_mods = [
                    fit_cartesian_modulated(
                        t_f,
                        rp_f,
                        carrier_mode="eccentric",
                        poly_order=10,
                        harmonics=[1, 2],
                        amp_order=1,
                        v_pa_mps=vp_f,
                        rcond=1e-6,
                    )
                    for t_f, rp_f, vp_f, _, _ in arc_inputs
                ]
                up_n, uv_n = _eval_cart_models_in_pa(c, c_no_oe_mods, wins)
                dec_n, ig_b_n, off_b_n, _ = quantize_evaluate_cartesian_modulated_ensemble(
                    c_no_oe_mods, sens_ts, delta_pos_m=0.5
                )
                qp_n, qv_n = _eval_cart_models_in_pa(c, dec_n, wins)
                cart_no_oe_row = {
                    "scheme": "Cart-Mod-E (no OE, p=10 k=[1,2] mA=1, P=61)",
                    "n_params": c_no_oe_mods[0].total_parameters(),
                    "eval_ops": c_no_oe_mods[0].eval_ops_count()["total"],
                    "unquant_pos_p95_m": up_n,
                    "unquant_vel_p95_mms": uv_n,
                    "quant_pos_p95_m": qp_n,
                    "quant_vel_p95_mms": qv_n,
                    "ig_bits": ig_b_n,
                    "offset_bits": off_b_n,
                }
            orb_out[f"{fit_min}min"] = {
                "window_span_days": float((wins[-1][1] - wins[0][0]) / 1_440.0),
                "ig_baseline": ig_row,
                "oecart_variants": cart_rows,
                **({"cart_mod_e_no_oe": cart_no_oe_row} if cart_no_oe_row is not None else {}),
            }
        out[orb_name] = orb_out
    return out


def _plot_validation_figure(
    exp1: dict[str, Any],
    exp2: dict[str, Any],
    out_path: Path,
) -> None:
    """Create 2x2 summary figure for SVD rcond sensitivity and 27.32 d sidereal validation."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    colors = {
        "polar_6h": "#7b2cbf",
        "elfo_12h_lnss": "#1f77b4",
        "elfo_24h_lcns": "#ff7f0e",
        "elfo_30h_lcrns": "#2ca02c",
    }

    ax_pos, ax_vel = axes[0, 0], axes[0, 1]
    ax_bits, ax_dur = axes[1, 0], axes[1, 1]

    # Panels A & B: PA Pos P95 and Vel P95 vs rcond (360 min, equal-P, 1-orbit vs 27.32 d).
    for orb_name in _ELFO_ORBITS:
        col = colors[orb_name]
        lbl = _ORBIT_LABELS[orb_name]
        rows_1o = exp1[orb_name]["one_orbit"]["rcond_sweeps"]["equal_p"]
        rows_27 = exp1[orb_name]["sidereal_27d"]["rcond_sweeps"]["equal_p"]
        ig_27 = exp1[orb_name]["sidereal_27d"]["ig_baseline"]["quant_by_dx"]["0.01"]

        rc_vals = [r["rcond"] for r in rows_27]
        p_1o = [r["quant_by_dx"]["0.01"]["quant_pos_p95_m"] for r in rows_1o]
        p_27 = [r["quant_by_dx"]["0.01"]["quant_pos_p95_m"] for r in rows_27]
        v_1o = [r["quant_by_dx"]["0.01"]["quant_vel_p95_mms"] for r in rows_1o]
        v_27 = [r["quant_by_dx"]["0.01"]["quant_vel_p95_mms"] for r in rows_27]

        ax_pos.loglog(rc_vals, p_27, "o-", color=col, lw=2.0, label=f"{lbl} (27.3 d)")
        ax_pos.loglog(rc_vals, p_1o, "s--", color=col, lw=1.2, alpha=0.65, label=f"{lbl} (1-orb)")
        ax_pos.axhline(ig_27["quant_pos_p95_m"], color=col, ls=":", lw=1.3, alpha=0.8)

        ax_vel.loglog(rc_vals, v_27, "o-", color=col, lw=2.0, label=f"{lbl} (27.3 d)")
        ax_vel.loglog(rc_vals, v_1o, "s--", color=col, lw=1.2, alpha=0.65)
        ax_vel.axhline(ig_27["quant_vel_p95_mms"], color=col, ls=":", lw=1.3, alpha=0.8)

    ax_pos.axvline(1e-5, color="#333333", ls="-.", lw=1.2, alpha=0.75)
    ax_vel.axvline(1e-5, color="#333333", ls="-.", lw=1.2, alpha=0.75)
    ax_pos.set_title("A. 360 min Equal-P Pos P95 vs rcond (dotted = IG 27.3 d)")
    ax_pos.set_xlabel("SVD rcond threshold")
    ax_pos.set_ylabel("Quantized PA Pos P95 [m] (dx=0.01 m)")
    ax_pos.grid(True, which="both", ls=":", alpha=0.5)
    ax_pos.legend(fontsize=7.5, ncol=2, loc="best")

    ax_vel.set_title("B. 360 min Equal-P Vel P95 vs rcond (dotted = IG 27.3 d)")
    ax_vel.set_xlabel("SVD rcond threshold")
    ax_vel.set_ylabel("Quantized PA Vel P95 [mm/s] (dx=0.01 m)")
    ax_vel.grid(True, which="both", ls=":", alpha=0.5)

    # Panel C: Quantized fixed-length bits vs rcond for LNIS-budget variant (dx=0.01 vs 0.02 m).
    for orb_name in _ELFO_ORBITS:
        col = colors[orb_name]
        lbl = _ORBIT_LABELS[orb_name]
        rows_27 = exp1[orb_name]["sidereal_27d"]["rcond_sweeps"]["lnis_6h"]
        rc_vals = [r["rcond"] for r in rows_27]
        b_01 = [r["quant_by_dx"]["0.01"]["ig_bits"] for r in rows_27]
        b_02 = [r["quant_by_dx"]["0.02"]["ig_bits"] for r in rows_27]
        ax_bits.semilogx(rc_vals, b_01, "o-", color=col, lw=1.8, label=f"{lbl} dx=0.01 m")
        ax_bits.semilogx(
            rc_vals, b_02, "^--", color=col, lw=1.5, alpha=0.8, label=f"{lbl} dx=0.02 m"
        )

    ax_bits.axhline(900, color="#c1121f", ls="--", lw=1.6, label="LNIS 900-bit limit")
    ax_bits.axvline(1e-5, color="#333333", ls="-.", lw=1.2, alpha=0.75)
    ax_bits.set_title("C. 27.3 d Fixed Bits vs rcond (LNIS-budget OE+Cart-Four-u)")
    ax_bits.set_xlabel("SVD rcond threshold")
    ax_bits.set_ylabel("Quantized Fixed-Length Bits (IG layout)")
    ax_bits.grid(True, which="both", ls=":", alpha=0.5)
    ax_bits.legend(fontsize=7.3, ncol=2, loc="best")

    # Panel D: 27.3 d sidereal-month Pos P95 across 240/360/480 min (IG vs OE+Cart Equal-P).
    durs = [240, 360, 480]
    for orb_name in _TABLE1_ORBITS:
        col = colors[orb_name]
        lbl = _ORBIT_LABELS[orb_name]
        ig_p = [
            exp2[orb_name][f"{d}min"]["ig_baseline"]["quant_by_dx"]["0.01"]["quant_pos_p95_m"]
            for d in durs
        ]
        cart_p = [
            exp2[orb_name][f"{d}min"]["oecart_variants"][0]["quant_by_dx"]["0.01"][
                "quant_pos_p95_m"
            ]
            for d in durs
        ]
        ax_dur.semilogy(durs, ig_p, "s--", color=col, lw=1.4, alpha=0.75, label=f"{lbl} IG")
        ax_dur.semilogy(durs, cart_p, "o-", color=col, lw=2.0, label=f"{lbl} OE+Cart")

    ax_dur.set_title(
        "D. 27.3 d Sidereal Month: IG vs Equal-P OE+Cart-Four-u (rcond=1e-5, dx=0.01 m)"
    )
    ax_dur.set_xlabel("Arc duration [min]")
    ax_dur.set_xticks(durs)
    ax_dur.set_ylabel("Quantized PA Pos P95 [m]")
    ax_dur.grid(True, which="both", ls=":", alpha=0.5)
    ax_dur.legend(fontsize=7.0, ncol=2, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    t0_all = time.perf_counter()
    print("=== Phase 5E Validation: 27.32-day Sidereal Month & SVD rcond Sensitivity ===")
    caches: dict[str, OrbitTruthCache] = {}
    for orb_name in _TABLE1_ORBITS:
        caches[orb_name] = _load_orbit_truth(orb_name, n_days=35)

    sample_cache: dict[tuple[str, str, int], tuple[list[tuple[int, int]], Any, Any]] = {}
    exp1 = _run_experiment_1_rcond_and_spread(caches, sample_cache)
    exp2 = _run_experiment_2_sidereal_suite(caches, sample_cache)

    print("\n--- Experiment 1 (360 min ELFOs, Equal-P & LNIS-budget vs rcond) ---")
    for orb_name in _ELFO_ORBITS:
        for sp_key in ("one_orbit", "sidereal_27d"):
            sp = exp1[orb_name][sp_key]
            ig = sp["ig_baseline"]
            ig_01 = ig["quant_by_dx"]["0.01"]
            print(
                f"[{orb_name} | {sp_key} | span={sp['window_span_days']:.2f}d] "
                f"IG o={_IG_BASELINE_SPECS[orb_name][1]} P={ig['n_params']}: "
                f"pos={ig_01['quant_pos_p95_m']:.4f} m, vel={ig_01['quant_vel_p95_mms']:.4f} mm/s, "
                f"bits={ig_01['ig_bits']}"
            )
            if "0.02" in ig["quant_by_dx"]:
                ig_02 = ig["quant_by_dx"]["0.02"]
                print(
                    f"   IG dx=0.02: pos={ig_02['quant_pos_p95_m']:.4f} m, "
                    f"vel={ig_02['quant_vel_p95_mms']:.4f} mm/s, bits={ig_02['ig_bits']}"
                )
            for variant in ("equal_p", "lnis_6h", "lnis_8h"):
                for row in sp["rcond_sweeps"][variant]:
                    q01 = row["quant_by_dx"]["0.01"]
                    line = (
                        f"   {variant:11s} rcond={row['rcond']:.0e} cond={row['max_cond']:.1e} "
                        f"P={row['n_params']}: "
                        f"dx=0.01 -> pos={q01['quant_pos_p95_m']:.4f} m, "
                        f"vel={q01['quant_vel_p95_mms']:.4f} mm/s, bits={q01['ig_bits']}"
                    )
                    if "0.02" in row["quant_by_dx"]:
                        q02 = row["quant_by_dx"]["0.02"]
                        line += (
                            f" | dx=0.02 -> pos={q02['quant_pos_p95_m']:.4f} m, "
                            f"vel={q02['quant_vel_p95_mms']:.4f} mm/s, bits={q02['ig_bits']}"
                        )
                    print(line)

    print("\n--- Experiment 2 (27.32 d Sidereal Month across 240/360/480 min, rcond=1e-5) ---")
    for orb_name in _TABLE1_ORBITS:
        for fit_min in (240, 360, 480):
            blk = exp2[orb_name][f"{fit_min}min"]
            ig = blk["ig_baseline"]
            ig01 = ig["quant_by_dx"]["0.01"]
            ig02 = ig["quant_by_dx"]["0.02"]
            print(
                f"[{orb_name} {fit_min}m] IG P={ig['n_params']}: "
                f"0.01->({ig01['quant_pos_p95_m']:.4f}m, {ig01['quant_vel_p95_mms']:.3f}mm/s, "
                f"{ig01['ig_bits']}b) | "
                f"0.02->({ig02['quant_pos_p95_m']:.4f}m, {ig02['ig_bits']}b)"
            )
            for row in blk["oecart_variants"]:
                q01 = row["quant_by_dx"]["0.01"]
                q02 = row["quant_by_dx"]["0.02"]
                ratio = ig01["quant_pos_p95_m"] / max(q01["quant_pos_p95_m"], 1e-12)
                print(
                    f"   {row['scheme']} cond={row['max_cond']:.1e}: "
                    f"0.01->({q01['quant_pos_p95_m']:.4f}m, {q01['quant_vel_p95_mms']:.3f}mm/s, "
                    f"{q01['ig_bits']}b, {ratio:.2f}x) | "
                    f"0.02->({q02['quant_pos_p95_m']:.4f}m, {q02['quant_vel_p95_mms']:.3f}mm/s, "
                    f"{q02['ig_bits']}b)"
                )

    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = _OUT_DIR / "shortarc_sidereal_rcond_validation.json"
    fig_path = _OUT_DIR / "fig_5e_shortarc_sidereal_rcond.png"
    payload = {
        "experiment_1_rcond_and_spread": exp1,
        "experiment_2_sidereal_suite": exp2,
        "elapsed_s": time.perf_counter() - t0_all,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_validation_figure(exp1, exp2, fig_path)
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved Figure: {fig_path}")
    print(f"Total elapsed: {time.perf_counter() - t0_all:.1f} s")


if __name__ == "__main__":
    main()
