"""Phase 5D study: refinements, Gateway 9:2 NRHO, and short-arc Cartesian modulated PoC.

Addresses four targeted research questions after Phase 5C:
1. Fair loose-delta_x & matched-error intermediate-arc comparison (PW-IG vs Eq-Mod).
2. Refined out-of-arc ELFO extrapolation using properly fitted K=12/K=14 models and degree ablation.
3. Exploratory Gateway-class 9:2 L2 Southern NRHO benchmark (short arcs + multi-rev arcs).
4. Ad-hoc short-arc Cartesian Chebyshev-modulated Fourier PoC (240/360/480 min vs IG <= 900 b).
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
import spiceypy

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from compare_lunanet_methods import (  # noqa: E402
    OrbitTruthCache,
    _eval_models_in_pa,
    _fit_anomaly_modulated_window,
    _fit_pw_cart_cheb_window,
    _fit_pw_ig_window,
    _fit_time_modulated_window,
    _quantize_encode_decode_models,
    _sample_mci_states,
    fit_quantize_zyz_ensemble,
)

from ephem_comp.fitting.anomaly_modulated import fit_equinoctial_anomaly_modulated  # noqa: E402
from ephem_comp.fitting.baselines import (  # noqa: E402
    extract_equinoctial_frequency_catalog,
    fit_cartesian_chebyshev,
    fit_equinoctial_with_frequencies,
)
from ephem_comp.fitting.cartesian_modulated import (  # noqa: E402
    CartesianCarrierMode,
    CartesianModulatedEphemerisModel,
    fit_cartesian_modulated,
    quantize_evaluate_cartesian_modulated_ensemble,
)
from ephem_comp.fitting.iiyama_gao import (  # noqa: E402
    IiyamaGaoEphemerisModel,
    IiyamaGaoMode,
    chebyshev_lobatto_epochs,
    fit_iiyama_gao,
)
from ephem_comp.quantization.parameters import canonicalize_equinoctial_model  # noqa: E402
from ephem_comp.truth.gmat_runner import (  # noqa: E402
    ALL_LUNAR_ORBITS,
    DEFAULT_GMAT_OUT_DIR,
)
from ephem_comp.truth.lunar_frames import (  # noqa: E402
    GRGM900C_MU_M3S2,
    cartesian_to_keplerian,
    get_spk_coverage_et,
    sample_satellite_spk,
    transform_mci_to_pa,
    transform_mci_to_pai,
)
from ephem_comp.truth.spice_loader import spice_kernels  # noqa: E402

_OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "lunanet"
_TABLE1_ORBITS = ("polar_6h", "elfo_12h_lnss", "elfo_24h_lcns", "elfo_30h_lcrns")


def _load_any_orbit_truth(orb_name: str, n_days: int = 35) -> OrbitTruthCache:
    """Load and cache 1-minute MCI/PA state arrays for any orbit in ``ALL_LUNAR_ORBITS``."""
    orbit = ALL_LUNAR_ORBITS[orb_name]
    spk_path = DEFAULT_GMAT_OUT_DIR / f"{orb_name}.bsp"
    if not spk_path.exists():
        raise FileNotFoundError(f"Missing GMAT SPK: {spk_path}")

    cov0, cov1 = get_spk_coverage_et(spk_path, orbit.naif_id)
    n_min = n_days * 1_440
    t_grid = cov0 + np.arange(n_min + 1, dtype=np.float64) * 60.0
    if t_grid[-1] > cov1:
        raise ValueError(f"{orb_name} SPK coverage shorter than {n_days} days.")

    tr_mci = sample_satellite_spk(spk_path, orbit.naif_id, t_grid, frame="MCI")
    r_mci = tr_mci.positions_m
    v_mci = tr_mci.velocities_mps

    with spice_kernels():
        xform = np.array([spiceypy.sxform("J2000", "MOON_PA", float(et)) for et in t_grid])
    st_mci = np.column_stack([r_mci, v_mci])
    st_pa = np.einsum("nij,nj->ni", xform, st_mci)
    return OrbitTruthCache(
        orbit=orbit,
        spk_path=spk_path,
        t0=float(cov0),
        t_grid_1m=t_grid,
        r_mci_1m=r_mci,
        v_mci_1m=v_mci,
        r_pa_1m=st_pa[:, :3],
        v_pa_1m=st_pa[:, 3:6],
        sxform_mci_to_pa=xform,
    )


def _best_compliant(rows: list[dict[str, Any]], *, lnis: bool = True) -> dict[str, Any] | None:
    if lnis:
        cand = [
            r
            for r in rows
            if r["quant_pos_p95_m"] <= 40.0 and r["quant_vel_p95_mms"] <= 10.0
        ]
    else:
        cand = [r for r in rows if r["quant_pos_p95_m"] <= 40.0]
    if not cand:
        return None
    return min(cand, key=lambda r: r["ig_bits_per_arc"])


def _run_part_a_loose_dx(caches: dict[str, OrbitTruthCache]) -> dict[str, Any]:
    """Part A: Equal-error & loose-delta_x sweep on PW-IG vs Eq-Mod across all 4 Table-1 orbits."""
    specs = [
        ("polar_6h", 7.0, (0, 7 * 1440), [(s * 7 * 1440, (s + 1) * 7 * 1440) for s in range(1, 5)]),
        (
            "elfo_12h_lnss",
            5.0,
            (0, 5 * 1440),
            [(s * 5 * 1440, (s + 1) * 5 * 1440) for s in range(1, 6)],
        ),
        (
            "elfo_24h_lcns",
            5.0,
            (0, 5 * 1440),
            [(s * 5 * 1440, (s + 1) * 5 * 1440) for s in range(1, 6)],
        ),
        (
            "elfo_30h_lcrns",
            7.0,
            (0, 7 * 1440),
            [(s * 7 * 1440, (s + 1) * 7 * 1440) for s in range(1, 5)],
        ),
    ]
    out: dict[str, Any] = {}
    for orb_name, dur_days, cat_w, wins in specs:
        c = caches[orb_name]
        pw_rows: list[dict[str, Any]] = []
        seg_ords: list[tuple[float, tuple[int, ...]]] = (
            [(6.0, (10, 12)), (8.0, (12, 14))]
            if dur_days == 7.0 and orb_name == "polar_6h"
            else (
                [(6.0, (8, 10)), (8.0, (10, 12))]
                if orb_name == "elfo_30h_lcrns"
                else [(6.0, (10, 12)), (8.0, (12, 14)), (10.0, (14,))]
            )
        )
        for seg_h, ords in seg_ords:
            for ord_ in ords:
                for dx in (0.1, 0.5, 2.0, 5.0, 10.0):
                    r = _fit_pw_ig_window(c, wins, seg_h, ord_, dx)
                    r["arc_days"] = dur_days
                    r["ig_bpd"] = r["ig_bits_per_arc"] / dur_days
                    r["off_bpd"] = r["offset_bits_per_arc"] / dur_days
                    pw_rows.append(r)

        zyz_res = fit_quantize_zyz_ensemble(c, wins, deg=4, delta_pos_m=0.2, fit_stride=5)
        zyz_coeffs = zyz_res["decoded_coeffs"]

        eq_rows: list[dict[str, Any]] = []
        if orb_name == "polar_6h":
            for tf in (36, 60):
                for dx in (0.2, 0.5, 1.0, 2.0):
                    r = _fit_time_modulated_window(
                        c,
                        cat_w,
                        wins,
                        scheme_name=f"Eq-Mod-Time F={tf}",
                        total_freqs=tf,
                        amp_order=1,
                        phase_order=0,
                        poly_order=6,
                        delta_pos_m=dx,
                        fit_stride=2,
                        zyz_coeffs_per_arc=zyz_coeffs,
                    )
                    r["arc_days"] = dur_days
                    r["ig_bpd"] = r["ig_bits_per_arc"] / dur_days
                    r["off_bpd"] = r["offset_bits_per_arc"] / dur_days
                    eq_rows.append(r)
        else:
            if orb_name == "elfo_12h_lnss":
                he, ma, po = list(range(1, 13)), [4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2], 9
            elif orb_name == "elfo_24h_lcns":
                he, ma, po = list(range(1, 13)), [4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1], 9
            else:
                he, ma, po = list(range(1, 15)), [4, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1, 1], 10
            for dx in (0.05, 0.5, 1.0, 1.5, 2.0, 3.0):
                r = _fit_anomaly_modulated_window(
                    c,
                    wins,
                    scheme_name="Eq-Mod-E",
                    harmonics_e=he,
                    harmonics_slow=None,
                    amp_orders=ma,
                    poly_order=po,
                    delta_pos_m=dx,
                    carrier_type="eccentric",
                    fit_stride=2,
                    zyz_coeffs_per_arc=zyz_coeffs,
                )
                r["arc_days"] = dur_days
                r["ig_bpd"] = r["ig_bits_per_arc"] / dur_days
                r["off_bpd"] = r["offset_bits_per_arc"] / dur_days
                eq_rows.append(r)

        best_pw_lnis = _best_compliant(pw_rows, lnis=True)
        best_pw_pos40 = _best_compliant(pw_rows, lnis=False)
        best_eq_lnis = _best_compliant(eq_rows, lnis=True)
        # Require LNIS v5 compliance under BOTH the exact DE440 orientation and the decoded
        # broadcast ZYZ polynomial, so compliance never relies on orientation-error cancellation.
        eq_zyz_cand = [
            r
            for r in eq_rows
            if r["quant_pos_p95_with_zyz_m"] <= 40.0
            and r["quant_vel_p95_with_zyz_mms"] <= 10.0
            and r["quant_pos_p95_m"] <= 40.0
            and r["quant_vel_p95_mms"] <= 10.0
        ]
        best_eq_lnis_zyz = (
            min(eq_zyz_cand, key=lambda r: r["ig_bits_per_arc"]) if eq_zyz_cand else None
        )
        matched_pos_pw = [
            r
            for r in pw_rows
            if 10.0 <= r["quant_pos_p95_m"] <= 40.0
        ]
        best_pw_matched = (
            min(matched_pos_pw, key=lambda r: r["ig_bits_per_arc"])
            if matched_pos_pw
            else best_pw_pos40
        )

        zyz_meta = {
            "n_params": zyz_res["n_params"],
            "fixed_bits": zyz_res["fixed_bits"],
            "offset_bits": zyz_res["offset_bits"],
            "fixed_bpd": zyz_res["fixed_bits"] / dur_days,
            "offset_bpd": zyz_res["offset_bits"] / dur_days,
            "pos_p95_m": zyz_res["pos_p95_m"],
            "vel_p95_mms": zyz_res["vel_p95_mms"],
        }

        out[orb_name] = {
            "dur_days": dur_days,
            "zyz_orientation_deg4": zyz_meta,
            "pw_ig_sweep": pw_rows,
            "eq_mod_sweep": eq_rows,
            "best_pw_ig_lnis_v5": best_pw_lnis,
            "best_pw_ig_pos_only_40m": best_pw_pos40,
            "best_pw_ig_matched_pos_10_40m": best_pw_matched,
            "best_eq_mod_lnis_v5": best_eq_lnis,
            "best_eq_mod_lnis_v5_with_zyz": best_eq_lnis_zyz,
            "lnis_ig_ratio": (
                best_pw_lnis["ig_bpd"] / best_eq_lnis["ig_bpd"]
                if best_pw_lnis and best_eq_lnis
                else None
            ),
            "lnis_off_ratio": (
                best_pw_lnis["off_bpd"] / best_eq_lnis["off_bpd"]
                if best_pw_lnis and best_eq_lnis
                else None
            ),
            "lnis_ig_ratio_with_zyz_constellation": (
                best_pw_lnis["ig_bpd"] / best_eq_lnis_zyz["ig_bpd"]
                if best_pw_lnis and best_eq_lnis_zyz
                else None
            ),
            "lnis_off_ratio_with_zyz_constellation": (
                best_pw_lnis["off_bpd"] / best_eq_lnis_zyz["off_bpd"]
                if best_pw_lnis and best_eq_lnis_zyz
                else None
            ),
            "lnis_ig_ratio_with_zyz_standalone": (
                best_pw_lnis["ig_bpd"] / (best_eq_lnis_zyz["ig_bpd"] + zyz_meta["fixed_bpd"])
                if best_pw_lnis and best_eq_lnis_zyz
                else None
            ),
            "lnis_off_ratio_with_zyz_standalone": (
                best_pw_lnis["off_bpd"] / (best_eq_lnis_zyz["off_bpd"] + zyz_meta["offset_bpd"])
                if best_pw_lnis and best_eq_lnis_zyz
                else None
            ),
            "zyz_overhead_pct_of_eqmod_fixed": (
                100.0 * zyz_meta["fixed_bits"] / best_eq_lnis_zyz["ig_bits_per_arc"]
                if best_eq_lnis_zyz
                else None
            ),
            "matched_pos_ig_ratio": (
                best_pw_matched["ig_bpd"] / best_eq_lnis["ig_bpd"]
                if best_pw_matched and best_eq_lnis
                else None
            ),
        }
    return out


def _run_part_b_extrapolation(caches: dict[str, OrbitTruthCache]) -> dict[str, Any]:
    """Part B: Out-of-arc extrapolation with properly fitted LNIS-compliant ELFO models."""
    offsets_min = [10, 30, 60, 120, 180, 360, 720, 1_440]
    out: dict[str, Any] = {}

    cases: list[tuple[str, float, int, int, list[tuple[str, str, int]]]] = [
        ("polar_6h", 7.0, 16, 14 * 1440, [("Eq-Mod-Time F=60 p=6", "time", 6)]),
        (
            "elfo_12h_lnss",
            5.0,
            12,
            5 * 1440,
            [
                ("Eq-Mod-E K=12 p=9", "ecc12", 9),
                ("Eq-Mod-E K=12 p=6", "ecc12", 6),
            ],
        ),
        (
            "elfo_30h_lcrns",
            7.0,
            13,
            7 * 1440,
            [
                ("Eq-Mod-E K=14 p=10", "ecc14", 10),
                ("Eq-Mod-E K=14 p=6", "ecc14", 6),
            ],
        ),
    ]

    for orb_name, arc_days, ig_ord, w_end, eq_variants in cases:
        c = caches[orb_name]
        w_start = w_end - int(round(arc_days * 1_440))
        tf_long = c.slice_traj_mci(w_start, w_end, stride=2)
        t_in = c.t_grid_1m[w_start : w_end + 1]
        r_in_true = c.r_mci_1m[w_start : w_end + 1]
        ext_idx = [w_end + dm for dm in offsets_min]
        t_ext = c.t_grid_1m[ext_idx]
        rm_true = c.r_mci_1m[ext_idx]
        rp_true = c.r_pa_1m[ext_idx]

        # Fit 6h IG and 6h CartCheb ending at exact w_end.
        w_ig0 = w_end - 360
        ts, te = float(c.t_grid_1m[w_ig0]), float(c.t_grid_1m[w_end])
        tm = 0.5 * (ts + te)
        with spice_kernels(extra_kernels=[c.spk_path]):
            t_fit = chebyshev_lobatto_epochs(ts, te, 360)
            rm_f, vm_f = _sample_mci_states(c.orbit.naif_id, t_fit)
            rp_f, _ = transform_mci_to_pa(t_fit, rm_f, vm_f)
            rm_m, vm_m = _sample_mci_states(c.orbit.naif_id, np.array([tm]))
            rpai_m, vpai_m = transform_mci_to_pai(np.array([tm]), rm_m, vm_m)
        ig_mode: IiyamaGaoMode = "oe_cheby" if orb_name == "polar_6h" else "oe_cheby_fourier"
        mod_ig = fit_iiyama_gao(
            t_fit,
            rp_f,
            mode=ig_mode,
            cheby_order=ig_ord,
            r_pai_mid_m=rpai_m[0],
            v_pai_mid_mps=vpai_m[0],
            rcond=1e-6,
        )
        mod_cc = fit_cartesian_chebyshev(
            c.slice_traj_mci(w_ig0, w_end, stride=1), degree=12, n_segments=1
        )
        r_ig, _ = mod_ig.evaluate_cartesian(t_ext)
        r_cc, _ = mod_cc.evaluate_cartesian(t_ext)

        var_out: dict[str, Any] = {}
        for v_lbl, v_type, poly_o in eq_variants:
            if v_type == "time":
                cat = extract_equinoctial_frequency_catalog(
                    c.slice_traj_mci(0, 7 * 1440, stride=2),
                    total_freqs=60,
                    amp_order=1,
                    poly_order=poly_o,
                    min_freqs_per_elem=2,
                    max_freqs_per_elem=36,
                    step=2,
                )
                mod_l: Any = canonicalize_equinoctial_model(
                    fit_equinoctial_with_frequencies(
                        tf_long, cat, amp_order=1, poly_order=poly_o
                    )
                )
            elif v_type == "ecc12":
                mod_l = fit_equinoctial_anomaly_modulated(
                    tf_long,
                    harmonics_e=list(range(1, 13)),
                    amp_orders=[4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2],
                    poly_order=poly_o,
                    carrier_type="eccentric",
                )
            else:
                mod_l = fit_equinoctial_anomaly_modulated(
                    tf_long,
                    harmonics_e=list(range(1, 15)),
                    amp_orders=[4, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1, 1],
                    poly_order=poly_o,
                    carrier_type="eccentric",
                )
            r_in_hat, _ = mod_l.evaluate_cartesian(t_in)
            r_ext_hat, _ = mod_l.evaluate_cartesian(t_ext)
            in_errs = np.linalg.norm(r_in_hat - r_in_true, axis=1)
            var_out[v_lbl] = {
                "in_arc_pos_p95_m": float(np.percentile(in_errs, 95)),
                "out_pos_err_m": np.linalg.norm(r_ext_hat - rm_true, axis=1).tolist(),
            }

        out[orb_name] = {
            "arc_days": arc_days,
            "offsets_min": offsets_min,
            "ig_6h_pos_err_m": np.linalg.norm(r_ig - rp_true, axis=1).tolist(),
            "cart_cheb_6h_pos_err_m": np.linalg.norm(r_cc - rm_true, axis=1).tolist(),
            "eq_mod_variants": var_out,
        }
    return out


def _eval_cart_models_in_pa(
    cache: OrbitTruthCache,
    models: list[CartesianModulatedEphemerisModel],
    windows_min: list[tuple[int, int]],
    *,
    eval_stride: int = 1,
) -> tuple[float, float]:
    pe_list, ve_list = [], []
    for mod, (w0, w1) in zip(models, windows_min, strict=True):
        sl = slice(w0, w1 + 1, eval_stride)
        t_ev = cache.t_grid_1m[sl]
        rh, vh = mod.evaluate_cartesian(t_ev)
        pe_list.append(np.linalg.norm(rh - cache.r_pa_1m[sl], axis=1))
        ve_list.append(np.linalg.norm(vh - cache.v_pa_1m[sl], axis=1) * 1_000.0)
    return (
        float(np.percentile(np.concatenate(pe_list), 95)),
        float(np.percentile(np.concatenate(ve_list), 95)),
    )


def _eval_short_arc_suite(
    cache: OrbitTruthCache,
    windows: list[tuple[int, int]],
    fit_min: int,
    *,
    ig_mode: IiyamaGaoMode,
    ig_order: int,
    cart_configs: list[dict[str, Any]],
    ig_delta_pos_m: float = 0.01,
) -> list[dict[str, Any]]:
    """Run quantized IG baseline + Cartesian-modulated variants over identical windows."""
    # Sample midpoint PAI states & Chebyshev-Lobatto fit points once for all schemes.
    ig_mods: list[IiyamaGaoEphemerisModel] = []
    sens_ts: list[np.ndarray] = []
    arc_inputs: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []

    with spice_kernels(extra_kernels=[cache.spk_path]):
        for w0, w1 in windows:
            ts, te = float(cache.t_grid_1m[w0]), float(cache.t_grid_1m[w1])
            tm = 0.5 * (ts + te)
            n_samp = min(fit_min, 1_440)
            t_fit = chebyshev_lobatto_epochs(ts, te, n_samp)
            rm_f, vm_f = _sample_mci_states(cache.orbit.naif_id, t_fit)
            rp_f, vp_f = transform_mci_to_pa(t_fit, rm_f, vm_f)
            rm_m, vm_m = _sample_mci_states(cache.orbit.naif_id, np.array([tm]))
            rpai_m, vpai_m = transform_mci_to_pai(np.array([tm]), rm_m, vm_m)
            arc_inputs.append((t_fit, rp_f, vp_f, rpai_m[0], vpai_m[0]))
            sens_ts.append(t_fit[:: max(1, len(t_fit) // 120)])

            ig_mods.append(
                fit_iiyama_gao(
                    t_fit,
                    rp_f,
                    mode=ig_mode,
                    cheby_order=ig_order,
                    r_pai_mid_m=rpai_m[0],
                    v_pai_mid_mps=vpai_m[0],
                    rcond=1e-6,
                )
            )

    dec_ig, ig_b, off_b, rice_ig_b, _ = _quantize_encode_decode_models(
        ig_mods,  # type: ignore[arg-type]
        sens_ts,
        delta_pos_m=ig_delta_pos_m,
        include_frequencies=True,
        use_physical_bounds=True,
    )
    up_ig, uv_ig, _, _ = _eval_models_in_pa(cache, ig_mods, windows, is_pa_native=True)  # type: ignore[arg-type]
    qp_ig, qv_ig, _, _ = _eval_models_in_pa(cache, dec_ig, windows, is_pa_native=True)

    rows: list[dict[str, Any]] = [
        {
            "scheme": f"IG ({ig_mode} o={ig_order})",
            "n_params": ig_mods[0].total_parameters(),
            "max_cond": max(m.condition_number for m in ig_mods),
            "unquant_pos_p95_m": up_ig,
            "unquant_vel_p95_mms": uv_ig,
            "quant_pos_p95_m": qp_ig,
            "quant_vel_p95_mms": qv_ig,
            "ig_bits": ig_b,
            "offset_bits": off_b,
            "rice_bits": rice_ig_b,
            "delta_x_m": ig_delta_pos_m,
            "eval_ops": ig_mods[0].eval_ops_count()["total"],
        }
    ]

    for cfg in cart_configs:
        cmode: CartesianCarrierMode = cfg["mode"]
        p_ord: int = cfg["poly_order"]
        harms: list[int] = cfg["harmonics"]
        a_ord: int = cfg["amp_order"]
        rc: float = cfg.get("rcond", 1e-6)
        dx: float = cfg.get("dx", ig_delta_pos_m)

        c_mods = [
            fit_cartesian_modulated(
                t_f,
                rp_f,
                carrier_mode=cmode,
                poly_order=p_ord,
                harmonics=harms,
                amp_order=a_ord,
                r_pai_mid_m=rpai_m,
                v_pai_mid_mps=vpai_m,
                v_pa_mps=vp_f,
                rcond=rc,
            )
            for t_f, rp_f, vp_f, rpai_m, vpai_m in arc_inputs
        ]
        dec_c, c_ig_b, c_off_b, _ = quantize_evaluate_cartesian_modulated_ensemble(
            c_mods, sens_ts, delta_pos_m=dx
        )
        up_c, uv_c = _eval_cart_models_in_pa(cache, c_mods, windows)
        qp_c, qv_c = _eval_cart_models_in_pa(cache, dec_c, windows)
        rows.append(
            {
                "scheme": cfg["label"],
                "n_params": c_mods[0].total_parameters(True),
                "max_cond": max(m.condition_number for m in c_mods),
                "unquant_pos_p95_m": up_c,
                "unquant_vel_p95_mms": uv_c,
                "quant_pos_p95_m": qp_c,
                "quant_vel_p95_mms": qv_c,
                "ig_bits": c_ig_b,
                "offset_bits": c_off_b,
                "delta_x_m": dx,
                "eval_ops": c_mods[0].eval_ops_count()["total"],
            }
        )

    return rows


def _run_part_c_nrho(nrho_cache: OrbitTruthCache) -> dict[str, Any]:
    """Part C: Gateway 9:2 L2 Southern NRHO benchmark across short and multi-rev horizons."""
    # 1) Orbital statistics across 35 days
    rs_km = np.linalg.norm(nrho_cache.r_mci_1m, axis=1) / 1_000.0
    speeds2 = np.sum(nrho_cache.v_mci_1m**2, axis=1)
    radii_m = np.linalg.norm(nrho_cache.r_mci_1m, axis=1)
    hyp = int(np.sum(0.5 * speeds2 - GRGM900C_MU_M3S2 / radii_m >= 0.0))
    es = []
    a_km = []
    inc_deg = []
    for idx in range(0, len(radii_m), 30):
        oe = cartesian_to_keplerian(
            nrho_cache.r_mci_1m[idx], nrho_cache.v_mci_1m[idx], GRGM900C_MU_M3S2
        )
        a_km.append(oe[0] / 1_000.0)
        es.append(oe[1])
        inc_deg.append(math.degrees(oe[2]))
    mins_idx = [
        i
        for i in range(1, len(rs_km) - 1)
        if rs_km[i] < rs_km[i - 1] and rs_km[i] < rs_km[i + 1]
    ]
    maxs_idx = [
        i
        for i in range(1, len(rs_km) - 1)
        if rs_km[i] > rs_km[i - 1] and rs_km[i] > rs_km[i + 1]
    ]
    mins_d = [float(i / 1_440.0) for i in mins_idx]
    peri_r = [float(rs_km[i]) for i in mins_idx]
    apo_r = [float(rs_km[i]) for i in maxs_idx]
    mean_period_d = float(np.mean(np.diff(mins_d))) if len(mins_d) >= 2 else 6.56
    stats = {
        "r_min_km": float(np.min(rs_km)),
        "r_max_km": float(np.max(rs_km)),
        "perilune_r_min_km": float(min(peri_r)) if peri_r else float(np.min(rs_km)),
        "perilune_r_max_km": float(max(peri_r)) if peri_r else float(np.min(rs_km)),
        "apolune_r_min_km": float(min(apo_r)) if apo_r else float(np.max(rs_km)),
        "apolune_r_max_km": float(max(apo_r)) if apo_r else float(np.max(rs_km)),
        "e_osc_min": float(min(es)),
        "e_osc_max": float(max(es)),
        "a_osc_min_km": float(min(a_km)),
        "a_osc_median_km": float(np.median(a_km)),
        "a_osc_max_km": float(max(a_km)),
        "inc_mci_min_deg": float(min(inc_deg)),
        "inc_mci_max_deg": float(max(inc_deg)),
        "perilune_days": mins_d,
        "mean_period_days": mean_period_d,
        "hyperbolic_samples": hyp,
    }

    # 2) Short-arc ensemble (30 windows across 1 rev: step=300 min -> 0..9000 min = 6.25 d)
    short_arcs: dict[str, Any] = {}
    for fit_min in (360, 720, 1_440):
        step_m = 300 if fit_min <= 720 else 280
        wins = [(i * step_m, i * step_m + fit_min) for i in range(30)]
        cart_cfgs = [
            {
                "label": "PureCart Cheb (o=18)",
                "mode": "time",
                "poly_order": 18,
                "harmonics": [],
                "amp_order": 0,
            },
            {
                "label": "OE+Cart-Four-u (p=7 k=[1,2,3] mA=0)",
                "mode": "oe_u",
                "poly_order": 7,
                "harmonics": [1, 2, 3],
                "amp_order": 0,
                "rcond": 1e-4,
            },
            {
                "label": "OE+Cart-Four-u (p=9 k=[2] mA=2)",
                "mode": "oe_u",
                "poly_order": 9,
                "harmonics": [2],
                "amp_order": 2,
                "rcond": 1e-4,
            },
            {
                "label": "PureCart Mod-E (p=10 k=[1,2] mA=1)",
                "mode": "eccentric",
                "poly_order": 10,
                "harmonics": [1, 2],
                "amp_order": 1,
                "rcond": 1e-6,
            },
        ]
        # Larger NRHO speed near perilune (~1.6 km/s) favors dx=0.05 at 12-24h.
        dx_use = 0.01 if fit_min == 360 else 0.05
        res_ig = _eval_short_arc_suite(
            nrho_cache,
            wins,
            fit_min,
            ig_mode="oe_cheby_fourier",
            ig_order=13,
            cart_configs=cart_cfgs,
            ig_delta_pos_m=dx_use,
        )
        # Also include pure IG cheby_only (no OE, same 57 params o=18) for 3-body insight!
        pure_ig_mods: list[IiyamaGaoEphemerisModel] = []
        sens_ts: list[np.ndarray] = []
        with spice_kernels(extra_kernels=[nrho_cache.spk_path]):
            for w0, w1 in wins:
                ts, te = float(nrho_cache.t_grid_1m[w0]), float(nrho_cache.t_grid_1m[w1])
                t_f = chebyshev_lobatto_epochs(ts, te, min(fit_min, 1_440))
                rm_f, vm_f = _sample_mci_states(nrho_cache.orbit.naif_id, t_f)
                rp_f, _ = transform_mci_to_pa(t_f, rm_f, vm_f)
                pure_ig_mods.append(
                    fit_iiyama_gao(t_f, rp_f, mode="cheby_only", cheby_order=18, rcond=1e-6)
                )
                sens_ts.append(t_f[:: max(1, len(t_f) // 120)])
        dec_p, p_ig_b, p_off_b, _, _ = _quantize_encode_decode_models(
            pure_ig_mods, sens_ts, delta_pos_m=dx_use, include_frequencies=False
        )
        qp_p, qv_p, _, _ = _eval_models_in_pa(nrho_cache, dec_p, wins, is_pa_native=True)
        res_ig.insert(
            1,
            {
                "scheme": "IG (cheby_only o=18)",
                "n_params": pure_ig_mods[0].total_parameters(),
                "max_cond": max(m.condition_number for m in pure_ig_mods),
                "quant_pos_p95_m": qp_p,
                "quant_vel_p95_mms": qv_p,
                "ig_bits": p_ig_b,
                "offset_bits": p_off_b,
                "delta_x_m": dx_use,
                "eval_ops": pure_ig_mods[0].eval_ops_count()["total"],
            },
        )
        short_arcs[f"{fit_min}min"] = res_ig

    # 3) Multi-day / multi-rev arcs: 1 rev (6.5 d x 5) and 2 revs (13 d x 2) and 3 revs (19.5 d x 2)
    multirev: dict[str, Any] = {}
    rev_min = int(round(6.5 * 1_440))
    rev_configs = [
        (
            "1rev_6.5d",
            6.5,
            [(s * rev_min, (s + 1) * rev_min) for s in range(5)],
            [(12.0, 12, 0.5), (24.0, 16, 0.5)],
            [(24.0, 12, 0.5)],
            (8, 12),
            0,
            6,
        ),
        (
            "2rev_13d",
            13.0,
            [(0, 2 * rev_min), (2 * rev_min, 4 * rev_min)],
            [(12.0, 12, 0.5), (24.0, 16, 0.5)],
            [(24.0, 12, 0.5)],
            (12, 16),
            1,
            8,
        ),
        (
            "3rev_19.5d",
            19.5,
            [(0, 3 * rev_min), (15 * 1_440, 15 * 1_440 + 3 * rev_min)],
            [(12.0, 12, 0.5), (24.0, 16, 0.5)],
            [(24.0, 12, 0.5)],
            (12, 16),
            2,
            8,
        ),
    ]

    for tag, dur_d, wins, pw_ig_specs, pw_cc_specs, k_tuple, ma_nyq, poly_o in rev_configs:
        rows_m: list[dict[str, Any]] = []
        for seg_h, ord_, dx in pw_ig_specs:
            # Ensure seg_h divides window evenly (13h divides both 156h and 468h).
            dur_h = dur_d * 24.0
            seg_use = seg_h if abs(dur_h / seg_h - round(dur_h / seg_h)) < 1e-6 else 13.0
            r = _fit_pw_ig_window(nrho_cache, wins, seg_use, ord_, dx)
            r["arc_days"] = dur_d
            r["ig_bpd"] = r["ig_bits_per_arc"] / dur_d
            rows_m.append(r)

        for seg_h, deg, dx in pw_cc_specs:
            dur_h = dur_d * 24.0
            seg_use = seg_h if abs(dur_h / seg_h - round(dur_h / seg_h)) < 1e-6 else 26.0
            r = _fit_pw_cart_cheb_window(nrho_cache, wins, seg_use, deg, dx)
            r["arc_days"] = dur_d
            r["ig_bpd"] = r["ig_bits_per_arc"] / dur_d
            rows_m.append(r)

        # Eq-Mod-Time (1,0) baseline for NRHO comparison
        r_t = _fit_time_modulated_window(
            nrho_cache,
            wins[0],
            wins,
            scheme_name="Eq-Mod-Time (1,0) F=60",
            total_freqs=60,
            amp_order=1,
            phase_order=0,
            poly_order=poly_o,
            delta_pos_m=1.0,
            fit_stride=4,
        )
        r_t["arc_days"] = dur_d
        r_t["ig_bpd"] = r_t["ig_bits_per_arc"] / dur_d
        rows_m.append(r_t)

        # Eq-Mod-E obeying Nyquist m_A <= 0.7 * N_orb
        for k_max_e in k_tuple:
            r_e = _fit_anomaly_modulated_window(
                nrho_cache,
                wins,
                scheme_name=f"Eq-Mod-E K={k_max_e} mA={ma_nyq}",
                harmonics_e=list(range(1, k_max_e + 1)),
                harmonics_slow=None,
                amp_orders=ma_nyq,
                poly_order=poly_o,
                delta_pos_m=1.0,
                carrier_type="eccentric",
                fit_stride=4,
            )
            r_e["arc_days"] = dur_d
            r_e["ig_bpd"] = r_e["ig_bits_per_arc"] / dur_d
            rows_m.append(r_e)

        # PureCart Mod-E (direct PA Cartesian Sundman E_bar modulated Fourier without equinoctial!)
        for k_c in (8, 12):
            c_mods: list[CartesianModulatedEphemerisModel] = []
            sens_ts: list[np.ndarray] = []
            for w0, w1 in wins:
                sl = slice(w0, w1 + 1, 4)
                t_f = nrho_cache.t_grid_1m[sl]
                rp_f = nrho_cache.r_pa_1m[sl]
                vp_f = nrho_cache.v_pa_1m[sl]
                c_mods.append(
                    fit_cartesian_modulated(
                        t_f,
                        rp_f,
                        carrier_mode="eccentric",
                        poly_order=poly_o,
                        harmonics=list(range(1, k_c + 1)),
                        amp_order=ma_nyq,
                        v_pa_mps=vp_f,
                        rcond=1e-6,
                    )
                )
                sens_ts.append(t_f[:: max(1, len(t_f) // 250)])
            dec_c, c_ig_b, c_off_b, _ = quantize_evaluate_cartesian_modulated_ensemble(
                c_mods, sens_ts, delta_pos_m=1.0
            )
            up_c, uv_c = _eval_cart_models_in_pa(nrho_cache, c_mods, wins, eval_stride=2)
            qp_c, qv_c = _eval_cart_models_in_pa(nrho_cache, dec_c, wins, eval_stride=2)
            rows_m.append(
                {
                    "scheme": f"PureCart Mod-E K={k_c} mA={ma_nyq}",
                    "n_params_per_arc": c_mods[0].total_parameters(True),
                    "max_cond": max(m.condition_number for m in c_mods),
                    "unquant_pos_p95_m": up_c,
                    "unquant_vel_p95_mms": uv_c,
                    "quant_pos_p95_m": qp_c,
                    "quant_vel_p95_mms": qv_c,
                    "ig_bits_per_arc": c_ig_b,
                    "offset_bits_per_arc": c_off_b,
                    "arc_days": dur_d,
                    "ig_bpd": c_ig_b / dur_d,
                }
            )

        multirev[tag] = rows_m

    return {"orbital_stats": stats, "short_arcs": short_arcs, "multi_rev": multirev}


def _run_part_d_shortarc_poc(caches: dict[str, OrbitTruthCache]) -> dict[str, Any]:
    """Part D: Short-arc Cartesian Chebyshev-modulated Fourier PoC across Table-1 orbits."""
    out: dict[str, Any] = {}
    ig_specs: dict[str, tuple[IiyamaGaoMode, int]] = {
        "polar_6h": ("oe_cheby", 16),
        "elfo_12h_lnss": ("oe_cheby_fourier", 12),
        "elfo_24h_lcns": ("oe_cheby_fourier", 12),
        "elfo_30h_lcrns": ("oe_cheby_fourier", 13),
    }

    for orb_name in _TABLE1_ORBITS:
        c = caches[orb_name]
        ig_mode, ig_ord = ig_specs[orb_name]
        t_kep = 2.0 * math.pi * math.sqrt(((c.orbit.a_km * 1_000.0) ** 3) / GRGM900C_MU_M3S2)
        step_m = max(1, int(round(t_kep / (30.0 * 60.0))))

        orb_res: dict[str, Any] = {}
        for fit_min in (240, 360, 480):
            wins = [(i * step_m, i * step_m + fit_min) for i in range(30)]
            if orb_name == "polar_6h":
                cart_cfgs = [
                    {
                        "label": "PureCart Cheb (o=18, P=57)",
                        "mode": "time",
                        "poly_order": 18,
                        "harmonics": [],
                        "amp_order": 0,
                        "dx": 0.01,
                    },
                    {
                        "label": "PureCart Mod-E (p=10 k=[1,2] mA=1)",
                        "mode": "eccentric",
                        "poly_order": 10,
                        "harmonics": [1, 2],
                        "amp_order": 1,
                        "dx": 0.01,
                    },
                    {
                        "label": "OE+Cart Mod-u (p=11 k=[2] mA=1)",
                        "mode": "oe_u",
                        "poly_order": 11,
                        "harmonics": [2],
                        "amp_order": 1,
                        "rcond": 1e-4,
                        "dx": 0.01,
                    },
                    {
                        "label": "OE+Cart Mod-u (p=9 k=[2] mA=2)",
                        "mode": "oe_u",
                        "poly_order": 9,
                        "harmonics": [2],
                        "amp_order": 2,
                        "rcond": 1e-4,
                        "dx": 0.01,
                    },
                    {
                        "label": "OE+Cart Mod-u (p=9 k=[1,2,3] mA=0)",
                        "mode": "oe_u",
                        "poly_order": 9,
                        "harmonics": [1, 2, 3],
                        "amp_order": 0,
                        "rcond": 1e-4,
                        "dx": 0.01,
                    },
                    {
                        "label": "OE+Cart Mod-u (p=7 k=[1,2,3] mA=0 P=48)",
                        "mode": "oe_u",
                        "poly_order": 7,
                        "harmonics": [1, 2, 3],
                        "amp_order": 0,
                        "rcond": 1e-4,
                        "dx": 0.01,
                    },
                ]
            else:
                p_match = ig_ord - 4
                cart_cfgs = [
                    {
                        "label": "PureCart Cheb (o=18, P=57)",
                        "mode": "time",
                        "poly_order": 18,
                        "harmonics": [],
                        "amp_order": 0,
                        "dx": 0.01,
                    },
                    {
                        "label": "PureCart Mod-E (p=10 k=[1,2] mA=1)",
                        "mode": "eccentric",
                        "poly_order": 10,
                        "harmonics": [1, 2],
                        "amp_order": 1,
                        "dx": 0.01,
                    },
                    {
                        "label": f"OE+Cart Mod-u (p={ig_ord - 2} k=[2] mA=1)",
                        "mode": "oe_u",
                        "poly_order": ig_ord - 2,
                        "harmonics": [2],
                        "amp_order": 1,
                        "rcond": 1e-4,
                        "dx": 0.01,
                    },
                    {
                        "label": f"OE+Cart Mod-u (p={p_match} k=[2] mA=2)",
                        "mode": "oe_u",
                        "poly_order": p_match,
                        "harmonics": [2],
                        "amp_order": 2,
                        "rcond": 1e-4,
                        "dx": 0.01,
                    },
                    {
                        "label": f"OE+Cart Mod-u (p={p_match} k=[1,2,3] mA=0)",
                        "mode": "oe_u",
                        "poly_order": p_match,
                        "harmonics": [1, 2, 3],
                        "amp_order": 0,
                        "rcond": 1e-4,
                        "dx": 0.01,
                    },
                    {
                        "label": f"OE+Cart Mod-u (p={p_match - 2} k=[1,2,3] mA=0 <=900b)",
                        "mode": "oe_u",
                        "poly_order": p_match - 2,
                        "harmonics": [1, 2, 3],
                        "amp_order": 0,
                        "rcond": 1e-4,
                        "dx": 0.01,
                    },
                ]
            orb_res[f"{fit_min}min"] = _eval_short_arc_suite(
                c,
                wins,
                fit_min,
                ig_mode=ig_mode,
                ig_order=ig_ord,
                cart_configs=cart_cfgs,
                ig_delta_pos_m=0.01,
            )
        out[orb_name] = orb_res
    return out


def _plot_fig_equal_error_and_extrap(
    part_a: dict[str, Any], part_b: dict[str, Any], out_path: Path
) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.8, 5.2), constrained_layout=True)

    # Left panel: Loose-dx / matched-error LNIS-v5 bits/day across 4 Table-1 orbits
    labels = ["Polar 6 h\n(7 d)", "ELFO 12 h\n(5 d)", "ELFO 24 h\n(5 d)", "ELFO 30 h\n(7 d)"]
    x = np.arange(len(_TABLE1_ORBITS))
    w = 0.25
    pw_lnis = [part_a[o]["best_pw_ig_lnis_v5"]["ig_bpd"] for o in _TABLE1_ORBITS]
    eq_ig = [part_a[o]["best_eq_mod_lnis_v5"]["ig_bpd"] for o in _TABLE1_ORBITS]
    eq_off = [part_a[o]["best_eq_mod_lnis_v5"]["off_bpd"] for o in _TABLE1_ORBITS]

    b1 = ax_l.bar(
        x - w, pw_lnis, width=w, color="#1f77b4", label="PW-IG best (<=40m, <=10mm/s)"
    )
    b2 = ax_l.bar(
        x, eq_ig, width=w, color="#2ca02c", label="Eq-Mod best (IG bits, <=40m, <=10mm/s)"
    )
    b3 = ax_l.bar(
        x + w, eq_off, width=w, color="#d62728", label="Eq-Mod best (Offset bits, <=40m)"
    )
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_l.text(
                bar.get_x() + 0.5 * bar.get_width(),
                h * 1.04,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax_l.set_yscale("log")
    ax_l.set_ylim(100.0, 5_500.0)
    ax_l.set_xticks(x, labels)
    ax_l.set_ylabel("Quantized Broadcast Rate (bits / day)")
    ax_l.set_title("LNIS-v5 Optimal Quantization Sweep (Loose dx Included)")
    ax_l.grid(True, axis="y", which="both", alpha=0.25)
    ax_l.legend(fontsize=7.8, loc="upper right")

    # Right panel: Refined out-of-arc extrapolation
    hrs = np.array(part_b["polar_6h"]["offsets_min"]) / 60.0
    ax_r.plot(
        hrs,
        part_b["polar_6h"]["ig_6h_pos_err_m"],
        "o--",
        color="#1f77b4",
        label="Polar 6h: IG 6h",
    )
    ax_r.plot(
        hrs,
        part_b["polar_6h"]["eq_mod_variants"]["Eq-Mod-Time F=60 p=6"]["out_pos_err_m"],
        "s-",
        color="#2ca02c",
        linewidth=2.0,
        label="Polar 6h: Eq-Mod-Time 7d (p=6)",
    )
    ax_r.plot(
        hrs,
        part_b["elfo_30h_lcrns"]["ig_6h_pos_err_m"],
        "^--",
        color="#ff7f0e",
        label="30h ELFO: IG 6h",
    )
    ax_r.plot(
        hrs,
        part_b["elfo_30h_lcrns"]["eq_mod_variants"]["Eq-Mod-E K=14 p=10"]["out_pos_err_m"],
        "d--",
        color="#9467bd",
        linewidth=1.5,
        label="30h ELFO: Eq-Mod-E K=14 p=10",
    )
    ax_r.plot(
        hrs,
        part_b["elfo_30h_lcrns"]["eq_mod_variants"]["Eq-Mod-E K=14 p=6"]["out_pos_err_m"],
        "*-",
        markersize=8,
        color="#d62728",
        linewidth=2.0,
        label="30h ELFO: Eq-Mod-E K=14 p=6",
    )
    ax_r.axhline(40.0, color="0.3", linestyle=":", label="40 m LNIS v5")
    ax_r.set_xscale("log")
    ax_r.set_yscale("log")
    ax_r.set_ylim(1.0, 1e13)
    ax_r.set_xlabel("Hours Past End of Fit Interval (Missed Upload)")
    ax_r.set_ylabel("Out-of-Arc Position Error (m)")
    ax_r.set_title("Refined Out-of-Arc Extrapolation (K=14 Fit & Poly Degree)")
    ax_r.grid(True, which="both", alpha=0.25)
    ax_r.legend(fontsize=7.6, loc="upper left")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_fig_nrho(part_c: dict[str, Any], out_path: Path) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.8, 5.2), constrained_layout=True)

    # Left panel: Short-arc NRHO accuracy across 6h, 12h, 24h
    horizons = ["360min", "720min", "1440min"]
    h_vals = [6.0, 12.0, 24.0]
    short = part_c["short_arcs"]
    plot_names = [
        ("IG (oe_cheby_fourier o=13)", "#1f77b4", "o-"),
        ("IG (cheby_only o=18)", "#7f7f7f", "^--"),
        ("OE+Cart-Four-u (p=7 k=[1,2,3] mA=0)", "#d62728", "*-"),
        ("PureCart Mod-E (p=10 k=[1,2] mA=1)", "#2ca02c", "s--"),
    ]
    for sch, col, fmt in plot_names:
        ys = [next(r["quant_pos_p95_m"] for r in short[h] if r["scheme"] == sch) for h in horizons]
        ax_l.plot(h_vals, ys, fmt, color=col, linewidth=1.8, markersize=7, label=sch)
    ax_l.set_yscale("log")
    ax_l.set_xticks(h_vals, ["6 h", "12 h", "24 h"])
    ax_l.set_xlabel("Broadcast Arc Duration")
    ax_l.set_ylabel("Quantized PA Position P95 (m)")
    ax_l.set_title("Gateway 9:2 NRHO Short-Arc Compression (~880-1080 b)")
    ax_l.grid(True, which="both", alpha=0.25)
    ax_l.legend(fontsize=7.8, loc="upper left")

    # Right panel: Multi-rev NRHO bits/day vs PA Position P95 across 1, 2, 3 revs
    mrev = part_c["multi_rev"]
    markers = {"1rev_6.5d": "o", "2rev_13d": "s", "3rev_19.5d": "^"}
    for tag, mk in markers.items():
        for r in mrev[tag]:
            sch = r["scheme"]
            if "PW-IG" in sch:
                c = "#1f77b4"
            elif "PW-CartCheb" in sch:
                c = "#7f7f7f"
            elif "Eq-Mod-Time" in sch:
                c = "#ff7f0e"
            elif "Eq-Mod-E" in sch:
                c = "#d62728"
            else:
                c = "#2ca02c"
            ax_r.scatter(r["ig_bpd"], r["quant_pos_p95_m"], color=c, marker=mk, s=55)
    # Proxy legend for scheme colors & rev markers
    for lbl, col in [
        ("PW-IG (12-24h)", "#1f77b4"),
        ("PW-CartCheb", "#7f7f7f"),
        ("Eq-Mod-Time (1,0)", "#ff7f0e"),
        ("Eq-Mod-E", "#d62728"),
        ("PureCart Mod-E", "#2ca02c"),
    ]:
        ax_r.scatter([], [], color=col, label=lbl, s=50)
    for _tag, mk, nice in [
        ("1rev_6.5d", "o", "1 rev (6.5 d)"),
        ("2rev_13d", "s", "2 revs (13 d)"),
        ("3rev_19.5d", "^", "3 revs (19.5 d)"),
    ]:
        ax_r.scatter([], [], color="black", marker=mk, label=nice, s=50)
    ax_r.axhline(40.0, color="0.3", linestyle=":")
    ax_r.set_xscale("log")
    ax_r.set_yscale("log")
    ax_r.set_xlabel("Quantized Fixed Broadcast Rate (bits / day)")
    ax_r.set_ylabel("Quantized PA Position P95 (m)")
    ax_r.set_title("Gateway 9:2 NRHO Multi-Rev Regime (1-3 Revs)")
    ax_r.grid(True, which="both", alpha=0.25)
    ax_r.legend(fontsize=7.3, loc="lower left", ncol=2)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_fig_shortarc_poc(part_d: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), constrained_layout=True)
    nice_names = {
        "polar_6h": "6 h Polar",
        "elfo_12h_lnss": "12 h ELFO (LNSS)",
        "elfo_24h_lcns": "24 h ELFO (LCNS)",
        "elfo_30h_lcrns": "30 h ELFO (LCRNS)",
    }
    durations = ["240min", "360min", "480min"]
    d_hrs = [4.0, 6.0, 8.0]

    for col_i, orb in enumerate(_TABLE1_ORBITS):
        ax_p = axes[0, col_i]
        ax_v = axes[1, col_i]
        od = part_d[orb]

        # Match labels dynamically per orbit
        def _pick(tag_sub: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
            return next(r for r in rows if tag_sub in r["scheme"])

        tag_mod = "<=900b" if orb != "polar_6h" else "P=48"
        series = [
            ("IG baseline", "IG (", "#1f77b4", "o-"),
            ("PureCart Cheb (P=57)", "PureCart Cheb", "#7f7f7f", "^:"),
            ("PureCart Mod-E (P=61)", "PureCart Mod-E", "#2ca02c", "s--"),
            ("OE+Cart Mod-u k=[2] mA=1", "k=[2] mA=1", "#ff7f0e", "v-"),
            ("OE+Cart Mod-u k=[2] mA=2", "k=[2] mA=2", "#9467bd", "D-"),
            ("OE+Cart Mod-u k=[1,2,3] <=900b", tag_mod, "#d62728", "*-"),
        ]
        for lbl, sub, col, fmt in series:
            pos = [_pick(sub, od[d])["quant_pos_p95_m"] for d in durations]
            vel = [_pick(sub, od[d])["quant_vel_p95_mms"] for d in durations]
            ms = 8.0 if "*" in fmt else 5.0
            ax_p.plot(
                d_hrs, pos, fmt, color=col, linewidth=1.5, markersize=ms,
                label=lbl if col_i == 0 else None,
            )
            ax_v.plot(d_hrs, vel, fmt, color=col, linewidth=1.5, markersize=ms)

        ax_p.axhline(3.0, color="0.4", linestyle=":", linewidth=0.9)
        ax_v.axhline(0.25, color="0.4", linestyle=":", linewidth=0.9)
        ax_p.set_yscale("log")
        ax_v.set_yscale("log")
        ax_p.set_xticks(d_hrs, ["4 h", "6 h", "8 h"])
        ax_v.set_xticks(d_hrs, ["4 h", "6 h", "8 h"])
        ax_p.set_title(nice_names[orb])
        ax_v.set_xlabel("Broadcast Arc Duration")
        if col_i == 0:
            ax_p.set_ylabel("Quantized PA Pos P95 (m)")
            ax_v.set_ylabel("Quantized PA Vel P95 (mm/s)")
        ax_p.grid(True, which="both", alpha=0.25)
        ax_v.grid(True, which="both", alpha=0.25)

    axes[0, 0].legend(fontsize=7.1, loc="upper left")
    fig.suptitle(
        "Short-Arc Cartesian Chebyshev-Modulated Fourier PoC vs Iiyama & Gao (~850-970 b)",
        fontsize=12.5,
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    t_wall = time.perf_counter()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading 35-day GMAT SPKs for Table-1 orbits + Gateway NRHO...")
    caches: dict[str, OrbitTruthCache] = {}
    for orb in (*_TABLE1_ORBITS, "nrho_9_2_gateway"):
        caches[orb] = _load_any_orbit_truth(orb, n_days=35)
        print(f"  Loaded {orb}")

    print("\nPart A: Fair loose-delta_x intermediate-arc sweep (PW-IG vs Eq-Mod)...")
    part_a = _run_part_a_loose_dx(caches)
    for orb in _TABLE1_ORBITS:
        pa = part_a[orb]
        bp, be, bm = (
            pa["best_pw_ig_lnis_v5"],
            pa["best_eq_mod_lnis_v5"],
            pa["best_pw_ig_matched_pos_10_40m"],
        )
        print(
            f"  {orb:14s}: PW-IG best LNIS={bp['ig_bpd']:.0f} b/d ({bp['quant_pos_p95_m']:.2f}m,"
            f" {bp['quant_vel_p95_mms']:.2f}mm/s, dx={bp['delta_x_m']}) | "
            f"EqMod={be['ig_bpd']:.0f} IG / {be['off_bpd']:.0f} Off ({be['quant_pos_p95_m']:.2f}m,"
            f" {be['quant_vel_p95_mms']:.2f}mm/s, dx={be['delta_x_m']}) | "
            f"ratio={pa['lnis_ig_ratio']:.2f}x ({pa['lnis_off_ratio']:.2f}x off) | "
            f"PW matched={bm['ig_bpd']:.0f} b/d ({bm['quant_pos_p95_m']:.1f}m,"
            f" {bm['quant_vel_p95_mms']:.1f}mm/s)"
        )

    print("\nPart B: Refined out-of-arc extrapolation...")
    part_b = _run_part_b_extrapolation(caches)

    print("\nPart C: Gateway 9:2 L2 Southern NRHO benchmark...")
    part_c = _run_part_c_nrho(caches["nrho_9_2_gateway"])

    print("\nPart D: Short-arc Cartesian Chebyshev-modulated Fourier PoC...")
    part_d = _run_part_d_shortarc_poc(caches)
    for orb in _TABLE1_ORBITS:
        print(f"  [{orb} @ 360 min]")
        for r in part_d[orb]["360min"]:
            bits_s = f"({r['ig_bits']:4d}/{r['offset_bits']:4d})"
            print(
                f"    {r['scheme']:40s} P={r['n_params']:2d} b={bits_s}"
                f" q=({r['quant_pos_p95_m']:7.3f}m, {r['quant_vel_p95_mms']:7.3f}mm/s)"
            )

    fig_a = _OUT_DIR / "fig_5d_equal_error_and_extrap.png"
    fig_c = _OUT_DIR / "fig_5d_nrho_gateway_study.png"
    fig_d = _OUT_DIR / "fig_5d_shortarc_cartesian_poc.png"
    _plot_fig_equal_error_and_extrap(part_a, part_b, fig_a)
    _plot_fig_nrho(part_c, fig_c)
    _plot_fig_shortarc_poc(part_d, fig_d)

    out_json = _OUT_DIR / "refinements_nrho_shortarc.json"
    payload = {
        "metadata": {"runtime_seconds": time.perf_counter() - t_wall},
        "part_a_loose_dx_equal_error": part_a,
        "part_b_refined_extrapolation": part_b,
        "part_c_gateway_nrho": part_c,
        "part_d_shortarc_cartesian_poc": part_d,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t_wall:.2f} s. Wrote {out_json}")


if __name__ == "__main__":
    main()
