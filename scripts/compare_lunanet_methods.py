"""Phase 5C: Equal-bit and equal-parameter comparison against Iiyama & Gao (2026) on GMAT SPKs.

Experiments (all evaluated in rotating PA output frame, end-to-end quantized & decoded):
1. Intermediate-arc (5-7 d) Pareto fronts & 15-d almanac replacement across all 4 orbits,
   plus honest 6 h short-arc crossover boundary check.
2. Carrier ablation (Mean M(t) vs True nu(t) vs Sundman Eccentric E(t)), modulation
   ablation (m_A, m_phi) vs Poisson conditioning, and Nyquist rule (m_A / N_orb).
3. Multi-week consecutive-arc compression: Fixed Broadcast vs Column-Rice vs Inter-Segment
   Adaptive Phase-Coherent Prediction (25-28 days per orbit).
4. Missed-update out-of-arc extrapolation (+10 min to +24 h past arc end).
5. Summary trade-off comparison table saved alongside 4 publication figures.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import spiceypy

from ephem_comp.fitting.anomaly_modulated import (
    AnomalyModulatedEphemerisModel,
    CarrierType,
    fit_equinoctial_anomaly_modulated,
)
from ephem_comp.fitting.baselines import (
    EquinoctialEphemerisModel,
    PiecewiseCartesianChebyshevModel,
    extract_equinoctial_frequency_catalog,
    fit_cartesian_chebyshev,
    fit_equinoctial_chebyshev,
    fit_equinoctial_with_frequencies,
)
from ephem_comp.fitting.cartesian_modulated import fit_cartesian_modulated
from ephem_comp.fitting.iiyama_gao import (
    IiyamaGaoEphemerisModel,
    IiyamaGaoMode,
    chebyshev_lobatto_epochs,
    fit_iiyama_gao,
)
from ephem_comp.quantization.coding import (
    decode_column_golomb_rice,
    decode_fixed_length,
    encode_column_golomb_rice,
    encode_fixed_length,
)
from ephem_comp.quantization.parameters import (
    EphemerisModel,
    canonicalize_equinoctial_model,
    flatten_model,
    unflatten_model,
)
from ephem_comp.quantization.prediction import (
    decode_adaptive_segment_sequence,
    encode_adaptive_segment_sequence,
)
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
from ephem_comp.truth.spice_loader import TrajectoryData, spice_kernels

_ORBIT_ORDER = ("polar_6h", "elfo_12h_lnss", "elfo_24h_lcns", "elfo_30h_lcrns")
_ORBIT_LABELS = {
    "polar_6h": "6 h Polar",
    "elfo_12h_lnss": "12 h ELFO (LNSS)",
    "elfo_24h_lcns": "24 h ELFO (LCNS)",
    "elfo_30h_lcrns": "30 h ELFO (LCRNS)",
}
_DAYS_TO_S = 86_400.0
_OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "lunanet"


@dataclass
class OrbitTruthCache:
    """35-day 1-minute SPK cache with exact MCI->PA state matrices for rapid PA checks."""

    orbit: LunarOrbitSpec
    spk_path: Path
    t0: float
    t_grid_1m: np.ndarray
    r_mci_1m: np.ndarray
    v_mci_1m: np.ndarray
    r_pa_1m: np.ndarray
    v_pa_1m: np.ndarray
    sxform_mci_to_pa: np.ndarray  # shape (N_1m, 6, 6)

    def slice_traj_mci(self, start_min: int, end_min: int, stride: int = 1) -> TrajectoryData:
        sl = slice(start_min, end_min + 1, stride)
        return TrajectoryData(
            times_et=self.t_grid_1m[sl].copy(),
            positions_m=self.r_mci_1m[sl].copy(),
            velocities_mps=self.v_mci_1m[sl].copy(),
            mu_m3s2=GRGM900C_MU_M3S2,
            target=self.orbit.name,
            observer="MOON",
            frame="MCI",
            epoch_utc="",
        )

    def mci_to_pa_slice(
        self, start_min: int, end_min: int, stride: int, r_mci: np.ndarray, v_mci: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        sl = slice(start_min, end_min + 1, stride)
        xform = self.sxform_mci_to_pa[sl]
        states = np.hstack([r_mci, v_mci])
        st_pa = np.einsum("nij,nj->ni", xform, states)
        return st_pa[:, :3], st_pa[:, 3:6]


def _load_orbit_truth(orb_name: str, n_days: int = 35) -> OrbitTruthCache:
    orb = IIYAMA_GAO_ORBITS[orb_name]
    spk_path = DEFAULT_GMAT_OUT_DIR / f"{orb.name}.bsp"
    if not spk_path.exists():
        raise FileNotFoundError(f"Missing GMAT SPK file: {spk_path}")

    n_pts = n_days * 1_440 + 1
    with spice_kernels(extra_kernels=[spk_path]):
        t0, t1 = get_spk_coverage_et(spk_path, orb.naif_id)
        t_grid = t0 + np.arange(n_pts, dtype=np.float64) * 60.0
        if t_grid[-1] > t1 + 1e-6:
            raise ValueError(f"SPK {spk_path} coverage {(t1 - t0)/_DAYS_TO_S:.2f}d < {n_days}d.")

        target = str(int(orb.naif_id))
        states_km = np.empty((n_pts, 6), dtype=np.float64)
        xform = np.empty((n_pts, 6, 6), dtype=np.float64)
        for idx, et in enumerate(t_grid):
            et_f = float(et)
            st, _ = spiceypy.spkezr(target, et_f, "J2000", "NONE", "MOON")
            states_km[idx] = st
            xform[idx] = np.asarray(
                spiceypy.sxform("J2000", "MOON_PA", et_f), dtype=np.float64
            )

        r_mci = states_km[:, :3] * 1_000.0
        v_mci = states_km[:, 3:6] * 1_000.0
        st_pa = np.einsum("nij,nj->ni", xform, np.hstack([r_mci, v_mci]))

    return OrbitTruthCache(
        orbit=orb,
        spk_path=spk_path,
        t0=t0,
        t_grid_1m=t_grid,
        r_mci_1m=r_mci,
        v_mci_1m=v_mci,
        r_pa_1m=st_pa[:, :3],
        v_pa_1m=st_pa[:, 3:6],
        sxform_mci_to_pa=xform,
    )


def _sample_mci_states(naif_id: int, times_et: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target = str(int(naif_id))
    st = np.empty((len(times_et), 6), dtype=np.float64)
    for idx, et in enumerate(times_et):
        val, _ = spiceypy.spkezr(target, float(et), "J2000", "NONE", "MOON")
        st[idx] = val
    return st[:, :3] * 1_000.0, st[:, 3:6] * 1_000.0


def _quantize_encode_decode_models(
    models: list[EphemerisModel],
    sens_times_list: list[np.ndarray],
    delta_pos_m: float,
    *,
    include_frequencies: bool = False,
    use_physical_bounds: bool = False,
    margin_bits_unbounded: int = 1,
    min_freq_range_rad_s: float | None = None,
) -> tuple[list[EphemerisModel], int, int, float, np.ndarray]:
    """Run exact multi-arc sensitivity quantization and lossless fixed/Rice coding."""
    k_vecs = [
        allocate_sensitivity_resolutions(
            m,
            t_s,
            delta_pos_m=delta_pos_m,
            include_frequencies=include_frequencies,
            perturbation_scale=0.5,
        ).resolutions_k
        for m, t_s in zip(models, sens_times_list, strict=True)
    ]
    k_max = np.max(np.vstack(k_vecs), axis=0)
    _, specs = flatten_model(models[0], include_frequencies=include_frequencies)
    alpha_rows = np.vstack(
        [flatten_model(m, include_frequencies=include_frequencies)[0] for m in models]
    )
    q_rows = [
        quantize_model(m, k_max, include_frequencies=include_frequencies).quantized_ints
        for m in models
    ]
    alloc = compute_ensemble_bit_allocation(
        q_rows,
        alpha_rows,
        k_max,
        specs,
        margin_bits_unbounded=margin_bits_unbounded,
        min_freq_range_rad_s=min_freq_range_rad_s,
        use_physical_bounds=use_physical_bounds,
    )

    decoded: list[EphemerisModel] = []
    for mod, q_int in zip(models, q_rows, strict=True):
        bs = encode_fixed_length(q_int, alloc.offset_fixed_spec)
        if bs.n_bits != alloc.offset_total_bits:
            raise AssertionError("Fixed-length bit count mismatch.")
        q_dec = decode_fixed_length(bs, alloc.offset_fixed_spec)
        if q_dec != q_int:
            raise AssertionError("Fixed-length lossless decode mismatch.")
        vals = np.array(
            [math.ldexp(float(q), -int(k)) for q, k in zip(q_dec, k_max, strict=True)],
            dtype=np.float64,
        )
        decoded.append(unflatten_model(mod, vals, include_frequencies=include_frequencies))

    bs_rice = encode_column_golomb_rice(q_rows)
    if decode_column_golomb_rice(bs_rice, len(q_rows), len(specs)) != q_rows:
        raise AssertionError("Column Golomb-Rice lossless decode mismatch.")
    rice_bits_per_arc = float(bs_rice.n_bits) / len(q_rows)
    return (
        decoded,
        int(alloc.iiyama_gao_total_bits),
        int(alloc.offset_total_bits),
        rice_bits_per_arc,
        k_max,
    )


def _eval_zyz_rot_and_rate_batch(
    tau: np.ndarray,
    coeffs_q: np.ndarray,
    dtau_dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized MCI->PA rotation matrix R(t) and dR/dt from ZYZ Chebyshev coefficients."""
    deg = coeffs_q.shape[0] - 1
    vmat = np.polynomial.chebyshev.chebvander(tau, deg)
    ang = vmat @ coeffs_q
    dcoeffs = np.polynomial.chebyshev.chebder(coeffs_q, axis=0)
    dang = (np.polynomial.chebyshev.chebvander(tau, deg - 1) @ dcoeffs) * dtau_dt

    a, b, g = ang[:, 0], ang[:, 1], ang[:, 2]
    da, db, dg = dang[:, 0], dang[:, 1], dang[:, 2]
    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    cg, sg = np.cos(g), np.sin(g)

    n = len(tau)
    ra = np.zeros((n, 3, 3), dtype=np.float64)
    ra[:, 0, 0] = ca
    ra[:, 0, 1] = -sa
    ra[:, 1, 0] = sa
    ra[:, 1, 1] = ca
    ra[:, 2, 2] = 1.0

    rb = np.zeros((n, 3, 3), dtype=np.float64)
    rb[:, 0, 0] = cb
    rb[:, 0, 2] = sb
    rb[:, 1, 1] = 1.0
    rb[:, 2, 0] = -sb
    rb[:, 2, 2] = cb

    rg = np.zeros((n, 3, 3), dtype=np.float64)
    rg[:, 0, 0] = cg
    rg[:, 0, 1] = -sg
    rg[:, 1, 0] = sg
    rg[:, 1, 1] = cg
    rg[:, 2, 2] = 1.0

    dra = np.zeros((n, 3, 3), dtype=np.float64)
    dra[:, 0, 0] = -sa * da
    dra[:, 0, 1] = -ca * da
    dra[:, 1, 0] = ca * da
    dra[:, 1, 1] = -sa * da

    drb = np.zeros((n, 3, 3), dtype=np.float64)
    drb[:, 0, 0] = -sb * db
    drb[:, 0, 2] = cb * db
    drb[:, 2, 0] = -cb * db
    drb[:, 2, 2] = -sb * db

    drg = np.zeros((n, 3, 3), dtype=np.float64)
    drg[:, 0, 0] = -sg * dg
    drg[:, 0, 1] = -cg * dg
    drg[:, 1, 0] = cg * dg
    drg[:, 1, 1] = -sg * dg

    rab = ra @ rb
    rot = rab @ rg
    drot = (dra @ rb) @ rg + (ra @ drb) @ rg + rab @ drg
    return rot, drot


def fit_quantize_zyz_ensemble(
    cache: OrbitTruthCache,
    windows_min: list[tuple[int, int]],
    *,
    deg: int = 4,
    delta_pos_m: float = 0.2,
    fit_stride: int = 5,
    margin_bits_unbounded: int = 1,
    load_kernels: bool = True,
) -> dict[str, Any]:
    """Fit & quantize Chebyshev Euler-ZYZ MCI->PA polynomials using Sec. IV-B Fixed/Offset rules."""
    coeffs_list: list[np.ndarray] = []
    arc_data: list[tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def _sample_arcs() -> None:
        for w0, w1 in windows_min:
            sl = slice(w0, w1 + 1, fit_stride)
            ets = cache.t_grid_1m[sl]
            r_mci = cache.r_mci_1m[sl]
            v_mci = cache.v_mci_1m[sl]
            r_pa = cache.r_pa_1m[sl]
            v_pa = cache.v_pa_1m[sl]
            zyz = np.empty((len(ets), 3), dtype=np.float64)
            for i, et in enumerate(ets):
                zyz[i] = _rot_to_zyz(
                    np.asarray(spiceypy.pxform("J2000", "MOON_PA", float(et)), dtype=np.float64)
                )
            zyz[:, 0] = np.unwrap(zyz[:, 0])
            zyz[:, 2] = np.unwrap(zyz[:, 2])
            mid_idx = len(ets) // 2
            for col in (0, 2):
                shift = 2.0 * math.pi * round(float(zyz[mid_idx, col]) / (2.0 * math.pi))
                zyz[:, col] -= shift
            tau = 2.0 * (ets - ets[0]) / (ets[-1] - ets[0]) - 1.0
            dtau_dt = 2.0 / float(ets[-1] - ets[0])
            vmat = np.polynomial.chebyshev.chebvander(tau, deg)
            coeffs, *_ = np.linalg.lstsq(vmat, zyz, rcond=None)
            coeffs_list.append(coeffs)
            arc_data.append((tau, dtau_dt, r_mci, v_mci, r_pa, v_pa))

    if load_kernels:
        with spice_kernels():
            _sample_arcs()
    else:
        _sample_arcs()

    # Sensitivity-allocated half-LSB binary resolution per coefficient (Sec. IV-A)
    n_p = 3 * (deg + 1)
    k_max = np.full(n_p, -60, dtype=np.int64)
    for coeffs, (tau, dtau_dt, r_mci, _, _, _) in zip(coeffs_list, arc_data, strict=True):
        step_s = max(1, len(tau) // 120)
        tau_s = tau[::step_s]
        r_mci_s = r_mci[::step_s]
        rot0, _ = _eval_zyz_rot_and_rate_batch(tau_s, coeffs, dtau_dt)
        r_pa0 = np.einsum("nij,nj->ni", rot0, r_mci_s)
        r_max_arc = float(np.max(np.linalg.norm(r_mci_s, axis=1)))
        k_init = int(math.ceil(-math.log2(max(2.0 * delta_pos_m / r_max_arc, 1e-16))))
        for j in range(n_p):
            row_idx, col_idx = divmod(j, 3)
            k = k_init
            for _ in range(30):
                delta = 2.0 ** (-(k + 1))
                worst = 0.0
                for sgn in (-1.0, 1.0):
                    c_pert = coeffs.copy()
                    c_pert[row_idx, col_idx] += sgn * delta
                    rot_p, _ = _eval_zyz_rot_and_rate_batch(tau_s, c_pert, dtau_dt)
                    r_pa_p = np.einsum("nij,nj->ni", rot_p, r_mci_s)
                    worst = max(worst, float(np.max(np.linalg.norm(r_pa_p - r_pa0, axis=1))))
                if worst < delta_pos_m:
                    delta_lo = 2.0 ** (-k)
                    worst_lo = 0.0
                    for sgn in (-1.0, 1.0):
                        c_pert = coeffs.copy()
                        c_pert[row_idx, col_idx] += sgn * delta_lo
                        rot_p, _ = _eval_zyz_rot_and_rate_batch(tau_s, c_pert, dtau_dt)
                        r_pa_p = np.einsum("nij,nj->ni", rot_p, r_mci_s)
                        worst_lo = max(
                            worst_lo, float(np.max(np.linalg.norm(r_pa_p - r_pa0, axis=1)))
                        )
                    if worst_lo < delta_pos_m:
                        k -= 1
                    else:
                        break
                else:
                    k += 1
            if k > k_max[j]:
                k_max[j] = k

    # Quantize & decode across ensemble, then count exact Sec. IV-B Fixed and Offset bits
    flat_all = np.vstack([c.ravel() for c in coeffs_list])
    scales = np.power(2.0, k_max.astype(np.float64))
    q_all = np.rint(flat_all * scales[None, :]).astype(np.int64)
    decoded_list = [
        (q_all[i].astype(np.float64) / scales).reshape(deg + 1, 3) for i in range(len(coeffs_list))
    ]

    fixed_bits = 0
    offset_bits = 0
    for j in range(n_p):
        row_idx, col_idx = divmod(j, 3)
        q_col = q_all[:, j]
        q_min, q_max = int(np.min(q_col)), int(np.max(q_col))
        q_span = q_max - q_min
        k_j = int(k_max[j])
        if row_idx == 0:
            phys_span = math.pi if col_idx == 1 else 2.0 * math.pi
            sign_b = 0 if col_idx == 1 else 1
            margin_b = 0
            mag_b = max(1, int(math.ceil(math.log2(phys_span) + k_j)))
            fixed_bits += mag_b + sign_b + margin_b
        else:
            vals = flat_all[:, j]
            emp_span = float(np.max(vals) - np.min(vals))
            if emp_span > 0.0:
                mag_b = max(1, int(math.ceil(math.log2(emp_span) + k_j)))
            else:
                mag_b = max(1, int(abs(q_max)).bit_length())
            sign_b = 0 if q_min >= 0 else 1
            fixed_bits += mag_b + sign_b + margin_bits_unbounded
        offset_bits += (q_span.bit_length() if q_span > 0 else 1) + margin_bits_unbounded

    pe_all = []
    ve_all = []
    for coeffs_q, (tau, dtau_dt, r_mci, v_mci, r_pa, v_pa) in zip(
        decoded_list, arc_data, strict=True
    ):
        rot_h, drot_h = _eval_zyz_rot_and_rate_batch(tau, coeffs_q, dtau_dt)
        r_ch = np.einsum("nij,nj->ni", rot_h, r_mci)
        v_ch = np.einsum("nij,nj->ni", rot_h, v_mci) + np.einsum("nij,nj->ni", drot_h, r_mci)
        pe_all.append(np.linalg.norm(r_ch - r_pa, axis=1))
        ve_all.append(np.linalg.norm(v_ch - v_pa, axis=1) * 1e3)

    return {
        "n_params": n_p,
        "fixed_bits": int(fixed_bits),
        "offset_bits": int(offset_bits),
        "pos_p95_m": float(np.percentile(np.concatenate(pe_all), 95)),
        "vel_p95_mms": float(np.percentile(np.concatenate(ve_all), 95)),
        "decoded_coeffs": decoded_list,
    }


def _eval_models_in_pa(
    cache: OrbitTruthCache,
    models: list[EphemerisModel],
    windows_min: list[tuple[int, int]],
    *,
    is_pa_native: bool,
    eval_stride: int = 1,
    zyz_coeffs_per_arc: list[np.ndarray] | None = None,
) -> tuple[float, float, float, float]:
    """Evaluate pooled 95th-percentile and max PA pos/vel errors across windows."""
    pe_list = []
    ve_list = []
    for idx_w, (mod, (m0, m1)) in enumerate(zip(models, windows_min, strict=True)):
        sl = slice(m0, m1 + 1, eval_stride)
        t_ev = cache.t_grid_1m[sl]
        rh, vh = mod.evaluate_cartesian(t_ev)
        if is_pa_native:
            rp_hat, vp_hat = rh, vh
        elif zyz_coeffs_per_arc is not None:
            tau = 2.0 * (t_ev - t_ev[0]) / (t_ev[-1] - t_ev[0]) - 1.0
            dtau_dt = 2.0 / float(t_ev[-1] - t_ev[0])
            rot_h, drot_h = _eval_zyz_rot_and_rate_batch(tau, zyz_coeffs_per_arc[idx_w], dtau_dt)
            rp_hat = np.einsum("nij,nj->ni", rot_h, rh)
            vp_hat = np.einsum("nij,nj->ni", rot_h, vh) + np.einsum("nij,nj->ni", drot_h, rh)
        else:
            rp_hat, vp_hat = cache.mci_to_pa_slice(m0, m1, eval_stride, rh, vh)
        rp_true = cache.r_pa_1m[sl]
        vp_true = cache.v_pa_1m[sl]
        pe_list.append(np.linalg.norm(rp_hat - rp_true, axis=1))
        ve_list.append(np.linalg.norm(vp_hat - vp_true, axis=1))

    pe = np.concatenate(pe_list)
    ve = np.concatenate(ve_list)
    return (
        float(np.percentile(pe, 95)),
        float(np.percentile(ve, 95) * 1e3),
        float(np.max(pe)),
        float(np.max(ve) * 1e3),
    )


def _fit_pw_ig_window(
    cache: OrbitTruthCache,
    windows_min: list[tuple[int, int]],
    seg_hours: float,
    cheby_order: int,
    delta_pos_m: float,
) -> dict[str, Any]:
    """Fit piecewise Iiyama & Gao sub-segments across ensemble windows and quantize jointly."""
    seg_min = int(round(seg_hours * 60.0))
    ig_mode: IiyamaGaoMode = "oe_cheby" if cache.orbit.name == "polar_6h" else "oe_cheby_fourier"

    all_sub_models: list[IiyamaGaoEphemerisModel] = []
    all_sub_sens_t: list[np.ndarray] = []
    sub_windows: list[tuple[int, int]] = []

    with spice_kernels(extra_kernels=[cache.spk_path]):
        for w0, w1 in windows_min:
            cur = w0
            while cur < w1:
                nxt = cur + seg_min
                ts = float(cache.t_grid_1m[cur])
                te = float(cache.t_grid_1m[nxt])
                tm = 0.5 * (ts + te)
                t_fit = chebyshev_lobatto_epochs(ts, te, min(seg_min, 2_160))
                rm_f, vm_f = _sample_mci_states(cache.orbit.naif_id, t_fit)
                rp_f, _ = transform_mci_to_pa(t_fit, rm_f, vm_f)
                rm_m, vm_m = _sample_mci_states(cache.orbit.naif_id, np.array([tm]))
                rpai_m, vpai_m = transform_mci_to_pai(np.array([tm]), rm_m, vm_m)

                mod = fit_iiyama_gao(
                    t_fit,
                    rp_f,
                    mode=ig_mode,
                    cheby_order=cheby_order,
                    r_pai_mid_m=rpai_m[0],
                    v_pai_mid_mps=vpai_m[0],
                    rcond=1e-6,
                )
                all_sub_models.append(mod)
                all_sub_sens_t.append(t_fit[:: max(1, len(t_fit) // 120)])
                sub_windows.append((cur, nxt))
                cur = nxt

    n_sub_per_arc = len(all_sub_models) // len(windows_min)
    dec, ig_b_seg, off_b_seg, rice_b_seg, _ = _quantize_encode_decode_models(
        all_sub_models,  # type: ignore[arg-type]
        all_sub_sens_t,
        delta_pos_m=delta_pos_m,
        include_frequencies=True,
        use_physical_bounds=True,
        margin_bits_unbounded=1,
    )
    upos, uvel, _, _ = _eval_models_in_pa(cache, all_sub_models, sub_windows, is_pa_native=True)  # type: ignore[arg-type]
    qpos, qvel, _, _ = _eval_models_in_pa(cache, dec, sub_windows, is_pa_native=True)
    return {
        "scheme": f"PW-IG ({seg_hours:.0f}h)",
        "mode": ig_mode,
        "order": cheby_order,
        "n_segments_per_arc": n_sub_per_arc,
        "delta_x_m": delta_pos_m,
        "n_params_per_arc": n_sub_per_arc * all_sub_models[0].total_parameters(),
        "unquant_pos_p95_m": upos,
        "unquant_vel_p95_mms": uvel,
        "quant_pos_p95_m": qpos,
        "quant_vel_p95_mms": qvel,
        "ig_bits_per_arc": n_sub_per_arc * ig_b_seg,
        "offset_bits_per_arc": n_sub_per_arc * off_b_seg,
        "rice_bits_per_arc": n_sub_per_arc * rice_b_seg,
        "eval_ops_total": all_sub_models[0].eval_ops_count()["total"],
    }


def _fit_pw_cart_cheb_window(
    cache: OrbitTruthCache,
    windows_min: list[tuple[int, int]],
    seg_hours: float,
    degree: int,
    delta_pos_m: float,
) -> dict[str, Any]:
    """Fit piecewise Cartesian Chebyshev (6 h segments in MCI) and evaluate in PA."""
    seg_min = int(round(seg_hours * 60.0))
    mods: list[PiecewiseCartesianChebyshevModel] = []
    sens_ts: list[np.ndarray] = []
    for w0, w1 in windows_min:
        n_seg = (w1 - w0) // seg_min
        traj_f = cache.slice_traj_mci(w0, w1, stride=1)
        mods.append(fit_cartesian_chebyshev(traj_f, degree=degree, n_segments=n_seg))
        sens_ts.append(traj_f.times_et[:: max(1, len(traj_f.times_et) // 400)])

    dec, ig_b, off_b, rice_b, _ = _quantize_encode_decode_models(
        mods,  # type: ignore[arg-type]
        sens_ts,
        delta_pos_m=delta_pos_m,
        include_frequencies=False,
        use_physical_bounds=False,
        margin_bits_unbounded=1,
    )
    upos, uvel, _, _ = _eval_models_in_pa(cache, mods, windows_min, is_pa_native=False)  # type: ignore[arg-type]
    qpos, qvel, _, _ = _eval_models_in_pa(cache, dec, windows_min, is_pa_native=False)
    return {
        "scheme": f"PW-CartCheb ({seg_hours:.0f}h)",
        "degree": degree,
        "n_segments_per_arc": mods[0].n_segments,
        "delta_x_m": delta_pos_m,
        "n_params_per_arc": mods[0].total_parameters(),
        "unquant_pos_p95_m": upos,
        "unquant_vel_p95_mms": uvel,
        "quant_pos_p95_m": qpos,
        "quant_vel_p95_mms": qvel,
        "ig_bits_per_arc": ig_b,
        "offset_bits_per_arc": off_b,
        "rice_bits_per_arc": rice_b,
        "eval_ops_total": 3 * (2 * degree + 2) + 3 * (3 * degree),
    }


def _fit_time_modulated_window(
    cache: OrbitTruthCache,
    cat_window_min: tuple[int, int],
    eval_windows_min: list[tuple[int, int]],
    *,
    scheme_name: str,
    total_freqs: int,
    amp_order: int,
    phase_order: int,
    poly_order: int,
    delta_pos_m: float,
    fit_stride: int = 2,
    zyz_coeffs_per_arc: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Fit Eq-Four / Eq-Mod-Time with an out-of-sample catalog from ``cat_window_min``."""
    traj_cat = cache.slice_traj_mci(cat_window_min[0], cat_window_min[1], stride=fit_stride)
    cat = extract_equinoctial_frequency_catalog(
        traj_cat,
        total_freqs=total_freqs,
        amp_order=amp_order,
        poly_order=poly_order,
        min_freqs_per_elem=2,
        max_freqs_per_elem=max(36, total_freqs // 2),
        step=2,
    )
    mods: list[EquinoctialEphemerisModel] = []
    sens_ts: list[np.ndarray] = []
    for w0, w1 in eval_windows_min:
        tf = cache.slice_traj_mci(w0, w1, stride=fit_stride)
        mod = canonicalize_equinoctial_model(
            fit_equinoctial_with_frequencies(
                tf, cat, amp_order=amp_order, phase_order=phase_order, poly_order=poly_order
            )
        )
        mods.append(mod)
        sens_ts.append(tf.times_et[:: max(1, len(tf.times_et) // 250)])

    dec, ig_b, off_b, rice_b, _ = _quantize_encode_decode_models(
        mods,  # type: ignore[arg-type]
        sens_ts,
        delta_pos_m=delta_pos_m,
        include_frequencies=False,
        use_physical_bounds=False,
        margin_bits_unbounded=1,
    )
    upos, uvel, _, _ = _eval_models_in_pa(cache, mods, eval_windows_min, is_pa_native=False)  # type: ignore[arg-type]
    qpos, qvel, _, _ = _eval_models_in_pa(cache, dec, eval_windows_min, is_pa_native=False)
    row_out: dict[str, Any] = {
        "scheme": scheme_name,
        "total_freqs": total_freqs,
        "amp_order": amp_order,
        "phase_order": phase_order,
        "poly_order": poly_order,
        "delta_x_m": delta_pos_m,
        "n_params_per_arc": mods[0].total_parameters(include_frequencies=False),
        "max_cond": max(m.max_condition_number for m in mods),
        "unquant_pos_p95_m": upos,
        "unquant_vel_p95_mms": uvel,
        "quant_pos_p95_m": qpos,
        "quant_vel_p95_mms": qvel,
        "ig_bits_per_arc": ig_b,
        "offset_bits_per_arc": off_b,
        "rice_bits_per_arc": rice_b,
        "eval_ops_total": mods[0].eval_ops_count()["total"],
    }
    if zyz_coeffs_per_arc is not None:
        qpos_z, qvel_z, _, _ = _eval_models_in_pa(
            cache,
            dec,
            eval_windows_min,
            is_pa_native=False,
            zyz_coeffs_per_arc=zyz_coeffs_per_arc,
        )
        row_out["quant_pos_p95_with_zyz_m"] = qpos_z
        row_out["quant_vel_p95_with_zyz_mms"] = qvel_z
    return row_out


def _fit_anomaly_modulated_window(
    cache: OrbitTruthCache,
    eval_windows_min: list[tuple[int, int]],
    *,
    scheme_name: str,
    harmonics_e: list[int],
    harmonics_slow: list[int] | None,
    amp_orders: int | list[int],
    poly_order: int,
    delta_pos_m: float,
    carrier_type: CarrierType = "eccentric",
    fit_stride: int = 2,
    zyz_coeffs_per_arc: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Fit Eq-Mod-E across multi-day windows, quantize (including 4 carrier params), verify PA."""
    mods: list[AnomalyModulatedEphemerisModel] = []
    sens_ts: list[np.ndarray] = []
    for w0, w1 in eval_windows_min:
        tf = cache.slice_traj_mci(w0, w1, stride=fit_stride)
        mod = fit_equinoctial_anomaly_modulated(
            tf,
            harmonics_e=harmonics_e,
            harmonics_slow=harmonics_slow,
            amp_orders=amp_orders,
            poly_order=poly_order,
            carrier_type=carrier_type,
        )
        mods.append(mod)
        sens_ts.append(tf.times_et[:: max(1, len(tf.times_et) // 250)])

    dec, ig_b, off_b, rice_b, _ = _quantize_encode_decode_models(
        mods,  # type: ignore[arg-type]
        sens_ts,
        delta_pos_m=delta_pos_m,
        include_frequencies=True,
        use_physical_bounds=True,
        margin_bits_unbounded=1,
    )
    upos, uvel, _, _ = _eval_models_in_pa(cache, mods, eval_windows_min, is_pa_native=False)  # type: ignore[arg-type]
    qpos, qvel, _, _ = _eval_models_in_pa(cache, dec, eval_windows_min, is_pa_native=False)
    row_out: dict[str, Any] = {
        "scheme": scheme_name,
        "carrier_type": carrier_type,
        "n_harmonics": len(harmonics_e),
        "amp_orders": amp_orders,
        "poly_order": poly_order,
        "delta_x_m": delta_pos_m,
        "n_params_per_arc": mods[0].total_parameters(include_frequencies=True),
        "max_cond": max(m.max_condition_number for m in mods),
        "unquant_pos_p95_m": upos,
        "unquant_vel_p95_mms": uvel,
        "quant_pos_p95_m": qpos,
        "quant_vel_p95_mms": qvel,
        "ig_bits_per_arc": ig_b,
        "offset_bits_per_arc": off_b,
        "rice_bits_per_arc": rice_b,
        "eval_ops_total": mods[0].eval_ops_count()["total"],
    }
    if zyz_coeffs_per_arc is not None:
        qpos_z, qvel_z, _, _ = _eval_models_in_pa(
            cache,
            dec,
            eval_windows_min,
            is_pa_native=False,
            zyz_coeffs_per_arc=zyz_coeffs_per_arc,
        )
        row_out["quant_pos_p95_with_zyz_m"] = qpos_z
        row_out["quant_vel_p95_with_zyz_mms"] = qvel_z
    return row_out


def _run_short_arc_boundary(caches: dict[str, OrbitTruthCache]) -> dict[str, Any]:
    """Document the honest <=6 h short-arc crossover: Iiyama & Gao PA vs Eq-Cheb."""
    fit_min = 360
    results: dict[str, Any] = {}
    ig_ord_map = {
        "polar_6h": 16,
        "elfo_12h_lnss": 12,
        "elfo_24h_lcns": 12,
        "elfo_30h_lcrns": 13,
    }
    for orb_name in _ORBIT_ORDER:
        cache = caches[orb_name]
        t_kep = 2.0 * math.pi * math.sqrt(((cache.orbit.a_km * 1_000.0) ** 3) / GRGM900C_MU_M3S2)
        step_m = max(1, int(round(t_kep / (30.0 * 60.0))))
        windows = [(i * step_m, i * step_m + fit_min) for i in range(30)]

        ig_ord = ig_ord_map[orb_name]
        ig_mode: IiyamaGaoMode = "oe_cheby" if orb_name == "polar_6h" else "oe_cheby_fourier"
        ig_mods: list[IiyamaGaoEphemerisModel] = []
        ig_sens_t: list[np.ndarray] = []
        with spice_kernels(extra_kernels=[cache.spk_path]):
            for w0, w1 in windows:
                ts, te = float(cache.t_grid_1m[w0]), float(cache.t_grid_1m[w1])
                tm = 0.5 * (ts + te)
                t_fit = chebyshev_lobatto_epochs(ts, te, fit_min)
                rm_f, vm_f = _sample_mci_states(cache.orbit.naif_id, t_fit)
                rp_f, _ = transform_mci_to_pa(t_fit, rm_f, vm_f)
                rm_m, vm_m = _sample_mci_states(cache.orbit.naif_id, np.array([tm]))
                rpai_m, vpai_m = transform_mci_to_pai(np.array([tm]), rm_m, vm_m)
                ig_mods.append(
                    fit_iiyama_gao(
                        t_fit,
                        rp_f,
                        mode=ig_mode,
                        cheby_order=ig_ord,
                        r_pai_mid_m=rpai_m[0],
                        v_pai_mid_mps=vpai_m[0],
                        rcond=1e-6,
                    )
                )
                ig_sens_t.append(t_fit[::3])

        dec_ig, ig_b, off_b, _, _ = _quantize_encode_decode_models(
            ig_mods,  # type: ignore[arg-type]
            ig_sens_t,
            delta_pos_m=0.01,
            include_frequencies=True,
            use_physical_bounds=True,
        )
        q_pos_ig, q_vel_ig, _, _ = _eval_models_in_pa(cache, dec_ig, windows, is_pa_native=True)

        # Equal-param / equal-bit Eq-Cheb deg=8 (54 params)
        eq_mods: list[EquinoctialEphemerisModel] = []
        eq_sens_t: list[np.ndarray] = []
        for w0, w1 in windows:
            tf = cache.slice_traj_mci(w0, w1, stride=1)
            eq_mods.append(
                canonicalize_equinoctial_model(fit_equinoctial_chebyshev(tf, poly_order=8))
            )
            eq_sens_t.append(tf.times_et[::3])
        dec_eq, eq_b, eq_off_b, _, _ = _quantize_encode_decode_models(
            eq_mods,  # type: ignore[arg-type]
            eq_sens_t,
            delta_pos_m=0.05,
            include_frequencies=False,
        )
        q_pos_eq, q_vel_eq, _, _ = _eval_models_in_pa(cache, dec_eq, windows, is_pa_native=False)

        results[orb_name] = {
            "fit_min": fit_min,
            "iiyama_gao": {
                "mode": ig_mode,
                "order": ig_ord,
                "n_params": ig_mods[0].total_parameters(),
                "quant_pos_p95_m": q_pos_ig,
                "quant_vel_p95_mms": q_vel_ig,
                "ig_bits": ig_b,
                "offset_bits": off_b,
            },
            "eq_cheb_deg8": {
                "n_params": eq_mods[0].total_parameters(False),
                "quant_pos_p95_m": q_pos_eq,
                "quant_vel_p95_mms": q_vel_eq,
                "ig_bits": eq_b,
                "offset_bits": eq_off_b,
            },
        }
    return results


def _run_experiment1_pareto(
    caches: dict[str, OrbitTruthCache],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Experiment 1: Intermediate (5-7 d) Pareto fronts & 15-day almanac replacement."""
    intermediate: dict[str, list[dict[str, Any]]] = {}

    # Setup windows per orbit: exact integer days inside 35-day cache.
    specs = [
        (
            "polar_6h",
            7.0,
            (0, 7 * 1440),
            [(s * 7 * 1440, (s + 1) * 7 * 1440) for s in range(1, 5)],
        ),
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

    for orb_name, dur_days, cat_w, eval_ws in specs:
        cache = caches[orb_name]
        rows: list[dict[str, Any]] = []

        # 1) Piecewise Iiyama & Gao (6 h and 12 h segments)
        for seg_h, orders, dx in [
            (6.0, (6, 8, 10, 12, 16) if orb_name != "elfo_30h_lcrns" else (6, 8, 10, 13), 0.1),
            (12.0, (6, 10, 14), 0.1),
        ]:
            for ord_ in orders:
                row = _fit_pw_ig_window(cache, eval_ws, seg_h, ord_, dx)
                row["arc_days"] = dur_days
                rows.append(row)

        # 2) Piecewise Cartesian Chebyshev (6 h segments)
        for deg in (8, 10, 12, 14):
            row = _fit_pw_cart_cheb_window(cache, eval_ws, 6.0, deg, 0.2)
            row["arc_days"] = dur_days
            rows.append(row)

        # 3) Unmodulated Eq-Four (0,0) and Chebyshev-modulated Eq-Mod-Time (1,0)
        for tfreq in (30, 60, 90):
            row_f = _fit_time_modulated_window(
                cache,
                cat_w,
                eval_ws,
                scheme_name="Eq-Four (0,0)",
                total_freqs=tfreq,
                amp_order=0,
                phase_order=0,
                poly_order=6,
                delta_pos_m=0.2,
                fit_stride=2,
            )
            row_f["arc_days"] = dur_days
            rows.append(row_f)

        for tfreq, dx in [(24, 0.2), (36, 0.2), (48, 0.2), (60, 0.2), (90, 0.2), (90, 0.05)]:
            row_t = _fit_time_modulated_window(
                cache,
                cat_w,
                eval_ws,
                scheme_name="Eq-Mod-Time (1,0)",
                total_freqs=tfreq,
                amp_order=1,
                phase_order=0,
                poly_order=6,
                delta_pos_m=dx,
                fit_stride=2,
            )
            row_t["arc_days"] = dur_days
            rows.append(row_t)

        # 4) Sundman Eccentric-Anomaly Chebyshev-modulated (Eq-Mod-E)
        if orb_name == "polar_6h":
            anom_configs = [
                (list(range(1, 7)), None, 1, 6, 0.2),
                (list(range(1, 9)), None, 1, 6, 0.2),
                (list(range(1, 11)), None, 1, 6, 0.2),
            ]
        elif orb_name == "elfo_12h_lnss":
            anom_configs = [
                (list(range(1, 7)), None, 2, 8, 0.2),
                (list(range(1, 9)), None, 2, 8, 0.2),
                (list(range(1, 11)), None, [3, 3, 3, 3, 2, 2, 1, 1, 1, 1], 8, 0.2),
                (list(range(1, 11)), None, [3, 3, 3, 3, 2, 2, 1, 1, 1, 1], 8, 0.05),
                (list(range(1, 11)), None, 3, 8, 0.1),
                (list(range(1, 13)), None, [4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2], 9, 0.05),
            ]
        else:
            anom_configs = [
                (list(range(1, 7)), None, 2, 7, 0.5),
                (list(range(1, 9)), None, 2, 8, 0.2),
                (list(range(1, 11)), None, 2, 8, 0.2),
                (list(range(1, 11)), None, [3, 3, 3, 3, 2, 2, 2, 2, 1, 1], 8, 0.2),
                (list(range(1, 11)), None, [3, 3, 3, 3, 2, 2, 2, 2, 1, 1], 8, 0.05),
                (list(range(1, 13)), None, [4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1], 9, 0.05),
            ]
            if orb_name == "elfo_30h_lcrns":
                anom_configs.extend(
                    [
                        (
                            list(range(1, 15)),
                            None,
                            [4, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1, 1],
                            10,
                            0.05,
                        ),
                        (
                            list(range(1, 17)),
                            None,
                            [4, 4, 4, 4, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1],
                            11,
                            0.05,
                        ),
                    ]
                )

        for h_e, h_s, a_ord, p_ord, dx in anom_configs:
            row_a = _fit_anomaly_modulated_window(
                cache,
                eval_ws,
                scheme_name="Eq-Mod-E",
                harmonics_e=h_e,
                harmonics_slow=h_s,
                amp_orders=a_ord,
                poly_order=p_ord,
                delta_pos_m=dx,
                carrier_type="eccentric",
                fit_stride=2,
            )
            row_a["arc_days"] = dur_days
            rows.append(row_a)

        intermediate[orb_name] = rows
        print(f"  Exp 1 intermediate Pareto done for {orb_name} ({len(rows)} configs)")

    # 15-day Almanac comparison: strictly out-of-sample 15-day catalog (days 0..15)
    # and 2 staggered out-of-sample 15-day evaluation windows (days 15..30, 20..35).
    almanac_15d: dict[str, list[dict[str, Any]]] = {}
    cat_w15 = (0, 15 * 1440)
    w15 = [(15 * 1440, 30 * 1440), (20 * 1440, 35 * 1440)]
    for orb_name in ("polar_6h", "elfo_12h_lnss", "elfo_30h_lcrns"):
        cache = caches[orb_name]
        rows15: list[dict[str, Any]] = []
        if orb_name == "polar_6h":
            for tfreq, ma in [(30, 1), (60, 1), (90, 1), (60, 2), (90, 2)]:
                rows15.append(
                    _fit_time_modulated_window(
                        cache,
                        cat_w15,
                        w15,
                        scheme_name=f"Eq-Mod-Time ({ma},0)",
                        total_freqs=tfreq,
                        amp_order=ma,
                        phase_order=0,
                        poly_order=6,
                        delta_pos_m=0.2,
                        fit_stride=4,
                    )
                )
        else:
            # 2-angle (E_bar + 2*w_sid*t) sideband expansion over 15 days
            h_e_side = [0] + [k1 for k1 in range(1, 5) for _ in (-1, 0, 1)] + list(range(5, 11))
            h_s_side = [1] + [ks for _ in range(1, 5) for ks in (-1, 0, 1)] + [0] * 6
            for ma_s, dx in [(1, 1.0), (2, 0.5)]:
                rows15.append(
                    _fit_anomaly_modulated_window(
                        cache,
                        w15,
                        scheme_name="Eq-Mod-E (2-angle +2wsid)",
                        harmonics_e=h_e_side,
                        harmonics_slow=h_s_side,
                        amp_orders=ma_s,
                        poly_order=8,
                        delta_pos_m=dx,
                        carrier_type="eccentric",
                        fit_stride=4,
                    )
                )
        # Single-segment CartCheb & IG reference point at ~255-300 params on 15 d
        rows15.append(_fit_pw_ig_window(cache, w15, 360.0, 20, 1.0))
        rows15.append(_fit_pw_cart_cheb_window(cache, w15, 120.0, 16, 1.0))
        almanac_15d[orb_name] = rows15

    return intermediate, almanac_15d


def _run_experiment2_ablations(caches: dict[str, OrbitTruthCache]) -> dict[str, Any]:
    """Run Experiment 2: carrier ablation, (m_A, m_phi) vs Poisson, and Nyquist rule."""
    # 1) Carrier ablation across 4 orbits at identical parameters (unquantized PA fit + kappa).
    carrier_rows: list[dict[str, Any]] = []
    specs = [
        ("elfo_30h_lcrns", 5.0, list(range(1, 11)), 2, 8),
        ("elfo_30h_lcrns", 7.0, list(range(1, 11)), 3, 8),
        ("elfo_24h_lcns", 5.0, list(range(1, 11)), 2, 8),
        ("elfo_12h_lnss", 5.0, list(range(1, 11)), 2, 8),
        ("polar_6h", 7.0, list(range(1, 9)), 1, 6),
    ]
    for orb_name, dur_days, h_e, ma, p_ord in specs:
        cache = caches[orb_name]
        m1 = int(round(dur_days * 1_440))
        tf = cache.slice_traj_mci(0, m1, stride=2)
        for c_type in ("mean", "true", "eccentric"):
            mod = fit_equinoctial_anomaly_modulated(
                tf,
                harmonics_e=h_e,
                amp_orders=ma,
                poly_order=p_ord,
                carrier_type=c_type,  # type: ignore[arg-type]
            )
            pos_p95, vel_p95, _, _ = _eval_models_in_pa(
                cache, [mod], [(0, m1)], is_pa_native=False
            )
            carrier_rows.append(
                {
                    "orbit": orb_name,
                    "dur_days": dur_days,
                    "carrier_type": c_type,
                    "n_params": mod.total_parameters(),
                    "pos_p95_m": pos_p95,
                    "vel_p95_mms": vel_p95,
                    "max_cond": mod.max_condition_number,
                }
            )

    # 2) Modulation (m_A, m_phi) vs Poisson conditioning on polar_6h (7d) at ~160-190 params
    mod_ablation: dict[str, list[dict[str, Any]]] = {"polar_6h_7d": [], "elfo_30h_5d": []}
    c_pol = caches["polar_6h"]
    cat_pol = extract_equinoctial_frequency_catalog(
        c_pol.slice_traj_mci(0, 7 * 1440, stride=2),
        total_freqs=30,
        amp_order=1,
        poly_order=6,
    )
    # Same 4 out-of-sample 7-day windows (days 7..35) as the Pareto sweep
    w_pol = [(s * 7 * 1440, (s + 1) * 7 * 1440) for s in range(1, 5)]
    for label, total_f, ma, mp, is_poisson in [
        ("Fourier (0,0) F=60", 60, 0, 0, False),
        ("ChebMod (1,0) F=30", 30, 1, 0, False),
        ("ChebMod (2,0) F=20", 20, 2, 0, False),
        ("PhaseMod (0,1) F=40", 40, 0, 1, False),
        ("BothMod (1,1) F=24", 24, 1, 1, False),
        ("Poisson (1,0) F=30", 30, 1, 0, True),
        ("Poisson (2,0) F=20", 20, 2, 0, True),
    ]:
        cat_use = extract_equinoctial_frequency_catalog(
            c_pol.slice_traj_mci(0, 7 * 1440, stride=2),
            total_freqs=total_f,
            amp_order=ma,
            poly_order=6,
        ) if total_f != 30 else cat_pol
        mods_p = []
        sens_p = []
        for w0, w1 in w_pol:
            tf = c_pol.slice_traj_mci(w0, w1, stride=2)
            # Fair equal-P comparison: both Chebyshev and monomial Poisson use the
            # exact same out-of-sample frequency catalog and frequency accounting.
            mod = canonicalize_equinoctial_model(
                fit_equinoctial_with_frequencies(
                    tf,
                    cat_use,
                    amp_order=ma,
                    phase_order=mp,
                    poly_order=6,
                    basis="poisson" if is_poisson else "chebyshev",
                    reg_phase=1e-6,
                    max_nfev=30,
                )
            )
            mods_p.append(mod)
            sens_p.append(tf.times_et[::6])
        dec_p, ig_b, off_b, _, _ = _quantize_encode_decode_models(
            mods_p,  # type: ignore[arg-type]
            sens_p,
            delta_pos_m=0.2,
            include_frequencies=False,
        )
        upos, uvel, _, _ = _eval_models_in_pa(c_pol, mods_p, w_pol, is_pa_native=False)  # type: ignore[arg-type]
        qpos, qvel, _, _ = _eval_models_in_pa(c_pol, dec_p, w_pol, is_pa_native=False)
        mod_ablation["polar_6h_7d"].append(
            {
                "label": label,
                "n_params": mods_p[0].total_parameters(include_frequencies=False),
                "max_cond": max(m.max_condition_number for m in mods_p),
                "unquant_pos_p95_m": upos,
                "unquant_vel_p95_mms": uvel,
                "quant_pos_p95_m": qpos,
                "quant_vel_p95_mms": qvel,
                "ig_bits": ig_b,
                "offset_bits": off_b,
            }
        )

    # Same conditioning check for Poisson vs Chebyshev modulation on 5d 30h ELFO (mA=1,2,3)
    c30 = caches["elfo_30h_lcrns"]
    tf30 = c30.slice_traj_mci(0, 5 * 1440, stride=2)
    cat30 = extract_equinoctial_frequency_catalog(tf30, total_freqs=36, amp_order=1, poly_order=6)
    for is_p in (False, True):
        for ma in (1, 2, 3):
            basis = "poisson" if is_p else "chebyshev"
            mod = fit_equinoctial_with_frequencies(
                tf30, cat30, amp_order=ma, poly_order=6, basis=basis  # type: ignore[arg-type]
            )
            upos, uvel, _, _ = _eval_models_in_pa(c30, [mod], [(0, 5 * 1440)], is_pa_native=False)
            mod_ablation["elfo_30h_5d"].append(
                {
                    "label": f"{basis} m_A={ma}",
                    "n_params": mod.total_parameters(False),
                    "max_cond": mod.max_condition_number,
                    "unquant_pos_p95_m": upos,
                    "unquant_vel_p95_mms": uvel,
                }
            )

    # 3) Nyquist modulation rule sweep on 30h ELFO: m_A = 0..5 across N_orb = 1..5.6
    nyquist_rows: list[dict[str, Any]] = []
    t_orb_days = 30.0048 / 24.0
    for n_orb_target in (1.0, 2.0, 3.0, 4.0, 5.6):
        m_end = int(round(n_orb_target * t_orb_days * 1440.0))
        tf_n = c30.slice_traj_mci(0, m_end, stride=2)
        for ma in range(6):
            mod_n = fit_equinoctial_anomaly_modulated(
                tf_n,
                harmonics_e=list(range(1, 11)),
                amp_orders=ma,
                poly_order=6,
                carrier_type="eccentric",
            )
            pos_n, vel_n, _, _ = _eval_models_in_pa(c30, [mod_n], [(0, m_end)], is_pa_native=False)
            nyquist_rows.append(
                {
                    "n_orbits": n_orb_target,
                    "m_A": ma,
                    "ratio_mA_per_orbit": ma / n_orb_target,
                    "max_cond": mod_n.max_condition_number,
                    "pos_p95_m": pos_n,
                    "vel_p95_mms": vel_n,
                }
            )

    return {
        "carrier_ablation": carrier_rows,
        "modulation_ablation": mod_ablation,
        "nyquist_sweep": nyquist_rows,
    }


def _run_experiment3_multiweek_coding(caches: dict[str, OrbitTruthCache]) -> dict[str, Any]:
    """Experiment 3: Multi-week consecutive segments (25-28 d) + predictive coding."""
    results: dict[str, Any] = {}

    # 1) Polar 6h: 4 consecutive 7-day arcs (days 7..35 = 28 days)
    c_pol = caches["polar_6h"]
    w_pol = [(s * 7 * 1440, (s + 1) * 7 * 1440) for s in range(1, 5)]
    cat_pol = extract_equinoctial_frequency_catalog(
        c_pol.slice_traj_mci(0, 7 * 1440, stride=2),
        total_freqs=60,
        amp_order=1,
        poly_order=6,
        min_freqs_per_elem=2,
        max_freqs_per_elem=36,
        step=2,
    )
    mods_pol = [
        canonicalize_equinoctial_model(
            fit_equinoctial_with_frequencies(
                c_pol.slice_traj_mci(w0, w1, stride=2), cat_pol, amp_order=1, poly_order=6
            )
        )
        for w0, w1 in w_pol
    ]
    pw_ig_pol = _fit_pw_ig_window(c_pol, w_pol, 6.0, 16, 0.01)

    # 2) Polar 6h (14 x 2 d = 28 d): demonstrates header amortization over longer sequences
    w_p2 = [(s * 2 * 1440, (s + 1) * 2 * 1440) for s in range(1, 15)]
    cat_p2 = extract_equinoctial_frequency_catalog(
        c_pol.slice_traj_mci(0, 2 * 1440, stride=2),
        total_freqs=48,
        amp_order=1,
        poly_order=6,
    )
    mods_p2 = [
        canonicalize_equinoctial_model(
            fit_equinoctial_with_frequencies(
                c_pol.slice_traj_mci(w0, w1, stride=2), cat_p2, amp_order=1, poly_order=6
            )
        )
        for w0, w1 in w_p2
    ]
    pw_ig_p2 = _fit_pw_ig_window(c_pol, w_p2, 6.0, 16, 0.01)

    # 3) ELFO 12h LNSS: 5 consecutive 5-day arcs (days 0..25 = 25 days, LNIS v5 compliant)
    c_12 = caches["elfo_12h_lnss"]
    w_12 = [(s * 5 * 1440, (s + 1) * 5 * 1440) for s in range(5)]
    mods_12 = [
        fit_equinoctial_anomaly_modulated(
            c_12.slice_traj_mci(w0, w1, stride=2),
            harmonics_e=list(range(1, 13)),
            amp_orders=[4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2],
            poly_order=9,
            carrier_type="eccentric",
        )
        for w0, w1 in w_12
    ]
    pw_ig_12 = _fit_pw_ig_window(c_12, w_12, 6.0, 12, 0.01)

    # 4) ELFO 30h LCRNS: 4 consecutive 7-day arcs (days 7..35 = 28 days, LNIS v5 compliant)
    c_30 = caches["elfo_30h_lcrns"]
    w_30 = [(s * 7 * 1440, (s + 1) * 7 * 1440) for s in range(1, 5)]
    mods_30 = [
        fit_equinoctial_anomaly_modulated(
            c_30.slice_traj_mci(w0, w1, stride=2),
            harmonics_e=list(range(1, 15)),
            amp_orders=[4, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1, 1],
            poly_order=10,
            carrier_type="eccentric",
        )
        for w0, w1 in w_30
    ]
    pw_ig_30 = _fit_pw_ig_window(c_30, w_30, 6.0, 13, 0.01)

    # Select strictly LNIS v5 compliant PW-IG baselines (pos <= 40 m AND vel <= 10 mm/s)
    # on the identical multi-week windows (matching Table IV LNIS compliance).
    def _best_pw_ig_lnis(
        c_orb: OrbitTruthCache,
        wins_orb: list[tuple[int, int]],
        cands: list[tuple[float, int, float]],
    ) -> dict[str, Any]:
        fitted = [_fit_pw_ig_window(c_orb, wins_orb, sh, od, dx_c) for sh, od, dx_c in cands]
        compliant = [
            r for r in fitted if r["quant_pos_p95_m"] <= 40.0 and r["quant_vel_p95_mms"] <= 10.0
        ]
        if not compliant:
            raise RuntimeError(f"No LNIS-compliant PW-IG candidate found for {c_orb.orbit.name}")
        return min(compliant, key=lambda r: r["ig_bits_per_arc"])

    pw_ig_lnis_pol = _best_pw_ig_lnis(
        c_pol, w_pol, [(6.0, 12, 2.0), (6.0, 12, 5.0), (6.0, 10, 2.0), (8.0, 14, 2.0)]
    )
    pw_ig_lnis_p2 = _best_pw_ig_lnis(
        c_pol, w_p2, [(6.0, 12, 2.0), (6.0, 12, 5.0), (6.0, 10, 2.0), (8.0, 14, 2.0)]
    )
    pw_ig_lnis_12 = _best_pw_ig_lnis(
        c_12, w_12, [(6.0, 12, 2.0), (6.0, 12, 5.0), (6.0, 10, 2.0), (8.0, 14, 2.0)]
    )
    pw_ig_lnis_30 = _best_pw_ig_lnis(
        c_30, w_30, [(6.0, 8, 5.0), (6.0, 8, 2.0), (6.0, 10, 5.0), (8.0, 10, 2.0)]
    )

    for key, cache, wins, mods, inc_f, dx, arc_days, pw_ig, pw_lnis in [
        ("polar_6h", c_pol, w_pol, mods_pol, False, 0.2, 7.0, pw_ig_pol, pw_ig_lnis_pol),
        ("polar_6h_14x2d", c_pol, w_p2, mods_p2, False, 0.1, 2.0, pw_ig_p2, pw_ig_lnis_p2),
        ("elfo_12h_lnss", c_12, w_12, mods_12, True, 0.1, 5.0, pw_ig_12, pw_ig_lnis_12),
        ("elfo_30h_lcrns", c_30, w_30, mods_30, True, 0.1, 7.0, pw_ig_30, pw_ig_lnis_30),
    ]:
        sens_t = [cache.t_grid_1m[w0 : w1 + 1 : 4] for w0, w1 in wins]
        dec, ig_b, off_b, rice_b, k_max = _quantize_encode_decode_models(
            mods,  # type: ignore[arg-type]
            sens_t,
            delta_pos_m=dx,
            include_frequencies=inc_f,
            use_physical_bounds=inc_f,
        )
        qpos, qvel, _, _ = _eval_models_in_pa(cache, dec, wins, is_pa_native=False)

        _, specs = flatten_model(mods[0], include_frequencies=inc_f)
        q_seq = [
            quantize_model(m, k_max, include_frequencies=inc_f).quantized_ints for m in mods
        ]
        delta_t = arc_days * _DAYS_TO_S
        adapt_bs, mode_counts = encode_adaptive_segment_sequence(
            q_seq,
            specs=specs,
            resolutions_k=k_max,
            delta_t_s=delta_t,
        )
        dec_seq = decode_adaptive_segment_sequence(
            adapt_bs,
            len(q_seq),
            len(q_seq[0]),
            specs=specs,
            resolutions_k=k_max,
            delta_t_s=delta_t,
        )
        if dec_seq != q_seq:
            raise AssertionError(f"Adaptive predictive decode mismatch on {key}.")

        total_days = len(wins) * arc_days
        pred_b_per_arc = adapt_bs.n_bits / len(wins)
        ig_6h_fixed_bday = pw_ig["ig_bits_per_arc"] / arc_days
        ig_6h_offset_bday = pw_ig["offset_bits_per_arc"] / arc_days
        ig_lnis_fixed_bday = pw_lnis["ig_bits_per_arc"] / arc_days
        ig_lnis_offset_bday = pw_lnis["offset_bits_per_arc"] / arc_days
        eq_fixed_bpd = ig_b / arc_days
        off_bpd = off_b / arc_days
        rice_bpd = rice_b / arc_days
        pred_bpd = pred_b_per_arc / arc_days
        best_eqmod_bpd = min(off_bpd, rice_bpd, pred_bpd)
        results[key] = {
            "n_segments": len(wins),
            "arc_days": arc_days,
            "total_days": total_days,
            "delta_x_m": dx,
            "quant_pos_p95_m": qpos,
            "quant_vel_p95_mms": qvel,
            "pw_ig_6h_quant_pos_p95_m": pw_ig["quant_pos_p95_m"],
            "pw_ig_6h_quant_vel_p95_mms": pw_ig["quant_vel_p95_mms"],
            "pw_ig_lnis_quant_pos_p95_m": pw_lnis["quant_pos_p95_m"],
            "pw_ig_lnis_quant_vel_p95_mms": pw_lnis["quant_vel_p95_mms"],
            "bits_per_day": {
                "pw_ig_6h": ig_6h_fixed_bday,
                "pw_ig_6h_offset": ig_6h_offset_bday,
                "pw_ig_lnis_fixed": ig_lnis_fixed_bday,
                "pw_ig_lnis_offset": ig_lnis_offset_bday,
                "eqmod_fixed_ig": eq_fixed_bpd,
                "eqmod_fixed_offset": off_bpd,
                "eqmod_column_rice": rice_bpd,
                "eqmod_adaptive_pred_rice": pred_bpd,
            },
            "bits_per_arc": {
                "eqmod_fixed_ig": ig_b,
                "eqmod_fixed_offset": off_b,
                "eqmod_column_rice": rice_b,
                "eqmod_adaptive_pred_rice": pred_b_per_arc,
            },
            "best_eqmod_bpd": best_eqmod_bpd,
            "pred_mode_counts": mode_counts,
            "reduction_vs_pw_ig_6h": ig_6h_fixed_bday / best_eqmod_bpd,
            "homogeneous_ratios": {
                "fixed_vs_pw_ig_6h_fixed": ig_6h_fixed_bday / eq_fixed_bpd,
                "offset_vs_pw_ig_6h_offset": ig_6h_offset_bday / off_bpd,
                "fixed_vs_pw_ig_lnis_fixed": ig_lnis_fixed_bday / eq_fixed_bpd,
                "offset_vs_pw_ig_lnis_offset": ig_lnis_offset_bday / off_bpd,
            },
        }
    return results


def _run_experiment4_extrapolation(
    caches: dict[str, OrbitTruthCache],
    intermediate: dict[str, Any],
) -> dict[str, Any]:
    """Experiment 4: 10-phase ensemble out-of-arc extrapolation (+10m to +24h) across all 4 orbits.

    Evaluates exact Table III (IG 6h, OE+Cart-Four-u 6h) and Table IV (Eq-Mod) models across
    10 staggered orbital phases per orbit, reporting both median and P95 PA position errors.
    """
    offsets_min = [10, 30, 60, 120, 180, 360, 720, 1_440]
    out: dict[str, Any] = {}
    omega_m = 2.0 * math.pi / (27.321661 * _DAYS_TO_S)

    orb_specs: list[tuple[str, float, int, IiyamaGaoMode, int | None]] = [
        ("polar_6h", 7.0, 21, "oe_cheby", None),
        ("elfo_12h_lnss", 5.0, 13, "oe_cheby_fourier", 6),
        ("elfo_24h_lcns", 5.0, 13, "oe_cheby_fourier", 6),
        ("elfo_30h_lcrns", 7.0, 15, "oe_cheby_fourier", 7),
    ]

    for orb_name, arc_days, ig_ord, ig_mode, cm_p in orb_specs:
        cache = caches[orb_name]
        best_eq = _best_under_lnis(
            [r for r in intermediate[orb_name] if r["scheme"].startswith("Eq-Mod")]
        )
        t_orb_m = int(
            round(
                2.0 * math.pi * math.sqrt(((cache.orbit.a_km * 1e3) ** 3) / GRGM900C_MU_M3S2) / 60.0
            )
        )
        # 10 staggered start epochs covering both orbital phase (perilune..apolune) and lunar phase
        # For polar_6h, start at day 7 so all arcs are strictly out-of-sample from days 0..7 catalog
        base_offset = 7 * 1_440 if orb_name == "polar_6h" else 0
        starts = [
            base_offset + int(round(i * (t_orb_m / 10.0) + (i % 5) * 1_440)) for i in range(10)
        ]
        span_m = int(round(arc_days * 1_440))

        polar_cat = None
        if orb_name == "polar_6h":
            tf_pol = int(best_eq["total_freqs"])
            polar_cat = extract_equinoctial_frequency_catalog(
                cache.slice_traj_mci(0, 7 * 1440, stride=2),
                total_freqs=tf_pol,
                amp_order=int(best_eq["amp_order"]),
                poly_order=int(best_eq["poly_order"]),
                min_freqs_per_elem=2,
                max_freqs_per_elem=max(36, tf_pol // 2),
                step=2,
            )

        err_ig: list[np.ndarray] = []
        err_cm: list[np.ndarray] = []
        err_eq: list[np.ndarray] = []

        for w0 in starts:
            w1 = w0 + span_m
            ext_idx = [w1 + dm for dm in offsets_min]
            t_ext = cache.t_grid_1m[ext_idx]
            rp_true = cache.r_pa_1m[ext_idx]

            # 1) IG 6 h ending at w1
            ts, te = float(cache.t_grid_1m[w1 - 360]), float(cache.t_grid_1m[w1])
            tm = 0.5 * (ts + te)
            with spice_kernels(extra_kernels=[cache.spk_path]):
                t_fit = chebyshev_lobatto_epochs(ts, te, 360)
                rm_f, vm_f = _sample_mci_states(cache.orbit.naif_id, t_fit)
                rp_f, _ = transform_mci_to_pa(t_fit, rm_f, vm_f)
                rm_m, vm_m = _sample_mci_states(cache.orbit.naif_id, np.array([tm]))
                rpai_m, vpai_m = transform_mci_to_pai(np.array([tm]), rm_m, vm_m)
            mod_ig = fit_iiyama_gao(
                t_fit,
                rp_f,
                mode=ig_mode,
                cheby_order=ig_ord,
                r_pai_mid_m=rpai_m[0],
                v_pai_mid_mps=vpai_m[0],
                rcond=1e-5,
            )
            r_ig, _ = mod_ig.evaluate_cartesian(t_ext)
            err_ig.append(np.linalg.norm(r_ig - rp_true, axis=1))

            # 2) OE+Cart-Four-u 6 h (LNIS budget, rcond=1e-5) ending at w1 on ELFOs
            if cm_p is not None:
                mod_cm = fit_cartesian_modulated(
                    t_fit,
                    rp_f,
                    carrier_mode="oe_u",
                    poly_order=cm_p,
                    harmonics=[1, 2, 3],
                    amp_order=0,
                    r_pai_mid_m=rpai_m[0],
                    v_pai_mid_mps=vpai_m[0],
                    rcond=1e-5,
                )
                r_cm, _ = mod_cm.evaluate_cartesian(t_ext)
                err_cm.append(np.linalg.norm(r_cm - rp_true, axis=1))

            # 3) Exact Table IV Eq-Mod ending at w1
            tf_long = cache.slice_traj_mci(w0, w1, stride=4)
            if orb_name == "polar_6h":
                assert polar_cat is not None
                mod_long: EphemerisModel = canonicalize_equinoctial_model(
                    fit_equinoctial_with_frequencies(
                        tf_long,
                        polar_cat,
                        amp_order=int(best_eq["amp_order"]),
                        poly_order=int(best_eq["poly_order"]),
                    )
                )
            else:
                a_ord = best_eq["amp_orders"]
                mod_long = fit_equinoctial_anomaly_modulated(
                    tf_long,
                    harmonics_e=list(range(1, len(a_ord) + 1)),
                    amp_orders=a_ord,
                    poly_order=int(best_eq["poly_order"]),
                    carrier_type="eccentric",
                    w_slow_rad_s=omega_m,
                )

            e_one = np.full(len(offsets_min), np.nan, dtype=np.float64)
            for oi in range(len(offsets_min)):
                try:
                    r_eq, v_eq = mod_long.evaluate_cartesian(t_ext[oi : oi + 1])
                    with spice_kernels():
                        rp_eq, _ = transform_mci_to_pa(t_ext[oi : oi + 1], r_eq, v_eq)
                    e_one[oi] = float(np.linalg.norm(rp_eq[0] - rp_true[oi]))
                except ValueError:
                    e_one[oi] = float("inf")
            err_eq.append(e_one)

        def _pct_list(rows_e: list[np.ndarray], q: float) -> list[float | None]:
            mat = np.vstack(rows_e)
            out_v: list[float | None] = []
            for j in range(mat.shape[1]):
                col = mat[:, j]
                val = float(np.percentile(col, q))
                out_v.append(val if math.isfinite(val) else None)
            return out_v

        ig_med = _pct_list(err_ig, 50.0)
        ig_p95 = _pct_list(err_ig, 95.0)
        eq_med = _pct_list(err_eq, 50.0)
        eq_p95 = _pct_list(err_eq, 95.0)
        entry: dict[str, Any] = {
            "offsets_min": offsets_min,
            "n_phases": len(starts),
            "eq_mod_arc_days": arc_days,
            "eq_mod_scheme": best_eq["scheme"],
            "eq_mod_poly_order": int(best_eq["poly_order"]),
            "ig_6h_pos_err_m": ig_med,
            "ig_6h_med_m": ig_med,
            "ig_6h_p95_m": ig_p95,
            "eq_mod_long_pos_err_m": eq_med,
            "eq_mod_med_m": eq_med,
            "eq_mod_p95_m": eq_p95,
        }
        if err_cm:
            entry["oecart_6h_med_m"] = _pct_list(err_cm, 50.0)
            entry["oecart_6h_p95_m"] = _pct_list(err_cm, 95.0)
        out[orb_name] = entry
    return out


def _rot_to_zyz(rot: np.ndarray) -> np.ndarray:
    beta = math.acos(max(-1.0, min(1.0, float(rot[2, 2]))))
    if abs(math.sin(beta)) > 1e-10:
        alpha = math.atan2(float(rot[1, 2]), float(rot[0, 2]))
        gamma = math.atan2(float(rot[2, 1]), -float(rot[2, 0]))
    else:
        alpha = 0.0
        gamma = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    return np.array([alpha, beta, gamma], dtype=np.float64)


def _zyz_to_rot_and_rate(ang: np.ndarray, dang: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b, g = float(ang[0]), float(ang[1]), float(ang[2])
    da, db, dg = float(dang[0]), float(dang[1]), float(dang[2])
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cg, sg = math.cos(g), math.sin(g)
    r_a = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    r_b = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    r_g = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]])
    dr_a = np.array([[-sa, -ca, 0.0], [ca, -sa, 0.0], [0.0, 0.0, 0.0]]) * da
    dr_b = np.array([[-sb, 0.0, cb], [0.0, 0.0, 0.0], [-cb, 0.0, -sb]]) * db
    dr_g = np.array([[-sg, -cg, 0.0], [cg, -sg, 0.0], [0.0, 0.0, 0.0]]) * dg
    return r_a @ r_b @ r_g, dr_a @ r_b @ r_g + r_a @ dr_b @ r_g + r_a @ r_b @ dr_g


def _run_experiment6_lunar_orientation(caches: dict[str, OrbitTruthCache]) -> dict[str, Any]:
    """Experiment 6: Lunar MCI->PA orientation models for Regime II (IAU vs broadcast Cheb ZYZ)."""
    omega_m = 2.0 * math.pi / (27.321661 * _DAYS_TO_S)
    results: dict[str, Any] = {}
    with spice_kernels():
        r_me2pa = np.asarray(spiceypy.pxform("MOON_ME", "MOON_PA", 0.0), dtype=np.float64)
        for orb_name, span_days in [
            ("polar_6h", 7.0),
            ("polar_6h", 15.0),
            ("elfo_12h_lnss", 5.0),
            ("elfo_12h_lnss", 15.0),
            ("elfo_24h_lcns", 5.0),
            ("elfo_30h_lcrns", 7.0),
            ("elfo_30h_lcrns", 15.0),
        ]:
            c = caches[orb_name]
            idx_end = int(round(span_days * 1_440)) + 1
            sl = slice(0, idx_end, 5)
            ets = c.t_grid_1m[sl]
            r_mci, v_mci = c.r_mci_1m[sl], c.v_mci_1m[sl]
            r_pa_true, v_pa_true = c.r_pa_1m[sl], c.v_pa_1m[sl]
            et_mid = 0.5 * (float(ets[0]) + float(ets[-1]))
            r_mid = np.asarray(spiceypy.pxform("J2000", "MOON_PA", et_mid), dtype=np.float64)

            r_iau = np.empty_like(r_pa_true)
            v_iau = np.empty_like(v_pa_true)
            r_unif = np.empty_like(r_pa_true)
            v_unif = np.empty_like(v_pa_true)
            zyz = np.empty((len(ets), 3), dtype=np.float64)
            for i, et in enumerate(ets):
                et_f = float(et)
                sx_iau = np.asarray(spiceypy.sxform("J2000", "IAU_MOON", et_f), dtype=np.float64)
                s_me = sx_iau @ np.concatenate([r_mci[i], v_mci[i]])
                r_iau[i] = r_me2pa @ s_me[:3]
                v_iau[i] = r_me2pa @ s_me[3:]

                th = omega_m * (et_f - et_mid)
                ct, st = math.cos(th), math.sin(th)
                rz = np.array([[ct, st, 0.0], [-st, ct, 0.0], [0.0, 0.0, 1.0]])
                drz = np.array([[-st, ct, 0.0], [-ct, -st, 0.0], [0.0, 0.0, 0.0]]) * omega_m
                rpai, vpai = r_mid @ r_mci[i], r_mid @ v_mci[i]
                r_unif[i] = rz @ rpai
                v_unif[i] = rz @ vpai + drz @ rpai

                zyz[i] = _rot_to_zyz(
                    np.asarray(spiceypy.pxform("J2000", "MOON_PA", et_f), dtype=np.float64)
                )

            r_max = float(np.max(np.linalg.norm(r_mci, axis=1)))

            if int(span_days) == 7:
                ens_wins = [(s * 7 * 1_440, (s + 1) * 7 * 1_440) for s in range(1, 5)]
            elif int(span_days) == 5:
                ens_wins = [(s * 5 * 1_440, (s + 1) * 5 * 1_440) for s in range(1, 6)]
            else:
                ens_wins = [(5 * 1_440, 20 * 1_440), (20 * 1_440, 35 * 1_440)]

            cheb_out: dict[str, Any] = {}
            for deg in (3, 4, 5):
                zyz_res = fit_quantize_zyz_ensemble(
                    c,
                    ens_wins,
                    deg=deg,
                    delta_pos_m=0.2,
                    fit_stride=5,
                    load_kernels=False,
                )
                cheb_out[f"deg{deg}"] = {
                    "n_params": zyz_res["n_params"],
                    "bits_total": zyz_res["fixed_bits"],
                    "fixed_bits": zyz_res["fixed_bits"],
                    "offset_bits": zyz_res["offset_bits"],
                    "bits_per_day": zyz_res["fixed_bits"] / span_days,
                    "offset_bits_per_day": zyz_res["offset_bits"] / span_days,
                    "pos_p95_m": zyz_res["pos_p95_m"],
                    "vel_p95_mms": zyz_res["vel_p95_mms"],
                }

            results[f"{orb_name}_{int(span_days)}d"] = {
                "r_max_km": r_max / 1e3,
                "iau_plus_me2pa_pos_p95_m": float(
                    np.percentile(np.linalg.norm(r_iau - r_pa_true, axis=1), 95)
                ),
                "iau_plus_me2pa_vel_p95_mms": float(
                    np.percentile(np.linalg.norm(v_iau - v_pa_true, axis=1) * 1e3, 95)
                ),
                "uniform_omega_pos_p95_m": float(
                    np.percentile(np.linalg.norm(r_unif - r_pa_true, axis=1), 95)
                ),
                "uniform_omega_vel_p95_mms": float(
                    np.percentile(np.linalg.norm(v_unif - v_pa_true, axis=1) * 1e3, 95)
                ),
                "cheb_euler_zyz": cheb_out,
            }
    return results


def _plot_fig1_pareto(intermediate: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    styles = {
        "PW-IG (6h)": ("#1f77b4", "o", "-"),
        "PW-IG (12h)": ("#17becf", "s", "--"),
        "PW-CartCheb (6h)": ("#7f7f7f", "^", ":"),
        "Eq-Four (0,0)": ("#ff7f0e", "D", "--"),
        "Eq-Mod-Time (1,0)": ("#2ca02c", "v", "-"),
        "Eq-Mod-E": ("#d62728", "*", "-"),
    }

    for col_idx, orb_name in enumerate(_ORBIT_ORDER):
        ax_p = axes[0, col_idx]
        ax_v = axes[1, col_idx]
        rows = intermediate[orb_name]
        by_scheme: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_scheme.setdefault(r["scheme"], []).append(r)

        for sch, pts in by_scheme.items():
            pts_s = sorted(pts, key=lambda p: p["ig_bits_per_arc"])
            b = [p["ig_bits_per_arc"] for p in pts_s]
            pos = [p["quant_pos_p95_m"] for p in pts_s]
            vel = [p["quant_vel_p95_mms"] for p in pts_s]
            c, mk, ls = styles[sch]
            lbl = sch if col_idx == 0 else None
            ms = 7.5 if mk == "*" else 4.5
            ax_p.plot(
                b, pos, color=c, marker=mk, linestyle=ls, markersize=ms, linewidth=1.4, label=lbl
            )
            ax_v.plot(b, vel, color=c, marker=mk, linestyle=ls, markersize=ms, linewidth=1.4)

        arc_d = rows[0]["arc_days"]
        ax_p.set_title(f"{_ORBIT_LABELS[orb_name]} ({arc_d:.0f} d)")
        ax_p.axhline(
            40.0,
            color="0.3",
            linestyle=":",
            linewidth=1.0,
            label="LNIS v5 (40m/10mm/s)" if col_idx == 0 else None,
        )
        ax_v.axhline(10.0, color="0.3", linestyle=":", linewidth=1.0)
        ax_p.set_xscale("log")
        ax_v.set_xscale("log")
        ax_p.set_yscale("log")
        ax_v.set_yscale("log")
        ax_v.set_xlabel("Quantized Fixed Broadcast Bits / Arc")
        if col_idx == 0:
            ax_p.set_ylabel("PA Position P95 (m)")
            ax_v.set_ylabel("PA Velocity P95 (mm/s)")
        ax_p.grid(True, which="both", alpha=0.25)
        ax_v.grid(True, which="both", alpha=0.25)

    axes[0, 0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle(
        "Phase 5C Intermediate-Arc Pareto Fronts (5-7 d, Quantized PA Error vs Broadcast Bits)",
        fontsize=13,
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_fig2_ablations(exp2: dict[str, Any], out_path: Path) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    c_rows = exp2["carrier_ablation"]
    cases = [
        ("30h ELFO\n(5d, mA=2)", "elfo_30h_lcrns", 5.0),
        ("30h ELFO\n(7d, mA=3)", "elfo_30h_lcrns", 7.0),
        ("24h ELFO\n(5d, mA=2)", "elfo_24h_lcns", 5.0),
        ("12h ELFO\n(5d, mA=2)", "elfo_12h_lnss", 5.0),
        ("6h Polar\n(7d, mA=1)", "polar_6h", 7.0),
    ]
    x = np.arange(len(cases))
    w = 0.25
    colors = {"mean": "#1f77b4", "true": "#ff7f0e", "eccentric": "#d62728"}
    labels = {"mean": "Mean M(t)", "true": "True nu(t)", "eccentric": "Sundman E(t)"}
    for idx_c, c_type in enumerate(("mean", "true", "eccentric")):
        vals = [
            next(
                r["pos_p95_m"]
                for r in c_rows
                if r["orbit"] == orb
                and abs(r["dur_days"] - d) < 1e-6
                and r["carrier_type"] == c_type
            )
            for _, orb, d in cases
        ]
        ax_l.bar(x + (idx_c - 1) * w, vals, width=w, color=colors[c_type], label=labels[c_type])

    ax_l.set_yscale("log")
    ax_l.set_xticks(x, [c[0] for c in cases], fontsize=8.5)
    ax_l.set_ylabel("PA Position P95 (m)")
    ax_l.set_title("Carrier Comparison at Equal Parameters")
    ax_l.grid(True, axis="y", alpha=0.25)
    ax_l.legend(fontsize=8.5)

    # Right panel: Nyquist rule (max_cond and pos_p95 vs m_A / N_orb)
    nyq = exp2["nyquist_sweep"]
    ratios = [r["ratio_mA_per_orbit"] for r in nyq]
    conds = [r["max_cond"] for r in nyq]
    ax_r2 = ax_r.twinx()
    nyq_series = [
        (1.0, "#1f77b4", "o"),
        (2.0, "#ff7f0e", "s"),
        (4.0, "#2ca02c", "^"),
        (5.6, "#d62728", "D"),
    ]
    for n_orb, col, mk in nyq_series:
        sub = [r for r in nyq if abs(r["n_orbits"] - n_orb) < 0.1]
        ax_r.plot(
            [r["ratio_mA_per_orbit"] for r in sub],
            [r["max_cond"] for r in sub],
            color=col,
            marker=mk,
            linewidth=1.3,
            label=f"kappa (N_orb={n_orb:.1f})",
        )
        ax_r2.plot(
            [r["ratio_mA_per_orbit"] for r in sub],
            [r["pos_p95_m"] for r in sub],
            color=col,
            linestyle="--",
            alpha=0.6,
        )
    ax_r.axvline(0.7, color="0.2", linestyle=":", linewidth=1.2, label="Nyquist bound ~0.7")
    ax_r.set_yscale("log")
    ax_r2.set_yscale("log")
    ax_r.set_xlim(-0.1, max(ratios) + 0.2)
    ax_r.set_ylim(1.0, max(conds) * 2.0)
    ax_r.set_xlabel("Modulation Bandwidth Ratio (m_A / N_orbits)")
    ax_r.set_ylabel("Design Matrix Condition Number kappa (solid)")
    ax_r2.set_ylabel("PA Position P95, m (dashed)")
    ax_r.set_title("Nyquist Conditioning Bound on 30 h ELFO (E-carrier)")
    ax_r.grid(True, which="both", alpha=0.25)
    ax_r.legend(fontsize=7.5, loc="upper left")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _best_under_lnis(
    rows: list[dict[str, Any]],
    pos_limit: float = 40.0,
    vel_limit: float = 10.0,
) -> dict[str, Any]:
    """Return lowest-bit row under LNIS limits, falling back cleanly if empty."""
    both_ok = [
        r
        for r in rows
        if r["quant_pos_p95_m"] <= pos_limit and r["quant_vel_p95_mms"] <= vel_limit
    ]
    if both_ok:
        return min(both_ok, key=lambda r: r["ig_bits_per_arc"])
    pos_ok = [r for r in rows if r["quant_pos_p95_m"] <= pos_limit]
    if pos_ok:
        return min(pos_ok, key=lambda r: r["ig_bits_per_arc"])
    return min(rows, key=lambda r: r["quant_pos_p95_m"])


def _plot_fig3_horizon_extrap(
    short_arc: dict[str, Any],
    intermediate: dict[str, Any],
    almanac_15d: dict[str, Any],
    exp4: dict[str, Any],
    out_path: Path,
) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    # Left: Bits/day achieving LNIS v5 (< 40 m, < 10 mm/s) across horizons (polar_6h & elfo_12h)
    horizons = [0.25, 7.0, 15.0]  # 6h, 7d, 15d
    pol_ig_6h = short_arc["polar_6h"]["iiyama_gao"]["ig_bits"] / 0.25
    pol_ig_7d = (
        _best_under_lnis([r for r in intermediate["polar_6h"] if "PW-IG" in r["scheme"]])[
            "ig_bits_per_arc"
        ]
        / 7.0
    )
    pol_ig = [pol_ig_6h, pol_ig_7d, pol_ig_7d]

    pol_eq7 = (
        _best_under_lnis(
            [r for r in intermediate["polar_6h"] if "Eq-Mod" in r["scheme"]]
        )["ig_bits_per_arc"]
        / 7.0
    )
    pol_eq15 = (
        _best_under_lnis(
            [r for r in almanac_15d["polar_6h"] if "Eq-Mod" in r["scheme"]]
        )["ig_bits_per_arc"]
        / 15.0
    )
    lnss_ig_6h = short_arc["elfo_12h_lnss"]["iiyama_gao"]["ig_bits"] / 0.25
    lnss_ig5 = (
        _best_under_lnis([r for r in intermediate["elfo_12h_lnss"] if "PW-IG" in r["scheme"]])[
            "ig_bits_per_arc"
        ]
        / 5.0
    )
    lnss_eq5 = (
        _best_under_lnis([r for r in intermediate["elfo_12h_lnss"] if r["scheme"] == "Eq-Mod-E"])[
            "ig_bits_per_arc"
        ]
        / 5.0
    )

    ax_l.plot(horizons, pol_ig, "o--", color="#1f77b4", label="Polar 6h: PW-IG (6h/12h)")
    ax_l.plot(
        [7.0, 15.0],
        [pol_eq7, pol_eq15],
        "s-",
        color="#2ca02c",
        linewidth=2.0,
        label="Polar 6h: Eq-Mod-Time (<40m)",
    )
    ax_l.plot(
        [0.25, 5.0],
        [lnss_ig_6h, lnss_ig5],
        "^--",
        color="#ff7f0e",
        label="12h ELFO: PW-IG (6h)",
    )
    ax_l.plot(
        [5.0],
        [lnss_eq5],
        "*",
        markersize=12,
        color="#d62728",
        label="12h ELFO: Eq-Mod-E (5d, 14m)",
    )
    ax_l.set_yscale("log")
    ax_l.set_xticks([0.25, 5.0, 7.0, 15.0], ["6 h", "5 d", "7 d", "15 d"])
    ax_l.set_xlabel("Validity Interval Duration")
    ax_l.set_ylabel("Broadcast Bits / Day (LNIS v5 Compliant)")
    ax_l.set_title("Upload Bit-Rate Scaling Across Validity Horizons")
    ax_l.grid(True, which="both", alpha=0.25)
    ax_l.legend(fontsize=8)

    # Right: Extrapolation after missed update (+10 min .. +24 h)
    pol_ext = exp4["polar_6h"]
    e30_ext = exp4["elfo_30h_lcrns"]
    hrs = np.array(pol_ext["offsets_min"]) / 60.0
    ax_r.plot(hrs, pol_ext["ig_6h_pos_err_m"], "o--", color="#1f77b4", label="Polar 6h: IG 6h")
    ax_r.plot(
        hrs,
        pol_ext["eq_mod_long_pos_err_m"],
        "s-",
        color="#2ca02c",
        linewidth=2.0,
        label="Polar 6h: Eq-Mod-Time 7d",
    )
    ax_r.plot(hrs, e30_ext["ig_6h_pos_err_m"], "^--", color="#ff7f0e", label="30h ELFO: IG 6h")
    ax_r.plot(
        hrs,
        e30_ext["eq_mod_long_pos_err_m"],
        "*-",
        markersize=8,
        color="#d62728",
        linewidth=2.0,
        label="30h ELFO: Eq-Mod-E 7d",
    )
    ax_r.axhline(40.0, color="0.25", linestyle=":", label="40 m LNIS v5")
    ax_r.set_xscale("log")
    ax_r.set_yscale("log")
    ax_r.set_ylim(1.0, 1e13)
    ax_r.set_xlabel("Hours Past End of Fit Interval (Missed Upload)")
    ax_r.set_ylabel("Out-of-Arc Position Error (m)")
    ax_r.set_title("Extrapolation Resilience Under Missed Ephemeris Updates")
    ax_r.grid(True, which="both", alpha=0.25)
    ax_r.legend(fontsize=8, loc="upper left")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_fig4_coding_savings(exp3: dict[str, Any], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.2), constrained_layout=True)
    orbits = ["polar_6h", "polar_6h_14x2d", "elfo_12h_lnss", "elfo_30h_lcrns"]
    labels = [
        "6 h Polar\n(4 x 7 d = 28 d)",
        "6 h Polar\n(14 x 2 d = 28 d)",
        "12 h ELFO\n(5 x 5 d = 25 d)",
        "30 h ELFO\n(4 x 7 d = 28 d)",
    ]
    coders = [
        ("pw_ig_6h", "PW-IG (6 h broadcast)", "#7f7f7f"),
        ("eqmod_fixed_ig", "Eq-Mod Fixed (IG Eq. 11)", "#1f77b4"),
        ("eqmod_fixed_offset", "Eq-Mod Fixed (Offset)", "#17becf"),
        ("eqmod_column_rice", "Eq-Mod Column Golomb-Rice", "#2ca02c"),
        ("eqmod_adaptive_pred_rice", "Eq-Mod Adaptive Pred + Col-Rice", "#d62728"),
    ]
    x = np.arange(len(orbits))
    w = 0.14
    for idx_c, (ckey, clbl, ccol) in enumerate(coders):
        vals = [exp3[o]["bits_per_day"][ckey] for o in orbits]
        bars = ax.bar(x + (idx_c - 2.0) * w, vals, width=w, color=ccol, label=clbl)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + 0.5 * bar.get_width(),
                v * 1.07,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90 if v < 1500 else 0,
            )

    ax.set_yscale("log")
    ax.set_ylim(80.0, 20_000.0)
    ax.set_xticks(x, labels, fontsize=9.5)
    ax.set_ylabel("Effective Broadcast / Uplink Rate (bits / day)")
    ax.set_title("Multi-Week Compression & Inter-Segment Predictive Coding Savings (GMAT 25-28 d)")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    t_wall0 = time.perf_counter()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading 35-day GMAT SPKs (1-min PA/MCI caches)...")
    caches: dict[str, OrbitTruthCache] = {}
    for orb_name in _ORBIT_ORDER:
        t0 = time.perf_counter()
        caches[orb_name] = _load_orbit_truth(orb_name, n_days=35)
        print(f"  Loaded {orb_name:14s} ({time.perf_counter() - t0:.2f} s)")

    print("\nRunning short-arc boundary check (6 h)...")
    short_arc = _run_short_arc_boundary(caches)

    print("\nRunning Experiment 1: Intermediate (5-7 d) Pareto & 15-d almanac replacement...")
    intermediate, almanac_15d = _run_experiment1_pareto(caches)

    print("\nRunning Experiment 2: Carrier, modulation, and Nyquist ablations...")
    exp2 = _run_experiment2_ablations(caches)

    print("\nRunning Experiment 3: Multi-week coding & inter-segment prediction (25-28 d)...")
    exp3 = _run_experiment3_multiweek_coding(caches)
    for k, v in exp3.items():
        bpd = v["bits_per_day"]
        print(
            f"  {k:14s}: q=({v['quant_pos_p95_m']:.2f}m, {v['quant_vel_p95_mms']:.2f}mm/s) | "
            f"b/d: PW-IG6h={bpd['pw_ig_6h']:.0f} -> FixedIG={bpd['eqmod_fixed_ig']:.0f} "
            f"-> Offset={bpd['eqmod_fixed_offset']:.0f} -> ColRice={bpd['eqmod_column_rice']:.0f} "
            f"-> PredRice={bpd['eqmod_adaptive_pred_rice']:.0f} ({v['reduction_vs_pw_ig_6h']:.1f}x)"
        )

    print("\nRunning Experiment 4: Missed-update 10-phase ensemble extrapolation (4 orbits)...")
    exp4 = _run_experiment4_extrapolation(caches, intermediate)

    print("\nRunning Experiment 6: Lunar orientation models for Regime II (IAU vs Cheb ZYZ)...")
    exp6 = _run_experiment6_lunar_orientation(caches)

    fig1 = _OUT_DIR / "fig_5c_pareto_bits_intermediate.png"
    fig2 = _OUT_DIR / "fig_5c_carrier_ablation_elfo.png"
    fig3 = _OUT_DIR / "fig_5c_horizon_and_extrapolation.png"
    fig4 = _OUT_DIR / "fig_5c_coding_savings_multiweek.png"
    _plot_fig1_pareto(intermediate, fig1)
    _plot_fig2_ablations(exp2, fig2)
    _plot_fig3_horizon_extrap(short_arc, intermediate, almanac_15d, exp4, fig3)
    _plot_fig4_coding_savings(exp3, fig4)

    # Experiment 5 summary headline table
    summary_table = {}
    for orb_name in _ORBIT_ORDER:
        rows = intermediate[orb_name]
        best_pw_ig = _best_under_lnis([r for r in rows if "PW-IG" in r["scheme"]])
        best_eq = _best_under_lnis(
            [r for r in rows if r["scheme"] in ("Eq-Mod-Time (1,0)", "Eq-Mod-E")]
        )
        summary_table[orb_name] = {
            "best_pw_ig_under_40m": best_pw_ig,
            "best_eq_mod_under_lnis_v5": best_eq,
        }

    payload = {
        "metadata": {
            "source_spks": {k: str(v.spk_path) for k, v in caches.items()},
            "runtime_seconds": time.perf_counter() - t_wall0,
        },
        "short_arc_6h_boundary": short_arc,
        "experiment1_intermediate_pareto": intermediate,
        "experiment1_almanac_15d": almanac_15d,
        "experiment2_ablations": exp2,
        "experiment3_multiweek_coding": exp3,
        "experiment4_extrapolation": exp4,
        "experiment5_summary_table": summary_table,
        "experiment6_lunar_orientation": exp6,
    }
    json_path = _OUT_DIR / "lunanet_comparison.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    dt_tot = time.perf_counter() - t_wall0
    print(
        f"\nDone in {dt_tot:.2f} s. Wrote:\n"
        f"  {json_path}\n  {fig1}\n  {fig2}\n  {fig3}\n  {fig4}"
    )


if __name__ == "__main__":
    main()
