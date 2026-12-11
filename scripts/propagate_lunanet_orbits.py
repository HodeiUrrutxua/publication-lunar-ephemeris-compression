"""Propagate LunaNet benchmark orbits with GMAT R2026a and verify SPK/frame fidelity.

Validates:
1. GMAT SPK Type 13 (Hermite order-7) output vs. GMAT ReportFile at exact integrator steps.
2. Numerical convergence of PrinceDormand78 (Accuracy=1e-13 vs. 1e-12 and RungeKutta89 1e-13).
3. Table 1 PAI Keplerian initial state round-trip across all four Iiyama & Gao (2026) orbits.
4. Full 36-day truth SPK generation in ``data/raw/gmat/`` (35 days usable + 1 day boundary margin).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from ephem_comp.truth.gmat_runner import (
    DEFAULT_GMAT_OUT_DIR,
    IIYAMA_GAO_ORBITS,
    GmatPropagationConfig,
    orbit_initial_state_mci,
    propagate_lunar_orbit,
)
from ephem_comp.truth.lunar_frames import (
    GRGM900C_MU_M3S2,
    cartesian_to_keplerian,
    get_spk_coverage_et,
    sample_satellite_spk,
)

_DAYS_TO_S = 86_400.0
_OUT_JSON = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "lunanet"
    / "gmat_verification.json"
)


def _load_report_mci(report_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with report_path.open("r", encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if line.strip()]
    arr = np.loadtxt(lines[1:], dtype=np.float64)
    t_et = (arr[:, 0] - 21545.0) * _DAYS_TO_S
    r_m = arr[:, 1:4] * 1_000.0
    v_mps = arr[:, 4:7] * 1_000.0
    return t_et, r_m, v_mps


def _verify_orbit_convergence_and_spk(orbit_key: str, verify_dir: Path) -> dict[str, float | str]:
    orbit = IIYAMA_GAO_ORBITS[orbit_key]
    v_dir = verify_dir / orbit_key
    v_dir.mkdir(parents=True, exist_ok=True)

    # 1. PrinceDormand78 @ 1e-13 with ReportFile.
    sub_pd13 = v_dir / "pd78_1e13"
    t_s = time.perf_counter()
    spk_pd13 = propagate_lunar_orbit(
        orbit,
        config=GmatPropagationConfig(
            duration_days=2.0,
            integrator="PrinceDormand78",
            accuracy=1e-13,
            error_control="RSSStep",
            write_report=True,
        ),
        out_dir=sub_pd13,
        overwrite=True,
    )
    dt_pd13 = time.perf_counter() - t_s
    rep_path = spk_pd13.with_suffix(".report.txt")
    t_rep, r_rep, v_rep = _load_report_mci(rep_path)

    traj_spk_rep = sample_satellite_spk(spk_pd13, orbit.naif_id, t_rep, frame="MCI")
    pos_rep_diff = np.linalg.norm(traj_spk_rep.positions_m - r_rep, axis=1)
    vel_rep_diff = np.linalg.norm(traj_spk_rep.velocities_mps - v_rep, axis=1)

    # 2. PrinceDormand78 @ 1e-12 for tolerance convergence comparison.
    spk_pd12 = propagate_lunar_orbit(
        orbit,
        config=GmatPropagationConfig(
            duration_days=2.0,
            integrator="PrinceDormand78",
            accuracy=1e-12,
            error_control="RSSStep",
            write_report=False,
        ),
        out_dir=v_dir / "pd78_1e12",
        overwrite=True,
    )

    # 3. RungeKutta89 @ 1e-14 as an independent high-order converged cross-integrator reference.
    spk_rk14 = propagate_lunar_orbit(
        orbit,
        config=GmatPropagationConfig(
            duration_days=2.0,
            integrator="RungeKutta89",
            accuracy=1e-14,
            error_control="RSSStep",
            write_report=False,
        ),
        out_dir=v_dir / "rk89_1e14",
        overwrite=True,
    )

    cov0, cov1 = get_spk_coverage_et(spk_pd13, orbit.naif_id)
    cov12_0, cov12_1 = get_spk_coverage_et(spk_pd12, orbit.naif_id)
    covrk_0, covrk_1 = get_spk_coverage_et(spk_rk14, orbit.naif_id)
    t_lo = max(cov0, cov12_0, covrk_0) + 60.0
    t_hi = min(cov1, cov12_1, covrk_1) - 60.0
    t_grid = np.arange(t_lo, t_hi, 60.0, dtype=np.float64)

    tr_pd13 = sample_satellite_spk(spk_pd13, orbit.naif_id, t_grid, frame="MCI")
    tr_pd12 = sample_satellite_spk(spk_pd12, orbit.naif_id, t_grid, frame="MCI")
    tr_rk14 = sample_satellite_spk(spk_rk14, orbit.naif_id, t_grid, frame="MCI")

    d12_p = np.linalg.norm(tr_pd13.positions_m - tr_pd12.positions_m, axis=1)
    d12_v = np.linalg.norm(tr_pd13.velocities_mps - tr_pd12.velocities_mps, axis=1)
    drk_p = np.linalg.norm(tr_pd13.positions_m - tr_rk14.positions_m, axis=1)
    drk_v = np.linalg.norm(tr_pd13.velocities_mps - tr_rk14.velocities_mps, axis=1)

    return {
        "orbit": orbit_key,
        "pd78_1e13_2d_runtime_s": float(dt_pd13),
        "n_integrator_steps_2d": int(len(t_rep)),
        "spk_vs_report_max_pos_m": float(np.max(pos_rep_diff)),
        "spk_vs_report_rms_pos_m": float(np.sqrt(np.mean(pos_rep_diff**2))),
        "spk_vs_report_max_vel_mps": float(np.max(vel_rep_diff)),
        "pd78_1e13_vs_1e12_max_pos_m": float(np.max(d12_p)),
        "pd78_1e13_vs_1e12_max_vel_mps": float(np.max(d12_v)),
        "pd78_1e13_vs_rk89_1e14_max_pos_m": float(np.max(drk_p)),
        "pd78_1e13_vs_rk89_1e14_max_vel_mps": float(np.max(drk_v)),
    }


def _wrap_deg_diff(a_deg: float, b_deg: float) -> float:
    return abs(((a_deg - b_deg + 180.0) % 360.0) - 180.0)


def _check_ic_and_coverage(
    orbit_key: str, spk_path: Path, runtime_s: float
) -> dict[str, float | str]:
    orbit = IIYAMA_GAO_ORBITS[orbit_key]
    et0, _, _ = orbit_initial_state_mci(orbit)
    cov_start, cov_end = get_spk_coverage_et(spk_path, orbit.naif_id)
    if abs(cov_start - et0) > 1e-3:
        raise RuntimeError(
            f"SPK start epoch {cov_start} differs from expected et0 {et0} "
            f"by {cov_start - et0:.3e} s"
        )
    tr0 = sample_satellite_spk(spk_path, orbit.naif_id, np.array([cov_start]), frame="PAI")
    a_m, ecc, inc_rad, raan_rad, aop_rad, ta_rad = cartesian_to_keplerian(
        tr0.positions_m[0], tr0.velocities_mps[0], GRGM900C_MU_M3S2
    )
    u_rec_deg = float(np.rad2deg(aop_rad + ta_rad) % 360.0)
    u_ref_deg = float((orbit.aop_deg + orbit.ta_deg) % 360.0)
    return {
        "orbit": orbit_key,
        "spk_path": str(spk_path),
        "spk_size_bytes": int(spk_path.stat().st_size),
        "runtime_s": float(runtime_s),
        "coverage_days": float((cov_end - cov_start) / _DAYS_TO_S),
        "ic_a_err_m": float(abs(a_m - orbit.a_km * 1_000.0)),
        "ic_ecc_err": float(abs(ecc - orbit.ecc)),
        "ic_inc_err_deg": _wrap_deg_diff(float(np.rad2deg(inc_rad)), orbit.inc_deg),
        "ic_raan_err_deg": _wrap_deg_diff(float(np.rad2deg(raan_rad)), orbit.raan_deg),
        "ic_u_err_deg": _wrap_deg_diff(u_rec_deg, u_ref_deg),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run only 2-day SPK & convergence verification without 36-day propagation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Force regeneration of existing 36-day GMAT .bsp files.",
    )
    parser.add_argument(
        "--duration-days",
        type=float,
        default=36.0,
        help="Propagation duration in days for full truth SPKs (default: 36.0).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_GMAT_OUT_DIR,
        help="Output directory for propagated .bsp files.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    verify_dir = out_dir / "_verify_2d"
    smoke_dir = out_dir.parent / "gmat_smoke"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)

    print("=== Step 1: 2-Day GMAT Convergence & SPK/Report Verification ===")
    conv_checks = []
    for key in ("elfo_30h_lcrns", "polar_6h"):
        res = _verify_orbit_convergence_and_spk(key, verify_dir)
        conv_checks.append(res)
        print(
            f"  {key:15s}: SPK-Report max={res['spk_vs_report_max_pos_m']:.2e} m | "
            f"1e-13 vs 1e-12 max={res['pd78_1e13_vs_1e12_max_pos_m']:.2e} m | "
            f"PD78(1e-13) vs RK89(1e-14) max={res['pd78_1e13_vs_rk89_1e14_max_pos_m']:.2e} m "
            f"({res['n_integrator_steps_2d']} steps, {res['pd78_1e13_2d_runtime_s']:.2f}s)"
        )
    if verify_dir.exists():
        shutil.rmtree(verify_dir)

    orbit_summaries = []
    if not args.verify_only:
        print(
            f"\n=== Step 2: Propagate All 4 Table-1 Orbits "
            f"({args.duration_days:.1f} days, Acc=1e-13) ==="
        )
        cfg = GmatPropagationConfig(
            duration_days=args.duration_days,
            gravity_degree=80,
            gravity_order=80,
            integrator="PrinceDormand78",
            accuracy=1e-13,
            error_control="RSSStep",
            stop_tolerance=1e-9,
        )
        for key, orbit in IIYAMA_GAO_ORBITS.items():
            t0 = time.perf_counter()
            spk_path = propagate_lunar_orbit(
                orbit, config=cfg, out_dir=out_dir, overwrite=args.overwrite
            )
            dt_run = time.perf_counter() - t0
            summary = _check_ic_and_coverage(key, spk_path, dt_run)
            orbit_summaries.append(summary)
            print(
                f"  {key:15s}: {summary['coverage_days']:.2f}d | "
                f"{summary['spk_size_bytes'] / (1024 * 1024):.2f} MiB | "
                f"IC |da|={summary['ic_a_err_m']:.2e} m, |du|={summary['ic_u_err_deg']:.2e} deg | "
                f"{dt_run:.2f} s"
            )

    _OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "convergence_checks_2d": conv_checks,
        "propagated_orbits": orbit_summaries,
    }
    with _OUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    print(f"\nSaved verification summary to {_OUT_JSON}")


if __name__ == "__main__":
    main()
