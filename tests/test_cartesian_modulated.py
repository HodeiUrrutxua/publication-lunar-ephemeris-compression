"""Tests for short-arc Cartesian Chebyshev-modulated Fourier models."""

from __future__ import annotations

import math

import numpy as np
import pytest
import spiceypy

from ephem_comp.fitting.cartesian_modulated import (
    CartesianCarrierMode,
    fit_cartesian_modulated,
    quantize_evaluate_cartesian_modulated_ensemble,
)
from ephem_comp.fitting.iiyama_gao import (
    chebyshev_lobatto_epochs,
    fit_iiyama_gao,
    kepler_eccentric_anomaly,
)
from ephem_comp.truth.gmat_runner import DEFAULT_GMAT_OUT_DIR, IIYAMA_GAO_ORBITS
from ephem_comp.truth.lunar_frames import (
    GRGM900C_MU_M3S2,
    get_spk_coverage_et,
    keplerian_to_cartesian,
    sample_satellite_spk,
    transform_mci_to_pa,
    transform_mci_to_pai,
)
from ephem_comp.truth.spice_loader import spice_kernels


def _synthetic_orbit_pa(
    duration_s: float = 21_600.0, n_pts: int = 121
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic perturbed eccentric PA orbit with zero SPICE file dependency."""
    t_grid = np.linspace(0.0, duration_s, n_pts, dtype=np.float64)
    a_m = 11_315_940.0
    ecc = 0.692
    inc = math.radians(59.373)
    raan = math.radians(40.0)
    aop = math.radians(92.494)
    n0 = math.sqrt(GRGM900C_MU_M3S2 / (a_m**3))
    omega_b = 2.6617e-6

    r_pa = np.empty((n_pts, 3), dtype=np.float64)
    v_pa = np.empty((n_pts, 3), dtype=np.float64)
    for idx, t in enumerate(t_grid):
        mean_anom = 0.5 + n0 * t
        ecc_anom = float(kepler_eccentric_anomaly(np.array([mean_anom]), ecc)[0])
        nu = 2.0 * math.atan2(
            math.sqrt(1.0 + ecc) * math.sin(0.5 * ecc_anom),
            math.sqrt(1.0 - ecc) * math.cos(0.5 * ecc_anom),
        )
        r_i, v_i = keplerian_to_cartesian(a_m, ecc, inc, raan, aop, nu, GRGM900C_MU_M3S2)
        # Small smooth harmonic perturbation + steady PA frame rotation.
        pert = np.array([150.0 * math.sin(2.0 * nu), -90.0 * math.cos(nu), 60.0 * math.sin(nu)])
        r_i = r_i + pert
        th = -omega_b * t
        c, s = math.cos(th), math.sin(th)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        r_pa[idx] = rz @ r_i
        v_pa[idx] = rz @ v_i + np.cross(np.array([0.0, 0.0, -omega_b]), r_pa[idx])

    mid = n_pts // 2
    r_pai_mid = r_pa[mid].copy()
    v_pai_mid = v_pa[mid].copy()
    return t_grid, r_pa, v_pa, r_pai_mid, v_pai_mid


@pytest.mark.parametrize("mode", ["oe_u", "oe_mean", "eccentric", "time"])
def test_cartesian_modulated_velocity_matches_finite_difference(mode: CartesianCarrierMode) -> None:
    t_grid, r_pa, v_pa, r_pai_mid, v_pai_mid = _synthetic_orbit_pa()
    harmonics = [1, 2] if mode != "oe_u" else [2]
    amp_order = 1 if mode in ("eccentric", "time") else 0
    model = fit_cartesian_modulated(
        t_grid,
        r_pa,
        carrier_mode=mode,
        poly_order=10,
        harmonics=harmonics,
        amp_order=amp_order,
        r_pai_mid_m=r_pai_mid,
        v_pai_mid_mps=v_pai_mid,
        v_pa_mps=v_pa,
    )
    t_eval = t_grid[20:-20:5]
    r_eval, v_eval = model.evaluate_cartesian(t_eval)
    assert r_eval.shape == (len(t_eval), 3)
    assert v_eval.shape == (len(t_eval), 3)

    dt = 0.1
    rp, _ = model.evaluate_cartesian(t_eval + dt)
    rm, _ = model.evaluate_cartesian(t_eval - dt)
    v_fd = (rp - rm) / (2.0 * dt)
    assert np.max(np.linalg.norm(v_eval - v_fd, axis=1)) < 1e-6


def test_cartesian_modulated_quantize_roundtrip() -> None:
    t_grid, r_pa, v_pa, _, _ = _synthetic_orbit_pa()
    shifts = [0.0, 4_000.0, 8_000.0]
    models = []
    sens_t = []
    for sh in shifts:
        t_w = t_grid + sh
        tr_pos = r_pa + 10.0 * sh / 10_000.0
        with spice_kernels():
            # Use inertial frame state approximation without external SPK.
            m = fit_cartesian_modulated(
                t_w,
                tr_pos,
                carrier_mode="eccentric",
                poly_order=8,
                harmonics=[1, 2],
                amp_order=1,
                v_pa_mps=v_pa,
                rcond=1e-6,
            )
        models.append(m)
        sens_t.append(t_w[::4])

    decoded, ig_b, off_b, _ = quantize_evaluate_cartesian_modulated_ensemble(
        models, sens_t, delta_pos_m=0.05
    )
    assert len(decoded) == len(models)
    assert 0 < off_b <= ig_b < 2_500
    for mod, dec, t_s in zip(models, decoded, sens_t, strict=True):
        r0, _ = mod.evaluate_cartesian(t_s)
        rq, _ = dec.evaluate_cartesian(t_s)
        assert np.max(np.linalg.norm(rq - r0, axis=1)) < 0.2


def test_short_arc_oe_cart_modulated_beats_ig_on_gmat_elfo() -> None:
    spk_path = DEFAULT_GMAT_OUT_DIR / "elfo_30h_lcrns.bsp"
    if not spk_path.exists():
        pytest.skip("GMAT truth SPK for elfo_30h_lcrns not present.")

    orb = IIYAMA_GAO_ORBITS["elfo_30h_lcrns"]
    cov0, _ = get_spk_coverage_et(spk_path, orb.naif_id)
    fit_min = 360
    t_kep = 2.0 * math.pi * math.sqrt(((orb.a_km * 1_000.0) ** 3) / GRGM900C_MU_M3S2)
    step_s = round(t_kep / (12.0 * 60.0)) * 60.0

    ig_mods = []
    mod_u_mods = []
    sens_ts = []
    eval_pairs = []
    with spice_kernels(extra_kernels=[spk_path]):
        for i in range(12):
            ts = cov0 + 60.0 + i * step_s
            te = ts + fit_min * 60.0
            tm = 0.5 * (ts + te)
            t_fit = chebyshev_lobatto_epochs(ts, te, fit_min)
            st_f = np.array(
                [
                    spiceypy.spkezr(str(orb.naif_id), float(et), "J2000", "NONE", "MOON")[0]
                    for et in t_fit
                ]
            )
            rp_f, _ = transform_mci_to_pa(t_fit, st_f[:, :3] * 1_000.0, st_f[:, 3:6] * 1_000.0)
            st_m, _ = spiceypy.spkezr(str(orb.naif_id), float(tm), "J2000", "NONE", "MOON")
            rpai_m, vpai_m = transform_mci_to_pai(
                np.array([tm]), st_m[:3][None, :] * 1_000.0, st_m[3:6][None, :] * 1_000.0
            )
            ig_mods.append(
                fit_iiyama_gao(
                    t_fit,
                    rp_f,
                    mode="oe_cheby_fourier",
                    cheby_order=13,
                    r_pai_mid_m=rpai_m[0],
                    v_pai_mid_mps=vpai_m[0],
                    rcond=1e-6,
                )
            )
            mod_u_mods.append(
                fit_cartesian_modulated(
                    t_fit,
                    rp_f,
                    carrier_mode="oe_u",
                    poly_order=7,
                    harmonics=[1, 2, 3],
                    amp_order=0,
                    r_pai_mid_m=rpai_m[0],
                    v_pai_mid_mps=vpai_m[0],
                    rcond=1e-4,
                )
            )
            sens_ts.append(t_fit[::3])
            t_ev = np.linspace(ts, te, 181, dtype=np.float64)
            tr_pa = sample_satellite_spk(spk_path, orb.naif_id, t_ev, frame="PA")
            eval_pairs.append((t_ev, tr_pa.positions_m, tr_pa.velocities_mps))

    dec_mod, ig_bits_mod, _, _ = quantize_evaluate_cartesian_modulated_ensemble(
        mod_u_mods, sens_ts, delta_pos_m=0.01
    )
    pe_ig, pe_mod, ve_mod = [], [], []
    for ig_m, mod_d, (t_ev, rp, vp) in zip(ig_mods, dec_mod, eval_pairs, strict=True):
        r1, _ = ig_m.evaluate_cartesian(t_ev)
        r2, v2 = mod_d.evaluate_cartesian(t_ev)
        pe_ig.append(np.linalg.norm(r1 - rp, axis=1))
        pe_mod.append(np.linalg.norm(r2 - rp, axis=1))
        ve_mod.append(np.linalg.norm(v2 - vp, axis=1) * 1_000.0)

    assert mod_u_mods[0].total_parameters() == 48
    assert ig_bits_mod <= 900
    assert float(np.percentile(np.concatenate(pe_mod), 95)) < 0.25
    assert float(np.percentile(np.concatenate(ve_mod), 95)) < 0.35
    assert float(np.percentile(np.concatenate(pe_mod), 95)) < float(
        np.percentile(np.concatenate(pe_ig), 95)
    )


def test_unified_flops_parity_with_iiyama_gao() -> None:
    """IG-Four(o=N) and OE+Cart-Mod-u(p=N, K=(2,), mA=0) must yield identical FLOP counts."""
    t_fit = np.linspace(0.0, 21_600.0, 61, dtype=np.float64)
    r_mid = np.array([6_541_400.0 * (1.0 - 0.6), 0.0, 0.0])
    v_mid = np.array([0.0, 1_700.0, 0.0])
    r_pa = np.column_stack([r_mid[0] * np.ones_like(t_fit), v_mid[1] * t_fit, np.zeros_like(t_fit)])

    ig_m = fit_iiyama_gao(
        t_fit,
        r_pa,
        mode="oe_cheby_fourier",
        cheby_order=12,
        r_pai_mid_m=r_mid,
        v_pai_mid_mps=v_mid,
    )
    cm_eq = fit_cartesian_modulated(
        t_fit,
        r_pa,
        carrier_mode="oe_u",
        poly_order=12,
        harmonics=[2],
        amp_order=0,
        r_pai_mid_m=r_mid,
        v_pai_mid_mps=v_mid,
    )
    assert ig_m.eval_ops_count() == cm_eq.eval_ops_count()

