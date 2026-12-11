"""Tests for lunar PA/PAI/MCI frame transforms, Keplerian ICs, and GMAT SPK truth."""

from __future__ import annotations

import numpy as np
import pytest
import spiceypy

from ephem_comp.truth.gmat_runner import (
    DEFAULT_GMAT_OUT_DIR,
    GATEWAY_NRHO_ORBIT,
    IIYAMA_GAO_ORBITS,
    GmatPropagationConfig,
    build_gmat_lunar_script,
    orbit_initial_state_mci,
)
from ephem_comp.truth.lunar_frames import (
    GRGM900C_MU_M3S2,
    cartesian_to_keplerian,
    get_spk_coverage_et,
    keplerian_to_cartesian,
    sample_satellite_spk,
    transform_mci_to_pa,
    transform_mci_to_pai,
    transform_pa_to_mci,
    transform_pai_to_mci_epoch,
)
from ephem_comp.truth.spice_loader import spice_kernels


@pytest.mark.parametrize("orbit_key", list(IIYAMA_GAO_ORBITS))
def test_keplerian_roundtrip_table1_orbits(orbit_key: str) -> None:
    orb = IIYAMA_GAO_ORBITS[orbit_key]
    r_m, v_mps = keplerian_to_cartesian(
        a_m=orb.a_km * 1_000.0,
        ecc=orb.ecc,
        inc_rad=float(np.deg2rad(orb.inc_deg)),
        raan_rad=float(np.deg2rad(orb.raan_deg)),
        aop_rad=float(np.deg2rad(orb.aop_deg)),
        ta_rad=float(np.deg2rad(orb.ta_deg)),
        mu_m3s2=GRGM900C_MU_M3S2,
    )
    a_rec, ecc_rec, inc_rec, raan_rec, aop_rec, ta_rec = cartesian_to_keplerian(
        r_m, v_mps, GRGM900C_MU_M3S2
    )
    r_rec, v_rec = keplerian_to_cartesian(
        a_rec, ecc_rec, inc_rec, raan_rec, aop_rec, ta_rec, GRGM900C_MU_M3S2
    )
    assert np.linalg.norm(r_rec - r_m) < 1e-6
    assert np.linalg.norm(v_rec - v_mps) < 1e-10
    assert abs(a_rec - orb.a_km * 1_000.0) < 1e-6
    assert abs(ecc_rec - orb.ecc) < 1e-13
    assert abs(np.rad2deg(inc_rec) - orb.inc_deg) < 1e-11
    u_diff = ((np.rad2deg(aop_rec + ta_rec) - (orb.aop_deg + orb.ta_deg) + 180.0) % 360.0) - 180.0
    assert abs(u_diff) < 1e-11


def test_lunar_pa_me_pai_and_mci_transforms() -> None:
    with spice_kernels():
        et0 = float(spiceypy.str2et("2027-03-01T00:00:00"))
        times = et0 + np.linspace(0.0, 21_600.0, 7, dtype=np.float64)

        # Verify DE440 MOON_PA vs MOON_ME separation (~103.9 arcsec, not zero).
        rot_pa_me = np.asarray(spiceypy.pxform("MOON_PA", "MOON_ME", et0), dtype=np.float64)
        ang_arcsec = np.degrees(
            np.arccos(np.clip((np.trace(rot_pa_me) - 1.0) / 2.0, -1.0, 1.0))
        ) * 3600.0
        assert 95.0 < ang_arcsec < 115.0

        rng = np.random.default_rng(123)
        r_mci = rng.normal(0.0, 5.0e6, size=(len(times), 3))
        v_mci = rng.normal(0.0, 1.5e3, size=(len(times), 3))

        # PA <-> MCI exact state-transformation round-trip.
        r_pa, v_pa = transform_mci_to_pa(times, r_mci, v_mci)
        r_back, v_back = transform_pa_to_mci(times, r_pa, v_pa)
        assert np.max(np.linalg.norm(r_back - r_mci, axis=1)) < 1e-8
        assert np.max(np.linalg.norm(v_back - v_mci, axis=1)) < 1e-11

        # PAI vs PA: identical instantaneous axes for position, angular velocity term only in PA.
        r_pai, v_pai = transform_mci_to_pai(times, r_mci, v_mci)
        assert np.max(np.linalg.norm(r_pai - r_pa, axis=1)) < 1e-8
        # Magnitude of (v_PA - v_PAI) ~ omega_moon * r_perp <= 2.7e-6 * |r|.
        dv_rot = np.linalg.norm(v_pa - v_pai, axis=1)
        assert np.all(dv_rot > 0.5)
        assert np.all(dv_rot < 3.5e-6 * np.linalg.norm(r_pa, axis=1))

        # Epoch PAI -> MCI inverse matches transform_mci_to_pai[0].
        r_mci_0, v_mci_0 = transform_pai_to_mci_epoch(times[0], r_pai[0], v_pai[0])
        assert np.linalg.norm(r_mci_0 - r_mci[0]) < 1e-8
        assert np.linalg.norm(v_mci_0 - v_mci[0]) < 1e-11


def test_build_gmat_lunar_script_structure() -> None:
    cfg = GmatPropagationConfig(duration_days=10.0, accuracy=1e-13, stop_tolerance=1e-9)
    for key, date_fmt in (("elfo_30h_lcrns", "UTCGregorian"), ("polar_6h", "TDBGregorian")):
        orb = IIYAMA_GAO_ORBITS[key]
        script = build_gmat_lunar_script(orb, f"/tmp/{key}.bsp", config=cfg)
        assert "SolarSystem.EphemerisSource         = 'SPICE';" in script
        assert "de440s.bsp" in script
        assert "moon_pa_de440_200625.bpc" in script
        assert "moon_de440_250416.tf" in script
        assert "Luna.SpiceFrameId                   = 'MOON_PA';" in script
        assert f"Sat.DateFormat                      = {date_fmt};" in script
        assert "LunarFM.GravityField.Luna.Degree    = 80;" in script
        assert "LunarFM.GravityField.Luna.Order     = 80;" in script
        assert "grgm900c.cof" in script
        assert "LunarProp.Type                      = PrinceDormand78;" in script
        assert "LunarProp.Accuracy                  = 1.0e-13;" in script
        assert "SatSPK.FileFormat                   = SPK;" in script
        assert "StopTolerance = 1.0e-09" in script


def test_propagated_lunanet_spks_fidelity() -> None:
    missing = [
        k for k in IIYAMA_GAO_ORBITS if not (DEFAULT_GMAT_OUT_DIR / f"{k}.bsp").exists()
    ]
    if missing:
        pytest.skip(f"Propagated GMAT SPKs not generated yet for: {missing}")

    for key, orb in IIYAMA_GAO_ORBITS.items():
        spk_path = DEFAULT_GMAT_OUT_DIR / f"{key}.bsp"
        et0, r_mci_ic, v_mci_ic = orbit_initial_state_mci(orb)
        cov0, cov1 = get_spk_coverage_et(spk_path, orb.naif_id)
        assert (cov1 - cov0) / 86_400.0 >= 36.0
        assert abs(cov0 - et0) < 1e-4

        tr_ic = sample_satellite_spk(spk_path, orb.naif_id, np.array([cov0]), frame="PAI")
        a_m, ecc, inc_rad, raan_rad, aop_rad, ta_rad = cartesian_to_keplerian(
            tr_ic.positions_m[0], tr_ic.velocities_mps[0], GRGM900C_MU_M3S2
        )
        assert abs(a_m - orb.a_km * 1_000.0) < 1e-2
        assert abs(ecc - orb.ecc) < 1e-9
        assert abs(np.rad2deg(inc_rad) - orb.inc_deg) < 1e-8
        u_deg = float(np.rad2deg(aop_rad + ta_rad) % 360.0)
        u_ref = float((orb.aop_deg + orb.ta_deg) % 360.0)
        assert abs(((u_deg - u_ref + 180.0) % 360.0) - 180.0) < 1e-8

        # Check multi-frame consistency (PA position == PAI position) across 6 hours.
        t_sample = cov0 + 60.0 + np.linspace(0.0, 21_600.0, 13, dtype=np.float64)
        tr_mci = sample_satellite_spk(spk_path, orb.naif_id, t_sample, frame="MCI")
        tr_pa = sample_satellite_spk(spk_path, orb.naif_id, t_sample, frame="PA")
        tr_pai = sample_satellite_spk(spk_path, orb.naif_id, t_sample, frame="PAI")
        assert np.max(np.linalg.norm(tr_pa.positions_m - tr_pai.positions_m, axis=1)) < 1e-8
        assert np.max(np.linalg.norm(tr_mci.positions_m, axis=1)) > 1.8e6
        # Verify IC in MCI matches analytic state to millimeter precision.
        tr_mci_0 = sample_satellite_spk(spk_path, orb.naif_id, np.array([cov0]), frame="MCI")
        assert np.linalg.norm(tr_mci_0.positions_m[0] - r_mci_ic) < 5e-3
        assert np.linalg.norm(tr_mci_0.velocities_mps[0] - v_mci_ic) < 5e-6


def test_propagated_gateway_nrho_spk_fidelity() -> None:
    spk_path = DEFAULT_GMAT_OUT_DIR / f"{GATEWAY_NRHO_ORBIT.name}.bsp"
    if not spk_path.exists():
        pytest.skip("Propagated GMAT SPK for Gateway NRHO not present.")

    et0, r_ic, v_ic = orbit_initial_state_mci(GATEWAY_NRHO_ORBIT)
    cov0, cov1 = get_spk_coverage_et(spk_path, GATEWAY_NRHO_ORBIT.naif_id)
    assert (cov1 - cov0) / 86_400.0 >= 35.99
    assert abs(cov0 - et0) < 1e-4

    tr0 = sample_satellite_spk(spk_path, GATEWAY_NRHO_ORBIT.naif_id, np.array([cov0]), frame="MCI")
    assert np.linalg.norm(tr0.positions_m[0] - r_ic) < 5e-3
    assert np.linalg.norm(tr0.velocities_mps[0] - v_ic) < 5e-6

    ts = np.linspace(cov0 + 60.0, cov1 - 60.0, 500, dtype=np.float64)
    tr = sample_satellite_spk(spk_path, GATEWAY_NRHO_ORBIT.naif_id, ts, frame="MCI")
    radii_km = np.linalg.norm(tr.positions_m, axis=1) / 1_000.0
    assert float(np.min(radii_km)) > 2_000.0
    assert float(np.max(radii_km)) < 85_000.0
    # Strictly Moon-bound across all samples (no hyperbolic escape).
    speeds2 = np.sum(tr.velocities_mps**2, axis=1)
    radii_m = radii_km * 1_000.0
    assert np.all(0.5 * speeds2 - GRGM900C_MU_M3S2 / radii_m < 0.0)
