"""Unit and GMAT-SPK integration tests for the Sundman eccentric-anomaly modulated basis."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import spiceypy

from ephem_comp.elements.equinoctial import equinoctial_to_cartesian
from ephem_comp.elements.reference import normalize_time
from ephem_comp.fitting.anomaly_modulated import (
    LUNAR_HALF_SIDEREAL_OMEGA,
    AnomalyModulatedElementSeries,
    AnomalyModulatedEphemerisModel,
    EccentricCarrier,
    fit_equinoctial_anomaly_modulated,
)
from ephem_comp.fitting.baselines import (
    extract_equinoctial_frequency_catalog,
    fit_equinoctial_with_frequencies,
)
from ephem_comp.fitting.iiyama_gao import chebyshev_lobatto_epochs, fit_iiyama_gao
from ephem_comp.quantization.coding import (
    decode_column_golomb_rice,
    decode_fixed_length,
    encode_column_golomb_rice,
    encode_fixed_length,
    semantic_group_order,
)
from ephem_comp.quantization.parameters import (
    canonicalize_equinoctial_model,
    flatten_model,
    unflatten_model,
)
from ephem_comp.quantization.sensitivity import (
    allocate_sensitivity_resolutions,
    compute_ensemble_bit_allocation,
    quantize_model,
)
from ephem_comp.truth.gmat_runner import DEFAULT_GMAT_OUT_DIR, IIYAMA_GAO_ORBITS
from ephem_comp.truth.lunar_frames import (
    GRGM900C_MU_M3S2,
    get_spk_coverage_et,
    transform_mci_to_pa,
    transform_mci_to_pai,
)
from ephem_comp.truth.spice_loader import TrajectoryData, spice_kernels


def _sample_mci_traj(naif_id: int, times_et: np.ndarray) -> TrajectoryData:
    target = str(int(naif_id))
    st = np.empty((len(times_et), 6), dtype=np.float64)
    for idx, et in enumerate(times_et):
        val, _ = spiceypy.spkezr(target, float(et), "J2000", "NONE", "MOON")
        st[idx] = val
    return TrajectoryData(
        times_et=times_et.copy(),
        positions_m=st[:, :3] * 1_000.0,
        velocities_mps=st[:, 3:6] * 1_000.0,
        mu_m3s2=GRGM900C_MU_M3S2,
        target=target,
        observer="MOON",
        frame="MCI",
        epoch_utc="",
    )


def _make_synthetic_anomaly_traj(
    ecc: float, n_pts: int = 400
) -> tuple[TrajectoryData, np.ndarray]:
    t_start, t_end = 0.0, 5.0 * 86_400.0
    times = np.linspace(t_start, t_end, n_pts)
    t_mid = 0.5 * (t_start + t_end)
    x = normalize_time(times, t_start, t_end)
    a0 = 11_315_940.0 if ecc > 0.1 else 3_870_000.0
    n0 = math.sqrt(GRGM900C_MU_M3S2 / (a0**3))
    carrier = EccentricCarrier(
        e_bar=ecc,
        pomega_bar_rad=1.1 if ecc > 0.0 else 0.0,
        lam0_bar_rad=2.3,
        n_bar_rad_s=n0,
    )
    e_anom = carrier.evaluate_anomaly(times, t_mid)
    dt_mid = times - t_mid

    a_t = a0 + 1_200.0 * np.cos(e_anom) + 350.0 * x * np.sin(2.0 * e_anom)
    h_t = ecc * math.sin(1.1) + 4e-4 * np.cos(2.0 * e_anom) + 2e-4 * np.cos(
        LUNAR_HALF_SIDEREAL_OMEGA * dt_mid
    )
    k_t = ecc * math.cos(1.1) + 4e-4 * np.sin(2.0 * e_anom)
    p_t = 0.25 + 3e-4 * np.sin(e_anom)
    q_t = 0.45 + 3e-4 * np.cos(e_anom)
    lam_t = 2.3 + n0 * dt_mid + 2e-3 * np.sin(e_anom) + 5e-4 * x * np.cos(e_anom)

    elems = np.column_stack([a_t, h_t, k_t, p_t, q_t, lam_t])
    r, v = equinoctial_to_cartesian(elems, GRGM900C_MU_M3S2)
    traj = TrajectoryData(times, r, v, GRGM900C_MU_M3S2, "SYNTH", "MOON", "MCI", "")
    return traj, times


def test_anomaly_modulated_exact_recovery_and_circular_limit() -> None:
    """Exact linear span recovers synthetic E-carrier orbit; e=0 collapses E(t) == M(t)."""
    traj, times = _make_synthetic_anomaly_traj(ecc=0.69)
    # Use small modulation order matching synthetic signal and exact carrier from trajectory.
    series = [
        AnomalyModulatedElementSeries(
            t_start=float(times[0]),
            t_end=float(times[-1]),
            poly_order=4,
            poly_coeffs=np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
            harmonics_e=np.array([1, 2, 3], dtype=np.int64),
            harmonics_slow=np.zeros(3, dtype=np.int64),
            amp_orders=np.ones(3, dtype=np.int64),
            cos_coeffs=[np.array([150.0, 20.0]), np.array([-80.0, 10.0]), np.array([25.0, 0.0])],
            sin_coeffs=[np.array([40.0, -15.0]), np.array([30.0, 5.0]), np.array([-10.0, 2.0])],
        )
    ]
    half_span = 0.5 * (float(times[-1]) - float(times[0]))
    a0_m = 11_315_940.0
    n0 = math.sqrt(GRGM900C_MU_M3S2 / (a0_m**3))
    pomega0 = 0.535
    h0 = 0.69 * math.sin(pomega0)
    k0 = 0.69 * math.cos(pomega0)
    a_base = np.array([a0_m, h0, k0, 0.25, 0.45, 2.3])
    poly_vecs = [np.array([a_base[c], 0.0, 0.0, 0.0, 0.0]) for c in range(6)]
    poly_vecs[5][1] = n0 * half_span
    scales = [1.0, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8]
    carrier_true = EccentricCarrier(
        e_bar=0.69,
        pomega_bar_rad=pomega0,
        lam0_bar_rad=2.3,
        n_bar_rad_s=n0,
    )
    elems_list = [
        replace(
            series[0],
            poly_coeffs=poly_vecs[c],
            cos_coeffs=[scales[c] * arr for arr in series[0].cos_coeffs],
            sin_coeffs=[scales[c] * arr for arr in series[0].sin_coeffs],
        )
        for c in range(6)
    ]
    model_true = AnomalyModulatedEphemerisModel(
        carrier=carrier_true,
        element_models=tuple(elems_list),
        mu_m3s2=GRGM900C_MU_M3S2,
        max_condition_number=1.0,
    )
    r_true, v_true = model_true.evaluate_cartesian(times)
    traj_exact = TrajectoryData(times, r_true, v_true, GRGM900C_MU_M3S2, "EXACT", "MOON", "MCI", "")

    fit_e = fit_equinoctial_anomaly_modulated(
        traj_exact,
        harmonics_e=[1, 2, 3],
        amp_orders=1,
        poly_order=4,
        carrier_type="eccentric",
    )
    r_hat, v_hat = fit_e.evaluate_cartesian(times)
    # Extracted carrier e_bar differs ~1e-8 from planted constant due to tiny harmonic terms.
    assert np.max(np.linalg.norm(r_hat - r_true, axis=1)) < 5e-1
    assert np.max(np.linalg.norm(v_hat - v_true, axis=1)) < 5e-5

    # Exact circular e_bar=0 identity: carrier.evaluate_anomaly == mean_anom to machine prec.
    c_zero = EccentricCarrier(
        e_bar=0.0,
        pomega_bar_rad=1.2,
        lam0_bar_rad=2.3,
        n_bar_rad_s=n0,
    )
    e_zero = c_zero.evaluate_anomaly(times, 0.5 * (times[0] + times[-1]))
    m_zero = (2.3 - 1.2) + n0 * (times - 0.5 * (times[0] + times[-1]))
    assert np.max(np.abs(e_zero - m_zero)) < 1e-13

    # Near-circular e~0 limit: carrier_type="eccentric" and "mean" match to sub-0.1 mm.
    traj_circ, t_c = _make_synthetic_anomaly_traj(ecc=0.0, n_pts=250)
    fit_ce = fit_equinoctial_anomaly_modulated(
        traj_circ, harmonics_e=[1, 2, 3], amp_orders=1, poly_order=4, carrier_type="eccentric"
    )
    fit_cm = fit_equinoctial_anomaly_modulated(
        traj_circ, harmonics_e=[1, 2, 3], amp_orders=1, poly_order=4, carrier_type="mean"
    )
    rc_e, vc_e = fit_ce.evaluate_cartesian(t_c)
    rc_m, vc_m = fit_cm.evaluate_cartesian(t_c)
    assert np.max(np.linalg.norm(rc_e - rc_m, axis=1)) < 1e-4
    assert np.max(np.linalg.norm(vc_e - vc_m, axis=1)) < 1e-7
    ops = fit_ce.eval_ops_count()
    assert ops["total"] > 65


@pytest.mark.parametrize("include_freqs", [True, False])
def test_anomaly_modulated_flatten_unflatten_quantize_and_coding(include_freqs: bool) -> None:
    """Round-trip flatten/unflatten, sensitivity k_i exactness, fixed coding, and Column-Rice."""
    traj1, t1 = _make_synthetic_anomaly_traj(ecc=0.69, n_pts=300)
    traj2 = TrajectoryData(
        t1 + 5.0 * 86_400.0,
        traj1.positions_m.copy(),
        traj1.velocities_mps.copy(),
        traj1.mu_m3s2,
        "S2",
        "MOON",
        "MCI",
        "",
    )
    m1 = fit_equinoctial_anomaly_modulated(
        traj1,
        harmonics_e=[0, 1, 2, 3],
        harmonics_slow=[1, 0, 0, 0],
        amp_orders=[0, 1, 1, 1],
        poly_order=4,
    )
    m2 = fit_equinoctial_anomaly_modulated(
        traj2,
        harmonics_e=[0, 1, 2, 3],
        harmonics_slow=[1, 0, 0, 0],
        amp_orders=[0, 1, 1, 1],
        poly_order=4,
    )

    vals1, specs1 = flatten_model(m1, include_frequencies=include_freqs)
    rebuilt = unflatten_model(m1, vals1, include_frequencies=include_freqs)
    r_orig, v_orig = m1.evaluate_cartesian(t1)
    r_reb, v_reb = rebuilt.evaluate_cartesian(t1)
    assert np.max(np.abs(r_orig - r_reb)) < 1e-11
    assert np.max(np.abs(v_orig - v_reb)) < 1e-13

    perm, gsizes = semantic_group_order(specs1)
    assert sorted(perm) == list(range(len(specs1)))
    assert sum(gsizes) == len(specs1)

    delta_x = 0.1
    scale = 0.5
    alloc = allocate_sensitivity_resolutions(
        m1,
        t1[::4],
        delta_pos_m=delta_x,
        include_frequencies=include_freqs,
        perturbation_scale=scale,
        k_min=-20,
        k_max=60,
    )
    assert np.all(alloc.worst_pos_perturb_m < delta_x)

    # Verify k_i is minimal (k_i - 1 exceeds delta_pos_m on active params).
    for sp in specs1:
        i = sp.index
        k_i = int(alloc.resolutions_k[i])
        if k_i <= -20 or alloc.sensitivities_pos_m[i] <= 0.0:
            continue
        step_prev = math.ldexp(scale, -(k_i - 1))
        worst_prev = 0.0
        for sign in (-1.0, 1.0):
            v_p = vals1.copy()
            v_p[i] += sign * step_prev
            try:
                m_p = unflatten_model(m1, v_p, include_frequencies=include_freqs)
                rp, _ = m_p.evaluate_cartesian(t1[::4])
            except ValueError:
                worst_prev = float("inf")
                continue
            worst_prev = max(worst_prev, float(np.max(np.linalg.norm(rp - r_orig[::4], axis=1))))
        assert worst_prev >= delta_x - 1e-12

    q_rows = [
        quantize_model(m, alloc.resolutions_k, include_freqs).quantized_ints for m in (m1, m2)
    ]
    alpha_rows = np.vstack([flatten_model(m, include_freqs)[0] for m in (m1, m2)])
    for use_phys in (False, True):
        bit_alloc = compute_ensemble_bit_allocation(
            q_rows,
            alpha_rows,
            alloc.resolutions_k,
            specs1,
            margin_bits_unbounded=1,
            use_physical_bounds=use_phys,
        )
        for row in q_rows:
            bs = encode_fixed_length(row, bit_alloc.offset_fixed_spec)
            assert decode_fixed_length(bs, bit_alloc.offset_fixed_spec) == row

    bs_rice = encode_column_golomb_rice(q_rows)
    assert decode_column_golomb_rice(bs_rice, len(q_rows), len(specs1)) == q_rows


def test_anomaly_modulated_beats_time_fourier_on_gmat_elfo_and_polar() -> None:
    """Integration check on real 36d GMAT SPKs (ELFO 5d E-carrier gain + Polar 7d bits & extrap)."""
    spk_30h = DEFAULT_GMAT_OUT_DIR / "elfo_30h_lcrns.bsp"
    spk_polar = DEFAULT_GMAT_OUT_DIR / "polar_6h.bsp"
    if not (spk_30h.exists() and spk_polar.exists()):
        pytest.skip("GMAT SPK files not present in data/raw/gmat/.")

    # 1) 30h ELFO over 5 days: Sundman E(t) vs uniform-time M(t) at matched K=10, mA=2, p=8.
    orb30 = IIYAMA_GAO_ORBITS["elfo_30h_lcrns"]
    with spice_kernels(extra_kernels=[spk_30h]):
        t0_30, _ = get_spk_coverage_et(spk_30h, orb30.naif_id)
        t_fit_30 = np.linspace(t0_30, t0_30 + 5.0 * 86_400.0, 1201)
        t_ev_30 = np.linspace(t0_30, t0_30 + 5.0 * 86_400.0, 2401)
        traj30_f = _sample_mci_traj(orb30.naif_id, t_fit_30)
        traj30_e = _sample_mci_traj(orb30.naif_id, t_ev_30)

    harm_e = list(range(1, 11))
    mod_ecc = fit_equinoctial_anomaly_modulated(
        traj30_f, harmonics_e=harm_e, amp_orders=2, poly_order=8, carrier_type="eccentric"
    )
    mod_mean = fit_equinoctial_anomaly_modulated(
        traj30_f, harmonics_e=harm_e, amp_orders=2, poly_order=8, carrier_type="mean"
    )
    assert mod_ecc.total_parameters() == mod_mean.total_parameters()
    assert mod_ecc.max_condition_number < 500.0

    re_e, ve_e = mod_ecc.evaluate_cartesian(t_ev_30)
    re_m, ve_m = mod_mean.evaluate_cartesian(t_ev_30)
    pos_p95_ecc = float(
        np.percentile(np.linalg.norm(re_e - traj30_e.positions_m, axis=1), 95)
    )
    vel_p95_ecc = float(
        np.percentile(np.linalg.norm(ve_e - traj30_e.velocities_mps, axis=1), 95) * 1e3
    )
    pos_p95_mean = float(
        np.percentile(np.linalg.norm(re_m - traj30_e.positions_m, axis=1), 95)
    )
    vel_p95_mean = float(
        np.percentile(np.linalg.norm(ve_m - traj30_e.velocities_mps, axis=1), 95) * 1e3
    )

    assert pos_p95_ecc < 50.0
    assert vel_p95_ecc < 6.0
    assert pos_p95_mean / pos_p95_ecc > 5.0
    assert vel_p95_mean / vel_p95_ecc > 5.0

    # 2) Polar 6h over 2x 7-day segments (out-of-sample catalog + quantized bits + extrapolation).
    orb_pol = IIYAMA_GAO_ORBITS["polar_6h"]
    dur_7d = 7.0 * 86_400.0
    with spice_kernels(extra_kernels=[spk_polar]):
        t0_p, _ = get_spk_coverage_et(spk_polar, orb_pol.naif_id)
        tf0 = _sample_mci_traj(orb_pol.naif_id, np.linspace(t0_p, t0_p + dur_7d, 1200))
        tf1 = _sample_mci_traj(orb_pol.naif_id, np.linspace(t0_p + dur_7d, t0_p + 2 * dur_7d, 1200))
        te1 = _sample_mci_traj(orb_pol.naif_id, np.linspace(t0_p + dur_7d, t0_p + 2 * dur_7d, 2401))

        # +3h extrapolation past seg 1 end and 6h IG baseline ending at seg 1 end.
        t_end_s1 = t0_p + 2 * dur_7d
        t_ext = t_end_s1 + np.array([10_800.0], dtype=np.float64)
        traj_ext = _sample_mci_traj(orb_pol.naif_id, t_ext)
        rx_pa, _ = transform_mci_to_pa(t_ext, traj_ext.positions_m, traj_ext.velocities_mps)

        ts_ig = t_end_s1 - 6.0 * 3_600.0
        t_ig_fit = chebyshev_lobatto_epochs(ts_ig, t_end_s1, 360)
        tr_ig = _sample_mci_traj(orb_pol.naif_id, t_ig_fit)
        rp_ig, _ = transform_mci_to_pa(t_ig_fit, tr_ig.positions_m, tr_ig.velocities_mps)
        tm_ig = 0.5 * (ts_ig + t_end_s1)
        tr_mid = _sample_mci_traj(orb_pol.naif_id, np.array([tm_ig]))
        rpai_m, vpai_m = transform_mci_to_pai(
            np.array([tm_ig]), tr_mid.positions_m, tr_mid.velocities_mps
        )

    cat = extract_equinoctial_frequency_catalog(
        tf0,
        total_freqs=60,
        amp_order=1,
        poly_order=6,
        min_freqs_per_elem=2,
        max_freqs_per_elem=36,
        step=2,
    )
    m_pol_1 = canonicalize_equinoctial_model(
        fit_equinoctial_with_frequencies(tf1, cat, amp_order=1, poly_order=6)
    )
    k_alloc = allocate_sensitivity_resolutions(
        m_pol_1,
        tf1.times_et[::4],
        delta_pos_m=0.2,
        include_frequencies=False,
        perturbation_scale=0.5,
    )
    _, specs_p = flatten_model(m_pol_1, include_frequencies=False)
    a_p, _ = flatten_model(m_pol_1, include_frequencies=False)
    q_p = quantize_model(m_pol_1, k_alloc.resolutions_k, include_frequencies=False).quantized_ints
    bit_alloc = compute_ensemble_bit_allocation(
        [q_p], a_p[None, :], k_alloc.resolutions_k, specs_p, margin_bits_unbounded=1
    )
    assert bit_alloc.iiyama_gao_total_bits < 4_000
    bs_p = encode_fixed_length(q_p, bit_alloc.offset_fixed_spec)
    q_dec = decode_fixed_length(bs_p, bit_alloc.offset_fixed_spec)
    vals_q = np.array(
        [math.ldexp(float(q), -int(k)) for q, k in zip(q_dec, k_alloc.resolutions_k, strict=True)]
    )
    m_pol_q = unflatten_model(m_pol_1, vals_q, include_frequencies=False)
    rq, vq = m_pol_q.evaluate_cartesian(te1.times_et)
    assert float(np.percentile(np.linalg.norm(rq - te1.positions_m, axis=1), 95)) < 15.0
    assert float(np.percentile(np.linalg.norm(vq - te1.velocities_mps, axis=1), 95) * 1e3) < 3.0

    ig_mod = fit_iiyama_gao(
        t_ig_fit,
        rp_ig,
        mode="oe_cheby",
        cheby_order=16,
        r_pai_mid_m=rpai_m[0],
        v_pai_mid_mps=vpai_m[0],
    )
    rh_ext_eq, _ = m_pol_q.evaluate_cartesian(t_ext)
    rh_ext_ig, _ = ig_mod.evaluate_cartesian(t_ext)
    assert float(np.linalg.norm(rh_ext_eq[0] - traj_ext.positions_m[0])) < 100.0
    assert float(np.linalg.norm(rh_ext_ig[0] - rx_pa[0])) > 1e6
