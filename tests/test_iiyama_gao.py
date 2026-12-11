"""Unit and GMAT-SPK integration tests for the Iiyama & Gao (2026) baseline."""

from __future__ import annotations

import math

import numpy as np
import pytest
import spiceypy

from ephem_comp.fitting.iiyama_gao import (
    LUNAR_ROTATION_RATE_RAD_S,
    chebyshev_lobatto_epochs,
    extract_osculating_oe_mid,
    fit_iiyama_gao,
    propagate_nominal_oe_pa,
)
from ephem_comp.quantization.coding import (
    decode_fixed_length,
    encode_fixed_length,
    semantic_group_order,
)
from ephem_comp.quantization.parameters import flatten_model, unflatten_model
from ephem_comp.quantization.sensitivity import (
    allocate_sensitivity_resolutions,
    compute_ensemble_bit_allocation,
    quantize_model,
)
from ephem_comp.truth.gmat_runner import DEFAULT_GMAT_OUT_DIR, IIYAMA_GAO_ORBITS
from ephem_comp.truth.lunar_frames import (
    GRGM900C_MU_M3S2,
    get_spk_coverage_et,
    keplerian_to_cartesian,
    transform_mci_to_pa,
    transform_mci_to_pai,
)
from ephem_comp.truth.spice_loader import spice_kernels


@pytest.mark.parametrize("ecc", [0.692, 0.0])
def test_nominal_oe_pa_velocity_matches_finite_difference(ecc: float) -> None:
    """Analytical PA velocity and udot must match high-order FD and t0 PAI->PA relation."""
    a_m = 11_315_940.0 if ecc > 0.0 else 3_870_000.0
    inc_rad = math.radians(59.373 if ecc > 0.0 else 89.986)
    raan_rad = math.radians(210.0)
    aop_rad = math.radians(92.494 if ecc > 0.0 else 0.0)
    ta_rad = math.radians(40.0)

    r_pai0, v_pai0 = keplerian_to_cartesian(
        a_m=a_m,
        ecc=ecc,
        inc_rad=inc_rad,
        raan_rad=raan_rad,
        aop_rad=aop_rad,
        ta_rad=ta_rad,
        mu_m3s2=GRGM900C_MU_M3S2,
    )
    oe_mid = extract_osculating_oe_mid(r_pai0, v_pai0, mu_m3s2=GRGM900C_MU_M3S2)

    t0 = 1_000.0
    dt_h = 2.0
    times = np.linspace(t0 - 1_800.0, t0 + 1_800.0, 25)
    r_pa, v_pa, u_rad, udot = propagate_nominal_oe_pa(times, t0, oe_mid)

    r_p2, _, u_p2, _ = propagate_nominal_oe_pa(times + 2.0 * dt_h, t0, oe_mid)
    r_p1, _, u_p1, _ = propagate_nominal_oe_pa(times + dt_h, t0, oe_mid)
    r_m1, _, u_m1, _ = propagate_nominal_oe_pa(times - dt_h, t0, oe_mid)
    r_m2, _, u_m2, _ = propagate_nominal_oe_pa(times - 2.0 * dt_h, t0, oe_mid)
    v_fd = (-r_p2 + 8.0 * r_p1 - 8.0 * r_m1 + r_m2) / (12.0 * dt_h)
    u_unwrap = np.unwrap(np.column_stack([u_m2, u_m1, u_rad, u_p1, u_p2]), axis=1)
    udot_fd = (
        -u_unwrap[:, 4] + 8.0 * u_unwrap[:, 3] - 8.0 * u_unwrap[:, 1] + u_unwrap[:, 0]
    ) / (12.0 * dt_h)

    assert np.max(np.linalg.norm(v_pa - v_fd, axis=1)) < 5e-9
    assert np.max(np.abs(udot - udot_fd)) < 1e-12

    r_at_t0, v_at_t0, _, _ = propagate_nominal_oe_pa(np.array([t0]), t0, oe_mid)
    omega_vec = np.array([0.0, 0.0, LUNAR_ROTATION_RATE_RAD_S])
    v_pa_expected = v_pai0 - np.cross(omega_vec, r_pai0)
    assert np.linalg.norm(r_at_t0[0] - r_pai0) < 1e-8
    assert np.linalg.norm(v_at_t0[0] - v_pa_expected) < 1e-11


def test_chebyshev_lobatto_epochs_properties() -> None:
    """Chebyshev-Lobatto nodes are monotonic, hit endpoints, and are symmetric."""
    t_start, t_end, n_int = 100.0, 7_300.0, 120
    epochs = chebyshev_lobatto_epochs(t_start, t_end, n_int)
    assert len(epochs) == n_int + 1
    assert epochs[0] == pytest.approx(t_start, rel=0.0, abs=1e-12)
    assert epochs[-1] == pytest.approx(t_end, rel=0.0, abs=1e-12)
    assert np.all(np.diff(epochs) > 0.0)
    assert np.max(np.abs((epochs + epochs[::-1]) - (t_start + t_end))) < 1e-10


def _build_synthetic_ig_models(
    mode: str,
    *,
    ecc: float = 0.692,
) -> tuple[list, np.ndarray, float, float]:
    """Generate 2 synthetic perturbed PA models on shifted arcs for unit testing."""
    a_m = 11_315_940.0 if ecc > 0.1 else 3_870_000.0
    inc_rad = math.radians(59.373 if ecc > 0.1 else 89.986)
    span_s = 7_200.0
    t_fit = chebyshev_lobatto_epochs(0.0, span_s, 120)
    t_mid = 0.5 * span_s

    models = []
    for shift_deg in (15.0, 45.0):
        r0, v0 = keplerian_to_cartesian(
            a_m=a_m,
            ecc=ecc,
            inc_rad=inc_rad,
            raan_rad=math.radians(300.0),
            aop_rad=math.radians(92.0 if ecc > 0.1 else 0.0),
            ta_rad=math.radians(shift_deg),
            mu_m3s2=GRGM900C_MU_M3S2,
        )
        oe_mid = extract_osculating_oe_mid(r0, v0, mu_m3s2=GRGM900C_MU_M3S2)
        r_oe, _, u_fit, _ = propagate_nominal_oe_pa(t_fit, t_mid, oe_mid)
        tau = (t_fit - t_mid) / (0.5 * span_s)
        pert = np.column_stack(
            [
                120.0 * np.sin(2.0 * u_fit) + 35.0 * (tau**2),
                -85.0 * np.cos(2.0 * u_fit) + 20.0 * tau,
                60.0 * (tau**3),
            ]
        )
        model = fit_iiyama_gao(
            t_fit,
            r_oe + pert,
            mode=mode,  # type: ignore[arg-type]
            cheby_order=8,
            r_pai_mid_m=r0,
            v_pai_mid_mps=v0,
            rcond=1e-6,
        )
        models.append(model)
    return models, t_fit, 0.0, span_s


@pytest.mark.parametrize("mode", ["cheby_only", "oe_cheby", "oe_cheby_fourier"])
def test_iiyama_gao_flatten_unflatten_and_quantize_roundtrip(mode: str) -> None:
    """Flatten/unflatten, quantization, ensemble bit allocation, and fixed coding round-trip."""
    models, t_fit, _, _ = _build_synthetic_ig_models(mode)
    alpha0, specs = flatten_model(models[0])
    rebuilt = unflatten_model(models[0], alpha0)
    r_orig, v_orig = models[0].evaluate_cartesian(t_fit)
    r_rebuilt, v_rebuilt = rebuilt.evaluate_cartesian(t_fit)
    assert np.max(np.abs(r_orig - r_rebuilt)) < 1e-12
    assert np.max(np.abs(v_orig - v_rebuilt)) < 1e-12

    perm, grp_sizes = semantic_group_order(specs)
    assert sorted(perm) == list(range(len(specs)))
    assert sum(grp_sizes) == len(specs)

    k_alloc = allocate_sensitivity_resolutions(
        models[0], t_fit, delta_pos_m=0.01, perturbation_scale=0.5
    )
    q_list = []
    alpha_rows = []
    for mod in models:
        a_vec, _ = flatten_model(mod)
        q_res = quantize_model(mod, k_alloc.resolutions_k)
        q_list.append(q_res.quantized_ints)
        alpha_rows.append(a_vec)

    for phys in (False, True):
        alloc = compute_ensemble_bit_allocation(
            q_list,
            np.vstack(alpha_rows),
            k_alloc.resolutions_k,
            specs,
            margin_bits_unbounded=1,
            use_physical_bounds=phys,
        )
        assert alloc.iiyama_gao_total_bits > 0
        for row_q in q_list:
            bs = encode_fixed_length(row_q, alloc.offset_fixed_spec)
            assert bs.n_bits == alloc.offset_total_bits
            assert decode_fixed_length(bs, alloc.offset_fixed_spec) == row_q


@pytest.mark.parametrize(
    ("mode", "ecc"),
    [
        ("cheby_only", 0.692),
        ("oe_cheby", 0.692),
        ("oe_cheby_fourier", 0.692),
        ("oe_cheby", 0.0),
    ],
)
def test_iiyama_gao_sensitivity_exactness(mode: str, ecc: float) -> None:
    """Allocated k_i is minimal such that 0.5*2^-k perturbation stays strictly < delta_pos_m."""
    models, t_fit, _, _ = _build_synthetic_ig_models(mode, ecc=ecc)
    mod = models[0]
    delta_x = 0.01
    scale = 0.5
    alloc = allocate_sensitivity_resolutions(
        mod, t_fit, delta_pos_m=delta_x, perturbation_scale=scale, k_min=-20, k_max=60
    )
    assert np.all(alloc.worst_pos_perturb_m < delta_x)

    alpha0, specs = flatten_model(mod)
    r_nom, _ = mod.evaluate_cartesian(t_fit)
    for spec in specs:
        i = spec.index
        k_i = int(alloc.resolutions_k[i])
        if k_i <= -20 or alloc.sensitivities_pos_m[i] <= 0.0:
            continue
        step_prev = math.ldexp(scale, -(k_i - 1))
        signs = (1.0,) if (spec.group == "ig_oe" and spec.element_idx == 1 and ecc <= 1e-12) else (
            -1.0,
            1.0,
        )
        worst_prev = 0.0
        for sign in signs:
            a_p = alpha0.copy()
            a_p[i] += sign * step_prev
            if spec.group == "ig_oe" and spec.element_idx == 1 and (a_p[i] < 0.0 or a_p[i] >= 1.0):
                worst_prev = float("inf")
                continue
            rp, _ = unflatten_model(mod, a_p).evaluate_cartesian(t_fit)
            worst_prev = max(worst_prev, float(np.max(np.linalg.norm(rp - r_nom, axis=1))))
        assert worst_prev >= delta_x - 1e-13


def _sample_pa_pai(
    naif_id: int, times_et: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    states_km = np.empty((len(times_et), 6), dtype=np.float64)
    target = str(int(naif_id))
    for idx, et in enumerate(times_et):
        st, _ = spiceypy.spkezr(target, float(et), "J2000", "NONE", "MOON")
        states_km[idx] = st
    r_mci = states_km[:, :3] * 1_000.0
    v_mci = states_km[:, 3:6] * 1_000.0
    r_pa, v_pa = transform_mci_to_pa(times_et, r_mci, v_mci)
    r_pai, v_pai = transform_mci_to_pai(times_et, r_mci, v_mci)
    return r_pa, v_pa, r_pai, v_pai


def test_iiyama_gao_table2_anchor_replication() -> None:
    """Verify exact Table-2 anchor points on GMAT SPKs (skip if SPKs absent)."""
    spk_30h = DEFAULT_GMAT_OUT_DIR / "elfo_30h_lcrns.bsp"
    spk_polar = DEFAULT_GMAT_OUT_DIR / "polar_6h.bsp"
    if not (spk_30h.exists() and spk_polar.exists()):
        pytest.skip("GMAT SPK files not present in data/raw/gmat/.")

    fit_min = 360
    t_fit_dur = fit_min * 60.0

    cases = [
        ("elfo_30h_lcrns", spk_30h, 13, "oe_cheby_fourier", (0.25, 0.38), (0.55, 0.85), (850, 930)),
        ("polar_6h", spk_polar, 17, "oe_cheby", (0.14, 0.25), (0.32, 0.55), (850, 950)),
    ]

    for orb_name, spk_path, order, mode, pos_rng, vel_rng, bit_rng in cases:
        orb = IIYAMA_GAO_ORBITS[orb_name]
        t_kep = 2.0 * math.pi * math.sqrt(((orb.a_km * 1_000.0) ** 3) / GRGM900C_MU_M3S2)
        step_s = int(round(t_kep / 30.0))

        with spice_kernels(extra_kernels=[spk_path]):
            t_cov0, _ = get_spk_coverage_et(spk_path, orb.naif_id)
            starts = t_cov0 + np.arange(30, dtype=np.float64) * step_s

            # Sample a 10-second evaluation cadence for fast CI runtime while fitting on 1 pt/min.
            models = []
            models_unreg = []
            eval_grid = []
            for t_init in starts:
                t_end = t_init + t_fit_dur
                t_mid = 0.5 * (t_init + t_end)
                t_fit = chebyshev_lobatto_epochs(t_init, t_end, fit_min)
                t_eval = np.linspace(t_init, t_end, fit_min * 6 + 1)

                r_pa_fit, _, _, _ = _sample_pa_pai(orb.naif_id, t_fit)
                r_pa_ev, v_pa_ev, _, _ = _sample_pa_pai(orb.naif_id, t_eval)
                _, _, r_pai0, v_pai0 = _sample_pa_pai(orb.naif_id, np.array([t_mid]))

                mod = fit_iiyama_gao(
                    t_fit,
                    r_pa_fit,
                    mode=mode,  # type: ignore[arg-type]
                    cheby_order=order,
                    r_pai_mid_m=r_pai0[0],
                    v_pai_mid_mps=v_pai0[0],
                    rcond=1e-6,
                )
                models.append(mod)
                if orb_name == "elfo_30h_lcrns":
                    mod_u = fit_iiyama_gao(
                        t_fit,
                        r_pa_fit,
                        mode="oe_cheby_fourier",
                        cheby_order=order,
                        r_pai_mid_m=r_pai0[0],
                        v_pai_mid_mps=v_pai0[0],
                        rcond=None,
                    )
                    models_unreg.append(mod_u)
                eval_grid.append((t_eval, r_pa_ev, v_pa_ev))

        pos_u, vel_u = [], []
        for mod, (t_eval, r_true, v_true) in zip(models, eval_grid, strict=True):
            r_hat, v_hat = mod.evaluate_cartesian(t_eval)
            pos_u.append(np.linalg.norm(r_hat - r_true, axis=1))
            vel_u.append(np.linalg.norm(v_hat - v_true, axis=1))
        pos_p95 = float(np.percentile(np.concatenate(pos_u), 95))
        vel_p95_mms = float(np.percentile(np.concatenate(vel_u), 95) * 1e3)
        assert pos_rng[0] <= pos_p95 <= pos_rng[1]
        assert vel_rng[0] <= vel_p95_mms <= vel_rng[1]

        # Sensitivity quantization across all 30 arcs (using 1 pt/min eval grid + half-LSB).
        k_vecs = [
            allocate_sensitivity_resolutions(
                mod,
                chebyshev_lobatto_epochs(mod.t_start, mod.t_end, fit_min),
                delta_pos_m=0.01,
                perturbation_scale=0.5,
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
            margin_bits_unbounded=1,
            use_physical_bounds=True,
        )
        assert bit_rng[0] <= alloc.iiyama_gao_total_bits <= bit_rng[1]
        assert 750 <= alloc.offset_total_bits <= alloc.iiyama_gao_total_bits

        # Verify end-to-end quantized + fixed-length decoded accuracy matches unquantized < 2%.
        pos_q, vel_q = [], []
        for mod, q_int, (t_eval, r_true, v_true) in zip(models, q_rows, eval_grid, strict=True):
            bs = encode_fixed_length(q_int, alloc.offset_fixed_spec)
            q_dec = decode_fixed_length(bs, alloc.offset_fixed_spec)
            assert q_dec == q_int
            vals_dec = np.array(
                [math.ldexp(float(q), -int(k)) for q, k in zip(q_dec, k_max, strict=True)],
                dtype=np.float64,
            )
            mod_dec = unflatten_model(mod, vals_dec)
            r_hat, v_hat = mod_dec.evaluate_cartesian(t_eval)
            pos_q.append(np.linalg.norm(r_hat - r_true, axis=1))
            vel_q.append(np.linalg.norm(v_hat - v_true, axis=1))

        pos_q_p95 = float(np.percentile(np.concatenate(pos_q), 95))
        vel_q_p95_mms = float(np.percentile(np.concatenate(vel_q), 95) * 1e3)
        assert abs(pos_q_p95 - pos_p95) < 0.015
        assert abs(vel_q_p95_mms - vel_p95_mms) < 0.025

        if orb_name == "elfo_30h_lcrns":
            alpha_unreg = np.vstack([flatten_model(m)[0] for m in models_unreg])
            q_unreg = [quantize_model(m, k_max).quantized_ints for m in models_unreg]
            alloc_unreg = compute_ensemble_bit_allocation(
                q_unreg,
                alpha_unreg,
                k_max,
                specs,
                margin_bits_unbounded=1,
                use_physical_bounds=True,
            )
            assert alloc_unreg.iiyama_gao_total_bits - alloc.iiyama_gao_total_bits > 150
