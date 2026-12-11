"""Unit tests for quantization, fixed-length/entropy coding, and inter-segment prediction."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ephem_comp.basis.modulated import ModulatedFourierSeries, PoissonSeries
from ephem_comp.elements.equinoctial import equinoctial_to_cartesian
from ephem_comp.fitting.baselines import (
    EquinoctialEphemerisModel,
    extract_equinoctial_frequency_catalog,
    fit_cartesian_chebyshev,
    fit_equinoctial_modulated,
    fit_equinoctial_with_frequencies,
)
from ephem_comp.fitting.fitter import FitDiagnostics
from ephem_comp.quantization.coding import (
    category_suffix_entropy_bits,
    decode_canonical_huffman,
    decode_canonical_huffman_sequence,
    decode_column_golomb_rice,
    decode_fixed_length,
    decode_golomb_rice,
    encode_canonical_huffman,
    encode_canonical_huffman_sequence,
    encode_column_golomb_rice,
    encode_fixed_length,
    encode_golomb_rice,
    semantic_group_order,
    zigzag_decode,
    zigzag_encode,
)
from ephem_comp.quantization.parameters import (
    canonicalize_equinoctial_model,
    flatten_model,
    unflatten_model,
)
from ephem_comp.quantization.prediction import (
    decode_adaptive_segment_sequence,
    decode_segment_sequence,
    encode_adaptive_segment_sequence,
    encode_segment_sequence,
    predict_intersegment_residuals,
    reconstruct_intersegment_sequence,
)
from ephem_comp.quantization.sensitivity import (
    allocate_sensitivity_resolutions,
    compute_ensemble_bit_allocation,
    quantize_model,
)
from ephem_comp.truth.spice_loader import TrajectoryData

_MU_EARTH_MOON = 4.035032e14
_DAY_S = 86_400.0


def _make_synthetic_lunar_trajectory(
    start_et: float = 0.0,
    duration_days: float = 90.0,
    n_pts: int = 241,
) -> TrajectoryData:
    """Create a realistic lunar-scale perturbed elliptical trajectory in SI units."""
    t = np.linspace(start_et, start_et + duration_days * _DAY_S, n_pts, dtype=np.float64)
    w_orb = 2.0 * np.pi / (27.32166 * _DAY_S)
    w_ev = 2.0 * np.pi / (31.8 * _DAY_S)
    w_var = 2.0 * np.pi / (14.765 * _DAY_S)

    a = 3.844e8 + 2.5e6 * np.cos(w_var * t) + 1.2e6 * (1.0 + 0.1 * np.sin(w_ev * t)) * np.cos(
        w_orb * t + 0.3
    )
    h = 0.045 * np.sin(0.02 * w_orb * t + 0.4) + 0.01 * np.cos(w_ev * t)
    k = 0.045 * np.cos(0.02 * w_orb * t + 0.4) + 0.01 * np.sin(w_ev * t)
    p = 0.22 * np.sin(-0.004 * w_orb * t + 0.2) + 0.002 * np.cos(w_var * t)
    q = 0.22 * np.cos(-0.004 * w_orb * t + 0.2) + 0.002 * np.sin(w_var * t)
    lam = 1.2 + w_orb * t + 0.04 * np.sin(w_ev * t)

    elements = np.column_stack([a, h, k, p, q, lam])
    pos, vel = equinoctial_to_cartesian(elements, _MU_EARTH_MOON)
    return TrajectoryData(
        times_et=t,
        positions_m=pos,
        velocities_mps=vel,
        mu_m3s2=_MU_EARTH_MOON,
        target="MOON_SYNTH",
        observer="EARTH",
        frame="J2000",
        epoch_utc="SYNTH",
    )


def _build_synthetic_equinoctial_model(
    amp_order: int,
    phase_order: int,
    *,
    phase_mode: str = "per_term",
    use_poisson: bool = False,
) -> EquinoctialEphemerisModel:
    t0, t1 = 100.0, 100.0 + 30.0 * _DAY_S
    rng = np.random.default_rng(100 + 17 * amp_order + phase_order)
    models = []
    diags = []

    base_polys = [
        [3.84e8, 1.0e4],
        [0.03, 1e-3],
        [-0.04, 1e-3],
        [0.15, -5e-4],
        [0.16, 4e-4],
        [8.9, 10.5],  # > 2*pi to test canonicalization too
    ]
    base_scales = [1e6, 5e-3, 5e-3, 2e-3, 2e-3, 0.02]
    freqs = np.array([2.66e-6, 4.92e-6], dtype=np.float64)

    for col in range(6):
        sc = base_scales[col]
        poly = np.array(base_polys[col], dtype=np.float64)
        if use_poisson:
            cos_c = [rng.normal(0.0, sc, size=amp_order + 1) for _ in freqs]
            sin_c = [rng.normal(0.0, sc, size=amp_order + 1) for _ in freqs]
            em = PoissonSeries(
                t_start=t0,
                t_end=t1,
                poly_order=1,
                poly_coeffs=poly,
                frequencies=freqs.copy(),
                amp_orders=np.full(len(freqs), amp_order, dtype=np.int64),
                cos_coeffs=cos_c,
                sin_coeffs=sin_c,
            )
        elif phase_mode == "per_term":
            cos_c = [rng.normal(0.0, sc, size=amp_order + 1) for _ in freqs]
            sin_c = [rng.normal(0.0, sc, size=amp_order + 1) for _ in freqs]
            phi_c = [rng.normal(0.0, 0.08, size=phase_order) for _ in freqs]
            em = ModulatedFourierSeries(
                t_start=t0,
                t_end=t1,
                poly_order=1,
                poly_coeffs=poly,
                frequencies=freqs.copy(),
                amp_orders=np.full(len(freqs), amp_order, dtype=np.int64),
                cos_coeffs=cos_c,
                sin_coeffs=sin_c,
                phase_mode="per_term",
                phase_orders=np.full(len(freqs), phase_order, dtype=np.int64),
                phase_coeffs=phi_c,
            )
        else:
            comb = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int64)
            cos_c = [rng.normal(0.0, sc, size=amp_order + 1) for _ in range(len(comb))]
            sin_c = [rng.normal(0.0, sc, size=amp_order + 1) for _ in range(len(comb))]
            phi_c = [rng.normal(0.0, 0.05, size=phase_order) for _ in freqs]
            em = ModulatedFourierSeries(
                t_start=t0,
                t_end=t1,
                poly_order=1,
                poly_coeffs=poly,
                frequencies=freqs.copy(),
                amp_orders=np.full(len(comb), amp_order, dtype=np.int64),
                cos_coeffs=cos_c,
                sin_coeffs=sin_c,
                phase_mode="fundamental",
                phase_orders=np.full(len(freqs), phase_order, dtype=np.int64),
                phase_coeffs=phi_c,
                freq_combinations=comb,
            )
        models.append(em)
        diags.append(FitDiagnostics(condition_number=1.5, train_rms=1e-6, n_nfev=1, success=True))

    return EquinoctialEphemerisModel(
        element_models=tuple(models),
        diagnostics=tuple(diags),
        mu_m3s2=_MU_EARTH_MOON,
    )


@pytest.mark.parametrize(
    ("amp_order", "phase_order", "phase_mode", "use_poisson"),
    [
        (0, 0, "per_term", False),
        (2, 0, "per_term", False),
        (0, 2, "per_term", False),
        (1, 2, "per_term", False),
        (1, 2, "fundamental", False),
        (2, 0, "per_term", True),
    ],
)
@pytest.mark.parametrize("include_frequencies", [True, False])
def test_flatten_unflatten_roundtrip_all_models(
    amp_order: int,
    phase_order: int,
    phase_mode: str,
    use_poisson: bool,
    include_frequencies: bool,
) -> None:
    model = _build_synthetic_equinoctial_model(
        amp_order, phase_order, phase_mode=phase_mode, use_poisson=use_poisson
    )
    vals, specs = flatten_model(model, include_frequencies=include_frequencies)
    expected_n = model.total_parameters(include_frequencies=include_frequencies)
    assert len(vals) == len(specs) == expected_n

    rebuilt = unflatten_model(model, vals, include_frequencies=include_frequencies)
    vals2, specs2 = flatten_model(rebuilt, include_frequencies=include_frequencies)
    assert np.array_equal(vals, vals2)
    assert specs == specs2

    t = np.linspace(model.element_models[0].t_start, model.element_models[0].t_end, 41)
    r1, v1 = model.evaluate_cartesian(t)
    r2, v2 = rebuilt.evaluate_cartesian(t)
    assert np.array_equal(r1, r2)
    assert np.array_equal(v1, v2)


def test_flatten_unflatten_roundtrip_cartesian_chebyshev() -> None:
    traj = _make_synthetic_lunar_trajectory(duration_days=30.0, n_pts=121)
    cart = fit_cartesian_chebyshev(traj, degree=7, n_segments=3)
    vals, specs = flatten_model(cart, include_frequencies=True)
    assert len(vals) == len(specs) == cart.total_parameters()

    rebuilt = unflatten_model(cart, vals, include_frequencies=True)
    vals2, _ = flatten_model(rebuilt, include_frequencies=True)
    assert np.array_equal(vals, vals2)
    r1, v1 = cart.evaluate_cartesian(traj.times_et)
    r2, v2 = rebuilt.evaluate_cartesian(traj.times_et)
    assert np.array_equal(r1, r2)
    assert np.array_equal(v1, v2)


def test_canonicalize_lam_wrapping_invariance() -> None:
    model = _build_synthetic_equinoctial_model(1, 1)
    canon = canonicalize_equinoctial_model(model)
    lam0 = canon.element_models[5].poly_coeffs[0]
    assert 0.0 <= lam0 < 2.0 * np.pi

    _, specs = flatten_model(canon, include_frequencies=True)
    lam_specs = [s for s in specs if s.name == "lam_poly_0"]
    assert len(lam_specs) == 1
    assert lam_specs[0].is_bounded is True
    assert lam_specs[0].is_nonnegative is True

    t = np.linspace(model.element_models[0].t_start, model.element_models[0].t_end, 61)
    r1, v1 = model.evaluate_cartesian(t)
    r2, v2 = canon.evaluate_cartesian(t)
    # 3.84e8 m * eps_float64 ~ 1e-7..2e-6 m when shifting lam by 2*pi.
    assert np.max(np.linalg.norm(r1 - r2, axis=1)) < 1e-5
    assert np.max(np.linalg.norm(v1 - v2, axis=1)) < 1e-10


def test_sensitivity_fast_matches_naive_perturbation_and_handles_negative_k() -> None:
    traj = _make_synthetic_lunar_trajectory(duration_days=60.0, n_pts=121)
    model = canonicalize_equinoctial_model(
        fit_equinoctial_modulated(
            traj,
            n_freqs=2,
            amp_order=1,
            phase_order=1,
            poly_order=1,
            optimize_frequencies=True,
            max_nfev=15,
        )
    )
    t_eval = np.linspace(traj.times_et[0], traj.times_et[-1], 81)

    alloc = allocate_sensitivity_resolutions(
        model, t_eval, delta_pos_m=2.0, delta_vel_mps=0.05, include_frequencies=True
    )
    assert np.all(alloc.worst_pos_perturb_m < 2.0)
    assert np.all(alloc.worst_vel_perturb_mps < 0.05)

    # Verify fast perturbation matches full unflatten_model evaluation for linear & nonlinear specs.
    r_nom, _ = model.evaluate_cartesian(t_eval)
    vals, specs = flatten_model(model, include_frequencies=True)
    check_indices = [
        next(s.index for s in specs if s.group == grp)
        for grp in ("poly", "cos", "sin", "phase", "freq")
    ]
    for idx in check_indices:
        step = math.ldexp(1.0, -int(alloc.resolutions_k[idx]))
        naive_worst = 0.0
        for sign in (-1.0, 1.0):
            v_pert = vals.copy()
            v_pert[idx] += sign * step
            m_pert = unflatten_model(model, v_pert, include_frequencies=True)
            rp, _ = m_pert.evaluate_cartesian(t_eval)
            naive_worst = max(naive_worst, float(np.max(np.linalg.norm(rp - r_nom, axis=1))))
        assert abs(naive_worst - alloc.worst_pos_perturb_m[idx]) < 1e-7

    # Coarse tolerance should produce negative binary exponents k_i (e.g. step > 1 m on a_0).
    coarse_alloc = allocate_sensitivity_resolutions(
        model, t_eval, delta_pos_m=500.0, include_frequencies=False
    )
    assert coarse_alloc.resolutions_k[0] < 0
    assert np.all(coarse_alloc.worst_pos_perturb_m < 500.0)

    # Simultaneous quantization remains bounded well below total worst-case sum.
    q_res = quantize_model(model, alloc.resolutions_k, include_frequencies=True)
    rq, vq = q_res.quantized_model.evaluate_cartesian(t_eval)
    _, v_nom = model.evaluate_cartesian(t_eval)
    assert np.max(np.linalg.norm(rq - r_nom, axis=1)) < len(specs) * 2.0
    assert np.max(np.linalg.norm(vq - v_nom, axis=1)) < len(specs) * 0.05


def test_fixed_length_and_iiyama_gao_ensemble_budget() -> None:
    models = [
        canonicalize_equinoctial_model(
            fit_equinoctial_modulated(
                _make_synthetic_lunar_trajectory(start_et=idx * 30.0 * _DAY_S, duration_days=45.0),
                n_freqs=2,
                amp_order=1,
                poly_order=1,
            )
        )
        for idx in range(4)
    ]
    t0 = models[0].element_models[0].t_start
    t1 = models[0].element_models[0].t_end
    alloc = allocate_sensitivity_resolutions(
        models[0], np.linspace(t0, t1, 61), delta_pos_m=5.0, include_frequencies=True
    )

    _, specs = flatten_model(models[0], include_frequencies=True)
    alphas = np.vstack([flatten_model(m, include_frequencies=True)[0] for m in models])
    q_ensemble = [
        quantize_model(m, alloc.resolutions_k, include_frequencies=True).quantized_ints
        for m in models
    ]

    min_freq_band = 2.0 * np.pi / _DAY_S
    eb = compute_ensemble_bit_allocation(
        q_ensemble,
        alphas,
        alloc.resolutions_k,
        specs,
        margin_bits_unbounded=1,
        min_freq_range_rad_s=min_freq_band,
    )
    assert eb.offset_total_bits == eb.offset_fixed_spec.total_bits
    assert eb.signed_total_bits == eb.signed_fixed_spec.total_bits
    assert eb.iiyama_gao_total_bits == int(np.sum(eb.iiyama_gao_bits_per_param))

    for q_row in q_ensemble:
        bs_off = encode_fixed_length(q_row, eb.offset_fixed_spec)
        bs_sig = encode_fixed_length(q_row, eb.signed_fixed_spec)
        assert bs_off.n_bits == eb.offset_total_bits
        assert bs_sig.n_bits == eb.signed_total_bits
        assert decode_fixed_length(bs_off, eb.offset_fixed_spec) == q_row
        assert decode_fixed_length(bs_sig, eb.signed_fixed_spec) == q_row


def test_zigzag_golomb_rice_and_huffman_bit_exact() -> None:
    for q in (0, 1, -1, 2, -2, 123456, -(1 << 40), (1 << 52) + 7):
        assert zigzag_decode(zigzag_encode(q)) == q

    rng = np.random.default_rng(7)
    edge_cases = [
        [],
        [0] * 25,
        [42] * 20,
        list(map(int, rng.integers(-50, 51, size=37))),
        [0, -1, 2, -3, 1 << 55, -(1 << 58), 5, -7, 0, 1],
    ]
    for vals in edge_cases:
        bs_rice = encode_golomb_rice(vals, block_size=12)
        assert decode_golomb_rice(bs_rice, len(vals), block_size=12) == vals

        bs_huff = encode_canonical_huffman(vals)
        assert decode_canonical_huffman(bs_huff, len(vals)) == vals

        entropy_lb = category_suffix_entropy_bits(vals)
        assert bs_huff.n_bits >= entropy_lb - 1e-9

    # Shared-codebook Huffman sequence + semantic Rice grouping round-trip.
    model = _build_synthetic_equinoctial_model(1, 0)
    _, specs = flatten_model(model, include_frequencies=False)
    perm, groups = semantic_group_order(specs, max_block_size=16)
    assert sorted(perm) == list(range(len(specs)))
    assert sum(groups) == len(specs)

    seq = [list(map(int, rng.integers(-200, 200, size=len(specs)))) for _ in range(4)]
    bs_seq = encode_canonical_huffman_sequence(seq)
    assert decode_canonical_huffman_sequence(bs_seq, [len(s) for s in seq]) == seq


def test_intersegment_phase_rot_annihilates_modulated_sinusoid() -> None:
    dt_seg = 10.0 * _DAY_S
    omega = 2.0 * np.pi / (6.37 * _DAY_S)  # Non-integer cycles per segment (~1.57 cycles/seg).
    n_segs = 6

    seg_models: list[EquinoctialEphemerisModel] = []
    for s_idx in range(n_segs):
        t0 = s_idx * dt_seg
        t1 = (s_idx + 1) * dt_seg
        t_grid = np.linspace(t0, t1, 201, dtype=np.float64)
        tau_norm = (t_grid - 0.5 * (n_segs * dt_seg)) / (5.0 * dt_seg)
        amp_t = 1.0 + 0.15 * tau_norm
        sig_a = 3.84e8 + 2.0e6 * amp_t * np.cos(omega * t_grid + 0.4)

        elems = np.zeros((len(t_grid), 6), dtype=np.float64)
        elems[:, 0] = sig_a
        elems[:, 1] = 0.03
        elems[:, 2] = 0.04
        elems[:, 3] = 0.12
        elems[:, 4] = 0.15
        elems[:, 5] = 0.5 + 2.66e-6 * t_grid
        pos, vel = equinoctial_to_cartesian(elems, _MU_EARTH_MOON)
        traj = TrajectoryData(
            times_et=t_grid,
            positions_m=pos,
            velocities_mps=vel,
            mu_m3s2=_MU_EARTH_MOON,
            target="MOON_SYNTH",
            observer="EARTH",
            frame="J2000",
            epoch_utc="SYNTH",
        )
        m = fit_equinoctial_with_frequencies(
            traj,
            [np.array([omega]), np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0)],
            amp_order=1,
            phase_order=0,
            poly_order=1,
        )
        seg_models.append(canonicalize_equinoctial_model(m))

    _, specs = flatten_model(seg_models[0], include_frequencies=False)
    # Realistic meter/decimeter LSB resolution (k=4 -> 2^-4 m on a) plus k=24 on angular elements.
    k_vec = np.array([4 if sp.element_idx == 0 else 24 for sp in specs], dtype=np.int64)
    q_seq = [quantize_model(m, k_vec, include_frequencies=False).quantized_ints for m in seg_models]

    res_none = predict_intersegment_residuals(q_seq, "none")
    res_d1 = predict_intersegment_residuals(q_seq, "delta1")
    res_r1 = predict_intersegment_residuals(
        q_seq, "phase_rot1", specs=specs, resolutions_k=k_vec, delta_t_s=dt_seg
    )
    res_r2 = predict_intersegment_residuals(
        q_seq, "phase_rot2", specs=specs, resolutions_k=k_vec, delta_t_s=dt_seg
    )

    cos_sin_indices = [
        sp.index for sp in specs if sp.group in ("cos", "sin") and sp.element_idx == 0
    ]
    tail_d1 = max(abs(res_d1[s][idx]) for s in range(2, n_segs) for idx in cos_sin_indices)
    tail_r1 = max(abs(res_r1[s][idx]) for s in range(2, n_segs) for idx in cos_sin_indices)
    tail_r2 = max(abs(res_r2[s][idx]) for s in range(2, n_segs) for idx in cos_sin_indices)

    assert tail_d1 > 1_000_000
    assert tail_r1 < 0.2 * tail_d1
    assert tail_r2 <= 2  # Linearly modulated envelope + discrete grid noise within 2 LSBs.
    assert reconstruct_intersegment_sequence(res_none, "none") == q_seq

    for mode in ("none", "delta1", "delta2", "phase_rot1", "phase_rot2"):
        for coder in ("rice", "rice_semantic", "huffman", "column_rice"):
            bs = encode_segment_sequence(
                q_seq,
                mode,
                coder=coder,
                specs=specs,
                resolutions_k=k_vec,
                delta_t_s=dt_seg,
            )
            decoded = decode_segment_sequence(
                bs,
                n_segments=n_segs,
                n_params=len(specs),
                mode=mode,
                coder=coder,
                specs=specs,
                resolutions_k=k_vec,
                delta_t_s=dt_seg,
            )
            assert decoded == q_seq

    # Adaptive per-parameter hybrid predictor beats intra column-Rice cleanly on this orbit.
    bs_none_col = encode_segment_sequence(
        q_seq, "none", coder="column_rice", specs=specs, resolutions_k=k_vec, delta_t_s=dt_seg
    )
    bs_adap, mode_counts = encode_adaptive_segment_sequence(
        q_seq, specs=specs, resolutions_k=k_vec, delta_t_s=dt_seg
    )
    decoded_adap = decode_adaptive_segment_sequence(
        bs_adap,
        n_segments=n_segs,
        n_params=len(specs),
        specs=specs,
        resolutions_k=k_vec,
        delta_t_s=dt_seg,
    )
    assert decoded_adap == q_seq
    assert sum(mode_counts.values()) == len(specs)
    assert bs_adap.n_bits <= bs_none_col.n_bits


def test_column_golomb_rice_and_cartesian_adaptive_roundtrip() -> None:
    empty_bs = encode_column_golomb_rice([])
    assert empty_bs.n_bits == 0
    assert decode_column_golomb_rice(empty_bs, 0, 0) == []

    # Heterogeneous columns (one large outlier column, one near-zero column, single row too).
    single_row = [[0, -(1 << 55), 42]]
    bs_one = encode_column_golomb_rice(single_row)
    assert decode_column_golomb_rice(bs_one, 1, 3) == single_row

    multi = [
        [100_000, -1, (1 << 54) + 3],
        [100_002, 0, -(1 << 54) - 5],
        [99_998, 1, 7],
        [100_005, -1, 0],
    ]
    bs_multi = encode_column_golomb_rice(multi)
    assert decode_column_golomb_rice(bs_multi, 4, 3) == multi

    # Cartesian-compatible 3-mode adaptive hybrid test without cos/sin pairs.
    traj_segs = [
        _make_synthetic_lunar_trajectory(start_et=s * 15.0 * _DAY_S, duration_days=15.0, n_pts=61)
        for s in range(5)
    ]
    cart_models = [fit_cartesian_chebyshev(tj, degree=5, n_segments=2) for tj in traj_segs]
    _, cart_specs = flatten_model(cart_models[0], include_frequencies=False)
    k_cart = np.zeros(len(cart_specs), dtype=np.int64)
    q_cart = [
        quantize_model(m, k_cart, include_frequencies=False).quantized_ints for m in cart_models
    ]
    bs_cart, counts = encode_adaptive_segment_sequence(
        q_cart, specs=cart_specs, allowed_modes=("none", "delta1", "delta2")
    )
    dec_cart = decode_adaptive_segment_sequence(
        bs_cart,
        n_segments=len(q_cart),
        n_params=len(cart_specs),
        specs=cart_specs,
        allowed_modes=("none", "delta1", "delta2"),
    )
    assert dec_cart == q_cart
    assert sum(counts.values()) == len(cart_specs)


def test_extract_catalog_and_fit_with_frequencies() -> None:
    traj_ref = _make_synthetic_lunar_trajectory(start_et=0.0, duration_days=90.0)
    traj_next = _make_synthetic_lunar_trajectory(start_et=90.0 * _DAY_S, duration_days=90.0)

    cat_unif = extract_equinoctial_frequency_catalog(traj_ref, n_freqs=3, amp_order=1, poly_order=1)
    assert len(cat_unif) == 6
    assert all(len(c) == 3 for c in cat_unif)

    cat_ada = extract_equinoctial_frequency_catalog(
        traj_ref, total_freqs=18, amp_order=1, poly_order=2, min_freqs_per_elem=2
    )
    assert sum(len(c) for c in cat_ada) == 18

    m_shared = fit_equinoctial_with_frequencies(traj_next, cat_unif, amp_order=1, poly_order=1)
    r_pred, _ = m_shared.evaluate_cartesian(traj_next.times_et)
    assert np.max(np.linalg.norm(r_pred - traj_next.positions_m, axis=1)) < 5e5
