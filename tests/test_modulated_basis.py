"""Tests for NAFF extraction, Chebyshev-modulated Fourier bases, and VarPro fitting."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from ephem_comp.basis.modulated import (
    ModulatedFourierSeries,
    frequency_cheb_to_phase_cheb,
    phase_cheb_to_frequency_cheb,
)
from ephem_comp.basis.naff import naff_extract_frequencies
from ephem_comp.elements.reference import chebyshev_basis, normalize_time
from ephem_comp.fitting.fitter import fit_modulated_fourier, fit_poisson_series


def test_chebyshev_antiderivative_exactness() -> None:
    half_span = 1234.5
    c_freq = np.array([1.2, -0.35, 0.08, -0.02, 0.005], dtype=np.float64)
    p_coeffs = frequency_cheb_to_phase_cheb(c_freq, half_span)
    assert len(p_coeffs) == len(c_freq)

    # Check exact round-trip back to frequency coefficients.
    c_rec = phase_cheb_to_frequency_cheb(p_coeffs, half_span)
    assert np.allclose(c_rec, c_freq, rtol=1e-14, atol=1e-14)

    # Check against numerical quadrature int_0^x nu(s) ds * half_span.
    def nu_fn(x_val: float) -> float:
        t_row = chebyshev_basis(np.array([x_val]), len(c_freq) - 1)[0]
        return float(np.dot(t_row, c_freq))

    for x_target in (-0.87, -0.25, 0.41, 0.93):
        quad_val, _ = quad(nu_fn, 0.0, x_target, epsabs=1e-14, epsrel=1e-13)
        expected = half_span * quad_val

        t_eval = chebyshev_basis(np.array([0.0, x_target]), len(p_coeffs))
        phi_at_x = float(np.dot(t_eval[1, 1:], p_coeffs))
        phi_at_0 = float(np.dot(t_eval[0, 1:], p_coeffs))
        assert np.isclose(phi_at_x - phi_at_0, expected, rtol=1e-14, atol=1e-14)


def test_chebyshev_extrapolation_matches_numpy() -> None:
    x = np.linspace(-1.5, 1.5, 61)
    T = chebyshev_basis(x, 8)
    assert np.all(np.isfinite(T))
    coeffs = np.array([0.4, -1.2, 0.7, 0.1, -0.05, 0.02, -0.01, 0.003, -0.001])
    pred = T @ coeffs
    ref = np.polynomial.chebyshev.chebval(x, coeffs)
    assert np.allclose(pred, ref, rtol=1e-13, atol=1e-13)


def test_naff_extract_frequencies_multitone() -> None:
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 100.0, 1001)
    true_freqs = np.array([2.0 * np.pi * 0.173, 2.0 * np.pi * 0.417, 2.0 * np.pi * 0.064])
    tau = t - 50.0
    y = (
        0.5
        + 0.02 * tau
        + 3.0 * np.cos(true_freqs[0] * tau + 0.4)
        + 1.4 * np.sin(true_freqs[1] * tau - 0.8)
        + 0.45 * np.cos(true_freqs[2] * tau + 1.1)
        + 1e-6 * rng.standard_normal(len(t))
    )
    est = naff_extract_frequencies(t, y, n_freqs=3, poly_order=1)
    assert len(est) == 3
    rel_errors = np.abs(est - true_freqs) / true_freqs
    assert np.all(rel_errors < 1e-4)


@pytest.mark.parametrize(
    ("amp_order", "phase_order", "tol"),
    [
        (0, 0, 1e-12),
        (2, 0, 1e-12),
        (0, 2, 1e-10),
        (2, 1, 1e-9),
        (1, 2, 1e-9),
    ],
)
def test_synthetic_recovery_all_four_regimes(
    amp_order: int, phase_order: int, tol: float
) -> None:
    t0, t1 = 100.0, 300.0
    t = np.linspace(t0, t1, 501)
    freqs = np.array([0.23, 0.59])
    poly_true = np.array([1.5, -0.3])

    rng = np.random.default_rng(42 + 10 * amp_order + phase_order)
    decay = 0.3 ** np.arange(amp_order + 1)
    cos_true = [rng.uniform(-1.0, 1.0, size=amp_order + 1) * decay for _ in freqs]
    sin_true = [rng.uniform(-1.0, 1.0, size=amp_order + 1) * decay for _ in freqs]
    phase_true = [rng.uniform(-0.8, 0.8, size=phase_order) for _ in freqs]

    truth_series = ModulatedFourierSeries(
        t_start=t0,
        t_end=t1,
        poly_order=1,
        poly_coeffs=poly_true,
        frequencies=freqs,
        amp_orders=np.array([amp_order, amp_order]),
        cos_coeffs=cos_true,
        sin_coeffs=sin_true,
        phase_mode="per_term",
        phase_orders=np.array([phase_order, phase_order]),
        phase_coeffs=phase_true,
    )
    y = truth_series.evaluate(t)

    fitted, diag = fit_modulated_fourier(
        t,
        y,
        t_start=t0,
        t_end=t1,
        frequencies=freqs,
        amp_order=amp_order,
        phase_order=phase_order,
        poly_order=1,
        reg_phase=0.0,
        max_nfev=80,
    )
    assert diag.train_rms < tol
    y_pred = fitted.evaluate(t)
    assert np.sqrt(np.mean((y_pred - y) ** 2)) < tol

    expected_n_params = 2 + len(freqs) * (2 * (amp_order + 1) + phase_order + 1)
    assert fitted.n_parameters(include_frequencies=True) == expected_n_params
    assert fitted.n_parameters(include_frequencies=False) == expected_n_params - len(freqs)


def test_fundamental_shared_phase_mode_recovery() -> None:
    t0, t1 = 0.0, 100.0
    t = np.linspace(t0, t1, 401)
    nu = np.array([0.31, 0.77])
    combs = np.array([[1, 0], [0, 1], [1, 1], [2, -1]], dtype=np.int64)

    truth = ModulatedFourierSeries(
        t_start=t0,
        t_end=t1,
        poly_order=1,
        poly_coeffs=np.array([0.2, -0.05]),
        frequencies=nu,
        amp_orders=np.zeros(4, dtype=np.int64),
        cos_coeffs=[np.array([1.0]), np.array([0.6]), np.array([-0.3]), np.array([0.15])],
        sin_coeffs=[np.array([-0.4]), np.array([0.8]), np.array([0.25]), np.array([-0.1])],
        phase_mode="fundamental",
        phase_orders=np.array([2, 2], dtype=np.int64),
        phase_coeffs=[np.array([0.65, -0.18]), np.array([-0.45, 0.12])],
        freq_combinations=combs,
    )
    y = truth.evaluate(t)

    fitted, diag = fit_modulated_fourier(
        t,
        y,
        t_start=t0,
        t_end=t1,
        frequencies=nu,
        amp_order=0,
        phase_order=2,
        poly_order=1,
        phase_mode="fundamental",
        freq_combinations=combs,
        reg_phase=0.0,
        max_nfev=80,
    )
    assert diag.train_rms < 1e-10
    # 2 poly + 4*(2*1) amp + 2*2 phase + 2 freqs = 16 params (vs 22 if per_term phase_order=2).
    assert fitted.n_parameters(include_frequencies=True) == 16
    ops = fitted.eval_ops_count()
    assert ops["total"] > 0


def test_chebyshev_beats_poisson_conditioning() -> None:
    t0, t1 = 0.0, 100.0
    t = np.linspace(t0, t1, 400)
    x = normalize_time(t, t0, t1)
    freqs = np.array([0.35, 0.92, 1.45])
    y = np.cos(0.35 * 50.0 * x) + 0.3 * x * np.sin(0.92 * 50.0 * x)

    _, diag_cheb = fit_modulated_fourier(
        t, y, t0, t1, freqs, amp_order=6, phase_order=0, poly_order=1
    )
    _, diag_pois = fit_poisson_series(t, y, t0, t1, freqs, amp_order=6, poly_order=1)
    assert diag_cheb.condition_number < 0.2 * diag_pois.condition_number


def test_naff_modulation_aware_annihilates_sidebands() -> None:
    t0, t1 = 0.0, 100.0
    t = np.linspace(t0, t1, 1001)
    x = normalize_time(t, t0, t1)
    tau = t - 50.0
    w1 = 2.0 * np.pi * 12.0 / 100.0
    w2 = 2.0 * np.pi * 25.0 / 100.0
    # Strong linear amplitude modulation on w1 creates sidebands near 11 & 13 cycles.
    y = (1.0 + 0.6 * x) * np.cos(w1 * tau) + 0.25 * np.cos(w2 * tau)

    est = naff_extract_frequencies(t, y, n_freqs=2, poly_order=1, amp_order=1)
    assert len(est) == 2
    assert abs(est[0] - w1) / w1 < 1e-3
    assert abs(est[1] - w2) / w2 < 1e-3


def test_fit_equinoctial_per_element_counts_and_adaptive() -> None:
    from ephem_comp.fitting.baselines import fit_equinoctial_adaptive, fit_equinoctial_modulated
    from ephem_comp.truth.spice_loader import (
        DEFAULT_KERNEL_DIR,
        DEFAULT_KERNELS,
        sample_spice_trajectory,
    )

    if any(not (DEFAULT_KERNEL_DIR / k).exists() for k in DEFAULT_KERNELS):
        pytest.skip("SPICE kernels not downloaded.")

    traj = sample_spice_trajectory(
        target="MOON",
        observer="EARTH",
        frame="J2000",
        start_utc="2027-01-01T00:00:00",
        duration_s=90.0 * 86_400.0,
        n_samples=721,
        mu_mode="sum",
        sampling="uniform",
    )

    per_elem_counts = [8, 8, 8, 4, 4, 6]
    m_per = fit_equinoctial_modulated(
        traj, n_freqs=per_elem_counts, amp_order=1, phase_order=0, poly_order=2
    )
    assert [len(em.frequencies) for em in m_per.element_models] == per_elem_counts

    m_uni = fit_equinoctial_modulated(
        traj, n_freqs=6, amp_order=1, phase_order=0, poly_order=2
    )
    m_ada = fit_equinoctial_adaptive(
        traj, total_freqs=36, amp_order=1, phase_order=0, poly_order=2, min_freqs_per_elem=2
    )
    ada_counts = [len(em.frequencies) for em in m_ada.element_models]
    assert sum(ada_counts) == 36
    # Inclination elements (p, q) have much smaller excursions and should receive fewer terms.
    assert max(ada_counts[3], ada_counts[4]) < max(ada_counts[0], ada_counts[1], ada_counts[2])

    rp_uni, _ = m_uni.evaluate_cartesian(traj.times_et)
    rp_ada, _ = m_ada.evaluate_cartesian(traj.times_et)
    rms_uni = float(np.sqrt(np.mean(np.sum((rp_uni - traj.positions_m) ** 2, axis=1))))
    rms_ada = float(np.sqrt(np.mean(np.sum((rp_ada - traj.positions_m) ** 2, axis=1))))
    assert rms_ada < rms_uni


