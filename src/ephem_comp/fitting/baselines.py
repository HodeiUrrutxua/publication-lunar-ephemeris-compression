"""High-level trajectory fitters and baseline ephemeris models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ephem_comp.basis.modulated import ModulatedFourierSeries, PhaseMode, PoissonSeries
from ephem_comp.basis.naff import append_cgs2, naff_extract_frequencies
from ephem_comp.elements.equinoctial import (
    cartesian_to_equinoctial,
    equinoctial_to_cartesian,
)
from ephem_comp.elements.reference import (
    chebyshev_basis,
    chebyshev_derivative_basis,
    fit_secular_reference,
    normalize_time,
)
from ephem_comp.fitting.fitter import FitDiagnostics, fit_modulated_fourier, fit_poisson_series
from ephem_comp.truth.spice_loader import TrajectoryData

# Approximate Broucke-Cefola / Halley equinoctial->Cartesian conversion cost (flops + trig/sqrt).
_EQUINOCTIAL_TO_CARTESIAN_OPS = 65


@dataclass(frozen=True)
class EquinoctialEphemerisModel:
    """Six-element equinoctial ephemeris representation with free osculating velocity."""

    element_models: tuple[ModulatedFourierSeries | PoissonSeries, ...]
    diagnostics: tuple[FitDiagnostics, ...]
    mu_m3s2: float

    @property
    def max_condition_number(self) -> float:
        """Largest design-matrix condition number across the six elements."""
        return max(d.condition_number for d in self.diagnostics)

    def evaluate_elements(self, times_et: np.ndarray) -> np.ndarray:
        """Evaluate the 6 equinoctial elements ``[a, h, k, p, q, lam]`` at ``times_et``."""
        cols = [model.evaluate(times_et) for model in self.element_models]
        return np.column_stack(cols)

    def evaluate_cartesian(self, times_et: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate position and osculating velocity in SI units."""
        elements = self.evaluate_elements(times_et)
        return equinoctial_to_cartesian(elements, self.mu_m3s2)

    def total_parameters(self, include_frequencies: bool = True) -> int:
        """Total number of scalar parameters across all 6 element representations."""
        return sum(
            m.n_parameters(include_frequencies=include_frequencies)
            for m in self.element_models
        )

    def eval_ops_count(self) -> dict[str, int]:
        """Analytical single-epoch op count (series evaluation + orbital conversion)."""
        totals = {"muls": 0, "adds": 0, "trigs": 0, "total": _EQUINOCTIAL_TO_CARTESIAN_OPS}
        for model in self.element_models:
            if isinstance(model, ModulatedFourierSeries):
                ops = model.eval_ops_count()
                totals["muls"] += ops["muls"]
                totals["adds"] += ops["adds"]
                totals["trigs"] += ops["trigs"]
                totals["total"] += ops["total"]
        return totals


@dataclass(frozen=True)
class PiecewiseCartesianChebyshevModel:
    """Piecewise (or single-arc) Cartesian Chebyshev position model with analytical velocity."""

    segment_edges: np.ndarray
    degree: int
    coeffs: list[np.ndarray]  # Each (degree + 1, 3)

    @property
    def n_segments(self) -> int:
        return len(self.coeffs)

    def total_parameters(self, include_frequencies: bool = True) -> int:
        del include_frequencies
        return 3 * self.n_segments * (self.degree + 1)

    def evaluate_cartesian(self, times_et: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate Cartesian position and analytical Chebyshev derivative velocity."""
        t = np.asarray(times_et, dtype=np.float64)
        n_pts = len(t)
        pos = np.empty((n_pts, 3), dtype=np.float64)
        vel = np.empty((n_pts, 3), dtype=np.float64)

        seg_ids = np.searchsorted(self.segment_edges[1:-1], t, side="right")
        for seg_idx in range(self.n_segments):
            mask = seg_ids == seg_idx
            if not np.any(mask):
                continue
            t0 = float(self.segment_edges[seg_idx])
            t1 = float(self.segment_edges[seg_idx + 1])
            half_span = 0.5 * (t1 - t0)
            x = normalize_time(t[mask], t0, t1)
            T = chebyshev_basis(x, self.degree)
            dT = chebyshev_derivative_basis(x, self.degree)
            c = self.coeffs[seg_idx]
            pos[mask] = T @ c
            vel[mask] = (dT @ c) / half_span
        return pos, vel


def _generate_frequency_combinations(
    fundamental_freqs: Sequence[float],
    max_order: int,
    min_omega: float,
    min_sep: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate unique positive integer frequency combinations ``k . nu``."""
    nu = np.asarray(fundamental_freqs, dtype=np.float64)
    r_dim = len(nu)
    ranges = [range(-max_order, max_order + 1)] * r_dim

    candidates: list[tuple[int, np.ndarray, float]] = []
    for k_tuple in np.ndindex(*(len(r) for r in ranges)):
        k = np.asarray([k_i - max_order for k_i in k_tuple], dtype=np.int64)
        l1 = int(np.sum(np.abs(k)))
        if l1 == 0 or l1 > max_order:
            continue
        omega = float(np.dot(k, nu))
        if omega < min_omega:
            continue
        candidates.append((l1, k, omega))

    # Prefer simpler integer combinations first (lower L1 order).
    candidates.sort(key=lambda item: (item[0], item[2]))
    kept_k: list[np.ndarray] = []
    kept_w: list[float] = []
    for _, k, w in candidates:
        if all(abs(w - prev_w) >= min_sep for prev_w in kept_w):
            kept_k.append(k)
            kept_w.append(w)

    if not kept_k:
        return np.empty((0, r_dim), dtype=np.int64), np.empty(0, dtype=np.float64)
    return np.vstack(kept_k), np.asarray(kept_w, dtype=np.float64)


def _select_combinations_omp(
    times_et: np.ndarray,
    signal: np.ndarray,
    t_start: float,
    t_end: float,
    poly_order: int,
    cand_k: np.ndarray,
    cand_w: np.ndarray,
    n_freqs: int,
) -> np.ndarray:
    """Greedily pick the top ``n_freqs`` combinations via vectorized CGS2 OMP."""
    if n_freqs == 0 or len(cand_w) == 0:
        return np.empty((0, cand_k.shape[1]), dtype=np.int64)

    x = normalize_time(times_et, t_start, t_end)
    half_span = 0.5 * (t_end - t_start)
    n_pts = len(x)
    n_poly = max(poly_order + 1, 0)
    n_pick = min(n_freqs, len(cand_w))

    q_buf = np.empty((n_pts, max(n_poly + 2 * n_pick, 1)), dtype=np.float64)
    if n_poly > 0:
        poly_cols = chebyshev_basis(x, poly_order)
        q_init, _ = np.linalg.qr(poly_cols, mode="reduced")
        n_q = q_init.shape[1]
        q_buf[:, :n_q] = q_init
        residual = signal - q_init @ (q_init.T @ signal)
    else:
        n_q = 0
        residual = signal.copy()

    phi_all = np.outer(x, half_span * cand_w)
    cos_all = np.cos(phi_all)
    sin_all = np.sin(phi_all)
    norm_c = np.sum(cos_all * cos_all, axis=0) + 1e-30
    norm_s = np.sum(sin_all * sin_all, axis=0) + 1e-30

    selected_indices: list[int] = []
    used = np.zeros(len(cand_w), dtype=bool)

    for _ in range(n_pick):
        dot_c = residual @ cos_all
        dot_s = residual @ sin_all
        scores = (dot_c * dot_c) / norm_c + (dot_s * dot_s) / norm_s
        scores[used] = -1.0

        best = int(np.argmax(scores))
        if scores[best] <= 0.0:
            break
        used[best] = True
        selected_indices.append(best)
        new_cols = np.column_stack([cos_all[:, best], sin_all[:, best]])
        n_q, residual = append_cgs2(q_buf, n_q, residual, new_cols)

    return cand_k[selected_indices]


def _resolve_element_freq_counts(n_freqs: int | Sequence[int]) -> list[int]:
    """Normalize scalar or length-6 per-element frequency counts."""
    if isinstance(n_freqs, (int, np.integer)):
        val = int(n_freqs)
        if val < 0:
            raise ValueError(f"n_freqs must be >= 0, got {val}")
        return [val] * 6
    counts = [int(v) for v in n_freqs]
    if len(counts) != 6:
        raise ValueError(f"Expected 6 per-element frequency counts, got {len(counts)}")
    if any(c < 0 for c in counts):
        raise ValueError("All per-element frequency counts must be >= 0.")
    return counts


def fit_equinoctial_modulated(
    traj: TrajectoryData,
    n_freqs: int | Sequence[int],
    amp_order: int | Sequence[int] = 0,
    phase_order: int | Sequence[int] = 0,
    poly_order: int = 1,
    phase_mode: PhaseMode = "per_term",
    fundamental_freqs: Sequence[float] | None = None,
    max_comb_order: int = 2,
    optimize_frequencies: bool = False,
    min_cycles: float = 0.75,
    min_sep_cycles: float = 0.75,
    reg_phase: float = 1e-7,
    max_nfev: int = 60,
) -> EquinoctialEphemerisModel:
    """Fit all 6 equinoctial elements of ``traj`` using the unified modulated Fourier basis."""
    freq_counts = _resolve_element_freq_counts(n_freqs)
    times = traj.times_et
    t_start = float(times[0])
    t_end = float(times[-1])
    span = t_end - t_start

    elements = cartesian_to_equinoctial(
        traj.positions_m, traj.velocities_mps, traj.mu_m3s2, unwrap_lambda=True
    )
    # Detrend via empirical secular reference prior to frequency selection.
    sec_ref = fit_secular_reference(times, elements, t_start=t_start, t_end=t_end, slow_degree=1)
    residuals = sec_ref.residuals(times, elements)

    if phase_mode == "fundamental":
        if fundamental_freqs is None:
            raise ValueError("fundamental_freqs must be provided when phase_mode='fundamental'.")
        nu = np.asarray(fundamental_freqs, dtype=np.float64)
        cand_k, cand_w = _generate_frequency_combinations(
            nu,
            max_order=max_comb_order,
            min_omega=2.0 * np.pi * min_cycles / span,
            min_sep=2.0 * np.pi * min_sep_cycles / span,
        )

    max_amp = (
        int(amp_order) if isinstance(amp_order, (int, np.integer)) else int(max(amp_order))
    )

    models: list[ModulatedFourierSeries] = []
    diags: list[FitDiagnostics] = []
    for col in range(6):
        y_col = elements[:, col]
        n_col = freq_counts[col]
        if phase_mode == "per_term":
            freqs = naff_extract_frequencies(
                times,
                residuals[:, col],
                n_freqs=n_col,
                poly_order=poly_order,
                amp_order=max_amp,
                min_cycles=min_cycles,
                min_sep_cycles=min_sep_cycles,
            )
            k_sel = None
            n_actual = len(freqs)
            amp_arg = (
                amp_order if isinstance(amp_order, (int, np.integer)) else amp_order[:n_actual]
            )
            phi_arg = (
                phase_order
                if isinstance(phase_order, (int, np.integer))
                else phase_order[:n_actual]
            )
            freqs_fit = freqs
        else:
            k_sel = _select_combinations_omp(
                times,
                residuals[:, col],
                t_start,
                t_end,
                poly_order,
                cand_k,
                cand_w,
                n_col,
            )
            # Restrict to fundamental rates actually referenced by selected combinations.
            active_mask = np.any(k_sel != 0, axis=0) if len(k_sel) > 0 else np.zeros(len(nu), bool)
            if not np.any(active_mask):
                freqs_fit = np.empty(0, dtype=np.float64)
                k_sel = np.empty((0, 0), dtype=np.int64)
            else:
                freqs_fit = nu[active_mask]
                k_sel = k_sel[:, active_mask]
            amp_arg = (
                amp_order if isinstance(amp_order, (int, np.integer)) else amp_order[: len(k_sel)]
            )
            phi_arg = (
                phase_order
                if isinstance(phase_order, (int, np.integer))
                else phase_order[: len(freqs_fit)]
            )

        model, diag = fit_modulated_fourier(
            times,
            y_col,
            t_start=t_start,
            t_end=t_end,
            frequencies=freqs_fit,
            amp_order=amp_arg,
            phase_order=phi_arg,
            poly_order=poly_order,
            phase_mode=phase_mode,
            freq_combinations=k_sel,
            optimize_frequencies=optimize_frequencies,
            reg_phase=reg_phase,
            max_nfev=max_nfev,
        )
        models.append(model)
        diags.append(diag)

    return EquinoctialEphemerisModel(
        element_models=tuple(models),
        diagnostics=tuple(diags),
        mu_m3s2=traj.mu_m3s2,
    )


def _select_adaptive_freqs(
    times: np.ndarray,
    elements: np.ndarray,
    residuals: np.ndarray,
    total_freqs: int,
    amp_order: int = 0,
    poly_order: int = 4,
    min_freqs_per_elem: int = 2,
    max_freqs_per_elem: int | None = None,
    step: int = 2,
    min_cycles: float = 0.75,
    min_sep_cycles: float = 0.75,
) -> tuple[np.ndarray, ...]:
    """Select per-element frequency lists greedily by Cartesian-weighted residual RMS."""
    if total_freqs < 0:
        raise ValueError(f"total_freqs must be >= 0, got {total_freqs}")
    if min_freqs_per_elem < 0:
        raise ValueError(f"min_freqs_per_elem must be >= 0, got {min_freqs_per_elem}")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")

    a_bar = float(np.mean(elements[:, 0]))
    weights = np.array([1.0, a_bar, a_bar, 2.0 * a_bar, 2.0 * a_bar, a_bar], dtype=np.float64)

    cap = (
        max_freqs_per_elem
        if max_freqs_per_elem is not None
        else min(total_freqs, max(12, total_freqs // 2))
    )
    cap = max(cap, min_freqs_per_elem) if total_freqs > 0 else 0

    cand_freqs: list[np.ndarray] = []
    rms_traces: list[np.ndarray] = []
    for col in range(6):
        freqs_col, trace_col = naff_extract_frequencies(
            times,
            residuals[:, col],
            n_freqs=cap,
            poly_order=poly_order,
            amp_order=amp_order,
            min_cycles=min_cycles,
            min_sep_cycles=min_sep_cycles,
            return_rms_trace=True,
        )
        cand_freqs.append(freqs_col)
        rms_traces.append(trace_col)

    counts = [min(min_freqs_per_elem, len(cand_freqs[col])) for col in range(6)]
    if sum(counts) > total_freqs:
        counts = [0] * 6

    weighted_rms = [weights[col] * float(rms_traces[col][counts[col]]) for col in range(6)]

    while sum(counts) < total_freqs:
        eligible = [col for col in range(6) if counts[col] < len(cand_freqs[col])]
        if not eligible:
            break
        best_col = max(eligible, key=lambda c: weighted_rms[c])
        inc = min(step, total_freqs - sum(counts), len(cand_freqs[best_col]) - counts[best_col])
        counts[best_col] += inc
        weighted_rms[best_col] = weights[best_col] * float(
            rms_traces[best_col][counts[best_col]]
        )

    return tuple(cand_freqs[col][: counts[col]].copy() for col in range(6))


def extract_equinoctial_frequency_catalog(
    traj: TrajectoryData,
    n_freqs: int | Sequence[int] | None = None,
    *,
    total_freqs: int | None = None,
    amp_order: int = 0,
    poly_order: int = 1,
    min_freqs_per_elem: int = 2,
    max_freqs_per_elem: int | None = None,
    step: int = 2,
    min_cycles: float = 0.75,
    min_sep_cycles: float = 0.75,
) -> tuple[np.ndarray, ...]:
    """Extract an ordered 6-element NAFF frequency catalog from a reference trajectory."""
    if (n_freqs is None) == (total_freqs is None):
        raise ValueError("Specify exactly one of n_freqs or total_freqs.")

    times = traj.times_et
    t_start = float(times[0])
    t_end = float(times[-1])
    elements = cartesian_to_equinoctial(
        traj.positions_m, traj.velocities_mps, traj.mu_m3s2, unwrap_lambda=True
    )
    sec_ref = fit_secular_reference(times, elements, t_start=t_start, t_end=t_end, slow_degree=1)
    residuals = sec_ref.residuals(times, elements)

    if total_freqs is not None:
        return _select_adaptive_freqs(
            times=times,
            elements=elements,
            residuals=residuals,
            total_freqs=total_freqs,
            amp_order=amp_order,
            poly_order=poly_order,
            min_freqs_per_elem=min_freqs_per_elem,
            max_freqs_per_elem=max_freqs_per_elem,
            step=step,
            min_cycles=min_cycles,
            min_sep_cycles=min_sep_cycles,
        )

    assert n_freqs is not None
    freq_counts = _resolve_element_freq_counts(n_freqs)
    catalog: list[np.ndarray] = []
    for col in range(6):
        freqs_col = naff_extract_frequencies(
            times,
            residuals[:, col],
            n_freqs=freq_counts[col],
            poly_order=poly_order,
            amp_order=amp_order,
            min_cycles=min_cycles,
            min_sep_cycles=min_sep_cycles,
        )
        catalog.append(freqs_col)
    return tuple(catalog)


def fit_equinoctial_with_frequencies(
    traj: TrajectoryData,
    frequencies_per_elem: Sequence[np.ndarray],
    amp_order: int | Sequence[int] = 0,
    phase_order: int | Sequence[int] = 0,
    poly_order: int = 1,
    basis: Literal["chebyshev", "poisson"] = "chebyshev",
    optimize_frequencies: bool = False,
    reg_phase: float = 1e-7,
    max_nfev: int = 40,
) -> EquinoctialEphemerisModel:
    """Fit all 6 equinoctial elements of ``traj`` on a supplied per-element frequency catalog."""
    if len(frequencies_per_elem) != 6:
        raise ValueError(f"Expected 6 frequency arrays, got {len(frequencies_per_elem)}")
    if basis not in ("chebyshev", "poisson"):
        raise ValueError(f"Unsupported basis: {basis!r}")

    if basis == "poisson":
        has_nonzero_phase = (
            int(phase_order) != 0
            if isinstance(phase_order, (int, np.integer))
            else any(int(v) != 0 for v in phase_order)
        )
        if has_nonzero_phase:
            raise ValueError("PoissonSeries does not support nonzero phase_order.")
        if optimize_frequencies:
            raise ValueError("PoissonSeries does not support optimize_frequencies=True.")

    times = traj.times_et
    t_start = float(times[0])
    t_end = float(times[-1])
    elements = cartesian_to_equinoctial(
        traj.positions_m, traj.velocities_mps, traj.mu_m3s2, unwrap_lambda=True
    )

    models: list[ModulatedFourierSeries | PoissonSeries] = []
    diags: list[FitDiagnostics] = []
    for col in range(6):
        freqs = np.asarray(frequencies_per_elem[col], dtype=np.float64)
        n_terms = len(freqs)
        amp_arg = (
            amp_order if isinstance(amp_order, (int, np.integer)) else amp_order[:n_terms]
        )
        if basis == "chebyshev":
            phi_arg = (
                phase_order
                if isinstance(phase_order, (int, np.integer))
                else phase_order[:n_terms]
            )
            model, diag = fit_modulated_fourier(
                times,
                elements[:, col],
                t_start=t_start,
                t_end=t_end,
                frequencies=freqs,
                amp_order=amp_arg,
                phase_order=phi_arg,
                poly_order=poly_order,
                phase_mode="per_term",
                optimize_frequencies=optimize_frequencies,
                reg_phase=reg_phase,
                max_nfev=max_nfev,
            )
        else:
            model, diag = fit_poisson_series(
                times,
                elements[:, col],
                t_start=t_start,
                t_end=t_end,
                frequencies=freqs,
                amp_order=amp_arg,
                poly_order=poly_order,
            )
        models.append(model)
        diags.append(diag)

    return EquinoctialEphemerisModel(
        element_models=tuple(models),
        diagnostics=tuple(diags),
        mu_m3s2=traj.mu_m3s2,
    )


def fit_equinoctial_adaptive(
    traj: TrajectoryData,
    total_freqs: int,
    amp_order: int = 0,
    phase_order: int = 0,
    poly_order: int = 4,
    min_freqs_per_elem: int = 2,
    max_freqs_per_elem: int | None = None,
    step: int = 2,
    min_cycles: float = 0.75,
    min_sep_cycles: float = 0.75,
    max_nfev: int = 40,
) -> EquinoctialEphemerisModel:
    """Greedily allocate ``total_freqs`` across the 6 equinoctial elements by Cartesian weight."""
    times = traj.times_et
    t_start = float(times[0])
    t_end = float(times[-1])
    elements = cartesian_to_equinoctial(
        traj.positions_m, traj.velocities_mps, traj.mu_m3s2, unwrap_lambda=True
    )
    sec_ref = fit_secular_reference(times, elements, t_start=t_start, t_end=t_end, slow_degree=1)
    residuals = sec_ref.residuals(times, elements)

    selected_freqs = _select_adaptive_freqs(
        times=times,
        elements=elements,
        residuals=residuals,
        total_freqs=total_freqs,
        amp_order=amp_order,
        poly_order=poly_order,
        min_freqs_per_elem=min_freqs_per_elem,
        max_freqs_per_elem=max_freqs_per_elem,
        step=step,
        min_cycles=min_cycles,
        min_sep_cycles=min_sep_cycles,
    )

    final_pairs = [
        fit_modulated_fourier(
            times,
            elements[:, col],
            t_start=t_start,
            t_end=t_end,
            frequencies=selected_freqs[col],
            amp_order=amp_order,
            phase_order=phase_order,
            poly_order=poly_order,
            max_nfev=max_nfev,
        )
        for col in range(6)
    ]
    models = tuple(item[0] for item in final_pairs)
    diags = tuple(item[1] for item in final_pairs)

    return EquinoctialEphemerisModel(
        element_models=models,
        diagnostics=diags,
        mu_m3s2=traj.mu_m3s2,
    )


def fit_equinoctial_poisson(
    traj: TrajectoryData,
    n_freqs: int | Sequence[int],
    amp_order: int | Sequence[int] = 0,
    poly_order: int = 1,
    min_cycles: float = 0.75,
    min_sep_cycles: float = 0.75,
) -> EquinoctialEphemerisModel:
    """Fit all 6 equinoctial elements using classical monomial-modulated Poisson series."""
    freq_counts = _resolve_element_freq_counts(n_freqs)
    times = traj.times_et
    t_start = float(times[0])
    t_end = float(times[-1])
    elements = cartesian_to_equinoctial(
        traj.positions_m, traj.velocities_mps, traj.mu_m3s2, unwrap_lambda=True
    )
    sec_ref = fit_secular_reference(times, elements, t_start=t_start, t_end=t_end, slow_degree=1)
    residuals = sec_ref.residuals(times, elements)

    max_amp = (
        int(amp_order) if isinstance(amp_order, (int, np.integer)) else int(max(amp_order))
    )

    models: list[PoissonSeries] = []
    diags: list[FitDiagnostics] = []
    for col in range(6):
        freqs = naff_extract_frequencies(
            times,
            residuals[:, col],
            n_freqs=freq_counts[col],
            poly_order=poly_order,
            amp_order=max_amp,
            min_cycles=min_cycles,
            min_sep_cycles=min_sep_cycles,
        )
        amp_arg = amp_order if isinstance(amp_order, (int, np.integer)) else amp_order[: len(freqs)]
        model, diag = fit_poisson_series(
            times,
            elements[:, col],
            t_start=t_start,
            t_end=t_end,
            frequencies=freqs,
            amp_order=amp_arg,
            poly_order=poly_order,
        )
        models.append(model)
        diags.append(diag)

    return EquinoctialEphemerisModel(
        element_models=tuple(models),
        diagnostics=tuple(diags),
        mu_m3s2=traj.mu_m3s2,
    )


def fit_equinoctial_chebyshev(traj: TrajectoryData, poly_order: int) -> EquinoctialEphemerisModel:
    """Fit pure Chebyshev polynomials (``n_freqs=0``) to the 6 equinoctial elements."""
    return fit_equinoctial_modulated(
        traj,
        n_freqs=0,
        amp_order=0,
        phase_order=0,
        poly_order=poly_order,
    )


def fit_cartesian_chebyshev(
    traj: TrajectoryData,
    degree: int,
    n_segments: int = 1,
) -> PiecewiseCartesianChebyshevModel:
    """Fit single-arc or piecewise Cartesian Chebyshev polynomials to ``traj.positions_m``."""
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    if n_segments < 1:
        raise ValueError(f"n_segments must be >= 1, got {n_segments}")

    times = traj.times_et
    t_start = float(times[0])
    t_end = float(times[-1])
    edges = np.linspace(t_start, t_end, n_segments + 1, dtype=np.float64)

    coeffs: list[np.ndarray] = []
    for seg_idx in range(n_segments):
        s0 = float(edges[seg_idx])
        s1 = float(edges[seg_idx + 1])
        if seg_idx == n_segments - 1:
            mask = (times >= s0) & (times <= s1)
        else:
            mask = (times >= s0) & (times < s1)
        if np.count_nonzero(mask) <= degree:
            # Include boundary endpoints if segment has too few interior points.
            mask = (times >= s0) & (times <= s1)
        x = normalize_time(times[mask], s0, s1)
        T = chebyshev_basis(x, degree)
        c_seg, _, _, _ = np.linalg.lstsq(T, traj.positions_m[mask], rcond=None)
        coeffs.append(c_seg)

    return PiecewiseCartesianChebyshevModel(
        segment_edges=edges,
        degree=degree,
        coeffs=coeffs,
    )
