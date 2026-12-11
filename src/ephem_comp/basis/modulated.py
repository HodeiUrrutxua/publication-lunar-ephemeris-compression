"""Unified Chebyshev-modulated Fourier basis (amplitude and/or phase) and Poisson basis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ephem_comp.elements.reference import chebyshev_basis, normalize_time

PhaseMode = Literal["per_term", "fundamental"]


def frequency_cheb_to_phase_cheb(c_freq: np.ndarray, half_span: float) -> np.ndarray:
    """Integrate Chebyshev frequency expansion analytically into phase coefficients.

    Given ``nu(x) = sum_{m=0}^M c_m T_m(x)`` on ``[-1, 1]`` with ``t = t_mid + half_span * x``,
    returns ``[P_1, ..., P_{M+1}]`` such that ``int_{t_mid}^t nu(s) ds = phi_0 + sum P_m T_m(x)``
    following Appendix A of Fu & Laskar (2019).
    """
    if half_span <= 0.0:
        raise ValueError(f"half_span must be positive, got {half_span}")
    c = np.asarray(c_freq, dtype=np.float64)
    if c.ndim != 1 or len(c) == 0:
        raise ValueError("c_freq must be a non-empty 1D array.")

    deg = len(c) - 1
    c_ext = np.zeros(deg + 3, dtype=np.float64)
    c_ext[: deg + 1] = c

    out = np.empty(deg + 1, dtype=np.float64)
    out[0] = half_span * (2.0 * c_ext[0] - c_ext[2]) / 2.0
    for m in range(2, deg + 2):
        out[m - 1] = half_span * (c_ext[m - 1] - c_ext[m + 1]) / (2.0 * m)
    return out


def phase_cheb_to_frequency_cheb(phase_coeffs_from_1: np.ndarray, half_span: float) -> np.ndarray:
    """Differentiate phase Chebyshev coefficients ``[P_1, ..., P_{M+1}]`` back to ``c_0..c_M``."""
    if half_span <= 0.0:
        raise ValueError(f"half_span must be positive, got {half_span}")
    p = np.asarray(phase_coeffs_from_1, dtype=np.float64) / half_span
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("phase_coeffs_from_1 must be a non-empty 1D array.")

    deg = len(p) - 1
    c_ext = np.zeros(deg + 3, dtype=np.float64)
    for m in range(deg + 1, 1, -1):
        c_ext[m - 1] = 2.0 * m * p[m - 1] + c_ext[m + 1]
    c_ext[0] = p[0] + 0.5 * c_ext[2]
    return c_ext[: deg + 1]


def monomial_basis(x: np.ndarray, max_degree: int) -> np.ndarray:
    """Evaluate classical monomial powers ``[1, x, x^2, ..., x^{max_degree}]``."""
    if max_degree < 0:
        raise ValueError(f"max_degree must be >= 0, got {max_degree}")
    x_arr = np.asarray(x, dtype=np.float64)
    basis = np.empty((x_arr.shape[0], max_degree + 1), dtype=np.float64)
    basis[:, 0] = 1.0
    for deg in range(1, max_degree + 1):
        basis[:, deg] = basis[:, deg - 1] * x_arr
    return basis


@dataclass(frozen=True)
class ModulatedFourierSeries:
    """Scalar Fourier series with Chebyshev-modulated amplitudes and/or phases.

    Model:
        y(x) = sum_{l=0}^{poly_order} d_l T_l(x)
             + sum_{j=0}^{N-1} [ C_j(x) cos(Phi_j(x)) + S_j(x) sin(Phi_j(x)) ]

    where:
        x = (t - t_mid) / half_span in [-1, 1] on [t_start, t_end],
        C_j(x) = sum_{l=0}^{amp_orders[j]} cos_coeffs[j][l] * T_l(x),
        S_j(x) = sum_{l=0}^{amp_orders[j]} sin_coeffs[j][l] * T_l(x).

    Phase modulation (``phase_orders >= 0``):
        - In ``per_term`` mode:
          ``Phi_j(x) = half_span * frequencies[j] * x + sum_{k=0}^{m_phi-1} beta[k] * T_{k+2}(x)``.
        - In ``fundamental`` mode:
          ``Psi_r(x) = half_span * frequencies[r] * x + sum_{k=0}^{m_phi-1} beta[k] * T_{k+2}(x)``,
          and ``Phi_j(x) = sum_r freq_combinations[j, r] * Psi_r(x)``.
    """

    t_start: float
    t_end: float
    poly_order: int
    poly_coeffs: np.ndarray
    frequencies: np.ndarray
    amp_orders: np.ndarray
    cos_coeffs: list[np.ndarray]
    sin_coeffs: list[np.ndarray]
    phase_mode: PhaseMode
    phase_orders: np.ndarray
    phase_coeffs: list[np.ndarray]
    freq_combinations: np.ndarray | None = None

    def evaluate(self, times_et: np.ndarray) -> np.ndarray:
        """Evaluate the modulated Fourier series at arbitrary epochs ``times_et``."""
        t = np.asarray(times_et, dtype=np.float64)
        x = normalize_time(t, self.t_start, self.t_end)
        half_span = 0.5 * (self.t_end - self.t_start)

        max_amp = int(np.max(self.amp_orders)) if len(self.amp_orders) > 0 else 0
        max_phase = int(np.max(self.phase_orders)) + 1 if len(self.phase_orders) > 0 else 0
        max_deg = max(self.poly_order, max_amp, max_phase, 1)

        T = chebyshev_basis(x, max_deg)
        out = (
            T[:, : self.poly_order + 1] @ self.poly_coeffs
            if self.poly_order >= 0
            else np.zeros_like(x)
        )

        n_terms = len(self.amp_orders)
        if n_terms == 0:
            return out

        if self.phase_mode == "per_term":
            for j in range(n_terms):
                phi = (half_span * self.frequencies[j]) * x
                m_phi = int(self.phase_orders[j])
                if m_phi > 0:
                    phi = phi + T[:, 2 : 2 + m_phi] @ self.phase_coeffs[j]
                m_amp = int(self.amp_orders[j])
                t_amp = T[:, : m_amp + 1]
                c_env = t_amp @ self.cos_coeffs[j]
                s_env = t_amp @ self.sin_coeffs[j]
                out = out + c_env * np.cos(phi) + s_env * np.sin(phi)
            return out

        if self.phase_mode == "fundamental":
            if self.freq_combinations is None:
                raise ValueError("freq_combinations must be provided in 'fundamental' mode.")
            n_fund = len(self.frequencies)
            psi = np.empty((len(x), n_fund), dtype=np.float64)
            for r in range(n_fund):
                psi_r = (half_span * self.frequencies[r]) * x
                m_phi = int(self.phase_orders[r])
                if m_phi > 0:
                    psi_r = psi_r + T[:, 2 : 2 + m_phi] @ self.phase_coeffs[r]
                psi[:, r] = psi_r

            phi_all = psi @ self.freq_combinations.T
            for j in range(n_terms):
                phi = phi_all[:, j]
                m_amp = int(self.amp_orders[j])
                t_amp = T[:, : m_amp + 1]
                c_env = t_amp @ self.cos_coeffs[j]
                s_env = t_amp @ self.sin_coeffs[j]
                out = out + c_env * np.cos(phi) + s_env * np.sin(phi)
            return out

        raise ValueError(f"Unsupported phase_mode: {self.phase_mode!r}")

    def n_parameters(self, include_frequencies: bool = True) -> int:
        """Return total number of real scalar parameters in this representation."""
        count = len(self.poly_coeffs)
        count += sum(len(c) + len(s) for c, s in zip(self.cos_coeffs, self.sin_coeffs, strict=True))
        count += sum(len(b) for b in self.phase_coeffs)
        if include_frequencies:
            count += len(self.frequencies)
        return int(count)

    def eval_ops_count(self) -> dict[str, int]:
        """Return analytical floating-point op counts per single-epoch evaluation."""
        max_amp = int(np.max(self.amp_orders)) if len(self.amp_orders) > 0 else 0
        max_phase = int(np.max(self.phase_orders)) + 1 if len(self.phase_orders) > 0 else 0
        max_deg = max(self.poly_order, max_amp, max_phase, 1)

        # Normalization x = (t - mid) * inv_half_span
        muls = 1
        adds = 1
        trigs = 0

        # Shared Chebyshev recurrence T_2..T_max_deg
        if max_deg >= 2:
            muls += 2 * (max_deg - 1)
            adds += max_deg - 1

        # Polynomial baseline
        if self.poly_order >= 0:
            muls += self.poly_order + 1
            adds += self.poly_order

        n_terms = len(self.amp_orders)
        if n_terms > 0:
            if self.phase_mode == "per_term":
                for m_phi in self.phase_orders:
                    muls += 1 + int(m_phi)
                    adds += int(m_phi)
            else:
                for m_phi in self.phase_orders:
                    muls += 1 + int(m_phi)
                    adds += int(m_phi)
                if self.freq_combinations is not None:
                    nnz_rows = np.count_nonzero(self.freq_combinations, axis=1)
                    muls += int(np.sum(nnz_rows))
                    adds += int(np.sum(np.maximum(nnz_rows - 1, 0)))

            for m_amp in self.amp_orders:
                m_a = int(m_amp)
                # C_j(x) and S_j(x)
                muls += 2 * (m_a + 1)
                adds += 2 * m_a
                # cos(phi), sin(phi), C*cos + S*sin, accumulate
                trigs += 2
                muls += 2
                adds += 2

        return {
            "muls": int(muls),
            "adds": int(adds),
            "trigs": int(trigs),
            "total": int(muls + adds + trigs),
        }


@dataclass(frozen=True)
class PoissonSeries:
    """Classical monomial-modulated Fourier (Poisson) series using powers ``x^l``."""

    t_start: float
    t_end: float
    poly_order: int
    poly_coeffs: np.ndarray
    frequencies: np.ndarray
    amp_orders: np.ndarray
    cos_coeffs: list[np.ndarray]
    sin_coeffs: list[np.ndarray]

    def evaluate(self, times_et: np.ndarray) -> np.ndarray:
        """Evaluate the classical Poisson series at ``times_et``."""
        t = np.asarray(times_et, dtype=np.float64)
        x = normalize_time(t, self.t_start, self.t_end)
        half_span = 0.5 * (self.t_end - self.t_start)
        max_amp = int(np.max(self.amp_orders)) if len(self.amp_orders) > 0 else 0
        max_deg = max(self.poly_order, max_amp, 0)

        M = monomial_basis(x, max_deg)
        out = (
            M[:, : self.poly_order + 1] @ self.poly_coeffs
            if self.poly_order >= 0
            else np.zeros_like(x)
        )

        for j, omega in enumerate(self.frequencies):
            phi = (half_span * omega) * x
            m_a = int(self.amp_orders[j])
            m_amp = M[:, : m_a + 1]
            c_env = m_amp @ self.cos_coeffs[j]
            s_env = m_amp @ self.sin_coeffs[j]
            out = out + c_env * np.cos(phi) + s_env * np.sin(phi)
        return out

    def n_parameters(self, include_frequencies: bool = True) -> int:
        """Return total number of real scalar parameters."""
        count = len(self.poly_coeffs)
        count += sum(len(c) + len(s) for c, s in zip(self.cos_coeffs, self.sin_coeffs, strict=True))
        if include_frequencies:
            count += len(self.frequencies)
        return int(count)
