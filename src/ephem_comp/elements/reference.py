"""Time normalization, Chebyshev recurrence evaluation, and secular mean reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def normalize_time(times_et: np.ndarray, t_start: float, t_end: float) -> np.ndarray:
    """Map ``times_et`` linearly from ``[t_start, t_end]`` to ``[-1, 1]``.

    Works smoothly for ``|x| > 1`` during out-of-arc extrapolation.
    """
    if t_end <= t_start:
        raise ValueError(f"Expected t_end > t_start, got [{t_start}, {t_end}]")
    t = np.asarray(times_et, dtype=np.float64)
    mid = 0.5 * (t_start + t_end)
    half_span = 0.5 * (t_end - t_start)
    return (t - mid) / half_span


def chebyshev_basis(x: np.ndarray, max_degree: int) -> np.ndarray:
    """Evaluate Chebyshev polynomials ``T_0(x)..T_{max_degree}(x)`` via recurrence.

    Safe for arbitrary real ``x``, including extrapolation ``|x| > 1``.
    """
    if max_degree < 0:
        raise ValueError(f"max_degree must be >= 0, got {max_degree}")
    x_arr = np.asarray(x, dtype=np.float64)
    n_pts = x_arr.shape[0]
    basis = np.empty((n_pts, max_degree + 1), dtype=np.float64)
    basis[:, 0] = 1.0
    if max_degree >= 1:
        basis[:, 1] = x_arr
    for deg in range(1, max_degree):
        basis[:, deg + 1] = 2.0 * x_arr * basis[:, deg] - basis[:, deg - 1]
    return basis


def chebyshev_derivative_basis(x: np.ndarray, max_degree: int) -> np.ndarray:
    """Evaluate derivatives ``dT_n/dx`` for ``n = 0..max_degree`` using ``U_{n-1}``."""
    if max_degree < 0:
        raise ValueError(f"max_degree must be >= 0, got {max_degree}")
    x_arr = np.asarray(x, dtype=np.float64)
    n_pts = x_arr.shape[0]
    deriv = np.zeros((n_pts, max_degree + 1), dtype=np.float64)
    if max_degree == 0:
        return deriv
    deriv[:, 1] = 1.0
    if max_degree == 1:
        return deriv

    # Compute Chebyshev polynomials of the second kind U_0..U_{max_degree-1}.
    u_prev = np.ones(n_pts, dtype=np.float64)  # U_0
    u_curr = 2.0 * x_arr  # U_1
    deriv[:, 2] = 2.0 * u_curr
    for deg in range(3, max_degree + 1):
        u_next = 2.0 * x_arr * u_curr - u_prev
        u_prev, u_curr = u_curr, u_next
        deriv[:, deg] = deg * u_curr
    return deriv


@dataclass(frozen=True)
class SecularLinearReference:
    """Empirical linear secular reference ``y_ref(x) = c0 + c1 * x`` on ``[-1, 1]``.

    Attributes:
        t_start: Arc start epoch (ET seconds).
        t_end: Arc end epoch (ET seconds).
        c0: Constant offset per element, shape ``(K,)``.
        c1: Linear drift per normalized half-span per element, shape ``(K,)``.
    """

    t_start: float
    t_end: float
    c0: np.ndarray
    c1: np.ndarray

    def evaluate(self, times_et: np.ndarray) -> np.ndarray:
        """Evaluate reference values at ``times_et``, shape ``(N, K)``."""
        x = normalize_time(times_et, self.t_start, self.t_end)
        return self.c0[np.newaxis, :] + x[:, np.newaxis] * self.c1[np.newaxis, :]

    def residuals(self, times_et: np.ndarray, elements: np.ndarray) -> np.ndarray:
        """Return detrended residuals ``elements - evaluate(times_et)``."""
        return np.asarray(elements, dtype=np.float64) - self.evaluate(times_et)


def fit_secular_reference(
    times_et: np.ndarray,
    elements: np.ndarray,
    t_start: float | None = None,
    t_end: float | None = None,
    slow_degree: int = 1,
) -> SecularLinearReference:
    """Fit an empirical secular linear reference to equinoctial elements ``(N, 6)``.

    The mean longitude ``lam`` (last column) always uses degree 1 so the secular mean
    motion ramp is removed prior to frequency analysis. The five slow elements use
    ``slow_degree`` (0 for mean only, 1 for mean + secular drift).
    """
    if slow_degree not in (0, 1):
        raise ValueError(f"slow_degree must be 0 or 1, got {slow_degree}")
    t = np.asarray(times_et, dtype=np.float64)
    elem = np.asarray(elements, dtype=np.float64)
    if elem.ndim == 1:
        elem = elem[:, np.newaxis]

    t0 = float(t[0]) if t_start is None else float(t_start)
    t1 = float(t[-1]) if t_end is None else float(t_end)
    x = normalize_time(t, t0, t1)

    design_lin = np.column_stack([np.ones_like(x), x])
    coeffs_lin, _, _, _ = np.linalg.lstsq(design_lin, elem, rcond=None)
    c0 = coeffs_lin[0].copy()
    c1 = coeffs_lin[1].copy()

    if slow_degree == 0 and elem.shape[1] > 1:
        n_slow = elem.shape[1] - 1
        c0[:n_slow] = np.mean(elem[:, :n_slow], axis=0)
        c1[:n_slow] = 0.0

    return SecularLinearReference(t_start=t0, t_end=t1, c0=c0, c1=c1)
