"""NAFF-inspired iterative frequency extraction for real scalar signals."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from ephem_comp.elements.reference import chebyshev_basis, normalize_time


def append_cgs2(
    q_buf: np.ndarray,
    n_q: int,
    residual: np.ndarray,
    new_cols: np.ndarray,
    tol: float = 1e-12,
) -> tuple[int, np.ndarray]:
    """Orthonormalize ``new_cols`` via CGS2 and deflate ``residual``."""
    res = residual
    for col_idx in range(new_cols.shape[1]):
        v = new_cols[:, col_idx].copy()
        orig_norm = float(np.linalg.norm(v))
        if orig_norm == 0.0:
            continue
        if n_q > 0:
            q_cur = q_buf[:, :n_q]
            v = v - q_cur @ (q_cur.T @ v)
            v = v - q_cur @ (q_cur.T @ v)
        v_norm = float(np.linalg.norm(v))
        if v_norm > tol * orig_norm and n_q < q_buf.shape[1]:
            q_new = v / v_norm
            q_buf[:, n_q] = q_new
            n_q += 1
            res = res - q_new * float(np.dot(q_new, res))
    return n_q, res


def _trapezoidal_weights(times: np.ndarray) -> np.ndarray:
    """Normalized quadrature weights summing to 1 for arbitrary monotonic grids."""
    n = len(times)
    if n < 2:
        return np.ones(n, dtype=np.float64)
    w = np.empty(n, dtype=np.float64)
    w[0] = 0.5 * (times[1] - times[0])
    if n > 2:
        w[1:-1] = 0.5 * (times[2:] - times[:-2])
    w[-1] = 0.5 * (times[-1] - times[-2])
    total = float(np.sum(w))
    if total <= 0.0:
        raise ValueError("times_et must be strictly increasing.")
    return w / total


def naff_extract_frequencies(
    times_et: np.ndarray,
    signal: np.ndarray,
    n_freqs: int,
    poly_order: int = 1,
    amp_order: int = 0,
    min_cycles: float = 0.75,
    min_sep_cycles: float = 0.75,
    window_power: int = 1,
    fft_pad_factor: int = 8,
    return_rms_trace: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Extract dominant angular frequencies ``omega`` (rad/s) iteratively à la NAFF.

    Operates in dimensionless arc cycles ``c = omega * span / (2*pi)`` for scale
    invariance across arbitrary arc durations. Uses pre-allocated CGS2 orthogonal
    projection for ``O(M * N^2)`` scaling even at hundreds of frequencies.
    """
    if n_freqs < 0:
        raise ValueError(f"n_freqs must be >= 0, got {n_freqs}")
    if amp_order < 0:
        raise ValueError(f"amp_order must be >= 0, got {amp_order}")

    t = np.asarray(times_et, dtype=np.float64)
    y = np.asarray(signal, dtype=np.float64)
    if t.ndim != 1 or y.shape != t.shape:
        raise ValueError("times_et and signal must be 1D arrays of equal length.")

    t_start = float(t[0])
    t_end = float(t[-1])
    span = t_end - t_start
    if span <= 0.0:
        raise ValueError("Time span must be positive.")

    n_pts = len(t)
    x = normalize_time(t, t_start, t_end)
    max_deg = max(poly_order, amp_order, 1)
    T = chebyshev_basis(x, max_deg)

    n_poly = max(poly_order + 1, 0)
    max_cols = n_poly + 2 * (amp_order + 1) * n_freqs
    q_buf = np.empty((n_pts, max(max_cols, 1)), dtype=np.float64)

    if n_poly > 0:
        q_init, _ = np.linalg.qr(T[:, :n_poly], mode="reduced")
        n_q = q_init.shape[1]
        q_buf[:, :n_q] = q_init
        residual = y - q_init @ (q_init.T @ y)
    else:
        n_q = 0
        residual = y.copy()

    inv_sqrt_n = 1.0 / np.sqrt(n_pts)
    rms_trace = [float(np.linalg.norm(residual) * inv_sqrt_n)]

    if n_freqs == 0:
        empty = np.empty(0, dtype=np.float64)
        return (empty, np.asarray(rms_trace, dtype=np.float64)) if return_rms_trace else empty

    y_norm = float(np.linalg.norm(y))
    if y_norm == 0.0:
        empty = np.empty(0, dtype=np.float64)
        return (empty, np.asarray(rms_trace, dtype=np.float64)) if return_rms_trace else empty

    # Check grid uniformity; interpolate onto a uniform grid only for FFT peak seeding.
    dts = np.diff(t)
    is_uniform = bool(np.allclose(dts, dts[0], rtol=1e-5, atol=1e-9))
    if is_uniform:
        dt_fft = float(dts[0])
        t_fft = t
    else:
        t_fft = np.linspace(t_start, t_end, n_pts, dtype=np.float64)
        dt_fft = float(t_fft[1] - t_fft[0])

    x_fft = normalize_time(t_fft, t_start, t_end)
    hann_fft = (0.5 * (1.0 + np.cos(np.pi * x_fft))) ** window_power

    w_quad = _trapezoidal_weights(t)
    hann_true = (0.5 * (1.0 + np.cos(np.pi * x))) ** window_power
    w_win = w_quad * hann_true

    n_fft = max(256, int(2 ** np.ceil(np.log2(n_pts * fft_pad_factor))))
    c_grid = np.fft.rfftfreq(n_fft, d=dt_fft) * span
    dc = float(c_grid[1] - c_grid[0]) if len(c_grid) > 1 else 0.0

    c_min = float(min_cycles)
    c_max = 0.49 * span / dt_fft
    eff_sep = (
        max(float(min_sep_cycles), 0.75 + 0.5 * amp_order)
        if amp_order > 0
        else float(min_sep_cycles)
    )

    cycles: list[float] = []
    t_amp = T[:, : amp_order + 1]

    for _ in range(n_freqs):
        if float(np.linalg.norm(residual)) <= 1e-13 * y_norm:
            break

        res_fft = residual if is_uniform else np.interp(t_fft, t, residual)
        spec = np.abs(np.fft.rfft(res_fft * hann_fft, n=n_fft))

        valid_mask = (c_grid >= c_min) & (c_grid <= c_max)
        for prev_c in cycles:
            valid_mask &= np.abs(c_grid - prev_c) >= eff_sep

        if not np.any(valid_mask):
            break

        peak_idx = int(np.argmax(np.where(valid_mask, spec, -1.0)))
        c_peak = float(c_grid[peak_idx])

        half_bracket = max(1.75 * dc, 0.25)
        lo = max(c_min, c_peak - half_bracket)
        hi = min(c_max, c_peak + half_bracket)
        for prev_c in cycles:
            if abs(prev_c - c_peak) < half_bracket + eff_sep:
                if prev_c < c_peak:
                    lo = max(lo, prev_c + eff_sep)
                else:
                    hi = min(hi, prev_c - eff_sep)

        if hi > lo:
            w_res = w_win * residual

            def _neg_corr(c: float, weighted_res: np.ndarray = w_res) -> float:
                arg = np.pi * c * x
                c_proj = float(np.dot(weighted_res, np.cos(arg)))
                s_proj = float(np.dot(weighted_res, np.sin(arg)))
                return -(c_proj * c_proj + s_proj * s_proj)

            opt = minimize_scalar(
                _neg_corr, bounds=(lo, hi), method="bounded", options={"xatol": 1e-9}
            )
            c_best = float(opt.x)
        else:
            c_best = c_peak

        cycles.append(c_best)

        arg_best = np.pi * c_best * x
        new_cols = np.hstack(
            [t_amp * np.cos(arg_best)[:, np.newaxis], t_amp * np.sin(arg_best)[:, np.newaxis]]
        )
        n_q, residual = append_cgs2(q_buf, n_q, residual, new_cols)
        rms_trace.append(float(np.linalg.norm(residual) * inv_sqrt_n))

    freqs = np.asarray(cycles, dtype=np.float64) * (2.0 * np.pi / span)
    if return_rms_trace:
        return freqs, np.asarray(rms_trace, dtype=np.float64)
    return freqs
