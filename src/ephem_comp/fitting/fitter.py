"""Linear least-squares and Golub-Pereyra variable-projection fitters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ephem_comp.basis.modulated import (
    ModulatedFourierSeries,
    PhaseMode,
    PoissonSeries,
    monomial_basis,
)
from ephem_comp.elements.reference import chebyshev_basis, normalize_time


@dataclass(frozen=True)
class FitDiagnostics:
    """Numerical diagnostics returned by a scalar series fit."""

    condition_number: float
    train_rms: float
    n_nfev: int
    success: bool


def _resolve_orders(
    order: int | Sequence[int],
    count: int,
    name: str,
) -> np.ndarray:
    if isinstance(order, (int, np.integer)):
        val = int(order)
        if val < 0:
            raise ValueError(f"{name} must be >= 0, got {val}")
        return np.full(count, val, dtype=np.int64)
    arr = np.asarray(list(order), dtype=np.int64)
    if arr.shape != (count,):
        raise ValueError(f"Expected {count} entries for {name}, got {arr.shape}")
    if np.any(arr < 0):
        raise ValueError(f"All entries of {name} must be >= 0.")
    return arr


def _build_cheb_design_matrix(
    T: np.ndarray,
    phi: np.ndarray,
    poly_order: int,
    amp_orders: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Construct design matrix ``A(phi)`` and column slice indices per oscillatory term."""
    cols: list[np.ndarray] = []
    if poly_order >= 0:
        cols.append(T[:, : poly_order + 1])
    col_offset = poly_order + 1 if poly_order >= 0 else 0

    term_slices: list[tuple[int, int]] = []
    for j, m_amp in enumerate(amp_orders):
        m_a = int(m_amp)
        t_amp = T[:, : m_a + 1]
        cos_block = t_amp * np.cos(phi[:, j : j + 1])
        sin_block = t_amp * np.sin(phi[:, j : j + 1])
        cols.append(cos_block)
        cols.append(sin_block)
        width = 2 * (m_a + 1)
        term_slices.append((col_offset, col_offset + width))
        col_offset += width

    if not cols:
        return np.empty((T.shape[0], 0), dtype=np.float64), term_slices
    return np.hstack(cols), term_slices


def _solve_svd_lstsq(
    A: np.ndarray,
    y: np.ndarray,
    rcond: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Solve ``min ||A theta - y||_2`` via thin SVD, returning effective SVD factors and cond."""
    if A.shape[1] == 0:
        theta = np.empty(0, dtype=np.float64)
        u_eff = np.empty((A.shape[0], 0), dtype=np.float64)
        s_eff = np.empty(0, dtype=np.float64)
        vt_eff = np.empty((0, 0), dtype=np.float64)
        return theta, -y.copy(), u_eff, s_eff, vt_eff, 1.0

    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    s_max = float(s[0]) if len(s) > 0 else 0.0
    if s_max == 0.0:
        theta = np.zeros(A.shape[1], dtype=np.float64)
        empty = np.empty(0, dtype=np.float64)
        return theta, -y.copy(), U[:, :0], empty, Vt[:0, :], float("inf")

    cond = float(s_max / s[-1]) if s[-1] > 0.0 else float("inf")
    keep = s > (rcond * s_max)
    u_eff = U[:, keep]
    s_eff = s[keep]
    vt_eff = Vt[keep, :]

    ut_y = u_eff.T @ y
    theta = vt_eff.T @ (ut_y / s_eff)
    # Residual r = A @ theta - y = -(y - u_eff @ ut_y) when keep drops only near-zero singulars.
    r = A @ theta - y
    return theta, r, u_eff, s_eff, vt_eff, cond


def _unpack_linear_coeffs(
    theta: np.ndarray,
    poly_order: int,
    amp_orders: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    idx = poly_order + 1 if poly_order >= 0 else 0
    poly_coeffs = theta[:idx].copy() if idx > 0 else np.empty(0, dtype=np.float64)
    cos_coeffs: list[np.ndarray] = []
    sin_coeffs: list[np.ndarray] = []
    for m_amp in amp_orders:
        w = int(m_amp) + 1
        cos_coeffs.append(theta[idx : idx + w].copy())
        sin_coeffs.append(theta[idx + w : idx + 2 * w].copy())
        idx += 2 * w
    return poly_coeffs, cos_coeffs, sin_coeffs


def fit_modulated_fourier(
    times_et: np.ndarray,
    y: np.ndarray,
    t_start: float,
    t_end: float,
    frequencies: Sequence[float] | np.ndarray,
    amp_order: int | Sequence[int] = 0,
    phase_order: int | Sequence[int] = 0,
    poly_order: int = 1,
    phase_mode: PhaseMode = "per_term",
    freq_combinations: np.ndarray | None = None,
    optimize_frequencies: bool = False,
    reg_phase: float = 1e-7,
    svd_rcond: float = 1e-12,
    max_nfev: int = 60,
) -> tuple[ModulatedFourierSeries, FitDiagnostics]:
    """Fit a Chebyshev-modulated Fourier series to scalar samples ``y(times_et)``.

    Supports amplitude-only (``phase_order=0``, exact linear SVD solve), phase-only
    (``amp_order=0, phase_order>0``), and joint modulation with independent orders
    via Golub-Pereyra variable projection (``scipy.optimize.least_squares``).
    """
    t = np.asarray(times_et, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if t.ndim != 1 or y_arr.shape != t.shape:
        raise ValueError("times_et and y must be 1D arrays of matching shape.")
    if poly_order < -1:
        raise ValueError(f"poly_order must be >= -1, got {poly_order}")

    freqs_init = np.asarray(frequencies, dtype=np.float64).copy()
    if phase_mode == "per_term":
        n_terms = len(freqs_init)
        n_phase_groups = n_terms
        comb_mat = None
    elif phase_mode == "fundamental":
        if freq_combinations is None:
            raise ValueError("freq_combinations must be given in 'fundamental' mode.")
        comb_mat = np.asarray(freq_combinations, dtype=np.int64)
        if comb_mat.ndim != 2 or comb_mat.shape[1] != len(freqs_init):
            raise ValueError(
                f"freq_combinations must have shape (N, {len(freqs_init)}), got {comb_mat.shape}"
            )
        n_terms = comb_mat.shape[0]
        n_phase_groups = len(freqs_init)
    else:
        raise ValueError(f"Unsupported phase_mode: {phase_mode!r}")

    amp_orders = _resolve_orders(amp_order, n_terms, "amp_order")
    phase_orders = _resolve_orders(phase_order, n_phase_groups, "phase_order")

    x = normalize_time(t, t_start, t_end)
    half_span = 0.5 * (t_end - t_start)

    max_amp = int(np.max(amp_orders)) if n_terms > 0 else 0
    max_phase = int(np.max(phase_orders)) + 1 if n_phase_groups > 0 else 0
    max_deg = max(poly_order, max_amp, max_phase, 1)
    T = chebyshev_basis(x, max_deg)

    def _compute_phases(freqs: np.ndarray, beta_list: list[np.ndarray]) -> np.ndarray:
        if n_terms == 0:
            return np.empty((len(x), 0), dtype=np.float64)
        if phase_mode == "per_term":
            phi = np.empty((len(x), n_terms), dtype=np.float64)
            for j in range(n_terms):
                p = (half_span * freqs[j]) * x
                if phase_orders[j] > 0:
                    p = p + T[:, 2 : 2 + int(phase_orders[j])] @ beta_list[j]
                phi[:, j] = p
            return phi
        assert comb_mat is not None
        psi = np.empty((len(x), n_phase_groups), dtype=np.float64)
        for r in range(n_phase_groups):
            p = (half_span * freqs[r]) * x
            if phase_orders[r] > 0:
                p = p + T[:, 2 : 2 + int(phase_orders[r])] @ beta_list[r]
            psi[:, r] = p
        return psi @ comb_mat.T

    # Initial linear fit (beta = 0, frequencies = freqs_init).
    beta_zeros = [np.zeros(int(m), dtype=np.float64) for m in phase_orders]
    phi0 = _compute_phases(freqs_init, beta_zeros)
    A0, _ = _build_cheb_design_matrix(T, phi0, poly_order, amp_orders)
    theta0, r0, _, _, _, cond0 = _solve_svd_lstsq(A0, y_arr, rcond=svd_rcond)
    rms0 = float(np.sqrt(np.mean(r0 * r0)))

    total_beta = int(np.sum(phase_orders))
    need_varpro = (n_terms > 0) and (total_beta > 0 or optimize_frequencies)

    if not need_varpro:
        poly_c, cos_c, sin_c = _unpack_linear_coeffs(theta0, poly_order, amp_orders)
        series = ModulatedFourierSeries(
            t_start=float(t_start),
            t_end=float(t_end),
            poly_order=poly_order,
            poly_coeffs=poly_c,
            frequencies=freqs_init,
            amp_orders=amp_orders,
            cos_coeffs=cos_c,
            sin_coeffs=sin_c,
            phase_mode=phase_mode,
            phase_orders=phase_orders,
            phase_coeffs=beta_zeros,
            freq_combinations=comb_mat,
        )
        return series, FitDiagnostics(
            condition_number=cond0,
            train_rms=rms0,
            n_nfev=1,
            success=True,
        )

    # Variable projection setup.
    n_dw = n_phase_groups if optimize_frequencies else 0
    n_nl = n_dw + total_beta
    p0 = np.zeros(n_nl, dtype=np.float64)
    lb = np.empty(n_nl, dtype=np.float64)
    ub = np.empty(n_nl, dtype=np.float64)
    if n_dw > 0:
        lb[:n_dw] = -np.pi
        ub[:n_dw] = np.pi
    if total_beta > 0:
        lb[n_dw:] = -20.0
        ub[n_dw:] = 20.0

    # Regularize beta mildly only when both amplitude and phase modulation are active.
    use_reg = (max_amp > 0) and (total_beta > 0) and (reg_phase > 0.0)
    y_rms = float(np.sqrt(np.mean(y_arr * y_arr)))
    reg_weight = np.sqrt(reg_phase) * max(y_rms, 1e-12) if use_reg else 0.0

    beta_slices: list[tuple[int, int]] = []
    offset = n_dw
    for m_phi in phase_orders:
        m = int(m_phi)
        beta_slices.append((offset, offset + m))
        offset += m

    def _unpack_nl(p: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        if optimize_frequencies:
            freqs = freqs_init + p[:n_dw] / half_span
        else:
            freqs = freqs_init
        betas = [p[s0:s1] for s0, s1 in beta_slices]
        return freqs, betas

    cache: dict[str, object] = {}

    def _eval_state(p: np.ndarray):
        key = p.tobytes()
        if cache.get("key") == key:
            return cache["val"]
        freqs, betas = _unpack_nl(p)
        phi = _compute_phases(freqs, betas)
        A, term_slices = _build_cheb_design_matrix(T, phi, poly_order, amp_orders)
        theta, r, u_eff, s_eff, vt_eff, cond = _solve_svd_lstsq(A, y_arr, rcond=svd_rcond)
        val = (phi, A, term_slices, theta, r, u_eff, s_eff, vt_eff, cond)
        cache["key"] = key
        cache["val"] = val
        return val

    def _fun(p: np.ndarray) -> np.ndarray:
        _, _, _, _, r, _, _, _, _ = _eval_state(p)
        if use_reg:
            return np.concatenate([r, reg_weight * p[n_dw:]])
        return r

    def _jac(p: np.ndarray) -> np.ndarray:
        phi, A, term_slices, theta, r, u_eff, s_eff, vt_eff, _ = _eval_state(p)
        n_pts = len(x)
        n_rows = n_pts + (total_beta if use_reg else 0)
        J = np.zeros((n_rows, n_nl), dtype=np.float64)

        # Precompute per-term phase derivatives d(y_j)/d(Phi_j) and term slices dA_j/dPhi_j.
        dy_dphi = np.empty((n_pts, n_terms), dtype=np.float64)
        da_cos_blocks: list[np.ndarray] = []
        da_sin_blocks: list[np.ndarray] = []
        for j, (c0, c1) in enumerate(term_slices):
            m_a = int(amp_orders[j])
            w = m_a + 1
            t_amp = T[:, :w]
            cos_p = np.cos(phi[:, j])
            sin_p = np.sin(phi[:, j])
            c_env = t_amp @ theta[c0 : c0 + w]
            s_env = t_amp @ theta[c0 + w : c1]
            dy_dphi[:, j] = -c_env * sin_p + s_env * cos_p

            # d(cos_block)/dPhi = -T_amp * sin(Phi), d(sin_block)/dPhi = T_amp * cos(Phi)
            da_cos_blocks.append(-t_amp * sin_p[:, np.newaxis])
            da_sin_blocks.append(t_amp * cos_p[:, np.newaxis])

        def _vp_column(term_weights: list[tuple[int, np.ndarray]]) -> np.ndarray:
            v = np.zeros(n_pts, dtype=np.float64)
            w_grad = np.zeros(A.shape[1], dtype=np.float64)
            for j, dphi_dp in term_weights:
                v += dy_dphi[:, j] * dphi_dp
                c0, c1 = term_slices[j]
                w = int(amp_orders[j]) + 1
                rd_cos = da_cos_blocks[j].T @ (r * dphi_dp)
                rd_sin = da_sin_blocks[j].T @ (r * dphi_dp)
                w_grad[c0 : c0 + w] += rd_cos
                w_grad[c0 + w : c1] += rd_sin
            if u_eff.shape[1] == 0:
                return v
            term1 = v - u_eff @ (u_eff.T @ v)
            term2 = u_eff @ ((vt_eff @ w_grad) / s_eff)
            return term1 - term2

        if phase_mode == "per_term":
            if optimize_frequencies:
                for j in range(n_terms):
                    J[:n_pts, j] = _vp_column([(j, x)])
            for j in range(n_terms):
                s0, s1 = beta_slices[j]
                for k_idx, col_idx in enumerate(range(s0, s1)):
                    basis_col = T[:, 2 + k_idx]
                    J[:n_pts, col_idx] = _vp_column([(j, basis_col)])
        else:
            assert comb_mat is not None
            if optimize_frequencies:
                for r_idx in range(n_phase_groups):
                    terms_r = [
                        (j, float(comb_mat[j, r_idx]) * x)
                        for j in range(n_terms)
                        if comb_mat[j, r_idx] != 0
                    ]
                    if terms_r:
                        J[:n_pts, r_idx] = _vp_column(terms_r)
            for r_idx in range(n_phase_groups):
                s0, s1 = beta_slices[r_idx]
                for k_idx, col_idx in enumerate(range(s0, s1)):
                    basis_col = T[:, 2 + k_idx]
                    terms_rk = [
                        (j, float(comb_mat[j, r_idx]) * basis_col)
                        for j in range(n_terms)
                        if comb_mat[j, r_idx] != 0
                    ]
                    if terms_rk:
                        J[:n_pts, col_idx] = _vp_column(terms_rk)

        if use_reg:
            for idx in range(total_beta):
                J[n_pts + idx, n_dw + idx] = reg_weight
        return J

    res = least_squares(
        _fun,
        p0,
        jac=_jac,
        bounds=(lb, ub),
        method="trf",
        x_scale="jac",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=max_nfev,
    )

    freqs_opt, betas_opt = _unpack_nl(res.x)
    phi_opt = _compute_phases(freqs_opt, betas_opt)
    A_opt, _ = _build_cheb_design_matrix(T, phi_opt, poly_order, amp_orders)
    theta_opt, r_opt, _, _, _, cond_opt = _solve_svd_lstsq(A_opt, y_arr, rcond=svd_rcond)
    rms_opt = float(np.sqrt(np.mean(r_opt * r_opt)))

    # Never degrade relative to the initial unmodulated-phase linear solution.
    if rms0 <= rms_opt or not np.isfinite(rms_opt):
        freqs_final = freqs_init
        betas_final = beta_zeros
        theta_final = theta0
        cond_final = cond0
        rms_final = rms0
    else:
        freqs_final = freqs_opt
        betas_final = [b.copy() for b in betas_opt]
        theta_final = theta_opt
        cond_final = cond_opt
        rms_final = rms_opt

    poly_c, cos_c, sin_c = _unpack_linear_coeffs(theta_final, poly_order, amp_orders)
    series = ModulatedFourierSeries(
        t_start=float(t_start),
        t_end=float(t_end),
        poly_order=poly_order,
        poly_coeffs=poly_c,
        frequencies=freqs_final,
        amp_orders=amp_orders,
        cos_coeffs=cos_c,
        sin_coeffs=sin_c,
        phase_mode=phase_mode,
        phase_orders=phase_orders,
        phase_coeffs=betas_final,
        freq_combinations=comb_mat,
    )
    return series, FitDiagnostics(
        condition_number=cond_final,
        train_rms=rms_final,
        n_nfev=int(res.nfev),
        success=bool(res.success),
    )


def fit_poisson_series(
    times_et: np.ndarray,
    y: np.ndarray,
    t_start: float,
    t_end: float,
    frequencies: Sequence[float] | np.ndarray,
    amp_order: int | Sequence[int] = 0,
    poly_order: int = 1,
    svd_rcond: float = 1e-12,
) -> tuple[PoissonSeries, FitDiagnostics]:
    """Fit a classical monomial-modulated Fourier (Poisson) series ``x^l``."""
    t = np.asarray(times_et, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    freqs = np.asarray(frequencies, dtype=np.float64).copy()
    n_terms = len(freqs)
    amp_orders = _resolve_orders(amp_order, n_terms, "amp_order")

    x = normalize_time(t, t_start, t_end)
    half_span = 0.5 * (t_end - t_start)
    max_amp = int(np.max(amp_orders)) if n_terms > 0 else 0
    max_deg = max(poly_order, max_amp, 0)
    M = monomial_basis(x, max_deg)
    phi = np.outer(x, half_span * freqs) if n_terms > 0 else np.empty((len(x), 0))

    A, _ = _build_cheb_design_matrix(M, phi, poly_order, amp_orders)
    theta, r, _, _, _, cond = _solve_svd_lstsq(A, y_arr, rcond=svd_rcond)
    rms = float(np.sqrt(np.mean(r * r)))
    poly_c, cos_c, sin_c = _unpack_linear_coeffs(theta, poly_order, amp_orders)

    series = PoissonSeries(
        t_start=float(t_start),
        t_end=float(t_end),
        poly_order=poly_order,
        poly_coeffs=poly_c,
        frequencies=freqs,
        amp_orders=amp_orders,
        cos_coeffs=cos_c,
        sin_coeffs=sin_c,
    )
    return series, FitDiagnostics(
        condition_number=cond,
        train_rms=rms,
        n_nfev=1,
        success=True,
    )
