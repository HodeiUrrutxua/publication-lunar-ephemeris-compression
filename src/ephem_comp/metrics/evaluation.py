"""Evaluation metrics for position, velocity, parameter budget, and conditioning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EphemerisErrorMetrics:
    """Position and velocity error summary along an evaluation grid."""

    pos_rms_m: float
    pos_p95_m: float
    pos_max_m: float
    vel_rms_mps: float
    vel_p95_mps: float
    vel_max_mps: float
    n_params_total: int
    n_params_coeffs: int
    max_cond: float


def compute_error_metrics(
    r_true_m: np.ndarray,
    v_true_mps: np.ndarray,
    r_pred_m: np.ndarray,
    v_pred_mps: np.ndarray,
    n_params_total: int,
    n_params_coeffs: int,
    max_cond: float = 1.0,
) -> EphemerisErrorMetrics:
    """Compute RMS, 95th-percentile, and max Euclidean position/velocity errors."""
    pos_err = np.linalg.norm(r_pred_m - r_true_m, axis=1)
    vel_err = np.linalg.norm(v_pred_mps - v_true_mps, axis=1)

    return EphemerisErrorMetrics(
        pos_rms_m=float(np.sqrt(np.mean(pos_err * pos_err))),
        pos_p95_m=float(np.percentile(pos_err, 95.0)),
        pos_max_m=float(np.max(pos_err)),
        vel_rms_mps=float(np.sqrt(np.mean(vel_err * vel_err))),
        vel_p95_mps=float(np.percentile(vel_err, 95.0)),
        vel_max_mps=float(np.max(vel_err)),
        n_params_total=int(n_params_total),
        n_params_coeffs=int(n_params_coeffs),
        max_cond=float(max_cond),
    )
