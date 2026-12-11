"""Smoke tests for the SPICE/DE440 trajectory loader."""

from __future__ import annotations

import numpy as np
import pytest

from ephem_comp.truth.spice_loader import (
    DEFAULT_KERNEL_DIR,
    DEFAULT_KERNELS,
    get_body_gm,
    sample_spice_trajectory,
    spice_kernels,
)

_DAYS_TO_S = 86_400.0


@pytest.fixture(scope="module")
def kernel_dir():
    missing = [name for name in DEFAULT_KERNELS if not (DEFAULT_KERNEL_DIR / name).exists()]
    if missing:
        pytest.fail(
            f"Missing SPICE kernels in {DEFAULT_KERNEL_DIR}: {missing}. "
            "Run `uv run python scripts/download_kernels.py` first."
        )
    return DEFAULT_KERNEL_DIR


def test_kernels_present_and_gm_si(kernel_dir) -> None:
    with spice_kernels(kernel_dir):
        mu_earth = get_body_gm("EARTH")
        mu_moon = get_body_gm("MOON")

    mu_total = mu_earth + mu_moon
    assert np.isclose(mu_total, 4.035032355e14, rtol=1e-5)
    assert np.isclose(mu_moon, 4.902800e12, rtol=1e-4)


@pytest.mark.parametrize("sampling", ["uniform", "chebyshev_lobatto"])
def test_moon_trajectory_de440_sanity(kernel_dir, sampling: str) -> None:
    n_samples = 721  # 1-hour spacing over 30 days for uniform sampling
    traj = sample_spice_trajectory(
        target="MOON",
        observer="EARTH",
        frame="J2000",
        start_utc="2027-01-01T00:00:00",
        duration_s=30.0 * _DAYS_TO_S,
        n_samples=n_samples,
        mu_mode="sum",
        sampling=sampling,
        kernel_paths=kernel_dir,
    )

    assert traj.times_et.shape == (n_samples,)
    assert np.all(np.diff(traj.times_et) > 0.0)
    assert traj.positions_m.shape == (n_samples, 3)
    assert traj.velocities_mps.shape == (n_samples, 3)

    ranges_m = np.linalg.norm(traj.positions_m, axis=1)
    speeds_mps = np.linalg.norm(traj.velocities_mps, axis=1)

    assert np.all((ranges_m >= 3.5e8) & (ranges_m <= 4.1e8))
    assert np.all((speeds_mps >= 900.0) & (speeds_mps <= 1150.0))


def test_velocity_matches_position_derivative(kernel_dir) -> None:
    # Small 120-second step around an interior point ensures O(dt^2) truncation error << 1e-7.
    traj = sample_spice_trajectory(
        target="MOON",
        observer="EARTH",
        frame="J2000",
        start_utc="2027-01-10T00:00:00",
        duration_s=240.0,
        n_samples=3,
        mu_mode="sum",
        sampling="uniform",
        kernel_paths=kernel_dir,
    )
    dt = traj.times_et[2] - traj.times_et[0]
    vel_fd = (traj.positions_m[2] - traj.positions_m[0]) / dt
    vel_ref = traj.velocities_mps[1]
    rel_err = np.linalg.norm(vel_fd - vel_ref) / np.linalg.norm(vel_ref)
    assert rel_err < 1e-7
