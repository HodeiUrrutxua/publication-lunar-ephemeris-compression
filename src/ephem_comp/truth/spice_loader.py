"""SPICE/DE440 kernel management and geometric trajectory sampling in SI units."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.request import Request, urlopen

import numpy as np
import spiceypy

_KM_TO_M = 1_000.0
_KM3_TO_M3 = 1_000_000_000.0

DEFAULT_KERNEL_DIR = Path(__file__).resolve().parents[3] / "data" / "kernels"

DEFAULT_KERNELS: dict[str, str] = {
    "naif0012.tls": "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/lsk/naif0012.tls",
    "gm_de440.tpc": "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/gm_de440.tpc",
    "pck00011.tpc": "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc",
    "moon_de440_250416.tf": (
        "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/fk/satellites/moon_de440_250416.tf"
    ),
    "moon_pa_de440_200625.bpc": (
        "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/moon_pa_de440_200625.bpc"
    ),
    "de440s.bsp": "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp",
}

SamplingMode = Literal["uniform", "chebyshev_lobatto"]
MuMode = Literal["sum", "observer"]


@dataclass(frozen=True)
class TrajectoryData:
    """Sampled Cartesian trajectory state in SI units.

    Attributes:
        times_et: Ephemeris time (TDB seconds past J2000), shape ``(N,)``.
        positions_m: Position vectors in meters, shape ``(N, 3)``.
        velocities_mps: Velocity vectors in meters per second, shape ``(N, 3)``.
        mu_m3s2: Gravitational parameter used for osculating elements, in ``m^3/s^2``.
        target: SPICE target body name or ID.
        observer: SPICE central/observer body name or ID.
        frame: Reference frame name (e.g., ``"J2000"``).
        epoch_utc: Start epoch string passed to SPICE.
    """

    times_et: np.ndarray
    positions_m: np.ndarray
    velocities_mps: np.ndarray
    mu_m3s2: float
    target: str
    observer: str
    frame: str
    epoch_utc: str


def download_kernels(
    kernel_dir: Path | str | None = None,
    overwrite: bool = False,
    timeout_s: float = 60.0,
) -> dict[str, Path]:
    """Download default NAIF SPICE kernels (DE440s, leapseconds, GM, PCK).

    Existing non-empty files are reused unless ``overwrite=True``. Downloads use
    a temporary ``.part`` file and verify expected ``Content-Length`` when present.
    """
    target_dir = DEFAULT_KERNEL_DIR if kernel_dir is None else Path(kernel_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    downloaded: dict[str, Path] = {}
    for filename, url in DEFAULT_KERNELS.items():
        dest = target_dir / filename
        if dest.exists() and dest.stat().st_size > 0 and not overwrite:
            downloaded[filename] = dest
            continue

        tmp_path = dest.with_name(f"{filename}.part")
        req = Request(url, headers={"User-Agent": "ephemeris-compression/0.1"})
        try:
            with urlopen(req, timeout=timeout_s) as resp:
                expected_len = resp.headers.get("Content-Length")
                bytes_written = 0
                with tmp_path.open("wb") as fh:
                    while chunk := resp.read(1024 * 256):
                        fh.write(chunk)
                        bytes_written += len(chunk)

            if bytes_written == 0:
                raise RuntimeError(f"Downloaded empty kernel from {url}")
            if expected_len is not None and bytes_written != int(expected_len):
                raise RuntimeError(
                    f"Incomplete download for {filename}: "
                    f"got {bytes_written} bytes, expected {expected_len}"
                )
            tmp_path.replace(dest)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

        downloaded[filename] = dest

    return downloaded


@contextmanager
def spice_kernels(
    kernel_paths: Sequence[Path | str] | Path | str | None = None,
    extra_kernels: Sequence[Path | str] | Path | str | None = None,
) -> Iterator[list[Path]]:
    """Context manager that loads SPICE kernels on entry and unloads on exit."""
    if kernel_paths is None:
        paths = [DEFAULT_KERNEL_DIR / name for name in DEFAULT_KERNELS]
    elif isinstance(kernel_paths, (Path, str)):
        base = Path(kernel_paths)
        if base.is_dir():
            paths = [base / name for name in DEFAULT_KERNELS]
        else:
            paths = [base]
    else:
        paths = [Path(p) for p in kernel_paths]

    if extra_kernels is not None:
        if isinstance(extra_kernels, (Path, str)):
            paths.append(Path(extra_kernels))
        else:
            paths.extend(Path(p) for p in extra_kernels)

    missing = [p for p in paths if not p.exists()]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing SPICE kernel(s): {missing_str}. "
            "Run `uv run python scripts/download_kernels.py` first."
        )

    loaded: list[Path] = []
    try:
        for path in paths:
            spiceypy.furnsh(str(path))
            loaded.append(path)
        yield loaded
    finally:
        for path in reversed(loaded):
            spiceypy.unload(str(path))


def get_body_gm(body: str) -> float:
    """Return gravitational parameter ``GM`` of ``body`` in SI units (``m^3/s^2``)."""
    _, values = spiceypy.bodvrd(body, "GM", 1)
    return float(values[0]) * _KM3_TO_M3


def sample_epochs(
    start_et: float,
    duration_s: float,
    n_samples: int,
    sampling: SamplingMode = "uniform",
) -> np.ndarray:
    """Generate monotonically increasing sample epochs in ``[start_et, start_et + duration_s]``."""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be positive, got {duration_s}")
    if n_samples < 2:
        raise ValueError(f"n_samples must be at least 2, got {n_samples}")

    end_et = start_et + duration_s
    if sampling == "uniform":
        return np.linspace(start_et, end_et, n_samples, dtype=np.float64)
    if sampling == "chebyshev_lobatto":
        mid = 0.5 * (start_et + end_et)
        half = 0.5 * duration_s
        nodes = np.cos(np.pi * np.arange(n_samples, dtype=np.float64) / (n_samples - 1))
        # Reverse the sign on cosine so epochs increase monotonically from start_et to end_et.
        return mid - half * nodes
    raise ValueError(f"Unsupported sampling mode: {sampling!r}")


def sample_spice_trajectory(
    target: str,
    observer: str,
    frame: str,
    start_utc: str,
    duration_s: float,
    n_samples: int,
    mu_mode: MuMode = "sum",
    sampling: SamplingMode = "uniform",
    kernel_paths: Sequence[Path | str] | Path | str | None = None,
) -> TrajectoryData:
    """Sample geometric SPICE states (``abcorr='NONE'``) and return SI ``TrajectoryData``."""
    with spice_kernels(kernel_paths):
        start_et = float(spiceypy.str2et(start_utc))
        times_et = sample_epochs(start_et, duration_s, n_samples, sampling=sampling)

        states = np.empty((n_samples, 6), dtype=np.float64)
        for idx, et in enumerate(times_et):
            state, _ = spiceypy.spkezr(target, float(et), frame, "NONE", observer)
            states[idx] = state

        if mu_mode == "sum":
            mu_m3s2 = get_body_gm(observer) + get_body_gm(target)
        elif mu_mode == "observer":
            mu_m3s2 = get_body_gm(observer)
        else:
            raise ValueError(f"Unsupported mu_mode: {mu_mode!r}")

    positions_m = states[:, :3] * _KM_TO_M
    velocities_mps = states[:, 3:6] * _KM_TO_M

    return TrajectoryData(
        times_et=times_et,
        positions_m=positions_m,
        velocities_mps=velocities_mps,
        mu_m3s2=mu_m3s2,
        target=target,
        observer=observer,
        frame=frame,
        epoch_utc=start_utc,
    )
