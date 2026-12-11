"""Download default NAIF SPICE kernels (DE440s, leapseconds, GM, PCK) into data/kernels/."""

from __future__ import annotations

import argparse
from pathlib import Path

from ephem_comp.truth.spice_loader import DEFAULT_KERNEL_DIR, download_kernels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernel-dir",
        type=Path,
        default=DEFAULT_KERNEL_DIR,
        help="Destination directory for SPICE kernels (default: data/kernels).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download kernels even if they already exist.",
    )
    args = parser.parse_args()

    paths = download_kernels(kernel_dir=args.kernel_dir, overwrite=args.overwrite)
    print(f"SPICE kernels ready in {args.kernel_dir}:")
    for name, path in paths.items():
        size_mb = path.stat().st_size / (1024.0 * 1024.0)
        print(f"  - {name}: {size_mb:.3f} MiB ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
