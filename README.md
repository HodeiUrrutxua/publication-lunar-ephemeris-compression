# Bit-Quantized Chebyshev-Modulated Fourier Ephemeris Compression for Lunar Navigation Satellites

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087869.svg)][zenodo]
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[zenodo]: https://doi.org/10.5281/zenodo.25087869

Reference Python implementation, GMAT R2026a truth ephemerides, and reproducible benchmark
scripts accompanying the manuscript:

> **H. Urrutxua**, *"Bit-Quantized Chebyshev-Modulated Fourier Ephemeris Compression for
> Lunar Navigation Satellites,"* Universidad Rey Juan Carlos, Madrid, Spain, 2026
> (submitted to *IEEE Transactions on Aerospace and Electronic Systems*).

## Overview

This repository provides a complete, self-contained pipeline for fitting, bit-quantizing,
entropy/predictive coding, and evaluating compact lunar satellite ephemeris representations
across two complementary operating regimes:

1. **Regime I — Short-Arc Broadcast (LNIS v5 ≤ 900 bits, 6–8 h):**
   Midpoint classical equinoctial elements paired with an unmodulated argument-of-latitude
   multi-harmonic Fourier Cartesian residual (`OE+Cart+Four+u`), evaluated against
   a replicated Chebyshev–Fourier LunaNet baseline on 30-arc sidereal-month ensembles.
2. **Regime II — Multi-Day Ephemerides & Almanacs (5–7 d, 15 d, and 25–28 d):**
   Linearly secular classical equinoctial reference plus Chebyshev-modulated Fourier
   residuals in either time (`Eq-Mod-t`) or Sundman eccentric-anomaly (`Eq-Mod-E`)
   carriers, together with fixed-length, offset-centered, Golomb–Rice, and inter-segment
   predictive coding, plus a shared degree-4 Chebyshev Euler-ZYZ lunar libration block.
3. **Gateway 9:2 L2 NRHO Boundary Case:**
   Controlled study of high-eccentricity multibody three-body dynamics over 2–14 d spans.

Both classical Broucke–Cefola equinoctial elements (`src/ephem_comp/elements/equinoctial.py`,
used in the paper) and modified equinoctial elements (`modified_equinoctial.py`, retained for
reference comparison) are included and covered by unit tests.

## Repository Layout

```text
.
├── pyproject.toml                       # Python >= 3.12 package & dependency specification
├── uv.lock                              # Frozen dependency lockfile
├── src/ephem_comp/                      # Core modular Python library (SI units throughout)
│   ├── basis/                           # Modulated Chebyshev-Fourier basis & NAFF extractor
│   ├── elements/                        # Equinoctial & modified equinoctial elements + mean ref
│   ├── fitting/                         # Regime I/II fitters, Sundman E-carrier, baselines
│   ├── metrics/                         # Position/velocity error metrics & Pareto helpers
│   ├── quantization/                    # Sensitivity quantization, fixed/offset/Rice/pred coding
│   └── truth/                           # SPICE/DE440 loader, lunar PA/PAI/MCI frames, GMAT runner
├── tests/                               # 82 unit & GMAT SPK integration tests (pytest)
├── scripts/                             # Reproducible benchmark & figure scripts
│   ├── download_kernels.py              # Downloads official NAIF DE440s & lunar PA/frame kernels
│   ├── propagate_lunanet_orbits.py         # Optional: re-propagate 36 d SPKs in GMAT R2026a
│   ├── replicate_iiyama_gao.py             # LunaNet baseline replication (Table I checks)
│   ├── compare_lunanet_methods.py          # Regime II multi-day, almanac & multi-week coding
│   ├── study_refinements_nrho_shortarc.py  # Short-arc Pareto, outage & Gateway L2 NRHO study
│   ├── validate_shortarc_sidereal_rcond.py # Regime I 30-arc sidereal-month validation
│   └── generate_paper_figures.py           # Vector PDF figure generator from JSON results
├── data/raw/gmat/                          # 5 GMAT R2026a .script files + 36 d .bsp SPKs
└── data/processed/lunanet/                 # Verified JSON outputs for all tables & figures
```

## Quick Start

This project uses [`uv`](https://docs.astral.sh/uv/) with Python ≥ 3.12.

### 1. Install dependencies

```bash
uv sync --frozen
```

### 2. Download NAIF SPICE kernels

Third-party NAIF kernels (`de440s.bsp`, `naif0012.tls`, `gm_de440.tpc`, `pck00011.tpc`,
`moon_de440_250416.tf`, `moon_pa_de440_200625.bpc`) are not redistributed in this repository
and are fetched automatically from NASA NAIF (~35 MB total):

```bash
uv run python scripts/download_kernels.py
```

### 3. Run the verification test suite

```bash
uv run pytest
```

All 82 tests—including round-trip element checks, quantization/coding invariants, and GMAT
SPK integration tests—run directly against the included 36-day `.bsp` truth trajectories
without requiring GMAT to be installed.

## Reproducing Manuscript Figures and Tables

### Instant figure generation (from verified JSON results)

To regenerate all vector PDF figures directly into `figures/` (takes ~5 seconds):

```bash
uv run python scripts/generate_paper_figures.py
```

The four main manuscript figures are written as:
- `figures/fig2_shortarc_sidereal_rcond.pdf` — **Fig. 1** (Regime I ensemble & SVD cutoff)
- `figures/fig3_shortarc_pareto_ops.pdf` — **Fig. 2** (Regime I Pareto & receiver FLOPs)
- `figures/fig4_intermediate_pareto_ablations.pdf` — **Fig. 3** (Regime II trade-offs)
- `figures/fig5_multiweek_and_extrapolation.pdf` — **Fig. 4** (25–28 d & outage resilience)

### Full benchmark reproduction from GMAT `.bsp` truth SPKs

To recompute every JSON file in `data/processed/lunanet/` from the included 36-day GMAT
truth SPKs (`data/raw/gmat/*.bsp`)—no GMAT installation required:

```bash
uv run python scripts/replicate_iiyama_gao.py
uv run python scripts/validate_shortarc_sidereal_rcond.py
uv run python scripts/compare_lunanet_methods.py
uv run python scripts/study_refinements_nrho_shortarc.py
uv run python scripts/generate_paper_figures.py
```

| Script | Manuscript Results |
| --- | --- |
| `scripts/replicate_iiyama_gao.py` | Table I baseline replication & frame checks |
| `scripts/validate_shortarc_sidereal_rcond.py` | Table III & Figs. 1–2 (Regime I, `LNIS 6/8 h`) |
| `scripts/compare_lunanet_methods.py` | Table IV & Figs. 3–4 (Regime II, PA, 25–28 d) |
| `scripts/study_refinements_nrho_shortarc.py` | Table V & Figs. 2, 4 (Pareto, outage, L2 NRHO) |

### Optional: Re-propagating truth trajectories in GMAT R2026a

The five truth trajectories (`30 h LCRNS`, `24 h LCNS`, `12 h LNSS`, `6 h Polar`, and
`9:2 L2 NRHO`) were propagated over 36 days in NASA GMAT R2026a (`GRGM900C 80×80` lunar
gravity, DE440 Sun/Earth/Jupiter point masses, SRP disabled, `PrinceDormand78` at `1e-12`
relative accuracy). The `.script` files in `data/raw/gmat/` record the exact dynamical
configuration using portable relative paths. To re-propagate all SPKs locally with an
installed `GmatConsole` binary:

```bash
GMAT_CONSOLE="/path/to/GmatConsole" uv run python scripts/propagate_lunanet_orbits.py --overwrite
```

## Funding & Acknowledgments

This work was supported by the Spanish State Research Agency under Research Grant
`PID2024-161963OB-C21` funded by `MICIU / AEI / 10.13039/501100011033 / FEDER, UE`.

## License & Citation

Released under the [MIT License](LICENSE). If you use this code or data in your work,
please cite the associated manuscript (see [`CITATION.cff`](CITATION.cff)).
