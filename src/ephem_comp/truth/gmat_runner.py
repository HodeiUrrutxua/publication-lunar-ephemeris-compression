"""Reproducible GMAT R2026a script generation and headless propagation for lunar orbits."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import spiceypy

from ephem_comp.truth.lunar_frames import (
    GRGM900C_MU_M3S2,
    keplerian_to_cartesian,
    transform_pai_to_mci_epoch,
)
from ephem_comp.truth.spice_loader import DEFAULT_KERNEL_DIR, spice_kernels

DEFAULT_GMAT_CONSOLE = Path(
    os.environ.get("GMAT_CONSOLE", "/Applications/GMAT R2026a/bin/GmatConsole")
)
DEFAULT_GMAT_OUT_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "gmat"


@dataclass(frozen=True)
class LunarOrbitSpec:
    """Initial orbit definition in Moon Principal Axis Inertial (PAI) frame."""

    name: str
    naif_id: int
    epoch_iso: str
    epoch_gmat: str
    epoch_scale: Literal["UTC", "TDB"]
    a_km: float
    ecc: float
    inc_deg: float
    raan_deg: float
    aop_deg: float
    ta_deg: float
    max_step_s: float
    period_hours: float
    initial_state_mci_km_kms: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] | None = None


# Table 1 orbits from Iiyama & Gao (2026), arXiv:2510.25161v3 (defined in PAI).
IIYAMA_GAO_ORBITS: dict[str, LunarOrbitSpec] = {
    "elfo_30h_lcrns": LunarOrbitSpec(
        name="elfo_30h_lcrns",
        naif_id=-1001,
        epoch_iso="2027-03-01T00:00:00",
        epoch_gmat="01 Mar 2027 00:00:00.000",
        epoch_scale="UTC",
        a_km=11315.94,
        ecc=0.692,
        inc_deg=59.373,
        raan_deg=321.019,
        aop_deg=92.494,
        ta_deg=0.000,
        max_step_s=300.0,
        period_hours=30.0,
    ),
    "elfo_24h_lcns": LunarOrbitSpec(
        name="elfo_24h_lcns",
        naif_id=-1002,
        epoch_iso="2027-01-01T00:00:00",
        epoch_gmat="01 Jan 2027 00:00:00.000",
        epoch_scale="TDB",
        a_km=9748.14,
        ecc=0.700,
        inc_deg=50.638,
        raan_deg=91.603,
        aop_deg=94.344,
        ta_deg=2.344,
        max_step_s=300.0,
        period_hours=24.0,
    ),
    "elfo_12h_lnss": LunarOrbitSpec(
        name="elfo_12h_lnss",
        naif_id=-1003,
        epoch_iso="2027-01-01T00:00:00",
        epoch_gmat="01 Jan 2027 00:00:00.000",
        epoch_scale="TDB",
        a_km=6541.40,
        ecc=0.600,
        inc_deg=62.940,
        raan_deg=304.170,
        aop_deg=90.013,
        ta_deg=0.000,
        max_step_s=300.0,
        period_hours=12.0,
    ),
    "polar_6h": LunarOrbitSpec(
        name="polar_6h",
        naif_id=-1004,
        epoch_iso="2027-01-01T00:00:00",
        epoch_gmat="01 Jan 2027 00:00:00.000",
        epoch_scale="TDB",
        a_km=3870.00,
        ecc=0.000,
        inc_deg=89.986,
        raan_deg=34.191,
        aop_deg=67.166,
        ta_deg=7.026,
        max_step_s=120.0,
        period_hours=6.0,
    ),
}

# Gateway-class 9:2 L2 Southern NRHO (ballistic 36+ d DE440 state in LunaICRF @ 28 Dec 2026 TDB).
GATEWAY_NRHO_ORBIT = LunarOrbitSpec(
    name="nrho_9_2_gateway",
    naif_id=-1005,
    epoch_iso="2026-12-28T00:00:00",
    epoch_gmat="28 Dec 2026 00:00:00.000",
    epoch_scale="TDB",
    a_km=38200.0,
    ecc=0.915,
    inc_deg=90.0,
    raan_deg=0.0,
    aop_deg=90.0,
    ta_deg=0.0,
    max_step_s=300.0,
    period_hours=158.9,
    initial_state_mci_km_kms=(
        (10586.435900528635, 32483.523423059803, -31649.90116348296),
        (-0.013174114245, -0.128159549976, 0.282726209483),
    ),
)

ALL_LUNAR_ORBITS: dict[str, LunarOrbitSpec] = {
    **IIYAMA_GAO_ORBITS,
    GATEWAY_NRHO_ORBIT.name: GATEWAY_NRHO_ORBIT,
}


@dataclass(frozen=True)
class GmatPropagationConfig:
    """High-fidelity GMAT lunar propagation configuration."""

    duration_days: float = 36.0
    gravity_degree: int = 80
    gravity_order: int = 80
    potential_file: str = "../data/gravity/luna/grgm900c.cof"
    tide_model: str = "None"
    integrator: str = "PrinceDormand78"
    accuracy: float = 1e-13
    error_control: str = "RSSStep"
    min_step_s: float = 0.0
    max_step_s: float | None = None
    max_step_attempts: int = 50
    stop_tolerance: float = 1e-9
    spk_interp_order: int = 7
    write_report: bool = False


def orbit_initial_state_mci(
    orbit: LunarOrbitSpec,
    *,
    mu_m3s2: float = GRGM900C_MU_M3S2,
    kernel_dir: Path | str | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Convert an orbit specification into initial ``(et0, r_mci_m, v_mci_mps)``."""
    epoch_str = (
        orbit.epoch_iso
        if orbit.epoch_scale == "UTC"
        else f"{orbit.epoch_iso.replace('T', ' ')} TDB"
    )
    if orbit.initial_state_mci_km_kms is not None:
        r_km, v_kms = orbit.initial_state_mci_km_kms
        with spice_kernels(kernel_paths=kernel_dir):
            et0 = float(spiceypy.str2et(epoch_str))
        return (
            et0,
            np.asarray(r_km, dtype=np.float64) * 1_000.0,
            np.asarray(v_kms, dtype=np.float64) * 1_000.0,
        )

    r_pai, v_pai = keplerian_to_cartesian(
        a_m=orbit.a_km * 1_000.0,
        ecc=orbit.ecc,
        inc_rad=float(np.deg2rad(orbit.inc_deg)),
        raan_rad=float(np.deg2rad(orbit.raan_deg)),
        aop_rad=float(np.deg2rad(orbit.aop_deg)),
        ta_rad=float(np.deg2rad(orbit.ta_deg)),
        mu_m3s2=mu_m3s2,
    )
    with spice_kernels(kernel_paths=kernel_dir):
        et0 = float(spiceypy.str2et(epoch_str))
        r_mci, v_mci = transform_pai_to_mci_epoch(et0, r_pai, v_pai, pa_frame="MOON_PA")
    return et0, r_mci, v_mci


def build_gmat_lunar_script(
    orbit: LunarOrbitSpec,
    spk_path: Path | str,
    config: GmatPropagationConfig = GmatPropagationConfig(),
    *,
    kernel_dir: Path | str | None = None,
    report_path: Path | str | None = None,
) -> str:
    """Build a self-contained GMAT R2026a script for lunar truth propagation."""
    k_dir = (DEFAULT_KERNEL_DIR if kernel_dir is None else Path(kernel_dir)).resolve()
    de440_spk = k_dir / "de440s.bsp"
    pck = k_dir / "pck00011.tpc"
    luna_bpc = k_dir / "moon_pa_de440_200625.bpc"
    luna_fk = k_dir / "moon_de440_250416.tf"

    _, r_mci_m, v_mci_mps = orbit_initial_state_mci(orbit, kernel_dir=k_dir)
    r_km = r_mci_m / 1_000.0
    v_kms = v_mci_mps / 1_000.0

    spk_abs = Path(spk_path).resolve()
    date_fmt = "UTCGregorian" if orbit.epoch_scale == "UTC" else "TDBGregorian"
    max_step = orbit.max_step_s if config.max_step_s is None else config.max_step_s

    lines = [
        f"% Reproducible GMAT propagation script for {orbit.name} (Iiyama & Gao Table 1)",
        "",
        "%----------------------------------------",
        "%---------- Solar System & Lunar PA",
        "%----------------------------------------",
        "SolarSystem.EphemerisSource         = 'SPICE';",
        f"SolarSystem.SPKFilename             = '{de440_spk}';",
        f"SolarSystem.PCKFilename             = '{pck}';",
        "SolarSystem.UseTTForEphemeris       = false;",
        "SolarSystem.EphemerisUpdateInterval = 0.0;",
        "",
        f"Luna.PlanetarySpiceKernelName       = {{'{luna_bpc}'}};",
        f"Luna.FrameSpiceKernelName           = {{'{luna_fk}'}};",
        "Luna.RotationDataSource             = 'SPICE';",
        "Luna.SpiceFrameId                   = 'MOON_PA';",
        "",
        "%----------------------------------------",
        "%---------- Coordinate Systems",
        "%----------------------------------------",
        "Create CoordinateSystem LunaICRF;",
        "LunaICRF.Origin                     = Luna;",
        "LunaICRF.Axes                       = ICRF;",
        "",
        "Create CoordinateSystem LunaMJ2000Eq;",
        "LunaMJ2000Eq.Origin                 = Luna;",
        "LunaMJ2000Eq.Axes                   = MJ2000Eq;",
        "",
        "%----------------------------------------",
        "%---------- Spacecraft",
        "%----------------------------------------",
        "Create Spacecraft Sat;",
        f"Sat.DateFormat                      = {date_fmt};",
        f"Sat.Epoch                           = '{orbit.epoch_gmat}';",
        "Sat.CoordinateSystem                = LunaICRF;",
        "Sat.DisplayStateType                = Cartesian;",
        f"Sat.X                               = {r_km[0]:.16f};",
        f"Sat.Y                               = {r_km[1]:.16f};",
        f"Sat.Z                               = {r_km[2]:.16f};",
        f"Sat.VX                              = {v_kms[0]:.16f};",
        f"Sat.VY                              = {v_kms[1]:.16f};",
        f"Sat.VZ                              = {v_kms[2]:.16f};",
        f"Sat.NAIFId                          = {orbit.naif_id};",
        "Sat.NAIFIdReferenceFrame            = -9000001;",
        "",
        "%----------------------------------------",
        "%---------- Force Model & Propagator",
        "%----------------------------------------",
        "Create ForceModel LunarFM;",
        "LunarFM.CentralBody                 = Luna;",
        "LunarFM.PrimaryBodies               = {Luna};",
        "LunarFM.PointMasses                 = {Earth, Sun};",
        "LunarFM.Drag                        = None;",
        "LunarFM.SRP                         = Off;",
        "LunarFM.RelativisticCorrection      = Off;",
        f"LunarFM.ErrorControl                = '{config.error_control}';",
        f"LunarFM.GravityField.Luna.Degree    = {config.gravity_degree};",
        f"LunarFM.GravityField.Luna.Order     = {config.gravity_order};",
        f"LunarFM.GravityField.Luna.PotentialFile = '{config.potential_file}';",
        f"LunarFM.GravityField.Luna.TideModel = '{config.tide_model}';",
        "",
        "Create Propagator LunarProp;",
        f"LunarProp.Type                      = {config.integrator};",
        "LunarProp.FM                        = LunarFM;",
        "LunarProp.InitialStepSize           = 60;",
        f"LunarProp.Accuracy                  = {config.accuracy:.1e};",
        f"LunarProp.MinStep                   = {config.min_step_s};",
        f"LunarProp.MaxStep                   = {max_step};",
        f"LunarProp.MaxStepAttempts           = {config.max_step_attempts};",
        "LunarProp.StopIfAccuracyIsViolated  = true;",
        "",
        "%----------------------------------------",
        "%---------- Output Ephemeris SPK",
        "%----------------------------------------",
        "Create EphemerisFile SatSPK;",
        "SatSPK.Spacecraft                   = Sat;",
        f"SatSPK.Filename                     = '{spk_abs}';",
        "SatSPK.FileFormat                   = SPK;",
        "SatSPK.EpochFormat                  = UTCGregorian;",
        "SatSPK.InitialEpoch                 = InitialSpacecraftEpoch;",
        "SatSPK.FinalEpoch                   = FinalSpacecraftEpoch;",
        "SatSPK.StepSize                     = IntegratorSteps;",
        "SatSPK.Interpolator                 = Hermite;",
        f"SatSPK.InterpolationOrder           = {config.spk_interp_order};",
        "SatSPK.CoordinateSystem             = LunaMJ2000Eq;",
        "SatSPK.WriteEphemeris               = true;",
    ]

    if config.write_report or report_path is not None:
        if report_path is None:
            report_abs = spk_abs.with_suffix(".report.txt")
        else:
            report_abs = Path(report_path).resolve()
        lines.extend(
            [
                "",
                "Create ReportFile SatReport;",
                f"SatReport.Filename                  = '{report_abs}';",
                "SatReport.Precision                 = 16;",
                "SatReport.FixedWidth                = false;",
                "SatReport.Delimiter                 = ' ';",
                "SatReport.WriteHeaders              = true;",
                "SatReport.Add                       = {Sat.TDBModJulian, "
                "Sat.LunaICRF.X, Sat.LunaICRF.Y, Sat.LunaICRF.Z, "
                "Sat.LunaICRF.VX, Sat.LunaICRF.VY, Sat.LunaICRF.VZ};",
            ]
        )

    lines.extend(
        [
            "",
            "%----------------------------------------",
            "%---------- Mission Sequence",
            "%----------------------------------------",
            "BeginMissionSequence;",
            f"Propagate LunarProp(Sat) {{Sat.ElapsedDays = {config.duration_days:.6f}, "
            f"StopTolerance = {config.stop_tolerance:.1e}}};",
            "",
        ]
    )
    return "\n".join(lines)


def run_gmat_script(
    script_path: Path | str,
    *,
    gmat_console: Path | str = DEFAULT_GMAT_CONSOLE,
    log_path: Path | str | None = None,
    timeout_s: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    """Execute a GMAT script via ``GmatConsole`` and raise cleanly on any GMAT error."""
    console = Path(gmat_console)
    if not console.exists():
        raise FileNotFoundError(f"GmatConsole binary not found: {console}")

    script = Path(script_path).resolve()
    if not script.exists():
        raise FileNotFoundError(f"GMAT script not found: {script}")

    log = (script.with_suffix(".log") if log_path is None else Path(log_path)).resolve()
    log.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(console),
        "--run",
        str(script),
        "--exit",
        "--logfile",
        str(log),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )

    combined = f"{proc.stdout}\n{proc.stderr}"
    if log.exists():
        combined += "\n" + log.read_text(errors="ignore")

    has_error = "**** ERROR ****" in combined
    completed = "Mission run completed" in combined
    if proc.returncode != 0 or has_error or not completed:
        tail = "\n".join(combined.strip().splitlines()[-40:])
        raise RuntimeError(
            f"GMAT execution failed (returncode={proc.returncode}, "
            f"has_error={has_error}, completed={completed}) for {script}:\n{tail}"
        )
    return proc


def propagate_lunar_orbit(
    orbit: LunarOrbitSpec,
    *,
    config: GmatPropagationConfig = GmatPropagationConfig(),
    out_dir: Path | str = DEFAULT_GMAT_OUT_DIR,
    gmat_console: Path | str = DEFAULT_GMAT_CONSOLE,
    kernel_dir: Path | str | None = None,
    overwrite: bool = False,
) -> Path:
    """Write and run GMAT script for ``orbit`` and return path to generated SPK file."""
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    spk_path = target_dir / f"{orbit.name}.bsp"
    script_path = target_dir / f"{orbit.name}.script"
    log_path = target_dir / f"{orbit.name}.log"
    report_path = target_dir / f"{orbit.name}.report.txt" if config.write_report else None

    if spk_path.exists() and spk_path.stat().st_size > 0 and not overwrite:
        if not config.write_report or (report_path is not None and report_path.exists()):
            return spk_path

    if spk_path.exists():
        spk_path.unlink()
    if report_path is not None and report_path.exists():
        report_path.unlink()

    script_text = build_gmat_lunar_script(
        orbit=orbit,
        spk_path=spk_path,
        config=config,
        kernel_dir=kernel_dir,
        report_path=report_path,
    )
    script_path.write_text(script_text, encoding="utf-8")

    run_gmat_script(script_path, gmat_console=gmat_console, log_path=log_path)

    if not spk_path.exists() or spk_path.stat().st_size == 0:
        raise RuntimeError(f"GMAT completed without creating non-empty SPK at {spk_path}")
    return spk_path
