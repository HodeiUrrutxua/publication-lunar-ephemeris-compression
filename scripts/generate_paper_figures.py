"""Generate publication-quality vector figures (PDF) for the IEEE TAES manuscript.

Reads verified experimental results from ``data/processed/lunanet/*.json`` and saves
crisp vector PDFs under ``paper/figures/`` (or ``figures/`` when ``paper/`` is absent,
overridable via ``--fig-dir``) plus 220-DPI PNG previews under
``data/processed/lunanet/paper_fig_previews/`` for visual QA.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import spiceypy

from ephem_comp.elements.equinoctial import cartesian_to_equinoctial
from ephem_comp.fitting.anomaly_modulated import EccentricCarrier
from ephem_comp.truth.gmat_runner import DEFAULT_GMAT_OUT_DIR, IIYAMA_GAO_ORBITS
from ephem_comp.truth.lunar_frames import GRGM900C_MU_M3S2, get_spk_coverage_et
from ephem_comp.truth.spice_loader import spice_kernels

# Publication styling calibrated for IEEEtran two-column (7.10 in) layout.
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#cccccc",
        "axes.linewidth": 0.75,
        "grid.linewidth": 0.55,
        "grid.alpha": 0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Colorblind-safe publication palette (Paul Tol / Okabe-Ito).
C_NAVY = "#004488"
C_TEAL = "#009988"
C_ORANGE = "#D55E00"
C_PURPLE = "#7B2CBF"
C_CRIMSON = "#B2182B"
C_OCHRE = "#CC9900"
C_SLATE = "#4D4D4D"
C_GRAY = "#8C8C8C"

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "lunanet"
FIG_DIR = ROOT / "paper" / "figures" if (ROOT / "paper").is_dir() else ROOT / "figures"
PREVIEW_DIR = DATA_DIR / "paper_fig_previews"


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", ls=":", color="#888888", alpha=0.38)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    rel_pdf = pdf_path.relative_to(ROOT) if pdf_path.is_relative_to(ROOT) else pdf_path
    print(f"Saved {rel_pdf} (+ PNG preview)")


def _make_fig1_architecture() -> None:
    """Fig. 1: Unified two-regime ephemeris design map in (N_orb, e) space."""
    fig, ax = plt.subplots(figsize=(7.10, 2.95))
    ax.set_xscale("log")
    ax.set_xlim(0.08, 120.0)
    ax.set_ylim(-0.05, 1.03)

    # Shaded dynamical domains.
    ax.add_patch(
        mpatches.Rectangle(
            (0.08, -0.05), 1.42, 0.27, facecolor="#EFE5F8", edgecolor="none", alpha=0.85, zorder=0
        )
    )
    ax.add_patch(
        mpatches.Rectangle(
            (0.08, 0.22), 1.42, 0.61, facecolor="#DCEAF7", edgecolor="none", alpha=0.88, zorder=0
        )
    )
    ax.add_patch(
        mpatches.Rectangle(
            (1.50, -0.05), 118.5, 0.27, facecolor="#E0F3F0", edgecolor="none", alpha=0.88, zorder=0
        )
    )
    ax.add_patch(
        mpatches.Rectangle(
            (1.50, 0.22), 118.5, 0.61, facecolor="#FCE8D5", edgecolor="none", alpha=0.85, zorder=0
        )
    )
    ax.add_patch(
        mpatches.Rectangle(
            (0.08, 0.83), 119.92, 0.20, facecolor="#F8D7DA", edgecolor="none", alpha=0.82, zorder=0
        )
    )

    ax.axvline(1.50, color=C_SLATE, ls="--", lw=1.1, zorder=2)
    ax.axhline(0.22, color=C_SLATE, ls=":", lw=0.95, zorder=2)
    ax.axhline(0.83, color=C_CRIMSON, ls="-.", lw=1.05, zorder=2)

    # Clean conceptual regime labels: bold header only, regular body text.
    ax.text(
        0.095,
        0.168,
        "Regime I (Sub-orbital, $e \\approx 0$)",
        fontsize=7.5,
        color="#4B1D7A",
        va="center",
        fontweight="bold",
    )
    ax.text(
        0.095,
        0.108,
        "Polynomial PA residuals",
        fontsize=7.4,
        color="#4B1D7A",
        va="center",
        fontweight="normal",
    )

    ax.text(
        0.095,
        0.465,
        "Regime I (Sub-orbital, eccentric)",
        fontsize=7.5,
        color="#002F5F",
        va="center",
        fontweight="bold",
    )
    ax.text(
        0.095,
        0.370,
        "Harmonic-augmented PA residuals\n(argument-of-latitude carrier)",
        fontsize=7.4,
        color="#002F5F",
        va="center",
        fontweight="normal",
    )

    ax.text(
        2.1,
        0.168,
        "Regime II (Multi-orbit, $e \\approx 0$)",
        fontsize=7.5,
        color="#005A50",
        va="center",
        fontweight="bold",
    )
    ax.text(
        2.1,
        0.108,
        "Equinoctial modulated Fourier (time carrier)",
        fontsize=7.4,
        color="#005A50",
        va="center",
        fontweight="normal",
    )

    ax.text(
        2.1,
        0.465,
        "Regime II (Multi-orbit, eccentric)",
        fontsize=7.5,
        color="#8F3C00",
        va="center",
        fontweight="bold",
    )
    ax.text(
        2.1,
        0.370,
        "Equinoctial modulated Fourier\n(eccentric-anomaly carrier)",
        fontsize=7.4,
        color="#8F3C00",
        va="center",
        fontweight="normal",
    )

    ax.text(
        11.0,
        0.955,
        "Three-Body CR3BP Regime ($e > 0.85$)",
        fontsize=7.4,
        color="#841220",
        va="center",
        fontweight="bold",
    )
    ax.text(
        11.0,
        0.890,
        "Non-Keplerian multi-rev boundary",
        fontsize=7.3,
        color="#841220",
        va="center",
        fontweight="normal",
    )

    # Operating points with explicit label positions to guarantee zero overlap.
    pts = [
        # (x, y, tx, ty, ha, label, color, marker)
        (1.0, 0.002, 0.86, 0.015, "right", "6 h Polar (6 h)", C_PURPLE, "s"),
        (28.0, 0.002, 34.0, 0.015, "left", "6 h Polar (7–15 d)", C_PURPLE, "D"),
        (0.50, 0.60, 0.50, 0.655, "center", "12 h LNSS (6 h)", C_NAVY, "o"),
        (0.25, 0.70, 0.25, 0.76, "center", "24 h LCNS (6 h)", C_ORANGE, "o"),
        (0.20, 0.692, 0.20, 0.615, "center", "30 h LCRNS (6 h)", C_TEAL, "o"),
        (10.0, 0.60, 12.2, 0.59, "left", "12 h LNSS (5–15 d)", C_NAVY, "^"),
        (5.0, 0.70, 4.3, 0.765, "center", "24 h LCNS (5 d)", C_ORANGE, "^"),
        (5.6, 0.692, 7.2, 0.715, "left", "30 h LCRNS (7–15 d)", C_TEAL, "^"),
        (0.15, 0.915, 0.19, 0.915, "left", "NRHO (12–24 h)", C_CRIMSON, "*"),
        (3.0, 0.915, 3.6, 0.915, "left", "NRHO (1–3 rev)", C_CRIMSON, "X"),
    ]
    for x, y, tx, ty, ha, lbl, col, mk in pts:
        ms = 8.2 if mk == "*" else 5.5
        ax.plot(x, y, marker=mk, color=col, ms=ms, mec="white", mew=0.6, zorder=5)
        ax.text(tx, ty, lbl, fontsize=6.9, color=col, ha=ha, va="center", fontweight="bold")

    ax.set_xlabel(
        "Arc span in orbital periods, $N_{\\mathrm{orb}} = T_{\\mathrm{arc}} / T_{\\mathrm{orb}}$"
    )
    ax.set_ylabel("Mean orbital eccentricity, $e$")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", axis="x", ls=":", color="#888888", alpha=0.35)
    _save_fig(fig, "fig1_two_regime_architecture")


def _make_fig2_sidereal_rcond(val_data: dict[str, Any]) -> None:
    """Fig. 2 (1x3): SVD rcond Pos. P95 & <=900-bit sweep + 27.32-d 4-8 h crossover."""
    exp1 = val_data["experiment_1_rcond_and_spread"]
    exp2 = val_data["experiment_2_sidereal_suite"]

    fig, (ax_p, ax_b, ax_d) = plt.subplots(1, 3, figsize=(7.10, 2.45), constrained_layout=True)

    elfo_meta = [
        ("elfo_12h_lnss", "12 h LNSS", C_NAVY, "o"),
        ("elfo_24h_lcns", "24 h LCNS", C_ORANGE, "s"),
        ("elfo_30h_lcrns", "30 h LCRNS", C_TEAL, "^"),
    ]

    for orb, lbl, col, mk in elfo_meta:
        r1 = exp1[orb]["one_orbit"]["rcond_sweeps"]["equal_p"]
        r27 = exp1[orb]["sidereal_27d"]["rcond_sweeps"]["equal_p"]
        ig27 = exp1[orb]["sidereal_27d"]["ig_baseline"]["quant_by_dx"]["0.01"]

        rc = [x["rcond"] for x in r27]
        p27 = [x["quant_by_dx"]["0.01"]["quant_pos_p95_m"] for x in r27]
        p1 = [x["quant_by_dx"]["0.01"]["quant_pos_p95_m"] for x in r1]

        ax_p.loglog(rc, p27, f"{mk}-", color=col, lw=1.55, ms=3.8, label=lbl)
        ax_p.loglog(rc, p1, f"{mk}--", color=col, lw=1.15, ms=3.0, alpha=0.78)
        ax_p.axhline(ig27["quant_pos_p95_m"], color=col, ls=":", lw=1.30, alpha=0.90)

        b_rows = exp1[orb]["sidereal_27d"]["rcond_sweeps"]["lnis_6h"]
        b01 = [x["quant_by_dx"]["0.01"]["ig_bits"] for x in b_rows]
        b02 = [x["quant_by_dx"]["0.02"]["ig_bits"] for x in b_rows]
        ax_b.semilogx(rc, b01, f"{mk}-", color=col, lw=1.45, ms=3.6, label=lbl)
        ax_b.semilogx(rc, b02, f"{mk}--", color=col, lw=1.20, ms=3.3, alpha=0.82)

    for ax in (ax_p, ax_b):
        ax.axvline(1e-5, color=C_SLATE, ls="-.", lw=1.0, alpha=0.80)
        _clean_ax(ax)

    ax_p.set_ylim(0.022, 22.0)
    ax_p.set_title("(a) Equal-$P$ Pos. P95 vs. $r_{\\mathrm{cond}}$", fontsize=8.0)
    ax_p.set_xlabel("SVD threshold $r_{\\mathrm{cond}}$", fontsize=7.6)
    ax_p.set_ylabel("PA Pos. P95 [m] ($\\Delta x=0.01$ m)", fontsize=7.5)
    ax_p.plot([], [], "-", color=C_SLATE, lw=1.5, label="27.3 d")
    ax_p.plot([], [], "--", color=C_SLATE, lw=1.15, label="1-orb")
    ax_p.plot([], [], ":", color=C_SLATE, lw=1.3, label="IG-Four")
    ax_p.legend(loc="upper left", ncol=2, frameon=True, fontsize=5.6, columnspacing=0.6)

    ax_b.axhline(900, color=C_CRIMSON, ls="--", lw=1.25, label="900 b LNIS")
    ax_b.plot([], [], "-", color=C_SLATE, lw=1.45, label="$\\Delta x=0.01$ m")
    ax_b.plot([], [], "--", color=C_SLATE, lw=1.20, label="$\\Delta x=0.02$ m")
    ax_b.text(
        1.4e-5,
        858,
        "Min.\n$10^{-5}$",
        fontsize=6.0,
        color=C_SLATE,
        ha="left",
        va="bottom",
    )
    ax_b.set_title("(b) Fixed Bits vs. $r_{\\mathrm{cond}}$ (LNIS 6 h)", fontsize=8.0)
    ax_b.set_xlabel("SVD threshold $r_{\\mathrm{cond}}$", fontsize=7.6)
    ax_b.set_ylabel("Fixed-length size [bits]", fontsize=7.5)
    ax_b.set_ylim(852, 995)
    ax_b.legend(loc="upper center", ncol=2, frameon=True, fontsize=5.55, columnspacing=0.6)

    durs = [240, 360, 480]
    all_meta = [
        ("polar_6h", "6 h Polar", C_PURPLE, "D"),
        ("elfo_12h_lnss", "12 h LNSS", C_NAVY, "o"),
        ("elfo_24h_lcns", "24 h LCNS", C_ORANGE, "s"),
        ("elfo_30h_lcrns", "30 h LCRNS", C_TEAL, "^"),
    ]
    for orb, lbl, col, mk in all_meta:
        ig_p = [
            exp2[orb][f"{d}min"]["ig_baseline"]["quant_by_dx"]["0.01"]["quant_pos_p95_m"]
            for d in durs
        ]
        oc_p = [
            exp2[orb][f"{d}min"]["oecart_variants"][0]["quant_by_dx"]["0.01"]["quant_pos_p95_m"]
            for d in durs
        ]
        ax_d.semilogy(durs, ig_p, f"{mk}--", color=col, lw=1.30, ms=3.6, alpha=0.84)
        ax_d.semilogy(durs, oc_p, f"{mk}-", color=col, lw=1.60, ms=4.0, label=lbl)

    ax_d.plot([], [], "-", color=C_SLATE, lw=1.60, label="OE+Cart-Four-u")
    ax_d.plot([], [], "--", color=C_SLATE, lw=1.30, label="IG-Cheb/Four")
    ax_d.set_ylim(0.025, 45.0)
    ax_d.set_title("(c) 27.3 d 4–8 h Crossover", fontsize=8.0)
    ax_d.set_xlabel("Arc duration [min]", fontsize=7.6)
    ax_d.set_xticks(durs)
    ax_d.set_ylabel("PA Pos. P95 [m] ($\\Delta x=0.01$ m)", fontsize=7.5)
    _clean_ax(ax_d)
    ax_d.legend(loc="upper left", ncol=2, frameon=True, fontsize=5.6, columnspacing=0.55)

    for ax in (ax_p, ax_b, ax_d):
        ax.tick_params(labelsize=6.8)

    _save_fig(fig, "fig2_shortarc_sidereal_rcond")


def _make_fig3_shortarc_tradeoff(val_data: dict[str, Any], ref_data: dict[str, Any]) -> None:
    """Fig. 3: 360-min accuracy vs bits (Pareto family + Cart-Mod-E PoC) and FLOPs + gains."""
    exp2 = val_data["experiment_2_sidereal_suite"]
    poc = ref_data["part_d_shortarc_cartesian_poc"]

    fig = plt.figure(figsize=(7.10, 3.00))
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.08, 0.92],
        wspace=0.23,
        left=0.078,
        right=0.988,
        top=0.89,
        bottom=0.165,
    )
    gs_l = gs[0].subgridspec(1, 2, width_ratios=[0.78, 0.22], wspace=0.055)
    ax_l1 = fig.add_subplot(gs_l[0])
    ax_l2 = fig.add_subplot(gs_l[1], sharey=ax_l1)
    ax_r = fig.add_subplot(gs[1])

    elfo_meta = [
        ("elfo_12h_lnss", "12 h LNSS", C_NAVY),
        ("elfo_24h_lcns", "24 h LCNS", C_ORANGE),
        ("elfo_30h_lcrns", "30 h LCRNS", C_TEAL),
    ]

    ax_l1.axvspan(820, 900, color="#E6F4EA", alpha=0.65, zorder=0)
    ax_l1.axvline(900, color=C_CRIMSON, ls="--", lw=1.25, zorder=1)
    ax_l1.text(903, 3.2, "900 b\nLNIS", color=C_CRIMSON, fontsize=6.5, ha="left", va="center")

    # Consistent dx = 0.02 m across all 27.32-d OE models; show full OE+Cart-Four-u Pareto family:
    # compact (LNIS 8h, diamond) -- max <=900 b (LNIS 6h, star) -- equal-P (circle)
    poc_bits: list[float] = []
    for orb, lbl, col in elfo_meta:
        blk = exp2[orb]["360min"]
        ig = blk["ig_baseline"]["quant_by_dx"]["0.02"]
        eqp = blk["oecart_variants"][0]["quant_by_dx"]["0.02"]
        ln6 = blk["oecart_variants"][1]["quant_by_dx"]["0.02"]
        ln8 = blk["oecart_variants"][2]["quant_by_dx"]["0.02"]
        p_mod = blk.get("cart_mod_e_no_oe") or next(
            r for r in poc[orb]["360min"] if "PureCart Mod-E" in r["scheme"]
        )
        poc_bits.append(float(p_mod["ig_bits"]))

        # Dashed Pareto connector linking LNIS-8h -> LNIS-6h -> eq-P
        ax_l1.semilogy(
            [ln8["ig_bits"], ln6["ig_bits"], eqp["ig_bits"]],
            [ln8["quant_pos_p95_m"], ln6["quant_pos_p95_m"], eqp["quant_pos_p95_m"]],
            "--",
            color=col,
            lw=0.95,
            alpha=0.55,
            zorder=2,
        )
        ax_l1.semilogy(
            ig["ig_bits"],
            ig["quant_pos_p95_m"],
            "s",
            color=col,
            ms=5.8,
            mec="black",
            mew=0.5,
            zorder=4,
        )
        ax_l1.semilogy(
            eqp["ig_bits"],
            eqp["quant_pos_p95_m"],
            "o",
            color=col,
            ms=5.4,
            mec="black",
            mew=0.5,
            zorder=4,
        )
        ax_l1.semilogy(
            ln6["ig_bits"],
            ln6["quant_pos_p95_m"],
            "*",
            color=col,
            ms=8.8,
            mec="black",
            mew=0.45,
            zorder=5,
        )
        ax_l1.semilogy(
            ln8["ig_bits"],
            ln8["quant_pos_p95_m"],
            "d",
            color=col,
            ms=4.8,
            mec="black",
            mew=0.45,
            zorder=4,
        )
        ax_l2.semilogy(
            p_mod["ig_bits"], p_mod["quant_pos_p95_m"], "x", color=col, ms=6.2, mew=1.6
        )
        ax_l1.annotate(
            "",
            xy=(ln6["ig_bits"], ln6["quant_pos_p95_m"]),
            xytext=(ig["ig_bits"], ig["quant_pos_p95_m"]),
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.05, "alpha": 0.85},
            zorder=3,
        )
        ax_l1.plot([], [], "o", color=col, ms=4.6, label=lbl)

    ax_l1.plot([], [], "s", color=C_SLATE, ms=4.8, label="IG-Four (max $\\leq 900$ b)")
    ax_l1.plot([], [], "*", color=C_SLATE, ms=6.8, label="OE+Cart-Four-u (LNIS 6 h, $\\leq 900$ b)")
    ax_l1.plot([], [], "d", color=C_SLATE, ms=4.5, label="OE+Cart-Four-u (LNIS 8 h, compact)")
    ax_l1.plot([], [], "o", color=C_SLATE, ms=4.8, label="OE+Cart-Four-u (eq-P)")
    ax_l1.plot([], [], "x", color=C_SLATE, ms=5.2, mew=1.4, label="Cart-Mod-E ($\\Delta x=0.5$ m)")

    ax_l1.set_xlim(822, 972)
    ax_l1.set_xticks([825, 850, 875, 900, 925, 950])
    poc_mid = int(round(0.5 * (min(poc_bits) + max(poc_bits)) / 5.0) * 5)
    ax_l2.set_xlim(min(poc_bits) - 35, max(poc_bits) + 35)
    ax_l2.set_xticks([poc_mid])
    ax_l1.set_ylim(0.05, 320.0)
    ax_l1.set_ylabel("Quantized PA Pos. P95 [m]")
    _clean_ax(ax_l1)
    _clean_ax(ax_l2)
    ax_l2.spines["left"].set_visible(False)
    ax_l2.tick_params(axis="y", which="both", left=False, labelleft=False)

    # Diagonal break marks on bottom spine between ax_l1 and ax_l2
    d_x, d_y = 0.022, 0.025
    ax_l1.plot(
        (1 - d_x, 1 + d_x),
        (-d_y, +d_y),
        transform=ax_l1.transAxes,
        color="k",
        clip_on=False,
        lw=0.9,
    )
    ax_l2.plot(
        (-d_x * 3.5, +d_x * 3.5),
        (-d_y, +d_y),
        transform=ax_l2.transAxes,
        color="k",
        clip_on=False,
        lw=0.9,
    )

    # Shared x-label and title centered across the broken-axis pair
    pos1 = ax_l1.get_position()
    pos2 = ax_l2.get_position()
    mid_x = 0.5 * (pos1.x0 + pos2.x1)
    fig.text(
        mid_x, 0.028, "Fixed-length message size [bits]", ha="center", va="bottom", fontsize=8.5
    )
    fig.text(
        mid_x,
        0.910,
        "(a) 360 min Accuracy–Bit Trade-Off (ELFOs)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
    )
    ax_l1.legend(
        loc="upper right",
        ncol=1,
        frameon=True,
        fontsize=5.75,
        borderpad=0.30,
        labelspacing=0.22,
    )

    x = np.arange(len(elfo_meta))
    w = 0.195
    ops_ig = [exp2[o]["360min"]["ig_baseline"]["eval_ops"] for o, _, _ in elfo_meta]
    ops_eq = [exp2[o]["360min"]["oecart_variants"][0]["eval_ops"] for o, _, _ in elfo_meta]
    ops_ln6 = [exp2[o]["360min"]["oecart_variants"][1]["eval_ops"] for o, _, _ in elfo_meta]
    ops_ln8 = [exp2[o]["360min"]["oecart_variants"][2]["eval_ops"] for o, _, _ in elfo_meta]
    ratios_eq = [
        exp2[o]["360min"]["ig_baseline"]["quant_by_dx"]["0.01"]["quant_pos_p95_m"]
        / exp2[o]["360min"]["oecart_variants"][0]["quant_by_dx"]["0.01"]["quant_pos_p95_m"]
        for o, _, _ in elfo_meta
    ]
    ratios_ln6 = [
        exp2[o]["360min"]["ig_baseline"]["quant_by_dx"]["0.02"]["quant_pos_p95_m"]
        / exp2[o]["360min"]["oecart_variants"][1]["quant_by_dx"]["0.02"]["quant_pos_p95_m"]
        for o, _, _ in elfo_meta
    ]

    b1 = ax_r.bar(
        x - 1.5 * w, ops_ig, width=w, color=C_GRAY, edgecolor="black", lw=0.5, label="IG-Four"
    )
    b2 = ax_r.bar(
        x - 0.5 * w,
        ops_eq,
        width=w,
        color=C_NAVY,
        edgecolor="black",
        lw=0.5,
        label="OE+Cart-Four-u (eq-P)",
    )
    b3 = ax_r.bar(
        x + 0.5 * w,
        ops_ln6,
        width=w,
        color=C_TEAL,
        edgecolor="black",
        lw=0.5,
        label="OE+Cart-Four-u (LNIS 6 h)",
    )
    b4 = ax_r.bar(
        x + 1.5 * w,
        ops_ln8,
        width=w,
        color="#88CCEE",
        edgecolor="black",
        lw=0.5,
        label="OE+Cart-Four-u (LNIS 8 h)",
    )

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax_r.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 4.5,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=5.8,
            )

    # Stacked color-coded badges showing BOTH <=900 b (teal) and eq-P (navy) P95 gains!
    for xi, r_ln, r_eq in zip(x, ratios_ln6, ratios_eq, strict=True):
        ax_r.text(
            xi,
            446,
            f"$\\leq 900$ b: $\\mathbf{{{r_ln:.1f}\\times}}$",
            ha="center",
            va="center",
            fontsize=6.4,
            color="#005A50",
            bbox={"boxstyle": "round,pad=0.20", "fc": "#E6F4EA", "ec": C_TEAL, "lw": 0.6},
        )
        ax_r.text(
            xi,
            398,
            f"eq-P: $\\mathbf{{{r_eq:.1f}\\times}}$",
            ha="center",
            va="center",
            fontsize=6.4,
            color=C_NAVY,
            bbox={"boxstyle": "round,pad=0.20", "fc": "#EEF5FC", "ec": C_NAVY, "lw": 0.6},
        )

    ax_r.set_xticks(x)
    ax_r.set_xticklabels([lbl for _, lbl, _ in elfo_meta])
    ax_r.set_ylim(0, 585)
    ax_r.set_ylabel("Receiver evaluation ops [FLOPs / epoch]")
    ax_r.set_title("(b) Receiver Complexity & P95 Gain (360 min)")
    _clean_ax(ax_r)
    ax_r.legend(loc="upper center", ncol=2, frameon=True, fontsize=6.1, columnspacing=0.9)

    _save_fig(fig, "fig3_shortarc_pareto_ops")


def _make_fig4_intermediate_and_ablations(lc_data: dict[str, Any]) -> None:
    """Fig. 4: 5-7 d intermediate-arc Pareto fronts + Nyquist conditioning wall."""
    pareto = lc_data["experiment1_intermediate_pareto"]
    ablat = lc_data["experiment2_ablations"]

    fig, axes = plt.subplots(2, 2, figsize=(7.10, 4.75), constrained_layout=True)

    scheme_styles = {
        "PW-IG (6h)": (C_SLATE, "s--", "PW-IG (6 h)"),
        "PW-IG (12h)": (C_GRAY, "d:", "PW-IG (12 h)"),
        "PW-CartCheb (6h)": (C_OCHRE, "v:", "PW-Cart-Cheb (6 h)"),
        "Eq-Four (0,0)": (C_CRIMSON, "^-.", "Eq-Four-t"),
        "Eq-Mod-Time (1,0)": (C_PURPLE, "o-", "Eq-Mod-t"),
        "Eq-Mod-E": (C_TEAL, "D-", "Eq-Mod-E"),
    }

    panel_specs = [
        (axes[0, 0], "polar_6h", 7.0, "(a) 6 h Polar (7-day arc)", (0.25, 2.2e4)),
        (axes[0, 1], "elfo_12h_lnss", 5.0, "(b) 12 h LNSS (5-day arc)", (0.6, 2.5e5)),
        (axes[1, 0], "elfo_30h_lcrns", 7.0, "(c) 30 h LCRNS (7-day arc)", (0.3, 1.2e5)),
    ]

    for ax, orb, days, title, ylim in panel_specs:
        rows = pareto[orb]
        by_s: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_s.setdefault(r["scheme"], []).append(r)

        for sch, (col, fmt, lbl) in scheme_styles.items():
            if sch not in by_s:
                continue
            pts = sorted(by_s[sch], key=lambda z: (z["ig_bits_per_arc"], z["quant_pos_p95_m"]))
            # Keep non-dominated Pareto points only (strictly decreasing P95 as bits grow)
            frontier: list[dict[str, Any]] = []
            best_y = float("inf")
            for pt in pts:
                if pt["quant_pos_p95_m"] < best_y:
                    frontier.append(pt)
                    best_y = pt["quant_pos_p95_m"]
            xs = [p["ig_bits_per_arc"] / days for p in frontier]
            ys = [p["quant_pos_p95_m"] for p in frontier]
            ax.semilogy(xs, ys, fmt, color=col, lw=1.45, ms=4.1, label=lbl)

        ax.set_ylim(*ylim)
        ax.axhline(40.0, color=C_CRIMSON, ls="--", lw=1.0, alpha=0.8)
        ax.text(
            ax.get_xlim()[1] * 0.96,
            48.0,
            "LNIS 40 m",
            fontsize=6.6,
            color=C_CRIMSON,
            ha="right",
            va="bottom",
        )
        ax.set_title(title)
        ax.set_xlabel("Bit rate [bits / day] (Fixed layout)")
        ax.set_ylabel("Quantized PA Pos. P95 [m]")
        _clean_ax(ax)

    axes[0, 0].legend(loc="upper right", ncol=2, frameon=True, fontsize=6.15)

    ax_n = axes[1, 1]
    nyq = ablat["nyquist_sweep"]
    by_norb: dict[float, list[dict[str, Any]]] = {}
    for row in nyq:
        by_norb.setdefault(float(row["n_orbits"]), []).append(row)

    norb_colors = [C_CRIMSON, C_ORANGE, C_NAVY, C_TEAL, C_PURPLE]
    for (norb, grp), col in zip(sorted(by_norb.items()), norb_colors, strict=False):
        grp_s = sorted(grp, key=lambda z: z["ratio_mA_per_orbit"])
        xs = [g["ratio_mA_per_orbit"] for g in grp_s]
        ys = [g["max_cond"] for g in grp_s]
        ax_n.semilogy(
            xs, ys, "o-", color=col, lw=1.45, ms=4.0, label=f"$N_{{\\mathrm{{orb}}}}={norb:g}$"
        )

    ax_n.axvspan(0.0, 0.45, color="#E6F4EA", alpha=0.55, zorder=0)
    ax_n.axvline(0.45, color="#005A50", ls=":", lw=1.05)
    ax_n.axvline(1.0, color=C_CRIMSON, ls="--", lw=1.20)
    ax_n.text(
        0.22,
        4e14,
        "Empirical\nsafe margin",
        fontsize=6.7,
        color="#005A50",
        ha="center",
        fontweight="bold",
    )
    ax_n.text(
        1.03,
        1.2e8,
        "Overlap cliff\n($m_A/N_{\\mathrm{orb}}\\approx 1$)",
        fontsize=6.7,
        color=C_CRIMSON,
        ha="left",
        va="center",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
    )
    ax_n.set_xlim(-0.03, 1.58)
    ax_n.set_ylim(1.0, 2e18)
    ax_n.set_title("(d) Conditioning vs. $m_A / N_{\\mathrm{orb}}$")
    ax_n.set_xlabel("Modulation-to-orbit ratio, $m_A / N_{\\mathrm{orb}}$")
    ax_n.set_ylabel("Design matrix $\\max\\,\\kappa(A)$")
    _clean_ax(ax_n)
    ax_n.legend(loc="lower right", ncol=2, frameon=True, fontsize=6.4)

    _save_fig(fig, "fig4_intermediate_pareto_ablations")


def _make_fig5_multiweek_and_extrapolation(
    lc_data: dict[str, Any], ref_data: dict[str, Any]
) -> None:
    """Fig. 5: Homogeneous multi-week coding & 4-orbit ensemble extrapolation resilience."""
    del ref_data  # All data now comes directly from unified lc_data
    mw = lc_data["experiment3_multiweek_coding"]
    ext = lc_data["experiment4_extrapolation"]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.10, 3.05), constrained_layout=True)

    keys = [
        ("polar_6h", "6 h Polar\n(4×7 d)"),
        ("polar_6h_14x2d", "6 h Polar\n(14×2 d)"),
        ("elfo_12h_lnss", "12 h LNSS\n(5×5 d)"),
        ("elfo_30h_lcrns", "30 h LCRNS\n(4×7 d)"),
    ]
    x = np.arange(len(keys))
    w = 0.145
    series = [
        ("pw_ig_6h", "PW-IG (6 h, Fixed)", C_GRAY),
        ("pw_ig_lnis_fixed", "PW-IG (LNIS, Fixed)", C_OCHRE),
        ("eqmod_fixed_ig", "Eq-Mod (Fixed)", C_NAVY),
        ("eqmod_fixed_offset", "Eq-Mod (Offset)", C_TEAL),
        ("eqmod_column_rice", "Eq-Mod (Col. Rice)", C_ORANGE),
        ("eqmod_adaptive_pred_rice", "Eq-Mod (Pred.+Rice)", C_PURPLE),
    ]
    for idx, (skey, slbl, scol) in enumerate(series):
        vals = [mw[k]["bits_per_day"][skey] for k, _ in keys]
        ax_l.bar(
            x + (idx - 2.5) * w, vals, width=w, color=scol, edgecolor="black", lw=0.4, label=slbl
        )

    # Annotate strictly homogeneous Fixed-vs-Fixed ratio against PW-IG 6h
    for i, (k, _) in enumerate(keys):
        red_fix = mw[k]["homogeneous_ratios"]["fixed_vs_pw_ig_6h_fixed"]
        top = mw[k]["bits_per_day"]["pw_ig_6h"]
        ax_l.text(
            i,
            top + 105,
            f"${red_fix:.1f}\\times$",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=C_NAVY,
        )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([lbl for _, lbl in keys], fontsize=7.1)
    ax_l.set_ylim(0, 5450)
    ax_l.set_ylabel("Average bit rate [bits / day]")
    ax_l.set_title("(a) 25–28 d Multi-Week Compression")
    _clean_ax(ax_l)
    ax_l.legend(loc="upper center", ncol=2, frameon=True, fontsize=5.85)

    # Panel (b): 10-phase ensemble median PA pos. error across ALL 4 orbits (Table III/IV)
    orb_ext_specs = [
        ("polar_6h", "6 h Polar", C_PURPLE, "D"),
        ("elfo_12h_lnss", "12 h LNSS", C_NAVY, "o"),
        ("elfo_24h_lcns", "24 h LCNS", C_ORANGE, "s"),
        ("elfo_30h_lcrns", "30 h LCRNS", C_TEAL, "^"),
    ]
    for orb, lbl, col, mk in orb_ext_specs:
        d_orb = ext[orb]
        off_h = np.array(d_orb["offsets_min"], dtype=float) / 60.0
        ig_med = np.array(
            [v if v is not None else np.nan for v in d_orb["ig_6h_med_m"]], dtype=float
        )
        eq_med = np.array(
            [v if v is not None else np.nan for v in d_orb["eq_mod_med_m"]], dtype=float
        )
        ax_r.loglog(off_h, ig_med, f"{mk}--", color=col, lw=1.15, ms=3.5, alpha=0.68)
        ax_r.loglog(off_h, eq_med, f"{mk}-", color=col, lw=1.65, ms=4.2, label=lbl)

    ax_r.plot([], [], "-", color=C_SLATE, lw=1.65, label="Eq-Mod (5–7 d)")
    ax_r.plot([], [], "--", color=C_SLATE, lw=1.15, label="IG-Cheb/Four (6 h)")
    ax_r.axhline(40.0, color=C_CRIMSON, ls=":", lw=1.1, alpha=0.88)
    ax_r.text(
        22.5,
        14.0,
        "LNIS 40 m",
        fontsize=6.5,
        color=C_CRIMSON,
        ha="right",
        va="top",
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85},
    )
    ax_r.set_xlabel("Time past arc end [hours]")
    ax_r.set_ylabel("Median out-of-arc PA Pos. Error [m]")
    ax_r.set_ylim(0.1, 1e14)
    ax_r.set_title("(b) Missed-Update Extrapolation (10-Phase Med.)")
    _clean_ax(ax_r)
    ax_r.legend(loc="upper left", ncol=2, frameon=True, fontsize=5.85, columnspacing=0.7)

    _save_fig(fig, "fig5_multiweek_and_extrapolation")


def _make_fig6_nrho_boundary(ref_data: dict[str, Any]) -> None:
    """Fig. 6: Gateway 9:2 L2 Southern NRHO short-arc & multi-revolution boundary."""
    nrho = ref_data["part_c_gateway_nrho"]
    short = nrho["short_arcs"]
    multi = nrho["multi_rev"]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.10, 2.85), constrained_layout=True)

    durs_h = [6, 12, 24]
    dur_keys = ["360min", "720min", "1440min"]

    def _pick(rows: list[dict[str, Any]], substr: str) -> float:
        return float(next(r["quant_pos_p95_m"] for r in rows if substr in r["scheme"]))

    ig_vals = [_pick(short[k], "IG (oe_cheby_fourier") for k in dur_keys]
    pc_vals = [_pick(short[k], "PureCart Cheb") for k in dur_keys]
    oc_vals = [_pick(short[k], "OE+Cart-Four-u (p=7") for k in dur_keys]

    ax_l.semilogy(
        durs_h, pc_vals, "v:", color=C_OCHRE, lw=1.4, ms=4.8, label="Cart-Cheb ($p=18$)"
    )
    ax_l.semilogy(
        durs_h, ig_vals, "s--", color=C_SLATE, lw=1.5, ms=4.8, label="IG-Four ($p=13$)"
    )
    ax_l.semilogy(
        durs_h, oc_vals, "o-", color=C_NAVY, lw=1.8, ms=5.0, label="OE+Cart-Four-u ($p=7, P=48$)"
    )

    ax_l.annotate(
        "10.7× lower\n(34.6 vs 371 m)",
        xy=(23.8, oc_vals[2] * 0.85),
        xytext=(15.2, 0.28),
        fontsize=6.9,
        color=C_NAVY,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 0.95},
    )
    ax_l.set_xticks(durs_h)
    ax_l.set_xlabel("Short-arc duration [hours]")
    ax_l.set_ylabel("Quantized PA Pos. P95 [m]")
    ax_l.set_title("(a) NRHO Short Arcs (6–24 h)")
    _clean_ax(ax_l)
    ax_l.legend(loc="upper left", frameon=True, fontsize=6.4)

    rev_keys = [
        ("1rev_6.5d", "1 rev\n(6.5 d)"),
        ("2rev_13d", "2 rev\n(13.0 d)"),
        ("3rev_19.5d", "3 rev\n(19.5 d)"),
    ]
    x = np.arange(len(rev_keys))
    w = 0.25

    pw_ig_m = [_pick(multi[k], "PW-IG (12h)") for k, _ in rev_keys]
    eq_t_m = [_pick(multi[k], "Eq-Mod-Time") for k, _ in rev_keys]
    eq_e_m = [_pick(multi[k], "Eq-Mod-E") for k, _ in rev_keys]

    ax_r.bar(
        x - w, pw_ig_m, width=w, color=C_TEAL, edgecolor="black", lw=0.45, label="PW-IG (12 h)"
    )
    ax_r.bar(
        x, eq_t_m, width=w, color=C_PURPLE, edgecolor="black", lw=0.45, label="Eq-Mod-t (global)"
    )
    ax_r.bar(
        x + w,
        eq_e_m,
        width=w,
        color=C_CRIMSON,
        edgecolor="black",
        lw=0.45,
        label="Eq-Mod-E (global)",
    )

    ax_r.set_yscale("log")
    ax_r.set_ylim(1.0, 8e6)
    ax_r.axhline(40.0, color=C_SLATE, ls="--", lw=1.05, alpha=0.85)
    ax_r.text(
        -0.42,
        62.0,
        "LNIS 40 m",
        fontsize=6.6,
        color=C_SLATE,
        ha="left",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.90},
    )
    ax_r.set_xticks(x)
    ax_r.set_xticklabels([lbl for _, lbl in rev_keys])
    ax_r.set_ylabel("Quantized PA Pos. P95 [m]")
    ax_r.set_title("(b) NRHO Multi-Revolution Boundary")
    _clean_ax(ax_r)
    ax_r.legend(loc="upper left", frameon=True, fontsize=6.4)

    _save_fig(fig, "fig6_gateway_nrho_boundary")


def _sample_eq_da_7d(
    orb_name: str, days: float = 7.0
) -> tuple[np.ndarray, np.ndarray, EccentricCarrier]:
    """Sample 7-day semi-major axis residual delta-a(t) [m] and mean carrier from GMAT SPK."""
    orb = IIYAMA_GAO_ORBITS[orb_name]
    spk_path = DEFAULT_GMAT_OUT_DIR / f"{orb.name}.bsp"
    n_pts = int(days * 1_440) + 1
    with spice_kernels(extra_kernels=[spk_path]):
        t0, _ = get_spk_coverage_et(spk_path, orb.naif_id)
        ts = t0 + np.linspace(0.0, days * 86_400.0, n_pts)
        states = np.empty((n_pts, 6), dtype=np.float64)
        target = str(int(orb.naif_id))
        for i, et in enumerate(ts):
            st, _ = spiceypy.spkezr(target, float(et), "J2000", "NONE", "MOON")
            states[i] = st
    r_mci = states[:, :3] * 1_000.0
    v_mci = states[:, 3:6] * 1_000.0
    eq = cartesian_to_equinoctial(r_mci, v_mci, GRGM900C_MU_M3S2)
    t_mid = 0.5 * (ts[0] + ts[-1])
    dt = ts - t_mid
    # Linear secular detrending of semi-major axis a(t)
    a_arr = eq[:, 0]
    slope_a, intercept_a = np.polyfit(dt, a_arr, 1)
    da_m = a_arr - (intercept_a + slope_a * dt)

    # Mean carrier parameters from linear secular equinoctial reference
    p1_0 = float(np.mean(eq[:, 1]))
    p2_0 = float(np.mean(eq[:, 2]))
    lam_unwrapped = np.unwrap(eq[:, 5])
    n_bar, lam0_bar = np.polyfit(dt, lam_unwrapped, 1)
    carrier = EccentricCarrier(
        e_bar=math.hypot(p1_0, p2_0),
        pomega_bar_rad=math.atan2(p1_0, p2_0),
        lam0_bar_rad=float(lam0_bar),
        n_bar_rad_s=float(n_bar),
    )
    return ts, da_m, carrier


def _hann_amplitude_spectrum(
    x: np.ndarray, y: np.ndarray, period_x: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute single-sided Hann-windowed FFT amplitude vs harmonic order k = freq * period_x."""
    n = len(y)
    win = np.hanning(n)
    yw = (y - np.mean(y)) * win
    amp = 2.0 * np.abs(np.fft.rfft(yw)) / np.sum(win)
    dx = float(x[1] - x[0])
    freqs = np.fft.rfftfreq(n, d=dx)
    k_order = freqs * period_x
    return k_order, amp


def _make_fig_spectrum() -> None:
    """Real 7-day GMAT semi-major axis residual spectra illustrating Regime II carriers."""
    ts_p, da_p, car_p = _sample_eq_da_7d("polar_6h", days=7.0)
    ts_e, da_e, car_e = _sample_eq_da_7d("elfo_30h_lcrns", days=7.0)

    t_orb_p = 2.0 * math.pi / car_p.n_bar_rad_s
    t_orb_e = 2.0 * math.pi / car_e.n_bar_rad_s

    k_p, amp_p = _hann_amplitude_spectrum(ts_p, da_p, t_orb_p)
    k_et, amp_et = _hann_amplitude_spectrum(ts_e, da_e, t_orb_e)

    # Resample 30 h ELFO delta-a onto uniform mean eccentric anomaly E_bar grid
    t_mid_e = 0.5 * (ts_e[0] + ts_e[-1])
    e_anom = car_e.evaluate_anomaly(ts_e, t_mid_e)
    e_unif = np.linspace(float(e_anom[0]), float(e_anom[-1]), len(ts_e))
    da_e_unif = np.interp(e_unif, e_anom, da_e)
    k_ee, amp_ee = _hann_amplitude_spectrum(e_unif, da_e_unif, 2.0 * math.pi)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.10, 2.55), constrained_layout=True)

    # Panel (a): 6 h Polar narrow-band time spectrum
    mask_p = (k_p >= 0.0) & (k_p <= 10.5)
    ax_l.semilogy(k_p[mask_p], np.maximum(amp_p[mask_p], 1e-3), color=C_PURPLE, lw=1.05)
    # Highlight sideband width around k=2 for m_A=2 on N_orb=28
    ax_l.axvspan(2.0 - 0.12, 2.0 + 0.12, color="#E6F4EA", alpha=0.85, zorder=0)
    ax_l.annotate(
        "Narrow orbital\nlines ($k\\bar{n} \\pm 2\\omega_{\\mathrm{M}}$)",
        xy=(2.05, 7.5e2),
        xytext=(4.0, 3.0e3),
        fontsize=6.8,
        color=C_PURPLE,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_PURPLE, "lw": 0.85},
    )
    ax_l.set_xlim(0.0, 10.5)
    ax_l.set_ylim(1e-2, 2e4)
    ax_l.set_xlabel("Normalized frequency, $\\omega / \\bar{n}$ [cycles / orbit]")
    ax_l.set_ylabel("Residual $\\delta a$ amplitude [m]")
    ax_l.set_title("(a) 6 h Polar ($e \\approx 0$, 7 d): Time Spectrum")
    _clean_ax(ax_l)

    # Panel (b): 30 h LCRNS (e=0.692) time vs eccentric anomaly E_bar spectrum
    mask_e = (k_et >= 0.0) & (k_et <= 24.5)
    mask_ee = (k_ee >= 0.0) & (k_ee <= 24.5)
    ax_r.semilogy(
        k_et[mask_e],
        np.maximum(amp_et[mask_e], 1e-3),
        color=C_ORANGE,
        lw=0.95,
        alpha=0.82,
        label="Uniform time $t$ (mean anomaly $\\bar{M}$)",
    )
    ax_r.semilogy(
        k_ee[mask_ee],
        np.maximum(amp_ee[mask_ee], 1e-3),
        color=C_TEAL,
        lw=1.25,
        label="Eccentric anomaly $\\bar{E}(t)$",
    )
    ax_r.annotate(
        "$\\sim 2$ orders faster\ndecay in $\\bar{E}(t)$",
        xy=(18.5, 0.55),
        xytext=(6.2, 0.045),
        fontsize=6.8,
        color=C_TEAL,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 0.9},
    )
    ax_r.set_xlim(0.0, 24.5)
    ax_r.set_ylim(1e-2, 2e4)
    ax_r.set_xlabel("Harmonic order, $k$ [cycles / orbit]")
    ax_r.set_ylabel("Residual $\\delta a$ amplitude [m]")
    ax_r.set_title("(b) 30 h LCRNS ($e=0.692$, 7 d): $t$ vs. $\\bar{E}(t)$")
    _clean_ax(ax_r)
    ax_r.legend(loc="upper right", frameon=True, fontsize=6.4)

    _save_fig(fig, "fig_spectrum_carriers")


def main() -> None:
    global FIG_DIR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=FIG_DIR,
        help="Destination directory for vector PDF figures.",
    )
    args = parser.parse_args()
    FIG_DIR = args.fig_dir.resolve()

    lc_data = json.loads((DATA_DIR / "lunanet_comparison.json").read_text(encoding="utf-8"))
    ref_data = json.loads((DATA_DIR / "refinements_nrho_shortarc.json").read_text(encoding="utf-8"))
    val_data = json.loads(
        (DATA_DIR / "shortarc_sidereal_rcond_validation.json").read_text(encoding="utf-8")
    )

    _make_fig1_architecture()
    _make_fig_spectrum()
    _make_fig2_sidereal_rcond(val_data)
    _make_fig3_shortarc_tradeoff(val_data, ref_data)
    _make_fig4_intermediate_and_ablations(lc_data)
    _make_fig5_multiweek_and_extrapolation(lc_data, ref_data)
    _make_fig6_nrho_boundary(ref_data)


if __name__ == "__main__":
    main()
