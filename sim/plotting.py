"""High-DPI publication figure generator for TrotroCool-48 M2 simulations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from CoolProp.CoolProp import HAPropsSI

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_PURPLE = "#CC79A7"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_BLACK = "#000000"
OI_GRAY = "#666666"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "svg.fonttype": "path",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    return [png_path, svg_path]


def plot_fig01_psychrometric(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Fig 01: Sea-level CoolProp psychrometric chart with Accra cases, comfort zones & evap failure."""
    _apply_style()
    psy = summary["f02_psychrometrics"]
    p_pa = psy["atm_pressure_kpa"] * 1000.0
    cases = psy["cases"]
    evap_fail = psy["evaporative_failure_cases"]

    fig, ax = plt.subplots(figsize=(9.2, 5.8), constrained_layout=True)

    t_grid = np.linspace(10.0, 42.0, 120)
    rh_levels = [20, 40, 55, 65, 75, 90, 100]
    # Place each RH label in a verified clear (T_db, W) lane away from markers/arrows
    rh_label_t = {
        20: 38.6,
        40: 38.6,
        55: 21.6,
        65: 29.2,
        75: 26.8,
        90: 23.0,
        100: 17.5,
    }
    for rh in rh_levels:
        w_curve = [
            HAPropsSI("W", "T", float(t) + 273.15, "P", p_pa, "R", rh / 100.0) * 1000.0
            for t in t_grid
        ]
        lw = 1.8 if rh == 100 else 0.9
        ls = "-" if rh in (55, 100) else ":"
        col = OI_BLACK if rh == 100 else OI_GRAY
        ax.plot(t_grid, w_curve, color=col, linewidth=lw, linestyle=ls, alpha=0.8)
        t_lbl = rh_label_t[rh]
        w_lbl = HAPropsSI("W", "T", t_lbl + 273.15, "P", p_pa, "R", rh / 100.0) * 1000.0
        if w_lbl < 30.5:
            ax.text(
                t_lbl,
                w_lbl + (0.45 if rh == 100 else 0.2),
                f"{rh}% RH",
                fontsize=7.3,
                color=OI_BLACK if rh == 100 else OI_GRAY,
                ha="left" if rh < 55 else "right",
                va="bottom",
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.8},
            )

    # Constant wet-bulb lines (20, 25, 30 C) labeled cleanly along right edge
    for twb in (20.0, 25.0, 30.0):
        t_wb_pts = np.linspace(twb, 41.0, 40)
        w_wb_pts = [
            HAPropsSI("W", "T", float(t) + 273.15, "P", p_pa, "Twb", twb + 273.15) * 1000.0
            for t in t_wb_pts
        ]
        ax.plot(t_wb_pts, w_wb_pts, color=OI_SKY, linewidth=0.75, linestyle="-.", alpha=0.65)
        t_wb_lbl = 38.4
        w_wb_lbl = HAPropsSI("W", "T", t_wb_lbl + 273.15, "P", p_pa, "Twb", twb + 273.15) * 1000.0
        ax.text(
            t_wb_lbl,
            w_wb_lbl + 0.35,
            f"Twb {twb:.0f}°C",
            fontsize=7.2,
            color=OI_BLUE,
            ha="left",
            va="bottom",
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0.6},
        )

    # Comfort polygons: Conventional still air vs TrotroCool-48 adaptive microclimate
    t_conv = [22.5, 25.5, 25.5, 22.5]
    w_conv = [8.0, 8.0, 11.2, 11.2]
    ax.fill(t_conv, w_conv, color=OI_SKY, alpha=0.25, label="Conventional Still Air (24°C/50%)")

    t_adap = [25.0, 28.0, 28.0, 25.0]
    w_adap = [10.0, 10.0, 13.8, 13.8]
    ax.fill(
        t_adap,
        w_adap,
        color=OI_GREEN,
        alpha=0.25,
        edgecolor=OI_GREEN,
        linewidth=1.3,
        label="TrotroCool-48 Adaptive Jet Zone (26.5°C/55% @ 1.0 m/s, SET ~22.7°C)",
    )

    # Plot Accra ambient cases & cooling states with non-overlapping offsets
    case_markers = [
        ("a1", "Case A1 (34°C/65%)", OI_ORANGE, "o", (10, -10), False),
        ("a2", "Case A2 (34°C/75%)", OI_VERMILION, "D", (10, -4), False),
        ("b", "Case B (32.5°C/78%)", OI_PURPLE, "^", (-112, -32), True),
        ("c", "Case C (36°C/70%)", OI_BLACK, "s", (-16, 14), False),
        ("d_harmattan", "Case D Harmattan", OI_GRAY, "v", (8, -8), False),
        ("cabin_adaptive", "Bulk Target (26.5°C/55%)", OI_GREEN, "*", (14, -26), True),
        ("evap_supply", "Evap Supply (13.5°C/92%)", OI_BLUE, "P", (10, -24), False),
    ]
    for cid, label, col, mk, offset, use_arrow in case_markers:
        c = cases[cid]
        ms = 110 if mk == "*" else 55
        ax.scatter(c["t_db_c"], c["w_g_kg"], color=col, marker=mk, s=ms, zorder=6, edgecolor="white")
        ax.annotate(
            f"{label}\n({c['t_db_c']:.1f}°C, {c['w_g_kg']:.1f} g/kg)",
            (c["t_db_c"], c["w_g_kg"]),
            textcoords="offset points",
            xytext=offset,
            fontsize=7.3,
            color=col,
            fontweight="bold" if cid in ("a1", "a2", "cabin_adaptive") else "normal",
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.7, "alpha": 0.75} if use_arrow else None,
            bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 0.6},
        )

    # DEC and IEC failed leaving states (placed cleanly left of saturation curve)
    for eid, lbl, mk, off in [
        ("dec_a2", "DEC A2 Fail (95% RH)", "X", (-132, 10)),
        ("iec_a2", "IEC A2 Fail (94% RH)", "X", (-132, -20)),
    ]:
        e = evap_fail[eid]
        ax.scatter(
            e["leaving_t_db_c"],
            e["leaving_w_g_kg"],
            color=OI_VERMILION,
            marker=mk,
            s=75,
            zorder=7,
        )
        ax.annotate(
            f"{lbl}\nHI={e['leaving_hi_c']:.1f}°C",
            (e["leaving_t_db_c"], e["leaving_w_g_kg"]),
            textcoords="offset points",
            xytext=off,
            fontsize=7.3,
            color=OI_VERMILION,
            arrowprops={"arrowstyle": "-", "color": OI_VERMILION, "lw": 0.75, "alpha": 0.8},
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.6},
        )

    # Process arrows: A2 -> Evap Supply (vapor compression dehumidification) & A2 -> DEC A2
    a2 = cases["a2"]
    sup = cases["evap_supply"]
    dec2 = evap_fail["dec_a2"]
    ax.annotate(
        "",
        xy=(sup["t_db_c"], sup["w_g_kg"]),
        xytext=(a2["t_db_c"], a2["w_g_kg"]),
        arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 1.6, "ls": "--"},
    )
    ax.annotate(
        "",
        xy=(dec2["leaving_t_db_c"], dec2["leaving_w_g_kg"]),
        xytext=(a2["t_db_c"], a2["w_g_kg"]),
        arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.4},
    )

    ax.set_xlim(10.0, 41.8)
    ax.set_ylim(0.0, 32.0)
    ax.set_xlabel("Dry-Bulb Temperature $T_{db}$ (°C)")
    ax.set_ylabel("Humidity Ratio $W$ (g/kg dry air)")
    ax.set_title("Accra Coastal Humid-Heat Psychrometric Chart (101.325 kPa, CoolProp HAPropsSI)")
    ax.legend(loc="upper left", frameon=True)
    return _save_fig(fig, out_dir, "fig01_psychrometric_chart")


def plot_fig02_heat_load(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Fig 02: Co-design heat-load waterfall (SKU-M A1) and multi-SKU breakdown."""
    _apply_style()
    thm = summary["f03_thermal_load"]["skus"]
    m_a1 = thm["sku_m_sprinter"]["cases"]["a1"]
    base = m_a1["baseline"]
    pe = m_a1["passive_plus_erv"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)

    # Panel A: Waterfall from Baseline to Passive+ERV
    b_kw = base["total_load_kw"]
    s_can = pe["canopy_savings_w"] / 1000.0
    s_glz = pe["glazing_savings_w"] / 1000.0
    s_wfe = pe["walls_savings_w"] / 1000.0
    s_erv = pe["erv_savings_w"] / 1000.0
    f_kw = pe["total_load_kw"]

    labels = ["Unmitigated\nBaseline", "PV Canopy +\n19mm Roof", "Ceramic\nIR Glazing", "Firewall +\nWall Trim", "60% ERV\nCore", "Net Design\nLoad"]
    bottoms = [0.0, b_kw - s_can, b_kw - s_can - s_glz, b_kw - s_can - s_glz - s_wfe, f_kw, 0.0]
    heights = [b_kw, s_can, s_glz, s_wfe, s_erv, f_kw]
    colors = [OI_VERMILION, OI_GREEN, OI_GREEN, OI_GREEN, OI_SKY, OI_BLUE]

    x = np.arange(len(labels))
    bars = ax1.bar(x, heights, bottom=bottoms, color=colors, width=0.62, edgecolor="white")
    for idx, bar in enumerate(bars):
        top = bottoms[idx] + heights[idx]
        txt = f"{heights[idx]:.2f} kW" if idx in (0, 5) else f"-{heights[idx]:.2f} kW"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            top + 0.25,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax1.axhline(m_a1["pod_capacity_nom_kw"], color=OI_BLACK, linestyle="--", linewidth=1.2, label="Pod Nom (7.0 kW)")
    ax1.axhline(m_a1["pod_capacity_boost_kw"], color=OI_PURPLE, linestyle=":", linewidth=1.3, label="Pod Boost (8.5 kW)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Thermal Load (kW)")
    ax1.set_ylim(0, 12.8)
    ax1.set_title(f"SKU-M Case A1 Load Waterfall (-{pe['reduction_pct']:.1f}% Reduction)")
    ax1.legend(loc="upper right")

    # Panel B: Multi-SKU stacked comparison (Baseline vs Passive+ERV for A1 & A2)
    configs = [
        ("sku_m_sprinter", "a1", "SKU-M A1\nBase", "baseline"),
        ("sku_m_sprinter", "a1", "SKU-M A1\nP+ERV", "passive_plus_erv"),
        ("sku_m_sprinter", "a2", "SKU-M A2\nBase", "baseline"),
        ("sku_m_sprinter", "a2", "SKU-M A2\nP+ERV", "passive_plus_erv"),
        ("sku_l_coaster", "a1", "SKU-L A1\nBase", "baseline"),
        ("sku_l_coaster", "a1", "SKU-L A1\nP+ERV", "passive_plus_erv"),
        ("sku_s_hiace", "a1", "SKU-S A1\nBase", "baseline"),
        ("sku_s_hiace", "a1", "SKU-S A1\nP+ERV", "passive_plus_erv"),
    ]
    comp_keys = [
        ("Metabolic", lambda d: (d["metabolic_sensible_w"] + d["metabolic_latent_w"]) / 1000.0, OI_ORANGE),
        ("Roof", lambda d: d["roof_w"] / 1000.0, OI_VERMILION),
        ("Glazing", lambda d: d["glazing_w"] / 1000.0, OI_PURPLE),
        ("Walls/Floor/Eng", lambda d: d["walls_floor_firewall_w"] / 1000.0, OI_GRAY),
        ("Ventilation", lambda d: d["ventilation_w"] / 1000.0, OI_BLUE),
    ]
    x2 = np.arange(len(configs))
    cum = np.zeros(len(configs))
    for cname, fn, col in comp_keys:
        vals = np.array([fn(thm[sk]["cases"][cid][cfg_k]) for sk, cid, _, cfg_k in configs])
        ax2.bar(x2, vals, bottom=cum, color=col, width=0.65, label=cname)
        cum += vals

    for idx, (_sk, _cid, _lbl, cfg_k) in enumerate(configs):
        if cfg_k == "passive_plus_erv":
            red = thm[_sk]["cases"][_cid][cfg_k]["reduction_pct"]
            ax2.text(x2[idx], cum[idx] + 0.25, f"-{red:.0f}%", ha="center", fontsize=8.0, fontweight="bold", color=OI_GREEN)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[2] for c in configs], fontsize=7.6)
    ax2.set_ylabel("Total Cooling Load (kW)")
    ax2.set_ylim(0, 16.5)
    ax2.set_title("Multi-SKU Component Load Breakdown (Cases A1 & A2)")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.5)
    return _save_fig(fig, out_dir, "fig02_heat_load_waterfall")


def plot_fig03_trade_study(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Fig 03: Cooling technology elimination proof and air-distribution topology trade."""
    _apply_style()
    trd = summary["f04_trade_study"]
    techs = trd["cooling_technologies"]
    dists = trd["air_distribution_topologies"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8), constrained_layout=True)

    # Panel A: Cooling tech 60-min system mass vs leaving Heat Index (or Electrical Power)
    for item in techs:
        col = OI_GREEN if item["verdict"] == "SELECTED" else OI_VERMILION
        mk = "*" if item["verdict"] == "SELECTED" else "X"
        sz = 180 if item["verdict"] == "SELECTED" else 85
        ax1.scatter(item["mass_60min_kg"], item["leaving_hi_c"], color=col, marker=mk, s=sz, zorder=6)
        short = item["id"].upper()
        dx, dy = (6, -10) if item["id"] != "iec" else (6, 4)
        if item["id"] == "trotrocool_48":
            short = "TrotroCool-48\n(SELECTED)"
            dx, dy = (-70, 14)
        elif item["id"] == "tec":
            short = f"TEC ({item['elec_power_7kw_kw']:.1f} kW_e)"
            dx, dy = (-42, 16)
        elif item["id"] == "pcm":
            short = f"PCM ({item['mass_60min_kg']:.0f} kg)"
            dx, dy = (-60, 10)
        ax1.annotate(short, (item["mass_60min_kg"], item["leaving_hi_c"]), textcoords="offset points", xytext=(dx, dy), fontsize=8.0, color=col, fontweight="bold" if item["verdict"] == "SELECTED" else "normal")

    ax1.axvline(150.0, color=OI_BLACK, linestyle="--", linewidth=1.1, label="Sprinter Roof Limit (150 kg)")
    ax1.axhline(32.0, color=OI_ORANGE, linestyle=":", linewidth=1.2, label="NOAA Extreme Caution HI (32°C)")
    ax1.set_xlabel("60-Min System Mass Penalty (kg)")
    ax1.set_ylabel("Supply Air Heat Index in Case A2 (°C)")
    ax1.set_xlim(0, 235)
    ax1.set_ylim(10, 50)
    ax1.set_title("F04 Cooling Technology Elimination (Mass vs Supply HI)")
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel B: Air Distribution Topologies (Mass, COP Penalty %, Cabin Joints, Cabin Drain Pans)
    names = ["Dual-Rail Cantrail\n+ Jets (SELECTED)", "Hydronic\nFan-Coil", "6-Pod\nPerimeter DX"]
    x = np.arange(len(dists))
    w = 0.25
    mass_vals = [d["mass_penalty_kg"] for d in dists]
    cop_pen = [d["cop_penalty_pct"] for d in dists]
    hazards = [d["cabin_refrigerant_joints"] + d["cabin_drain_pans"] for d in dists]

    b1 = ax2.bar(x - w, mass_vals, width=w, color=OI_BLUE, label="Cabin Dist. Mass (kg)")
    b2 = ax2.bar(x, cop_pen, width=w, color=OI_ORANGE, label="COP Penalty (%)")
    b3 = ax2.bar(x + w, hazards, width=w, color=OI_VERMILION, label="Cabin Joints + Drain Pans")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, f"{h:.0f}", ha="center", fontsize=8.0)

    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.2)
    ax2.set_ylabel("Magnitude (kg / % / Count)")
    ax2.set_ylim(0, 48)
    ax2.set_title("Air Distribution Topology Trade-Off")
    ax2.legend(loc="upper left", fontsize=8.0)
    return _save_fig(fig, out_dir, "fig03_trade_study_pareto")


def plot_fig04_transient(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Fig 04: 60-min transient cabin pull-down, RH/condensate, and CO2 response."""
    _apply_style()
    m_a1 = summary["f05_transient_cabin"]["skus"]["sku_m_sprinter"]["case_a1"]
    t_min = m_a1["time_min"]
    unc = m_a1["uncooled"]
    act = m_a1["active_no_passive"]
    tc = m_a1["trotrocool_48"]
    flt = m_a1.get("n_plus_1_fault")
    rec = m_a1.get("sealed_recirc")

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9.5, 9.2), sharex=True, constrained_layout=True)

    # Shade 20s door-stop windows every 5 min starting at 3 min
    for t_door in range(3, 60, 5):
        for ax in (ax1, ax2, ax3):
            ax.axvspan(t_door, t_door + 20.0 / 60.0, color=OI_GRAY, alpha=0.14)

    # Panel 1: Temperature & SET
    ax1.plot(t_min, unc["t_cabin_c"], color=OI_VERMILION, lw=1.8, label="Uncooled Baseline (Cracked Windows)")
    ax1.plot(t_min, act["t_cabin_c"], color=OI_ORANGE, lw=1.8, ls="--", label="Active 8.5 kW Only (No Passive/ERV)")
    ax1.plot(t_min, tc["t_cabin_c"], color=OI_BLUE, lw=2.0, label="TrotroCool-48 Bulk Air $T_{db}$")
    ax1.plot(t_min, tc["set_eff_c"], color=OI_GREEN, lw=2.0, ls="-.", label="TrotroCool-48 Effective SET (1.0 m/s Jets)")
    if flt is not None:
        ax1.plot(t_min, flt["t_cabin_c"], color=OI_PURPLE, lw=1.4, ls=":", label="N+1 Single-Circuit Fault @ 30 min")
    ax1.axhline(26.5, color=OI_BLUE, lw=0.8, ls=":")
    ax1.set_ylim(20.0, 65.0)
    ax1.set_ylabel("Temperature / SET (°C)")
    ax1.set_title("SKU-M Sprinter Case A1: 60-Min Hot-Soak Pull-Down, RH & CO₂ (Door Stops Shaded)")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True)

    # Panel 2: RH & Condensate Rate
    ax2.plot(t_min, unc["rh_pct"], color=OI_VERMILION, lw=1.5, ls="--", label="Uncooled RH (%)")
    ax2.plot(t_min, tc["rh_pct"], color=OI_BLUE, lw=2.0, label="TrotroCool-48 Cabin RH (%)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(t_min, tc["condensate_l_hr"], color=OI_GREEN, lw=1.8, label="Condensate Rate (L/hr)")
    ax2.set_ylabel("Relative Humidity (%)")
    ax2_r.set_ylabel("Condensate Rate (L/hr)", color=OI_GREEN)
    ax2.set_ylim(20, 80)
    ax2_r.set_ylim(0, 8.0)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.0, frameon=True)

    # Panel 3: CO2 concentration
    if rec is not None:
        ax3.plot(t_min, rec["co2_ppm"], color=OI_VERMILION, lw=1.8, ls="--", label="Sealed Recirculation (No ERV)")
    ax3.plot(t_min, tc["co2_ppm"], color=OI_BLUE, lw=2.0, label="TrotroCool-48 CO₂-Demand ERV")
    ax3.axhline(2000.0, color=OI_BLACK, lw=1.1, ls="--", label="EN 14750 Max (2,000 ppm)")
    ax3.axhline(1200.0, color=OI_GREEN, lw=1.0, ls=":", label="Purge Trigger (1,200 ppm)")
    ax3.set_xlabel("Time (minutes)")
    ax3.set_ylabel("Cabin CO₂ (ppm)")
    ax3.set_ylim(350, 5000 if rec is not None else 2500)
    ax3.legend(loc="upper right", fontsize=8.0, frameon=True)

    return _save_fig(fig, out_dir, "fig04_transient_pulldown_co2")


def plot_fig05_duct_airflow(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Fig 05: Dual-rail duct balancing, jet decay, SPAL blower match, and cabin acoustics."""
    _apply_style()
    dct = summary["f06_duct_airflow"]["skus"]
    m_dct = dct["sku_m_sprinter"]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(11.0, 8.2), constrained_layout=True)

    # Panel 1: Station head jet velocity & static pressure (Unbalanced vs Balanced)
    stations = np.arange(1, len(m_dct["balanced"]["head_jet_v_m_s"]) + 1)
    ax1.plot(stations, m_dct["unbalanced"]["head_jet_v_m_s"], "o--", color=OI_VERMILION, label=f"Unbalanced ({m_dct['unbalanced']['maldistribution_pct']:.1f}% maldist.)")
    ax1.plot(stations, m_dct["balanced"]["head_jet_v_m_s"], "s-", color=OI_BLUE, label=f"Balanced ({m_dct['balanced']['maldistribution_pct']:.2f}% maldist.)")
    ax1.axhspan(0.8, 1.2, color=OI_GREEN, alpha=0.18, label="ASHRAE 55 Jet Band (0.8-1.2 m/s)")
    ax1.set_xlabel("Nozzle Station Along Cantrail Rail")
    ax1.set_ylabel("Passenger Head/Chest Jet Speed (m/s)")
    ax1.set_ylim(0.6, 1.4)
    ax1.set_title("SKU-M Cantrail Balancing (7 Stations/Rail)")
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel 2: Abramovich/ASHRAE jet centerline decay
    dist = m_dct["jet_decay_profile"]["distance_m"]
    v_ctr = m_dct["jet_decay_profile"]["centerline_v_m_s"]
    ax2.plot(dist, v_ctr, color=OI_BLUE, lw=2.2, label="Centerline Jet Velocity $v(x)$")
    ax2.axhspan(0.8, 1.2, color=OI_GREEN, alpha=0.18, label="Comfort Target (0.8-1.2 m/s)")
    ax2.axvline(m_dct["throw_distance_m"], color=OI_ORANGE, ls="--", lw=1.4, label=f"Seated Head Slant ({m_dct['throw_distance_m']:.2f} m)")
    ax2.set_xlabel("Slant Distance from Nozzle (m)")
    ax2.set_ylabel("Centerline Velocity (m/s)")
    ax2.set_xlim(0.05, 1.50)
    ax2.set_ylim(0, 8.5)
    ax2.set_title("Abramovich / ASHRAE Jet Entrainment Decay")
    ax2.legend(loc="upper right", fontsize=7.8)

    # Panel 3: SPAL 006-B40-22 Fan Curve & System Resistance Intersection
    fc = m_dct["fan_curve"]
    ax3.plot(fc["flow_l_s"], fc["pwm_100_pa"], color=OI_BLACK, lw=1.8, label="SPAL 006-B40-22 (100% PWM)")
    ax3.plot(fc["flow_l_s"], fc["pwm_80_pa"], color=OI_BLUE, lw=1.6, ls="--", label="SPAL (80% PWM)")
    ax3.plot(fc["flow_l_s"], fc["pwm_60_pa"], color=OI_SKY, lw=1.4, ls=":", label="SPAL (60% PWM)")
    ax3.plot(fc["flow_l_s"], fc["system_pa"], color=OI_VERMILION, lw=2.0, label="Duct + Filter + Coil System Curve")
    ax3.scatter([m_dct["total_airflow_nom_l_s"]], [m_dct["dp_system_total_pa"]], color=OI_GREEN, s=80, zorder=7, label=f"Nom Op ({m_dct['total_airflow_nom_l_s']:.0f} L/s @ {m_dct['dp_system_total_pa']:.0f} Pa)")
    ax3.set_xlabel("Total System Airflow (L/s)")
    ax3.set_ylabel("Static Pressure (Pa)")
    ax3.set_xlim(0, 440)
    ax3.set_ylim(0, 720)
    ax3.set_title(f"Blower Curve Matching (PWM ~{m_dct['blower_pwm_nom_pct']:.0f}%)")
    ax3.legend(loc="upper right", fontsize=7.6)

    # Panel 4: Cabin Acoustic dBA across SKUs vs Accra Traffic Idle Baseline
    sku_keys = ["sku_s_hiace", "sku_m_sprinter", "sku_l_coaster"]
    sku_lbls = ["SKU-S\nHiAce", "SKU-M\nSprinter", "SKU-L\nCoaster"]
    spl_vals = [dct[k]["cabin_acoustic_dba"] for k in sku_keys]
    x4 = np.arange(len(sku_keys))
    bars4 = ax4.bar(x4, spl_vals, width=0.52, color=[OI_SKY, OI_BLUE, OI_GREEN], label="TrotroCool-48 Cabin HVAC")
    ax4.axhline(74.0, color=OI_VERMILION, lw=1.6, ls="--", label="Accra Diesel Idle / Traffic (74 dBA)")
    for b in bars4:
        ax4.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.8, f"{b.get_height():.1f} dBA", ha="center", fontsize=8.5, fontweight="bold")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(sku_lbls)
    ax4.set_ylabel("Sound Pressure Level (dBA)")
    ax4.set_ylim(0, 84)
    ax4.set_title("Sabine Cabin Acoustic Comfort vs Accra Idle Baseline")
    ax4.legend(loc="lower right", fontsize=8.0)

    return _save_fig(fig, out_dir, "fig05_duct_nozzle_airflow")


def plot_fig06_power_duty_cycle(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Fig 06: 14-hr Accra shift power balance, SoC trajectories, and 48V vs 12V I2R drop."""
    _apply_style()
    m_pwr = summary["f07_power_duty_cycle"]["skus"]["sku_m_sprinter"]
    sh = m_pwr["shift_14hr"]
    t_hr = sh["time_hr"]
    cab = m_pwr["cable_sizing"]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10.2, 9.5), constrained_layout=True)

    # Panel 1: 14-hr Power Stack
    ax1.plot(t_hr, [w / 1000.0 for w in sh["hvac_load_w"]], color=OI_VERMILION, lw=1.8, label="HVAC Draw (kW)")
    ax1.plot(t_hr, [w / 1000.0 for w in sh["tier1_alt_w"]], color=OI_BLUE, lw=1.6, label="Tier-1 48V Alternator (kW)")
    ax1.fill_between(t_hr, 0, [w / 1000.0 for w in sh["pv_clear_w"]], color=OI_ORANGE, alpha=0.35, label="Rooftop PV Canopy (kW)")
    ax1.axvspan(12.0, 13.0, color=OI_PURPLE, alpha=0.14, label="Noon Engine-OFF Jam (60 min)")
    ax1.set_xlim(6.0, 20.0)
    ax1.set_ylim(0.0, 4.7)
    ax1.set_ylabel("Power (kW)")
    ax1.set_title("SKU-M 14-Hr Accra Shift Power Stack (06:00–20:00)")
    ax1.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True)

    # Panel 2: Battery SoC across 4 scenarios
    ax2.plot(t_hr, sh["soc_tier1_pct"], color=OI_BLUE, lw=2.1, label=f"Tier-1 48V Alt Clear (End {m_pwr['tier1_end_soc_pct']:.0f}%)")
    ax2.plot(t_hr, sh["soc_overcast_tier1_pct"], color=OI_GREEN, lw=1.8, ls="-.", label=f"Overcast Monsoon Tier-1 (Min {m_pwr['overcast_monsoon_min_soc_pct']:.0f}%)")
    ax2.plot(t_hr, sh["soc_harmattan_tier1_pct"], color=OI_ORANGE, lw=1.8, ls="--", label=f"Harmattan Stress Tier-1 (Min {m_pwr['harmattan_stress_min_soc_pct']:.0f}%)")
    ax2.plot(t_hr, sh["soc_tier2_pct"], color=OI_VERMILION, lw=1.9, ls=":", label="Tier-2 Stock 12V DC-DC (Depletes)")
    ax2.axhline(15.0, color=OI_BLACK, lw=1.2, ls="--", label="15% SoC Floor (85% DoD Eco-Mode)")
    ax2.set_xlim(6.0, 20.0)
    ax2.set_ylim(5.0, 128.0)
    ax2.set_xlabel("Accra Shift Clock Time (hr)")
    ax2.set_ylabel("LiFePO4 SoC (%)")
    ax2.set_title("5.38 kWh EVE LF105 Battery SoC Across 4 Accra Operating Scenarios")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True)

    # Panel 3: Cable I2R Loss & Voltage Drop (48V vs 24V vs 12V on 25 mm2 @ 65 C)
    buses = ["48V Nominal\n(51.2V)", "24V Bus\n(24.0V)", "12V Stock\n(12.8V)"]
    i2r_w = [cab["p_i2r_48v_w"], cab["p_i2r_24v_w"], cab["p_i2r_12v_equiv_w"]]
    dv_pct = [cab["dv_48v_pct"], cab["dv_24v_pct"], cab["dv_12v_pct"]]
    x3 = np.arange(len(buses))
    w3 = 0.34
    b_p = ax3.bar(x3 - w3 / 2, i2r_w, width=w3, color=OI_BLUE, label="Cable I²R Loss (W)")
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    b_v = ax3_r.bar(x3 + w3 / 2, dv_pct, width=w3, color=OI_VERMILION, label="Voltage Drop (%)")
    for b in b_p:
        ax3.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 4.0, f"{b.get_height():.1f} W", ha="center", fontsize=8.2)
    for b in b_v:
        ax3_r.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.25, f"{b.get_height():.2f}%", ha="center", fontsize=8.2, color=OI_VERMILION)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(buses)
    ax3.set_ylabel("I²R Heat Loss (W)")
    ax3_r.set_ylabel("Voltage Drop (%)", color=OI_VERMILION)
    ax3.set_ylim(0, max(i2r_w) * 1.18)
    ax3_r.set_ylim(0, max(dv_pct) * 1.25)
    ax3.set_title(f"25 mm² SAE J1128 Cable Loss @ 65°C ({cab['i2r_reduction_factor']:.1f}× Lower I²R at 48V vs 12V)")
    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.0, frameon=True)

    return _save_fig(fig, out_dir, "fig06_power_duty_cycle_soc")


def plot_fig07_stripdown(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Fig 07: Strip-down / Trotro-Lite hardware sensitivity on 23-pax Sprinter Case A1."""
    _apply_style()
    sd = summary["stripdown_variants"]
    variants = sd["variants"]
    # Order from Passive baseline -> Lite -> No-Solar -> Full
    order = ["v0_passive_exhaust_only", "v2b_trotro_lite", "v2a_no_solar_safari", "v1_full_trotrocool_48"]
    by_id = {v["variant_id"]: v for v in variants}
    ordered = [by_id[vid] for vid in order if vid in by_id]

    labels = [v["short_label"] for v in ordered]
    x = np.arange(len(ordered))

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(11.8, 8.6), constrained_layout=True)

    # Panel A: Achieved 60-min Cabin T_db & Effective SET vs Ambient & Target
    t_vals = [v["achieved_t_60min_c"] for v in ordered]
    set_vals = [v["achieved_set_60min_c"] for v in ordered]
    w = 0.34
    b_t = ax1.bar(x - w / 2, t_vals, width=w, color=OI_VERMILION, label="60-min Cabin $T_{db}$ (°C)")
    b_s = ax1.bar(x + w / 2, set_vals, width=w, color=OI_BLUE, label="60-min Effective SET (°C)")
    ax1.axhline(34.0, color=OI_ORANGE, ls="--", lw=1.2, label="Accra Ambient (34.0°C)")
    ax1.axhline(25.0, color=OI_GREEN, ls=":", lw=1.4, label="Sweat-Free SET Ceiling (25.0°C)")
    for b in b_t:
        ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.6, f"{b.get_height():.1f}", ha="center", fontsize=8.0, fontweight="bold")
    for b in b_s:
        ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.6, f"{b.get_height():.1f}", ha="center", fontsize=8.0, fontweight="bold", color=OI_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Temperature / SET (°C)")
    ax1.set_ylim(0, 52.0)
    ax1.set_title("23-Pax Case A1 Thermal & Comfort Outcome")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.5, frameon=True)

    # Panel B: Case A1 Steady Load at Target vs Installed Pod Capacity
    load_vals = [v["steady_load_at_target_kw"] for v in ordered]
    cap_vals = [v["pod_capacity_nom_kw"] for v in ordered]
    b_l = ax2.bar(x - w / 2, load_vals, width=w, color=OI_ORANGE, label="Target Cooling Load (kW)")
    b_c = ax2.bar(x + w / 2, cap_vals, width=w, color=OI_GREEN, label="Installed Pod Nominal Cap (kW)")
    for b in b_l:
        ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.35, f"{b.get_height():.2f}", ha="center", fontsize=8.0, fontweight="bold")
    for b in b_c:
        ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.35, f"{b.get_height():.1f}", ha="center", fontsize=8.0, fontweight="bold", color=OI_GREEN)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Thermal Power (kW)")
    ax2.set_ylim(0, 21.5)
    ax2.set_title("23-Pax Case A1 Load vs Installed Capacity")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel C: System Mass (kg) & Engine-OFF Jam Endurance (min)
    mass_vals = [v["total_system_mass_kg"] for v in ordered]
    end_vals = [v["engine_off_jam_endurance_min"] for v in ordered]
    b_m = ax3.bar(x - w / 2, mass_vals, width=w, color=OI_GRAY, label="Total System Mass (kg)")
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    b_e = ax3_r.bar(x + w / 2, end_vals, width=w, color=OI_SKY, label="Engine-OFF Jam Endurance (min)")
    for b in b_m:
        ax3.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 2.5, f"{b.get_height():.0f} kg", ha="center", fontsize=8.0)
    for b in b_e:
        ax3_r.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 2.5, f"{b.get_height():.0f} m", ha="center", fontsize=8.0, color=OI_BLUE, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.0)
    ax3.set_ylabel("Total Hardware Mass (kg)")
    ax3_r.set_ylabel("Engine-OFF Jam Runtime (min)", color=OI_BLUE)
    ax3.set_ylim(0, 185.0)
    ax3_r.set_ylim(0, 175.0)
    ax3.set_title("Hardware Mass Penalty vs Engine-OFF Endurance")
    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.8, frameon=True)

    # Panel D: Ballpark Installed Cost (USD) & Comfort SET Gain vs V0
    usd_vals = [v["ballpark_usd"] for v in ordered]
    dset_vals = [-v["delta_set_vs_v0_c"] for v in ordered]  # positive = °C cooling relief vs V0
    w_d = 0.36
    b_u = ax4.bar(x - w_d / 2, usd_vals, width=w_d, color=OI_PURPLE, label="Ballpark Installed Cost (USD)")
    ax4_r = ax4.twinx()
    ax4_r.spines["top"].set_visible(False)
    b_d = ax4_r.bar(x + w_d / 2, dset_vals, width=w_d, color=OI_GREEN, label="SET Relief vs V0 (°C cooler)")
    for b in b_u:
        ax4.text(b.get_x() + b.get_width() / 2.0 - 0.02, b.get_height() + 140.0, f"${b.get_height():,.0f}", ha="center", fontsize=7.6, fontweight="bold")
    for b in b_d:
        val = b.get_height()
        lbl_txt = "0.0°C" if abs(val) < 0.05 else f"-{val:.1f}°C"
        ax4_r.text(b.get_x() + b.get_width() / 2.0 + 0.03, val + 0.45, lbl_txt, ha="center", fontsize=7.6, fontweight="bold", color=OI_GREEN)
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, fontsize=8.0)
    ax4.set_ylabel("Ballpark Hardware + Install (USD)")
    ax4_r.set_ylabel("SET Cooling Gain vs V0 (°C)", color=OI_GREEN)
    ax4.set_ylim(0, 8200.0)
    ax4_r.set_ylim(0, 22.0)
    ax4.set_title("Cost-to-Comfort Trade-Off (Sprinter Case A1)")
    l3, lb3 = ax4.get_legend_handles_labels()
    l4, lb4 = ax4_r.get_legend_handles_labels()
    ax4.legend(l3 + l4, lb3 + lb4, loc="upper left", fontsize=7.8, frameon=True)

    return _save_fig(fig, out_dir, "fig07_stripdown_comparison")


def generate_all_figures(summary: dict[str, Any], figures_dir: Path) -> list[str]:
    """Render all publication figures in both 300-DPI PNG and SVG formats."""
    paths: list[Path] = []
    paths.extend(plot_fig01_psychrometric(summary, figures_dir))
    paths.extend(plot_fig02_heat_load(summary, figures_dir))
    paths.extend(plot_fig03_trade_study(summary, figures_dir))
    paths.extend(plot_fig04_transient(summary, figures_dir))
    paths.extend(plot_fig05_duct_airflow(summary, figures_dir))
    paths.extend(plot_fig06_power_duty_cycle(summary, figures_dir))
    if "stripdown_variants" in summary:
        paths.extend(plot_fig07_stripdown(summary, figures_dir))
    return [str(p) for p in paths]
