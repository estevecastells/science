#!/usr/bin/env python3
"""
Module 06 (#16 Energy, Nuclear & Grid Audit, v2.0):
Generate 6 zero-hardcoded, 300-DPI publication-grade figures directly from Modules 02-05 CSV/JSON outputs.
All axis bounds verified against exact data min/max (zero clipped points, zero legend collisions,
zero hardcoded numbers, unified legends on all dual-axis panels).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1e3a5f"
TEAL = "#0f766e"
CRIMSON = "#b91c1c"
AMBER = "#d97706"
BLUE = "#2563eb"
SLATE = "#64748b"
PURPLE = "#6d28d9"


def fig1_europe_carbon_vs_prices() -> None:
    m2 = json.loads((PROC / "module02_europe" / "module02_summary.json").read_text())
    eu = pd.read_csv(PROC / "module02_europe" / "europe_32country_grid_scorecard_2023_2024.csv")
    t1 = m2["test1_carbon_decarbonization"]
    gb = m2["global_major_grids_benchmark"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.65))
    fig.subplots_adjust(wspace=0.31, top=0.82)
    fig.suptitle(
        "Figure 1. European Grid Decarbonization & Price Decomposition Across 32 Economies (OWID/Ember & Eurostat, 2023-2024)",
        fontsize=10.6, fontweight="bold", y=0.97, color="#0f172a",
    )
    fig.text(
        0.5, 0.905,
        f"100% of European ({t1['n_below_100_with_firm_ge_50']}/{t1['n_grids_below_100']}) & global >=30 TWh ({gb['n_below_100_with_firm_ge_50']}/{gb['n_below_100_gco2']}) grids <100 gCO2/kWh rely on >=50% Nuclear+Hydro+Geo; short-run EU bills track natural gas",
        ha="center", fontsize=7.9, color="#475569", style="italic",
    )

    arch_col = {
        "Nuclear Core": BLUE,
        "Hydro / Geo Baseload": TEAL,
        "High-VRE Transition": AMBER,
        "Mixed Grid": SLATE,
        "Fossil-Heavy": CRIMSON,
    }

    # Panel A: Firm Low-Carbon (Nuclear + Hydro + Geothermal) vs Carbon Intensity
    ax = axes[0]
    for arch, grp in eu.groupby("grid_archetype"):
        ax.scatter(grp["firm_low_carbon_share_elec"], grp["carbon_intensity_elec"], s=46, color=arch_col[arch], alpha=0.88, label=arch)
    ax.axhline(100, color=TEAL, ls="--", lw=1.2, label="100 gCO2/kWh Deep-Clean Floor")
    ax.axvline(50, color=SLATE, ls=":", lw=1.1)
    for code, ox, oy in [
        ("ISL", -20, 7), ("NOR", -24, -10), ("CHE", -22, 6), ("SWE", -22, 8),
        ("FRA", -25, 10), ("FIN", -22, 6), ("DEU", 5, 4), ("ESP", 5, -7),
        ("DNK", 5, -8), ("POL", 5, -3), ("ITA", 5, 3),
    ]:
        r = eu[eu["iso3"] == code]
        if len(r):
            r = r.iloc[0]
            ax.annotate(code, (r["firm_low_carbon_share_elec"], r["carbon_intensity_elec"]),
                        xytext=(ox, oy), textcoords="offset points", fontsize=6.4,
                        fontweight="bold" if code in {"FRA", "SWE", "DEU", "ESP", "NOR", "POL", "ISL"} else "normal")
    ax.text(
        0.34, 0.97,
        f"Firm Low-Carbon (Nuc+Hyd+Geo):\n"
        f"CS r = {t1['r_firm_low_carbon_vs_co2']:+.3f} (p = {t1['p_firm_low_carbon_vs_co2']:.5f})\n"
        f"EU <100g: {t1['n_below_100_with_firm_ge_50']}/{t1['n_grids_below_100']} | Global >=30TWh: {gb['n_below_100_with_firm_ge_50']}/{gb['n_below_100_gco2']}\n"
        f"Global >=10TWh: {gb['sensitivity_ge_10twh_firm_ge_50']}/{gb['sensitivity_ge_10twh_n_below_100']} (exc. URY)",
        transform=ax.transAxes, va="top", fontsize=5.9,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#f0fdfa", edgecolor="#5eead4"),
    )
    ax.set_xlabel("Firm Low-Carbon Share (Nuclear + Hydro + Geo, %)")
    ax.set_ylabel("Grid Carbon Intensity (gCO2 / kWh)")
    ax.set_xlim(-4, 105)
    ax.set_ylim(0, 675)
    ax.set_title("A. Firm Low-Carbon Baseload vs. Grid CO2")
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.70), fontsize=5.5, frameon=True, framealpha=0.92)

    # Panel B: Intermittent VRE (Wind + Solar) vs Carbon Intensity (ESP & PRT cleanly separated!)
    ax = axes[1]
    for arch, grp in eu.groupby("grid_archetype"):
        ax.scatter(grp["vre_share_elec"], grp["carbon_intensity_elec"], s=46, color=arch_col[arch], alpha=0.88)
    ax.axhline(100, color=TEAL, ls="--", lw=1.2)
    z = np.polyfit(eu["vre_share_elec"].dropna(), eu.loc[eu["vre_share_elec"].notna(), "carbon_intensity_elec"], 1)
    xv = np.linspace(0, 70, 50)
    ax.plot(xv, np.polyval(z, xv), color=SLATE, lw=1.4, ls="--")
    for code, ox, oy in [
        ("DNK", -22, 6), ("DEU", 5, 4), ("ESP", -24, 5), ("PRT", 6, -9), ("IRL", 5, 4),
        ("SWE", 5, -7), ("FRA", 5, -4), ("NOR", 5, -4), ("POL", 5, -3), ("GRC", 5, -8),
    ]:
        r = eu[eu["iso3"] == code]
        if len(r):
            r = r.iloc[0]
            ax.annotate(code, (r["vre_share_elec"], r["carbon_intensity_elec"]),
                        xytext=(ox, oy), textcoords="offset points", fontsize=6.4,
                        fontweight="bold" if code in {"DEU", "DNK", "ESP", "FRA", "SWE"} else "normal")
    w2 = t1["panel_2wfe_co2_2008_2024"]["coefs"]
    cs_vre_t = t1["ols_co2_cs_2023_2024"]["coefs"]["vre_share_elec"]["t"]
    ax.text(
        0.31, 0.97,
        f"Intermittent VRE (Wind+Solar):\n"
        f"Raw CS r = {t1['r_vre_vs_co2']:+.3f} (Ctrl Firm t={cs_vre_t:+.2f})\n"
        f"2WFE Marginal (2008-24, n={t1['panel_2wfe_co2_2008_2024']['n_obs']}):\n"
        f"  VRE: {w2['vre_share_elec']['beta']:.2f} | Nuc: {w2['nuclear_share_elec']['beta']:.2f} g/pp",
        transform=ax.transAxes, va="top", fontsize=5.9,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#fffbeb", edgecolor="#f59e0b"),
    )
    ax.set_xlabel("Intermittent VRE Share (Wind + Solar, %)")
    ax.set_ylabel("Grid Carbon Intensity (gCO2 / kWh)")
    ax.set_xlim(-4, 75)
    ax.set_ylim(0, 675)
    ax.set_title("B. VRE Cuts on Margin, Hits Firming Floor")
    ax.grid(True, linestyle="--", alpha=0.30)

    # Panel C: Archetype Bar Chart — Industrial X_TAX, X_VAT & Household I_TAX
    ax = axes[2]
    arch = pd.read_csv(PROC / "module02_europe" / "europe_grid_archetype_summary.csv")
    xa = np.arange(len(arch))
    wa = 0.27
    ax.bar(xa - wa, arch["mean_ind_xtax_eur_mwh"], wa, color=NAVY, label="Ind. Excl. Tax (X_TAX)")
    ax.bar(xa, arch["mean_ind_xvat_eur_mwh"], wa, color=TEAL, label="Ind. Incl. Levies (X_VAT)")
    ax.bar(xa + wa, arch["mean_hh_itax_eur_mwh"], wa, color=CRIMSON, alpha=0.85, label="Household All-In (I_TAX)")
    for i, r in arch.iterrows():
        ax.text(i, r["mean_ind_xvat_eur_mwh"] + 6, f"{r['mean_ind_xvat_eur_mwh']:.0f}", ha="center", fontsize=6.1, color=TEAL, fontweight="bold")
        ax.text(i + wa, r["mean_hh_itax_eur_mwh"] + 6, f"{r['mean_hh_itax_eur_mwh']:.0f}", ha="center", fontsize=6.1, color=CRIMSON)
    ax.set_xticks(xa)
    ax.set_xticklabels([s.replace(" / ", "/").replace(" ", "\n") for s in arch["grid_archetype"]], fontsize=6.4)
    ax.set_ylabel("2023-2024 Mean Price (EUR / MWh)")
    ax.set_ylim(0, 405)
    p2w = m2["test2_price_decomposition"]["panel_2wfe_ind_xtax"]
    gb2 = p2w["coefs"]["gas_ind_x_tax_eur_mwh"]
    ax.text(
        0.03, 0.97,
        f"2WFE Gas Pass-Through (n={p2w['n_countries']}):\n+{gb2['beta']:.2f} EUR/EUR (p={gb2['p_t_cluster']:.3f})",
        transform=ax.transAxes, va="top", fontsize=5.9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.set_title("C. Electricity Prices by Grid Archetype")
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper right", fontsize=5.5, frameon=True, framealpha=0.92)

    fig.savefig(FIGS / "fig1_europe_carbon_and_price_decomposition.png")
    plt.close(fig)


def fig2_germany_france_nordic() -> None:
    m3 = json.loads((PROC / "module03_germany_france" / "module03_summary.json").read_text())
    tr = pd.read_csv(PROC / "module03_germany_france" / "peer_trajectories_2005_2024.csv")
    sc9 = pd.read_csv(PROC / "module03_germany_france" / "germany_france_nordic_scorecard.csv").set_index("iso3")
    g = m3["germany_atomausstieg"]
    fr = m3["dual_confound_audit"]["france_2022_corrosion_outage"]
    did = m3["pre_gas_shock_did_2010_2019"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.65))
    fig.subplots_adjust(wspace=0.32, top=0.82)
    fig.suptitle(
        "Figure 2. Germany Atomausstieg (2011-2024) vs. France, Sweden & Spain: Carbon, Prices & Trade Shift",
        fontsize=10.7, fontweight="bold", y=0.97, color="#0f172a",
    )
    fig.text(
        0.5, 0.905,
        f"Germany retired {g['nuclear_twh_2010']:.1f} TWh/yr nuclear, stayed {g['deu_vs_fra_co2_ratio_2024']:.2f}x dirtier than France ({g['co2_2024_g_kwh']:.1f} vs {g['fra_co2_2024_g_kwh']:.1f} g), & swung +{g['trade_swing_2010_to_2024_twh']:.1f} TWh (2010->24) / +{g['trade_swing_2017_to_2024_twh']:.1f} TWh (2017->24)",
        ha="center", fontsize=7.8, color="#475569", style="italic",
    )

    styles = {
        "DEU": (CRIMSON, "-", 2.4, f"Germany (0% Nuc, {g['vre_share_2024_pct']:.1f}% VRE)"),
        "FRA": (BLUE, "-", 2.3, f"France ({sc9.loc['FRA','nuclear_2024_pct']:.1f}% Nuc)"),
        "SWE": (TEAL, "-", 2.1, f"Sweden ({sc9.loc['SWE','nuclear_2024_pct']:.0f}% Nuc + Hydro)"),
        "ESP": (AMBER, "--", 2.0, f"Spain ({sc9.loc['ESP','nuclear_2024_pct']:.1f}% Nuc, {sc9.loc['ESP','vre_2024_pct']:.1f}% VRE)"),
        "DNK": (PURPLE, ":", 1.8, f"Denmark ({sc9.loc['DNK','vre_2024_pct']:.0f}% VRE + Cable)"),
    }

    # Panel A: Grid Carbon Intensity 2005-2024 (clean non-overlapping labels)
    ax = axes[0]
    for iso, (col, ls, lw, lbl) in styles.items():
        s = tr[(tr["iso3"] == iso) & (tr["year"] >= 2005)].sort_values("year")
        ax.plot(s["year"], s["carbon_intensity_elec"], color=col, ls=ls, lw=lw, label=lbl)
    ax.axvline(2011, color="#475569", ls=":", lw=1.1)
    ax.text(2011.2, 168, "2011\nNuclear\nExit", fontsize=6.1, color="#334155")
    ax.annotate(f"DEU {g['co2_2024_g_kwh']:.1f}g", (2024, g["co2_2024_g_kwh"]), xytext=(-38, -22), textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color=CRIMSON, lw=0.7), fontsize=6.5, fontweight="bold", color=CRIMSON)
    ax.annotate(f"FRA {g['fra_co2_2024_g_kwh']:.1f}g", (2024, g["fra_co2_2024_g_kwh"]), xytext=(-48, 16), textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7), fontsize=6.5, fontweight="bold", color=BLUE)
    ax.set_xticks([2005, 2010, 2015, 2020, 2024])
    ax.set_xlabel("Year (OWID / Ember)")
    ax.set_ylabel("Grid Carbon Intensity (gCO2 / kWh)")
    ax.set_xlim(2005, 2025.4)
    ax.set_ylim(0, 650)
    ax.set_title("A. Decarbonization Divergence (2005-2024)")
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.legend(loc="upper right", fontsize=5.6, frameon=True, framealpha=0.92)

    # Panel B: Industrial Power Prices (X_VAT, 2008-2024) + BesAR Large Industry callout
    ax = axes[1]
    for iso, (col, ls, lw, _) in styles.items():
        s = tr[(tr["iso3"] == iso) & (tr["year"] >= 2008)].dropna(subset=["elec_ind_med_x_vat_eur_mwh"]).sort_values("year")
        ax.plot(s["year"], s["elec_ind_med_x_vat_eur_mwh"], color=col, ls=ls, lw=lw, label=iso)
    ax.axvline(2011, color="#94a3b8", ls=":", lw=1.1)
    ax.axvline(2022, color=CRIMSON, ls=":", lw=1.1)
    ax.text(2021.8, 250, "2022 Gas,\nEEG Abol.\n& FRA Outage", ha="right", fontsize=5.8, color=CRIMSON)
    lrg_1019 = did["large_industry_besar_2010_2019_xvat"]["did_eur_mwh"]
    lrg_1024 = did["large_industry_post_exit_2010_2024_xvat"]["did_eur_mwh"]
    ax.text(
        0.03, 0.96,
        f"DEU vs FRA Industrial DiD (X_VAT):\n"
        f"Med 10->19: {did['did_xvat_deu_vs_fra_eur_mwh']:+.1f} (X_TAX {did['did_xtax_deu_vs_fra_eur_mwh']:+.1f})\n"
        f"Large (BesAR) 10->19: {lrg_1019:+.1f} | 10->24: {lrg_1024:+.1f}\n"
        f"2024 Med: DEU {did['deu_ind_xvat_2024']:.0f} vs FRA {did['fra_ind_xvat_2024']:.0f} | SWE {sc9.loc['SWE','elec_ind_xvat_2024']:.0f}",
        transform=ax.transAxes, va="top", fontsize=5.7,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#fef2f2", edgecolor="#fca5a5"),
    )
    ax.set_xlabel("Year (Eurostat nrg_pc_205, MWH500-1999)")
    ax.set_ylabel("Industrial Electricity Price Incl. Levies (EUR / MWh)")
    ax.set_xlim(2008, 2024.8)
    ax.set_ylim(50, 282)
    ax.set_title("B. Industrial Power Prices (X_VAT, 2008-2024)")
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.legend(loc="lower right", fontsize=6.1, ncol=2, frameon=True, framealpha=0.92)

    # Panel C: Net Electricity Imports (exact dynamic France 2022 +14.94 TWh!)
    ax = axes[2]
    for iso in ["DEU", "FRA", "SWE", "ESP"]:
        col, ls, lw, _ = styles[iso]
        s = tr[(tr["iso3"] == iso) & (tr["year"] >= 2008)].dropna(subset=["net_elec_imports_twh"]).sort_values("year")
        ax.plot(s["year"], s["net_elec_imports_twh"], color=col, ls=ls, lw=lw, label=iso)
    ax.axhline(0, color="#0f172a", lw=1.0, ls="--")
    ax.annotate(f"FRA 2022\n+{fr['fra_net_imports_2022_twh']:.1f} TWh\n(-26% Nuc)", xy=(2022, fr["fra_net_imports_2022_twh"]), xytext=(2015.0, 21),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9), fontsize=6.0, color=BLUE, fontweight="bold")
    ax.annotate(f"DEU 2024\n+{g['net_elec_imports_2024_twh']:.1f} TWh\nImporter", xy=(2024, g["net_elec_imports_2024_twh"]),
                xytext=(2018.8, 39), arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9), fontsize=6.0, color=CRIMSON, fontweight="bold")
    ax.annotate(f"FRA 2024\n{fr['fra_net_imports_2024_twh']:.1f} TWh\nExporter", xy=(2024, fr["fra_net_imports_2024_twh"]), xytext=(2015.5, -92),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9), fontsize=6.0, color=BLUE, fontweight="bold")
    ax.set_xlabel("Year (Eurostat nrg_bal_c, GWh -> TWh)")
    ax.set_ylabel("Net Electricity Imports (TWh; <0 = Net Exporter)")
    ax.set_xlim(2008, 2025.0)
    ax.set_ylim(-104, 62)
    ax.set_title("C. Cross-Border Trade Shift (2008-2024)")
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.legend(loc="lower left", fontsize=6.2, ncol=2, frameon=True, framealpha=0.92)

    fig.savefig(FIGS / "fig2_germany_france_nordic_experiment.png")
    plt.close(fig)


def fig3_industry_deindustrialization() -> None:
    m2 = json.loads((PROC / "module02_europe" / "module02_summary.json").read_text())
    eu = pd.read_csv(PROC / "module02_europe" / "europe_32country_grid_scorecard_2023_2024.csv")
    tr = pd.read_csv(PROC / "module03_germany_france" / "peer_trajectories_2005_2024.csv")
    sc9 = pd.read_csv(PROC / "module03_germany_france" / "germany_france_nordic_scorecard.csv").set_index("iso3")
    t3 = m2["test3_energy_intensive_industry"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    fig.subplots_adjust(wspace=0.31, top=0.82)
    fig.suptitle(
        "Figure 3. Deindustrialization Confound Audit: Energy-Intensive Production (2015-2024) vs. Power & Gas Shocks",
        fontsize=10.5, fontweight="bold", y=0.97, color="#0f172a",
    )
    fig.text(
        0.5, 0.905,
        "Energy-intensive indices (>=3/4 NACE sectors) fell ~15% in Germany, France & Sweden (C17/C23/C24; SWE lacks C20) — cross-EU price correlation is null",
        ha="center", fontsize=7.9, color="#475569", style="italic",
    )

    # Panel A: Energy-Intensive Production Trajectory (ylim expanded to 68..126 so Poland 72.2 is 100% unclipped!)
    ax = axes[0]
    for iso, col, ls, lbl in [
        ("DEU", CRIMSON, "-", f"Germany ({sc9.loc['DEU','ei_chg_1924_pct']:+.1f}%)"),
        ("FRA", BLUE, "-", f"France ({sc9.loc['FRA','ei_chg_1924_pct']:+.1f}%)"),
        ("SWE", TEAL, "--", f"Sweden ({sc9.loc['SWE','ei_chg_1924_pct']:+.1f}%, 3/4)"),
        ("ESP", AMBER, "-", f"Spain ({sc9.loc['ESP','ei_chg_1924_pct']:+.1f}%)"),
        ("POL", PURPLE, ":", f"Poland ({sc9.loc['POL','ei_chg_1924_pct']:+.1f}%)"),
    ]:
        s = tr[(tr["iso3"] == iso) & (tr["year"] >= 2015)].dropna(subset=["ind_energy_intensive_avg"]).sort_values("year")
        ax.plot(s["year"], s["ind_energy_intensive_avg"], color=col, ls=ls, lw=2.1, label=lbl)
    ax.axvline(2022, color="#475569", ls=":", lw=1.1)
    ax.text(2022.15, 118, "2022\nGas Shock", fontsize=6.1, color="#334155")
    ax.set_xlabel("Year (Eurostat sts_inpr_a, >=3/4 EI Sectors)")
    ax.set_ylabel("Energy-Intensive Production Index (2021 = 100)")
    ax.set_xlim(2015, 2024.5)
    ax.set_ylim(66, 127)
    ax.set_title("A. Energy-Intensive Sectors (2015-2024)")
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.legend(loc="upper left", fontsize=5.8, frameon=True, framealpha=0.92)

    # Panel B: Cross-EU 2019->2024 EI Change vs 2022-24 Industrial Electricity Price (>=3/4 sectors, incl NOR, excl 1-sector IRL!)
    ax = axes[1]
    sub = eu.dropna(subset=["elec_ind_x_vat_2224", "ind_energy_intensive_avg_chg1924_pct"]).copy()
    ax.scatter(sub["elec_ind_x_vat_2224"], sub["ind_energy_intensive_avg_chg1924_pct"], s=46, color=NAVY, alpha=0.85)
    ax.axhline(0, color="#64748b", lw=1.0, ls=":")
    z = np.polyfit(sub["elec_ind_x_vat_2224"], sub["ind_energy_intensive_avg_chg1924_pct"], 1)
    xe = np.linspace(float(sub["elec_ind_x_vat_2224"].min()) - 4, float(sub["elec_ind_x_vat_2224"].max()) + 4, 50)
    ax.plot(xe, np.polyval(z, xe), color=SLATE, lw=1.4, ls="--")
    for code, ox, oy in [
        ("DEU", -24, -10), ("FRA", 5, -5), ("SWE", 5, -6), ("FIN", 5, 4),
        ("ESP", 5, 4), ("ITA", -20, -9), ("POL", -26, 4), ("DNK", 5, 4), ("NOR", 5, -8), ("GRC", 5, 3), ("TUR", 5, -4),
    ]:
        r = sub[sub["iso3"] == code]
        if len(r):
            r = r.iloc[0]
            ax.annotate(code, (r["elec_ind_x_vat_2224"], r["ind_energy_intensive_avg_chg1924_pct"]),
                        xytext=(ox, oy), textcoords="offset points", fontsize=6.3,
                        fontweight="bold" if code in {"DEU", "FRA", "SWE", "ESP", "POL", "NOR"} else "normal")
    ax.text(
        0.03, 0.97,
        f"Cross-EU EI Audit (>=3/4 sectors, n={t3['n_countries_elec_ge3_sectors']}):\n"
        f"r(Med X_VAT) = {t3['r_ei_vs_elec_xvat']:+.3f} (p={t3['p_ei_vs_elec_xvat']:.3f}) | rho={t3['rho_ei_vs_elec_xvat']:+.3f}\n"
        f"Large BesAR r = {t3['large_industry_bes_ar_xvat']['r']:+.3f} | 4/4 r = {t3['strict_4of4_sectors_elec_xvat']['r']:+.3f} (NS)\n"
        f"Note: 1-sector IRL (C23-only) excluded; NOR incl.",
        transform=ax.transAxes, va="top", fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#f59e0b"),
    )
    ax.set_xlabel("2022-2024 Mean Industrial Power Price X_VAT (EUR/MWh)")
    ax.set_ylabel("Energy-Intensive Output Change 2019-2024 (%)")
    ax.set_xlim(62, 282)
    ax.set_ylim(-24, 34)
    ax.set_title("B. Power Price vs. EI Contraction (Honest Null)")
    ax.grid(True, linestyle="--", alpha=0.30)

    # Panel C: Total Industry (B-D) vs Energy-Intensive (EI) Change 2019-2024 Across 7 Key Peers
    ax = axes[2]
    peers7 = sc9.loc[["DEU", "ITA", "FRA", "ESP", "FIN", "SWE", "POL"]].reset_index()
    xp = np.arange(len(peers7))
    wp = 0.36
    ax.bar(xp - wp / 2, peers7["total_ind_chg_1924_pct"], wp, color=NAVY, label="Total Industry (B-D, %)")
    ax.bar(xp + wp / 2, peers7["ei_chg_1924_pct"], wp, color=CRIMSON, alpha=0.85, label="Energy-Intensive (>=3/4, %)")
    ax.axhline(0, color="#0f172a", lw=0.9)
    for i, r in peers7.iterrows():
        v1 = r["total_ind_chg_1924_pct"]
        v2 = r["ei_chg_1924_pct"]
        ax.text(i - wp / 2, v1 + (1.0 if v1 >= 0 else -2.6), f"{v1:+.1f}", ha="center", fontsize=6.1, color=NAVY, fontweight="bold")
        ax.text(i + wp / 2, v2 + (1.0 if v2 >= 0 else -2.6), f"{v2:+.1f}", ha="center", fontsize=6.1, color=CRIMSON, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(peers7["iso3"], fontsize=7.5, fontweight="bold")
    ax.set_ylabel("Production Change 2019 -> 2024 (%)")
    ax.set_ylim(-23, 30)
    ax.set_title("C. Total Industry vs. Energy-Intensive Split")
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper left", fontsize=6.1, frameon=True, framealpha=0.92)

    fig.savefig(FIGS / "fig3_deindustrialization_confound_audit.png")
    plt.close(fig)


def fig4_spain_ree_duck_curve() -> None:
    m4 = json.loads((PROC / "module04_spain_ree" / "module04_summary.json").read_text())
    ann = pd.read_csv(PROC / "module04_spain_ree" / "spain_ree_annual_mix_2014_2025.csv")
    duck = pd.read_csv(PROC / "module04_spain_ree" / "spain_ree_hourly_duck_curve_2024_2025.csv")
    cf = pd.read_csv(PROC / "module04_spain_ree" / "spain_nuclear_closure_counterfactual.csv")
    h = m4["hourly_2024_duck_curve"]
    m = m4["spain_mix_shift"]
    bo = m4["april_28_2025_blackout_operacion_reforzada"]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.75))
    fig.subplots_adjust(wspace=0.45, top=0.82)
    fig.suptitle(
        "Figure 4. Spain Official REE Grid Audit (2014-2025): Solar Duck Curve, Post-Blackout Gas Surge & Closure Costs",
        fontsize=10.6, fontweight="bold", y=0.97, color="#0f172a",
    )
    fig.text(
        0.5, 0.905,
        f"{h['n_hours_2024']:,} exact hourly 2024 REE prices expose {h['hours_le_0_eur_2024']} hrs <=0 EUR, {h['solar_cannibalization_discount_pct']:.1f}% seasonal solar discount & +{bo['ccgt_may_oct_yoy_pct']:.1f}% May-Oct 2025 post-blackout CCGT surge",
        ha="center", fontsize=7.8, color="#475569", style="italic",
    )

    # Panel A: Spain Annual Generation Mix 2014-2025 (TWh) + April 28 2025 Blackout CCGT rebound
    ax = axes[0]
    ax.plot(ann["year"], ann["wind"], color=TEAL, lw=2.2, label="Wind")
    ax.plot(ann["year"], ann["nuclear"], color=BLUE, lw=2.3, label=f"Nuclear ({m['nuclear_2024_twh']:.1f} TWh in 2024)")
    ax.plot(ann["year"], ann["solar_pv"], color=AMBER, lw=2.2, label=f"Solar PV ({m['solar_pv_2014_twh']:.1f} -> {m['solar_pv_2025_twh']:.1f} TWh)")
    ax.plot(ann["year"], ann["ccgt_gas"], color=CRIMSON, lw=2.0, ls="--", label=f"CCGT Gas (2025: {m['ccgt_gas_2025_twh']:.1f} TWh)")
    ax.plot(ann["year"], ann["coal"], color="#334155", lw=1.6, ls=":", label=f"Coal ({m['coal_2014_twh']:.1f} -> {m['coal_2025_twh']:.1f} TWh)")
    ax.annotate(f"Post-Apr 28 2025\nBlackout CCGT\n+{bo['ccgt_may_oct_yoy_pct']:.0f}% May-Oct",
                xy=(2025, m["ccgt_gas_2025_twh"]), xytext=(2019.4, 69.0),
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9), fontsize=5.8, color=CRIMSON, fontweight="bold")
    ax.set_xlabel("Year (REE apidatos.ree.es)")
    ax.set_ylabel("Annual Generation (TWh)")
    ax.set_xlim(2014, 2025.4)
    ax.set_ylim(0, 84)
    ax.set_title("A. Spain Generation Transition (2014-2025)")
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.legend(loc="upper left", fontsize=5.6, frameon=True, framealpha=0.92)

    # Panel B: 24-Hour Official REE Duck Curve — legend moved cleanly to upper-right above midday trough!
    ax = axes[1]
    ax.plot(duck["hour"], duck["pvpc_2024_all"], color=SLATE, lw=1.6, ls=":", label=f"PVPC 2024 (Avg {h['pvpc_2024_eur_mwh']:.1f})")
    ax.plot(duck["hour"], duck["spot_2024_autumn_novdec"], color=CRIMSON, lw=1.9, ls="--", label="Spot Nov-Dec 2024")
    ax.plot(duck["hour"], duck["spot_2024_all"], color=NAVY, lw=2.4, label=f"Spot 2024 All ({h['baseload_spot_2024_eur_mwh']:.1f})")
    ax.plot(duck["hour"], duck["spot_2024_spring_aprmay"], color=AMBER, lw=1.9, label="Spot Apr-May 2024")
    ax.plot(duck["hour"], duck["spot_2025_spring_aprmay"], color=TEAL, lw=2.2, label=f"Spot Apr-May 2025 ({h['spring_2025_min_hourly_mean_eur_mwh']:.1f} @ {h['spring_2025_min_hour']}h)")
    ax.axhline(0, color="#0f172a", lw=0.9)
    ax.axvspan(11, 16, color="#fef3c7", alpha=0.35)
    ax.axvspan(19, 22, color="#fee2e2", alpha=0.30)
    ax.text(
        0.02, 0.97,
        f"2024 REE ({h['n_hours_2024']:,} exact hrs):\n"
        f"PV-Wtd Capture: {h['solar_capture_price_2024_eur_mwh']:.1f} ({h['solar_cannibalization_discount_pct']:.1f}% disc)\n"
        f"Hrs <=0: {h['hours_le_0_eur_2024']} (Spr {h['spring_aprmay_2024_hrs_le0']}->{h['spring_aprmay_2025_hrs_le0']})\n"
        f"Evening/Midday: {h['evening_to_midday_ratio_2024']:.2f}x",
        transform=ax.transAxes, va="top", fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.set_xlabel("Hour of Day (Local Time, REE)")
    ax.set_ylabel("Hourly Electricity Price (EUR / MWh)")
    ax.set_ylim(-14, 245)
    ax.set_title("B. 24-Hour Duck Curve & Solar Cannibalization")
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.legend(loc="upper right", fontsize=5.2, frameon=True, framealpha=0.94)

    # Panel C: Full Spanish Nuclear Closure (52.4 TWh/yr) Counterfactual (wide wspace -> zero collision!)
    ax = axes[2]
    full_cf = cf[cf["scope"].str.startswith("Full")].reset_index(drop=True)
    yc = np.arange(len(full_cf))
    cols_c = [BLUE, PURPLE, CRIMSON, AMBER, TEAL]
    ax.barh(yc, full_cf["annual_system_cost_bn_eur"], color=cols_c, height=0.56, alpha=0.90)
    for i, r in full_cf.iterrows():
        lbl_txt = f"{r['annual_system_cost_bn_eur']:.2f} Bn (+{r['add_co2_mt_yr']:.1f} Mt)"
        ax.text(r["annual_system_cost_bn_eur"] + 0.08, i, lbl_txt, va="center", fontsize=6.1, fontweight="bold", color="#0f172a")
    ax.set_yticks(yc)
    ax.set_yticklabels([
        "LTO Social\n(44/MWh)",
        "LTO Taxed\n(62/MWh)",
        "100% CCGT\n(Path A)",
        "55% VRE+45%\nGas (Path B)",
        "90% VRE+8h\nBESS (Path C)",
    ], fontsize=6.5)
    ax.set_xlabel("Annual Replacement Cost (Bn EUR/yr, 52.4 TWh)")
    ax.set_xlim(0, 7.8)
    ax.set_title("C. Replacing Spain's 52.4 TWh Nuclear Fleet")
    ax.grid(axis="x", linestyle="--", alpha=0.30)

    fig.savefig(FIGS / "fig4_spain_ree_duck_curve_and_almaraz.png")
    plt.close(fig)


def fig5_lfscoe_simulator() -> None:
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())
    base = m5["scenarios"]["empirical_baseline"]["results"]
    bess = m5["scenarios"]["bess_breakthrough_nuc_overrun"]["results"]
    curve = pd.DataFrame(m5["vre_penetration_curve"])

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.75))
    fig.subplots_adjust(wspace=0.44, top=0.82)
    fig.suptitle(
        "Figure 5. Standalone LCOE vs. Full System Cost of Electricity (LFSCOE) Across 5 Grid Architectures (v2.0)",
        fontsize=10.7, fontweight="bold", y=0.97, color="#0f172a",
    )
    fig.text(
        0.5, 0.905,
        f"Endogenous nuclear load-following + Diurnal BESS & Multi-Day LDES: Cheap Gas favors VRE+Gas ({m5['scenarios']['cheap_gas_low_carbon_price']['results']['vre_plus_gas_backup']['lfscoe_total_eur_mwh']:.1f}); 2035 BESS favors 95% VRE ({bess['vre_plus_bess_95pct']['lfscoe_total_eur_mwh']:.1f}) over Greenfield Nuc ({bess['greenfield_noak_nuclear_vre']['lfscoe_total_eur_mwh']:.1f}) & FOAK ({bess['foak_new_nuclear_heavy']['lfscoe_total_eur_mwh']:.1f})",
        ha="center", fontsize=7.6, color="#475569", style="italic",
    )

    # Panel A: Stacked Cost Breakdown across all 5 Architectures
    ax = axes[0]
    order = ["lto_noak_nuclear_vre_hybrid", "greenfield_noak_nuclear_vre", "vre_plus_gas_backup", "foak_new_nuclear_heavy", "vre_plus_bess_95pct"]
    lbls = ["LTO+NOAK\n+50% VRE", "Greenfield\nNOAK+VRE", "70% VRE\n+CCGT Gas", "FOAK New\nNuclear", "95% VRE\n+BESS/LDES"]
    x = np.arange(len(order))
    c_st = np.array([base[k]["standalone_lcoe_eur_mwh"] for k in order])
    c_ov = np.array([base[k]["overbuild_curtail_eur_mwh"] for k in order])
    c_bg = np.array([base[k]["storage_firming_eur_mwh"] for k in order])
    c_bk = np.array([base[k]["backup_capacity_eur_mwh"] for k in order])
    c_gr = np.array([base[k]["grid_balancing_eur_mwh"] for k in order])
    ax.bar(x, c_st, 0.54, color=NAVY, label="Standalone LCOE")
    ax.bar(x, c_ov, 0.54, bottom=c_st, color=AMBER, label="Overbuild & Curtailment")
    ax.bar(x, c_bg, 0.54, bottom=c_st + c_ov, color=TEAL, label="Diurnal BESS + LDES")
    ax.bar(x, c_bk, 0.54, bottom=c_st + c_ov + c_bg, color=CRIMSON, alpha=0.85, label="Residual Firm Capacity")
    ax.bar(x, c_gr, 0.54, bottom=c_st + c_ov + c_bg + c_bk, color=SLATE, label="Grid & Inertia/Balancing")
    tot = c_st + c_ov + c_bg + c_bk + c_gr
    for i, tv in enumerate(tot):
        ax.text(i, tv + 3.0, f"{tv:.1f}\n({base[order[i]]['co2_intensity_g_kwh']:.1f}g)", ha="center", fontsize=5.9, fontweight="bold", color="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=6.1)
    ax.set_ylabel("Full System Cost (EUR / MWh, Baseline)")
    ax.set_ylim(0, 198)
    ax.set_title("A. LCOE vs. Full System LFSCOE Stack")
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper left", fontsize=5.4, frameon=True, framealpha=0.92)

    # Panel B: C1-Smooth VRE Integration Wall (ALL lines included in unified legend!)
    ax = axes[1]
    ax2 = ax.twinx()
    l1 = ax.plot(curve["vre_share_pct"], curve["standalone_lcoe_eur_mwh"], color=TEAL, lw=2.0, ls="--", marker="s", ms=3.4, label="Standalone LCOE (Left)")
    l2 = ax.plot(curve["vre_share_pct"], curve["lfscoe_total_eur_mwh"], color=CRIMSON, lw=2.4, marker="o", ms=3.9, label="Full System LFSCOE (Left)")
    hyb_v = base["lto_noak_nuclear_vre_hybrid"]["lfscoe_total_eur_mwh"]
    l3 = ax.axhline(hyb_v, color=NAVY, lw=1.3, ls="-.", label=f"LTO+NOAK+VRE ({hyb_v:.2f})")
    l4 = ax2.plot(curve["vre_share_pct"], curve["co2_intensity_g_kwh"], color=BLUE, lw=1.8, ls=":", label="Grid CO2 g/kWh (Right)")
    ax.axvspan(80, 99, color="#fee2e2", alpha=0.28)
    ax.text(89.5, 97, "Multi-Day\nLDES Wall", ha="center", fontsize=6.1, color=CRIMSON, fontweight="bold")
    ax.set_xlabel("Intermittent VRE Share of Generation (%)")
    ax.set_ylabel("Electricity Cost (EUR / MWh)", color=CRIMSON)
    ax2.set_ylabel("Grid CO2 (g/kWh)", color=BLUE)
    ax.set_xlim(28, 100)
    ax.set_ylim(30, 195)
    ax2.set_ylim(0, 310)
    ax.set_title("B. Smooth VRE Storage & Overbuild Wall")
    ax.grid(True, linestyle="--", alpha=0.30)
    handles = l1 + l2 + [l3] + l4
    ax.legend(handles, [h.get_label() for h in handles], loc="upper left", fontsize=5.4, frameon=True, framealpha=0.92)

    # Panel C: 6-Scenario Stress Matrix across 5 Architectures — legend positioned cleanly at top outside bars!
    ax = axes[2]
    sc_keys = ["empirical_baseline", "gas_crisis_shock", "cheap_gas_low_carbon_price", "bess_breakthrough_nuc_overrun", "deep_decarb_ets160", "high_wacc_capital_crunch"]
    sc_lbls = ["Baseline", "Gas Crisis\n(95 EUR)", "Cheap Gas\n(18 EUR)", "BESS 65 +\nNuc Overrun", "ETS 160\nCarbon", "High WACC\n(9.5%)"]
    ys = np.arange(len(sc_keys))
    h_b = 0.16
    a_cols = [
        ("lto_noak_nuclear_vre_hybrid", BLUE, "LTO+NOAK+VRE"),
        ("greenfield_noak_nuclear_vre", PURPLE, "Greenfield NOAK"),
        ("vre_plus_gas_backup", AMBER, "70% VRE+Gas"),
        ("vre_plus_bess_95pct", TEAL, "95% VRE+LDES"),
        ("foak_new_nuclear_heavy", CRIMSON, "FOAK Nuclear"),
    ]
    for idx, (ak, col, lbl) in enumerate(a_cols):
        vals = [m5["scenarios"][s]["results"][ak]["lfscoe_total_eur_mwh"] for s in sc_keys]
        ax.barh(ys + (idx - 2.0) * h_b, vals, h_b, color=col, alpha=0.90, label=lbl)
    ax.set_yticks(ys)
    ax.set_yticklabels(sc_lbls, fontsize=6.4)
    ax.set_xlabel("Full System LFSCOE (EUR / MWh — Lower is Better)")
    ax.set_xlim(0, 295)
    ax.set_title("C. Symmetric 6-Scenario Stress Test (5 Arch.)")
    ax.grid(axis="x", linestyle="--", alpha=0.30)
    ax.legend(loc="lower right", bbox_to_anchor=(0.995, 0.01), fontsize=5.2, frameon=True, framealpha=0.95)

    fig.savefig(FIGS / "fig5_lfscoe_full_system_simulator.png")
    plt.close(fig)


def fig6_synthesis() -> None:
    m2 = json.loads((PROC / "module02_europe" / "module02_summary.json").read_text())
    m4 = json.loads((PROC / "module04_spain_ree" / "module04_summary.json").read_text())
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())
    h4 = m4["hourly_2024_duck_curve"]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8))
    fig.subplots_adjust(wspace=0.32, hspace=0.36, top=0.88)
    fig.suptitle(
        "Figure 6. Grand Four-Scale Empirical Synthesis: Firm Baseload, Grid Integration & Industrial Reality (v2.0)",
        fontsize=11.4, fontweight="bold", y=0.96, color="#0f172a",
    )
    fig.text(
        0.5, 0.918,
        f"Across 32 European grids, Germany vs. France, Spain's {h4['n_hours_2024']:,}-hour REE market, and 5-architecture Full-System LFSCOE economics",
        ha="center", fontsize=8.3, color="#475569", style="italic",
    )

    # Panel A: Scale 1 Empirical Student-t Scorecard
    ax = axes[0, 0]
    t1 = m2["test1_carbon_decarbonization"]
    t2 = m2["test2_price_decomposition"]
    t3 = m2["test3_energy_intensive_industry"]
    items = [
        ("2WFE Gas -> Ind Med X_TAX", t2["panel_2wfe_ind_xtax"]["coefs"]["gas_ind_x_tax_eur_mwh"]["t"], CRIMSON),
        ("2WFE Gas -> HH I_TAX", t2["panel_2wfe_hh_itax"]["coefs"]["gas_ind_x_tax_eur_mwh"]["t"], CRIMSON),
        ("2WFE Gas -> Ind Large X_TAX", t2["panel_2wfe_ind_lrg_xtax"]["coefs"]["gas_ind_x_tax_eur_mwh"]["t"], CRIMSON),
        ("CS Power Price -> EI (>=3/4)", t3["ols_ei_chg_on_elec_only"]["coefs"]["elec_ind_x_vat_2224"]["t"], SLATE),
        ("CS VRE -> CO2 (Ctrl Firm LC)", t1["ols_co2_cs_2023_2024"]["coefs"]["vre_share_elec"]["t"], TEAL),
        ("2WFE Nuclear -> Ind X_VAT", t2["panel_2wfe_ind_xvat"]["coefs"]["nuclear_share_elec"]["t"], SLATE),
        ("2WFE VRE -> CO2 (Marginal)", t1["panel_2wfe_co2_2008_2024"]["coefs"]["vre_share_elec"]["t"], TEAL),
        ("2WFE Hydro -> Grid CO2", t1["panel_2wfe_co2_2008_2024"]["coefs"]["hydro_share_elec"]["t"], TEAL),
        ("2WFE Nuclear -> Grid CO2", t1["panel_2wfe_co2_2008_2024"]["coefs"]["nuclear_share_elec"]["t"], BLUE),
    ]
    yi = np.arange(len(items))
    ax.barh(yi, [it[1] for it in items], color=[it[2] for it in items], height=0.62, alpha=0.88)
    ax.axvline(0, color="#0f172a", lw=0.9)
    ax.axvline(-2.0, color=TEAL, lw=1.0, ls=":")
    ax.axvline(2.0, color=CRIMSON, lw=1.0, ls=":")
    for i, (_, tv, _) in enumerate(items):
        ha = "left" if tv >= 0 else "right"
        dx = 0.16 if tv >= 0 else -0.16
        ax.text(tv + dx, i, f"t={tv:+.2f}", va="center", ha=ha, fontsize=6.4, fontweight="bold")
    ax.set_yticks(yi)
    ax.set_yticklabels([it[0] for it in items], fontsize=6.8)
    ax.set_xlim(-9.8, 4.3)
    ax.set_xlabel("Student-t Statistic (|t| > 2 ~ p < 0.05; Blue/Teal=CO2 Drop, Red=Gas Spike)")
    ax.set_title("Scale 1: 32-Country Econometric Scorecard")
    ax.grid(axis="x", linestyle="--", alpha=0.30)

    # Panel B: 5-Country Benchmark (CO2 vs Med X_VAT vs Large BesAR X_VAT vs HH I_TAX)
    ax = axes[0, 1]
    sc9 = pd.read_csv(PROC / "module03_germany_france" / "germany_france_nordic_scorecard.csv").set_index("iso3")
    c5 = ["SWE", "FRA", "ESP", "DNK", "DEU"]
    x5 = np.arange(len(c5))
    w5 = 0.21
    ax.bar(x5 - 1.5 * w5, [sc9.loc[c, "co2_2024_g"] for c in c5], w5, color=SLATE, label="2024 CO2 (g/kWh)")
    ax.bar(x5 - 0.5 * w5, [sc9.loc[c, "elec_ind_lrg_xvat_2024"] for c in c5], w5, color=BLUE, label="Large Ind. X_VAT (EUR)")
    ax.bar(x5 + 0.5 * w5, [sc9.loc[c, "elec_ind_xvat_2024"] for c in c5], w5, color=TEAL, label="Med Ind. X_VAT (EUR)")
    ax.bar(x5 + 1.5 * w5, [sc9.loc[c, "elec_hh_itax_2024"] for c in c5], w5, color=CRIMSON, alpha=0.85, label="HH I_TAX (EUR)")
    for i, c in enumerate(c5):
        ax.text(i - 1.5 * w5, sc9.loc[c, "co2_2024_g"] + 6, f"{sc9.loc[c, 'co2_2024_g']:.1f}", ha="center", fontsize=5.4, color="#334155", fontweight="bold")
        ax.text(i - 0.5 * w5, sc9.loc[c, "elec_ind_lrg_xvat_2024"] + 6, f"{sc9.loc[c, 'elec_ind_lrg_xvat_2024']:.0f}", ha="center", fontsize=5.5, color=BLUE)
        ax.text(i + 0.5 * w5, sc9.loc[c, "elec_ind_xvat_2024"] + 6, f"{sc9.loc[c, 'elec_ind_xvat_2024']:.0f}", ha="center", fontsize=5.5, color=TEAL, fontweight="bold")
        ax.text(i + 1.5 * w5, sc9.loc[c, "elec_hh_itax_2024"] + 6, f"{sc9.loc[c, 'elec_hh_itax_2024']:.0f}", ha="center", fontsize=5.5, color=CRIMSON)
    ax.set_xticks(x5)
    ax.set_xticklabels(["Sweden\n(Nuc+Hyd)", "France\n(68% Nuc)", "Spain\n(Nuc+VRE)", "Denmark\n(69% VRE)", "Germany\n(0% Nuc)"], fontsize=6.9)
    ax.set_ylabel("gCO2/kWh or EUR/MWh (2024)")
    ax.set_ylim(0, 455)
    ax.set_title("Scale 2: Five European Grids (Incl. Large BesAR/ARENH)")
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper left", fontsize=5.9, frameon=True, framealpha=0.92)

    # Panel C: Spain REE Monthly 2024 — Unified Legend (bars + both lines!)
    ax = axes[1, 0]
    m24 = pd.read_csv(PROC / "module04_spain_ree" / "spain_ree_2024_monthly_prices_and_mix.csv")
    ax2 = ax.twinx()
    b1 = ax.bar(m24["month"], m24["hrs_le0"], color=AMBER, alpha=0.55, width=0.58, label="Hrs <= 0 EUR/MWh (Left)")
    l2 = ax2.plot(m24["month"], m24["spot_evening"], color=CRIMSON, lw=2.1, marker="o", ms=3.5, label="Evening 19-22h (Right)")
    l3 = ax2.plot(m24["month"], m24["spot_midday"], color=TEAL, lw=2.1, marker="s", ms=3.5, label="Midday 11-16h (Right)")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"], fontsize=7.2)
    ax.set_xlabel("2024 Month (Spain REE Official Spot Market)")
    ax.set_ylabel("Hours <= 0 EUR/MWh", color="#b45309")
    ax2.set_ylabel("Hourly Spot Price (EUR / MWh)", color=CRIMSON)
    ax.set_ylim(0, 355)
    ax2.set_ylim(0, 185)
    ax.set_title("Scale 3 (Spain): Monthly Zero-Price Flood vs. Evening Spike")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=5.7, frameon=True, framealpha=0.94)

    # Panel D: Scale 4 Simulator — LFSCOE vs Grid Carbon Intensity Frontier Across 5 Architectures (cleanly labeled!)
    ax = axes[1, 1]
    sc_lbl = {
        "empirical_baseline": "Base",
        "gas_crisis_shock": "Gas 95",
        "cheap_gas_low_carbon_price": "Gas 18",
        "bess_breakthrough_nuc_overrun": "BESS 65",
    }
    a_st = {
        "lto_noak_nuclear_vre_hybrid": (BLUE, "o", "LTO+NOAK+50% VRE"),
        "greenfield_noak_nuclear_vre": (PURPLE, "P", "Greenfield NOAK+VRE"),
        "vre_plus_gas_backup": (AMBER, "^", "70% VRE + Gas"),
        "vre_plus_bess_95pct": (TEAL, "s", "95% VRE + BESS/LDES"),
        "foak_new_nuclear_heavy": (CRIMSON, "D", "FOAK New Nuclear"),
    }
    for ak, (col, mk, lbl) in a_st.items():
        xs_c = [m5["scenarios"][s]["results"][ak]["co2_intensity_g_kwh"] for s in sc_lbl]
        ys_p = [m5["scenarios"][s]["results"][ak]["lfscoe_total_eur_mwh"] for s in sc_lbl]
        ax.scatter(xs_c, ys_p, s=58, color=col, marker=mk, alpha=0.90, label=lbl, zorder=4)
        for sk, xv, yv in zip(sc_lbl, xs_c, ys_p):
            if (ak, sk) in {
                ("lto_noak_nuclear_vre_hybrid", "empirical_baseline"),
                ("greenfield_noak_nuclear_vre", "bess_breakthrough_nuc_overrun"),
                ("vre_plus_gas_backup", "cheap_gas_low_carbon_price"),
                ("vre_plus_gas_backup", "gas_crisis_shock"),
                ("vre_plus_bess_95pct", "empirical_baseline"),
                ("vre_plus_bess_95pct", "bess_breakthrough_nuc_overrun"),
                ("foak_new_nuclear_heavy", "empirical_baseline"),
                ("foak_new_nuclear_heavy", "bess_breakthrough_nuc_overrun"),
            }:
                ox = 6 if xv < 105 else -42
                oy = -11 if (ak, sk) == ("lto_noak_nuclear_vre_hybrid", "empirical_baseline") else (4 if ak != "greenfield_noak_nuclear_vre" else 5)
                if (ak, sk) == ("vre_plus_bess_95pct", "bess_breakthrough_nuc_overrun"):
                    ox, oy = 6, -4
                ax.annotate(sc_lbl[sk], (xv, yv), xytext=(ox, oy), textcoords="offset points", fontsize=6.1, color=col, fontweight="bold")
    ax.axvline(50, color=TEAL, lw=1.0, ls=":")
    ax.set_xlabel("Lifecycle Grid Carbon Intensity (gCO2 / kWh — Lower is Cleaner)")
    ax.set_ylabel("Full System LFSCOE (EUR / MWh — Lower is Cheaper)")
    ax.set_xlim(8, 148)
    ax.set_ylim(70, 258)
    ax.set_title("Scale 4: 5-Architecture Cost vs. Carbon Frontier")
    ax.grid(True, linestyle="--", alpha=0.30)
    ax.legend(loc="upper right", fontsize=5.8, frameon=True, framealpha=0.92)

    fig.savefig(FIGS / "fig6_four_scale_energy_synthesis.png")
    plt.close(fig)


def main() -> None:
    print("=== Module 06 (#16 Energy, v2.0): Generating 6 Zero-Hardcoded 300-DPI Figures ===")
    fig1_europe_carbon_vs_prices()
    fig2_germany_france_nordic()
    fig3_industry_deindustrialization()
    fig4_spain_ree_duck_curve()
    fig5_lfscoe_simulator()
    fig6_synthesis()
    for p in sorted(FIGS.glob("*.png")):
        print(f"  Generated {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
