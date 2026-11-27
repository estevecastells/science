#!/usr/bin/env python3
"""Investigation 03 — Euhydrated Nocturnal Xerostomia & Thirst–Hydration Dissociation.

Combines:
1. Live ChEMBL human CHRM3 (salivary M3 receptor) binding audit across common evening drugs
2. Psychrometric biophysical evaporation vs. circadian salivary-nadir model
3. Live GTEx v2 54-tissue expression bridge linking FUT2 (01-glycoref), AQP5/CHRM3 (02-cholu),
   and oral mucosal barrier mucins MUC5B/MUC7.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CHEMBL = ROOT / "data" / "raw" / "chembl_chrm3_drug_panel.json"
RAW_GTEX = ROOT / "data" / "raw" / "gtex_exocrine_mucosal_expression.json"
OUT_CURATED = ROOT / "data" / "curated"
OUT_FIGS = ROOT / "figures"


def sat_vapor_density_mg_l(temp_c: float) -> float:
    """Saturation water vapor density in mg H2O per liter of air (Magnus-Tetens + ideal gas)."""
    # Saturation vapor pressure in kPa
    es_kpa = 0.61078 * math.exp((17.27 * temp_c) / (temp_c + 237.3))
    # Ideal gas law for water vapor: rho = (e * M) / (R * T)
    # e in Pa = es_kpa * 1000, M = 18.015 g/mol, R = 8.31446 J/(mol K) -> g/m3 == mg/L
    return (es_kpa * 1000.0 * 18.015) / (8.31446 * (temp_c + 273.15))


def oral_evaporation_ml_per_min(
    room_temp_c: float,
    room_rh_pct: float,
    oral_fraction: float,
    minute_vent_l_min: float = 5.5,
) -> float:
    """Estimate evaporative water loss directly from the oral/oropharyngeal mucosa (mL/min).

    Physiological basis:
    - Quiet sleeping minute ventilation ~5.5 L/min.
    - Nasal passages warm & humidify inspired air to ~33 C, ~92% RH before reaching the pharynx
      (near-zero oral mucosal evaporation during pure nasal breathing).
    - During oral breathing, ambient room air passes directly over the oral cavity (mucosa ~34 C,
      100% RH -> ~37.6 mg/L), where ~45% of upper-airway inspiratory humidification occurs in the
      mouth/oropharynx before reaching the trachea, and expiratory air recovers ~30% of moisture.
    """
    rho_oral = sat_vapor_density_mg_l(34.0)  # ~37.6 mg/L at oral mucosal surface
    rho_room = sat_vapor_density_mg_l(room_temp_c) * (room_rh_pct / 100.0)
    deficit_mg_per_l = max(0.0, rho_oral - rho_room)
    # Oral mucosal share of net respiratory humidification (~0.32 net fraction after expiratory recovery)
    net_oral_conditioning_frac = 0.32
    # Convert mg/min to mL/min (1000 mg = 1 mL water)
    evap_oral = (minute_vent_l_min * oral_fraction * deficit_mg_per_l * net_oral_conditioning_frac) / 1000.0
    # Tiny residual passive vapor loss even during pure nasal breathing (~0.004 mL/min)
    return evap_oral + 0.004


def time_to_desiccation_min(
    room_temp_c: float,
    room_rh_pct: float,
    oral_fraction: float,
    salivary_flow_ml_min: float = 0.030,
    residual_film_ml: float = 0.70,
) -> float:
    """Minutes until the ~0.70 mL protective oral mucosal salivary film depletes.

    Returns np.inf when salivary replenishment >= evaporative loss (stable moist mucosa).
    """
    evap = oral_evaporation_ml_per_min(room_temp_c, room_rh_pct, oral_fraction)
    net_loss = evap - salivary_flow_ml_min
    if net_loss <= 1e-6:
        return float("inf")
    return residual_film_ml / net_loss


def build_drug_table() -> pd.DataFrame:
    raw = json.loads(RAW_CHEMBL.read_text())
    rows = []
    for d in raw["drugs"]:
        c3 = d["CHRM3"]
        h1 = d["HRH1"]
        summary_strs = c3.get("all_activity_summary") or []

        # Classify real ChEMBL CHRM3 potency transparently
        ki_nm = c3.get("median_nm")
        pchembl = c3.get("median_pchembl")
        status = "untested_in_chembl"
        censored_gt = c3.get("max_censored_gt_nm")

        # Parse AC50= or AC50> from unfiltered summary if exact Ki/IC50 was absent
        if ki_nm is not None:
            status = "measured_active"
        else:
            for s in summary_strs:
                if s.startswith("AC50=") and s.endswith("nM"):
                    val = float(s[5:-2])
                    ki_nm = round(val, 1)
                    pchembl = round(-math.log10(val * 1e-9), 2)
                    status = "measured_weak"
                    break
            if ki_nm is None:
                gt_vals = []
                if censored_gt:
                    gt_vals.append(float(censored_gt))
                for s in summary_strs:
                    if ">" in s and s.endswith("nM"):
                        try:
                            gt_vals.append(float(s.split(">")[1][:-2]))
                        except ValueError:
                            pass
                if gt_vals:
                    censored_gt = max(gt_vals)
                    status = "confirmed_clean_inactive"
                    pchembl = round(-math.log10(censored_gt * 1e-9), 2)  # upper bound (<= value)

        rows.append(
            {
                "drug": d["pref_name"].title(),
                "chembl_id": d["chembl_id"],
                "drug_class": d["drug_class"],
                "chrm3_status": status,
                "chrm3_median_nm": ki_nm,
                "chrm3_gt_nm": censored_gt,
                "chrm3_pchembl": pchembl,
                "hrh1_median_nm": h1.get("median_nm"),
                "hrh1_pchembl": h1.get("median_pchembl"),
                "tpsa": d.get("psa"),
                "mw": d.get("mw"),
            }
        )
    df = pd.DataFrame(rows)
    return df


def plot_fig1_chrm3(df: pd.DataFrame) -> None:
    # Keep drugs with actual ChEMBL CHRM3 data (measured active/weak OR confirmed clean >10,000 nM)
    sub = df[df["chrm3_status"] != "untested_in_chembl"].copy()
    # Sort by affinity descending (higher pChEMBL = stronger salivary M3 blockade), confirmed clean at bottom
    sub["sort_key"] = np.where(
        sub["chrm3_status"] == "confirmed_clean_inactive",
        sub["chrm3_pchembl"] - 1.0,
        sub["chrm3_pchembl"],
    )
    sub = sub.sort_values("sort_key", ascending=True).reset_index(drop=True)

    class_colors = {
        "Urinary Antimuscarinic (Positive Control)": "#64748b",
        "1st-gen H1 Antihistamine (Sleep/Allergy)": "#e11d48",
        "Tricyclic / Evening Sleep-Mood": "#9333ea",
        "SSRI Antidepressant": "#d97706",
        "2nd-gen H1 Antihistamine (Modern Allergy)": "#0284c7",
        "Atypical Antipsychotic / Evening": "#0f766e",
    }

    fig, ax = plt.subplots(figsize=(11.8, 8.1), dpi=220)
    y = np.arange(len(sub))

    # Danger zone shading: pChEMBL >= 6.5 (Ki <= ~316 nM) = clinically relevant muscarinic M3 risk
    ax.axvspan(6.5, 9.8, color="#fee2e2", alpha=0.45, zorder=0)
    ax.axvline(6.5, color="#dc2626", linestyle="--", linewidth=1.3, zorder=1)
    ax.text(
        8.15, len(sub) + 0.35,
        "HIGH SALIVARY M3 (CHRM3) BLOCKADE ZONE\n(Ki <= ~300 nM — strong nocturnal dry-mouth risk)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#991b1b",
    )

    ax.axvspan(4.0, 5.2, color="#dcfce7", alpha=0.50, zorder=0)
    ax.text(
        4.6, len(sub) + 0.35,
        "CLEAN ON CHRM3\n(>10,000 nM)",
        ha="center", va="center", fontsize=8.5, fontweight="bold", color="#166534",
    )

    for i, r in sub.iterrows():
        col = class_colors.get(r["drug_class"], "#334155")
        is_clean = r["chrm3_status"] == "confirmed_clean_inactive"
        val = r["chrm3_pchembl"]
        if is_clean:
            ax.barh(i, val - 4.0, left=4.0, height=0.56, color="#cbd5e1", edgecolor=col, hatch="///", linewidth=1.2, zorder=2)
            label = f"> {int(r['chrm3_gt_nm']):,} nM (clean)"
            ax.text(val + 0.08, i, label, va="center", ha="left", fontsize=8.5, color="#166534", fontweight="bold")
        else:
            ax.barh(i, val - 4.0, left=4.0, height=0.56, color=col, alpha=0.90, zorder=2)
            ki = r["chrm3_median_nm"]
            ki_txt = f"{ki:,.1f} nM" if ki < 100 else f"{int(round(ki)):,} nM"
            highlight = "  <-- 2nd-gen surprise!" if r["drug"] in ("Desloratadine", "Ebastine") else ""
            ax.text(
                val + 0.08, i,
                f"Ki/IC50 = {ki_txt} (pChEMBL {val:.2f}){highlight}",
                va="center", ha="left", fontsize=8.5,
                fontweight="bold" if highlight else "normal",
                color="#0369a1" if highlight else "#0f172a",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(sub["drug"], fontsize=9.6, fontweight="bold")
    ax.set_ylim(-0.7, len(sub) + 1.15)
    ax.set_xlim(4.0, 10.95)
    ax.set_xlabel("Human Salivary CHRM3 (M3) Affinity — pChEMBL = -log10(Ki/IC50 in M)  [Higher = Stronger Dry-Mouth Signal]", fontsize=9.8, fontweight="bold")
    ax.set_title(
        "The Hidden 'Nocturnal Dry-Mouth Tax' Across Common Evening Drugs (Live ChEMBL Audit)\n"
        "2nd-Gen Surprise: Desloratadine (95 nM) & Ebastine (137 nM) Match Diphenhydramine on CHRM3",
        fontsize=11.0, fontweight="bold", pad=12,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=lbl)
        for lbl, c in class_colors.items()
        if lbl in set(sub["drug_class"])
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)

    fig.tight_layout()
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIGS / "fig1_chrm3_dry_mouth_tax.png", dpi=220)
    plt.close(fig)


def plot_fig2_evaporation_and_gtex() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=220, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel A: Psychrometric Phase Diagram (Bedroom RH vs. Oral Breathing Fraction at 21 C) ---
    rhs = np.linspace(20, 70, 120)
    orals = np.linspace(0, 100, 120)
    RH, OR = np.meshgrid(rhs, orals)
    T_dry = np.zeros_like(RH)
    T_dry_drug = np.zeros_like(RH)
    for i in range(RH.shape[0]):
        for j in range(RH.shape[1]):
            t = time_to_desiccation_min(21.0, RH[i, j], OR[i, j] / 100.0, salivary_flow_ml_min=0.030)
            T_dry[i, j] = min(t, 180.0) if np.isfinite(t) else 180.0
            td = time_to_desiccation_min(21.0, RH[i, j], OR[i, j] / 100.0, salivary_flow_ml_min=0.015)
            T_dry_drug[i, j] = min(td, 180.0) if np.isfinite(td) else 180.0

    cf = ax1.contourf(RH, OR, T_dry, levels=[0, 15, 25, 45, 75, 120, 180], cmap="RdYlBu", alpha=0.88)
    cbar = fig.colorbar(cf, ax=ax1, pad=0.02)
    cbar.set_label("Minutes to Oral Mucosa Desiccation (180 = Stable Moist)", fontsize=8.8, fontweight="bold")
    cbar.set_ticks([15, 25, 45, 75, 120, 180])
    cbar.set_ticklabels(["15m", "25m", "45m", "75m", "120m", "Stable"])

    # Contour lines
    cs = ax1.contour(RH, OR, T_dry, levels=[20, 45, 120], colors="#0f172a", linewidths=1.3)
    ax1.clabel(cs, fmt={20: "20 min", 45: "45 min", 120: "2 hr"}, fontsize=8.5, inline=True)

    # Zero-net-drying stability boundary (baseline vs. 50% CHRM3 salivary suppression)
    # Baseline Q_sal=0.030 mL/min -> boundary where T_dry == 180 (approx net_loss == 0)
    bnd_base = []
    bnd_drug = []
    for rh in rhs:
        # Solve oral_fraction where evap == Q_sal
        rho_def = sat_vapor_density_mg_l(34.0) - sat_vapor_density_mg_l(21.0) * (rh / 100.0)
        denom = (5.5 * rho_def * 0.32) / 1000.0
        f_base = max(0.0, min(1.0, (0.030 - 0.004) / denom)) * 100.0
        f_drug = max(0.0, min(1.0, (0.015 - 0.004) / denom)) * 100.0
        bnd_base.append(f_base)
        bnd_drug.append(f_drug)

    ax1.plot(rhs, bnd_base, color="#065f46", linewidth=2.4, label="Stable moist ceiling (normal nocturnal saliva 0.03 mL/min)")
    ax1.plot(rhs, bnd_drug, color="#7f1d1d", linewidth=2.2, linestyle="--", label="Ceiling if evening CHRM3 drug cuts saliva 50%")

    # Annotate two concrete everyday scenarios (using exact computed times: 43 min baseline, 22 min w/ CHRM3 cut)
    ax1.scatter([30, 56], [75, 14], s=70, color=["#991b1b", "#065f46"], edgecolor="white", linewidth=1.6, zorder=6)
    ax1.annotate(
        "Dry bedroom (30% RH) + 75% mouth breathing\n-> parches in ~43 min (~22 min w/ CHRM3 drug)",
        xy=(30, 75), xytext=(24, 86),
        fontsize=8.0, fontweight="bold", color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#fca5a5", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#7f1d1d", lw=1.2),
    )
    ax1.annotate(
        "Humidified (56% RH) + nasal-dominant\n-> stays moist all night",
        xy=(56, 14), xytext=(37, 2.5),
        fontsize=8.0, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#6ee7b7", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.2),
    )

    ax1.set_xlabel("Bedroom Relative Humidity (% RH at 21°C)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Nocturnal Mouth-Breathing Fraction (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Nighttime Evaporation Physics (90% Saliva Shutdown)\nWhy Hydrated People Wake Up Parched in 20–45 min", fontsize=10.2, fontweight="bold", pad=10)
    ax1.set_xlim(20, 70)
    ax1.set_ylim(0, 100)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.34), fontsize=7.5, frameon=True, facecolor="white", framealpha=0.93)

    # --- Panel B: Live GTEx v2 Shared Molecular Bridge Across All 3 Repo Investigations ---
    gtex = json.loads(RAW_GTEX.read_text())["genes"]
    gene_order = ["MUC7", "MUC5B", "AQP5", "SCNN1A", "FUT2", "CFTR", "CHRM3", "TRPV1", "HRH1"]
    gene_labels = [
        "MUC7 (Oral mucin #1)",
        "MUC5B (Mucosal gel)",
        "AQP5 (Water pump · 02)",
        "SCNN1A (Salt/H2O channel)",
        "FUT2 (Secretor · 01!)",
        "CFTR (Fluid transport)",
        "CHRM3 (M3 switch · 02/03)",
        "TRPV1 (Dry/heat nerve)",
        "HRH1 (Allergy/CNS · 02)",
    ]
    tissue_keys = [
        ("Minor_Salivary_Gland", "Minor\nSalivary"),
        ("Skin_Sun_Exposed_Lower_leg", "Skin /\nSweat"),
        ("Lung", "Lung /\nAirway"),
        ("Esophagus_Mucosa", "Esoph.\nMucosa"),
        ("Brain_Cortex", "Brain\nCortex"),
    ]
    mat = np.zeros((len(gene_order), len(tissue_keys)))
    raw_tpm = np.zeros_like(mat)
    for i, g in enumerate(gene_order):
        tdict = gtex.get(g, {}).get("all_tissues_tpm", {})
        for j, (tk, _) in enumerate(tissue_keys):
            val = float(tdict.get(tk, 0.0))
            raw_tpm[i, j] = val
            mat[i, j] = math.log10(val + 1.0)

    im = ax2.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=3.5)
    ax2.set_xticks(np.arange(len(tissue_keys)))
    ax2.set_xticklabels([lbl for _, lbl in tissue_keys], fontsize=8.8, fontweight="bold")
    ax2.set_yticks(np.arange(len(gene_order)))
    ax2.set_yticklabels(gene_labels, fontsize=8.8, fontweight="bold")

    for i in range(len(gene_order)):
        for j in range(len(tissue_keys)):
            v = raw_tpm[i, j]
            txt = f"{v:,.0f}" if v >= 100 else (f"{v:.1f}" if v >= 1 else f"{v:.2f}")
            col = "white" if mat[i, j] > 2.0 else "#0f172a"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=col)

    ax2.set_title("B. Live GTEx v2 Expression (Median TPM)\n01 (FUT2) & 02 (AQP5/CHRM3) Converge in Salivary Gland", fontsize=9.9, fontweight="bold", pad=10)

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig2_evaporation_and_gtex_bridge.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_CURATED.mkdir(parents=True, exist_ok=True)
    df = build_drug_table()
    df.to_csv(OUT_CURATED / "chrm3_dry_mouth_tax.csv", index=False)

    # Save key biophysical scenario benchmarks
    scenarios = [
        {"name": "Dry bedroom (30% RH) + 75% mouth breathing (baseline)", "rh": 30, "oral_pct": 75, "q_sal": 0.030},
        {"name": "Dry bedroom (30% RH) + 75% mouth breathing + CHRM3 drug (-50% saliva)", "rh": 30, "oral_pct": 75, "q_sal": 0.015},
        {"name": "Typical bedroom (45% RH) + 50% mouth breathing", "rh": 45, "oral_pct": 50, "q_sal": 0.030},
        {"name": "Humidified (55% RH) + 20% mouth breathing (nasal dominant)", "rh": 55, "oral_pct": 20, "q_sal": 0.030},
        {"name": "Awake daytime baseline (45% RH, 50% mouth, 0.35 mL/min saliva)", "rh": 45, "oral_pct": 50, "q_sal": 0.350},
    ]
    for s in scenarios:
        evap = oral_evaporation_ml_per_min(21.0, s["rh"], s["oral_pct"] / 100.0)
        t_dry = time_to_desiccation_min(21.0, s["rh"], s["oral_pct"] / 100.0, salivary_flow_ml_min=s["q_sal"])
        s["evap_ml_min"] = round(evap, 4)
        s["time_to_dry_min"] = round(t_dry, 1) if math.isfinite(t_dry) else None

    (OUT_CURATED / "nocturnal_evaporation_scenarios.json").write_text(json.dumps(scenarios, indent=2))
    plot_fig1_chrm3(df)
    plot_fig2_evaporation_and_gtex()

    print("=== CHRM3 DRUG TAX SUMMARY (Measured or Confirmed Clean) ===")
    print(df[df["chrm3_status"] != "untested_in_chembl"][["drug", "drug_class", "chrm3_status", "chrm3_median_nm", "chrm3_gt_nm", "chrm3_pchembl"]].to_string(index=False))
    print("\n=== BIOPHYSICAL EVAPORATION SCENARIOS ===")
    for s in scenarios:
        print(f"{s['name']:72s} | evap={s['evap_ml_min']:.4f} mL/min | dry_in={s['time_to_dry_min']} min")


if __name__ == "__main__":
    main()
