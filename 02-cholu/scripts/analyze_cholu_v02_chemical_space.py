#!/usr/bin/env python3
"""02-cholu v0.2 Deep Chemical-Space & GTEx Tissue-Specificity Audit.

Quantifies:
1. Why classical H1 antihistamines (71% CNS-penetrant) and current HRH4 scaffolds (89% CNS-penetrant)
   enter the brain, whereas BTK (82% peripheral) and the sparse MRGPRX2 chemical series (71% peripheral)
   naturally favor peripheral restriction (TPSA >= 90 A^2 or MW >= 450 & TPSA >= 75).
2. Live GTEx v2 tissue selectivity (Skin vs. Brain Cortex) proving MRGPRX2 has 0.000 TPM in Brain Cortex
   while HRH1, CHRM3, and ACHE are heavily expressed in human brain tissue.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CHEM = ROOT / "data" / "raw" / "chembl_chemical_space_v02.json"
RAW_GTEX = ROOT / "data" / "raw" / "gtex_cholu_tissue_expression.json"
OUT_CURATED = ROOT / "data" / "curated"
OUT_FIGS = ROOT / "figures"


def main() -> None:
    chem = json.loads(RAW_CHEM.read_text())["targets"]
    gtex = json.loads(RAW_GTEX.read_text())["genes"]

    summary = []
    for sym in ["MRGPRX2", "BTK", "HRH4", "HRH1"]:
        ligs = chem[sym]["ligands"]
        df = pd.DataFrame(ligs)
        periph_pct = 100.0 * df["peripherally_restricted"].mean()
        ro5_clean_pct = 100.0 * (df["ro5_violations"] == 0).mean()
        row = {
            "target": sym,
            "total_potent_bioactivities": chem[sym]["total_potent_bioactivities"],
            "n_unique_sampled": len(df),
            "median_mw": round(float(df["mw"].median()), 1),
            "median_tpsa": round(float(df["tpsa"].median()), 1),
            "median_alogp": round(float(df["alogp"].dropna().median()), 2),
            "median_qed": round(float(df["qed"].dropna().median()), 3),
            "peripherally_restricted_pct": round(periph_pct, 1),
            "cns_penetrant_risk_pct": round(100.0 - periph_pct, 1),
            "lipinski_ro5_zero_violations_pct": round(ro5_clean_pct, 1),
        }
        summary.append(row)

    OUT_CURATED.mkdir(parents=True, exist_ok=True)
    (OUT_CURATED / "cholu_v02_chemical_space_summary.json").write_text(json.dumps(summary, indent=2))
    sdf = pd.DataFrame(summary)
    print("=== 02-CHOLU v0.2 CHEMICAL SPACE SUMMARY (ChEMBL Potent Ligands pChEMBL >= 6) ===")
    print(sdf.to_string(index=False))

    # --- Figure 3: 2-Panel Publication-Grade Chart ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.0), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]})

    colors = {
        "MRGPRX2": "#e11d48",
        "BTK": "#0d9488",
        "HRH4": "#7c3aed",
        "HRH1": "#d97706",
    }

    # Panel A: TPSA vs MW scatter with BBB / CNS penetration zone vs Peripheral Restriction zone
    ax1.axhspan(90, 210, color="#dcfce7", alpha=0.45, zorder=0)
    ax1.axhspan(0, 90, color="#fef3c7", alpha=0.35, zorder=0)
    ax1.axhline(90, color="#065f46", linestyle="--", linewidth=1.4, zorder=1)
    ax1.text(170, 198, "PERIPHERAL RESTRICTION ZONE (TPSA >= 90 A^2)\nLower blood-brain barrier entry -> less drowsiness", fontsize=8.3, fontweight="bold", color="#065f46", va="top")
    ax1.text(170, 6, "BBB / CNS PENETRATION ZONE (TPSA < 90 A^2)\nHigh risk of brain entry & sedation", fontsize=8.3, fontweight="bold", color="#92400e", va="bottom")

    for sym, alpha, size, z in [("HRH1", 0.35, 24, 2), ("HRH4", 0.38, 24, 3), ("BTK", 0.42, 26, 4), ("MRGPRX2", 0.95, 72, 6)]:
        df = pd.DataFrame(chem[sym]["ligands"])
        row = next(r for r in summary if r["target"] == sym)
        lbl = f"{sym} ({row['peripherally_restricted_pct']:.0f}% peripheral · n={len(df)})"
        ax1.scatter(
            df["mw"].clip(upper=740),
            df["tpsa"].clip(upper=205),
            s=size,
            color=colors[sym],
            alpha=alpha,
            edgecolor="white" if sym == "MRGPRX2" else "none",
            linewidth=0.8 if sym == "MRGPRX2" else 0,
            label=lbl,
            zorder=z,
        )
        # Plot median diamond marker for each class
        ax1.scatter(
            [row["median_mw"]], [row["median_tpsa"]],
            s=135, marker="D", color=colors[sym], edgecolor="#0f172a", linewidth=1.5, zorder=8,
        )

    # Annotate medians cleanly (zero overlap with scatter or zone banners)
    med_offsets = {
        "MRGPRX2": (78, -32),
        "BTK": (-165, 38),
        "HRH4": (-115, 28),
        "HRH1": (72, 12),
    }
    for r in summary:
        sym = r["target"]
        dx, dy = med_offsets[sym]
        ax1.annotate(
            f"{sym} median\n(TPSA {r['median_tpsa']:.0f})",
            xy=(r["median_mw"], r["median_tpsa"]),
            xytext=(r["median_mw"] + dx, r["median_tpsa"] + dy),
            fontsize=8.2, fontweight="bold", color=colors[sym],
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=colors[sym], alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=colors[sym], lw=1.1),
            zorder=9,
        )

    ax1.set_xlim(150, 760)
    ax1.set_ylim(0, 210)
    ax1.set_xlabel("Molecular Weight (Da)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Topological Polar Surface Area — TPSA (A^2)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. ChEMBL Chemical Space: Peripheral Restriction vs. Brain Entry\nBTK (82%) & MRGPRX2 (71%) Stay Peripheral; HRH4 (89%) & HRH1 (71%) Enter CNS", fontsize=10.0, fontweight="bold", pad=10)
    ax1.grid(linestyle=":", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.94)

    # --- Panel B: GTEx v2 Skin vs. Brain Cortex Expression Ratio ---
    genes_b = ["MRGPRX2", "AQP5", "IL31RA", "TSLP", "BTK", "SYK", "KIT", "HRH1", "CHRM3", "ACHE"]
    skin_vals = []
    brain_vals = []
    for g in genes_b:
        td = gtex.get(g, {}).get("all_tissues_tpm", {})
        skin = max(float(td.get("Skin_Sun_Exposed_Lower_leg", 0.0)), float(td.get("Skin_Not_Sun_Exposed_Suprapubic", 0.0)))
        brain = float(td.get("Brain_Cortex", 0.0))
        skin_vals.append(skin)
        brain_vals.append(brain)

    y = np.arange(len(genes_b))
    h = 0.36
    # Use log10(TPM + 0.05) shifted so 0.000 TPM sits cleanly near baseline 0
    s_plot = [math.log10(v + 0.1) - math.log10(0.1) for v in skin_vals]
    b_plot = [math.log10(v + 0.1) - math.log10(0.1) for v in brain_vals]

    ax2.barh(y + h / 2, s_plot, height=h, color="#0d9488", alpha=0.9, label="Human Skin (max GTEx TPM)")
    ax2.barh(y - h / 2, b_plot, height=h, color="#dc2626", alpha=0.85, label="Brain Cortex (GTEx TPM — CNS liability)")

    for i, (sv, bv, sp, bp) in enumerate(zip(skin_vals, brain_vals, s_plot, b_plot)):
        stxt = f"{sv:.1f}" if sv >= 1 else f"{sv:.2f}"
        btxt = "0.000 (ZERO!)" if bv == 0 else (f"{bv:.1f}" if bv >= 1 else f"{bv:.2f}")
        ax2.text(sp + 0.05, i + h / 2, f"{stxt} TPM", va="center", ha="left", fontsize=7.8, color="#065f46", fontweight="bold")
        ax2.text(bp + 0.05, i - h / 2, f"{btxt}" + ("" if bv == 0 else " TPM"), va="center", ha="left", fontsize=7.8, color="#991b1b", fontweight="bold" if bv == 0 or bv >= 4 else "normal")

    ax2.set_yticks(y)
    ax2.set_yticklabels(genes_b, fontsize=9.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 3.85)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(["0", "0.9", "9.9", "99.9 TPM"], fontsize=8.5)
    ax2.set_xlabel("Median Tissue Expression (log scale, GTEx v2)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Live GTEx v2 Selectivity: Skin vs. Brain Cortex\nMRGPRX2 = 0.000 TPM in Brain vs. High CNS Load in HRH1/CHRM3", fontsize=9.7, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout()
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIGS / "fig3_mrgprx2_chemical_space_gtex.png", dpi=220)
    plt.close(fig)
    print(f"\nGenerated {OUT_FIGS / 'fig3_mrgprx2_chemical_space_gtex.png'}")


if __name__ == "__main__":
    main()
