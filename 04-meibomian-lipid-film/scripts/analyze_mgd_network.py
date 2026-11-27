#!/usr/bin/env python3
"""Analyze the live Open Targets v4 + ChEMBL v3 + GTEx v2 18-gene MGD Target Network
and generate Publication-Grade Figure 3 (fig3_mgd_target_landscape_gtex.png).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_OT = ROOT / "data" / "raw" / "opentargets_mgd_network.json"
RAW_CHEMBL = ROOT / "data" / "raw" / "chembl_mgd_targets.json"
RAW_GTEX = ROOT / "data" / "raw" / "gtex_mgd_lipid_expression.json"
OUT_CURATED = ROOT / "data" / "curated"
OUT_FIGS = ROOT / "figures"


def main() -> None:
    ot = json.loads(RAW_OT.read_text())
    ch = json.loads(RAW_CHEMBL.read_text())["targets"]
    gtex = json.loads(RAW_GTEX.read_text())["genes"]

    rows = []
    for t in ot["targets"]:
        sym = t["symbol"]
        c = ch.get(sym, {})
        g = gtex.get(sym, {})
        top1 = g["top5_tissues"][0] if g.get("top5_tissues") else {"tissue": "N/A", "median_tpm": None}
        rows.append(
            {
                "symbol": sym,
                "module": t["module"],
                "role": t["role"],
                "ot_clinical_drugs": t["ot_clinical_drugs_count"],
                "ocular_drugs": len(t["ocular_clinical_drugs"]),
                "safety_liabilities": t["safety_liabilities_count"],
                "sm_tractable": t["sm_tractable"],
                "chembl_potent_ge6": c.get("potent_bioactivities_pchembl_ge_6", 0),
                "chembl_mechanisms": c.get("approved_mechanisms_count", 0),
                "gtex_top_tissue": top1["tissue"],
                "gtex_top_tpm": top1["median_tpm"],
                "example_drugs": ", ".join(t["example_drugs"][:4]),
            }
        )
    df = pd.DataFrame(rows)
    OUT_CURATED.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CURATED / "mgd_target_matrix.csv", index=False)
    print("=== 04-MGD 18-GENE TARGET MATRIX (Live Open Targets v4 + ChEMBL v3 + GTEx v2) ===")
    print(df[["symbol", "module", "ot_clinical_drugs", "ocular_drugs", "safety_liabilities", "chembl_potent_ge6", "gtex_top_tissue"]].to_string(index=False))

    # --- Figure 3: 2-Panel Publication-Grade Chart ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.2), dpi=220, gridspec_kw={"width_ratios": [1.22, 1.0]})

    mod_colors = {
        "meibogenesis_lipid":  "#0284c7",
        "hormonal_exocrine":   "#d97706",
        "keratinization":      "#9333ea",
        "reflex_inflammation": "#0d9488",
    }
    mod_labels = {
        "meibogenesis_lipid":  "Meibogenesis & Lipid Fluidity (oil recipe)",
        "hormonal_exocrine":   "Hormonal & Exocrine Gland Survival",
        "keratinization":      "Ductal Keratin Plugs & Retinoid Atrophy",
        "reflex_inflammation": "Tear Reflex & Ocular Inflammation",
    }

    # Panel A: Open Targets Safety Liabilities (log1p) vs ChEMBL Potent Chemical Space (log10(N+1))
    # Shaded zones:
    # 1. Undrugged Meibogenesis Chasm (y < 0.75, i.e., <= 4 potent ChEMBL ligands)
    ax1.axhspan(-0.35, 0.95, color="#fef3c7", alpha=0.50, zorder=0)
    ax1.text(3.78, 0.45, "UNDRUGGED CHASM\n(0–5 potent ligands in ChEMBL!)", fontsize=8.0, fontweight="bold", color="#92400e", ha="right", va="center")

    # 2. Clean Translational Sweet Spot (safety <= 2, potent >= 50)
    ax1.axvspan(-0.28, math.log1p(2.5), ymin=0.28, ymax=0.98, color="#dcfce7", alpha=0.50, zorder=0)
    ax1.text(0.45, 4.18, "CLEAN SWEET SPOT\n(0–2 safety flags + rich chemistry)", fontsize=8.0, fontweight="bold", color="#065f46", ha="center", va="top")

    # Custom non-overlapping label positions (dx, dy in data coords)
    offsets = {
        "ELOVL4":  (0.18,  0.48),
        "AWAT2":   (0.18,  0.16),
        "CYP4F22": (0.18, -0.22),
        "AQP5":    (0.85,  0.22),
        "KRT1":    (0.85, -0.22),
        "TGM1":    (0.22,  0.26),
        "SOAT1":   (0.24,  0.04),
        "ITGAL":   (0.24, -0.28),
        "PPIA":    (0.24,  0.14),
        "TRPM8":   (0.24,  0.34),
        "MMP9":    (0.18,  0.18),
        "SCD":     (0.16, -0.18),
        "RARA":    (0.18, -0.28),
        "CHRNA4":  (-0.32, -0.35),
        "PPARG":   (-0.62,  0.22),
        "CHRM3":   (-0.58, -0.32),
        "AR":      (-0.55,  0.04),
        "ESR1":    (-0.62,  0.28),
    }

    # Slight visual jitter ONLY for the 5 exact (0, 0) genes so every bubble is individually visible!
    zero_spread = {
        "ELOVL4":  (-0.08,  0.08),
        "AWAT2":   ( 0.00,  0.02),
        "CYP4F22": ( 0.08, -0.04),
        "AQP5":    (-0.05, -0.10),
        "KRT1":    ( 0.06,  0.10),
    }

    for _, r in df.iterrows():
        sym = r["symbol"]
        x = math.log1p(r["safety_liabilities"])
        y = math.log10(r["chembl_potent_ge6"] + 1.0)
        if sym in zero_spread:
            x += zero_spread[sym][0]
            y += zero_spread[sym][1]
        col = mod_colors[r["module"]]
        sz = 55 + 2.8 * min(60, r["ot_clinical_drugs"])
        ax1.scatter([x], [y], s=sz, color=col, alpha=0.90, edgecolor="white", linewidth=1.1, zorder=5)
        dx, dy = offsets.get(sym, (0.12, 0.12))
        bold = sym in ("SOAT1", "TRPM8", "ELOVL4", "AWAT2", "CYP4F22", "PPARG", "RARA", "CHRM3", "AR", "ESR1")
        extra = ""
        if sym == "SOAT1":
            extra = " (0 flags, 0 ocular trials!)"
        elif sym == "RARA":
            extra = " (retinoid toxicity)"
        ax1.annotate(
            f"{sym}{extra}",
            xy=(x, y), xytext=(x + dx, y + dy),
            fontsize=8.1, fontweight="bold" if bold else "normal",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8),
            zorder=7,
        )

    xticks_raw = [0, 1, 2, 5, 10, 20, 40]
    ax1.set_xticks([math.log1p(v) for v in xticks_raw])
    ax1.set_xticklabels([str(v) for v in xticks_raw], fontsize=8.8)
    ax1.set_yticks([0, 1, 2, 3, 4])
    ax1.set_yticklabels(["0", "10", "100", "1,000", "10,000"], fontsize=8.8)
    ax1.set_xlim(-0.28, 3.88)
    ax1.set_ylim(-0.35, 4.35)
    ax1.set_xlabel("Open Targets v4 Safety Liability Count (log-linear — lower is cleaner)", fontsize=9.3, fontweight="bold")
    ax1.set_ylabel("Potent ChEMBL Small-Molecule Ligands (pChEMBL >= 6)", fontsize=9.3, fontweight="bold")
    ax1.set_title("A. 18-Gene MGD Drug Landscape (Open Targets v4 + ChEMBL)\nCore Oil-Making Genes Sit in a Zero-Ligand Chasm; SOAT1 & TRPM8 Are Clean", fontsize=9.8, fontweight="bold", pad=10)
    ax1.grid(linestyle=":", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=8.5, label=mod_labels[k])
        for k, c in mod_colors.items()
    ]
    ax1.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.56, 0.19), fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: GTEx v2 Expression Bridge + Clinical Pipeline Comparison
    # Top half: GTEx Skin (holocrine lipid surrogate) vs Minor Salivary Gland for core MGD genes
    g_order = ["KRT1", "CYP4F22", "TGM1", "ELOVL4", "SCD", "RARA", "SOAT1", "AR", "AWAT2", "PPARG", "ESR1"]
    skin_vals = []
    sal_vals = []
    top_skin_flags = []
    for sym in g_order:
        td = gtex.get(sym, {}).get("all_tissues_tpm", {})
        sk = max(float(td.get("Skin_Sun_Exposed_Lower_leg", 0.0)), float(td.get("Skin_Not_Sun_Exposed_Suprapubic", 0.0)))
        sl = float(td.get("Minor_Salivary_Gland", 0.0))
        top_t = (gtex.get(sym, {}).get("top5_tissues") or [{}])[0].get("tissue", "")
        skin_vals.append(sk)
        sal_vals.append(sl)
        top_skin_flags.append("Skin" in top_t)

    y2 = np.arange(len(g_order))
    h = 0.36
    sk_p = [math.log10(v + 1.0) for v in skin_vals]
    sl_p = [math.log10(v + 1.0) for v in sal_vals]

    ax2.barh(y2 - h / 2, sk_p, height=h, color="#0284c7", alpha=0.92, label="Human Skin (sebaceous-rich lipid gland surrogate)")
    ax2.barh(y2 + h / 2, sl_p, height=h, color="#94a3b8", alpha=0.72, label="Minor Salivary Gland (exocrine control)")

    for i, (sv, sp, is_top) in enumerate(zip(skin_vals, sk_p, top_skin_flags)):
        txt = f"{sv:,.0f} TPM" if sv >= 100 else f"{sv:.1f} TPM"
        badge = "  (#1 in body!)" if is_top else ""
        ax2.text(sp + 0.07, i - h / 2, txt + badge, va="center", ha="left", fontsize=7.9,
                 fontweight="bold" if is_top else "normal", color="#0369a1" if is_top else "#334155")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(g_order, fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 5.55)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xticklabels(["0", "9", "99", "999", "10k TPM"], fontsize=8.5)
    ax2.set_xlabel("Median Expression — log10(TPM + 1) (GTEx v2, 54 Human Tissues)", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Live GTEx v2 Expression of MGD Lipid & Keratin Genes\nELOVL4, AWAT2, CYP4F22 & KRT1 Peak #1 in Human Skin", fontsize=9.8, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=7.7, frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout()
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIGS / "fig3_mgd_target_landscape_gtex.png", dpi=220)
    plt.close(fig)
    print(f"\nGenerated {OUT_FIGS / 'fig3_mgd_target_landscape_gtex.png'}")


if __name__ == "__main__":
    main()
