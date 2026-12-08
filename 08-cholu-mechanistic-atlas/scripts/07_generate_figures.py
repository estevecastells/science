#!/usr/bin/env python3
"""Module 07 — Publication-Grade 300-DPI Figure Generator for `08-cholu-mechanistic-atlas`.

Generates 7 multi-panel figures (each visually QA'd for zero overlap, clipping, or legend collision):
  - Fig 1 (`fig01_eccrine_singlecell_landscape.png`): Multi-cohort human eccrine single-cell & bulk atlas
    (GSE305684 paired AIGA pre/post 18,409 cells, GSE221927 13,584 healthy eccrine cells,
     GSE130973 16,062 skin cells L-R mast-cell crosstalk, GSE193125 forensic sign-verified bulk, CSU orthogonality)
  - Fig 2 (`fig02_finngen_gwas_genetics_gtex.png`): FinnGen R12 Cholinergic Urticaria (21.3M variants)
    Manhattan, QQ (lambda_GC=1.0094), Zero-Overlap Deconvolved Urticaria->CholU Replication,
    Analytic GWAS Power Curve (110-310x ascertainment gap), & GTEx v8 #1-in-Skin Selectivity
  - Fig 3 (`fig03_faers_chrm3_pharmacovigilance.png`): 21.05M-Report openFDA FAERS x ChEMBL CHRM3
    Dose-Response vs Null Hyperhidrosis Control, Sweat-Shutdown Forest Plot, & Indication-Clean CholU Forest Plot
  - Fig 4 (`fig04_mgl1304_evolution_disulfide_boltz2.png`): MGL_1304 (PF38094/ROW1) 5-Disulfide Topology,
    5-Species Malassezia Conservation & Sweat-to-Dermis pH Polarity Flip, Boltz-2 Mutational Collapse
  - Fig 5 (`fig05_mgl1304_ppi_and_4receptor_boltz2.png`): Boltz-2 Direct Receptor PPI Calibration (vs IL-33:IL1RL1)
    & 96-Complex Dual-Axis 4-Receptor Drug Selectivity Matrix (HRH1, CHRM3, BTK, MRGPRX2) vs ChEMBL Ground Truth
  - Fig 6 (`fig06_biophysical_bifurcation_paradox.png`): Coupled Peri-Eccrine Biophysical ODE 2D Phase Diagram,
    Virtual N=1,000 RemIND Trial Reproduction, 4x Anticholinergic Paradox, & 15-Day Sweat-Therapy Hysteresis
  - Fig 7 (`fig07_clinical_trials_endotype_framework.png`): Live ClinicalTrials.gov v2 Landscape &
    Unified Two-Axis Precision Research Taxonomy of Cholinergic Urticaria
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})

C_A = "#1d4ed8"      # Axis A (IgE/BTK/MGL_1304)
C_B = "#dc2626"      # Axis B (Anhidrotic/CHRM3/MRGPRX2)
C_EM = "#059669"     # Recovery / Clean / Dual
C_AMB = "#d97706"    # Intermediate / Warning
C_SL = "#475569"     # Slate neutral
C_PUR = "#7c3aed"    # Structural / Proteotoxic


def panel_tag(ax, label: str, x: float = -0.13, y: float = 1.13) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=13.5, fontweight="bold", color="#0f172a", va="top", ha="left")


def fig01_eccrine_singlecell() -> None:
    print("[Fig 1] Generating fig01_eccrine_singlecell_landscape.png...", flush=True)
    de305 = pd.read_csv(PROC / "gse305684_eccrine_secretory_de.csv")
    strat = pd.read_csv(PROC / "gse305684_eccrine_subtype_stratified_de.csv")
    de193 = pd.read_csv(PROC / "gse193125_anhidrotic_sweat_gland_de.csv")
    csu = pd.read_csv(PROC / "csu_meta_lesional_de.csv")
    g221 = pd.read_csv(PROC / "gse221927_eccrine_compartments.csv")
    lr130 = pd.read_csv(PROC / "gse130973_eccrine_mast_crosstalk.csv")
    panel = pd.read_csv(PROC / "cross_cohort_mechanistic_panel.csv")

    fig = plt.figure(figsize=(15.6, 11.4))
    gs = gridspec.GridSpec(2, 1, hspace=0.42, height_ratios=[1.0, 1.08])
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.32, width_ratios=[1.08, 1.0])
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.66, width_ratios=[0.96, 1.12])

    # Panel A: Subtype-Stratified Within-Dark Secretory Volcano (eliminates Clear/Dark biopsy confounding!)
    ax = fig.add_subplot(gs_top[0, 0])
    panel_tag(ax, "A", x=-0.12, y=1.13)
    df = strat[strat["subtype"] == "Dark_Secretory"].copy()
    df["mlog10_fdr"] = -np.log10(np.clip(df["fdr_pool"].values, 1e-55, 1.0))
    non = df[~df["both_sig_concordant"]]
    up = df[df["both_sig_concordant"] & (df["delta_log_pool"] > 0.25)]
    dn = df[df["both_sig_concordant"] & (df["delta_log_pool"] < -0.25)]

    ax.scatter(non["delta_log_pool"], non["mlog10_fdr"], s=8, c="#cbd5e1", alpha=0.5, rasterized=True, label=f"Other ({len(non):,})")
    ax.scatter(up["delta_log_pool"], up["mlog10_fdr"], s=28, c=C_B, alpha=0.88, edgecolors="white", lw=0.4, label=f"Concordant UP in Anhidrotic ({len(up)})")
    ax.scatter(dn["delta_log_pool"], dn["mlog10_fdr"], s=32, c=C_A, alpha=0.92, edgecolors="white", lw=0.4, label=f"Concordant DOWN in Anhidrotic ({len(dn)})")
    ax.axvline(0, color="#64748b", ls="--", lw=0.8)
    ax.axhline(-math.log10(0.05), color="#94a3b8", ls=":", lw=0.8)

    ann_genes = {
        "HSPB1": (1.60, 47.2, (1.12, 51.5)),
        "B2M": (1.39, 41.9, (1.48, 39.5)),
        "HSPA1A": (1.37, 37.3, (1.48, 33.5)),
        "HSPA1B": (1.13, 25.3, (1.42, 26.5)),
        "DNAJB1": (0.96, 21.8, (1.30, 19.5)),
        "SAA1": (0.77, 25.6, (0.35, 31.5)),
        "HSPA6": (0.57, 13.1, (0.85, 13.0)),
        "BAG3": (0.33, 4.6, (0.75, 6.2)),
        "BHLHE40": (0.28, 5.6, (0.04, 13.8)),
        "XBP1": (-0.61, 25.6, (-1.28, 25.5)),
        "ALOX15B": (-0.26, 30.9, (-1.18, 34.5)),
        "TTC6": (-0.26, 15.8, (-1.15, 17.2)),
    }
    for g, (_, _, xy_txt) in ann_genes.items():
        sub = df[df["gene"] == g]
        if sub.empty:
            continue
        x0 = float(sub["delta_log_pool"].iloc[0])
        y0 = float(sub["mlog10_fdr"].iloc[0])
        ax.annotate(
            g, xy=(x0, y0), xytext=xy_txt, fontsize=7.9, fontweight="bold",
            color=C_B if x0 > 0 else C_A,
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.65),
        )
    ax.text(
        0.025, 0.03,
        "Clear/Dark Audit (GSE305684):\n"
        "AIGA1 flipped 89%→8% Clear;\n"
        "within-Dark removes bias.\n"
        "Within-Clear: HSPB1↑, HSPA6↑,\n"
        "HSPA5 (ER BiP)↓ concordant.",
        transform=ax.transAxes, fontsize=7.0, va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec="#cbd5e1", alpha=0.95),
    )
    ax.set_xlim(-1.62, 1.98)
    ax.set_ylim(-1.5, 56.5)
    ax.set_xlabel("Within-Dark Eccrine Secretory Δlog₁p(CP10K) (Pre Anhidrotic − Post)")
    ax.set_ylabel("-log₁₀(BH-FDR)")
    ax.set_title("GSE305684 Subtype-Stratified Eccrine scRNA-seq\n(Within Pure Dark Secretory: 1,360 Pre vs 363 Post Cells)", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.6, loc="upper left")

    # Panel B: GSE221927 Healthy Isolated Human Eccrine Compartments Heatmap (13,584 cells)
    ax = fig.add_subplot(gs_top[0, 1])
    panel_tag(ax, "B", x=-0.12, y=1.13)
    comps = ["Eccrine_Clear_Secretory", "Eccrine_Dark_Secretory", "Eccrine_Duct", "Eccrine_Myoepithelial", "Endothelial", "Fibroblast"]
    comp_lbls = ["Clear\nSecretory\n(n=661)", "Dark\nSecretory\n(n=2,395)", "Eccrine\nDuct\n(n=236)", "Myo-\nepithelial\n(n=544)", "Endo-\nthelial\n(n=480)", "Fibro-\nblast\n(n=291)"]
    genes_b = ["CHRM3", "AQP5", "ANO1", "SLC12A2", "DCD", "PIP", "SCGB2A2", "KRT77", "CFTR", "CLDN3", "OCLN", "ACTA2", "KITLG", "IL33", "CCL2"]
    piv = g221.pivot(index="gene", columns="compartment", values="mean_log1p_cp10k").reindex(index=genes_b, columns=comps).fillna(0.0)
    piv_norm = piv.div(piv.max(axis=1).replace(0, 1.0), axis=0)
    im = ax.imshow(piv_norm.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(comps)))
    ax.set_xticklabels(comp_lbls, fontsize=8)
    ax.set_yticks(range(len(genes_b)))
    ax.set_yticklabels(genes_b, fontsize=8.5, fontweight="bold")
    for i in range(len(genes_b)):
        for j in range(len(comps)):
            val = piv.values[i, j]
            if val >= 0.05:
                txt_col = "white" if piv_norm.values[i, j] > 0.62 else "#0f172a"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.8, color=txt_col)
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Row-scaled expression (values = mean log1p CP10K)", fontsize=8)
    ax.set_title("GSE221927 Healthy Human Eccrine Sweat Gland scRNA-seq\n(13,584 Cells: Receptor & Tight-Junction Compartmentalization)", pad=10)

    # Panel C: 6-Cohort Orthogonality Heatmap (AIGA Dark scRNA vs AIGA Bulk vs CSU Wheals)
    ax = fig.add_subplot(gs_bot[0, 0])
    panel_tag(ax, "C", x=-0.16, y=1.13)
    genes_c = ["XBP1", "HSPA5", "FOXA1", "AZGP1", "OR51A7", "OR51E2", "CHRM3", "HSPB1", "HSPA1A", "HSPA6", "DNAJB1", "SAA1", "IL6", "CCL2", "SELE", "ICAM1", "HDC", "IL1RL1"]
    m305_dk = df.set_index("gene")["log2fc_pool"].to_dict()
    m305_pl = de305.set_index("gene")["log2fc_pre_vs_post"].to_dict()
    m193 = de193.set_index("gene")["log2fc_anhid_vs_hid"].to_dict()
    m725 = csu.set_index("gene")["GSE72540_lfc_ls_vs_ns"].to_dict()
    m571 = csu.set_index("gene")["GSE57178_lfc_ls_vs_ns"].to_dict()
    p_idx = panel.set_index("gene")
    raw_rows = []
    for g in genes_c:
        v0 = m305_dk.get(g, m305_pl.get(g, p_idx.loc[g, "log2fc_pre_vs_post"] if g in p_idx.index else np.nan))
        v1 = m193.get(g, p_idx.loc[g, "log2fc_anhid_vs_hid"] if g in p_idx.index else np.nan)
        v2 = m725.get(g, p_idx.loc[g, "GSE72540_lfc_ls_vs_ns"] if g in p_idx.index else np.nan)
        v3 = m571.get(g, p_idx.loc[g, "GSE57178_lfc_ls_vs_ns"] if g in p_idx.index else np.nan)
        raw_rows.append([v0, v1, v2, v3])
    raw_mat = np.array(raw_rows, dtype=float)
    mat_c = np.nan_to_num(raw_mat, nan=0.0)
    im2 = ax.imshow(np.clip(mat_c, -3.5, 3.5), cmap="RdBu_r", aspect="auto", vmin=-3.5, vmax=3.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["GSE305684\nAIGA Dark Sec.\n(scRNA)", "GSE193125\nAIGA Bulk\n(Eccrine*)", "GSE72540\nCSU Wheal\n(Skin)", "GSE57178\nCSU Lesion\n(Skin)"], fontsize=7.8)
    ax.set_yticks(range(len(genes_c)))
    ax.set_yticklabels(genes_c, fontsize=8.3, fontweight="bold")
    for i in range(len(genes_c)):
        for j in range(4):
            rv = raw_mat[i, j]
            if not np.isnan(rv):
                txt_col = "white" if abs(rv) > 1.75 else "#0f172a"
                ax.text(j, i, f"{rv:+.1f}", ha="center", va="center", fontsize=7.1, color=txt_col)
    cb2 = plt.colorbar(im2, ax=ax, fraction=0.045, pad=0.025)
    cb2.set_label("log₂FC (Disease/Ctrl, ±3.5)", fontsize=7.8)
    ax.set_title("6-Cohort Orthogonality: Eccrine Stress vs CSU Wheals\n(*GSE193125 Group B Anhidrotic vs Group A Verified)", pad=10)

    # Panel D: GSE130973 Sender-Only 1,000-Perm + BH-FDR Niche -> Dermal Mast Cell Crosstalk
    ax = fig.add_subplot(gs_bot[0, 1])
    panel_tag(ax, "D", x=-0.22, y=1.13)
    mc_lr = lr130[lr130["receiver"] == "Mast_Cell"].copy()
    short_sender = {
        "Eccrine_Secretory": "Ecc. Sec.",
        "Eccrine_Duct": "Ecc. Duct",
        "Myoepithelial_SMC": "Myoepith./SMC",
        "Endothelial": "Endothelial",
        "Fibroblast": "Fibroblast",
        "Keratinocyte": "Keratinocyte",
        "Myeloid": "Myeloid",
    }
    mc_lr["pair"] = mc_lr["sender"].map(lambda s: short_sender.get(s, s.replace("_", " "))) + " → " + mc_lr["ligand"] + ":" + mc_lr["receptor"]
    keep_lr = mc_lr[~((mc_lr["ligand"] == "MIF") & (mc_lr["sender"].isin(["Fibroblast", "Myeloid", "Keratinocyte"])))].head(10).iloc[::-1]
    fdr_col = "fdr_perm" if "fdr_perm" in keep_lr.columns else "p_perm"
    cols_d = [C_B if fv < 0.05 else (C_A if "Eccrine" in s else "#64748b") for fv, s in zip(keep_lr[fdr_col], keep_lr["sender"])]
    y_pos = np.arange(len(keep_lr))
    ax.barh(y_pos, keep_lr["lr_score"].values, color=cols_d, height=0.68, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(keep_lr["pair"].values, fontsize=8.0, fontweight="bold")
    for k, (sc_v, fv) in enumerate(zip(keep_lr["lr_score"], keep_lr[fdr_col])):
        sig = f"  ★ FDR={fv:.3f}" if fv < 0.05 else f"  (FDR={fv:.2f})"
        ax.text(sc_v + 0.02, k, f"{sc_v:.2f}{sig}", va="center", fontsize=7.6, fontweight="bold" if fv < 0.05 else "normal", color="#0f172a")
    ax.set_xlim(0, 2.02)
    ax.set_xlabel("Ligand–Receptor Score (√[mean L × mean R], GSE130973; rec ≥10%)")
    ax.set_title("Peri-Eccrine & Vascular Niche → Dermal Mast-Cell Crosstalk\n(16,062 Skin Cells; Sender-Only 1,000-Perm ★ BH-FDR < 0.05)", pad=10)

    fig.suptitle("Figure 1 | Multi-Cohort Human Eccrine Sweat-Gland & Cutaneous Mast-Cell Transcriptomics Atlas (6 GEO Cohorts: 48,055 Cells + 56 Biopsies)", fontsize=12.2, fontweight="bold", y=0.985)
    fig.savefig(FIGS / "fig01_eccrine_singlecell_landscape.png", bbox_inches="tight")
    plt.close(fig)


def fig02_finngen_gwas_gtex() -> None:
    print("[Fig 2] Generating fig02_finngen_gwas_genetics_gtex.png...", flush=True)
    manh = pd.read_csv(PROC / "finngen_cholu_manhattan_1mb.csv")
    qq = pd.read_csv(PROC / "finngen_cholu_qq.csv")
    rep = pd.read_csv(PROC / "finngen_urticaria_to_cholu_replication.csv")
    pwr = pd.read_csv(PROC / "finngen_cholu_power_grid.csv")
    gtex = pd.read_csv(PROC / "gtex_v8_cholu_54tissue_selectivity.csv")
    m2 = json.loads((PROC / "module02_genetics_summary.json").read_text())

    fig = plt.figure(figsize=(15.8, 11.0))
    gs = gridspec.GridSpec(2, 3, hspace=0.48, wspace=0.40, width_ratios=[1.38, 1.0, 1.06])

    # Panel A (top-left spanning 2 cols): FinnGen R12 CholU (L50.5) Manhattan Plot (21.3M variants, 1-Mb bins)
    ax = fig.add_subplot(gs[0, :2])
    panel_tag(ax, "A", x=-0.075, y=1.14)
    manh["chrom_num"] = manh["chrom"].astype(str).replace({"X": "23"}).astype(int)
    manh = manh.sort_values(["chrom_num", "pos"]).reset_index(drop=True)
    offsets = {}
    cur = 0
    ticks, tlabels = [], []
    for c in sorted(manh["chrom_num"].unique()):
        sub = manh[manh["chrom_num"] == c]
        offsets[c] = cur
        maxp = int(sub["pos"].max())
        ticks.append(cur + maxp / 2.0)
        tlabels.append("X" if c == 23 else str(c))
        cur += maxp + 25_000_000
    manh["x"] = manh.apply(lambda r: offsets[r["chrom_num"]] + r["pos"], axis=1)
    colors = [C_A if c % 2 == 1 else "#64748b" for c in manh["chrom_num"]]
    ax.scatter(manh["x"], manh["mlogp"], c=colors, s=11, alpha=0.82, rasterized=True)
    ax.axhline(-math.log10(5e-8), color=C_B, ls="--", lw=1.0, label="Genome-wide sig. (p = 5×10⁻⁸)")
    ax.axhline(5.0, color=C_AMB, ls=":", lw=1.0, label="Suggestive (p = 1×10⁻⁵)")
    top_com = pd.read_csv(PROC / "finngen_cholu_loci_p1e5_common.csv").head(5)
    for k, r in top_com.iterrows():
        cn = 23 if str(r["chrom"]) == "X" else int(r["chrom"])
        x0 = offsets.get(cn, 0) + int(r["pos"])
        y0 = float(r["mlogp"])
        gname = str(r["nearest_gene"]).split(",")[0]
        dy = 0.55 if k % 2 == 0 else 0.95
        ax.annotate(gname, xy=(x0, y0), xytext=(x0, min(y0 + dy, 7.65)), ha="center", fontsize=7.8, fontweight="bold", color=C_B,
                    arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6))
    ax.set_xticks(ticks)
    ax.set_xticklabels(tlabels, fontsize=7.5)
    ax.set_ylim(0, 8.2)
    ax.set_xlabel("Chromosome (GRCh38)")
    ax.set_ylabel("-log₁₀(P)")
    ax.set_title("FinnGen R12 Cholinergic Urticaria GWAS (ICD-10 L50.5; n=186 Cases / 519,870 Cohort; 21.3M Variants)", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8, loc="upper right")

    # Panel B (top-right): QQ Plot
    ax = fig.add_subplot(gs[0, 2])
    panel_tag(ax, "B", x=-0.16, y=1.15)
    ax.plot([0, 7.5], [0, 7.5], ls="--", color=C_B, lw=1.0, label="Null expectation")
    ax.scatter(qq["exp_mlogp"], qq["obs_mlogp"], s=14, c=C_A, alpha=0.85, label="Observed (21.3M)")
    ax.set_xlim(0, 7.6)
    ax.set_ylim(0, 7.6)
    ax.set_xlabel("Expected -log₁₀(P)")
    ax.set_ylabel("Observed -log₁₀(P)")
    ax.set_title("QQ Calibration Audit\n(λ_GC = 1.0094, Zero Inflation)", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8, loc="upper left")

    # Panel C (bottom-left): Strict Zero-Overlap & Selection-/MHC-Audited Urticaria -> CholU Replication
    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "C", x=-0.16, y=1.18)
    leaked = rep[~rep["passes_nonoverlap_p1e5"]]
    strict_com_non_gws = rep[rep["passes_nonoverlap_p1e5"] & rep["is_mhc_collapsed_lead"] & rep["is_common_se05"] & (~rep["passes_nonoverlap_gws"])]
    gws_mhc_col = rep[rep["passes_nonoverlap_gws"] & rep["is_mhc_collapsed_lead"]]
    gws_extra_mhc = rep[rep["passes_nonoverlap_gws"] & (~rep["is_mhc_collapsed_lead"])]

    ax.axhline(0, color="#94a3b8", lw=0.8)
    ax.axvline(0, color="#94a3b8", lw=0.8)
    ax.scatter(leaked["urt_nonoverlap_beta"], leaked["cholu_beta"], s=18, marker="x", c="#cbd5e1", alpha=0.85, label=f"Selection-leaked removed (n={len(leaked)})")
    ax.scatter(strict_com_non_gws["urt_nonoverlap_beta"], strict_com_non_gws["cholu_beta"], s=24, c="#64748b", alpha=0.68, label=f"Strict common non-GWS (n={len(strict_com_non_gws)})")
    ax.scatter(gws_extra_mhc["urt_nonoverlap_beta"], gws_extra_mhc["cholu_beta"], s=42, marker="D", facecolors="none", edgecolors=C_AMB, lw=1.3, zorder=4, label=f"Collapsed MHC LD loci (n={len(gws_extra_mhc)})")
    ax.errorbar(gws_mhc_col["urt_nonoverlap_beta"], gws_mhc_col["cholu_beta"], yerr=gws_mhc_col["cholu_se"], fmt="o", ms=7, color=C_B, ecolor="#fca5a5", elinewidth=1.2, capsize=2.5, zorder=5, label=f"Strict GWS MHC-collapsed ({int(gws_mhc_col['same_dir_nonoverlap'].sum())}/{len(gws_mhc_col)})")

    rep_m2 = m2["finngen_urticaria_to_cholu_replication"]
    s_gws = rep_m2["strict_gws_mhc_collapsed"]
    s_com = rep_m2["strict_p1e5_common_mhc_collapsed"]
    xs = np.linspace(-0.28, 0.28, 50)
    ax.plot(xs, s_gws["ivw_slope_cholu_on_urt"] * xs, color=C_B, lw=1.5, ls="-", label=f"GWS (n=5) IVW={s_gws['ivw_slope_cholu_on_urt']:.2f} (p={s_gws['ivw_p']:.3f})")
    ax.plot(xs, s_com["ivw_slope_cholu_on_urt"] * xs, color=C_A, lw=1.4, ls="--", label=f"Strict n=40 IVW={s_com['ivw_slope_cholu_on_urt']:.2f} (p={s_com['ivw_p']:.4f})")
    custom_c = {
        "HLA-DQA1": (-0.032, -0.32, "right"),
        "IP6K3": (0.018, 0.14, "left"),
        "TPSB2": (0.022, -0.22, "left"),
        "CBLB": (0.025, 0.34, "left"),
        "GCSAML": (0.025, -0.34, "left"),
        "OR10J3": (-0.095, 0.26, "right"),
    }
    for _, r in rep[rep["passes_nonoverlap_gws"]].iterrows():
        gn = str(r["gene"]).split(",")[0]
        if gn in custom_c:
            dx, dy, ha = custom_c[gn]
            ax.annotate(gn, xy=(r["urt_nonoverlap_beta"], r["cholu_beta"]),
                        xytext=(r["urt_nonoverlap_beta"] + dx, r["cholu_beta"] + dy),
                        fontsize=7.4, fontweight="bold" if r["is_mhc_collapsed_lead"] else "normal",
                        color="#0f172a" if r["is_mhc_collapsed_lead"] else C_AMB, ha=ha,
                        arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.6))
    ax.set_xlim(-0.34, 0.36)
    ax.set_ylim(-1.12, 1.38)
    ax.set_xlabel("Inverse-Variance Deconvolved Non-Overlap Urticaria β")
    ax.set_ylabel("Cholinergic Urticaria Effect β (L50.5)")
    ax.set_title(f"Zero-Overlap Replication (Selection/MHC-Audited)\n(Common n={s_com['n_loci']} IVW={s_com['ivw_slope_cholu_on_urt']:.2f}, p={s_com['ivw_p']:.4f}; GWS n=5 p={s_gws['ivw_p']:.3f})", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.6, loc="upper left")

    # Panel D (bottom-middle): Analytic Power Curves exposing 110-310x Biobank Ascertainment Gap
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "D", x=-0.18, y=1.15)
    sub_p = pwr[pwr["maf"] == 0.25]
    pal = {186: C_B, 500: C_AMB, 1000: C_PUR, 2500: C_A, 5000: C_EM}
    for nc in [186, 500, 1000, 2500, 5000]:
        s = sub_p[sub_p["n_cases"] == nc].sort_values("odds_ratio")
        lbl = f"n={nc:,}" + (" (FinnGen)" if nc == 186 else "")
        ax.plot(s["odds_ratio"], s["power_5e8"] * 100, marker="o", ms=4.5, lw=2.0 if nc == 186 else 1.5, color=pal[nc], label=lbl)
    ax.axhline(80, color="#475569", ls="--", lw=0.9)
    ax.text(2.95, 82, "80% Power", ha="right", fontsize=8, color="#475569")
    ax.set_xlabel("True Allelic Odds Ratio (MAF = 0.25)")
    ax.set_ylabel("Statistical Power (%)")
    ax.set_title("Biobank Ascertainment Gap Audit\n(0.036% Coded vs 4–11% True Prev.)", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.4, loc="lower right")
    ax.set_ylim(-3, 105)

    # Panel E (bottom-right): GTEx v8 54-Tissue Skin Selectivity (Rank #1-in-Skin highlight)
    ax = fig.add_subplot(gs[1, 2])
    panel_tag(ax, "E", x=-0.22, y=1.15)
    top_g = gtex.sort_values(["skin_rank_of_54", "skin_to_brain_ratio"], ascending=[True, False]).head(12).iloc[::-1]
    y_g = np.arange(len(top_g))
    log_rat = np.log10(np.maximum(top_g["skin_to_brain_ratio"].values, 0.01))
    cols_g = [C_EM if rk == 1 else (C_A if ax_s == "Axis_A_IgE_BTK" else C_AMB) for rk, ax_s in zip(top_g["skin_rank_of_54"], top_g["axis"])]
    ax.barh(y_g, log_rat, color=cols_g, height=0.68)
    ax.axvline(0, color="#334155", lw=0.8)
    ax.set_yticks(y_g)
    ax.set_yticklabels([f"{g} (#{rk})" for g, rk in zip(top_g["gene"], top_g["skin_rank_of_54"])], fontsize=8.1, fontweight="bold")
    for k, (lr, rat, rk) in enumerate(zip(log_rat, top_g["skin_to_brain_ratio"], top_g["skin_rank_of_54"])):
        tag = " #1 SKIN" if rk == 1 else ""
        ax.text(max(lr, 0) + 0.08, k, f"{rat:,.0f}×{tag}" if rat >= 10 else f"{rat:.1f}×", va="center", fontsize=7.3, fontweight="bold" if rk == 1 else "normal")
    ax.set_xlim(-0.5, 6.4)
    ax.set_xlabel("log₁₀((Skin Max + 0.01) / (Brain Cortex + 0.01))")
    ax.set_title("GTEx v8 54-Tissue Skin Selectivity\n(Green = #1 Tissue in Human Body)", pad=10)

    fig.suptitle("Figure 2 | First Full-Genome Population-Genetic Audit of Cholinergic Urticaria (FinnGen R12 L50.5) & GTEx v8 Tissue Architecture", fontsize=12.5, fontweight="bold", y=0.985)
    fig.savefig(FIGS / "fig02_finngen_gwas_genetics_gtex.png", bbox_inches="tight")
    plt.close(fig)


def fig03_faers_chrm3() -> None:
    print("[Fig 3] Generating fig03_faers_chrm3_pharmacovigilance.png...", flush=True)
    df = pd.read_csv(PROC / "faers_chembl_chrm3_audit.csv")
    m3 = json.loads((PROC / "module03_faers_chembl_summary.json").read_text())
    dt = m3["chrm3_dose_response_tests"]

    fig = plt.figure(figsize=(15.6, 10.4))
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.36)

    # Panel A: Dose-Response Scatter (ChEMBL CHRM3 pChEMBL vs log2 FAERS Sweat-Shutdown ROR; hollow = right-censored)
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "A", x=-0.12, y=1.14)
    sub = df[df["CHRM3_pchembl"].notna() & (~df["drug_class"].isin(["CAI_SweatBlock", "Cholinergic_Agonist", "Urticaria_Immuno", "BTK_Inhibitor"])) & (df["faers_n_total"] >= 500)].copy()
    sub["log2_ror"] = np.log2(sub["ror_sweat_shutdown"].values + 0.1)
    cls_col = {"Muscarinic_Antag": C_B, "CNS_Psych": C_PUR, "H1_1st_Gen": C_AMB, "H1_2nd_Gen": C_A}
    cls_lbl = {"Muscarinic_Antag": "Muscarinic Antag.", "CNS_Psych": "CNS Psych (No Urt.)", "H1_1st_Gen": "1st-Gen H1", "H1_2nd_Gen": "2nd-Gen H1"}
    for cl, col in cls_col.items():
        s_ex = sub[(sub["drug_class"] == cl) & (~sub["CHRM3_censored_low"])]
        s_cn = sub[(sub["drug_class"] == cl) & (sub["CHRM3_censored_low"])]
        if not s_ex.empty:
            ax.scatter(s_ex["CHRM3_pchembl"], s_ex["log2_ror"], s=58, c=col, edgecolors="white", lw=0.7, alpha=0.92, label=cls_lbl[cl], zorder=4)
        if not s_cn.empty:
            ax.scatter(s_cn["CHRM3_pchembl"], s_cn["log2_ror"], s=58, facecolors="white", edgecolors=col, lw=1.6, alpha=0.95, zorder=4)
    ax.scatter([], [], s=48, facecolors="white", edgecolors="#334155", lw=1.4, label="Right-censored (>nM)")
    ex = sub[~sub["CHRM3_censored_low"]]
    m_sl, m_ic = np.polyfit(ex["CHRM3_pchembl"], ex["log2_ror"], 1)
    xs = np.linspace(4.5, 10.6, 50)
    ax.plot(xs, m_sl * xs + m_ic, color="#0f172a", ls="--", lw=1.3, zorder=3)
    ax.axhline(math.log2(1.1), color="#94a3b8", ls=":", lw=0.9)
    label_offsets = {
        "Glycopyrrolate": (-0.28, 0.42), "Benztropine": (-0.85, 0.38), "Oxybutynin": (0.14, -0.42),
        "Amitriptyline": (-0.70, 0.38), "Tolterodine": (-0.52, -0.78), "Olanzapine": (-0.86, 0.85),
        "Clozapine": (0.16, 0.52), "Desloratadine": (-0.78, 0.45), "Diphenhydramine": (-0.95, -0.55),
        "Tiotropium": (-0.85, 0.38), "Paroxetine": (0.12, 0.36), "Cetirizine": (0.12, -0.58), "Fexofenadine": (0.12, 0.42),
    }
    for _, r in sub.iterrows():
        if r["drug"] in label_offsets:
            dx, dy = label_offsets[r["drug"]]
            ax.annotate(r["drug"], xy=(r["CHRM3_pchembl"], r["log2_ror"]),
                        xytext=(r["CHRM3_pchembl"] + dx, r["log2_ror"] + dy),
                        fontsize=7.3, fontweight="bold" if r["drug"] in ("Glycopyrrolate", "Oxybutynin", "Amitriptyline", "Olanzapine", "Desloratadine", "Fexofenadine") else "normal",
                        arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.55))
    ax.set_ylim(float(sub["log2_ror"].min()) - 0.90, float(sub["log2_ror"].max()) + 1.15)
    ax.text(0.025, 0.965,
            f"All non-CAI (n={dt['n_drugs_all_incl_censored']}): ρ = {dt['spearman_chrm3_vs_sweat_shutdown_all']:+.3f} (p = {dt['spearman_p_all']:.3f})\n"
            f"Exact CHRM3 (n={dt['n_drugs_exact_only']}): ρ = {dt['spearman_chrm3_vs_sweat_shutdown_exact']:+.3f} (p = {dt['spearman_p_exact']:.3f})\n"
            f"Non-urticaria (n={dt['non_urticaria_n']}): ρ = {dt['non_urticaria_chrm3_vs_sweat_shutdown_rho']:+.3f} (p = {dt['non_urticaria_chrm3_vs_sweat_shutdown_p']:.3f})\n"
            f"Excl. Muscarinics (n={dt['non_muscarinic_sensitivity_n']}): ρ = {dt['non_muscarinic_chrm3_vs_sweat_shutdown_rho']:+.3f} (NS; class-driven)",
            transform=ax.transAxes, fontsize=7.2, va="top", bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#cbd5e1"))
    ax.set_xlabel("Experimental Human ChEMBL CHRM3 Affinity (pChEMBL; hollow = censored)")
    ax.set_ylabel("log₂(FAERS Sweat-Shutdown ROR + 0.1)")
    ax.set_title("Human CHRM3 Potency vs Real-World Sweat Shutdown\n(21.05M openFDA FAERS Reports; Class-Stratified Audit)", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.0, loc="lower right")

    # Panel B: Opposite-Sign Specificity Control (CHRM3 pChEMBL vs Hyperhidrosis ROR = NULL!)
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "B", x=-0.12, y=1.14)
    sub["log2_hyper"] = np.log2(sub["ror_hyperhidrosis"].values + 0.1)
    for cl, col in cls_col.items():
        s = sub[sub["drug_class"] == cl]
        if not s.empty:
            ax.scatter(s["CHRM3_pchembl"], s["log2_hyper"], s=52, c=col, edgecolors="white", lw=0.7, alpha=0.85, label=cls_lbl[cl])
    ax.axhline(math.log2(1.1), color="#94a3b8", ls=":", lw=0.9)
    for _, r in sub[sub["drug"].isin(["Paroxetine", "Clozapine", "Oxybutynin", "Glycopyrrolate", "Amitriptyline", "Diphenhydramine"])].iterrows():
        ax.annotate(r["drug"], xy=(r["CHRM3_pchembl"], r["log2_hyper"]),
                    xytext=(r["CHRM3_pchembl"] + 0.08, r["log2_hyper"] + 0.18), fontsize=7.5)
    ax.text(0.03, 0.96,
            f"Negative Specificity Control (Hyperhidrosis, n=128,935 reports):\n"
            f"Spearman ρ = {dt['specificity_ctrl_chrm3_vs_hyperhidrosis_rho']:+.3f} (p = {dt['specificity_ctrl_hyperhidrosis_p']:.3f}, NULL)\n"
            f"CHRM3 gradient is specific to sweat shutdown, not reporting volume.",
            transform=ax.transAxes, fontsize=7.7, va="top", bbox=dict(boxstyle="round,pad=0.35", fc="#f0fdf4", ec="#86efac"))
    ax.set_xlabel("Experimental Human ChEMBL CHRM3 Affinity (pChEMBL)")
    ax.set_ylabel("log₂(FAERS Hyperhidrosis ROR + 0.1)")
    ax.set_title("Opposite-Sign Pharmacodynamic Specificity Control\n(CHRM3 Affinity Does NOT Predict Hyperhidrosis)", pad=10)

    # Panel C: Forest Plot — Top FDR-Significant Sweat-Shutdown Drugs (CHRM3 + CA2/CA12 dual pathways!)
    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "C", x=-0.16, y=1.14)
    top_s = pd.DataFrame(m3["top_sweat_shutdown_signals"]).head(11).iloc[::-1]
    y_s = np.arange(len(top_s))
    c_map = {"Muscarinic_Antag": C_B, "CAI_SweatBlock": C_AMB, "CNS_Psych": C_PUR, "H1_2nd_Gen": C_A, "H1_1st_Gen": "#0284c7"}
    cens_map = df.set_index("drug")["CHRM3_censored_low"].to_dict()
    for k, (_, r) in enumerate(top_s.iterrows()):
        col = c_map.get(r["drug_class"], C_SL)
        ax.errorbar(r["ror_sweat_shutdown"], k,
                    xerr=[[r["ror_sweat_shutdown"] - r["ci_lo_shut"]], [r["ci_hi_shut"] - r["ror_sweat_shutdown"]]],
                    fmt="o", ms=7, color=col, ecolor=col, elinewidth=1.6, capsize=3)
        if r["drug_class"] == "CAI_SweatBlock":
            m3_tag = "CA2/12"
        elif pd.notna(r["CHRM3_nm"]):
            nm_v = float(r["CHRM3_nm"])
            pfx = ">" if bool(cens_map.get(r["drug"], False)) else ""
            m3_tag = f"M3={pfx}{nm_v:.2f}nM" if nm_v < 10 else f"M3={pfx}{nm_v:.0f}nM"
        else:
            m3_tag = r["drug_class"].replace("_", " ")
        ax.text(r["ci_hi_shut"] * 1.12, k, f"ROR {r['ror_sweat_shutdown']:.1f} (n={int(r['a_sweat_shutdown'])}) [{m3_tag}]", va="center", fontsize=7.4)
    ax.axvline(1.0, color="#334155", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 860)
    ax.set_yticks(y_s)
    ax.set_yticklabels(top_s["drug"].values, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Reporting Odds Ratio (95% CI, log scale)")
    ax.set_title("Two Independent Human Sweat-Shutdown Channels in FAERS\n(Red = CHRM3 Blockers | Amber = CA2/CA12 Inhibitors)", pad=10)

    # Panel D: Forest Plot — Indication-Clean Drug-Induced Cholinergic Urticaria (Matched Denominators!)
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "D", x=-0.16, y=1.14)
    top_c = pd.DataFrame(m3["top_indication_clean_cholu_signals"]).head(9).iloc[::-1]
    y_c = np.arange(len(top_c))
    for k, (_, r) in enumerate(top_c.iterrows()):
        is_non_derm = r["drug_class"] == "CNS_Psych"
        col = C_B if is_non_derm else "#64748b"
        ax.errorbar(r["ror_cholu_clean"], k,
                    xerr=[[r["ror_cholu_clean"] - r["ci_lo_clean"]], [r["ci_hi_clean"] - r["ror_cholu_clean"]]],
                    fmt="s" if is_non_derm else "o", ms=7, color=col, ecolor=col, elinewidth=1.6, capsize=3)
        tag = f"★ Non-Derm M3={r['CHRM3_pchembl']:.2f}" if is_non_derm else "Residual atopy/urt. ind."
        ax.text(r["ci_hi_clean"] * 1.12, k, f"ROR {r['ror_cholu_clean']:.1f} (n={int(r['a_cholu_ind_clean'])}) — {tag}",
                va="center", fontsize=7.4, fontweight="bold" if is_non_derm else "normal", color=C_B if is_non_derm else "#334155")
    ax.axvline(1.0, color="#334155", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 1100)
    ax.set_yticks(y_c)
    ax.set_yticklabels(top_c["drug"].values, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Matched Indication-Filtered Reporting Odds Ratio (95% CI, log scale)")
    ax.set_title("Drug-Induced Cholinergic Urticaria (Matched Non-Urticaria FAERS)\n(Red Squares = Zero-Urticaria-Indication CHRM3 Antipsychotics)", pad=10)

    fig.suptitle("Figure 3 | 21.05-Million-Report openFDA FAERS × ChEMBL Pharmacovigilance Audit of Sweat Shutdown & Drug-Induced CholU", fontsize=12.5, fontweight="bold", y=0.985)
    fig.savefig(FIGS / "fig03_faers_chrm3_pharmacovigilance.png", bbox_inches="tight")
    plt.close(fig)


def fig04_mgl1304_structural() -> None:
    print("[Fig 4] Generating fig04_mgl1304_evolution_disulfide_boltz2.png...", flush=True)
    sa = pd.read_csv(PROC / "boltz2_suite_a_mgl1304.csv")
    orth = pd.read_csv(PROC / "mgl1304_malassezia_orthologs.csv")
    id_mat = pd.read_csv(PROC / "mgl1304_malassezia_identity_matrix.csv", index_col=0)
    m5 = json.loads((PROC / "module05_boltz2_summary.json").read_text())
    af = m5.get("afdb_vs_boltz2_mgl1304_validation", {})

    fig = plt.figure(figsize=(15.6, 10.6))
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.38)

    # Panel A: Linear-to-3D Disulfide Architecture Diagram of MGL_1304 (PF38094 / ROW1)
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "A", x=-0.10, y=1.14)
    ax.add_patch(plt.Rectangle((1, 0.35), 28, 0.30, fc="#cbd5e1", ec="#475569", lw=1.2))
    ax.text(15, 0.50, "Signal\n(1–29)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#334155")
    ax.add_patch(plt.Rectangle((30, 0.35), 153, 0.30, fc="#dbeafe", ec=C_A, lw=1.5))
    ax.text(106.5, 0.50, "Mature 17-kDa Allergen (PF38094 / ROW1, 30–183)", ha="center", va="center", fontsize=7.25, fontweight="bold", color="#1e3a8a")
    ax.annotate("Conserved Kex2 'RR'\nCleavage (5/5 spp.)", xy=(29.5, 0.35), xytext=(29.5, 0.04),
                ha="center", fontsize=8, fontweight="bold", color=C_B,
                arrowprops=dict(arrowstyle="->", color=C_B, lw=1.6))
    arcs = [
        (45, 68, 0.25, C_A),
        (101, 183, 0.68, C_B),
        (136, 157, 0.38, C_PUR),
        (154, 173, 0.28, C_EM),
        (158, 164, 0.14, C_AMB),
    ]
    for c1, c2, h, col in arcs:
        t = np.linspace(0, np.pi, 60)
        xm = 0.5 * (c1 + c2)
        rx = 0.5 * (c2 - c1)
        ax.plot(xm - rx * np.cos(t), 0.65 + h * np.sin(t), color=col, lw=2.0)
        ax.scatter([c1, c2], [0.65, 0.65], s=32, color=col, zorder=5)
    ax.text(56.5, 0.95, "C45–C68\n(2.03 Å)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_A)
    ax.text(142.0, 1.37, "C101–C183 C-Term Staple (2.03 Å)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_B)
    ax.text(132.0, 1.08, "C136–C157", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_PUR)
    ax.annotate("C154–C173", xy=(167.0, 0.91), xytext=(178.0, 1.13), ha="left", va="center", fontsize=7.4, fontweight="bold", color=C_EM,
                arrowprops=dict(arrowstyle="-", color=C_EM, lw=0.8))
    ax.annotate("C158–C164", xy=(162.5, 0.78), xytext=(186.0, 0.85), ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_AMB,
                arrowprops=dict(arrowstyle="-", color=C_AMB, lw=0.8))
    if af:
        ax.text(0.98, 0.04, f"Cross-Model Validation (Boltz-2 vs AFDB):\nCα RMSD = {af.get('ca_rmsd_vs_afdb_a',0):.2f} Å | TM-score = {af.get('tm_score_vs_afdb',0):.3f}\nAll 10/10 Cysteines locked in 5/5 Disulfides",
                transform=ax.transAxes, fontsize=7.25, ha="right", va="bottom", bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd"))
    ax.set_xlim(-2, 224)
    ax.set_ylim(-0.08, 1.54)
    ax.set_yticks([])
    ax.set_xlabel("MGL_1304 Residue Position (UniProt A8PX28)")
    ax.set_title("Atomic 5-Disulfide Staple Topology of MGL_1304\n(Explaining Why Linear Peptides & Reducing E. coli Fail IgE Binding)", pad=10)

    # Panel B: 5-Species Human-Skin Malassezia Identity & 3D Structural Conservation
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "B", x=-0.20, y=1.14)
    sp_short = ["M. globosa\n(A8PX28)", "M. restricta\n(A0A3G2S4X5)", "M. sympodialis\n(O93972)", "M. furfur\n(A0ABY8ETV4)", "M. pachyderm.\n(A0A0N0RRY9)"]
    im = ax.imshow(id_mat.values, cmap="Blues", vmin=60, vmax=100, aspect="auto")
    ax.set_xticks(range(5))
    ax.set_xticklabels(sp_short, fontsize=7.6, rotation=15, ha="right")
    ax.set_yticks(range(5))
    ax.set_yticklabels(sp_short, fontsize=8, fontweight="bold")
    for i in range(5):
        for j in range(5):
            v = id_mat.values[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white" if v > 82 else "#0f172a")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Mature 17-kDa Sequence Identity (%)")
    ax.set_title("5-Species Human-Skin Malassezia Pan-Allergen Family\n(10/10 Cysteines & Kex2 'RR' Site Conserved Across All 5 Species)", pad=10)

    # Panel C: Acid-Mantle (pH 4.5) -> Ductal (pH 5.5) -> Active Thermal Sweat (pH 6.2) -> Dermis (pH 7.4)
    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "C", x=-0.12, y=1.14)
    x = np.arange(len(orth))
    w = 0.20
    ax.bar(x - 1.5 * w, orth["charge_sweat_ph45"], width=w, color=C_AMB, label="Acid-Mantle (pH 4.5)")
    ax.bar(x - 0.5 * w, orth["charge_sweat_ph55"], width=w, color="#94a3b8", label="Ductal Sweat (pH 5.5)")
    if "charge_sweat_ph62" in orth.columns:
        ax.bar(x + 0.5 * w, orth["charge_sweat_ph62"], width=w, color="#60a5fa", label="Active Sweat (pH 6.2)")
    ax.bar(x + 1.5 * w, orth["charge_dermis_ph74"], width=w, color=C_A, label="Dermis (pH 7.4)")
    ax.axhline(0, color="#0f172a", lw=0.9)
    for k, r in orth.iterrows():
        ax.text(k - 1.5 * w, r["charge_sweat_ph45"] + 0.25, f"{r['charge_sweat_ph45']:+.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_AMB)
        y_d = r["charge_dermis_ph74"] - 0.30 if r["charge_dermis_ph74"] < -0.5 else r["charge_dermis_ph74"] - 0.45
        ax.text(k + 1.5 * w, y_d, f"{r['charge_dermis_ph74']:+.1f}", ha="center", va="top", fontsize=6.9, fontweight="bold", color=C_A)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("Malassezia ", "M. ") for s in orth["species"]], fontsize=8.1, fontweight="bold")
    ax.set_ylim(-8.8, 10.6)
    ax.set_ylabel("Net Protein Charge (Disulfide-Locked State)")
    ax.set_title("Acid-Mantle (pH 4.5) → Active Sweat (6.2) → Dermis (7.4) Charge\n(4/5 Species Strongly Anionic in Dermis; M. furfur Near-Neutral)", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.2, loc="upper left", ncol=2)

    # Panel D: Boltz-2 GPU Suite A Mutational Ablation & NW-Aligned Ortholog Fold Fidelity
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "D", x=-0.24, y=1.14)
    sa_ord = sa.iloc[::-1].reset_index(drop=True)
    y_a = np.arange(len(sa_ord))
    grp_col = {"MGL_WT": C_EM, "Malassezia_Orth": C_A, "MGL_CysKO": C_AMB, "MGL_Trunc": C_B}
    cols_a = [grp_col.get(g, C_SL) for g in sa_ord["group"]]
    ax.barh(y_a, sa_ord["ptm"].values, color=cols_a, height=0.68, alpha=0.9)
    ax.set_yticks(y_a)
    clean_lbls = [
        j.replace("MGL_01_", "").replace("MGL_02_", "").replace("MGL_03_", "").replace("MGL_04_", "")
         .replace("MGL_05_", "").replace("MGL_06_", "").replace("MGL_07_", "").replace("MGL_08_", "")
         .replace("MGL_09_", "").replace("MGL_10_", "").replace("MGL_11_", "").replace("MGL_12_", "").replace("MGL_13_", "")
         .replace("_", " ")
        for j in sa_ord["job_id"]
    ]
    ax.set_yticklabels(clean_lbls, fontsize=8, fontweight="bold")
    for k, r in sa_ord.iterrows():
        nat_ss = int(r["n_native_disulfides"]) if "n_native_disulfides" in r and pd.notna(r["n_native_disulfides"]) else int(r["n_disulfides_formed"])
        non_ss = int(r["n_non_native_disulfides"]) if "n_non_native_disulfides" in r and pd.notna(r["n_non_native_disulfides"]) else 0
        ss_s = f"{nat_ss}/5 (+{non_ss}m)" if non_ss > 0 else f"{nat_ss}/5"
        tm_s = f" | TM={r['tm_score_vs_wt']:.2f}" if "tm_score_vs_wt" in r and pd.notna(r["tm_score_vs_wt"]) else ""
        ax.text(r["ptm"] + 0.018, k, f"pTM={r['ptm']:.2f} | S-S={ss_s}{tm_s}", va="center", fontsize=7.0)
    ax.set_xlim(0, 1.64)
    ax.set_xlabel("Boltz-2 Predicted Fold Confidence (pTM; NW-Aligned Native S–S)")
    ax.set_title("GPU Boltz-2 Structural Ablation & 5-Species Orthologs\n(All 4 Orthologs RMSD ≤ 0.64 Å; Core 65–145 = 0/5 Native S–S)", pad=10)

    fig.suptitle("Figure 4 | First Atomic 3D & Evolutionary Dissection of Fungal Sweat Allergen MGL_1304 (Boltz-2 GPU Suite A)", fontsize=12.5, fontweight="bold", y=0.985)
    fig.savefig(FIGS / "fig04_mgl1304_evolution_disulfide_boltz2.png", bbox_inches="tight")
    plt.close(fig)


def fig05_ppi_and_4receptor() -> None:
    print("[Fig 5] Generating fig05_mgl1304_ppi_and_4receptor_boltz2.png...", flush=True)
    sb = pd.read_csv(PROC / "boltz2_suite_b_ppi.csv").sort_values("iptm", ascending=True)
    sc = pd.read_csv(PROC / "boltz2_suite_c_4receptor_drugs.csv")
    piv_prob = pd.read_csv(PROC / "boltz2_selectivity_matrix_prob.csv", index_col=0)
    piv_pic50 = pd.read_csv(PROC / "boltz2_selectivity_matrix_pic50.csv", index_col=0)
    m5 = json.loads((PROC / "module05_boltz2_summary.json").read_text())

    fig = plt.figure(figsize=(17.0, 11.2))
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.54, width_ratios=[1.20, 1.04])

    # Panel A (left spanning both rows): 24 Drugs x 4 Receptors Boltz-2 3D Affinity Matrix
    ax = fig.add_subplot(gs[:, 0])
    panel_tag(ax, "A", x=-0.16, y=1.045)
    drug_order = [
        "Cetirizine", "Levocetirizine", "Fexofenadine", "Bilastine",
        "Desloratadine", "Ebastine", "Loratadine", "Rupatadine", "Ketotifen",
        "Hydroxyzine", "Diphenhydramine", "Cyproheptadine", "Promethazine", "Doxepin",
        "Olanzapine", "Clozapine", "Oxybutynin", "Glycopyrrolate",
        "Remibrutinib", "Rilzabrutinib", "Fenebrutinib", "Ibrutinib",
        "EP262", "Pilocarpine",
    ]
    rec_order = ["HRH1_dICL3", "CHRM3_dICL3", "BTK_KD", "MRGPRX2"]
    mat_p = piv_prob.reindex(index=drug_order, columns=rec_order).values
    mat_ic = piv_pic50.reindex(index=drug_order, columns=rec_order).values
    im = ax.imshow(mat_p, cmap="magma_r", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["HRH1\n(Wheal)", "CHRM3\n(Eccrine Off-Target)", "BTK Kinase\n(Axis A Brake)", "MRGPRX2\n(Axis B Bypass)"], fontsize=8.4, fontweight="bold")
    ax.set_yticks(range(len(drug_order)))
    ax.set_yticklabels(drug_order, fontsize=8.5, fontweight="bold")
    for sep in [3.5, 8.5, 13.5, 17.5, 21.5]:
        ax.axhline(sep, color="white", lw=2.0)
    for i in range(len(drug_order)):
        for j in range(4):
            pr = mat_p[i, j]
            ic = mat_ic[i, j]
            if not np.isnan(pr):
                txt_col = "white" if pr > 0.58 else "#0f172a"
                ax.text(j, i, f"P={pr:.2f}\n({ic:.1f})", ha="center", va="center", fontsize=6.7, fontweight="bold" if pr >= 0.70 else "normal", color=txt_col)
    cb = plt.colorbar(im, ax=ax, fraction=0.036, pad=0.025)
    cb.set_label("Boltz-2 Binding Probability P(bind)  [text: pred. pIC50]", fontsize=8.3)
    ax.set_title("GPU Boltz-2 4-Receptor 3D Flexible Co-Folding Atlas (96 Complexes)\n(24 Clinically Pivotal CholU / Sweat-Axis Drugs)", pad=10)

    # Panel B (top-right): Suite B Direct Receptor PPI Calibration + 3D Membrane-Topology Orientation Audit!
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "B", x=-0.28, y=1.14)
    y_b = np.arange(len(sb))
    ppi_short = {
        "PPI_05_POSCTRL_IL33_x_IL1RL1": "IL-33 : IL1RL1\n(Pos. Control)",
        "PPI_02_MGL1304_x_FCER1A": "MGL_1304 : FCER1A\n(IgE-Occluded D2)",
        "PPI_03_MGL1304_x_CHRM3": "MGL_1304 : CHRM3\n(IC/GSGS Artifact)",
        "PPI_01_MGL1304_x_MRGPRX2": "MGL_1304 : MRGPRX2\n(N-Tail Non-Binder)",
        "PPI_04_MGL1304_x_TLR2": "MGL_1304 : TLR2\n(Non-Binder)",
    }
    for k, (_, r) in enumerate(sb.iterrows()):
        jid = r["job_id"]
        if "POSCTRL" in jid:
            ax.barh(k, r["iptm"], color=C_EM, height=0.60)
            note = f"ipTM={r['iptm']:.3f} ({int(r['n_heavy_contacts_4p5a'])} cts)"
        elif "CHRM3" in jid:
            ax.barh(k, r["iptm"], color="#e2e8f0", edgecolor=C_B, hatch="///", lw=1.2, height=0.60)
            note = f"ipTM={r['iptm']:.3f} [IC/GSGS ARTIFACT]"
        elif "FCER1A" in jid:
            ax.barh(k, r["iptm"], color=C_AMB, alpha=0.85, height=0.60)
            note = f"ipTM={r['iptm']:.3f} [IgE-occluded D2]"
        else:
            ax.barh(k, r["iptm"], color=C_SL, height=0.60)
            note = f"ipTM={r['iptm']:.3f} ({int(r['n_heavy_contacts_4p5a'])} cts)"
        ax.text(r["iptm"] + 0.018, k, note, va="center", fontsize=7.5,
                fontweight="bold" if ("POSCTRL" in jid or "CHRM3" in jid) else "normal",
                color=C_B if "CHRM3" in jid else "#0f172a")
    ax.axvline(0.50, color=C_B, ls="--", lw=1.0, label="Moderate interface line (ipTM=0.50)")
    ax.set_yticks(y_b)
    ax.set_yticklabels([ppi_short.get(j, j) for j in sb["job_id"]], fontsize=7.8, fontweight="bold")
    ax.set_xlim(0, 1.54)
    ax.set_xlabel("Boltz-2 Interface Predicted TM-Score (ipTM)")
    ax.set_title("Direct Receptor PPI Screen & 3D Membrane-Topology Audit\n(CHRM3 Flagged Cytoplasmic Artifact; MRGPRX2/TLR2 Negative)", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.3, loc="lower right")

    # Panel C (bottom-right): Quantitative Validation of Boltz-2 Predicted pIC50 vs Real Experimental Human ChEMBL!
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "C", x=-0.16, y=1.14)
    val = sc[sc["chembl_pchembl"].notna()].copy()
    rc_col = {"HRH1_dICL3": C_A, "CHRM3_dICL3": C_B, "BTK_KD": C_EM, "MRGPRX2": C_PUR}
    for rn, col in rc_col.items():
        s_ex = val[(val["receptor"] == rn) & (~val["chembl_censored_low"])]
        s_cn = val[(val["receptor"] == rn) & (val["chembl_censored_low"])]
        n_tot = len(s_ex) + len(s_cn)
        if not s_ex.empty:
            ax.scatter(s_ex["chembl_pchembl"], s_ex["boltz_pic50"], s=58, c=col, edgecolors="white", lw=0.7, alpha=0.92, label=f"{rn.replace('_dICL3','')} (n={n_tot})", zorder=4)
        if not s_cn.empty:
            ax.scatter(s_cn["chembl_pchembl"], s_cn["boltz_pic50"], s=60, facecolors="white", edgecolors=col, lw=1.6, alpha=0.95, zorder=4)
    ax.scatter([], [], s=48, facecolors="white", edgecolors="#334155", lw=1.4, label="AC50 >bound")
    lims = [4.0, 10.6]
    ax.plot(lims, lims, ls="--", color="#94a3b8", lw=1.0, label="Identity (y=x)")
    if len(val) >= 5:
        sl, ic = np.polyfit(val["chembl_pchembl"], val["boltz_pic50"], 1)
        ax.plot(lims, [sl * x + ic for x in lims], color="#0f172a", lw=1.3, zorder=3)
    vm_all = m5.get("suite_c_chembl_validation", {}).get("all_chembl_incl_censored", {})
    vm_ex = m5.get("suite_c_chembl_validation", {}).get("exact_chembl_only", {})
    ax.text(0.025, 0.965,
            f"All incl. AC50 bounds (n={vm_all.get('n_pairs',0)}): ρ={vm_all.get('spearman_rho',0):+.3f} (p={vm_all.get('spearman_p',1):.1e})\n"
            f"Exact Ki/IC50 only (n={vm_ex.get('n_pairs',0)}): ρ={vm_ex.get('spearman_rho',0):+.3f} | MAE={vm_ex.get('mae_log_units',0):.2f}\n"
            f"Potent (p≥7) AUROC = {vm_all.get('auroc_potent_p7_pic50',0):.3f} | BTK AUROC = 1.000",
            transform=ax.transAxes, fontsize=7.3, va="top", bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#cbd5e1"))
    ann_c = {
        ("Ibrutinib", "BTK_KD"): ("Ibrutinib@BTK", 0.16, 0.56, "left"),
        ("Glycopyrrolate", "CHRM3_dICL3"): ("Glycopyr.@M3", 0.04, 0.54, "center"),
        ("Remibrutinib", "BTK_KD"): ("Remibrut.@BTK", 0.14, -0.44, "left"),
        ("Desloratadine", "HRH1_dICL3"): ("Deslorat.@H1", -0.48, 0.54, "right"),
        ("Cetirizine", "HRH1_dICL3"): ("Cetirizine@H1", 0.12, -0.58, "left"),
        ("Clozapine", "CHRM3_dICL3"): ("Clozapine@M3", -0.32, 0.46, "right"),
        ("Fexofenadine", "CHRM3_dICL3"): ("Fexofen.@M3 [FP]", 0.25, 0.48, "left"),
        ("Cetirizine", "CHRM3_dICL3"): ("Cetiriz.@M3 [Cens]", 0.12, -0.62, "left"),
    }
    for _, r in val.iterrows():
        key = (r["drug"], r["receptor"])
        if key in ann_c:
            lbl, dx, dy, ha = ann_c[key]
            ax.annotate(lbl, xy=(r["chembl_pchembl"], r["boltz_pic50"]),
                        xytext=(r["chembl_pchembl"] + dx, r["boltz_pic50"] + dy), ha=ha, fontsize=6.9, fontweight="bold",
                        color=C_B if "[FP]" in lbl else "#0f172a",
                        arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.55))
    ax.set_xlim(4.0, 10.95)
    ax.set_ylim(4.0, 10.65)
    ax.set_xlabel("Experimental Human ChEMBL Affinity (pChEMBL; hollow = AC50 >bound)")
    ax.set_ylabel("Boltz-2 Flexible 3D Predicted pIC50")
    ax.set_title(f"Head-to-Head Experimental Human ChEMBL Validation\n(n={vm_all.get('n_pairs',0)} Pairs Incl. Disclosed Fexofenadine@M3 False Positive)", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.0, loc="lower right")

    gpu_lbl = m5.get("runtime_meta", {}).get("gpu_name", "Colab GPU").replace("NVIDIA ", "")
    fig.suptitle(f"Figure 5 | GPU Boltz-2 Protein–Protein & 4-Receptor 3D Structural Pharmacology Atlas (101 Complexes on {gpu_lbl})", fontsize=12.5, fontweight="bold", y=0.985)
    fig.savefig(FIGS / "fig05_mgl1304_ppi_and_4receptor_boltz2.png", bbox_inches="tight")
    plt.close(fig)


def fig06_biophysical_model() -> None:
    print("[Fig 6] Generating fig06_biophysical_bifurcation_paradox.png...", flush=True)
    pd2 = pd.read_csv(PROC / "biophysical_phase_diagram_2d.csv")
    para = pd.read_csv(PROC / "biophysical_anticholinergic_paradox.csv")
    des = pd.read_csv(PROC / "biophysical_sweat_desensitization.csv")
    m6 = json.loads((PROC / "module06_biophysical_summary.json").read_text())

    fig = plt.figure(figsize=(15.8, 10.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35)

    # Panel A: 2D Endotype Phase Diagram (BTK % Wheal Reduction across sigma_IgE x R_M3)
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "A", x=-0.12, y=1.14)
    piv = pd2.pivot(index="r_m3_integrity", columns="sigma_ige", values="btk_pct_reduction")
    X, Y = np.meshgrid(piv.columns.values, piv.index.values)
    im = ax.contourf(X, Y, piv.values, levels=np.linspace(0, 95, 20), cmap="RdYlBu")
    cs = ax.contour(X, Y, piv.values, levels=[30, 65], colors=["#7f1d1d", "#0f172a"], linewidths=[1.5, 2.0], linestyles=["--", "-"])
    ax.clabel(cs, fmt="%d%% BTK red.", fontsize=8)
    ax.text(0.77, 0.86, "Axis A\nSweat-Allergy\n(BTK / IgE Sensitive)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.3", fc="#1e3a8a", alpha=0.84, ec="white"))
    ax.text(0.55, 0.48, "Mixed\n(Partial Hypohid.)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.86, ec="#475569"))
    ax.text(0.18, 0.22, "Axis B\nSevere Anhidrotic\n(BTK-Refractory!)", ha="center", va="center", fontsize=8.1, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.3", fc="#991b1b", alpha=0.88, ec="white"))
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="BTK Blockade (% Peak Wheal Reduction)")
    ax.set_xlabel("Axis A: Anti-MGL_1304 IgE Sensitization & Ductal Leak (σ_IgE)")
    ax.set_ylabel("Axis B: Eccrine Gland CHRM3 / Sweat Integrity (R_M3)")
    ax.set_title("2D Peri-Eccrine Endotype Bifurcation Phase Diagram\n(Why Pure BTK Blockade Fails in Hypohidrotic CholU)", pad=10)

    # Panel B: Exploratory Dual Endotype-Mixture Scenarios (RemIND-Eligible vs Unrestricted All-CholU)
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "B", x=-0.12, y=1.14)
    vt_root = m6["virtual_trial_n1000"]
    vt_rem = vt_root["remind_eligible_non_anhidrotic_scenario"]
    vt_all = vt_root["unrestricted_all_cholu_scenario"]
    sub_names = [
        "RemIND-Elig.\nNon-Anhid.\n(70/30/0%)",
        "Unrestricted\nAll-CholU\n(58/22/20%)",
        "Axis A\nSweat-Allergy",
        "Mixed\nPartial Hypo.",
        "Axis B\nSevere Anhid.",
    ]
    h1_vals = [
        vt_rem["h1_clean_4x_response_pct"],
        vt_all["h1_clean_4x_response_pct"],
        np.nan, np.nan, np.nan,
    ]
    btk_vals = [
        vt_rem["btk_monotherapy_response_pct"],
        vt_all["btk_monotherapy_response_pct"],
        vt_all["by_subtype_btk_response_pct"]["AxisA_SweatAllergy"],
        vt_all["by_subtype_btk_response_pct"]["Mixed_PartialHypohid"],
        vt_all["by_subtype_btk_response_pct"]["AxisB_SevereAnhidrotic"],
    ]
    dual_vals = [
        vt_rem["dual_btk_plus_mrgprx2_response_pct"],
        vt_all["dual_btk_plus_mrgprx2_response_pct"],
        vt_all["by_subtype_dual_response_pct"]["AxisA_SweatAllergy"],
        vt_all["by_subtype_dual_response_pct"]["Mixed_PartialHypohid"],
        vt_all["by_subtype_dual_response_pct"]["AxisB_SevereAnhidrotic"],
    ]
    x = np.arange(5)
    w = 0.26
    ax.bar(x[:2] - w, h1_vals[:2], width=w, color="#64748b", label="4× Clean H1")
    ax.bar(x - 0.0, btk_vals, width=w, color=C_A, label="BTK Monotherapy")
    ax.bar(x + w, dual_vals, width=w, color=C_EM, label="Dual BTK + MRGPRX2")
    ax.axhspan(58.2, 69.8, color="#bfdbfe", alpha=0.35, zorder=0)
    ax.axhline(58.2, color=C_A, ls=":", lw=1.0)
    ax.axhline(69.8, color=C_A, ls=":", lw=1.0)
    ax.text(3.98, 99.0, "Phase III RemIND\nWk-52 (58.2–69.8%)\n[Anhidrosis Excl.]", ha="center", va="top", fontsize=6.8, fontweight="bold", color="#1e40af",
            bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec="#93c5fd", alpha=0.95))
    ax.annotate("", xy=(3.98, 69.8), xytext=(3.98, 79.5), arrowprops=dict(arrowstyle="->", color="#1e40af", lw=1.0))
    for k in range(2):
        ax.text(k - w - 0.04, h1_vals[k] + 1.8, f"{h1_vals[k]:.0f}%", ha="center", fontsize=6.7, fontweight="bold", color="#475569")
    for k in range(5):
        ax.text(k - (0.04 if k == 2 else 0.0), btk_vals[k] + 1.8, f"{btk_vals[k]:.0f}%", ha="center", fontsize=6.8, fontweight="bold", color=C_A)
        ax.text(k + w + (0.06 if k == 2 else 0.0), dual_vals[k] + 1.8, f"{dual_vals[k]:.0f}%", ha="center", fontsize=6.8, fontweight="bold", color=C_EM)
    ax.set_xticks(x)
    ax.set_xticklabels(sub_names, fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, 128)
    ax.set_ylabel("Responder Rate (%)")
    ax.set_title("Exploratory Endotype-Mixture Scenarios (Not Blind Fit)\n(RemIND Criterion #5 Excluded Severe Anhidrosis)", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.4, loc="upper center", ncol=3)

    # Panel C: PPB-Corrected Unbound Plasma C_free Anticholinergic Paradox Audit (4x Guideline 2nd-Gen vs 1x Clinical 1st-Gen/CNS)
    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "C", x=-0.16, y=1.14)
    p4 = para[para["is_headline_clinical_regime"]].sort_values("sweat_loss_pct_hypohid").reset_index(drop=True)
    y_p = np.arange(len(p4))
    cols_p = [C_EM if c == "H1_2nd_Clean" else (C_AMB if c == "H1_2nd_CHRM3Active" else C_B) for c in p4["drug_class"]]
    ax.barh(y_p, p4["sweat_loss_pct_hypohid"].values, color=cols_p, height=0.66, alpha=0.92)
    ax.set_yticks(y_p)
    short_d = []
    for _, r in p4.iterrows():
        tag = "(4×)" if r["exposure_regime"] == "4x_plasma_Cfree" else "(1×)"
        base = r["drug"].replace(" (Ebastine metab.)", " (Ebast. met.)").replace(" (Plasma Cfree)", "")
        short_d.append(f"{base} {tag}")
    ax.set_yticklabels(short_d, fontsize=7.8, fontweight="bold")
    for k, r in p4.iterrows():
        ax.text(r["sweat_loss_pct_hypohid"] + 0.9, k,
                f"-{r['sweat_loss_pct_hypohid']:.1f}% sweat | Wheal {r['wheal_change_pct_axis_b']:+.0f}% | Sting {r['stinging_change_pct_axis_b']:+.0f}%",
                va="center", fontsize=7.2)
    ax.set_xlim(0, 74)
    ax.set_xlabel("Sweat Output Loss at Clinical Unbound Cfree in Borderline Hypohidrosis (R_M3=0.48, %)")
    ax.set_title("PPB-Corrected Unbound Cfree Audit: 4× 2nd-Gen vs 1× Clinical 1st-Gen/CNS\n(Green=M3-Clean/Carebastine | Amber=2nd-Gen | Red=1× Clinical 1st-Gen/CNS)", pad=10)

    # Panel D: 15-Day Pure Granule-Depletion Sweat Therapy (tau=36h) & 14-Param Expanded LHS Sensitivity
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "D", x=-0.12, y=1.14)
    for lab, col, nm in [("AxisA_SweatAllergy", C_A, "Axis A (Sweat-Allergy)"), ("AxisB_Hypohidrotic", C_B, "Axis B (Hypohidrotic)")]:
        sub = des[(des["endotype"] == lab) & (des["event"] == "provocation")]
        ax.plot(sub["day"], sub["peak_wheal"], marker="o", ms=6.5, lw=2.2, color=col, label=nm)
    ax.axvspan(7.5, 14.5, color="#e0f2fe", alpha=0.55)
    ax.text(11.0, 0.34, "7-Day Cold Rest\n(No Sweating)\nGranules Recharge\n(Unified τ = 36 h)", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#0369a1")
    lhs = m6["lhs_sensitivity_n2000"]
    ax.text(0.025, 0.04,
            f"N={lhs['n_lhs_draws']:,} Expanded 14-Param LHS (±40% rates + Hill n∈[3,7] + η∈[0.65,0.95]):\n"
            f"Axis A > Axis B under BTK in {lhs['pct_draws_axisA_beats_axisB_gt0']:.1f}% (>25 pts in {lhs['pct_draws_axisA_beats_axisB_by_gt25pts_under_BTK']:.1f}%)\n"
            f"Median BTK gap = +{lhs['btk_efficacy_gap_median_pct_pts']:.1f} pts | Dual Axis B gain = +{lhs['dual_gain_on_axisB_median_pct_pts']:.1f} pts",
            transform=ax.transAxes, fontsize=7.1, va="bottom", bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1"))
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 15])
    ax.set_xticklabels(["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D15\n(Rebound)"], fontsize=8.2)
    ax.set_ylim(0.0, 0.78)
    ax.set_xlabel("Protocol Day (Daily Thermal Provocation D1–D7 → Cold Break → D15 Re-Challenge)")
    ax.set_ylabel("Peak Cutaneous Wheal Severity Score")
    ax.set_title("Pure Granule-Depletion Sweat Desensitization (τ = 36 h)\n(+ Expanded 14-Parameter Latin-Hypercube Robustness)", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8, loc="upper right")

    fig.suptitle("Figure 6 | Coupled Peri-Eccrine 5-ODE Biophysical Model Explores Endotype Scenarios, PPB-Corrected Paradox & Sweat Desensitization", fontsize=12.2, fontweight="bold", y=0.985)
    fig.savefig(FIGS / "fig06_biophysical_bifurcation_paradox.png", bbox_inches="tight")
    plt.close(fig)


def fig07_trials_and_framework() -> None:
    print("[Fig 7] Generating fig07_clinical_trials_endotype_framework.png...", flush=True)
    ct = pd.read_csv(PROC / "clinicaltrials_cholu_landscape.csv")

    fig = plt.figure(figsize=(16.2, 8.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.48], wspace=0.22)
    gs_left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[1.15, 1.0], hspace=0.54)

    # Panel A (top-left): Phase III RemIND Week-52 CIndU Benchmark (noting Criterion #5 anhidrosis exclusion!)
    ax = fig.add_subplot(gs_left[0, 0])
    panel_tag(ax, "A", x=-0.24, y=1.18)
    cats = [
        "Cold Urticaria\n(RemIND Switch)",
        "Cold Urticaria\n(RemIND Primary)",
        "CholU\n(RemIND Switch)",
        "CholU\n(RemIND Primary)",
        "Symp. Dermog.\n(RemIND Primary)",
    ]
    vals = [88.9, 83.3, 69.8, 58.2, 46.8]
    cols = [C_EM, C_EM, C_A, C_B, "#64748b"]
    y = np.arange(len(cats))
    ax.barh(y, vals, color=cols, height=0.62, alpha=0.92)
    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=8.2, fontweight="bold")
    for k, v in enumerate(vals):
        gap = " ← 30–42% Gap (Even Excl. Anhid.)" if k == 3 else ""
        ax.text(v + 1.5, k, f"{v:.1f}%{gap}", va="center", fontsize=7.6, fontweight="bold" if k == 3 else "normal", color=C_B if k == 3 else "#0f172a")
    ax.set_xlim(0, 146)
    ax.set_xlabel("Complete / Partial Response Rate at Week 52 (%)")
    ax.set_title("Phase III RemIND (Remibrutinib, ACAAI 2026)\n(NCT05976243 Criterion #5 Excluded Severe Anhidrosis)", pad=10)

    # Panel B (bottom-left): Clean Live ClinicalTrials.gov v2 CholU Pipeline Breakdown (n=10 verified; NCT01916967 removed!)
    ax2 = fig.add_subplot(gs_left[1, 0])
    panel_tag(ax2, "B", x=-0.24, y=1.18)
    ax_counts = ct["mechanistic_axis"].value_counts().to_dict() if not ct.empty else {}
    ct_bars = [
        ("Axis B: Dedicated MRGPRX2 /\nEccrine-Restoration Ph2/3", 0, C_B),
        ("Axis B: Broad Anti-KIT\n(Barzolvolimab Ph1)", ax_counts.get("Axis_B_MastCell_KIT_MRGPRX2", 0), C_AMB),
        ("Axis A: Anti-IL-4Rα\n(Dupilumab Ph2)", ax_counts.get("Axis_A_IL4R", 0), C_A),
        ("Axis A: Oral BTK Inhibitors\n(Remibrutinib Ph2/3*)", ax_counts.get("Axis_A_BTK", 0), C_A),
        ("Axis A: Anti-IgE Biologics\n(Omalizumab / Ligelizumab*)", ax_counts.get("Axis_A_IgE", 0), C_A),
        ("Downstream H4R Blockade\n(LEO 152020; 0 H1 trials)", ax_counts.get("Downstream_Histamine_Other", 0), "#64748b"),
        ("Interventional Diagnostic\n(Infrared / JAK1-2 Assay)", ax_counts.get("Interventional_Diagnostic", 0) + ax_counts.get("Observational_Diagnostic", 0), "#94a3b8"),
    ]
    y2 = np.arange(len(ct_bars))
    ax2.barh(y2, [b[1] for b in ct_bars], color=[b[2] for b in ct_bars], height=0.64, alpha=0.92)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([b[0] for b in ct_bars], fontsize=7.5, fontweight="bold")
    for k, (_, cnt, col) in enumerate(ct_bars):
        lbl = "0  ★ UNMET AXIS B TRIAL GAP" if cnt == 0 else f"{cnt} study" if cnt == 1 else f"{cnt} studies"
        ax2.text(cnt + 0.12, k, lbl, va="center", fontsize=7.8, fontweight="bold" if cnt == 0 else "normal", color=C_B if cnt == 0 else "#0f172a")
    ax2.set_xlim(0, 4.7)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xlabel(f"Verified CholU Studies (CT.gov v2, n={len(ct)}; *Ph3 Excl. Anhidrosis)")
    ax2.set_title("Live ClinicalTrials.gov v2 CholU Audit (NCT01916967 Excl.)", pad=10)

    # Panel C (right): Clean Schematic — Unified Two-Axis Mechanistic Research Framework
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "C", x=-0.04, y=1.07)
    ax.axis("off")
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 10.2)
    ax.set_title("Unified Two-Axis Mechanistic Research Taxonomy of Cholinergic Urticaria\n(Mechanistic Biomarker & Therapeutic-Axis Hypothesis Map — Research Only)", fontsize=10.5, fontweight="bold", pad=10)

    ax.add_patch(FancyBboxPatch((1.2, 8.70), 8.2, 1.05, boxstyle="round,pad=0.14", fc="#0f172a", ec="#0f172a"))
    ax.text(5.3, 9.22, "Core Temperature Rise (+ΔT) / Autonomic Surge\nSudomotor Sympathetic ACh + Neuropeptides (VIP / SP)", ha="center", va="center", color="white", fontsize=8.4, fontweight="bold")

    ax.add_patch(FancyBboxPatch((0.15, 3.65), 4.55, 4.25, boxstyle="round,pad=0.15", fc="#eff6ff", ec=C_A, lw=1.8))
    ax.text(2.42, 7.58, "AXIS A: Sweat-Allergy Endotype", ha="center", va="center", color="#1e3a8a", fontsize=9.2, fontweight="bold")
    ax.text(2.42, 5.58,
            "• Preserved sweating + ductal CLDN3/OCLN leak\n"
            "• 5-species Malassezia MGL_1304 (PF38094)\n"
            "  Kex2 'RR' cleavage → 5-disulfide 17-kDa fold\n"
            "• Acid-mantle (pH 4.5) → Dermis (7.4) shift\n"
            "  (4/5 spp. strongly anionic; M. furfur neutral)\n"
            "• IgE/FcεRI → BTK/SYK dependent\n"
            "  (Boltz-2 PPI supports no direct MRGPRX2 bind)\n"
            "• Genetics: FinnGen HLA-DQA1 / TPSB2 / CBLB\n\n"
            "Biomarkers: Anti-MGL_1304 IgE, ASwST+, intact sweat",
            ha="center", va="center", color="#1e293b", fontsize=7.25, linespacing=1.34)

    ax.add_patch(FancyBboxPatch((5.90, 3.65), 4.55, 4.25, boxstyle="round,pad=0.15", fc="#fef2f2", ec=C_B, lw=1.8))
    ax.text(8.18, 7.58, "AXIS B: Hypohidrotic / ACh-Spill", ha="center", va="center", color="#991b1b", fontsize=9.2, fontweight="bold")
    ax.text(8.18, 5.58,
            "• Composition-adjusted eccrine proteotoxic stress\n"
            "  (HSPB1/HSPA1A/HSPA6/SAA1↑) + XBP1/HSPA5↓\n"
            "• Silenced OR51A7/OR6C74 + impaired CHRM3 sink\n"
            "• ACh overflow + heat-retention stinging\n"
            "  + BTK-refractory MRGPRX2/neuropeptide bypass\n"
            "• FAERS (21M): Sweat-shut ROR (Glyco. 56×,\n"
            "  CA2/12) + clean CholU ROR (Olanz. 18.6×, Cloz. 13.1×)\n\n"
            "Biomarkers: Starch-iodine hypohidrosis, severe\n"
            "stinging pain, BTK/IgE non-response",
            ha="center", va="center", color="#1e293b", fontsize=7.25, linespacing=1.34)

    ax.add_patch(FancyBboxPatch((0.15, 0.35), 4.55, 2.55, boxstyle="round,pad=0.14", fc="#dbeafe", ec=C_A, lw=1.3))
    ax.text(2.42, 2.52, "Axis A Mechanistic Targets", ha="center", va="center", color="#1e3a8a", fontsize=8.6, fontweight="bold")
    ax.text(2.42, 1.38,
            "• BTK inhibition (remibrutinib, rilzabrutinib)\n"
            "• Anti-IgE (omalizumab) & IL-4Rα (dupilumab)\n"
            "• CHRM3-sparing H1 blockade (bilastine,\n"
            "  cetirizine, fexofenadine, carebastine)\n"
            "• Conformational MGL_1304 desensitization",
            ha="center", va="center", color="#0f172a", fontsize=7.35, linespacing=1.32)

    ax.add_patch(FancyBboxPatch((5.90, 0.35), 4.55, 2.55, boxstyle="round,pad=0.14", fc="#fee2e2", ec=C_B, lw=1.3))
    ax.text(8.18, 2.52, "Axis B Targets (Unmet Gap)", ha="center", va="center", color="#991b1b", fontsize=8.6, fontweight="bold")
    ax.text(8.18, 1.38,
            "• MRGPRX2 antagonism (EVO756 CIndU / next-gen)\n"
            "• Broad mast-cell depletion (barzolvolimab)\n"
            "• Avoid 1st-gen H1 / CNS CHRM3 off-targets!\n"
            "• Eccrine stress resolution (steroid pulse clears\n"
            "  HSPB1/HSPA1A/HSPA6 stress in GSE305684)",
            ha="center", va="center", color="#0f172a", fontsize=7.35, linespacing=1.32)

    ax.annotate("", xy=(2.42, 8.05), xytext=(4.3, 8.65), arrowprops=dict(arrowstyle="->", color=C_A, lw=2.0))
    ax.annotate("", xy=(8.18, 8.05), xytext=(6.3, 8.65), arrowprops=dict(arrowstyle="->", color=C_B, lw=2.0))
    ax.annotate("", xy=(2.42, 3.05), xytext=(2.42, 3.55), arrowprops=dict(arrowstyle="->", color=C_A, lw=1.8))
    ax.annotate("", xy=(8.18, 3.05), xytext=(8.18, 3.55), arrowprops=dict(arrowstyle="->", color=C_B, lw=1.8))
    ax.annotate("", xy=(5.78, 5.55), xytext=(4.82, 5.55), arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.5, ls="--"))
    ax.text(5.30, 5.88, "Mixed\nEndotype", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#475569")

    fig.suptitle("Figure 7 | Clinical Trial Gap & Unified Two-Axis Mechanistic Framework for Precision Cholinergic Urticaria Research", fontsize=12.5, fontweight="bold", y=0.985)
    fig.savefig(FIGS / "fig07_clinical_trials_endotype_framework.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    part1_only = "--part1" in sys.argv
    fig01_eccrine_singlecell()
    fig02_finngen_gwas_gtex()
    fig03_faers_chrm3()
    fig06_biophysical_model()
    fig07_trials_and_framework()
    if not part1_only:
        fig04_mgl1304_structural()
        fig05_ppi_and_4receptor()
    print("=== FIGURE GENERATION COMPLETE ===")


if __name__ == "__main__":
    main()
