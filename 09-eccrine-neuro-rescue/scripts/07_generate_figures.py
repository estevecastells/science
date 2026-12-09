#!/usr/bin/env python3
"""
Module 07 (09-eccrine-neuro-rescue, v1.1 Peer-Review Hardened):
Generates all 7 publication-grade 300-DPI figures directly from verified processed CSV/JSON outputs:
  - fig01_axis_b1_vs_b2_hyperkeratosis_eccrine.png
  - fig02_human_drg_tricellular_interactome.png
  - fig03_lincs_l1000_and_faers_neuro_cardiac_tradeoff.png
  - fig04_chrm3_vs_chrm2_allosteric_vestibule_ternary.png
  - fig05_boltz2_265complex_mrgprx2_par2_topical_screen.png
  - fig06_openmm_explicit_md_240ns_physics.png
  - fig07_axis_b_subendotype_therapeutic_blueprint.png
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PAL = {
    "navy": "#1B365D",
    "teal": "#0D9488",
    "coral": "#E11D48",
    "amber": "#D97706",
    "slate": "#475569",
    "purple": "#7C3AED",
    "blue": "#2563EB",
    "green": "#16A34A",
    "muted": "#94A3B8",
}


def fig01_axis_b1_vs_b2() -> None:
    m1 = json.loads((OUT / "module01_neuro_eccrine_summary.json").read_text())
    p192 = pd.read_csv(OUT / "gse192832_axis_b2_hyperkeratosis_panel.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.7), gridspec_kw={"width_ratios": [1.32, 1.20, 0.92]})

    # Panel A: GSE192832 Subtype Heatmap incl. Dermal-Mass Controls (COL1A1, COL1A2, DCN)
    ax = axes[0]
    keep_genes = [
        "SPRR2A", "S100A8", "TGM1", "FLG", "SPINK5", "KRT16", "KLK7",
        "KRT77", "CHRM3", "DCD", "PIP", "SCGB2A2", "AQP5",
        "COL1A1", "COL1A2", "DCN",
        "HSPB1", "XBP1", "HSPA5",
    ]
    sub = p192[p192["gene"].isin(keep_genes)].set_index("gene").reindex([g for g in keep_genes if g in set(p192["gene"])])
    mat = sub[["log2fc_LI", "log2fc_CIE", "log2fc_EI", "log2fc_NS"]].values
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-4.0, vmax=4.0, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Lamellar (LI)\nRetention", "CIE", "EI", "Netherton (NS)\nSPINK5 Peeling"], fontsize=8.3)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(sub.index, fontsize=8.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            col = "white" if abs(v) > 2.2 else "#111827"
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7.2, color=col, fontweight="bold" if abs(v) > 1.5 else "normal")
    ax.axhline(6.5, color="#0F172A", lw=1.1, ls="--")
    ax.axhline(12.5, color="#0F172A", lw=1.1, ls="--")
    ax.axhline(15.5, color="#0F172A", lw=1.1, ls="--")
    ax.set_title("A. Ichthyosis Subtypes & Dermal Mass (GSE192832, n=94)")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("log2FC vs Healthy Control (n=40)", fontsize=8.2)

    # Panel B: Honest Dermal-Dilution Control Audit (AQP5 Confounding vs Dermal-Mass COL1A1/COL1A2/DCN!)
    ax = axes[1]
    dil = m1["gse192832_axis_b2"]["aqp5_dilution_controlled_audit"]
    genes_b = ["DCD", "PIP", "SCGB2A2", "KRT77", "CHRM3", "SLC12A2", "AQP5", "XBP1", "HSPB1"]
    genes_b = [g for g in genes_b if g in dil]
    y = np.arange(len(genes_b))
    raw_v = [dil[g]["raw_log2fc_LI"] for g in genes_b]
    aq_v = [dil[g]["aqp5_normalized_delta_LI"] for g in genes_b]
    d3_v = [dil[g]["dermal3_normalized_delta_LI"] for g in genes_b]
    p_d3 = [dil[g]["dermal3_normalized_welch_p"] for g in genes_b]

    ax.barh(y + 0.25, raw_v, height=0.23, color=PAL["muted"], alpha=0.75, label="Raw log2FC (LI vs HC)")
    ax.barh(y, aq_v, height=0.23, color=PAL["amber"], alpha=0.80, label="AQP5-Norm (Confounded by Epidermal AQP5)")
    d3_cols = [PAL["coral"] if (v < -0.5 and p < 0.05) else (PAL["teal"] if (v > 0.5 and p < 0.05) else PAL["navy"]) for v, p in zip(d3_v, p_d3)]
    ax.barh(y - 0.25, d3_v, height=0.23, color=d3_cols, edgecolor="#0F172A", lw=0.4)
    ax.axvline(0, color="#0F172A", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(genes_b, fontsize=8.8)
    ax.set_xlabel("Lamellar Ichthyosis Within-Biopsy Shift (log2)")
    ax.set_xlim(-4.85, 3.05)
    for idx, (g, dv, pv) in enumerate(zip(genes_b, d3_v, p_d3)):
        fdr7 = dil[g].get("dermal3_normalized_fdr_7eccrine")
        if fdr7 is not None and pv < 0.05:
            tag = f"p={pv:.2f}, FDR={fdr7:.2f}"
        else:
            tag = "***" if pv < 1e-3 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "NS"))
        xpos = dv - 0.09 if dv < 0 else dv + 0.09
        ha = "right" if dv < 0 else "left"
        dv_disp = dv + (1e-9 if dv >= 0 else -1e-9)
        ax.text(xpos, idx - 0.25, f"{dv_disp:+.2f} ({tag})", va="center", ha=ha, fontsize=6.6, fontweight="bold", color="#111827")
    leg_b = [
        plt.Rectangle((0, 0), 1, 1, fc=PAL["muted"], alpha=0.75),
        plt.Rectangle((0, 0), 1, 1, fc=PAL["amber"], alpha=0.80),
        plt.Rectangle((0, 0), 1, 1, fc=PAL["coral"], ec="#0F172A", lw=0.4),
        plt.Rectangle((0, 0), 1, 1, fc=PAL["navy"], ec="#0F172A", lw=0.4),
        plt.Rectangle((0, 0), 1, 1, fc=PAL["teal"], ec="#0F172A", lw=0.4),
    ]
    ax.legend(
        leg_b,
        [
            "Raw log2FC (LI vs HC)",
            "AQP5-Norm (Epidermis-Confounded)",
            "Dermal-Mass: Nominal Loss (p<0.05)",
            "Dermal-Mass: Attenuated (NS)",
            "Dermal-Mass: Epidermal-Enriched",
        ],
        loc="upper left",
        fontsize=6.3,
        frameon=True,
    )
    ax.set_title("B. Dermal-Mass Normalization Exposes AQP5 Confounding")

    # Panel C: Orthogonality of Bulk LI vs Axis B1 (AIGA) & CSU
    ax = axes[2]
    orth = m1["gse192832_axis_b2"]["cross_disease_orthogonality"]
    labels = ["LI Bulk\nvs GSE305684\nWithin-Dark (B1)", "LI Bulk\nvs GSE193125\nAIGA Gland (B1)", "LI Bulk\nvs CSU Lesional\nMeta (Skin)"]
    keys = ["LI_vs_GSE305684_WithinDark", "LI_vs_GSE193125_AIGA", "LI_vs_CSU_Meta"]
    rhos = [orth[k]["spearman_rho"] for k in keys]
    ns = [orth[k]["n_genes"] for k in keys]
    cols = [PAL["teal"], PAL["blue"], PAL["amber"]]
    x = np.arange(len(labels))
    ax.bar(x, rhos, width=0.52, color=cols, edgecolor="#1E293B", lw=0.7)
    ax.axhline(0, color="#0F172A", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(-0.30, 0.42)
    ax.set_ylabel("Genome-Wide Spearman ρ")
    for xi, r, n in zip(x, rhos, ns):
        va = "bottom" if r >= 0 else "top"
        off = 0.015 if r >= 0 else -0.018
        ax.text(xi, r + off, f"ρ = {r:+.3f}\n(n={n:,})", ha="center", va=va, fontsize=8.0, fontweight="bold")
    ax.set_title("C. LI Barrier vs Axis B1 Orthogonality")

    fig.suptitle("Figure 1 | Dermal-Dilution Audit of Human Hyperkeratosis (GSE192832) Reveals Epidermal AQP5 Confounding & Nominal DCD/PIP Attenuation", fontsize=11.3, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG / "fig01_axis_b1_vs_b2_hyperkeratosis_eccrine.png")
    plt.close(fig)


def fig02_human_drg_tricellular() -> None:
    m1 = json.loads((OUT / "module01_neuro_eccrine_summary.json").read_text())
    rep = pd.read_csv(OUT / "human_drg_specificity_and_gse168243_replication.csv")
    inter = pd.read_csv(OUT / "tricellular_eccrine_mast_drg_interactome.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.7), gridspec_kw={"width_ratios": [1.32, 1.02, 1.24]})

    # Panel A: Human DRG Subtype Cholinergic, Histaminergic & Nociceptive Heatmap (GSE249746)
    ax = axes[0]
    mat_dict = m1["human_drg_and_tricellular"]["key_drg_subtype_receptor_matrix"]
    subtypes = ["hPEP.CHRNA7", "hPEP.TRPV1/A1.1", "hPEP.TRPV1/A1.2", "hPEP.SST", "hNP2", "hNP1", "hAb.LTMR", "hPropr"]
    genes_drg = ["CHRNA7", "HRH1", "TRPV1", "TRPA1", "F2RL1", "MRGPRX1", "MRGPRD", "OSMR", "IL31RA", "SCN10A", "CACNA2D1", "TAC1", "CALCA"]
    M = np.array([[mat_dict[st]["means"].get(g, 0.0) for g in genes_drg] for st in subtypes])
    im = ax.imshow(M, cmap="YlGnBu", vmin=0.0, vmax=2.8, aspect="auto")
    ax.set_xticks(range(len(genes_drg)))
    ax.set_xticklabels(genes_drg, rotation=45, ha="right", fontsize=8.0)
    ax.set_yticks(range(len(subtypes)))
    ylabels = [f"{st} ({mat_dict[st]['median_soma_um']:.0f}µm)" for st in subtypes]
    ax.set_yticklabels(ylabels, fontsize=8.3)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.7, color="white" if v > 1.55 else "#0F172A")
    ax.axhline(2.5, color=PAL["coral"], lw=1.4, ls="--")
    ax.axhline(5.5, color="#0F172A", lw=1.4, ls="-")
    ax.set_title("A. Human DRG Single-Soma Receptors (GSE249746, n=1,061)")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Mean log1p(CP10K)", fontsize=8.0)

    # Panel B: Leak-Free Held-Out Cross-Technology Replication (GSE249746 vs GSE168243)
    ax = axes[1]
    is_gate = rep["is_gating_marker"].fillna(False).values
    conc = rep["replicated_direction"].fillna(False).values
    ho = ~is_gate
    ax.scatter(rep.loc[ho & conc, "gse249746_delta_pn_vs_ltmr"], rep.loc[ho & conc, "gse168243_delta_pn_vs_ltmr"],
               c=PAL["teal"], s=40, alpha=0.88, edgecolors="#0F172A", lw=0.45, label="Held-out concordant", zorder=4)
    ax.scatter(rep.loc[ho & (~conc), "gse249746_delta_pn_vs_ltmr"], rep.loc[ho & (~conc), "gse168243_delta_pn_vs_ltmr"],
               c=PAL["muted"], s=32, alpha=0.80, label="Held-out discordant", zorder=3)
    ax.scatter(rep.loc[is_gate, "gse249746_delta_pn_vs_ltmr"], rep.loc[is_gate, "gse168243_delta_pn_vs_ltmr"],
               facecolors="white", edgecolors=PAL["amber"], marker="D", s=34, lw=1.2, label="Gating marker (n=12, excl.)", zorder=5)
    ax.axhline(0, color="#94A3B8", lw=0.8, ls="--")
    ax.axvline(0, color="#94A3B8", lw=0.8, ls="--")
    hl = ["SCN11A", "CALCA", "CALCB", "TAC1", "HRH1", "CACNA2D1", "PTGDR", "PTGER3", "SCN10A", "TRPV1", "NEFH"]
    offsets = {
        "SCN11A": (0.12, 0.06), "CALCA": (-0.65, 0.04), "CALCB": (0.14, -0.14),
        "TAC1": (-0.54, 0.14), "HRH1": (-0.68, -0.06), "CACNA2D1": (-0.98, 0.08),
        "PTGDR": (0.34, 0.02), "PTGER3": (0.16, -0.18), "SCN10A": (-0.60, 0.02),
        "TRPV1": (0.20, -0.12), "NEFH": (0.12, 0.05),
    }
    for _, r in rep[rep["gene"].isin(hl)].iterrows():
        dx, dy = offsets.get(r["gene"], (0.05, 0.04))
        ax.annotate(r["gene"], (r["gse249746_delta_pn_vs_ltmr"], r["gse168243_delta_pn_vs_ltmr"]),
                    xytext=(r["gse249746_delta_pn_vs_ltmr"] + dx, r["gse168243_delta_pn_vs_ltmr"] + dy),
                    fontsize=7.2, fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.48, color="#64748B"))
    rc = m1["human_drg_and_tricellular"]["cross_cohort_drg_replication"]
    ax.text(0.03, 0.96,
            f"Held-out (n={rc['n_heldout_non_gating_genes']} non-gating):\n"
            f"Δ Spearman ρ = {rc['heldout_pn_vs_ltmr_delta_spearman_rho']:+.4f} (p={rc['heldout_pn_vs_ltmr_delta_p']:.1e})\n"
            f"Concordance = {rc['heldout_direction_concordant_n']}/{rc['n_heldout_non_gating_genes']} ({rc['heldout_direction_concordant_pct']}%)",
            transform=ax.transAxes, va="top", fontsize=7.3, bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec="#CBD5E1"))
    ax.set_xlim(-1.75, 2.55)
    ax.set_ylim(-1.10, 1.40)
    ax.legend(loc="lower right", fontsize=6.9, frameon=True)
    ax.set_xlabel("GSE249746 Single-Soma Δ (Pruri/Noci − LTMR)")
    ax.set_ylabel("GSE168243 10x snRNA-seq Δ (Pruri/Noci − LTMR)")
    ax.set_title("B. Leak-Free Held-Out Human DRG Replication")

    # Panel C: Max-Over-7-Subtypes Permutation-Verified Interactome (FDR < 0.05, Biochemically Audited)
    ax = axes[2]
    top_i = inter[inter["passed_prevalence_guard"] & (inter["fdr_perm_vs_ltmr"] < 0.05)].head(12).iloc[::-1]
    arm_col = {
        "Mast_to_DRG_Histaminergic": PAL["blue"],
        "Mast_to_DRG_NonHist": PAL["coral"],
        "Eccrine_to_DRG": PAL["teal"],
        "DRG_to_Endo_Retrograde": PAL["purple"],
        "DRG_to_Mast_Retrograde": PAL["purple"],
    }
    short_s = {
        "AIGA_Anhidrotic_Secretory": "Ecc",
        "Skin_Dermal_Mast": "Mast",
        "Skin_Fibroblast": "Fib",
        "Skin_Eccrine_Duct": "Duct",
        "Skin_Endothelial": "Endo",
        "hPEP.SST": "SST",
        "hPEP.TRPV1/A1.1": "TRPV1",
    }
    ylabels_c = []
    for _, r in top_i.iterrows():
        enz = "†" if bool(r.get("is_enzyme_proxy", False)) else ""
        rec_s = short_s.get(r["receiver"], r["receiver"])
        rec_g = str(r["receptor"]).replace("CALCRL_RAMP1", "CALCRL+RAMP1")
        ylabels_c.append(f"{short_s.get(r['sender'], r['sender'])}:{r['ligand']}{enz}→{rec_g} ({rec_s})")
    cols_c = [arm_col.get(r["arm"], PAL["slate"]) for _, r in top_i.iterrows()]
    y_c = np.arange(len(top_i))
    ax.barh(y_c, top_i["interaction_score"].values, color=cols_c, height=0.66, edgecolor="#1E293B", lw=0.5)
    for yi, (_, r) in enumerate(top_i.iterrows()):
        ax.text(r["interaction_score"] + 0.025, yi, f"{r['specificity_ratio']:.1f}×", va="center", fontsize=7.5, fontweight="bold")
    ax.set_yticks(y_c)
    ax.set_yticklabels(ylabels_c, fontsize=7.2)
    ax.set_xlim(0, top_i["interaction_score"].max() * 1.25)
    ax.set_xlabel("Interaction Score √(mean_L · mean_R)  [† enzyme proxy]")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="#1E293B", lw=0.5) for c in [PAL["teal"], PAL["coral"], PAL["blue"], PAL["purple"]]]
    ax.legend(handles, ["Eccrine/Fib→DRG", "Mast→DRG (Non-H1)", "Mast→DRG (H1)", "DRG→Endo Retro"], loc="lower right", fontsize=7.1, frameon=True)
    ax.set_title("C. Audited Neuro-Cutaneous Interactome (Max-7 Perm FDR<0.05)")

    fig.suptitle("Figure 2 | Human Eccrine ↔ Dermal Mast/Vascular ↔ DRG Nociceptor Atlas Resolves HRH1-Low Cholinergic Stinging Neurons", fontsize=11.6, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG / "fig02_human_drg_tricellular_interactome.png")
    plt.close(fig)


def fig03_lincs_faers() -> None:
    m2 = json.loads((OUT / "module02_lincs_faers_summary.json").read_text())
    fdf = pd.read_csv(OUT / "faers_chembl_axis_b_neuro_eccrine_audit.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.7), gridspec_kw={"width_ratios": [1.05, 1.15, 1.12]})

    # Panel A: SigCom LINCS L1000 Clean Reversers (Upstream Cytotoxic/Withdrawn/Solvent-Filtered!)
    ax = axes[0]
    b1_top = m2["lincs_l1000"]["axis_b1_top15_clean_reversers"][:7]
    b2_top = m2["lincs_l1000"]["axis_b2_top15_clean_reversers"][:5]
    comb = [(r["pert_name"], abs(r["z_sum"]), "Axis B1 (ER/HSP)", r["random_hit_freq_of_5"]) for r in b1_top] + [
        (r["pert_name"], abs(r["z_sum"]), "Axis B2 (LI Plug)", r["random_hit_freq_of_5"]) for r in b2_top
    ]
    comb = comb[::-1]
    y = np.arange(len(comb))
    cols = [PAL["teal"] if c[2].startswith("Axis B1") else PAL["amber"] for c in comb]
    ax.barh(y, [c[1] for c in comb], color=cols, height=0.66, edgecolor="#1E293B", lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([c[0] for c in comb], fontsize=8.1)
    ax.set_xlabel("|SigCom LINCS Reversal z-sum| (Cancer-Line Probes)")
    for yi, c in enumerate(comb):
        rtag = "" if c[3] == 0 else f" (r={c[3]}/5)"
        ax.text(c[1] + 0.14, yi, f"−{c[1]:.2f}{rtag}", va="center", fontsize=7.3, fontweight="bold")
    ax.set_xlim(0, 11.4)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=PAL["teal"], ec="#1E293B", lw=0.5), plt.Rectangle((0, 0), 1, 1, fc=PAL["amber"], ec="#1E293B", lw=0.5)]
    ax.legend(handles, ["Axis B1 (GSE305684 Dark+Clear)", "Axis B2 (GSE192832 LI)"], loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.5, frameon=True)
    ax.set_title("A. LINCS L1000 Exploratory Pathway Probes")

    # Panel B: 21.05M FAERS Neurogenic Dermal-Pain Sweat-Shutdown Safety Contrast (with 95% CIs + NS styling!)
    ax = axes[1]
    neuro_names = ["Lidocaine", "Pregabalin", "Mirtazapine", "Gabapentin", "Naltrexone", "Duloxetine", "Carbamazepine", "Nortriptyline", "Oxcarbazepine", "Amitriptyline"]
    sub_n = fdf[fdf["drug"].isin(neuro_names)].dropna(subset=["ror_sweat_shutdown"]).sort_values("ror_sweat_shutdown")
    yn = np.arange(len(sub_n))
    for yi, (_, r) in enumerate(sub_n.iterrows()):
        ror = float(r["ror_sweat_shutdown"])
        pv = float(r["p_sweat_shutdown"]) if pd.notna(r["p_sweat_shutdown"]) else 1.0
        lo = float(r["ror_sweat_shutdown_ci_lo"]) if pd.notna(r["ror_sweat_shutdown_ci_lo"]) else ror
        hi = float(r["ror_sweat_shutdown_ci_hi"]) if pd.notna(r["ror_sweat_shutdown_ci_hi"]) else ror
        n_ev = int(r["n_sweat_shutdown"])
        is_sig = pv < 0.05
        if not is_sig and ror >= 2.0:
            col, hatch = "#CBD5E1", "//"
        elif ror >= 3.0 and is_sig:
            col, hatch = PAL["coral"], None
        elif ror >= 1.5 and is_sig:
            col, hatch = PAL["amber"], None
        else:
            col, hatch = PAL["teal"], None
        ax.barh(yi, ror, color=col, hatch=hatch, height=0.64, edgecolor="#1E293B", lw=0.55)
        # Clip upper CI display at 15.8 with arrow note if wider
        hi_plot = min(hi, 15.8)
        ax.plot([max(lo, 0.05), hi_plot], [yi, yi], color="#0F172A", lw=1.1, zorder=5)
        ax.plot([max(lo, 0.05), max(lo, 0.05)], [yi - 0.14, yi + 0.14], color="#0F172A", lw=1.0, zorder=5)
        if hi <= 15.8:
            ax.plot([hi_plot, hi_plot], [yi - 0.14, yi + 0.14], color="#0F172A", lw=1.0, zorder=5)
        sig_s = f" (n={n_ev}, NS)" if not is_sig else (f" (M3={r['nm_CHRM3']:.0f}nM)" if pd.notna(r["nm_CHRM3"]) else f" (n={n_ev})")
        ax.text(min(hi_plot, 11.2) + 0.18 if hi <= 10.5 else max(ror, 6.6) + 0.18, yi + (0.28 if hi > 10.5 else 0.0),
                f"{ror + 1e-9:.2f}×{sig_s}", va="center", fontsize=7.0, fontweight="bold",
                color="#475569" if not is_sig else "#0F172A")
    ax.axvline(1.0, color="#0F172A", lw=1.0, ls="--")
    ax.set_yticks(yn)
    ax.set_yticklabels(sub_n["drug"].values, fontsize=8.3)
    ax.set_xlim(0, 16.2)
    ax.set_xlabel("openFDA FAERS Sweat-Shutdown ROR ± 95% CI (21.05M reports)")
    ax.set_title("B. Neurogenic Pain Modulators: Sweat-Shutdown Risk")

    # Panel C: Pro-Sudomotor vs Cardiac Bradycardia + Memantine Active-Comparator Control!
    ax = axes[2]
    pro = fdf[fdf["drug_class"].isin(["ProSudomotor_Muscarinic", "ProSudomotor_AChEI", "Dementia_ActiveComparator_Ctrl"])].dropna(subset=["ror_pro_sweat", "ror_cardiac_brady_avb"])
    mem_row = pro[pro["drug"] == "Memantine"]
    mem_card = float(mem_row["ror_cardiac_brady_avb"].iloc[0]) if not mem_row.empty else None
    if mem_card:
        ax.axhline(mem_card, color=PAL["amber"], lw=1.15, ls=":", zorder=2)
        ax.text(4.80, mem_card + 0.25, f"Alzheimer's Baseline (Memantine {mem_card:.2f}×)", fontsize=6.9, color="#B45309", fontweight="bold", ha="right")
    lbl_pos = {
        "Donepezil": (0.14, 0.25),
        "Rivastigmine": (0.16, -0.50),
        "Memantine": (0.10, 0.55),
        "Pyridostigmine": (-0.98, 0.55),
        "Bethanechol": (0.16, 0.35),
        "Cevimeline": (0.14, 0.55),
        "Pilocarpine": (-0.65, 0.72),
    }
    for _, r in pro.iterrows():
        if r["drug"] == "Memantine":
            c, mk = PAL["amber"], "s"
        elif r["drug"] in ("Pilocarpine", "Cevimeline"):
            c, mk = PAL["teal"], "o"
        else:
            c, mk = PAL["coral"], ("o" if r["drug_class"] == "ProSudomotor_Muscarinic" else "^")
        ax.scatter(r["ror_pro_sweat"], r["ror_cardiac_brady_avb"], s=92, c=c, marker=mk, edgecolors="#0F172A", lw=0.8, zorder=4)
        dx, dy = lbl_pos.get(r["drug"], (0.1, 0.4))
        ax.annotate(f"{r['drug']}\n({r['ror_pro_sweat'] + 1e-9:.2f}× / {r['ror_cardiac_brady_avb'] + 1e-9:.2f}×)",
                    (r["ror_pro_sweat"], r["ror_cardiac_brady_avb"]),
                    xytext=(r["ror_pro_sweat"] + dx, r["ror_cardiac_brady_avb"] + dy),
                    fontsize=7.2, fontweight="bold")
    ax.axhline(1.0, color="#64748B", lw=0.9, ls="--")
    ax.axvline(1.0, color="#64748B", lw=0.9, ls="--")
    ax.axhspan(0, 1.3, xmin=0.35, xmax=1.0, color="#DCFCE7", alpha=0.45, zorder=1)
    ax.text(3.55, 0.22, "Low-Bradycardia Pro-Sudomotor Zone", fontsize=7.3, color="#166534", fontweight="bold", ha="center")
    ax.set_xlim(0.75, 4.90)
    ax.set_ylim(0.0, 13.0)
    ax.set_xlabel("Pro-Sweat (HYPERHIDROSIS) FAERS ROR")
    ax.set_ylabel("Cardiac Bradycardia / AV-Block FAERS ROR")
    ax.set_title("C. Pro-Sudomotor vs Cardiac Risk (+ Memantine Ctrl)")

    fig.suptitle("Figure 3 | LINCS L1000 Pathway Probes & 21.05M openFDA FAERS Audit (with 95% CIs & Memantine Active-Comparator Control)", fontsize=11.4, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG / "fig03_lincs_l1000_and_faers_neuro_cardiac_tradeoff.png")
    plt.close(fig)


def fig04_chrm3_vs_chrm2_vestibule() -> None:
    vdf = pd.read_csv(OUT / "chrm3_vs_chrm2_allosteric_vestibule_map.csv")
    s1 = pd.read_csv(OUT / "suite1_ternary_chrm3_vs_chrm2_audit.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.5), gridspec_kw={"width_ratios": [1.12, 1.10, 1.05]})

    # Panel A: Orthosteric (100%) vs Allosteric Vestibule (46.7%) with Ballesteros-Weinstein labels!
    bw_map = {
        80: "2.61", 83: "2.64", 84: "2.65", 104: "3.33", 172: "ECL2", 177: "ECL2",
        178: "ECL2", 181: "ECL2", 182: "ECL2", 410: "6.58", 414: "ECL3", 419: "7.32",
        422: "7.35", 423: "7.36", 426: "7.39",
    }
    ax = axes[0]
    allo = vdf[vdf["pocket_site"] == "Allosteric_Vestibule_LY2119620"].sort_values("chrm2_min_dist_a")
    y = np.arange(len(allo))
    cols = [PAL["coral"] if not c else PAL["muted"] for c in allo["conserved"]]
    ax.barh(y, allo["chrm2_min_dist_a"].values, color=cols, height=0.68, edgecolor="#1E293B", lw=0.5)
    labels = [f"M2 {r['chrm2_aa']}{r['chrm2_resnum']}→M3 {r['chrm3_aa']}{r['chrm3_resnum']} ({bw_map.get(int(r['chrm2_resnum']),'')})" for _, r in allo.iterrows()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.4, fontweight="bold")
    ax.set_xlabel("Min Heavy-Atom Distance to PAM LY2119620 in 4MQT (Å)")
    ax.set_xlim(0, 5.4)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=PAL["coral"], ec="#1E293B", lw=0.5), plt.Rectangle((0, 0), 1, 1, fc=PAL["muted"], ec="#1E293B", lw=0.5)]
    ax.legend(handles, ["Divergent M3≠M2 (8/15)", "Conserved M3=M2 (7/15)"], loc="lower right", fontsize=7.4)
    ax.set_title("A. 8E9Z vs 4MQT Vestibule Handles (BW)\n(Orthosteric: 14/14 = 100% Identical)")

    # Panel B: Ternary Boltz-2 CHRM3+ACh vs Cardiac CHRM2+ACh pIC50 (Strict Supralid Highlighted!)
    ax = axes[1]
    strict_m3 = s1["chrm3_strict_supralid_pam"].values
    strict_m2 = s1["chrm2_strict_supralid_pam"].values
    other = ~(strict_m3 | strict_m2)
    ax.scatter(s1.loc[other, "chrm2_pic50"], s1.loc[other, "chrm3_pic50"], c=PAL["muted"], s=45, alpha=0.72, label="Orthosteric-Invading / Displaces ACh")
    ax.scatter(s1.loc[strict_m2 & (~strict_m3), "chrm2_pic50"], s1.loc[strict_m2 & (~strict_m3), "chrm3_pic50"], c=PAL["blue"], marker="s", s=66, edgecolors="#0F172A", lw=0.7, zorder=4, label="Strict Supralid in CHRM2 Only (n=4)")
    ax.scatter(s1.loc[strict_m3, "chrm2_pic50"], s1.loc[strict_m3, "chrm3_pic50"], c=PAL["teal"], marker="D", s=82, edgecolors="#0F172A", lw=0.9, zorder=5, label="Strict Supralid in CHRM3 (BQCA, 1/30)")
    lo = min(s1["chrm2_pic50"].min(), s1["chrm3_pic50"].min()) - 0.3
    hi = max(s1["chrm2_pic50"].max(), s1["chrm3_pic50"].max()) + 0.3
    ax.plot([lo, hi], [lo, hi], color="#64748B", ls="--", lw=1.0)
    ax.fill_between([lo, hi], [lo, hi], [hi, hi], color="#CCFBF1", alpha=0.22)
    lbl_offsets_4b = {
        "Tiotropium": (-68, -2),
        "Iperoxo": (-50, 10),
        "CHEMBL149484": (-94, -14),
        "LY2119620": (8, -14),
        "Gallamine": (8, 6),
        "BQCA": (-16, 16),
        "Pilocarpine": (8, 4),
    }
    for nm, (dx, dy) in lbl_offsets_4b.items():
        sub_r = s1[s1["ligand_name"] == nm]
        if not sub_r.empty:
            r = sub_r.iloc[0]
            ax.annotate(nm, (r["chrm2_pic50"], r["chrm3_pic50"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.4, fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.55, color="#475569"))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Cardiac CHRM2 + ACh Boltz-2 pIC50")
    ax.set_ylabel("Eccrine CHRM3 + ACh Boltz-2 pIC50")
    ax.legend(loc="lower right", fontsize=7.0)
    ax.set_title("B. Ternary Screen (30 Ligands × M3/M2 + ACh)")

    # Panel C: Strict Biophysical Supralid Audit in CHRM3 (Candidate->Orthosteric Core vs ACh->W504/N508!)
    ax = axes[2]
    c_c = [PAL["teal"] if b else PAL["amber"] for b in s1["chrm3_strict_supralid_pam"]]
    ax.scatter(s1["chrm3_ach_wn_a"], s1["chrm3_cand_orth_core_a"], c=c_c, s=54, edgecolors="#0F172A", lw=0.5, zorder=4)
    ax.axvline(5.0, color=PAL["navy"], ls="--", lw=1.0)
    ax.axhline(4.5, color=PAL["navy"], ls="--", lw=1.0)
    ax.axvspan(1.8, 5.0, ymin=(4.5 - 1.2) / (7.8 - 1.2), ymax=1.0, color="#DCFCE7", alpha=0.38, zorder=1)
    ax.text(3.38, 6.08, "Strict Supralid\nZone (ACh Deep,\nCand ≥4.5 Å)", fontsize=6.4, color="#166534", fontweight="bold", ha="center", va="center")
    lbl_offsets_4c = {
        "AC-42": (14, -2),
        "BQCA": (14, 14),
        "Gallamine": (16, -2),
        "LY2119620": (14, 4),
        "CHEMBL149484": (-38, 18),
        "Iperoxo": (-16, -46),
        "Tiotropium": (-56, 14),
    }
    for nm, (dx, dy) in lbl_offsets_4c.items():
        sub_r = s1[s1["ligand_name"] == nm]
        if not sub_r.empty:
            r = sub_r.iloc[0]
            disp = "AC-42 (outside vest.)" if nm == "AC-42" else nm
            ax.annotate(disp, (r["chrm3_ach_wn_a"], r["chrm3_cand_orth_core_a"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.1 if nm == "AC-42" else 7.3, fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.52, color="#475569"))
    ax.set_xlim(1.8, 18.0)
    ax.set_ylim(1.2, 7.8)
    ax.set_xlabel("Endogenous ACh → CHRM3 Deep W504/N508 (Å)")
    ax.set_ylabel("Candidate → CHRM3 Orthosteric Core (Å)")
    ax.set_title("C. Strict Supralid Geometry Audit in CHRM3")

    fig.suptitle("Figure 4 | Structural Blueprint (8E9Z vs 4MQT) & Strict Supralid Co-Occupancy Audit Exposing Orthosteric Invasion by Existing M3 Scaffolds", fontsize=11.3, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG / "fig04_chrm3_vs_chrm2_allosteric_vestibule_ternary.png")
    plt.close(fig)


def fig05_boltz2_mrgprx2_par2_screen() -> None:
    from rdkit import Chem

    m6 = json.loads((OUT / "module06_integrated_rescue_summary.json").read_text())
    manifest = json.loads((OUT / "boltz2_rescue_manifest.json").read_text())
    s2 = pd.read_csv(OUT / "suite2_mrgprx2_vs_chrm3_topical_screen.csv")
    bench = pd.read_csv(OUT / "boltz2_external_chembl_benchmark.csv")
    smi_map = {l["name"]: l.get("smiles") for l in manifest.get("suite2_ligands", [])}

    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.7), gridspec_kw={"width_ratios": [1.05, 1.22, 1.05]})

    # Panel A: Honest Stratified External ChEMBL Audit (NO Simpson's Pooling!)
    ax = axes[0]
    b_bin = bench[bench["receptor"].isin(["MRGPRX2", "CHRM3", "PAR2"])]
    rc_map = {"MRGPRX2": PAL["purple"], "CHRM3": PAL["coral"], "PAR2": PAL["teal"]}
    for rname, col in rc_map.items():
        sub = b_bin[b_bin["receptor"] == rname]
        if not sub.empty:
            ax.scatter(sub["exp"], sub["pred"], c=col, s=54, alpha=0.85, edgecolors="#0F172A", lw=0.5, label=f"{rname} binary (n={len(sub)})")
    # Also show congeneric ternary CHRM3/CHRM2 openly as hollow markers
    b_t3 = bench[bench["receptor"] == "CHRM3_ternary"]
    b_t2 = bench[bench["receptor"] == "CHRM2_ternary"]
    ax.scatter(b_t3["exp"], b_t3["pred"], facecolors="none", edgecolors=PAL["amber"], marker="s", s=44, lw=1.2, label=f"CHRM3 tern. series (n={len(b_t3)})")
    ax.scatter(b_t2["exp"], b_t2["pred"], facecolors="none", edgecolors=PAL["slate"], marker="^", s=44, lw=1.2, label=f"CHRM2 tern. series (n={len(b_t2)})")
    lo = min(bench["exp"].min(), bench["pred"].min()) - 0.3
    hi = max(bench["exp"].max(), bench["pred"].max()) + 0.3
    ax.plot([lo, hi], [lo, hi], color="#64748B", ls="--", lw=1.0)
    bm = m6["boltz2_external_chembl_benchmark"]
    ax.text(0.03, 0.96,
            f"CHRM3 bin (n={bm['CHRM3_binary_diverse_ki']['n']}, Ki): ρ={bm['CHRM3_binary_diverse_ki']['spearman_rho']:+.2f}, p={bm['CHRM3_binary_diverse_ki']['spearman_p']:.3f}\n"
            f"M3/M2 tern. (n=8 series): ρ={bm['CHRM3_ternary_congeneric']['spearman_rho']:+.2f} / {bm['CHRM2_ternary_congeneric']['spearman_rho']:+.2f}\n"
            f"MRGPRX2 (n={bm['MRGPRX2_binary']['n']}, 6@10.0): ρ={bm['MRGPRX2_binary']['spearman_rho']:+.2f} (ceiling)\n"
            f"PAR2 dedup (n={bm['PAR2_binary_dedup_scaffolds']['n']}): ρ={bm['PAR2_binary_dedup_scaffolds']['spearman_rho']:+.2f} (ceiling)",
            transform=ax.transAxes, va="top", fontsize=7.0, bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec="#CBD5E1"))
    ax.set_xlabel("Experimental Human ChEMBL pChEMBL (Ki binary / median)")
    ax.set_ylabel("GPU Boltz-2 Predicted pIC50")
    ax.legend(loc="lower right", fontsize=6.7)
    ax.set_title("A. Stratified ChEMBL Audit (Binary vs Congeneric/Shallow)")

    # Panel B: Sweat-Sparing Selectivity Map with Fixed Anticholinergic Safety Tiering!
    ax = axes[1]
    tier = s2["sweat_safety_tier"].values
    top_v = s2["topical_viable"].fillna(False).values
    is_risk = tier == "Anticholinergic_or_FAERS_Sweat_Risk"
    is_conf = tier == "Confirmed_FAERS_Sweat_Sparing"
    is_prec = tier == "Unconfirmed_Preclinical_LowN"
    ax.scatter(s2.loc[is_risk, "chrm3_pic50"], s2.loc[is_risk, "mrg_pic50"], c=PAL["coral"], marker="x", s=58, lw=1.7, zorder=5, label="Antichol / FAERS Sweat Risk")
    ax.scatter(s2.loc[is_prec, "chrm3_pic50"], s2.loc[is_prec, "mrg_pic50"], c=PAL["muted"], s=40, alpha=0.72, edgecolors="#334155", lw=0.4, label="Preclinical / FAERS N<1,000")
    ax.scatter(s2.loc[is_conf & (~top_v), "chrm3_pic50"], s2.loc[is_conf & (~top_v), "mrg_pic50"], c=PAL["blue"], s=52, alpha=0.88, edgecolors="#0F172A", lw=0.5, zorder=4, label="Confirmed Sweat-Sparing (Oral)")
    ax.scatter(s2.loc[is_conf & top_v, "chrm3_pic50"], s2.loc[is_conf & top_v, "mrg_pic50"], c=PAL["teal"], s=68, edgecolors="#0F172A", lw=0.7, zorder=5, label="Confirmed Sweat-Sparing + Topical")
    lo2 = min(s2["chrm3_pic50"].min(), s2["mrg_pic50"].min()) - 0.25
    hi2 = max(s2["chrm3_pic50"].max(), s2["mrg_pic50"].max()) + 0.35
    ax.plot([lo2, hi2], [lo2, hi2], color="#64748B", ls="--", lw=1.0)
    ax.fill_between([lo2, 6.2], [6.0, 6.0], [hi2, hi2], color="#CCFBF1", alpha=0.22)
    lbl_offsets_5b = {
        "CHEMBL459723": (-20, 14),
        "CHEMBL503688": (-88, 12),
        "Flumatinib": (-88, 36),
        "Saracatinib": (-108, 18),
        "EP262": (-72, 10),
        "Ruxolitinib": (-102, -6),
        "Amitriptyline": (-72, 16),
        "Olanzapine": (10, -14),
        "Promethazine": (8, 6),
        "Glycopyrrolate": (-78, -16),
    }
    for nm, (dx, dy) in lbl_offsets_5b.items():
        sub_r = s2[s2["ligand_name"] == nm]
        if not sub_r.empty:
            r = sub_r.iloc[0]
            ax.annotate(nm, (r["chrm3_pic50"], r["mrg_pic50"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.1, fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.5, color="#475569"))
    ax.set_xlim(lo2, hi2 + 0.25)
    ax.set_ylim(lo2, hi2)
    ax.set_xlabel("Off-Target CHRM3 Boltz-2 pIC50 (Sweat Block Risk →)")
    ax.set_ylabel("On-Target MRGPRX2 Boltz-2 pIC50")
    ax.legend(loc="lower right", fontsize=6.8)
    ax.set_title(f"B. MRGPRX2 vs CHRM3 Selectivity & Safety Tiers (n={len(s2)})")

    # Panel C: Top 10 Chemically Distinct PAR2 (F2RL1) Scaffolds (deduplicating AZ3451=CHEMBL4128763=CHEMBL5431335!)
    ax = axes[2]
    p2_all = s2.dropna(subset=["par2_pic50"]).sort_values("par2_pic50", ascending=False).copy()

    def _conn_key(nm: str) -> str:
        smi = smi_map.get(nm)
        if not smi:
            return nm
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True) if m else nm

    p2_all["_conn"] = p2_all["ligand_name"].apply(_conn_key)
    # Prefer named reference (AZ3451) over raw ChEMBL ID duplicates of the exact same connectivity SMILES
    p2_all["_is_named"] = (~p2_all["ligand_name"].str.startswith("CHEMBL")).astype(int)
    p2_dedup = (
        p2_all.sort_values(["_is_named", "par2_pic50"], ascending=[False, False])
        .drop_duplicates("_conn", keep="first")
        .sort_values("par2_pic50", ascending=False)
        .head(10)
        .iloc[::-1]
    )
    yp = np.arange(len(p2_dedup))
    cols_p = [PAL["teal"] if bool(r["topical_viable"]) else PAL["purple"] for _, r in p2_dedup.iterrows()]
    ax.barh(yp, p2_dedup["par2_pic50"].values, color=cols_p, height=0.65, edgecolor="#1E293B", lw=0.5)
    ax.set_yticks(yp)
    ax.set_yticklabels(p2_dedup["ligand_name"].values, fontsize=8.0)
    for yi, (_, r) in enumerate(p2_dedup.iterrows()):
        kp = f" Kp={r['potts_guy_log_kp']:.1f}" if pd.notna(r["potts_guy_log_kp"]) else ""
        ax.text(r["par2_pic50"] + 0.08, yi, f"{r['par2_pic50']:.2f}{kp}", va="center", fontsize=7.3, fontweight="bold")
    ax.set_xlim(0, p2_dedup["par2_pic50"].max() + 2.55)
    ax.set_xlabel("PAR2 (F2RL1) Boltz-2 pIC50 (Distinct Scaffolds)")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=PAL["teal"], ec="#1E293B", lw=0.5), plt.Rectangle((0, 0), 1, 1, fc=PAL["purple"], ec="#1E293B", lw=0.5)]
    ax.legend(handles, ["Topical-Viable (TPSA≤90)", "Systemic / Other"], loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.4, frameon=True)
    ax.set_title("C. Top 10 Distinct PAR2 (F2RL1) Scaffolds")

    fig.suptitle("Figure 5 | 265-Complex Boltz-2 Screen Benchmarks Stratified External ChEMBL Limits & Anticholinergic-Filtered MRGPRX2/PAR2 Selectivity", fontsize=11.1, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG / "fig05_boltz2_265complex_mrgprx2_par2_topical_screen.png")
    plt.close(fig)


def fig06_openmm_md() -> None:
    m6 = json.loads((OUT / "module06_integrated_rescue_summary.json").read_text())
    md_df = pd.read_csv(OUT / "openmm_md_scorecard.csv")
    traj = pd.read_csv(OUT / "openmm_md_trajectories.csv")

    def _short_lbl(r: pd.Series) -> str:
        ln = str(r["ligand_name"])
        if ln.lower().startswith("salicylic"):
            ln = "Salicylic (10 HA)"
        rec = str(r["receptor"]).split("_")[0]
        if not bool(r["covalent_topology_verified"]):
            tag = " [QUAR]"
        elif not bool(r.get("stereochemistry_3d_verified", True)):
            tag = " [INV]"
        else:
            tag = ""
        return f"{ln}@{rec}{tag}"

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.8), gridspec_kw={"width_ratios": [1.14, 0.98, 1.34]})

    # Panel A: Explicit-Solvent 20 ns Ligand Heavy-Atom RMSD Trajectories (MRGPRX2)
    ax = axes[0]
    mrg_ids = md_df[md_df["receptor"] == "MRGPRX2"]["job_id"].tolist()
    pal_list = [PAL["coral"], PAL["navy"], PAL["teal"], PAL["blue"], PAL["purple"], PAL["muted"]]
    for idx, jid in enumerate(mrg_ids):
        sub = traj[traj["job_id"] == jid].sort_values("time_ns")
        if sub.empty:
            continue
        row_m = md_df[md_df["job_id"] == jid].iloc[0]
        lname = str(row_m["ligand_name"])
        is_dec = "salicylic" in lname.lower()
        is_inv = not bool(row_m.get("stereochemistry_3d_verified", True))
        ls = "--" if is_dec else ("-." if is_inv else "-")
        lw = 1.9 if (is_inv or is_dec) else 1.45
        c = PAL["amber"] if is_dec else pal_list[idx % len(pal_list)]
        rmsd_s = sub["lig_heavy_rmsd_a"].rolling(5, min_periods=1).mean()
        mean_r = float(row_m["eq10ns_lig_rmsd_mean_a"])
        disp = f"{lname} [INV (1S,3R)]" if is_inv else lname
        ax.plot(sub["time_ns"], rmsd_s, color=c, ls=ls, lw=lw, label=f"{disp} ({mean_r + 1e-9:.2f} Å)")
    ax.axhline(3.5, color="#64748B", ls=":", lw=1.0, label="Stability Cutoff (3.5 Å)")
    ax.set_ylim(0.8, 5.25)
    ax.set_xlabel("Explicit-Solvent MD Production Time (ns)")
    ax.set_ylabel("Ligand Heavy-Atom RMSD vs Post-Min (Å)")
    ax.legend(loc="upper center", fontsize=6.5, frameon=True, ncol=2, columnspacing=0.6)
    ax.set_title("A. 20 ns OpenMM CUDA MD: MRGPRX2 Neutral-State Poses")

    # Panel B: Steric Clash Relaxation (9 Cov+Stereo Verified, 2 Chiral-Inv, 1 Quarantined)
    ax = axes[1]
    short_names = [_short_lbl(r) for _, r in md_df.iterrows()]
    y = np.arange(len(md_df))
    ax.barh(y + 0.18, md_df["pre_md_clashes_lt_2p5a"].values, height=0.34, color=PAL["coral"], alpha=0.8, label="Raw Boltz-2 (<2.5 Å)")
    eq_cols = []
    for _, r in md_df.iterrows():
        if not bool(r["covalent_topology_verified"]):
            eq_cols.append("#94A3B8")
        elif not bool(r.get("stereochemistry_3d_verified", True)):
            eq_cols.append(PAL["amber"])
        else:
            eq_cols.append(PAL["teal"])
    ax.barh(y - 0.18, md_df["eq10ns_clashes_lt_2p5a"].values, height=0.34, color=eq_cols)
    ax.set_yticks(y)
    ax.set_yticklabels(short_names, fontsize=7.2)
    ax.set_xlabel("Protein–Ligand Heavy-Atom Contacts < 2.5 Å")
    handles_6b = [
        plt.Rectangle((0, 0), 1, 1, fc=PAL["coral"], alpha=0.8),
        plt.Rectangle((0, 0), 1, 1, fc=PAL["teal"]),
    ]
    ax.legend(handles_6b, ["Raw Boltz-2 (<2.5 Å)", "Equilibrated 10–20 ns MD"], loc="lower right", fontsize=7.3)
    ax.set_title("B. Explicit-Solvent Clash Relaxation Audit")

    # Panel C: Equilibrated Enthalpy + Heavy-Atom Efficiency (dE/n_HA) + 3D Stereo & Quarantine Flags!
    ax = axes[2]
    md_s = md_df.sort_values(
        ["fully_verified_cov_and_stereo", "covalent_topology_verified", "eq10ns_e_total_kcal"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    y2 = np.arange(len(md_s))
    rec_col = {"MRGPRX2": PAL["purple"], "CHRM3_dICL3": PAL["teal"], "CHRM2_dICL3": PAL["coral"], "PAR2_F2RL1": PAL["blue"]}
    for yi, (_, r) in enumerate(md_s.iterrows()):
        cov_ok = bool(r["covalent_topology_verified"])
        st_ok = bool(r.get("stereochemistry_3d_verified", True))
        if not cov_ok:
            col, hatch = "#CBD5E1", "///"
        elif not st_ok:
            col, hatch = "#FDE68A", "//"
        elif "salicylic" in str(r["ligand_name"]).lower():
            col, hatch = PAL["amber"], None
        else:
            col, hatch = rec_col.get(r["receptor"], PAL["slate"]), None
        ax.barh(yi, r["eq10ns_e_total_kcal"], xerr=r["eq10ns_e_total_sd_kcal"], color=col, hatch=hatch,
                height=0.65, edgecolor="#1E293B", lw=0.5, capsize=2.3, error_kw={"lw": 0.75})
        de_ha = float(r["eq10ns_de_per_heavy_atom_kcal"])
        et_v = float(r["eq10ns_e_total_kcal"])
        if not cov_ok:
            lbl_e = "QUARANTINED (ACh bug + stereo inv)"
        elif not st_ok:
            lbl_e = f"{et_v - 1e-9:.1f} ({de_ha:.2f}/HA) [Boltz-2 INV]"
        else:
            fail_s = " [RMSD>3.5Å]" if not bool(r["stable_bound_pose"]) else ""
            lbl_e = f"{et_v - (1e-9 if et_v < 0 else -1e-9):.1f} ({de_ha:.2f}/HA){fail_s}"
        ax.text(r["eq10ns_e_total_kcal"] - r["eq10ns_e_total_sd_kcal"] - 1.4, yi, lbl_e, va="center", ha="right",
                fontsize=6.4, fontweight="bold", color="#64748B" if not cov_ok else ("#92400E" if not st_ok else "#0F172A"))
    ax.axvline(0, color="#0F172A", lw=0.8)
    ax.set_yticks(y2)
    ax.set_yticklabels([_short_lbl(r) for _, r in md_s.iterrows()], fontsize=7.2)
    mw_r = m6["openmm_explicit_md_summary"]["mw_confounding_mrgprx2_de_vs_nha"]["pearson_r"]
    ax.text(0.02, 0.71, f"MW Confounding Audit:\nMRGPRX2 ΔE vs n_HA: r={mw_r:+.3f}\n(Salicylic −2.75/HA > actives!)",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.6, bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#F59E0B"))
    ax.set_xlim(-142, 5)
    ax.set_xlabel("Equilibrated ΔE_total (kcal/mol) & Ligand Efficiency (kcal/mol/HA)")
    ax.set_title("C. Enthalpy, MW Confounding (ΔE/HA) & Stereo/Topo Audit")

    fig.suptitle("Figure 6 | Exploratory Explicit-Solvent GPU OpenMM MD (9/12 Stereo+Cov Verified = 180 ns; 2 Boltz-2 Chiral-Inv; 1 Cov-Quar)", fontsize=11.1, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG / "fig06_openmm_explicit_md_240ns_physics.png")
    plt.close(fig)


def fig07_therapeutic_blueprint() -> None:
    mat = pd.read_csv(OUT / "axis_b_integrated_therapeutic_matrix.csv")
    fdf = pd.read_csv(OUT / "faers_chembl_axis_b_neuro_eccrine_audit.csv")

    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.1), gridspec_kw={"width_ratios": [1.18, 1.10]})

    # Panel A: Triangulated Safety & Permeability Landscape (Aligned with strict topical_viable & anticholinergic risk!)
    ax = axes[0]
    plot_df = fdf.dropna(subset=["potts_guy_log_kp"]).copy()
    plot_df["is_zero_sd"] = plot_df["ror_sweat_shutdown"].isna()
    plot_df["ror_sd_plot"] = plot_df["ror_sweat_shutdown"].fillna(0.28).clip(0.22, 60.0)
    antichol_cls = {"Neurogenic_TCA", "H1_1stGen_Antichol", "CNS_Antichol_Anchor", "Muscarinic_Antagonist"}
    for _, r in plot_df.iterrows():
        is_ac = (r["drug_class"] in antichol_cls) or (pd.notna(r.get("nm_CHRM3")) and float(r["nm_CHRM3"]) < 200.0)
        if is_ac:
            c = PAL["coral"]
        elif r["drug_class"] in ("Neurogenic_a2d", "Neurogenic_NaV_Topical", "Neurogenic_TRPV1_Topical", "Neurogenic_Topical"):
            c = PAL["teal"]
        elif r["drug_class"] in ("AxisB2_Retinoid", "AxisB2_Keratolytic"):
            c = PAL["blue"]
        elif r["drug_class"] == "ProSudomotor_Muscarinic":
            c = PAL["green"]
        elif r["drug_class"] == "JAK_Inhibitor":
            c = PAL["purple"]
        else:
            c = PAL["slate"]
        is_top = bool(r.get("topical_viable", False))
        mk = "o" if is_top else ("s" if bool(r.get("ionizable_dermal_caveat", False)) else "^")
        if bool(r["is_zero_sd"]):
            ax.scatter(r["potts_guy_log_kp"], r["ror_sd_plot"], facecolors="white", edgecolors=c, marker=mk, s=54, lw=1.55, zorder=3)
        else:
            ax.scatter(r["potts_guy_log_kp"], r["ror_sd_plot"], c=c, marker=mk, s=56, alpha=0.88, edgecolors="#0F172A", lw=0.45, zorder=4)
    ax.set_yscale("log")
    ax.axhline(3.0, color=PAL["coral"], ls="--", lw=1.0)
    ax.axhline(0.28, color="#94A3B8", ls=":", lw=0.9)
    ax.axvline(-3.2, color=PAL["blue"], ls="--", lw=1.0)
    # Green shading strictly bounded to passive topical window (-3.2 <= log Kp <= -1.2) and ROR < 2.5
    ax.axhspan(0.22, 2.5, xmin=(-3.2 - (-8.1)) / (-0.2 - (-8.1)), xmax=(-1.2 - (-8.1)) / (-0.2 - (-8.1)), color="#DCFCE7", alpha=0.25)
    ax.text(-1.68, 1.95, "Passive Topical +\nLow Sweat-Shutdown", fontsize=7.1, color="#166534", fontweight="bold", ha="center", va="center")
    ax.text(-5.65, 0.20, "Hollow = 0 FAERS sweat-shutdown reports (y=0.28)\nCircle=topical_viable; Square=ionizable; Triangle=oral/non-topical; Red=antichol.", fontsize=6.2, color="#475569", style="italic", ha="center", va="center")
    ax.text(-1.85, 35.0, "Elevated FAERS Sweat-Shutdown Signal (ROR ≥ 3×)", fontsize=7.6, color="#9F1239", fontweight="bold", ha="center")
    hl_offsets = {
        "Pregabalin": (-54, -4),
        "Cetirizine": (-52, 8),
        "Lidocaine": (10, 4),
        "Olanzapine": (10, -10),
        "Ruxolitinib": (8, 7),
        "Pilocarpine": (-48, 12),
        "Losmapimod": (-32, -16),
        "Bilastine": (-36, 13),
        "Capsaicin": (-8, 26),
        "Promethazine": (10, -16),
        "Adapalene": (-46, 16),
        "Amitriptyline": (8, 4),
        "Glycopyrrolate": (-72, 4),
        "Oxybutynin": (8, 5),
        "Topiramate": (8, -3),
    }
    for nm, (dx, dy) in hl_offsets.items():
        sub = plot_df[plot_df["drug"] == nm]
        if not sub.empty:
            r = sub.iloc[0]
            ax.annotate(nm, (r["potts_guy_log_kp"], r["ror_sd_plot"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.1, fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.48, color="#64748B"))
    ax.set_xlim(-8.1, -0.2)
    ax.set_ylim(0.15, 65.0)
    ax.set_xlabel("RDKit Potts-Guy Neutral Skin Permeability log Kp (cm/h)")
    ax.set_ylabel("openFDA FAERS Sweat-Shutdown ROR (log scale)")
    ax.set_title("A. Dermal Permeability, Ionization & FAERS Sweat Liability")

    # Panel B: Non-Directive Preclinical Research Framework
    ax = axes[1]
    ax.axis("off")
    col_map = {
        "Axis_B1_Eccrine_ER_CHRM3": ("#CCFBF1", "#0F766E", "AXIS B1: Deep Eccrine ER/CHRM3 Collapse (Preclinical)"),
        "Axis_B2_Acrosyringeal_Plug": ("#DBEAFE", "#1D4ED8", "AXIS B2: Acrosyringeal Plug & Protease-PAR2 (Preclinical)"),
        "Axis_B3_NoWheal_NeuroSting": ("#EDE9FE", "#6D28D9", "AXIS B3: No-Wheal hPEP.CHRNA7/TRPV1 Sting (Preclinical)"),
        "FAERS_Anticholinergic_Signal": ("#FFE4E6", "#BE123C", "FAERS PHARMACOVIGILANCE SIGNAL: Anticholinergic Trap"),
    }
    y_pos = 0.98
    for endotype, (bg, fg, title) in col_map.items():
        sub = mat[mat["sub_endotype"] == endotype]
        box_h = 0.044 + 0.047 * len(sub)
        ax.add_patch(plt.Rectangle((0.005, y_pos - box_h), 0.99, box_h, fc=bg, ec=fg, lw=1.2, transform=ax.transAxes))
        ax.text(0.025, y_pos - 0.018, title, transform=ax.transAxes, fontsize=8.1, fontweight="bold", color=fg, va="top")
        cy = y_pos - 0.056
        for _, r in sub.iterrows():
            drug = str(r["representative_drug"])
            desc = str(r["molecular_target"])
            ax.text(0.030, cy, f"• {drug}: {desc}", transform=ax.transAxes, fontsize=6.9, color="#0F172A", va="top")
            cy -= 0.045
        y_pos -= (box_h + 0.022)
    ax.set_title("B. Sub-Endotype Preclinical Research Framework (Non-Clinical)", pad=8)

    fig.suptitle("Figure 7 | Integrated Axis B1 / B2 / B3 Preclinical Research Blueprint: Sweat-Sparing & Neuro-Cutaneous Hypotheses", fontsize=11.4, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG / "fig07_axis_b_subendotype_therapeutic_blueprint.png")
    plt.close(fig)


def main() -> None:
    fig01_axis_b1_vs_b2()
    print("Generated fig01", flush=True)
    fig02_human_drg_tricellular()
    print("Generated fig02", flush=True)
    fig03_lincs_faers()
    print("Generated fig03", flush=True)
    fig04_chrm3_vs_chrm2_vestibule()
    print("Generated fig04", flush=True)
    fig05_boltz2_mrgprx2_par2_screen()
    print("Generated fig05", flush=True)
    fig06_openmm_md()
    print("Generated fig06", flush=True)
    fig07_therapeutic_blueprint()
    print("Generated fig07", flush=True)
    print("=== ALL 7 FIGURES (v1.1 HARDENED) GENERATED AT 300 DPI ===", flush=True)


if __name__ == "__main__":
    main()
