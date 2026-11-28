#!/usr/bin/env python3
"""Step 6 — Generate 4 Publication-Grade (300 DPI) Visually Verified Figures for
Investigation 06 (MRGPRX2 3D Ensemble Docking, Scaffold-CV Multi-Task ML & FAERS Validation).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CURATED = ROOT / "data" / "curated"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

BG = "#FAFBFD"
INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
CRIMSON = "#DC2626"
CORAL = "#EA580C"
TEAL = "#0D9488"
BLUE = "#2563EB"
INDIGO = "#4F46E5"
AMBER = "#D97706"
SLATE = "#64748B"


def style_ax(ax) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")


def plot_fig1(redock: dict, master: pd.DataFrame, summary: dict) -> None:
    """Fig 1: 4-GPCR Experimental Self-Redocking + Full 2,878-Drug 3D Energy Landscape."""
    fig = plt.figure(figsize=(15.8, 7.0), dpi=300, facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.96, 1.24], wspace=0.24, left=0.145, right=0.97, top=0.80, bottom=0.145)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])
    style_ax(axA)
    style_ax(axB)

    # Panel A: Self-Redocking RMSD across all 4 experimental GPCRs
    keys = ["HRH1_3RZE", "CHRM3_4U15", "MRGPRX2_7S8O", "MRGPRX2_7VDH"]
    nice = [
        "HRH1 (3RZE · 3.10 Å)\n(E)-Doxepin",
        "CHRM3 (4U15 · 2.80 Å)\nTiotropium",
        "MRGPRX2 (7S8O · 2.58 Å)\n(R)-ZINC-3573",
        "MRGPRX2 (7VDH · 2.90 Å)\nCompound 48/80",
    ]
    y = np.arange(len(keys))[::-1]
    top1 = [redock[k]["redock_validation"]["top1_rmsd_a"] for k in keys]
    best9 = [redock[k]["redock_validation"]["best_of_9_rmsd_a"] for k in keys]
    affs = [redock[k]["redock_validation"]["top1_affinity_kcal"] for k in keys]

    axA.axvline(2.0, color=TEAL, linestyle="--", linewidth=1.3, zorder=1, label="Classic 2.0 Å redocking threshold")
    axA.barh(y + 0.16, top1, height=0.28, color="#FCA5A5", edgecolor=CRIMSON, lw=1.0, label="Top-1 pose RMSD (Å)", zorder=2)
    axA.barh(y - 0.16, best9, height=0.28, color=BLUE, alpha=0.88, label="Best-of-9 pose RMSD (Å)", zorder=3)

    for yi, t1, b9, af in zip(y, top1, best9, affs):
        axA.text(t1 + 0.10, yi + 0.16, f"{t1:.2f} Å ({af:.1f} kcal/mol)", va="center", fontsize=7.9, color=INK)
        axA.text(b9 + 0.10, yi - 0.16, f"{b9:.2f} Å", va="center", fontsize=7.9, fontweight="bold", color=BLUE)

    axA.set_yticks(y)
    axA.set_yticklabels(nice, fontsize=8.4, fontweight="bold", color=INK)
    axA.set_xlim(0, 7.9)
    axA.set_ylim(-0.65, 3.65)
    axA.set_xlabel("Heavy-Atom Self-Redocking RMSD vs. Experimental Co-Crystal (Å)", fontsize=9.0, color=INK, labelpad=7)
    axA.set_title("A. Zero-Leakage Self-Redocking Across All 4 GPCRs\n(Deep HRH1/CHRM3 Pockets vs. Shallow MRGPRX2 Basin)", fontsize=10.3, fontweight="bold", color=INK, loc="left", pad=12)
    axA.grid(axis="x", color=GRID, linestyle=":", lw=0.85)
    axA.legend(loc="lower right", fontsize=7.7, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    exp_b = summary["experimental_docking_benchmark"]
    axA.text(
        0.98, 0.96,
        f"ChEMBL MRGPRX2 Actives (n={exp_b['n_tested_mrgprx2']}):\n"
        f"• 3D Ensemble ROC-AUC = {exp_b['roc_auc_ensemble']:.3f} (p={exp_b['mannwhitney_p_one_sided']:.3f})\n"
        f"• Active med: {exp_b['active_median_kcal']:.2f} vs Inact: {exp_b['inactive_median_kcal']:.2f} kcal/mol",
        transform=axA.transAxes, ha="right", va="top", fontsize=7.7, color=INK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#EEF2FF", edgecolor="#A5B4FC", lw=0.85),
    )

    # Panel B: 3D Energy Landscape (MRGPRX2 Ensemble vs CHRM3 Dry-Mouth Off-Target)
    d = master.dropna(subset=["vina_mrgprx2_ens_mean", "vina_chrm3_4u15"]).copy()
    d = d[(d["vina_mrgprx2_ens_mean"] >= -12.0) & (d["vina_mrgprx2_ens_mean"] <= -3.5) &
          (d["vina_chrm3_4u15"] >= -13.0) & (d["vina_chrm3_4u15"] <= -3.5)]

    is_cat = d["has_cation_ph74"] == True
    is_par = d["passes_antagonist_pareto"] == True

    axB.scatter(d.loc[~is_cat & ~is_par, "vina_chrm3_4u15"], d.loc[~is_cat & ~is_par, "vina_mrgprx2_ens_mean"],
                s=13, color="#94A3B8", alpha=0.40, edgecolors="none", label=f"Neutral / Anionic / Zwitterionic ({int((~is_cat & ~is_par).sum()):,})", zorder=2)
    axB.scatter(d.loc[is_cat & ~is_par, "vina_chrm3_4u15"], d.loc[is_cat & ~is_par, "vina_mrgprx2_ens_mean"],
                s=16, color=CORAL, alpha=0.45, edgecolors="none", label=f"pH 7.4 Cationic Bases / Quats ({int((is_cat & ~is_par).sum()):,})", zorder=3)
    axB.scatter(d.loc[is_par, "vina_chrm3_4u15"], d.loc[is_par, "vina_mrgprx2_ens_mean"],
                s=46, color=TEAL, alpha=0.92, edgecolors="white", lw=0.7, label=f"Strict Pareto Non-Cationic Candidates ({int(is_par.sum())})", zorder=5)

    # Parity diagonal (MRGPRX2 == CHRM3 affinity)
    axB.plot([-12.5, -4.0], [-12.5, -4.0], color=SLATE, linestyle="--", lw=1.1, zorder=1)
    axB.text(-8.6, -9.15, "Equal affinity\n(MRGPRX2 = CHRM3)", fontsize=7.6, color=MUTED, ha="right", va="bottom")

    # Label canonical benchmark clinical drugs cleanly
    for bname, offset in [("TIOTROPIUM", (0.25, 0.55)), ("DESLORATADINE", (-1.55, 0.65)), ("FEXOFENADINE", (0.35, -0.55)), ("CETIRIZINE", (0.40, 0.45))]:
        sub = d[d["name_upper"] == bname]
        if len(sub):
            r = sub.iloc[0]
            x0, y0 = float(r["vina_chrm3_4u15"]), float(r["vina_mrgprx2_ens_mean"])
            axB.scatter([x0], [y0], s=55, color=INK, marker="D", edgecolors="white", lw=0.8, zorder=6)
            axB.annotate(
                bname.title(), xy=(x0, y0), xytext=(x0 + offset[0], y0 + offset[1]),
                fontsize=7.8, fontweight="bold", color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
                zorder=7,
            )

    axB.set_xlim(-12.6, -3.8)
    axB.set_ylim(-10.8, -3.8)
    axB.invert_xaxis()
    axB.invert_yaxis()
    axB.set_xlabel("CHRM3 (4U15) Dry-Mouth Off-Target Vina Score (kcal/mol; right = stronger)", fontsize=9.0, color=INK, labelpad=7)
    axB.set_ylabel("MRGPRX2 Ensemble (7S8O + 7VDH) Vina Score (kcal/mol; top = stronger)", fontsize=9.0, color=INK)
    axB.set_title(f"B. Full 3D Docking Landscape Across {len(d):,} Approved & Phase-3 Drugs\n(Top-Left = Strong MRGPRX2 + Weak CHRM3 Dry-Mouth Binding)", fontsize=10.3, fontweight="bold", color=INK, loc="left", pad=12)
    axB.grid(color=GRID, linestyle=":", lw=0.85)
    axB.legend(loc="lower right", fontsize=7.7, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle(
        "Structure-Based 3D Ensemble Docking Across 4 Human GPCRs (~11,364 AutoDock Vina Runs)",
        fontsize=13.5, fontweight="bold", color=INK, y=0.955,
    )
    fig.text(
        0.5, 0.905,
        f"Native redocking verification (RCSB PDB 7S8O, 7VDH, 4U15, 3RZE) + physiological pH 7.4 docking of {len(d):,} approved & Phase-3 clinical drugs",
        ha="center", fontsize=9.4, color=MUTED,
    )
    fig.text(
        0.5, 0.02,
        "AutoDock Vina v1.2.7 (exh=8 global 4-GPCR screen + exh=32 refinement on 168 finalists; Meeko pH 7.4; 17-core Apple M5 Pro). Research only.",
        ha="center", fontsize=8.0, color=MUTED, style="italic",
    )
    out = FIGS / "fig1_3d_docking_validation_and_landscape.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig2(bench: dict) -> None:
    """Fig 2: True Zero-Leakage Bemis-Murcko Scaffold 5-Fold CV + Conformal Calibration."""
    fig = plt.figure(figsize=(15.6, 7.1), dpi=300, facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.25, left=0.07, right=0.97, top=0.79, bottom=0.175)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])
    style_ax(axA)
    style_ax(axB)

    tasks = bench["tasks"]
    order = ["BBB_B3DB", "CHRM3_DRY", "HRH1_PKI", "HERG_CARDIO", "MRGPRX2_ACT"]
    labels = [
        f"BBB (B3DB)\n{tasks['BBB_B3DB']['n_compounds']:,} mols\n{tasks['BBB_B3DB']['n_unique_scaffolds']:,} scaffs",
        f"CHRM3 Dry\n{tasks['CHRM3_DRY']['n_compounds']:,} mols\n{tasks['CHRM3_DRY']['n_unique_scaffolds']:,} scaffs",
        f"HRH1 H1\n{tasks['HRH1_PKI']['n_compounds']:,} mols\n{tasks['HRH1_PKI']['n_unique_scaffolds']:,} scaffs",
        f"hERG Cardio\n{tasks['HERG_CARDIO']['n_compounds']:,} mols\n{tasks['HERG_CARDIO']['n_unique_scaffolds']:,} scaffs",
        f"MRGPRX2\n{tasks['MRGPRX2_ACT']['n_compounds']:,} mols\n{tasks['MRGPRX2_ACT']['n_unique_scaffolds']:,} scaffs",
    ]
    # Use ROC-AUC (or clinical-threshold ROC-AUC for regression tasks) for unified Panel A comparison, plus print R² on bars!
    mlp_s, lgb_s, rf_s, ens_s, ens_lo, ens_hi, extra_txt = [], [], [], [], [], [], []
    for k in order:
        t = tasks[k]
        if t["type"] == "classification":
            mlp_s.append(t["roc_auc_mlp_mps"][0])
            lgb_s.append(t["roc_auc_lgb"][0])
            rf_s.append(t["roc_auc_rf"][0])
            ens_s.append(t["roc_auc_ensemble"][0])
            ens_lo.append(t["roc_auc_ensemble"][1])
            ens_hi.append(t["roc_auc_ensemble"][2])
            extra_txt.append(f"AUC {t['roc_auc_ensemble'][0]:.3f}")
        else:
            # Show R² directly for regression? Better: plot standardized ROC-AUC for ALL 5 (clinical threshold for reg) AND show R²!
            # Compute per-model threshold AUC cleanly from saved OOF CSVs!
            oof = pd.read_csv(CURATED / f"oof_{k.lower()}.csv")
            from sklearn.metrics import roc_auc_score
            yb = (oof["y_true"] >= t["binary_threshold_pchembl"]).astype(int)
            mlp_s.append(float(roc_auc_score(yb, oof["oof_mlp"])))
            lgb_s.append(float(roc_auc_score(yb, oof["oof_lgb"])))
            rf_s.append(float(roc_auc_score(yb, oof["oof_rf"])))
            ens_s.append(t["roc_auc_at_threshold"][0])
            ens_lo.append(t["roc_auc_at_threshold"][1])
            ens_hi.append(t["roc_auc_at_threshold"][2])
            extra_txt.append(f"AUC {t['roc_auc_at_threshold'][0]:.3f} (R²={t['r2_ensemble'][0]:.2f})")

    x = np.arange(len(order))
    w = 0.19
    axA.bar(x - 1.5 * w, mlp_s, width=w, color=INDIGO, alpha=0.86, label="PyTorch Residual MLP (M5 Pro MPS GPU)")
    axA.bar(x - 0.5 * w, lgb_s, width=w, color=TEAL, alpha=0.86, label="HistGBDT (Leaf-Wise Histogram Trees)")
    axA.bar(x + 0.5 * w, rf_s, width=w, color=AMBER, alpha=0.86, label="Random Forest (350 Trees)")
    axA.bar(x + 1.5 * w, ens_s, width=w, color=CRIMSON, alpha=0.92, label="Stacked Ensemble (95% Bootstrap CI)")
    axA.errorbar(
        x + 1.5 * w, ens_s,
        yerr=[np.array(ens_s) - np.array(ens_lo), np.array(ens_hi) - np.array(ens_s)],
        fmt="none", ecolor=INK, elinewidth=1.4, capsize=3, zorder=5,
    )
    for xi, es, eh, txt in zip(x, ens_s, ens_hi, extra_txt):
        axA.text(xi + 0.08, max(es, eh) + 0.016, txt, ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=INK)

    axA.set_xticks(x)
    axA.set_xticklabels(labels, fontsize=8.1, fontweight="bold", color=INK)
    axA.set_ylim(0.50, 1.04)
    axA.set_ylabel("Strict Bemis-Murcko Scaffold 5-Fold CV ROC-AUC", fontsize=9.1, color=INK)
    axA.set_title("A. Zero-Leakage Scaffold-Split Benchmarks Across 19,440 Compounds\n(Zero Shared Ring-Linker Scaffolds Between Train & Val Folds)", fontsize=10.4, fontweight="bold", color=INK, loc="left", pad=12)
    axA.grid(axis="y", color=GRID, linestyle=":", lw=0.85)
    axA.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2)

    # Panel B: OOF Calibration & 90% Split Conformal Prediction Band on CHRM3 Dry-Mouth (n=2,506)
    oof_m3 = pd.read_csv(CURATED / "oof_chrm3_dry.csv")
    q90 = tasks["CHRM3_DRY"]["conformal_90_halfwidth_pchembl"]
    yt = oof_m3["y_true"].to_numpy()
    yp = oof_m3["oof_ens"].to_numpy()
    inside = np.abs(yt - yp) <= q90
    emp_cov = 100.0 * float(np.mean(inside))

    axB.scatter(yp[inside], yt[inside], s=11, color=TEAL, alpha=0.38, edgecolors="none", label=f"Inside 90% Conformal Band ({emp_cov:.1f}% empirical)")
    axB.scatter(yp[~inside], yt[~inside], s=14, color=CRIMSON, alpha=0.60, edgecolors="none", label=f"Outside Band ({100-emp_cov:.1f}%)")
    grid_x = np.linspace(4.2, 10.6, 100)
    axB.plot(grid_x, grid_x, color=INK, lw=1.6, linestyle="-", label="Ideal y = x")
    axB.fill_between(grid_x, grid_x - q90, grid_x + q90, color=TEAL, alpha=0.14, label=f"Split Conformal 90% (±{q90:.2f} pChEMBL)")

    axB.text(
        0.04, 0.96,
        f"CHRM3 Scaffold-CV (n={len(yt):,} · 1,298 scaffs):\n"
        f"• Ensemble R² = {tasks['CHRM3_DRY']['r2_ensemble'][0]:.3f} [{tasks['CHRM3_DRY']['r2_ensemble'][1]:.3f}–{tasks['CHRM3_DRY']['r2_ensemble'][2]:.3f}]\n"
        f"• RMSE = {tasks['CHRM3_DRY']['rmse_ensemble'][0]:.3f} pChEMBL\n"
        f"• Audit Note: random split inflated hERG R²\n  from 0.521 → 0.645 (caught & fixed!)",
        transform=axB.transAxes, ha="left", va="top", fontsize=7.9, color=INK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFBEB", edgecolor="#FCD34D", lw=0.85),
    )

    axB.set_xlim(4.2, 10.6)
    axB.set_ylim(4.0, 10.8)
    axB.set_xlabel("Out-of-Fold Stacked Ensemble Predicted pChEMBL (CHRM3)", fontsize=9.1, color=INK, labelpad=7)
    axB.set_ylabel("Experimental ChEMBL pChEMBL (-log10 IC50/Ki)", fontsize=9.1, color=INK)
    axB.set_title("B. Out-of-Fold Calibration & 90% Split Conformal Band\n(CHRM3 Salivary Dry-Mouth Off-Target Regression)", fontsize=10.4, fontweight="bold", color=INK, loc="left", pad=12)
    axB.grid(color=GRID, linestyle=":", lw=0.85)
    axB.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle(
        "Multi-Task Scaffold-Split Machine Learning & Deep Learning on Apple M5 Pro Metal GPU (75 Models)",
        fontsize=13.5, fontweight="bold", color=INK, y=0.955,
    )
    fig.text(
        0.5, 0.905,
        "2,231 molecular features (ECFP4 + MACCS + physchem) • 5-fold Bemis-Murcko scaffold CV • 600-bootstrap 95% CIs • Split conformal uncertainty",
        ha="center", fontsize=9.4, color=MUTED,
    )
    fig.text(
        0.5, 0.02,
        "Datasets: Live ChEMBL v3 (MRGPRX2, HRH1, CHRM3, hERG) + B3DB (Meng et al. Sci Data 2021). Hardware: Apple M5 Pro MPS GPU + 16 CPU cores. Research only.",
        ha="center", fontsize=8.0, color=MUTED, style="italic",
    )
    out = FIGS / "fig2_scaffold_cv_ml_benchmarks.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig3(master: pd.DataFrame, faers: pd.DataFrame, summary: dict) -> None:
    """Fig 3: 3D Glu164/Asp184 Salt-Bridge Mechanism & Live Prospective openFDA FAERS Validation."""
    fig = plt.figure(figsize=(15.4, 6.9), dpi=300, facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.15], wspace=0.27, left=0.075, right=0.97, top=0.79, bottom=0.145)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])
    style_ax(axA)
    style_ax(axB)

    # Panel A: 3D Salt-Bridge Distance to Glu164/Asp184 vs MRGPRX2 Ensemble Affinity
    d = master.dropna(subset=["vina_mrgprx2_ens_mean"]).copy()
    # Map non-cationic (99.0 A) cleanly to a visual "No Cation" band around 11.2-12.4 A with light jitter
    rng = np.random.default_rng(42)
    x_dist = np.where(d["dist_catN_dyad_a"] < 15.0, np.clip(d["dist_catN_dyad_a"], 2.0, 10.2), 11.2 + rng.uniform(0.0, 1.3, len(d)))
    y_vina = d["vina_mrgprx2_ens_mean"].to_numpy()

    is_known = d["is_known_pseudoallergen"].to_numpy()
    is_par = d["passes_antagonist_pareto"].to_numpy()
    is_cat = (d["has_cation_ph74"] == True).to_numpy()

    axA.axvspan(1.8, 4.5, color="#FEE2E2", alpha=0.50, zorder=0, label="Cationic Glu164/Asp184 activation zone (≤4.5 Å)")
    axA.axvspan(10.8, 12.9, color="#ECFDF5", alpha=0.65, zorder=0, label="Non-cationic hydrophobic-subpocket zone")

    axA.scatter(x_dist[~is_known & ~is_par & is_cat], y_vina[~is_known & ~is_par & is_cat], s=14, color=CORAL, alpha=0.40, edgecolors="none", zorder=2)
    axA.scatter(x_dist[~is_known & ~is_par & ~is_cat], y_vina[~is_known & ~is_par & ~is_cat], s=12, color="#94A3B8", alpha=0.35, edgecolors="none", zorder=2)
    axA.scatter(x_dist[is_par], y_vina[is_par], s=44, color=TEAL, alpha=0.92, edgecolors="white", lw=0.7, zorder=4, label=f"Strict Pareto Non-Cationic Hits (n={int(is_par.sum())})")
    axA.scatter(x_dist[is_known], y_vina[is_known], s=58, color=CRIMSON, marker="^", edgecolors="white", lw=0.8, zorder=5, label=f"Textbook MRGPRX2 Pseudo-Allergens (n={int(is_known.sum())})")

    axA.axvline(4.5, color=CRIMSON, linestyle="--", lw=1.1, zorder=1)
    axA.axvline(10.8, color=TEAL, linestyle="--", lw=1.0, zorder=1)
    axA.set_xlim(1.8, 13.0)
    axA.set_ylim(-10.8, -4.0)
    axA.invert_yaxis()
    axA.set_xticks([2, 3, 4, 5, 6, 8, 10, 11.8])
    axA.set_xticklabels(["2", "3", "4", "5", "6", "8", "10", "Non-Cat\n(No N+)"], fontsize=8.3)
    axA.set_xlabel("3D Docked Cationic-N Distance to MRGPRX2 Glu164 / Asp184 Acidic Dyad (Å)", fontsize=9.0, color=INK, labelpad=7)
    axA.set_ylabel("MRGPRX2 Ensemble Vina Affinity (kcal/mol; top = stronger)", fontsize=9.1, color=INK)
    axA.set_title("A. Structural Agonist-vs-Antagonist Mechanism Inside 7S8O\n(Acidic Salt-Bridge Switch vs. Hydrophobic Subpocket)", fontsize=10.4, fontweight="bold", color=INK, loc="left", pad=12)
    axA.grid(color=GRID, linestyle=":", lw=0.8)
    axA.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel B: Live Prospective openFDA FAERS Real-World Validation (21.05M Reports)
    f_ok = faers[faers["faers_total"] >= 100].dropna(subset=["faers_mc_ror"]).copy()
    groups = [
        ("known_pseudoallergen_control", "Textbook\nPseudo-Allergens", CRIMSON),
        ("predicted_high_agonist_risk", "Predicted High-Risk\n(Unflagged Cations)", CORAL),
        ("top_antagonist_candidate", "Top Non-Cationic\nPareto Candidates", TEAL),
        ("predicted_low_risk_control", "Predicted Low-Risk\nControls", BLUE),
    ]

    pos_x = np.arange(len(groups))
    for i, (gkey, glbl, col) in enumerate(groups):
        vals = f_ok.loc[f_ok["validation_group"] == gkey, "faers_mc_ror"].to_numpy()
        if len(vals) == 0:
            continue
        # Clip extreme display outliers gently at 12x while keeping exact median
        vals_plot = np.clip(vals, 0.15, 11.5)
        jitter = rng.uniform(-0.18, 0.18, len(vals_plot))
        axB.scatter(np.full(len(vals_plot), i) + jitter, vals_plot, s=42, color=col, alpha=0.72, edgecolors="white", lw=0.6, zorder=3)
        med = float(np.median(vals))
        q25, q75 = np.percentile(vals, [25, 75])
        axB.plot([i - 0.28, i + 0.28], [med, med], color=INK, lw=2.8, zorder=5)
        axB.plot([i, i], [max(0.15, q25), min(11.5, q75)], color=INK, lw=1.4, zorder=4)
        axB.text(i, min(11.2, max(vals_plot)) + 0.25 if len(vals_plot) else med, f"med {med:.2f}×\n(n={len(vals)})",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)

    axB.axhline(1.0, color=SLATE, linestyle="--", lw=1.2, zorder=1)
    axB.set_yscale("log")
    axB.set_ylim(0.14, 28.0)
    axB.set_yticks([0.25, 0.5, 1, 2, 4, 8, 16])
    axB.set_yticklabels(["0.25×", "0.5×", "1× (FAERS avg)", "2×", "4×", "8×", "16×"], fontsize=8.4)
    axB.set_xticks(pos_x)
    axB.set_xticklabels([g[1] for g in groups], fontsize=8.3, fontweight="bold", color=INK)
    axB.set_ylabel("Live openFDA FAERS Cutaneous Mast-Cell ROR (log scale)", fontsize=9.0, color=INK)
    axB.set_title("B. Orthogonal Real-World Validation in 21.05M FDA FAERS Reports\n(Honest Null Group Test + Mechanistic Confounders Exposed)", fontsize=10.2, fontweight="bold", color=INK, loc="left", pad=12)
    axB.grid(axis="y", color=GRID, linestyle=":", lw=0.85)

    # Highlight key mechanistic outliers cleanly without touching median labels
    axB.annotate("Fluorescein\n(8.3× IV dye\nred flag!)", xy=(2.02, 8.26), xytext=(1.25, 6.2),
                 fontsize=7.3, fontweight="bold", color=CRIMSON,
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9))
    axB.annotate("Fumarates\n(HCAR2 flushing)", xy=(2.92, 11.4), xytext=(2.25, 22.0),
                 fontsize=7.3, color=BLUE, ha="center",
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9, connectionstyle="arc3,rad=0.12"))

    fv = summary["faers_prospective_validation"]
    p_txt = f"{fv['mannwhitney_high_vs_low_p']:.3f}" if fv["mannwhitney_high_vs_low_p"] is not None else "N/A"
    rho_txt = f"{fv['spearman_rho']:.3f}" if fv["spearman_rho"] is not None else "N/A"
    axB.text(
        0.02, 0.97,
        f"Unflagged High vs. Low Controls:\n"
        f"• Mann-Whitney p = {p_txt} (NULL!)\n"
        f"• Spearman ρ = {rho_txt}\n"
        f"Why: unbound Cmax vs µM threshold\n+ HCAR2/IgE non-MRGPRX2 pathways",
        transform=axB.transAxes, ha="left", va="top", fontsize=7.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#FFFBEB", edgecolor="#FCD34D", lw=0.85),
    )

    fig.suptitle(
        "Separating Cationic MRGPRX2 Agonists from Non-Cationic Scaffolds + Live openFDA FAERS Cross-Check",
        fontsize=13.3, fontweight="bold", color=INK, y=0.955,
    )
    fig.text(
        0.5, 0.905,
        "3D cryo-EM Glu164/Asp184 salt-bridge geometry (PDB 7S8O) cross-referenced against 21.05M real-world FDA adverse-event reports",
        ha="center", fontsize=9.4, color=MUTED,
    )
    fig.text(
        0.5, 0.02,
        "Honest scope: FAERS is spontaneous pharmacovigilance (reflects route of administration & confounding by indication, not direct receptor causation). Wet-lab validation required.",
        ha="center", fontsize=8.0, color=MUTED, style="italic",
    )
    out = FIGS / "fig3_salt_bridge_and_faers_validation.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4(master: pd.DataFrame, top_cand: pd.DataFrame, faers: pd.DataFrame) -> None:
    """Fig 4: Multi-Objective Pareto Frontier & Top 12 Non-Cationic Peripheral Candidate Scorecard."""
    fig = plt.figure(figsize=(15.6, 7.1), dpi=300, facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.15], wspace=0.30, left=0.075, right=0.97, top=0.79, bottom=0.14)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])
    style_ax(axA)
    style_ax(axB)

    # Panel A: Pareto Frontier (MRGPRX2 3D Ensemble Affinity vs Peripheral Exclusion P(BBB-))
    d = master.dropna(subset=["vina_mrgprx2_ens_mean", "ml_peripheral_prob"]).copy()
    d = d[(d["vina_mrgprx2_ens_mean"] >= -11.2) & (d["vina_mrgprx2_ens_mean"] <= -4.0)]
    non_cat = d["charge_class"].isin(["neutral", "zwitterion", "anionic_acid"])
    is_par = d["passes_antagonist_pareto"] == True

    axA.axvspan(0.55, 1.02, color="#ECFDF5", alpha=0.45, zorder=0)
    axA.axhline(-7.2, color=TEAL, linestyle="--", lw=1.1, zorder=1)
    axA.axvline(0.55, color=TEAL, linestyle="--", lw=1.1, zorder=1)

    axA.scatter(d.loc[~non_cat, "ml_peripheral_prob"], d.loc[~non_cat, "vina_mrgprx2_ens_mean"],
                s=11, color="#CBD5E1", alpha=0.38, edgecolors="none", label="Cationic drugs (excluded from antagonist filter)", zorder=2)
    axA.scatter(d.loc[non_cat & ~is_par, "ml_peripheral_prob"], d.loc[non_cat & ~is_par, "vina_mrgprx2_ens_mean"],
                s=15, color=BLUE, alpha=0.35, edgecolors="none", label="Other non-cationic drugs", zorder=3)
    axA.scatter(d.loc[is_par, "ml_peripheral_prob"], d.loc[is_par, "vina_mrgprx2_ens_mean"],
                s=52, color=TEAL, alpha=0.94, edgecolors="white", lw=0.8, label=f"Strict Pareto Non-Cationic Candidates (n={int(is_par.sum())})", zorder=5)

    # Highlight 5 standout Pareto hits with clean non-overlapping callouts
    spot_specs = [
        ("DICUMAROL", (0.76, -9.25), "Dicumarol\n(coumarin)"),
        ("ZOLIFLODACIN", (0.28, -9.15), "Zoliflodacin"),
        ("TUCIDINOSTAT", (0.20, -8.35), "Tucidinostat"),
        ("CALCIPOTRIENE", (0.72, -6.45), "Calcipotriene\n(topical skin)"),
        ("FLUORESCEIN SODIUM", (0.32, -6.55), "Fluorescein\n(FAERS 8.3× flag)"),
    ]
    for target_name, xytext_pos, disp_lbl in spot_specs:
        sub = top_cand[top_cand["name_upper"] == target_name]
        if len(sub):
            r = sub.iloc[0]
            x0, y0 = float(r["ml_peripheral_prob"]), float(r["vina_mrgprx2_ens_mean"])
            is_flag = target_name == "FLUORESCEIN SODIUM"
            col_star = AMBER if is_flag else CRIMSON
            axA.scatter([x0], [y0], s=82, color=col_star, marker="*", zorder=6)
            axA.annotate(
                disp_lbl,
                xy=(x0, y0), xytext=xytext_pos,
                fontsize=7.6, fontweight="bold", color=CRIMSON if is_flag else INK,
                arrowprops=dict(arrowstyle="->", color=CRIMSON if is_flag else INK, lw=0.85),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2" if is_flag else "white", edgecolor="#FCA5A5" if is_flag else "#94A3B8", alpha=0.94),
                zorder=7,
            )

    axA.set_xlim(-0.02, 1.03)
    axA.set_ylim(-10.8, -4.0)
    axA.invert_yaxis()
    axA.set_xlabel("Predicted Peripheral CNS Exclusion P(BBB−) [B3DB Scaffold-CV Model]", fontsize=9.0, color=INK, labelpad=7)
    axA.set_ylabel("MRGPRX2 Ensemble Vina Affinity (kcal/mol; top = stronger)", fontsize=9.1, color=INK)
    axA.set_title("A. Multi-Objective Drug-Discovery Pareto Frontier\n(Top-Right = Strong 3D MRGPRX2 + Peripheral + CHRM3/hERG/PAINS Clean)", fontsize=10.2, fontweight="bold", color=INK, loc="left", pad=12)
    axA.grid(color=GRID, linestyle=":", lw=0.8)
    axA.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel B: Top 12 Strict Pareto Candidates — Clean Multi-Metric Scorecard Heatmap
    top12 = top_cand[top_cand["pref_name"].fillna("").str.len() >= 4].head(12).copy()
    f_map = faers.set_index("molecule_chembl_id")["faers_mc_ror"].to_dict() if len(faers) else {}

    cols_disp = ["MRGPRX2\n(kcal)", "CHRM3\n(pChEMBL)", "hERG\n(pChEMBL)", "Periph.\nP(BBB−)", "Hydro.\nContacts", "FAERS\nMC ROR"]
    mat_norm = np.zeros((len(top12), len(cols_disp)))
    mat_txt = []

    for i, (_, r) in enumerate(top12.iterrows()):
        v_mrg = float(r["vina_mrgprx2_ens_mean"])
        m3 = float(r["ml_chrm3_pchembl"])
        hg = float(r["ml_herg_pchembl"])
        pb = float(r["ml_peripheral_prob"])
        hc = int(r["hydro_contacts_4p5a"])
        fr = f_map.get(r["molecule_chembl_id"], np.nan)

        # Normalize each column to [0=worse, 1=better] for intuitive teal/green desirability shading
        mat_norm[i, 0] = np.clip((-v_mrg - 7.1) / 1.1, 0.15, 0.98)
        mat_norm[i, 1] = np.clip((6.0 - m3) / 1.8, 0.15, 1.0)
        mat_norm[i, 2] = np.clip((5.6 - hg) / 1.4, 0.15, 1.0)
        mat_norm[i, 3] = np.clip((pb - 0.45) / 0.55, 0.15, 1.0)
        mat_norm[i, 4] = np.clip((hc - 7) / 12.0, 0.15, 1.0)
        mat_norm[i, 5] = 0.5 if pd.isna(fr) else np.clip((2.5 - fr) / 2.2, 0.10, 1.0)

        mat_txt.append([
            f"{v_mrg:.2f}",
            f"{m3:.2f}",
            f"{hg:.2f}",
            f"{100*pb:.0f}%",
            f"{hc}",
            f"{fr:.2f}×" if pd.notna(fr) else "n/a",
        ])

    im = axB.imshow(mat_norm, cmap="YlGn", vmin=0.0, vmax=1.05, aspect="auto")
    for i in range(len(top12)):
        for j in range(len(cols_disp)):
            v_n = mat_norm[i, j]
            axB.text(j, i, mat_txt[i][j], ha="center", va="center", fontsize=8.2,
                     fontweight="bold" if j in (0, 3) else "normal",
                     color="white" if v_n > 0.72 else INK)

    axB.set_xticks(np.arange(len(cols_disp)))
    axB.set_xticklabels(cols_disp, fontsize=8.3, fontweight="bold", color=INK)
    axB.set_yticks(np.arange(len(top12)))
    axB.set_yticklabels([f"{str(n).title()[:20]} (Ph{int(p)})" for n, p in zip(top12["pref_name"], top12["max_phase"])], fontsize=8.3, fontweight="bold", color=INK)
    axB.set_title("B. Top 12 Non-Cationic Peripheral Scaffolds (Wet-Lab Hypotheses Only)\n(Darker Green = More Favorable Across All 6 Safety & 3D Criteria)", fontsize=10.2, fontweight="bold", color=INK, loc="left", pad=12)

    fig.suptitle(
        "Multi-Objective Pareto Screening for Peripheral, Non-Cationic MRGPRX2 Candidate Scaffolds",
        fontsize=13.5, fontweight="bold", color=INK, y=0.955,
    )
    fig.text(
        0.5, 0.905,
        "Filters: Zero PAINS • Non-withdrawn • Non-cationic (avoids Glu164/Asp184 agonist switch) • CHRM3 <5.5 • hERG <5.2 • Peripheral P(BBB−) ≥55%",
        ha="center", fontsize=9.3, color=MUTED,
    )
    fig.text(
        0.5, 0.02,
        "STRICT COMPUTATIONAL HYPOTHESES ONLY — requires in vitro LAD2/HEK293-MRGPRX2 calcium-flux antagonism assays before any biological conclusion. Never clinical advice.",
        ha="center", fontsize=8.0, color=MUTED, style="italic",
    )
    out = FIGS / "fig4_pareto_frontier_repurposing.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    redock = json.loads((CURATED / "receptor_prep_and_redock.json").read_text())
    bench = json.loads((CURATED / "ml_scaffold_cv_benchmarks.json").read_text())
    summary = json.loads((CURATED / "screen_summary_stats.json").read_text())
    master = pd.read_csv(CURATED / "master_drug_screen.csv")
    faers = pd.read_csv(CURATED / "faers_prospective_validation.csv")
    top_cand = pd.read_csv(CURATED / "top_repurposing_candidates.csv")

    plot_fig1(redock, master, summary)
    plot_fig2(bench)
    plot_fig3(master, faers, summary)
    plot_fig4(master, top_cand, faers)
    print("\nALL 4 PUBLICATION FIGURES GENERATED!")


if __name__ == "__main__":
    main()
