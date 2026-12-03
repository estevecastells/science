#!/usr/bin/env python3
"""Step 9 (v0.2) — Generate Publication-Grade (300 DPI) Figure 5 & Static Webapp JSON
for Investigation 06's CellGemma (google/cellgemma-e4b) Whole-Cell Transcriptional Audit.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CURATED = ROOT / "data" / "curated"
FIGS = ROOT / "figures"
WEB_DATA = ROOT.parent / "docs" / "mrgprx2-screen" / "data"
FIGS.mkdir(parents=True, exist_ok=True)
WEB_DATA.mkdir(parents=True, exist_ok=True)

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


def short_label(r: dict) -> str:
    gid = r["group"]
    name = r["canonical_name"].replace(" TOSYLATE", "").replace(" SODIUM", "").title()
    if gid == "blind_smiles_ablation":
        return f"{name} (BLIND SMILES)"
    if gid == "stochastic_replicate":
        return f"{name} (Seed 137)"
    if gid == "positive_control":
        return f"{name} ★"
    return name


def group_color(r: dict) -> str:
    gid = r["group"]
    mech = r.get("mech_class", "").lower()
    if gid == "positive_control":
        return INDIGO
    if gid == "blind_smiles_ablation":
        return AMBER
    if gid == "stochastic_replicate":
        return "#818CF8"
    if gid == "h1_antihistamine":
        return BLUE
    if any(k in mech for k in ("oncology", "hdaci", "parpi", "nedd8", "pi3k", "vascular")):
        return CRIMSON
    return TEAL


def main() -> None:
    audit = json.loads((CURATED / "cellgemma_transcriptional_audit.json").read_text(encoding="utf-8"))
    runs = audit["runs"]
    pairs = audit["key_pair_comparisons"]

    # Main rows for Panels A & B (exclude duplicate replicate & blind rows from bar/heatmap to keep crisp)
    main_runs = [r for r in runs if r["group"] in ("positive_control", "pareto_candidate", "h1_antihistamine")]
    main_runs.sort(key=lambda x: x["l2_residual_norm"], reverse=True)

    fig = plt.figure(figsize=(17.8, 11.4), dpi=300, facecolor=BG)
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.28, 0.88],
        width_ratios=[1.12, 1.08],
        hspace=0.40,
        wspace=0.28,
        left=0.115,
        right=0.940,
        top=0.845,
        bottom=0.105,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])
    for ax in (axA, axB, axC):
        style_ax(ax)

    # ---- Panel A: Whole-cell L2 residual footprint across positive controls, Pareto hits, H1 drugs ----
    y = np.arange(len(main_runs))[::-1]
    l2s = [r["l2_residual_norm"] for r in main_runs]
    cols = [group_color(r) for r in main_runs]
    labels = [short_label(r) for r in main_runs]

    axA.barh(y, l2s, height=0.66, color=cols, alpha=0.88, edgecolor="white", linewidth=0.6, zorder=2)
    axA.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    max_l2 = max(l2s) if l2s else 1.0
    for yi, r in zip(y, main_runs):
        top_up = ",".join(x["gene"] for x in r["top_up"][:2])
        top_dn = ",".join(x["gene"] for x in r["top_down"][:1])
        axA.text(
            r["l2_residual_norm"] + max_l2 * 0.015,
            yi,
            f"{r['l2_residual_norm']:.2f}  (+{top_up} / -{top_dn})",
            va="center",
            fontsize=6.9,
            color=INK,
        )

    axA.set_yticks(y)
    axA.set_yticklabels(labels, fontsize=7.9, color=INK)
    axA.set_xlim(0, max_l2 * 1.56)
    axA.set_ylim(-0.7, len(main_runs) + 2.2)
    axA.set_xlabel("Whole-Cell Residual Perturbation Magnitude  ‖δ_res‖₂  (Stage-2 Tahoe Decoder)", fontsize=8.7, color=INK, fontweight="bold")
    axA.set_title("A. Global Transcriptional Perturbation Footprint (A549 Tahoe, 0.5 µM)", fontsize=10.2, fontweight="bold", color=INK, loc="left", pad=10)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=INDIGO, label="Positive Control ★"),
        Patch(facecolor=CRIMSON, label="Pareto — Oncology Class"),
        Patch(facecolor=TEAL, label="Pareto — Non-Oncology"),
        Patch(facecolor=BLUE, label="Clinical H1 Antihistamine"),
    ]
    axA.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=6.9,
        ncol=2,
        columnspacing=0.9,
        handlelength=1.2,
    )

    # ---- Panel B: Curated Pathway Liability Heatmap ----
    pw_keys = [
        ("chromatin_hdac", "Chromatin\n/ HDAC"),
        ("p53_dna_damage", "p53 / DNA\nDamage"),
        ("proteostasis_er_stress", "Proteostasis\n/ ER Stress"),
        ("mapk_growth", "MAPK /\nGrowth"),
        ("glucocorticoid_clock", "Cortisol /\nClock"),
        ("vitamin_d_receptor", "Vitamin D\n(VDR)"),
    ]
    mat = np.zeros((len(main_runs), len(pw_keys)), dtype=float)
    hits_mat = np.zeros((len(main_runs), len(pw_keys)), dtype=int)
    for i, r in enumerate(main_runs):
        for j, (pk, _) in enumerate(pw_keys):
            mat[i, j] = r["pathways"][pk]["mean_abs_res"]
            hits_mat[i, j] = r["pathways"][pk]["n_hits"]

    vmax = max(float(np.percentile(mat, 98)), 0.02)
    im = axB.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=vmax)
    for i in range(len(main_runs)):
        for j in range(len(pw_keys)):
            val = mat[i, j]
            nh = hits_mat[i, j]
            if nh > 0:
                txt_col = "white" if val > vmax * 0.58 else INK
                axB.text(j, i, f"{nh}g\n{val:.3f}", ha="center", va="center", fontsize=6.5, color=txt_col, fontweight="bold" if nh >= 3 else "normal")
            else:
                axB.text(j, i, "·", ha="center", va="center", fontsize=8, color="#CBD5E1")

    axB.set_xticks(range(len(pw_keys)))
    axB.set_xticklabels([lbl for _, lbl in pw_keys], fontsize=8.0, color=INK, fontweight="bold")
    axB.set_yticks(range(len(main_runs)))
    axB.set_yticklabels([short_label(r) for r in main_runs], fontsize=7.8, color=INK)
    axB.set_title("B. Pathway Liability & On-Target Signature Hits (Count + Mean |δ_res|)", fontsize=10.2, fontweight="bold", color=INK, loc="left", pad=10)
    cbar = fig.colorbar(im, ax=axB, fraction=0.036, pad=0.025)
    cbar.set_label("Mean |Residual Shift|", fontsize=8.0, color=MUTED, labelpad=6)
    cbar.ax.tick_params(labelsize=7.3)

    # ---- Panel C: Brutal Model-Integrity Audit (Name-vs-SMILES Ablations, Analog & Replicate Concordance) ----
    pair_specs = [
        ("panobinostat_seed42_vs_seed137", "Replicate Floor\nPanobinostat\n(Seed 42 vs 137)", "#6366F1"),
        ("panobinostat_named_vs_blind_smiles", "Blind SMILES\nPanobinostat\nvs Cmpd_α", AMBER),
        ("tucidinostat_named_vs_blind_smiles", "Blind SMILES\nTucidinostat\nvs Cmpd_β", AMBER),
        ("dexamethasone_named_vs_blind_smiles", "Blind SMILES\nDexamethasone\nvs Cmpd_γ", AMBER),
        ("panobinostat_vs_tucidinostat_hdac", "Shared HDACi\nPanobinostat\nvs Tucidinostat", CRIMSON),
        ("dexamethasone_vs_hydrocortisone_gr", "Shared GR\nDexamethasone\nvs Hydrocort.", TEAL),
        ("cetirizine_vs_levocetirizine_enantiomers", "Enantiomers\nCetirizine vs\nLevocetirizine", BLUE),
        ("cetirizine_vs_hydroxyzine_parent", "Parent / Metab.\nCetirizine vs\nHydroxyzine", BLUE),
        ("dolutegravir_vs_cabotegravir_analogs", "Close Analogs\nDolutegravir vs\nCabotegravir", TEAL),
        ("calcipotriene_vs_tacalcitol_vitd3", "Vit-D3 Analogs\nCalcipotriene\nvs Tacalcitol", TEAL),
        ("panobinostat_vs_indapamide_negative_pair", "Negative Pair\nPanobinostat\nvs Indapamide", SLATE),
    ]
    valid_pairs = [(k, lbl, c, pairs[k]) for k, lbl, c in pair_specs if pairs.get(k) is not None]
    x = np.arange(len(valid_pairs))
    cos_vals = [vp[3]["cosine_residual"] for vp in valid_pairs]
    jac_vals = [vp[3]["jaccard_top50"] for vp in valid_pairs]
    p_cols = [vp[2] for vp in valid_pairs]

    w = 0.37
    axC.bar(x - w / 2, cos_vals, width=w, color=p_cols, alpha=0.90, edgecolor="white", label="Residual Cosine Similarity", zorder=2)
    axC.bar(x + w / 2, jac_vals, width=w, color=p_cols, alpha=0.42, edgecolor=p_cols, hatch="///", linewidth=0.8, label="Top-50 Signed DEG Jaccard Overlap", zorder=2)
    axC.axhline(0.0, color=INK, linewidth=0.8)
    axC.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)

    for xi, cv, jv in zip(x, cos_vals, jac_vals):
        y_off = 0.022 if cv >= 0 else -0.055
        axC.text(xi - w / 2, cv + y_off, f"{cv:.2f}", ha="center", va="bottom" if cv >= 0 else "top", fontsize=7.5, fontweight="bold", color=INK)
        axC.text(xi + w / 2, jv + 0.022, f"{jv:.2f}", ha="center", va="bottom", fontsize=7.2, color=MUTED)

    axC.set_xticks(x)
    axC.set_xticklabels([vp[1] for vp in valid_pairs], fontsize=7.6, color=INK, linespacing=1.2)
    axC.set_ylim(-0.06, 1.06)
    axC.set_ylabel("Pairwise Similarity", fontsize=8.8, fontweight="bold", color=INK)
    axC.set_title("C. Independent Model-Integrity Audit: Stochastic Replicate Floor, Name-vs-SMILES Blind Ablation & Structural Analog Sensitivity", fontsize=10.2, fontweight="bold", color=INK, loc="left", pad=10)
    axC.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.2, ncol=2)

    dom = audit["domain_boundary_audit_tahoe_ctrl"]
    fig.suptitle(
        "Investigation 06 v0.2 — CellGemma (google/cellgemma-e4b) Transcriptional Off-Target & Name-vs-SMILES Audit",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
        y=0.962,
    )
    fig.text(
        0.5,
        0.906,
        f"Real local Q6_K inference + official Stage-2 Tahoe ExpressionDecoder (control {audit['control_cell_id']}, S={audit['target_library_depth']}, T={audit['temperature']}).\n"
        f"Domain boundary: Tahoe A549 control has MRGPRX2={dom['MRGPRX2']}, FCER1A={dom['FCER1A']}, HRH1={dom['HRH1']}, NR3C1={dom['NR3C1']}. Research hypotheses only — never clinical advice.",
        ha="center",
        fontsize=8.4,
        color=MUTED,
        linespacing=1.4,
    )

    out_png = FIGS / "fig5_cellgemma_transcriptional_audit.png"
    fig.savefig(out_png, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_png}")

    # Export compact JSON for live docs/mrgprx2-screen/ web app
    web_payload = {
        "model": audit["model"],
        "quantization": audit["quantization"],
        "decoder": audit["decoder"],
        "control_cell_id": audit["control_cell_id"],
        "domain_boundary_audit_tahoe_ctrl": audit["domain_boundary_audit_tahoe_ctrl"],
        "key_pair_comparisons": audit["key_pair_comparisons"],
        "runs": [
            {
                "run_id": r["run_id"],
                "group": r["group"],
                "chembl_id": r["chembl_id"],
                "canonical_name": r["canonical_name"],
                "prompt_drug_name": r["prompt_drug_name"],
                "mech_class": r["mech_class"],
                "n_valid_degs": r["n_valid_degs"],
                "l2_residual_norm": r["l2_residual_norm"],
                "top_up": r["top_up"][:6],
                "top_down": r["top_down"][:6],
                "pathways": {
                    k: {"n_hits": v["n_hits"], "mean_abs_res": v["mean_abs_res"], "hits": v["hits"][:6]}
                    for k, v in r["pathways"].items()
                },
                "probes": {
                    k: v["res"] for k, v in r["probes"].items() if abs(v["res"]) > 0
                },
            }
            for r in runs
        ],
    }
    (WEB_DATA / "cellgemma_audit.json").write_text(
        json.dumps(web_payload, separators=(",", ":")), encoding="utf-8"
    )
    print(f"Exported {WEB_DATA / 'cellgemma_audit.json'}")


if __name__ == "__main__":
    main()
