#!/usr/bin/env python3
"""Generate Publication-Grade (300 DPI) Figure 3 & Static Webapp JSON
for Investigation 05 v0.2 — CellGemma Immune Cytokine, Circadian Clock & Glucocorticoid-Stress Audit.

GTEx Portal Terms of Use: https://gtexportal.org/home/license
Strict research/educational scope only — never medical advice.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CURATED = ROOT / "data" / "curated"
FIGS = ROOT / "figures"
WEB_DATA = ROOT.parent / "docs" / "circadian-immune" / "data"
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


def main() -> None:
    audit = json.loads((CURATED / "cellgemma_immune_stress_audit.json").read_text(encoding="utf-8"))
    runs = audit["runs"]
    pbmc_runs = [r for r in runs if r["arm"] == "parse_pbmc_cytokine"]
    k562_runs = [r for r in runs if r["arm"] == "k562_crispri"]
    dom_rows = audit["gtex_domain_boundary_comparison"]
    epistasis = audit.get("combinatorial_epistasis_nr3c1_fkbp5") or {}

    fig = plt.figure(figsize=(17.6, 11.2), dpi=300, facecolor=BG)
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.15, 0.98],
        width_ratios=[1.02, 1.18],
        hspace=0.40,
        wspace=0.48,
        left=0.145,
        right=0.975,
        top=0.845,
        bottom=0.075,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])
    for ax in (axA, axB, axC):
        style_ax(ax)

    # ---- Panel A: Real 10x Human CD14+ PBMC Monocyte Cytokine Pathway Heatmap (`parse` S=52,998) ----
    pw_cols = [
        ("interferon_isg", "IFN-γ /\nISG"),
        ("nfkb_acute_stress", "NF-κB /\nStress"),
        ("type2_allergic_itch", "Type-2 /\nAllergic"),
        ("glucocorticoid_axis", "Cortisol /\nGR Axis"),
        ("circadian_clock", "Circadian\nClock"),
    ]
    mat = np.zeros((len(pbmc_runs), len(pw_cols)), dtype=float)
    hits_mat = np.zeros((len(pbmc_runs), len(pw_cols)), dtype=int)
    for i, r in enumerate(pbmc_runs):
        for j, (pk, _) in enumerate(pw_cols):
            mat[i, j] = r["pathways"][pk]["mean_abs_res"]
            hits_mat[i, j] = r["pathways"][pk]["n_hits"]

    vmax = max(float(np.max(mat)), 0.05)
    im = axA.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=vmax)
    for i, r in enumerate(pbmc_runs):
        for j in range(len(pw_cols)):
            val = mat[i, j]
            nh = hits_mat[i, j]
            if nh > 0:
                col = "white" if val > vmax * 0.56 else INK
                axA.text(j, i, f"{nh}g\n{val:.3f}", ha="center", va="center", fontsize=7.2, color=col, fontweight="bold" if nh >= 3 else "normal")
            else:
                axA.text(j, i, "·", ha="center", va="center", fontsize=9, color="#CBD5E1")

    axA.set_xticks(range(len(pw_cols)))
    axA.set_xticklabels([lbl for _, lbl in pw_cols], fontsize=8.0, fontweight="bold", color=INK)
    axA.set_yticks(range(len(pbmc_runs)))
    axA.set_yticklabels([r["label"] for r in pbmc_runs], fontsize=8.0, color=INK)
    axA.set_title("A. Primary Human CD14+ PBMC Cytokine Screen (10x pbmc3k + Parse)", fontsize=10.0, fontweight="bold", color=INK, loc="left", pad=10)
    cbar = fig.colorbar(im, ax=axA, fraction=0.042, pad=0.025)
    cbar.set_label("Mean |Residual Shift|", fontsize=7.8, color=MUTED, labelpad=4)
    cbar.ax.tick_params(labelsize=7.2)

    # ---- Panel B: Official k562 CRISPRi Glucocorticoid-Stress & Circadian Knockdowns ----
    y_k = np.arange(len(k562_runs))[::-1]
    l2_k = [r["l2_residual_norm"] for r in k562_runs]
    col_k = []
    for r in k562_runs:
        if "myc" in r["run_id"]:
            col_k.append(INDIGO)
        elif "nr3c1_fkbp5" in r["run_id"]:
            col_k.append(CRIMSON)
        elif "nr3c1" in r["run_id"] or "fkbp5" in r["run_id"]:
            col_k.append(AMBER)
        else:
            col_k.append(TEAL)

    axB.barh(y_k, l2_k, height=0.56, color=col_k, alpha=0.88, edgecolor="white", linewidth=0.8, zorder=2)
    axB.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    max_k = max(l2_k) if l2_k else 1.0
    for yi, r in zip(y_k, k562_runs):
        t_up = ",".join(x["gene"] for x in r["top_up"][:3])
        t_dn = ",".join(x["gene"] for x in r["top_down"][:2])
        axB.text(
            r["l2_residual_norm"] + max_k * 0.02,
            yi,
            f"{r['l2_residual_norm']:.2f}  (+{t_up} / -{t_dn})",
            va="center",
            fontsize=7.2,
            color=INK,
        )

    axB.set_yticks(y_k)
    axB.set_yticklabels([r["label"] for r in k562_runs], fontsize=8.0, color=INK)
    axB.set_xlim(0, max_k * 1.88)
    axB.set_ylim(-1.65, len(k562_runs) - 0.35)
    axB.set_xlabel("Whole-Cell Residual Shift  ‖δ_res‖₂  (Official k562 Decoder, S=12,142)", fontsize=8.5, fontweight="bold", color=INK)
    axB.set_title("B. Official k562 CRISPRi: Cortisol-Brake Epistasis & Clock Knockdowns", fontsize=10.0, fontweight="bold", color=INK, loc="left", pad=10)

    if epistasis:
        box_txt = (
            f"Dual NR3C1 + FKBP5 Epistasis:  cos(Dual, Linear Sum) = {epistasis.get('cosine_dual_vs_linear_sum', 0):.2f}  ·  "
            f"cos(Dual, NR3C1) = {epistasis.get('cosine_dual_vs_nr3c1_only', 0):.2f}  ·  "
            f"cos(Dual, FKBP5) = {epistasis.get('cosine_dual_vs_fkbp5_only', 0):.2f}"
        )
        axB.text(
            0.50, 0.04, box_txt, transform=axB.transAxes,
            ha="center", va="bottom", fontsize=7.3, color=INK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.42", facecolor="#FFFBEB", edgecolor=AMBER, linewidth=0.9),
        )

    # ---- Panel C: Honest Domain-Boundary Comparison (GTEx Human Skin vs. 10x PBMC Monocyte vs. k562) ----
    genes_c = [d["gene"] for d in dom_rows]
    x_c = np.arange(len(genes_c))
    skin_log = [np.log1p(d["gtex_skin_max_tpm"]) for d in dom_rows]
    blood_log = [np.log1p(d["gtex_whole_blood_tpm"]) for d in dom_rows]
    pbmc_val = [d["pbmc_cd14_monocyte_log1p"] or 0.0 for d in dom_rows]
    k562_val = [d["k562_ctrl_log1p"] or 0.0 for d in dom_rows]

    bw = 0.20
    axC.bar(x_c - 1.5 * bw, skin_log, width=bw, color=CRIMSON, alpha=0.88, label="GTEx v2 Human Skin  log(1 + TPM)")
    axC.bar(x_c - 0.5 * bw, blood_log, width=bw, color=SLATE, alpha=0.78, label="GTEx v2 Whole Blood  log(1 + TPM)")
    axC.bar(x_c + 0.5 * bw, pbmc_val, width=bw, color=TEAL, alpha=0.90, label="CellGemma Parse Input: 10x CD14+ PBMC (log1p S=52,998)")
    axC.bar(x_c + 1.5 * bw, k562_val, width=bw, color=INDIGO, alpha=0.85, label="CellGemma k562 Control Cell (log1p S=12,142)")
    axC.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)

    # Annotate strict blind spots where both PBMC and k562 are 0.0
    for xi, d in zip(x_c, dom_rows):
        pv = d["pbmc_cd14_monocyte_log1p"] or 0.0
        kv = d["k562_ctrl_log1p"] or 0.0
        if pv == 0.0 and kv == 0.0 and d["gtex_skin_max_tpm"] >= 1.0:
            top_y = np.log1p(d["gtex_skin_max_tpm"])
            axC.text(xi, top_y + 0.14, "0 in PBMC\n& k562", ha="center", va="bottom", fontsize=6.6, color=CRIMSON, fontweight="bold")

    axC.set_xticks(x_c)
    axC.set_xticklabels(genes_c, fontsize=8.3, fontweight="bold", color=INK)
    axC.set_ylabel("Baseline Expression (log1p scale)", fontsize=8.8, fontweight="bold", color=INK)
    axC.set_ylim(0, max(skin_log) + 1.25)
    axC.set_title("C. Honest Domain-Boundary Audit: Which Skin Clock & Mast-Cell Genes CellGemma Actually Sees vs. Blind Spots (GTEx v2 vs. PBMC vs. k562)", fontsize=10.0, fontweight="bold", color=INK, loc="left", pad=8)
    axC.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6, ncol=2)

    fig.suptitle(
        "Investigation 05 v0.2 — CellGemma (google/cellgemma-e4b) Immune Cytokine, Circadian Clock & Stress-Axis Audit",
        fontsize=13.2,
        fontweight="bold",
        color=INK,
        y=0.962,
    )
    fig.text(
        0.5,
        0.908,
        "Live local Q6_K inference across primary 10x Genomics human CD14+ PBMC monocytes (Parse decoder, S=52,998) and official k562 CRISPRi controls (S=12,142).\n"
        "GTEx Portal API v2 data used per https://gtexportal.org/home/license. Computational research hypotheses only — never clinical advice.",
        ha="center",
        fontsize=8.4,
        color=MUTED,
        linespacing=1.4,
    )

    out_png = FIGS / "fig3_cellgemma_immune_stress_perturbations.png"
    fig.savefig(out_png, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_png}")

    web_payload = {
        "model": audit["model"],
        "decoders": audit["decoders"],
        "pbmc_control_meta": audit["pbmc_control_meta"],
        "combinatorial_epistasis_nr3c1_fkbp5": epistasis,
        "gtex_domain_boundary_comparison": dom_rows,
        "similarity_pbmc": audit["similarity_pbmc"],
        "similarity_k562": audit["similarity_k562"],
        "runs": [
            {
                "run_id": r["run_id"],
                "arm": r["arm"],
                "label": r["label"],
                "targets": r["targets"],
                "role": r["role"],
                "n_valid_degs": r["n_valid_degs"],
                "l2_residual_norm": r["l2_residual_norm"],
                "top_up": r["top_up"][:6],
                "top_down": r["top_down"][:6],
                "pathways": {
                    k: {"n_hits": v["n_hits"], "mean_abs_res": v["mean_abs_res"], "hits": v["hits"][:6]}
                    for k, v in r["pathways"].items()
                },
            }
            for r in runs
        ],
    }
    (WEB_DATA / "cellgemma_immune_stress.json").write_text(
        json.dumps(web_payload, separators=(",", ":")), encoding="utf-8"
    )
    print(f"Exported {WEB_DATA / 'cellgemma_immune_stress.json'}")


if __name__ == "__main__":
    main()
