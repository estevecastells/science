#!/usr/bin/env python3
"""
Module 06 — Publication-Grade Figures (6 Figures, 300 DPI, Visually QA-Polished)
(`10-urticaria-accessible-interventions-audit`).

Generates 6 clean, colorblind-safe, zero-overlap figures directly from Modules 01–05 JSONs:
  fig01_evidence_pyramid_csu_vs_cholu.png
  fig02_oral_bioavailability_guillotine.png
  fig03_oral_vs_topical_dermal_bypass.png
  fig04_silent_aggravators_and_sedating_paradox.png
  fig05_boltz2_4target_structural_triangulation.png
  fig06_master_accessible_research_matrix.png
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "figure.facecolor": "white",
    "axes.facecolor": "#fcfdff",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.16,
})

PAL = {
    "navy": "#0f172a",
    "blue": "#0284c7",
    "teal": "#0d9488",
    "green": "#15803d",
    "amber": "#d97706",
    "red": "#dc2626",
    "crimson": "#991b1b",
    "purple": "#7c3aed",
    "slate": "#64748b",
    "light_slate": "#cbd5e1",
}


def load_all() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    m1 = json.loads((PROC / "evidence_synthesis.json").read_text(encoding="utf-8"))
    m2 = json.loads((PROC / "chembl_pk_guillotine.json").read_text(encoding="utf-8"))
    m3 = json.loads((PROC / "silent_aggravators_faers.json").read_text(encoding="utf-8"))
    m4 = json.loads((PROC / "boltz2_accessible_audited.json").read_text(encoding="utf-8"))
    m5 = json.loads((PROC / "master_triangulation.json").read_text(encoding="utf-8"))
    return m1, m2, m3, m4, m5


def fig01_evidence_pyramid(m1: dict[str, Any], m5: dict[str, Any]) -> None:
    ivs = m1["interventions"]
    keep_ids = [
        "omalizumab", "dupilumab", "remibrutinib",
        "cetirizine", "bilastine", "fexofenadine", "rupatadine", "montelukast", "famotidine", "ketotifen", "cromolyn", "diphenhydramine",
        "sweat_therapy", "low_pseudoallergen_diet", "low_histamine_diet", "barrier_keratolytic", "cooling_trpm8",
        "vitamin_d3", "probiotics_butyrate", "dao_enzyme", "omega3", "vitamin_c",
        "quercetin", "luteolin", "egcg", "curcumin", "resveratrol", "paeoniflorin", "osthole", "paeonol", "baicalein",
    ]
    rows = [next(x for x in ivs if x["id"] == k) for k in keep_ids if any(x["id"] == k for x in ivs)]
    rows = list(reversed(rows))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 9.8), gridspec_kw={"width_ratios": [1.55, 1.05]})

    y = np.arange(len(rows))
    h = 0.27
    bench = [r["pubmed_mastcell_mrgprx2"] for r in rows]
    csu = [r["pubmed_csu_total"] for r in rows]
    cholu = [r["pubmed_cholu_total"] for r in rows]

    ax1.barh(y + h, [math.log10(v + 1) for v in bench], height=h, color="#94a3b8", label="Preclinical Mast-Cell / MRGPRX2 Papers")
    ax1.barh(y, [math.log10(v + 1) for v in csu], height=h, color=PAL["blue"], label="Human CSU PubMed Papers")
    ax1.barh(y - h, [math.log10(v + 1) for v in cholu], height=h, color=PAL["red"], label="Human CholU PubMed Papers")

    for i, r in enumerate(rows):
        c, ch = r["pubmed_csu_total"], r["pubmed_cholu_total"]
        rct_csu, rct_ch = r["pubmed_csu_rct_ma"], r["pubmed_cholu_rct"]
        if c > 0:
            lbl = f"{c} ({rct_csu} RCT/MA)" if rct_csu > 0 else f"{c}"
            ax1.text(math.log10(c + 1) + 0.04, i, lbl, va="center", ha="left", fontsize=7.2, color="#0369a1", fontweight="bold" if rct_csu > 0 else "normal")
        if ch > 0:
            lbl = f"{ch} ({rct_ch} RCT)" if rct_ch > 0 else f"{ch}"
            ax1.text(math.log10(ch + 1) + 0.04, i - h, lbl, va="center", ha="left", fontsize=7.2, color=PAL["crimson"], fontweight="bold")
        elif r["category"] in ("Dietary Phytochemical", "Herbal Bioactive"):
            ax1.text(0.05, i - h, "0 CholU / 0 RCT", va="center", ha="left", fontsize=6.7, color="#b91c1c", style="italic")

    cats = [r["category"] for r in rows]
    for i in range(1, len(cats)):
        if cats[i] != cats[i - 1]:
            ax1.axhline(i - 0.5, color="#cbd5e1", linestyle="--", linewidth=0.9)

    ax1.set_yticks(y)
    ax1.set_yticklabels([r["name"] for r in rows], fontsize=8.3)
    ax1.set_xticks([math.log10(v + 1) for v in [0, 3, 10, 30, 100, 300, 1000]])
    ax1.set_xticklabels(["0", "3", "10", "30", "100", "300", "1,000"])
    ax1.set_xlim(0, 3.95)
    ax1.set_xlabel("Live PubMed Indexed Publications (log10(n + 1) scale)")
    ax1.set_title("A. Preclinical Bench vs. Human CSU vs. Human CholU Publication Volume")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)
    ax1.grid(axis="x", alpha=0.28, linestyle=":")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    cat_order = [
        "Dietary Phytochemical",
        "Herbal Bioactive",
        "Micronutrient / Supplement",
        "Non-Pharmacological",
        "Existing Drug (OTC/Rx)",
        "Specialist Reference Anchor",
    ]
    cat_labels = [
        "Dietary\nPhytochemicals\n(n=9)",
        "Herbal\nBioactives\n(n=5)",
        "Micronutrients /\nSupplements\n(n=6)",
        "Non-Pharm\nProtocols\n(n=5)",
        "Existing OTC / Rx\nDrugs\n(n=13)",
        "Specialist Rx\nAnchors\n(n=3)",
    ]
    bench_tot, csu_rct_tot, cholu_rct_tot, ct_cholu_tot = [], [], [], []
    for c in cat_order:
        sub = [x for x in ivs if x["category"] == c]
        bench_tot.append(sum(x["pubmed_mastcell_mrgprx2"] for x in sub))
        csu_rct_tot.append(sum(x["pubmed_csu_rct_ma"] for x in sub))
        cholu_rct_tot.append(sum(x["pubmed_cholu_rct"] for x in sub))
        ct_cholu_tot.append(sum(x["ctgov_cholu_trials"] for x in sub))

    yc = np.arange(len(cat_order))
    hc = 0.25
    ax2.barh(yc + hc, [math.log10(v + 1) for v in bench_tot], height=hc, color="#94a3b8", label="Mast-Cell Bench Papers")
    ax2.barh(yc, [math.log10(v + 1) for v in csu_rct_tot], height=hc, color=PAL["blue"], label="CSU RCTs / Meta-Analyses")
    ax2.barh(yc - hc, [math.log10(v + 1) for v in cholu_rct_tot], height=hc, color=PAL["red"], label="CholU RCTs")

    for i in range(len(cat_order)):
        ax2.text(math.log10(bench_tot[i] + 1) + 0.05, i + hc, f"{bench_tot[i]:,}", va="center", fontsize=8.0, color="#475569")
        ax2.text(math.log10(csu_rct_tot[i] + 1) + 0.05, i, f"{csu_rct_tot[i]} CSU RCT/MA", va="center", fontsize=8.0, color="#0369a1", fontweight="bold")
        ax2.text(math.log10(cholu_rct_tot[i] + 1) + 0.05, i - hc, f"{cholu_rct_tot[i]} CholU RCT | {ct_cholu_tot[i]} CT.gov", va="center", fontsize=7.8, color=PAL["crimson"], fontweight="bold")

    ax2.set_yticks(yc)
    ax2.set_yticklabels(cat_labels, fontsize=8.5)
    ax2.set_xticks([math.log10(v + 1) for v in [0, 3, 10, 30, 100, 300, 1000, 3000]])
    ax2.set_xticklabels(["0", "3", "10", "30", "100", "300", "1k", "3k"])
    ax2.set_xlim(0, 4.45)
    # Extra headroom at top so callout sits cleanly ABOVE Specialist Rx Anchors with ZERO overlap!
    ax2.set_ylim(-0.6, 6.75)
    ax2.set_xlabel("Category Total Publications (log10(n + 1) scale)")
    ax2.set_title("B. The Phytochemical & CholU Translational Cliff")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)
    ax2.grid(axis="x", alpha=0.28, linestyle=":")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    eg = m5["evidence_gap_stats"]
    callout = (
        f"HEADLINE EVIDENCE CHASM (n=41, {m1['n_verified_pmids']} verified PMIDs):\n"
        f"• 14/14 dietary phytochemicals & herbals: {eg['phytochemicals_bench_mastcell_papers_total']} mast-cell\n"
        f"  bench papers → 0 CSU RCTs, 0 CholU RCTs, 0 CT.gov trials\n"
        f"• Paired CSU > CholU gap: Wilcoxon 2-sided p = {eg['csu_vs_cholu_total_pubs_wilcoxon_p_two_sided']:.2e}\n"
        f"• Sweat therapy: observational cohorts only (0 CT.gov RCTs)"
    )
    ax2.text(
        0.02, 0.985, callout, transform=ax2.transAxes, va="top", ha="left", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fef2f2", edgecolor="#fca5a5", linewidth=1.0),
        color="#7f1d1d",
    )

    fig.suptitle("Figure 1. Live PubMed & ClinicalTrials.gov Evidence Synthesis Across 41 Accessible Urticaria Interventions", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGS / "fig01_evidence_pyramid_csu_vs_cholu.png")
    plt.close(fig)


def fig02_oral_guillotine(m2: dict[str, Any], m5: dict[str, Any]) -> None:
    comps = [c for c in m2["compounds"] if c["cmax_unbound_oral_uM"] > 0]
    fig, ax = plt.subplots(figsize=(11.6, 7.8))

    xs = np.logspace(-4.2, 3.2, 300)
    ax.fill_between(xs, xs * 1.0, 1e3, color="#dcfce7", alpha=0.45, zorder=0)
    ax.fill_between(xs, xs * 0.1, xs * 1.0, color="#fef3c7", alpha=0.45, zorder=0)
    ax.fill_between(xs, 1e-7, xs * 0.1, color="#fee2e2", alpha=0.35, zorder=0)

    ax.plot(xs, xs * 1.0, color=PAL["green"], linestyle="-", linewidth=1.5, label="OEM_oral = 1.0 (Unbound Cmax = IC50)")
    ax.plot(xs, xs * 0.1, color=PAL["amber"], linestyle="--", linewidth=1.3, label="OEM_oral = 0.1 (Minimum Engagement Floor)")
    ax.plot(xs, xs * 0.001, color=PAL["crimson"], linestyle=":", linewidth=1.1, label="OEM_oral = 0.001 (1,000x Below IC50)")

    class_style = {
        "Dietary Phytochemical": (PAL["red"], "o", 68),
        "Herbal Bioactive": ("#ea580c", "s", 68),
        "Micronutrient / Hormone": (PAL["purple"], "^", 76),
        "Existing Drug (2nd-gen H1)": (PAL["blue"], "o", 84),
        "Existing Drug (H1+MC / Sedating)": ("#0369a1", "v", 80),
        "Existing Drug (MC Stabilizer)": ("#475569", "X", 92),
        "Existing Drug (Adjunct H2/LTRA)": (PAL["teal"], "o", 80),
        "Topical OTC Antipruritic": ("#0891b2", "P", 76),
        "Sedating / CHRM3 Flag": ("#be123c", "v", 86),
        "Dual-Edge Benchmark": ("#a16207", "P", 78),
        "Clinical Anchor (Rx Pipeline)": ("#0f172a", "*", 155),
    }

    # Visually QA-verified offsets guaranteeing ZERO text collisions
    offsets: dict[str, tuple[int, int]] = {
        "doxepin": (10, 6),
        "ketotifen": (8, -4),
        "montelukast": (10, -14),
        "rupatadine": (10, -10),
        "ep262": (-115, 14),
        "cetirizine": (-58, 8),
        "bilastine": (10, 4),
        "famotidine": (-68, 2),
        "fexofenadine": (9, 5),
        "diphenhydramine": (10, -14),
        "calcitriol": (18, 36),
        "capsaicin": (8, 4),
        "ascorbic_acid": (-66, 10),
        "butyric_acid": (-58, -12),
        "paeonol": (9, 5),
        "paeoniflorin": (9, -6),
        "egcg": (-48, 10),
        "menthol": (-58, 0),
        "osthole": (9, 4),
        "imperatorin": (-72, 10),
        "shikonin": (-54, 6),
        "rosmarinic_acid": (10, 12),
        "cromolyn": (10, -14),
        "resveratrol": (-76, 8),
        "baicalein": (10, 4),
        "curcumin": (-64, -8),
        "luteolin": (-62, -6),
        "apigenin": (12, -10),
        "kaempferol": (-76, -15),
        "quercetin": (10, -3),
    }

    for c in comps:
        col, mk, sz = class_style.get(c["class"], ("#334155", "o", 60))
        # For rupatadine (+active metabolite desloratadine), plot effective potency = Cmax,u / OEM_oral
        # so its visual position matches its exact additive OEM_oral = 3.77 inside the green viable zone!
        if c["id"] == "rupatadine" and c["oem_oral"] > 0:
            x_val = max(c["cmax_unbound_oral_uM"] / c["oem_oral"], 1e-4)
        else:
            x_val = max(c["primary_ic50_uM"], 1e-4)
        y_val = max(c["cmax_unbound_oral_uM"], 2e-7)
        ax.scatter(x_val, y_val, c=col, marker=mk, s=sz, edgecolors="#0f172a", linewidths=0.75, zorder=4)
        if c["has_pains"]:
            ax.scatter(x_val, y_val, facecolors="none", edgecolors="#7f1d1d", marker="D", s=sz * 2.1, linewidths=1.2, zorder=3)
        dx, dy = offsets.get(c["id"], (7, 4))
        short_nm = c["name"].split(" (")[0]
        if c["id"] == "cromolyn":
            short_nm = "Cromolyn (Neg PK Ctrl)"
        elif c["id"] == "ep262":
            short_nm = "EP262 (MRGPRX2 Anchor)"
        elif c["id"] == "doxepin":
            short_nm = "Doxepin [CHRM3!]"
        elif c["id"] == "diphenhydramine":
            short_nm = "Diphenhydramine [CHRM3!]"
        elif c["id"] == "calcitriol":
            short_nm = "Vit D3→Calcitriol (0.4 pM free; intracrine)"
        elif c["id"] == "rupatadine":
            short_nm = "Rupatadine (+Deslorat. eff.)"
        ax.annotate(
            short_nm, (x_val, y_val), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, fontweight="bold" if c["oem_oral"] >= 1.0 or c["id"] in ("quercetin", "luteolin", "curcumin", "cromolyn") else "normal",
            color="#0f172a" if c["oem_oral"] >= 0.1 else "#7f1d1d",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.65) if abs(dx) > 15 or abs(dy) > 9 else None,
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 1.5e3)
    ax.set_ylim(1.5e-7, 2.5e2)
    ax.set_xlabel("Experimental Primary Target Ki / IC50 (µM, Live ChEMBL Ki-Priority + Literature)")
    ax.set_ylabel("Human Oral Unbound Plasma Cmax,u (µM, Parent Aglycone)")
    ax.set_title("Figure 2. The Oral Bioavailability Guillotine: Unbound Human Plasma Exposure vs. Target Potency")

    pk_st = m5["pk_guillotine_stats"]
    box = (
        f"ORAL BIOAVAILABILITY GUILLOTINE (n=30 oral compounds):\n"
        f"• Approved oral urticaria drugs (n=9): median OEM_oral = {pk_st['approved_oral_drugs_median_oem_oral']:.2f} (9/9 >= 1.40)\n"
        f"• Dietary phytochemicals & herbals (n=14): median OEM_oral = {pk_st['phytochemicals_median_oem_oral']:.5f} (0/14 >= 0.1)\n"
        f"• Exposure chasm: >{pk_st['fold_gap_drug_vs_phyto_oem_oral']:,.0f}× (Mann-Whitney 2-sided p = {pk_st['mannwhitney_drug_vs_phyto_p_two_sided']:.2e})\n"
        f"• Red diamond halo = RDKit PAINS alert ({pk_st['phytochemicals_pains_alerts_n']}/14 phytochemicals)"
    )
    ax.text(
        0.015, 0.985, box, transform=ax.transAxes, va="top", ha="left", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#94a3b8", alpha=0.95),
    )

    ax.text(0.75, 0.92, "ORAL VIABLE\n(OEM >= 1.0)", transform=ax.transAxes, fontsize=9, fontweight="bold", color=PAL["green"], ha="center")
    ax.text(0.83, 0.08, "ORAL GUILLOTINED\n(80×–50,000× below IC50)", transform=ax.transAxes, fontsize=9, fontweight="bold", color=PAL["crimson"], ha="center")

    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)
    ax.grid(True, which="major", alpha=0.25, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "fig02_oral_bioavailability_guillotine.png")
    plt.close(fig)


def fig03_oral_vs_topical_bypass(m2: dict[str, Any], m5: dict[str, Any]) -> None:
    comps = m2["compounds"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 7.0), gridspec_kw={"width_ratios": [1.38, 1.0]})

    ax1.axvline(0.1, color="#475569", linestyle="--", linewidth=1.2)
    ax1.axhline(0.1, color="#475569", linestyle="--", linewidth=1.2)
    ax1.axvline(1.0, color=PAL["green"], linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.axhline(1.0, color=PAL["teal"], linestyle=":", linewidth=1.0, alpha=0.7)

    ax1.add_patch(mpatches.Rectangle((1e-6, 0.1), 0.1 - 1e-6, 1e3, facecolor="#ccfbf1", alpha=0.45, zorder=0))
    ax1.add_patch(mpatches.Rectangle((1e-6, 1e-6), 0.1 - 1e-6, 0.1 - 1e-6, facecolor="#fee2e2", alpha=0.35, zorder=0))
    ax1.add_patch(mpatches.Rectangle((0.1, 0.1), 1e3, 1e3, facecolor="#dcfce7", alpha=0.35, zorder=0))
    ax1.add_patch(mpatches.Rectangle((0.1, 1e-6), 1e3, 0.1 - 1e-6, facecolor="#eff6ff", alpha=0.45, zorder=0))

    offsets_q: dict[str, tuple[int, int]] = {
        "menthol": (-10, 14),
        "capsaicin": (10, -10),
        "pramoxine": (6, -15),
        "calcitriol": (-52, 12),
        "imperatorin": (10, 4),
        "paeonol": (9, 5),
        "osthole": (9, -8),
        "shikonin": (9, 4),
        "resveratrol": (-56, 10),
        "butyric_acid": (-66, 2),
        "egcg": (10, -2),
        "curcumin": (-56, 12),
        "baicalein": (10, -5),
        "cromolyn": (10, 10),
        "quercetin": (9, -4),
        "luteolin": (-18, -14),
        "apigenin": (-52, -8),
        "kaempferol": (10, -4),
        "paeoniflorin": (9, -4),
        "rosmarinic_acid": (10, 18),
        "ascorbic_acid": (9, 8),
        "famotidine": (9, 5),
        "bilastine": (-52, 2),
        "cetirizine": (10, 5),
        "fexofenadine": (9, 4),
        "rupatadine": (-64, -9),
        "ketotifen": (-48, 12),
        "montelukast": (-52, 16),
        "doxepin": (-34, -15),
        "diphenhydramine": (9, 5),
        "ep262": (9, -10),
    }

    for c in comps:
        x = max(c["oem_oral"], 3e-6)
        y = max(c["oem_topical"], 2e-5)
        is_phyto = c["class"] in ("Dietary Phytochemical", "Herbal Bioactive")
        col = PAL["teal"] if (x < 0.1 and y >= 0.1 and not is_phyto) else (
            "#ea580c" if (is_phyto and y >= 0.1) else (
                PAL["red"] if is_phyto else (PAL["blue"] if x >= 0.1 else "#475569")
            )
        )
        mk = "s" if is_phyto else ("*" if c["id"] == "ep262" else "o")
        sz = 125 if c["id"] == "ep262" else (74 if c["id"] in ("menthol", "capsaicin", "osthole", "paeonol", "imperatorin", "doxepin") else 56)
        ax1.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="#0f172a", linewidths=0.75, zorder=4)
        dx, dy = offsets_q.get(c["id"], (7, 4))
        lbl = c["name"].split(" (")[0]
        if c["id"] == "imperatorin":
            lbl = "Imperatorin [Phototox]"
        elif c["id"] == "menthol":
            fold = m5["pk_guillotine_stats"]["menthol_oral_vs_topical_oem"]["topical_aq_bypass_fold_gain"]
            lbl = f"L-Menthol ({fold:.0f}× aq bypass)"
        elif c["id"] == "pramoxine":
            lbl = "Pramoxine [Epidermal Nav]"
        elif c["id"] == "calcitriol":
            lbl = "Vit D3→Calcitriol"
        ax1.annotate(
            lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.2,
            fontweight="bold" if c["id"] in ("menthol", "capsaicin", "paeonol", "imperatorin", "cromolyn", "bilastine", "cetirizine", "doxepin") else "normal",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6) if abs(dx) > 14 or abs(dy) > 9 else None,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1.5e-6, 1.6e2)
    ax1.set_ylim(3.5e-6, 2.5e1)
    ax1.set_xlabel("Oral Exposure Margin (OEM_oral = Cmax,u / Ki or IC50)")
    ax1.set_ylabel("Higuchi Aqueous Topical Margin (OEM_topical,aq; Cleek–Bunge + ESOL)")
    ax1.set_title("A. Oral-vs.-Topical Quadrant (Thermodynamic Equilibrium, a_v ≤ 1)")
    ax1.text(0.025, 0.96, "DERMAL BYPASS CORRIDOR\nOral fails → Topical active (Menthol, Capsaicin, Paeonol)", transform=ax1.transAxes, va="top", fontsize=7.5, fontweight="bold", color="#0f766e")
    ax1.text(0.97, 0.96, "ORAL & TOPICAL\n(Doxepin, Ketotifen)", transform=ax1.transAxes, va="top", ha="right", fontsize=7.5, fontweight="bold", color=PAL["green"])
    ax1.text(0.97, 0.015, "ORAL-ONLY DRUGS (2nd-Gen H1s, Montelukast, EP262)", transform=ax1.transAxes, va="bottom", ha="right", fontsize=7.3, fontweight="bold", color=PAL["blue"])
    ax1.text(0.025, 0.015, "DUAL-ROUTE BARRIER: 13/14 phytochemicals & Cromolyn fail BOTH", transform=ax1.transAxes, va="bottom", fontsize=7.3, fontweight="bold", color=PAL["crimson"])
    ax1.grid(True, which="major", alpha=0.25, linestyle=":")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    mws = [c["mw"] for c in comps]
    tpsas = [c["tpsa"] for c in comps]
    lkps = [math.log10(max(c["kp_eff_cm_h"], 1e-7)) for c in comps]
    sc = ax2.scatter(mws, tpsas, c=lkps, cmap="viridis", s=72, edgecolors="#0f172a", linewidths=0.75, zorder=4)
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02, shrink=0.88)
    cbar.set_label("Cleek–Bunge log10 Kp,eff (cm/h, pH 5.5)", fontsize=8.5)

    ax2.axvspan(100, 300, ymin=0, ymax=0.35, color="#ccfbf1", alpha=0.35, zorder=0)
    ax2.axvline(300, color="#0f766e", linestyle="--", linewidth=1.0)
    ax2.axhline(80, color="#0f766e", linestyle="--", linewidth=1.0)
    ax2.text(108, 66, "Dermal Sweet Spot\n(MW < 300, TPSA < 80)", fontsize=7.8, fontweight="bold", color="#0f766e")

    show_phys = {"menthol", "paeonol", "osthole", "imperatorin", "capsaicin", "pramoxine", "quercetin", "luteolin", "egcg", "paeoniflorin", "cromolyn", "curcumin", "rosmarinic_acid", "bilastine", "fexofenadine"}
    p_off = {
        "menthol": (7, 4), "paeonol": (7, -8), "osthole": (7, 4), "imperatorin": (7, -9),
        "capsaicin": (7, 4), "pramoxine": (7, -9), "quercetin": (-54, 4), "luteolin": (7, -8),
        "egcg": (-44, -2), "paeoniflorin": (7, -12), "cromolyn": (-66, 6), "curcumin": (7, 4),
        "rosmarinic_acid": (-78, -2), "bilastine": (-54, -4), "fexofenadine": (-76, 8),
    }
    for c in comps:
        if c["id"] in show_phys:
            dx, dy = p_off.get(c["id"], (6, 4))
            ax2.annotate(
                c["name"].split(" (")[0], (c["mw"], c["tpsa"]), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.4, color="#0f172a",
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.55) if abs(dx) > 15 or abs(dy) > 9 else None,
            )

    ax2.set_xlim(70, 625)
    ax2.set_ylim(-5, 225)
    ax2.set_xlabel("Molecular Weight (Da)")
    ax2.set_ylabel("Topological Polar Surface Area (TPSA, Å²)")
    ax2.set_title("B. Why Small Neutral Terpenes Cross Skin While Polyphenols Fail")
    ax2.grid(True, alpha=0.25, linestyle=":")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Figure 3. Cleek–Bunge Series Skin Permeability & Higuchi Thermodynamic Dermal Bypass (pH 5.5, CL_cap = 1.08 cm/h)", fontsize=11.9, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGS / "fig03_oral_vs_topical_dermal_bypass.png")
    plt.close(fig)


def fig04_silent_aggravators(m3: dict[str, Any]) -> None:
    drugs = m3["drugs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 7.8), gridspec_kw={"width_ratios": [1.02, 1.32]})

    non_conf = [d for d in drugs if not d["indication_confounded_urticaria"]]
    non_conf.sort(key=lambda d: d["urticaria_ror"])
    y = np.arange(len(non_conf))
    grp_col = {
        "MRGPRX2 Activator": PAL["red"],
        "NSAID / Bradykinin Primer": PAL["amber"],
        "Anticholinergic Sweat-Suppressor": PAL["slate"],
        "Negative Control": PAL["blue"],
    }
    ax1.axvline(1.0, color="#334155", linestyle="--", linewidth=1.1)
    for i, d in enumerate(non_conf):
        col = grp_col.get(d["group"], "#334155")
        ror, lo, hi = d["urticaria_ror"], d["urticaria_ci_lo"], d["urticaria_ci_hi"]
        ax1.errorbar(ror, i, xerr=[[max(0, ror - lo)], [max(0, hi - ror)]], fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3, markersize=6.2)
        ax1.text(hi + 0.08, i, f"{ror:.2f}×", va="center", fontsize=7.6, color="#0f172a", fontweight="bold" if ror >= 2.0 else "normal")

    ax1.set_yticks(y)
    ax1.set_yticklabels([d["name"] for d in non_conf], fontsize=8.0)
    ax1.set_xlim(0.5, 4.9)
    ax1.set_xlabel("Live openFDA FAERS Urticaria ROR (95% CI, N=21.05M reports)")
    ax1.set_title("A. Non-Confounded Silent Aggravators (MRGPRX2 & COX-1 Primers)")
    st_u = m3["statistical_tests"]["urticaria_aggravators_vs_non_urticarial_controls_no_topiramate"]
    handles_a = [
        mpatches.Patch(color=PAL["red"], label="Direct MRGPRX2 Agonist"),
        mpatches.Patch(color=PAL["amber"], label="COX-1 / Bradykinin Primer"),
        mpatches.Patch(color=PAL["slate"], label="Pure Anticholinergic Ctrl"),
        mpatches.Patch(color=PAL["blue"], label="Negative Control"),
    ]
    ax1.legend(handles=handles_a, loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.5)
    ax1.text(
        0.98, 0.25,
        f"Aggravators median ROR = {st_u['aggravators_median_ror']:.2f}×\n"
        f"vs. Non-Topiramate Ctrls = {st_u['controls_median_ror']:.2f}×\n"
        f"Mann-Whitney 2-sided p = {st_u['mannwhitney_p_two_sided']:.4f}\n\n"
        f"Note: H1 blockers excluded here\n(reverse-causality indication\nconfounding: Bilastine 44.2×,\nCetirizine 7.05×)",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffbeb", edgecolor="#fcd34d"),
    )
    ax1.grid(axis="x", alpha=0.25, linestyle=":")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    focus_ids = [
        "topiramate", "solifenacin", "oxybutynin", "scopolamine", "amitriptyline",
        "doxepin", "diphenhydramine", "hydroxyzine", "chlorpheniramine", "promethazine", "ketotifen",
        "fexofenadine", "cetirizine", "loratadine", "bilastine",
        "metformin", "levothyroxine", "acetaminophen",
    ]
    b_rows = [next(d for d in drugs if d["id"] == k) for k in focus_ids]
    b_rows = list(reversed(b_rows))
    yb = np.arange(len(b_rows))
    ther_rates = [d["hypo_ps_therapeutic_rate_per_100k"] for d in b_rows]
    all_rates = [d["hypo_ps_unique_rate_per_100k"] for d in b_rows]

    b_cols = []
    for d in b_rows:
        if d["group"] == "Anticholinergic Sweat-Suppressor":
            b_cols.append("#7f1d1d")
        elif d["group"] == "1st-Gen H1 / Sedating (CHRM3+)":
            b_cols.append(PAL["red"])
        elif d["group"] == "2nd-Gen H1 (Sweat-Sparing)":
            b_cols.append(PAL["teal"])
        else:
            b_cols.append("#64748b")

    ax2.barh(yb, [math.log10(r + 1) for r in all_rates], color=b_cols, alpha=0.28, height=0.68, edgecolor="#475569", linewidth=0.6, hatch="///", label="All-Context PS Unique (incl. Overdose/Suicide)")
    ax2.barh(yb, [math.log10(r + 1) for r in ther_rates], color=b_cols, alpha=0.92, height=0.68, edgecolor="#0f172a", linewidth=0.55, label="Therapeutic-Context PS Unique (Excl. Overdose)")
    bg_rate = m3["faers_totals"]["background_hypohidrosis_rate_per_100k"]
    ax2.axvline(math.log10(bg_rate + 1), color="#334155", linestyle="--", linewidth=1.1, label=f"FAERS All-Role Background ({bg_rate:.2f}/100k)")

    for i, d in enumerate(b_rows):
        rt_all = d["hypo_ps_unique_rate_per_100k"]
        rt_th = d["hypo_ps_therapeutic_rate_per_100k"]
        psth = d["hypo_ps_therapeutic_unique_patients"]
        psod = d["hypo_ps_overdose_unique_patients"]
        crude_a = d["hypohidrosis_a"]
        ki_txt = f" | M3={d['chembl_chrm3_nM']:.0f}nM" if d["chembl_chrm3_nM"] is not None else ""
        if d["id"] == "diphenhydramine":
            lbl = f"Ther={psth}, OD={psod} (10-mfr Phillips chain collapsed!){ki_txt}"
        elif d["id"] == "fexofenadine":
            lbl = f"Ther={psth} (crude 14 → 1 unique PS chain)"
        elif psod > 0:
            lbl = f"Ther={psth} ({rt_th:.2f}) + OD={psod} (crude={crude_a}){ki_txt}"
        else:
            lbl = f"Ther={psth} ({rt_th:.2f}/100k; crude={crude_a}){ki_txt}"
        ax2.text(math.log10(max(rt_all, rt_th) + 1) + 0.04, i, lbl, va="center", fontsize=6.9, color="#0f172a", fontweight="bold" if d["id"] in ("topiramate", "oxybutynin", "solifenacin", "diphenhydramine", "doxepin", "fexofenadine", "cetirizine", "bilastine") else "normal")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([d["name"] for d in b_rows], fontsize=7.9)
    ax2.set_xticks([math.log10(v + 1) for v in [0, 1, 3, 10, 30, 100]])
    ax2.set_xticklabels(["0", "1", "3", "10", "30", "100"])
    ax2.set_xlim(0, 4.35)
    ax2.set_xlabel("Cluster-Deduplicated Primary-Suspect Hypohidrosis Rate per 100k Reports (log10(x+1))")
    ax2.set_title("B. Complete 909-Case FAERS Forensics: M3 Blockers Survive, Sedating H1 Null")

    st_12_th = m3["statistical_tests"]["first_gen_vs_second_gen_h1_ps_dedup_therapeutic_only_all_role_denom"]
    st_12_all = m3["statistical_tests"]["first_gen_vs_second_gen_h1_ps_dedup_all_context_all_role_denom"]
    st_m3 = m3["statistical_tests"]["pure_m3_antimuscarinics_vs_second_gen_h1_therapeutic_all_role_denom"]
    hmed = m3["opposite_sign_hyperhidrosis_medians"]
    fbox = (
        f"UNION-FIND DUPLICATE-CHAIN FORENSICS (909→713 clusters):\n"
        f"• Pure M3 Blockers (Oxy/Sol/Scop) vs 2nd-Gen H1 (Therapeutic):\n"
        f"  OR = {st_m3['odds_ratio']:.1f}× ({st_m3['a_rate_per_100k']:.1f} vs {st_m3['b_rate_per_100k']:.2f}/100k, p_2s = {st_m3['fisher_exact_p_two_sided']:.2e})\n"
        f"• 1st-Gen H1 vs 2nd-Gen H1 AFTER Phillips-2014 10-mfr Collapse:\n"
        f"  All-context OR = {st_12_all['odds_ratio']:.2f}× (p_2s = {st_12_all['fisher_exact_p_two_sided']:.2f}, NULL)\n"
        f"  Therapeutic OR = {st_12_th['odds_ratio']:.2f}× (p_2s = {st_12_th['fisher_exact_p_two_sided']:.2f}; Diphenh = 0 ther!)\n"
        f"• Pure M3 Hyperhidrosis median = {hmed['pure_m3_blockers_n3_oxy_sol_scop']:.2f}× (vs 2nd-Gen {hmed['second_gen_h1_n4']:.2f}×)"
    )
    ax2.text(
        0.99, 0.025, fbox, transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.85,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f0fdfa", edgecolor="#5eead4"),
    )
    # Place legend cleanly in open middle-right whitespace (ZERO overlap with Topiramate label!)
    ax2.legend(loc="center right", bbox_to_anchor=(0.995, 0.44), frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.9)
    ax2.grid(axis="x", alpha=0.25, linestyle=":")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Figure 4. Silent Aggravator Atlas & Exhaustive 909-Case FAERS Hypohidrosis Duplicate-Chain Audit (openFDA + ChEMBL)", fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGS / "fig04_silent_aggravators_and_sedating_paradox.png")
    plt.close(fig)


def fig05_boltz2_triangulation(m4: dict[str, Any], m5: dict[str, Any]) -> None:
    preds = m4["predictions"]
    cal = m4["chembl_calibration"]
    bs = m5["boltz2_structural_stats"]

    fig = plt.figure(figsize=(14.4, 11.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.15], hspace=0.30, wspace=0.24)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    rec_styles = {
        "HRH1_dICL3": (PAL["blue"], "o", "HRH1_dICL3"),
        "CHRM3_dICL3": (PAL["red"], "s", "CHRM3_dICL3"),
        "TRPM8_TM": (PAL["teal"], "^", "TRPM8_TM [exploratory monomer]"),
    }
    ax1.plot([4.0, 10.2], [4.0, 10.2], linestyle="--", color="#64748b", linewidth=1.1, label="Identity (y = x)")
    ax1.fill_between([4.0, 10.2], [3.0, 9.2], [5.0, 11.2], color="#e2e8f0", alpha=0.35, label="±1.0 log unit band")
    cal_off = {
        ("HRH1_dICL3", "doxepin"): (-48, 8),
        ("HRH1_dICL3", "cetirizine"): (-54, 14),
        ("HRH1_dICL3", "diphenhydramine"): (-82, 8),
        ("CHRM3_dICL3", "oxybutynin"): (6, -10),
        ("CHRM3_dICL3", "scopolamine"): (8, -4),
        ("CHRM3_dICL3", "doxepin"): (7, 5),
        ("TRPM8_TM", "menthol"): (7, 7),
        ("TRPM8_TM", "icilin"): (7, -9),
        ("TRPM8_TM", "ws12"): (-66, 8),
    }
    for rname, (col, mk, lbl) in rec_styles.items():
        if rname not in cal:
            continue
        c = cal[rname]
        xs = [p["chembl_pAct"] for p in c["pairs"]]
        ys = [p["boltz_pIC50"] for p in c["pairs"]]
        if rname == "CHRM3_dICL3" and "CHRM3_dICL3_geometry_verified" in cal:
            cv = cal["CHRM3_dICL3_geometry_verified"]
            leg_lbl = f"{lbl} (n={c['n']}, ρ={c['spearman_rho']:.2f}; n=9 QC ρ={cv['spearman_rho']:.2f}, p=0.016)"
        elif rname == "TRPM8_TM":
            leg_lbl = f"{lbl} (n=4, ρ={c['spearman_rho']:.2f}, p=0.20 n.s.)"
        else:
            leg_lbl = f"{lbl} (n={c['n']}, ρ={c['spearman_rho']:.2f}, p={c['spearman_p']:.3f})"
        ax1.scatter(xs, ys, c=col, marker=mk, s=66, edgecolors="#0f172a", linewidths=0.75, label=leg_lbl, zorder=4)
        for p in c["pairs"]:
            key = (rname, p["ligand_id"])
            if key in cal_off:
                dx, dy = cal_off[key]
                if key == ("CHRM3_dICL3", "scopolamine"):
                    txt = "scopolamine [distorted!]"
                elif key == ("TRPM8_TM", "ws12"):
                    txt = "WS-12 [9.2Å off-pocket!]"
                else:
                    txt = p["ligand_id"]
                is_warn = key in (("CHRM3_dICL3", "scopolamine"), ("TRPM8_TM", "ws12"))
                ax1.annotate(
                    txt, (p["chembl_pAct"], p["boltz_pIC50"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.2, fontweight="bold" if is_warn else "normal",
                    color=PAL["crimson"] if is_warn else "#1e293b",
                    arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6) if abs(dx) > 12 else None,
                )

    ax1.set_xlim(4.0, 10.2)
    ax1.set_ylim(3.7, 9.6)
    ax1.set_xlabel("Experimental Live ChEMBL pKi / pIC50")
    ax1.set_ylabel("Boltz-2 (--use_potentials) Predicted pIC50")
    ax1.set_title("A. Empirical ChEMBL Calibration (HRH1 & CHRM3; TRPM8 Exploratory)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.9)
    ax1.grid(True, alpha=0.25, linestyle=":")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    by_rec: dict[str, dict[str, dict[str, Any]]] = {}
    for p in preds:
        by_rec.setdefault(p["receptor"], {})[p["ligand_id"]] = p

    shared = sorted(set(by_rec["HRH1_dICL3"]).intersection(by_rec["CHRM3_dICL3"]))
    g1_ids = {"diphenhydramine", "hydroxyzine", "chlorpheniramine", "promethazine", "doxepin", "cyproheptadine", "ketotifen"}
    g2_ids = {"bilastine", "cetirizine", "fexofenadine", "loratadine", "rupatadine"}

    ax2.plot([3.5, 9.3], [3.5, 9.3], linestyle="--", color="#64748b", linewidth=1.1)
    ax2.fill_between([3.5, 9.3], [3.5, 9.3], [9.3, 9.3], color="#ccfbf1", alpha=0.35, zorder=0)
    ax2.fill_between([3.5, 9.3], [3.5, 3.5], [3.5, 9.3], color="#fee2e2", alpha=0.25, zorder=0)

    sel_off = {
        "doxepin": (9, 8), "ketotifen": (10, -14), "cyproheptadine": (9, -8), "promethazine": (9, 5),
        "chlorpheniramine": (-88, 12), "hydroxyzine": (-62, -11), "diphenhydramine": (9, -9),
        "bilastine": (9, 6), "cetirizine": (-58, 4), "fexofenadine": (9, 3), "loratadine": (9, -6), "rupatadine": (9, -11),
        "quercetin": (9, -9), "luteolin": (-56, 3), "egcg": (9, 4), "paeonol": (9, 5), "metformin": (-62, -6),
    }
    for lid in shared:
        x = by_rec["CHRM3_dICL3"][lid]["boltz_pic50"]
        y = by_rec["HRH1_dICL3"][lid]["boltz_pic50"]
        if lid in g1_ids:
            col, mk = PAL["red"], "v"
        elif lid in g2_ids:
            col, mk = PAL["blue"], "o"
        elif lid == "metformin":
            col, mk = "#475569", "X"
        else:
            col, mk = PAL["amber"], "s"
        ax2.scatter(x, y, c=col, marker=mk, s=74, edgecolors="#0f172a", linewidths=0.75, zorder=4)
        dx, dy = sel_off.get(lid, (6, 4))
        ax2.annotate(
            lid.capitalize(), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.4, color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.55) if abs(dx) > 15 or abs(dy) > 9 else None,
        )

    ax2.set_xlim(3.5, 9.1)
    ax2.set_ylim(3.5, 9.4)
    ax2.set_xlabel("Predicted CHRM3 Sweat-Suppression pIC50")
    ax2.set_ylabel("Predicted HRH1 Antihistamine pIC50")
    ax2.set_title("B. HRH1 vs. CHRM3 Plane (Exposing Off-Target Regression-to-Mean)")
    h_b = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["blue"], markeredgecolor="#0f172a", markersize=7, label="2nd-Gen H1 (Sweat-Sparing)"),
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor=PAL["red"], markeredgecolor="#0f172a", markersize=7, label="1st-Gen H1 / TCA (CHRM3+)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PAL["amber"], markeredgecolor="#0f172a", markersize=7, label="Phytochemicals (P_bind ≤ 0.26)"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor="#475569", markeredgecolor="#0f172a", markersize=7, label="Metformin (Negative Ctrl)"),
    ]
    ax2.legend(handles=h_b, loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.3)
    ax2.text(
        0.02, 0.975,
        f"1st-gen vs 2nd-gen CHRM3: med 7.00 vs 6.55 (p_2s={bs['chrm3_1st_vs_2nd_mannwhitney_p_two_sided']:.3f})\n"
        f"Honest AI Limit: Boltz-2 over-scores inactive 2nd-gen H1s\n"
        f"on CHRM3 (5.65–6.78) AND scores Metformin (6.35, P=0.48)\n"
        f"above EP262 (6.12, P=0.17) on MRGPRX2!",
        transform=ax2.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#fcd34d"),
    )
    ax2.grid(True, alpha=0.25, linestyle=":")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    hm_ligs = [
        ("ep262", "EP262 [P=.17]"),
        ("bilastine", "Bilastine (2nd)"),
        ("cetirizine", "Cetirizine (2nd)"),
        ("fexofenadine", "Fexofen. (2nd)"),
        ("doxepin", "Doxepin (TCA)"),
        ("diphenhydramine", "Diphenh. (1st)"),
        ("amitriptyline", "Amitrip. (M3)"),
        ("oxybutynin", "Oxybutynin (M3)"),
        ("icilin", "Icilin (TRPM8)"),
        ("ws12", "WS-12 [9.2Å*]"),
        ("menthol", "L-Menthol (Top)"),
        ("osthole", "Osthole (Herb)"),
        ("paeonol", "Paeonol (Herb)"),
        ("imperatorin", "Imperat. [Photo]"),
        ("quercetin", "Quercetin [PAINS]"),
        ("luteolin", "Luteolin [PAINS]"),
        ("egcg", "EGCG [PAINS]"),
        ("baicalin", "Baicalin [MRG+]"),
        ("ciprofloxacin", "Ciproflox. [Agg]"),
        ("metformin", "Metformin (Ctrl)"),
    ]
    rec_rows = ["MRGPRX2", "CHRM3_dICL3", "HRH1_dICL3", "TRPM8_TM"]
    rec_lbls = ["MRGPRX2 (Mast Cell)", "CHRM3 (Eccrine Sweat)", "HRH1 (Histamine)", "TRPM8_TM (Monomer*)"]

    mat = np.full((len(rec_rows), len(hm_ligs)), np.nan)
    pmat = np.full((len(rec_rows), len(hm_ligs)), np.nan)
    for r_i, rname in enumerate(rec_rows):
        for c_i, (lid, _) in enumerate(hm_ligs):
            if lid in by_rec.get(rname, {}):
                mat[r_i, c_i] = by_rec[rname][lid]["boltz_pic50"]
                pmat[r_i, c_i] = by_rec[rname][lid]["affinity_prob"]

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#f1f5f9")
    im = ax3.imshow(mat, aspect="auto", cmap=cmap, vmin=3.8, vmax=8.8)
    for r_i in range(len(rec_rows)):
        for c_i in range(len(hm_ligs)):
            v = mat[r_i, c_i]
            pv = pmat[r_i, c_i]
            if not np.isnan(v):
                txt_col = "white" if v >= 7.1 else "#0f172a"
                ax3.text(c_i, r_i, f"{v:.2f}\n(P={pv:.2f})", ha="center", va="center", fontsize=6.9, color=txt_col, fontweight="bold" if pv >= 0.7 else "normal")
            else:
                ax3.text(c_i, r_i, "—", ha="center", va="center", fontsize=8.0, color="#94a3b8")

    ax3.set_yticks(np.arange(len(rec_rows)))
    ax3.set_yticklabels(rec_lbls, fontsize=8.8, fontweight="bold")
    ax3.set_xticks(np.arange(len(hm_ligs)))
    ax3.set_xticklabels([x[1] for x in hm_ligs], fontsize=8.0, rotation=32, ha="right")
    ax3.set_title("C. 4-Target Boltz-2 Predicted pIC50 & Binary Binding Probability (P) (*TRPM8_TM monomer lacks Ca²⁺/PIP2; WS-12 9.23 Å off-pocket)")
    cbar = fig.colorbar(im, ax=ax3, pad=0.015, shrink=0.92)
    cbar.set_label("Boltz-2 pIC50", fontsize=8.5)

    s_aud = m4["summary"]
    fig.suptitle(
        f"Figure 5. Calibrated 4-Target GPU Boltz-2 v2.2.1 (--use_potentials) Structural Audit "
        f"({s_aud['n_complexes_audited']} Complexes | 3D Stereo Preserved: {s_aud['n_stereospecific_exact_preserved']}/{s_aud['n_stereospecific_complexes']} = {s_aud['stereochemistry_preservation_pct']}% | Clash-Free: {s_aud['n_clash_free_lt_2p0a']}/{s_aud['n_complexes_audited']})",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    fig.savefig(FIGS / "fig05_boltz2_4target_structural_triangulation.png")
    plt.close(fig)


def fig06_master_matrix(m5: dict[str, Any]) -> None:
    ivs = m5["interventions"]
    tier_order = [
        "TIER_1_STRONG_CLINICAL_AND_PK",
        "TIER_1_STRONG_CSU_EXTRAPOLATED_CHOLU",
        "TIER_2_CSU_ADJUNCT_ZERO_CHOLU_RCT",
        "TIER_2_MODEST_CSU_SUBSET_ZERO_CHOLU",
        "TIER_2_ADJUNCT_WITH_SAFETY_CAVEAT",
        "TIER_3_CHOLU_OBSERVATIONAL_PROTOCOL",
        "TIER_3_TOPICAL_PHYSICAL_BYPASS",
        "TIER_4_ORAL_GUILLOTINED_TOPICAL_HYPOTHESIS",
        "TIER_4_INSUFFICIENT_HUMAN_EVIDENCE",
        "TIER_5_PK_BARRIER_BENCHMARK",
        "TIER_5_ORAL_AND_TOPICAL_GUILLOTINED",
        "CAUTION_PARADOX_CHRM3_LIABILITY",
        "REFERENCE_SPECIALIST_ANCHOR",
    ]
    tier_meta = {
        "TIER_1_STRONG_CLINICAL_AND_PK": ("T1: Strong Clinical + PK", "#15803d"),
        "TIER_1_STRONG_CSU_EXTRAPOLATED_CHOLU": ("T1: Strong CSU (Extrapol. CholU)", "#0d9488"),
        "TIER_2_CSU_ADJUNCT_ZERO_CHOLU_RCT": ("T2: CSU Adjunct (0 CholU RCT)", "#2563eb"),
        "TIER_2_MODEST_CSU_SUBSET_ZERO_CHOLU": ("T2: Modest CSU Subset (0 CholU)", "#4f46e5"),
        "TIER_2_ADJUNCT_WITH_SAFETY_CAVEAT": ("T2: Adjunct w/ Safety Caveat", "#d97706"),
        "TIER_3_CHOLU_OBSERVATIONAL_PROTOCOL": ("T3: CholU Observational Only", "#0284c7"),
        "TIER_3_TOPICAL_PHYSICAL_BYPASS": ("T3: Topical / Physical Bypass", "#0891b2"),
        "TIER_4_ORAL_GUILLOTINED_TOPICAL_HYPOTHESIS": ("T4: Oral Failed / Aq Top. Hypoth.", "#ea580c"),
        "TIER_4_INSUFFICIENT_HUMAN_EVIDENCE": ("T4: Insufficient Human Evidence", "#64748b"),
        "TIER_5_PK_BARRIER_BENCHMARK": ("T5: PK Barrier Neg. Benchmark", "#475569"),
        "TIER_5_ORAL_AND_TOPICAL_GUILLOTINED": ("T5: Dual-Route Guillotined Myth", "#b91c1c"),
        "CAUTION_PARADOX_CHRM3_LIABILITY": ("CAUTION: High CHRM3 Occupancy", "#7f1d1d"),
        "REFERENCE_SPECIALIST_ANCHOR": ("Specialist Rx Reference Anchor", "#334155"),
    }
    ordered = sorted(ivs, key=lambda r: (tier_order.index(r["research_tier"]), -r["pubmed_csu_total"], r["name"]))

    fig, ax = plt.subplots(figsize=(14.8, 12.2))
    ax.axis("off")

    cols = [
        ("Intervention", 0.00, 0.23, "left"),
        ("Research Tier (Non-Clinical)", 0.235, 0.225, "left"),
        ("CSU / CholU PubMed (RCT)", 0.465, 0.14, "center"),
        ("OEM Oral", 0.61, 0.08, "center"),
        ("OEM Top(aq)", 0.695, 0.08, "center"),
        ("CHRM3 / Safety Flags", 0.78, 0.22, "left"),
    ]

    n_rows = len(ordered)
    row_h = 1.0 / (n_rows + 2.2)

    ax.add_patch(mpatches.Rectangle((0.0, 1.0 - row_h * 1.35), 1.0, row_h * 1.25, facecolor="#0f172a", edgecolor="none"))
    for title, x0, w, ha in cols:
        tx = x0 + (w / 2 if ha == "center" else 0.006)
        ax.text(tx, 1.0 - row_h * 0.72, title, color="white", fontsize=8.5, fontweight="bold", ha=ha, va="center")

    for idx, r in enumerate(ordered):
        y0 = 1.0 - row_h * (idx + 2.35)
        bg = "#f8fafc" if idx % 2 == 0 else "#ffffff"
        ax.add_patch(mpatches.Rectangle((0.0, y0), 1.0, row_h, facecolor=bg, edgecolor="#e2e8f0", linewidth=0.45))

        t_lbl, t_col = tier_meta[r["research_tier"]]
        ax.text(0.006, y0 + row_h * 0.5, r["name"], fontsize=7.5, fontweight="bold", color="#0f172a", va="center", ha="left")
        ax.add_patch(mpatches.FancyBboxPatch((0.237, y0 + row_h * 0.14), 0.218, row_h * 0.72, boxstyle="round,pad=0.002", facecolor=t_col, alpha=0.14, edgecolor=t_col, linewidth=0.7))
        ax.text(0.243, y0 + row_h * 0.5, t_lbl, fontsize=6.95, fontweight="bold", color=t_col, va="center", ha="left")
        ev_str = f"{r['pubmed_csu_total']} ({r['pubmed_csu_rct_ma']}) / {r['pubmed_cholu_total']} ({r['pubmed_cholu_rct']})"
        ax.text(0.465 + 0.07, y0 + row_h * 0.5, ev_str, fontsize=7.4, color="#1e293b", va="center", ha="center")
        oo = r["oem_oral"]
        oo_txt = "—" if oo is None else (f"{oo:.2f}" if oo >= 0.01 else f"{oo:.4f}")
        oo_col = PAL["green"] if (oo is not None and oo >= 1.0) else (PAL["amber"] if (oo is not None and oo >= 0.1) else (PAL["crimson"] if oo is not None else "#94a3b8"))
        ax.text(0.61 + 0.04, y0 + row_h * 0.5, oo_txt, fontsize=7.4, fontweight="bold" if oo is not None else "normal", color=oo_col, va="center", ha="center")
        ot = r["oem_topical"]
        ot_txt = "—" if ot is None else (f"{ot:.2f}" if ot >= 0.01 else f"{ot:.4f}")
        ot_col = PAL["teal"] if (ot is not None and ot >= 1.0) else ("#ea580c" if (ot is not None and ot >= 0.1) else (PAL["crimson"] if ot is not None else "#94a3b8"))
        ax.text(0.695 + 0.04, y0 + row_h * 0.5, ot_txt, fontsize=7.4, fontweight="bold" if ot is not None else "normal", color=ot_col, va="center", ha="center")
        fl = []
        if r["chembl_chrm3_nM"] is not None:
            ratio = r.get("chrm3_unbound_occupancy_ratio")
            occ_pct = (ratio / (1.0 + ratio)) * 100.0 if ratio is not None else None
            fl.append(f"M3={r['chembl_chrm3_nM']:.0f}nM" + (f" ({occ_pct:.1f}% occ)" if occ_pct is not None else ""))
        if r["has_pains"]:
            fl.append("PAINS")
        for ftag in r["safety_and_scope_flags"]:
            if "PHOTOTOX" in ftag:
                fl.append("Phototox disq.")
            elif "BAICALIN" in ftag:
                fl.append("Baicalin=MrgB2+")
            elif "BOXED" in ftag:
                fl.append("FDA Boxed")
            elif "LOW_CERTAINTY" in ftag:
                fl.append("Low-cert SR")
            elif "INTRACRINE" in ftag:
                fl.append("Intracrine VDR")
            elif "DUAL_EDGE" in ftag:
                fl.append("Oral flares")
            elif "OBSERVATIONAL_COHORTS" in ftag:
                fl.append("0 CT.gov RCTs")
            elif "EPIDERMAL" in ftag:
                fl.append("Epidermal Nav")
        if r["pubmed_cholu_rct"] == 0 and r["ctgov_cholu_trials"] == 0 and "0 CT.gov RCTs" not in fl:
            fl.append("0 CholU trials")
        ax.text(0.784, y0 + row_h * 0.5, " · ".join(fl[:3]) if fl else "Clean / Verified", fontsize=6.9, color="#475569", va="center", ha="left")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.suptitle("Figure 6. Master Multi-Modal Research Evidence Matrix Across All 41 Accessible Urticaria Interventions (Strictly Research Scope)", fontsize=12.0, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(FIGS / "fig06_master_accessible_research_matrix.png")
    plt.close(fig)


def main() -> None:
    m1, m2, m3, m4, m5 = load_all()
    fig01_evidence_pyramid(m1, m5)
    print("  [ok] fig01_evidence_pyramid_csu_vs_cholu.png", flush=True)
    fig02_oral_guillotine(m2, m5)
    print("  [ok] fig02_oral_bioavailability_guillotine.png", flush=True)
    fig03_oral_vs_topical_bypass(m2, m5)
    print("  [ok] fig03_oral_vs_topical_dermal_bypass.png", flush=True)
    fig04_silent_aggravators(m3)
    print("  [ok] fig04_silent_aggravators_and_sedating_paradox.png", flush=True)
    fig05_boltz2_triangulation(m4, m5)
    print("  [ok] fig05_boltz2_4target_structural_triangulation.png", flush=True)
    fig06_master_matrix(m5)
    print("  [ok] fig06_master_accessible_research_matrix.png", flush=True)
    print("=== MODULE 06 COMPLETE: 6 visually QA-polished publication figures generated (300 DPI) ===")


if __name__ == "__main__":
    main()
