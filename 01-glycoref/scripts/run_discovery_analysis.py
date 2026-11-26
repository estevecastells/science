"""Reproduce all GlycoRef 5-ancestry population discovery results & publication figures.

Runs:
  1. Primary 500,000-person (100k x 5 ancestries) simulation at rho_resid = 0.15
  2. Pure-genetics-only sensitivity analysis at rho_resid = 0.00 (proves pleiotropy alone drives dual FP)
  3. Generates 4 high-resolution figures in figures/ and summary CSV/JSON in data/curated/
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
from scipy.stats import norm

from glycoref.catalog import VALID_ANCESTRIES, VariantCatalog
from glycoref.model import GlycoRefModel, Z_99
from glycoref.parsers import parse_manual_dict
from glycoref.simulate import simulate_all_ancestries, simulate_ancestry

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "data" / "curated"

PALETTE = {
    "FUT3-null": "#64748b",
    "FUT-low": "#38bdf8",
    "FUT-intermediate": "#2563eb",
    "FUT-high": "#e11d48",
    "accent": "#0f172a",
    "teal": "#0d9488",
    "amber": "#d97706",
    "purple": "#7c3aed",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": "#1e293b",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )


def plot_fig1_ancestry_equity(df: pd.DataFrame) -> None:
    """Fig 1: Global FUT group prevalence + European-only genotyping panel misclassification."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=200)
    ancestries = df["ancestry"].tolist()
    x = np.arange(len(ancestries))

    # Panel A: Stacked FUT functional group prevalence
    bottom = np.zeros(len(ancestries))
    for col, label in [
        ("pct_fut3_null", "FUT3-null (<=3.0 U/mL)"),
        ("pct_fut_low", "FUT-low (<=34.9 U/mL)"),
        ("pct_fut_intermediate", "FUT-intermediate (<=41.8 U/mL)"),
        ("pct_fut_high", "FUT-high (<=89.2 U/mL)"),
    ]:
        vals = df[col].to_numpy()
        key = label.split(" ")[0]
        bars = ax1.bar(x, vals, bottom=bottom, width=0.58, label=label, color=PALETTE[key], edgecolor="white", linewidth=0.8)
        for idx, v in enumerate(vals):
            if v >= 7.0:
                ax1.text(x[idx], bottom[idx] + v / 2.0, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals

    ax1.set_xticks(x)
    ax1.set_xticklabels(ancestries, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Healthy Population Share (%)", fontsize=10)
    ax1.set_ylim(0, 108)
    ax1.set_title("A. CA 19-9 Genetic Groups Across World Ancestries\n(1000 Genomes Phase 3; N = 100,000 / group)", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8.5)

    # Panel B: Clinical misclassification when using a European-only panel
    w = 0.26
    ax2.bar(x - w, df["eur_only_panel_misclass_pct"], width=w, label="Any FUT group misclassified", color="#1e293b")
    ax2.bar(x, df["eur_only_missed_fut_high_pct"], width=w, label="True FUT-high missed", color=PALETTE["FUT-high"])
    ax2.bar(x + w, df["eur_only_missed_fut3_null_pct"], width=w, label="True FUT3-null missed", color=PALETTE["amber"])

    for idx in range(len(ancestries)):
        for offset, col in [
            (-w, "eur_only_panel_misclass_pct"),
            (0.0, "eur_only_missed_fut_high_pct"),
            (w, "eur_only_missed_fut3_null_pct"),
        ]:
            val = df.loc[idx, col]
            if val >= 2.0:
                ax2.text(x[idx] + offset, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(ancestries, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Misclassification Rate (%)", fontsize=10)
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y")
    ax2.set_title("B. Failure of Minimal European-Tag Panel (rs601338 + le²)\nin Non-European Populations", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_ancestry_fut_groups.png", bbox_inches="tight")
    plt.close(fig)


def _ellipse_points(mu_x: float, mu_y: float, sx: float, sy: float, rho: float, prob: float = 0.95):
    """Return log-space ellipse converted to linear (CEA, CA 19-9) coordinates."""
    # chi2 quantile for 2 dof: -2 ln(1 - prob)
    r = math.sqrt(-2.0 * math.log(1.0 - prob))
    cov = np.array([[sx * sx, rho * sx * sy], [rho * sx * sy, sy * sy]])
    eigvals, eigvecs = np.linalg.eigh(cov)
    theta = np.linspace(0, 2 * np.pi, 300)
    circle = np.vstack([np.cos(theta), np.sin(theta)])
    pts = (eigvecs @ np.diag(np.sqrt(eigvals) * r) @ circle)
    return np.exp(mu_x + pts[0]), np.exp(mu_y + pts[1])


def plot_fig2_joint_contours(cat: VariantCatalog) -> None:
    """Fig 2: Joint bivariate healthy (CEA, CA 19-9) 95% & 99% regions vs standard hardcoded box."""
    model = GlycoRefModel(cat)
    profiles = [
        (
            "FUT3-null (Lewis-negative)\nAverage CEA genetics",
            {"rs601338": "G/G", "rs812936": "G/G", "rs9621": "G/G"},
            PALETTE["FUT3-null"],
        ),
        (
            "Typical Reference (FUT-intermediate)\nFUT2 Se/Se + FUT3 Le/Le",
            {"rs601338": "G/G", "rs812936": "A/A", "rs9621": "G/G", "rs2519093": "C/C"},
            PALETTE["FUT-intermediate"],
        ),
        (
            "FUT-high Non-Secretor (se/se + Le/Le)\nCommon (~18% of EUR/EAS/AFR)",
            {"rs601338": "A/A", "rs812936": "A/A", "rs9621": "G/G", "rs2519093": "C/C"},
            PALETTE["amber"],
        ),
        (
            "FUT-high + CEACAM5 rs9621-A Het\nPleiotropic + Cis-pQTL (~1.1% of EUR)",
            {
                "rs601338": "A/A",
                "rs812936": "A/A",
                "rs9621": "G/A",
                "rs2519093": "C/C",
                "rs10901252": "G/C",
                "rs441810": "A/G",
            },
            PALETTE["FUT-high"],
        ),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=200)
    rho = float(cat.clinical_calibration["cea"]["residual_corr_with_ca199"])

    # Standard clinical cutoffs shaded safe box
    ax.axvspan(0.25, 3.0, ymin=0, ymax=1, color="#f1f5f9", alpha=0.35, zorder=0)
    ax.axvline(3.0, color="#0f172a", linestyle="--", linewidth=1.6, label="Standard CEA cutoff (3.0 ng/mL)")
    ax.axhline(36.0, color="#0f172a", linestyle=":", linewidth=1.6, label="Standard CA 19-9 cutoff (36 U/mL)")

    # Shade dual-alarm quadrant
    ax.fill_between([3.0, 25.0], 36.0, 200.0, color="#fee2e2", alpha=0.35, zorder=0)
    ax.text(14.0, 140.0, "DUAL FALSE-ALARM ZONE\n(CEA > 3.0 & CA 19-9 > 36)", color="#991b1b", fontsize=9, fontweight="bold", ha="center", va="center")

    for label, snps, color in profiles:
        calls = parse_manual_dict(snps, catalog=cat)
        res = model.score(calls, ancestry="EUR", smoker=False)
        mu_x = math.log(res.cea.personalized_median)
        sx = (math.log(res.cea.personalized_p99) - mu_x) / Z_99
        mu_y = math.log(res.ca199.personalized_median)
        sy = (math.log(res.ca199.personalized_p99) - mu_y) / Z_99

        x95, y95 = _ellipse_points(mu_x, mu_y, sx, sy, rho, 0.95)
        x99, y99 = _ellipse_points(mu_x, mu_y, sx, sy, rho, 0.99)
        ax.plot(x99, y99, color=color, linewidth=2.0, linestyle="-", alpha=0.85)
        ax.fill(x95, y95, color=color, alpha=0.14)
        ax.plot(x95, y95, color=color, linewidth=1.2, linestyle="--", alpha=0.65)
        ax.scatter([res.cea.personalized_median], [res.ca199.personalized_median], color=color, s=55, zorder=5, label=label)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.3, 22.0)
    ax.set_ylim(0.25, 190.0)
    ax.set_xticks([0.5, 1, 2, 3, 5, 10, 15, 20])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yticks([0.5, 1, 3, 10, 36, 90, 150])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(True, which="major")
    ax.set_xlabel("Serum CEA (ng/mL, log scale — healthy non-smokers)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Serum CA 19-9 (U/mL, log scale)", fontsize=10.5, fontweight="bold")
    ax.set_title("Healthy Joint (CEA, CA 19-9) 95% & 99% Reference Ellipses by Genotype\nShowing How Germline Genetics Push Healthy Baselines Into the Dual-Alarm Zone", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_joint_bivariate_contours.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_dual_fp_enrichment(df_rho15: pd.DataFrame, df_rho0: pd.DataFrame) -> None:
    """Fig 3: Dual false-positive rate (CEA>3 & CA19-9>36) naive vs actual vs GlycoRef personalized."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=200)
    ancestries = df_rho15["ancestry"].tolist()
    x = np.arange(len(ancestries))
    w = 0.25

    # Panel A: Population-wide dual FPR (Naive Independent vs Pleiotropic rho=0 vs rho=0.15 vs GlycoRef)
    ax1.bar(x - 1.5 * w, df_rho15["std_dual_fpr_naive_indep_pct"], width=w, label="Naive independence (P_CEA × P_CA19-9)", color="#94a3b8")
    ax1.bar(x - 0.5 * w, df_rho0["std_dual_fpr_observed_pct"], width=w, label="Observed dual FP (pure genetics, ρ=0)", color="#f59e0b")
    ax1.bar(x + 0.5 * w, df_rho15["std_dual_fpr_observed_pct"], width=w, label="Observed dual FP (genetics + ρ=0.15)", color=PALETTE["FUT-high"])
    ax1.bar(x + 1.5 * w, df_rho15["pers_dual_fpr_pct"], width=w, label="GlycoRef personalized 99th cutoff", color=PALETTE["teal"])

    for idx in range(len(ancestries)):
        v_obs = df_rho15.loc[idx, "std_dual_fpr_observed_pct"]
        v_pers = df_rho15.loc[idx, "pers_dual_fpr_pct"]
        ax1.text(x[idx] + 0.5 * w, v_obs + 0.008, f"{v_obs:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["FUT-high"])
        ax1.text(x[idx] + 1.5 * w, v_pers + 0.008, f"{v_pers:.3f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["teal"])

    ax1.set_xticks(x)
    ax1.set_xticklabels(ancestries, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Healthy Adults Flagged on BOTH Markers (%)", fontsize=9.5)
    ax1.set_ylim(0, 0.64)
    ax1.grid(axis="y")
    ax1.set_title("A. Population Dual False-Positive Rate\n(Standard Cutoffs vs. GlycoRef Personalized)", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8.2)

    # Panel B: Enrichment inside FUT-high healthy carriers
    w2 = 0.34
    ax2.bar(x - w2 / 2, df_rho15["fut_high_std_dual_fpr_pct"], width=w2, label="All healthy FUT-high carriers (se/se + Le/-)", color=PALETTE["FUT-high"])
    ax2.bar(x + w2 / 2, df_rho15["fut_high_top10_cea_dual_fpr_pct"], width=w2, label="FUT-high + top-10% CEA genetics", color="#7f1d1d")

    for idx in range(len(ancestries)):
        v1 = df_rho15.loc[idx, "fut_high_std_dual_fpr_pct"]
        v2 = df_rho15.loc[idx, "fut_high_top10_cea_dual_fpr_pct"]
        ax2.text(x[idx] - w2 / 2, v1 + 0.08, f"{v1:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax2.text(x[idx] + w2 / 2, v2 + 0.08, f"{v2:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(ancestries, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Healthy Carriers Flagged on BOTH Markers (%)", fontsize=9.5)
    ax2.set_ylim(0, 4.45)
    ax2.grid(axis="y")
    ax2.set_title("B. Dual False-Positive Rate Inside Healthy FUT-High\nSubgroups Under Standard Cutoffs (>3.0 & >36)", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_dual_false_positive_enrichment.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_pleiotropy_map(cat: VariantCatalog) -> None:
    """Fig 4: 2D pleiotropy map of audited GWAS effect sizes (CEA beta vs CA 19-9 beta)."""
    fig, ax = plt.subplots(figsize=(8.8, 6.2), dpi=200)
    ax.axhline(0, color="#94a3b8", linewidth=1.1, linestyle="--")
    ax.axvline(0, color="#94a3b8", linewidth=1.1, linestyle="--")

    pathway_colors = {
        "secretor_fucosylation": PALETTE["FUT-high"],
        "lewis_fucosylation": PALETTE["amber"],
        "ceacam_cis": PALETTE["FUT-intermediate"],
        "abo_glycosylation": PALETTE["purple"],
        "sialylation_clearance": PALETTE["teal"],
        "glycan_chain_synthesis": "#0284c7",
        "mucosal_secretion": "#16a34a",
        "other_replicated": "#64748b",
    }

    plotted_paths: set[str] = set()
    # Select representative non-redundant variants to keep plot crisp and readable
    featured = [
        ("rs601338", "FUT2 (rs601338-A, EUR/AFR)\nSame-sign pleiotropy (+/+)"),
        ("rs1047781", "FUT2 (rs1047781-T, EAS)"),
        ("rs708686", "FUT3/FUT6 (rs708686-T)\nOpposite-sign pleiotropy (+/-)"),
        ("rs9621", "CEACAM5 (rs9621-A, EUR cis)"),
        ("rs2519093", "ABO A1 (rs2519093-T)"),
        ("rs10901252", "ABO B (rs10901252-C)"),
        ("rs34262244", "B3GNT3 (rs34262244-A)"),
        ("rs11220477", "ST3GAL4 (rs11220477-T)"),
        ("rs55714927", "ASGR1 (rs55714927-T)"),
        ("rs441810", "FAM3B (rs441810-G)"),
        ("rs2837113", "B3GALT5 (rs2837113-A)"),
        ("rs7041150", "LINC01505 (rs7041150-A)"),
    ]

    offsets = {
        "rs601338": (14, 14),
        "rs1047781": (14, -14),
        "rs708686": (14, 4),
        "rs9621": (-120, 14),
        "rs2519093": (-82, 22),
        "rs10901252": (12, 16),
        "rs34262244": (12, -16),
        "rs11220477": (-110, -24),
        "rs55714927": (10, -24),
        "rs441810": (12, 34),
        "rs2837113": (-108, -42),
        "rs7041150": (-72, 46),
    }

    for rsid, label in featured:
        spec = cat.variants[rsid]
        color = pathway_colors.get(spec.pathway, "#334155")
        legend_lbl = spec.pathway.replace("_", " ").title() if spec.pathway not in plotted_paths else None
        plotted_paths.add(spec.pathway)
        ax.scatter(
            [spec.cea_beta_sd],
            [spec.ca199_beta_sd],
            s=115,
            color=color,
            edgecolors="white",
            linewidth=1.3,
            zorder=5,
            label=legend_lbl,
        )
        dx, dy = offsets.get(rsid, (8, 8))
        ax.annotate(
            label,
            xy=(spec.cea_beta_sd, spec.ca199_beta_sd),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if rsid in ("rs601338", "rs708686", "rs9621") else "normal",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8),
        )

    ax.text(0.56, 0.36, "SAME-SIGN PLEIOTROPY\n(Raises BOTH CEA & CA 19-9)", color="#be123c", fontsize=8.5, fontweight="bold", ha="center", alpha=0.85)
    ax.text(0.54, -0.44, "OPPOSITE-SIGN PLEIOTROPY\n(Raises CEA, Lowers CA 19-9)", color="#b45309", fontsize=8.5, fontweight="bold", ha="center", alpha=0.85)

    ax.set_xlim(-0.36, 0.88)
    ax.set_ylim(-0.68, 0.74)
    ax.grid(True)
    ax.set_xlabel("Serum CEA Effect Size (β in SD units per effect allele)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Serum CA 19-9 Effect Size (β in SD units per effect allele)", fontsize=10, fontweight="bold")
    ax.set_title("Shared Glycosylation & Clearance Pleiotropy Map Across CEA and CA 19-9\n(Audited Live EMBL-EBI GWAS Catalog Effect Sizes)", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_pleiotropy_pathway_map.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    cat = VariantCatalog.load()

    print("Running primary 500,000-person simulation (rho_resid = 0.15)...")
    rows_rho15 = simulate_all_ancestries(n_per_ancestry=100_000, residual_corr=0.15, seed=20261126, catalog=cat)
    print("Running pure-genetics sensitivity simulation (rho_resid = 0.00)...")
    rows_rho0 = simulate_all_ancestries(n_per_ancestry=100_000, residual_corr=0.00, seed=20261126, catalog=cat)

    df15 = pd.DataFrame(rows_rho15)
    df0 = pd.DataFrame(rows_rho0)

    (OUT_DIR / "simulation_5ancestry_rho015.json").write_text(json.dumps(rows_rho15, indent=2), encoding="utf-8")
    (OUT_DIR / "simulation_5ancestry_rho000.json").write_text(json.dumps(rows_rho0, indent=2), encoding="utf-8")
    df15.to_csv(OUT_DIR / "simulation_5ancestry_rho015.csv", index=False)
    df0.to_csv(OUT_DIR / "simulation_5ancestry_rho000.csv", index=False)

    print("\n=== PRIMARY 5-ANCESTRY RESULTS (N=100,000 per ancestry, rho_resid=0.15) ===")
    cols = [
        "ancestry",
        "pct_fut3_null",
        "pct_fut_high",
        "eur_only_panel_misclass_pct",
        "std_fpr_cea_pct",
        "std_fpr_ca199_pct",
        "std_dual_fpr_naive_indep_pct",
        "std_dual_fpr_observed_pct",
        "std_dual_fpr_pleiotropy_ratio",
        "fut_high_std_dual_fpr_pct",
        "fut_high_top10_cea_dual_fpr_pct",
        "pers_dual_fpr_pct",
        "dual_fpr_reduction_pct",
    ]
    print(df15[cols].to_string(index=False))

    print("\n=== PURE-GENETICS SENSITIVITY (rho_resid=0.00 — ZERO residual correlation) ===")
    print(
        df0[
            [
                "ancestry",
                "std_dual_fpr_naive_indep_pct",
                "std_dual_fpr_observed_pct",
                "std_dual_fpr_pleiotropy_ratio",
                "fut_high_std_dual_fpr_pct",
                "fut_high_dual_vs_naive_ratio",
            ]
        ].to_string(index=False)
    )

    print("\nGenerating publication figures in", FIG_DIR)
    plot_fig1_ancestry_equity(df15)
    plot_fig2_joint_contours(cat)
    plot_fig3_dual_fp_enrichment(df15, df0)
    plot_fig4_pleiotropy_map(cat)
    print("Done! All 4 figures and summary tables generated.")


if __name__ == "__main__":
    main()
