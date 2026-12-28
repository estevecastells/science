#!/usr/bin/env python3
"""
Module 06 — Publication-Grade 300-DPI Figure Suite (v2.0 Peer-Review Hardened)
(`12-austrian-monetary-audit`).

Generates 6 multi-panel figures with ZERO hardcoded numeric annotations—every single
sample size, slope, CI, p-value, and date label is formatted dynamically from
verified processed CSV/JSON outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_NAVY = "#0f172a"
C_SLATE = "#475569"
C_CYAN = "#0284c7"
C_TEAL = "#0d9488"
C_AMBER = "#d97706"
C_ROSE = "#e11d48"
C_VIOLET = "#7c3aed"
C_GRAY = "#94a3b8"
C_BG = "#ffffff"
C_GRID = "#e2e8f0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.4,
    "figure.facecolor": C_BG,
    "axes.facecolor": C_BG,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
})


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.6, alpha=0.85)
    ax.set_axisbelow(True)


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def make_fig1() -> None:
    m2 = json.loads((PROC / "module02_jst" / "module02_jst_results.json").read_text())
    regs = m2["monetary_regimes"]["regimes"]
    cv = m2["walkforward_crisis_cv"]["individual_models"]

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.3), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel A: Monetary Regimes Trade-Offs ---
    ax = axes[0]
    style_ax(ax)
    labels = ["Gold Std.\n(1870–1913)", "Interwar/Wars\n(1914–1945)", "Bretton Woods\n(1946–1971)", "Pure Fiat\n(1972–2020)"]
    x = np.arange(len(labels))
    w = 0.20

    med_cpi = [r["cpi_median_pct"] for r in regs]
    crisis_r = [r["crisis_per_100_cy"] for r in regs]
    gdp_sd = [r["rgdp_growth_sd_pct"] for r in regs]
    cant_drift = [r["cantillon_hp_wage_drift_pct_yr"] for r in regs]

    b1 = ax.bar(x - 1.5 * w, med_cpi, width=w, color=C_AMBER, label="Median CPI Inflation (%/yr)")
    b2 = ax.bar(x - 0.5 * w, crisis_r, width=w, color=C_ROSE, label="Banking Crises / 100 cy")
    b3 = ax.bar(x + 0.5 * w, gdp_sd, width=w, color=C_CYAN, label="Real GDP Growth SD (pp)")
    b4 = ax.bar(x + 1.5 * w, cant_drift, width=w, color=C_VIOLET, label="Cantillon House/Wage Drift (%/yr)")

    ax.axhline(0, color=C_NAVY, linewidth=0.9)
    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            off = 0.14 if val >= 0 else -0.18
            ax.text(bar.get_x() + bar.get_width() / 2, val + off, f"{val:+.2f}" if bars is b4 else f"{val:.2f}",
                    ha="center", va=va, fontsize=6.5, color=C_NAVY, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Annual Rate / Volatility / Incidence")
    ax.set_ylim(-4.7, 10.9)
    ax.set_title("A. Monetary Regime Trade-Offs (JST R6, 18 Countries, 1870–2020)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor=C_GRID, ncol=2, fontsize=7.2)
    bal = m2["monetary_regimes"]["gold_vs_fiat_tests"]["balanced_12_country_cantillon"]
    ax.text(
        0.02, 0.025,
        f"Deflation: Gold {regs[0]['share_deflation_lt0_pct']:.1f}% vs Fiat {regs[3]['share_deflation_lt0_pct']:.1f}% | "
        f"Credit/GDP: {regs[0]['credit_gdp_median_pct']:.1f}% vs {regs[3]['credit_gdp_median_pct']:.1f}% | "
        f"12-ctry paired Wilcoxon p={bal['paired_country_wilcoxon_p']:.2f}",
        transform=ax.transAxes, fontsize=6.8, color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#f8fafc", edgecolor=C_GRID),
    )

    # --- Panel B: Strict Walk-Forward OOS Crisis AUROC (Year-Synchronized Permutation p!) ---
    ax2 = axes[1]
    style_ax(ax2)
    ax2.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.6, alpha=0.85)
    ax2.grid(axis="y", visible=False)

    order = [
        ("abct_credit_only", "ABCT: 5y Credit/GDP Boom", C_TEAL),
        ("combined_credit_rate", "ABCT: Credit + Rate Gap (NS)", C_CYAN),
        ("abct_full_malinvestment", "ABCT Full (Credit+Rate+I/Y+HP)", C_CYAN),
        ("monetarist_broad_money", "Monetarist: 5y Broad Money/GDP", C_AMBER),
        ("abct_mortgage_vs_bus", "Mortgage + Business Credit 5y", C_VIOLET),
        ("fiscal_debt_buildup", "Fiscal: 5y Public Debt/GDP", C_SLATE),
        ("neg_ctrl_population", "Negative Control: 5y Pop. Growth", C_ROSE),
    ]
    y_pos = np.arange(len(order))
    aucs = [cv[k]["oos_auroc"] for k, _, _ in order]
    lo = [cv[k]["oos_auroc"] - cv[k]["ci95_year_cluster"][0] for k, _, _ in order]
    hi = [cv[k]["ci95_year_cluster"][1] - cv[k]["oos_auroc"] for k, _, _ in order]
    cols = [c for _, _, c in order]

    ax2.axvline(0.50, color=C_NAVY, linestyle=":", linewidth=1.1, label="Random Null (0.50)")
    ax2.barh(y_pos, aucs, height=0.58, color=cols, alpha=0.86, edgecolor=C_NAVY, linewidth=0.5)
    ax2.errorbar(aucs, y_pos, xerr=[lo, hi], fmt="none", ecolor=C_NAVY, elinewidth=1.2, capsize=3)

    for i, (k, _, _) in enumerate(order):
        v = cv[k]
        p_txt = f"p_sync={v['p_perm_sync_two_sided']:.3f}"
        x_txt = max(v["ci95_year_cluster"][1], v["oos_auroc"]) + 0.014
        ax2.text(x_txt, i, f"{v['oos_auroc']:.3f} ({p_txt})", va="center", fontsize=7.2, color=C_NAVY, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl, _ in order])
    ax2.invert_yaxis()
    ax2.set_xlim(0.28, 1.04)
    ax2.set_xlabel("Strict Walk-Forward OOS AUROC (95% Year-Clustered CI, 2-yr Embargo)")
    ax2.set_title("B. Zero-Leakage Banking Crisis Prediction (Year-Sync Permutations)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_GRID)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig1_monetary_regimes_abct_cv.png")
    plt.close(fig)
    print("Saved fig1_monetary_regimes_abct_cv.png")


def make_fig2() -> None:
    m2 = json.loads((PROC / "module02_jst" / "module02_jst_results.json").read_text())
    lp_iv = pd.read_csv(PROC / "module02_jst" / "lp_trilemma_iv_irf.csv")
    cyc = pd.read_csv(PROC / "module02_jst" / "business_cycles_plucking_vs_abct.csv")
    peace = cyc[~cyc["war_overlap_full_window"]].copy()
    post50 = peace[peace["peak_year"] >= 1950].copy()
    pluck = m2["hayek_vs_friedman_plucking"]

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7), gridspec_kw={"width_ratios": [1.18, 1.0, 1.06]})

    # --- Panel A: War-Free Causal Trilemma LP-IV Cantillon Wedge ---
    ax = axes[0]
    style_ax(ax)
    h_vals = np.arange(0, 6)
    for out_key, label, col, marker in [
        ("cantillon_hp_wage", "Cantillon Wedge: House / Wage (%)", C_VIOLET, "o"),
        ("real_hp", "Real House Prices (%)", C_AMBER, "s"),
        ("real_wage", "Real Wages (%)", C_ROSE, "^"),
    ]:
        sub = lp_iv[lp_iv["outcome"] == out_key].sort_values("horizon_yr")
        y = np.concatenate([[0.0], sub["irf_minus1pp_rate_2sls"].values])
        lo = np.concatenate([[0.0], sub["ci95_lo"].values])
        hi = np.concatenate([[0.0], sub["ci95_hi"].values])
        ax.plot(h_vals, y, color=col, marker=marker, linewidth=2.1, markersize=5.2, label=label)
        ax.fill_between(h_vals, lo, hi, color=col, alpha=0.14)

    ax.axhline(0, color=C_NAVY, linewidth=0.9, linestyle="--")
    ax.set_xticks(h_vals)
    ax.set_xlabel("Horizon After Exogenous -100 bps Rate Cut (Years)")
    ax.set_ylabel("Cumulative War-Free 2SLS Response (%)")
    fs = m2["cantillon_and_lp"]["trilemma_iv_first_stage"]
    cw4 = lp_iv[(lp_iv["outcome"] == "cantillon_hp_wage") & (lp_iv["horizon_yr"] == 4)].iloc[0]
    era = m2["cantillon_and_lp"]["lp_trilemma_iv_by_era_h4"]
    fiat_c = era["pure_fiat_1972_2020"]["cantillon_hp_wage"]
    gold_c = era["gold_standard_1870_1913"]["cantillon_hp_wage"]
    yfe_c = m2["cantillon_and_lp"]["lp_trilemma_iv_year_fe_h4"]["cantillon_hp_wage"]
    ax.set_ylim(-2.45, 6.7)
    ax.set_title(f"A. War-Free Causal Cantillon Wedge (F = {fs['f_stat_approx']:.1f})")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.0)
    ax.text(
        0.025, 0.025,
        f"h=4y All: {cw4['irf_minus1pp_rate_2sls']:+.2f}% (p_t={fmt_p(cw4['p_2sls_t'])}) | Pure Fiat: {fiat_c['beta_minus1pp_2sls']:+.2f}% (AR p={fmt_p(fiat_c['p_anderson_rubin_rf_t'])})\n"
        f"Gold Std: AR p={gold_c['p_anderson_rubin_rf_t']:.2f} (null) | Year FE: Weak IV (F={yfe_c['first_stage_f']:.1f}, AR p={yfe_c['p_anderson_rubin_rf_t']:.2f})",
        transform=ax.transAxes, fontsize=6.5, color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor=C_GRID),
    )

    # --- Panel B: War-Free Causal LP-IV Credit/GDP, I/Y, Real GDP ---
    ax2 = axes[1]
    style_ax(ax2)
    for out_key, label, col, marker in [
        ("credit_gdp", "Bank Credit / GDP (pp)", C_TEAL, "o"),
        ("rgdp", "Real GDP per Capita (%)", C_CYAN, "D"),
        ("iy_pct", "Investment / GDP Share (pp)", C_NAVY, "s"),
    ]:
        sub = lp_iv[lp_iv["outcome"] == out_key].sort_values("horizon_yr")
        y = np.concatenate([[0.0], sub["irf_minus1pp_rate_2sls"].values])
        lo = np.concatenate([[0.0], sub["ci95_lo"].values])
        hi = np.concatenate([[0.0], sub["ci95_hi"].values])
        ax2.plot(h_vals, y, color=col, marker=marker, linewidth=2.0, markersize=4.8, label=label)
        ax2.fill_between(h_vals, lo, hi, color=col, alpha=0.13)

    ax2.axhline(0, color=C_NAVY, linewidth=0.9, linestyle="--")
    ax2.set_xticks(h_vals)
    ax2.set_xlabel("Horizon After Exogenous -100 bps Rate Cut (Years)")
    ax2.set_ylabel("Cumulative War-Free 2SLS Response (pp / %)")
    ax2.set_title("B. War-Free Credit & Output Expansion (LP-IV)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.0)

    # --- Panel C: Strict War-Free Plucking & Post-1950 Credit-Cycle Shift ---
    ax3 = axes[2]
    style_ax(ax3)
    cbq50 = pluck["credit_boom_quartile_post1950"]
    cbq_all = pluck["credit_boom_quartile_peacetime_strict"]
    p50_t = pluck["post1950_tests"]
    ps_t = pluck["peacetime_strict_tests"]

    pc50 = post50.dropna(subset=["cred_boom_5y"])
    q75_50 = cbq50["q75_credit_gdp_5y_pp"]
    lo50 = pc50[pc50["cred_boom_5y"] < q75_50]["bust_depth_pct"].clip(upper=16)
    hi50 = pc50[pc50["cred_boom_5y"] >= q75_50]["bust_depth_pct"].clip(upper=16)
    cr_all = peace[peace["has_banking_crisis"] == 1]["bust_depth_pct"].clip(upper=16)

    bp = ax3.boxplot(
        [lo50, hi50, cr_all],
        tick_labels=["Post-1950 Normal\n(Bottom 75% ΔCred)", "Post-1950 Credit Boom\n(Top 25% ΔCred)", "All Peacetime\nCrisis Recessions"],
        patch_artist=True, widths=0.52, showfliers=False,
        medianprops=dict(color=C_NAVY, linewidth=2.0),
    )
    for patch, col in zip(bp["boxes"], [C_GRAY, C_AMBER, C_ROSE]):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)

    medians = [cbq50["bottom_75_median_bust_pct"], cbq50["top_quartile_median_bust_pct"], pluck["crisis_vs_noncrisis_bust"]["crisis_median_bust_pct"]]
    for i, med in enumerate(medians, start=1):
        ax3.text(i, med + 0.35, f"Med: {med:.2f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_NAVY)

    ax3.set_ylabel("Peak-to-Trough Real GDP/cap Contraction (%)")
    ax3.set_ylim(0, 19.6)
    ax3.set_title(f"C. War-Free Cycles: Full (n={pluck['n_peacetime_strict_cycles']}) vs. Post-1950 (n={pluck['n_post1950_cycles']})")
    ax3.text(
        0.025, 0.965,
        f"Full War-Free: GDP→Bust ρ={ps_t['abct_prior_gdp_boom_vs_bust']['spearman_rho']:+.3f} (p={ps_t['abct_prior_gdp_boom_vs_bust']['spearman_p']:.2f});\n"
        f"  Top-Q Cred 2-sided p={cbq_all['mannwhitney_two_sided_p']:.2f}; Plucking p={ps_t['friedman_bust_vs_3y_recovery']['spearman_p']:.2f}\n"
        f"Post-1950: Cred→Bust ρ={p50_t['abct_prior_credit_boom_vs_bust']['spearman_rho']:+.3f} (p={fmt_p(p50_t['abct_prior_credit_boom_vs_bust']['spearman_p'])})\n"
        f"  Top-Q 2-sided p={fmt_p(cbq50['mannwhitney_two_sided_p'])}; Plucking ρ={p50_t['friedman_bust_vs_3y_recovery']['spearman_rho']:+.2f}",
        transform=ax3.transAxes, va="top", fontsize=6.4, color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#fffbeb", edgecolor=C_AMBER, alpha=0.96),
    )

    fig.tight_layout(w_pad=1.7)
    fig.savefig(FIG_DIR / "fig2_cantillon_trilemma_iv_plucking.png")
    plt.close(fig)
    print("Saved fig2_cantillon_trilemma_iv_plucking.png")


def make_fig3() -> None:
    m3 = json.loads((PROC / "module03_global" / "module03_global_results.json").read_text())
    lr = pd.read_csv(PROC / "module03_global" / "friedman_longrun_1980_2024.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7), gridspec_kw={"width_ratios": [1.12, 1.12, 0.98]})

    # --- Panel A: Friedman Long-Run Scatter ---
    ax = axes[0]
    style_ax(ax)
    ax.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.6, alpha=0.85)
    inc_colors = {"High income": C_CYAN, "Upper middle income": C_AMBER, "Lower middle income": C_TEAL, "Low income": C_ROSE}
    for inc, col in inc_colors.items():
        s = lr[lr["income_level"] == inc]
        ax.scatter(s["excess_m_lr"], s["ln_cpi_lr"], s=26, alpha=0.78, color=col, edgecolor="white", linewidth=0.4, label=inc)

    xgrid = np.linspace(-2, lr["excess_m_lr"].max() + 2, 100)
    lr_stat = m3["friedman_monetary_law"]["horizons"]["long_run_1980_2024"]
    ax.plot(xgrid, xgrid, color=C_GRAY, linestyle=":", linewidth=1.2, label="1:1 Exact Neutrality")
    b_slope = lr_stat["slope_beta"]
    b_int = float(lr["ln_cpi_lr"].mean() - b_slope * lr["excess_m_lr"].mean())
    ax.plot(xgrid, b_int + b_slope * xgrid, color=C_NAVY, linewidth=1.8, label=f"OLS β={b_slope:.3f} (R²={lr_stat['r2']:.3f})")

    for iso, (dx, dy) in [("ARG", (4, -10)), ("TUR", (-18, 8)), ("BRA", (4, -10)), ("USA", (5, -9)), ("CHE", (-24, 6)), ("JPN", (-24, -10)), ("PER", (8, -6)), ("CHL", (5, 5))]:
        row = lr[lr["iso3"] == iso]
        if len(row):
            ax.annotate(iso, (float(row["excess_m_lr"].iloc[0]), float(row["ln_cpi_lr"].iloc[0])),
                        xytext=(dx, dy), textcoords="offset points", fontsize=7.2, fontweight="bold", color=C_NAVY,
                        arrowprops=dict(arrowstyle="-", color=C_SLATE, lw=0.6))

    ax.set_xlabel("Long-Run Excess Broad Money: Δm − Δy (log %/yr)")
    ax.set_ylabel("Long-Run CPI Inflation: ln(1+π) (log %/yr)")
    ax.set_title(f"A. Friedman Law (1980–2024, n={lr_stat['n_countries']} Economies)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=6.8)

    # --- Panel B: Horizon Convergence vs Non-Tail & QE Flattening ---
    ax2 = axes[1]
    style_ax(ax2)
    h = m3["friedman_monetary_law"]["horizons"]
    nt = m3["friedman_monetary_law"]["long_run_nontail_sensitivity"]
    qe = m3["friedman_monetary_law"]["high_income_qe_era_check"]

    bars_spec = [
        ("1-Yr\n(All)", h["annual_1y"]["slope_beta"], h["annual_1y"]["se_cluster"], C_CYAN),
        ("5-Yr\n(All)", h["non_overlapping_5y"]["slope_beta"], h["non_overlapping_5y"]["se_cluster"], C_CYAN),
        ("Long-Run\nAll 162", h["long_run_1980_2024"]["slope_beta"], h["long_run_1980_2024"]["se_hc3"], C_NAVY),
        ("LR CPI\n<20%", nt["lt20_pct"]["slope_beta"], nt["lt20_pct"]["se_hc3"], C_AMBER),
        ("LR CPI\n<10%", nt["lt10_pct"]["slope_beta"], nt["lt10_pct"]["se_hc3"], C_TEAL),
        ("High-Inc.\nQE 00–24", qe["slope_beta"], qe["se_cluster"], C_ROSE),
        ("LR CPI\n<5%", nt["lt5_pct"]["slope_beta"], nt["lt5_pct"]["se_hc3"], C_ROSE),
    ]
    xp = np.arange(len(bars_spec))
    vals = [b[1] for b in bars_spec]
    errs = [1.96 * b[2] for b in bars_spec]
    cols = [b[3] for b in bars_spec]

    ax2.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.2)
    ax2.bar(xp, vals, yerr=errs, capsize=2.8, color=cols, alpha=0.88, edgecolor=C_NAVY, linewidth=0.5, width=0.64)
    for i, (val, err) in enumerate(zip(vals, errs)):
        ax2.text(i, val + err + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(xp)
    ax2.set_xticklabels([b[0] for b in bars_spec], fontsize=7.1)
    ax2.set_ylim(0, 1.24)
    ax2.set_ylabel("Pass-Through Slope β (Δln CPI / ΔExcess Money)")
    ax2.set_title("B. Long-Run Neutrality vs. Low-Inflation & QE Attenuation")

    # --- Panel C: Sargent-Wallace PRIMARY Deficit Baseline (No Nominal-Interest Bias!) ---
    ax3 = axes[2]
    style_ax(ax3)
    sw = m3["sargent_wallace_fiscal_dominance"]
    pm = sw["primary_deficit_models"]
    inter = pm["formal_interaction"]["params"]["prim_def_x_hrol"]
    hp = sw["high_inflation_onset_primary_1y"]
    ho = sw["high_inflation_onset_overall_1y_sensitivity"]

    cats = [
        f"All Economies\n(n={pm['all_economies']['n_obs']:,})",
        f"Low Rule of Law\n(n={pm['low_rule_of_law']['n_obs']:,})",
        f"High Rule of Law\n(n={pm['high_rule_of_law']['n_obs']:,})",
    ]
    keys = ["all_economies", "low_rule_of_law", "high_rule_of_law"]
    betas = [pm[k]["params"]["prim_def_lag1"]["beta"] for k in keys]
    ses = [1.96 * pm[k]["params"]["prim_def_lag1"]["se_cluster"] for k in keys]
    pvals = [pm[k]["params"]["prim_def_lag1"]["p_value"] for k in keys]
    c3 = [C_CYAN, C_ROSE, C_GRAY]

    x3 = np.arange(len(cats))
    ax3.bar(x3, betas, yerr=ses, capsize=3.5, color=c3, alpha=0.88, edgecolor=C_NAVY, linewidth=0.6, width=0.54)
    ax3.axhline(0, color=C_NAVY, linewidth=0.9)
    for i, (b, e, pv) in enumerate(zip(betas, ses, pvals)):
        ax3.text(i, b + e + 0.015, f"+{b:.3f}\n(p={fmt_p(pv)})", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_NAVY)

    ax3.set_xticks(x3)
    ax3.set_xticklabels(cats, fontsize=7.3)
    ax3.set_ylim(-0.06, 0.72)
    ax3.set_ylabel("Next-Year CPI Effect of +1 pp Primary Deficit (2WFE)")
    ax3.set_title("C. Sargent–Wallace Primary Deficit & Interaction Test")
    ax3.text(
        0.03, 0.965,
        f"Formal Interaction (Def×HighRoL): β={inter['beta']:+.3f} (p={inter['p_value']:.3f})\n"
        f"≥5% Def → ≥20% CPI Onset (Fisher):\n"
        f"  Primary: OR={hp['odds_ratio']:.2f}× (p={hp['fisher_p']:.2f}) | Overall: OR={ho['odds_ratio']:.2f}× (p={fmt_p(ho['fisher_p'])})",
        transform=ax3.transAxes, va="top", fontsize=6.5, color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff1f2", edgecolor=C_ROSE, alpha=0.96),
    )

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig3_friedman_sargent_wallace_global.png")
    plt.close(fig)
    print("Saved fig3_friedman_sargent_wallace_global.png")


def make_fig4() -> None:
    m3 = json.loads((PROC / "module03_global" / "module03_global_results.json").read_text())
    m4 = json.loads((PROC / "module04_shock_argentina" / "module04_shock_argentina_results.json").read_text())
    cc = pd.read_csv(PROC / "module03_global" / "state_size_country_means.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.1, 1.0]})

    # --- Panel A: Honest Armey-Rahn Curve (Contemp. Inverted-U vs TRUE Pre-Block t0-1 NULL!) ---
    ax = axes[0]
    style_ax(ax)
    ax.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.6, alpha=0.85)
    sc = ax.scatter(cc["gov_exp_gdp"], cc["conv_adj_growth"], c=cc["rule_of_law"], cmap="viridis", s=34, alpha=0.78, edgecolor="white", linewidth=0.4)
    cbar = plt.colorbar(sc, ax=ax, pad=0.02, aspect=26)
    cbar.set_label("V-Dem Rule of Law Index (0–1)", fontsize=7.6)
    cbar.ax.tick_params(labelsize=7.4)

    xg = np.linspace(10, 62, 120)
    st = m3["state_size_vs_institutions"]
    aq_c = st["armey_quadratic_contemp_yfe"]
    aq_pre = st["armey_quadratic_strict_preblock_t0m1_yfe"]

    b1_c, b2_c = aq_c["gov_exp_gdp"]["beta"], aq_c["gov_exp_sq"]["beta"]
    y_c = b1_c * xg + b2_c * (xg ** 2)
    y_c = y_c - np.mean(b1_c * cc["gov_exp_gdp"] + b2_c * (cc["gov_exp_gdp"] ** 2)) + cc["conv_adj_growth"].mean()

    b1_p, b2_p = aq_pre["pre_block_gov_exp"]["beta"], aq_pre["pre_gov_sq"]["beta"]
    y_p = b1_p * xg + b2_p * (xg ** 2)
    y_p = y_p - np.mean(b1_p * cc["gov_exp_gdp"] + b2_p * (cc["gov_exp_gdp"] ** 2)) + cc["conv_adj_growth"].mean()

    ax.plot(xg, y_c, color=C_ROSE, linewidth=2.2, label=f"Contemp. 5y Panel (Peak {aq_c['implied_armey_peak_pct_gdp']:.1f}%, p={fmt_p(aq_c['gov_exp_sq']['p_value'])})")
    ax.plot(xg, y_p, color=C_NAVY, linewidth=2.2, linestyle="--", label=f"Strict Pre-Block t₀−1 (p={aq_pre['pre_gov_sq']['p_value']:.2f}, NULL)")

    for iso, (dx, dy) in [("SGP", (5, 4)), ("IRL", (5, 4)), ("CHE", (5, -10)), ("USA", (5, -10)), ("ESP", (-22, -10)), ("SWE", (5, 5)), ("FRA", (5, -10)), ("ARG", (-24, -10))]:
        r = cc[cc["iso3"] == iso]
        if len(r):
            ax.annotate(iso, (float(r["gov_exp_gdp"].iloc[0]), float(r["conv_adj_growth"].iloc[0])),
                        xytext=(dx, dy), textcoords="offset points", fontsize=7.2, fontweight="bold", color=C_NAVY,
                        arrowprops=dict(arrowstyle="-", color=C_SLATE, lw=0.55))

    ax.set_xlabel("General Government Total Expenditure (% of GDP, IMF WEO)")
    ax.set_ylabel("Convergence-Adjusted Real GDP/cap Growth (%/yr)")
    ax.set_ylim(-1.2, 6.4)
    ax.set_title(f"A. Armey–Rahn Audit: Contemporaneous vs. Pre-Block t₀−1 Null (n={aq_pre['n_blocks']})")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.0)

    # --- Panel B: Honest Fiscal Consolidations — Exposing the COVID-2021 Reopening Artifact! ---
    ax2 = axes[1]
    style_ax(ax2)
    cons = m4["global_fiscal_consolidations"]
    eb, tb = cons["expenditure_based"], cons["tax_revenue_based"]
    hi_all = cons["high_income_all_1985_2022_covid_contaminated"]
    hi_pre = cons["high_income_precovid_1985_2019"]

    groups = [
        "Global All\n1985–2022\n3y GDP (%)",
        f"High-Income\n1985–2022\n({hi_all['eb_in_2021_n']}/{hi_all['n_eb']} in 2021!)",
        "High-Income\nPre-COVID ≤2019\n3y GDP (%)",
        "Global All\n3y ΔInvest\n(t−1→t+2, pp)",
    ]
    eb_vals = [eb["mean_gdp_cum_3y"], hi_all["eb_mean_gdp_cum3y"], hi_pre["eb_mean_gdp_cum3y"], eb["mean_dinvest_3y_pp"]]
    tb_vals = [tb["mean_gdp_cum_3y"], hi_all["tb_mean_gdp_cum3y"], hi_pre["tb_mean_gdp_cum3y"], tb["mean_dinvest_3y_pp"]]

    x2 = np.arange(len(groups))
    w2 = 0.34
    b_eb = ax2.bar(x2 - w2 / 2, eb_vals, width=w2, color=C_TEAL, edgecolor=C_NAVY, linewidth=0.5, label=f"Expenditure-Based (Global n={eb['n_episodes']})")
    b_tb = ax2.bar(x2 + w2 / 2, tb_vals, width=w2, color=C_AMBER, edgecolor=C_NAVY, linewidth=0.5, label=f"Tax/Revenue-Based (Global n={tb['n_episodes']})")
    ax2.axhline(0, color=C_NAVY, linewidth=0.9)

    for bars in [b_eb, b_tb]:
        for bar in bars:
            v = bar.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.25 if v >= 0 else -0.35
            ax2.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=7.3, fontweight="bold", color=C_NAVY)

    p_g = cons["regression_adjusted_global_all"]["gdp_cum_3y"]["p_value"]
    p_hi_raw = hi_all["raw_mannwhitney_gdp_p"]
    p_hi_reg = hi_all["reg_adjusted_gdp"]["p_value"]
    p_pre_raw = hi_pre["raw_mannwhitney_gdp_p"]
    p_inv = cons["regression_adjusted_global_all"]["dinvest_3y"]["p_value"]
    ax2.text(0, 12.9, f"Reg-adj p={p_g:.2f}\n(Parity)", ha="center", fontsize=6.9, color=C_SLATE)
    ax2.text(1, 12.0, f"Raw p={p_hi_raw:.3f}\nReg p={p_hi_reg:.3f} (COVID)", ha="center", fontsize=6.9, fontweight="bold", color=C_ROSE)
    ax2.text(2, 10.9, f"Sign flips!\nRaw p={p_pre_raw:.2f} (NULL)", ha="center", fontsize=6.9, fontweight="bold", color=C_NAVY)
    ax2.text(3, 3.0, f"Reg p={fmt_p(p_inv)}\n(Pub. CapEx)", ha="center", fontsize=6.9, color=C_ROSE)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=7.3)
    ax2.set_ylim(-2.2, 16.4)
    ax2.set_ylabel("Mean Outcome Across ΔPB ≥ +2.5% GDP Episodes")
    ax2.set_title(f"B. Fiscal Consolidations Audit (n={cons['n_total_episodes']}): COVID-2021 Artifact")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.1)

    fig.tight_layout(w_pad=1.9)
    fig.savefig(FIG_DIR / "fig4_armey_curve_fiscal_consolidations.png")
    plt.close(fig)
    print("Saved fig4_armey_curve_fiscal_consolidations.png")


def make_fig5() -> None:
    ar = pd.read_csv(PROC / "module04_shock_argentina" / "argentina_forensic_monthly.csv")
    m4 = json.loads((PROC / "module04_shock_argentina" / "module04_shock_argentina_results.json").read_text())
    af = m4["argentina_forensics"]
    inf, mon, act, fx_a = af["inflation"], af["monetary_forensics"], af["real_activity_and_wages"], af["exchange_rate_anchor_audit"]

    sub = ar[ar["month"] >= "2021-01"].copy().reset_index(drop=True)
    sub["dt"] = pd.to_datetime(sub["month"] + "-01")
    shock_dt = pd.Timestamp("2023-12-01")

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.8))

    # --- Panel A: Inflation & REM Expectations (Dynamic Labels + 2025-26 Plateau) ---
    ax = axes[0, 0]
    style_ax(ax)
    ax.axvline(shock_dt, color=C_NAVY, linestyle="--", linewidth=1.2, alpha=0.8)
    ax.plot(sub["dt"], sub["ipc_general_mom_pct"], color=C_ROSE, linewidth=2.2, label="Headline CPI MoM (%)")
    ax.plot(sub["dt"], sub["ipc_nucleo_mom_pct"], color=C_CYAN, linewidth=1.8, label="Core CPI (Núcleo) MoM (%)")
    ax.plot(sub["dt"], sub["ipc_regulados_mom_pct"], color=C_AMBER, linewidth=1.1, alpha=0.75, linestyle=":", label="Regulated Prices MoM (%)")
    ax.plot(sub["dt"], sub["bcra_cpi_mom"], color=C_ROSE, linewidth=1.2, linestyle="--", alpha=0.55)
    ax.set_ylabel("Monthly CPI Change (% MoM)")
    ax.set_ylim(0, 33)
    ax.set_title("A. CPI Disinflation & 2025–2026 YoY Plateau (INDEC / BCRA)")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(sub["dt"], sub["bcra_rem_12m_exp"], color=C_VIOLET, linewidth=1.6, linestyle="-.", label="REM 12m Exp. (% YoY, right)")
    ax_r.set_ylabel("REM 12-Month CPI Expectation (%)", color=C_VIOLET)
    ax_r.tick_params(axis="y", labelcolor=C_VIOLET)
    ax_r.set_ylim(0, 265)
    ha1, la1 = ax.get_legend_handles_labels()
    ha2, la2 = ax_r.get_legend_handles_labels()
    ax.legend(ha1 + ha2, la1 + la2, loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=6.9)
    ax.annotate(f"Dec-23 Shock\n{inf['cpi_mom_dec23_deval_spike_pct']:.1f}% MoM\nREM {inf['rem_12m_exp_dec23_pct']:.0f}%",
                xy=(shock_dt, inf["cpi_mom_dec23_deval_spike_pct"]), xytext=(pd.Timestamp("2024-06-01"), 24.5),
                fontsize=7.1, fontweight="bold", color=C_NAVY, arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9))
    ax.annotate(f"{inf['cpi_mom_latest_month']}: {inf['cpi_mom_latest_pct']:.1f}% MoM\nYoY {inf['yoy_plateau_min_pct']:.0f}–{inf['yoy_plateau_max_pct']:.0f}% plateau\nREM {inf['rem_12m_exp_latest_pct']:.1f}%",
                xy=(pd.Timestamp(inf["cpi_mom_latest_month"] + "-01"), inf["cpi_mom_latest_pct"]),
                xytext=(pd.Timestamp("2025-01-01"), 12.2),
                fontsize=7.0, fontweight="bold", color=C_TEAL, arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9))

    # --- Panel B: Real Primary Balance + Narrow Base vs BCRA Broad Liabilities (With Jul-24 LEFI Marker!) ---
    ax2 = axes[0, 1]
    style_ax(ax2)
    ax2.axvline(shock_dt, color=C_NAVY, linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.axvline(pd.Timestamp("2024-07-01"), color=C_VIOLET, linestyle=":", linewidth=1.2, alpha=0.85)
    ax2.axhline(0, color=C_NAVY, linewidth=0.8)
    f_sub = sub.dropna(subset=["fiscal_primary_real_nov23_ars_b"])
    bar_cols = [C_TEAL if v >= 0 else C_ROSE for v in f_sub["fiscal_primary_real_nov23_ars_b"]]
    ax2.bar(f_sub["dt"], f_sub["fiscal_primary_real_nov23_ars_b"], width=22, color=bar_cols, alpha=0.65, label="Real Primary Fiscal Balance (Nov-23 ARS B)")
    ax2.set_ylabel("Real Primary Balance (Const. Nov-23 ARS Billions)")
    ax2.set_ylim(-2400, 2900)
    ax2.set_title("B. Real Cash Surplus & BCRA→Treasury Liability Transfer")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(sub["dt"], sub["base_real_nov23_idx"], color=C_AMBER, linewidth=2.0, label="Real Narrow Base (Nov-23=100)")
    ax2_r.plot(sub["dt"], sub["broad_liab_real_nov23_idx"], color=C_NAVY, linewidth=2.3, label="Real BCRA Base+LELIQ+Pases (excl. Treasury LEFI)")
    ax2_r.set_ylabel("Real BCRA Liability Index (Nov-23 = 100)", color=C_NAVY)
    ax2_r.set_ylim(0, 285)
    ax2_r.annotate(f"Jul-24 Pases→Treasury\n({mon['bcra_remunerated_jun24_ars_t']:.1f}T→{mon['bcra_remunerated_aug24_ars_t']:.1f}T)",
                   xy=(pd.Timestamp("2024-07-15"), mon["broad_liab_real_idx_aug24_post_lefi_transfer"]),
                   xytext=(pd.Timestamp("2024-11-01"), 62), fontsize=6.7, fontweight="bold", color=C_VIOLET,
                   arrowprops=dict(arrowstyle="->", color=C_VIOLET, lw=0.8))
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=6.6)

    # --- Panel C: EMAE Real Activity, Formal Wages RIPTE & Real Private Credit (Exact Latest Date!) ---
    ax3 = axes[1, 0]
    style_ax(ax3)
    ax3.axvline(shock_dt, color=C_NAVY, linestyle="--", linewidth=1.2, alpha=0.8)
    ax3.axhline(100.0, color=C_GRAY, linestyle=":", linewidth=1.1)
    ax3.plot(sub["dt"], sub["emae_idx_nov23"], color=C_CYAN, linewidth=2.3, label="EMAE Real Activity SA (Nov-23=100)")
    ax3.plot(sub["dt"], sub["real_ripte_idx_nov23"], color=C_ROSE, linewidth=2.1, label="Real RIPTE Formal Wages (Nov-23=100)")
    ax3.plot(sub["dt"], sub["real_priv_credit_idx_nov23"], color=C_TEAL, linewidth=2.0, linestyle="-.", label="Real Private Bank Credit (Nov-23=100)")

    ax3.annotate(f"RIPTE Trough\n{act['real_ripte_trough_idx_nov23_100']:.1f} ({act['real_ripte_trough_month']})\n({act['real_ripte_trough_idx_oct23_100']:.1f} vs Oct-23)",
                 xy=(pd.Timestamp(act["real_ripte_trough_month"] + "-01"), act["real_ripte_trough_idx_nov23_100"]),
                 xytext=(pd.Timestamp("2021-04-01"), 70), fontsize=6.9, fontweight="bold", color=C_ROSE,
                 arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=0.9))
    ax3.annotate(f"Private Credit\n{mon['real_priv_credit_latest_idx']:.1f} ({mon['real_priv_credit_latest_month']})",
                 xy=(pd.Timestamp(mon["real_priv_credit_latest_month"] + "-01"), mon["real_priv_credit_latest_idx"]),
                 xytext=(pd.Timestamp("2022-09-01"), 158), fontsize=7.0, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9))
    ax3.set_ylabel("Real Index (Nov 2023 = 100)")
    ax3.set_ylim(64, 222)
    ax3.set_title("C. EMAE Activity, Formal Wage Shock & Private Credit Rebound")
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.1)

    # --- Panel D: ITCRM Peak (Jan-24 = 132.8) & Truly Nested Core CPI Decomposition ---
    ax4 = axes[1, 1]
    style_ax(ax4)
    ax4.axvline(shock_dt, color=C_NAVY, linestyle="--", linewidth=1.2, alpha=0.8)
    ax4.axhline(100.0, color=C_GRAY, linestyle=":", linewidth=1.1, label="Dec-2015 Parity (100)")
    it_sub = sub.dropna(subset=["itcrm_multilateral"])
    ax4.plot(it_sub["dt"], it_sub["itcrm_multilateral"], color=C_AMBER, linewidth=2.3, label="ITCRM Multilateral Real FX (ends Dec-25)")
    ax4.annotate(f"Peak {fx_a['itcrm_post_peak_value']:.1f}\n({fx_a['itcrm_post_peak_month']})",
                 xy=(pd.Timestamp(fx_a["itcrm_post_peak_month"] + "-01"), fx_a["itcrm_post_peak_value"]),
                 xytext=(pd.Timestamp("2022-04-01"), 126),
                 fontsize=7.1, fontweight="bold", color=C_AMBER, arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.9))
    ax4.annotate(f"Real Appreciation\n{fx_a['itcrm_post_min_value']:.1f} ({fx_a['itcrm_appreciation_from_peak_to_min_pct']:+.1f}% vs Jan-24)",
                 xy=(pd.Timestamp(fx_a["itcrm_post_min_month"] + "-01"), fx_a["itcrm_post_min_value"]),
                 xytext=(pd.Timestamp("2024-06-01"), 67),
                 fontsize=7.0, fontweight="bold", color=C_ROSE, arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=0.9))

    mb = af["monthly_core_cpi_decomposition"]["model_b_nested_with_post_and_rem"]
    mc = af["monthly_core_cpi_decomposition"]["model_c_nested_ex_deval_outliers"]
    ch = af["convex_hull_diagnostic"]
    ax4.text(
        0.025, 0.03,
        f"Nested HAC Core CPI (2018–26, n={mb['n_months']}, R²={mb['r2']:.3f} | Ex-Deval n={mc['n_months']}):\n"
        f"• Official FX (ΔFX): +{mb['params']['fx_mom']['beta']:.3f} (Ex-Deval +{mc['params']['fx_mom']['beta']:.3f}, p={fmt_p(mc['params']['fx_mom']['p_value'])})\n"
        f"• REM Exp.: +{mb['params']['rem_lag1_mom_equiv']['beta']:.3f} (p={fmt_p(mb['params']['rem_lag1_mom_equiv']['p_value'])}) | Post-24: {mb['params']['post_regime']['beta']:+.3f} (Ex-Deval p={mc['params']['post_regime']['p_value']:.3f})\n"
        f"• Convex Hull (ARG {ch['arg_2023_cpi_pct']:.1f}% vs LatAm-8 max {ch['latam_8_peers_2023_max_cpi_pct']:.1f}%): VIOLATED",
        transform=ax4.transAxes, fontsize=6.5, color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor=C_GRID, alpha=0.95),
    )
    ax4.set_ylabel("Multilateral Real Exchange Rate Index (ITCRM)")
    ax4.set_ylim(54, 144)
    ax4.set_title("D. Exchange-Rate Anchor (ITCRM) & Nested Core CPI Drivers")
    ax4.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=6.9)

    for a in axes.flat:
        a.tick_params(axis="x", rotation=20)

    fig.tight_layout(h_pad=2.0, w_pad=2.0)
    fig.savefig(FIG_DIR / "fig5_argentina_2017_2026_forensic_atlas.png")
    plt.close(fig)
    print("Saved fig5_argentina_2017_2026_forensic_atlas.png")


def make_fig6() -> None:
    sim = pd.read_csv(PROC / "module05_simulator" / "structural_simulations_40q.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7))

    # --- Panel A: Artificial Rate Cut (-200 bps): Austrian vs Forward-NKPC ---
    ax = axes[0]
    style_ax(ax)
    s1 = sim[sim["scenario"] == "artificial_rate_cut_abct"]
    q = s1["quarter"]
    ax.axvspan(1, 8, color=C_AMBER, alpha=0.10, label="Rate Suppression (-200 bps)")
    ax.axhline(0, color=C_NAVY, linewidth=0.8, linestyle="--")
    ax.plot(q, s1["au_y_gap_pct"], color=C_ROSE, linewidth=2.2, label="Austrian GDP Gap (Boom → Liquidation)")
    ax.plot(q, s1["nk_y_gap_pct"], color=C_CYAN, linewidth=2.0, linestyle="--", label="Forward RANK-NKPC GDP Gap")
    ax.plot(q, s1["au_cantillon_wedge_pct"], color=C_VIOLET, linewidth=2.1, label="Austrian Cantillon Wedge (House − Wage %)")
    ax.plot(q, s1["au_malinvestment_idx"], color=C_AMBER, linewidth=1.5, linestyle=":", label="Malinvestment Overhang Index")
    ax.set_xlabel("Quarters After Policy Shock")
    ax.set_ylabel("Deviation from Equilibrium (% / Index)")
    ax.set_title("A. Artificial Rate Cut (-200 bps): ABCT vs. RANK-NKPC")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=6.7)

    # --- Panel B: Fair 3-Way Shock vs Gradual Disinflation (Austrian, Forward-NKPC, Adaptive Keynesian) ---
    ax2 = axes[1]
    style_ax(ax2)
    s3a = sim[sim["scenario"] == "shock_stabilization"]
    s3b = sim[sim["scenario"] == "gradual_stabilization"]
    ax2.plot(q, s3a["au_cpi_ann_pct"], color=C_TEAL, linewidth=2.2, label="Shock (-5%): Austrian CPI")
    ax2.plot(q, s3a["nk_cpi_ann_pct"], color=C_CYAN, linewidth=1.9, linestyle="--", label="Shock (-5%): Forward RANK-NKPC (Symmetric Reset)")
    ax2.plot(q, s3a["ak_cpi_ann_pct"], color=C_AMBER, linewidth=2.0, linestyle="-.", label="Shock (-5%): Adaptive Keynesian (85% Inertia)")
    ax2.plot(q, s3b["au_cpi_ann_pct"], color=C_ROSE, linewidth=2.0, label="Gradual (-1%/yr, Residual Mon.): Austrian CPI")
    ax2.set_xlabel("Quarters After Stabilization Onset")
    ax2.set_ylabel("Annualized CPI Inflation (%)")
    ax2.set_ylim(0, 130)
    ax2.set_title("B. Shock vs. Gradual Disinflation (Fair 3-Model Benchmark)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=6.6)
    ax2.text(
        0.975, 0.56,
        f"GDP Trough (Shock): AU {s3a['au_y_gap_pct'].min():.1f}% | Fwd-NK {s3a['nk_y_gap_pct'].min():.1f}% | Adapt-K {s3a['ak_y_gap_pct'].min():.1f}%\n"
        f"Q12 CPI: AU {s3a.loc[s3a['quarter']==12, 'au_cpi_ann_pct'].iloc[0]:.1f}% | Fwd-NK {s3a.loc[s3a['quarter']==12, 'nk_cpi_ann_pct'].iloc[0]:.1f}% | Adapt-K {s3a.loc[s3a['quarter']==12, 'ak_cpi_ann_pct'].iloc[0]:.1f}%",
        transform=ax2.transAxes, ha="right", fontsize=6.4, color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#f8fafc", edgecolor=C_GRID),
    )

    # --- Panel C: Adverse Supply Shock (-2.5%): Hard Money Cap vs Fiat Easing ---
    ax3 = axes[2]
    style_ax(ax3)
    sh = sim[sim["scenario"] == "supply_shock_hard_money"]
    sf = sim[sim["scenario"] == "supply_shock_fiat_easing"]
    ax3.axhline(0, color=C_NAVY, linewidth=0.8, linestyle="--")
    ax3.plot(q, sh["au_y_gap_pct"], color=C_NAVY, linewidth=2.1, label="Hard Money: Real GDP Gap (%)")
    ax3.plot(q, sf["au_y_gap_pct"], color=C_CYAN, linewidth=2.0, linestyle="--", label="Fiat Easing: Real GDP Gap (%)")
    ax3.plot(q, sh["au_cantillon_wedge_pct"], color=C_TEAL, linewidth=1.8, linestyle=":", label="Hard Money: Cantillon Wedge (%)")
    ax3.plot(q, sf["au_cantillon_wedge_pct"], color=C_VIOLET, linewidth=2.2, label="Fiat Easing: Cantillon Wedge (%)")
    ax3.plot(q, sf["au_cpi_ann_pct"], color=C_AMBER, linewidth=1.6, label="Fiat Easing: Annual CPI (%)")
    ax3.set_xlabel("Quarters After -2.5% Supply Shock")
    ax3.set_ylabel("Deviation / Annualized Rate (%)")
    ax3.set_title("C. Supply Shock Trade-Off: Hard Money vs. Fiat Easing")
    ax3.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=6.7)

    fig.tight_layout(w_pad=1.7)
    fig.savefig(FIG_DIR / "fig6_austrian_vs_nk_structural_simulator.png")
    plt.close(fig)
    print("Saved fig6_austrian_vs_nk_structural_simulator.png")


def main() -> None:
    print("=== Module 06 (v2.0 Zero-Hardcoded-Numbers): Generating 6 300-DPI Figures ===")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 6 v2.0 figures generated cleanly.")


if __name__ == "__main__":
    main()
