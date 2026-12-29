#!/usr/bin/env python3
"""
Module 02 (v2.0 Reviewer #2 Hardened) — Scale 1: The 150-Year Samuelson–Aaron
Condition (`r` vs. `g + n`) Across 16 Advanced Economies (JST Macrohistory R6,
1870-2020) (`14-pensions-payg-vs-funded-audit`).

v2.0 Hardening (Reviewer #2A & #2B):
  1. Fixed `bill_rate` unit bug (already decimal in JST R6; do NOT divide by 100).
  2. Added risk-matched safe-asset (`r_safe`, `r_bond`) and CRRA certainty-equivalent
     returns (gamma = 2, 3, 5) to expose equity-risk-premium vs. sovereign-promise pricing.
  3. Added equal-weighted Globally Diversified 16-country 60/40 benchmark alongside
     domestic 60/40 portfolios.
  4. Added explicit JST wage-splice sensitivity (JPN 1957 -56.8% nominal break; ESP
     1956/1963 survey jumps) AND capped-wipeout (-99%) hyperinflation inclusion
     (DEU 1922, JPN 1945) so zero cohorts are silently dropped.
  5. Computed all spreads on unrounded values before rounding (zero 0.01 pp drift).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_DIR = PROC / "module02_jst"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_clean_jst_panel() -> pd.DataFrame:
    df = pd.read_csv(PROC / "jst_returns_wages_r6.csv")
    parts = []
    for iso, grp in df.groupby("iso"):
        g = grp.sort_values("year").drop_duplicates("year")
        full_yrs = pd.DataFrame({"year": np.arange(int(g["year"].min()), int(g["year"].max()) + 1)})
        g = full_yrs.merge(g, on="year", how="left")
        g["iso"] = iso
        g["country"] = g["country"].ffill().bfill()

        pi = g["cpi"] / g["cpi"].shift(1) - 1.0
        g["pi"] = pi
        g["g_real_wage"] = (g["wage"] / g["wage"].shift(1)) / (1.0 + pi) - 1.0
        g["n_pop"] = g["pop"] / g["pop"].shift(1) - 1.0
        g["g_payroll"] = (1.0 + g["g_real_wage"]) * (1.0 + g["n_pop"]) - 1.0
        g["g_real_gdp_pc"] = g["rgdpmad"] / g["rgdpmad"].shift(1) - 1.0
        g["g_real_gdp"] = (1.0 + g["g_real_gdp_pc"]) * (1.0 + g["n_pop"]) - 1.0

        # Exact Fisher real total returns (JST eq_tr, bond_tr, safe_tr, risky_tr, bill_rate are ALL decimals!)
        g["r_eq"] = (1.0 + g["eq_tr"]) / (1.0 + pi) - 1.0
        g["r_bond"] = (1.0 + g["bond_tr"]) / (1.0 + pi) - 1.0
        g["r_bill"] = (1.0 + g["bill_rate"]) / (1.0 + pi) - 1.0
        g["r_safe"] = (1.0 + g["safe_tr"]) / (1.0 + pi) - 1.0
        g["r_risky"] = (1.0 + g["risky_tr"]) / (1.0 + pi) - 1.0
        g["r_capital"] = (1.0 + g["capital_tr"]) / (1.0 + pi) - 1.0

        # Rebalanced 60/40 institutional (20 bp) and retail (120 bp) net returns
        r6040_gross = 0.60 * g["r_eq"] + 0.40 * g["r_bond"]
        g["r_60_40_gross"] = r6040_gross
        g["r_60_40_net20"] = (1.0 + r6040_gross) * (1.0 - 0.0020) - 1.0
        g["r_60_40_net120"] = (1.0 + r6040_gross) * (1.0 - 0.0120) - 1.0
        g["r_bond_net15"] = (1.0 + g["r_bond"]) * (1.0 - 0.0015) - 1.0

        # Peacetime mask (excl. WWI 1914-1919, WWII 1939-1946, Spanish Civil War 1936-1939)
        war = (
            g["year"].between(1914, 1919)
            | g["year"].between(1939, 1946)
            | ((g["iso"] == "ESP") & g["year"].between(1936, 1939))
        )
        g["peacetime"] = (~war).astype(int)
        g["non_hyper"] = (pi.abs() < 5.0).astype(int)

        # Flag documented JST wage series splice breaks (JPN 1957 -56.8% in +6.4% GDP boom; ESP 1956/1963 jumps)
        is_splice = ((g["iso"] == "JPN") & (g["year"] == 1957)) | ((g["iso"] == "ESP") & g["year"].isin([1956, 1963]))
        g["wage_splice_flag"] = is_splice.astype(int)
        parts.append(g)

    panel = pd.concat(parts, ignore_index=True)

    # Equal-weighted 16-country Globally Diversified 60/40 (annual cross-country mean of available 60/40 returns)
    valid_isos = panel.dropna(subset=["r_60_40_net20", "g_payroll"])["iso"].unique()
    glob = (
        panel[panel["iso"].isin(valid_isos) & (panel["non_hyper"] == 1)]
        .groupby("year")["r_60_40_net20"]
        .mean()
        .rename("r_global_60_40_net20")
    )
    panel = panel.merge(glob, on="year", how="left")
    panel.to_csv(OUT_DIR / "jst_samuelson_aaron_annual.csv", index=False)
    return panel


def geom_mean_raw(s: pd.Series) -> float | None:
    v = s.dropna().clip(lower=-0.99)
    if len(v) == 0:
        return None
    return float(np.exp(np.mean(np.log1p(v))) - 1.0)


def crra_ce_raw(s: pd.Series, gamma: float) -> float | None:
    """Exact empirical CRRA certainty-equivalent annual return: (E[(1+r)^(1-g)])^(1/(1-g)) - 1."""
    v = s.dropna().clip(lower=-0.95)
    if len(v) == 0:
        return None
    if abs(gamma - 1.0) < 1e-9:
        return float(np.exp(np.mean(np.log1p(v))) - 1.0)
    u = np.mean(np.power(1.0 + v.values, 1.0 - gamma))
    return float(np.power(u, 1.0 / (1.0 - gamma)) - 1.0)


def _pct(x: float | None) -> float | None:
    return None if x is None else round(100.0 * x, 2)


def summarize_eras(panel: pd.DataFrame) -> list[dict[str, Any]]:
    eras = [
        ("All Historical Years (1870-2020, incl. Wars)", (panel["year"] >= 1870) & (panel["non_hyper"] == 1)),
        ("Peacetime Only (1870-2020)", (panel["peacetime"] == 1) & (panel["non_hyper"] == 1)),
        ("Gold Standard (1870-1913)", panel["year"].between(1870, 1913) & (panel["non_hyper"] == 1)),
        ("Interwar & World Wars (1914-1949)", panel["year"].between(1914, 1949) & (panel["non_hyper"] == 1)),
        ("Post-War Boom (1950-1984)", panel["year"].between(1950, 1984)),
        ("Aging & Globalization (1985-2020)", panel["year"].between(1985, 2020)),
        ("Modern Era Combined (1950-2020)", panel["year"].between(1950, 2020)),
    ]
    rows = []
    for label, mask in eras:
        sub = panel[mask].dropna(subset=["r_60_40_net20", "g_payroll"])
        r60_20 = geom_mean_raw(sub["r_60_40_net20"])
        r60_120 = geom_mean_raw(sub["r_60_40_net120"])
        req = geom_mean_raw(sub["r_eq"])
        rbd = geom_mean_raw(sub["r_bond"])
        rbill = geom_mean_raw(sub["r_bill"])
        rsafe = geom_mean_raw(sub["r_safe"])
        rglob = geom_mean_raw(sub["r_global_60_40_net20"])
        gp = geom_mean_raw(sub["g_payroll"])
        gw = geom_mean_raw(sub["g_real_wage"])
        npop = geom_mean_raw(sub["n_pop"])
        ggdp = geom_mean_raw(sub["g_real_gdp"])

        ce3_60 = crra_ce_raw(sub["r_60_40_net20"], 3.0)
        ce5_60 = crra_ce_raw(sub["r_60_40_net20"], 5.0)
        ce3_gp = crra_ce_raw(sub["g_payroll"], 3.0)
        ce5_gp = crra_ce_raw(sub["g_payroll"], 5.0)
        ce3_glob = crra_ce_raw(sub["r_global_60_40_net20"], 3.0)

        rows.append({
            "era": label,
            "n_country_years": int(len(sub)),
            "n_countries": int(sub["iso"].nunique()),
            "r_eq_geom_pct": _pct(req),
            "r_bond_geom_pct": _pct(rbd),
            "r_bill_geom_pct": _pct(rbill),
            "r_safe_geom_pct": _pct(rsafe),
            "r_60_40_net20_geom_pct": _pct(r60_20),
            "r_60_40_net120_geom_pct": _pct(r60_120),
            "r_global_60_40_net20_pct": _pct(rglob),
            "r_60_40_arith_pct": _pct(float(sub["r_60_40_net20"].mean())),
            "r_60_40_sd_pct": round(100.0 * float(sub["r_60_40_net20"].std()), 2),
            "r_global_sd_pct": round(100.0 * float(sub["r_global_60_40_net20"].std()), 2),
            "g_payroll_geom_pct": _pct(gp),
            "g_payroll_sd_pct": round(100.0 * float(sub["g_payroll"].std()), 2),
            "g_real_wage_geom_pct": _pct(gw),
            "n_pop_geom_pct": _pct(npop),
            "g_real_gdp_geom_pct": _pct(ggdp),
            # Exact unrounded subtractions before rounding (zero 0.01 pp rounding drift)
            "aaron_spread_net20_pp": _pct(r60_20 - gp) if (r60_20 is not None and gp is not None) else None,
            "aaron_spread_net120_pp": _pct(r60_120 - gp) if (r60_120 is not None and gp is not None) else None,
            "aaron_spread_safe_pp": _pct(rsafe - gp) if (rsafe is not None and gp is not None) else None,
            "aaron_spread_bond_pp": _pct(rbd - gp) if (rbd is not None and gp is not None) else None,
            "aaron_spread_global_pp": _pct(rglob - gp) if (rglob is not None and gp is not None) else None,
            "aaron_spread_vs_gdp_pp": _pct(r60_20 - ggdp) if (r60_20 is not None and ggdp is not None) else None,
            "crra_gamma3_60_40_pct": _pct(ce3_60),
            "crra_gamma3_payg_pct": _pct(ce3_gp),
            "crra_gamma3_spread_pp": _pct(ce3_60 - ce3_gp) if (ce3_60 is not None and ce3_gp is not None) else None,
            "crra_gamma3_global_spread_pp": _pct(ce3_glob - ce3_gp) if (ce3_glob is not None and ce3_gp is not None) else None,
            "crra_gamma5_spread_pp": _pct(ce5_60 - ce5_gp) if (ce5_60 is not None and ce5_gp is not None) else None,
        })
    pd.DataFrame(rows).to_csv(OUT_DIR / "jst_era_samuelson_aaron.csv", index=False)
    return rows


def run_rolling_35yr_cohort_backtest(panel: pd.DataFrame, career_yrs: int = 35) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Exact 35-year career DCA backtest across 16 economies.
    Includes hyperinflation cohorts (DEU 1922, JPN 1945) via -99% wipeout cap
    (zero silent survivorship dropping) AND records a Globally Diversified 60/40
    track alongside domestic portfolios.
    """
    cohort_rows = []
    for iso, grp in panel.groupby("iso"):
        g = grp.sort_values("year").reset_index(drop=True)
        country = str(g["country"].iloc[0])
        for end_i in range(career_yrs - 1, len(g)):
            win = g.iloc[end_i - career_yrs + 1 : end_i + 1]
            if int(win["year"].iloc[-1]) - int(win["year"].iloc[0]) != career_yrs - 1:
                continue
            if win[["r_eq", "r_bond", "g_payroll", "g_real_wage", "r_global_60_40_net20"]].isna().any().any():
                continue

            w = 1.0
            bal_payg = bal_60_20 = bal_60_120 = bal_life = bal_bond = bal_eq = bal_glob = 0.0
            cum_contrib = 0.0

            for k, (_, row) in enumerate(win.iterrows()):
                if k > 0:
                    w *= max(0.2, 1.0 + float(row["g_real_wage"]))
                c = 0.10 * w
                cum_contrib += c

                r_e = max(-0.99, float(row["r_eq"]))
                r_b = max(-0.99, float(row["r_bond"]))
                r_gl = max(-0.99, float(row["r_global_60_40_net20"]))
                gp = max(-0.50, float(row["g_payroll"]))

                r60_20 = (1.0 + 0.60 * r_e + 0.40 * r_b) * (1.0 - 0.0020) - 1.0
                r60_120 = (1.0 + 0.60 * r_e + 0.40 * r_b) * (1.0 - 0.0120) - 1.0
                # Final 20 career years glide (k=0..14 at 80% eq; k=15..34 tapering linearly to 30% eq)
                eq_w = 0.80 if k < 15 else max(0.30, 0.80 - 0.50 * (k - 14) / 20.0)
                r_lf = (1.0 + eq_w * r_e + (1.0 - eq_w) * r_b) * (1.0 - 0.0030) - 1.0
                rb_net = (1.0 + r_b) * (1.0 - 0.0015) - 1.0
                re_net = (1.0 + r_e) * (1.0 - 0.0020) - 1.0

                bal_payg = (bal_payg + c) * (1.0 + gp)
                bal_60_20 = (bal_60_20 + c) * (1.0 + r60_20)
                bal_60_120 = (bal_60_120 + c) * (1.0 + r60_120)
                bal_life = (bal_life + c) * (1.0 + r_lf)
                bal_bond = (bal_bond + c) * (1.0 + rb_net)
                bal_eq = (bal_eq + c) * (1.0 + re_net)
                bal_glob = (bal_glob + c) * (1.0 + r_gl)

            yr_start = int(win["year"].iloc[0])
            yr_end = int(win["year"].iloc[-1])
            has_war = int((win["peacetime"] == 0).any())
            has_hyper = int((win["non_hyper"] == 0).any())
            cohort_rows.append({
                "iso": iso,
                "country": country,
                "career_start": yr_start,
                "retire_year": yr_end,
                "post_1950_career": int(yr_start >= 1950),
                "includes_war": has_war,
                "includes_hyperinflation": has_hyper,
                "ratio_60_20_vs_payg": round(bal_60_20 / bal_payg, 4),
                "ratio_60_120_vs_payg": round(bal_60_120 / bal_payg, 4),
                "ratio_global_60_20_vs_payg": round(bal_glob / bal_payg, 4),
                "ratio_life_vs_payg": round(bal_life / bal_payg, 4),
                "ratio_bond_vs_payg": round(bal_bond / bal_payg, 4),
                "ratio_eq_vs_payg": round(bal_eq / bal_payg, 4),
                "fee_drag_loss_pct": round(100.0 * (1.0 - bal_60_120 / bal_60_20), 2),
                "mult_payg_on_contrib": round(bal_payg / cum_contrib, 3),
                "mult_60_20_on_contrib": round(bal_60_20 / cum_contrib, 3),
            })

    cdf = pd.DataFrame(cohort_rows)
    cdf.to_csv(OUT_DIR / "jst_35yr_rolling_cohorts.csv", index=False)

    def _dist_stats(sub: pd.DataFrame, col: str) -> dict[str, Any]:
        s = sub[col].dropna()
        worst_idx = s.idxmin()
        worst_row = sub.loc[worst_idx]
        return {
            "n_cohorts": int(len(s)),
            "n_countries": int(sub["iso"].nunique()),
            "win_rate_beats_payg_pct": round(100.0 * float((s > 1.0).mean()), 1),
            "median_ratio": round(float(s.median()), 3),
            "mean_ratio": round(float(s.mean()), 3),
            "p05_tail_ratio": round(float(s.quantile(0.05)), 3),
            "p25_ratio": round(float(s.quantile(0.25)), 3),
            "p75_ratio": round(float(s.quantile(0.75)), 3),
            "p95_ratio": round(float(s.quantile(0.95)), 3),
            "worst_cohort": f"{worst_row['iso']} ({int(worst_row['career_start'])}-{int(worst_row['retire_year'])})",
            "worst_ratio": round(float(worst_row[col]), 3),
        }

    post50 = cdf[cdf["post_1950_career"] == 1]
    summary = {
        "all_historical_cohorts": {
            "funded_60_40_net20": _dist_stats(cdf, "ratio_60_20_vs_payg"),
            "funded_60_40_net120": _dist_stats(cdf, "ratio_60_120_vs_payg"),
            "global_60_40_net20": _dist_stats(cdf, "ratio_global_60_20_vs_payg"),
            "lifecycle_glide_net30": _dist_stats(cdf, "ratio_life_vs_payg"),
            "bonds_100_net15": _dist_stats(cdf, "ratio_bond_vs_payg"),
            "equities_100_net20": _dist_stats(cdf, "ratio_eq_vs_payg"),
            "median_fee_drag_100bp_loss_pct": round(float(cdf["fee_drag_loss_pct"].median()), 2),
        },
        "post_1950_modern_cohorts": {
            "funded_60_40_net20": _dist_stats(post50, "ratio_60_20_vs_payg"),
            "funded_60_40_net120": _dist_stats(post50, "ratio_60_120_vs_payg"),
            "global_60_40_net20": _dist_stats(post50, "ratio_global_60_20_vs_payg"),
            "lifecycle_glide_net30": _dist_stats(post50, "ratio_life_vs_payg"),
            "bonds_100_net15": _dist_stats(post50, "ratio_bond_vs_payg"),
            "equities_100_net20": _dist_stats(post50, "ratio_eq_vs_payg"),
            "median_fee_drag_100bp_loss_pct": round(float(post50["fee_drag_loss_pct"].median()), 2),
        },
    }
    return cdf, summary


def country_level_wilcoxon(panel: pd.DataFrame, cdf: pd.DataFrame) -> dict[str, Any]:
    rows = []
    raw_sp_20 = []
    raw_sp_120 = []
    raw_sp_safe = []
    raw_sp_bond = []
    raw_sp_splice = []

    for iso, grp in panel[panel["year"].between(1950, 2020)].groupby("iso"):
        sub = grp.dropna(subset=["r_60_40_net20", "g_payroll"])
        if len(sub) < 20:
            continue
        r60 = geom_mean_raw(sub["r_60_40_net20"])
        r60_hi = geom_mean_raw(sub["r_60_40_net120"])
        rsafe = geom_mean_raw(sub["r_safe"])
        rbond = geom_mean_raw(sub["r_bond"])
        gp = geom_mean_raw(sub["g_payroll"])
        gw = geom_mean_raw(sub["g_real_wage"])
        npop = geom_mean_raw(sub["n_pop"])

        # Wage-splice-clean sensitivity (excludes JPN 1957 -56.8% break & ESP 1956/1963 jumps)
        sub_ns = sub[sub["wage_splice_flag"] == 0]
        r60_ns = geom_mean_raw(sub_ns["r_60_40_net20"])
        gp_ns = geom_mean_raw(sub_ns["g_payroll"])

        assert r60 is not None and r60_hi is not None and gp is not None and rsafe is not None and rbond is not None
        assert r60_ns is not None and gp_ns is not None
        raw_sp_20.append(100.0 * (r60 - gp))
        raw_sp_120.append(100.0 * (r60_hi - gp))
        raw_sp_safe.append(100.0 * (rsafe - gp))
        raw_sp_bond.append(100.0 * (rbond - gp))
        raw_sp_splice.append(100.0 * (r60_ns - gp_ns))

        csub = cdf[(cdf["iso"] == iso) & (cdf["post_1950_career"] == 1)]
        rows.append({
            "iso": iso,
            "country": str(sub["country"].iloc[0]),
            "n_years_1950_2020": int(len(sub)),
            "r_60_40_net20_pct": _pct(r60),
            "r_60_40_net120_pct": _pct(r60_hi),
            "r_safe_pct": _pct(rsafe),
            "r_bond_pct": _pct(rbond),
            "g_payroll_pct": _pct(gp),
            "g_real_wage_pct": _pct(gw),
            "n_pop_pct": _pct(npop),
            "aaron_spread_net20_pp": _pct(r60 - gp),
            "aaron_spread_safe_pp": _pct(rsafe - gp),
            "aaron_spread_splice_clean_pp": _pct(r60_ns - gp_ns),
            "post50_35yr_win_rate_pct": round(100.0 * float((csub["ratio_60_20_vs_payg"] > 1.0).mean()), 1) if len(csub) else None,
            "post50_35yr_median_ratio": round(float(csub["ratio_60_20_vs_payg"].median()), 3) if len(csub) else None,
            "post50_35yr_min_ratio": round(float(csub["ratio_60_20_vs_payg"].min()), 3) if len(csub) else None,
        })
    df_c = pd.DataFrame(rows).sort_values("aaron_spread_net20_pp", ascending=False).reset_index(drop=True)
    df_c.to_csv(OUT_DIR / "jst_country_samuelson_aaron_1950_2020.csv", index=False)

    w_net20 = stats.wilcoxon(raw_sp_20)
    w_net120 = stats.wilcoxon(raw_sp_120)
    w_safe = stats.wilcoxon(raw_sp_safe)
    w_bond = stats.wilcoxon(raw_sp_bond)
    w_splice = stats.wilcoxon(raw_sp_splice)
    return {
        "n_countries": int(len(df_c)),
        "median_r_60_40_net20_pct": round(float(df_c["r_60_40_net20_pct"].median()), 2),
        "median_r_60_40_net120_pct": round(float(df_c["r_60_40_net120_pct"].median()), 2),
        "median_r_safe_pct": round(float(df_c["r_safe_pct"].median()), 2),
        "median_g_payroll_pct": round(float(df_c["g_payroll_pct"].median()), 2),
        "median_aaron_spread_net20_pp": round(float(np.median(raw_sp_20)), 2),
        "median_aaron_spread_safe_pp": round(float(np.median(raw_sp_safe)), 2),
        "median_aaron_spread_splice_clean_pp": round(float(np.median(raw_sp_splice)), 2),
        "n_countries_r_gt_g_net20": int(sum(x > 0 for x in raw_sp_20)),
        "n_countries_r_gt_g_net120": int(sum(x > 0 for x in raw_sp_120)),
        "n_countries_safe_gt_g": int(sum(x > 0 for x in raw_sp_safe)),
        "n_countries_bond_gt_g": int(sum(x > 0 for x in raw_sp_bond)),
        "n_countries_splice_clean_gt_g": int(sum(x > 0 for x in raw_sp_splice)),
        "wilcoxon_net20_p_two_sided": float(w_net20.pvalue),
        "wilcoxon_net120_p_two_sided": float(w_net120.pvalue),
        "wilcoxon_safe_p_two_sided": float(w_safe.pvalue),
        "wilcoxon_bond_p_two_sided": float(w_bond.pvalue),
        "wilcoxon_splice_clean_p_two_sided": float(w_splice.pvalue),
        "country_table": df_c.to_dict(orient="records"),
    }


def main() -> None:
    print("=== Module 02 v2.0 (#14 Pensions): 150-Year Samuelson-Aaron Audit (JST R6) ===")
    panel = build_clean_jst_panel()
    eras = summarize_eras(panel)
    cdf, cohorts_summary = run_rolling_35yr_cohort_backtest(panel, career_yrs=35)
    country_w = country_level_wilcoxon(panel, cdf)

    for e in eras:
        print(
            f"  {e['era']:42s} | r60={e['r_60_40_net20_geom_pct']:+5.2f}% | rSafe={e['r_safe_geom_pct']:+5.2f}% | "
            f"rGlob={e['r_global_60_40_net20_pct']:+5.2f}% | g={e['g_payroll_geom_pct']:+5.2f}% | "
            f"sp20={e['aaron_spread_net20_pp']:+5.2f} | CE3={e['crra_gamma3_spread_pp']:+5.2f}"
        )

    p50 = cohorts_summary["post_1950_modern_cohorts"]["funded_60_40_net20"]
    p50_gl = cohorts_summary["post_1950_modern_cohorts"]["global_60_40_net20"]
    allh = cohorts_summary["all_historical_cohorts"]["funded_60_40_net20"]
    print(f"\n  35-Yr Cohorts (All Hist incl. hyper cap, n={allh['n_cohorts']}): Win={allh['win_rate_beats_payg_pct']}% | Med={allh['median_ratio']:.2f}x | P05={allh['p05_tail_ratio']:.2f}x | Worst={allh['worst_cohort']} ({allh['worst_ratio']:.2f}x)")
    print(f"  35-Yr Cohorts (Post-1950 Dom 60/40, n={p50['n_cohorts']}): Win={p50['win_rate_beats_payg_pct']}% | Med={p50['median_ratio']:.2f}x | P05={p50['p05_tail_ratio']:.2f}x")
    print(f"  35-Yr Cohorts (Post-1950 Global 60/40, n={p50_gl['n_cohorts']}): Win={p50_gl['win_rate_beats_payg_pct']}% | Med={p50_gl['median_ratio']:.2f}x | P05={p50_gl['p05_tail_ratio']:.2f}x")
    print(f"  Wilcoxon 1950-2020 (n={country_w['n_countries']}): 60/40={country_w['n_countries_r_gt_g_net20']}/16 (p={country_w['wilcoxon_net20_p_two_sided']:.5f}) | "
          f"Splice-clean={country_w['n_countries_splice_clean_gt_g']}/16 (p={country_w['wilcoxon_splice_clean_p_two_sided']:.5f}) | "
          f"Safe={country_w['n_countries_safe_gt_g']}/16 (med={country_w['median_aaron_spread_safe_pp']:+.2f} pp, p={country_w['wilcoxon_safe_p_two_sided']:.5f}) | "
          f"Bond={country_w['n_countries_bond_gt_g']}/16 (p={country_w['wilcoxon_bond_p_two_sided']:.4f})")

    summary = {
        "module": "02_jst_150yr_samuelson_aaron_audit_v2",
        "era_summary": eras,
        "rolling_35yr_cohorts": cohorts_summary,
        "country_wilcoxon_1950_2020": country_w,
    }
    (OUT_DIR / "module02_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"=== Module 02 v2.0 complete -> {OUT_DIR / 'module02_summary.json'} ===")


if __name__ == "__main__":
    main()
