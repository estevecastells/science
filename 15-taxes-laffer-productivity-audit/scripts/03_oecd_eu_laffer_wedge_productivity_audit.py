#!/usr/bin/env python3
"""
Module 03 v2.0 (#15 Taxes, Laffer & Productivity Audit — Peer-Review Hardened):
Scale 2 — 38-OECD & EU-27 Cross-National Audit of Corporate Tax Elasticities,
Prescott (2004) Combined Labor+Consumption Wedge vs. Kleven (2014) Participation,
and the Arnold et al. (2011) Tax-Mix Growth Ranking (2000-2025).

v2.0 Peer-Review Hardening Upgrades (Reviewer #2A + #2B):
  1. Excludes distributed-profits regimes (EST, LVA: 0% retained earnings) from statutory-accrual
     CIT base elasticity regressions (G=31 clean accrual non-hub OECD; G=30 sensitivity excl. HUN).
  2. Estimates DIRECT log-revenue elasticity d ln(rev_cit_gdp) / d ln(cit_statutory_pct) with
     0-2 year distributed lags AND runs a within-country shuffled-revenue placebo to quantify
     mechanical -1/tau division bias explicitly.
  3. Reports BOTH 2000->2019 (pre-windfall: 2.97% -> 2.87% GDP) AND 2000->2023 (3.53% post-COVID
     inflation/commodity windfall) alongside cross-sectional clean CIT base null (p_t = 0.348).
  4. Fixes contemporaneous endogeneity in 2WFE growth regressions via strictly contiguous (dyr==1)
     lagged cit_{t-1} and y_{t-1} convergence controls.
  5. Adds Prescott combined Labor+Consumption wedge tau_eff = 1 - (1 - tau_l)/(1 + tau_c),
     ln_rgdp_pc control (free of ln_gdphrs division bias), Core West-21 / Europe-26 / COL-CHL
     NTCP sensitivity checks, and Eurostat EU-27 cross-check.
  6. Separates Individual (T_4210) vs Corporate (T_4220) OECD Net Wealth Taxes cleanly.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = PROC_DIR / "module03_oecd"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COUNTRY_NAMES = {
    "AUS": "Australia", "AUT": "Austria", "BEL": "Belgium", "CAN": "Canada",
    "CHE": "Switzerland", "CHL": "Chile", "COL": "Colombia", "CRI": "Costa Rica",
    "CZE": "Czechia", "DEU": "Germany", "DNK": "Denmark", "ESP": "Spain",
    "EST": "Estonia", "FIN": "Finland", "FRA": "France", "GBR": "United Kingdom",
    "GRC": "Greece", "HUN": "Hungary", "IRL": "Ireland", "ISL": "Iceland",
    "ISR": "Israel", "ITA": "Italy", "JPN": "Japan", "KOR": "South Korea",
    "LTU": "Lithuania", "LUX": "Luxembourg", "LVA": "Latvia", "MEX": "Mexico",
    "NLD": "Netherlands", "NOR": "Norway", "NZL": "New Zealand", "POL": "Poland",
    "PRT": "Portugal", "SVK": "Slovakia", "SVN": "Slovenia", "SWE": "Sweden",
    "TUR": "Turkey", "USA": "United States",
}

PROFIT_HUBS = {"IRL", "LUX", "CHE", "NLD"}
OIL_CIT = {"NOR"}
DISTRIB_CIT = {"EST", "LVA"}  # 0% retained-earnings distributed-only CIT regimes
CORE_WEST = {
    "AUS", "AUT", "BEL", "CAN", "CHE", "DEU", "DNK", "ESP", "FIN", "FRA",
    "GBR", "GRC", "ISL", "ITA", "JPN", "NLD", "NOR", "NZL", "PRT", "SWE", "USA",
}
EUROPE26 = {
    "AUT", "BEL", "CHE", "CZE", "DEU", "DNK", "ESP", "EST", "FIN", "FRA",
    "GBR", "GRC", "HUN", "IRL", "ISL", "ITA", "LTU", "LUX", "LVA", "NLD",
    "NOR", "POL", "PRT", "SVK", "SVN", "SWE",
}


def fit_hc3_t(df: pd.DataFrame, y_col: str, x_cols: list[str]) -> dict[str, Any]:
    sub = df[[y_col] + x_cols].dropna().copy()
    n = len(sub)
    if n <= len(x_cols) + 2:
        return {"valid": False, "n": n}
    X = sm.add_constant(sub[x_cols].astype(float))
    m = sm.OLS(sub[y_col].astype(float), X).fit(cov_type="HC3", use_t=True)
    return {
        "valid": True,
        "n": int(n),
        "df_resid": int(m.df_resid),
        "r2": round(float(m.rsquared), 4),
        "adj_r2": round(float(m.rsquared_adj), 4),
        "coefs": {
            c: {
                "beta": round(float(m.params[c]), 5),
                "se_hc3": round(float(m.bse[c]), 5),
                "t": round(float(m.tvalues[c]), 3),
                "p_t": round(float(m.pvalues[c]), 5),
            }
            for c in x_cols
        },
    }


def fit_2wfe_cluster(df: pd.DataFrame, y_col: str, x_cols: list[str], ent: str = "iso3", tim: str = "year") -> dict[str, Any]:
    sub = df[[y_col, ent, tim] + x_cols].dropna().copy()
    n_obs = len(sub)
    n_ent = sub[ent].nunique()
    if n_obs < len(x_cols) + n_ent + 5:
        return {"valid": False, "n_obs": n_obs, "n_countries": n_ent}
    ed = pd.get_dummies(sub[ent], prefix="e", drop_first=True, dtype=float)
    td = pd.get_dummies(sub[tim], prefix="t", drop_first=True, dtype=float)
    X = pd.concat([sm.add_constant(sub[x_cols].astype(float)), ed, td], axis=1)
    m = sm.OLS(sub[y_col].astype(float), X).fit(
        cov_type="cluster",
        cov_kwds={"groups": sub[ent], "use_correction": True, "df_correction": True},
        use_t=True,
    )
    df_t = max(1, n_ent - 1)
    out: dict[str, Any] = {
        "valid": True,
        "n_obs": int(n_obs),
        "n_countries": int(n_ent),
        "r2": round(float(m.rsquared), 4),
        "coefs": {},
    }
    for c in x_cols:
        b = float(m.params[c])
        se = float(m.bse[c])
        tval = b / se if se > 0 else np.nan
        pval = float(2.0 * stats.t.sf(abs(tval), df=df_t)) if np.isfinite(tval) else np.nan
        out["coefs"][c] = {
            "beta": round(b, 5),
            "se": round(se, 5),
            "t": round(float(tval), 3),
            "p_t_cluster": round(pval, 5),
        }
    return out


def fit_fd_lags(df: pd.DataFrame, y_col: str, x_col: str, lags: int = 0, ent: str = "iso3", tim: str = "year") -> dict[str, Any]:
    s = df[[ent, tim, y_col, x_col]].dropna().sort_values([ent, tim]).copy()
    s["dyr"] = s.groupby(ent)[tim].diff()
    s["dy"] = s.groupby(ent)[y_col].diff()
    s["dx0"] = s.groupby(ent)[x_col].diff()
    x_cols = ["dx0"]
    valid = s["dyr"] == 1
    for k in range(1, lags + 1):
        s[f"dx{k}"] = s.groupby(ent)["dx0"].shift(k)
        s[f"dyr{k}"] = s.groupby(ent)[tim].diff(k + 1) == (k + 1)
        valid = valid & s[f"dyr{k}"]
        x_cols.append(f"dx{k}")
    s = s[valid].dropna(subset=["dy"] + x_cols)
    n_obs = len(s)
    n_ent = s[ent].nunique()
    if n_obs < n_ent + lags + 5:
        return {"valid": False, "n_obs": n_obs}
    td = pd.get_dummies(s[tim], prefix="t", drop_first=True, dtype=float)
    X = pd.concat([sm.add_constant(s[x_cols].astype(float)), td], axis=1)
    m = sm.OLS(s["dy"].astype(float), X).fit(
        cov_type="cluster",
        cov_kwds={"groups": s[ent], "use_correction": True, "df_correction": True},
        use_t=True,
    )
    df_t = max(1, n_ent - 1)
    coefs = {}
    for c in x_cols:
        b, se = float(m.params[c]), float(m.bse[c])
        tv = b / se if se > 0 else np.nan
        coefs[c] = {"beta": round(b, 5), "se": round(se, 5), "t": round(float(tv), 3), "p_t_cluster": round(float(2.0 * stats.t.sf(abs(tv), df=df_t)), 5)}
    cum_beta = sum(float(m.params[c]) for c in x_cols)
    # Exact Wald variance for linear sum of lags
    cov_sub = m.cov_params().loc[x_cols, x_cols].values
    se_sum = float(np.sqrt(np.ones(len(x_cols)) @ cov_sub @ np.ones(len(x_cols))))
    t_sum = cum_beta / se_sum if se_sum > 0 else np.nan
    p_sum = float(2.0 * stats.t.sf(abs(t_sum), df=df_t))
    return {
        "valid": True,
        "n_obs": int(n_obs),
        "n_countries": int(n_ent),
        "coefs": coefs,
        "cum_beta": round(cum_beta, 5),
        "cum_se": round(se_sum, 5),
        "cum_t": round(float(t_sum), 3),
        "cum_p_t": round(p_sum, 5),
    }


def main() -> None:
    print("=== Module 03 v2.0 (#15 Taxes): Hardened 38-OECD & EU-27 Audit ===")
    oecd = pd.read_csv(PROC_DIR / "oecd_tax_productivity_panel.csv")
    wdi = pd.read_csv(PROC_DIR / "wdi_macro_governance_panel.csv")
    eu = pd.read_csv(PROC_DIR / "eurostat_fiscal_prod_panel.csv")

    df = oecd.merge(wdi, on=["iso3", "year"], how="left").merge(eu, on=["iso3", "year"], how="left")
    df = df[(df["year"] >= 2000) & (df["year"] <= 2025)].sort_values(["iso3", "year"]).reset_index(drop=True)
    df["country"] = df["iso3"].map(COUNTRY_NAMES).fillna(df["iso3"])

    # Derived fiscal & Prescott combined-wedge variables
    df["cit_sq"] = df["cit_statutory_pct"] ** 2
    df["pit_top_sq"] = df["pit_top_statutory_pct"] ** 2
    df["ln_cit_rate"] = np.log(df["cit_statutory_pct"].where(df["cit_statutory_pct"] > 0))
    df["ln_rev_cit"] = np.log(df["rev_cit_gdp"].where(df["rev_cit_gdp"] > 0))
    df["implied_cit_base_gdp"] = np.where(
        (df["cit_statutory_pct"] > 1.0) & df["rev_cit_gdp"].notna(),
        df["rev_cit_gdp"] / (df["cit_statutory_pct"] / 100.0),
        np.nan,
    )
    df["ln_cit_base"] = np.log(df["implied_cit_base_gdp"].where(df["implied_cit_base_gdp"] > 0))
    df["ln_hours"] = np.log(df["annual_hours_worked"].where(df["annual_hours_worked"] > 0))
    df["ln_gdphrs"] = np.log(df["gdp_per_hour_ppp"].where(df["gdp_per_hour_ppp"] > 0))
    df["ln_rgdp_pc"] = np.log(df["wdi_rgdp_pc"].where(df["wdi_rgdp_pc"] > 0))
    # Approximate effective consumption tax rate tau_c = goods_serv_rev / (0.60 * GDP) -> Prescott combined wedge
    # tau_eff = 1 - (1 - tau_l) / (1 + tau_c)
    tau_l = df["tax_wedge_avg_100"] / 100.0
    tau_c = (df["rev_goods_serv_gdp"] / 60.0).clip(lower=0.0, upper=0.45)
    df["prescott_eff_wedge_pct"] = 100.0 * (1.0 - (1.0 - tau_l) / (1.0 + tau_c))
    df["ln_net_keep"] = np.log((100.0 - df["tax_wedge_avg_100"]).where(df["tax_wedge_avg_100"] < 99.0))

    for src, dst in [
        ("rev_cit_gdp", "share_cit"), ("rev_pit_gdp", "share_pit"),
        ("rev_ssc_gdp", "share_ssc"), ("rev_goods_serv_gdp", "share_goods"),
        ("rev_vat_gdp", "share_vat"), ("rev_property_gdp", "share_prop"),
    ]:
        df[dst] = np.where(df["rev_total_tax_gdp"] > 5.0, 100.0 * df[src] / df["rev_total_tax_gdp"], np.nan)

    # 1. Build 2019-2023 Country Cross-Section + 2000-2023 Growth Metrics
    cs_rows = []
    for iso3, g in df.groupby("iso3"):
        g = g.sort_values("year")
        g1923 = g[(g["year"] >= 2019) & (g["year"] <= 2023)]
        g0023 = g[(g["year"] >= 2000) & (g["year"] <= 2023)]
        rg = g0023[["year", "wdi_rgdp_pc"]].dropna()
        if len(rg) >= 15:
            y0, y1 = int(rg["year"].iloc[0]), int(rg["year"].iloc[-1])
            rgdp_g = (np.log(rg["wdi_rgdp_pc"].iloc[-1]) - np.log(rg["wdi_rgdp_pc"].iloc[0])) / (y1 - y0) * 100.0
            init_rgdp = float(rg["wdi_rgdp_pc"].iloc[0])
        else:
            rgdp_g, init_rgdp = np.nan, np.nan
        lp = g0023[["year", "gdp_per_hour_ppp"]].dropna()
        if len(lp) >= 15:
            ly0, ly1 = int(lp["year"].iloc[0]), int(lp["year"].iloc[-1])
            lprod_g = (np.log(lp["gdp_per_hour_ppp"].iloc[-1]) - np.log(lp["gdp_per_hour_ppp"].iloc[0])) / (ly1 - ly0) * 100.0
        else:
            lprod_g = np.nan

        cit_s = g0023[["year", "cit_statutory_pct"]].dropna()
        cit_2000 = float(cit_s["cit_statutory_pct"].iloc[0]) if len(cit_s) else np.nan
        cit_2023 = float(cit_s["cit_statutory_pct"].iloc[-1]) if len(cit_s) else np.nan
        gg = g1923["wdi_gni_to_gdp_ratio"].dropna()
        gni_gdp_ratio = float(gg.mean()) if len(gg) else np.nan

        if iso3 in {"IRL", "EST", "CHE", "HUN", "LTU"}:
            arch = "Low-CIT / Pro-Capital"
        elif iso3 in {"SWE", "DNK", "NOR", "FIN", "ISL"}:
            arch = "Nordic Broad-Base"
        elif iso3 in {"FRA", "BEL", "DEU", "AUT", "ITA", "ESP", "PRT"}:
            arch = "Continental High-Wedge"
        elif iso3 in {"USA", "GBR", "CAN", "AUS", "NZL", "JPN", "KOR"}:
            arch = "Anglo / Pacific"
        else:
            arch = "Other OECD"

        cs_rows.append({
            "iso3": iso3,
            "country": COUNTRY_NAMES.get(iso3, iso3),
            "archetype": arch,
            "is_profit_hub": iso3 in PROFIT_HUBS,
            "is_oil_cit": iso3 in OIL_CIT,
            "is_distrib_cit": iso3 in DISTRIB_CIT,
            "cit_2000": round(cit_2000, 2) if np.isfinite(cit_2000) else np.nan,
            "cit_2023": round(cit_2023, 2) if np.isfinite(cit_2023) else np.nan,
            "cit_rate_1923": float(g1923["cit_statutory_pct"].mean()),
            "cit_eatr_1923": float(g1923["cit_eatr_pct"].mean()),
            "cit_emtr_1923": float(g1923["cit_emtr_pct"].mean()),
            "pit_top_1923": float(g1923["pit_top_statutory_pct"].mean()),
            "tax_wedge_100_1923": float(g1923["tax_wedge_avg_100"].mean()),
            "tax_wedge_marg100_1923": float(g1923["tax_wedge_marg_100"].mean()),
            "prescott_eff_wedge_1923": float(g1923["prescott_eff_wedge_pct"].mean()),
            "rev_total_tax_1923": float(g1923["rev_total_tax_gdp"].mean()),
            "rev_cit_1923": float(g1923["rev_cit_gdp"].mean()),
            "rev_pit_1923": float(g1923["rev_pit_gdp"].mean()),
            "rev_ssc_1923": float(g1923["rev_ssc_gdp"].mean()),
            "rev_vat_1923": float(g1923["rev_vat_gdp"].mean()),
            "rev_goods_1923": float(g1923["rev_goods_serv_gdp"].mean()),
            "rev_prop_1923": float(g1923["rev_property_gdp"].mean()),
            "rev_wealth_1923": float(g1923["rev_net_wealth_gdp"].mean()),
            "rev_wealth_ind_1923": float(g1923["rev_net_wealth_ind_gdp"].mean()) if "rev_net_wealth_ind_gdp" in g1923 else np.nan,
            "rev_wealth_corp_1923": float(g1923["rev_net_wealth_corp_gdp"].mean()) if "rev_net_wealth_corp_gdp" in g1923 else np.nan,
            "implied_cit_base_1923": float(g1923["implied_cit_base_gdp"].mean()),
            "hours_worked_1923": float(g1923["annual_hours_worked"].mean()),
            "lfp_15_64_1923": float(g1923["wdi_lfp_15_64"].mean()),
            "gdp_per_hour_1923": float(g1923["gdp_per_hour_ppp"].mean()),
            "rgdp_pc_1923": float(g1923["wdi_rgdp_pc"].mean()),
            "gni_to_gdp_ratio": round(gni_gdp_ratio, 4) if np.isfinite(gni_gdp_ratio) else np.nan,
            "gfcf_gdp_0023": float(g0023["wdi_gfcf_gdp"].mean()),
            "gfcf_gdp_1923": float(g1923["wdi_gfcf_gdp"].mean()),
            "fdi_gdp_0023": float(g0023["wdi_fdi_inflow_gdp"].mean()),
            "gov_eff_1923": float(g1923["wdi_gov_eff"].mean()),
            "rule_of_law_1923": float(g1923["wdi_rule_of_law"].mean()),
            "rgdp_pc_2000": init_rgdp,
            "ln_rgdp_pc_2000": np.log(init_rgdp) if np.isfinite(init_rgdp) and init_rgdp > 0 else np.nan,
            "rgdp_pc_growth_0023": rgdp_g,
            "lprod_growth_0023": lprod_g,
            "cit_rate_0023_mean": float(g0023["cit_statutory_pct"].mean()),
            "tax_wedge_0023_mean": float(g0023["tax_wedge_avg_100"].mean()),
            "rev_total_0023_mean": float(g0023["rev_total_tax_gdp"].mean()),
            "share_cit_0023": float(g0023["share_cit"].mean()),
            "share_pit_0023": float(g0023["share_pit"].mean()),
            "share_ssc_0023": float(g0023["share_ssc"].mean()),
            "share_goods_0023": float(g0023["share_goods"].mean()),
            "share_prop_0023": float(g0023["share_prop"].mean()),
        })
    cs = pd.DataFrame(cs_rows)
    cs["ln_gdphrs_1923"] = np.log(cs["gdp_per_hour_1923"].where(cs["gdp_per_hour_1923"] > 0))
    cs["ln_rgdp_pc_1923"] = np.log(cs["rgdp_pc_1923"].where(cs["rgdp_pc_1923"] > 0))
    cs["ln_cit_base_1923"] = np.log(cs["implied_cit_base_1923"].where(cs["implied_cit_base_1923"] > 0))
    cs.to_csv(OUT_DIR / "oecd38_tax_productivity_cross_section.csv", index=False)

    # =========================================================================
    # TEST 1: HARDENED CORPORATE TAX ELASTICITIES (EXCL. EST/LVA + DIRECT LOG-REV + PLACEBO)
    # =========================================================================
    p0023 = df[(df["year"] >= 2000) & (df["year"] <= 2023)].copy()
    p_no_oil = p0023[~p0023["iso3"].isin(OIL_CIT)].copy()
    p_clean33 = p0023[~p0023["iso3"].isin(PROFIT_HUBS | OIL_CIT)].copy()
    p_accrual31 = p0023[~p0023["iso3"].isin(PROFIT_HUBS | OIL_CIT | DISTRIB_CIT)].copy()
    p_accrual30_nohun = p_accrual31[p_accrual31["iso3"] != "HUN"].copy()

    # Direct log-revenue elasticity d ln(rev_cit) / d ln(cit_rate) — ZERO mechanical division bias!
    # Under zero base response, elasticity = +1.0; elasticity < 1.0 measures (1 + base elasticity).
    dir_rev_elast_31 = fit_2wfe_cluster(p_accrual31, "ln_rev_cit", ["ln_cit_rate"])
    dir_rev_elast_30 = fit_2wfe_cluster(p_accrual30_nohun, "ln_rev_cit", ["ln_cit_rate"])
    dir_rev_fd0_31 = fit_fd_lags(p_accrual31, "ln_rev_cit", "ln_cit_rate", lags=0)
    dir_rev_fd2_31 = fit_fd_lags(p_accrual31, "ln_rev_cit", "ln_cit_rate", lags=2)
    # Exact test of H0: direct log-revenue elasticity == 1.0 (zero base expansion)
    b_el = dir_rev_elast_31["coefs"]["ln_cit_rate"]["beta"]
    se_el = dir_rev_elast_31["coefs"]["ln_cit_rate"]["se"]
    t_vs_1 = (b_el - 1.0) / se_el
    p_vs_1 = float(2.0 * stats.t.sf(abs(t_vs_1), df=dir_rev_elast_31["n_countries"] - 1))

    # Semi-elasticity ln(base) on CIT rate (excluding distributed-only EST/LVA & sensitivity excl. HUN)
    cit_base_31 = fit_2wfe_cluster(p_accrual31, "ln_cit_base", ["cit_statutory_pct"])
    cit_base_30 = fit_2wfe_cluster(p_accrual30_nohun, "ln_cit_base", ["cit_statutory_pct"])
    cit_base_33_legacy = fit_2wfe_cluster(p_clean33, "ln_cit_base", ["cit_statutory_pct"])
    cit_base_fd2_31 = fit_fd_lags(p_accrual31, "ln_cit_base", "cit_statutory_pct", lags=2)

    # Shuffled-revenue placebo (fixed seed) quantifying mechanical -1/tau bias in ln(R/tau) ~ tau
    rng = np.random.default_rng(42)
    p_plac = p_accrual31[["iso3", "year", "rev_cit_gdp", "cit_statutory_pct"]].dropna().copy()
    p_plac["rev_shuf"] = p_plac.groupby("iso3")["rev_cit_gdp"].transform(lambda x: rng.permutation(x.values))
    p_plac["ln_base_shuf"] = np.log((p_plac["rev_shuf"] / (p_plac["cit_statutory_pct"] / 100.0)).where(p_plac["rev_shuf"] > 0))
    placebo_div_bias = fit_2wfe_cluster(p_plac, "ln_base_shuf", ["cit_statutory_pct"])

    # Quadratic Laffer check (accrual 31) & Cross-Sectional Null
    cit_quad_31 = fit_2wfe_cluster(p_accrual31, "rev_cit_gdp", ["cit_statutory_pct", "cit_sq"])
    cs_accrual31 = cs[~cs["iso3"].isin(PROFIT_HUBS | OIL_CIT | DISTRIB_CIT)].copy()
    cs_cit_base_31 = fit_hc3_t(cs_accrual31, "ln_cit_base_1923", ["cit_rate_1923", "gov_eff_1923"])

    # Annual trends 2000 -> 2019 (pre-windfall) AND 2000 -> 2023 (post-windfall)
    cit_yr = p_no_oil.groupby("year").agg(
        n=("cit_statutory_pct", "count"),
        mean_cit_rate=("cit_statutory_pct", "mean"),
        mean_cit_rev_gdp=("rev_cit_gdp", "mean"),
        mean_cit_base_gdp=("implied_cit_base_gdp", "mean"),
        mean_total_tax_gdp=("rev_total_tax_gdp", "mean"),
        mean_tax_wedge=("tax_wedge_avg_100", "mean"),
    ).reset_index()
    cit_yr.to_csv(OUT_DIR / "oecd_annual_laffer_trends_2000_2023.csv", index=False)

    # =========================================================================
    # TEST 2: BROAD PIT & LABOR WEDGE LAFFER CONTRAST (LEFT OF PEAK)
    # =========================================================================
    pit_lin_2wfe = fit_2wfe_cluster(p0023, "rev_pit_gdp", ["pit_top_statutory_pct"])
    pit_quad_2wfe = fit_2wfe_cluster(p0023, "rev_pit_gdp", ["pit_top_statutory_pct", "pit_top_sq"])
    pit_quad_b1 = pit_quad_2wfe["coefs"]["pit_top_statutory_pct"]["beta"]
    pit_quad_b2 = pit_quad_2wfe["coefs"]["pit_top_sq"]["beta"]
    pit_implied_peak = round(-pit_quad_b1 / (2.0 * pit_quad_b2), 1) if pit_quad_b2 < 0 and pit_quad_b1 > 0 else None
    tw_rev_cs = fit_hc3_t(cs, "rev_total_tax_1923", ["tax_wedge_100_1923"])
    tw_rev_2wfe = fit_2wfe_cluster(p0023, "rev_total_tax_gdp", ["tax_wedge_avg_100"])
    r_tw_rev, p_tw_rev = stats.pearsonr(cs["tax_wedge_100_1923"], cs["rev_total_tax_1923"])

    # =========================================================================
    # TEST 3: PRESCOTT (2004) COMBINED WEDGE & HOURS vs KLEVEN (2014) LFP (SYMMETRIC!)
    # =========================================================================
    r_hrs_tw, p_hrs_tw = stats.pearsonr(cs["tax_wedge_100_1923"], cs["hours_worked_1923"])
    r_hrs_eff, p_hrs_eff = stats.pearsonr(cs["prescott_eff_wedge_1923"], cs["hours_worked_1923"])
    r_lfp_tw, p_lfp_tw = stats.pearsonr(cs["tax_wedge_100_1923"], cs["lfp_15_64_1923"])

    # Controlling for ln_rgdp_pc_1923 (free of ln_gdphrs division bias!) AND ln_gdphrs_1923
    hrs_cs_gdphrs = fit_hc3_t(cs, "hours_worked_1923", ["tax_wedge_100_1923", "ln_gdphrs_1923", "gov_eff_1923"])
    hrs_cs_rgdppc = fit_hc3_t(cs, "hours_worked_1923", ["tax_wedge_100_1923", "ln_rgdp_pc_1923", "gov_eff_1923"])
    hrs_cs_prescott_eff = fit_hc3_t(cs, "hours_worked_1923", ["prescott_eff_wedge_1923", "ln_rgdp_pc_1923", "gov_eff_1923"])
    hrs_cs_marg = fit_hc3_t(cs, "hours_worked_1923", ["tax_wedge_marg100_1923", "ln_gdphrs_1923", "gov_eff_1923"])
    # Symmetric Core West-21, Europe-26, Excl COL/CHL NTCP, 2WFE, and FD checks!
    cs_west = cs[cs["iso3"].isin(CORE_WEST)].copy()
    cs_eur = cs[cs["iso3"].isin(EUROPE26)].copy()
    cs_no_ntcp = cs[~cs["iso3"].isin({"COL", "CHL"})].copy()
    hrs_west_gdphrs = fit_hc3_t(cs_west, "hours_worked_1923", ["tax_wedge_100_1923", "ln_gdphrs_1923", "gov_eff_1923"])
    hrs_west_rgdppc = fit_hc3_t(cs_west, "hours_worked_1923", ["tax_wedge_100_1923", "ln_rgdp_pc_1923", "gov_eff_1923"])
    hrs_eur_gdphrs = fit_hc3_t(cs_eur, "hours_worked_1923", ["tax_wedge_100_1923", "ln_gdphrs_1923", "gov_eff_1923"])
    hrs_no_ntcp = fit_hc3_t(cs_no_ntcp, "hours_worked_1923", ["tax_wedge_100_1923", "ln_gdphrs_1923", "gov_eff_1923"])
    hrs_2wfe = fit_2wfe_cluster(df, "annual_hours_worked", ["tax_wedge_avg_100", "ln_gdphrs"])
    hrs_fd = fit_fd_lags(df, "annual_hours_worked", "tax_wedge_avg_100", lags=0)
    lfp_cs_ctrl = fit_hc3_t(cs, "lfp_15_64_1923", ["tax_wedge_100_1923", "ln_rgdp_pc_1923", "gov_eff_1923"])
    lfp_2wfe = fit_2wfe_cluster(df, "wdi_lfp_15_64", ["tax_wedge_avg_100", "ln_rgdp_pc"])

    # =========================================================================
    # TEST 4: GROWTH, PRODUCTIVITY & INVESTMENT (FIXED LAGGED CONTIGUOUS 2WFE!)
    # =========================================================================
    cs_no_hubs = cs[~cs["iso3"].isin({"IRL", "LUX"})].copy()
    g_tot_nohub = fit_hc3_t(cs_no_hubs, "rgdp_pc_growth_0023", ["rev_total_0023_mean", "ln_rgdp_pc_2000", "gov_eff_1923"])
    g_cit_nohub = fit_hc3_t(cs_no_hubs, "rgdp_pc_growth_0023", ["cit_rate_0023_mean", "rev_total_0023_mean", "ln_rgdp_pc_2000", "gov_eff_1923"])
    lp_cit_nohub = fit_hc3_t(cs_no_hubs, "lprod_growth_0023", ["cit_rate_0023_mean", "rev_total_0023_mean", "ln_rgdp_pc_2000", "gov_eff_1923"])
    g_cit_west = fit_hc3_t(cs_west, "rgdp_pc_growth_0023", ["cit_rate_0023_mean", "rev_total_0023_mean", "ln_rgdp_pc_2000", "gov_eff_1923"])
    lp_cit_west = fit_hc3_t(cs_west, "lprod_growth_0023", ["cit_rate_0023_mean", "rev_total_0023_mean", "ln_rgdp_pc_2000", "gov_eff_1923"])

    # FIXED contiguous lagged 2WFE (cit_{t-1}, ln_y_{t-1}, dyr == 1) — eliminates contemporaneous endogeneity!
    p_lag = p_accrual31.sort_values(["iso3", "year"]).copy()
    p_lag["dyr"] = p_lag.groupby("iso3")["year"].diff()
    p_lag["rgdp_g1"] = np.where(p_lag["dyr"] == 1, p_lag.groupby("iso3")["ln_rgdp_pc"].diff() * 100.0, np.nan)
    p_lag["cit_lag1"] = np.where(p_lag["dyr"] == 1, p_lag.groupby("iso3")["cit_statutory_pct"].shift(1), np.nan)
    p_lag["ln_rgdp_lag1"] = np.where(p_lag["dyr"] == 1, p_lag.groupby("iso3")["ln_rgdp_pc"].shift(1), np.nan)
    p_lag["ln_gdphrs_lag1"] = np.where(p_lag["dyr"] == 1, p_lag.groupby("iso3")["ln_gdphrs"].shift(1), np.nan)
    g_cit_2wfe_lag = fit_2wfe_cluster(p_lag, "rgdp_g1", ["cit_lag1", "ln_rgdp_lag1"])
    lp_cit_2wfe_lag = fit_2wfe_cluster(p_lag, "gdphrs_growth_pct", ["cit_lag1", "ln_gdphrs_lag1"])

    mix_growth_nohub = fit_hc3_t(cs_no_hubs, "rgdp_pc_growth_0023", ["share_cit_0023", "share_pit_0023", "share_ssc_0023", "share_prop_0023", "rev_total_0023_mean", "ln_rgdp_pc_2000", "gov_eff_1923"])
    gfcf_cit_cs = fit_hc3_t(cs_no_hubs, "gfcf_gdp_1923", ["cit_rate_1923", "gov_eff_1923", "ln_rgdp_pc_2000"])
    gfcf_emtr_cs = fit_hc3_t(cs_no_hubs, "gfcf_gdp_1923", ["cit_emtr_1923", "gov_eff_1923", "ln_rgdp_pc_2000"])
    gfcf_cit_2wfe = fit_2wfe_cluster(p_lag, "wdi_gfcf_gdp", ["cit_lag1", "ln_rgdp_lag1"])
    fdi_cit_nohub = fit_hc3_t(cs_no_hubs, "fdi_gdp_0023", ["cit_rate_0023_mean", "gov_eff_1923"])

    # Eurostat EU-27 Independent Cross-Check (using harvested eurostat_fiscal_prod_panel.csv!)
    eu_sub = df[df["eu_total_tax_gdp"].notna() & df["eu_gfcf_gdp"].notna() & (df["year"] >= 2005) & (df["year"] <= 2023)].copy()
    eu_gfcf_2wfe = fit_2wfe_cluster(eu_sub, "eu_gfcf_gdp", ["eu_total_tax_gdp"])
    eu_cit_corr_df = eu_sub[eu_sub["year"] == 2023][["iso3", "rev_cit_gdp", "eu_cit_rev_gdp"]].dropna()
    eu_oecd_cit_r = float(stats.pearsonr(eu_cit_corr_df["rev_cit_gdp"], eu_cit_corr_df["eu_cit_rev_gdp"])[0]) if len(eu_cit_corr_df) >= 5 else np.nan

    # =========================================================================
    # TEST 5: ARCHETYPES & INDIVIDUAL (T_4210) vs CORPORATE (T_4220) WEALTH TAX
    # =========================================================================
    scorecard_12 = cs[cs["iso3"].isin(["IRL", "EST", "CHE", "USA", "GBR", "SWE", "DNK", "NLD", "DEU", "ESP", "FRA", "ITA"])].sort_values("cit_rate_1923")
    scorecard_12.to_csv(OUT_DIR / "oecd_12country_scorecard.csv", index=False)

    w23 = df[df["year"] == 2023]
    ind_wt = []
    if "rev_net_wealth_ind_gdp" in w23.columns:
        for _, r in w23[w23["rev_net_wealth_ind_gdp"] > 0.05].sort_values("rev_net_wealth_ind_gdp", ascending=False).iterrows():
            ind_wt.append({"iso3": r["iso3"], "country": r["country"], "rev_net_wealth_ind_gdp": round(float(r["rev_net_wealth_ind_gdp"]), 3)})
    corp_wt = []
    if "rev_net_wealth_corp_gdp" in w23.columns:
        for _, r in w23[w23["rev_net_wealth_corp_gdp"] > 0.05].sort_values("rev_net_wealth_corp_gdp", ascending=False).iterrows():
            corp_wt.append({"iso3": r["iso3"], "country": r["country"], "rev_net_wealth_corp_gdp": round(float(r["rev_net_wealth_corp_gdp"]), 3)})

    def bm_row(iso: str) -> dict[str, Any]:
        r = cs[cs["iso3"] == iso].iloc[0]
        return {
            "cit": round(float(r["cit_rate_1923"]), 2),
            "cit_rev_gdp": round(float(r["rev_cit_1923"]), 2),
            "vat_rev_gdp": round(float(r["rev_vat_1923"]), 2),
            "wedge": round(float(r["tax_wedge_100_1923"]), 2),
            "prescott_eff_wedge": round(float(r["prescott_eff_wedge_1923"]), 2),
            "total_tax": round(float(r["rev_total_tax_1923"]), 2),
            "hours": round(float(r["hours_worked_1923"]), 0),
            "lprod_g": round(float(r["lprod_growth_0023"]), 2),
        }

    summary = {
        "module": "03_oecd_eu_laffer_wedge_productivity_audit_v2",
        "n_oecd_countries": int(cs["iso3"].nunique()),
        "oecd_cit_trend": {
            "year_2000_mean_cit_pct": round(float(cit_yr.loc[cit_yr["year"] == 2000, "mean_cit_rate"].iloc[0]), 2),
            "year_2019_mean_cit_pct": round(float(cit_yr.loc[cit_yr["year"] == 2019, "mean_cit_rate"].iloc[0]), 2),
            "year_2023_mean_cit_pct": round(float(cit_yr.loc[cit_yr["year"] == 2023, "mean_cit_rate"].iloc[0]), 2),
            "year_2000_mean_cit_rev_gdp": round(float(cit_yr.loc[cit_yr["year"] == 2000, "mean_cit_rev_gdp"].iloc[0]), 2),
            "year_2019_mean_cit_rev_gdp": round(float(cit_yr.loc[cit_yr["year"] == 2019, "mean_cit_rev_gdp"].iloc[0]), 2),
            "year_2023_mean_cit_rev_gdp": round(float(cit_yr.loc[cit_yr["year"] == 2023, "mean_cit_rev_gdp"].iloc[0]), 2),
            "year_2000_mean_cit_base_gdp": round(float(cit_yr.loc[cit_yr["year"] == 2000, "mean_cit_base_gdp"].iloc[0]), 2),
            "year_2019_mean_cit_base_gdp": round(float(cit_yr.loc[cit_yr["year"] == 2019, "mean_cit_base_gdp"].iloc[0]), 2),
            "year_2023_mean_cit_base_gdp": round(float(cit_yr.loc[cit_yr["year"] == 2023, "mean_cit_base_gdp"].iloc[0]), 2),
        },
        "test1_corporate_laffer": {
            "direct_ln_rev_on_ln_cit_accrual31": dir_rev_elast_31,
            "direct_ln_rev_h0_unit_elast_t": round(float(t_vs_1), 3),
            "direct_ln_rev_h0_unit_elast_p": round(p_vs_1, 5),
            "direct_ln_rev_on_ln_cit_accrual30_nohun": dir_rev_elast_30,
            "direct_ln_rev_fd0_accrual31": dir_rev_fd0_31,
            "direct_ln_rev_fd_lags0_2_accrual31": dir_rev_fd2_31,
            "cit_base_semielast_2wfe_accrual31": cit_base_31,
            "cit_base_semielast_2wfe_accrual30_nohun": cit_base_30,
            "cit_base_semielast_2wfe_legacy33_incl_est_lva": cit_base_33_legacy,
            "cit_base_semielast_fd_lags0_2_accrual31": cit_base_fd2_31,
            "shuffled_revenue_division_bias_placebo": placebo_div_bias,
            "panel_2wfe_accrual31_quad": cit_quad_31,
            "cit_base_cs_accrual31": cs_cit_base_31,
        },
        "test2_broad_pit_and_wedge_laffer": {
            "pit_top_linear_2wfe": pit_lin_2wfe,
            "pit_top_quad_2wfe": pit_quad_2wfe,
            "pit_top_implied_peak_pct": pit_implied_peak,
            "wedge_vs_total_tax_cs_r": round(float(r_tw_rev), 4),
            "wedge_vs_total_tax_cs_p": round(float(p_tw_rev), 5),
            "wedge_vs_total_tax_cs_ols": tw_rev_cs,
            "wedge_vs_total_tax_2wfe": tw_rev_2wfe,
        },
        "test3_prescott_hours_vs_kleven_lfp": {
            "n_cs": int(len(cs)),
            "hours_vs_wedge_r": round(float(r_hrs_tw), 4),
            "hours_vs_wedge_p": round(float(p_hrs_tw), 5),
            "hours_vs_prescott_eff_wedge_r": round(float(r_hrs_eff), 4),
            "hours_vs_prescott_eff_wedge_p": round(float(p_hrs_eff), 5),
            "lfp_vs_wedge_r": round(float(r_lfp_tw), 4),
            "lfp_vs_wedge_p": round(float(p_lfp_tw), 5),
            "hours_cs_ctrl_gdphrs": hrs_cs_gdphrs,
            "hours_cs_ctrl_rgdppc": hrs_cs_rgdppc,
            "hours_cs_prescott_eff_ctrl_rgdppc": hrs_cs_prescott_eff,
            "hours_cs_marginal_wedge": hrs_cs_marg,
            "hours_west21_ctrl_gdphrs": hrs_west_gdphrs,
            "hours_west21_ctrl_rgdppc": hrs_west_rgdppc,
            "hours_europe26_ctrl_gdphrs": hrs_eur_gdphrs,
            "hours_excl_col_chl_ntcp": hrs_no_ntcp,
            "hours_2wfe": hrs_2wfe,
            "hours_fd": hrs_fd,
            "lfp_cs_controlled": lfp_cs_ctrl,
            "lfp_2wfe": lfp_2wfe,
        },
        "test4_tax_mix_growth_productivity": {
            "growth_total_tax_nohub": g_tot_nohub,
            "growth_cit_nohub": g_cit_nohub,
            "lprod_cit_nohub": lp_cit_nohub,
            "growth_cit_core_west21": g_cit_west,
            "lprod_cit_core_west21": lp_cit_west,
            "growth_cit_2wfe_lagged_accrual31": g_cit_2wfe_lag,
            "lprod_cit_2wfe_lagged_accrual31": lp_cit_2wfe_lag,
            "tax_mix_growth_nohub_vs_goods": mix_growth_nohub,
            "gfcf_cit_cs_nohub": gfcf_cit_cs,
            "gfcf_emtr_cs_nohub": gfcf_emtr_cs,
            "gfcf_cit_2wfe_lagged": gfcf_cit_2wfe,
            "fdi_cit_nohub": fdi_cit_nohub,
            "eurostat_eu_gfcf_2wfe": eu_gfcf_2wfe,
            "eurostat_vs_oecd_cit_rev_2023_r": round(eu_oecd_cit_r, 4),
        },
        "test5_archetypes_and_wealth_tax": {
            "ireland_gni_to_gdp_ratio": float(cs.loc[cs["iso3"] == "IRL", "gni_to_gdp_ratio"].iloc[0]),
            "spain_vs_nordic_benchmarks": {k: bm_row(k) for k in ["ESP", "EST", "SWE", "FRA", "IRL"]},
            "oecd_individual_net_wealth_tax_T4210_2023": ind_wt,
            "oecd_corporate_net_wealth_tax_T4220_2023": corp_wt,
        },
    }
    (OUT_DIR / "module03_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    tr = summary["oecd_cit_trend"]
    print(f"  CIT Trend excl. NOR: 2000={tr['year_2000_mean_cit_pct']}% (rev {tr['year_2000_mean_cit_rev_gdp']}%) -> 2019={tr['year_2019_mean_cit_pct']}% (rev {tr['year_2019_mean_cit_rev_gdp']}%) -> 2023={tr['year_2023_mean_cit_pct']}% (rev {tr['year_2023_mean_cit_rev_gdp']}%)")
    print(f"  Accrual-31 Direct ln(rev)~ln(cit): elast={b_el:.3f} (p={dir_rev_elast_31['coefs']['ln_cit_rate']['p_t_cluster']:.5f}; H0=1.0 p={p_vs_1:.5f}) | FD 0-2 lag cum={dir_rev_fd2_31['cum_beta']:.3f}")
    print(f"  Accrual-31 Semi-Elast: 2WFE={cit_base_31['coefs']['cit_statutory_pct']} | Excl HUN(30)={cit_base_30['coefs']['cit_statutory_pct']} | Shuffled-R placebo={placebo_div_bias['coefs']['cit_statutory_pct']}")
    print(f"  Lagged 2WFE Growth (Accrual-31): CIT->GDPg={g_cit_2wfe_lag['coefs']['cit_lag1']} | CIT->LProd={lp_cit_2wfe_lag['coefs']['cit_lag1']}")
    print(f"  Prescott Hours: EffWedge+rgdppc={hrs_cs_prescott_eff['coefs']['prescott_eff_wedge_1923']} | West21(gdphrs)={hrs_west_gdphrs['coefs']['tax_wedge_100_1923']} | West21(rgdppc)={hrs_west_rgdppc['coefs']['tax_wedge_100_1923']} | Eur26={hrs_eur_gdphrs['coefs']['tax_wedge_100_1923']} | FD={hrs_fd['coefs']['dx0']}")
    print(f"  Individual Net Wealth Tax T_4210 (2023): {ind_wt}")
    print(f"  Corporate Net Wealth Tax T_4220 (2023): {corp_wt}")


if __name__ == "__main__":
    main()
