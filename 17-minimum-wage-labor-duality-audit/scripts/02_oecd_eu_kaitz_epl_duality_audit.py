#!/usr/bin/env python3
"""
Module 02 (#17 Minimum Wages, Labor Duality & Youth Unemployment Audit — v2.0 Peer-Review Hardened):
Scale 1 — Cross-National OECD & European Institutional Audit (1995-2025).

v2.0 Peer-Review Hardening (Resolving R2A C3, M1, M2 & R2B C3, M2):
  1. ZERO mid-series provider splicing: Full-OECD 2WFE (2000-2024) uses 100% uniform World Bank/ILO
     unemployment + pure OECD MIN2AVE Kaitz (never splicing Eurostat onto WB/ILO mid-series, and never
     substituting Eurostat B-N Kaitz for Malta into OECD MIN2AVE archetypes/regressions).
  2. Explicit EU-Harmonized 2WFE sensitivity (pure Eurostat LFS une_rt_a, 2009-2024) AND business-cycle-
     controlled 2WFE (+ real GDP growth & + total unemployment controls) AND excluding US federal-only floor.
  3. Proper explicit `year - lag_x` merge computed BEFORE filtering 2000-2024 (retains all 21 year-2000
     observations without silent truncation).
  4. Honest disclosure of ALL OECD EPL duality regressions (both VERSION1 and VERSION4 2019 methodology
     sensitivity), column-specific N counts in Table 1, and exact EPL/CBC vintage disclosure (HRV 2015 EPL;
     CBC latest 2016-2024).
  5. Explicit Spain Kaitz sensitivity comparing OECD MIN2AVE full-time median (52.32%, 2022-24) vs.
     Eurostat earn_mw_avgr2 NACE B-N median (62.17%, 2022-24; 65.9% in 2024).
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
PROC = ROOT / "data" / "processed"
OUT = PROC / "module02_oecd_eu"
OUT.mkdir(parents=True, exist_ok=True)

# 38 Advanced OECD + EU-27 economies (27 EU + NOR, CHE, ISL + 8 non-EU advanced OECD)
EU27_EFTA = [
    "AUT", "BEL", "BGR", "HRV", "CYP", "CZE", "DNK", "EST", "FIN", "FRA", "DEU", "GRC",
    "HUN", "IRL", "ITA", "LVA", "LTU", "LUX", "MLT", "NLD", "POL", "PRT", "ROU", "SVK",
    "SVN", "ESP", "SWE", "NOR", "CHE", "ISL",
]
ANGLO_ADV_OECD = ["GBR", "USA", "CAN", "AUS", "NZL", "JPN", "KOR", "ISR"]
PRIMARY_38 = EU27_EFTA + ANGLO_ADV_OECD
NO_STATUTORY_MW = {"AUT", "CHE", "DNK", "FIN", "ISL", "ITA", "NOR", "SWE"}

ISO3_NAMES = {
    "AUT": "Austria", "BEL": "Belgium", "BGR": "Bulgaria", "HRV": "Croatia", "CYP": "Cyprus",
    "CZE": "Czechia", "DNK": "Denmark", "EST": "Estonia", "FIN": "Finland", "FRA": "France",
    "DEU": "Germany", "GRC": "Greece", "HUN": "Hungary", "IRL": "Ireland", "ITA": "Italy",
    "LVA": "Latvia", "LTU": "Lithuania", "LUX": "Luxembourg", "MLT": "Malta", "NLD": "Netherlands",
    "POL": "Poland", "PRT": "Portugal", "ROU": "Romania", "SVK": "Slovakia", "SVN": "Slovenia",
    "ESP": "Spain", "SWE": "Sweden", "NOR": "Norway", "CHE": "Switzerland", "ISL": "Iceland",
    "GBR": "United Kingdom", "USA": "United States", "CAN": "Canada", "AUS": "Australia",
    "NZL": "New Zealand", "JPN": "Japan", "KOR": "South Korea", "ISR": "Israel",
}


def ols_hc3(df: pd.DataFrame, y_col: str, x_cols: list[str], sample_universe: list[str]) -> dict[str, Any]:
    sub = df.dropna(subset=[y_col] + x_cols).copy()
    kept = sorted(sub["iso3"].unique().tolist())
    dropped = sorted(set(sample_universe) - set(kept))
    n = len(sub)
    X = sm.add_constant(sub[x_cols].astype(float))
    y = sub[y_col].astype(float)
    fit = sm.OLS(y, X).fit(cov_type="HC3")
    dof = int(fit.df_resid)
    coefs = {}
    for xc in x_cols:
        b = float(fit.params[xc])
        se = float(fit.bse[xc])
        tval = b / se if se > 0 else np.nan
        pval = float(2.0 * stats.t.sf(abs(tval), df=dof)) if np.isfinite(tval) and dof > 0 else np.nan
        coefs[xc] = {"beta": round(b, 4), "se_hc3": round(se, 4), "t_stat": round(float(tval), 3), "p_value_t": round(pval, 4)}
    out: dict[str, Any] = {
        "n": int(n),
        "df_resid": dof,
        "r2": round(float(fit.rsquared), 4),
        "adj_r2": round(float(fit.rsquared_adj), 4),
        "coefs": coefs,
        "dropped_countries": dropped,
    }
    if len(x_cols) == 1:
        r, p_r = stats.pearsonr(sub[x_cols[0]], sub[y_col])
        rho, p_rho = stats.spearmanr(sub[x_cols[0]], sub[y_col])
        out["pearson_r"] = round(float(r), 4)
        out["pearson_p"] = round(float(p_r), 4)
        out["spearman_rho"] = round(float(rho), 4)
        out["spearman_p"] = round(float(p_rho), 4)
    return out


def twfe_clustered(
    panel: pd.DataFrame,
    y_col: str,
    x_col: str,
    year_min: int,
    year_max: int,
    universe: list[str],
    lag_x: int = 0,
    controls: list[str] | None = None,
) -> dict[str, Any]:
    """2WFE with explicit year-based lag merge BEFORE year filtering, country-clustered SEs
    (use_correction=True), Student-t p-values (df = G - 1), and optional macro controls."""
    ctrls = controls or []
    df = panel[panel["iso3"].isin(universe)].copy()
    x_use = x_col
    if lag_x > 0:
        x_use = f"{x_col}_lag{lag_x}"
        lag_df = df[["iso3", "year", x_col]].dropna().copy()
        lag_df["year"] = lag_df["year"] + lag_x
        lag_df = lag_df.rename(columns={x_col: x_use})
        df = df.merge(lag_df, on=["iso3", "year"], how="left")

    df = df[df["year"].between(year_min, year_max)].copy()
    req = [y_col, x_use] + ctrls
    sub = df.dropna(subset=req).copy()
    cnt = sub.groupby("iso3")[y_col].count()
    valid_iso = sorted(cnt[cnt >= 3].index.tolist())
    sub = sub[sub["iso3"].isin(valid_iso)].copy()
    dropped = sorted(set(universe) - set(valid_iso))
    n_obs = len(sub)
    n_c = len(valid_iso)
    if n_c < 4 or n_obs < 20:
        return {"n_obs": n_obs, "n_countries": n_c, "dropped_countries": dropped, "error": "insufficient_sample"}

    fe_c = pd.get_dummies(sub["iso3"], prefix="c", drop_first=True, dtype=float)
    fe_y = pd.get_dummies(sub["year"], prefix="y", drop_first=True, dtype=float)
    X = pd.concat([pd.Series(1.0, index=sub.index, name="const"), sub[[x_use] + ctrls].astype(float), fe_c, fe_y], axis=1)
    y = sub[y_col].astype(float)
    fit = sm.OLS(y, X).fit(
        cov_type="cluster",
        cov_kwds={"groups": sub["iso3"], "use_correction": True},
    )
    b = float(fit.params[x_use])
    se = float(fit.bse[x_use])
    tval = b / se if se > 0 else np.nan
    pval = float(2.0 * stats.t.sf(abs(tval), df=n_c - 1)) if np.isfinite(tval) else np.nan
    return {
        "y": y_col,
        "x": x_use,
        "controls": ctrls,
        "years": f"{year_min}-{year_max}",
        "n_obs": int(n_obs),
        "n_countries": int(n_c),
        "df_clusters": int(n_c - 1),
        "beta": round(b, 4),
        "se_cluster": round(se, 4),
        "t_stat": round(float(tval), 3),
        "p_value_cluster_t": round(pval, 4),
        "r2_overall": round(float(fit.rsquared), 4),
        "dropped_countries": dropped,
    }


def assign_archetype(row: pd.Series) -> str:
    iso = row["iso3"]
    k = row["oecd_kaitz_median_pct"]
    if iso in NO_STATUTORY_MW:
        return "Zero Statutory MW (High-CBA Nordic/Alpine)"
    if pd.isna(k):
        return "Statutory MW (OECD MIN2AVE N/A)"
    if k >= 55.0:
        return "High-Kaitz Statutory (>=55%)"
    if k >= 48.0:
        return "Moderate-Kaitz Statutory (48-55%)"
    return "Low-Kaitz Statutory (<48%)"


def main() -> None:
    panel = pd.read_csv(PROC / "oecd_eu_labor_panel_1995_2025.csv")
    p38 = panel[panel["iso3"].isin(PRIMARY_38)].copy()

    # 2022-2024 cross-section strictly keeping pure OECD MIN2AVE Kaitz separate from Eurostat B-N Kaitz!
    rec = p38[p38["year"].between(2022, 2024)].groupby("iso3", as_index=False).agg(
        oecd_kaitz_median_pct=("oecd_kaitz_median_pct", "mean"),
        oecd_kaitz_mean_pct=("oecd_kaitz_mean_pct", "mean"),
        es_mw_pct_median=("es_mw_pct_median", "mean"),
        es_mw_eur_month=("es_mw_eur_month", "mean"),
        unemp_youth_pct=("unemp_youth_cs_pct", "mean"),
        unemp_total_pct=("unemp_total_cs_pct", "mean"),
        wb_unemp_youth_ilo_pct=("wb_unemp_youth_ilo_pct", "mean"),
        wb_unemp_total_ilo_pct=("wb_unemp_total_ilo_pct", "mean"),
        es_unemp_youth_pct=("es_unemp_youth_pct", "mean"),
        es_unemp_total_pct=("es_unemp_total_pct", "mean"),
        es_temp_total_pct=("es_temp_total_pct", "mean"),
        es_temp_youth_pct=("es_temp_youth_pct", "mean"),
        es_neet_15_29_pct=("es_neet_15_29_pct", "mean"),
        oecd_p50_p10_ratio=("oecd_p50_p10_ratio", "mean"),
        oecd_p90_p10_ratio=("oecd_p90_p10_ratio", "mean"),
        wb_emp_pop_15plus_pct=("wb_emp_pop_15plus_pct", "mean"),
    )

    epl_latest = (
        p38.dropna(subset=["oecd_epl_regular"])
        .sort_values("year")
        .groupby("iso3", as_index=False)
        .last()[["iso3", "year", "oecd_epl_regular", "oecd_epl_temp", "oecd_epl_duality_gap", "oecd_epl_regular_v4", "oecd_epl_temp_v4", "oecd_epl_duality_gap_v4"]]
        .rename(columns={"year": "epl_year"})
    )
    cbc_latest = (
        p38.dropna(subset=["oecd_cbc_pct"])
        .sort_values("year")
        .groupby("iso3", as_index=False)
        .last()[["iso3", "year", "oecd_cbc_pct"]]
        .rename(columns={"year": "cbc_year"})
    )
    p50_latest = (
        p38[p38["year"] >= 2018].dropna(subset=["oecd_p50_p10_ratio"])
        .sort_values("year")
        .groupby("iso3", as_index=False)
        .last()[["iso3", "oecd_p50_p10_ratio"]]
        .rename(columns={"oecd_p50_p10_ratio": "p50_p10_latest"})
    )

    cs = rec.merge(epl_latest, on="iso3", how="left").merge(cbc_latest, on="iso3", how="left").merge(p50_latest, on="iso3", how="left")
    cs["oecd_p50_p10_ratio"] = cs["oecd_p50_p10_ratio"].combine_first(cs["p50_p10_latest"])
    cs = cs.drop(columns=["p50_p10_latest"])
    cs["country"] = cs["iso3"].map(ISO3_NAMES)
    cs["is_eu_efta"] = cs["iso3"].isin(EU27_EFTA)
    cs["has_statutory_mw"] = ~cs["iso3"].isin(NO_STATUTORY_MW)
    cs["archetype"] = cs.apply(assign_archetype, axis=1)
    cs = cs.sort_values("unemp_youth_pct", ascending=False).reset_index(drop=True)
    cs.to_csv(OUT / "oecd_eu_38country_labor_scorecard_2022_2024.csv", index=False)

    # Pure OECD MIN2AVE 4-archetype summary (36 economies; explicitly excluding CYP [2023 MW, Kaitz N/A] & MLT [Eurostat B-N only]!)
    arch_order = [
        "Zero Statutory MW (High-CBA Nordic/Alpine)",
        "Low-Kaitz Statutory (<48%)",
        "Moderate-Kaitz Statutory (48-55%)",
        "High-Kaitz Statutory (>=55%)",
    ]
    arch_rows = []
    for a in arch_order:
        g = cs[cs["archetype"] == a]
        arch_rows.append({
            "archetype": a,
            "n_countries": int(len(g)),
            "n_eu_efta_neet_temp": int(g["es_neet_15_29_pct"].notna().sum()),
            "n_epl": int(g["oecd_epl_regular"].notna().sum()),
            "n_cbc": int(g["oecd_cbc_pct"].notna().sum()),
            "countries": sorted(g["iso3"].tolist()),
            "mean_kaitz_pct": round(float(g["oecd_kaitz_median_pct"].mean()), 2) if g["oecd_kaitz_median_pct"].notna().any() else None,
            "mean_unemp_youth_pct": round(float(g["unemp_youth_pct"].mean()), 2),
            "mean_unemp_total_pct": round(float(g["unemp_total_pct"].mean()), 2),
            "mean_neet_15_29_pct": round(float(g["es_neet_15_29_pct"].mean()), 2) if g["es_neet_15_29_pct"].notna().any() else None,
            "mean_temp_total_pct": round(float(g["es_temp_total_pct"].mean()), 2) if g["es_temp_total_pct"].notna().any() else None,
            "mean_temp_youth_pct": round(float(g["es_temp_youth_pct"].mean()), 2) if g["es_temp_youth_pct"].notna().any() else None,
            "mean_epl_regular": round(float(g["oecd_epl_regular"].mean()), 2) if g["oecd_epl_regular"].notna().any() else None,
            "mean_epl_duality_gap": round(float(g["oecd_epl_duality_gap"].mean()), 2) if g["oecd_epl_duality_gap"].notna().any() else None,
            "mean_p50_p10_ratio": round(float(g["oecd_p50_p10_ratio"].mean()), 2) if g["oecd_p50_p10_ratio"].notna().any() else None,
            "mean_cbc_pct": round(float(g["oecd_cbc_pct"].mean()), 2) if g["oecd_cbc_pct"].notna().any() else None,
        })
    pd.DataFrame(arch_rows).to_csv(OUT / "archetype_summary_2022_2024.csv", index=False)

    # Pure OECD Statutory-MW cross-section (n=28; excludes Eurostat-only MLT and Kaitz-N/A CYP)
    stat_df = cs[cs["has_statutory_mw"] & cs["oecd_kaitz_median_pct"].notna()].copy()
    stat_univ = sorted(stat_df["iso3"].tolist())
    stat_no_usa = stat_df[stat_df["iso3"] != "USA"].copy()
    eu_df = cs[cs["is_eu_efta"]].copy()
    eu_univ = sorted(eu_df["iso3"].tolist())
    eu_stat_df = eu_df[eu_df["has_statutory_mw"] & eu_df["oecd_kaitz_median_pct"].notna()].copy()
    eu_stat_univ = sorted(eu_stat_df["iso3"].tolist())

    cross_tests = {
        "oecd_statutory_kaitz_on_youth_unemp": ols_hc3(stat_df, "unemp_youth_pct", ["oecd_kaitz_median_pct"], stat_univ),
        "oecd_statutory_kaitz_on_youth_unemp_excl_usa": ols_hc3(stat_no_usa, "unemp_youth_pct", ["oecd_kaitz_median_pct"], sorted(stat_no_usa["iso3"].tolist())),
        "oecd_statutory_kaitz_on_total_unemp": ols_hc3(stat_df, "unemp_total_pct", ["oecd_kaitz_median_pct"], stat_univ),
        "oecd_statutory_kaitz_on_p50_p10": ols_hc3(stat_df, "oecd_p50_p10_ratio", ["oecd_kaitz_median_pct"], stat_univ),
        "eu_statutory_kaitz_on_youth_unemp": ols_hc3(eu_stat_df, "es_unemp_youth_pct", ["oecd_kaitz_median_pct"], eu_stat_univ),
        "eu_statutory_kaitz_on_neet_15_29": ols_hc3(eu_stat_df, "es_neet_15_29_pct", ["oecd_kaitz_median_pct"], eu_stat_univ),
        "eu_eurostat_bn_kaitz_on_youth_unemp": ols_hc3(eu_df, "es_unemp_youth_pct", ["es_mw_pct_median"], eu_univ),
        "eu_all_epl_regular_on_temp_total": ols_hc3(eu_df, "es_temp_total_pct", ["oecd_epl_regular"], eu_univ),
        "eu_all_epl_duality_gap_on_temp_total": ols_hc3(eu_df, "es_temp_total_pct", ["oecd_epl_duality_gap"], eu_univ),
        "eu_all_epl_duality_gap_on_temp_youth": ols_hc3(eu_df, "es_temp_youth_pct", ["oecd_epl_duality_gap"], eu_univ),
        "eu_all_epl_regular_on_youth_unemp": ols_hc3(eu_df, "es_unemp_youth_pct", ["oecd_epl_regular"], eu_univ),
        "eu_all_p50_p10_on_youth_unemp": ols_hc3(eu_df, "es_unemp_youth_pct", ["oecd_p50_p10_ratio"], eu_univ),
        "eu_all_cbc_on_p50_p10": ols_hc3(eu_df, "oecd_p50_p10_ratio", ["oecd_cbc_pct"], eu_univ),
        "eu_horse_race_temp_share_v1": ols_hc3(eu_stat_df, "es_temp_total_pct", ["oecd_kaitz_median_pct", "oecd_epl_regular", "oecd_epl_duality_gap"], eu_stat_univ),
        "eu_horse_race_temp_share_v4": ols_hc3(eu_stat_df, "es_temp_total_pct", ["oecd_kaitz_median_pct", "oecd_epl_regular_v4", "oecd_epl_duality_gap_v4"], eu_stat_univ),
        "eu_horse_race_youth_unemp_v1": ols_hc3(eu_stat_df, "es_unemp_youth_pct", ["oecd_kaitz_median_pct", "oecd_epl_regular", "oecd_epl_duality_gap"], eu_stat_univ),
        "eu_horse_race_neet_v1": ols_hc3(eu_stat_df, "es_neet_15_29_pct", ["oecd_kaitz_median_pct", "oecd_epl_regular", "oecd_epl_duality_gap"], eu_stat_univ),
    }

    # PURE UN-SPLICED 2WFE Regressions (NEVER splicing Eurostat onto WB/ILO mid-series; pure OECD MIN2AVE Kaitz!)
    twfe_tests = {
        "twfe_wb_youth_on_oecd_kaitz_2000_2024": twfe_clustered(p38, "wb_unemp_youth_ilo_pct", "oecd_kaitz_median_pct", 2000, 2024, PRIMARY_38, lag_x=0),
        "twfe_wb_youth_on_oecd_kaitz_ctrl_gdp_2000_2024": twfe_clustered(p38, "wb_unemp_youth_ilo_pct", "oecd_kaitz_median_pct", 2000, 2024, PRIMARY_38, lag_x=0, controls=["wb_real_gdp_growth_pct"]),
        "twfe_wb_youth_on_oecd_kaitz_ctrl_totu_2000_2024": twfe_clustered(p38, "wb_unemp_youth_ilo_pct", "oecd_kaitz_median_pct", 2000, 2024, PRIMARY_38, lag_x=0, controls=["wb_unemp_total_ilo_pct"]),
        "twfe_wb_youth_on_oecd_kaitz_lag1_2000_2024": twfe_clustered(p38, "wb_unemp_youth_ilo_pct", "oecd_kaitz_median_pct", 2000, 2024, PRIMARY_38, lag_x=1),
        "twfe_wb_youth_on_oecd_kaitz_excl_usa_2000_2024": twfe_clustered(p38, "wb_unemp_youth_ilo_pct", "oecd_kaitz_median_pct", 2000, 2024, [c for c in PRIMARY_38 if c != "USA"], lag_x=0),
        "twfe_es_pure_youth_on_oecd_kaitz_2009_2024": twfe_clustered(p38, "es_unemp_youth_pct", "oecd_kaitz_median_pct", 2009, 2024, EU27_EFTA, lag_x=0),
        "twfe_wb_total_on_oecd_kaitz_2000_2024": twfe_clustered(p38, "wb_unemp_total_ilo_pct", "oecd_kaitz_median_pct", 2000, 2024, PRIMARY_38, lag_x=0),
        "twfe_wb_total_on_oecd_kaitz_ctrl_gdp_2000_2024": twfe_clustered(p38, "wb_unemp_total_ilo_pct", "oecd_kaitz_median_pct", 2000, 2024, PRIMARY_38, lag_x=0, controls=["wb_real_gdp_growth_pct"]),
        "twfe_es_neet_on_oecd_kaitz_2005_2024": twfe_clustered(p38, "es_neet_15_29_pct", "oecd_kaitz_median_pct", 2005, 2024, EU27_EFTA, lag_x=0),
        "twfe_oecd_p50_p10_on_oecd_kaitz_2000_2024": twfe_clustered(p38, "oecd_p50_p10_ratio", "oecd_kaitz_median_pct", 2000, 2024, PRIMARY_38, lag_x=0),
        "twfe_wb_emp_pop_on_oecd_kaitz_2000_2024": twfe_clustered(p38, "wb_emp_pop_15plus_pct", "oecd_kaitz_median_pct", 2000, 2024, PRIMARY_38, lag_x=0),
        "twfe_es_temp_total_on_epl_duality_2000_2019": twfe_clustered(p38, "es_temp_total_pct", "oecd_epl_duality_gap", 2000, 2019, EU27_EFTA, lag_x=0),
        "twfe_es_temp_youth_on_epl_duality_2000_2019": twfe_clustered(p38, "es_temp_youth_pct", "oecd_epl_duality_gap", 2000, 2019, EU27_EFTA, lag_x=0),
    }

    # Spain Kaitz denominator reconciliation (OECD MIN2AVE vs Eurostat earn_mw_avgr2)
    esp_22_24 = p38[(p38["iso3"] == "ESP") & p38["year"].between(2022, 2024)]
    esp_24 = p38[(p38["iso3"] == "ESP") & (p38["year"] == 2024)].iloc[0]
    spain_kaitz_denominators = {
        "oecd_min2ave_ft_2022_2024_mean_pct": round(float(esp_22_24["oecd_kaitz_median_pct"].mean()), 2),
        "oecd_min2ave_ft_2024_pct": round(float(esp_24["oecd_kaitz_median_pct"]), 2),
        "eurostat_bn_2022_2024_mean_pct": round(float(esp_22_24["es_mw_pct_median"].mean()), 2),
        "eurostat_bn_2024_pct": round(float(esp_24["es_mw_pct_median"]), 2),
    }

    # Germany 2015 MW benchmark
    deu = p38[p38["iso3"] == "DEU"].copy()
    deu_pre = deu[deu["year"].between(2012, 2014)]
    deu_post = deu[deu["year"].between(2016, 2019)]
    deu_2024 = deu[deu["year"].between(2022, 2024)]
    germany_2015_benchmark = {
        "pre_2012_2014": {
            "unemp_youth_pct": round(float(deu_pre["es_unemp_youth_pct"].mean()), 2),
            "unemp_total_pct": round(float(deu_pre["es_unemp_total_pct"].mean()), 2),
            "temp_total_pct": round(float(deu_pre["es_temp_total_pct"].mean()), 2),
            "neet_15_29_pct": round(float(deu_pre["es_neet_15_29_pct"].mean()), 2),
            "p50_p10_ratio": round(float(deu_pre["oecd_p50_p10_ratio"].mean()), 3),
        },
        "post_2016_2019": {
            "kaitz_median_pct": round(float(deu_post["oecd_kaitz_median_pct"].mean()), 2),
            "unemp_youth_pct": round(float(deu_post["es_unemp_youth_pct"].mean()), 2),
            "unemp_total_pct": round(float(deu_post["es_unemp_total_pct"].mean()), 2),
            "temp_total_pct": round(float(deu_post["es_temp_total_pct"].mean()), 2),
            "neet_15_29_pct": round(float(deu_post["es_neet_15_29_pct"].mean()), 2),
            "p50_p10_ratio": round(float(deu_post["oecd_p50_p10_ratio"].mean()), 3),
        },
        "recent_2022_2024": {
            "kaitz_median_pct": round(float(deu_2024["oecd_kaitz_median_pct"].mean()), 2),
            "unemp_youth_pct": round(float(deu_2024["es_unemp_youth_pct"].mean()), 2),
            "unemp_total_pct": round(float(deu_2024["es_unemp_total_pct"].mean()), 2),
            "p50_p10_ratio": round(float(deu_2024["oecd_p50_p10_ratio"].mean()), 3),
        },
    }

    vintage_notes = {
        "epl_non_2019": cs[cs["epl_year"].notna() & (cs["epl_year"] != 2019)][["iso3", "epl_year"]].to_dict(orient="records"),
        "cbc_year_min": int(cs["cbc_year"].min()),
        "cbc_year_max": int(cs["cbc_year"].max()),
        "excluded_from_4archetype_table": sorted(cs[cs["archetype"] == "Statutory MW (OECD MIN2AVE N/A)"]["iso3"].tolist()),
    }

    spot_iso = ["ESP", "FRA", "PRT", "GRC", "ITA", "DEU", "NLD", "DNK", "SWE", "NOR", "SVN", "CZE", "GBR", "USA"]
    spotlights = cs[cs["iso3"].isin(spot_iso)].set_index("iso3").reindex(spot_iso).reset_index()

    summary = {
        "n_economies_primary": int(len(cs)),
        "n_archetype_table_economies": int(sum(r["n_countries"] for r in arch_rows)),
        "n_statutory_oecd_mw": int(len(stat_df)),
        "n_zero_statutory_mw": int((~cs["has_statutory_mw"]).sum()),
        "vintage_notes": vintage_notes,
        "spain_kaitz_denominators": spain_kaitz_denominators,
        "archetype_summary": arch_rows,
        "cross_sectional_tests_2022_2024": cross_tests,
        "twfe_panel_tests": twfe_tests,
        "germany_2015_mw_benchmark": germany_2015_benchmark,
        "spotlight_countries": json.loads(spotlights.to_json(orient="records")),
    }
    (OUT / "module02_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== MODULE 02 v2.0 (UN-SPLICED PURE OECD/WB/EUROSTAT) ===")
    print(pd.DataFrame(arch_rows)[["archetype", "n_countries", "n_eu_efta_neet_temp", "mean_kaitz_pct", "mean_unemp_youth_pct", "mean_neet_15_29_pct", "mean_p50_p10_ratio"]].to_string(index=False))
    print("\nSpain Kaitz denominators:", spain_kaitz_denominators)
    print("Vintage notes:", vintage_notes)
    print("\n--- Pure Un-Spliced 2WFE Regressions ---")
    for k, v in twfe_tests.items():
        print(f"  {k:50s} | n={v['n_obs']:3d} ({v['n_countries']:2d} ctry) | beta={v['beta']:+.4f} (SE={v['se_cluster']:.4f}, p_t={v['p_value_cluster_t']:.4f})")
    print("\n--- Key Cross-Sectional & Horse-Race Tests ---")
    for k in ["oecd_statutory_kaitz_on_youth_unemp", "oecd_statutory_kaitz_on_youth_unemp_excl_usa", "oecd_statutory_kaitz_on_p50_p10", "eu_eurostat_bn_kaitz_on_youth_unemp", "eu_all_epl_duality_gap_on_temp_total", "eu_horse_race_temp_share_v1", "eu_horse_race_temp_share_v4", "eu_horse_race_youth_unemp_v1"]:
        v = cross_tests[k]
        if "pearson_r" in v:
            xc = list(v["coefs"].keys())[0]
            print(f"  {k:44s} | n={v['n']:2d} | r={v['pearson_r']:+.4f} | beta={v['coefs'][xc]['beta']:+.4f} (p_t={v['coefs'][xc]['p_value_t']:.4f})")
        else:
            parts = ", ".join(f"{xc}:{c['beta']:+.3f}(p={c['p_value_t']:.3f})" for xc, c in v["coefs"].items())
            print(f"  {k:44s} | n={v['n']:2d} | R2={v['r2']:.3f} | {parts}")


if __name__ == "__main__":
    main()
