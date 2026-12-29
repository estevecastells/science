#!/usr/bin/env python3
"""
Module 03 (v2.0 Reviewer #2 Hardened) — Scale 2: 37 OECD & 30 EU/EFTA Countries
Cross-National Audit of Pension Architecture, Public Fiscal Stress, Elderly
Poverty, Late-Career Employment & National Savings (2001-2070)
(`14-pensions-payg-vs-funded-audit`).

v2.0 Hardening (Reviewer #2A & #2B):
  1. CRITICAL FIX: Replaced mislabeled ESSPROS `spr_exp_pens` (which includes
     private mandatory/occupational payouts in NLD/CHE/ISL/DNK) with true
     General Government (S13) COFOG Old-Age spending (`cofog_oldage_gdp`) for
     public-private substitution, 2050 public fiscal stress, and elderly poverty OLS.
     Retained ESSPROS Total cleanly labeled as "Total Social-Protection Pension Outlays".
  2. CRITICAL FIX: Passed `use_t=True` in ALL HC3 OLS regressions (exact finite-sample
     Student-t p-values) AND replaced overlapping `total_poverty_pct` with
     non-overlapping working-age poverty (`working_age_poverty_18_64_pct`) + LOO excl. CHE!
  3. Added prime-age (25-54) employment specificity control alongside controlled
     55-64 employment OLS to diagnose Nordic/Dutch institutional confounding.
  4. Fixed Feldstein (1974) 2WFE: restricted cleanly to 2001-2024 (zero pre-2001
     singletons), enforced strict contiguous `year.diff() == 1` lags, AND added
     contribution-flow (`funded_pension_contrib_gdp`) & first-difference falsification tests!
  5. Reported exact per-metric sample sizes (`n_eurostat`) inside architecture groups
     and exact Spain HMIGR/BSL 20-64 workers-per-senior ratios.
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
OUT_DIR = PROC / "module03_oecd_eu"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def ols_hc3(y: pd.Series, X: pd.DataFrame) -> dict[str, Any]:
    df = pd.concat([y.rename("_y"), X], axis=1).dropna()
    if len(df) < X.shape[1] + 4:
        return {"n": int(len(df)), "df_resid": 0, "r2": None, "adj_r2": None, "coefs": {}}
    yv = df["_y"]
    Xv = sm.add_constant(df[X.columns])
    res = sm.OLS(yv, Xv).fit(cov_type="HC3", use_t=True)
    coefs = {}
    for c in X.columns:
        coefs[c] = {
            "beta": round(float(res.params[c]), 4),
            "se_hc3": round(float(res.bse[c]), 4),
            "t": round(float(res.tvalues[c]), 2),
            "p_hc3_t": float(res.pvalues[c]),
        }
    return {
        "n": int(len(df)),
        "df_resid": int(res.df_resid),
        "r2": round(float(res.rsquared), 4),
        "adj_r2": round(float(res.rsquared_adj), 4),
        "coefs": coefs,
    }


def twfe_clustered(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    entity_col: str = "iso3",
    time_col: str = "year",
    include_entity_fe: bool = True,
) -> dict[str, Any]:
    sub = df[[entity_col, time_col, y_col] + x_cols].dropna().copy()
    if len(sub) < 30 or sub[entity_col].nunique() < 8:
        return {"n_obs": int(len(sub)), "n_countries": int(sub[entity_col].nunique()), "coefs": {}}
    d_yr = pd.get_dummies(sub[time_col].astype(str), prefix="t", drop_first=True, dtype=float)
    fe_parts = [d_yr.reset_index(drop=True)]
    if include_entity_fe:
        d_ent = pd.get_dummies(sub[entity_col], prefix="e", drop_first=True, dtype=float)
        fe_parts.insert(0, d_ent.reset_index(drop=True))
    X = pd.concat([sub[x_cols].reset_index(drop=True)] + fe_parts, axis=1)
    X = sm.add_constant(X)
    y = sub[y_col].reset_index(drop=True)
    groups = sub[entity_col].reset_index(drop=True)
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    G = int(sub[entity_col].nunique())
    coefs = {}
    for c in x_cols:
        t_val = float(res.params[c] / res.bse[c])
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=G - 1))
        coefs[c] = {
            "beta": round(float(res.params[c]), 4),
            "se_cluster": round(float(res.bse[c]), 4),
            "t": round(t_val, 2),
            "p_t_G1": p_val,
        }
    X_fe = sm.add_constant(pd.concat(fe_parts, axis=1))
    y_resid = sm.OLS(y, X_fe).fit().resid
    r2_within = 1.0 - float(np.sum(res.resid ** 2) / np.sum(y_resid ** 2))
    return {
        "n_obs": int(len(sub)),
        "n_countries": G,
        "year_min": int(sub[time_col].min()),
        "year_max": int(sub[time_col].max()),
        "r2_total": round(float(res.rsquared), 4),
        "r2_within": round(r2_within, 4),
        "coefs": coefs,
    }


def latest_by_iso(df: pd.DataFrame, col: str, id_col: str = "iso3", min_year: int = 2018) -> pd.Series:
    sub = df[df["year"] >= min_year].dropna(subset=[col]).sort_values("year")
    return sub.groupby(id_col)[col].last()


def main() -> None:
    print("=== Module 03 v2.0 (#14 Pensions): OECD-37 & EU/EFTA Cross-Country Audit ===")
    eu = pd.read_csv(PROC / "eurostat_pension_panel.csv")
    proj = pd.read_csv(PROC / "eurostat_proj23_demographics.csv")
    oecd = pd.read_csv(PROC / "oecd_funded_pensions_panel.csv")
    wdi = pd.read_csv(PROC / "wdi_demographics_savings_panel.csv")

    eu_no_agg = eu[eu["iso3"] != "EU27"].copy()
    isos = sorted(set(oecd["iso3"]).union(set(eu_no_agg["iso3"])))
    cname_map = wdi.dropna(subset=["country"]).drop_duplicates("iso3").set_index("iso3")["country"].to_dict()

    s_assets = latest_by_iso(oecd, "funded_pension_assets_gdp", min_year=2018)
    s_contrib = latest_by_iso(oecd, "funded_pension_contrib_gdp", min_year=2018)
    s_ben = latest_by_iso(oecd, "funded_pension_benefits_gdp", min_year=2018)
    s_esspros_tot = latest_by_iso(eu_no_agg, "pension_exp_total_gdp", min_year=2018)
    s_esspros_old = latest_by_iso(eu_no_agg, "pension_exp_old_gdp", min_year=2018)
    s_cofog = latest_by_iso(eu_no_agg, "cofog_oldage_gdp", min_year=2018)
    s_arr = latest_by_iso(eu_no_agg, "agg_replacement_ratio", min_year=2018)
    s_relinc = latest_by_iso(eu_no_agg, "rel_median_income_65plus", min_year=2018)
    s_pov65 = latest_by_iso(eu_no_agg, "elderly_poverty_65plus_pct", min_year=2018)
    s_pov_wa = latest_by_iso(eu_no_agg, "working_age_poverty_18_64_pct", min_year=2018)
    s_povall = latest_by_iso(eu_no_agg, "total_poverty_pct", min_year=2018)
    s_le65 = latest_by_iso(eu_no_agg, "life_exp_at_65", min_year=2018)
    s_emp55 = latest_by_iso(eu_no_agg, "emp_rate_55_64_pct", min_year=2018)
    s_emp25 = latest_by_iso(eu_no_agg, "emp_rate_25_54_pct", min_year=2018)
    s_f63 = latest_by_iso(eu_no_agg, "hh_pension_entitlements_gdp", min_year=2018)
    s_wdi_dep = latest_by_iso(wdi, "wdi_old_dep_ratio", min_year=2018)
    s_wdi_tfr = latest_by_iso(wdi, "wdi_fertility", min_year=2018)
    s_wdi_sav = latest_by_iso(wdi, "wdi_gross_savings_gdp", min_year=2018)
    s_wdi_gdp = latest_by_iso(wdi, "wdi_rgdp_pc_2015usd", min_year=2018)

    def _proj_val(scen: str, yr: int, col: str = "OLDDEP1") -> pd.Series:
        sub = proj[(proj["projection"] == scen) & (proj["year"] == yr) & (proj["iso3"] != "EU27")]
        return sub.groupby("iso3")[col].first()

    p_bsl_25 = _proj_val("BSL", 2025, "OLDDEP1")
    p_bsl_50 = _proj_val("BSL", 2050, "OLDDEP1")
    p_bsl_70 = _proj_val("BSL", 2070, "OLDDEP1")
    p_bsl3_25 = _proj_val("BSL", 2025, "OLDDEP3")
    p_bsl3_50 = _proj_val("BSL", 2050, "OLDDEP3")
    p_hmig_50 = _proj_val("HMIGR", 2050, "OLDDEP1")
    p_nmig_50 = _proj_val("NMIGR", 2050, "OLDDEP1")

    cs_rows = []
    for iso in isos:
        assets = float(s_assets[iso]) if iso in s_assets else None
        ess_tot = float(s_esspros_tot[iso]) if iso in s_esspros_tot else None
        cofog = float(s_cofog[iso]) if iso in s_cofog else None
        dep25 = float(p_bsl_25[iso]) if iso in p_bsl_25 else None
        dep50 = float(p_bsl_50[iso]) if iso in p_bsl_50 else None
        dep70 = float(p_bsl_70[iso]) if iso in p_bsl_70 else None

        # TRUE public mechanical 2050 fiscal stress based on General Gov (S13) COFOG Old-Age spending
        mech_cofog_50 = round(cofog * (dep50 / dep25), 2) if (cofog is not None and dep25 and dep50) else None
        mech_cofog_delta = round(cofog * (dep50 / dep25 - 1.0), 2) if (cofog is not None and dep25 and dep50) else None
        # Total ESSPROS (public + mandatory/occupational private) shown transparently alongside
        mech_ess_50 = round(ess_tot * (dep50 / dep25), 2) if (ess_tot is not None and dep25 and dep50) else None
        mech_ess_delta = round(ess_tot * (dep50 / dep25 - 1.0), 2) if (ess_tot is not None and dep25 and dep50) else None

        if assets is None:
            arch = "Unclassified"
        elif assets >= 50.0:
            arch = "Multi-Pillar Funded (>=50% GDP)"
        elif assets >= 15.0:
            arch = "Hybrid / Transitional (15-50%)"
        else:
            arch = "Dominant PAYG (<15% GDP)"

        pov65 = float(s_pov65[iso]) if iso in s_pov65 else None
        pov_wa = float(s_pov_wa[iso]) if iso in s_pov_wa else None

        cs_rows.append({
            "iso3": iso,
            "country": cname_map.get(iso, iso),
            "architecture": arch,
            "funded_assets_gdp": round(assets, 1) if assets is not None else None,
            "funded_contrib_gdp": round(float(s_contrib[iso]), 2) if iso in s_contrib else None,
            "funded_benefits_gdp": round(float(s_ben[iso]), 2) if iso in s_ben else None,
            "hh_f63_entitlements_gdp": round(float(s_f63[iso]), 1) if iso in s_f63 else None,
            "cofog_oldage_gdp": round(cofog, 2) if cofog is not None else None,
            "esspros_total_pens_gdp": round(ess_tot, 2) if ess_tot is not None else None,
            "esspros_old_pens_gdp": round(float(s_esspros_old[iso]), 2) if iso in s_esspros_old else None,
            "agg_replacement_ratio": round(float(s_arr[iso]), 3) if iso in s_arr else None,
            "rel_median_income_65plus": round(float(s_relinc[iso]), 3) if iso in s_relinc else None,
            "elderly_poverty_65plus_pct": round(pov65, 1) if pov65 is not None else None,
            "working_age_poverty_18_64_pct": round(pov_wa, 1) if pov_wa is not None else None,
            "elderly_minus_working_pov_pp": round(pov65 - pov_wa, 1) if (pov65 is not None and pov_wa is not None) else None,
            "total_poverty_pct": round(float(s_povall[iso]), 1) if iso in s_povall else None,
            "life_exp_at_65": round(float(s_le65[iso]), 1) if iso in s_le65 else None,
            "emp_rate_55_64_pct": round(float(s_emp55[iso]), 1) if iso in s_emp55 else None,
            "emp_rate_25_54_pct": round(float(s_emp25[iso]), 1) if iso in s_emp25 else None,
            "wdi_old_dep_ratio": round(float(s_wdi_dep[iso]), 1) if iso in s_wdi_dep else None,
            "wdi_fertility": round(float(s_wdi_tfr[iso]), 2) if iso in s_wdi_tfr else None,
            "wdi_gross_savings_gdp": round(float(s_wdi_sav[iso]), 1) if iso in s_wdi_sav else None,
            "wdi_rgdp_pc_2015usd": round(float(s_wdi_gdp[iso]), 0) if iso in s_wdi_gdp else None,
            "proj_olddep1_2025": round(dep25, 1) if dep25 is not None else None,
            "proj_olddep1_2050": round(dep50, 1) if dep50 is not None else None,
            "proj_olddep1_2070": round(dep70, 1) if dep70 is not None else None,
            "proj_olddep3_2025": round(float(p_bsl3_25[iso]), 1) if iso in p_bsl3_25 else None,
            "proj_olddep3_2050": round(float(p_bsl3_50[iso]), 1) if iso in p_bsl3_50 else None,
            "proj_olddep1_2050_hmigr": round(float(p_hmig_50[iso]), 1) if iso in p_hmig_50 else None,
            "proj_olddep1_2050_nmigr": round(float(p_nmig_50[iso]), 1) if iso in p_nmig_50 else None,
            "delta_olddep1_2025_2050_pp": round(dep50 - dep25, 1) if (dep50 is not None and dep25 is not None) else None,
            "mech_cofog_2050_gdp": mech_cofog_50,
            "mech_cofog_delta_2050_pp": mech_cofog_delta,
            "mech_esspros_2050_gdp": mech_ess_50,
            "mech_esspros_delta_2050_pp": mech_ess_delta,
        })

    cs = pd.DataFrame(cs_rows)
    cs["ln_rgdp_pc"] = np.log(cs["wdi_rgdp_pc_2015usd"])
    cs.to_csv(OUT_DIR / "oecd_eu_pension_cross_section.csv", index=False)

    # 2. Architecture Group Comparison with EXPLICIT per-metric sample sizes (n_oecd vs n_eu_cofog)
    arch_rows = []
    for arch_nm in ["Multi-Pillar Funded (>=50% GDP)", "Hybrid / Transitional (15-50%)", "Dominant PAYG (<15% GDP)"]:
        sub = cs[cs["architecture"] == arch_nm]
        arch_rows.append({
            "architecture": arch_nm,
            "n_oecd_assets": int(sub["funded_assets_gdp"].notna().sum()),
            "n_eu_cofog": int(sub["cofog_oldage_gdp"].notna().sum()),
            "n_eu_2050_stress": int(sub["mech_cofog_delta_2050_pp"].notna().sum()),
            "median_funded_assets_gdp": round(float(sub["funded_assets_gdp"].median()), 1) if sub["funded_assets_gdp"].notna().any() else None,
            "median_cofog_oldage_gdp": round(float(sub["cofog_oldage_gdp"].median()), 2) if sub["cofog_oldage_gdp"].notna().any() else None,
            "median_esspros_total_gdp": round(float(sub["esspros_total_pens_gdp"].median()), 2) if sub["esspros_total_pens_gdp"].notna().any() else None,
            "median_agg_replacement": round(float(sub["agg_replacement_ratio"].median()), 3) if sub["agg_replacement_ratio"].notna().any() else None,
            "median_elderly_pov_pct": round(float(sub["elderly_poverty_65plus_pct"].median()), 1) if sub["elderly_poverty_65plus_pct"].notna().any() else None,
            "median_emp_55_64_pct": round(float(sub["emp_rate_55_64_pct"].median()), 1) if sub["emp_rate_55_64_pct"].notna().any() else None,
            "median_mech_cofog_delta_2050_pp": round(float(sub["mech_cofog_delta_2050_pp"].median()), 2) if sub["mech_cofog_delta_2050_pp"].notna().any() else None,
        })

    def _corr_pair(df: pd.DataFrame, x: str, y: str) -> dict[str, Any]:
        sub = df[[x, y]].dropna()
        r, rp = stats.pearsonr(sub[x], sub[y])
        rho, rhop = stats.spearmanr(sub[x], sub[y])
        return {"n": int(len(sub)), "pearson_r": round(float(r), 3), "pearson_p": float(rp), "spearman_rho": round(float(rho), 3), "spearman_p": float(rhop)}

    # A. Public-Private Substitution & 2050 Mechanical Public Fiscal Stress (TRUE General Gov COFOG S13!)
    cofog_vs_assets = _corr_pair(cs, "funded_assets_gdp", "cofog_oldage_gdp")
    esspros_vs_assets = _corr_pair(cs, "funded_assets_gdp", "esspros_total_pens_gdp")
    stress_cofog_vs_assets = _corr_pair(cs, "funded_assets_gdp", "mech_cofog_delta_2050_pp")
    stress_cofog_ols = ols_hc3(cs["mech_cofog_delta_2050_pp"], cs[["funded_assets_gdp", "ln_rgdp_pc"]])

    # B. Elderly Poverty (65+): TRUE Public COFOG S13 + NON-OVERLAPPING working-age poverty (18-64) + LOO excl. CHE + Exact Student-t!
    pov_biv_assets = _corr_pair(cs, "funded_assets_gdp", "elderly_poverty_65plus_pct")
    pov_biv_cofog = _corr_pair(cs, "cofog_oldage_gdp", "elderly_poverty_65plus_pct")
    pov_ols_cofog_wa = ols_hc3(
        cs["elderly_poverty_65plus_pct"],
        cs[["funded_assets_gdp", "cofog_oldage_gdp", "working_age_poverty_18_64_pct", "ln_rgdp_pc"]],
    )
    cs_no_che = cs[cs["iso3"] != "CHE"]
    pov_ols_no_che = ols_hc3(
        cs_no_che["elderly_poverty_65plus_pct"],
        cs_no_che[["funded_assets_gdp", "cofog_oldage_gdp", "working_age_poverty_18_64_pct", "ln_rgdp_pc"]],
    )
    pov_gap_ols = ols_hc3(
        cs["elderly_minus_working_pov_pp"],
        cs[["funded_assets_gdp", "cofog_oldage_gdp", "ln_rgdp_pc"]],
    )

    # C. Late-Career Employment (55-64) + Prime-Age (25-54) Specificity Control!
    emp55_vs_assets = _corr_pair(cs, "funded_assets_gdp", "emp_rate_55_64_pct")
    emp25_vs_assets = _corr_pair(cs, "funded_assets_gdp", "emp_rate_25_54_pct")
    emp55_ols_ctrl = ols_hc3(
        cs["emp_rate_55_64_pct"],
        cs[["funded_assets_gdp", "cofog_oldage_gdp", "emp_rate_25_54_pct", "ln_rgdp_pc"]],
    )

    # D. Replacement Ratio vs COFOG & Funded Assets
    arr_biv_cofog = _corr_pair(cs, "cofog_oldage_gdp", "agg_replacement_ratio")
    arr_ols_ctrl = ols_hc3(cs["agg_replacement_ratio"], cs[["funded_assets_gdp", "cofog_oldage_gdp", "ln_rgdp_pc"]])

    # E. Feldstein (1974) National Savings Test: Clean 2001-2024 Panel + Strict Contiguous Lag + Flow & First-Difference Falsification!
    sav_biv_cs = _corr_pair(cs, "funded_assets_gdp", "wdi_gross_savings_gdp")
    sav_ols_cs = ols_hc3(cs["wdi_gross_savings_gdp"], cs[["funded_assets_gdp", "wdi_old_dep_ratio", "ln_rgdp_pc"]])

    panel_sav = oecd.merge(wdi[["iso3", "year", "wdi_gross_savings_gdp", "wdi_old_dep_ratio", "wdi_rgdp_pc_2015usd"]], on=["iso3", "year"], how="inner")
    panel_sav = panel_sav[panel_sav["year"].between(2001, 2024)].copy()
    panel_sav["ln_rgdp_pc"] = np.log(panel_sav["wdi_rgdp_pc_2015usd"])
    panel_sav = panel_sav.sort_values(["iso3", "year"]).reset_index(drop=True)
    # Strict contiguous annual lag & first differences (require year.diff() == 1!)
    is_contig = panel_sav.groupby("iso3")["year"].diff() == 1
    panel_sav["lag1_funded_assets_gdp"] = panel_sav.groupby("iso3")["funded_pension_assets_gdp"].shift(1).where(is_contig)
    panel_sav["d_savings_gdp"] = panel_sav.groupby("iso3")["wdi_gross_savings_gdp"].diff().where(is_contig)
    panel_sav["d_funded_assets_gdp"] = panel_sav.groupby("iso3")["funded_pension_assets_gdp"].diff().where(is_contig)
    panel_sav["d_old_dep"] = panel_sav.groupby("iso3")["wdi_old_dep_ratio"].diff().where(is_contig)
    panel_sav["d_ln_rgdp_pc"] = panel_sav.groupby("iso3")["ln_rgdp_pc"].diff().where(is_contig)

    sav_twfe_stock = twfe_clustered(panel_sav, "wdi_gross_savings_gdp", ["funded_pension_assets_gdp", "wdi_old_dep_ratio", "ln_rgdp_pc"])
    sav_twfe_lag1 = twfe_clustered(panel_sav, "wdi_gross_savings_gdp", ["lag1_funded_assets_gdp", "wdi_old_dep_ratio", "ln_rgdp_pc"])
    sav_twfe_contrib_flow = twfe_clustered(panel_sav, "wdi_gross_savings_gdp", ["funded_pension_contrib_gdp", "wdi_old_dep_ratio", "ln_rgdp_pc"])
    sav_fd_year_fe = twfe_clustered(panel_sav, "d_savings_gdp", ["d_funded_assets_gdp", "d_old_dep", "d_ln_rgdp_pc"], include_entity_fe=False)

    # 4. EUROPOP2023 Migration Sensitivity Spotlight (incl. HMIGR 20-64 workers/retiree!)
    mig_rows = []
    for iso in ["ESP", "ITA", "DEU", "FRA", "NLD", "SWE", "DNK", "AUT", "POL", "EU27"]:
        sub_p = proj[proj["iso3"] == iso]
        def _gv(sc, yr, col="OLDDEP1"):
            m = sub_p[(sub_p["projection"] == sc) & (sub_p["year"] == yr)][col]
            return round(float(m.iloc[0]), 1) if len(m) else None
        od3_25 = _gv("BSL", 2025, "OLDDEP3")
        od3_50_bsl = _gv("BSL", 2050, "OLDDEP3")
        od3_50_hmig = _gv("HMIGR", 2050, "OLDDEP3")
        mig_rows.append({
            "iso3": iso,
            "country": "EU-27" if iso == "EU27" else cname_map.get(iso, iso),
            "olddep1_2025": _gv("BSL", 2025),
            "olddep1_2050_bsl": _gv("BSL", 2050),
            "olddep1_2050_hmigr": _gv("HMIGR", 2050),
            "olddep1_2050_nmigr": _gv("NMIGR", 2050),
            "olddep1_2070_bsl": _gv("BSL", 2070),
            "olddep3_2025": od3_25,
            "olddep3_2050_bsl": od3_50_bsl,
            "olddep3_2050_hmigr": od3_50_hmig,
            "workers_per_retiree_2025_20_64": round(100.0 / od3_25, 2) if od3_25 else None,
            "workers_per_retiree_2050_bsl_20_64": round(100.0 / od3_50_bsl, 2) if od3_50_bsl else None,
            "workers_per_retiree_2050_hmigr_20_64": round(100.0 / od3_50_hmig, 2) if od3_50_hmig else None,
        })
    pd.DataFrame(mig_rows).to_csv(OUT_DIR / "europop2023_migration_cliff.csv", index=False)

    spot_isos = ["DNK", "ISL", "CHE", "USA", "NLD", "AUS", "SWE", "GBR", "CHL", "JPN", "FRA", "ITA", "ESP", "DEU", "AUT", "POL"]
    scorecard = cs[cs["iso3"].isin(spot_isos)].sort_values("funded_assets_gdp", ascending=False).to_dict(orient="records")

    reform_isos = ["SWE", "NLD", "CHE", "CHL", "ESP", "DEU", "ITA", "FRA"]
    ref_df = oecd[oecd["iso3"].isin(reform_isos)].merge(
        eu_no_agg[["iso3", "year", "cofog_oldage_gdp", "pension_exp_total_gdp", "elderly_poverty_65plus_pct", "agg_replacement_ratio"]],
        on=["iso3", "year"], how="outer"
    )
    ref_df = ref_df[ref_df["iso3"].isin(reform_isos) & ref_df["year"].between(1995, 2025)].sort_values(["iso3", "year"])
    ref_df.to_csv(OUT_DIR / "reform_case_studies_1995_2025.csv", index=False)

    chl = oecd[oecd["iso3"] == "CHL"].dropna(subset=["funded_pension_assets_gdp"]).sort_values("year")
    swe = oecd[oecd["iso3"] == "SWE"].dropna(subset=["funded_pension_assets_gdp"]).sort_values("year")
    reform_highlights = {
        "sweden": {
            "assets_1995_gdp": round(float(swe.iloc[0]["funded_pension_assets_gdp"]), 1),
            "assets_2024_gdp": round(float(swe.iloc[-1]["funded_pension_assets_gdp"]), 1),
            "year_start": int(swe.iloc[0]["year"]),
            "year_end": int(swe.iloc[-1]["year"]),
        },
        "chile": {
            "assets_2001_gdp": round(float(chl.iloc[0]["funded_pension_assets_gdp"]), 1),
            "assets_peak_gdp": round(float(chl["funded_pension_assets_gdp"].max()), 1),
            "peak_year": int(chl.loc[chl["funded_pension_assets_gdp"].idxmax(), "year"]),
            "assets_2024_gdp": round(float(chl.iloc[-1]["funded_pension_assets_gdp"]), 1),
            "post_covid_drawdown_pp": round(float(chl.iloc[-1]["funded_pension_assets_gdp"] - chl["funded_pension_assets_gdp"].max()), 1),
        },
    }

    print(f"  OECD Funded Assets Countries: n={int(cs['funded_assets_gdp'].notna().sum())} (NOR lacks OECD FPS 1000)")
    print(f"  Public Substitution (Assets vs COFOG S13): r={cofog_vs_assets['pearson_r']:+.3f} (p={cofog_vs_assets['pearson_p']:.4f}) [vs ESSPROS Total r={esspros_vs_assets['pearson_r']:+.3f}]")
    print(f"  2050 Public Fiscal Stress (Assets vs COFOG Stress): r={stress_cofog_vs_assets['pearson_r']:+.3f} (p={stress_cofog_vs_assets['pearson_p']:.4f}, rho={stress_cofog_vs_assets['spearman_rho']:+.3f})")
    c_pov = pov_ols_cofog_wa["coefs"]
    print(f"  Elderly Poverty OLS (COFOG S13 + Working-Age 18-64 Pov, use_t=True, n={pov_ols_cofog_wa['n']}): "
          f"COFOG beta={c_pov['cofog_oldage_gdp']['beta']:+.2f} (p_t={c_pov['cofog_oldage_gdp']['p_hc3_t']:.4f}) | "
          f"Assets beta={c_pov['funded_assets_gdp']['beta']:+.4f} (p_t={c_pov['funded_assets_gdp']['p_hc3_t']:.4f})")
    c_noche = pov_ols_no_che["coefs"]
    print(f"    Excl. CHE (n={pov_ols_no_che['n']}): COFOG p_t={c_noche['cofog_oldage_gdp']['p_hc3_t']:.4f} | Assets p_t={c_noche['funded_assets_gdp']['p_hc3_t']:.4f}")
    print(f"  Emp 55-64 vs Assets: r={emp55_vs_assets['pearson_r']:+.3f} (p={emp55_vs_assets['pearson_p']:.4f}) | Specificity 25-54: r={emp25_vs_assets['pearson_r']:+.3f} (p={emp25_vs_assets['pearson_p']:.4f}) | Ctrl OLS assets p_t={emp55_ols_ctrl['coefs']['funded_assets_gdp']['p_hc3_t']:.4f}")
    print(f"  Feldstein 2001-2024: Stock 2WFE beta={sav_twfe_stock['coefs']['funded_pension_assets_gdp']['beta']:+.4f} (p={sav_twfe_stock['coefs']['funded_pension_assets_gdp']['p_t_G1']:.4f}, n={sav_twfe_stock['n_obs']}) | "
          f"Contrib Flow beta={sav_twfe_contrib_flow['coefs']['funded_pension_contrib_gdp']['beta']:+.4f} (p={sav_twfe_contrib_flow['coefs']['funded_pension_contrib_gdp']['p_t_G1']:.4f}) | "
          f"First-Diff beta={sav_fd_year_fe['coefs']['d_funded_assets_gdp']['beta']:+.4f} (p={sav_fd_year_fe['coefs']['d_funded_assets_gdp']['p_t_G1']:.4f})")

    def _clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        if isinstance(obj, (float, np.floating)):
            fv = float(obj)
            return None if (np.isnan(fv) or np.isinf(fv)) else fv
        if isinstance(obj, (int, np.integer)):
            return int(obj)
        return obj

    summary = {
        "module": "03_oecd_eu_payg_vs_funded_horserace_v2",
        "n_economies_total": int(len(cs)),
        "n_oecd_with_funded_assets": int(cs["funded_assets_gdp"].notna().sum()),
        "architecture_comparison": arch_rows,
        "scorecard_16": scorecard,
        "europop2023_migration_cliff": mig_rows,
        "reform_highlights": reform_highlights,
        "empirical_tests": {
            "funded_assets_vs_cofog_public": cofog_vs_assets,
            "funded_assets_vs_esspros_total": esspros_vs_assets,
            "funded_assets_vs_2050_cofog_stress": stress_cofog_vs_assets,
            "funded_assets_vs_2050_cofog_stress_ols": stress_cofog_ols,
            "funded_assets_vs_emp_55_64": emp55_vs_assets,
            "funded_assets_vs_emp_25_54_specificity": emp25_vs_assets,
            "emp_55_64_ols_controlled": emp55_ols_ctrl,
            "elderly_poverty_biv_assets": pov_biv_assets,
            "elderly_poverty_biv_cofog": pov_biv_cofog,
            "elderly_poverty_ols_cofog_wa": pov_ols_cofog_wa,
            "elderly_poverty_ols_no_che": pov_ols_no_che,
            "elderly_minus_working_pov_ols": pov_gap_ols,
            "replacement_ratio_biv_cofog": arr_biv_cofog,
            "replacement_ratio_ols_controlled": arr_ols_ctrl,
            "feldstein_savings_biv_cs": sav_biv_cs,
            "feldstein_savings_ols_cs": sav_ols_cs,
            "feldstein_savings_twfe_stock_2001_2024": sav_twfe_stock,
            "feldstein_savings_twfe_lag1_contig": sav_twfe_lag1,
            "feldstein_savings_twfe_contrib_flow": sav_twfe_contrib_flow,
            "feldstein_savings_first_diff": sav_fd_year_fe,
        },
    }
    (OUT_DIR / "module03_summary.json").write_text(json.dumps(_clean(summary), indent=2, allow_nan=False))
    print(f"=== Module 03 v2.0 complete -> {OUT_DIR / 'module03_summary.json'} ===")


if __name__ == "__main__":
    main()
