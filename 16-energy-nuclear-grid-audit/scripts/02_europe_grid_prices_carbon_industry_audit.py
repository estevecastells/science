#!/usr/bin/env python3
"""
Module 02 (#16 Energy, Nuclear & Grid Audit, v2.0):
Scale 1 — 32-Country European Grid Decarbonization, Price Decomposition (X_TAX vs X_VAT vs I_TAX
across Medium MWH500-1999 & Large MWH20000-69999 bands), Natural Gas Price Pass-Through,
and Energy-Intensive Manufacturing Audit (2008-2024).

v2.0 Peer-Review Hardening:
  - Uses proper Firm Low-Carbon (`Nuclear + Hydro + Geothermal`), adds biofuel control in 2WFE,
    discloses OWID's 230 gCO2/kWh lifecycle bioenergy accounting (e.g., Denmark direct fossil vs lifecycle),
    lists exact global >=30 TWh countries (with 5-country EU overlap) & >=10 TWh sensitivity (Uruguay, Kenya).
  - Fixes statsmodels clustering kwarg (`use_correction: True`), reports exact `n_countries` & dropped states.
  - Adds Large Industry (`MWH20000-69999`) 2WFE + cross-EU regressions & flags negative 2021-24 crisis rebates.
  - Stops dropping Norway (`NOR`) from electricity-only Test 3, excludes 1-sector Ireland (`C23`-only),
    and reports Pearson r + Spearman rho across >=3/4 sectors, strict 4/4 sectors, large industry, and excl. TUR.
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
OUT = PROC / "module02_europe"
OUT.mkdir(parents=True, exist_ok=True)


def fit_ols_hc3(df: pd.DataFrame, y_col: str, x_cols: list[str]) -> dict[str, Any]:
    sub = df[[y_col] + x_cols].dropna()
    n = len(sub)
    if n <= len(x_cols) + 2:
        return {"valid": False, "n": n}
    X = sm.add_constant(sub[x_cols], has_constant="add")
    res = sm.OLS(sub[y_col], X).fit(cov_type="HC3", use_t=True)
    coefs = {}
    for c in x_cols:
        coefs[c] = {
            "beta": round(float(res.params[c]), 5),
            "se_hc3": round(float(res.bse[c]), 5),
            "t": round(float(res.tvalues[c]), 3),
            "p_t": round(float(res.pvalues[c]), 5),
        }
    return {
        "valid": True,
        "n": int(n),
        "df_resid": int(res.df_resid),
        "r2": round(float(res.rsquared), 4),
        "adj_r2": round(float(res.rsquared_adj), 4),
        "coefs": coefs,
    }


def fit_2wfe_cluster(df: pd.DataFrame, y_col: str, x_cols: list[str], all_entities: list[str], entity_col: str = "iso3", time_col: str = "year") -> dict[str, Any]:
    sub = df[[entity_col, time_col, y_col] + x_cols].dropna().copy()
    present = sorted(sub[entity_col].unique().tolist())
    dropped = sorted(set(all_entities) - set(present))
    g = len(present)
    if len(sub) < 30 or g < 8:
        return {"valid": False, "n_obs": len(sub), "n_countries": int(g), "dropped_countries": dropped}
    e_dum = pd.get_dummies(sub[entity_col], prefix="e", drop_first=True, dtype=float)
    t_dum = pd.get_dummies(sub[time_col], prefix="t", drop_first=True, dtype=float)
    X = pd.concat([sub[x_cols].reset_index(drop=True), e_dum.reset_index(drop=True), t_dum.reset_index(drop=True)], axis=1)
    X = sm.add_constant(X, has_constant="add")
    y = sub[y_col].reset_index(drop=True)
    groups = sub[entity_col].reset_index(drop=True)
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups, "use_correction": True})
    coefs = {}
    for c in x_cols:
        b = float(res.params[c])
        se = float(res.bse[c])
        tval = b / se if se > 0 else np.nan
        pval = float(2.0 * stats.t.sf(abs(tval), df=g - 1)) if np.isfinite(tval) else np.nan
        coefs[c] = {"beta": round(b, 5), "se": round(se, 5), "t": round(tval, 3), "p_t_cluster": round(pval, 5)}
    return {
        "valid": True,
        "n_obs": int(len(sub)),
        "n_countries": int(g),
        "dropped_countries": dropped,
        "r2": round(float(res.rsquared), 4),
        "coefs": coefs,
    }


def corr_pair(df: pd.DataFrame, x: str, y: str) -> dict[str, Any]:
    sub = df[[x, y]].dropna()
    if len(sub) < 4:
        return {"n": int(len(sub)), "r": None, "p_r": None, "rho": None, "p_rho": None}
    r, pr = stats.pearsonr(sub[x], sub[y])
    rho, prho = stats.spearmanr(sub[x], sub[y])
    return {
        "n": int(len(sub)),
        "r": round(float(r), 4),
        "p_r": round(float(pr), 5),
        "rho": round(float(rho), 4),
        "p_rho": round(float(prho), 5),
    }


def main() -> None:
    print("=== Module 02 (#16 Energy, v2.0): 32-Country European Grid, Price & Industry Audit ===")
    panel = pd.read_csv(PROC / "europe_energy_grid_panel_2000_2025.csv")
    owid_all = pd.read_csv(PROC / "owid_global_electricity_2000_2025.csv")

    panel["ind_levy_wedge_eur_mwh"] = panel["elec_ind_med_x_vat_eur_mwh"] - panel["elec_ind_med_x_tax_eur_mwh"]
    panel["ind_lrg_levy_wedge_eur_mwh"] = panel["elec_ind_lrg_x_vat_eur_mwh"] - panel["elec_ind_lrg_x_tax_eur_mwh"]
    panel["hh_tax_levy_wedge_eur_mwh"] = panel["elec_hh_i_tax_eur_mwh"] - panel["elec_hh_x_tax_eur_mwh"]

    p0824 = panel[panel["year"].between(2008, 2024)].copy()
    all_eu_isos = sorted(p0824["iso3"].unique().tolist())

    # Audit negative crisis rebates (X_VAT < X_TAX) in 2021-2024
    neg_levies = p0824[(p0824["year"] >= 2021) & (p0824["ind_levy_wedge_eur_mwh"] < 0.0)]
    neg_levy_audit = {
        "n_country_years_xvat_lt_xtax_2021_2024": int(len(neg_levies)),
        "min_levy_wedge_eur_mwh": round(float(neg_levies["ind_levy_wedge_eur_mwh"].min()), 2) if len(neg_levies) else 0.0,
        "affected_countries": sorted(neg_levies["iso3"].unique().tolist()),
    }

    def build_cs(yr_lo: int, yr_hi: int) -> pd.DataFrame:
        sub = panel[panel["year"].between(yr_lo, yr_hi)]
        cols = [
            "electricity_generation", "carbon_intensity_elec", "nuclear_share_elec",
            "hydro_share_elec", "geothermal_other_share_elec", "biofuel_share_elec",
            "wind_share_elec", "solar_share_elec", "vre_share_elec",
            "disp_low_carbon_share_elec", "firm_low_carbon_share_elec", "firm_plus_bio_share_elec",
            "fossil_share_elec", "gas_share_elec", "coal_share_elec",
            "elec_ind_med_x_tax_eur_mwh", "elec_ind_med_x_vat_eur_mwh", "elec_ind_med_i_tax_eur_mwh",
            "elec_ind_lrg_x_tax_eur_mwh", "elec_ind_lrg_x_vat_eur_mwh",
            "elec_hh_x_tax_eur_mwh", "elec_hh_i_tax_eur_mwh",
            "gas_ind_x_tax_eur_mwh", "ind_levy_wedge_eur_mwh", "ind_lrg_levy_wedge_eur_mwh",
            "hh_tax_levy_wedge_eur_mwh", "net_elec_imports_twh", "net_elec_imports_share_demand",
        ]
        return sub.groupby(["iso3", "country"], as_index=False)[cols].mean()

    cs_pre = build_cs(2017, 2019)
    cs_now = build_cs(2023, 2024)

    ind_cols = ["ind_total_bd", "ind_energy_intensive_avg", "ind_ei_complete4_avg", "ind_ei_sector_count", "ind_chem_c20", "ind_metals_c24", "ind_paper_c17", "ind_minerals_c23"]
    ind19 = panel[panel["year"] == 2019][["iso3"] + ind_cols].rename(columns={c: f"{c}_19" for c in ind_cols})
    ind24 = panel[panel["year"] == 2024][["iso3"] + ind_cols].rename(columns={c: f"{c}_24" for c in ind_cols})
    shock_p = panel[panel["year"].between(2022, 2024)].groupby("iso3", as_index=False)[
        ["elec_ind_med_x_tax_eur_mwh", "elec_ind_med_x_vat_eur_mwh", "elec_ind_lrg_x_vat_eur_mwh", "gas_ind_x_tax_eur_mwh"]
    ].mean().rename(columns={
        "elec_ind_med_x_tax_eur_mwh": "elec_ind_x_tax_2224",
        "elec_ind_med_x_vat_eur_mwh": "elec_ind_x_vat_2224",
        "elec_ind_lrg_x_vat_eur_mwh": "elec_ind_lrg_x_vat_2224",
        "gas_ind_x_tax_eur_mwh": "gas_ind_x_tax_2224",
    })
    cs_now = cs_now.merge(ind19, on="iso3", how="left").merge(ind24, on="iso3", how="left").merge(shock_p, on="iso3", how="left")
    for base_c in ["ind_total_bd", "ind_energy_intensive_avg", "ind_ei_complete4_avg", "ind_chem_c20", "ind_metals_c24", "ind_paper_c17", "ind_minerals_c23"]:
        cs_now[f"{base_c}_chg1924_pct"] = 100.0 * (cs_now[f"{base_c}_24"] - cs_now[f"{base_c}_19"]) / cs_now[f"{base_c}_19"]

    def classify_grid(r: pd.Series) -> str:
        if r["nuclear_share_elec"] >= 25.0:
            return "Nuclear Core"
        if (r["hydro_share_elec"] + r["geothermal_other_share_elec"]) >= 45.0:
            return "Hydro / Geo Baseload"
        if r["vre_share_elec"] >= 35.0:
            return "High-VRE Transition"
        if r["fossil_share_elec"] >= 50.0:
            return "Fossil-Heavy"
        return "Mixed Grid"

    cs_now["grid_archetype"] = cs_now.apply(classify_grid, axis=1)
    cs_now = cs_now.sort_values("carbon_intensity_elec").reset_index(drop=True)
    cs_now.to_csv(OUT / "europe_32country_grid_scorecard_2023_2024.csv", index=False)
    cs_pre.to_csv(OUT / "europe_precrisis_2017_2019.csv", index=False)

    # TEST 1: Grid Carbon Intensity (gCO2/kWh) — Firm Low-Carbon (Nuc+Hyd+Geo) vs VRE
    c_sub = cs_now[["carbon_intensity_elec", "firm_low_carbon_share_elec", "disp_low_carbon_share_elec", "vre_share_elec"]].dropna()
    r_firm_c, p_firm_c = stats.pearsonr(c_sub["firm_low_carbon_share_elec"], c_sub["carbon_intensity_elec"])
    r_disp_c, p_disp_c = stats.pearsonr(c_sub["disp_low_carbon_share_elec"], c_sub["carbon_intensity_elec"])
    r_vre_c, p_vre_c = stats.pearsonr(c_sub["vre_share_elec"], c_sub["carbon_intensity_elec"])

    clean_under_100 = cs_now[cs_now["carbon_intensity_elec"] < 100.0][
        ["iso3", "country", "carbon_intensity_elec", "nuclear_share_elec", "hydro_share_elec", "geothermal_other_share_elec", "firm_low_carbon_share_elec", "disp_low_carbon_share_elec", "vre_share_elec", "elec_ind_med_x_vat_eur_mwh"]
    ].round(2).to_dict(orient="records")

    # Denmark OWID bioenergy lifecycle note (2024)
    dnk24 = panel[(panel["iso3"] == "DNK") & (panel["year"] == 2024)].iloc[0]
    dnk_bio_co2_est = round(float(dnk24["biofuel_share_elec"]) / 100.0 * 230.0, 1)
    dnk_direct_fossil_est = round(float(dnk24["carbon_intensity_elec"]) - dnk_bio_co2_est, 1)

    test1_carbon = {
        "n_cs": int(len(c_sub)),
        "r_firm_low_carbon_vs_co2": round(float(r_firm_c), 4),
        "p_firm_low_carbon_vs_co2": round(float(p_firm_c), 6),
        "r_disp_low_carbon_vs_co2": round(float(r_disp_c), 4),
        "p_disp_low_carbon_vs_co2": round(float(p_disp_c), 6),
        "r_vre_vs_co2": round(float(r_vre_c), 4),
        "p_vre_vs_co2": round(float(p_vre_c), 6),
        "ols_co2_cs_2023_2024": fit_ols_hc3(cs_now, "carbon_intensity_elec", ["firm_low_carbon_share_elec", "vre_share_elec"]),
        "panel_2wfe_co2_2008_2024": fit_2wfe_cluster(p0824, "carbon_intensity_elec", ["nuclear_share_elec", "hydro_share_elec", "vre_share_elec"], all_eu_isos),
        "panel_2wfe_co2_with_biofuel_ctrl": fit_2wfe_cluster(p0824, "carbon_intensity_elec", ["nuclear_share_elec", "hydro_share_elec", "vre_share_elec", "biofuel_share_elec"], all_eu_isos),
        "grids_below_100_gco2": clean_under_100,
        "n_grids_below_100": int(len(clean_under_100)),
        "n_below_100_with_firm_ge_50": int(sum(1 for g in clean_under_100 if g["firm_low_carbon_share_elec"] >= 50.0)),
        "n_below_100_with_disp_gt_50": int(sum(1 for g in clean_under_100 if g["disp_low_carbon_share_elec"] >= 50.0)),
        "denmark_2024_bioenergy_audit": {
            "total_lifecycle_co2_g_kwh": round(float(dnk24["carbon_intensity_elec"]), 1),
            "vre_share_pct": round(float(dnk24["vre_share_elec"]), 1),
            "biofuel_share_pct": round(float(dnk24["biofuel_share_elec"]), 1),
            "fossil_share_pct": round(float(dnk24["fossil_share_elec"]), 1),
            "owid_bio_230g_contribution": dnk_bio_co2_est,
            "approx_excl_bio_co2_g_kwh": dnk_direct_fossil_est,
        },
    }

    # TEST 2: Price Decomposition (Medium & Large Industrial + Household + Gas Control)
    test2_prices = {
        "precrisis_1719_ind_xtax": fit_ols_hc3(cs_pre, "elec_ind_med_x_tax_eur_mwh", ["vre_share_elec", "firm_low_carbon_share_elec", "gas_ind_x_tax_eur_mwh"]),
        "precrisis_1719_ind_xvat": fit_ols_hc3(cs_pre, "elec_ind_med_x_vat_eur_mwh", ["vre_share_elec", "firm_low_carbon_share_elec", "gas_ind_x_tax_eur_mwh"]),
        "postcrisis_2324_ind_xtax": fit_ols_hc3(cs_now, "elec_ind_med_x_tax_eur_mwh", ["vre_share_elec", "firm_low_carbon_share_elec", "gas_ind_x_tax_eur_mwh"]),
        "postcrisis_2324_ind_xvat": fit_ols_hc3(cs_now, "elec_ind_med_x_vat_eur_mwh", ["vre_share_elec", "firm_low_carbon_share_elec", "gas_ind_x_tax_eur_mwh"]),
        "postcrisis_2324_ind_lrg_xvat": fit_ols_hc3(cs_now, "elec_ind_lrg_x_vat_eur_mwh", ["vre_share_elec", "firm_low_carbon_share_elec", "gas_ind_x_tax_eur_mwh"]),
        "panel_2wfe_ind_xtax": fit_2wfe_cluster(p0824, "elec_ind_med_x_tax_eur_mwh", ["vre_share_elec", "nuclear_share_elec", "hydro_share_elec", "gas_ind_x_tax_eur_mwh"], all_eu_isos),
        "panel_2wfe_ind_xvat": fit_2wfe_cluster(p0824, "elec_ind_med_x_vat_eur_mwh", ["vre_share_elec", "nuclear_share_elec", "hydro_share_elec", "gas_ind_x_tax_eur_mwh"], all_eu_isos),
        "panel_2wfe_ind_lrg_xtax": fit_2wfe_cluster(p0824, "elec_ind_lrg_x_tax_eur_mwh", ["vre_share_elec", "nuclear_share_elec", "hydro_share_elec", "gas_ind_x_tax_eur_mwh"], all_eu_isos),
        "panel_2wfe_ind_lrg_xvat": fit_2wfe_cluster(p0824, "elec_ind_lrg_x_vat_eur_mwh", ["vre_share_elec", "nuclear_share_elec", "hydro_share_elec", "gas_ind_x_tax_eur_mwh"], all_eu_isos),
        "panel_2wfe_hh_itax": fit_2wfe_cluster(p0824, "elec_hh_i_tax_eur_mwh", ["vre_share_elec", "nuclear_share_elec", "hydro_share_elec", "gas_ind_x_tax_eur_mwh"], all_eu_isos),
        "panel_2wfe_ind_levy": fit_2wfe_cluster(p0824, "ind_levy_wedge_eur_mwh", ["vre_share_elec", "nuclear_share_elec", "hydro_share_elec"], all_eu_isos),
        "negative_crisis_levy_audit": neg_levy_audit,
    }

    # Archetype Summary (Full 32 & EU27+EFTA excl. TUR sensitivity)
    def build_arch(df: pd.DataFrame) -> pd.DataFrame:
        return df.groupby("grid_archetype", as_index=False).agg(
            n_countries=("iso3", "count"),
            mean_co2_g_kwh=("carbon_intensity_elec", "mean"),
            mean_firm_lc_pct=("firm_low_carbon_share_elec", "mean"),
            mean_disp_lc_pct=("disp_low_carbon_share_elec", "mean"),
            mean_vre_pct=("vre_share_elec", "mean"),
            mean_ind_xtax_eur_mwh=("elec_ind_med_x_tax_eur_mwh", "mean"),
            mean_ind_xvat_eur_mwh=("elec_ind_med_x_vat_eur_mwh", "mean"),
            mean_ind_lrg_xvat_eur_mwh=("elec_ind_lrg_x_vat_eur_mwh", "mean"),
            mean_hh_itax_eur_mwh=("elec_hh_i_tax_eur_mwh", "mean"),
            mean_ei_ind_chg1924_pct=("ind_energy_intensive_avg_chg1924_pct", "mean"),
        ).sort_values("mean_co2_g_kwh").round(2)

    arch_tbl = build_arch(cs_now)
    arch_no_tur = build_arch(cs_now[cs_now["iso3"] != "TUR"])
    arch_tbl.to_csv(OUT / "europe_grid_archetype_summary.csv", index=False)

    # TEST 3: Energy-Intensive Manufacturing (2019 -> 2024) vs Electricity & Gas Prices
    # Primary uses >=3/4 sectors (excludes 1-sector IRL) AND does NOT drop Norway from electricity-only test!
    c_med_elec = corr_pair(cs_now, "elec_ind_x_vat_2224", "ind_energy_intensive_avg_chg1924_pct")
    c_med_elec_no_tur = corr_pair(cs_now[cs_now["iso3"] != "TUR"], "elec_ind_x_vat_2224", "ind_energy_intensive_avg_chg1924_pct")
    c_lrg_elec = corr_pair(cs_now, "elec_ind_lrg_x_vat_2224", "ind_energy_intensive_avg_chg1924_pct")
    c_comp4_elec = corr_pair(cs_now, "elec_ind_x_vat_2224", "ind_ei_complete4_avg_chg1924_pct")
    c_gas = corr_pair(cs_now, "gas_ind_x_tax_2224", "ind_energy_intensive_avg_chg1924_pct")

    ei_both = cs_now[["iso3", "ind_energy_intensive_avg_chg1924_pct", "ind_total_bd_chg1924_pct", "elec_ind_x_vat_2224", "gas_ind_x_tax_2224"]].dropna()
    ei_elec_only = cs_now[["iso3", "ind_energy_intensive_avg_chg1924_pct", "elec_ind_x_vat_2224"]].dropna()

    test3_industry = {
        "n_countries_elec_ge3_sectors": c_med_elec["n"],
        "r_ei_vs_elec_xvat": c_med_elec["r"],
        "p_ei_vs_elec_xvat": c_med_elec["p_r"],
        "rho_ei_vs_elec_xvat": c_med_elec["rho"],
        "p_rho_ei_vs_elec_xvat": c_med_elec["p_rho"],
        "excl_tur_elec_xvat": c_med_elec_no_tur,
        "large_industry_bes_ar_xvat": c_lrg_elec,
        "strict_4of4_sectors_elec_xvat": c_comp4_elec,
        "n_countries_gas": c_gas["n"],
        "r_ei_vs_gas_xtax": c_gas["r"],
        "p_ei_vs_gas_xtax": c_gas["p_r"],
        "rho_ei_vs_gas_xtax": c_gas["rho"],
        "ols_ei_chg_on_elec_only": fit_ols_hc3(ei_elec_only, "ind_energy_intensive_avg_chg1924_pct", ["elec_ind_x_vat_2224"]),
        "ols_ei_chg_on_elec_and_gas": fit_ols_hc3(ei_both, "ind_energy_intensive_avg_chg1924_pct", ["elec_ind_x_vat_2224", "gas_ind_x_tax_2224"]),
        "ols_total_ind_on_elec_and_gas": fit_ols_hc3(ei_both, "ind_total_bd_chg1924_pct", ["elec_ind_x_vat_2224", "gas_ind_x_tax_2224"]),
        "ireland_excluded_reason": "IRL reports only 1/4 EI sectors (C23 minerals; C17/C20/C24 all missing in Eurostat sts_inpr_a)",
    }

    # TEST 4: Global Benchmark (>=30 TWh & >=10 TWh sensitivity, 2023-2024 mean)
    glob_2324 = owid_all[owid_all["year"].between(2023, 2024)].groupby(["iso_code", "country"], as_index=False)[
        ["electricity_generation", "carbon_intensity_elec", "nuclear_share_elec", "hydro_share_elec",
         "geothermal_other_share_elec", "biofuel_share_elec", "firm_low_carbon_share_elec",
         "disp_low_carbon_share_elec", "vre_share_elec", "fossil_share_elec"]
    ].mean().dropna(subset=["carbon_intensity_elec"])

    glob_30 = glob_2324[glob_2324["electricity_generation"] >= 30.0].sort_values("carbon_intensity_elec")
    glob_30.to_csv(OUT / "global_major_grids_2023_2024.csv", index=False)
    clean_30 = glob_30[glob_30["carbon_intensity_elec"] < 100.0]

    glob_10 = glob_2324[glob_2324["electricity_generation"] >= 10.0].sort_values("carbon_intensity_elec")
    clean_10 = glob_10[glob_10["carbon_intensity_elec"] < 100.0]
    eu_clean_isos = {g["iso3"] for g in clean_under_100}
    sub10_exceptions = clean_10[clean_10["firm_low_carbon_share_elec"] < 50.0][
        ["iso_code", "country", "electricity_generation", "carbon_intensity_elec", "hydro_share_elec", "geothermal_other_share_elec", "biofuel_share_elec", "vre_share_elec", "firm_low_carbon_share_elec"]
    ].round(2).to_dict(orient="records")

    summary = {
        "module": "02_europe_grid_prices_carbon_industry_audit",
        "n_europe_countries": int(len(cs_now)),
        "n_owid_countries_with_co2_2023_2024": int(len(glob_2324)),
        "test1_carbon_decarbonization": test1_carbon,
        "test2_price_decomposition": test2_prices,
        "test3_energy_intensive_industry": test3_industry,
        "archetype_summary": arch_tbl.to_dict(orient="records"),
        "archetype_summary_excl_tur": arch_no_tur.to_dict(orient="records"),
        "global_major_grids_benchmark": {
            "n_major_grids_ge_30twh": int(len(glob_30)),
            "n_below_100_gco2": int(len(clean_30)),
            "n_below_100_with_firm_ge_50": int((clean_30["firm_low_carbon_share_elec"] >= 50.0).sum()),
            "n_below_100_with_disp_ge_50": int((clean_30["disp_low_carbon_share_elec"] >= 50.0).sum()),
            "pct_below_100_relying_on_firm_ge_50": round(100.0 * float((clean_30["firm_low_carbon_share_elec"] >= 50.0).mean()), 1) if len(clean_30) else 0.0,
            "countries_below_100_ge_30twh": clean_30[["iso_code", "country", "electricity_generation", "carbon_intensity_elec", "firm_low_carbon_share_elec", "nuclear_share_elec", "hydro_share_elec", "geothermal_other_share_elec"]].round(2).to_dict(orient="records"),
            "n_eu_overlap_in_global_30twh": int(sum(1 for iso in clean_30["iso_code"] if iso in eu_clean_isos)),
            "sensitivity_ge_10twh_n_below_100": int(len(clean_10)),
            "sensitivity_ge_10twh_firm_ge_50": int((clean_10["firm_low_carbon_share_elec"] >= 50.0).sum()),
            "sensitivity_ge_10twh_exceptions_below_50_firm": sub10_exceptions,
        },
    }

    def clean_obj(o: Any) -> Any:
        if isinstance(o, float):
            return None if (np.isnan(o) or np.isinf(o)) else o
        if isinstance(o, dict):
            return {k: clean_obj(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean_obj(v) for v in o]
        return o

    (OUT / "module02_summary.json").write_text(json.dumps(clean_obj(summary), indent=2, allow_nan=False), encoding="utf-8")

    print(f"  Carbon CS (n={test1_carbon['n_cs']}): r(Firm LC, CO2)={test1_carbon['r_firm_low_carbon_vs_co2']:+.3f} (p={test1_carbon['p_firm_low_carbon_vs_co2']:.5f}) | r(VRE, CO2)={test1_carbon['r_vre_vs_co2']:+.3f}")
    print(f"  Grids <100 g: EU {test1_carbon['n_below_100_with_firm_ge_50']}/{test1_carbon['n_grids_below_100']} | Global>=30TWh {summary['global_major_grids_benchmark']['n_below_100_with_firm_ge_50']}/{summary['global_major_grids_benchmark']['n_below_100_gco2']} (overlap={summary['global_major_grids_benchmark']['n_eu_overlap_in_global_30twh']}) | Global>=10TWh {summary['global_major_grids_benchmark']['sensitivity_ge_10twh_firm_ge_50']}/{summary['global_major_grids_benchmark']['sensitivity_ge_10twh_n_below_100']}")
    print(f"  2WFE Ind X_TAX (n_ctry={test2_prices['panel_2wfe_ind_xtax']['n_countries']}): gas={test2_prices['panel_2wfe_ind_xtax']['coefs']['gas_ind_x_tax_eur_mwh']}")
    print(f"  2WFE Ind LRG X_TAX (BesAR, n_ctry={test2_prices['panel_2wfe_ind_lrg_xtax']['n_countries']}): gas={test2_prices['panel_2wfe_ind_lrg_xtax']['coefs']['gas_ind_x_tax_eur_mwh']}")
    print(f"  Industry EI 19->24 (>=3/4 sectors, incl NOR, excl 1-sector IRL): n={c_med_elec['n']} r={c_med_elec['r']:+.3f} (p={c_med_elec['p_r']:.4f}) rho={c_med_elec['rho']:+.3f} | 4/4 complete: n={c_comp4_elec['n']} r={c_comp4_elec['r']:+.3f} | Large BesAR: n={c_lrg_elec['n']} r={c_lrg_elec['r']:+.3f}")


if __name__ == "__main__":
    main()
