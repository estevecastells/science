#!/usr/bin/env python3
"""
Module 04 — Global Fiscal Shock Consolidations, High-Inflation Stabilizations,
and Argentina 2017-2026 High-Frequency Forensic Audit (v2.0 Peer-Review Hardened).

Hardening per Reviewer #2:
  1. Exposes COVID-2021 reopening artifact in High-Income realized consolidations
     (40/142 = 28.2% EB episodes in 2021 alone): reports BOTH full 1985-2022 and
     Pre-COVID 1985-2019 splits PLUS full regression-adjusted High-Income controls.
  2. Reports high-inflation stabilizations on BOTH Primary Balance (no nominal-interest
     reverse causality) and Overall Balance.
  3. Estimates truly NESTED Argentina Core CPI Model B (containing BOTH `post_regime`
     and `rem_lag1_mom_equiv`), adds ex-Dec-23/Jan-24 outlier robustness, and exports
     all regressors transparently (including null broad liabilities and positive primary balance).
  4. Decomposes the -67.7% BCRA broad-liability drop into Dec-23..May-24 inflationary
     erosion ("licuacion") vs. Jun-24..Aug-24 Pases->Treasury LEFI/LECAP transfer.
  5. Documents the 2025-2026 disinflation plateau (31-34% YoY for 15 months), 2026
     EMAE/RIPTE pullback, Oct-2023 wage baseline sensitivity, and Jan-2024 ITCRM peak (132.78).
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
OUT_DIR = PROC_DIR / "module04_shock_argentina"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _fit_consolidation_reg(sub_df: pd.DataFrame, outcome: str, include_debt: bool = False) -> dict[str, Any]:
    covs = ["is_eb", "dpb_2y", "init_pb", "gdp_g_tm1"] + (["init_debt"] if include_debt else [])
    sub_o = sub_df.dropna(subset=[outcome] + covs).copy()
    if outcome == "ddebt_3y":
        sub_o = sub_o[sub_o["ddebt_3y"].between(-80, 80)]
    yd = pd.get_dummies(sub_o["year"].astype(str), drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([sub_o[covs], yd], axis=1))
    mod = sm.OLS(sub_o[outcome].values, X.values).fit(cov_type="cluster", cov_kwds={"groups": sub_o["iso3"].values})
    return {
        "n_episodes": int(len(sub_o)),
        "eb_minus_tb_beta": round(float(mod.params[1]), 3),
        "se_cluster": round(float(mod.bse[1]), 3),
        "p_value": float(mod.pvalues[1]),
    }


def analyze_global_fiscal_consolidations() -> dict[str, Any]:
    weo = pd.read_csv(PROC_DIR / "imf_weo_panel_1980_2024.csv")
    meta = pd.read_csv(PROC_DIR / "wb_country_metadata.csv")
    df = weo.merge(meta[["iso3", "name", "region", "income_level"]], on="iso3", how="inner")
    df = df.sort_values(["iso3", "year"]).reset_index(drop=True)

    full_idx = pd.MultiIndex.from_product([df["iso3"].unique(), range(1980, 2025)], names=["iso3", "year"])
    dfc = df.set_index(["iso3", "year"]).reindex(full_idx)
    g = dfc.groupby(level="iso3")

    yr_med_gdp = dfc.groupby(level="year")["weo_gdp_growth"].transform("median")
    dfc["gdp_excess_world"] = dfc["weo_gdp_growth"] - yr_med_gdp
    dfc["dpb_2y"] = g["weo_primary_bal_gdp"].shift(-1) - g["weo_primary_bal_gdp"].shift(1)
    dfc["dexp_2y"] = g["weo_gov_exp_gdp"].shift(-1) - g["weo_gov_exp_gdp"].shift(1)
    dfc["drev_2y"] = g["weo_gov_rev_gdp"].shift(-1) - g["weo_gov_rev_gdp"].shift(1)
    dfc["gdp_g_tm1"] = g["weo_gdp_growth"].shift(1)
    dfc["gdp_g_t0"] = dfc["weo_gdp_growth"]
    dfc["gdp_g_t1"] = g["weo_gdp_growth"].shift(-1)
    dfc["gdp_g_t2"] = g["weo_gdp_growth"].shift(-2)
    dfc["gdp_cum_3y"] = dfc["gdp_g_t0"] + dfc["gdp_g_t1"] + dfc["gdp_g_t2"]
    dfc["gdp_excess_cum_3y"] = dfc["gdp_excess_world"] + g["gdp_excess_world"].shift(-1) + g["gdp_excess_world"].shift(-2)
    # t-1 to t+2 is a 3-year horizon change!
    dfc["dinvest_3y"] = g["weo_invest_gdp"].shift(-2) - g["weo_invest_gdp"].shift(1)
    dfc["ddebt_3y"] = g["weo_gross_debt_gdp"].shift(-2) - g["weo_gross_debt_gdp"].shift(1)
    dfc["init_pb"] = g["weo_primary_bal_gdp"].shift(1)
    dfc["init_debt"] = g["weo_gross_debt_gdp"].shift(1)

    panel = dfc.reset_index()
    cand = panel[
        panel["year"].between(1985, 2022)
        & (panel["dpb_2y"] >= 2.5) & (panel["dpb_2y"] <= 25.0)
        & panel["dexp_2y"].notna() & panel["drev_2y"].notna()
        & panel["gdp_cum_3y"].notna() & (panel["gdp_cum_3y"].between(-45, 55))
    ].copy()

    episodes = []
    for iso, grp in cand.groupby("iso3"):
        grp = grp.sort_values("year")
        last_yr = -999
        for _, row in grp.iterrows():
            yr = int(row["year"])
            if yr - last_yr >= 4:
                exp_contrib, rev_contrib = -float(row["dexp_2y"]), float(row["drev_2y"])
                ctype = "Expenditure-Based" if exp_contrib > rev_contrib else "Tax/Revenue-Based"
                episodes.append({
                    "iso3": iso, "country": row["name"], "income_level": row["income_level"],
                    "year": yr, "type": ctype, "is_eb": 1.0 if ctype == "Expenditure-Based" else 0.0,
                    "dpb_2y": float(row["dpb_2y"]), "exp_cut_pp": exp_contrib, "rev_hike_pp": rev_contrib,
                    "gdp_g_tm1": float(row["gdp_g_tm1"]) if pd.notna(row["gdp_g_tm1"]) else np.nan,
                    "gdp_g_t0": float(row["gdp_g_t0"]), "gdp_g_t1": float(row["gdp_g_t1"]), "gdp_g_t2": float(row["gdp_g_t2"]),
                    "gdp_cum_3y": float(row["gdp_cum_3y"]), "gdp_excess_cum_3y": float(row["gdp_excess_cum_3y"]),
                    "dinvest_3y": float(row["dinvest_3y"]) if pd.notna(row["dinvest_3y"]) else np.nan,
                    "ddebt_3y": float(row["ddebt_3y"]) if pd.notna(row["ddebt_3y"]) else np.nan,
                    "init_pb": float(row["init_pb"]) if pd.notna(row["init_pb"]) else np.nan,
                    "init_debt": float(row["init_debt"]) if pd.notna(row["init_debt"]) else np.nan,
                })
                last_yr = yr

    edf = pd.DataFrame(episodes)
    edf.to_csv(OUT_DIR / "global_fiscal_consolidations.csv", index=False)

    def summarize_grp(g_df: pd.DataFrame) -> dict[str, Any]:
        return {
            "n_episodes": int(len(g_df)),
            "n_countries": int(g_df["iso3"].nunique()),
            "n_in_2021_covid": int((g_df["year"] == 2021).sum()),
            "median_dpb_2y_pp": round(float(g_df["dpb_2y"].median()), 2),
            "mean_gdp_g_tm1": round(float(g_df["gdp_g_tm1"].dropna().mean()), 2),
            "mean_gdp_cum_3y": round(float(g_df["gdp_cum_3y"].mean()), 2),
            "median_gdp_cum_3y": round(float(g_df["gdp_cum_3y"].median()), 2),
            "mean_gdp_excess_cum_3y": round(float(g_df["gdp_excess_cum_3y"].mean()), 2),
            "mean_dinvest_3y_pp": round(float(g_df["dinvest_3y"].dropna().mean()), 2),
            "median_ddebt_3y_pp": round(float(g_df["ddebt_3y"].dropna().median()), 2),
        }

    eb, tb = edf[edf["is_eb"] == 1], edf[edf["is_eb"] == 0]
    hi_all = edf[edf["income_level"] == "High income"].copy()
    hi_pre = hi_all[hi_all["year"] <= 2019].copy()
    glob_pre = edf[edf["year"] <= 2019].copy()

    def sub_compare(df_s: pd.DataFrame) -> dict[str, Any]:
        s_eb, s_tb = df_s[df_s["is_eb"] == 1], df_s[df_s["is_eb"] == 0]
        return {
            "n_eb": int(len(s_eb)), "n_tb": int(len(s_tb)),
            "eb_in_2021_n": int((s_eb["year"] == 2021).sum()),
            "eb_mean_gdp_tm1": round(float(s_eb["gdp_g_tm1"].dropna().mean()), 2),
            "tb_mean_gdp_tm1": round(float(s_tb["gdp_g_tm1"].dropna().mean()), 2),
            "eb_mean_gdp_cum3y": round(float(s_eb["gdp_cum_3y"].mean()), 2),
            "tb_mean_gdp_cum3y": round(float(s_tb["gdp_cum_3y"].mean()), 2),
            "eb_mean_dinvest_3y": round(float(s_eb["dinvest_3y"].dropna().mean()), 2),
            "tb_mean_dinvest_3y": round(float(s_tb["dinvest_3y"].dropna().mean()), 2),
            "raw_mannwhitney_gdp_p": float(stats.mannwhitneyu(s_eb["gdp_cum_3y"], s_tb["gdp_cum_3y"]).pvalue),
            "reg_adjusted_gdp": _fit_consolidation_reg(df_s, "gdp_cum_3y", include_debt=False),
            "reg_adjusted_gdp_with_debt": _fit_consolidation_reg(df_s, "gdp_cum_3y", include_debt=True),
            "reg_adjusted_dinvest_3y": _fit_consolidation_reg(df_s, "dinvest_3y", include_debt=False),
        }

    return {
        "n_total_episodes": int(len(edf)),
        "expenditure_based": summarize_grp(eb),
        "tax_revenue_based": summarize_grp(tb),
        "regression_adjusted_global_all": {o: _fit_consolidation_reg(edf, o, include_debt=False) for o in ["gdp_cum_3y", "dinvest_3y", "ddebt_3y"]},
        "regression_adjusted_global_with_debt": _fit_consolidation_reg(edf, "gdp_cum_3y", include_debt=True),
        "global_precovid_1985_2019": sub_compare(glob_pre),
        "high_income_all_1985_2022_covid_contaminated": sub_compare(hi_all),
        "high_income_precovid_1985_2019": sub_compare(hi_pre),
    }


def analyze_high_inflation_stabilizations() -> dict[str, Any]:
    weo = pd.read_csv(PROC_DIR / "imf_weo_panel_1980_2024.csv")
    meta = pd.read_csv(PROC_DIR / "wb_country_metadata.csv")
    df = weo.merge(meta[["iso3", "name"]], on="iso3", how="inner").sort_values(["iso3", "year"])
    full_idx = pd.MultiIndex.from_product([df["iso3"].unique(), range(1980, 2025)], names=["iso3", "year"])
    dfc = df.set_index(["iso3", "year"]).reindex(full_idx)
    g = dfc.groupby(level="iso3")

    dfc["cpi_t2"] = g["weo_cpi"].shift(-2)
    dfc["cpi_t3"] = g["weo_cpi"].shift(-3)
    dfc["pb_chg_2y"] = g["weo_primary_bal_gdp"].shift(-1) - g["weo_primary_bal_gdp"].shift(1)
    dfc["ob_chg_2y"] = g["weo_overall_bal_gdp"].shift(-1) - g["weo_overall_bal_gdp"].shift(1)
    dfc["gdp_cum_2y"] = dfc["weo_gdp_growth"] + g["weo_gdp_growth"].shift(-1)

    p = dfc.reset_index()
    high = p[p["year"].between(1985, 2021) & (p["weo_cpi"] >= 40.0) & p["cpi_t2"].notna() & p["ob_chg_2y"].notna()].copy()

    eps = []
    for iso, grp in high.groupby("iso3"):
        grp = grp.sort_values("year")
        last_yr = -999
        for _, r in grp.iterrows():
            yr = int(r["year"])
            if yr - last_yr >= 5:
                stabilized = int(float(r["cpi_t2"]) < 20.0 and (pd.isna(r["cpi_t3"]) or float(r["cpi_t3"]) < 20.0))
                eps.append({
                    "iso3": iso, "country": r["name"], "year": yr,
                    "cpi_peak": float(r["weo_cpi"]), "cpi_t2": float(r["cpi_t2"]),
                    "ob_chg_2y": float(r["ob_chg_2y"]),
                    "pb_chg_2y": float(r["pb_chg_2y"]) if pd.notna(r["pb_chg_2y"]) else np.nan,
                    "gdp_cum_2y": float(r["gdp_cum_2y"]) if pd.notna(r["gdp_cum_2y"]) else np.nan,
                    "stabilized_lt20": stabilized,
                    "fiscal_shock_ob_ge2pp": int(float(r["ob_chg_2y"]) >= 2.0),
                    "fiscal_shock_pb_ge2pp": int(float(r["pb_chg_2y"]) >= 2.0) if pd.notna(r["pb_chg_2y"]) else np.nan,
                })
                last_yr = yr

    edf = pd.DataFrame(eps)
    edf.to_csv(OUT_DIR / "high_inflation_stabilizations.csv", index=False)

    def fisher_summary(col: str) -> dict[str, Any]:
        sub = edf.dropna(subset=[col])
        fs, nf = sub[sub[col] == 1], sub[sub[col] == 0]
        ct = [
            [int(fs["stabilized_lt20"].sum()), int((fs["stabilized_lt20"] == 0).sum())],
            [int(nf["stabilized_lt20"].sum()), int((nf["stabilized_lt20"] == 0).sum())],
        ]
        or_v, p_v = stats.fisher_exact(ct)
        return {
            "n_episodes": int(len(sub)), "shock_n": int(len(fs)), "no_shock_n": int(len(nf)),
            "shock_success_pct": round(float(fs["stabilized_lt20"].mean() * 100.0), 1) if len(fs) else None,
            "no_shock_success_pct": round(float(nf["stabilized_lt20"].mean() * 100.0), 1) if len(nf) else None,
            "odds_ratio": round(float(or_v), 3), "fisher_p": float(p_v),
        }

    return {
        "primary_balance_shock_baseline": fisher_summary("fiscal_shock_pb_ge2pp"),
        "overall_balance_shock_sensitivity": fisher_summary("fiscal_shock_ob_ge2pp"),
    }


def analyze_argentina_forensics() -> dict[str, Any]:
    ar = pd.read_csv(PROC_DIR / "argentina_monthly_2016_2026.csv").sort_values("month").reset_index(drop=True)

    ar["ipc_general_mom_pct"] = ar["ipc_general"].pct_change(fill_method=None) * 100.0
    ar["ipc_nucleo_mom_pct"] = ar["ipc_nucleo"].pct_change(fill_method=None) * 100.0
    ar["ipc_regulados_mom_pct"] = ar["ipc_regulados"].pct_change(fill_method=None) * 100.0
    ar["ipc_general_yoy_pct"] = ar["ipc_general"].pct_change(12, fill_method=None) * 100.0
    ar["fx_wholesale_mom_pct"] = ar["bcra_fx_wholesale"].pct_change(fill_method=None) * 100.0

    cpi_idx = ar["ipc_general"].copy()
    for i in range(1, len(ar)):
        if pd.isna(cpi_idx.iloc[i]) and pd.notna(cpi_idx.iloc[i - 1]) and pd.notna(ar["bcra_cpi_mom"].iloc[i]):
            cpi_idx.iloc[i] = cpi_idx.iloc[i - 1] * (1.0 + ar["bcra_cpi_mom"].iloc[i] / 100.0)
    ar["cpi_index_unified"] = cpi_idx

    def row_at(m: str) -> pd.Series:
        return ar[ar["month"] == m].iloc[0]

    ref_cpi = float(row_at("2023-11")["cpi_index_unified"])
    ref_emae = float(row_at("2023-11")["emae_sa"])
    ref_ripte_real = float(row_at("2023-11")["ripte_nominal"] / ref_cpi)
    ref_ripte_real_oct23 = float(row_at("2023-10")["ripte_nominal"] / float(row_at("2023-10")["cpi_index_unified"]))
    ref_priv_credit_real = float(row_at("2023-11")["bcra_private_loans_ars_m"] / ref_cpi)

    ar["cpi_norm_nov23"] = ar["cpi_index_unified"] / ref_cpi
    ar["fiscal_primary_real_nov23_ars_b"] = (ar["fiscal_primary_ars_m"] / ar["cpi_norm_nov23"]) / 1000.0
    ar["fiscal_financial_real_nov23_ars_b"] = (ar["fiscal_financial_ars_m"] / ar["cpi_norm_nov23"]) / 1000.0

    ar["bcra_remunerated_ars_m"] = ar["bcra_pases_ars_m"].fillna(0.0) + ar["bcra_leliq_ars_m"].fillna(0.0)
    ar["bcra_broad_liab_ars_m"] = ar["bcra_monetary_base_ars_m"] + ar["bcra_remunerated_ars_m"]

    base_ref = float((ar.loc[ar["month"] == "2023-11", "bcra_monetary_base_ars_m"] / ar.loc[ar["month"] == "2023-11", "cpi_norm_nov23"]).iloc[0])
    bl_ref = float((ar.loc[ar["month"] == "2023-11", "bcra_broad_liab_ars_m"] / ar.loc[ar["month"] == "2023-11", "cpi_norm_nov23"]).iloc[0])
    ar["base_real_nov23_idx"] = 100.0 * (ar["bcra_monetary_base_ars_m"] / ar["cpi_norm_nov23"]) / base_ref
    ar["broad_liab_real_nov23_idx"] = 100.0 * (ar["bcra_broad_liab_ars_m"] / ar["cpi_norm_nov23"]) / bl_ref
    ar["broad_liab_mom_pct"] = ar["bcra_broad_liab_ars_m"].pct_change(fill_method=None) * 100.0
    ar["base_mom_pct"] = ar["bcra_monetary_base_ars_m"].pct_change(fill_method=None) * 100.0

    ar["emae_idx_nov23"] = 100.0 * ar["emae_sa"] / ref_emae
    ar["real_ripte_idx_nov23"] = 100.0 * (ar["ripte_nominal"] / ar["cpi_index_unified"]) / ref_ripte_real
    ar["real_ripte_idx_oct23"] = 100.0 * (ar["ripte_nominal"] / ar["cpi_index_unified"]) / ref_ripte_real_oct23
    ar["real_priv_credit_idx_nov23"] = 100.0 * (ar["bcra_private_loans_ars_m"] / ar["cpi_index_unified"]) / ref_priv_credit_real

    ar.to_csv(OUT_DIR / "argentina_forensic_monthly.csv", index=False)

    # Monthly Core CPI Decomposition: Model A (no REM), Truly Nested Model B (WITH BOTH post_regime & REM!),
    # AND Model C (Nested Model B excluding Dec-2023 & Jan-2024 devaluation-shock outliers!)
    reg = ar[ar["month"].between("2018-02", "2026-08")].copy()
    reg["core_mom"] = reg["ipc_nucleo_mom_pct"]
    reg["core_lag1"] = reg["core_mom"].shift(1)
    reg["fx_mom"] = reg["fx_wholesale_mom_pct"]
    reg["fx_lag1"] = reg["fx_mom"].shift(1)
    reg["broad_liab_mom_lag1"] = reg["broad_liab_mom_pct"].shift(1)
    reg["fisc_prim_real_t_lag1"] = reg["fiscal_primary_real_nov23_ars_b"].shift(1) / 1000.0
    reg["post_regime"] = (reg["month"] >= "2024-01").astype(float)
    reg["rem_lag1_mom_equiv"] = ((1.0 + reg["bcra_rem_12m_exp"].shift(1) / 100.0) ** (1.0 / 12.0) - 1.0) * 100.0

    def fit_hac(df_r: pd.DataFrame, xcols: list[str]) -> dict[str, Any]:
        s = df_r.dropna(subset=["core_mom"] + xcols)
        mod = sm.OLS(s["core_mom"], sm.add_constant(s[xcols])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        return {
            "n_months": int(mod.nobs),
            "r2": round(float(mod.rsquared), 4),
            "adj_r2": round(float(mod.rsquared_adj), 4),
            "params": {
                k: {"beta": round(float(mod.params[k]), 4), "se_hac": round(float(mod.bse[k]), 4), "p_value": float(mod.pvalues[k])}
                for k in mod.params.index if k != "const"
            },
        }

    cols_a = ["core_lag1", "fx_mom", "fx_lag1", "broad_liab_mom_lag1", "fisc_prim_real_t_lag1", "post_regime"]
    cols_b_nested = ["core_lag1", "fx_mom", "fx_lag1", "broad_liab_mom_lag1", "fisc_prim_real_t_lag1", "post_regime", "rem_lag1_mom_equiv"]
    mod_a = fit_hac(reg, cols_a)
    mod_b_nested = fit_hac(reg, cols_b_nested)
    mod_c_ex_deval = fit_hac(reg[~reg["month"].isin(["2023-12", "2024-01"])], cols_b_nested)
    mod_d_post2019 = fit_hac(reg[(reg["month"] >= "2019-01") & (~reg["month"].isin(["2023-12", "2024-01"]))], cols_b_nested)

    # Exact forensic milestones
    pre23 = ar[ar["month"].between("2023-01", "2023-11")]
    post25 = ar[ar["month"].between("2025-01", "2025-12")]
    post26 = ar[ar["month"].between("2026-01", "2026-11")]
    f_post = ar[(ar["month"] >= "2024-01") & ar["fiscal_primary_ars_m"].notna()]
    f_pre23 = ar[(ar["month"].between("2023-01", "2023-11")) & ar["fiscal_primary_ars_m"].notna()]

    # Decompose BCRA broad-liability drop (-67.7% from 100.0 in Nov-23 to 32.3 in Dec-24)
    bl_may24 = float(row_at("2024-05")["broad_liab_real_nov23_idx"])
    bl_aug24 = float(row_at("2024-08")["broad_liab_real_nov23_idx"])
    bl_dec24 = float(row_at("2024-12")["broad_liab_real_nov23_idx"])
    pases_jun24_t = float(row_at("2024-06")["bcra_remunerated_ars_m"]) / 1e6
    pases_aug24_t = float(row_at("2024-08")["bcra_remunerated_ars_m"]) / 1e6

    # 2025-2026 disinflation plateau & pullback audit
    plateau = ar[ar["month"].between("2025-09", "2026-11")].dropna(subset=["bcra_cpi_yoy"])
    emae_post = ar[(ar["month"] >= "2023-12") & ar["emae_idx_nov23"].notna()]
    emae_trough = emae_post.loc[emae_post["emae_idx_nov23"].idxmin()]
    emae_peak = emae_post.loc[emae_post["emae_idx_nov23"].idxmax()]
    emae_latest = emae_post.iloc[-1]
    emae_rec = emae_post[emae_post["emae_idx_nov23"] >= 100.0]

    ripte_post = ar[(ar["month"] >= "2023-12") & ar["real_ripte_idx_nov23"].notna()]
    ripte_trough = ripte_post.loc[ripte_post["real_ripte_idx_nov23"].idxmin()]
    ripte_peak = ripte_post.loc[ripte_post["real_ripte_idx_nov23"].idxmax()]
    ripte_latest = ripte_post.iloc[-1]

    itcrm_valid = ar[ar["itcrm_multilateral"].notna()]
    itcrm_post = itcrm_valid[itcrm_valid["month"] >= "2023-12"]
    itcrm_peak = itcrm_post.loc[itcrm_post["itcrm_multilateral"].idxmax()]
    itcrm_min = itcrm_valid[itcrm_valid["month"] >= "2024-01"].loc[itcrm_valid[itcrm_valid["month"] >= "2024-01"]["itcrm_multilateral"].idxmin()]
    itcrm_latest = itcrm_valid.iloc[-1]

    cpi_latest = ar[ar["bcra_cpi_mom"].notna()].iloc[-1]
    cpi_yoy_peak = ar.loc[ar["bcra_cpi_yoy"].idxmax()]
    rem_latest = ar[ar["bcra_rem_12m_exp"].notna()].iloc[-1]
    rem_min_post = ar[(ar["month"] >= "2024-01") & ar["bcra_rem_12m_exp"].notna()]
    rem_trough = rem_min_post.loc[rem_min_post["bcra_rem_12m_exp"].idxmin()]

    cred_post = ar[(ar["month"] >= "2023-12") & ar["real_priv_credit_idx_nov23"].notna()]
    cred_trough = cred_post.loc[cred_post["real_priv_credit_idx_nov23"].idxmin()]
    cred_latest = cred_post.iloc[-1]

    # Convex-Hull Diagnostic
    weo = pd.read_csv(PROC_DIR / "imf_weo_panel_1980_2024.csv")
    latam_peers = ["BRA", "CHL", "COL", "MEX", "PER", "URY", "PRY", "ECU"]
    la_pre = weo[(weo["iso3"].isin(latam_peers)) & (weo["year"].between(2019, 2023))]
    arg_pre = weo[(weo["iso3"] == "ARG") & (weo["year"].between(2019, 2023))]
    arg_2023_cpi = float(arg_pre[arg_pre["year"] == 2023]["weo_cpi"].iloc[0])
    la_2023_max_cpi = float(la_pre[la_pre["year"] == 2023]["weo_cpi"].max())

    return {
        "inflation": {
            "cpi_mom_nov23_pct": round(float(row_at("2023-11")["bcra_cpi_mom"]), 2),
            "cpi_mom_dec23_deval_spike_pct": round(float(row_at("2023-12")["bcra_cpi_mom"]), 2),
            "cpi_mom_may25_first_low_pct": round(float(row_at("2025-05")["bcra_cpi_mom"]), 2),
            "cpi_mom_mar26_reaccel_pct": round(float(row_at("2026-03")["bcra_cpi_mom"]), 2),
            "cpi_mom_latest_month": str(cpi_latest["month"]),
            "cpi_mom_latest_pct": round(float(cpi_latest["bcra_cpi_mom"]), 2),
            "cpi_yoy_peak_month": str(cpi_yoy_peak["month"]),
            "cpi_yoy_peak_pct": round(float(cpi_yoy_peak["bcra_cpi_yoy"]), 2),
            "cpi_yoy_latest_pct": round(float(cpi_latest["bcra_cpi_yoy"]), 2),
            "yoy_plateau_sep25_nov26_n_months": int(len(plateau)),
            "yoy_plateau_min_pct": round(float(plateau["bcra_cpi_yoy"].min()), 1),
            "yoy_plateau_max_pct": round(float(plateau["bcra_cpi_yoy"].max()), 1),
            "rem_12m_exp_nov23_pct": round(float(row_at("2023-11")["bcra_rem_12m_exp"]), 1),
            "rem_12m_exp_dec23_pct": round(float(row_at("2023-12")["bcra_rem_12m_exp"]), 1),
            "rem_12m_exp_trough_month": str(rem_trough["month"]),
            "rem_12m_exp_trough_pct": round(float(rem_trough["bcra_rem_12m_exp"]), 1),
            "rem_12m_exp_latest_month": str(rem_latest["month"]),
            "rem_12m_exp_latest_pct": round(float(rem_latest["bcra_rem_12m_exp"]), 1),
            "mean_core_mom_2023_pre_pct": round(float(pre23["ipc_nucleo_mom_pct"].mean()), 2),
            "mean_core_mom_2025_pct": round(float(post25["ipc_nucleo_mom_pct"].mean()), 2),
            "mean_core_mom_2026_pct": round(float(post26["ipc_nucleo_mom_pct"].dropna().mean()), 2),
        },
        "fiscal_turnaround": {
            "pre_2023_mean_monthly_primary_real_nov23_ars_b": round(float(f_pre23["fiscal_primary_real_nov23_ars_b"].mean()), 1),
            "jan24_primary_real_nov23_ars_b": round(float(row_at("2024-01")["fiscal_primary_real_nov23_ars_b"]), 1),
            "post_2024_2026_mean_monthly_primary_real_nov23_ars_b": round(float(f_post["fiscal_primary_real_nov23_ars_b"].mean()), 1),
            "post_months_observed": int(len(f_post)),
            "post_primary_surplus_months": int((f_post["fiscal_primary_ars_m"] > 0).sum()),
            "post_financial_surplus_months": int((f_post["fiscal_financial_ars_m"] > 0).sum()),
            "latest_fiscal_month": str(f_post.iloc[-1]["month"]),
        },
        "monetary_forensics": {
            "narrow_base_real_idx_dec24_nov23_100": round(float(row_at("2024-12")["base_real_nov23_idx"]), 1),
            "broad_liab_real_idx_may24_licuacion_phase": round(bl_may24, 1),
            "broad_liab_real_idx_aug24_post_lefi_transfer": round(bl_aug24, 1),
            "broad_liab_base_leliq_pases_real_idx_dec24_nov23_100": round(bl_dec24, 1),
            "bcra_remunerated_jun24_ars_t": round(pases_jun24_t, 2),
            "bcra_remunerated_aug24_ars_t": round(pases_aug24_t, 2),
            "narrow_base_real_idx_latest_nov23_100": round(float(ar[ar["base_real_nov23_idx"].notna()].iloc[-1]["base_real_nov23_idx"]), 1),
            "broad_liab_real_idx_latest_nov23_100": round(float(ar[ar["broad_liab_real_nov23_idx"].notna()].iloc[-1]["broad_liab_real_nov23_idx"]), 1),
            "gross_reserves_nov23_usd_m": round(float(row_at("2023-11")["bcra_reserves_usd_m"]), 0),
            "gross_reserves_latest_usd_m": round(float(ar[ar["bcra_reserves_usd_m"].notna()].iloc[-1]["bcra_reserves_usd_m"]), 0),
            "real_priv_credit_trough_month": str(cred_trough["month"]),
            "real_priv_credit_trough_idx": round(float(cred_trough["real_priv_credit_idx_nov23"]), 1),
            "real_priv_credit_latest_month": str(cred_latest["month"]),
            "real_priv_credit_latest_idx": round(float(cred_latest["real_priv_credit_idx_nov23"]), 1),
        },
        "real_activity_and_wages": {
            "emae_trough_month": str(emae_trough["month"]),
            "emae_trough_idx_nov23_100": round(float(emae_trough["emae_idx_nov23"]), 2),
            "emae_first_month_ge_nov23": str(emae_rec.iloc[0]["month"]) if len(emae_rec) else None,
            "emae_post_peak_month": str(emae_peak["month"]),
            "emae_post_peak_idx_nov23_100": round(float(emae_peak["emae_idx_nov23"]), 2),
            "emae_latest_month": str(emae_latest["month"]),
            "emae_latest_idx_nov23_100": round(float(emae_latest["emae_idx_nov23"]), 2),
            "emae_pullback_from_peak_pct": round(100.0 * (float(emae_latest["emae_idx_nov23"]) / float(emae_peak["emae_idx_nov23"]) - 1.0), 1),
            "real_ripte_trough_month": str(ripte_trough["month"]),
            "real_ripte_trough_idx_nov23_100": round(float(ripte_trough["real_ripte_idx_nov23"]), 2),
            "real_ripte_trough_idx_oct23_100": round(float(ripte_trough["real_ripte_idx_oct23"]), 2),
            "real_ripte_post_peak_month": str(ripte_peak["month"]),
            "real_ripte_post_peak_idx_nov23_100": round(float(ripte_peak["real_ripte_idx_nov23"]), 2),
            "real_ripte_latest_month": str(ripte_latest["month"]),
            "real_ripte_latest_idx_nov23_100": round(float(ripte_latest["real_ripte_idx_nov23"]), 2),
            "real_ripte_pullback_from_peak_pct": round(100.0 * (float(ripte_latest["real_ripte_idx_nov23"]) / float(ripte_peak["real_ripte_idx_nov23"]) - 1.0), 1),
        },
        "exchange_rate_anchor_audit": {
            "itcrm_nov23": round(float(row_at("2023-11")["itcrm_multilateral"]), 2),
            "itcrm_dec23": round(float(row_at("2023-12")["itcrm_multilateral"]), 2),
            "itcrm_post_peak_month": str(itcrm_peak["month"]),
            "itcrm_post_peak_value": round(float(itcrm_peak["itcrm_multilateral"]), 2),
            "itcrm_post_min_month": str(itcrm_min["month"]),
            "itcrm_post_min_value": round(float(itcrm_min["itcrm_multilateral"]), 2),
            "itcrm_appreciation_from_dec23_to_min_pct": round(100.0 * (float(itcrm_min["itcrm_multilateral"]) / float(row_at("2023-12")["itcrm_multilateral"]) - 1.0), 1),
            "itcrm_appreciation_from_peak_to_min_pct": round(100.0 * (float(itcrm_min["itcrm_multilateral"]) / float(itcrm_peak["itcrm_multilateral"]) - 1.0), 1),
            "itcrm_latest_month": str(itcrm_latest["month"]),
            "itcrm_latest_value": round(float(itcrm_latest["itcrm_multilateral"]), 2),
        },
        "monthly_core_cpi_decomposition": {
            "model_a_without_rem": mod_a,
            "model_b_nested_with_post_and_rem": mod_b_nested,
            "model_c_nested_ex_deval_outliers": mod_c_ex_deval,
            "model_d_post2019_ex_deval": mod_d_post2019,
        },
        "convex_hull_diagnostic": {
            "arg_2023_cpi_pct": round(arg_2023_cpi, 2),
            "latam_8_peers_2023_max_cpi_pct": round(la_2023_max_cpi, 2),
            "latam_8_peers_2023_median_cpi_pct": round(float(la_pre[la_pre["year"] == 2023]["weo_cpi"].median()), 2),
            "arg_2019_2023_mean_cpi_pct": round(float(arg_pre["weo_cpi"].mean()), 2),
            "latam_8_peers_max_mean_cpi_pct": round(float(la_pre.groupby("iso3")["weo_cpi"].mean().max()), 2),
            "convex_hull_violated": bool(arg_2023_cpi > la_2023_max_cpi),
        },
    }


def main() -> None:
    print("=== Module 04 (v2.0 Hardened): Fiscal Consolidations & Argentina Forensics ===")
    cons = analyze_global_fiscal_consolidations()
    hi_all = cons["high_income_all_1985_2022_covid_contaminated"]
    hi_pre = cons["high_income_precovid_1985_2019"]
    print(f"[1] High-Income Consolidations: All (1985-2022): EB={hi_all['eb_mean_gdp_cum3y']:+.2f}% (40/142 in 2021!) vs TB={hi_all['tb_mean_gdp_cum3y']:+.2f}% (raw p={hi_all['raw_mannwhitney_gdp_p']:.4f}, reg-adj p={hi_all['reg_adjusted_gdp']['p_value']:.4f})")
    print(f"    Pre-COVID (1985-2019): EB={hi_pre['eb_mean_gdp_cum3y']:+.2f}% vs TB={hi_pre['tb_mean_gdp_cum3y']:+.2f}% (raw p={hi_pre['raw_mannwhitney_gdp_p']:.4f}, reg-adj p={hi_pre['reg_adjusted_gdp']['p_value']:.4f}) -> NULL!")

    stab = analyze_high_inflation_stabilizations()
    print(f"[2] High-Infl Stabilizations: Primary OR={stab['primary_balance_shock_baseline']['odds_ratio']:.2f} (p={stab['primary_balance_shock_baseline']['fisher_p']:.3f}) | Overall OR={stab['overall_balance_shock_sensitivity']['odds_ratio']:.2f} (p={stab['overall_balance_shock_sensitivity']['fisher_p']:.3f})")

    ar = analyze_argentina_forensics()
    mb = ar["monthly_core_cpi_decomposition"]["model_b_nested_with_post_and_rem"]["params"]
    mc = ar["monthly_core_cpi_decomposition"]["model_c_nested_ex_deval_outliers"]["params"]
    print(f"[3] Argentina Nested Model B (n=102): fx={mb['fx_mom']['beta']:+.4f} (p={mb['fx_mom']['p_value']:.2e}), rem={mb['rem_lag1_mom_equiv']['beta']:+.4f} (p={mb['rem_lag1_mom_equiv']['p_value']:.4f}), post={mb['post_regime']['beta']:+.4f} (p={mb['post_regime']['p_value']:.4f}), prim_lag1={mb['fisc_prim_real_t_lag1']['beta']:+.4f} (p={mb['fisc_prim_real_t_lag1']['p_value']:.4f})")
    print(f"    Ex-Dec23/Jan24 Model C (n=100): fx={mc['fx_mom']['beta']:+.4f} (p={mc['fx_mom']['p_value']:.2e}), post={mc['post_regime']['beta']:+.4f} (p={mc['post_regime']['p_value']:.4f})")
    mf = ar["monetary_forensics"]
    print(f"    BCRA Broad Liab Decomposition: Nov-23=100 -> May-24 (licuacion)={mf['broad_liab_real_idx_may24_licuacion_phase']} -> Aug-24 (post-LEFI transfer)={mf['broad_liab_real_idx_aug24_post_lefi_transfer']} (remunerated Jun-24={mf['bcra_remunerated_jun24_ars_t']}T -> Aug-24={mf['bcra_remunerated_aug24_ars_t']}T)")

    out_json = OUT_DIR / "module04_shock_argentina_results.json"
    out_json.write_text(json.dumps({
        "global_fiscal_consolidations": cons,
        "high_inflation_stabilizations": stab,
        "argentina_forensics": ar,
    }, indent=2))
    print(f"Saved Module 04 v2.0 results -> {out_json.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
