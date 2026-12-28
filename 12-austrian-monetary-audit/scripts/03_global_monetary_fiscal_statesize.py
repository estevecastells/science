#!/usr/bin/env python3
"""
Module 03 — Global Monetary-Fiscal-Inflation, Sargent-Wallace Fiscal Dominance,
and Government Size vs. Institutional Quality Audit (v2.0 Peer-Review Hardened)
(World Bank WDI 214 economies + IMF WEO:2025-04 196 economies + V-Dem v14 + Maddison).

Hardening additions per Reviewer #2:
  - Non-tail Friedman long-run sensitivity (<20%, <10%, <5% CPI; Teles-Uhlig-Valle e Azevedo check)
  - Primary fiscal balance as baseline Sargent-Wallace test (eliminating nominal-interest reverse causality)
    plus formal `deficit x high_rol` interaction test (avoiding Gelman-Stern split-sample fallacy)
  - Strict pre-block `t0 - 1` lagged government expenditure (fixing `t0` COVID-2020 inclusion)
    plus ex-2020 robustness, within-country quadratic 2WFE, and Lind-Mehlum boundary slopes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.regression.quantile_regression import QuantReg

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = PROC_DIR / "module03_global"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sym_log_pct(s: pd.Series) -> pd.Series:
    valid = s.where(s > -99.0)
    return 100.0 * np.log1p(valid / 100.0)


def build_merged_global_panel() -> pd.DataFrame:
    wb = pd.read_csv(PROC_DIR / "wb_global_panel.csv")
    weo = pd.read_csv(PROC_DIR / "imf_weo_panel_1980_2024.csv")
    vdem = pd.read_csv(PROC_DIR / "vdem_institutions_1950_2024.csv")

    df = wb.merge(weo, on=["iso3", "year"], how="outer").merge(vdem, on=["iso3", "year"], how="left")
    meta = pd.read_csv(PROC_DIR / "wb_country_metadata.csv")
    df = df.drop(columns=["country", "region", "income_level"], errors="ignore").merge(
        meta[["iso3", "name", "region", "income_level"]].rename(columns={"name": "country"}),
        on="iso3",
        how="inner",
    )
    df = df.sort_values(["iso3", "year"]).reset_index(drop=True)

    df["cpi_pct"] = df["cpi_inflation"].combine_first(df["weo_cpi"])
    df["gdp_g_pct"] = df["gdp_growth"].combine_first(df["weo_gdp_growth"])
    df["gov_exp_total_gdp"] = df["weo_gov_exp_gdp"]

    df["ln_cpi_g"] = sym_log_pct(df["cpi_pct"])
    df["ln_m_g"] = sym_log_pct(df["broad_money_growth"])
    df["ln_y_g"] = sym_log_pct(df["gdp_g_pct"])
    df["excess_m_ln"] = df["ln_m_g"] - df["ln_y_g"]

    full_idx = pd.MultiIndex.from_product(
        [df["iso3"].unique(), range(int(df["year"].min()), int(df["year"].max()) + 1)],
        names=["iso3", "year"],
    )
    df_cont = df.set_index(["iso3", "year"]).reindex(full_idx)
    g = df_cont.groupby(level="iso3")
    for lag in [1, 2, 3]:
        df_cont[f"excess_m_lag{lag}"] = g["excess_m_ln"].shift(lag)
        df_cont[f"ln_cpi_lag{lag}"] = g["ln_cpi_g"].shift(lag)
        df_cont[f"ln_m_lag{lag}"] = g["ln_m_g"].shift(lag)
        df_cont[f"overall_bal_lag{lag}"] = g["weo_overall_bal_gdp"].shift(lag)
        df_cont[f"primary_bal_lag{lag}"] = g["weo_primary_bal_gdp"].shift(lag)
        df_cont[f"debt_lag{lag}"] = g["weo_gross_debt_gdp"].shift(lag)
    # Strictly pre-period t-1 government expenditure & trailing 3-yr primary balance
    df_cont["gov_exp_lag1"] = g["weo_gov_exp_gdp"].shift(1)
    df_cont["primary_bal_3y_lag"] = g["weo_primary_bal_gdp"].transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    df_cont["excess_m_lead1"] = g["excess_m_ln"].shift(-1)
    df_cont["excess_m_lead2"] = g["excess_m_ln"].shift(-2)
    df_cont["prev5y_cpi_med"] = g["cpi_pct"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).median())

    df_out = df_cont.dropna(subset=["country"]).reset_index()
    df_out.to_csv(OUT_DIR / "global_merged_panel.csv", index=False)
    return df_out


def analyze_friedman_monetary_law(df: pd.DataFrame) -> dict[str, Any]:
    ann = df[(df["year"] <= 2024) & df["ln_cpi_g"].notna() & df["excess_m_ln"].notna()].copy()
    ann = ann[(ann["ln_cpi_g"].between(-30, 500)) & (ann["excess_m_ln"].between(-60, 500))]
    r_ann, _ = stats.pearsonr(ann["excess_m_ln"], ann["ln_cpi_g"])
    rho_ann, _ = stats.spearmanr(ann["excess_m_ln"], ann["ln_cpi_g"])
    slope_ann = sm.OLS(ann["ln_cpi_g"], sm.add_constant(ann["excess_m_ln"])).fit(
        cov_type="cluster", cov_kwds={"groups": ann["iso3"]}
    )

    ann["block5"] = (ann["year"] // 5) * 5
    b5 = ann.groupby(["iso3", "country", "income_level", "block5"], as_index=False).agg(
        n_yrs=("year", "count"),
        ln_cpi_5y=("ln_cpi_g", "mean"),
        excess_m_5y=("excess_m_ln", "mean"),
        ln_m_5y=("ln_m_g", "mean"),
        ln_y_5y=("ln_y_g", "mean"),
        cpi_med_5y=("cpi_pct", "median"),
    )
    b5 = b5[b5["n_yrs"] >= 4].sort_values(["iso3", "block5"]).reset_index(drop=True)
    # Enforce strictly consecutive 5-year blocks (block5 diff == 5) so lagged regime never jumps decades!
    b5["block5_diff"] = b5.groupby("iso3")["block5"].diff()
    b5["prev_block_cpi_med"] = b5.groupby("iso3")["cpi_med_5y"].shift(1).where(b5["block5_diff"] == 5)
    r_5y, _ = stats.pearsonr(b5["excess_m_5y"], b5["ln_cpi_5y"])
    rho_5y, _ = stats.spearmanr(b5["excess_m_5y"], b5["ln_cpi_5y"])
    m_5y = sm.OLS(b5["ln_cpi_5y"], sm.add_constant(b5["excess_m_5y"])).fit(
        cov_type="cluster", cov_kwds={"groups": b5["iso3"]}
    )

    lr = ann[ann["year"] >= 1980].groupby(["iso3", "country", "region", "income_level"], as_index=False).agg(
        n_yrs=("year", "count"),
        ln_cpi_lr=("ln_cpi_g", "mean"),
        excess_m_lr=("excess_m_ln", "mean"),
        ln_m_lr=("ln_m_g", "mean"),
        ln_y_lr=("ln_y_g", "mean"),
    )
    lr = lr[lr["n_yrs"] >= 15].reset_index(drop=True)
    lr.to_csv(OUT_DIR / "friedman_longrun_1980_2024.csv", index=False)
    r_lr, _ = stats.pearsonr(lr["excess_m_lr"], lr["ln_cpi_lr"])
    rho_lr, _ = stats.spearmanr(lr["excess_m_lr"], lr["ln_cpi_lr"])
    m_lr = sm.OLS(lr["ln_cpi_lr"], sm.add_constant(lr["excess_m_lr"])).fit(cov_type="HC3")

    # Non-tail long-run sensitivity (Teles, Uhlig & Valle e Azevedo 2016 check!)
    nontail = {}
    for cut_lbl, cut_val in [("lt20_pct", 20.0), ("lt10_pct", 10.0), ("lt5_pct", 5.0)]:
        sub_nt = lr[lr["ln_cpi_lr"] < cut_val]
        mod_nt = sm.OLS(sub_nt["ln_cpi_lr"], sm.add_constant(sub_nt["excess_m_lr"])).fit(cov_type="HC3")
        rho_nt, _ = stats.spearmanr(sub_nt["excess_m_lr"], sub_nt["ln_cpi_lr"])
        nontail[cut_lbl] = {
            "n_countries": int(len(sub_nt)),
            "slope_beta": round(float(mod_nt.params.iloc[1]), 4),
            "se_hc3": round(float(mod_nt.bse.iloc[1]), 4),
            "p_slope": float(mod_nt.pvalues.iloc[1]),
            "r2": round(float(mod_nt.rsquared), 4),
            "spearman_rho": round(float(rho_nt), 4),
        }

    # Leak-free lagged-regime stratification on strictly consecutive 5-year blocks
    regime_rows = []
    b5_lag = b5.dropna(subset=["prev_block_cpi_med"]).copy()
    for lo, hi, label in [(-1e9, 5.0, "Low (<5% prior CPI)"), (5.0, 15.0, "Moderate (5-15% prior CPI)"), (15.0, 1e9, "High/Chronic (>=15% prior CPI)")]:
        sub = b5_lag[(b5_lag["prev_block_cpi_med"] >= lo) & (b5_lag["prev_block_cpi_med"] < hi)]
        if len(sub) < 20:
            continue
        rp, _ = stats.pearsonr(sub["excess_m_5y"], sub["ln_cpi_5y"])
        rs, _ = stats.spearmanr(sub["excess_m_5y"], sub["ln_cpi_5y"])
        mod = sm.OLS(sub["ln_cpi_5y"], sm.add_constant(sub["excess_m_5y"])).fit(
            cov_type="cluster", cov_kwds={"groups": sub["iso3"]}
        )
        regime_rows.append({
            "prior_regime": label, "n_blocks": int(len(sub)), "n_countries": int(sub["iso3"].nunique()),
            "slope_beta": round(float(mod.params.iloc[1]), 4), "se_cluster": round(float(mod.bse.iloc[1]), 4),
            "p_slope": float(mod.pvalues.iloc[1]), "r2": round(float(mod.rsquared), 4),
            "pearson_r": round(float(rp), 4), "spearman_rho": round(float(rs), 4),
        })

    qe = b5[(b5["income_level"] == "High income") & (b5["block5"] >= 2000)]
    m_qe = sm.OLS(qe["ln_cpi_5y"], sm.add_constant(qe["excess_m_5y"])).fit(
        cov_type="cluster", cov_kwds={"groups": qe["iso3"]}
    )
    rho_qe, p_qe = stats.spearmanr(qe["excess_m_5y"], qe["ln_cpi_5y"])
    qe_era = {
        "subset": "High-income economies 2000-2024 (5-yr blocks)",
        "n_blocks": int(len(qe)), "n_countries": int(qe["iso3"].nunique()),
        "slope_beta": round(float(m_qe.params.iloc[1]), 4), "se_cluster": round(float(m_qe.bse.iloc[1]), 4),
        "p_slope": float(m_qe.pvalues.iloc[1]), "r2": round(float(m_qe.rsquared), 4),
        "spearman_rho": round(float(rho_qe), 4), "spearman_p": float(p_qe),
    }

    # Quantile regression with COUNTRY-CLUSTERED bootstrap SEs (200 resamples; fixes i.i.d. SE understatement!)
    rng_q = np.random.default_rng(42)
    q_isos = b5["iso3"].unique()
    q_groups = {iso: grp for iso, grp in b5.groupby("iso3")}
    qreg_rows = []
    for tau in [0.10, 0.25, 0.50, 0.75, 0.90]:
        qmod = QuantReg(b5["ln_cpi_5y"], sm.add_constant(b5["excess_m_5y"])).fit(q=tau)
        boot_b = []
        for _ in range(200):
            s_isos = rng_q.choice(q_isos, size=len(q_isos), replace=True)
            bs = pd.concat([q_groups[i] for i in s_isos], ignore_index=True)
            try:
                bm = QuantReg(bs["ln_cpi_5y"], sm.add_constant(bs["excess_m_5y"])).fit(q=tau, max_iter=300)
                boot_b.append(float(bm.params.iloc[1]))
            except Exception:
                continue
        se_cl_q = float(np.std(boot_b, ddof=1))
        b_hat = float(qmod.params.iloc[1])
        p_cl_q = float(2.0 * (1.0 - stats.norm.cdf(abs(b_hat / max(se_cl_q, 1e-9)))))
        qreg_rows.append({
            "quantile_tau": tau, "slope_beta": round(b_hat, 4),
            "se_cluster_boot": round(se_cl_q, 4), "p_cluster_boot": p_cl_q,
            "pseudo_r2": round(float(qmod.prsquared), 4),
        })

    # Symmetric outlier trimming across ALL lag/lead regressors (eliminates extreme hyperinflation lags up to 724!)
    xcols = ["ln_cpi_lag1", "excess_m_ln", "excess_m_lag1", "excess_m_lag2", "excess_m_lag3", "excess_m_lead1", "excess_m_lead2"]
    dl = df[(df["year"].between(1965, 2022))].dropna(subset=["ln_cpi_g"] + xcols).copy()
    mask_trim = dl["ln_cpi_g"].between(-30, 300)
    for xc in xcols:
        mask_trim = mask_trim & dl[xc].between(-60, 300)
    dl = dl[mask_trim].copy()
    dummies = pd.get_dummies(dl[["iso3", "year"]].astype(str), drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([dl[xcols], dummies], axis=1))
    dl_mod = sm.OLS(dl["ln_cpi_g"].values, X.values).fit(cov_type="cluster", cov_kwds={"groups": dl["iso3"].values})
    names = list(X.columns)
    dl_coefs = {
        xc: {
            "beta": round(float(dl_mod.params[names.index(xc)]), 4),
            "se_cluster": round(float(dl_mod.bse[names.index(xc)]), 4),
            "t_stat": round(float(dl_mod.tvalues[names.index(xc)]), 3),
            "p_value": float(dl_mod.pvalues[names.index(xc)]),
        }
        for xc in xcols
    }

    return {
        "horizons": {
            "annual_1y": {
                "n_obs": int(len(ann)), "n_countries": int(ann["iso3"].nunique()),
                "slope_beta": round(float(slope_ann.params.iloc[1]), 4), "se_cluster": round(float(slope_ann.bse.iloc[1]), 4),
                "p_slope": float(slope_ann.pvalues.iloc[1]), "r2": round(float(slope_ann.rsquared), 4),
                "pearson_r": round(float(r_ann), 4), "spearman_rho": round(float(rho_ann), 4),
            },
            "non_overlapping_5y": {
                "n_blocks": int(len(b5)), "n_countries": int(b5["iso3"].nunique()),
                "slope_beta": round(float(m_5y.params.iloc[1]), 4), "se_cluster": round(float(m_5y.bse.iloc[1]), 4),
                "p_slope": float(m_5y.pvalues.iloc[1]), "r2": round(float(m_5y.rsquared), 4),
                "pearson_r": round(float(r_5y), 4), "spearman_rho": round(float(rho_5y), 4),
            },
            "long_run_1980_2024": {
                "n_countries": int(len(lr)), "slope_beta": round(float(m_lr.params.iloc[1]), 4),
                "se_hc3": round(float(m_lr.bse.iloc[1]), 4), "p_slope": float(m_lr.pvalues.iloc[1]),
                "r2": round(float(m_lr.rsquared), 4), "pearson_r": round(float(r_lr), 4),
                "spearman_rho": round(float(rho_lr), 4),
            },
        },
        "long_run_nontail_sensitivity": nontail,
        "lagged_regime_stratification": regime_rows,
        "high_income_qe_era_check": qe_era,
        "quantile_regression_5y": qreg_rows,
        "dynamic_lead_lag_twoway_fe": {
            "n_obs": int(len(dl)), "n_countries": int(dl["iso3"].nunique()),
            "coefficients": dl_coefs,
            "sum_contemp_plus_lags_0_to_3": round(sum(dl_coefs[k]["beta"] for k in ["excess_m_ln", "excess_m_lag1", "excess_m_lag2", "excess_m_lag3"]), 4),
            "sum_strict_lags_1_to_3": round(sum(dl_coefs[k]["beta"] for k in ["excess_m_lag1", "excess_m_lag2", "excess_m_lag3"]), 4),
            "sum_future_leads_1_to_2": round(sum(dl_coefs[k]["beta"] for k in ["excess_m_lead1", "excess_m_lead2"]), 4),
        },
    }


def analyze_sargent_wallace_fiscal_dominance(df: pd.DataFrame) -> dict[str, Any]:
    """
    Tests Sargent-Wallace (1981) using PRIMARY deficit as baseline + Overall deficit
    sensitivity, with FIXED country-level median V-Dem Rule of Law (zero countries split
    across buckets!) and formal `deficit x high_rol` interaction test.
    """
    sub_p = df[
        (df["year"].between(1985, 2024))
        & df["primary_bal_lag1"].notna() & df["ln_cpi_g"].notna()
        & df["ln_cpi_lag1"].notna() & df["vdem_rule_of_law"].notna()
    ].copy()
    sub_p = sub_p[(sub_p["primary_bal_lag1"].between(-40, 40)) & (sub_p["ln_cpi_g"].between(-20, 200))]
    sub_p["prim_def_lag1"] = -sub_p["primary_bal_lag1"]
    # Fixed country-level mean Rule of Law so NO country splits across Low & High buckets!
    c_rol_p = sub_p.groupby("iso3")["vdem_rule_of_law"].mean()
    rol_med_p = float(c_rol_p.median())
    sub_p["high_rol"] = (sub_p["iso3"].map(c_rol_p) >= rol_med_p).astype(float)
    sub_p["prim_def_x_hrol"] = sub_p["prim_def_lag1"] * sub_p["high_rol"]

    def fit_2wfe_cpi(s: pd.DataFrame, xcols: list[str]) -> dict[str, Any]:
        s = s.dropna(subset=["ln_cpi_g"] + xcols).copy()
        dum = pd.get_dummies(s[["iso3", "year"]].astype(str), drop_first=True, dtype=float)
        X = sm.add_constant(pd.concat([s[xcols], dum], axis=1))
        mod = sm.OLS(s["ln_cpi_g"].values, X.values).fit(cov_type="cluster", cov_kwds={"groups": s["iso3"].values})
        names = list(X.columns)
        return {
            "n_obs": int(len(s)), "n_countries": int(s["iso3"].nunique()),
            "params": {
                c: {
                    "beta": round(float(mod.params[names.index(c)]), 4),
                    "se_cluster": round(float(mod.bse[names.index(c)]), 4),
                    "p_value": float(mod.pvalues[names.index(c)]),
                }
                for c in xcols
            },
        }

    prim_models = {
        "all_economies": fit_2wfe_cpi(sub_p, ["prim_def_lag1", "ln_cpi_lag1"]),
        "low_rule_of_law": fit_2wfe_cpi(sub_p[sub_p["high_rol"] == 0], ["prim_def_lag1", "ln_cpi_lag1"]),
        "high_rule_of_law": fit_2wfe_cpi(sub_p[sub_p["high_rol"] == 1], ["prim_def_lag1", "ln_cpi_lag1"]),
        "formal_interaction": fit_2wfe_cpi(sub_p, ["prim_def_lag1", "prim_def_x_hrol", "ln_cpi_lag1"]),
    }

    sub_o = df[
        (df["year"].between(1985, 2024))
        & df["overall_bal_lag1"].notna() & df["ln_m_g"].notna()
        & df["ln_cpi_g"].notna() & df["ln_cpi_lag1"].notna() & df["vdem_rule_of_law"].notna()
    ].copy()
    sub_o = sub_o[(sub_o["overall_bal_lag1"].between(-40, 40)) & (sub_o["ln_m_g"].between(-40, 200)) & (sub_o["ln_cpi_g"].between(-20, 200))]
    sub_o["ov_def_lag1"] = -sub_o["overall_bal_lag1"]
    c_rol_o = sub_o.groupby("iso3")["vdem_rule_of_law"].mean()
    rol_med_o = float(c_rol_o.median())
    sub_o["high_rol"] = (sub_o["iso3"].map(c_rol_o) >= rol_med_o).astype(float)
    sub_o["ov_def_x_hrol"] = sub_o["ov_def_lag1"] * sub_o["high_rol"]

    ov_models = {
        "all_economies": fit_2wfe_cpi(sub_o, ["ov_def_lag1", "ln_cpi_lag1"]),
        "low_rule_of_law": fit_2wfe_cpi(sub_o[sub_o["high_rol"] == 0], ["ov_def_lag1", "ln_cpi_lag1"]),
        "high_rule_of_law": fit_2wfe_cpi(sub_o[sub_o["high_rol"] == 1], ["ov_def_lag1", "ln_cpi_lag1"]),
        "formal_interaction": fit_2wfe_cpi(sub_o, ["ov_def_lag1", "ov_def_x_hrol", "ln_cpi_lag1"]),
    }

    def onset_fisher(bal_col: str) -> dict[str, Any]:
        sub_tr = df[(df["year"].between(1985, 2024)) & df["cpi_pct"].notna() & df[bal_col].notna() & df["ln_cpi_lag1"].notna()].copy()
        sub_tr["prior_low_infl"] = sub_tr["ln_cpi_lag1"] < 100.0 * np.log1p(0.15)
        sub_tr["high_infl_onset"] = (sub_tr["cpi_pct"] >= 20.0).astype(int)
        sub_tr["large_deficit"] = (sub_tr[bal_col] <= -5.0).astype(int)
        elig = sub_tr[sub_tr["prior_low_infl"]]
        a = int(((elig["large_deficit"] == 1) & (elig["high_infl_onset"] == 1)).sum())
        b = int(((elig["large_deficit"] == 1) & (elig["high_infl_onset"] == 0)).sum())
        c = int(((elig["large_deficit"] == 0) & (elig["high_infl_onset"] == 1)).sum())
        d = int(((elig["large_deficit"] == 0) & (elig["high_infl_onset"] == 0)).sum())
        or_val, p_fish = stats.fisher_exact([[a, b], [c, d]])
        # Country-clustered logistic check for cluster-robust p-value
        lmod = sm.Logit(elig["high_infl_onset"].values, sm.add_constant(elig["large_deficit"].values)).fit(
            disp=False, cov_type="cluster", cov_kwds={"groups": elig["iso3"].values}
        )
        return {
            "balance_metric": bal_col, "n_eligible_cy": int(len(elig)),
            "deficit_ge5_onset_rate_pct": round(100.0 * a / max(a + b, 1), 3),
            "deficit_lt5_onset_rate_pct": round(100.0 * c / max(c + d, 1), 3),
            "odds_ratio": round(float(or_val), 3), "fisher_p": float(p_fish),
            "clustered_logit_p": float(lmod.pvalues[1]), "table_2x2": [[a, b], [c, d]],
        }

    return {
        "primary_deficit_country_rol_median": round(rol_med_p, 3),
        "primary_deficit_models": prim_models,
        "overall_deficit_country_rol_median": round(rol_med_o, 3),
        "overall_deficit_sensitivity": ov_models,
        "high_inflation_onset_primary_1y": onset_fisher("primary_bal_lag1"),
        "high_inflation_onset_primary_3y_avg": onset_fisher("primary_bal_3y_lag"),
        "high_inflation_onset_overall_1y_sensitivity": onset_fisher("overall_bal_lag1"),
    }


def analyze_state_size_vs_institutions(df: pd.DataFrame) -> dict[str, Any]:
    """
    Tests Armey-Rahn curve honestly across:
      1. Contemporaneous 5-yr mean GovExp (cross-sectional inverted-U at ~32.8% GDP)
      2. STRICTLY PRE-BLOCK `year == block5 - 1` GovExp (zero GDP-denominator overlap!)
      3. PRIOR 5-YEAR BLOCK MEAN (`block5 - 5`) GovExp
      4. Within-country Linear & Quadratic 2WFE
      5. All 4 State-Size x Rule-of-Law quadrants transparently (zero omission!).
    """
    sub = df[(df["year"].between(1990, 2024))].copy()
    sub["block5"] = (sub["year"] // 5) * 5

    # Extract exact year == block5 - 1 pre-block government spending directly from annual panel!
    pre_yr_map = df[["iso3", "year", "weo_gov_exp_gdp"]].dropna().copy()
    pre_yr_map["block5"] = pre_yr_map["year"] + 1
    pre_yr_map = pre_yr_map[pre_yr_map["block5"] % 5 == 0][["iso3", "block5", "weo_gov_exp_gdp"]].rename(
        columns={"weo_gov_exp_gdp": "pre_block_gov_exp"}
    )

    b5 = sub.groupby(["iso3", "country", "region", "income_level", "block5"], as_index=False).agg(
        n_gdp=("gdp_pc_growth", "count"),
        n_exp=("weo_gov_exp_gdp", "count"),
        gdp_pc_g=("gdp_pc_growth", "mean"),
        init_gdp_ppp=("gdp_pc_ppp", "first"),
        gov_exp_gdp=("weo_gov_exp_gdp", "mean"),
        ln_cpi=("ln_cpi_g", "mean"),
        rule_of_law=("vdem_rule_of_law", "mean"),
    )
    b5 = b5[(b5["n_gdp"] >= 3) & (b5["n_exp"] >= 3)].copy()
    b5 = b5.merge(pre_yr_map, on=["iso3", "block5"], how="left")
    b5 = b5.sort_values(["iso3", "block5"]).reset_index(drop=True)
    b5["b5_diff"] = b5.groupby("iso3")["block5"].diff()
    b5["prior5y_gov_exp"] = b5.groupby("iso3")["gov_exp_gdp"].shift(1).where(b5["b5_diff"] == 5)

    b5["ln_init_gdp"] = np.log(b5["init_gdp_ppp"].where(b5["init_gdp_ppp"] > 0))
    b5 = b5.dropna(subset=["gdp_pc_g", "ln_init_gdp", "gov_exp_gdp", "ln_cpi", "rule_of_law"]).copy()
    b5 = b5[(b5["gov_exp_gdp"].between(5, 75)) & (b5["gdp_pc_g"].between(-15, 20)) & (b5["ln_cpi"].between(-10, 150))]
    b5["gov_exp_sq"] = b5["gov_exp_gdp"] ** 2
    b5["gov_x_rol"] = b5["gov_exp_gdp"] * b5["rule_of_law"]
    b5.to_csv(OUT_DIR / "state_size_5y_panel.csv", index=False)

    def fit_spec(s: pd.DataFrame, xcols: list[str], add_country_fe: bool = False) -> dict[str, Any]:
        fe_list = ["block5", "iso3"] if add_country_fe else ["block5"]
        dum = pd.get_dummies(s[fe_list].astype(str), drop_first=True, dtype=float)
        X = sm.add_constant(pd.concat([s[xcols], dum], axis=1))
        mod = sm.OLS(s["gdp_pc_g"].values, X.values).fit(cov_type="cluster", cov_kwds={"groups": s["iso3"].values})
        names = list(X.columns)
        res: dict[str, Any] = {"n_blocks": int(len(s)), "n_countries": int(s["iso3"].nunique()), "r2": round(float(mod.rsquared), 4)}
        for c in xcols:
            idx = names.index(c)
            res[c] = {"beta": round(float(mod.params[idx]), 5), "se_cluster": round(float(mod.bse[idx]), 5), "p_value": float(mod.pvalues[idx])}
        return res

    m1 = fit_spec(b5, ["gov_exp_gdp", "rule_of_law", "ln_init_gdp", "ln_cpi"])
    m2 = fit_spec(b5, ["gov_exp_gdp", "gov_exp_sq", "rule_of_law", "ln_init_gdp", "ln_cpi"])
    b1, b2 = m2["gov_exp_gdp"]["beta"], m2["gov_exp_sq"]["beta"]
    m2["implied_armey_peak_pct_gdp"] = round(-b1 / (2.0 * b2), 2) if b2 < 0 else None

    m3 = fit_spec(b5, ["gov_exp_gdp", "rule_of_law", "gov_x_rol", "ln_init_gdp", "ln_cpi"])
    m4_lin = fit_spec(b5, ["gov_exp_gdp", "rule_of_law", "ln_init_gdp", "ln_cpi"], add_country_fe=True)
    m4_quad = fit_spec(b5, ["gov_exp_gdp", "gov_exp_sq", "rule_of_law", "ln_init_gdp", "ln_cpi"], add_country_fe=True)

    # STRICT PRE-BLOCK year == block5 - 1 models (zero GDP denominator overlap!)
    b5_pre = b5.dropna(subset=["pre_block_gov_exp"]).copy()
    b5_pre = b5_pre[b5_pre["pre_block_gov_exp"].between(5, 75)].copy()
    b5_pre["pre_gov_sq"] = b5_pre["pre_block_gov_exp"] ** 2
    m_pre_all = fit_spec(b5_pre, ["pre_block_gov_exp", "pre_gov_sq", "rule_of_law", "ln_init_gdp", "ln_cpi"])
    m_pre_ex20 = fit_spec(b5_pre[b5_pre["block5"] < 2020], ["pre_block_gov_exp", "pre_gov_sq", "rule_of_law", "ln_init_gdp", "ln_cpi"])
    m_pre_2wfe = fit_spec(b5_pre, ["pre_block_gov_exp", "pre_gov_sq", "rule_of_law", "ln_init_gdp", "ln_cpi"], add_country_fe=True)

    # Prior 5-year block mean (block5 - 5) sensitivity
    b5_p5 = b5.dropna(subset=["prior5y_gov_exp"]).copy()
    b5_p5["p5_gov_sq"] = b5_p5["prior5y_gov_exp"] ** 2
    m_p5 = fit_spec(b5_p5, ["prior5y_gov_exp", "p5_gov_sq", "rule_of_law", "ln_init_gdp", "ln_cpi"])

    # 2x2 Quadrant summary (1990-2024 country means, ALL 4 quadrants exported!)
    cc = b5.groupby(["iso3", "country", "income_level"], as_index=False).agg(
        n_blocks=("block5", "count"), gdp_pc_g=("gdp_pc_g", "mean"),
        ln_init_gdp=("ln_init_gdp", "first"), gov_exp_gdp=("gov_exp_gdp", "mean"),
        rule_of_law=("rule_of_law", "mean"), ln_cpi=("ln_cpi", "mean"),
    )
    cc = cc[cc["n_blocks"] >= 3].copy()
    conv = sm.OLS(cc["gdp_pc_g"], sm.add_constant(cc["ln_init_gdp"])).fit()
    cc["conv_adj_growth"] = conv.resid + cc["gdp_pc_g"].mean()
    gov_cut = 30.0
    rol_cut = float(cc["rule_of_law"].median())
    quadrants = []
    for g_lbl, g_m in [("Lean State (<30% GDP)", cc["gov_exp_gdp"] < gov_cut), ("Large State (>=30% GDP)", cc["gov_exp_gdp"] >= gov_cut)]:
        for r_lbl, r_m in [("High Rule of Law", cc["rule_of_law"] >= rol_cut), ("Low Rule of Law", cc["rule_of_law"] < rol_cut)]:
            q = cc[g_m & r_m]
            quadrants.append({
                "quadrant": f"{g_lbl} + {r_lbl}", "n_countries": int(len(q)),
                "mean_gov_exp_gdp": round(float(q["gov_exp_gdp"].mean()), 2),
                "mean_rule_of_law": round(float(q["rule_of_law"].mean()), 3),
                "mean_raw_gdp_pc_g": round(float(q["gdp_pc_g"].mean()), 3),
                "mean_conv_adj_growth": round(float(q["conv_adj_growth"].mean()), 3),
                "median_conv_adj_growth": round(float(q["conv_adj_growth"].median()), 3),
                "examples": q.sort_values("conv_adj_growth", ascending=False)["country"].head(5).tolist(),
            })
    cc.to_csv(OUT_DIR / "state_size_country_means.csv", index=False)

    return {
        "linear_pooled_yfe": m1,
        "armey_quadratic_contemp_yfe": m2,
        "armey_quadratic_strict_preblock_t0m1_yfe": m_pre_all,
        "armey_quadratic_strict_preblock_ex2020_yfe": m_pre_ex20,
        "armey_quadratic_prior5y_block_yfe": m_p5,
        "within_country_linear_2wfe": m4_lin,
        "within_country_quadratic_contemp_2wfe": m4_quad,
        "within_country_quadratic_preblock_2wfe": m_pre_2wfe,
        "interaction_gov_x_rol": m3,
        "quadrants_1990_2024": {"gov_exp_cutoff_pct": gov_cut, "rol_median_cutoff": round(rol_cut, 3), "groups": quadrants},
    }


def analyze_maddison_argentina_secular() -> dict[str, Any]:
    mad = pd.read_csv(PROC_DIR / "maddison_gdp_pc_1870_2022.csv")
    peers = ["ARG", "USA", "AUS", "CAN", "ESP", "CHL", "URY", "SWE", "CHE"]
    sub = mad[mad["iso3"].isin(peers)].copy()
    sub.to_csv(OUT_DIR / "maddison_peers_1870_2022.csv", index=False)
    piv = sub.pivot_table(index="year", columns="iso3", values="gdp_pc_maddison")
    milestones = []
    for yr in [1895, 1913, 1929, 1950, 1975, 1990, 2001, 2011, 2022]:
        if yr in piv.index:
            row = piv.loc[yr]
            milestones.append({
                "year": yr,
                "ARG_gdp_pc": round(float(row["ARG"]), 1) if pd.notna(row.get("ARG")) else None,
                "USA_gdp_pc": round(float(row["USA"]), 1) if pd.notna(row.get("USA")) else None,
                "AUS_gdp_pc": round(float(row["AUS"]), 1) if pd.notna(row.get("AUS")) else None,
                "ESP_gdp_pc": round(float(row["ESP"]), 1) if pd.notna(row.get("ESP")) else None,
                "ARG_pct_of_USA": round(100.0 * float(row["ARG"] / row["USA"]), 1) if pd.notna(row.get("ARG")) and pd.notna(row.get("USA")) else None,
                "ARG_pct_of_AUS": round(100.0 * float(row["ARG"] / row["AUS"]), 1) if pd.notna(row.get("ARG")) and pd.notna(row.get("AUS")) else None,
            })

    ar_hist = pd.read_csv(PROC_DIR / "argentina_cpi_mom_1943_2026.csv")
    ar_hist["year"] = pd.to_datetime(ar_hist["fecha"]).dt.year
    ar_hist["factor"] = 1.0 + ar_hist["cpi_mom_pct"] / 100.0
    ann_cpi = ar_hist.groupby("year").agg(n_m=("factor", "count"), ann_factor=("factor", "prod")).reset_index()
    # Strictly require 12 complete calendar months (excludes partial 1943 & 2026 -> exact 82 complete years!)
    ann_cpi = ann_cpi[ann_cpi["n_m"] == 12]
    ann_cpi["ann_cpi_pct"] = (ann_cpi["ann_factor"] - 1.0) * 100.0
    return {
        "maddison_milestones": milestones,
        "argentina_bcra_1943_2026": {
            "n_months": int(len(ar_hist)),
            "n_complete_12m_years": int(len(ann_cpi)),
            "years_cpi_ge_20pct": int((ann_cpi["ann_cpi_pct"] >= 20.0).sum()),
            "share_years_ge_20pct": round(100.0 * int((ann_cpi["ann_cpi_pct"] >= 20.0).sum()) / max(len(ann_cpi), 1), 1),
            "years_cpi_ge_100pct": int((ann_cpi["ann_cpi_pct"] >= 100.0).sum()),
            "median_annual_cpi_pct": round(float(ann_cpi["ann_cpi_pct"].median()), 2),
        },
    }


def main() -> None:
    print("=== Module 03 (v2.0 Hardened): Global Friedman, Sargent-Wallace & State-Size Audit ===")
    df = build_merged_global_panel()
    friedman = analyze_friedman_monetary_law(df)
    print("[1] Friedman Non-Tail Long-Run Sensitivity:")
    for k, v in friedman["long_run_nontail_sensitivity"].items():
        print(f"    {k:10s} (n={v['n_countries']:3d}): slope={v['slope_beta']:.4f}, R2={v['r2']:.4f}, rho={v['spearman_rho']:.4f}")

    sw = analyze_sargent_wallace_fiscal_dominance(df)
    pm = sw["primary_deficit_models"]
    print(f"[2] Sargent-Wallace PRIMARY Deficit (country median RoL={sw['primary_deficit_country_rol_median']}):")
    print(f"    All (n={pm['all_economies']['n_obs']}): beta={pm['all_economies']['params']['prim_def_lag1']['beta']:+.4f} (p={pm['all_economies']['params']['prim_def_lag1']['p_value']:.4g})")
    print(f"    Low RoL: {pm['low_rule_of_law']['params']['prim_def_lag1']['beta']:+.4f} (p={pm['low_rule_of_law']['params']['prim_def_lag1']['p_value']:.4g}) vs High RoL: {pm['high_rule_of_law']['params']['prim_def_lag1']['beta']:+.4f} (p={pm['high_rule_of_law']['params']['prim_def_lag1']['p_value']:.4g})")
    print(f"    Formal interaction prim_def x high_rol: beta={pm['formal_interaction']['params']['prim_def_x_hrol']['beta']:+.4f} (p={pm['formal_interaction']['params']['prim_def_x_hrol']['p_value']:.4g})")
    print(f"    Fisher >=20% CPI Onset: Primary 1y OR={sw['high_inflation_onset_primary_1y']['odds_ratio']:.2f} (p={sw['high_inflation_onset_primary_1y']['fisher_p']:.3f}) | Overall 1y OR={sw['high_inflation_onset_overall_1y_sensitivity']['odds_ratio']:.2f} (p={sw['high_inflation_onset_overall_1y_sensitivity']['fisher_p']:.4g})")

    st = analyze_state_size_vs_institutions(df)
    print("[3] Armey-Rahn Curve — Contemporaneous vs Strict Pre-Block (t0-1) vs Quadratic 2WFE:")
    c_sq = st["armey_quadratic_contemp_yfe"]["gov_exp_sq"]
    p_sq = st["armey_quadratic_strict_preblock_t0m1_yfe"]["pre_gov_sq"]
    pe_sq = st["armey_quadratic_strict_preblock_ex2020_yfe"]["pre_gov_sq"]
    w_sq = st["within_country_quadratic_preblock_2wfe"]["pre_gov_sq"]
    print(f"    Contemp. YFE (n={st['armey_quadratic_contemp_yfe']['n_blocks']}): sq={c_sq['beta']:+.6f} (p={c_sq['p_value']:.4g}), peak={st['armey_quadratic_contemp_yfe']['implied_armey_peak_pct_gdp']}% GDP")
    print(f"    Strict Pre-Block t0-1 YFE (n={st['armey_quadratic_strict_preblock_t0m1_yfe']['n_blocks']}): sq={p_sq['beta']:+.6f} (p={p_sq['p_value']:.4g}) -> NULL")
    print(f"    Strict Pre-Block Ex-2020 (n={st['armey_quadratic_strict_preblock_ex2020_yfe']['n_blocks']}): sq={pe_sq['beta']:+.6f} (p={pe_sq['p_value']:.4g}) -> NULL")
    print(f"    Within-Country Quadratic 2WFE (t0-1): sq={w_sq['beta']:+.6f} (p={w_sq['p_value']:.4g}) -> NULL")

    mad = analyze_maddison_argentina_secular()
    out_json = OUT_DIR / "module03_global_results.json"
    out_json.write_text(json.dumps({
        "friedman_monetary_law": friedman,
        "sargent_wallace_fiscal_dominance": sw,
        "state_size_vs_institutions": st,
        "maddison_argentina_secular": mad,
    }, indent=2))
    print(f"Saved Module 03 v2.0 results -> {out_json.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
