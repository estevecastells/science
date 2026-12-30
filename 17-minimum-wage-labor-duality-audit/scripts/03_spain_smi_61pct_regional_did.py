#!/usr/bin/env python3
"""
Module 03 (#17 Minimum Wages, Labor Duality & Youth Unemployment Audit — v2.0 Peer-Review Hardened):
Scale 2 — Spain's +60.9% (+65.9% through 2026) SMI Natural Experiment across 17 CCAAs (2014-2025).

v2.0 Peer-Review Hardening (Resolving R2A M3 & R2B C5, C6, M1):
  1. ALL OLS/WLS regressions run strictly on UNROUNDED float columns (rounding applied only to CSV export).
  2. Employment-weighted WLS (`emp_total_2018_k`, HC3 Student-t) reported alongside unweighted OLS for
     every headline regression (addressing 24.4x regional size ratio between Cataluña and La Rioja).
  3. Exact 2021 calendar-year effective SMI rate = 13,370.00 EUR (8/12 x 13,300 + 4/12 x 13,510).
  4. Explicit Minimum Detectable Effect (MDE at 80% power, two-sided alpha=0.05) computed for the clean
     2018->2019 window across a 15-pp regional Kaitz spread so null aggregate findings are honestly
     reconciled with Banco de España micro-estimates (~6%-11% among directly affected workers = ~0.6%-1.1%
     of aggregate salaried employment).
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
OUT = PROC / "module03_spain_smi"
OUT.mkdir(parents=True, exist_ok=True)

SMI_ANNUAL = {
    2014: 9034.20, 2015: 9080.40, 2016: 9172.80, 2017: 9907.80,
    2018: 10302.60, 2019: 12600.00, 2020: 13300.00,
    2021: 13370.00,  # Effective calendar-year avg (RD 817/2021 13,510 eff. Sep 1, 2021)
    2022: 14000.00, 2023: 15120.00, 2024: 15876.00, 2025: 16576.00, 2026: 17094.00,
}


def regress_ccaa(df: pd.DataFrame, x_col: str, y_col: str, weight_col: str | None = None, n_perm: int = 10000) -> dict[str, Any]:
    cols = [x_col, y_col] + ([weight_col] if weight_col else [])
    sub = df.dropna(subset=cols).copy()
    x = sub[x_col].to_numpy(dtype=float)
    y = sub[y_col].to_numpy(dtype=float)
    n = len(sub)
    X = sm.add_constant(x)
    if weight_col:
        w = sub[weight_col].to_numpy(dtype=float)
        fit = sm.WLS(y, X, weights=w).fit(cov_type="HC3")
    else:
        fit = sm.OLS(y, X).fit(cov_type="HC3")
    beta = float(fit.params[1])
    se = float(fit.bse[1])
    dof = int(fit.df_resid)
    tval = beta / se if se > 0 else np.nan
    p_t = float(2.0 * stats.t.sf(abs(tval), df=dof)) if np.isfinite(tval) else np.nan
    r, _ = stats.pearsonr(x, y)
    rho, _ = stats.spearmanr(x, y)

    out: dict[str, Any] = {
        "n": int(n),
        "df_resid": dof,
        "weighted": bool(weight_col),
        "beta_per_1pp_kaitz": round(beta, 4),
        "se_hc3": round(se, 4),
        "t_stat": round(float(tval), 3),
        "p_value_hc3_t": round(p_t, 4),
        "pearson_r": round(float(r), 4),
        "spearman_rho": round(float(rho), 4),
        "r2": round(float(fit.rsquared), 4),
    }

    if not weight_col:
        rng = np.random.default_rng(42)
        x_c = x - x.mean()
        y_c = y - y.mean()
        denom = np.sqrt((x_c ** 2).sum() * (y_c ** 2).sum())
        obs_abs_r = abs(float((x_c * y_c).sum() / denom)) if denom > 0 else 0.0
        ge = 0
        for _ in range(n_perm):
            yp = rng.permutation(y_c)
            rp = abs(float((x_c * yp).sum() / denom))
            if rp >= obs_abs_r - 1e-12:
                ge += 1
        out["p_value_perm"] = round(float((ge + 1.0) / (n_perm + 1.0)), 4)
    return out


def ols_ctrl(df: pd.DataFrame, y_col: str, ctrl_col: str, weight_col: str | None = None) -> dict[str, Any]:
    X = sm.add_constant(df[["kaitz_2018_pct", ctrl_col]].astype(float))
    y = df[y_col].astype(float)
    if weight_col:
        fit = sm.WLS(y, X, weights=df[weight_col].astype(float)).fit(cov_type="HC3")
    else:
        fit = sm.OLS(y, X).fit(cov_type="HC3")
    b = float(fit.params["kaitz_2018_pct"])
    se = float(fit.bse["kaitz_2018_pct"])
    dof = int(fit.df_resid)
    tval = b / se
    pval = float(2.0 * stats.t.sf(abs(tval), df=dof))
    return {
        "control": ctrl_col,
        "weighted": bool(weight_col),
        "df_resid": dof,
        "beta_kaitz_ctrl": round(b, 4),
        "se_hc3": round(se, 4),
        "t_stat": round(float(tval), 3),
        "p_value_hc3_t": round(pval, 4),
        "r2": round(float(fit.rsquared), 4),
    }


def main() -> None:
    eaes = pd.read_csv(PROC / "spain_eaes_ccaa_wages_2008_2024.csv")
    epa_q = pd.read_csv(PROC / "spain_epa_ccaa_quarterly_2013_2026.csv")

    q_counts = epa_q.groupby(["region", "year"])["quarter"].nunique().reset_index(name="n_quarters")
    epa_ann = (
        epa_q.groupby(["region", "year"], as_index=False)
        .mean(numeric_only=True)
        .drop(columns=["quarter"])
        .merge(q_counts, on=["region", "year"], how="left")
    )
    epa_full = epa_ann[epa_ann["n_quarters"] == 4].copy()

    ccaa_eaes = eaes[eaes["region"] != "Total Nacional"].copy()
    ccaa_epa = epa_full[epa_full["region"] != "Total Nacional"].copy()
    nat_eaes = eaes[eaes["region"] == "Total Nacional"].sort_values("year")
    nat_epa = epa_full[epa_full["region"] == "Total Nacional"].sort_values("year")

    e18 = ccaa_eaes[ccaa_eaes["year"] == 2018].set_index("region")
    e19 = ccaa_eaes[ccaa_eaes["year"] == 2019].set_index("region")
    e24 = ccaa_eaes[ccaa_eaes["year"] == 2024].set_index("region")

    p14 = ccaa_epa[ccaa_epa["year"] == 2014].set_index("region")
    p18 = ccaa_epa[ccaa_epa["year"] == 2018].set_index("region")
    p19 = ccaa_epa[ccaa_epa["year"] == 2019].set_index("region")
    p24 = ccaa_epa[ccaa_epa["year"] == 2024].set_index("region")
    p25 = ccaa_epa[ccaa_epa["year"] == 2025].set_index("region")

    regions = sorted(e18.index.tolist())
    assert len(regions) == 17

    # Strictly UNROUNDED floats for all econometric estimation (R2A M3 fix!)
    rows_raw = []
    for reg in regions:
        med18 = float(e18.loc[reg, "median_eur"])
        p10_18 = float(e18.loc[reg, "p10_eur"])
        p25_18 = float(e18.loc[reg, "p25_eur"])
        med19 = float(e19.loc[reg, "median_eur"])
        p10_19 = float(e19.loc[reg, "p10_eur"])
        p25_19 = float(e19.loc[reg, "p25_eur"])
        med24 = float(e24.loc[reg, "median_eur"])
        p10_24 = float(e24.loc[reg, "p10_eur"])
        p25_24 = float(e24.loc[reg, "p25_eur"])

        k18 = 100.0 * SMI_ANNUAL[2018] / med18
        k19 = 100.0 * SMI_ANNUAL[2019] / med19
        k24 = 100.0 * SMI_ANNUAL[2024] / med24

        rows_raw.append({
            "region": reg,
            "median_2018_eur": med18, "p10_2018_eur": p10_18, "p25_2018_eur": p25_18,
            "median_2024_eur": med24, "p10_2024_eur": p10_24, "p25_2024_eur": p25_24,
            "kaitz_2018_pct": k18, "kaitz_2019_pct": k19, "kaitz_2024_pct": k24,
            "delta_kaitz_18_24_pp": k24 - k18,
            "sim_bite_smi24_med18_pct": 100.0 * SMI_ANNUAL[2024] / med18,
            "smi_pct_of_p25_2024": 100.0 * SMI_ANNUAL[2024] / p25_24,
            "p10_chg_18_19_pct": 100.0 * (p10_19 / p10_18 - 1.0),
            "p25_chg_18_19_pct": 100.0 * (p25_19 / p25_18 - 1.0),
            "p10_chg_18_24_pct": 100.0 * (p10_24 / p10_18 - 1.0),
            "p25_chg_18_24_pct": 100.0 * (p25_24 / p25_18 - 1.0),
            "median_chg_18_24_pct": 100.0 * (med24 / med18 - 1.0),
            "p50_p10_2018": med18 / p10_18, "p50_p10_2024": med24 / p10_24,
            "delta_p50_p10_18_24": (med24 / p10_24) - (med18 / p10_18),
            "p50_p25_2018": med18 / p25_18, "p50_p25_2024": med24 / p25_24,
            "delta_p50_p25_18_24": (med24 / p25_24) - (med18 / p25_18),
            "emp_total_2018_k": float(p18.loc[reg, "emp_total_k"]),
            "unemp_total_2018_pct": float(p18.loc[reg, "unemp_total_pct"]),
            "unemp_youth_2018_pct": float(p18.loc[reg, "unemp_youth_lt25_pct"]),
            "unemp_total_2025_pct": float(p25.loc[reg, "unemp_total_pct"]),
            "unemp_youth_2025_pct": float(p25.loc[reg, "unemp_youth_lt25_pct"]),
            "emp_chg_14_18_pct": 100.0 * (float(p18.loc[reg, "emp_total_k"]) / float(p14.loc[reg, "emp_total_k"]) - 1.0),
            "emp_ft_chg_14_18_pct": 100.0 * (float(p18.loc[reg, "emp_fulltime_k"]) / float(p14.loc[reg, "emp_fulltime_k"]) - 1.0),
            "delta_unemp_tot_14_18_pp": float(p18.loc[reg, "unemp_total_pct"] - p14.loc[reg, "unemp_total_pct"]),
            "delta_unemp_youth_14_18_pp": float(p18.loc[reg, "unemp_youth_lt25_pct"] - p14.loc[reg, "unemp_youth_lt25_pct"]),
            "emp_chg_18_19_pct": 100.0 * (float(p19.loc[reg, "emp_total_k"]) / float(p18.loc[reg, "emp_total_k"]) - 1.0),
            "emp_ft_chg_18_19_pct": 100.0 * (float(p19.loc[reg, "emp_fulltime_k"]) / float(p18.loc[reg, "emp_fulltime_k"]) - 1.0),
            "delta_pt_share_18_19_pp": float(p19.loc[reg, "emp_parttime_pct"] - p18.loc[reg, "emp_parttime_pct"]),
            "delta_unemp_tot_18_19_pp": float(p19.loc[reg, "unemp_total_pct"] - p18.loc[reg, "unemp_total_pct"]),
            "delta_unemp_youth_18_19_pp": float(p19.loc[reg, "unemp_youth_lt25_pct"] - p18.loc[reg, "unemp_youth_lt25_pct"]),
            "delta_unemp_16_19_18_19_pp": float(p19.loc[reg, "unemp_16_19_pct"] - p18.loc[reg, "unemp_16_19_pct"]),
            "emp_chg_18_24_pct": 100.0 * (float(p24.loc[reg, "emp_total_k"]) / float(p18.loc[reg, "emp_total_k"]) - 1.0),
            "emp_ft_chg_18_24_pct": 100.0 * (float(p24.loc[reg, "emp_fulltime_k"]) / float(p18.loc[reg, "emp_fulltime_k"]) - 1.0),
            "delta_pt_share_18_24_pp": float(p24.loc[reg, "emp_parttime_pct"] - p18.loc[reg, "emp_parttime_pct"]),
            "delta_unemp_tot_18_24_pp": float(p24.loc[reg, "unemp_total_pct"] - p18.loc[reg, "unemp_total_pct"]),
            "delta_unemp_youth_18_24_pp": float(p24.loc[reg, "unemp_youth_lt25_pct"] - p18.loc[reg, "unemp_youth_lt25_pct"]),
            "emp_chg_18_25_pct": 100.0 * (float(p25.loc[reg, "emp_total_k"]) / float(p18.loc[reg, "emp_total_k"]) - 1.0),
            "emp_ft_chg_18_25_pct": 100.0 * (float(p25.loc[reg, "emp_fulltime_k"]) / float(p18.loc[reg, "emp_fulltime_k"]) - 1.0),
            "delta_pt_share_18_25_pp": float(p25.loc[reg, "emp_parttime_pct"] - p18.loc[reg, "emp_parttime_pct"]),
            "delta_unemp_tot_18_25_pp": float(p25.loc[reg, "unemp_total_pct"] - p18.loc[reg, "unemp_total_pct"]),
            "delta_unemp_youth_18_25_pp": float(p25.loc[reg, "unemp_youth_lt25_pct"] - p18.loc[reg, "unemp_youth_lt25_pct"]),
            "emp_cagr_accel_pp": 100.0 * ((float(p25.loc[reg, "emp_total_k"]) / float(p18.loc[reg, "emp_total_k"])) ** (1.0 / 7.0) - 1.0)
            - 100.0 * ((float(p18.loc[reg, "emp_total_k"]) / float(p14.loc[reg, "emp_total_k"])) ** (1.0 / 4.0) - 1.0),
            "temp_prv_2018_pct": float(p18.loc[reg, "temp_private_pct"]),
            "temp_prv_2025_pct": float(p25.loc[reg, "temp_private_pct"]),
            "delta_temp_prv_18_25_pp": float(p25.loc[reg, "temp_private_pct"] - p18.loc[reg, "temp_private_pct"]),
        })

    sc = pd.DataFrame(rows_raw).sort_values("kaitz_2018_pct", ascending=False).reset_index(drop=True)
    sc["bite_group"] = "Middle-7 CCAAs"
    sc.loc[sc.index < 5, "bite_group"] = "High-Bite Top-5 CCAAs"
    sc.loc[sc.index >= 12, "bite_group"] = "Low-Bite Bottom-5 CCAAs"

    # Run ALL regressions on unrounded floats!
    first_stage = {
        "p10_chg_18_19_pct": regress_ccaa(sc, "kaitz_2018_pct", "p10_chg_18_19_pct"),
        "p25_chg_18_19_pct": regress_ccaa(sc, "kaitz_2018_pct", "p25_chg_18_19_pct"),
        "p10_chg_18_24_pct": regress_ccaa(sc, "kaitz_2018_pct", "p10_chg_18_24_pct"),
        "p25_chg_18_24_pct": regress_ccaa(sc, "kaitz_2018_pct", "p25_chg_18_24_pct"),
        "median_chg_18_24_pct": regress_ccaa(sc, "kaitz_2018_pct", "median_chg_18_24_pct"),
        "delta_kaitz_18_24_pp_mechanical": regress_ccaa(sc, "kaitz_2018_pct", "delta_kaitz_18_24_pp"),
        "delta_p50_p25_18_24": regress_ccaa(sc, "kaitz_2018_pct", "delta_p50_p25_18_24"),
        "delta_p50_p10_18_24": regress_ccaa(sc, "kaitz_2018_pct", "delta_p50_p10_18_24"),
    }
    pre_trends = {
        "emp_chg_14_18_pct": regress_ccaa(sc, "kaitz_2018_pct", "emp_chg_14_18_pct"),
        "emp_ft_chg_14_18_pct": regress_ccaa(sc, "kaitz_2018_pct", "emp_ft_chg_14_18_pct"),
        "delta_unemp_tot_14_18_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_unemp_tot_14_18_pp"),
        "delta_unemp_youth_14_18_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_unemp_youth_14_18_pp"),
    }
    immediate_18_19 = {
        "emp_chg_18_19_pct": regress_ccaa(sc, "kaitz_2018_pct", "emp_chg_18_19_pct"),
        "emp_ft_chg_18_19_pct": regress_ccaa(sc, "kaitz_2018_pct", "emp_ft_chg_18_19_pct"),
        "delta_pt_share_18_19_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_pt_share_18_19_pp"),
        "delta_unemp_tot_18_19_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_unemp_tot_18_19_pp"),
        "delta_unemp_youth_18_19_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_unemp_youth_18_19_pp"),
        "delta_unemp_16_19_18_19_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_unemp_16_19_18_19_pp"),
    }
    cumulative_18_24 = {
        "emp_chg_18_24_pct": regress_ccaa(sc, "kaitz_2018_pct", "emp_chg_18_24_pct"),
        "emp_ft_chg_18_24_pct": regress_ccaa(sc, "kaitz_2018_pct", "emp_ft_chg_18_24_pct"),
        "delta_pt_share_18_24_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_pt_share_18_24_pp"),
        "delta_unemp_tot_18_24_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_unemp_tot_18_24_pp"),
        "delta_unemp_youth_18_24_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_unemp_youth_18_24_pp"),
    }
    cumulative_18_25 = {
        "emp_chg_18_25_pct": regress_ccaa(sc, "kaitz_2018_pct", "emp_chg_18_25_pct"),
        "emp_ft_chg_18_25_pct": regress_ccaa(sc, "kaitz_2018_pct", "emp_ft_chg_18_25_pct"),
        "delta_pt_share_18_25_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_pt_share_18_25_pp"),
        "delta_unemp_tot_18_25_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_unemp_tot_18_25_pp"),
        "delta_unemp_youth_18_25_pp": regress_ccaa(sc, "kaitz_2018_pct", "delta_unemp_youth_18_25_pp"),
    }
    pretrend_adjusted_robustness = {
        "emp_cagr_accel_18_25_vs_14_18": regress_ccaa(sc, "kaitz_2018_pct", "emp_cagr_accel_pp"),
        "delta_unemp_tot_18_25_ctrl_2018_unemp": ols_ctrl(sc, "delta_unemp_tot_18_25_pp", "unemp_total_2018_pct"),
        "delta_unemp_youth_18_25_ctrl_2018_youth": ols_ctrl(sc, "delta_unemp_youth_18_25_pp", "unemp_youth_2018_pct"),
        "emp_chg_18_25_ctrl_14_18_emp": ols_ctrl(sc, "emp_chg_18_25_pct", "emp_chg_14_18_pct"),
        "emp_chg_18_19_ctrl_14_18_emp": ols_ctrl(sc, "emp_chg_18_19_pct", "emp_chg_14_18_pct"),
    }
    # Employment-weighted WLS (emp_total_2018_k, HC3) robustness (R2A M3!)
    wls_employment_weighted = {
        "emp_chg_18_19_pct_wls": regress_ccaa(sc, "kaitz_2018_pct", "emp_chg_18_19_pct", weight_col="emp_total_2018_k"),
        "emp_chg_18_25_pct_wls": regress_ccaa(sc, "kaitz_2018_pct", "emp_chg_18_25_pct", weight_col="emp_total_2018_k"),
        "emp_cagr_accel_wls": regress_ccaa(sc, "kaitz_2018_pct", "emp_cagr_accel_pp", weight_col="emp_total_2018_k"),
        "delta_unemp_tot_18_25_ctrl_u18_wls": ols_ctrl(sc, "delta_unemp_tot_18_25_pp", "unemp_total_2018_pct", weight_col="emp_total_2018_k"),
        "delta_unemp_youth_18_25_ctrl_uy18_wls": ols_ctrl(sc, "delta_unemp_youth_18_25_pp", "unemp_youth_2018_pct", weight_col="emp_total_2018_k"),
    }

    # Minimum Detectable Effect (MDE at 80% power, alpha=0.05 two-sided, df=15) across a 15-pp Kaitz gap!
    t_crit = float(stats.t.ppf(0.975, df=15))
    t_pow = float(stats.t.ppf(0.80, df=15))
    se_1819 = immediate_18_19["emp_chg_18_19_pct"]["se_hc3"]
    mde_per_1pp = (t_crit + t_pow) * se_1819
    power_audit = {
        "n_ccaa": 17,
        "df": 15,
        "se_emp_18_19_per_1pp_kaitz": se_1819,
        "mde_80pct_per_1pp_kaitz": round(mde_per_1pp, 4),
        "mde_80pct_over_15pp_kaitz_spread_pct": round(15.0 * mde_per_1pp, 2),
        "ci95_over_15pp_spread_low_pct": round(15.0 * (immediate_18_19["emp_chg_18_19_pct"]["beta_per_1pp_kaitz"] - t_crit * se_1819), 2),
        "ci95_over_15pp_spread_high_pct": round(15.0 * (immediate_18_19["emp_chg_18_19_pct"]["beta_per_1pp_kaitz"] + t_crit * se_1819), 2),
    }

    # Round cleanly for CSV/JSON export AFTER regressions
    sc_out = sc.copy()
    for c in sc_out.columns:
        if c in {"region", "bite_group"}:
            continue
        sc_out[c] = sc_out[c].round(3 if "p50_" in c or "cagr" in c else 2)
    sc_out.to_csv(OUT / "spain_17ccaa_smi_scorecard_2014_2025.csv", index=False)

    # Event study (High-Bite Top-5 vs Low-Bite Bottom-5)
    hi5 = set(sc[sc["bite_group"] == "High-Bite Top-5 CCAAs"]["region"])
    lo5 = set(sc[sc["bite_group"] == "Low-Bite Bottom-5 CCAAs"]["region"])
    ev_rows = []
    for yr in range(2014, 2026):
        sub_y = ccaa_epa[ccaa_epa["year"] == yr]
        sub_e = ccaa_eaes[ccaa_eaes["year"] == yr]
        ev_rows.append({
            "year": yr,
            "smi_annual_eur": SMI_ANNUAL[yr],
            "hi5_emp_k": round(float(sub_y[sub_y["region"].isin(hi5)]["emp_total_k"].sum()), 1),
            "lo5_emp_k": round(float(sub_y[sub_y["region"].isin(lo5)]["emp_total_k"].sum()), 1),
            "hi5_ft_k": round(float(sub_y[sub_y["region"].isin(hi5)]["emp_fulltime_k"].sum()), 1),
            "lo5_ft_k": round(float(sub_y[sub_y["region"].isin(lo5)]["emp_fulltime_k"].sum()), 1),
            "hi5_unemp_youth_pct": round(float(sub_y[sub_y["region"].isin(hi5)]["unemp_youth_lt25_pct"].mean()), 2),
            "lo5_unemp_youth_pct": round(float(sub_y[sub_y["region"].isin(lo5)]["unemp_youth_lt25_pct"].mean()), 2),
            "hi5_unemp_total_pct": round(float(sub_y[sub_y["region"].isin(hi5)]["unemp_total_pct"].mean()), 2),
            "lo5_unemp_total_pct": round(float(sub_y[sub_y["region"].isin(lo5)]["unemp_total_pct"].mean()), 2),
            "hi5_kaitz_pct": round(float(sub_e[sub_e["region"].isin(hi5)]["kaitz_median_pct"].mean()), 2) if len(sub_e) else None,
            "lo5_kaitz_pct": round(float(sub_e[sub_e["region"].isin(lo5)]["kaitz_median_pct"].mean()), 2) if len(sub_e) else None,
        })
    ev_df = pd.DataFrame(ev_rows)
    base18 = ev_df[ev_df["year"] == 2018].iloc[0]
    for col, idx_col in [("hi5_emp_k", "hi5_emp_idx18"), ("lo5_emp_k", "lo5_emp_idx18"), ("hi5_ft_k", "hi5_ft_idx18"), ("lo5_ft_k", "lo5_ft_idx18")]:
        ev_df[idx_col] = (100.0 * ev_df[col] / float(base18[col])).round(2)
    ev_df.to_csv(OUT / "spain_high_vs_low_bite_event_study_2014_2025.csv", index=False)

    nat18_w = nat_eaes[nat_eaes["year"] == 2018].iloc[0]
    nat24_w = nat_eaes[nat_eaes["year"] == 2024].iloc[0]
    nat18_p = nat_epa[nat_epa["year"] == 2018].iloc[0]
    nat25_p = nat_epa[nat_epa["year"] == 2025].iloc[0]

    summary = {
        "smi_trajectory": {
            "smi_2018_eur": SMI_ANNUAL[2018], "smi_2019_eur": SMI_ANNUAL[2019],
            "smi_2021_effective_eur": SMI_ANNUAL[2021], "smi_2021_yearend_eur": 13510.00,
            "smi_2024_eur": SMI_ANNUAL[2024], "smi_2025_eur": SMI_ANNUAL[2025], "smi_2026_eur": SMI_ANNUAL[2026],
            "pct_change_18_19": round(100.0 * (SMI_ANNUAL[2019] / SMI_ANNUAL[2018] - 1.0), 2),
            "pct_change_18_24": round(100.0 * (SMI_ANNUAL[2024] / SMI_ANNUAL[2018] - 1.0), 2),
            "pct_change_18_25": round(100.0 * (SMI_ANNUAL[2025] / SMI_ANNUAL[2018] - 1.0), 2),
            "pct_change_18_26": round(100.0 * (SMI_ANNUAL[2026] / SMI_ANNUAL[2018] - 1.0), 2),
        },
        "spain_national_snapshot": {
            "median_2018_eur": round(float(nat18_w["median_eur"]), 2),
            "median_2024_eur": round(float(nat24_w["median_eur"]), 2),
            "p25_2018_eur": round(float(nat18_w["p25_eur"]), 2),
            "p25_2024_eur": round(float(nat24_w["p25_eur"]), 2),
            "p10_2018_eur": round(float(nat18_w["p10_eur"]), 2),
            "p10_2024_eur": round(float(nat24_w["p10_eur"]), 2),
            "kaitz_2018_pct": round(float(nat18_w["kaitz_median_pct"]), 2),
            "kaitz_2024_pct": round(float(nat24_w["kaitz_median_pct"]), 2),
            "p50_p10_2018": round(float(nat18_w["p50_p10_ratio"]), 3),
            "p50_p10_2024": round(float(nat24_w["p50_p10_ratio"]), 3),
            "n_ccaa_p25_at_or_below_smi_2024": int((sc["p25_2024_eur"] <= SMI_ANNUAL[2024] + 1.0).sum()),
            "max_regional_kaitz_2024_pct": round(float(sc["kaitz_2024_pct"].max()), 2),
            "max_regional_kaitz_2024_region": str(sc.loc[sc["kaitz_2024_pct"].idxmax(), "region"]),
            "min_regional_kaitz_2024_pct": round(float(sc["kaitz_2024_pct"].min()), 2),
            "min_regional_kaitz_2024_region": str(sc.loc[sc["kaitz_2024_pct"].idxmin(), "region"]),
            "emp_2018_k": round(float(nat18_p["emp_total_k"]), 1),
            "emp_2025_k": round(float(nat25_p["emp_total_k"]), 1),
            "emp_chg_18_25_pct": round(100.0 * (float(nat25_p["emp_total_k"]) / float(nat18_p["emp_total_k"]) - 1.0), 2),
            "unemp_total_2018_pct": round(float(nat18_p["unemp_total_pct"]), 2),
            "unemp_total_2025_pct": round(float(nat25_p["unemp_total_pct"]), 2),
            "unemp_youth_2018_pct": round(float(nat18_p["unemp_youth_lt25_pct"]), 2),
            "unemp_youth_2025_pct": round(float(nat25_p["unemp_youth_lt25_pct"]), 2),
        },
        "high_bite_top5": sorted(list(hi5)),
        "low_bite_bottom5": sorted(list(lo5)),
        "power_audit": power_audit,
        "first_stage_wage_compression": first_stage,
        "pre_trend_placebo_2014_2018": pre_trends,
        "immediate_did_2018_2019": immediate_18_19,
        "cumulative_did_2018_2024": cumulative_18_24,
        "cumulative_did_2018_2025": cumulative_18_25,
        "pretrend_adjusted_robustness": pretrend_adjusted_robustness,
        "wls_employment_weighted": wls_employment_weighted,
        "ccaa_scorecard": json.loads(sc_out.to_json(orient="records")),
        "event_study": json.loads(ev_df.to_json(orient="records")),
    }
    (OUT / "module03_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== MODULE 03 v2.0 (UNROUNDED OLS + WLS + MDE POWER AUDIT) ===")
    print("Power audit (15pp spread):", power_audit)
    print("High-Bite Top-5:", summary["high_bite_top5"])
    print("Low-Bite Bottom-5:", summary["low_bite_bottom5"])
    print("\n--- Employment-Weighted WLS Robustness (emp_total_2018_k, HC3) ---")
    for k, v in wls_employment_weighted.items():
        b = v.get("beta_per_1pp_kaitz", v.get("beta_kaitz_ctrl"))
        print(f"  {k:40s} | beta={b:+.4f} (SE={v['se_hc3']:.4f}, p_t={v['p_value_hc3_t']:.4f}, R2={v['r2']:.3f})")


if __name__ == "__main__":
    main()
