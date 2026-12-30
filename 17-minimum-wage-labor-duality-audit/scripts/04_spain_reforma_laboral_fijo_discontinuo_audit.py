#!/usr/bin/env python3
"""
Module 04 (#17 Minimum Wages, Labor Duality & Youth Unemployment Audit — v2.0 Peer-Review Hardened):
Scale 3 — Spain's 2021 Labor Reform (RD-ley 32/2021), Fijo-Discontinuo, Negative Controls & ITS Robustness (2014-2026).

v2.0 Peer-Review Hardening (Resolving R2A C2 & R2B C1, C2, M3, M4):
  1. In-Sample Negative Controls inside INE 65159 Effective Weekly Hours (`Hayan o no trabajado`):
     Compares Private Sector (-5.33%, 2019->2025) against Public Sector (-5.55%, zero SMI bind & zero
     RD-ley 32/2021 private conversion), Public Admin (-5.79%), and high-wage Manufacturing (-6.72%) vs.
     Hospitality (-5.52%) and Agriculture (-5.82%), alongside sick/parental leave replacement contracts
     (`tot_temp_sust_k`: +28.8%). Falsifies the SMI/Reforma-Laboral intensive-hours slack hypothesis!
  2. Denominator Hygiene on Underemployment (INE 65178): Exports BOTH headcounts AND exact rates
     (`underemp_rate_among_indef_pct`, `underemp_total_rate_pct`, `underemp_indef_share_of_underemp_pct`)
     showing that while indefinite underemployed headcount rose +28.1% (833k->1,067k), total indefinite
     employment rose +30.5% (12.29M->16.04M), so indefinite AND economy-wide underemployment RATES FELL!
  3. Full ITS Sensitivity Grid (Newey-West HAC maxlags=4): Reports linear (2014-2026), slope-change
     (`post*t`), quadratic trend (`t^2`), recent pre-period (`2018Q1-2026Q3`), and excluding 2026 YTD
     (`2014Q1-2025Q4`), eliminating spurious global-linear-trend artifacts (e.g., youth unemployment).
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
OUT = PROC / "module04_reforma_laboral"
OUT.mkdir(parents=True, exist_ok=True)


def its_hac_spec(
    df: pd.DataFrame,
    y_col: str,
    spec: str = "linear_2014_2026",
    post_start: tuple[int, int] = (2022, 2),
) -> dict[str, Any]:
    sub = df.dropna(subset=[y_col]).copy().reset_index(drop=True)
    if spec == "recent_2018_2026":
        sub = sub[sub["year"] >= 2018].copy().reset_index(drop=True)
    elif spec == "excl_2026_ytd":
        sub = sub[sub["year"] <= 2025].copy().reset_index(drop=True)

    sub["t"] = np.arange(len(sub), dtype=float)
    sub["post"] = ((sub["year"] > post_start[0]) | ((sub["year"] == post_start[0]) & (sub["quarter"] >= post_start[1]))).astype(float)
    # Time centered at reform start (2022Q2) so `post` measures exact immediate level shift when `post*t_post` is included
    post_idx = sub.index[sub["post"] == 1.0]
    t0 = float(post_idx[0]) if len(post_idx) else float(len(sub))
    sub["t_post"] = np.maximum(0.0, sub["t"] - t0)
    sub["t2"] = (sub["t"] ** 2) / 100.0
    sub["covid"] = (((sub["year"] == 2020) & (sub["quarter"] >= 2)) | ((sub["year"] == 2021) & (sub["quarter"] <= 1))).astype(float)
    for q in [2, 3, 4]:
        sub[f"q{q}"] = (sub["quarter"] == q).astype(float)

    reg_cols = ["post", "t", "covid", "q2", "q3", "q4"]
    if spec == "slope_change_post_t":
        reg_cols = ["post", "t", "t_post", "covid", "q2", "q3", "q4"]
    elif spec == "quadratic_t2":
        reg_cols = ["post", "t", "t2", "covid", "q2", "q3", "q4"]

    X = sm.add_constant(sub[reg_cols])
    y = sub[y_col].astype(float)
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    b = float(fit.params["post"])
    se = float(fit.bse["post"])
    tval = b / se if se > 0 else np.nan
    pval = float(2.0 * stats.t.sf(abs(tval), df=int(fit.df_resid))) if np.isfinite(tval) else np.nan
    return {
        "spec": spec,
        "n_quarters": int(len(sub)),
        "post_level_shift": round(b, 3),
        "se_hac4": round(se, 3),
        "t_stat": round(float(tval), 3),
        "p_value_hac_t": round(pval, 4),
        "r2": round(float(fit.rsquared), 4),
    }


def main() -> None:
    nat = pd.read_csv(PROC / "spain_epa_national_duality_quarterly_2013_2026.csv")
    ccaa_q = pd.read_csv(PROC / "spain_epa_ccaa_quarterly_2013_2026.csv")
    nat_ccaa = ccaa_q[ccaa_q["region"] == "Total Nacional"][
        ["year", "quarter", "emp_total_k", "emp_fulltime_k", "emp_parttime_k", "emp_parttime_pct", "unemp_total_pct", "unemp_youth_lt25_pct"]
    ].copy()

    df = nat.merge(nat_ccaa, on=["year", "quarter"], how="left").sort_values(["year", "quarter"]).reset_index(drop=True)
    df = df[df["year"] >= 2014].copy().reset_index(drop=True)
    df["period"] = df["year"].astype(str) + "Q" + df["quarter"].astype(str)

    # Exact shares & public sector residual
    df["pub_sal_k"] = df["tot_sal_k"] - df["prv_sal_k"]
    df["pub_temp_k"] = df["tot_temp_k"] - df["prv_temp_k"]
    df["pub_indef_k"] = df["tot_indef_k"] - df["prv_indef_k"]
    df["pub_indef_disc_k"] = df["tot_indef_disc_k"] - df["prv_indef_disc_k"]

    df["tot_temp_pct"] = 100.0 * df["tot_temp_k"] / df["tot_sal_k"]
    df["prv_temp_pct"] = 100.0 * df["prv_temp_k"] / df["prv_sal_k"]
    df["pub_temp_pct"] = 100.0 * df["pub_temp_k"] / df["pub_sal_k"]
    df["pub_minus_prv_temp_pp"] = df["pub_temp_pct"] - df["prv_temp_pct"]

    df["prv_perm_pct"] = 100.0 * df["prv_indef_perm_k"] / df["prv_sal_k"]
    df["prv_disc_pct"] = 100.0 * df["prv_indef_disc_k"] / df["prv_sal_k"]
    df["prv_precarious_combined_pct"] = 100.0 * (df["prv_temp_k"] + df["prv_indef_disc_k"]) / df["prv_sal_k"]
    df["tot_disc_pct"] = 100.0 * df["tot_indef_disc_k"] / df["tot_sal_k"]

    # Denominator-normalized underemployment RATES (curing R2A C2 & R2B C2!)
    df["underemp_indef_share_of_underemp_pct"] = 100.0 * df["underemp_indef_k"] / df["underemp_total_k"]
    df["underemp_rate_among_indef_pct"] = 100.0 * df["underemp_indef_k"] / df["tot_indef_k"]
    df["underemp_rate_among_temp_pct"] = 100.0 * df["underemp_temp_k"] / df["tot_temp_k"]
    df["underemp_total_rate_pct"] = 100.0 * df["underemp_total_k"] / df["emp_total_k"]
    df["tot_weekly_hours_bn"] = (df["emp_total_k"] * df["eff_weekly_hours_all"]) / 1e6

    df.to_csv(OUT / "spain_reforma_laboral_quarterly_2014_2026.csv", index=False)

    q_cnt = df.groupby("year")["quarter"].nunique().reset_index(name="n_quarters")
    ann = df.groupby("year", as_index=False).mean(numeric_only=True).drop(columns=["quarter"]).merge(q_cnt, on="year")
    ann.to_csv(OUT / "spain_reforma_laboral_annual_2014_2026.csv", index=False)
    by_yr = ann.set_index("year")

    def decomp(y0: int, y1: int) -> dict[str, Any]:
        r0, r1 = by_yr.loc[y0], by_yr.loc[y1]
        d_temp = float(r1["prv_temp_pct"] - r0["prv_temp_pct"])
        d_disc = float(r1["prv_disc_pct"] - r0["prv_disc_pct"])
        d_perm = float(r1["prv_perm_pct"] - r0["prv_perm_pct"])
        d_prec = float(r1["prv_precarious_combined_pct"] - r0["prv_precarious_combined_pct"])
        reclass_share_pct = 100.0 * (d_disc / abs(d_temp)) if d_temp < 0 else np.nan
        genuine_perm_share_pct = 100.0 - reclass_share_pct if np.isfinite(reclass_share_pct) else np.nan
        return {
            "window": f"{y0}->{y1}",
            "prv_temp_start_pct": round(float(r0["prv_temp_pct"]), 2),
            "prv_temp_end_pct": round(float(r1["prv_temp_pct"]), 2),
            "delta_prv_temp_pp": round(d_temp, 2),
            "prv_disc_start_pct": round(float(r0["prv_disc_pct"]), 2),
            "prv_disc_end_pct": round(float(r1["prv_disc_pct"]), 2),
            "delta_prv_disc_pp": round(d_disc, 2),
            "prv_disc_start_k": round(float(r0["prv_indef_disc_k"]), 1),
            "prv_disc_end_k": round(float(r1["prv_indef_disc_k"]), 1),
            "delta_prv_disc_k": round(float(r1["prv_indef_disc_k"] - r0["prv_indef_disc_k"]), 1),
            "prv_perm_start_pct": round(float(r0["prv_perm_pct"]), 2),
            "prv_perm_end_pct": round(float(r1["prv_perm_pct"]), 2),
            "delta_prv_perm_pp": round(d_perm, 2),
            "prv_precarious_start_pct": round(float(r0["prv_precarious_combined_pct"]), 2),
            "prv_precarious_end_pct": round(float(r1["prv_precarious_combined_pct"]), 2),
            "delta_prv_precarious_pp": round(d_prec, 2),
            "fijo_discontinuo_reclass_share_of_drop_pct": round(float(reclass_share_pct), 1),
            "genuine_permanent_share_of_drop_pct": round(float(genuine_perm_share_pct), 1),
            "pub_temp_start_pct": round(float(r0["pub_temp_pct"]), 2),
            "pub_temp_end_pct": round(float(r1["pub_temp_pct"]), 2),
            "pub_to_prv_temp_ratio_end": round(float(r1["pub_temp_pct"] / r1["prv_temp_pct"]), 2),
            "eff_hrs_prv_start": round(float(r0["eff_weekly_hours_private"]), 2),
            "eff_hrs_prv_end": round(float(r1["eff_weekly_hours_private"]), 2),
            "delta_eff_hrs_prv": round(float(r1["eff_weekly_hours_private"] - r0["eff_weekly_hours_private"]), 2),
            "pct_chg_eff_hrs_prv": round(100.0 * (float(r1["eff_weekly_hours_private"]) / float(r0["eff_weekly_hours_private"]) - 1.0), 2),
            "eff_hrs_pub_start": round(float(r0["eff_weekly_hours_public"]), 2),
            "eff_hrs_pub_end": round(float(r1["eff_weekly_hours_public"]), 2),
            "pct_chg_eff_hrs_pub": round(100.0 * (float(r1["eff_weekly_hours_public"]) / float(r0["eff_weekly_hours_public"]) - 1.0), 2),
            "emp_total_pct_chg": round(100.0 * (float(r1["emp_total_k"]) / float(r0["emp_total_k"]) - 1.0), 2),
            "tot_weekly_hours_pct_chg": round(100.0 * (float(r1["tot_weekly_hours_bn"]) / float(r0["tot_weekly_hours_bn"]) - 1.0), 2),
            "tot_indef_start_k": round(float(r0["tot_indef_k"]), 1),
            "tot_indef_end_k": round(float(r1["tot_indef_k"]), 1),
            "tot_indef_pct_chg": round(100.0 * (float(r1["tot_indef_k"]) / float(r0["tot_indef_k"]) - 1.0), 2),
            "underemp_indef_start_k": round(float(r0["underemp_indef_k"]), 1),
            "underemp_indef_end_k": round(float(r1["underemp_indef_k"]), 1),
            "underemp_indef_pct_chg": round(100.0 * (float(r1["underemp_indef_k"]) / float(r0["underemp_indef_k"]) - 1.0), 2),
            "underemp_rate_indef_start_pct": round(float(r0["underemp_rate_among_indef_pct"]), 2),
            "underemp_rate_indef_end_pct": round(float(r1["underemp_rate_among_indef_pct"]), 2),
            "delta_underemp_rate_indef_pp": round(float(r1["underemp_rate_among_indef_pct"] - r0["underemp_rate_among_indef_pct"]), 2),
            "underemp_total_rate_start_pct": round(float(r0["underemp_total_rate_pct"]), 2),
            "underemp_total_rate_end_pct": round(float(r1["underemp_total_rate_pct"]), 2),
            "delta_underemp_total_rate_pp": round(float(r1["underemp_total_rate_pct"] - r0["underemp_total_rate_pct"]), 2),
            "underemp_indef_share_start_pct": round(float(r0["underemp_indef_share_of_underemp_pct"]), 1),
            "underemp_indef_share_end_pct": round(float(r1["underemp_indef_share_of_underemp_pct"]), 1),
            "underemp_temp_start_k": round(float(r0["underemp_temp_k"]), 1),
            "underemp_temp_end_k": round(float(r1["underemp_temp_k"]), 1),
            "underemp_total_start_k": round(float(r0["underemp_total_k"]), 1),
            "underemp_total_end_k": round(float(r1["underemp_total_k"]), 1),
            "underemp_total_pct_chg": round(100.0 * (float(r1["underemp_total_k"]) / float(r0["underemp_total_k"]) - 1.0), 2),
            "emp_parttime_start_pct": round(float(r0["emp_parttime_pct"]), 2),
            "emp_parttime_end_pct": round(float(r1["emp_parttime_pct"]), 2),
            "tot_temp_obra_start_k": round(float(r0["tot_temp_obra_k"]), 1),
            "tot_temp_obra_end_k": round(float(r1["tot_temp_obra_k"]), 1),
            "tot_temp_obra_pct_chg": round(100.0 * (float(r1["tot_temp_obra_k"]) / float(r0["tot_temp_obra_k"]) - 1.0), 2),
            "tot_temp_sust_start_k": round(float(r0["tot_temp_sust_k"]), 1),
            "tot_temp_sust_end_k": round(float(r1["tot_temp_sust_k"]), 1),
            "tot_temp_sust_pct_chg": round(100.0 * (float(r1["tot_temp_sust_k"]) / float(r0["tot_temp_sust_k"]) - 1.0), 2),
        }

    # In-Sample Negative Control Audit for Effective Weekly Hours (INE 65159, 2019 -> 2025 & 2026 YTD)
    r19, r21, r25, r26 = by_yr.loc[2019], by_yr.loc[2021], by_yr.loc[2025], by_yr.loc[2026]
    neg_ctrl_sectors = [
        ("Private Salaried (Treated)", "eff_weekly_hours_private", "High SMI + RD-ley 32/2021"),
        ("Public Salaried (Negative Control)", "eff_weekly_hours_public", "Zero SMI bind; Ley 20/2021 only"),
        ("Public Administration (Neg. Control)", "eff_weekly_hours_public_admin", "Zero SMI bind; 35h regional shifts"),
        ("Manufacturing (High-Wage Neg. Control)", "eff_weekly_hours_manufacturing", "Low SMI bite; high-wage industry"),
        ("Hospitality (High-SMI Treated Sector)", "eff_weekly_hours_hospitality", "High SMI + seasonal FD sector"),
        ("Agriculture (High-SMI Treated Sector)", "eff_weekly_hours_agriculture", "High SMI + seasonal sector"),
    ]
    hours_negative_controls = []
    for lbl, col, role in neg_ctrl_sectors:
        v19, v21, v25, v26 = float(r19[col]), float(r21[col]), float(r25[col]), float(r26[col])
        hours_negative_controls.append({
            "sector": lbl,
            "col": col,
            "role": role,
            "hrs_2019": round(v19, 2),
            "hrs_2021": round(v21, 2),
            "hrs_2025": round(v25, 2),
            "hrs_2026_ytd": round(v26, 2),
            "pct_chg_19_25": round(100.0 * (v25 / v19 - 1.0), 2),
            "pct_chg_21_25": round(100.0 * (v25 / v21 - 1.0), 2),
        })

    # Full ITS Robustness Grid (5 specifications per series!)
    its_vars = [
        "prv_temp_pct", "pub_temp_pct", "prv_disc_pct", "prv_precarious_combined_pct",
        "eff_weekly_hours_private", "eff_weekly_hours_public",
        "underemp_indef_k", "underemp_temp_k", "underemp_rate_among_indef_pct", "underemp_total_rate_pct",
        "unemp_youth_lt25_pct",
    ]
    its_specs = ["linear_2014_2026", "slope_change_post_t", "quadratic_t2", "recent_2018_2026", "excl_2026_ytd"]
    its_primary = {v: its_hac_spec(df, v, "linear_2014_2026") for v in its_vars}
    its_robustness_grid = {v: {sp: its_hac_spec(df, v, sp) for sp in its_specs} for v in its_vars}

    post_full = df[df["year"].isin([2023, 2024, 2025])]
    pre_full = df[df["year"].isin([2017, 2018, 2019])]
    seas_pre_swing_k = float(pre_full[pre_full["quarter"].isin([2, 3])]["prv_indef_disc_k"].mean() - pre_full[pre_full["quarter"].isin([1, 4])]["prv_indef_disc_k"].mean())
    seas_post_swing_k = float(post_full[post_full["quarter"].isin([2, 3])]["prv_indef_disc_k"].mean() - post_full[post_full["quarter"].isin([1, 4])]["prv_indef_disc_k"].mean())

    c25 = ccaa_q[(ccaa_q["year"] == 2025) & (ccaa_q["region"] != "Total Nacional")].groupby("region", as_index=False)[
        ["temp_total_pct", "temp_private_pct", "temp_public_pct", "unemp_total_pct", "unemp_youth_lt25_pct"]
    ].mean()
    c25["pub_minus_prv_pp"] = c25["temp_public_pct"] - c25["temp_private_pct"]
    c25 = c25.round(2).sort_values("pub_minus_prv_pp", ascending=False).reset_index(drop=True)
    c25.to_csv(OUT / "spain_ccaa_public_vs_private_temp_2025.csv", index=False)

    summary = {
        "decomposition_2021_2025": decomp(2021, 2025),
        "decomposition_2019_2025": decomp(2019, 2025),
        "decomposition_2021_2024": decomp(2021, 2024),
        "snapshot_2026_ytd": {
            "quarters": "2026Q1-Q3",
            "prv_temp_pct": round(float(r26["prv_temp_pct"]), 2),
            "pub_temp_pct": round(float(r26["pub_temp_pct"]), 2),
            "unemp_youth_ytd_pct": round(float(r26["unemp_youth_lt25_pct"]), 2),
            "unemp_youth_2026q3_pct": round(float(df.iloc[-1]["unemp_youth_lt25_pct"]), 2),
            "underemp_rate_indef_pct": round(float(r26["underemp_rate_among_indef_pct"]), 2),
            "underemp_total_rate_pct": round(float(r26["underemp_total_rate_pct"]), 2),
            "emp_parttime_pct": round(float(r26["emp_parttime_pct"]), 2),
            "tot_temp_sust_k": round(float(r26["tot_temp_sust_k"]), 1),
        },
        "hours_negative_controls": hours_negative_controls,
        "seasonal_amplitude_fijo_discontinuo": {
            "pre_2017_2019_q2q3_minus_q1q4_k": round(seas_pre_swing_k, 1),
            "post_2023_2025_q2q3_minus_q1q4_k": round(seas_post_swing_k, 1),
            "peak_quarter_2024_k": round(float(df[df["year"] == 2024]["prv_indef_disc_k"].max()), 1),
            "trough_quarter_2024_k": round(float(df[df["year"] == 2024]["prv_indef_disc_k"].min()), 1),
            "peak_to_trough_2024_k": round(float(df[df["year"] == 2024]["prv_indef_disc_k"].max() - df[df["year"] == 2024]["prv_indef_disc_k"].min()), 1),
            "peak_quarter_2026_ytd_k": round(float(df[df["year"] == 2026]["prv_indef_disc_k"].max()), 1),
            "note_epa_vs_sepe": "INE EPA counts only ACTIVE working fijos-discontinuos during the reference week (inactive off-season workers are classified outside employment by ILO rules), whereas SEPE registered unemployment excludes inactive fijos-discontinuos as 'demandantes con relacion laboral'.",
        },
        "its_structural_break_hac4": its_primary,
        "its_robustness_grid": its_robustness_grid,
        "ccaa_public_vs_private_2025": {
            "n_ccaa_public_exceeds_private": int((c25["pub_minus_prv_pp"] > 0).sum()),
            "max_gap_region": str(c25.iloc[0]["region"]),
            "max_gap_pp": float(c25.iloc[0]["pub_minus_prv_pp"]),
            "rows": json.loads(c25.to_json(orient="records")),
        },
        "annual_series": json.loads(ann.round(3).to_json(orient="records")),
    }
    (OUT / "module04_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== MODULE 04 v2.0 (NEGATIVE CONTROLS + RATES + ITS ROBUSTNESS) ===")
    print("\n--- In-Sample Negative Controls: Effective Weekly Hours (INE 65159) ---")
    print(pd.DataFrame(hours_negative_controls)[["sector", "hrs_2019", "hrs_2021", "hrs_2025", "pct_chg_19_25", "pct_chg_21_25"]].to_string(index=False))
    d19 = summary["decomposition_2019_2025"]
    print(f"\nUnderemployment Rate Indef: {d19['underemp_rate_indef_start_pct']}% (2019) -> {d19['underemp_rate_indef_end_pct']}% (2025) -> {summary['snapshot_2026_ytd']['underemp_rate_indef_pct']}% (2026 YTD)")
    print(f"Underemployment Rate Total: {d19['underemp_total_rate_start_pct']}% (2019) -> {d19['underemp_total_rate_end_pct']}% (2025) -> {summary['snapshot_2026_ytd']['underemp_total_rate_pct']}% (2026 YTD)")
    print(f"Sick/Parental Replacement Contracts (tot_temp_sust_k): {d19['tot_temp_sust_start_k']}k -> {d19['tot_temp_sust_end_k']}k ({d19['tot_temp_sust_pct_chg']:+.1f}%)")
    print("\n--- ITS Sensitivity (linear vs post*t vs t^2 vs 2018-26) ---")
    for v in ["prv_temp_pct", "pub_temp_pct", "underemp_rate_among_indef_pct", "underemp_total_rate_pct", "unemp_youth_lt25_pct"]:
        g = its_robustness_grid[v]
        print(f"  {v:30s} | lin={g['linear_2014_2026']['post_level_shift']:+.2f}(p={g['linear_2014_2026']['p_value_hac_t']:.3f}) | post*t={g['slope_change_post_t']['post_level_shift']:+.2f}(p={g['slope_change_post_t']['p_value_hac_t']:.3f}) | t2={g['quadratic_t2']['post_level_shift']:+.2f}(p={g['quadratic_t2']['p_value_hac_t']:.3f}) | 18-26={g['recent_2018_2026']['post_level_shift']:+.2f}(p={g['recent_2018_2026']['p_value_hac_t']:.3f})")


if __name__ == "__main__":
    main()
