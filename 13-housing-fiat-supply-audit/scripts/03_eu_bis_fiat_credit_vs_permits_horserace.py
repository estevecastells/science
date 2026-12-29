#!/usr/bin/env python3
"""
Module 03 — Scale 2 (Global BIS 58 Economies + EU-27 / Eurozone Eurostat & ECB Panel):
Fiat Credit & Rates vs. Building Permits, Demographics, Tourism, and Construction Costs.

Tests four hypotheses cleanly with strictly pre-determined lags, pre-COVID robustness,
exact small-cluster t(G-1) inference, and exact permutation-invariant Shapley R²:
  1. BIS 58-Economy Long-Run Divergence (1970-2025, 2010-2025, 2015-2025, 2022-2025):
     Real house price trajectories highlighting Japan's permissive-zoning stagnation
     versus Eurozone/Anglosphere booms.
  2. EU-27 & Eurozone Strictly Lagged (t-1) 2WFE Horse Race (2005-2025 & Pre-COVID <=2019):
     Real House Prices, Real Rents (CP041/CP00), and Price-to-Rent Divergence regressed on
     lagged Real Rates, ECB Housing Loan Growth, Building Permits, Population, Real GDP/cap,
     Tourist Nights/cap, and Real Construction Costs.
  3. Multiplicative Interaction Test ("Cantillon x Supply Inelasticity"):
     Tests whether lower real rates or higher mortgage-loan growth amplify real house prices
     more strongly in permit-constrained economies (strictly lagged supply elasticity).
  4. Exact Shapley R² Variance Decomposition of the 2015-2025 EU Housing & Rent Boom +
     European Policy Models Scorecard (Austria, Finland, Germany, France, Italy, Spain,
     Portugal, Ireland, Netherlands).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = PROC_DIR / "module03_eu_bis"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return None if (np.isnan(fv) or np.isinf(fv)) else fv
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _t_pval(beta: float, se: float, n_clusters: int) -> tuple[float, float]:
    t_st = beta / se if (se and np.isfinite(se) and se > 0) else np.nan
    p = float(2.0 * stats.t.sf(abs(t_st), df=max(n_clusters - 1, 1))) if np.isfinite(t_st) else np.nan
    return float(t_st), p


# ---------------------------------------------------------------------------
# 1. BIS 58-Economy Long-Run Overview (1970-2025)
# ---------------------------------------------------------------------------
def analyze_bis_global() -> dict[str, Any]:
    bis = pd.read_csv(PROC_DIR / "bis_residential_property_prices_q.csv")
    # Annual averages from quarterly BIS real HPI
    ann = bis.groupby(["iso2", "country_bis", "year"], as_index=False).agg(
        bis_real_hpi=("bis_real_hpi", "mean"),
        bis_nom_hpi=("bis_nom_hpi", "mean"),
        n_q=("quarter", "nunique"),
    )
    ann = ann[ann["n_q"] >= 2].sort_values(["iso2", "year"]).reset_index(drop=True)

    rows = []
    for iso2, grp in ann.groupby("iso2"):
        grp = grp.dropna(subset=["bis_real_hpi"]).sort_values("year")
        if len(grp) < 10:
            continue
        cname = str(grp["country_bis"].iloc[-1])
        s = grp.set_index("year")["bis_real_hpi"]
        last_yr = int(s.index.max())
        first_yr = int(s.index.min())

        def pct_change_window(y0: int, y1: int) -> float | None:
            # Allow +/-1 year tolerance on start/end only if exact year exists within window
            cands0 = [y for y in (y0, y0 + 1, y0 - 1) if y in s.index]
            cands1 = [y for y in (y1, y1 - 1) if y in s.index]
            if not cands0 or not cands1 or cands1[0] <= cands0[0]:
                return None
            return round(float((s.loc[cands1[0]] / s.loc[cands0[0]] - 1.0) * 100.0), 1)

        rows.append({
            "iso2": iso2,
            "country": cname,
            "year_min": first_yr,
            "year_max": last_yr,
            "real_hpi_latest_2010_100": round(float(s.iloc[-1]), 1),
            "chg_1970_latest_pct": pct_change_window(1970, last_yr) if first_yr <= 1971 else None,
            "chg_2000_latest_pct": pct_change_window(2000, last_yr) if first_yr <= 2001 else None,
            "chg_2010_latest_pct": pct_change_window(2010, last_yr) if first_yr <= 2011 else None,
            "chg_2015_latest_pct": pct_change_window(2015, last_yr) if first_yr <= 2016 else None,
            "chg_2022_latest_pct": pct_change_window(2022, last_yr),
        })

    bis_sum = pd.DataFrame(rows).sort_values("chg_2015_latest_pct", ascending=False).reset_index(drop=True)
    bis_sum.to_csv(OUT_DIR / "bis_global_real_hpi_summary.csv", index=False)

    # Export clean annual trajectories for spotlight economies (rebased 2010=100)
    spotlight = ["ES", "DE", "FR", "IT", "PT", "NL", "IE", "AT", "FI", "SE", "CH", "GB", "US", "CA", "AU", "JP"]
    traj = ann[(ann["iso2"].isin(spotlight)) & (ann["year"] >= 1970)][["iso2", "country_bis", "year", "bis_real_hpi"]].copy()
    traj.to_csv(OUT_DIR / "bis_spotlight_trajectories.csv", index=False)

    valid_15 = bis_sum.dropna(subset=["chg_2015_latest_pct"])
    valid_22 = bis_sum.dropna(subset=["chg_2022_latest_pct"])
    return {
        "n_economies_total": int(len(bis_sum)),
        "median_chg_2015_latest_pct": round(float(valid_15["chg_2015_latest_pct"].median()), 1),
        "share_rising_2015_latest_pct": round(float((valid_15["chg_2015_latest_pct"] > 0).mean() * 100.0), 1),
        "median_chg_2022_latest_pct": round(float(valid_22["chg_2022_latest_pct"].median()), 1),
        "share_falling_2022_latest_pct": round(float((valid_22["chg_2022_latest_pct"] < 0).mean() * 100.0), 1),
        "spotlight_table": bis_sum[bis_sum["iso2"].isin(spotlight)].to_dict(orient="records"),
        "top5_2015_latest": valid_15.head(5).to_dict(orient="records"),
        "bottom5_2015_latest": valid_15.tail(5).to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# 2. Build Unified EU-27 + Eurozone Panel (Eurostat + ECB)
# ---------------------------------------------------------------------------
EU27_PLUS = {
    "AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR", "HR",
    "HU", "IE", "IT", "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK",
    "NO", "IS", "CH", "UK",
}


def build_eu_panel() -> pd.DataFrame:
    eu = pd.read_csv(PROC_DIR / "eurostat_housing_panel.csv")
    ecb = pd.read_csv(PROC_DIR / "ecb_housing_credit_annual.csv")
    # Eurostat uses EL for Greece, ECB uses GR -> align ECB GR -> EL
    ecb["geo"] = ecb["geo"].replace({"GR": "EL"})

    df = eu[eu["geo"].isin(EU27_PLUS)].merge(ecb, on=["geo", "year"], how="left")
    df = df.sort_values(["geo", "year"]).reset_index(drop=True)

    # Strict contiguous annual grid per country (2000..2025) so shifts never jump missing years
    full_idx = pd.MultiIndex.from_product(
        [sorted(df["geo"].unique()), range(int(df["year"].min()), int(df["year"].max()) + 1)],
        names=["geo", "year"],
    )
    df = df.set_index(["geo", "year"]).reindex(full_idx).reset_index()

    # Core derived variables
    df["ln_hpi"] = np.log(df["hpi_total"].where(df["hpi_total"] > 0))
    df["ln_hpi_new"] = np.log(df["hpi_new"].where(df["hpi_new"] > 0))
    df["ln_hpi_exst"] = np.log(df["hpi_exst"].where(df["hpi_exst"] > 0))
    df["ln_hicp"] = np.log(df["hicp_all"].where(df["hicp_all"] > 0))
    df["ln_rent"] = np.log(df["hicp_rent"].where(df["hicp_rent"] > 0))
    df["ln_permits"] = np.log(df["permits_dw"].where(df["permits_dw"] > 0))
    df["ln_pop"] = np.log(df["pop"].where(df["pop"] > 0))
    df["ln_rgdp_pc"] = np.log(df["rgdp_pc"].where(df["rgdp_pc"] > 0))
    df["tour_pc"] = df["tour_nights"] / df["pop"].where(df["pop"] > 0)
    df["ln_tour_pc"] = np.log(df["tour_pc"].where(df["tour_pc"] > 0))
    if "constr_cost" in df.columns:
        df["ln_constr"] = np.log(df["constr_cost"].where(df["constr_cost"] > 0))
    else:
        df["ln_constr"] = np.nan

    df["ln_real_hpi"] = df["ln_hpi"] - df["ln_hicp"]
    df["ln_real_rent"] = df["ln_rent"] - df["ln_hicp"]
    df["ln_pr_ratio"] = df["ln_hpi"] - df["ln_rent"]
    df["ln_real_constr"] = df["ln_constr"] - df["ln_hicp"]

    g = df.groupby("geo", group_keys=False)
    df["hicp_infl_pct"] = g["ln_hicp"].diff() * 100.0
    df["real_hpi_g"] = g["ln_real_hpi"].diff() * 100.0
    df["real_rent_g"] = g["ln_real_rent"].diff() * 100.0
    df["pr_ratio_g"] = g["ln_pr_ratio"].diff() * 100.0
    df["permits_g"] = g["ln_permits"].diff() * 100.0
    df["pop_g"] = g["ln_pop"].diff() * 100.0
    df["rgdp_pc_g"] = g["ln_rgdp_pc"].diff() * 100.0
    df["tour_pc_g"] = g["ln_tour_pc"].diff() * 100.0
    df["real_constr_g"] = g["ln_real_constr"].diff() * 100.0

    # Interest rates & credit
    df["real_lt_yield"] = df["lt_yield"] - df["hicp_infl_pct"]
    df["real_mort_rate"] = df["ecb_mortgage_rate_pct"] - df["hicp_infl_pct"]
    df["real_loans_g"] = df["ecb_housing_loans_yoy_pct"] - df["hicp_infl_pct"]
    df["d1_real_lt_yield"] = g["real_lt_yield"].diff()
    df["d1_lt_yield"] = g["lt_yield"].diff()
    df["d1_mort_rate"] = g["ecb_mortgage_rate_pct"].diff()
    df["d1_real_mort_rate"] = g["real_mort_rate"].diff()

    # Country-specific permitting drought indicator: current permits relative to country's own 2005-2008 baseline
    base_perm = df[df["year"].between(2005, 2008)].groupby("geo")["permits_dw"].mean()
    df["permits_vs_pre_gfc_ratio"] = df["permits_dw"] / df["geo"].map(base_perm)
    df["ln_permits_vs_base"] = np.log(df["permits_vs_pre_gfc_ratio"].where(df["permits_vs_pre_gfc_ratio"] > 0)) * 100.0
    # Cumulative 3-yr trailing permit change (physical supply pipeline!)
    df["permits_3y_ma_level"] = g["ln_permits"].transform(lambda s: s.rolling(3, min_periods=2).mean()) * 100.0
    df["permits_3y_g"] = g["ln_permits"].diff(3) * 100.0

    # Strictly pre-determined lags (t-1 and t-2)
    g = df.groupby("geo", group_keys=False)
    for col in [
        "real_lt_yield", "d1_real_lt_yield", "d1_lt_yield", "lt_yield",
        "ecb_mortgage_rate_pct", "real_mort_rate", "d1_mort_rate", "d1_real_mort_rate",
        "real_loans_g", "ecb_housing_loans_yoy_pct",
        "permits_g", "permits_3y_g", "ln_permits", "ln_permits_vs_base",
        "pop_g", "rgdp_pc_g", "tour_pc_g", "tour_pc", "real_constr_g", "hicp_infl_pct",
    ]:
        df[f"lag1_{col}"] = g[col].shift(1)
        df[f"lag2_{col}"] = g[col].shift(2)

    df.to_csv(OUT_DIR / "eu_housing_credit_permits_panel.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 3. 2WFE Panel Horse Race + Interaction Test ("Cantillon x Supply Inelasticity")
# ---------------------------------------------------------------------------
def run_eu_panel_models(df: pd.DataFrame) -> dict[str, Any]:
    def fit_twfe(sub: pd.DataFrame, y_col: str, x_cols: list[str], standardize: bool = False) -> dict[str, Any]:
        d = sub[["geo", "year", y_col] + x_cols].dropna().copy()
        for c in [y_col] + x_cols:
            lo, hi = d[c].quantile([0.01, 0.99])
            d[c] = d[c].clip(lo, hi)
        if standardize:
            for c in x_cols:
                sd = d[c].std()
                if sd > 0:
                    d[c] = (d[c] - d[c].mean()) / sd

        n_c = int(d["geo"].nunique())
        if len(d) < 60 or n_c < 10:
            return {"n_obs": int(len(d)), "n_countries": n_c, "error": "insufficient_sample"}

        fe = pd.get_dummies(d[["geo", "year"]].astype(str), drop_first=True, dtype=float)
        X = sm.add_constant(pd.concat([d[x_cols].reset_index(drop=True), fe.reset_index(drop=True)], axis=1), has_constant="add")
        y = d[y_col].reset_index(drop=True)
        res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": d["geo"].values})

        X_fe = sm.add_constant(fe.reset_index(drop=True), has_constant="add")
        y_tilde = y - sm.OLS(y, X_fe).fit().fittedvalues
        r2_w = float(1.0 - np.sum(res.resid ** 2) / np.sum(y_tilde ** 2)) if np.sum(y_tilde ** 2) > 0 else np.nan

        coefs = {}
        for x in x_cols:
            b, se = float(res.params[x]), float(res.bse[x])
            t_st, p_t = _t_pval(b, se, n_c)
            coefs[x] = {"beta": round(b, 4), "se": round(se, 4), "t": round(t_st, 2), "p": float(p_t)}
        return {
            "n_obs": int(len(d)),
            "n_countries": n_c,
            "year_min": int(d["year"].min()),
            "year_max": int(d["year"].max()),
            "r2_total": round(float(res.rsquared), 4),
            "r2_within": round(r2_w, 4),
            "coefs": coefs,
        }

    # Model A: Full EU-27+ strictly lagged (t-1) 2WFE (all years 2006-2025 vs Pre-COVID <=2019)
    x_eu = [
        "lag1_d1_lt_yield",
        "lag1_permits_g",
        "lag1_pop_g",
        "lag1_rgdp_pc_g",
        "lag1_tour_pc_g",
        "lag1_real_constr_g",
    ]
    eu_all = {}
    eu_all_std = {}
    eu_precovid = {}
    for y in ["real_hpi_g", "real_rent_g", "pr_ratio_g"]:
        eu_all[y] = fit_twfe(df, y, x_eu, standardize=False)
        eu_all_std[y] = fit_twfe(df, y, x_eu, standardize=True)
        eu_precovid[y] = fit_twfe(df[df["year"] <= 2019], y, x_eu, standardize=False)

    # Model B: Eurozone ECB Credit + Mortgage Rate + Permits strictly lagged (t-1) 2WFE
    x_ea = [
        "lag1_d1_mort_rate",
        "lag1_real_loans_g",
        "lag1_permits_g",
        "lag1_pop_g",
        "lag1_rgdp_pc_g",
        "lag1_tour_pc_g",
    ]
    ea_all = {}
    ea_all_std = {}
    ea_precovid = {}
    for y in ["real_hpi_g", "real_rent_g", "pr_ratio_g"]:
        ea_all[y] = fit_twfe(df, y, x_ea, standardize=False)
        ea_all_std[y] = fit_twfe(df, y, x_ea, standardize=True)
        ea_precovid[y] = fit_twfe(df[df["year"] <= 2019], y, x_ea, standardize=False)

    # Model C: MULTIPLICATIVE INTERACTION ("Cantillon Credit/Rate Shock x Permit Inelasticity")
    # Define strictly lagged permit-scarcity index = -zscore(lag2_ln_permits_vs_base)
    # Higher value = country is MORE permit-starved relative to its own pre-GFC construction capacity!
    inter_df = df.dropna(subset=["real_hpi_g", "lag1_d1_mort_rate", "lag1_real_loans_g", "lag2_ln_permits_vs_base", "lag1_pop_g", "lag1_rgdp_pc_g"]).copy()
    z_scarcity = -(inter_df["lag2_ln_permits_vs_base"] - inter_df["lag2_ln_permits_vs_base"].mean()) / inter_df["lag2_ln_permits_vs_base"].std()
    inter_df["permit_scarcity_z"] = z_scarcity
    inter_df["rate_cut_100bp"] = -inter_df["lag1_d1_mort_rate"]  # positive = easing!
    inter_df["inter_ratecut_x_scarcity"] = inter_df["rate_cut_100bp"] * inter_df["permit_scarcity_z"]
    inter_df["inter_loans_x_scarcity"] = inter_df["lag1_real_loans_g"] * inter_df["permit_scarcity_z"]

    inter_rate_res = fit_twfe(
        inter_df,
        "real_hpi_g",
        ["rate_cut_100bp", "permit_scarcity_z", "inter_ratecut_x_scarcity", "lag1_real_loans_g", "lag1_pop_g", "lag1_rgdp_pc_g"],
        standardize=False,
    )
    inter_loans_res = fit_twfe(
        inter_df,
        "real_hpi_g",
        ["lag1_real_loans_g", "permit_scarcity_z", "inter_loans_x_scarcity", "rate_cut_100bp", "lag1_pop_g", "lag1_rgdp_pc_g"],
        standardize=False,
    )

    # Also test interaction on FULL EU-27+ using LT yield cuts & permit scarcity
    inter_eu = df.dropna(subset=["real_hpi_g", "lag1_d1_lt_yield", "lag2_ln_permits_vs_base", "lag1_pop_g", "lag1_rgdp_pc_g"]).copy()
    inter_eu["permit_scarcity_z"] = -(inter_eu["lag2_ln_permits_vs_base"] - inter_eu["lag2_ln_permits_vs_base"].mean()) / inter_eu["lag2_ln_permits_vs_base"].std()
    inter_eu["yield_cut_100bp"] = -inter_eu["lag1_d1_lt_yield"]
    inter_eu["inter_yieldcut_x_scarcity"] = inter_eu["yield_cut_100bp"] * inter_eu["permit_scarcity_z"]
    inter_eu_res = fit_twfe(
        inter_eu,
        "real_hpi_g",
        ["yield_cut_100bp", "permit_scarcity_z", "inter_yieldcut_x_scarcity", "lag1_pop_g", "lag1_rgdp_pc_g"],
        standardize=False,
    )

    return {
        "eu27_twfe_all": eu_all,
        "eu27_twfe_all_std": eu_all_std,
        "eu27_twfe_precovid": eu_precovid,
        "eurozone_ecb_twfe_all": ea_all,
        "eurozone_ecb_twfe_all_std": ea_all_std,
        "eurozone_ecb_twfe_precovid": ea_precovid,
        "interaction_ea_ratecut_x_scarcity": inter_rate_res,
        "interaction_ea_loans_x_scarcity": inter_loans_res,
        "interaction_eu27_yieldcut_x_scarcity": inter_eu_res,
    }


# ---------------------------------------------------------------------------
# 4. Cross-Country 2015-2025 EU Boom: Exact Shapley R² Decomposition + Policy Scorecard
# ---------------------------------------------------------------------------
def exact_shapley_r2(df_cs: pd.DataFrame, y_col: str, blocks: dict[str, list[str]]) -> dict[str, Any]:
    """Exact permutation-invariant Shapley decomposition of OLS R² across predictor blocks."""
    all_x = [c for cols in blocks.values() for c in cols]
    d = df_cs[[y_col] + all_x].dropna().copy()
    y = d[y_col].values
    n = len(d)
    if n < len(all_x) + 4:
        return {"n": n, "error": "insufficient_n"}

    def r2_for(subset_names: tuple[str, ...]) -> float:
        if not subset_names:
            return 0.0
        cols = [c for b in subset_names for c in blocks[b]]
        X = sm.add_constant(d[cols].values, has_constant="add")
        fit = sm.OLS(y, X).fit()
        return float(fit.rsquared)

    bnames = list(blocks.keys())
    cache: dict[tuple[str, ...], float] = {}
    for r in range(len(bnames) + 1):
        for comb in itertools.combinations(bnames, r):
            cache[tuple(sorted(comb))] = r2_for(comb)

    shap = {b: 0.0 for b in bnames}
    perms = list(itertools.permutations(bnames))
    for p in perms:
        cur: list[str] = []
        prev_r2 = 0.0
        for b in p:
            cur.append(b)
            r2_now = cache[tuple(sorted(cur))]
            shap[b] += (r2_now - prev_r2)
            prev_r2 = r2_now
    for b in bnames:
        shap[b] /= len(perms)

    full_r2 = cache[tuple(sorted(bnames))]
    # Also compute full OLS t-stats & bivariate Spearman rhos
    X_full = sm.add_constant(d[all_x], has_constant="add")
    full_fit = sm.OLS(d[y_col], X_full).fit(cov_type="HC3")
    biv = {}
    for c in all_x:
        r_s, p_s = stats.spearmanr(d[c], d[y_col])
        r_p, p_p = stats.pearsonr(d[c], d[y_col])
        biv[c] = {
            "pearson_r": round(float(r_p), 3),
            "pearson_p": float(p_p),
            "spearman_rho": round(float(r_s), 3),
            "spearman_p": float(p_s),
            "ols_beta": round(float(full_fit.params[c]), 4),
            "ols_p_hc3": float(full_fit.pvalues[c]),
        }

    return {
        "n_countries": int(n),
        "full_r2": round(float(full_r2), 4),
        "full_adj_r2": round(float(full_fit.rsquared_adj), 4),
        "shapley_r2_abs": {k: round(float(v), 4) for k, v in shap.items()},
        "shapley_share_of_r2_pct": {k: round(float(100.0 * v / full_r2), 1) if full_r2 > 0 else 0.0 for k, v in shap.items()},
        "bivariate_and_ols": biv,
    }


def analyze_eu_2015_2025_cross_section(df: pd.DataFrame) -> dict[str, Any]:
    rows = []
    for geo, grp in df.groupby("geo"):
        grp = grp.sort_values("year").set_index("year")
        # Require 2015 and at least 2024 or 2025
        y_end = 2025 if (2025 in grp.index and pd.notna(grp.loc[2025, "hpi_total"])) else (2024 if (2024 in grp.index and pd.notna(grp.loc[2024, "hpi_total"])) else None)
        if y_end is None or 2015 not in grp.index or pd.isna(grp.loc[2015, "hpi_total"]):
            continue
        cname = str(grp["country"].dropna().iloc[-1]) if grp["country"].notna().any() else geo

        def cum_pct(col: str, y0: int = 2015, y1: int = y_end) -> float | None:
            if y0 in grp.index and y1 in grp.index and pd.notna(grp.loc[y0, col]) and pd.notna(grp.loc[y1, col]) and grp.loc[y0, col] > 0:
                return float((grp.loc[y1, col] / grp.loc[y0, col] - 1.0) * 100.0)
            return None

        hpi_c = cum_pct("hpi_total")
        hicp_c = cum_pct("hicp_all")
        rent_c = cum_pct("hicp_rent")
        real_hpi_c = ((1 + hpi_c / 100) / (1 + hicp_c / 100) - 1) * 100 if (hpi_c is not None and hicp_c is not None) else None
        real_rent_c = ((1 + rent_c / 100) / (1 + hicp_c / 100) - 1) * 100 if (rent_c is not None and hicp_c is not None) else None
        pop_c = cum_pct("pop")
        rgdp_c = cum_pct("rgdp_pc")
        constr_c = cum_pct("constr_cost") if "constr_cost" in grp.columns else None
        real_constr_c = ((1 + constr_c / 100) / (1 + hicp_c / 100) - 1) * 100 if (constr_c is not None and hicp_c is not None) else None
        perm_c = cum_pct("permits_dw")

        # Mean permits 2015-2024 vs 2005-2008 pre-GFC peak (captures Spain/Ireland/Portugal collapse vs Austria/Finland resilience!)
        p_pre = grp.loc[grp.index.isin(range(2005, 2009)), "permits_dw"].mean()
        p_post = grp.loc[grp.index.isin(range(2015, y_end + 1)), "permits_dw"].mean()
        perm_vs_pre_gfc_pct = float((p_post / p_pre - 1.0) * 100.0) if (pd.notna(p_pre) and pd.notna(p_post) and p_pre > 0) else None

        # Credit & rates over 2015-2024
        mean_real_lt = float(grp.loc[grp.index.isin(range(2015, y_end + 1)), "real_lt_yield"].mean())
        mean_mort_rate = float(grp.loc[grp.index.isin(range(2015, y_end + 1)), "ecb_mortgage_rate_pct"].mean())
        cum_loans_nom = cum_pct("ecb_housing_loans_eur_m", 2015, min(y_end, 2025))
        cum_real_loans = ((1 + cum_loans_nom / 100) / (1 + hicp_c / 100) - 1) * 100 if (cum_loans_nom is not None and hicp_c is not None) else None

        # Tourism nights/cap mean (2015-2024) & change
        tour_pc_mean = float(grp.loc[grp.index.isin(range(2015, y_end + 1)), "tour_pc"].mean())
        tour_pc_c = cum_pct("tour_pc", 2015, min(y_end, 2024))
        overb_latest = float(grp["overburden"].dropna().iloc[-1]) if grp["overburden"].notna().any() else None

        # Also compute 2008-2015 post-GFC bust depth, full-cycle 2008-2025, and Eurostat 2022-2025 hiking cycle!
        def real_hpi_chg(y0: int, y1: int) -> float | None:
            hp = cum_pct("hpi_total", y0, y1)
            cp = cum_pct("hicp_all", y0, y1)
            if hp is None or cp is None:
                return None
            return ((1 + hp / 100.0) / (1 + cp / 100.0) - 1.0) * 100.0

        real_hpi_08_15 = real_hpi_chg(2008, 2015)
        real_hpi_08_25 = real_hpi_chg(2008, y_end)
        real_hpi_22_25 = real_hpi_chg(2022, y_end)

        rows.append({
            "geo": geo,
            "country": cname,
            "year_end": int(y_end),
            "cum_real_hpi_pct": round(real_hpi_c, 1) if real_hpi_c is not None else None,
            "cum_real_rent_pct": round(real_rent_c, 1) if real_rent_c is not None else None,
            "cum_pr_div_pct": round(real_hpi_c - real_rent_c, 1) if (real_hpi_c is not None and real_rent_c is not None) else None,
            "real_hpi_2008_15_pct": round(real_hpi_08_15, 1) if real_hpi_08_15 is not None else None,
            "real_hpi_2008_25_pct": round(real_hpi_08_25, 1) if real_hpi_08_25 is not None else None,
            "eurostat_real_hpi_2022_25_pct": round(real_hpi_22_25, 1) if real_hpi_22_25 is not None else None,
            "cum_pop_pct": round(pop_c, 2) if pop_c is not None else None,
            "cum_rgdp_pc_pct": round(rgdp_c, 1) if rgdp_c is not None else None,
            "cum_permits_pct": round(perm_c, 1) if perm_c is not None else None,
            "permits_2015_25_vs_pre_gfc_pct": round(perm_vs_pre_gfc_pct, 1) if perm_vs_pre_gfc_pct is not None else None,
            "mean_real_lt_yield_pct": round(mean_real_lt, 2) if np.isfinite(mean_real_lt) else None,
            "mean_ecb_mort_rate_pct": round(mean_mort_rate, 2) if np.isfinite(mean_mort_rate) else None,
            "cum_real_housing_loans_pct": round(cum_real_loans, 1) if cum_real_loans is not None else None,
            "tour_nights_per_cap": round(tour_pc_mean, 2) if np.isfinite(tour_pc_mean) else None,
            "cum_tour_pc_pct": round(tour_pc_c, 1) if tour_pc_c is not None else None,
            "cum_real_constr_cost_pct": round(real_constr_c, 1) if real_constr_c is not None else None,
            "housing_overburden_latest_pct": round(overb_latest, 1) if overb_latest is not None else None,
        })

    cs = pd.DataFrame(rows).sort_values("cum_real_hpi_pct", ascending=False).reset_index(drop=True)
    cs.to_csv(OUT_DIR / "eu_2015_2025_cross_section.csv", index=False)

    # Exact Shapley R² across 5 blocks (n=17 with construction costs) AND 4 blocks (n=26 full EU)
    blocks_eu = {
        "Credit_Rates": ["mean_real_lt_yield_pct"],
        "Physical_Supply_Permits": ["permits_2015_25_vs_pre_gfc_pct"],
        "Demographics_Income": ["cum_pop_pct", "cum_rgdp_pc_pct"],
        "Tourism_Intensity": ["tour_nights_per_cap"],
        "Construction_Costs": ["cum_real_constr_cost_pct"],
    }
    blocks_eu_full = {
        "Credit_Rates": ["mean_real_lt_yield_pct"],
        "Physical_Supply_Permits": ["permits_2015_25_vs_pre_gfc_pct"],
        "Demographics_Income": ["cum_pop_pct", "cum_rgdp_pc_pct"],
        "Tourism_Intensity": ["tour_nights_per_cap"],
    }
    shap_hpi_eu = exact_shapley_r2(cs, "cum_real_hpi_pct", blocks_eu)
    shap_rent_eu = exact_shapley_r2(cs, "cum_real_rent_pct", blocks_eu)
    shap_hpi_eu_full = exact_shapley_r2(cs, "cum_real_hpi_pct", blocks_eu_full)
    shap_rent_eu_full = exact_shapley_r2(cs, "cum_real_rent_pct", blocks_eu_full)

    # Post-GFC Bust-Rebound Confound Audit (Reviewer #2A C3 & #2B C5)
    gfc_d = cs.dropna(subset=["permits_2015_25_vs_pre_gfc_pct", "real_hpi_2008_15_pct", "cum_real_hpi_pct", "real_hpi_2008_25_pct"]).copy()
    r_bust_perm, p_bust_perm = stats.pearsonr(gfc_d["real_hpi_2008_15_pct"], gfc_d["permits_2015_25_vs_pre_gfc_pct"])
    r_bust_reb, p_bust_reb = stats.pearsonr(gfc_d["real_hpi_2008_15_pct"], gfc_d["cum_real_hpi_pct"])
    r_full_cyc, p_full_cyc = stats.pearsonr(gfc_d["permits_2015_25_vs_pre_gfc_pct"], gfc_d["real_hpi_2008_25_pct"])
    rho_full_cyc, prho_full_cyc = stats.spearmanr(gfc_d["permits_2015_25_vs_pre_gfc_pct"], gfc_d["real_hpi_2008_25_pct"])
    ols_ctrl_bust = sm.OLS(
        gfc_d["cum_real_hpi_pct"],
        sm.add_constant(gfc_d[["permits_2015_25_vs_pre_gfc_pct", "real_hpi_2008_15_pct"]]),
    ).fit(cov_type="HC3")
    post_gfc_confound = {
        "n_countries": int(len(gfc_d)),
        "corr_2008_15_bust_vs_permits_r": round(float(r_bust_perm), 3),
        "corr_2008_15_bust_vs_permits_p": float(p_bust_perm),
        "corr_2008_15_bust_vs_2015_25_rebound_r": round(float(r_bust_reb), 3),
        "corr_2008_15_bust_vs_2015_25_rebound_p": float(p_bust_reb),
        "ols_permits_controlling_bust_beta": round(float(ols_ctrl_bust.params["permits_2015_25_vs_pre_gfc_pct"]), 4),
        "ols_permits_controlling_bust_p_hc3": float(ols_ctrl_bust.pvalues["permits_2015_25_vs_pre_gfc_pct"]),
        "ols_bust_beta": round(float(ols_ctrl_bust.params["real_hpi_2008_15_pct"]), 4),
        "ols_bust_p_hc3": float(ols_ctrl_bust.pvalues["real_hpi_2008_15_pct"]),
        "full_cycle_2008_25_vs_permits_r": round(float(r_full_cyc), 3),
        "full_cycle_2008_25_vs_permits_p": float(p_full_cyc),
        "full_cycle_2008_25_vs_permits_rho": round(float(rho_full_cyc), 3),
        "full_cycle_2008_25_vs_permits_rho_p": float(prho_full_cyc),
    }

    # Monetary Tightening Resilience Tests: BOTH BIS 2022-2024 (with GR->EL/GB->UK alignment) AND Eurostat 2022-2025!
    bis_sum = pd.read_csv(OUT_DIR / "bis_global_real_hpi_summary.csv")
    bis_sum["geo_eu"] = bis_sum["iso2"].replace({"GR": "EL", "GB": "UK"})
    hike_m = cs.merge(bis_sum[["geo_eu", "chg_2022_latest_pct"]], left_on="geo", right_on="geo_eu", how="inner").dropna(
        subset=["permits_2015_25_vs_pre_gfc_pct", "chg_2022_latest_pct"]
    )
    r_hk, p_hk = stats.pearsonr(hike_m["permits_2015_25_vs_pre_gfc_pct"], hike_m["chg_2022_latest_pct"])
    rho_hk, prho_hk = stats.spearmanr(hike_m["permits_2015_25_vs_pre_gfc_pct"], hike_m["chg_2022_latest_pct"])

    eu_hk = cs.dropna(subset=["permits_2015_25_vs_pre_gfc_pct", "eurostat_real_hpi_2022_25_pct"])
    r_euhk, p_euhk = stats.pearsonr(eu_hk["permits_2015_25_vs_pre_gfc_pct"], eu_hk["eurostat_real_hpi_2022_25_pct"])
    rho_euhk, prho_euhk = stats.spearmanr(eu_hk["permits_2015_25_vs_pre_gfc_pct"], eu_hk["eurostat_real_hpi_2022_25_pct"])

    hiking_resilience = {
        "n_european_countries_bis_2022_24": int(len(hike_m)),
        "bis_2022_24_pearson_r": round(float(r_hk), 3),
        "bis_2022_24_pearson_p": float(p_hk),
        "bis_2022_24_spearman_rho": round(float(rho_hk), 3),
        "bis_2022_24_spearman_p": float(prho_hk),
        "n_european_countries_eurostat_2022_25": int(len(eu_hk)),
        "eurostat_2022_25_pearson_r": round(float(r_euhk), 3),
        "eurostat_2022_25_pearson_p": float(p_euhk),
        "eurostat_2022_25_spearman_rho": round(float(rho_euhk), 3),
        "eurostat_2022_25_spearman_p": float(prho_euhk),
        "note": "27 European economies (26 EU + Norway, excl. Greece which lacks Eurostat prc_hpi_a); BIS annual ends 2024.",
    }

    # Eurozone-only Shapley adding ECB Real Housing Loan Growth directly!
    blocks_ea = {
        "ECB_Mortgage_Credit": ["cum_real_housing_loans_pct"],
        "Physical_Supply_Permits": ["permits_2015_25_vs_pre_gfc_pct"],
        "Demographics_Income": ["cum_pop_pct", "cum_rgdp_pc_pct"],
        "Tourism_Intensity": ["tour_nights_per_cap"],
    }
    shap_hpi_ea = exact_shapley_r2(cs, "cum_real_hpi_pct", blocks_ea)
    shap_rent_ea = exact_shapley_r2(cs, "cum_real_rent_pct", blocks_ea)

    # Policy models spotlight scorecard
    models = ["AT", "FI", "DE", "FR", "IT", "ES", "PT", "IE", "NL", "SE"]
    scorecard = cs[cs["geo"].isin(models)].sort_values("cum_real_hpi_pct", ascending=False).to_dict(orient="records")

    return {
        "n_eu_countries": int(len(cs)),
        "shapley_eu_real_hpi": shap_hpi_eu,
        "shapley_eu_real_rent": shap_rent_eu,
        "shapley_eu_full_n26_real_hpi": shap_hpi_eu_full,
        "shapley_eu_full_n26_real_rent": shap_rent_eu_full,
        "shapley_eurozone_real_hpi": shap_hpi_ea,
        "shapley_eurozone_real_rent": shap_rent_ea,
        "post_gfc_confound_audit": post_gfc_confound,
        "hiking_cycle_2022_25_permit_resilience": hiking_resilience,
        "policy_models_scorecard": scorecard,
        "full_cross_section": cs.to_dict(orient="records"),
    }


def main() -> None:
    print("=== Module 03: Global BIS & EU-27/Eurozone Credit vs. Supply Horse Race ===")
    bis_res = analyze_bis_global()
    print(f"  BIS WS_SPP: {bis_res['n_economies_total']} economies | median 2015-latest={bis_res['median_chg_2015_latest_pct']:+.1f}% | 2022-latest={bis_res['median_chg_2022_latest_pct']:+.1f}%")

    eu_df = build_eu_panel()
    panel_res = run_eu_panel_models(eu_df)
    cs_res = analyze_eu_2015_2025_cross_section(eu_df)

    print("\n--- Eurozone ECB+Eurostat Strictly Lagged (t-1) 2WFE (Standardized 1-SD Betas) ---")
    for y in ["real_hpi_g", "real_rent_g", "pr_ratio_g"]:
        r = panel_res["eurozone_ecb_twfe_all_std"][y]
        if "coefs" in r:
            c = r["coefs"]
            print(
                f"  {y:12s} (N={r['n_obs']}, G={r['n_countries']}, R2w={r['r2_within']:.3f}) | "
                f"dMortRate={c['lag1_d1_mort_rate']['beta']:+5.2f}(p={c['lag1_d1_mort_rate']['p']:.4f}) | "
                f"Loans={c['lag1_real_loans_g']['beta']:+5.2f}(p={c['lag1_real_loans_g']['p']:.4f}) | "
                f"Permits={c['lag1_permits_g']['beta']:+5.2f}(p={c['lag1_permits_g']['p']:.4f}) | "
                f"Pop={c['lag1_pop_g']['beta']:+5.2f}(p={c['lag1_pop_g']['p']:.4f})"
            )

    print("\n--- Interaction Tests (Cantillon Rate/Credit Shock x Permit Scarcity) ---")
    for nm, key in [
        ("EA Rate Cut x Permit Scarcity", "interaction_ea_ratecut_x_scarcity"),
        ("EA Loans x Permit Scarcity", "interaction_ea_loans_x_scarcity"),
        ("EU27 LT Yield Cut x Permit Scarcity", "interaction_eu27_yieldcut_x_scarcity"),
    ]:
        r = panel_res[key]
        if "coefs" in r:
            inter_k = [k for k in r["coefs"] if k.startswith("inter_")][0]
            ic = r["coefs"][inter_k]
            print(f"  {nm:36s}: beta={ic['beta']:+.4f}, se={ic['se']:.4f}, t={ic['t']:+.2f}, p={ic['p']:.4f} (N={r['n_obs']}, G={r['n_countries']})")

    print("\n--- Exact Shapley R² Decomposition (2015-2025 EU Cross-Section) ---")
    for tag, sr in [
        ("EU Real HPI", cs_res["shapley_eu_real_hpi"]),
        ("EU Real Rent", cs_res["shapley_eu_real_rent"]),
        ("Eurozone Real HPI (w/ ECB Loans)", cs_res["shapley_eurozone_real_hpi"]),
        ("Eurozone Real Rent (w/ ECB Loans)", cs_res["shapley_eurozone_real_rent"]),
    ]:
        if "shapley_share_of_r2_pct" in sr:
            print(f"  {tag:34s} (n={sr['n_countries']}, R2={sr['full_r2']:.3f}): {sr['shapley_share_of_r2_pct']}")

    print("\n--- European Policy Models Scorecard (2015-2025) ---")
    for m in cs_res["policy_models_scorecard"]:
        print(
            f"  {m['geo']} {m['country']:13s} | RealHPI={m['cum_real_hpi_pct']:+5.1f}% | RealRent={m['cum_real_rent_pct']:+5.1f}% "
            f"| PermitsVsPreGFC={m['permits_2015_25_vs_pre_gfc_pct']}% | Pop={m['cum_pop_pct']:+5.2f}% "
            f"| Loans={m['cum_real_housing_loans_pct']}% | Overb={m['housing_overburden_latest_pct']}%"
        )

    summary = _clean_json({
        "module": "03_eu_bis_fiat_credit_vs_permits_horserace",
        "bis_global": bis_res,
        "eu_panel_models": panel_res,
        "eu_2015_2025_cross_section": cs_res,
    })
    (OUT_DIR / "module03_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"\n=== Module 03 complete -> {OUT_DIR / 'module03_summary.json'} ===")


if __name__ == "__main__":
    main()
