#!/usr/bin/env python3
"""
Module 02 — Scale 1 (150 Years, 18 Advanced Economies, JST Macrohistory R6):
Decomposing Real House Prices into Physical Rent Scarcity vs. Financial Valuation
Expansion, Mortgage vs. Business Credit Specificity, and Causal LP-IV (JSTtrilemmaIV).

Built with full Reviewer #2 econometric discipline from inception:
  1. Contiguous annual grid per country BEFORE computing lags/leads/differences and
     BEFORE applying peacetime masking across the entire [t-1, t+h] window (WWI 1914-1919,
     WWII 1939-1946, Spanish Civil War ESP 1936-1939).
  2. Exact algebraic decomposition:
       d ln(P/CPI) = d ln(Implied Real Rent = P * y / CPI) + (-d ln y = P/R Multiple Expansion),
     plus explicit non-interpolated rental-yield (`rent_ipolated == 0`) sensitivity audit.
  3. Country-level paired Wilcoxon signed-rank tests (accounting for within-country
     dependence) alongside pooled panel diagnostics across monetary regimes.
  4. Specificity control: Mortgage Credit (`tmort`) vs. Business Credit (`tbus`) in BOTH
     nominal log-growth and Δ(X/GDP) specifications (avoiding denominator bias) with
     two-way fixed effects (Country + Year FE) and small-cluster t(G-1) inference.
  5. Causal LP-IV (`JSTtrilemmaIV`) comparing Real House Prices vs. Implied Real Rents
     vs. P/R Valuation Multiple vs. Mortgage/GDP vs. Business/GDP, reporting exact
     subsample clustered first-stage F-stats, suppressing weak-IV 2SLS magnitudes
     whenever F < 10, and reporting weak-IV-robust Anderson-Rubin reduced-form p-values.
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
OUT_DIR = PROC_DIR / "module02_jst"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def is_war_year(iso: pd.Series, yr: pd.Series) -> pd.Series:
    """WWI (1914-1919), WWII (1939-1946), plus Spanish Civil War (ESP 1936-1939)."""
    return yr.between(1914, 1919) | yr.between(1939, 1946) | ((iso == "ESP") & yr.between(1936, 1939))


def classify_regime(yr: int) -> str:
    if yr <= 1913:
        return "Gold Standard (1870-1913)"
    if yr <= 1945:
        return "Interwar & World Wars (1914-1945)"
    if yr <= 1971:
        return "Bretton Woods (1946-1971)"
    return "Pure Fiat Era (1972-2020)"


def classify_fiat_subera(yr: int) -> str | None:
    if 1972 <= yr <= 1984:
        return "Fiat: Great Inflation (1972-1984)"
    if 1985 <= yr <= 2007:
        return "Fiat: Credit Liberalization (1985-2007)"
    if 2008 <= yr <= 2020:
        return "Fiat: Post-GFC QE/ZIRP (2008-2020)"
    return None


def load_and_engineer_jst() -> pd.DataFrame:
    df = pd.read_csv(PROC_DIR / "jst_housing_r6.csv")
    df = df.sort_values(["iso", "year"]).reset_index(drop=True)

    # Strict contiguous annual grid per country before any shift/diff
    full_idx = pd.MultiIndex.from_product(
        [sorted(df["iso"].unique()), range(int(df["year"].min()), int(df["year"].max()) + 1)],
        names=["iso", "year"],
    )
    df = df.set_index(["iso", "year"]).reindex(full_idx).reset_index()

    # Core derived logs and ratios
    # Note: housing_rent_yd in JST is net rental yield (decimal, e.g. 0.045 = 4.5% p.a.)
    # Guard strictly positive values before taking logs
    hp = df["hpnom"].where(df["hpnom"] > 0)
    cpi = df["cpi"].where(df["cpi"] > 0)
    wage = df["wage"].where(df["wage"] > 0)
    pop = df["pop"].where(df["pop"] > 0)
    rgdp = df["rgdpmad"].where(df["rgdpmad"] > 0)
    rent_yd = df["housing_rent_yd"].where(df["housing_rent_yd"] > 0.001)  # >0.1% yield sanity floor
    tmort = df["tmort"].where(df["tmort"] > 0)
    tbus = df["tbus"].where(df["tbus"] > 0)
    tloans = df["tloans"].where(df["tloans"] > 0)
    money = df["money"].where(df["money"] > 0)

    new_cols: dict[str, Any] = {
        "regime": df["year"].apply(classify_regime),
        "fiat_subera": df["year"].apply(classify_fiat_subera),
        "peacetime": ~is_war_year(df["iso"], df["year"]),
        "mort_gdp": 100.0 * df["tmort"] / df["gdp"],
        "bus_gdp": 100.0 * df["tbus"] / df["gdp"],
        "credit_gdp": 100.0 * df["tloans"] / df["gdp"],
        "money_gdp": 100.0 * df["money"] / df["gdp"],
        "ln_hpnom": np.log(hp),
        "ln_cpi": np.log(cpi),
        "ln_wage": np.log(wage),
        "ln_pop": np.log(pop),
        "ln_rgdp": np.log(rgdp),
        "ln_rent_yd": np.log(rent_yd),
        "ln_tmort": np.log(tmort),
        "ln_tbus": np.log(tbus),
        "ln_tloans": np.log(tloans),
        "ln_money": np.log(money),
        "rent_yd_pct": 100.0 * rent_yd,
        "pr_multiple": 1.0 / rent_yd,
    }
    new_cols["ln_real_hp"] = new_cols["ln_hpnom"] - new_cols["ln_cpi"]
    new_cols["ln_real_wage"] = new_cols["ln_wage"] - new_cols["ln_cpi"]
    new_cols["ln_hp_wage"] = new_cols["ln_hpnom"] - new_cols["ln_wage"]
    # Exact algebraic decomposition:
    # Real House Price = (P * y / CPI) * (1 / y) = Implied Real Rent * P/R Multiple
    new_cols["ln_real_rent"] = new_cols["ln_real_hp"] + new_cols["ln_rent_yd"]
    new_cols["ln_pr_mult"] = -new_cols["ln_rent_yd"]
    new_cols["ln_rent_wage"] = new_cols["ln_hp_wage"] + new_cols["ln_rent_yd"]

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    g = df.groupby("iso", group_keys=False)
    diff1: dict[str, Any] = {
        "cpi_infl_pct": g["cpi"].pct_change(fill_method=None) * 100.0,
        "d_ln_cpi": g["ln_cpi"].diff() * 100.0,
        "rgdp_g_pct": g["ln_rgdp"].diff() * 100.0,
        "pop_g_pct": g["ln_pop"].diff() * 100.0,
        "real_hp_g_pct": g["ln_real_hp"].diff() * 100.0,
        "real_rent_g_pct": g["ln_real_rent"].diff() * 100.0,
        "pr_mult_g_pct": g["ln_pr_mult"].diff() * 100.0,
        "real_wage_g_pct": g["ln_real_wage"].diff() * 100.0,
        "hp_wage_g_pct": g["ln_hp_wage"].diff() * 100.0,
        "rent_wage_g_pct": g["ln_rent_wage"].diff() * 100.0,
        "mort_nom_g_pct": g["ln_tmort"].diff() * 100.0,
        "bus_nom_g_pct": g["ln_tbus"].diff() * 100.0,
        "money_nom_g_pct": g["ln_money"].diff() * 100.0,
        "d1_mort_gdp": g["mort_gdp"].diff(1),
        "d1_bus_gdp": g["bus_gdp"].diff(1),
        "d1_stir": g["stir"].diff(1),
        "d1_ltrate": g["ltrate"].diff(1),
        "peacetime_lag1": g["peacetime"].shift(1).fillna(False),
    }
    diff1["real_ltrate"] = df["ltrate"] - diff1["cpi_infl_pct"].clip(-30, 100)
    diff1["real_stir"] = df["stir"] - diff1["cpi_infl_pct"].clip(-30, 100)
    df = pd.concat([df, pd.DataFrame(diff1, index=df.index)], axis=1)

    g = df.groupby("iso", group_keys=False)
    diff5: dict[str, Any] = {
        "real_hp_5y": g["ln_real_hp"].diff(5) * 100.0,
        "real_rent_5y": g["ln_real_rent"].diff(5) * 100.0,
        "pr_mult_5y": g["ln_pr_mult"].diff(5) * 100.0,
        "hp_wage_5y": g["ln_hp_wage"].diff(5) * 100.0,
        "real_mort_5y": (g["ln_tmort"].diff(5) - g["ln_cpi"].diff(5)) * 100.0,
        "real_bus_5y": (g["ln_tbus"].diff(5) - g["ln_cpi"].diff(5)) * 100.0,
        "real_money_5y": (g["ln_money"].diff(5) - g["ln_cpi"].diff(5)) * 100.0,
        "mort_gdp_5y": g["mort_gdp"].diff(5),
        "bus_gdp_5y": g["bus_gdp"].diff(5),
        "pop_5y": g["ln_pop"].diff(5) * 100.0,
        "rgdp_5y": g["ln_rgdp"].diff(5) * 100.0,
        "d5_real_ltrate": g["real_ltrate"].diff(5),
        "lag1_rgdp_g": g["rgdp_g_pct"].shift(1),
        "lag1_cpi_g": g["d_ln_cpi"].shift(1),
        "lag1_d_stir": g["d1_stir"].shift(1),
        "lag1_real_hp_g": g["real_hp_g_pct"].shift(1),
        "lag1_real_rent_g": g["real_rent_g_pct"].shift(1),
        "lag1_pr_mult_g": g["pr_mult_g_pct"].shift(1),
        "lag1_mort_nom_g": g["mort_nom_g_pct"].shift(1),
        "lag1_bus_nom_g": g["bus_nom_g_pct"].shift(1),
        "lag1_d1_mort_gdp": g["d1_mort_gdp"].shift(1),
        "lag1_d1_bus_gdp": g["d1_bus_gdp"].shift(1),
        "lag1_real_ltrate": g["real_ltrate"].shift(1),
        "lag1_d1_ltrate": g["d1_ltrate"].shift(1),
        "lag1_pop_g": g["pop_g_pct"].shift(1),
        "lag1_money_nom_g": g["money_nom_g_pct"].shift(1),
    }
    # Precompute contiguous peacetime masks: require t-2 peacetime so t-1 growth lags never span war years!
    peacetime_lag2 = g["peacetime"].shift(2).fillna(False)
    diff5["peacetime_lag2"] = peacetime_lag2

    mask_back5 = df["peacetime"].copy()
    for k in range(1, 6):
        mask_back5 = mask_back5 & g["peacetime"].shift(k).fillna(False)
    diff5["peacetime_back5"] = mask_back5

    for h in range(0, 6):
        mask_h = df["peacetime"] & df["peacetime_lag1"] & peacetime_lag2
        for k in range(1, h + 1):
            mask_h = mask_h & g["peacetime"].shift(-k).fillna(False)
        diff5[f"peacetime_win_h{h}"] = mask_h

    df = pd.concat([df, pd.DataFrame(diff5, index=df.index)], axis=1)
    return df.copy()


def _cluster_ols_t_pval(beta: float, se: float, n_clusters: int) -> tuple[float, float]:
    """Exact small-cluster t(G-1) two-sided p-value."""
    t_stat = beta / se if (se and np.isfinite(se) and se > 0) else np.nan
    dof = max(n_clusters - 1, 1)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=dof)) if np.isfinite(t_stat) else np.nan
    return float(t_stat), p_val


# ---------------------------------------------------------------------------
# Analysis 1: 150-Year Decomposition — Real Rent Scarcity vs. P/R Valuation Multiple
# ---------------------------------------------------------------------------
def analyze_150yr_decomposition(df: pd.DataFrame) -> dict[str, Any]:
    peace = df[df["peacetime"] & df["peacetime_lag1"]].copy()

    def summarize_slice(sub: pd.DataFrame, label: str) -> dict[str, Any]:
        # Common decomposition sample where BOTH real_hp_g_pct, real_rent_g_pct, and pr_mult_g_pct exist
        # so the identity real_hp_g == real_rent_g + pr_mult_g holds EXACTLY!
        dec = sub.dropna(subset=["real_hp_g_pct", "real_rent_g_pct", "pr_mult_g_pct"])
        hp_all = sub["real_hp_g_pct"].dropna()
        hp_w = sub["hp_wage_g_pct"].dropna()
        rw_w = sub["rent_wage_g_pct"].dropna()
        yd = sub["rent_yd_pct"].dropna()
        pr = sub["pr_multiple"].dropna()
        mg = sub["mort_gdp"].dropna()
        bg = sub["bus_gdp"].dropna()

        hp_dec_mean = float(dec["real_hp_g_pct"].mean()) if len(dec) else np.nan
        rent_dec_mean = float(dec["real_rent_g_pct"].mean()) if len(dec) else np.nan
        mult_dec_mean = float(dec["pr_mult_g_pct"].mean()) if len(dec) else np.nan
        # Non-interpolated robustness check (rent_ipolated == 0)
        if "rent_ipolated" in dec.columns:
            dec_noip = dec[dec["rent_ipolated"].fillna(0) == 0]
        else:
            dec_noip = dec

        return {
            "era": label,
            "n_country_years_peace": int(len(sub)),
            "n_decomp_obs": int(len(dec)),
            "n_decomp_countries": int(dec["iso"].nunique()) if len(dec) else 0,
            "real_hp_g_all_mean_pct_yr": round(float(hp_all.mean()), 3) if len(hp_all) else None,
            "real_hp_g_decomp_mean_pct_yr": round(hp_dec_mean, 3) if np.isfinite(hp_dec_mean) else None,
            "implied_real_rent_g_mean_pct_yr": round(rent_dec_mean, 3) if np.isfinite(rent_dec_mean) else None,
            "pr_multiple_exp_mean_pct_yr": round(mult_dec_mean, 3) if np.isfinite(mult_dec_mean) else None,
            "identity_residual_pct_yr": round(hp_dec_mean - (rent_dec_mean + mult_dec_mean), 6) if np.isfinite(hp_dec_mean) else None,
            "valuation_share_of_hp_growth_pct": (
                round(100.0 * mult_dec_mean / hp_dec_mean, 1)
                if (np.isfinite(hp_dec_mean) and abs(hp_dec_mean) > 0.15)
                else None
            ),
            "non_ipolated_n": int(len(dec_noip)),
            "non_ipolated_real_rent_g_pct_yr": round(float(dec_noip["real_rent_g_pct"].mean()), 3) if len(dec_noip) else None,
            "non_ipolated_pr_mult_g_pct_yr": round(float(dec_noip["pr_mult_g_pct"].mean()), 3) if len(dec_noip) else None,
            "hp_to_wage_drift_pct_yr": round(float(hp_w.mean()), 3) if len(hp_w) else None,
            "rent_to_wage_drift_pct_yr": round(float(rw_w.mean()), 3) if len(rw_w) else None,
            "rental_yield_median_pct": round(float(yd.median()), 2) if len(yd) else None,
            "pr_multiple_median": round(float(pr.median()), 2) if len(pr) else None,
            "mort_gdp_median_pct": round(float(mg.median()), 2) if len(mg) else None,
            "bus_gdp_median_pct": round(float(bg.median()), 2) if len(bg) else None,
            "real_ltrate_median_pct": round(float(sub["real_ltrate"].dropna().median()), 2) if sub["real_ltrate"].notna().any() else None,
        }

    regimes = [
        "Gold Standard (1870-1913)",
        "Interwar & World Wars (1914-1945)",
        "Bretton Woods (1946-1971)",
        "Pure Fiat Era (1972-2020)",
    ]
    regime_rows = [summarize_slice(peace[peace["regime"] == r], r) for r in regimes]
    suberas = [
        "Fiat: Great Inflation (1972-1984)",
        "Fiat: Credit Liberalization (1985-2007)",
        "Fiat: Post-GFC QE/ZIRP (2008-2020)",
    ]
    subera_rows = [summarize_slice(peace[peace["fiat_subera"] == s], s) for s in suberas]

    # Paired country-level Wilcoxon tests: Gold Standard vs. Pure Fiat (balanced countries)
    gs = peace[peace["regime"] == "Gold Standard (1870-1913)"]
    pf = peace[peace["regime"] == "Pure Fiat Era (1972-2020)"]
    paired_tests: dict[str, Any] = {}
    for col, agg, label in [
        ("real_hp_g_pct", "mean", "Real house price growth (%/yr)"),
        ("real_rent_g_pct", "mean", "Implied real rent growth (%/yr)"),
        ("pr_mult_g_pct", "mean", "P/R valuation multiple growth (%/yr)"),
        ("hp_wage_g_pct", "mean", "House-to-wage drift (%/yr)"),
        ("rent_wage_g_pct", "mean", "Rent-to-wage drift (%/yr)"),
        ("pr_multiple", "median", "Price-to-Rent multiple level"),
        ("mort_gdp", "median", "Mortgage credit / GDP (%)"),
        ("bus_gdp", "median", "Business credit / GDP (%)"),
    ]:
        if agg == "median":
            g_s, p_s = gs.groupby("iso")[col].median(), pf.groupby("iso")[col].median()
        else:
            g_s, p_s = gs.groupby("iso")[col].mean(), pf.groupby("iso")[col].mean()
        both = pd.concat([g_s.rename("gold"), p_s.rename("fiat")], axis=1).dropna()
        if len(both) >= 5:
            diff = both["fiat"].values - both["gold"].values
            w = stats.wilcoxon(diff)
            paired_tests[col] = {
                "label": label,
                "n_countries": int(len(both)),
                "gold_country_mean": round(float(both["gold"].mean()), 3),
                "fiat_country_mean": round(float(both["fiat"].mean()), 3),
                "fiat_minus_gold": round(float(diff.mean()), 3),
                "n_countries_higher_in_fiat": int((diff > 0).sum()),
                "wilcoxon_p_two_sided": float(w.pvalue),
            }

    # Country-level cumulative Fiat Era (1972-2020) and Credit Liberalization + QE (1985-2020) breakdown
    country_rows = []
    for iso, grp in df.groupby("iso"):
        sub = grp[grp["year"].between(1972, 2020)].sort_values("year")
        sub85 = grp[grp["year"].between(1985, 2020)].sort_values("year")
        hp_v = sub.dropna(subset=["ln_real_hp"])
        rent_v = sub.dropna(subset=["ln_real_rent", "ln_pr_mult", "ln_real_hp"])
        m_v = sub.dropna(subset=["mort_gdp"])
        b_v = sub.dropna(subset=["bus_gdp"])
        if len(hp_v) < 20:
            continue
        rec: dict[str, Any] = {
            "iso": iso,
            "country": str(hp_v["country"].dropna().iloc[-1]) if hp_v["country"].notna().any() else iso,
            "yr_start_hp": int(hp_v["year"].iloc[0]),
            "yr_end_hp": int(hp_v["year"].iloc[-1]),
            "cum_real_hp_pct_1972_2020": round(float((np.exp(hp_v["ln_real_hp"].iloc[-1] - hp_v["ln_real_hp"].iloc[0]) - 1.0) * 100.0), 1),
            "cum_real_hp_log_pts": round(float((hp_v["ln_real_hp"].iloc[-1] - hp_v["ln_real_hp"].iloc[0]) * 100.0), 1),
        }
        if len(rent_v) >= 20:
            d_hp = float((rent_v["ln_real_hp"].iloc[-1] - rent_v["ln_real_hp"].iloc[0]) * 100.0)
            d_rent = float((rent_v["ln_real_rent"].iloc[-1] - rent_v["ln_real_rent"].iloc[0]) * 100.0)
            d_mult = float((rent_v["ln_pr_mult"].iloc[-1] - rent_v["ln_pr_mult"].iloc[0]) * 100.0)
            rec["decomp_yr_start"] = int(rent_v["year"].iloc[0])
            rec["decomp_yr_end"] = int(rent_v["year"].iloc[-1])
            rec["decomp_real_hp_log_pts"] = round(d_hp, 1)
            rec["decomp_real_rent_log_pts"] = round(d_rent, 1)
            rec["decomp_pr_mult_log_pts"] = round(d_mult, 1)
            rec["pr_mult_start"] = round(float(rent_v["pr_multiple"].iloc[0]), 1)
            rec["pr_mult_end"] = round(float(rent_v["pr_multiple"].iloc[-1]), 1)
            rec["valuation_share_pct"] = round(100.0 * d_mult / d_hp, 1) if abs(d_hp) > 10.0 else None
        if len(m_v) >= 15:
            rec["mort_gdp_start"] = round(float(m_v["mort_gdp"].iloc[0]), 1)
            rec["mort_gdp_end"] = round(float(m_v["mort_gdp"].iloc[-1]), 1)
            rec["delta_mort_gdp_pp"] = round(float(m_v["mort_gdp"].iloc[-1] - m_v["mort_gdp"].iloc[0]), 1)
        if len(b_v) >= 15:
            rec["delta_bus_gdp_pp"] = round(float(b_v["bus_gdp"].iloc[-1] - b_v["bus_gdp"].iloc[0]), 1)
        if len(sub85.dropna(subset=["ln_real_hp", "ln_real_rent"])) >= 20:
            s85 = sub85.dropna(subset=["ln_real_hp", "ln_real_rent", "ln_pr_mult"])
            rec["hp_1985_2020_log_pts"] = round(float((s85["ln_real_hp"].iloc[-1] - s85["ln_real_hp"].iloc[0]) * 100.0), 1)
            rec["rent_1985_2020_log_pts"] = round(float((s85["ln_real_rent"].iloc[-1] - s85["ln_real_rent"].iloc[0]) * 100.0), 1)
            rec["mult_1985_2020_log_pts"] = round(float((s85["ln_pr_mult"].iloc[-1] - s85["ln_pr_mult"].iloc[0]) * 100.0), 1)
        country_rows.append(rec)

    country_df = pd.DataFrame(country_rows).sort_values("cum_real_hp_pct_1972_2020", ascending=False).reset_index(drop=True)
    country_df.to_csv(OUT_DIR / "jst_country_fiat_decomposition.csv", index=False)
    pd.DataFrame(regime_rows).to_csv(OUT_DIR / "jst_regime_housing_decomposition.csv", index=False)

    # Cross-country correlation: Does Mortgage/GDP surge predict P/R multiple expansion vs. Rent growth?
    cc = country_df.dropna(subset=["delta_mort_gdp_pp", "decomp_real_hp_log_pts", "decomp_real_rent_log_pts", "decomp_pr_mult_log_pts"])
    cc_corrs = {}
    for target in ["decomp_real_hp_log_pts", "decomp_pr_mult_log_pts", "decomp_real_rent_log_pts"]:
        r_p, p_p = stats.pearsonr(cc["delta_mort_gdp_pp"], cc[target])
        r_s, p_s = stats.spearmanr(cc["delta_mort_gdp_pp"], cc[target])
        cc_corrs[target] = {
            "n_countries": int(len(cc)),
            "pearson_r": round(float(r_p), 3),
            "pearson_p": float(p_p),
            "spearman_rho": round(float(r_s), 3),
            "spearman_p": float(p_s),
        }

    return {
        "regimes": regime_rows,
        "fiat_suberas": subera_rows,
        "gold_vs_fiat_paired_wilcoxon": paired_tests,
        "fiat_cross_country_mort_correlations": cc_corrs,
        "country_fiat_top_bottom": country_df.to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# Analysis 2: 2WFE Specificity Horse Race (Mortgage vs. Business Credit vs. Rates vs. Pop)
# ---------------------------------------------------------------------------
def run_twfe_horse_race(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compare Mortgage Credit vs. Business Credit (non-housing specificity control),
    Real Long-Term Rates, Population Growth, and Real GDP/cap Growth in 2WFE panels.
    Run BOTH:
      (A) Strictly pre-determined annual 1-yr lagged specification (t-1 -> t)
      (B) 5-year medium-run real-log-growth specification (no Δ(X/GDP) denominator bias)
      (C) 5-year Δ(X/GDP) specification (standard macro-finance benchmark)
    Across 4 outcomes: Real House Prices, Implied Real Rents, P/R Valuation Multiple, House-to-Wage.
    """
    def fit_twfe(sub: pd.DataFrame, y_col: str, x_cols: list[str], standardize: bool = False) -> dict[str, Any]:
        need = ["iso", "year", y_col] + x_cols
        d = sub[need].dropna().copy()
        # Winsorize extreme hyperinflation / crisis outliers at 1%-99% on regressors & outcomes
        for c in [y_col] + x_cols:
            lo, hi = d[c].quantile([0.01, 0.99])
            d[c] = d[c].clip(lo, hi)
        if standardize:
            for c in x_cols:
                sd = d[c].std()
                if sd > 0:
                    d[c] = (d[c] - d[c].mean()) / sd

        n_c = int(d["iso"].nunique())
        if len(d) < 80 or n_c < 8:
            return {"n_obs": int(len(d)), "n_countries": n_c, "error": "insufficient_sample"}

        # Country + Year fixed effects via dummy projection
        fe = pd.get_dummies(d[["iso", "year"]].astype(str), drop_first=True, dtype=float)
        X = pd.concat([d[x_cols].reset_index(drop=True), fe.reset_index(drop=True)], axis=1)
        X = sm.add_constant(X, has_constant="add")
        y = d[y_col].reset_index(drop=True)
        res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": d["iso"].values})

        # Compute within-R² (after netting out Country + Year FE)
        X_fe = sm.add_constant(fe.reset_index(drop=True), has_constant="add")
        y_tilde = y - sm.OLS(y, X_fe).fit().fittedvalues
        r2_within = float(1.0 - np.sum(res.resid ** 2) / np.sum(y_tilde ** 2)) if np.sum(y_tilde ** 2) > 0 else np.nan

        coefs = {}
        for x in x_cols:
            b = float(res.params[x])
            se = float(res.bse[x])
            t_st, p_t = _cluster_ols_t_pval(b, se, n_c)
            coefs[x] = {
                "beta": round(b, 4),
                "se_cluster": round(se, 4),
                "t_stat": round(t_st, 2),
                "p_val_t_G1": float(p_t),
            }
        return {
            "n_obs": int(len(d)),
            "n_countries": n_c,
            "year_min": int(d["year"].min()),
            "year_max": int(d["year"].max()),
            "r2_total": round(float(res.rsquared), 4),
            "r2_within": round(r2_within, 4),
            "coefs": coefs,
        }

    # Peacetime samples (require t-2 peacetime for Spec A so lagged t-1 growth never crosses WWI/WWII)
    peace_1y = df[df["peacetime"] & df["peacetime_lag1"] & df["peacetime_lag2"]].copy()
    peace_5y = df[df["peacetime_back5"]].copy()

    # Spec A: Strictly pre-determined annual lag (t-1 -> t), all peacetime years
    x_lag1 = [
        "lag1_mort_nom_g",
        "lag1_bus_nom_g",
        "lag1_d1_ltrate",
        "lag1_pop_g",
        "lag1_rgdp_g",
        "lag1_cpi_g",
    ]
    spec_lag1 = {}
    for y_col in ["real_hp_g_pct", "real_rent_g_pct", "pr_mult_g_pct", "hp_wage_g_pct"]:
        spec_lag1[y_col] = fit_twfe(peace_1y, y_col, x_lag1, standardize=False)

    # Spec B: 5-year real-log-growth horse race (standardized β for direct comparison + unstandardized)
    x_5y_real = ["real_mort_5y", "real_bus_5y", "d5_real_ltrate", "pop_5y", "rgdp_5y"]
    spec_5y_real = {}
    spec_5y_real_std = {}
    for y_col in ["real_hp_5y", "real_rent_5y", "pr_mult_5y", "hp_wage_5y"]:
        spec_5y_real[y_col] = fit_twfe(peace_5y, y_col, x_5y_real, standardize=False)
        spec_5y_real_std[y_col] = fit_twfe(peace_5y, y_col, x_5y_real, standardize=True)

    # Spec C: 5-year Δ(X/GDP) benchmark + Post-1972 Pure Fiat subsample
    x_5y_gdp = ["mort_gdp_5y", "bus_gdp_5y", "d5_real_ltrate", "pop_5y", "rgdp_5y"]
    spec_5y_gdp_all = {}
    spec_5y_gdp_fiat = {}
    peace_5y_fiat = peace_5y[peace_5y["year"] >= 1972]
    for y_col in ["real_hp_5y", "real_rent_5y", "pr_mult_5y", "hp_wage_5y"]:
        spec_5y_gdp_all[y_col] = fit_twfe(peace_5y, y_col, x_5y_gdp, standardize=False)
        spec_5y_gdp_fiat[y_col] = fit_twfe(peace_5y_fiat, y_col, x_5y_gdp, standardize=False)

    # Save tidy table of 5-yr standardized & unstandardized coefficients
    rows_out = []
    for y_col, res in spec_5y_real.items():
        if "coefs" not in res:
            continue
        std_res = spec_5y_real_std[y_col]["coefs"]
        for x, vals in res["coefs"].items():
            rows_out.append({
                "spec": "5y_real_log_growth_twfe",
                "outcome": y_col,
                "predictor": x,
                "beta": vals["beta"],
                "se_cluster": vals["se_cluster"],
                "t_stat": vals["t_stat"],
                "p_val_t_G1": vals["p_val_t_G1"],
                "beta_std_1sd": std_res[x]["beta"],
                "n_obs": res["n_obs"],
                "n_countries": res["n_countries"],
                "r2_within": res["r2_within"],
            })
    pd.DataFrame(rows_out).to_csv(OUT_DIR / "jst_twfe_specificity_horserace.csv", index=False)

    return {
        "spec_A_strictly_lagged_annual": spec_lag1,
        "spec_B_5yr_real_log_growth": spec_5y_real,
        "spec_B_5yr_real_log_growth_standardized": spec_5y_real_std,
        "spec_C_5yr_delta_gdp_all": spec_5y_gdp_all,
        "spec_C_5yr_delta_gdp_fiat_1972_2020": spec_5y_gdp_fiat,
    }


def _cluster_meat(X_mat: np.ndarray, resid: np.ndarray, groups: np.ndarray) -> np.ndarray:
    meat = np.zeros((X_mat.shape[1], X_mat.shape[1]))
    for g_id in np.unique(groups):
        idx = groups == g_id
        s_g = X_mat[idx].T @ resid[idx]
        meat += np.outer(s_g, s_g)
    return meat


def _twoway_se(X_mat: np.ndarray, resid: np.ndarray, g_iso: np.ndarray, g_yr: np.ndarray, col_idx: int) -> float:
    """Cameron-Gelbach-Miller (2011) two-way (Country + Year) clustered SE with small-sample adj."""
    N_obs, k_p = X_mat.shape
    bread = np.linalg.pinv(X_mat.T @ X_mat)
    G_i = len(np.unique(g_iso))
    G_y = len(np.unique(g_yr))
    adj_i = (G_i / max(G_i - 1, 1)) * ((N_obs - 1) / max(N_obs - k_p, 1))
    adj_y = (G_y / max(G_y - 1, 1)) * ((N_obs - 1) / max(N_obs - k_p, 1))
    adj_iy = (N_obs / max(N_obs - k_p, 1))
    v_i = adj_i * (bread @ _cluster_meat(X_mat, resid, g_iso) @ bread)
    v_y = adj_y * (bread @ _cluster_meat(X_mat, resid, g_yr) @ bread)
    # Intersection is unique (iso, year) -> HC1 white sandwich
    meat_iy = (X_mat * resid[:, None]).T @ (X_mat * resid[:, None])
    v_iy = adj_iy * (bread @ meat_iy @ bread)
    var_2w = float(v_i[col_idx, col_idx] + v_y[col_idx, col_idx] - v_iy[col_idx, col_idx])
    # Guard against minor finite-sample non-PSD by flooring at max(v_i, v_y)
    var_2w = max(var_2w, float(v_i[col_idx, col_idx]), float(v_y[col_idx, col_idx]), 0.0)
    return float(np.sqrt(var_2w))


# ---------------------------------------------------------------------------
# Analysis 3: Causal LP-IV (JSTtrilemmaIV) — House Prices vs. Implied Rents vs. P/R Multiple
# ---------------------------------------------------------------------------
def run_housing_lp_iv(df: pd.DataFrame) -> dict[str, Any]:
    """
    Exogenous -100 bps short-rate easing shock via JSTtrilemmaIV.
    Exact contiguous peacetime windows [t-2, t+h], BOTH one-way (Country) and CGM two-way
    (Country + Year) clustered SEs, exact subsample F-stats, weak-IV suppression (F < 10),
    Anderson-Rubin reduced-form p-values, AND common-decomposition-sample verification.
    """
    outcomes = [
        ("ln_real_hp", 100.0, "Real House Prices (%)"),
        ("ln_real_rent", 100.0, "Implied Real Rents (%)"),
        ("ln_pr_mult", 100.0, "Price-to-Rent Multiple (%)"),
        ("ln_hp_wage", 100.0, "House-to-Wage Ratio (%)"),
        ("mort_gdp", 1.0, "Mortgage Credit / GDP (pp)"),
        ("bus_gdp", 1.0, "Business Credit / GDP (pp)"),
    ]

    work = df.copy()
    g = work.groupby("iso", group_keys=False)
    for col, mult, _ in outcomes:
        for h in range(0, 6):
            work[f"dy_{col}_h{h}"] = (g[col].shift(-h) - g[col].shift(1)) * mult

    def estimate_lp_iv_block(
        sub_df: pd.DataFrame, block_name: str, horizons: list[int], require_common_decomp: bool = False
    ) -> list[dict[str, Any]]:
        rows = []
        target_outcomes = outcomes[:3] if require_common_decomp else outcomes
        for col, _, label in target_outcomes:
            for h in horizons:
                y_col = f"dy_{col}_h{h}"
                mask_col = f"peacetime_win_h{h}"
                need = [
                    "iso", "year", y_col, "d1_stir", "JSTtrilemmaIV",
                    "lag1_rgdp_g", "lag1_cpi_g", "lag1_d_stir", mask_col,
                ]
                if require_common_decomp:
                    for c_req in ["ln_real_hp", "ln_real_rent", "ln_pr_mult"]:
                        k_req = f"dy_{c_req}_h{h}"
                        if k_req not in need:
                            need.append(k_req)
                d = sub_df[need].copy()
                d = d[d[mask_col].astype(bool)].dropna().copy()
                n_c = int(d["iso"].nunique())
                n_y = int(d["year"].nunique())
                if len(d) < 60 or n_c < 8:
                    continue

                cfe = pd.get_dummies(d["iso"].astype(str), drop_first=True, dtype=float)
                controls = pd.concat(
                    [d[["lag1_rgdp_g", "lag1_cpi_g", "lag1_d_stir"]].reset_index(drop=True), cfe.reset_index(drop=True)],
                    axis=1,
                )
                Z_mat = sm.add_constant(
                    pd.concat([d[["JSTtrilemmaIV"]].reset_index(drop=True), controls], axis=1),
                    has_constant="add",
                )
                g_iso = d["iso"].values
                g_yr = d["year"].values

                # First stage (one-way Country AND two-way Country+Year)
                fs = sm.OLS(d["d1_stir"].reset_index(drop=True), Z_mat).fit(
                    cov_type="cluster", cov_kwds={"groups": g_iso}
                )
                fs_coef = float(fs.params["JSTtrilemmaIV"])
                fs_se = float(fs.bse["JSTtrilemmaIV"])
                fs_se_2w = _twoway_se(Z_mat.values, fs.resid.values, g_iso, g_yr, 1)
                fs_f = float((fs_coef / fs_se) ** 2) if fs_se > 0 else np.nan
                fs_f_2w = float((fs_coef / fs_se_2w) ** 2) if fs_se_2w > 0 else np.nan

                # Reduced form (Anderson-Rubin weak-IV-robust test, 1-way & 2-way)
                y_vec = d[y_col].reset_index(drop=True)
                rf = sm.OLS(y_vec, Z_mat).fit(cov_type="cluster", cov_kwds={"groups": g_iso})
                rf_coef = float(rf.params["JSTtrilemmaIV"])
                rf_se = float(rf.bse["JSTtrilemmaIV"])
                rf_se_2w = _twoway_se(Z_mat.values, rf.resid.values, g_iso, g_yr, 1)
                _, ar_p = _cluster_ols_t_pval(rf_coef, rf_se, n_c)
                _, ar_p_2w = _cluster_ols_t_pval(rf_coef, rf_se_2w, min(n_c, n_y))

                # 2SLS point estimate for a -100 bps EASING shock (= -beta_2sls)
                d_hat = fs.fittedvalues
                X_iv = sm.add_constant(
                    pd.concat([pd.Series(d_hat, name="d1_stir_hat"), controls], axis=1),
                    has_constant="add",
                )
                X_actual = sm.add_constant(
                    pd.concat([d[["d1_stir"]].reset_index(drop=True), controls], axis=1),
                    has_constant="add",
                )
                ss_fit = sm.OLS(y_vec, X_iv).fit()
                beta_vec = ss_fit.params.values
                u_2sls = y_vec.values - X_actual.values @ beta_vec

                N_obs, k_p = X_iv.shape
                bread = np.linalg.pinv(X_iv.values.T @ X_iv.values)
                adj_i = (n_c / max(n_c - 1, 1)) * ((N_obs - 1) / max(N_obs - k_p, 1))
                vcov_1w = adj_i * (bread @ _cluster_meat(X_iv.values, u_2sls, g_iso) @ bread)
                se_2sls = float(np.sqrt(max(vcov_1w[1, 1], 0.0)))
                se_2sls_2w = _twoway_se(X_iv.values, u_2sls, g_iso, g_yr, 1)

                beta_easing = -float(beta_vec[1])
                _, p_2sls = _cluster_ols_t_pval(beta_easing, se_2sls, n_c)
                _, p_2sls_2w = _cluster_ols_t_pval(beta_easing, se_2sls_2w, min(n_c, n_y))

                weak_iv = bool((not np.isfinite(fs_f)) or (fs_f < 10.0))
                t_crit = float(stats.t.ppf(0.975, df=max(n_c - 1, 1)))
                rows.append({
                    "sample": block_name,
                    "outcome": col,
                    "label": label,
                    "horizon": h,
                    "n_obs": int(N_obs),
                    "n_countries": n_c,
                    "first_stage_F": round(fs_f, 2) if np.isfinite(fs_f) else None,
                    "first_stage_F_twoway": round(fs_f_2w, 2) if np.isfinite(fs_f_2w) else None,
                    "weak_iv_suppressed": weak_iv,
                    "beta_easing_100bp": None if weak_iv else round(beta_easing, 3),
                    "se_cluster": None if weak_iv else round(se_2sls, 3),
                    "se_twoway": None if weak_iv else round(se_2sls_2w, 3),
                    "ci95_lo": None if weak_iv else round(beta_easing - t_crit * se_2sls, 3),
                    "ci95_hi": None if weak_iv else round(beta_easing + t_crit * se_2sls, 3),
                    "p_2sls_t_G1": None if weak_iv else float(p_2sls),
                    "p_2sls_twoway": None if weak_iv else float(p_2sls_2w),
                    "rf_easing_100bp_iv": round(-rf_coef, 3),
                    "rf_se_cluster": round(rf_se, 3),
                    "ar_reduced_form_p": float(ar_p),
                    "ar_reduced_form_p_twoway": float(ar_p_2w),
                })
        return rows

    all_rows = []
    all_rows.extend(estimate_lp_iv_block(work, "All Peacetime (1870-2020)", [0, 1, 2, 3, 4, 5]))
    all_rows.extend(estimate_lp_iv_block(work[work["year"] <= 1913], "Gold Standard (1870-1913)", [1, 2, 3, 4]))
    all_rows.extend(estimate_lp_iv_block(work[work["year"].between(1946, 1971)], "Bretton Woods (1946-1971)", [1, 2, 3, 4]))
    all_rows.extend(estimate_lp_iv_block(work[work["year"] >= 1972], "Pure Fiat Era (1972-2020)", [1, 2, 3, 4]))
    all_rows.extend(estimate_lp_iv_block(work[work["year"] >= 1972], "Pure Fiat Common-Decomp (1972-2020)", [3], require_common_decomp=True))

    lp_df = pd.DataFrame(all_rows)
    lp_df.to_csv(OUT_DIR / "jst_housing_lp_iv.csv", index=False)

    headline = lp_df[(lp_df["sample"] == "All Peacetime (1870-2020)") & (lp_df["horizon"].isin([2, 3, 4]))].to_dict(orient="records")
    by_era_h3 = lp_df[(lp_df["sample"].isin(["Gold Standard (1870-1913)", "Bretton Woods (1946-1971)", "Pure Fiat Era (1972-2020)"])) & (lp_df["horizon"] == 3)].to_dict(orient="records")
    common_fiat_h3 = lp_df[(lp_df["sample"] == "Pure Fiat Common-Decomp (1972-2020)") & (lp_df["horizon"] == 3)].to_dict(orient="records")

    return {
        "all_peacetime_h2_to_h4": headline,
        "by_era_h3": by_era_h3,
        "pure_fiat_common_decomp_h3": common_fiat_h3,
        "full_table_rows": int(len(lp_df)),
    }


def main() -> None:
    print("=== Module 02: 150-Year Housing Decomposition & Causal LP-IV (JST R6) ===")
    df = load_and_engineer_jst()
    print(f"  Engineered contiguous JST panel: {len(df)} rows, {df['iso'].nunique()} economies")

    res_decomp = analyze_150yr_decomposition(df)
    res_twfe = run_twfe_horse_race(df)
    res_lpiv = run_housing_lp_iv(df)

    # Print clean console summary
    print("\n--- 150-Year Decomposition: Real HP = Implied Real Rent + P/R Multiple Expansion ---")
    for r in res_decomp["regimes"]:
        print(
            f"  {r['era']:34s} | dHP={r['real_hp_g_decomp_mean_pct_yr']:+5.2f}% "
            f"= dRent={r['implied_real_rent_g_mean_pct_yr']:+5.2f}% + d(P/R)={r['pr_multiple_exp_mean_pct_yr']:+5.2f}% "
            f"| Mort/GDP={r['mort_gdp_median_pct']:5.1f}% | P/R={r['pr_multiple_median']:5.1f}x"
        )
    print("\n--- Fiat Sub-Eras ---")
    for r in res_decomp["fiat_suberas"]:
        print(
            f"  {r['era']:40s} | dHP={r['real_hp_g_decomp_mean_pct_yr']:+5.2f}% "
            f"= dRent={r['implied_real_rent_g_mean_pct_yr']:+5.2f}% + d(P/R)={r['pr_multiple_exp_mean_pct_yr']:+5.2f}% "
            f"| Mort/GDP={r['mort_gdp_median_pct']:5.1f}% | P/R={r['pr_multiple_median']:5.1f}x"
        )

    print("\n--- 5-Year 2WFE Specificity Horse Race (Standardized 1-SD Betas) ---")
    for outc in ["real_hp_5y", "real_rent_5y", "pr_mult_5y", "hp_wage_5y"]:
        c = res_twfe["spec_B_5yr_real_log_growth_standardized"][outc]["coefs"]
        r2w = res_twfe["spec_B_5yr_real_log_growth_standardized"][outc]["r2_within"]
        print(
            f"  {outc:14s} (R2w={r2w:.3f}) | "
            f"Mort={c['real_mort_5y']['beta']:+5.2f}(p={c['real_mort_5y']['p_val_t_G1']:.4f}) | "
            f"Bus={c['real_bus_5y']['beta']:+5.2f}(p={c['real_bus_5y']['p_val_t_G1']:.4f}) | "
            f"dRealLT={c['d5_real_ltrate']['beta']:+5.2f}(p={c['d5_real_ltrate']['p_val_t_G1']:.4f}) | "
            f"Pop={c['pop_5y']['beta']:+5.2f}(p={c['pop_5y']['p_val_t_G1']:.4f})"
        )

    print("\n--- Causal LP-IV (-100 bps Easing Shock, All Peacetime, h=3) ---")
    for row in res_lpiv["all_peacetime_h2_to_h4"]:
        if row["horizon"] == 3:
            print(
                f"  {row['label']:28s} | F={row['first_stage_F']:5.1f} | "
                f"2SLS={row['beta_easing_100bp']} (p={row['p_2sls_t_G1']}) | AR p={row['ar_reduced_form_p']:.4f}"
            )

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

    summary = _clean_json({
        "module": "02_jst_150yr_housing_cantillon_vs_scarcity",
        "decomposition": res_decomp,
        "twfe_specificity_horserace": res_twfe,
        "causal_lp_iv": res_lpiv,
    })
    (OUT_DIR / "module02_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"\n=== Module 02 complete -> {OUT_DIR / 'module02_summary.json'} ===")


if __name__ == "__main__":
    main()
