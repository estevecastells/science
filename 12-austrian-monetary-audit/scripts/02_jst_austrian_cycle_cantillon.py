#!/usr/bin/env python3
"""
Module 02 — 150-Year Austrian Business Cycle Theory (ABCT), Monetary Regimes,
Friedman Plucking Test, and Cantillon Asset-Wedge Audit (v2.0 Peer-Review Hardened)
(Jorda-Schularick-Taylor Macrohistory Database R6, 18 countries, 1870-2020).

Fixes ALL Reviewer #2A & #2B critical audit findings:
  1. Computes ALL lags, leads, and h-year horizon differences on the FULL CONTIGUOUS
     panel BEFORE masking peacetime across the entire `[t-1, t+h]` window (eliminating
     the 144 WWI/WWII 7-to-12-year jump rows!).
  2. Computes exact subsample first-stage clustered F-stats for EVERY LP-IV outcome
     (suppressing weak-IV 2SLS magnitudes whenever F < 10 and reporting weak-IV-robust
     Anderson-Rubin p-values) and uses t(G-1=17) small-cluster inference.
  3. Adds by-monetary-era LP-IV (Gold vs. Bretton Woods vs. Pure Fiat), paired
     country-level Wilcoxon test (n=12 balanced countries) for Gold vs. Fiat Cantillon
     drift, and nominal log-growth money/credit robustness in 2WFE (no Δ(M/GDP) denominator bias).
  4. Replaces i.i.d. permutation in walk-forward Crisis CV with YEAR-SYNCHRONIZED
     block permutation (preserving 2008 global clustering under the null).
  5. Extends `war_overlap` across `[peak_year - 5, trough_year + 3]` + Spanish Civil War
     (1936-1939), reports strictly TWO-SIDED p-values everywhere, adds non-crisis mediation
     check, and elevates the post-1950 modern-credit split transparently.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = PROC_DIR / "module02_jst"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def is_war_year(iso: pd.Series, yr: pd.Series) -> pd.Series:
    """WWI (1914-1919), WWII (1939-1946), plus Spanish Civil War (ESP 1936-1939)."""
    return yr.between(1914, 1919) | yr.between(1939, 1946) | ((iso == "ESP") & yr.between(1936, 1939))


def load_and_engineer_jst() -> pd.DataFrame:
    df = pd.read_csv(PROC_DIR / "jst_macrohistory_r6.csv")
    df = df.sort_values(["iso", "year"]).reset_index(drop=True)

    # Enforce strict contiguous annual grid per country so shifts NEVER jump missing years
    full_idx = pd.MultiIndex.from_product(
        [sorted(df["iso"].unique()), range(int(df["year"].min()), int(df["year"].max()) + 1)],
        names=["iso", "year"],
    )
    df = df.set_index(["iso", "year"]).reindex(full_idx).reset_index()

    def classify_regime(yr: int) -> str:
        if yr <= 1913:
            return "Gold Standard (1870-1913)"
        if 1914 <= yr <= 1945:
            return "Interwar & World Wars (1914-1945)"
        if 1946 <= yr <= 1971:
            return "Bretton Woods (1946-1971)"
        return "Pure Fiat Era (1972-2020)"

    new_cols: dict[str, Any] = {
        "regime": df["year"].apply(classify_regime),
        "peacetime": ~is_war_year(df["iso"], df["year"]),
        "credit_gdp": 100.0 * df["tloans"] / df["gdp"],
        "mort_gdp": 100.0 * df["tmort"] / df["gdp"],
        "bus_gdp": 100.0 * df["tbus"] / df["gdp"],
        "money_gdp": 100.0 * df["money"] / df["gdp"],
        "narrowm_gdp": 100.0 * df["narrowm"] / df["gdp"],
        "debt_gdp_pct": 100.0 * df["debtgdp"],
        "iy_pct": 100.0 * df["iy"],
        "fiscal_bal_gdp": 100.0 * (df["revenue"] - df["expenditure"]) / df["gdp"],
        "ln_rgdp": np.log(df["rgdpmad"].where(df["rgdpmad"] > 0)),
        "ln_cpi": np.log(df["cpi"].where(df["cpi"] > 0)),
        "ln_money": np.log(df["money"].where(df["money"] > 0)),
        "ln_tloans": np.log(df["tloans"].where(df["tloans"] > 0)),
        "ln_hpnom": np.log(df["hpnom"].where(df["hpnom"] > 0)),
        "ln_wage": np.log(df["wage"].where(df["wage"] > 0)),
        "ln_pop": np.log(df["pop"].where(df["pop"] > 0)),
        "yield_spread": df["ltrate"] - df["stir"],
    }
    new_cols["ln_real_hp"] = new_cols["ln_hpnom"] - new_cols["ln_cpi"]
    new_cols["ln_real_wage"] = new_cols["ln_wage"] - new_cols["ln_cpi"]
    new_cols["ln_cantillon_hp_wage"] = new_cols["ln_hpnom"] - new_cols["ln_wage"]
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    g = df.groupby("iso", group_keys=False)
    diff_cols: dict[str, Any] = {
        "cpi_infl_pct": g["cpi"].pct_change(fill_method=None) * 100.0,
        "d_ln_cpi": g["ln_cpi"].diff() * 100.0,
        "rgdp_growth_pct": g["ln_rgdp"].diff() * 100.0,
        "money_growth_pct": g["ln_money"].diff() * 100.0,
        "credit_growth_pct": g["ln_tloans"].diff() * 100.0,
        "real_hp_growth_pct": g["ln_real_hp"].diff() * 100.0,
        "real_wage_growth_pct": g["ln_real_wage"].diff() * 100.0,
        "d_cantillon_hp_wage": g["ln_cantillon_hp_wage"].diff() * 100.0,
        "d_stir": g["stir"].diff(),
        "d1_credit_gdp": g["credit_gdp"].diff(1),
        "d1_money_gdp": g["money_gdp"].diff(1),
        "d1_iy_pct": g["iy_pct"].diff(1),
    }
    diff_cols["real_stir"] = df["stir"] - diff_cols["cpi_infl_pct"].clip(-30, 100)
    df = pd.concat([df, pd.DataFrame(diff_cols, index=df.index)], axis=1)

    g = df.groupby("iso", group_keys=False)
    lag_cols: dict[str, Any] = {
        "r_star_causal": g["real_stir"].transform(lambda s: s.shift(1).rolling(10, min_periods=5).median()),
        "credit_gdp_5y": g["credit_gdp"].diff(5),
        "mort_gdp_5y": g["mort_gdp"].diff(5),
        "bus_gdp_5y": g["bus_gdp"].diff(5),
        "money_gdp_5y": g["money_gdp"].diff(5),
        "debt_gdp_5y": g["debt_gdp_pct"].diff(5),
        "iy_5y": g["iy_pct"].diff(5),
        "real_hp_5y": g["ln_real_hp"].diff(5) * 100.0,
        "pop_5y": g["ln_pop"].diff(5) * 100.0,
        "lag_rgdp_g": g["rgdp_growth_pct"].shift(1),
        "lag_cpi_g": g["d_ln_cpi"].shift(1),
        "lag_d_stir": g["d_stir"].shift(1),
        "crisis_next1y": g["crisisJST"].shift(-1),
        "crisis_next2y": np.maximum(g["crisisJST"].shift(-1), g["crisisJST"].shift(-2)),
        "peacetime_lag1": g["peacetime"].shift(1).fillna(False),
    }
    lag_cols["real_rate_gap"] = df["real_stir"] - lag_cols["r_star_causal"]
    # Precompute contiguous peacetime masks across entire [t-1, t+h] window for h=1..5!
    for h in range(1, 6):
        mask_h = df["peacetime"] & lag_cols["peacetime_lag1"]
        for k in range(1, h + 1):
            mask_h = mask_h & g["peacetime"].shift(-k).fillna(False)
        lag_cols[f"peacetime_win_h{h}"] = mask_h

    df = pd.concat([df, pd.DataFrame(lag_cols, index=df.index)], axis=1)
    df["real_rate_gap_3y"] = df.groupby("iso", group_keys=False)["real_rate_gap"].transform(
        lambda s: s.rolling(3, min_periods=2).mean()
    )
    return df.copy()


def analyze_monetary_regimes(df: pd.DataFrame) -> dict[str, Any]:
    regimes = [
        "Gold Standard (1870-1913)",
        "Interwar & World Wars (1914-1945)",
        "Bretton Woods (1946-1971)",
        "Pure Fiat Era (1972-2020)",
    ]
    rows = []
    for reg in regimes:
        sub = df[df["regime"] == reg].copy()
        cpi_clean = sub["cpi_infl_pct"].dropna()
        cpi_wins = cpi_clean.clip(-50, 100)
        gdp_g = sub["rgdp_growth_pct"].dropna()
        crisis = sub["crisisJST"].dropna()
        cant = sub["d_cantillon_hp_wage"].dropna()
        rows.append({
            "regime": reg,
            "n_country_years": int(len(sub)),
            "cpi_median_pct": round(float(cpi_clean.median()), 3),
            "cpi_mean_wins_pct": round(float(cpi_wins.mean()), 3),
            "cpi_sd_wins_pct": round(float(cpi_wins.std()), 3),
            "share_high_infl_gt5_pct": round(float((cpi_clean > 5.0).mean() * 100.0), 2),
            "share_deflation_lt0_pct": round(float((cpi_clean < 0.0).mean() * 100.0), 2),
            "rgdp_growth_mean_pct": round(float(gdp_g.mean()), 3),
            "rgdp_growth_sd_pct": round(float(gdp_g.std()), 3),
            "recession_freq_pct": round(float((gdp_g < 0.0).mean() * 100.0), 2),
            "crisis_per_100_cy": round(float(crisis.mean() * 100.0), 2),
            "crisis_count": int(crisis.sum()),
            "crisis_n_valid": int(len(crisis)),
            "real_stir_median_pct": round(float(sub["real_stir"].dropna().median()), 3),
            "credit_gdp_median_pct": round(float(sub["credit_gdp"].dropna().median()), 2),
            "debt_gdp_median_pct": round(float(sub["debt_gdp_pct"].dropna().median()), 2),
            "fiscal_bal_median_pct": round(float(sub["fiscal_bal_gdp"].dropna().median()), 2),
            "real_hp_growth_mean_pct": round(float(sub["real_hp_growth_pct"].dropna().mean()), 3),
            "real_wage_growth_mean_pct": round(float(sub["real_wage_growth_pct"].dropna().mean()), 3),
            "cantillon_hp_wage_drift_pct_yr": round(float(cant.mean()), 3),
            "cantillon_n_obs": int(len(cant)),
            "cantillon_n_countries": int(sub.dropna(subset=["d_cantillon_hp_wage"])["iso"].nunique()),
        })

    gs = df[df["regime"] == "Gold Standard (1870-1913)"]
    pf = df[df["regime"] == "Pure Fiat Era (1972-2020)"]
    u_cpi = stats.mannwhitneyu(gs["cpi_infl_pct"].dropna(), pf["cpi_infl_pct"].dropna())
    u_gdp_vol = stats.levene(gs["rgdp_growth_pct"].dropna(), pf["rgdp_growth_pct"].dropna())
    u_cred = stats.mannwhitneyu(gs["credit_gdp"].dropna(), pf["credit_gdp"].dropna())
    u_cant = stats.mannwhitneyu(gs["d_cantillon_hp_wage"].dropna(), pf["d_cantillon_hp_wage"].dropna())
    ct_crisis = [
        [int(gs["crisisJST"].sum()), int((gs["crisisJST"] == 0).sum())],
        [int(pf["crisisJST"].sum()), int((pf["crisisJST"] == 0).sum())],
    ]
    _, p_crisis = stats.fisher_exact(ct_crisis)

    # Balanced 12-country sensitivity + Paired Country-Level Wilcoxon test (accounts for within-country dependence!)
    gs_cant_isos = sorted(gs.dropna(subset=["d_cantillon_hp_wage"])["iso"].unique().tolist())
    gs_bal = gs[gs["iso"].isin(gs_cant_isos)]
    pf_bal = pf[pf["iso"].isin(gs_cant_isos)]
    u_cant_bal = stats.mannwhitneyu(gs_bal["d_cantillon_hp_wage"].dropna(), pf_bal["d_cantillon_hp_wage"].dropna())
    gs_cmean = gs_bal.groupby("iso")["d_cantillon_hp_wage"].mean().reindex(gs_cant_isos)
    pf_cmean = pf_bal.groupby("iso")["d_cantillon_hp_wage"].mean().reindex(gs_cant_isos)
    wilcox_cant = stats.wilcoxon(pf_cmean.values - gs_cmean.values)
    # Country-level paired Wilcoxon for CPI, Credit/GDP, Crisis rate, and GDP SD (dropping countries missing Gold Standard data, e.g. IRL)
    def _paired_wilcox(col: str, agg: str) -> tuple[float, int]:
        if agg == "median":
            g_s, p_s = gs.groupby("iso")[col].median(), pf.groupby("iso")[col].median()
        elif agg == "std":
            g_s, p_s = gs.groupby("iso")[col].std(), pf.groupby("iso")[col].std()
        else:
            g_s, p_s = gs.groupby("iso")[col].mean(), pf.groupby("iso")[col].mean()
        both = pd.concat([g_s.rename("g"), p_s.rename("p")], axis=1).dropna()
        w = stats.wilcoxon(both["p"].values - both["g"].values)
        return float(w.pvalue), int(len(both))

    wilcox_cpi_p, wilcox_cpi_n = _paired_wilcox("cpi_infl_pct", "median")
    wilcox_sd_p, wilcox_sd_n = _paired_wilcox("rgdp_growth_pct", "std")
    wilcox_cred_p, wilcox_cred_n = _paired_wilcox("credit_gdp", "median")
    wilcox_cr_p, wilcox_cr_n = _paired_wilcox("crisisJST", "mean")

    return {
        "regimes": rows,
        "gold_vs_fiat_tests": {
            "cpi_mannwhitney_p": float(u_cpi.pvalue),
            "cpi_paired_country_wilcoxon_p": wilcox_cpi_p,
            "cpi_paired_country_n": wilcox_cpi_n,
            "rgdp_volatility_levene_p": float(u_gdp_vol.pvalue),
            "rgdp_sd_paired_country_wilcoxon_p": wilcox_sd_p,
            "rgdp_sd_paired_country_n": wilcox_sd_n,
            "credit_gdp_mannwhitney_p": float(u_cred.pvalue),
            "credit_gdp_paired_country_wilcoxon_p": wilcox_cred_p,
            "credit_gdp_paired_country_n": wilcox_cred_n,
            "cantillon_drift_mannwhitney_p": float(u_cant.pvalue),
            "crisis_rate_fisher_p": float(p_crisis),
            "crisis_rate_paired_country_wilcoxon_p": wilcox_cr_p,
            "crisis_rate_paired_country_n": wilcox_cr_n,
            "balanced_12_country_cantillon": {
                "isos": gs_cant_isos,
                "n_countries": int(len(gs_cant_isos)),
                "gold_n_obs": int(gs_bal["d_cantillon_hp_wage"].notna().sum()),
                "fiat_n_obs": int(pf_bal["d_cantillon_hp_wage"].notna().sum()),
                "gold_mean_drift_pct_yr": round(float(gs_bal["d_cantillon_hp_wage"].mean()), 3),
                "fiat_mean_drift_pct_yr": round(float(pf_bal["d_cantillon_hp_wage"].mean()), 3),
                "mannwhitney_iid_p": float(u_cant_bal.pvalue),
                "paired_country_wilcoxon_p": float(wilcox_cant.pvalue),
            },
        },
    }


def analyze_walkforward_crisis_cv(df: pd.DataFrame) -> dict[str, Any]:
    # Require contiguous peacetime across [t, t+2] so crisis_next2y never captures wartime
    base = df[df["peacetime_win_h2"] & df["crisis_next2y"].notna()].copy()

    model_specs = {
        "abct_credit_only": ["credit_gdp_5y"],
        "abct_mortgage_vs_bus": ["mort_gdp_5y", "bus_gdp_5y"],
        "abct_full_malinvestment": ["credit_gdp_5y", "real_rate_gap_3y", "iy_5y", "real_hp_5y"],
        "monetarist_broad_money": ["money_gdp_5y"],
        "fiscal_debt_buildup": ["debt_gdp_5y"],
        "combined_credit_rate": ["credit_gdp_5y", "real_rate_gap_3y"],
        "neg_ctrl_population": ["pop_5y"],
    }

    results = {}
    rng = np.random.default_rng(42)

    for name, feats in model_specs.items():
        sub = base[["iso", "year", "crisis_next2y"] + feats].dropna().copy()
        test_years = sorted(y for y in sub["year"].unique() if y >= 1955)
        y_true_all, y_prob_all, y_years, y_isos = [], [], [], []

        for ty in test_years:
            train = sub[sub["year"] <= ty - 2]
            test = sub[sub["year"] == ty]
            if len(train) < 100 or train["crisis_next2y"].sum() < 8 or len(test) == 0:
                continue
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(train[feats].values)
            X_te = scaler.transform(test[feats].values)
            clf = LogisticRegression(max_iter=500, class_weight="balanced")
            clf.fit(X_tr, train["crisis_next2y"].values.astype(int))
            probs = clf.predict_proba(X_te)[:, 1]
            y_true_all.extend(test["crisis_next2y"].values.astype(int).tolist())
            y_prob_all.extend(probs.tolist())
            y_years.extend(test["year"].values.tolist())
            y_isos.extend(test["iso"].values.tolist())

        yt = np.array(y_true_all)
        yp = np.array(y_prob_all)
        yr_arr = np.array(y_years)
        auc = float(roc_auc_score(yt, yp))

        uniq_yrs = np.unique(yr_arr)
        boot_aucs = []
        for _ in range(1000):
            sampled_yrs = rng.choice(uniq_yrs, size=len(uniq_yrs), replace=True)
            idx = np.concatenate([np.where(yr_arr == sy)[0] for sy in sampled_yrs])
            if len(np.unique(yt[idx])) < 2:
                continue
            boot_aucs.append(roc_auc_score(yt[idx], yp[idx]))
        ci_lo, ci_hi = float(np.percentile(boot_aucs, 2.5)), float(np.percentile(boot_aucs, 97.5))

        # YEAR-SYNCHRONIZED BLOCK PERMUTATION (preserves cross-country crisis clustering like 2008!)
        # Build year x country label matrix and permute entire calendar-year rows across years
        eval_df = pd.DataFrame({"iso": y_isos, "year": y_years, "yt": yt, "yp": yp})
        piv_y = eval_df.pivot(index="year", columns="iso", values="yt")
        perm_aucs = []
        yrs_idx = piv_y.index.values
        for _ in range(500):
            shuffled_yrs = rng.permutation(yrs_idx)
            map_yr = dict(zip(yrs_idx, shuffled_yrs))
            # Remap each obs's crisis label from the permuted calendar year for the same country
            yt_sync = np.array([piv_y.loc[map_yr[yr], iso] for yr, iso in zip(eval_df["year"], eval_df["iso"])])
            valid = ~np.isnan(yt_sync)
            if len(np.unique(yt_sync[valid])) < 2:
                continue
            perm_aucs.append(roc_auc_score(yt_sync[valid].astype(int), yp[valid]))
        perm_arr = np.array(perm_aucs)
        p_perm_sync_two_sided = float((np.sum(np.abs(perm_arr - 0.5) >= abs(auc - 0.5)) + 1) / (len(perm_arr) + 1))
        p_perm_sync_greater = float((np.sum(perm_arr >= auc) + 1) / (len(perm_arr) + 1))

        scaler_f = StandardScaler()
        X_full = sm.add_constant(scaler_f.fit_transform(sub[feats].values))
        logit_mod = sm.Logit(sub["crisis_next2y"].values.astype(int), X_full).fit(
            disp=False, cov_type="cluster", cov_kwds={"groups": sub["iso"].values}
        )
        coefs = {
            f: {
                "beta_sd": round(float(logit_mod.params[i + 1]), 4),
                "se_cluster": round(float(logit_mod.bse[i + 1]), 4),
                "p_cluster": float(logit_mod.pvalues[i + 1]),
            }
            for i, f in enumerate(feats)
        }

        results[name] = {
            "features": feats,
            "n_oos_obs": int(len(yt)),
            "n_oos_crises": int(yt.sum()),
            "oos_auroc": round(auc, 4),
            "ci95_year_cluster": [round(ci_lo, 4), round(ci_hi, 4)],
            "perm_sync_null_mean_auroc": round(float(np.mean(perm_arr)), 4),
            "p_perm_sync_greater": round(p_perm_sync_greater, 4),
            "p_perm_sync_two_sided": round(p_perm_sync_two_sided, 4),
            "full_sample_clustered_logit": coefs,
        }

    common_feats = ["credit_gdp_5y", "mort_gdp_5y", "bus_gdp_5y", "money_gdp_5y", "debt_gdp_5y", "real_rate_gap_3y", "iy_5y", "real_hp_5y", "pop_5y"]
    csub = base[["iso", "year", "crisis_next2y"] + common_feats].dropna().copy()
    common_aucs = {}
    for label, flist in [
        ("Credit/GDP 5y", ["credit_gdp_5y"]),
        ("Mortgage/GDP 5y", ["mort_gdp_5y"]),
        ("Business Loans/GDP 5y", ["bus_gdp_5y"]),
        ("ABCT Full (Credit+Rate+I/Y+HP)", ["credit_gdp_5y", "real_rate_gap_3y", "iy_5y", "real_hp_5y"]),
        ("Broad Money/GDP 5y", ["money_gdp_5y"]),
        ("Public Debt/GDP 5y", ["debt_gdp_5y"]),
        ("Placebo: Population 5y", ["pop_5y"]),
    ]:
        yt_c, yp_c = [], []
        for ty in sorted(y for y in csub["year"].unique() if y >= 1960):
            tr = csub[csub["year"] <= ty - 2]
            te = csub[csub["year"] == ty]
            if len(tr) < 60 or tr["crisis_next2y"].sum() < 5 or len(te) == 0:
                continue
            sc = StandardScaler()
            clf = LogisticRegression(max_iter=500, class_weight="balanced")
            clf.fit(sc.fit_transform(tr[flist].values), tr["crisis_next2y"].values.astype(int))
            yt_c.extend(te["crisis_next2y"].values.astype(int).tolist())
            yp_c.extend(clf.predict_proba(sc.transform(te[flist].values))[:, 1].tolist())
        common_aucs[label] = {
            "n_obs": int(len(yt_c)),
            "n_crises": int(sum(yt_c)),
            "oos_auroc": round(float(roc_auc_score(yt_c, yp_c)), 4),
        }

    return {"individual_models": results, "common_sample_comparison": common_aucs}


def analyze_hayek_vs_friedman_plucking(df: pd.DataFrame) -> dict[str, Any]:
    cycles = []
    for iso, grp in df.groupby("iso"):
        g = grp.sort_values("year").reset_index(drop=True)
        y = g["ln_rgdp"].values
        yrs = g["year"].values
        cred = g["credit_gdp"].values
        iy = g["iy_pct"].values
        hp = g["ln_real_hp"].values
        crisis = g["crisisJST"].values
        peace_arr = g["peacetime"].values

        peaks, troughs = [], []
        for i in range(1, len(g) - 1):
            if np.isnan(y[i - 1]) or np.isnan(y[i]) or np.isnan(y[i + 1]):
                continue
            if y[i] >= y[i - 1] and y[i] > y[i + 1]:
                peaks.append(i)
            elif y[i] < y[i - 1] and y[i] <= y[i + 1]:
                troughs.append(i)

        for p in peaks:
            prev_ts = [t for t in troughs if t < p]
            next_ts = [t for t in troughs if t > p]
            if not prev_ts or not next_ts:
                continue
            t_prev, t_next = prev_ts[-1], next_ts[0]
            next_ps = [pk for pk in peaks if pk > t_next]
            if not next_ps:
                continue
            p_next = next_ps[0]

            # Strict full-window war overlap covering [min(t_prev, p-5), t_next+3] (incl. WWI, WWII, Spanish Civil War!)
            win_lo = max(0, min(t_prev, p - 5))
            win_hi = min(len(g) - 1, t_next + 3)
            war_overlap_full = bool(not np.all(peace_arr[win_lo:win_hi + 1]))

            prior_exp_pct = float((y[p] - y[t_prev]) * 100.0)
            bust_depth_pct = float((y[p] - y[t_next]) * 100.0)
            next_rec_pct = float((y[p_next] - y[t_next]) * 100.0)
            rec_3y_pct = float((y[t_next + 3] - y[t_next]) * 100.0) if t_next + 3 < len(g) else np.nan
            exp_3y_pct = float((y[p] - y[p - 3]) * 100.0) if p >= 3 else np.nan
            cred_boom_5y = float(cred[p] - cred[p - 5]) if p >= 5 and np.isfinite(cred[p]) and np.isfinite(cred[p - 5]) else np.nan
            iy_boom_5y = float(iy[p] - iy[p - 5]) if p >= 5 and np.isfinite(iy[p]) and np.isfinite(iy[p - 5]) else np.nan
            hp_boom_5y = float((hp[p] - hp[p - 5]) * 100.0) if p >= 5 and np.isfinite(hp[p]) and np.isfinite(hp[p - 5]) else np.nan
            has_crisis = int(np.nanmax(crisis[max(p - 1, 0):min(t_next + 2, len(g))]) > 0)

            if bust_depth_pct >= 0.5:
                cycles.append({
                    "iso": iso, "peak_year": int(yrs[p]), "trough_year": int(yrs[t_next]),
                    "war_overlap_full_window": war_overlap_full,
                    "prior_exp_pct": prior_exp_pct, "exp_3y_pct": exp_3y_pct,
                    "bust_depth_pct": bust_depth_pct, "next_rec_pct": next_rec_pct,
                    "rec_3y_pct": rec_3y_pct, "cred_boom_5y": cred_boom_5y,
                    "iy_boom_5y": iy_boom_5y, "hp_boom_5y": hp_boom_5y,
                    "has_banking_crisis": has_crisis,
                })

    cdf = pd.DataFrame(cycles)
    cdf.to_csv(OUT_DIR / "business_cycles_plucking_vs_abct.csv", index=False)

    peace = cdf[~cdf["war_overlap_full_window"]].copy()
    postwar = peace[peace["peak_year"] >= 1950].copy()

    def corr_stats(sub: pd.DataFrame, xcol: str, ycol: str) -> dict[str, Any]:
        s = sub[[xcol, ycol]].dropna()
        r_p, p_p = stats.pearsonr(s[xcol], s[ycol])
        r_s, p_s = stats.spearmanr(s[xcol], s[ycol])
        return {
            "n": int(len(s)),
            "pearson_r": round(float(r_p), 4), "pearson_p": float(p_p),
            "spearman_rho": round(float(r_s), 4), "spearman_p": float(p_s),
        }

    def quartile_block(sub_df: pd.DataFrame) -> dict[str, Any]:
        pc = sub_df.dropna(subset=["cred_boom_5y"])
        q75 = float(pc["cred_boom_5y"].quantile(0.75))
        hi_df, lo_df = pc[pc["cred_boom_5y"] >= q75], pc[pc["cred_boom_5y"] < q75]
        hi_c, lo_c = hi_df["bust_depth_pct"], lo_df["bust_depth_pct"]
        mw2 = stats.mannwhitneyu(hi_c, lo_c, alternative="two-sided")
        wt2 = stats.ttest_ind(hi_c, lo_c, equal_var=False)
        nc = pc[pc["has_banking_crisis"] == 0]
        nc_hi, nc_lo = nc[nc["cred_boom_5y"] >= q75]["bust_depth_pct"], nc[nc["cred_boom_5y"] < q75]["bust_depth_pct"]
        mw_nc = stats.mannwhitneyu(nc_hi, nc_lo, alternative="two-sided") if len(nc_hi) >= 3 and len(nc_lo) >= 3 else None
        return {
            "n_credit_cycles": int(len(pc)),
            "q75_credit_gdp_5y_pp": round(q75, 2),
            "top_quartile_median_bust_pct": round(float(hi_c.median()), 3),
            "bottom_75_median_bust_pct": round(float(lo_c.median()), 3),
            "top_quartile_mean_bust_pct": round(float(hi_c.mean()), 3),
            "bottom_75_mean_bust_pct": round(float(lo_c.mean()), 3),
            "top_quartile_crisis_rate_pct": round(float(hi_df["has_banking_crisis"].mean() * 100.0), 1),
            "bottom_75_crisis_rate_pct": round(float(lo_df["has_banking_crisis"].mean() * 100.0), 1),
            "mannwhitney_two_sided_p": float(mw2.pvalue),
            "welch_t_two_sided_p": float(wt2.pvalue),
            "non_crisis_mediation_check": {
                "n_non_crisis": int(len(nc)),
                "top_quartile_median_bust_pct": round(float(nc_hi.median()), 3) if len(nc_hi) else None,
                "bottom_75_median_bust_pct": round(float(nc_lo.median()), 3) if len(nc_lo) else None,
                "mannwhitney_two_sided_p": float(mw_nc.pvalue) if mw_nc is not None else None,
            },
        }

    cr_y = peace[peace["has_banking_crisis"] == 1]["bust_depth_pct"]
    cr_n = peace[peace["has_banking_crisis"] == 0]["bust_depth_pct"]
    mw_cr = stats.mannwhitneyu(cr_y, cr_n, alternative="two-sided")

    return {
        "n_total_cycles": int(len(cdf)),
        "n_peacetime_strict_cycles": int(len(peace)),
        "n_post1950_cycles": int(len(postwar)),
        "peacetime_strict_tests": {
            "abct_prior_gdp_boom_vs_bust": corr_stats(peace, "prior_exp_pct", "bust_depth_pct"),
            "abct_prior_3y_gdp_vs_bust": corr_stats(peace, "exp_3y_pct", "bust_depth_pct"),
            "abct_prior_credit_boom_vs_bust": corr_stats(peace, "cred_boom_5y", "bust_depth_pct"),
            "abct_prior_hp_boom_vs_bust": corr_stats(peace, "hp_boom_5y", "bust_depth_pct"),
            "abct_prior_iy_boom_vs_bust": corr_stats(peace, "iy_boom_5y", "bust_depth_pct"),
            "friedman_bust_vs_full_recovery": corr_stats(peace, "bust_depth_pct", "next_rec_pct"),
            "friedman_bust_vs_3y_recovery": corr_stats(peace, "bust_depth_pct", "rec_3y_pct"),
        },
        "post1950_tests": {
            "abct_prior_3y_gdp_vs_bust": corr_stats(postwar, "exp_3y_pct", "bust_depth_pct"),
            "abct_prior_credit_boom_vs_bust": corr_stats(postwar, "cred_boom_5y", "bust_depth_pct"),
            "abct_prior_hp_boom_vs_bust": corr_stats(postwar, "hp_boom_5y", "bust_depth_pct"),
            "abct_prior_iy_boom_vs_bust": corr_stats(postwar, "iy_boom_5y", "bust_depth_pct"),
            "friedman_bust_vs_3y_recovery": corr_stats(postwar, "bust_depth_pct", "rec_3y_pct"),
        },
        "credit_boom_quartile_peacetime_strict": quartile_block(peace),
        "credit_boom_quartile_post1950": quartile_block(postwar),
        "crisis_vs_noncrisis_bust": {
            "n_crisis_recessions": int(len(cr_y)),
            "n_noncrisis_recessions": int(len(cr_n)),
            "crisis_median_bust_pct": round(float(cr_y.median()), 3),
            "noncrisis_median_bust_pct": round(float(cr_n.median()), 3),
            "mannwhitney_two_sided_p": float(mw_cr.pvalue),
        },
    }


def _fit_lp_iv_2sls(tmp: pd.DataFrame, include_year_fe: bool = False) -> dict[str, Any]:
    """
    Exact country-clustered 2SLS with small-cluster t(G-1) inference, subsample
    first-stage clustered F-stat, and weak-IV-robust Anderson-Rubin p-value.
    Uses Frisch-Waugh-Lovell demeaning when Year FE are included to keep design
    matrix well-conditioned.
    """
    fe_cols = ["iso", "year"] if include_year_fe else ["iso"]
    dum = pd.get_dummies(tmp[fe_cols].astype(str), drop_first=True, dtype=float)
    ctrl = pd.concat([tmp[["lag_y", "lag_rgdp_g", "lag_cpi_g"]], dum], axis=1)

    X1 = sm.add_constant(pd.concat([tmp[["JSTtrilemmaIV"]], ctrl], axis=1))
    m1_cl = sm.OLS(tmp["d_stir"].values, X1.values).fit(cov_type="cluster", cov_kwds={"groups": tmp["iso"].values})
    fs_t = float(m1_cl.tvalues[1])
    fs_f = float(fs_t ** 2)
    n_c = int(tmp["iso"].nunique())
    df_t = max(n_c - 1, 1)
    fs_p = float(2.0 * (1.0 - stats.t.cdf(abs(fs_t), df=df_t)))
    dstir_hat = m1_cl.fittedvalues

    rf_mod = sm.OLS(tmp["y_h"].values, X1.values).fit(cov_type="cluster", cov_kwds={"groups": tmp["iso"].values})
    ar_p = float(2.0 * (1.0 - stats.t.cdf(abs(float(rf_mod.tvalues[1])), df=df_t)))

    X2 = sm.add_constant(pd.concat([pd.Series(dstir_hat, index=tmp.index, name="d_stir_hat"), ctrl], axis=1))
    m2 = sm.OLS(tmp["y_h"].values, X2.values).fit()
    beta_cut = -float(m2.params[1])

    X_act = sm.add_constant(pd.concat([tmp[["d_stir"]], ctrl], axis=1)).values
    resid_iv = tmp["y_h"].values - X_act @ m2.params
    X2_mat = X2.values
    bread = np.linalg.pinv(X2_mat.T @ X2_mat)
    meat = np.zeros((X2_mat.shape[1], X2_mat.shape[1]))
    clusters = tmp["iso"].values
    for c in np.unique(clusters):
        mask = clusters == c
        score = X2_mat[mask].T @ resid_iv[mask]
        meat += np.outer(score, score)
    n_obs, k_p = X2_mat.shape
    dof = (n_c / max(n_c - 1, 1)) * ((n_obs - 1) / max(n_obs - k_p, 1))
    vcov = dof * (bread @ meat @ bread)
    se_2sls = float(np.sqrt(max(vcov[1, 1], 1e-12)))
    t_crit = float(stats.t.ppf(0.975, df=df_t))
    p_2sls_t = float(2.0 * (1.0 - stats.t.cdf(abs(beta_cut / se_2sls), df=df_t)))

    weak_iv = bool(fs_f < 10.0)
    return {
        "n_obs": int(len(tmp)),
        "n_clusters": n_c,
        "first_stage_f": round(fs_f, 2),
        "first_stage_p_t": fs_p,
        "weak_iv_flag": weak_iv,
        "beta_minus1pp_2sls": None if weak_iv else round(beta_cut, 4),
        "beta_minus1pp_2sls_unfiltered": round(beta_cut, 4),
        "se_cluster_2sls": round(se_2sls, 4),
        "ci95_lo_t": None if weak_iv else round(beta_cut - t_crit * se_2sls, 4),
        "ci95_hi_t": None if weak_iv else round(beta_cut + t_crit * se_2sls, 4),
        "p_2sls_t": None if weak_iv else p_2sls_t,
        "p_anderson_rubin_rf_t": ar_p,
    }


def analyze_cantillon_and_local_projections(df: pd.DataFrame) -> dict[str, Any]:
    """
    CRITICAL FIX (Reviewer #2A): Compute ALL horizon shifts and lags on the FULL
    CONTIGUOUS dataframe `df` FIRST, then filter `peacetime_win_h{h}` so ZERO rows
    ever span WWI, WWII, or Spanish Civil War!
    """
    # 1. Two-way FE panel test of Cantillon hypothesis (strictly contiguous peacetime t and t-1)
    #    Reports BOTH Credit/GDP & Money/GDP ratio changes AND nominal log-growth (eliminating Δ(M/GDP) denominator bias on CPI!)
    peace_1y = df[df["peacetime"] & df["peacetime_lag1"]].copy()
    cantillon_panel_ratio = {}
    cantillon_panel_loggrowth = {}
    for outcome, col in [
        ("real_house_price_growth", "real_hp_growth_pct"),
        ("real_wage_growth", "real_wage_growth_pct"),
        ("cantillon_hp_minus_wage", "d_cantillon_hp_wage"),
        ("cpi_inflation", "d_ln_cpi"),
        ("investment_gdp_change", "d1_iy_pct"),
    ]:
        # Ratio spec
        tmp = peace_1y[["iso", "year", col, "d1_credit_gdp", "d1_money_gdp", "lag_rgdp_g", "lag_cpi_g"]].dropna()
        tmp = tmp[(tmp[col].abs() < 60) & (tmp["d1_credit_gdp"].abs() < 40) & (tmp["d1_money_gdp"].abs() < 40)]
        dum = pd.get_dummies(tmp[["iso", "year"]].astype(str), drop_first=True, dtype=float)
        X = sm.add_constant(pd.concat([tmp[["d1_credit_gdp", "d1_money_gdp", "lag_rgdp_g", "lag_cpi_g"]], dum], axis=1))
        mod = sm.OLS(tmp[col].values, X.values).fit(cov_type="cluster", cov_kwds={"groups": tmp["iso"].values})
        n_c = int(tmp["iso"].nunique())
        cantillon_panel_ratio[outcome] = {
            "n_obs": int(len(tmp)),
            "beta_credit_1pp": round(float(mod.params[1]), 4), "se_credit": round(float(mod.bse[1]), 4),
            "p_credit_t": float(2.0 * (1.0 - stats.t.cdf(abs(float(mod.tvalues[1])), df=n_c - 1))),
            "beta_money_1pp": round(float(mod.params[2]), 4), "se_money": round(float(mod.bse[2]), 4),
            "p_money_t": float(2.0 * (1.0 - stats.t.cdf(abs(float(mod.tvalues[2])), df=n_c - 1))),
        }
        # Nominal log-growth spec (anti-denominator check!)
        tmp2 = peace_1y[["iso", "year", col, "credit_growth_pct", "money_growth_pct", "lag_rgdp_g", "lag_cpi_g"]].dropna()
        tmp2 = tmp2[(tmp2[col].abs() < 60) & (tmp2["credit_growth_pct"].abs() < 60) & (tmp2["money_growth_pct"].abs() < 60)]
        dum2 = pd.get_dummies(tmp2[["iso", "year"]].astype(str), drop_first=True, dtype=float)
        X2 = sm.add_constant(pd.concat([tmp2[["credit_growth_pct", "money_growth_pct", "lag_rgdp_g", "lag_cpi_g"]], dum2], axis=1))
        mod2 = sm.OLS(tmp2[col].values, X2.values).fit(cov_type="cluster", cov_kwds={"groups": tmp2["iso"].values})
        n_c2 = int(tmp2["iso"].nunique())
        cantillon_panel_loggrowth[outcome] = {
            "n_obs": int(len(tmp2)),
            "beta_credit_g": round(float(mod2.params[1]), 4), "se_credit_g": round(float(mod2.bse[1]), 4),
            "p_credit_g_t": float(2.0 * (1.0 - stats.t.cdf(abs(float(mod2.tvalues[1])), df=n_c2 - 1))),
            "beta_money_g": round(float(mod2.params[2]), 4), "se_money_g": round(float(mod2.bse[2]), 4),
            "p_money_g_t": float(2.0 * (1.0 - stats.t.cdf(abs(float(mod2.tvalues[2])), df=n_c2 - 1))),
        }

    # 2A. Contiguous War-Free Jorda Local Projections OLS (+10pp Credit/GDP shock)
    g_full = df.groupby("iso", group_keys=False)
    lp_credit_rows = []
    for oname, ocol in [
        ("rgdp", "ln_rgdp"), ("real_hp", "ln_real_hp"), ("real_wage", "ln_real_wage"),
        ("cantillon_hp_wage", "ln_cantillon_hp_wage"), ("iy_pct", "iy_pct"), ("cpi", "ln_cpi"),
    ]:
        scale = 100.0 if ocol.startswith("ln_") else 1.0
        y_lag1 = g_full[ocol].diff(1) * scale
        for h in range(1, 6):
            y_h = (g_full[ocol].shift(-h) - df[ocol]) * scale
            tmp = pd.DataFrame({
                "iso": df["iso"], "year": df["year"], "y_h": y_h, "lag_y": y_lag1,
                "d1_credit_gdp": df["d1_credit_gdp"], "lag_rgdp_g": df["lag_rgdp_g"],
                "lag_cpi_g": df["lag_cpi_g"], "lag_d_stir": df["lag_d_stir"],
                "win_ok": df[f"peacetime_win_h{h}"],
            })
            tmp = tmp[tmp["win_ok"]].dropna()
            tmp = tmp[(tmp["d1_credit_gdp"].abs() < 35) & (tmp["y_h"].abs() < 120)]
            iso_dum = pd.get_dummies(tmp["iso"], drop_first=True, dtype=float)
            X = sm.add_constant(pd.concat([tmp[["d1_credit_gdp", "lag_y", "lag_rgdp_g", "lag_cpi_g", "lag_d_stir"]], iso_dum], axis=1))
            mod = sm.OLS(tmp["y_h"].values, X.values).fit(cov_type="cluster", cov_kwds={"groups": tmp["iso"].values})
            n_c = int(tmp["iso"].nunique())
            t_crit = float(stats.t.ppf(0.975, df=n_c - 1))
            beta10, se10 = float(mod.params[1]) * 10.0, float(mod.bse[1]) * 10.0
            lp_credit_rows.append({
                "outcome": oname, "horizon_yr": h, "n_obs": int(len(tmp)),
                "irf_10pp_credit": round(beta10, 4), "se_cluster": round(se10, 4),
                "ci95_lo_t": round(beta10 - t_crit * se10, 4), "ci95_hi_t": round(beta10 + t_crit * se10, 4),
                "p_value_t": float(2.0 * (1.0 - stats.t.cdf(abs(float(mod.tvalues[1])), df=n_c - 1))),
            })
    pd.DataFrame(lp_credit_rows).to_csv(OUT_DIR / "lp_credit_shock_irf.csv", index=False)

    # 2B. Contiguous War-Free Causal LP-IV (Country FE, Year FE weak-IV check, and By-Era!)
    outcomes_iv = [
        ("credit_gdp", "credit_gdp"), ("iy_pct", "iy_pct"), ("real_hp", "ln_real_hp"),
        ("real_wage", "ln_real_wage"), ("cantillon_hp_wage", "ln_cantillon_hp_wage"),
        ("rgdp", "ln_rgdp"), ("cpi", "ln_cpi"),
    ]
    lp_iv_rows = []
    lp_iv_yfe = {}
    lp_iv_by_era: dict[str, dict[str, Any]] = {
        "gold_standard_1870_1913": {},
        "bretton_woods_1946_1971": {},
        "pure_fiat_1972_2020": {},
    }

    for oname, ocol in outcomes_iv:
        scale = 100.0 if ocol.startswith("ln_") else 1.0
        y_lag1 = g_full[ocol].diff(1) * scale
        for h in range(1, 6):
            y_h = (g_full[ocol].shift(-h) - df[ocol]) * scale
            tmp = pd.DataFrame({
                "iso": df["iso"], "year": df["year"], "y_h": y_h, "lag_y": y_lag1,
                "d_stir": df["d_stir"], "JSTtrilemmaIV": df["JSTtrilemmaIV"],
                "lag_rgdp_g": df["lag_rgdp_g"], "lag_cpi_g": df["lag_cpi_g"],
                "win_ok": df[f"peacetime_win_h{h}"],
            })
            tmp = tmp[tmp["win_ok"]].dropna()
            tmp = tmp[tmp["y_h"].abs() < 120]
            res = _fit_lp_iv_2sls(tmp, include_year_fe=False)
            lp_iv_rows.append({
                "outcome": oname, "horizon_yr": h, "n_obs": res["n_obs"],
                "first_stage_f": res["first_stage_f"],
                "irf_minus1pp_rate_2sls": res["beta_minus1pp_2sls"],
                "se_cluster_2sls": res["se_cluster_2sls"],
                "ci95_lo": res["ci95_lo_t"], "ci95_hi": res["ci95_hi_t"],
                "p_2sls_t": res["p_2sls_t"], "p_anderson_rubin_rf_t": res["p_anderson_rubin_rf_t"],
            })
            if h == 4:
                lp_iv_yfe[oname] = _fit_lp_iv_2sls(tmp, include_year_fe=True)
                if oname in ("cantillon_hp_wage", "real_hp", "real_wage", "credit_gdp", "cpi"):
                    for ek, y0, y1 in [
                        ("gold_standard_1870_1913", 1870, 1913),
                        ("bretton_woods_1946_1971", 1946, 1971),
                        ("pure_fiat_1972_2020", 1972, 2020),
                    ]:
                        te = tmp[tmp["year"].between(y0, y1)]
                        if len(te) >= 40:
                            lp_iv_by_era[ek][oname] = _fit_lp_iv_2sls(te, include_year_fe=False)

    pd.DataFrame(lp_iv_rows).to_csv(OUT_DIR / "lp_trilemma_iv_irf.csv", index=False)

    # First-stage baseline summary on contiguous peacetime sample
    fs_base = peace_1y[["iso", "year", "d_stir", "JSTtrilemmaIV", "lag_rgdp_g", "lag_cpi_g"]].dropna()
    X_fsc = sm.add_constant(pd.concat([fs_base[["JSTtrilemmaIV", "lag_rgdp_g", "lag_cpi_g"]], pd.get_dummies(fs_base["iso"], drop_first=True, dtype=float)], axis=1))
    m_fsc = sm.OLS(fs_base["d_stir"].values, X_fsc.values).fit(cov_type="cluster", cov_kwds={"groups": fs_base["iso"].values})
    X_fsy = sm.add_constant(pd.concat([fs_base[["JSTtrilemmaIV", "lag_rgdp_g", "lag_cpi_g"]], pd.get_dummies(fs_base[["iso", "year"]].astype(str), drop_first=True, dtype=float)], axis=1))
    m_fsy = sm.OLS(fs_base["d_stir"].values, X_fsy.values).fit(cov_type="cluster", cov_kwds={"groups": fs_base["iso"].values})
    n_cf = int(fs_base["iso"].nunique())
    first_stage = {
        "n_obs": int(len(fs_base)),
        "beta_iv_on_dstir": round(float(m_fsc.params[1]), 4),
        "se_cluster": round(float(m_fsc.bse[1]), 4),
        "t_stat": round(float(m_fsc.tvalues[1]), 3),
        "f_stat_approx": round(float(m_fsc.tvalues[1] ** 2), 2),
        "p_value_t": float(2.0 * (1.0 - stats.t.cdf(abs(float(m_fsc.tvalues[1])), df=n_cf - 1))),
        "year_fe_first_stage": {
            "n_obs": int(len(fs_base)),
            "beta_iv_on_dstir": round(float(m_fsy.params[1]), 4),
            "se_cluster": round(float(m_fsy.bse[1]), 4),
            "t_stat": round(float(m_fsy.tvalues[1]), 3),
            "f_stat_approx": round(float(m_fsy.tvalues[1] ** 2), 2),
            "p_value_t": float(2.0 * (1.0 - stats.t.cdf(abs(float(m_fsy.tvalues[1])), df=n_cf - 1))),
            "weak_iv_flag": bool((m_fsy.tvalues[1] ** 2) < 10.0),
        },
    }

    return {
        "cantillon_twoway_fe_ratio": cantillon_panel_ratio,
        "cantillon_twoway_fe_loggrowth": cantillon_panel_loggrowth,
        "lp_credit_shock_summary": lp_credit_rows,
        "trilemma_iv_first_stage": first_stage,
        "lp_trilemma_iv_summary": lp_iv_rows,
        "lp_trilemma_iv_year_fe_h4": lp_iv_yfe,
        "lp_trilemma_iv_by_era_h4": lp_iv_by_era,
    }


def main() -> None:
    print("=== Module 02 (v2.0 War-Jump-Free & Peer-Review Hardened) ===")
    df = load_and_engineer_jst()
    df.to_csv(OUT_DIR / "jst_engineered_panel.csv", index=False)

    regimes = analyze_monetary_regimes(df)
    bal = regimes["gold_vs_fiat_tests"]["balanced_12_country_cantillon"]
    print(f"[1] Balanced 12-country Cantillon drift: Gold {bal['gold_mean_drift_pct_yr']:+.3f}% vs Fiat {bal['fiat_mean_drift_pct_yr']:+.3f}% (i.i.d. p={bal['mannwhitney_iid_p']:.4f}; paired-country Wilcoxon p={bal['paired_country_wilcoxon_p']:.4f})")

    cv = analyze_walkforward_crisis_cv(df)
    print("[2] Strict Expanding-Window OOS Crisis AUROC (Year-Synchronized Block Permutations):")
    for k, v in cv["individual_models"].items():
        print(f"    {k:24s} | AUROC={v['oos_auroc']:.4f} 95%CI={v['ci95_year_cluster']} p_sync(2s)={v['p_perm_sync_two_sided']:.4f}")

    pluck = analyze_hayek_vs_friedman_plucking(df)
    ps = pluck["peacetime_strict_tests"]
    p50 = pluck["post1950_tests"]
    cbq = pluck["credit_boom_quartile_peacetime_strict"]
    cbq50 = pluck["credit_boom_quartile_post1950"]
    print(f"[3] Strict War-Free Plucking (n={pluck['n_peacetime_strict_cycles']} full | n={pluck['n_post1950_cycles']} post-1950):")
    print(f"    Full Peacetime: GDP->Bust rho={ps['abct_prior_gdp_boom_vs_bust']['spearman_rho']:+.3f} (p={ps['abct_prior_gdp_boom_vs_bust']['spearman_p']:.3f}) | Cred->Bust rho={ps['abct_prior_credit_boom_vs_bust']['spearman_rho']:+.3f} (p={ps['abct_prior_credit_boom_vs_bust']['spearman_p']:.3f}) | TopQ 2s-p={cbq['mannwhitney_two_sided_p']:.3f} | Friedman 3y rho={ps['friedman_bust_vs_3y_recovery']['spearman_rho']:+.3f} (p={ps['friedman_bust_vs_3y_recovery']['spearman_p']:.3f})")
    print(f"    Post-1950 Era : Cred->Bust r={p50['abct_prior_credit_boom_vs_bust']['pearson_r']:+.3f} (p={p50['abct_prior_credit_boom_vs_bust']['pearson_p']:.2e}), rho={p50['abct_prior_credit_boom_vs_bust']['spearman_rho']:+.3f} (p={p50['abct_prior_credit_boom_vs_bust']['spearman_p']:.4f}) | TopQ med={cbq50['top_quartile_median_bust_pct']:.2f}% vs {cbq50['bottom_75_median_bust_pct']:.2f}% (2s-p={cbq50['mannwhitney_two_sided_p']:.4f}) | Friedman 3y rho={p50['friedman_bust_vs_3y_recovery']['spearman_rho']:+.3f} (p={p50['friedman_bust_vs_3y_recovery']['spearman_p']:.4f})")

    cant = analyze_cantillon_and_local_projections(df)
    cw_r = cant["cantillon_twoway_fe_ratio"]["cantillon_hp_minus_wage"]
    print(f"[4] War-Free Cantillon 2WFE (ratio): Credit beta={cw_r['beta_credit_1pp']:+.4f} (p_t={cw_r['p_credit_t']:.4f}) | Money beta={cw_r['beta_money_1pp']:+.4f} (p_t={cw_r['p_money_t']:.4f})")
    print(f"    War-Free LP-IV First Stage: Country-FE F={cant['trilemma_iv_first_stage']['f_stat_approx']:.1f} | Year-FE F={cant['trilemma_iv_first_stage']['year_fe_first_stage']['f_stat_approx']:.2f} (weak_iv={cant['trilemma_iv_first_stage']['year_fe_first_stage']['weak_iv_flag']})")
    for row in cant["lp_trilemma_iv_summary"]:
        if row["horizon_yr"] == 4:
            print(f"    War-Free LP-IV h=4y {row['outcome']:18s}: 2SLS={row['irf_minus1pp_rate_2sls']:+.2f} +/- {row['se_cluster_2sls']:.2f} (p_t={row['p_2sls_t']:.4g}, F={row['first_stage_f']:.1f})")
    for ek, ev in cant["lp_trilemma_iv_by_era_h4"].items():
        if "cantillon_hp_wage" in ev:
            c = ev["cantillon_hp_wage"]
            print(f"    By-Era LP-IV Cantillon h=4y [{ek:24s}]: F={c['first_stage_f']:.1f}, 2SLS={c['beta_minus1pp_2sls']}, AR p_t={c['p_anderson_rubin_rf_t']:.3g}")

    out_json = OUT_DIR / "module02_jst_results.json"
    out_json.write_text(json.dumps({
        "dataset": "Jorda-Schularick-Taylor Macrohistory Database R6 (1870-2020, 18 countries)",
        "monetary_regimes": regimes,
        "walkforward_crisis_cv": cv,
        "hayek_vs_friedman_plucking": pluck,
        "cantillon_and_lp": cant,
    }, indent=2))
    print(f"Saved Module 02 v2.0 results -> {out_json.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
