#!/usr/bin/env python3
"""
Module 02 (#15 Taxes, Laffer & Productivity Audit):
Scale 1 — 150-Year Historical Macro-Fiscal Audit (JST Macrohistory R6, 18 Economies, 1870-2020).
Tests:
  1. Historical regime evolution of state tax/GDP, expenditure/GDP, I/Y, and real GDP/cap growth.
  2. Strict pre-block non-overlapping 5-year & 10-year forward growth regressions
     (avoiding denominator endogeneity & overlapping serial correlation) with beta-convergence
     control log(rgdpmad_t), debt/GDP control, Country + Period 2WFE, and country-clustered SEs.
  3. Linear & quadratic Armey-Rahn fiscal-size tests (both Revenue/GDP and Expenditure/GDP)
     across peacetime 1870-2020 and post-1950 modern eras — honestly reporting null/convergence
     results where raw correlations vanish.
  4. Physical investment channel (5-yr forward I/Y % GDP) vs tax/GDP.
  5. Large peacetime revenue-hike (>= +2.5 pp over 2 yrs) vs revenue-cut (<= -2.5 pp) episodes
     controlling for prior growth, debt/GDP, country & year FE (explicitly noting cyclical buoyancy caveat).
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


def is_war_year(iso: str, year: int) -> bool:
    if 1914 <= year <= 1919 or 1939 <= year <= 1946:
        return True
    if iso == "ESP" and 1936 <= year <= 1939:
        return True
    return False


def fit_2wfe_cluster(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    entity_col: str = "iso",
    time_col: str = "year",
) -> dict[str, Any]:
    sub = df[[y_col, entity_col, time_col] + x_cols].dropna().copy()
    n_obs = len(sub)
    n_ent = sub[entity_col].nunique()
    if n_obs < len(x_cols) + n_ent + 5:
        return {"n_obs": n_obs, "n_entities": n_ent, "valid": False}
    ent_d = pd.get_dummies(sub[entity_col], prefix="e", drop_first=True, dtype=float)
    tim_d = pd.get_dummies(sub[time_col], prefix="t", drop_first=True, dtype=float)
    X = pd.concat([sm.add_constant(sub[x_cols].astype(float)), ent_d, tim_d], axis=1)
    y = sub[y_col].astype(float)
    mod = sm.OLS(y, X).fit(
        cov_type="cluster",
        cov_kwds={"groups": sub[entity_col], "use_correction": True, "df_correction": True},
        use_t=True,
    )
    df_t = max(1, n_ent - 1)
    out: dict[str, Any] = {
        "valid": True,
        "n_obs": int(n_obs),
        "n_entities": int(n_ent),
        "r2": round(float(mod.rsquared), 4),
        "coefs": {},
    }
    for c in x_cols:
        b = float(mod.params[c])
        se = float(mod.bse[c])
        tval = b / se if se > 0 else np.nan
        pval = float(2.0 * stats.t.sf(abs(tval), df=df_t)) if np.isfinite(tval) else np.nan
        out["coefs"][c] = {
            "beta": round(b, 5),
            "se": round(se, 5),
            "t": round(float(tval), 3),
            "p_t_cluster": round(pval, 5),
        }
    return out


def main() -> None:
    print("=== Module 02 (#15 Taxes): 150-Year JST Macro-Fiscal Audit ===")
    df = pd.read_csv(PROC_DIR / "jst_fiscal_growth_r6.csv").sort_values(["iso", "year"]).reset_index(drop=True)
    df["war"] = [is_war_year(i, int(y)) for i, y in zip(df["iso"], df["year"])]
    df["ln_rgdpmad"] = np.log(df["rgdpmad"].where(df["rgdpmad"] > 0))
    df["debt_gdp_pct"] = 100.0 * df["debtgdp"]
    # Clean extreme wartime/hyperinflation reporting spikes (>95% or <0% rev/GDP)
    df.loc[(df["rev_gdp_pct"] < 0.5) | (df["rev_gdp_pct"] > 80.0), "rev_gdp_pct"] = np.nan
    df.loc[(df["exp_gdp_pct"] < 0.5) | (df["exp_gdp_pct"] > 100.0), "exp_gdp_pct"] = np.nan
    df.loc[(df["iy_pct"] < 1.0) | (df["iy_pct"] > 60.0), "iy_pct"] = np.nan

    # Annual real GDP/cap growth (%)
    df["rgdp_pc_g1"] = df.groupby("iso")["ln_rgdpmad"].diff() * 100.0
    # Verify contiguous year spacing for leads & compute clean (iso, year) forward I/Y means
    for h in [5, 10]:
        yr_lead = df.groupby("iso")["year"].shift(-h)
        ln_lead = df.groupby("iso")["ln_rgdpmad"].shift(-h)
        valid_h = (yr_lead - df["year"]) == h
        df[f"fwd_g{h}_ann"] = np.where(valid_h, (ln_lead - df["ln_rgdpmad"]) / h * 100.0, np.nan)
        iy_map: dict[tuple[str, int], float] = {}
        min_req = max(3, h - 1)
        for iso, g in df.groupby("iso"):
            gm = g.set_index("year")["iy_pct"]
            for yr in gm.index:
                win = gm.loc[(gm.index >= yr + 1) & (gm.index <= yr + h)].dropna()
                if len(win) >= min_req:
                    iy_map[(iso, int(yr))] = float(win.mean())
        df[f"fwd_iy{h}_mean"] = [iy_map.get((i, int(y)), np.nan) for i, y in zip(df["iso"], df["year"])]

    # 1. Historical Era Summary
    eras = [
        ("Gold Standard (1870-1913)", 1870, 1913, False),
        ("Interwar & Wars (1914-1949)", 1914, 1949, True),
        ("Post-War Expansion (1950-1984)", 1950, 1984, False),
        ("Modern Mature State (1985-2020)", 1985, 2020, False),
        ("Modern Combined (1950-2020)", 1950, 2020, False),
        ("All Peacetime (1870-2020)", 1870, 2020, False),
    ]
    era_rows = []
    for label, y0, y1, inc_war in eras:
        sub = df[(df["year"] >= y0) & (df["year"] <= y1)]
        if not inc_war:
            sub = sub[~sub["war"]]
        era_rows.append({
            "era": label,
            "n_country_years": int(sub["rev_gdp_pct"].notna().sum()),
            "n_countries": int(sub.loc[sub["rev_gdp_pct"].notna(), "iso"].nunique()),
            "mean_rev_gdp_pct": round(float(sub["rev_gdp_pct"].mean()), 2),
            "median_rev_gdp_pct": round(float(sub["rev_gdp_pct"].median()), 2),
            "mean_exp_gdp_pct": round(float(sub["exp_gdp_pct"].mean()), 2),
            "mean_iy_pct": round(float(sub["iy_pct"].mean()), 2),
            "mean_rgdp_pc_growth_pct": round(float(sub["rgdp_pc_g1"].mean()), 2),
            "median_rgdp_pc_growth_pct": round(float(sub["rgdp_pc_g1"].median()), 2),
        })
    df_era = pd.DataFrame(era_rows)
    df_era.to_csv(OUT_DIR / "jst_era_fiscal_summary.csv", index=False)

    # 2. Strict Non-Overlapping Pre-Block Panels (5-year and 10-year)
    # Require peacetime both at t and during (t, t+h)
    war_set = set(zip(df.loc[df["war"], "iso"], df.loc[df["war"], "year"]))

    def build_nonoverlap(step: int) -> pd.DataFrame:
        sub = df[df["year"] % step == 0].copy()
        clean_mask = []
        for iso, yr in zip(sub["iso"], sub["year"]):
            has_war = any((iso, int(yr) + k) in war_set for k in range(0, step + 1))
            clean_mask.append(not has_war)
        sub["block_peacetime"] = clean_mask
        sub["rev_gdp_sq"] = sub["rev_gdp_pct"] ** 2
        sub["exp_gdp_sq"] = sub["exp_gdp_pct"] ** 2
        return sub

    blk5 = build_nonoverlap(5)
    blk10 = build_nonoverlap(10)
    blk5.to_csv(OUT_DIR / "jst_nonoverlap_5yr_blocks.csv", index=False)
    blk10.to_csv(OUT_DIR / "jst_nonoverlap_10yr_blocks.csv", index=False)

    p5_all = blk5[blk5["block_peacetime"]].copy()
    p5_mod = p5_all[p5_all["year"] >= 1950].copy()
    p10_all = blk10[blk10["block_peacetime"]].copy()
    p10_mod = p10_all[p10_all["year"] >= 1950].copy()

    regs: dict[str, Any] = {}
    # Raw naive pooled correlation (without convergence or FE) vs hardened 2WFE + convergence!
    for tag, dsub, ycol in [
        ("5yr_peacetime_1870_2020", p5_all, "fwd_g5_ann"),
        ("5yr_modern_1950_2020", p5_mod, "fwd_g5_ann"),
        ("10yr_peacetime_1870_2020", p10_all, "fwd_g10_ann"),
        ("10yr_modern_1950_2020", p10_mod, "fwd_g10_ann"),
    ]:
        s_raw = dsub[[ycol, "rev_gdp_pct", "ln_rgdpmad"]].dropna()
        r_raw, p_raw = stats.pearsonr(s_raw["rev_gdp_pct"], s_raw[ycol])
        lin_2wfe = fit_2wfe_cluster(dsub, ycol, ["rev_gdp_pct", "ln_rgdpmad", "debt_gdp_pct"])
        quad_2wfe = fit_2wfe_cluster(dsub, ycol, ["rev_gdp_pct", "rev_gdp_sq", "ln_rgdpmad", "debt_gdp_pct"])
        exp_quad = fit_2wfe_cluster(dsub, ycol, ["exp_gdp_pct", "exp_gdp_sq", "ln_rgdpmad", "debt_gdp_pct"])
        # Compute implied quadratic peak if b2 < 0
        implied_peak = None
        if quad_2wfe.get("valid"):
            b1 = quad_2wfe["coefs"]["rev_gdp_pct"]["beta"]
            b2 = quad_2wfe["coefs"]["rev_gdp_sq"]["beta"]
            if b2 < 0 and b1 > 0:
                implied_peak = round(-b1 / (2.0 * b2), 1)
        regs[tag] = {
            "raw_bivariate_r": round(float(r_raw), 4),
            "raw_bivariate_p": round(float(p_raw), 5),
            "n_raw": int(len(s_raw)),
            "linear_2wfe_conv_debt": lin_2wfe,
            "quadratic_rev_2wfe_conv_debt": quad_2wfe,
            "implied_rev_peak_pct_gdp": implied_peak,
            "quadratic_exp_2wfe_conv_debt": exp_quad,
        }

    # Investment (I/Y) channel on 5-year non-overlapping peacetime blocks
    iy_all = fit_2wfe_cluster(p5_all, "fwd_iy5_mean", ["rev_gdp_pct", "ln_rgdpmad", "debt_gdp_pct"])
    iy_mod = fit_2wfe_cluster(p5_mod, "fwd_iy5_mean", ["rev_gdp_pct", "ln_rgdpmad", "debt_gdp_pct"])

    # 3. Revenue-GDP Quintile Binning (Modern 1950-2020 Peacetime 5-yr Blocks) — Raw vs Convergence-Adjusted Residual
    s_q = p5_mod[["iso", "year", "rev_gdp_pct", "fwd_g5_ann", "fwd_iy5_mean", "ln_rgdpmad"]].dropna().copy()
    # Residualize fwd_g5_ann on initial log GDP/cap + year FE to show honest convergence-adjusted growth by tax-size bin
    t_dum = pd.get_dummies(s_q["year"], prefix="yr", drop_first=True, dtype=float)
    X_adj = pd.concat([sm.add_constant(s_q[["ln_rgdpmad"]]), t_dum], axis=1)
    m_adj = sm.OLS(s_q["fwd_g5_ann"], X_adj).fit()
    s_q["g5_conv_adj"] = m_adj.resid + float(s_q["fwd_g5_ann"].mean())
    bins = [0, 15, 22, 28, 34, 60]
    labels = ["<15% GDP", "15-22% GDP", "22-28% GDP", "28-34% GDP", ">34% GDP"]
    s_q["rev_bin"] = pd.cut(s_q["rev_gdp_pct"], bins=bins, labels=labels, right=False)
    bin_rows = []
    for lbl in labels:
        g = s_q[s_q["rev_bin"] == lbl]
        bin_rows.append({
            "rev_gdp_bin": lbl,
            "n_blocks": int(len(g)),
            "mean_rev_gdp_pct": round(float(g["rev_gdp_pct"].mean()), 2) if len(g) else None,
            "raw_fwd_5yr_growth_pct": round(float(g["fwd_g5_ann"].mean()), 2) if len(g) else None,
            "conv_adj_5yr_growth_pct": round(float(g["g5_conv_adj"].mean()), 2) if len(g) else None,
            "mean_fwd_iy_pct": round(float(g["fwd_iy5_mean"].mean()), 2) if len(g) else None,
        })
    df_bins = pd.DataFrame(bin_rows)
    df_bins.to_csv(OUT_DIR / "jst_modern_rev_bins.csv", index=False)

    # 4. Large Peacetime Fiscal-Revenue Change Episodes (1950-2015, 2-year Delta Rev/GDP)
    df["d2_rev_gdp"] = df.groupby("iso")["rev_gdp_pct"].diff(2)
    df["lag_g2"] = df.groupby("iso")["ln_rgdpmad"].diff(2) / 2.0 * 100.0
    ep_sub = df[(df["year"] >= 1952) & (df["year"] <= 2015) & (~df["war"])].dropna(
        subset=["d2_rev_gdp", "fwd_g5_ann", "lag_g2", "ln_rgdpmad", "debt_gdp_pct"]
    ).copy()
    ep_sub["big_hike"] = (ep_sub["d2_rev_gdp"] >= 2.5).astype(float)
    ep_sub["big_cut"] = (ep_sub["d2_rev_gdp"] <= -2.5).astype(float)
    ep_reg = fit_2wfe_cluster(ep_sub, "fwd_g5_ann", ["big_hike", "big_cut", "lag_g2", "ln_rgdpmad", "debt_gdp_pct"])

    # 5. Country-level 1985-2020 Modern Mature-State Cross-Section (n=18)
    c_rows = []
    for iso, g in df[(df["year"] >= 1985) & (df["year"] <= 2019)].groupby("iso"):
        g = g.sort_values("year")
        if len(g) < 25 or g["rev_gdp_pct"].notna().sum() < 20:
            continue
        g_ann = (np.log(g["rgdpmad"].iloc[-1]) - np.log(g["rgdpmad"].iloc[0])) / (g["year"].iloc[-1] - g["year"].iloc[0]) * 100.0
        c_rows.append({
            "iso": iso,
            "country": g["country"].iloc[0],
            "rev_gdp_1985_2019": float(g["rev_gdp_pct"].mean()),
            "exp_gdp_1985_2019": float(g["exp_gdp_pct"].mean()),
            "iy_1985_2019": float(g["iy_pct"].mean()),
            "rgdp_pc_1985": float(g["rgdpmad"].iloc[0]),
            "rgdp_pc_growth_1985_2019": float(g_ann),
        })
    df_cs = pd.DataFrame(c_rows)
    X_cs = sm.add_constant(pd.DataFrame({
        "rev_gdp": df_cs["rev_gdp_1985_2019"],
        "ln_init_gdp": np.log(df_cs["rgdp_pc_1985"]),
    }))
    m_cs = sm.OLS(df_cs["rgdp_pc_growth_1985_2019"], X_cs).fit(cov_type="HC3", use_t=True)
    df_cs_save = df_cs.copy()
    for c in ["rev_gdp_1985_2019", "exp_gdp_1985_2019", "iy_1985_2019", "rgdp_pc_growth_1985_2019"]:
        df_cs_save[c] = df_cs_save[c].round(2)
    df_cs_save["rgdp_pc_1985"] = df_cs_save["rgdp_pc_1985"].round(0)
    df_cs_save.to_csv(OUT_DIR / "jst_country_1985_2019.csv", index=False)
    cs_res = {
        "n_countries": int(len(df_cs)),
        "rev_gdp_beta": round(float(m_cs.params["rev_gdp"]), 4),
        "rev_gdp_se": round(float(m_cs.bse["rev_gdp"]), 4),
        "rev_gdp_t": round(float(m_cs.tvalues["rev_gdp"]), 3),
        "rev_gdp_p_t": round(float(m_cs.pvalues["rev_gdp"]), 4),
        "ln_init_gdp_beta": round(float(m_cs.params["ln_init_gdp"]), 4),
        "r2": round(float(m_cs.rsquared), 4),
    }

    summary = {
        "module": "02_jst_150yr_fiscal_growth_audit_v2",
        "era_summary": era_rows,
        "nonoverlap_regressions": regs,
        "investment_channel_5yr": {"peacetime_1870_2020": iy_all, "modern_1950_2020": iy_mod},
        "modern_rev_gdp_bins": bin_rows,
        "fiscal_change_episodes_1952_2015": {
            "n_hikes_ge_2p5pp": int(ep_sub["big_hike"].sum()),
            "n_cuts_le_m2p5pp": int(ep_sub["big_cut"].sum()),
            "mean_fwd_g5_after_hike": round(float(ep_sub.loc[ep_sub["big_hike"] == 1, "fwd_g5_ann"].mean()), 2),
            "mean_fwd_g5_after_cut": round(float(ep_sub.loc[ep_sub["big_cut"] == 1, "fwd_g5_ann"].mean()), 2),
            "regression_2wfe": ep_reg,
        },
        "country_cross_section_1985_2019": cs_res,
    }
    (OUT_DIR / "module02_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    print("  Era summary:")
    for r in era_rows:
        print(f"    {r['era']:32s} | N={r['n_country_years']:4d} | Rev={r['mean_rev_gdp_pct']:5.2f}% | Exp={r['mean_exp_gdp_pct']:5.2f}% | I/Y={r['mean_iy_pct']:5.2f}% | g={r['mean_rgdp_pc_growth_pct']:+.2f}% (med={r['median_rgdp_pc_growth_pct']:+.2f}%)")
    m5 = regs["5yr_modern_1950_2020"]
    m10 = regs["10yr_modern_1950_2020"]
    print(f"  Modern 5yr (n_raw={m5['n_raw']}, n_2wfe={m5['linear_2wfe_conv_debt']['n_obs']}): rev={m5['linear_2wfe_conv_debt']['coefs']['rev_gdp_pct']} | debt={m5['linear_2wfe_conv_debt']['coefs']['debt_gdp_pct']} | quad={m5['quadratic_rev_2wfe_conv_debt']['coefs']['rev_gdp_sq']}")
    print(f"  Modern 10yr (n_raw={m10['n_raw']}, n_2wfe={m10['linear_2wfe_conv_debt']['n_obs']}): rev={m10['linear_2wfe_conv_debt']['coefs']['rev_gdp_pct']} | quad={m10['quadratic_rev_2wfe_conv_debt']['coefs']['rev_gdp_sq']}")
    print(f"  I/Y 5yr modern 2WFE: rev={iy_mod['coefs']['rev_gdp_pct']} | debt={iy_mod['coefs']['debt_gdp_pct']}")
    print(f"  1985-2019 Cross-section (n={cs_res['n_countries']}): rev_gdp beta={cs_res['rev_gdp_beta']} (p_t={cs_res['rev_gdp_p_t']})")


if __name__ == "__main__":
    main()
