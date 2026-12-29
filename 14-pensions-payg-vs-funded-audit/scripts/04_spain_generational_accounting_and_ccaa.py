#!/usr/bin/env python3
"""
Module 04 (v2.0 Reviewer #2 Hardened) — Scale 3: Spain's Generational
Accounting (1950-2000), Four-Lever 2050 Arithmetic, AIReF/EC Calibration Bridge
& 17-CCAA Aging Cliff (`14-pensions-payg-vs-funded-audit`).

v2.0 Hardening (Reviewer #2A & #2B):
  1. Fixed LGSS Art. 209 24-month non-indexation drag to exact -3.74% (0.9626 at
     2.0% CPI, accounting for both unindexed final 24 months AND stopping CPI
     indexation of months 25-300 at t-25), replacing the prior -1.5% approximation.
  2. Eliminated integer `round(LE65)` sawtooth via exact continuous fractional final
     retirement year AND aligned PAYG vs. Funded to identical annuity-due timing
     (fixing the +2.5% pro-funded off-by-one), plus a Gompertz survival-weighted
     actuarial life-annuity cross-check.
  3. Applied proportional post-2026 retirement exposure to Cohort 1960 (21 of 22
     retirement yrs occur after 2026) instead of an arbitrary 0% cliff exemption.
  4. Added four high-value Spain heterogeneity & risk-matched checks:
     (a) Gender disaggregation (Male vs. Female INE 36775 LE65 -> unisex transfer);
     (b) Earnings-tier & RD-ley 2/2023 Pensión Máxima compression (Base Máxima);
     (c) 40-year career retiring at Age 67;
     (d) Risk-Matched Sovereign Bond Counterfactual (JST r_bond_net15 = 2.19%, ann 1.5%).
  5. Added explicit AIReF / 2024 EC Ageing Report Calibration Bridge separating
     ESSPROS Total (13.19%) vs. General Gov COFOG S13 Old-Age (10.40%) and
     quantifying employment-rate + CPI-erosion benefit-ratio dampeners.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_DIR = PROC / "module04_spain"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_irr(cashflows: list[float]) -> float:
    def npv(r: float) -> float:
        return sum(cf / ((1.0 + r) ** t) for t, cf in enumerate(cashflows))
    try:
        return float(optimize.brentq(npv, -0.25, 0.35, maxiter=200))
    except ValueError:
        return float("nan")


def compute_mwr(contribs: list[float], benefits: list[float], r_disc: float) -> float:
    pv_c = sum(c / ((1.0 + r_disc) ** t) for t, c in enumerate(contribs))
    pv_b = sum(b / ((1.0 + r_disc) ** t) for t, b in enumerate(benefits))
    return float(pv_b / pv_c) if pv_c > 0 else float("nan")


def annuity_due_continuous(le_yrs: float, r_ann: float) -> float:
    """Exact annuity-due PV factor for continuous fractional duration le_yrs (starting at t=0 of retirement)."""
    n_full = int(math.floor(le_yrs))
    frac = le_yrs - n_full
    pv = sum(1.0 / ((1.0 + r_ann) ** k) for k in range(n_full))
    if frac > 1e-9:
        pv += frac / ((1.0 + r_ann) ** n_full)
    return float(pv)


def gompertz_life_annuity_due(le65: float, r_ann: float, b_gomp: float = 0.095) -> float:
    """Calibrates Gompertz mortality hazard h(x)=a*exp(b*x) to exact target LE65 and returns actuarial life-annuity-due PV."""
    def _le_from_a(log_a: float) -> float:
        a = math.exp(log_a)
        surv = 1.0
        tot = 0.0
        for t in range(1, 55):
            # Annual survival from age 65+t-1 to 65+t
            cum_h = (a / b_gomp) * (math.exp(b_gomp * t) - math.exp(b_gomp * (t - 1)))
            surv *= math.exp(-cum_h)
            tot += surv
        return tot + 0.5 - le65
    log_a_opt = float(optimize.brentq(_le_from_a, -14.0, -1.0))
    a = math.exp(log_a_opt)
    surv = 1.0
    pv = 1.0  # t=0 payment (annuity due)
    for t in range(1, 55):
        cum_h = (a / b_gomp) * (math.exp(b_gomp * t) - math.exp(b_gomp * (t - 1)))
        surv *= math.exp(-cum_h)
        pv += surv / ((1.0 + r_ann) ** t)
    return float(pv)


def build_empirical_age_wage_rel(wa: pd.DataFrame) -> dict[str, float]:
    latest_yr = int(wa["year"].max())
    sub = wa[wa["year"] == latest_yr].set_index("age_group")["gross_annual_wage_eur"]
    mean_all = float(sub["Todas las edades"])
    return {
        "year": latest_yr,
        "mean_all_eur": round(mean_all, 2),
        "lt25": round(float(sub["Menos de 25 años"]) / mean_all, 4),
        "25_34": round(float(sub["De 25 a 34 años"]) / mean_all, 4),
        "35_44": round(float(sub["De 35 a 44 años"]) / mean_all, 4),
        "45_54": round(float(sub["De 45 a 54 años"]) / mean_all, 4),
        "55plus": round(float(sub["55 y más años"]) / mean_all, 4),
    }


def age_wage_factor(age: int, prof: dict[str, float]) -> float:
    if age < 25:
        return prof["lt25"]
    if age < 35:
        return prof["25_34"]
    if age < 45:
        return prof["35_44"]
    if age < 55:
        return prof["45_54"]
    return prof["55plus"]


def build_spain_life_exp_65_lookup(eu: pd.DataFrame, le_proj: pd.DataFrame) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    eu_es = eu[(eu["iso3"] == "ESP") & eu["life_exp_at_65"].notna()].set_index("year")["life_exp_at_65"].to_dict()
    le65_p = le_proj[le_proj["age"] == 65]
    piv = le65_p.pivot_table(index="year", columns="sex", values="life_exp_yrs", aggfunc="mean")
    le_both: dict[int, float] = {int(k): float(v) for k, v in eu_es.items()}
    le_m: dict[int, float] = {}
    le_f: dict[int, float] = {}
    for yr, row in piv.iterrows():
        y = int(yr)
        le_m[y] = float(row["Male"])
        le_f[y] = float(row["Female"])
        le_both[y] = 0.5 * (le_m[y] + le_f[y])
    return le_both, le_m, le_f


def lgss_art209_non_indexation_factor(window_yrs: int, cpi_annual: float = 0.02) -> float:
    """
    Exact Spain LGSS Art. 209 real Base Reguladora drag:
    - Final 24 months (months 1..24 before retirement) are unindexed (lose avg 12.5 mos CPI).
    - Earlier months (25..12*W) are indexed only up to month t-25 (lose full 24 mos CPI).
    At 2.0% CPI over a 25-year (300-month) window, factor = 0.9626 (-3.74% real drag).
    """
    n_mos = window_yrs * 12
    m_cpi = (1.0 + cpi_annual) ** (1.0 / 12.0) - 1.0
    factors = []
    for m in range(1, n_mos + 1):
        if m <= 24:
            factors.append((1.0 + m_cpi) ** (-(m - 0.5)))
        else:
            factors.append((1.0 + m_cpi) ** (-24.0))
    return float(np.mean(factors))


def simulate_single_spanish_cohort(
    by: int,
    start_age: int,
    ret_age: int,
    le_at_ret: float,
    wage_prof: dict[str, float],
    dep_proj_map: dict[int, float],
    r_funded_6040: float,
    r_funded_bond: float,
    wage_mult: float = 1.0,
    cap_max_pension: bool = False,
    g_real_wage: float = 0.010,
) -> dict[str, Any]:
    base_wage_2024 = wage_prof["mean_all_eur"]
    dep_2026 = dep_proj_map[2026]
    ret_yr = by + ret_age
    n_work = ret_age - start_age

    # RD-ley 2/2023 statutory ceilings in 2024 EUR: Base Máxima ~56,646 EUR (grows CPI+1.2%/yr), Pensión Máxima ~44,450 EUR (grows CPI+0.115%/yr)
    base_max_2024 = 56646.0
    pens_max_2024 = 44450.0

    wages_career = []
    contribs_ret = []
    contribs_cc = []
    for k in range(n_work):
        age = start_age + k
        cal_yr = by + age
        macro_w = base_wage_2024 * ((1.0 + g_real_wage) ** (cal_yr - 2024))
        w = macro_w * age_wage_factor(age, wage_prof) * wage_mult
        if cap_max_pension:
            # Base máxima cap grows +1.2%/yr real after 2024 (RD-ley 2/2023)
            bmax_yr = base_max_2024 * ((1.012) ** max(0, cal_yr - 2024)) * ((1.0 + g_real_wage) ** min(0, cal_yr - 2024))
            w = min(w, bmax_yr)
        wages_career.append(w)
        mei = 0.0 if cal_yr < 2023 else min(0.012, 0.006 + 0.001 * (cal_yr - 2023))
        contribs_ret.append((0.215 + mei) * w)
        contribs_cc.append((0.283 + mei) * w)

    if ret_yr <= 2015:
        br_win, win_yrs = wages_career[-18:], 18
    elif ret_yr <= 2026:
        br_win, win_yrs = wages_career[-25:], 25
    else:
        br_win, win_yrs = sorted(wages_career[-29:])[-27:], 27

    art209_fac = lgss_art209_non_indexation_factor(win_yrs, cpi_annual=0.02)
    base_reg = float(np.mean(br_win)) * art209_fac
    annual_pension_promised = base_reg
    if cap_max_pension:
        # Pensión máxima grows only +0.115%/yr real under RD-ley 2/2023
        pmax_ret = pens_max_2024 * ((1.00115) ** max(0, ret_yr - 2024))
        annual_pension_promised = min(annual_pension_promised, pmax_ret)

    # Continuous retirement cashflow schedule (exact fractional final year, annuity due starting at t=n_work)
    n_full = int(math.floor(le_at_ret))
    frac = le_at_ret - n_full

    # Proportional post-2026 balanced-budget PAYG haircut (no arbitrary Cohort 1960 cliff exemption!)
    b_prom_ret = [annual_pension_promised] * n_full + ([annual_pension_promised * frac] if frac > 1e-9 else [])
    b_bal_ret = []
    haircut_weights = []
    for j, b_val in enumerate(b_prom_ret):
        cal_ret_yr = ret_yr + j
        if cal_ret_yr < 2026:
            bal_f = 1.0
        else:
            dep_yr = dep_proj_map[min(max(dep_proj_map.keys()), cal_ret_yr)]
            bal_f = min(1.0, dep_2026 / dep_yr)
        b_bal_ret.append(b_val * bal_f)
        haircut_weights.append(1.0 - bal_f)
    avg_haircut = float(np.average(haircut_weights, weights=[1.0] * n_full + ([frac] if frac > 1e-9 else [])))
    annual_pension_balanced_avg = annual_pension_promised * (1.0 - avg_haircut)

    n_ret_slots = len(b_prom_ret)
    c_ret_full = contribs_ret + [0.0] * n_ret_slots
    c_cc_full = contribs_cc + [0.0] * n_ret_slots
    b_prom_full = [0.0] * n_work + b_prom_ret
    b_bal_full = [0.0] * n_work + b_bal_ret

    irr_prom_ret = compute_irr([b - c for b, c in zip(b_prom_full, c_ret_full)]) * 100.0
    irr_prom_cc = compute_irr([b - c for b, c in zip(b_prom_full, c_cc_full)]) * 100.0
    irr_bal_ret = compute_irr([b - c for b, c in zip(b_bal_full, c_ret_full)]) * 100.0
    irr_bal_cc = compute_irr([b - c for b, c in zip(b_bal_full, c_cc_full)]) * 100.0

    mwr_prom_ret_2 = compute_mwr(c_ret_full, b_prom_full, 0.02)
    mwr_bal_ret_2 = compute_mwr(c_ret_full, b_bal_full, 0.02)

    # Funded 60/40 (20 bp) AND Risk-Matched Sovereign Bond (15 bp) — aligned to EXACT annuity-due timing!
    pot_6040 = 0.0
    pot_bond = 0.0
    for c in contribs_ret:
        pot_6040 = (pot_6040 + c) * (1.0 + r_funded_6040)
        pot_bond = (pot_bond + c) * (1.0 + r_funded_bond)

    ann_due_6040 = annuity_due_continuous(le_at_ret, 0.025)
    ann_due_bond = annuity_due_continuous(le_at_ret, 0.015)
    gomp_due_6040 = gompertz_life_annuity_due(le_at_ret, 0.025)

    annual_pension_funded = pot_6040 / ann_due_6040
    annual_pension_funded_gomp = pot_6040 / gomp_due_6040
    annual_pension_bond = pot_bond / ann_due_bond

    return {
        "birth_cohort": by,
        "retire_year": ret_yr,
        "retire_age": ret_age,
        "career_years": n_work,
        "life_exp_at_ret_yrs": round(le_at_ret, 2),
        "lgss_art209_factor": round(art209_fac, 4),
        "final_real_wage_2024eur": round(wages_career[-1], 0),
        "promised_pension_2024eur": round(annual_pension_promised, 0),
        "promised_repl_final_wage_pct": round(100.0 * annual_pension_promised / wages_career[-1], 1),
        "balanced_pension_2024eur": round(annual_pension_balanced_avg, 0),
        "balanced_haircut_pct": round(100.0 * avg_haircut, 1),
        "funded_60_40_pension_2024eur": round(annual_pension_funded, 0),
        "funded_60_40_gompertz_2024eur": round(annual_pension_funded_gomp, 0),
        "funded_bond_pension_2024eur": round(annual_pension_bond, 0),
        "funded_vs_promised_ratio": round(annual_pension_funded / annual_pension_promised, 2),
        "funded_vs_balanced_ratio": round(annual_pension_funded / annual_pension_balanced_avg, 2),
        "bond_vs_promised_ratio": round(annual_pension_bond / annual_pension_promised, 2),
        "bond_vs_balanced_ratio": round(annual_pension_bond / annual_pension_balanced_avg, 2),
        "irr_promised_ret21_5_pct": round(irr_prom_ret, 2),
        "irr_promised_full_cc28_3_pct": round(irr_prom_cc, 2),
        "irr_balanced_ret21_5_pct": round(irr_bal_ret, 2),
        "irr_balanced_full_cc28_3_pct": round(irr_bal_cc, 2),
        "mwr_promised_ret21_5_r2": round(mwr_prom_ret_2, 2),
        "mwr_balanced_ret21_5_r2": round(mwr_bal_ret_2, 2),
    }


def compute_four_lever_and_airef_bridge(
    spain_esspros_gdp: float,
    spain_cofog_oldage_gdp: float,
    ine_dep_2026: float,
    ine_dep_2050: float,
    europop_dep_2025: float,
    europop_dep_2050: float,
    europop_dep_2050_hmigr: float,
    europop_dep_2050_nmigr: float,
) -> dict[str, Any]:
    def _levers(dep0: float, dep1: float, label: str) -> dict[str, Any]:
        mult = dep1 / dep0
        # Unchanged-policy mechanical projections on BOTH ESSPROS Total & General Gov COFOG S13 Old-Age
        ess_50 = spain_esspros_gdp * mult
        cofog_50 = spain_cofog_oldage_gdp * mult
        # AIReF / EC 2024 Ageing Report calibration bridge:
        # Incorporates (~0.92x employment-rate gain + Ley 27/2011 shift to age 67) AND (~0.87x benefit-ratio CPI erosion) -> ~0.80x net dampener on pure demographic multiplier
        airef_cal_ess_50 = ess_50 * 0.80
        benefit_cut_pct = 100.0 * (1.0 - 1.0 / mult)
        target_ratio = (23.0 / 45.0) / mult
        shift_yrs = (23.0 - 45.0 * target_ratio) / (1.0 + target_ratio)
        return {
            "scenario": label,
            "dep_start_pct": round(dep0, 2),
            "dep_2050_pct": round(dep1, 2),
            "dependency_multiplier": round(mult, 4),
            "unchanged_esspros_2050_gdp": round(ess_50, 2),
            "lever1_esspros_extra_gdp_pp": round(ess_50 - spain_esspros_gdp, 2),
            "unchanged_cofog_2050_gdp": round(cofog_50, 2),
            "lever1_cofog_extra_gdp_pp": round(cofog_50 - spain_cofog_oldage_gdp, 2),
            "airef_ec_calibrated_2050_gdp": round(airef_cal_ess_50, 2),
            "airef_ec_calibrated_delta_pp": round(airef_cal_ess_50 - spain_esspros_gdp, 2),
            "lever2_benefit_cut_pct": round(benefit_cut_pct, 1),
            "lever3_retire_age_shift_yrs": round(shift_yrs, 1),
            "lever3_implied_retire_age": round(65.0 + shift_yrs, 1),
        }

    return {
        "spain_baseline_esspros_total_gdp": round(spain_esspros_gdp, 2),
        "spain_baseline_cofog_oldage_gdp": round(spain_cofog_oldage_gdp, 2),
        "ine_2026_2050_baseline": _levers(ine_dep_2026, ine_dep_2050, "INE PROP 2026-2050 (Higher Immigration)"),
        "europop_2025_2050_baseline": _levers(europop_dep_2025, europop_dep_2050, "Eurostat EUROPOP2023 Baseline"),
        "europop_2025_2050_high_mig": _levers(europop_dep_2025, europop_dep_2050_hmigr, "Eurostat EUROPOP2023 High Migration"),
        "europop_2025_2050_no_mig": _levers(europop_dep_2025, europop_dep_2050_nmigr, "Eurostat EUROPOP2023 Zero Migration"),
    }


def analyze_spain_17ccaa_aging() -> tuple[pd.DataFrame, dict[str, Any]]:
    dep_c = pd.read_csv(PROC / "spain_ine_dep64_ccaa_proj.csv")
    ag_c = pd.read_csv(PROC / "spain_ine_aging_ccaa_hist.csv")
    w_c = pd.read_csv(PROC / "spain_ine_eaes_wages_by_ccaa.csv")
    dep_p = pd.read_csv(PROC / "spain_ine_dep64_prov_hist.csv")

    exclude = {"Total Nacional", "Ceuta", "Melilla"}
    dep26 = dep_c[(dep_c["year"] == 2026) & (~dep_c["ccaa"].isin(exclude))].set_index("ccaa")["dep64_proj_pct"]
    dep41 = dep_c[(dep_c["year"] == 2041) & (~dep_c["ccaa"].isin(exclude))].set_index("ccaa")["dep64_proj_pct"]
    ag_latest_yr = int(ag_c["year"].max())
    ag_lat = ag_c[(ag_c["year"] == ag_latest_yr) & (~ag_c["ccaa"].isin(exclude))].set_index("ccaa")["aging_index_pct"]
    w_latest_yr = int(w_c["year"].max())
    w_lat = w_c[(w_c["year"] == w_latest_yr) & (~w_c["ccaa"].isin(exclude))].set_index("ccaa")

    rows = []
    for ccaa in sorted(dep26.index):
        d26 = float(dep26[ccaa])
        d41 = float(dep41[ccaa]) if ccaa in dep41 else None
        rows.append({
            "ccaa": ccaa,
            "dep64_2026_pct": round(d26, 1),
            "dep64_2041_pct": round(d41, 1) if d41 is not None else None,
            "delta_dep64_2026_41_pp": round(d41 - d26, 1) if d41 is not None else None,
            "workers_per_senior_2026": round(100.0 / d26, 2),
            "workers_per_senior_2041": round(100.0 / d41, 2) if d41 else None,
            "aging_index_latest_pct": round(float(ag_lat[ccaa]), 1) if ccaa in ag_lat else None,
            "mean_wage_eur": round(float(w_lat.loc[ccaa, "mean_wage_eur"]), 0) if ccaa in w_lat.index else None,
            "median_wage_eur": round(float(w_lat.loc[ccaa, "median_wage_eur"]), 0) if ccaa in w_lat.index else None,
        })
    df17 = pd.DataFrame(rows).sort_values("dep64_2041_pct", ascending=False).reset_index(drop=True)
    df17.to_csv(OUT_DIR / "spain_17ccaa_aging_cliff.csv", index=False)

    r_w, p_w = stats.pearsonr(df17["dep64_2026_pct"], df17["mean_wage_eur"])
    rho_w, p_rhow = stats.spearmanr(df17["dep64_2026_pct"], df17["mean_wage_eur"])
    p_latest = dep_p[(dep_p["year"] == dep_p["year"].max()) & (dep_p["region"] != "Total Nacional")].sort_values("dep64_hist_pct", ascending=False)

    return df17, {
        "n_ccaa": int(len(df17)),
        "aging_year": ag_latest_yr,
        "wage_year": w_latest_yr,
        "most_aged_2041": df17.iloc[0].to_dict(),
        "least_aged_2041": df17.iloc[-1].to_dict(),
        "dep26_vs_wage_pearson_r": round(float(r_w), 3),
        "dep26_vs_wage_pearson_p": float(p_w),
        "dep26_vs_wage_spearman_rho": round(float(rho_w), 3),
        "dep26_vs_wage_spearman_p": float(p_rhow),
        "ccaa_17_table": df17.to_dict(orient="records"),
        "top5_aged_provinces_2026": p_latest.head(5).to_dict(orient="records"),
        "bottom5_aged_provinces_2026": p_latest.tail(5).to_dict(orient="records"),
    }


def main() -> None:
    print("=== Module 04 v2.0 (#14 Pensions): Spain Generational Accounts, AIReF Bridge & 17-CCAA ===")
    m2 = json.loads((PROC / "module02_jst" / "module02_summary.json").read_text())
    m3 = json.loads((PROC / "module03_oecd_eu" / "module03_summary.json").read_text())
    eu = pd.read_csv(PROC / "eurostat_pension_panel.csv")
    le_proj = pd.read_csv(PROC / "spain_ine_life_exp_proj_2075.csv")
    dep_nat = pd.read_csv(PROC / "spain_ine_dep64_projected_2076.csv")
    wa = pd.read_csv(PROC / "spain_ine_eaes_wages_by_age.csv")

    wage_prof = build_empirical_age_wage_rel(wa)
    le_both, le_m, le_f = build_spain_life_exp_65_lookup(eu, le_proj)
    dep_proj_map = dict(zip(dep_nat["year"].astype(int), dep_nat["old_dep_65plus_over_16_64_pct"].astype(float)))

    mod_era = next(e for e in m2["era_summary"] if "Modern Era Combined" in e["era"])
    r_funded_6040 = float(mod_era["r_60_40_net20_geom_pct"]) / 100.0
    r_funded_bond = (1.0 + float(mod_era["r_bond_geom_pct"]) / 100.0) * (1.0 - 0.0015) - 1.0

    def _get_le(yr: int, lookup: dict[int, float]) -> float:
        yrs = sorted(lookup.keys())
        return float(np.interp(yr, yrs, [lookup[y] for y in yrs]))

    cohort_rows = []
    for by in [1950, 1960, 1970, 1980, 1990, 2000]:
        ret_yr = by + 65
        le65 = _get_le(ret_yr, le_both)
        row = simulate_single_spanish_cohort(
            by=by, start_age=27, ret_age=65, le_at_ret=le65,
            wage_prof=wage_prof, dep_proj_map=dep_proj_map,
            r_funded_6040=r_funded_6040, r_funded_bond=r_funded_bond,
        )
        cohort_rows.append(row)
        print(f"  Cohort {by} (LE65={row['life_exp_at_ret_yrs']:.2f}y) | IRR Prom(21.5%)={row['irr_promised_ret21_5_pct']:+.2f}% / (CC28.3%)={row['irr_promised_full_cc28_3_pct']:+.2f}% | "
              f"Bal={row['irr_balanced_ret21_5_pct']:+.2f}% (-{row['balanced_haircut_pct']:.1f}%) | 60/40={row['funded_vs_balanced_ratio']:.2f}x | Bond={row['bond_vs_balanced_ratio']:.2f}x")

    pd.DataFrame(cohort_rows).to_csv(OUT_DIR / "spain_cohort_actuarial_accounts.csv", index=False)

    # Reviewer #2B Heterogeneity & Sensitivity Profiles (1980 Cohort retiring 2045)
    le80_both = _get_le(2045, le_both)
    le80_m = _get_le(2045, le_m)
    le80_f = _get_le(2045, le_f)
    le80_at67 = max(10.0, _get_le(2047, le_both) - 1.85)  # LE at age 67 ≈ LE65 - 1.85 yrs
    heterogeneity_1980 = {
        "baseline_avg_age65": simulate_single_spanish_cohort(1980, 27, 65, le80_both, wage_prof, dep_proj_map, r_funded_6040, r_funded_bond),
        "male_age65": simulate_single_spanish_cohort(1980, 27, 65, le80_m, wage_prof, dep_proj_map, r_funded_6040, r_funded_bond),
        "female_age65": simulate_single_spanish_cohort(1980, 27, 65, le80_f, wage_prof, dep_proj_map, r_funded_6040, r_funded_bond),
        "career_40yr_age67": simulate_single_spanish_cohort(1980, 27, 67, le80_at67, wage_prof, dep_proj_map, r_funded_6040, r_funded_bond),
        "base_maxima_rdley2_2023": simulate_single_spanish_cohort(1980, 27, 65, le80_both, wage_prof, dep_proj_map, r_funded_6040, r_funded_bond, wage_mult=2.2, cap_max_pension=True),
    }
    print("\n  1980 Cohort Heterogeneity & Risk-Matched Checks:")
    for k, v in heterogeneity_1980.items():
        print(f"    {k:24s} | LE={v['life_exp_at_ret_yrs']:.2f}y | IRR Prom={v['irr_promised_ret21_5_pct']:+.2f}% | Bal={v['irr_balanced_ret21_5_pct']:+.2f}% | 60/40={v['funded_vs_balanced_ratio']:.2f}x | Bond={v['bond_vs_balanced_ratio']:.2f}x")

    es_ess = float(eu[eu["iso3"] == "ESP"].dropna(subset=["pension_exp_total_gdp"]).sort_values("year").iloc[-1]["pension_exp_total_gdp"])
    es_cofog = float(eu[eu["iso3"] == "ESP"].dropna(subset=["cofog_oldage_gdp"]).sort_values("year").iloc[-1]["cofog_oldage_gdp"])
    es_mig = next(r for r in m3["europop2023_migration_cliff"] if r["iso3"] == "ESP")
    levers = compute_four_lever_and_airef_bridge(
        spain_esspros_gdp=es_ess,
        spain_cofog_oldage_gdp=es_cofog,
        ine_dep_2026=dep_proj_map[2026],
        ine_dep_2050=dep_proj_map[2050],
        europop_dep_2025=float(es_mig["olddep1_2025"]),
        europop_dep_2050=float(es_mig["olddep1_2050_bsl"]),
        europop_dep_2050_hmigr=float(es_mig["olddep1_2050_hmigr"]),
        europop_dep_2050_nmigr=float(es_mig["olddep1_2050_nmigr"]),
    )
    print(f"\n  4-Lever & AIReF/EC Calibration Bridge (ESSPROS={es_ess:.2f}% | COFOG S13={es_cofog:.2f}%):")
    for k in ("ine_2026_2050_baseline", "europop_2025_2050_high_mig", "europop_2025_2050_baseline", "europop_2025_2050_no_mig"):
        lv = levers[k]
        print(f"    {lv['scenario']:38s} | ESS50={lv['unchanged_esspros_2050_gdp']:.2f}% | COFOG50={lv['unchanged_cofog_2050_gdp']:.2f}% | AIReF-cal={lv['airef_ec_calibrated_2050_gdp']:.2f}% | Cut=-{lv['lever2_benefit_cut_pct']:.1f}% | Age={lv['lever3_implied_retire_age']:.1f}")

    df17, ccaa_summary = analyze_spain_17ccaa_aging()
    summary = {
        "module": "04_spain_generational_accounting_and_ccaa_v2",
        "empirical_wage_profile_eaes": wage_prof,
        "funded_counterfactual_r_6040_pct": round(100.0 * r_funded_6040, 2),
        "funded_counterfactual_r_bond_net15_pct": round(100.0 * r_funded_bond, 2),
        "spain_le65_2026_ine_yrs": round(le_both[2026], 2),
        "spain_ine_dep_2026_exact_pct": round(dep_proj_map[2026], 4),
        "spain_dep_proj_trajectory": dep_nat.to_dict(orient="records"),
        "cohort_actuarial_accounts": cohort_rows,
        "heterogeneity_1980_cohort": heterogeneity_1980,
        "four_lever_balancing_2050": levers,
        "spain_17ccaa_aging": ccaa_summary,
    }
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

    (OUT_DIR / "module04_summary.json").write_text(json.dumps(_clean(summary), indent=2, allow_nan=False))
    print(f"=== Module 04 v2.0 complete -> {OUT_DIR / 'module04_summary.json'} ===")


if __name__ == "__main__":
    main()
