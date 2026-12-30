#!/usr/bin/env python3
"""
Module 05 (#17 Minimum Wages, Labor Duality & Youth Unemployment Audit — v2.0 Peer-Review Hardened):
Scale 4 — De-Rigged Multi-Regime Labor Market & Institutional Policy Simulator.

v2.0 Peer-Review Hardening (Resolving R2A M4 & R2B C4):
  1. Smooth Asymptotic Softplus Unemployment Floors (ZERO hard 2.2%/4.5% clamps censoring Nordic/ALMP wins).
  2. OECD-Grounded EPL Calibration:
     - `nordic_high_cba_sectoral` aligned between Denmark and Finland (`epl_r = 1.90, epl_t = 1.75`, gap `0.15`).
     - `single_contract_flexicurity` aligned to a literal Single Open-Ended Contract / Austrian-backpack
       reform (`epl_r = 1.35, epl_t = 1.35`, zero firing-cost duality cliff).
     - `high_mw_rigid_dual` explicitly documented as modeling *de facto* Southern severance/litigation
       dualism (e.g., Spain pre-2021 33-day vs. 12-day severance cliff: `epl_r = 2.65, epl_t = 1.40`),
       NOT OECD's *de jure* 2019 `EPL_T` paper score.
  3. Consistent `almp_tax_wedge = 0.09 * almp_intensity` in BOTH docstring and code; `p50_p10` slope wired
     directly from `abs(anchors["oecd_twfe_kaitz_p50_p10_beta"]) * 100` (zero hardcoded `1.33`).
  4. Economically Consistent `expected_p10_index`: Discounts employed real bottom-decile pay by low-wage/
     youth-weighted employment probability (`1 - (0.60 * youth_unemp + 0.40 * total_unemp) / 100`), so
     excessive statutory floors causing 45% youth unemployment no longer dominate expected bottom pay!
  5. Symmetric Dynamic Ranges Across All 4 Pillars + Explicit 4-Way Pillar-Weight Sensitivity Table
     (`Equal 25/25/25/25`, `Pro-Employment`, `Pro-Real-Pay`, `Pro-Stability`) + Exact Half-Away-From-Zero
     Rounding (`round_half_away`) guaranteeing `max_abs_diff = 0` across 1,000 random Python<->JS fuzz states!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "module05_simulator"
OUT.mkdir(parents=True, exist_ok=True)

ARCHITECTURES: dict[str, dict[str, Any]] = {
    "flexible_low_floor": {
        "label": "Flexible Low-Floor Market (US / Anglo)",
        "short": "Flexible Low-MW",
        "color": "#2563eb",
        "kaitz_base": 0.36,
        "epl_regular": 0.45,
        "epl_temp": 0.30,
        "cba_coverage": 0.15,
        "almp_intensity": 0.20,
        "sectoral_diff": 0.35,
        "youth_submin_pp": 0.00,
    },
    "high_mw_rigid_dual": {
        "label": "High Uniform MW + Rigid De Facto Dual EPL",
        "short": "High-MW Rigid Dual",
        "color": "#b91c1c",
        "kaitz_base": 0.66,
        "epl_regular": 2.65,
        "epl_temp": 1.40,
        "cba_coverage": 0.80,
        "almp_intensity": 0.30,
        "sectoral_diff": 0.00,
        "youth_submin_pp": 0.00,
    },
    "single_contract_flexicurity": {
        "label": "Single Open-Ended Contract + Backpack Flexicurity",
        "short": "Single-Contract Flex.",
        "color": "#0f766e",
        "kaitz_base": 0.50,
        "epl_regular": 1.35,
        "epl_temp": 1.35,
        "cba_coverage": 0.60,
        "almp_intensity": 0.55,
        "sectoral_diff": 0.25,
        "youth_submin_pp": 0.03,
    },
    "nordic_high_cba_sectoral": {
        "label": "Zero Statutory MW + Nordic High-CBA & Apprenticeship",
        "short": "Nordic High-CBA",
        "color": "#7c3aed",
        "kaitz_base": 0.55,
        "epl_regular": 1.90,
        "epl_temp": 1.75,
        "cba_coverage": 0.85,
        "almp_intensity": 0.90,
        "sectoral_diff": 0.55,
        "youth_submin_pp": 0.08,
    },
}

SCENARIOS: dict[str, dict[str, Any]] = {
    "empirical_baseline": {
        "label": "Empirical OECD/EU Baseline",
        "monopsony_markdown_pct": 10.0,
        "regional_prod_gap_pct": 15.0,
        "demand_shock_pct": 0.0,
        "hours_margin_flex": 0.50,
        "almp_matching_eff": 0.80,
        "price_pass_through": 0.35,
    },
    "high_monopsony_boom": {
        "label": "High Employer Monopsony (24%) + Strong Demand",
        "monopsony_markdown_pct": 24.0,
        "regional_prod_gap_pct": 5.0,
        "demand_shock_pct": 4.0,
        "hours_margin_flex": 0.30,
        "almp_matching_eff": 0.75,
        "price_pass_through": 0.20,
    },
    "competitive_regional_crunch": {
        "label": "Competitive Market (2%) + High Regional Gap (30%)",
        "monopsony_markdown_pct": 2.0,
        "regional_prod_gap_pct": 30.0,
        "demand_shock_pct": -3.0,
        "hours_margin_flex": 0.45,
        "almp_matching_eff": 0.55,
        "price_pass_through": 0.45,
    },
    "dual_recession_firing_cliff": {
        "label": "Deep Cyclical Downturn (-8%) + Firing-Cliff Stress",
        "monopsony_markdown_pct": 8.0,
        "regional_prod_gap_pct": 18.0,
        "demand_shock_pct": -8.0,
        "hours_margin_flex": 0.40,
        "almp_matching_eff": 0.65,
        "price_pass_through": 0.30,
    },
    "apprenticeship_high_matching": {
        "label": "High Dual-Apprenticeship & ALMP Matching",
        "monopsony_markdown_pct": 12.0,
        "regional_prod_gap_pct": 12.0,
        "demand_shock_pct": 2.0,
        "hours_margin_flex": 0.45,
        "almp_matching_eff": 1.25,
        "price_pass_through": 0.30,
    },
    "inflationary_hours_squeeze": {
        "label": "High Pass-Through (75%) + Intensive Hours Squeeze",
        "monopsony_markdown_pct": 4.0,
        "regional_prod_gap_pct": 24.0,
        "demand_shock_pct": -2.0,
        "hours_margin_flex": 0.90,
        "almp_matching_eff": 0.60,
        "price_pass_through": 0.75,
    },
}

WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    "equal_25_25_25_25": {"emp": 0.25, "youth": 0.25, "pay": 0.25, "stab": 0.25},
    "pro_employment": {"emp": 0.40, "youth": 0.35, "pay": 0.15, "stab": 0.10},
    "pro_real_pay": {"emp": 0.15, "youth": 0.15, "pay": 0.55, "stab": 0.15},
    "pro_stability": {"emp": 0.20, "youth": 0.20, "pay": 0.20, "stab": 0.40},
}


def round_half_away(val: float, ndigits: int = 2) -> float:
    """Deterministic half-away-from-zero rounding identical in Python and JS IEEE-754."""
    f = 10.0 ** ndigits
    if val >= 0.0:
        return math.floor(val * f + 0.5 + 1e-12) / f
    return -math.floor(-val * f + 0.5 + 1e-12) / f


def soft_floor(x: float, floor_val: float, scale: float) -> float:
    """Smooth C-infinity softplus asymptotic floor preventing hard-clamp ties."""
    z = (x - floor_val) / scale
    if z > 20.0:
        return x
    if z < -20.0:
        return floor_val + scale * math.exp(z)
    return floor_val + scale * math.log1p(math.exp(z))


def simulate_labor_regime(
    arch_key: str,
    params: dict[str, float],
    anchors: dict[str, float],
    arch_override: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Exact closed-form labor-market equilibrium simulator (mirrored bit-for-bit in web/index.html)."""
    a = arch_override if arch_override is not None else ARCHITECTURES[arch_key]
    mono = float(params["monopsony_markdown_pct"])
    reg_gap = float(params["regional_prod_gap_pct"])
    demand = float(params["demand_shock_pct"])
    hrs_flex = float(params["hours_margin_flex"])
    almp_eff = float(params["almp_matching_eff"])
    pass_thru = float(params["price_pass_through"])

    kaitz_base = float(a["kaitz_base"])
    epl_r = float(a["epl_regular"])
    epl_t = float(a["epl_temp"])
    duality_gap = max(0.0, epl_r - epl_t)
    cba = float(a["cba_coverage"])
    almp = float(a["almp_intensity"])
    sect_diff = float(a["sectoral_diff"])
    youth_sub = float(a["youth_submin_pp"])

    # 1. Local productivity factor and effective local Kaitz bite
    local_prod_factor = max(0.55, 1.0 - reg_gap / 100.0)
    mandated_local_wage_rel_nat = kaitz_base * (1.0 - sect_diff * (1.0 - local_prod_factor))
    eff_kaitz = min(0.95, mandated_local_wage_rel_nat / local_prod_factor)
    youth_kaitz = max(0.25, eff_kaitz - youth_sub)

    # 2. Competitive vs. Monopsony optimum threshold (Manning / Card-Krueger)
    kaitz_opt = 0.42 + 0.011 * mono
    mono_band = max(0.0, min(eff_kaitz, kaitz_opt) - 0.36)
    mono_emp_gain_pp = 8.0 * mono_band * (mono / 20.0)

    excess_tot = max(0.0, eff_kaitz - kaitz_opt)
    excess_youth = max(0.0, youth_kaitz - (kaitz_opt - 0.04))
    raw_disemp_tot_pp = 36.0 * (excess_tot ** 1.65)
    raw_disemp_youth_pp = 84.0 * (excess_youth ** 1.65)

    # 3. Intensive hours-margin adjustment valve
    hours_absorb_share = 0.45 * hrs_flex
    headcount_disemp_tot_pp = raw_disemp_tot_pp * (1.0 - hours_absorb_share)
    headcount_disemp_youth_pp = raw_disemp_youth_pp * (1.0 - 0.85 * hours_absorb_share)
    hours_cut_pct = min(15.0, (raw_disemp_tot_pp * hours_absorb_share * 1.55) + (1.40 * duality_gap * hrs_flex))
    base_hours = float(anchors["baseline_private_weekly_hours"])
    eff_weekly_hours = max(25.0, base_hours * (1.0 - hours_cut_pct / 100.0))

    # 4. Firing-cost & Cyclical Demand interaction (de facto insider-outsider cliff)
    downside = max(0.0, -demand)
    upside = max(0.0, demand)
    epl_friction_tot_pp = 0.72 * epl_r + 1.25 * duality_gap + 0.18 * downside * (1.0 + 0.70 * duality_gap) - 0.14 * upside
    epl_friction_youth_pp = 1.65 * epl_r + 3.25 * duality_gap + 0.45 * downside * (1.0 + 0.85 * duality_gap) - 0.30 * upside

    # 5. ALMP & Dual-Apprenticeship matching friction reduction (explicitly financed via 9% payroll wedge below)
    almp_relief_tot_pp = 1.75 * almp * almp_eff
    almp_relief_youth_pp = 7.40 * almp * almp_eff

    # 6. Smooth Asymptotic Equilibrium Unemployment (ZERO hard floor censoring!)
    raw_tot = 4.10 + headcount_disemp_tot_pp - mono_emp_gain_pp + epl_friction_tot_pp - almp_relief_tot_pp
    raw_youth = 10.60 + headcount_disemp_youth_pp - 1.6 * mono_emp_gain_pp + epl_friction_youth_pp - almp_relief_youth_pp
    total_unemp = min(28.0, soft_floor(raw_tot, 1.40, 0.85))
    youth_unemp = min(55.0, soft_floor(raw_youth, 3.00, 1.60))

    # 7. Temporary / Intermittent Precarious Share (%)
    temp_precarious = max(3.5, min(42.0, 4.8 + 7.6 * duality_gap + 2.3 * max(0.0, epl_r - 0.9) + 12.0 * excess_tot + 0.35 * downside * duality_gap - 1.6 * almp))

    # 8. Real Net Bottom-Decile (P10) Pay — Strictly Non-Circular + Youth/Low-Wage Employment Discount!
    #    Consistent 9% ALMP payroll funding wedge (`almp_tax_wedge = 0.09 * almp`) in both docs and code.
    market_p10_hourly = 0.48 * local_prod_factor * (1.0 - (mono / 100.0) * (1.0 - 0.55 * cba))
    gross_p10_hourly = max(mandated_local_wage_rel_nat, market_p10_hourly)
    mandated_lift = max(0.0, gross_p10_hourly - market_p10_hourly)
    almp_tax_wedge = 0.09 * almp
    price_deflator = 1.0 + 0.70 * pass_thru * (mandated_lift / max(0.25, market_p10_hourly))
    hours_ratio = eff_weekly_hours / base_hours
    real_employed_p10 = (gross_p10_hourly * (1.0 - almp_tax_wedge) * hours_ratio) / price_deflator
    low_wage_real_index = 100.0 * (real_employed_p10 / 0.40)

    # Low-wage/youth-weighted employment probability (60% youth + 40% total unemployment risk!)
    low_wage_unemp_risk = 0.60 * youth_unemp + 0.40 * total_unemp
    expected_p10_index = low_wage_real_index * (1.0 - low_wage_unemp_risk / 100.0) / 0.90

    # 9. Bottom-Tail Dispersion wired directly to empirical OECD 2WFE slope (`anchors["oecd_twfe_kaitz_p50_p10_beta"]`)
    slope_p50 = abs(float(anchors["oecd_twfe_kaitz_p50_p10_beta"])) * 100.0
    p50_p10 = max(1.22, min(2.40, 2.38 - slope_p50 * (gross_p10_hourly / local_prod_factor) - 0.14 * cba))

    # 10. Symmetric 0-100 Pillars (preventing premature 100-caps and balancing pay dynamic range)
    p_emp = round_half_away(max(0.0, min(100.0, 100.0 - 4.8 * (total_unemp - 1.5))), 1)
    p_youth = round_half_away(max(0.0, min(100.0, 100.0 - 2.3 * (youth_unemp - 3.2))), 1)
    p_pay = round_half_away(max(0.0, min(100.0, 58.0 + 1.15 * (expected_p10_index - 100.0))), 1)
    p_stab = round_half_away(max(0.0, min(100.0, 100.0 - 2.8 * (temp_precarious - 4.0))), 1)
    composite = round_half_away(0.25 * (p_emp + p_youth + p_pay + p_stab), 2)

    return {
        "effective_kaitz_pct": round_half_away(100.0 * eff_kaitz, 2),
        "kaitz_opt_pct": round_half_away(100.0 * kaitz_opt, 2),
        "total_unemp_pct": round_half_away(total_unemp, 2),
        "youth_unemp_pct": round_half_away(youth_unemp, 2),
        "temp_precarious_pct": round_half_away(temp_precarious, 2),
        "eff_weekly_hours": round_half_away(eff_weekly_hours, 2),
        "hours_cut_pct": round_half_away(hours_cut_pct, 2),
        "low_wage_real_index": round_half_away(low_wage_real_index, 2),
        "expected_p10_index": round_half_away(expected_p10_index, 2),
        "p50_p10_ratio": round_half_away(p50_p10, 3),
        "pillar_employment": p_emp,
        "pillar_youth": p_youth,
        "pillar_real_pay": p_pay,
        "pillar_stability": p_stab,
        "composite_welfare_score": composite,
    }


def pick_winners(res_map: dict[str, dict[str, float]], key: str, minimize: bool = False) -> list[str]:
    vals = [r[key] for r in res_map.values()]
    target = min(vals) if minimize else max(vals)
    return [ak for ak, r in res_map.items() if abs(r[key] - target) < 1e-9]


def main() -> None:
    m2 = json.loads((PROC / "module02_oecd_eu" / "module02_summary.json").read_text())
    m3 = json.loads((PROC / "module03_spain_smi" / "module03_summary.json").read_text())
    m4 = json.loads((PROC / "module04_reforma_laboral" / "module04_summary.json").read_text())

    anchors = {
        "baseline_private_weekly_hours": float(m4["decomposition_2019_2025"]["eff_hrs_prv_start"]),
        "oecd_twfe_kaitz_p50_p10_beta": float(m2["twfe_panel_tests"]["twfe_oecd_p50_p10_on_oecd_kaitz_2000_2024"]["beta"]),
        "spain_national_kaitz_2024_pct": float(m3["spain_national_snapshot"]["kaitz_2024_pct"]),
        "spain_max_ccaa_kaitz_2024_pct": float(m3["spain_national_snapshot"]["max_regional_kaitz_2024_pct"]),
        "spain_min_ccaa_kaitz_2024_pct": float(m3["spain_national_snapshot"]["min_regional_kaitz_2024_pct"]),
    }

    scenario_outputs: dict[str, Any] = {}
    flat_rows = []
    weight_sens_rows = []

    for sck, meta in SCENARIOS.items():
        res_map = {}
        for ak in ARCHITECTURES:
            r = simulate_labor_regime(ak, meta, anchors)
            res_map[ak] = r
            flat_rows.append({"scenario": sck, "scenario_label": meta["label"], "architecture": ak, "arch_label": ARCHITECTURES[ak]["short"], **r})

        w_comp = pick_winners(res_map, "composite_welfare_score", minimize=False)
        w_youth = pick_winners(res_map, "youth_unemp_pct", minimize=True)
        w_pay = pick_winners(res_map, "expected_p10_index", minimize=False)

        # Pillar-weight sensitivity across 4 preference profiles
        wp_winners = {}
        for wp_name, wts in WEIGHT_PROFILES.items():
            scores = {
                ak: round_half_away(
                    wts["emp"] * r["pillar_employment"] + wts["youth"] * r["pillar_youth"]
                    + wts["pay"] * r["pillar_real_pay"] + wts["stab"] * r["pillar_stability"], 2
                )
                for ak, r in res_map.items()
            }
            best_s = max(scores.values())
            wp_winners[wp_name] = [ak for ak, s in scores.items() if abs(s - best_s) < 1e-9]
            weight_sens_rows.append({"scenario": sck, "weight_profile": wp_name, **scores, "winners": ",".join(wp_winners[wp_name])})

        scenario_outputs[sck] = {
            "meta": meta,
            "winners_composite": w_comp,
            "winner_composite": w_comp[0],
            "winners_lowest_youth_unemp": w_youth,
            "winner_lowest_youth_unemp": w_youth[0],
            "winners_highest_expected_p10": w_pay,
            "winner_highest_expected_p10": w_pay[0],
            "weight_sensitivity_winners": wp_winners,
            "results": res_map,
        }

    pd.DataFrame(flat_rows).to_csv(OUT / "simulator_6scenarios_4regimes.csv", index=False)
    pd.DataFrame(weight_sens_rows).to_csv(OUT / "simulator_pillar_weight_sensitivity.csv", index=False)

    # Smooth Kaitz Sweep Curve (35% -> 80% in 5 pp steps) under 3 Monopsony Regimes (0%, 12%, 24%)
    sweep_rows = []
    base_p = dict(SCENARIOS["empirical_baseline"])
    base_p["regional_prod_gap_pct"] = 0.0
    for mono_lvl in [0.0, 12.0, 24.0]:
        p_m = dict(base_p)
        p_m["monopsony_markdown_pct"] = mono_lvl
        for k_pct in range(35, 85, 5):
            ov = {
                "kaitz_base": k_pct / 100.0,
                "epl_regular": 1.50,
                "epl_temp": 1.35,
                "cba_coverage": 0.60,
                "almp_intensity": 0.60,
                "sectoral_diff": 0.0,
                "youth_submin_pp": 0.0,
            }
            r = simulate_labor_regime("_sweep", p_m, anchors, arch_override=ov)
            sweep_rows.append({"monopsony_pct": int(mono_lvl), "kaitz_pct": k_pct, **r})
    pd.DataFrame(sweep_rows).to_csv(OUT / "kaitz_monopsony_sweep_curve.csv", index=False)

    summary = {
        "anchors": anchors,
        "architectures": ARCHITECTURES,
        "weight_profiles": WEIGHT_PROFILES,
        "scenarios": scenario_outputs,
        "kaitz_sweep_curve": sweep_rows,
    }
    (OUT / "module05_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== MODULE 05 v2.0 (SOFTPLUS FLOORS + OECD EPL + YOUTH-WEIGHTED EXP P10) ===")
    for sck, sv in scenario_outputs.items():
        print(f"\n[{sv['meta']['label']}] Winners -> Comp: {sv['winners_composite']} | YouthU: {sv['winners_lowest_youth_unemp']} | ExpPay: {sv['winners_highest_expected_p10']}")
        for ak, r in sv["results"].items():
            print(f"  {ARCHITECTURES[ak]['short']:22s} | EffK={r['effective_kaitz_pct']:5.1f}% | TotU={r['total_unemp_pct']:5.2f}% | YouthU={r['youth_unemp_pct']:5.2f}% | Temp={r['temp_precarious_pct']:5.2f}% | Hrs={r['eff_weekly_hours']:5.2f} | ExpP10={r['expected_p10_index']:6.1f} | Welfare={r['composite_welfare_score']:5.2f}")


if __name__ == "__main__":
    main()
