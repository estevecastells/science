#!/usr/bin/env python3
"""
Module 05 (v2.0 Peer-Review Hardened) — Scale 4: Empirically Anchored 3-Regime
Stylized Structural Housing Simulator (`13-housing-fiat-supply-audit`).

v2.0 Peer-Review Hardening Fixes (Reviewer #2A C6 & #2B M5):
  1. Uses deflated REAL 46-province VTE rent slope (`ols_beta_vte_real_pp`, not nominal).
  2. Makes `zoning_deregulation` strictly CETERIS PARIBUS against `cantillon_zoning_combo`
     (identical -150 bps rate cut, +1.2%/yr pop, +1.5 pp VTE; only supply_reform_boost changes!).
  3. Removes arbitrary hand-coded anti-rent-control distortions:
       - Equal baseline permitting/elasticity across Inelastic Trap & Inelastic Rent Control
         (respecting that second-generation caps like Ley 12/2023 exempt new construction de jure).
       - Symmetric `cap_amplification = 1.00` across all 3 regimes (consistent with Module 03).
       - Owner-occupied conversion / capped-yield dampening on purchase prices under rent control
         (consistent with Diamond, McQuade & Qian 2019 and Catalonia's neutral IPV response).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = PROC_DIR / "module05_simulator"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_empirical_anchors() -> dict[str, float]:
    """Load ONLY active real empirical anchors from Modules 02-04 (zero unused parameters)."""
    m2 = json.loads((PROC_DIR / "module02_jst" / "module02_summary.json").read_text())
    m3 = json.loads((PROC_DIR / "module03_eu_bis" / "module03_summary.json").read_text())
    m4 = json.loads((PROC_DIR / "module04_spain_rent" / "module04_summary.json").read_text())

    fiat_pr = next(
        r["beta_easing_100bp"]
        for r in m2["causal_lp_iv"]["by_era_h3"]
        if r["sample"] == "Pure Fiat Era (1972-2020)" and r["outcome"] == "ln_pr_mult"
    )
    fiat_mort = next(
        r["beta_easing_100bp"]
        for r in m2["causal_lp_iv"]["by_era_h3"]
        if r["sample"] == "Pure Fiat Era (1972-2020)" and r["outcome"] == "mort_gdp"
    )
    eu_perm_beta = abs(float(m3["eu_2015_2025_cross_section"]["shapley_eu_full_n26_real_hpi"]["bivariate_and_ols"]["permits_2015_25_vs_pre_gfc_pct"]["ols_beta"]))
    es_pop_beta = float(m4["spain_ccaa_and_provinces"]["shapley_ccaa_real_ipva"]["bivariate_and_ols"]["pop_growth_2015_25_pct"]["ols_beta"])
    es_vte_real_beta = float(m4["spain_ccaa_and_provinces"]["province_46_tourism_audit"]["ols_beta_vte_real_pp"])

    return {
        "lpiv_fiat_pr_mult_per_100bp": round(float(fiat_pr), 4),
        "lpiv_fiat_mort_gdp_per_100bp": round(float(fiat_mort), 4),
        "eu_permit_drought_abs_beta": round(float(eu_perm_beta), 4),
        "spain_pop_to_rent_beta": round(float(es_pop_beta), 4),
        "spain_vte_real_to_rent_beta_10y": round(float(es_vte_real_beta), 4),
    }


REGIMES: dict[str, dict[str, Any]] = {
    "elastic_supply": {
        "label": "Elastic Permissive Supply (Tokyo / Helsinki)",
        "supply_elasticity": 1.35,
        "base_build_q": 0.16,
        "permit_lag_q": 4.0,
        "cap_amplification": 1.00,
        "rent_cap_qoq_pct": None,
        "landlord_exit_sens": 0.0,
        "price_mkt_rent_weight": 0.65,
    },
    "inelastic_fiat_trap": {
        "label": "Inelastic Zoning + Fiat Credit (Spain / Portugal Trap)",
        "supply_elasticity": 0.18,
        "base_build_q": 0.04,
        "permit_lag_q": 12.0,
        "cap_amplification": 1.00,
        "rent_cap_qoq_pct": None,
        "landlord_exit_sens": 0.0,
        "price_mkt_rent_weight": 0.65,
    },
    "inelastic_rent_control": {
        "label": "Inelastic Zoning + Binding Rent Cap (2nd-Gen Cap)",
        "supply_elasticity": 0.18,      # Identical to Inelastic Trap (2nd-gen caps exempt new builds de jure)
        "base_build_q": 0.04,           # Identical baseline permitting flow
        "permit_lag_q": 12.0,           # Identical permitting lag
        "cap_amplification": 1.00,      # Symmetric monetary duration
        "rent_cap_qoq_pct": 0.15,       # Binding real rent ceiling (+0.15%/qtr)
        "landlord_exit_sens": 0.25,     # Formal rental-stock diversion into seasonal/owner-occupied units
        "price_mkt_rent_weight": 0.35,  # Capped rental cash-flow dampens investor purchase bids (DMQ 2019)
    },
}


SCENARIOS: dict[str, dict[str, Any]] = {
    "ecb_rate_cut_200bp": {
        "label": "ECB Monetary Easing (-200 bps Real Mortgage Rate)",
        "rate_shock_bps": -200.0,
        "pop_shock_pct_yr": 0.6,
        "vte_shock_pp": 0.0,
        "supply_reform_boost": 0.0,
        "init_repressed_rent_gap": 0.0,
        "lift_rent_cap": False,
    },
    "cantillon_zoning_combo": {
        "label": "Cantillon x Zoning Trap (-150 bps + 1.2%/yr Pop + 1.5 pp VTE)",
        "rate_shock_bps": -150.0,
        "pop_shock_pct_yr": 1.2,
        "vte_shock_pp": 1.5,
        "supply_reform_boost": 0.0,
        "init_repressed_rent_gap": 0.0,
        "lift_rent_cap": False,
    },
    "zoning_deregulation": {
        "label": "Ceteris Paribus Zoning Reform (Same Shock + Permitting Boost)",
        "rate_shock_bps": -150.0,       # Exact same macro shock as cantillon_zoning_combo!
        "pop_shock_pct_yr": 1.2,
        "vte_shock_pp": 1.5,
        "supply_reform_boost": 0.85,
        "init_repressed_rent_gap": 0.0,
        "lift_rent_cap": False,
    },
    "demand_inflow_surge": {
        "label": "Pure Demographic Surge (+1.5%/yr Household Formation, Flat Rates)",
        "rate_shock_bps": 0.0,
        "pop_shock_pct_yr": 1.5,
        "vte_shock_pp": 0.5,
        "supply_reform_boost": 0.0,
        "init_repressed_rent_gap": 0.0,
        "lift_rent_cap": False,
    },
    "ecb_rate_hike_300bp": {
        "label": "2022-24 Monetary Tightening (+300 bps Rate Hike + 1.0%/yr Pop)",
        "rate_shock_bps": 300.0,
        "pop_shock_pct_yr": 1.0,
        "vte_shock_pp": 0.0,
        "supply_reform_boost": 0.0,
        "init_repressed_rent_gap": 0.0,
        "lift_rent_cap": False,
    },
    "rent_deregulation_unfreeze": {
        "label": "Rent Cap Unfreezing (Starts -20% Repressed, Cap Lifted)",
        "rate_shock_bps": 0.0,
        "pop_shock_pct_yr": 0.5,
        "vte_shock_pp": 0.0,
        "supply_reform_boost": 0.15,
        "init_repressed_rent_gap": -20.0,
        "lift_rent_cap": True,
    },
}


def simulate_regime(
    regime_key: str,
    params: dict[str, Any],
    anchors: dict[str, float],
    horizons: int = 40,
) -> list[dict[str, float]]:
    """
    Exact quarterly housing state-space transition (mirrored bit-for-bit in web/index.html).
    Every anchor in `anchors` actively enters the transition equations.
    """
    reg = REGIMES[regime_key]
    reform = float(params.get("supply_reform_boost", 0.0))
    eta_s = float(reg["supply_elasticity"]) + reform
    base_build = float(reg["base_build_q"]) + 0.10 * reform
    tau_p = max(2.0, float(reg["permit_lag_q"]) / (1.0 + 0.6 * reform))
    cap_amp = float(reg["cap_amplification"])
    rent_cap = None if params.get("lift_rent_cap", False) else reg["rent_cap_qoq_pct"]
    exit_sens = float(reg["landlord_exit_sens"])
    w_mkt = float(reg["price_mkt_rent_weight"])

    pr_per_100bp = anchors["lpiv_fiat_pr_mult_per_100bp"]
    mort_per_100bp = anchors["lpiv_fiat_mort_gdp_per_100bp"]
    scarcity_slope = anchors["eu_permit_drought_abs_beta"]
    pop_rent_beta = anchors["spain_pop_to_rent_beta"]
    vte_rent_beta_q = anchors["spain_vte_real_to_rent_beta_10y"] / 40.0

    rate_shock_100 = float(params.get("rate_shock_bps", 0.0)) / 100.0
    pop_q = float(params.get("pop_shock_pct_yr", 0.0)) / 4.0
    vte_pp = float(params.get("vte_shock_pp", 0.0))
    init_gap = float(params.get("init_repressed_rent_gap", 0.0))

    stock_log = 0.0
    demand_log = 0.0
    reg_rent_log = init_gap if (regime_key == "inelastic_rent_control" and init_gap < 0.0) else 0.0
    mkt_rent_log = 0.0
    pr_mult_log = 0.0
    mort_gdp_delta = 0.0
    real_wage_log = 0.0
    rental_withdrawal_pct = (-init_gap * exit_sens) if (regime_key == "inelastic_rent_control" and init_gap < 0.0) else 0.0

    path: list[dict[str, float]] = []
    for t in range(horizons + 1):
        r_active = rate_shock_100 * (1.0 - math.exp(-t / 3.0)) * (0.975 ** max(t - 16, 0))
        eff_rental_stock_log = stock_log - rental_withdrawal_pct
        stock_gap = demand_log - stock_log
        rental_gap = demand_log - eff_rental_stock_log

        target_mkt_rent = (
            (1.35 * scarcity_slope + 0.70) * rental_gap
            + 0.35 * pop_rent_beta * demand_log
            + vte_rent_beta_q * vte_pp * min(t, 20)
        )
        mkt_rent_log = 0.72 * mkt_rent_log + 0.28 * target_mkt_rent

        if rent_cap is None:
            reg_rent_log = 0.70 * reg_rent_log + 0.30 * mkt_rent_log
        else:
            desired_step = 0.30 * (mkt_rent_log - reg_rent_log)
            capped_step = min(desired_step, float(rent_cap))
            reg_rent_log = reg_rent_log + capped_step

        repression_gap = max(0.0, mkt_rent_log - reg_rent_log)
        target_withdrawal = exit_sens * repression_gap if (rent_cap is not None) else 0.0
        rental_withdrawal_pct = 0.80 * rental_withdrawal_pct + 0.20 * target_withdrawal

        target_pr_mult = (-r_active) * pr_per_100bp * cap_amp - 0.12 * rental_withdrawal_pct
        pr_mult_log = 0.78 * pr_mult_log + 0.22 * target_pr_mult

        target_mort_gdp = (-r_active) * mort_per_100bp
        mort_gdp_delta = 0.82 * mort_gdp_delta + 0.18 * target_mort_gdp

        # Purchase prices reflect weighted regulated/market rental cash flows + P/R multiple + land scarcity
        eff_rent_for_price = w_mkt * mkt_rent_log + (1.0 - w_mkt) * reg_rent_log
        real_hp_log = eff_rent_for_price + pr_mult_log + 0.45 * scarcity_slope * stock_gap

        hp_to_wage_log = real_hp_log - real_wage_log
        shortage_queue_pct = max(0.0, rental_gap + 0.75 * repression_gap)

        path.append({
            "q": float(t),
            "real_hp_idx": round(100.0 * math.exp(real_hp_log / 100.0), 3),
            "reg_rent_idx": round(100.0 * math.exp(reg_rent_log / 100.0), 3),
            "mkt_rent_idx": round(100.0 * math.exp(mkt_rent_log / 100.0), 3),
            "pr_mult_idx": round(100.0 * math.exp(pr_mult_log / 100.0), 3),
            "hp_to_wage_idx": round(100.0 * math.exp(hp_to_wage_log / 100.0), 3),
            "housing_stock_idx": round(100.0 * math.exp(stock_log / 100.0), 3),
            "mort_gdp_delta_pp": round(mort_gdp_delta, 3),
            "shortage_queue_pct": round(shortage_queue_pct, 3),
            "rental_withdrawal_pct": round(rental_withdrawal_pct, 3),
        })

        if t < 24:
            demand_log += pop_q
        real_wage_log += 0.15
        # Glaeser-Gyourko durable irreversibility; 2nd-gen caps exempt new builds (no arbitrary developer penalty)
        dev_signal = max(0.0, real_hp_log)
        new_completions_q = base_build + (eta_s / tau_p) * (dev_signal / 10.0)
        stock_log = stock_log + max(0.0, new_completions_q)

    return path


def main() -> None:
    print("=== Module 05 (v2.0): Empirically Anchored 3-Regime Structural Housing Simulator ===")
    anchors = load_empirical_anchors()
    print("  Active Real Empirical Anchors (Modules 02-04):", anchors)

    results: dict[str, Any] = {
        "module": "05_housing_3regime_structural_simulator",
        "version": "2.0_peer_review_hardened",
        "anchors": anchors,
        "regimes": REGIMES,
        "scenarios": {},
    }

    flat_rows = []
    for skey, sparams in SCENARIOS.items():
        scen_out: dict[str, Any] = {"meta": sparams, "paths": {}, "q40_summary": {}}
        for rkey in REGIMES:
            p = simulate_regime(rkey, sparams, anchors, horizons=40)
            scen_out["paths"][rkey] = p
            end = p[-1]
            scen_out["q40_summary"][rkey] = {
                "real_hp_chg_pct": round(end["real_hp_idx"] - 100.0, 2),
                "reg_rent_chg_pct": round(end["reg_rent_idx"] - 100.0, 2),
                "mkt_rent_chg_pct": round(end["mkt_rent_idx"] - 100.0, 2),
                "pr_mult_chg_pct": round(end["pr_mult_idx"] - 100.0, 2),
                "hp_to_wage_chg_pct": round(end["hp_to_wage_idx"] - 100.0, 2),
                "housing_stock_chg_pct": round(end["housing_stock_idx"] - 100.0, 2),
                "shortage_queue_pct": round(end["shortage_queue_pct"], 2),
                "rental_withdrawal_pct": round(end["rental_withdrawal_pct"], 2),
            }
            for row in p:
                flat_rows.append({"scenario": skey, "regime": rkey, **row})
        results["scenarios"][skey] = scen_out
        q40 = scen_out["q40_summary"]
        print(f"\n  Scenario: {sparams['label']}")
        for rk in REGIMES:
            s = q40[rk]
            print(
                f"    {rk:24s} | HP={s['real_hp_chg_pct']:+6.1f}% | RegRent={s['reg_rent_chg_pct']:+6.1f}% "
                f"| MktRent={s['mkt_rent_chg_pct']:+6.1f}% | Stock={s['housing_stock_chg_pct']:+5.1f}% | Queue={s['shortage_queue_pct']:5.1f}%"
            )

    pd.DataFrame(flat_rows).to_csv(OUT_DIR / "simulator_3regime_paths.csv", index=False)
    (OUT_DIR / "module05_summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(f"\n=== Module 05 (v2.0) complete -> {OUT_DIR / 'module05_summary.json'} ===")


if __name__ == "__main__":
    main()
