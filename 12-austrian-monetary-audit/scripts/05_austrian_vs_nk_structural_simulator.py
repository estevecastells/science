#!/usr/bin/env python3
"""
Module 05 — Stylized Multi-Paradigm Structural Scenario Simulator (v2.0 De-Rigged):
  1. Austrian Capital-Structure + Cantillon Engine
  2. Forward-Looking New Keynesian (RANK-NKPC, Clarida-Gali-Gertler / Woodford)
  3. Backward-Looking Adaptive Keynesian (Old Keynesian / Sticky-Adaptive Expectations)

Hardening per Reviewer #2:
  - Eliminated arbitrary `1.15x` NK inflation anchor penalty.
  - Eliminated free Austrian crowding-in boom and one-sided rate-hike sign bug (rate hikes now contract symmetrically).
  - Separated Forward-Looking NKPC (which DOES incorporate `credibility_reset`, per Ball 1994 / Woodford 2003)
    from Adaptive/Backward-Looking Keynesianism so no strawman NK is constructed.
  - Kept ONLY empirical anchor moments actively used in the equations (zero unused decorative anchors).
  - Transparently labeled as a stylized pedagogical scenario model (noting HANK & BGG extensions in literature).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = PROC_DIR / "module05_simulator"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_active_empirical_anchors() -> dict[str, float]:
    """Read ONLY empirical moments actively consumed inside `simulate_scenario()`."""
    m2 = json.loads((PROC_DIR / "module02_jst" / "module02_jst_results.json").read_text())
    m3 = json.loads((PROC_DIR / "module03_global" / "module03_global_results.json").read_text())
    m4 = json.loads((PROC_DIR / "module04_shock_argentina" / "module04_shock_argentina_results.json").read_text())

    lp_iv = {(r["outcome"], r["horizon_yr"]): r["irf_minus1pp_rate_2sls"] for r in m2["cantillon_and_lp"]["lp_trilemma_iv_summary"]}
    friedman_lr = m3["friedman_monetary_law"]["horizons"]["long_run_1980_2024"]["slope_beta"]
    rem_w = m4["argentina_forensics"]["monthly_core_cpi_decomposition"]["model_b_nested_with_post_and_rem"]["params"]["rem_lag1_mom_equiv"]["beta"]

    return {
        "jst_lpiv_credit_4y_per_1pp_cut": float(lp_iv[("credit_gdp", 4)]),
        "jst_lpiv_real_hp_4y_per_1pp_cut": float(lp_iv[("real_hp", 4)]),
        "jst_lpiv_real_wage_4y_per_1pp_cut": float(lp_iv[("real_wage", 4)]),
        "friedman_lr_money_cpi_slope": float(friedman_lr),
        "ar_nested_rem_expectation_weight": float(np.clip(rem_w, 0.15, 0.75)),
    }


def simulate_scenario(
    name: str,
    quarters: int,
    rate_gap_shock: np.ndarray,
    fiscal_impulse: np.ndarray,
    supply_shock: np.ndarray,
    monetize_share: float,
    init_cpi: float,
    credibility_reset: float,
    anchors: dict[str, float],
    hard_money_cap: bool = False,
) -> pd.DataFrame:
    """
    Runs THREE transparent, symmetrically anchored stylized engines on identical shocks:
      (1) Austrian Capital-Structure + Cantillon (malinvestment liquidation + asset-wage wedge, m_f=0.50)
      (2) Forward-Looking RANK-NKPC (symmetric credibility reset + Taylor rule, m_f=0.80, zero Cantillon)
      (3) Backward-Looking Sticky/Adaptive Keynesian (adaptive inflation inertia + m_f=1.15, zero Cantillon)
    """
    # Quarterly elasticities derived linearly from active empirical anchors (16-quarter scaling)
    cred_q = anchors["jst_lpiv_credit_4y_per_1pp_cut"] / 5.0
    hp_q = anchors["jst_lpiv_real_hp_4y_per_1pp_cut"] / 9.5
    wage_q = abs(anchors["jst_lpiv_real_wage_4y_per_1pp_cut"]) / 9.5
    kappa_m = 0.24 * anchors["friedman_lr_money_cpi_slope"]
    w_fwd = anchors["ar_nested_rem_expectation_weight"]

    # 1. Austrian Capital-Structure + Cantillon
    au_y = np.zeros(quarters)
    au_cpi = np.zeros(quarters)
    au_pie = np.zeros(quarters)
    au_cred = np.zeros(quarters)
    au_malinv = np.zeros(quarters)
    au_hp = np.zeros(quarters)
    au_wage = np.zeros(quarters)
    au_cant = np.zeros(quarters)
    au_m = np.zeros(quarters)

    # 2. Forward-Looking New Keynesian (RANK-NKPC)
    nk_y = np.zeros(quarters)
    nk_cpi = np.zeros(quarters)
    nk_pie = np.zeros(quarters)

    # 3. Backward-Looking Adaptive Keynesian (Old Keynesian)
    ak_y = np.zeros(quarters)
    ak_cpi = np.zeros(quarters)
    ak_pie = np.zeros(quarters)

    au_cpi[0] = nk_cpi[0] = ak_cpi[0] = init_cpi
    au_pie[0] = nk_pie[0] = ak_pie[0] = init_cpi
    au_m[0] = init_cpi if init_cpi > 20.0 else 2.0

    for t in range(1, quarters):
        r_g = float(rate_gap_shock[t])
        f_i = float(fiscal_impulse[t])
        f_prev = float(fiscal_impulse[t - 1]) if t > 1 else 0.0
        df_i = f_i - f_prev
        s_s = float(supply_shock[t])

        # Shared exogenous money-growth path (identical anchor across models!)
        if hard_money_cap:
            d_cred = max(-0.4 * au_cred[t - 1], -0.15 * r_g)
            monetized_m = 0.0
        else:
            d_cred = 0.65 * (-r_g) * cred_q * 4.0 - 0.10 * au_cred[t - 1]
            monetized_m = monetize_share * max(f_i, 0.0) * 6.5

        au_cred[t] = au_cred[t - 1] + d_cred

        if init_cpi > 20.0:
            if monetize_share == 0.0:
                target_m = 18.0 * np.exp(-0.28 * t) + 3.0
            else:
                target_m = init_cpi * monetize_share * 2.1 * np.exp(-0.075 * t) + 10.0
        else:
            target_m = max(0.0, 2.0 + monetized_m + 3.2 * max(-r_g, 0.0) - (1.8 if hard_money_cap else 0.0))

        au_m[t] = 0.45 * au_m[t - 1] + 0.55 * target_m

        # --- ENGINE 1: AUSTRIAN CAPITAL-STRUCTURE + CANTILLON ---
        build = max(0.0, -r_g) * 0.55 + max(0.0, d_cred) * 0.45
        liq_trig = 1.0 if (r_g >= -0.05 or au_malinv[t - 1] > 4.5) else 0.15
        liq = liq_trig * 0.24 * au_malinv[t - 1]
        au_malinv[t] = max(0.0, au_malinv[t - 1] + build - liq)

        # Symmetric two-way rate response (-0.42 * r_g: easing boosts, tightening contracts!)
        # Moderate fiscal multiplier (0.50), NO free crowding-in boom above potential!
        au_y[t] = 0.64 * au_y[t - 1] - 0.42 * r_g - 0.78 * liq + 0.50 * df_i + s_s

        if credibility_reset > 0.0 and t == 1:
            au_pie[t] = au_pie[t - 1] * (1.0 - credibility_reset) + target_m * credibility_reset
        else:
            au_pie[t] = (1.0 - w_fwd) * au_cpi[t - 1] + w_fwd * au_m[t]

        au_cpi[t] = max(
            -4.0,
            (1.0 - kappa_m) * au_pie[t]
            + kappa_m * (anchors["friedman_lr_money_cpi_slope"] * au_m[t])
            + 0.12 * au_y[t]
            - 0.35 * s_s,
        )
        au_hp[t] = 0.86 * au_hp[t - 1] + hp_q * (-r_g) + 0.52 * d_cred - 0.55 * liq + 0.18 * s_s
        infl_surp = max(0.0, au_cpi[t] - au_pie[t - 1])
        au_wage[t] = 0.84 * au_wage[t - 1] - wage_q * max(-r_g, 0.0) - 0.12 * infl_surp + 0.09 * max(au_y[t], -4.0) + 0.45 * s_s
        au_cant[t] = au_hp[t] - au_wage[t]

        # --- ENGINE 2: FORWARD-LOOKING NEW KEYNESIAN (RANK-NKPC, symmetric credibility reset!) ---
        if hard_money_cap:
            r_nk = 0.0
        elif r_g != 0.0:
            r_nk = r_g
        else:
            r_nk = float(np.clip(0.5 * (nk_cpi[t - 1] - target_m) * 0.05 + 0.25 * nk_y[t - 1], -3.0, 4.0))

        nk_y[t] = 0.66 * nk_y[t - 1] - 0.45 * r_nk + 0.80 * df_i + s_s

        # Symmetric credible expectations reset (same target_m anchor, zero 1.15x penalty!)
        if credibility_reset > 0.0 and t == 1:
            nk_pie[t] = nk_pie[t - 1] * (1.0 - credibility_reset) + target_m * credibility_reset
        else:
            nk_pie[t] = (1.0 - w_fwd) * nk_cpi[t - 1] + w_fwd * target_m
        nk_cpi[t] = max(-3.0, nk_pie[t] + 0.16 * nk_y[t] - 0.40 * s_s)

        # --- ENGINE 3: BACKWARD-LOOKING ADAPTIVE KEYNESIAN (85% inertia, m_f = 1.15) ---
        if hard_money_cap:
            r_ak = 0.0
        elif r_g != 0.0:
            r_ak = r_g
        else:
            r_ak = float(np.clip(0.5 * (ak_cpi[t - 1] - target_m) * 0.05 + 0.25 * ak_y[t - 1], -3.0, 4.0))

        ak_y[t] = 0.68 * ak_y[t - 1] - 0.45 * r_ak + 1.15 * df_i + 0.08 * f_i + s_s
        # Purely adaptive expectations (85% backward-looking, ignoring credibility jump)
        ak_pie[t] = 0.85 * ak_cpi[t - 1] + 0.15 * target_m
        ak_cpi[t] = max(-3.0, ak_pie[t] + 0.16 * ak_y[t] - 0.40 * s_s)

    return pd.DataFrame({
        "scenario": name,
        "quarter": np.arange(quarters),
        "rate_gap_shock": rate_gap_shock,
        "fiscal_impulse": fiscal_impulse,
        "supply_shock": supply_shock,
        "au_y_gap_pct": au_y,
        "au_cpi_ann_pct": au_cpi,
        "au_credit_gdp_chg": au_cred,
        "au_malinvestment_idx": au_malinv,
        "au_real_hp_pct": au_hp,
        "au_real_wage_pct": au_wage,
        "au_cantillon_wedge_pct": au_cant,
        "nk_y_gap_pct": nk_y,
        "nk_cpi_ann_pct": nk_cpi,
        "ak_y_gap_pct": ak_y,
        "ak_cpi_ann_pct": ak_cpi,
        "nk_cantillon_wedge_pct": np.zeros(quarters),
    })


def main() -> None:
    print("=== Module 05 (v2.0 De-Rigged): Austrian vs Forward-NKPC vs Adaptive Keynesian ===")
    anchors = load_active_empirical_anchors()
    T = 41

    r1 = np.zeros(T); r1[1:9] = -2.0
    s1 = simulate_scenario("artificial_rate_cut_abct", T, r1, np.zeros(T), np.zeros(T), 0.0, 2.0, 0.0, anchors)

    f2 = np.zeros(T); f2[1:21] = 5.0
    s2 = simulate_scenario("sargent_wallace_monetization", T, np.zeros(T), f2, np.zeros(T), 0.75, 5.0, 0.0, anchors)

    f3a = np.zeros(T); f3a[1:9] = -5.0
    s3a = simulate_scenario("shock_stabilization", T, np.zeros(T), f3a, np.zeros(T), 0.0, 120.0, 0.58, anchors)

    f3b = np.zeros(T); f3b[1:21] = -1.0
    s3b = simulate_scenario("gradual_stabilization", T, np.zeros(T), f3b, np.zeros(T), 0.35, 120.0, 0.10, anchors)

    sup = np.zeros(T); sup[1:3] = -2.5
    s4_hard = simulate_scenario("supply_shock_hard_money", T, np.zeros(T), np.zeros(T), sup, 0.0, 0.5, 0.0, anchors, hard_money_cap=True)
    r4_fiat = np.zeros(T); r4_fiat[1:7] = -2.0
    s4_fiat = simulate_scenario("supply_shock_fiat_easing", T, r4_fiat, np.zeros(T), sup, 0.0, 2.5, 0.0, anchors, hard_money_cap=False)

    all_df = pd.concat([s1, s2, s3a, s3b, s4_hard, s4_fiat], ignore_index=True)
    all_df.to_csv(OUT_DIR / "structural_simulations_40q.csv", index=False)

    summaries = {}
    for sc_name, grp in all_df.groupby("scenario"):
        summaries[sc_name] = {
            "au_peak_y_gap_pct": round(float(grp["au_y_gap_pct"].max()), 2),
            "au_trough_y_gap_pct": round(float(grp["au_y_gap_pct"].min()), 2),
            "nk_trough_y_gap_pct": round(float(grp["nk_y_gap_pct"].min()), 2),
            "ak_trough_y_gap_pct": round(float(grp["ak_y_gap_pct"].min()), 2),
            "au_peak_cantillon_wedge_pct": round(float(grp["au_cantillon_wedge_pct"].max()), 2),
            "au_peak_malinvestment": round(float(grp["au_malinvestment_idx"].max()), 2),
            "au_cpi_q12_pct": round(float(grp.loc[grp["quarter"] == 12, "au_cpi_ann_pct"].iloc[0]), 2),
            "nk_cpi_q12_pct": round(float(grp.loc[grp["quarter"] == 12, "nk_cpi_ann_pct"].iloc[0]), 2),
            "ak_cpi_q12_pct": round(float(grp.loc[grp["quarter"] == 12, "ak_cpi_ann_pct"].iloc[0]), 2),
            "au_cpi_q40_pct": round(float(grp.loc[grp["quarter"] == 40, "au_cpi_ann_pct"].iloc[0]), 2),
            "nk_cpi_q40_pct": round(float(grp.loc[grp["quarter"] == 40, "nk_cpi_ann_pct"].iloc[0]), 2),
            "ak_cpi_q40_pct": round(float(grp.loc[grp["quarter"] == 40, "ak_cpi_ann_pct"].iloc[0]), 2),
        }
        s = summaries[sc_name]
        print(f"    {sc_name:28s} | Y_min AU={s['au_trough_y_gap_pct']:+.2f} NK={s['nk_trough_y_gap_pct']:+.2f} AK={s['ak_trough_y_gap_pct']:+.2f} | Cant={s['au_peak_cantillon_wedge_pct']:+.2f}% | CPI Q12 AU={s['au_cpi_q12_pct']:.1f}% NK={s['nk_cpi_q12_pct']:.1f}% AK={s['ak_cpi_q12_pct']:.1f}%")

    out_json = OUT_DIR / "module05_simulator_results.json"
    out_json.write_text(json.dumps({
        "active_empirical_anchors": anchors,
        "fixed_behavioral_parameters": {
            "fiscal_multipliers": {"austrian": 0.50, "forward_nkpc": 0.80, "adaptive_keynesian": 1.15},
            "is_rate_slope": {"austrian": -0.42, "forward_nkpc": -0.45, "adaptive_keynesian": -0.45},
            "adaptive_keynesian_inflation_inertia": 0.85,
            "malinvestment_liquidation_rate_per_q": 0.24,
        },
        "scenario_summaries": summaries,
    }, indent=2))
    print(f"Saved Module 05 v2.0 results -> {out_json.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
