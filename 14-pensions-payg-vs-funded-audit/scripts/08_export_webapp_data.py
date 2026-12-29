#!/usr/bin/env python3
"""
Module 08 (v2.0 Reviewer #2 Hardened) — Interactive Web Atlas Data Exporter &
GitHub Pages Mirror (`14-pensions-payg-vs-funded-audit`).
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
PROC = ROOT / "data" / "processed"
WEB_DIR = ROOT / "web"
DOCS_DIR = REPO_ROOT / "docs" / "pensions-payg-vs-funded-audit"
WEB_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if hasattr(obj, "item"):
        val = obj.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    return obj


def main() -> None:
    print("=== Module 08 v2.0 (#14 Pensions): Exporting Web Atlas data.json & Mirroring to docs/ ===")
    m2 = json.loads((PROC / "module02_jst" / "module02_summary.json").read_text())
    m3 = json.loads((PROC / "module03_oecd_eu" / "module03_summary.json").read_text())
    m4 = json.loads((PROC / "module04_spain" / "module04_summary.json").read_text())
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())
    manifest = json.loads((PROC / "harvest_manifest.json").read_text())

    m2_ctry = pd.read_csv(PROC / "module02_jst" / "jst_country_samuelson_aaron_1950_2020.csv").to_dict(orient="records")
    m3_cs = pd.read_csv(PROC / "module03_oecd_eu" / "oecd_eu_pension_cross_section.csv").to_dict(orient="records")
    m3_ref_df = pd.read_csv(PROC / "module03_oecd_eu" / "reform_case_studies_1995_2025.csv")
    ref_series: dict[str, list[dict[str, Any]]] = {}
    for iso in ["NLD", "CHE", "SWE", "CHL", "ESP", "FRA", "ITA", "DEU"]:
        sub = m3_ref_df[m3_ref_df["iso3"] == iso].dropna(subset=["funded_pension_assets_gdp"]).sort_values("year")
        ref_series[iso] = [
            {"year": int(r["year"]), "assets_gdp": round(float(r["funded_pension_assets_gdp"]), 2)}
            for _, r in sub.iterrows()
        ]

    mod_era = next(e for e in m2["era_summary"] if "Modern Era Combined" in e["era"])
    age_era = next(e for e in m2["era_summary"] if "Aging & Globalization" in e["era"])
    p50_dom = m2["rolling_35yr_cohorts"]["post_1950_modern_cohorts"]["funded_60_40_net20"]
    p50_glob = m2["rolling_35yr_cohorts"]["post_1950_modern_cohorts"]["global_60_40_net20"]
    all_dom = m2["rolling_35yr_cohorts"]["all_historical_cohorts"]["funded_60_40_net20"]
    es_sc = next(r for r in m3["scorecard_16"] if r["iso3"] == "ESP")
    lv_ine = m4["four_lever_balancing_2050"]["ine_2026_2050_baseline"]
    lv_eu = m4["four_lever_balancing_2050"]["europop_2025_2050_baseline"]
    dm1 = m5["debt_interest_matrix_ine_base"]["r_minus_g_1.0pct"]

    payload = {
        "meta": {
            "title": "Pay-As-You-Go vs. Funded Capitalization: Four-Scale Pension Atlas (v2.0)",
            "version": "v2.0",
            "investigation": "14-pensions-payg-vs-funded-audit",
            "sources": manifest.get("datasets", {}),
        },
        "kpis": {
            "aging_aaron_spread_pp": age_era["aaron_spread_net20_pp"],
            "modern_aaron_spread_pp": mod_era["aaron_spread_net20_pp"],
            "modern_safe_spread_pp": mod_era["aaron_spread_safe_pp"],
            "modern_crra3_spread_pp": mod_era["crra_gamma3_spread_pp"],
            "post50_win_rate_pct": p50_dom["win_rate_beats_payg_pct"],
            "post50_global_win_rate_pct": p50_glob["win_rate_beats_payg_pct"],
            "post50_global_p05_ratio": p50_glob["p05_tail_ratio"],
            "all_p05_tail_ratio": all_dom["p05_tail_ratio"],
            "fee_drag_100bp_pct": m2["rolling_35yr_cohorts"]["post_1950_modern_cohorts"]["median_fee_drag_100bp_loss_pct"],
            "cofog_stress_r": m3["empirical_tests"]["funded_assets_vs_2050_cofog_stress"]["pearson_r"],
            "cofog_stress_p": m3["empirical_tests"]["funded_assets_vs_2050_cofog_stress"]["pearson_p"],
            "elderly_pov_cofog_p_t": m3["empirical_tests"]["elderly_poverty_ols_cofog_wa"]["coefs"]["cofog_oldage_gdp"]["p_hc3_t"],
            "elderly_pov_assets_p_t": m3["empirical_tests"]["elderly_poverty_ols_cofog_wa"]["coefs"]["funded_assets_gdp"]["p_hc3_t"],
            "spain_funded_assets_gdp": es_sc["funded_assets_gdp"],
            "spain_cofog_gdp": es_sc["cofog_oldage_gdp"],
            "spain_esspros_gdp": es_sc["esspros_total_pens_gdp"],
            "spain_ine_airef_2050_gdp": lv_ine["airef_ec_calibrated_2050_gdp"],
            "spain_ine_esspros_2050_gdp": lv_ine["unchanged_esspros_2050_gdp"],
            "spain_europop_esspros_2050_gdp": lv_eu["unchanged_esspros_2050_gdp"],
            "ndc_debt_2070_rg1": dm1["swedish_ndc_auto"]["debt_2070_gdp"],
            "payg_debt_2070_rg1": dm1["pure_payg_status_quo"]["debt_2070_gdp"],
            "full_debt_2070_rg1": dm1["full_funded_cap"]["debt_2070_gdp"],
            "mixed_debt_2070_rg1": dm1["mixed_50_50_pillar"]["debt_2070_gdp"],
        },
        "module02": {
            "era_summary": m2["era_summary"],
            "rolling_35yr_cohorts": m2["rolling_35yr_cohorts"],
            "country_wilcoxon_1950_2020": {k: v for k, v in m2["country_wilcoxon_1950_2020"].items() if k != "country_table"},
            "country_table": m2_ctry,
        },
        "module03": {
            "n_economies_total": m3["n_economies_total"],
            "n_oecd_with_funded_assets": m3["n_oecd_with_funded_assets"],
            "architecture_comparison": m3["architecture_comparison"],
            "scorecard_16": m3["scorecard_16"],
            "europop2023_migration_cliff": m3["europop2023_migration_cliff"],
            "reform_highlights": m3["reform_highlights"],
            "empirical_tests": m3["empirical_tests"],
            "cross_section": m3_cs,
            "reform_trajectories": ref_series,
        },
        "module04": {
            "empirical_wage_profile_eaes": m4["empirical_wage_profile_eaes"],
            "funded_counterfactual_r_6040_pct": m4["funded_counterfactual_r_6040_pct"],
            "funded_counterfactual_r_bond_net15_pct": m4["funded_counterfactual_r_bond_net15_pct"],
            "cohort_actuarial_accounts": m4["cohort_actuarial_accounts"],
            "heterogeneity_1980_cohort": m4["heterogeneity_1980_cohort"],
            "four_lever_balancing_2050": m4["four_lever_balancing_2050"],
            "spain_17ccaa_aging": m4["spain_17ccaa_aging"],
        },
        "module05": {
            "anchors": m5["anchors"],
            "systems": m5["systems"],
            "debt_interest_matrix_ine_base": m5["debt_interest_matrix_ine_base"],
            "scenarios": {
                k: {
                    "meta": v["meta"],
                    "summary_2050_2070": v["summary_2050_2070"],
                }
                for k, v in m5["scenarios"].items()
            },
        },
    }

    out_json = WEB_DIR / "data.json"
    out_json.write_text(json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8")
    shutil.copy2(out_json, DOCS_DIR / "data.json")
    web_html = WEB_DIR / "index.html"
    if web_html.exists():
        shutil.copy2(web_html, DOCS_DIR / "index.html")
        print(f"  Mirrored v2.0 index.html & data.json -> {DOCS_DIR} ({out_json.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
