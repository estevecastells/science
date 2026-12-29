#!/usr/bin/env python3
"""
Module 08 v2.0 (#15 Taxes, Laffer & Productivity Audit — Peer-Review Hardened):
Export strict RFC-8259 JSON (allow_nan=False) for the 6-tab Interactive Web Atlas
and mirror web/index.html + web/data.json byte-for-byte to docs/taxes-laffer-productivity-audit/.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
WEB = ROOT / "web"
DOCS = ROOT.parent / "docs" / "taxes-laffer-productivity-audit"
WEB.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)


def clean_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: clean_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_obj(v) for v in obj]
    return obj


def df_to_records(p: Path) -> list[dict[str, Any]]:
    df = pd.read_csv(p)
    return clean_obj(df.to_dict(orient="records"))


def main() -> None:
    print("=== Module 08 v2.0 (#15 Taxes): Exporting Web Atlas data.json & Mirroring to docs/ ===")
    m2 = json.loads((PROC / "module02_jst" / "module02_summary.json").read_text())
    m3 = json.loads((PROC / "module03_oecd" / "module03_summary.json").read_text())
    m4 = json.loads((PROC / "module04_spain" / "module04_summary.json").read_text())
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())
    manifest = json.loads((PROC / "harvest_manifest.json").read_text())

    t1 = m3["test1_corporate_laffer"]
    b_cit_dir = t1["direct_ln_rev_on_ln_cit_accrual31"]["coefs"]["ln_cit_rate"]
    b_cit_semi = t1["cit_base_semielast_2wfe_accrual31"]["coefs"]["cit_statutory_pct"]
    b_hrs_eff = m3["test3_prescott_hours_vs_kleven_lfp"]["hours_cs_prescott_eff_ctrl_rgdppc"]["coefs"]["prescott_eff_wedge_1923"]
    base_sim = m5["scenarios"]["baseline_empirical"]["summary_2045"]
    lt_sim = m5["scenarios"]["low_trust_inefficient_state"]["summary_2045"]
    dm = m4["andalucia_2019_2024_did"]["metrics"]

    payload = clean_obj({
        "meta": {
            "id": "15-taxes-laffer-productivity-audit",
            "title": "Tax Wedges, Capital Taxation & the Empirical Laffer Curve",
            "version": "v2.0",
            "date": "December 2026",
            "n_raw_files": len(manifest["sources"]),
        },
        "kpis": {
            "jst_modern_raw_r": m2["nonoverlap_regressions"]["5yr_modern_1950_2020"]["raw_bivariate_r"],
            "jst_modern_2wfe_p": m2["nonoverlap_regressions"]["5yr_modern_1950_2020"]["linear_2wfe_conv_debt"]["coefs"]["rev_gdp_pct"]["p_t_cluster"],
            "jst_debt_iy_p": m2["investment_channel_5yr"]["modern_1950_2020"]["coefs"]["debt_gdp_pct"]["p_t_cluster"],
            "jst_quad_p": m2["nonoverlap_regressions"]["5yr_modern_1950_2020"]["quadratic_rev_2wfe_conv_debt"]["coefs"]["rev_gdp_sq"]["p_t_cluster"],
            "oecd_cit_direct_elast": round(b_cit_dir["beta"], 3),
            "oecd_cit_h0_unit_p": t1["direct_ln_rev_h0_unit_elast_p"],
            "oecd_cit_base_semielast_pct": round(b_cit_semi["beta"] * 100.0, 2),
            "oecd_cit_base_p": b_cit_semi["p_t_cluster"],
            "oecd_wedge_tax_r": m3["test2_broad_pit_and_wedge_laffer"]["wedge_vs_total_tax_cs_r"],
            "prescott_eff_hrs_beta": round(b_hrs_eff["beta"], 2),
            "prescott_eff_hrs_p": b_hrs_eff["p_t"],
            "prescott_eur26_p": m3["test3_prescott_hours_vs_kleven_lfp"]["hours_europe26_ctrl_gdphrs"]["coefs"]["tax_wedge_100_1923"]["p_t"],
            "prescott_fd_p": m3["test3_prescott_hours_vs_kleven_lfp"]["hours_fd"]["coefs"]["dx0"]["p_t_cluster"],
            "kleven_lfp_p": m3["test3_prescott_hours_vs_kleven_lfp"]["lfp_cs_controlled"]["coefs"]["tax_wedge_100_1923"]["p_t"],
            "core_west21_cit_p": m3["test4_tax_mix_growth_productivity"]["growth_cit_core_west21"]["coefs"]["cit_rate_0023_mean"]["p_t"],
            "lagged_2wfe_cit_p": m3["test4_tax_mix_growth_productivity"]["growth_cit_2wfe_lagged_accrual31"]["coefs"]["cit_lag1"]["p_t_cluster"],
            "ireland_gni_gdp": m3["test5_archetypes_and_wealth_tax"]["ireland_gni_to_gdp_ratio"],
            "madrid_share_gain_pp": m4["madrid_vs_cataluna"]["madrid_share_gain_0024_pp"],
            "spain_excl_mad_r": m4["cross_section_excl_madrid16"]["real_gdp_growth_1124"]["r_stat_hist1522"],
            "andalucia_firms_did": dm["new_firms_per_10k"]["did_vs_3common_hightax"],
            "andalucia_firms_p2s": dm["new_firms_per_10k"]["perm_p_two_sided_16"],
            "andalucia_tax_did": dm["hh_direct_tax_idx18"]["did_vs_3common_hightax"],
            "andalucia_tax_p2s": dm["hh_direct_tax_idx18"]["perm_p_two_sided_16"],
            "unfunded_self_fin_pct": m5["dynamic_scoring_matrix_unfunded"][1]["self_financing_pct"],
            "nordic_gdp_2045": base_sim["nordic_broad_base"]["gdp_vs_trend_2045_pct"],
            "nordic_low_trust_gdp_2045": lt_sim["nordic_broad_base"]["gdp_vs_trend_2045_pct"],
            "estonian_gdp_2045": base_sim["estonian_supply_side"]["gdp_vs_trend_2045_pct"],
        },
        "module02": {
            "era_summary": m2["era_summary"],
            "modern_rev_bins": m2["modern_rev_gdp_bins"],
            "nonoverlap_regressions": m2["nonoverlap_regressions"],
            "investment_channel": m2["investment_channel_5yr"],
            "country_1985_2019": df_to_records(PROC / "module02_jst" / "jst_country_1985_2019.csv"),
        },
        "module03": {
            "summary": m3,
            "annual_laffer": df_to_records(PROC / "module03_oecd" / "oecd_annual_laffer_trends_2000_2023.csv"),
            "oecd38": df_to_records(PROC / "module03_oecd" / "oecd38_tax_productivity_cross_section.csv"),
            "scorecard12": df_to_records(PROC / "module03_oecd" / "oecd_12country_scorecard.csv"),
        },
        "module04": {
            "summary": m4,
            "ccaa17": df_to_records(PROC / "module04_spain" / "spain_17ccaa_fiscal_scorecard.csv"),
            "trajectories": df_to_records(PROC / "module04_spain" / "spain_key_ccaa_trajectories_2000_2025.csv"),
            "andalucia_did": df_to_records(PROC / "module04_spain" / "spain_andalucia_did_annual.csv"),
        },
        "module05": {
            "anchors": m5["anchors"],
            "regimes": m5["regimes"],
            "scenarios": {k: {"meta": v["meta"], "summary_2045": v["summary_2045"]} for k, v in m5["scenarios"].items()},
            "dynamic_scoring_matrix_unfunded": m5["dynamic_scoring_matrix_unfunded"],
        },
        "provenance": [
            {"file": fn, "bytes": meta["bytes"], "sha256": meta["sha256"][:16], "url": meta["url"]}
            for fn, meta in sorted(manifest["sources"].items())
        ],
    })

    data_json_str = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (WEB / "data.json").write_text(data_json_str, encoding="utf-8")
    shutil.copy2(WEB / "data.json", DOCS / "data.json")
    if (WEB / "index.html").exists():
        shutil.copy2(WEB / "index.html", DOCS / "index.html")
    print(f"  Exported & mirrored v2.0 data.json ({len(data_json_str) / 1024:.1f} KB) -> {DOCS}")


if __name__ == "__main__":
    main()
