#!/usr/bin/env python3
"""
Module 08 (v2.0 Peer-Review Hardened) — Interactive Web Atlas Data Exporter
(`13-housing-fiat-supply-audit`).

Bundles all verified v2.0 processed outputs from Modules 01-05 into a compact,
strictly RFC-8259 compliant JSON payload (`allow_nan=False`) written to both:
  - `13-housing-fiat-supply-audit/web/data.json`
  - `docs/housing-fiat-supply-audit/data.json` (GitHub Pages live mirror)
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
PROC = ROOT / "data" / "processed"
WEB_DIR = ROOT / "web"
DOCS_DIR = REPO / "docs" / "housing-fiat-supply-audit"
WEB_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return None if (np.isnan(fv) or np.isinf(fv)) else round(fv, 5)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def main() -> None:
    print("=== Module 08 (v2.0): Exporting Interactive Web Atlas Data Bundle ===")
    manifest = json.loads((PROC / "harvest_manifest.json").read_text())
    m2 = json.loads((PROC / "module02_jst" / "module02_summary.json").read_text())
    m3 = json.loads((PROC / "module03_eu_bis" / "module03_summary.json").read_text())
    m4 = json.loads((PROC / "module04_spain_rent" / "module04_summary.json").read_text())
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())

    # Compact time-series arrays for interactive SVG charts
    lp_all = pd.read_csv(PROC / "module02_jst" / "jst_housing_lp_iv.csv")
    lp_all_peace = lp_all[lp_all["sample"] == "All Peacetime (1870-2020)"].to_dict(orient="records")

    bis_traj_df = pd.read_csv(PROC / "module03_eu_bis" / "bis_spotlight_trajectories.csv")
    bis_traj_df = bis_traj_df[bis_traj_df["year"] >= 1975]
    bis_traj = {}
    for iso2, grp in bis_traj_df.groupby("iso2"):
        bis_traj[iso2] = [
            {"y": int(r["year"]), "v": round(float(r["bis_real_hpi"]), 1)}
            for _, r in grp.sort_values("year").iterrows()
            if pd.notna(r["bis_real_hpi"])
        ]

    cat_m = pd.read_csv(PROC / "module04_spain_rent" / "catalonia_monthly_ipc_rent_did_series.csv")
    cat_m = cat_m[cat_m["month"] >= "2015-01"].copy()
    cat_series = [
        {
            "m": str(r["month"]),
            "cat": round(float(r["cat_real"]), 2),
            "zt3": round(float(r["zt3_real"]), 2),
            "nt14": round(float(r["nt14_real"]), 2),
            "mad": round(float(r["mad_real"]), 2),
            "val": round(float(r["val_real"]), 2),
        }
        for _, r in cat_m.iterrows()
    ]

    p46_df = pd.read_csv(PROC / "module04_spain_rent" / "spain_46provinces_ipva_vte.csv").dropna(
        subset=["vte_share_mean_pct", "ipva_real_15_24_pct"]
    )
    p46_pts = p46_df[
        [
            "province",
            "parent_ccaa",
            "is_catalonia",
            "ipva_real_15_24_pct",
            "ipva_nom_15_24_pct",
            "ipva_real_19_24_pct",
            "vte_share_mean_pct",
            "vte_share_2024_pct",
        ]
    ].to_dict(orient="records")

    bis_max_yr = max(int(r["year_max"]) for r in m3["bis_global"]["spotlight_table"])

    payload = clean_json({
        "meta": {
            "investigation": "13-housing-fiat-supply-audit",
            "version": "2.0_peer_review_hardened",
            "title": "Fiat Credit, Land Scarcity, or Rent Control? A Four-Scale Empirical Decomposition of Housing Unaffordability",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "harvested_utc": manifest.get("harvested_utc"),
            "sources": {k: v.get("source") for k, v in manifest.get("datasets", {}).items()},
        },
        "scale1_jst": {
            "regimes": m2["decomposition"]["regimes"],
            "fiat_suberas": m2["decomposition"]["fiat_suberas"],
            "gold_vs_fiat_wilcoxon": m2["decomposition"]["gold_vs_fiat_paired_wilcoxon"],
            "country_fiat_decomp": m2["decomposition"]["country_fiat_top_bottom"],
            "twfe_5yr_std": m2["twfe_specificity_horserace"]["spec_B_5yr_real_log_growth_standardized"],
            "lp_iv_peacetime": lp_all_peace,
            "lp_iv_by_era_h3": m2["causal_lp_iv"]["by_era_h3"],
            "lp_iv_common_decomp_h3": m2["causal_lp_iv"]["pure_fiat_common_decomp_h3"],
        },
        "scale2_eu_bis": {
            "bis_meta": {
                "n_economies": m3["bis_global"]["n_economies_total"],
                "year_max": bis_max_yr,
                "median_2015_latest": m3["bis_global"]["median_chg_2015_latest_pct"],
                "median_2022_latest": m3["bis_global"]["median_chg_2022_latest_pct"],
            },
            "bis_spotlight": m3["bis_global"]["spotlight_table"],
            "bis_trajectories": bis_traj,
            "eu_cross_section": m3["eu_2015_2025_cross_section"]["full_cross_section"],
            "policy_scorecard": m3["eu_2015_2025_cross_section"]["policy_models_scorecard"],
            "shapley_eu_full_hpi": m3["eu_2015_2025_cross_section"]["shapley_eu_full_n26_real_hpi"],
            "shapley_eu_hpi": m3["eu_2015_2025_cross_section"]["shapley_eu_real_hpi"],
            "shapley_ea_hpi": m3["eu_2015_2025_cross_section"]["shapley_eurozone_real_hpi"],
            "shapley_ea_rent": m3["eu_2015_2025_cross_section"]["shapley_eurozone_real_rent"],
            "hiking_resilience": m3["eu_2015_2025_cross_section"]["hiking_cycle_2022_25_permit_resilience"],
            "post_gfc_confound_audit": m3["eu_2015_2025_cross_section"]["post_gfc_confound_audit"],
            "eurozone_twfe_std": m3["eu_panel_models"]["eurozone_ecb_twfe_all_std"],
        },
        "scale3_spain_rent": {
            "spain_national": m4["spain_national"],
            "ccaa_17": m4["spain_ccaa_and_provinces"]["ccaa_17_table"],
            "shapley_ipv": m4["spain_ccaa_and_provinces"]["shapley_ccaa_real_ipv"],
            "shapley_ipva": m4["spain_ccaa_and_provinces"]["shapley_ccaa_real_ipva"],
            "ratio_confound_audit": m4["spain_ccaa_and_provinces"]["supply_adequacy_ratio_confound_audit"],
            "province_46_audit": m4["spain_ccaa_and_provinces"]["province_46_tourism_audit"],
            "province_46_points": p46_pts,
            "actual_ipc_month_max": m4["catalonia_rent_controls"]["actual_ipc_month_max"],
            "catalonia_monthly_series": cat_series,
            "catalonia_pretrend": m4["catalonia_rent_controls"]["ipc_monthly_pretrend_2016_2020_vs_nt14"],
            "catalonia_did_phase1": m4["catalonia_rent_controls"]["ipc_monthly_did_phase1_ley11_2020_real"],
            "catalonia_did_phase2_clean15_real": m4["catalonia_rent_controls"]["ipc_monthly_did_phase2_clean15_real"],
            "catalonia_did_phase2_clean15_nom": m4["catalonia_rent_controls"]["ipc_monthly_did_phase2_clean15_nom"],
            "catalonia_did_phase2_pre19_clean15_real": m4["catalonia_rent_controls"]["ipc_monthly_did_phase2_pre19_clean15_real"],
            "joint_zt3_cum_real": m4["catalonia_rent_controls"]["joint_zt3_cum_real_2024_02_to_2026_11"],
            "joint_zt3_cum_nom": m4["catalonia_rent_controls"]["joint_zt3_cum_nom_2024_02_to_2026_11"],
            "catalonia_ipva_event_study": m4["catalonia_rent_controls"]["ipva_46provinces_event_study"],
            "catalonia_spillovers": m4["catalonia_rent_controls"]["spillovers_ccaa_clean15"],
            "argentina_dnu70": m4["argentina_dnu70_deregulation"],
        },
        "scale4_simulator": {
            "anchors": m5["anchors"],
            "regimes": m5["regimes"],
            "scenarios": {k: {"meta": v["meta"], "q40_summary": v["q40_summary"]} for k, v in m5["scenarios"].items()},
        },
    })

    out_str = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    web_json = WEB_DIR / "data.json"
    docs_json = DOCS_DIR / "data.json"
    web_json.write_text(out_str, encoding="utf-8")
    shutil.copy2(web_json, docs_json)
    print(f"  Exported {web_json} ({len(out_str)/1024:.1f} KB) and mirrored to {docs_json}")


if __name__ == "__main__":
    main()
