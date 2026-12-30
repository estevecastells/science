#!/usr/bin/env python3
"""
Module 08 (#17 Minimum Wages, Labor Duality & Youth Unemployment Audit — v2.0 Peer-Review Hardened):
Export strict-JSON (`allow_nan=False`) bundle `web/data.json` from v2.0 Modules 02-05 processed outputs
and mirror byte-for-byte to `docs/minimum-wage-labor-duality-audit/`.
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
DOCS = ROOT.parent / "docs" / "minimum-wage-labor-duality-audit"
WEB.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)


def clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def main() -> None:
    m2 = json.loads((PROC / "module02_oecd_eu" / "module02_summary.json").read_text())
    m3 = json.loads((PROC / "module03_spain_smi" / "module03_summary.json").read_text())
    m4 = json.loads((PROC / "module04_reforma_laboral" / "module04_summary.json").read_text())
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())
    manifest = json.loads((PROC / "harvest_manifest.json").read_text())

    eu_cs = pd.read_csv(PROC / "module02_oecd_eu" / "oecd_eu_38country_labor_scorecard_2022_2024.csv")
    q_ref = pd.read_csv(PROC / "module04_reforma_laboral" / "spain_reforma_laboral_quarterly_2014_2026.csv")

    q_trim = q_ref[[
        "period", "year", "quarter", "prv_temp_pct", "pub_temp_pct", "prv_disc_pct",
        "prv_perm_pct", "prv_precarious_combined_pct", "prv_indef_disc_k",
        "eff_weekly_hours_private", "eff_weekly_hours_public",
        "underemp_indef_k", "underemp_temp_k",
        "underemp_rate_among_indef_pct", "underemp_total_rate_pct", "underemp_indef_share_of_underemp_pct",
        "unemp_youth_lt25_pct",
    ]].round(2)

    payload = clean_json({
        "meta": {
            "investigation": "#17",
            "version": "2.0",
            "title": "Minimum Wages, Labor-Market Duality & Youth Unemployment",
            "n_raw_sources": len(manifest["sources"]),
            "sources": list(manifest["sources"].keys()),
        },
        "module02": {
            "n_economies": m2["n_economies_primary"],
            "n_archetype_table": m2["n_archetype_table_economies"],
            "n_statutory_oecd_mw": m2["n_statutory_oecd_mw"],
            "spain_kaitz_denominators": m2["spain_kaitz_denominators"],
            "vintage_notes": m2["vintage_notes"],
            "archetype_summary": m2["archetype_summary"],
            "cross_tests": m2["cross_sectional_tests_2022_2024"],
            "twfe_tests": m2["twfe_panel_tests"],
            "germany_2015": m2["germany_2015_mw_benchmark"],
            "scorecard_38": json.loads(eu_cs.round(3).to_json(orient="records")),
        },
        "module03": {
            "smi_trajectory": m3["smi_trajectory"],
            "national": m3["spain_national_snapshot"],
            "high_bite_top5": m3["high_bite_top5"],
            "low_bite_bottom5": m3["low_bite_bottom5"],
            "power_audit": m3["power_audit"],
            "first_stage": m3["first_stage_wage_compression"],
            "pre_trends": m3["pre_trend_placebo_2014_2018"],
            "immediate_18_19": m3["immediate_did_2018_2019"],
            "cumulative_18_25": m3["cumulative_did_2018_2025"],
            "robustness": m3["pretrend_adjusted_robustness"],
            "wls": m3["wls_employment_weighted"],
            "ccaa_scorecard": m3["ccaa_scorecard"],
            "event_study": m3["event_study"],
        },
        "module04": {
            "decomp_2021_2025": m4["decomposition_2021_2025"],
            "decomp_2019_2025": m4["decomposition_2019_2025"],
            "snapshot_2026_ytd": m4["snapshot_2026_ytd"],
            "hours_negative_controls": m4["hours_negative_controls"],
            "seasonal_fd": m4["seasonal_amplitude_fijo_discontinuo"],
            "its_hac4": m4["its_structural_break_hac4"],
            "its_robustness_grid": m4["its_robustness_grid"],
            "ccaa_pub_prv_2025": m4["ccaa_public_vs_private_2025"],
            "annual_series": m4["annual_series"],
            "quarterly_series": json.loads(q_trim.to_json(orient="records")),
        },
        "module05": {
            "anchors": m5["anchors"],
            "architectures": m5["architectures"],
            "weight_profiles": m5["weight_profiles"],
            "scenarios": m5["scenarios"],
            "kaitz_sweep": m5["kaitz_sweep_curve"],
        },
    })

    raw_json = json.dumps(payload, indent=2, allow_nan=False)
    (WEB / "data.json").write_text(raw_json, encoding="utf-8")
    shutil.copy2(WEB / "data.json", DOCS / "data.json")
    if (WEB / "index.html").exists():
        shutil.copy2(WEB / "index.html", DOCS / "index.html")
    print(f"[EXPORTED v2.0] web/data.json ({len(raw_json)/1024:.1f} KB, allow_nan=False) mirrored to docs/minimum-wage-labor-duality-audit/")


if __name__ == "__main__":
    main()
