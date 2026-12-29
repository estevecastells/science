#!/usr/bin/env python3
"""
Module 08 (#16 Energy, Nuclear & Grid Audit, v2.0):
Export strict RFC-8259 JSON (allow_nan=False) for the 6-tab Interactive Web Atlas
and mirror web/index.html + web/data.json byte-for-byte to docs/energy-nuclear-grid-audit/.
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
DOCS = ROOT.parent / "docs" / "energy-nuclear-grid-audit"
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
    return clean_obj(pd.read_csv(p).to_dict(orient="records"))


def main() -> None:
    print("=== Module 08 (#16 Energy, v2.0): Exporting Web Atlas data.json & Mirroring to docs/ ===")
    m2 = json.loads((PROC / "module02_europe" / "module02_summary.json").read_text())
    m3 = json.loads((PROC / "module03_germany_france" / "module03_summary.json").read_text())
    m4 = json.loads((PROC / "module04_spain_ree" / "module04_summary.json").read_text())
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())
    manifest = json.loads((PROC / "harvest_manifest.json").read_text())

    deu = m3["germany_atomausstieg"]
    sp_h = m4["hourly_2024_duck_curve"]
    bo = m4["april_28_2025_blackout_operacion_reforzada"]
    sim_b = m5["scenarios"]["empirical_baseline"]["results"]
    sim_bb = m5["scenarios"]["bess_breakthrough_nuc_overrun"]["results"]
    sim_cg = m5["scenarios"]["cheap_gas_low_carbon_price"]["results"]

    payload = clean_obj({
        "meta": {
            "id": "16-energy-nuclear-grid-audit",
            "title": "Nuclear Baseload, Intermittent Renewables & Industrial Grid Costs",
            "version": "v2.0",
            "date": "December 2026",
            "n_raw_files": len(manifest["sources"]),
        },
        "kpis": {
            "eu_below_100_firm_share": f"{m2['test1_carbon_decarbonization']['n_below_100_with_firm_ge_50']}/{m2['test1_carbon_decarbonization']['n_grids_below_100']}",
            "global_below_100_firm_share": f"{m2['global_major_grids_benchmark']['n_below_100_with_firm_ge_50']}/{m2['global_major_grids_benchmark']['n_below_100_gco2']}",
            "r_firm_co2": m2["test1_carbon_decarbonization"]["r_firm_low_carbon_vs_co2"],
            "deu_vs_fra_co2_ratio": deu["deu_vs_fra_co2_ratio_2024"],
            "deu_co2_2024": deu["co2_2024_g_kwh"],
            "fra_co2_2024": deu["fra_co2_2024_g_kwh"],
            "deu_trade_2010_twh": deu["net_elec_imports_2010_twh"],
            "deu_trade_2017_twh": deu["net_elec_imports_2017_twh"],
            "deu_trade_2024_twh": deu["net_elec_imports_2024_twh"],
            "deu_trade_swing_1024": deu["trade_swing_2010_to_2024_twh"],
            "deu_trade_swing_1724": deu["trade_swing_2017_to_2024_twh"],
            "esp_2024_hrs_le0": sp_h["hours_le_0_eur_2024"],
            "esp_2024_solar_disc_pct": sp_h["solar_cannibalization_discount_pct"],
            "esp_2024_eve_mid_ratio": sp_h["evening_to_midday_ratio_2024"],
            "esp_2025_post_bo_ccgt_yoy": bo["ccgt_may_oct_yoy_pct"],
            "hybrid_lfscoe_base": sim_b["lto_noak_nuclear_vre_hybrid"]["lfscoe_total_eur_mwh"],
            "greenfield_lfscoe_base": sim_b["greenfield_noak_nuclear_vre"]["lfscoe_total_eur_mwh"],
            "vre_bess_lfscoe_base": sim_b["vre_plus_bess_95pct"]["lfscoe_total_eur_mwh"],
            "foak_lfscoe_base": sim_b["foak_new_nuclear_heavy"]["lfscoe_total_eur_mwh"],
            "vre_bess_breakthrough": sim_bb["vre_plus_bess_95pct"]["lfscoe_total_eur_mwh"],
            "greenfield_overrun": sim_bb["greenfield_noak_nuclear_vre"]["lfscoe_total_eur_mwh"],
            "foak_overrun": sim_bb["foak_new_nuclear_heavy"]["lfscoe_total_eur_mwh"],
            "vre_gas_cheap_gas": sim_cg["vre_plus_gas_backup"]["lfscoe_total_eur_mwh"],
        },
        "module02": {
            "summary": m2,
            "europe32": df_to_records(PROC / "module02_europe" / "europe_32country_grid_scorecard_2023_2024.csv"),
            "archetypes": m2["archetype_summary"],
            "global_major": df_to_records(PROC / "module02_europe" / "global_major_grids_2023_2024.csv"),
        },
        "module03": {
            "summary": m3,
            "scorecard9": m3["scorecard_9countries"],
            "trajectories": df_to_records(PROC / "module03_germany_france" / "peer_trajectories_2005_2024.csv"),
        },
        "module04": {
            "summary": m4,
            "annual_mix": df_to_records(PROC / "module04_spain_ree" / "spain_ree_annual_mix_2014_2025.csv"),
            "duck_curve": df_to_records(PROC / "module04_spain_ree" / "spain_ree_hourly_duck_curve_2024_2025.csv"),
            "monthly_2024": df_to_records(PROC / "module04_spain_ree" / "spain_ree_2024_monthly_prices_and_mix.csv"),
            "counterfactual": m4["nuclear_closure_counterfactual"],
        },
        "module05": {
            "anchors": m5["anchors"],
            "architectures": m5["architectures"],
            "scenarios": m5["scenarios"],
            "vre_curve": m5["vre_penetration_curve"],
        },
        "provenance": [
            {"file": fn, "bytes": meta["bytes"], "sha256": meta["sha256"][:16], "url": meta["url"]}
            for fn, meta in sorted(manifest["sources"].items())
        ],
    })

    out_str = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (WEB / "data.json").write_text(out_str, encoding="utf-8")
    shutil.copy2(WEB / "data.json", DOCS / "data.json")
    if (WEB / "index.html").exists():
        shutil.copy2(WEB / "index.html", DOCS / "index.html")
    print(f"  Exported & mirrored v2.0 data.json ({len(out_str) / 1024:.1f} KB) -> {DOCS}")


if __name__ == "__main__":
    main()
