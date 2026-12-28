#!/usr/bin/env python3
"""
Module 08 — Interactive Web Atlas Data Exporter
(`12-austrian-monetary-audit`).

Bundles verified summary metrics, historical time series, country-level scatter
arrays, impulse-response curves, Argentina monthly forensic series, and calibrated
simulator anchor constants into `web/data.json` and mirrors the built web app to
`../docs/austrian-monetary-audit/`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
PROC = ROOT / "data" / "processed"
WEB_DIR = ROOT / "web"
DOCS_DIR = REPO / "docs" / "austrian-monetary-audit"
WEB_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    recs = df.to_dict(orient="records")
    out = []
    for r in recs:
        cr = {}
        for k, v in r.items():
            if pd.isna(v):
                cr[k] = None
            elif isinstance(v, float):
                cr[k] = round(v, 4)
            else:
                cr[k] = v
        out.append(cr)
    return out


def main() -> None:
    manifest = json.loads((PROC / "harvest_manifest.json").read_text())
    m2 = json.loads((PROC / "module02_jst" / "module02_jst_results.json").read_text())
    m3 = json.loads((PROC / "module03_global" / "module03_global_results.json").read_text())
    m4 = json.loads((PROC / "module04_shock_argentina" / "module04_shock_argentina_results.json").read_text())
    m5 = json.loads((PROC / "module05_simulator" / "module05_simulator_results.json").read_text())

    # Compact verified series for interactive charts
    lr_df = pd.read_csv(PROC / "module03_global" / "friedman_longrun_1980_2024.csv")[
        ["iso3", "country", "region", "income_level", "n_yrs", "excess_m_lr", "ln_cpi_lr"]
    ]
    cc_df = pd.read_csv(PROC / "module03_global" / "state_size_country_means.csv")[
        ["iso3", "country", "income_level", "gov_exp_gdp", "rule_of_law", "gdp_pc_g", "conv_adj_growth", "ln_cpi"]
    ]
    ar_df = pd.read_csv(PROC / "module04_shock_argentina" / "argentina_forensic_monthly.csv")
    ar_cols = [
        "month", "ipc_general_mom_pct", "ipc_nucleo_mom_pct", "ipc_regulados_mom_pct",
        "bcra_cpi_mom", "bcra_cpi_yoy", "bcra_rem_12m_exp",
        "fiscal_primary_real_nov23_ars_b", "fiscal_financial_real_nov23_ars_b",
        "base_real_nov23_idx", "broad_liab_real_nov23_idx",
        "emae_idx_nov23", "real_ripte_idx_nov23", "real_priv_credit_idx_nov23",
        "itcrm_multilateral", "bcra_reserves_usd_m",
    ]
    ar_sub = ar_df[ar_df["month"] >= "2019-01"][ar_cols]

    mad_df = pd.read_csv(PROC / "module03_global" / "maddison_peers_1870_2022.csv")
    mad_sub = mad_df[mad_df["iso3"].isin(["ARG", "USA", "AUS", "ESP", "CHL", "CHE"]) & (mad_df["year"] >= 1890)]

    lp_iv_df = pd.read_csv(PROC / "module02_jst" / "lp_trilemma_iv_irf.csv")
    lp_cred_df = pd.read_csv(PROC / "module02_jst" / "lp_credit_shock_irf.csv")
    sim_df = pd.read_csv(PROC / "module05_simulator" / "structural_simulations_40q.csv")

    payload = {
        "meta": {
            "project": "12-austrian-monetary-audit",
            "title": "Sound Money, Credit Cycles & Shock Stabilization — Four-Scale Empirical Atlas",
            "harvested_utc": manifest["harvested_utc"],
            "datasets": {
                "jst_rows": manifest["datasets"]["jst_macrohistory"]["rows"],
                "wb_countries": manifest["datasets"]["world_bank_wdi"]["countries"],
                "weo_countries": manifest["datasets"]["imf_weo"]["countries"],
                "argentina_months": manifest["datasets"]["argentina_hf"]["n_months"],
                "argentina_max_month": manifest["datasets"]["argentina_hf"]["max_month"],
            },
        },
        "module02_jst": m2,
        "module03_global": m3,
        "module04_shock_argentina": m4,
        "module05_simulator": m5,
        "series": {
            "friedman_longrun": clean_records(lr_df),
            "state_size_countries": clean_records(cc_df),
            "argentina_monthly": clean_records(ar_sub),
            "maddison_peers": clean_records(mad_sub),
            "lp_trilemma_iv": clean_records(lp_iv_df),
            "lp_credit_shock": clean_records(lp_cred_df),
            "simulator_40q": clean_records(sim_df),
        },
    }

    out_json = WEB_DIR / "data.json"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    size_kb = out_json.stat().st_size / 1024.0
    print(f"Exported {out_json.relative_to(ROOT)} ({size_kb:.1f} KB)")

    # Mirror data.json (and index.html if present) to docs/austrian-monetary-audit/
    shutil.copy2(out_json, DOCS_DIR / "data.json")
    if (WEB_DIR / "index.html").exists():
        shutil.copy2(WEB_DIR / "index.html", DOCS_DIR / "index.html")
        print(f"Mirrored web app -> {DOCS_DIR.relative_to(REPO)}")


if __name__ == "__main__":
    main()
