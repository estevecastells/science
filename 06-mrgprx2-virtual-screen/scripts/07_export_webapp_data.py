#!/usr/bin/env python3
"""Step 7 — Export compact static JSON payloads for the live 3Dmol.js browser app
at docs/mrgprx2-screen/data/ (100% static GitHub Pages — zero backend servers)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CURATED = ROOT / "data" / "curated"
WEB_DATA = ROOT.parent / "docs" / "mrgprx2-screen" / "data"
WEB_DATA.mkdir(parents=True, exist_ok=True)


def main() -> None:
    master = pd.read_csv(CURATED / "master_drug_screen.csv")
    faers = pd.read_csv(CURATED / "faers_prospective_validation.csv")
    summary = json.loads((CURATED / "screen_summary_stats.json").read_text())
    bench = json.loads((CURATED / "ml_scaffold_cv_benchmarks.json").read_text())
    redock = json.loads((CURATED / "receptor_prep_and_redock.json").read_text())

    faers_map = {}
    for _, r in faers.iterrows():
        if pd.notna(r.get("faers_mc_ror")) and r.get("faers_total", 0) >= 25:
            faers_map[str(r["molecule_chembl_id"])] = {
                "ror": round(float(r["faers_mc_ror"]), 2),
                "n": int(r["faers_total"]),
                "grp": str(r["validation_group"]),
            }

    # Export compact array-of-objects table for ALL cleanly docked clinical drugs (~2,850 rows -> ~480 KB JSON)
    d = master.dropna(subset=["vina_mrgprx2_ens_mean"]).copy()
    d = d.sort_values("vina_mrgprx2_ens_mean", ascending=True).reset_index(drop=True)

    rows = []
    for _, r in d.iterrows():
        cid = str(r["molecule_chembl_id"])
        fm = faers_map.get(cid)
        rows.append({
            "id": cid,
            "name": str(r["pref_name"]) if pd.notna(r["pref_name"]) and str(r["pref_name"]).strip() else cid,
            "ph": int(r["max_phase"]),
            "chg": str(r["charge_class"]),
            "v_ens": round(float(r["vina_mrgprx2_ens_mean"]), 2),
            "v_7s8o": round(float(r["vina_mrgprx2_7s8o"]), 2),
            "v_7vdh": round(float(r["vina_mrgprx2_7vdh"]), 2),
            "v_m3": round(float(r["vina_chrm3_4u15"]), 2) if pd.notna(r["vina_chrm3_4u15"]) else None,
            "v_h1": round(float(r["vina_hrh1_3rze"]), 2) if pd.notna(r["vina_hrh1_3rze"]) else None,
            "dyad": round(float(r["dist_catN_dyad_a"]), 1) if float(r["dist_catN_dyad_a"]) < 50 else None,
            "hyd": int(r["hydro_contacts_4p5a"]),
            "ml_mrg": round(float(r["ml_mrgprx2_prob"]), 3) if pd.notna(r["ml_mrgprx2_prob"]) else None,
            "ml_m3": round(float(r["ml_chrm3_pchembl"]), 2) if pd.notna(r["ml_chrm3_pchembl"]) else None,
            "ml_herg": round(float(r["ml_herg_pchembl"]), 2) if pd.notna(r["ml_herg_pchembl"]) else None,
            "periph": round(float(r["ml_peripheral_prob"]), 2) if pd.notna(r["ml_peripheral_prob"]) else None,
            "ad": round(float(r["ad_sim_mrgprx2"]), 2) if pd.notna(r["ad_sim_mrgprx2"]) else None,
            "pains": bool(r["pains_alert"]),
            "par": bool(r["passes_antagonist_pareto"]),
            "known": bool(r["is_known_pseudoallergen"]),
            "ag_s": round(float(r["agonist_risk_score"]), 2) if pd.notna(r["agonist_risk_score"]) else None,
            "par_s": round(float(r["antagonist_pareto_score"]), 2) if pd.notna(r["antagonist_pareto_score"]) else None,
            "faers_ror": fm["ror"] if fm else None,
            "faers_n": fm["n"] if fm else None,
        })

    (WEB_DATA / "screen_table.json").write_text(json.dumps(rows, separators=(",", ":")))
    shutil.copy2(CURATED / "top_poses_3d.json", WEB_DATA / "top_poses_3d.json")
    (WEB_DATA / "summary.json").write_text(json.dumps({
        "screen_stats": summary,
        "ml_benchmarks": bench,
        "redock": {k: v["redock_validation"] for k, v in redock.items()},
    }, indent=2))

    # Also mirror web app into 06-mrgprx2-virtual-screen/web/
    local_web = ROOT / "web"
    local_web.mkdir(exist_ok=True)
    src_html = ROOT.parent / "docs" / "mrgprx2-screen" / "index.html"
    if src_html.exists():
        shutil.copy2(src_html, local_web / "index.html")
    print(f"Exported {len(rows):,} docked drugs + 3D poses + summary to {WEB_DATA}")


if __name__ == "__main__":
    main()
