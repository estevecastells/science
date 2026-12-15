#!/usr/bin/env python3
"""
Module 08 — Interactive 3Dmol.js Web Atlas Data Exporter & Mirror Synchronizer
(`11-cholu-bilayer-physics-design`).

Bundles all real computed outputs from Modules 01–06 + compact final explicit-POPC
MD PDB snapshots (heavy-atom protein + ligand) into `web/data.json` and mirrors
`web/` byte-identically to `docs/cholu-bilayer-physics-design/`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
PROC = ROOT / "data" / "processed"
MD_DIR = PROC / "md_results"
WEB_DIR = ROOT / "web"
DOCS_DIR = REPO / "docs" / "cholu-bilayer-physics-design"
WEB_DIR.mkdir(parents=True, exist_ok=True)


def strip_hydrogens_pdb(pdb_text: str) -> str:
    """Keep only protein + ligand heavy atoms for super-fast 3Dmol.js browser loading."""
    out = []
    for ln in pdb_text.splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            elem = ln[76:78].strip() if len(ln) >= 78 else ""
            aname = ln[12:16].strip()
            if elem == "H" or (not elem and aname.startswith("H")):
                continue
            out.append(ln)
        elif ln.startswith(("TER", "END")):
            out.append(ln)
    return "\n".join(out) + "\n"


def main() -> None:
    m1 = json.loads((PROC / "module01_summary.json").read_text(encoding="utf-8"))
    m2 = json.loads((PROC / "module02_scaffold_ml_metrics.json").read_text(encoding="utf-8"))
    m3 = json.loads((PROC / "module03_denovo_and_docking.json").read_text(encoding="utf-8"))
    m4 = json.loads((PROC / "module04_boltz2_2026_benchmark.json").read_text(encoding="utf-8"))
    m6 = json.loads((PROC / "module06_master_analysis.json").read_text(encoding="utf-8"))

    # Select 1 representative completed MD snapshot per system (prefer r1) for interactive 3Dmol.js viewer
    md_snapshots: dict[str, dict[str, Any]] = {}
    md_timeseries: dict[str, list[dict[str, Any]]] = {}
    if MD_DIR.exists():
        for mp in sorted(MD_DIR.rglob("metrics.json")):
            d = json.loads(mp.read_text(encoding="utf-8"))
            sys_key = f"{d['receptor_key']}__{d['ligand_id']}"
            smd_obj = d.get("smd") or {}
            md_timeseries.setdefault(sys_key, []).append({
                "job_id": d["job_id"],
                "seed": d["seed"],
                "prod_ns": d["prod_ns"],
                "com_drift_A": d["com_drift_timeseries_A"],
                "lig_rmsd_A": d["rmsd_timeseries_A"],
                "mmgbsa_dG": d["mmgbsa"]["mmgbsa_dG_mean_kcal_mol"],
                "mmgbsa_sem": d["mmgbsa"].get("mmgbsa_dG_block_sem_kcal_mol"),
                "min_img_A": d.get("min_periodic_image_dist_A"),
                "min_z_img_A": d.get("min_z_periodic_image_dist_A"),
                "smd_work": smd_obj.get("smd_work_kcal_mol"),
                "smd_fmax": smd_obj.get("smd_fmax_pN"),
                "smd_dz_A": smd_obj.get("smd_delta_z_actual_A"),
                "smd_extracted": smd_obj.get("smd_extracted_flag"),
                "dissociated": d["dissociated_flag"],
            })
            pdb_p = mp.parent / "final_complex.pdb"
            if pdb_p.exists() and (sys_key not in md_snapshots or d["job_id"].endswith("__r1")):
                md_snapshots[sys_key] = {
                    "job_id": d["job_id"],
                    "receptor_key": d["receptor_key"],
                    "ligand_id": d["ligand_id"],
                    "ligand_name": d["ligand_name"],
                    "role": d["role"],
                    "prod_ns": d["prod_ns"],
                    "mmgbsa_dG": d["mmgbsa"]["mmgbsa_dG_mean_kcal_mol"],
                    "com_drift_A": d["ligand_com_drift_mean_2nd_A"],
                    "min_img_A": d.get("min_periodic_image_dist_A"),
                    "dissociated": d["dissociated_flag"],
                    "pdb": strip_hydrogens_pdb(pdb_p.read_text(encoding="utf-8")),
                }

    # Compact lead tables for interactive filtering in browser
    def slim_lead(x: dict[str, Any]) -> dict[str, Any]:
        keys = [
            "id", "name", "smiles", "inchikey", "family", "reaction", "reactant_1_name", "reactant_2_name",
            "is_soft_drug", "has_acid_mantle_pyridine", "mw", "clogp", "tpsa", "fsp3", "qed", "sa_score",
            "c_derm_aq_uM", "oem_top_aq", "oem_top_aq_exp", "n_basic_amines",
            "trpm8_p_agonist", "trpm8_pred_pEC50", "chrm3_pred_pKi", "hrh1_pred_pKi", "herg_pred_pIC50",
            "max_tanimoto_trpm8", "max_tanimoto_mrgprx2", "dock_9pb5", "dock_7s8o", "dock_9wvx", "dock_4u15",
        ]
        out = {}
        for k in keys:
            if k in x and x[k] is not None:
                v = x[k]
                if isinstance(v, dict) and "pose_sdf" in v:
                    v = {dk: dv for dk, dv in v.items() if dk != "pose_sdf"}
                out[k] = v
        return out

    payload = {
        "schema": "11-cholu-bilayer-physics-design-web-v2",
        "title": "Beyond Static Co-Folding in Cholinergic Urticaria — Explicit-Bilayer Physics & De Novo Design Atlas (v2.0)",
        "module01": m1,
        "module02": m2,
        "module03": {
            "enumeration_counts": m3["enumeration_counts"],
            "redocking_validation": m3["redocking_validation"],
            "ws12_6nr2_experimental_pose": {
                k: v for k, v in (m3.get("ws12_6nr2_experimental_pose") or {}).items() if k != "pose_sdf"
            },
            "trpm8_benchmarks": [slim_lead(x) for x in m3["trpm8_benchmarks"][:12]],
            "mrgprx2_benchmarks": [slim_lead(x) for x in m3["mrgprx2_benchmarks"]],
            "track_a_top_leads": [slim_lead(x) for x in m3["track_a_top_leads"][:40]],
            "track_b_top_leads": [slim_lead(x) for x in m3["track_b_top_leads"][:40]],
            "fda_top_trpm8": [slim_lead(x) for x in m3["fda_top_trpm8"][:15]],
            "fda_top_mrgprx2": [slim_lead(x) for x in m3["fda_top_mrgprx2"][:15]],
        },
        "module04": m4,
        "module06_md_summary": m6["module05_explicit_popc_md_summary"],
        "md_timeseries": md_timeseries,
        "md_snapshots_3d": md_snapshots,
    }
    data_path = WEB_DIR / "data.json"
    data_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"[08] Wrote {data_path} ({data_path.stat().st_size / 1e6:.2f} MB | {len(md_snapshots)} 3D explicit-POPC MD snapshots)")

    # Mirror web/ -> docs/cholu-bilayer-physics-design/ byte-identically if web/index.html exists
    if (WEB_DIR / "index.html").exists():
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        for fn in ["index.html", "data.json"]:
            src = WEB_DIR / fn
            if src.exists():
                shutil.copy2(src, DOCS_DIR / fn)
        print(f"[08] Mirrored web/ -> {DOCS_DIR} byte-identically.")


if __name__ == "__main__":
    main()
