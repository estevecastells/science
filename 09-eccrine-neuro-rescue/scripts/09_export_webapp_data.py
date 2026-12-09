#!/usr/bin/env python3
"""
Module 09 (09-eccrine-neuro-rescue):
Exports strict RFC-8259 JSON (`eccrine_neuro_rescue_v1.json`, allow_nan=False),
7 publication figures, and equilibrated OpenMM MD + raw Boltz-2 3D structures
into BOTH `09-eccrine-neuro-rescue/web/` and `docs/eccrine-neuro-rescue/` (byte-identical mirror).
"""
from __future__ import annotations

import json
import math
import shutil
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
FIG = ROOT / "figures"
WEB_LOCAL = ROOT / "web"
WEB_DOCS = ROOT.parent / "docs" / "eccrine-neuro-rescue"


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return obj


def df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return sanitize_json(df.where(pd.notna(df), None).to_dict(orient="records"))


def main() -> None:
    m1 = json.loads((OUT / "module01_neuro_eccrine_summary.json").read_text())
    m2 = json.loads((OUT / "module02_lincs_faers_summary.json").read_text())
    m6 = json.loads((OUT / "module06_integrated_rescue_summary.json").read_text())
    manifest = json.loads((OUT / "boltz2_rescue_manifest.json").read_text())

    p192 = pd.read_csv(OUT / "gse192832_axis_b2_hyperkeratosis_panel.csv")
    drg_rep = pd.read_csv(OUT / "human_drg_specificity_and_gse168243_replication.csv")
    inter = pd.read_csv(OUT / "tricellular_eccrine_mast_drg_interactome.csv")
    faers = pd.read_csv(OUT / "faers_chembl_axis_b_neuro_eccrine_audit.csv")
    vest = pd.read_csv(OUT / "chrm3_vs_chrm2_allosteric_vestibule_map.csv")
    s1 = pd.read_csv(OUT / "suite1_ternary_chrm3_vs_chrm2_audit.csv")
    s2 = pd.read_csv(OUT / "suite2_mrgprx2_vs_chrm3_topical_screen.csv")
    bench = pd.read_csv(OUT / "boltz2_external_chembl_benchmark.csv")
    md_sc = pd.read_csv(OUT / "openmm_md_scorecard.csv")
    traj = pd.read_csv(OUT / "openmm_md_trajectories.csv")
    mat = pd.read_csv(OUT / "axis_b_integrated_therapeutic_matrix.csv")

    # Compact per-complex trajectory series (even frames fi=2,4,...,200 -> 100/100 points with valid non-null e_total_kcal!)
    traj_compact: dict[str, dict[str, list[Any]]] = {}
    for jid, grp in traj.groupby("job_id"):
        g = grp.sort_values("time_ns").iloc[1::2]
        traj_compact[str(jid)] = {
            "time_ns": [round(float(x), 2) for x in g["time_ns"]],
            "lig_rmsd_a": [round(float(x), 3) for x in g["lig_heavy_rmsd_a"]],
            "prot_rmsd_a": [round(float(x), 3) for x in g["prot_ca_rmsd_a"]],
            "clashes_2p5": [int(x) for x in g["n_clashes_lt_2p5a"]],
            "e_total_kcal": [round(float(x), 2) if pd.notna(x) else None for x in g["e_total_kcal"]],
        }

    # Copy all 12 equilibrated OpenMM MD PDBs + key raw Boltz-2 CIFs (including EP262 before/after MD!)
    struct_entries = []
    for base in (WEB_LOCAL, WEB_DOCS):
        (base / "data").mkdir(parents=True, exist_ok=True)
        (base / "figures").mkdir(parents=True, exist_ok=True)
        (base / "structures").mkdir(parents=True, exist_ok=True)

    md_tar = ROOT / "data" / "structures" / "openmm_md_final_pdbs.tar.gz"
    boltz_tar = ROOT / "data" / "structures" / "boltz2_rescue_cifs.tar.gz"
    if md_tar.exists():
        with tarfile.open(md_tar, "r:gz") as tf:
            for member in tf.getmembers():
                if member.name.endswith(".pdb"):
                    data = tf.extractfile(member).read()
                    fn = Path(member.name).name
                    (WEB_LOCAL / "structures" / fn).write_bytes(data)
                    (WEB_DOCS / "structures" / fn).write_bytes(data)
                    jid = fn.replace("_md_final.pdb", "")
                    r = md_sc[md_sc["job_id"] == jid]
                    if not r.empty:
                        row0 = r.iloc[0]
                        if not bool(row0["covalent_topology_verified"]):
                            q_tag = " [QUARANTINED: ACh bug + stereo inv]"
                        elif not bool(row0.get("stereochemistry_3d_verified", True)):
                            q_tag = " [Boltz-2 3D STEREO-INV]"
                        else:
                            q_tag = ""
                        label = f"{row0['ligand_name']} @ {row0['receptor']} (20 ns OpenMM MD){q_tag}"
                    else:
                        label = jid
                    struct_entries.append({"id": jid + "_md", "file": f"structures/{fn}", "format": "pdb", "label": label, "stage": "OpenMM_20ns_MD"})
    if boltz_tar.exists():
        # Extract raw Boltz-2 CIFs for the 12 MD targets so users can toggle BEFORE vs AFTER explicit MD in 3Dmol.js!
        md_jids = set(md_sc["job_id"].tolist())
        with tarfile.open(boltz_tar, "r:gz") as tf:
            for member in tf.getmembers():
                fn = Path(member.name).name
                jid = fn.replace(".cif", "")
                if jid in md_jids:
                    data = tf.extractfile(member).read()
                    (WEB_LOCAL / "structures" / fn).write_bytes(data)
                    (WEB_DOCS / "structures" / fn).write_bytes(data)
                    r = md_sc[md_sc["job_id"] == jid]
                    if not r.empty:
                        row0 = r.iloc[0]
                        s_tag = "" if bool(row0.get("stereochemistry_3d_verified", True)) else " [3D STEREO-INV]"
                        label = f"{row0['ligand_name']} @ {row0['receptor']} (Raw Boltz-2){s_tag}"
                    else:
                        label = jid
                    struct_entries.append({"id": jid + "_raw", "file": f"structures/{fn}", "format": "cif", "label": label, "stage": "Raw_Boltz2"})

    # Copy all 7 figures
    for fig_p in sorted(FIG.glob("fig*.png")):
        shutil.copy2(fig_p, WEB_LOCAL / "figures" / fig_p.name)
        shutil.copy2(fig_p, WEB_DOCS / "figures" / fig_p.name)

    payload = sanitize_json({
        "schema": "09-eccrine-neuro-rescue-v1.1",
        "headline_metrics": {
            "gse192832_biopsies": m1["gse192832_axis_b2"]["n_samples_total"],
            "gse249746_human_drg_neurons": m1["human_drg_and_tricellular"]["gse249746_n_qc_neurons"],
            "gse168243_replication_nuclei": m1["human_drg_and_tricellular"]["gse168243_n_qc_nuclei"],
            "drg_replication_rho_heldout": m1["human_drg_and_tricellular"]["cross_cohort_drg_replication"]["heldout_pn_vs_ltmr_delta_spearman_rho"],
            "drg_replication_p_heldout": m1["human_drg_and_tricellular"]["cross_cohort_drg_replication"]["heldout_pn_vs_ltmr_delta_p"],
            "drg_replication_rho": m1["human_drg_and_tricellular"]["cross_cohort_drg_replication"]["heldout_pn_vs_ltmr_delta_spearman_rho"],
            "drg_replication_p": m1["human_drg_and_tricellular"]["cross_cohort_drg_replication"]["heldout_pn_vs_ltmr_delta_p"],
            "faers_reports_total": m2["faers_chembl_audit"]["faers_denominators"]["total_reports"],
            "faers_drugs_audited": m2["faers_chembl_audit"]["n_drugs_audited"],
            "boltz2_complexes_total": m6["boltz2_total_completed"],
            "boltz2_cifs_archived": m6["boltz2_cifs_archived"],
            "boltz2_3d_chiral_inverted_n": m6["boltz2_stereochemistry_audit"]["cif_3d_stereochemistry_audit"]["n_tetrahedral_chiral_inverted"],
            "boltz2_3d_fully_assigned_chiral_n": m6["boltz2_stereochemistry_audit"]["cif_3d_stereochemistry_audit"]["n_fully_assigned_chiral"],
            "boltz2_3d_chiral_inversion_pct": m6["boltz2_stereochemistry_audit"]["cif_3d_stereochemistry_audit"]["tetrahedral_inversion_rate_pct"],
            "openmm_md_complexes_run": m6["openmm_explicit_md_summary"]["n_complexes_run"],
            "openmm_md_complexes_verified": m6["openmm_explicit_md_summary"]["n_complexes_covalently_verified"],
            "openmm_md_complexes_stereo_verified": m6["openmm_explicit_md_summary"]["n_complexes_cov_and_stereo_verified"],
            "openmm_md_total_ns_run": m6["openmm_explicit_md_summary"]["total_production_ns_run"],
            "openmm_md_total_ns_verified": m6["openmm_explicit_md_summary"]["total_production_ns_verified"],
            "openmm_md_total_ns_stereo_verified": m6["openmm_explicit_md_summary"]["total_production_ns_cov_and_stereo_verified"],
            "orthosteric_conservation_pct": manifest["vestibule_structural_audit"]["orthosteric_conservation_pct"],
            "vestibule_conservation_pct": manifest["vestibule_structural_audit"]["allosteric_vestibule_conservation_pct"],
        },
        "axis_b1_b2": {
            "gse192832_panel": df_to_records(p192),
            "aqp5_dilution_audit": m1["gse192832_axis_b2"]["aqp5_dilution_controlled_audit"],
            "aqp5_epidermal_confounding": m1["gse305684_and_gse130973"]["gse130973_aqp5_epidermal_confounding"],
            "orthogonality": m1["gse192832_axis_b2"]["cross_disease_orthogonality"],
        },
        "human_drg_tricellular": {
            "subtype_receptor_matrix": m1["human_drg_and_tricellular"]["key_drg_subtype_receptor_matrix"],
            "cross_cohort_replication": m1["human_drg_and_tricellular"]["cross_cohort_drg_replication"],
            "replication_table": df_to_records(drg_rep),
            "interactome_edges": df_to_records(inter),
        },
        "lincs_faers": {
            "lincs_summary": m2["lincs_l1000"],
            "faers_table": df_to_records(faers.drop(columns=["smiles"], errors="ignore")),
            "faers_summary": m2["faers_chembl_audit"],
        },
        "structural_boltz2": {
            "vestibule_audit": manifest["vestibule_structural_audit"],
            "vestibule_map": df_to_records(vest),
            "stereochemistry_3d_audit": m6["boltz2_stereochemistry_audit"],
            "external_chembl_benchmark": m6["boltz2_external_chembl_benchmark"],
            "benchmark_points": df_to_records(bench),
            "suite1_ternary_table": df_to_records(s1),
            "suite2_mrgprx2_table": df_to_records(s2),
        },
        "openmm_md": {
            "meta": m6["openmm_explicit_md_summary"]["meta"],
            "summary": {k: v for k, v in m6["openmm_explicit_md_summary"].items() if k != "scorecard"},
            "scorecard": df_to_records(md_sc),
            "trajectories": traj_compact,
            "structures_3d": struct_entries,
        },
        "therapeutic_matrix": df_to_records(mat),
    })

    raw_json = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (WEB_LOCAL / "data" / "eccrine_neuro_rescue_v1.json").write_text(raw_json, encoding="utf-8")
    (WEB_DOCS / "data" / "eccrine_neuro_rescue_v1.json").write_text(raw_json, encoding="utf-8")
    print(f"=== MODULE 09 COMPLETE: Exported strict RFC-8259 eccrine_neuro_rescue_v1.json ({len(raw_json)/1024:.1f} KB) + {len(struct_entries)} 3D structures + 7 figures ===")


if __name__ == "__main__":
    main()
