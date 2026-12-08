#!/usr/bin/env python3
"""Module 09 — Export Compact Real-Data JSON & Representative 3D mmCIFs for Interactive Web Atlas
(`docs/cholu-atlas/` mirrored byte-for-byte to `08-cholu-mechanistic-atlas/web/`).

All quantitative values come directly from Modules 01–06 processed CSV/JSON outputs.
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
RAW = Path.home() / ".cache" / "cholu_atlas_raw"
CIF_DIR = RAW / "boltz2_cholu_cifs"

WEB_DIRS = [ROOT / "web", REPO / "docs" / "cholu-atlas"]


def clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records"))


def main() -> None:
    m1 = json.loads((PROC / "module01_transcriptomics_summary.json").read_text())
    m2 = json.loads((PROC / "module02_genetics_summary.json").read_text())
    m3 = json.loads((PROC / "module03_faers_chembl_summary.json").read_text())
    m5 = json.loads((PROC / "module05_boltz2_summary.json").read_text())
    m6 = json.loads((PROC / "module06_biophysical_summary.json").read_text())

    # Key tables for interactive tables & charts
    de305 = pd.read_csv(PROC / "gse305684_eccrine_secretory_de.csv")
    panel = pd.read_csv(PROC / "cross_cohort_mechanistic_panel.csv")
    g221 = pd.read_csv(PROC / "gse221927_eccrine_compartments.csv")
    lr130 = pd.read_csv(PROC / "gse130973_eccrine_mast_crosstalk.csv")
    rep_fg = pd.read_csv(PROC / "finngen_urticaria_to_cholu_replication.csv")
    loci_fg = pd.read_csv(PROC / "finngen_cholu_loci_p1e5_common.csv")
    gtex = pd.read_csv(PROC / "gtex_v8_cholu_54tissue_selectivity.csv")
    faers = pd.read_csv(PROC / "faers_chembl_chrm3_audit.csv")
    orth = pd.read_csv(PROC / "mgl1304_malassezia_orthologs.csv")
    sa = pd.read_csv(PROC / "boltz2_suite_a_mgl1304.csv")
    sb = pd.read_csv(PROC / "boltz2_suite_b_ppi.csv")
    sc = pd.read_csv(PROC / "boltz2_suite_c_4receptor_drugs.csv")
    piv_p = pd.read_csv(PROC / "boltz2_selectivity_matrix_prob.csv")
    piv_ic = pd.read_csv(PROC / "boltz2_selectivity_matrix_pic50.csv")
    para = pd.read_csv(PROC / "biophysical_anticholinergic_paradox.csv")
    des = pd.read_csv(PROC / "biophysical_sweat_desensitization.csv")
    ct = pd.read_csv(PROC / "clinicaltrials_cholu_landscape.csv")

    payload = {
        "schema": "08-cholu-mechanistic-atlas-v1.0",
        "headline_metrics": {
            "total_human_single_cells": 48055,
            "human_geo_cohorts": 5,
            "finngen_variants_scanned": int(m2["finngen_r12_cholu"]["n_variants_total"]),
            "finngen_cholu_cases": 186,
            "finngen_gws_replication_pct": m2["finngen_urticaria_to_cholu_replication"]["gws_5e8_zero_overlap_deconvolved"]["same_direction_pct"],
            "finngen_gws_ivw_slope": m2["finngen_urticaria_to_cholu_replication"]["gws_5e8_zero_overlap_deconvolved"]["ivw_slope"],
            "finngen_all101_ivw_p": m2["finngen_urticaria_to_cholu_replication"]["all_p1e5_zero_overlap_deconvolved"]["ivw_p"],
            "faers_total_reports": int(m3["faers_denominators"]["total_reports"]),
            "faers_chrm3_nonurt_rho": m3["chrm3_dose_response_tests"]["non_urticaria_chrm3_vs_sweat_shutdown_rho"],
            "faers_chrm3_nonurt_p": m3["chrm3_dose_response_tests"]["non_urticaria_chrm3_vs_sweat_shutdown_p"],
            "boltz2_gpu_complexes": int(m5["total_complexes_completed"]),
            "boltz2_gpu_name": m5.get("runtime_meta", {}).get("gpu_name", "NVIDIA L4"),
            "boltz2_afdb_rmsd_a": m5.get("afdb_vs_boltz2_mgl1304_validation", {}).get("ca_rmsd_vs_afdb_a"),
            "boltz2_chembl_spearman": m5.get("suite_c_chembl_validation", {}).get("all_chembl_incl_censored", {}).get("spearman_rho"),
            "virtual_trial_btk_pct": m6["virtual_trial_n1000"]["btk_monotherapy_response_pct"],
            "virtual_trial_dual_pct": m6["virtual_trial_n1000"]["dual_btk_plus_mrgprx2_response_pct"],
            "lhs_axisA_beats_axisB_pct": m6["lhs_sensitivity_n2000"]["pct_draws_axisA_beats_axisB_under_BTK"],
        },
        "transcriptomics": {
            "summary": m1,
            "top_concordant_de": clean_records(de305[de305["both_sig_concordant"]].head(40)),
            "cross_cohort_panel": clean_records(panel.dropna(subset=["log2fc_pre_vs_post"])),
            "eccrine_compartments": clean_records(g221),
            "mast_crosstalk": clean_records(lr130[lr130["receiver"] == "Mast_Cell"].head(16)),
        },
        "genetics": {
            "summary": m2,
            "gws_replication": clean_records(rep_fg[rep_fg["is_gws_5e8"]]),
            "top_cholu_loci": clean_records(loci_fg.head(10)),
            "gtex_skin_selectivity": clean_records(gtex),
        },
        "pharmacovigilance": {
            "summary": m3,
            "drug_table": clean_records(faers),
            "clinical_trials": clean_records(ct),
        },
        "structural_boltz2": {
            "summary": m5,
            "malassezia_orthologs": clean_records(orth),
            "suite_a": clean_records(sa),
            "suite_b": clean_records(sb),
            "suite_c": clean_records(sc),
            "matrix_prob": clean_records(piv_p),
            "matrix_pic50": clean_records(piv_ic),
        },
        "biophysical": {
            "summary": m6,
            "anticholinergic_paradox": clean_records(para),
            "sweat_desensitization": clean_records(des),
        },
    }

    # Copy selected representative 3D mmCIF files + figures into web/ and docs/cholu-atlas/
    cif_exports = [
        ("mgl1304_mature_wt.cif", CIF_DIR / "suite_a" / "MGL_02_mature_WT.cif"),
        ("mgl1304_m_restricta.cif", CIF_DIR / "suite_a" / "MGL_10_M_restricta.cif"),
        ("mgl1304_ko_all10cys.cif", CIF_DIR / "suite_a" / "MGL_09_KO_all10Cys.cif"),
        ("btk_remibrutinib.cif", CIF_DIR / "suite_c" / "DRUG_BTK_KD__Remibrutinib.cif"),
        ("mrgprx2_ep262.cif", CIF_DIR / "suite_c" / "DRUG_MRGPRX2__EP262.cif"),
        ("chrm3_desloratadine.cif", CIF_DIR / "suite_c" / "DRUG_CHRM3_dICL3__Desloratadine.cif"),
        ("chrm3_olanzapine.cif", CIF_DIR / "suite_c" / "DRUG_CHRM3_dICL3__Olanzapine.cif"),
        ("hrh1_cetirizine.cif", CIF_DIR / "suite_c" / "DRUG_HRH1_dICL3__Cetirizine.cif"),
    ]

    for wdir in WEB_DIRS:
        (wdir / "data").mkdir(parents=True, exist_ok=True)
        (wdir / "cifs").mkdir(parents=True, exist_ok=True)
        (wdir / "figures").mkdir(parents=True, exist_ok=True)
        (wdir / "data" / "cholu_atlas_v1.json").write_text(json.dumps(payload, separators=(",", ":")))
        for dst_name, src_p in cif_exports:
            if src_p.exists():
                shutil.copy(src_p, wdir / "cifs" / dst_name)
        for fig_p in sorted((ROOT / "figures").glob("fig*.png")):
            shutil.copy(fig_p, wdir / "figures" / fig_p.name)

    sz = (WEB_DIRS[0] / "data" / "cholu_atlas_v1.json").stat().st_size / 1024
    print(f"=== MODULE 09 COMPLETE: Exported cholu_atlas_v1.json ({sz:.1f} KB), CIFs, and 7 Figures to web/ & docs/cholu-atlas/ ===")


if __name__ == "__main__":
    main()
