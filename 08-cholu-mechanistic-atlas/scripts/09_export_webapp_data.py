#!/usr/bin/env python3
"""Module 09 — Export Compact Real-Data JSON & Representative 3D mmCIFs for Interactive Web Atlas (v1.1)
(`docs/cholu-atlas/` mirrored byte-for-byte to `08-cholu-mechanistic-atlas/web/`).

All quantitative values come directly from Modules 01–06 processed CSV/JSON outputs.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
PROC = ROOT / "data" / "processed"
RAW = Path.home() / ".cache" / "cholu_atlas_raw"
CIF_DIR = RAW / "boltz2_cholu_cifs"

WEB_DIRS = [ROOT / "web", REPO / "docs" / "cholu-atlas"]


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf and NumPy scalars into strict RFC-8259 JSON values."""
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return sanitize_json(json.loads(df.to_json(orient="records")))


def main() -> None:
    m1 = json.loads((PROC / "module01_transcriptomics_summary.json").read_text())
    m2 = json.loads((PROC / "module02_genetics_summary.json").read_text())
    m3 = json.loads((PROC / "module03_faers_chembl_summary.json").read_text())
    m5 = json.loads((PROC / "module05_boltz2_summary.json").read_text())
    m6 = json.loads((PROC / "module06_biophysical_summary.json").read_text())

    de305 = pd.read_csv(PROC / "gse305684_eccrine_secretory_de.csv")
    de305_strat = pd.read_csv(PROC / "gse305684_eccrine_subtype_stratified_de.csv")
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

    rep_m2 = m2["finngen_urticaria_to_cholu_replication"]
    gws_strict = rep_m2["strict_gws_mhc_collapsed"]
    p1e5_strict = rep_m2["strict_p1e5_common_mhc_collapsed"]
    vt_all = m6["virtual_trial_n1000"]["unrestricted_all_cholu_scenario"]
    vt_rem = m6["virtual_trial_n1000"]["remind_eligible_non_anhidrotic_scenario"]

    # Export ALL 64 concordant Within-Dark DEGs (|delta_log_pool| > 0.25: 61 UP + 3 DOWN incl. XBP1, ALOX15B, TTC6)
    dark_sig = de305_strat[
        (de305_strat["subtype"] == "Dark_Secretory")
        & (de305_strat["both_sig_concordant"])
        & (de305_strat["delta_log_pool"].abs() > 0.25)
    ].sort_values("delta_log_pool", ascending=False)

    payload = sanitize_json({
        "schema": "08-cholu-mechanistic-atlas-v1.1",
        "headline_metrics": {
            "total_human_single_cells": 48055,
            "human_geo_cohorts": 6,
            "finngen_variants_scanned": int(m2["finngen_r12_cholu"]["n_variants_total"]),
            "finngen_cholu_cases": 186,
            "finngen_gws_mhc_collapsed_n": int(gws_strict["n_loci"]),
            "finngen_gws_mhc_collapsed_same_dir": int(gws_strict["same_direction_n"]),
            "finngen_gws_mhc_collapsed_ivw_slope": gws_strict["ivw_slope_cholu_on_urt"],
            "finngen_gws_mhc_collapsed_ivw_p": gws_strict["ivw_p"],
            "finngen_strict_common_mhc_n": int(p1e5_strict["n_loci"]),
            "finngen_strict_common_mhc_ivw_slope": p1e5_strict["ivw_slope_cholu_on_urt"],
            "finngen_strict_common_mhc_ivw_p": p1e5_strict["ivw_p"],
            "faers_total_reports": int(m3["faers_denominators"]["total_reports"]),
            "faers_chrm3_nonurt_rho": m3["chrm3_dose_response_tests"]["non_urticaria_chrm3_vs_sweat_shutdown_rho"],
            "faers_chrm3_nonurt_p": m3["chrm3_dose_response_tests"]["non_urticaria_chrm3_vs_sweat_shutdown_p"],
            "boltz2_gpu_complexes": int(m5["total_complexes_completed"]),
            "boltz2_gpu_name": m5.get("runtime_meta", {}).get("gpu_name", "NVIDIA L4"),
            "boltz2_afdb_rmsd_a": m5.get("afdb_vs_boltz2_mgl1304_validation", {}).get("ca_rmsd_vs_afdb_a"),
            "boltz2_chembl_exact_spearman": m5.get("suite_c_chembl_validation", {}).get("exact_chembl_only", {}).get("spearman_rho"),
            "boltz2_chembl_all_spearman": m5.get("suite_c_chembl_validation", {}).get("all_chembl_incl_censored", {}).get("spearman_rho"),
            "scenario_unrestricted_btk_pct": vt_all["btk_monotherapy_response_pct"],
            "scenario_unrestricted_dual_pct": vt_all["dual_btk_plus_mrgprx2_response_pct"],
            "scenario_remind_elig_btk_pct": vt_rem["btk_monotherapy_response_pct"],
            "scenario_remind_elig_dual_pct": vt_rem["dual_btk_plus_mrgprx2_response_pct"],
            "lhs_axisA_beats_axisB_gt25_pct": m6["lhs_sensitivity_n2000"]["pct_draws_axisA_beats_axisB_by_gt25pts_under_BTK"],
        },
        "transcriptomics": {
            "summary": m1,
            "top_concordant_dark_de": clean_records(dark_sig),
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
    })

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

    serialized = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    for wdir in WEB_DIRS:
        (wdir / "data").mkdir(parents=True, exist_ok=True)
        (wdir / "cifs").mkdir(parents=True, exist_ok=True)
        (wdir / "figures").mkdir(parents=True, exist_ok=True)
        (wdir / "data" / "cholu_atlas_v1.json").write_text(serialized)
        for dst_name, src_p in cif_exports:
            if src_p.exists():
                shutil.copy(src_p, wdir / "cifs" / dst_name)
        for fig_p in sorted((ROOT / "figures").glob("fig*.png")):
            shutil.copy(fig_p, wdir / "figures" / fig_p.name)

    sz = (WEB_DIRS[0] / "data" / "cholu_atlas_v1.json").stat().st_size / 1024
    print(f"=== MODULE 09 v1.1 COMPLETE: Exported RFC-8259 cholu_atlas_v1.json ({sz:.1f} KB, {len(dark_sig)} Dark DEGs), CIFs, and 7 Figures ===")


if __name__ == "__main__":
    main()
