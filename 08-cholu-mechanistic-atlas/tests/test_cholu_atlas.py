"""Automated scientific & reproducibility regression suite for `08-cholu-mechanistic-atlas`."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "figures"
WEB_LOCAL = ROOT / "web"
WEB_DOCS = REPO / "docs" / "cholu-atlas"


def test_module01_transcriptomics_and_forensic_sign_check():
    m1 = json.loads((PROC / "module01_transcriptomics_summary.json").read_text(encoding="utf-8"))
    g305 = m1["gse305684_aiga_scrna"]
    assert g305["total_cells_qc"] >= 18000
    assert g305["concordant_up_in_anhidrotic_n"] >= 80
    assert g305["concordant_down_in_anhidrotic_n"] >= 20

    de305 = pd.read_csv(PROC / "gse305684_eccrine_secretory_de.csv").set_index("gene")
    # Eccrine secretory identity collapse in anhidrotic state
    for g in ("MUCL1", "PIP", "DCD", "SCGB2A2", "FOXA1"):
        assert float(de305.loc[g, "log2fc_pre_vs_post"]) < -1.0
    # Proteotoxic / inflammatory stress explosion in anhidrotic state
    for g in ("SAA1", "BHLHE40", "HSPA6", "HSPB1", "BAG3"):
        assert float(de305.loc[g, "log2fc_pre_vs_post"]) > 1.0

    # Forensic regression guard against GSE193125 GEO series-matrix label swap
    de193 = pd.read_csv(PROC / "gse193125_anhidrotic_sweat_gland_de.csv").set_index("gene")
    assert float(de193.loc["OR51A7", "log2fc_anhid_vs_hid"]) < -4.0
    assert float(de193.loc["OR51A7", "pval"]) < 0.001

    # GSE130973 dermal mast-cell crosstalk significance
    lr = pd.read_csv(PROC / "gse130973_eccrine_mast_crosstalk.csv")
    il33 = lr[(lr["sender"] == "Endothelial") & (lr["receiver"] == "Mast_Cell") & (lr["ligand"] == "IL33")]
    kit = lr[(lr["sender"] == "Endothelial") & (lr["receiver"] == "Mast_Cell") & (lr["ligand"] == "KITLG")]
    assert not il33.empty and float(il33.iloc[0]["p_perm"]) < 0.05
    assert not kit.empty and float(kit.iloc[0]["p_perm"]) < 0.05


def test_module02_finngen_zero_overlap_and_gtex_skin_rank1():
    m2 = json.loads((PROC / "module02_genetics_summary.json").read_text(encoding="utf-8"))
    fg = m2["finngen_r12_cholu"]
    assert fg["n_variants_total"] > 21_000_000
    assert 0.98 <= fg["lambda_gc_maf01"] <= 1.04
    assert fg["n_gws_5e8"] == 0  # honest underpowered audit

    # Zero-overlap deconvolved replication from L12_URTICARIA (N~14,379) -> CholU (n=186)
    rep_gws = m2["finngen_urticaria_to_cholu_replication"]["gws_5e8_zero_overlap_deconvolved"]
    rep_all = m2["finngen_urticaria_to_cholu_replication"]["all_p1e5_zero_overlap_deconvolved"]
    assert rep_gws["same_direction_n"] == 7
    assert rep_gws["n_loci"] == 8
    assert rep_gws["spearman_rho"] > 0.70
    assert rep_gws["ivw_p"] < 0.005
    assert rep_all["ivw_p"] < 1e-8

    # GTEx v8 54-tissue #1-in-Skin check
    rank1 = set(m2["gtex_v8_skin_selectivity"]["rank1_in_skin"])
    assert {"DCD", "KRT77", "FCER1A", "MRGPRX2"}.issubset(rank1)


def test_module03_faers_chrm3_specificity_and_trials():
    m3 = json.loads((PROC / "module03_faers_chembl_summary.json").read_text(encoding="utf-8"))
    assert m3["faers_denominators"]["total_reports"] > 20_000_000
    dt = m3["chrm3_dose_response_tests"]
    assert dt["spearman_chrm3_vs_sweat_shutdown_exact"] > 0.40
    assert dt["spearman_p_exact"] < 0.05
    assert dt["non_urticaria_chrm3_vs_sweat_shutdown_rho"] > 0.45
    assert dt["non_urticaria_chrm3_vs_sweat_shutdown_p"] < 0.05
    # Opposite-sign specificity control must remain null
    assert abs(dt["specificity_ctrl_chrm3_vs_hyperhidrosis_rho"]) < 0.15
    assert dt["specificity_ctrl_hyperhidrosis_p"] > 0.50

    # Zero-urticaria-indication CNS CHRM3 triggers
    faers = pd.read_csv(PROC / "faers_chembl_chrm3_audit.csv").set_index("drug")
    assert float(faers.loc["Olanzapine", "ror_cholu_clean"]) > 10.0
    assert float(faers.loc["Clozapine", "ror_cholu_clean"]) > 10.0

    # ClinicalTrials.gov v2 audit (including properly classified blinded omalizumab NCT02012387)
    ct = pd.read_csv(PROC / "clinicaltrials_cholu_landscape.csv").set_index("nct_id")
    assert len(ct) >= 10
    assert ct.loc["NCT02012387", "mechanistic_axis"] == "Axis_A_IgE"


def test_module04_mgl1304_evolution_and_ph_flip():
    orth = pd.read_csv(PROC / "mgl1304_malassezia_orthologs.csv").set_index("slug")
    assert len(orth) == 5
    assert (orth["mature_n_cys"] == 10).all()
    # Acidic sweat (pH 4.5) cationic -> dermal interstitium (pH 7.4) anionic polarity flip
    assert float(orth.loc["M_globosa", "charge_sweat_ph45"]) > 1.0
    assert float(orth.loc["M_globosa", "charge_dermis_ph74"]) < -5.5
    assert float(orth.loc["M_restricta", "charge_sweat_ph45"]) > 2.0
    assert float(orth.loc["M_restricta", "charge_dermis_ph74"]) < -6.5


def test_module05_boltz2_114_complex_suite():
    m5_path = PROC / "module05_boltz2_summary.json"
    assert m5_path.exists(), "Module 05b Boltz-2 structural summary must exist"
    m5 = json.loads(m5_path.read_text(encoding="utf-8"))
    assert m5["total_complexes_completed"] == 114
    af = m5["afdb_vs_boltz2_mgl1304_validation"]
    assert af["tm_score_vs_afdb"] > 0.85
    assert af["ca_rmsd_vs_afdb_a"] < 3.0

    sa = pd.read_csv(PROC / "boltz2_suite_a_mgl1304.csv").set_index("job_id")
    assert int(sa.loc["MGL_02_mature_WT", "n_disulfides_formed"]) == 5

    sb = pd.read_csv(PROC / "boltz2_suite_b_ppi.csv").set_index("job_id")
    assert float(sb.loc["PPI_05_POSCTRL_IL33_x_IL1RL1", "iptm"]) > 0.85
    assert float(sb.loc["PPI_01_MGL1304_x_MRGPRX2", "iptm"]) < 0.35
    assert float(sb.loc["PPI_04_MGL1304_x_TLR2", "iptm"]) < 0.35

    sc = pd.read_csv(PROC / "boltz2_suite_c_4receptor_drugs.csv")
    assert len(sc) == 96
    val = m5["suite_c_chembl_validation"]["all_chembl_incl_censored"]
    assert val["spearman_rho"] > 0.75
    assert val["auroc_potent_p7_pic50"] > 0.85
    assert m5["suite_c_per_receptor"]["BTK_KD"]["btk_class_auroc_pic50"] == 1.0
    assert m5["suite_c_per_receptor"]["BTK_KD"]["btk_class_auroc_prob"] == 1.0


def test_module06_biophysical_quiescence_paradox_and_lhs():
    m6 = json.loads((PROC / "module06_biophysical_summary.json").read_text(encoding="utf-8"))
    vt = m6["virtual_trial_n1000"]
    assert vt["healthy_control_peak_wheal"] < 0.05
    assert 45.0 <= vt["btk_monotherapy_response_pct"] <= 70.0
    assert vt["dual_btk_plus_mrgprx2_response_pct"] > 85.0
    assert vt["by_subtype_btk_response_pct"]["AxisA_SweatAllergy"] > 90.0
    assert vt["by_subtype_btk_response_pct"]["AxisB_Hypohidrotic"] < 15.0
    assert m6["lhs_sensitivity_n2000"]["pct_draws_axisA_beats_axisB_under_BTK"] > 85.0


def test_figures_pdf_citation_checksums_and_web_mirror():
    expected_figs = [
        "fig01_eccrine_singlecell_landscape.png",
        "fig02_finngen_gwas_genetics_gtex.png",
        "fig03_faers_chrm3_pharmacovigilance.png",
        "fig04_mgl1304_evolution_disulfide_boltz2.png",
        "fig05_mgl1304_ppi_and_4receptor_boltz2.png",
        "fig06_biophysical_bifurcation_paradox.png",
        "fig07_clinical_trials_endotype_framework.png",
    ]
    for fn in expected_figs:
        p = FIGS / fn
        assert p.exists() and p.stat().st_size > 50_000, f"Missing/corrupt figure: {fn}"

    # Web app mirror byte-for-byte equality
    assert (WEB_DOCS / "index.html").read_bytes() == (WEB_LOCAL / "index.html").read_bytes()
    assert (WEB_DOCS / "data" / "cholu_atlas_v1.json").read_bytes() == (WEB_LOCAL / "data" / "cholu_atlas_v1.json").read_bytes()
    assert len(list((WEB_DOCS / "cifs").glob("*.cif"))) >= 7

    # CITATION.cff sanity
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0"
    assert cff["license"] == "MIT"
    assert len(cff["authors"]) >= 1

    # Manuscript Abstract <= 300 words & PDF compiled
    md = (ROOT / "MANUSCRIPT.md").read_text(encoding="utf-8")
    m_abs = re.search(r"## Abstract\s+(.*?)\n---", md, flags=re.S)
    assert m_abs is not None, "MANUSCRIPT.md must contain an Abstract section terminated by ---"
    abs_words = len(re.findall(r"\b[\w'-]+\b", m_abs.group(1)))
    assert 150 <= abs_words <= 300, f"Abstract word count {abs_words} outside [150, 300]"

    pdf = ROOT / "Cholinergic_Urticaria_Two_Axis_Mechanistic_Atlas_Preprint.pdf"
    assert pdf.exists() and pdf.stat().st_size > 200_000

    # Verify SHA256SUMS.txt matches every listed file
    sums_file = ROOT / "data" / "SHA256SUMS.txt"
    assert sums_file.exists()
    checked = 0
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hex, rel_path = line.split(None, 1)
        target = ROOT / rel_path
        assert target.exists(), f"Checksummed file missing: {rel_path}"
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch for {rel_path}"
        checked += 1
    assert checked >= 20
