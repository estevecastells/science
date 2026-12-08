"""Automated v1.1 scientific, RFC-8259 JSON, JS/Python ODE parity, & unit-test regression suite for `08-cholu-mechanistic-atlas`."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
SCRIPTS = ROOT / "scripts"
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "figures"
WEB_LOCAL = ROOT / "web"
WEB_DOCS = REPO / "docs" / "cholu-atlas"


def _load_script_module(filename: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_json_strict_rfc8259_and_node_parse():
    """Every JSON artifact must be strictly RFC-8259 compliant (zero NaN/Infinity tokens) and parse cleanly in Node.js."""
    def reject_constant(val: str):
        raise ValueError(f"Illegal non-RFC-8259 JSON constant: {val}")

    json_files = sorted(
        list((ROOT / "data").rglob("*.json"))
        + list(WEB_LOCAL.rglob("*.json"))
        + list(WEB_DOCS.rglob("*.json"))
    )
    assert len(json_files) >= 8
    for jf in json_files:
        json.loads(jf.read_text(encoding="utf-8"), parse_constant=reject_constant)

    # Confirm V8 / Node.js JSON.parse succeeds on the live web atlas bundle
    web_json = WEB_DOCS / "data" / "cholu_atlas_v1.json"
    res = subprocess.run(
        ["node", "-e", f"const d = JSON.parse(require('fs').readFileSync({json.dumps(str(web_json))}, 'utf8')); if (d.schema !== '08-cholu-mechanistic-atlas-v1.1') process.exit(2);"],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, f"Node JSON.parse failed: {res.stderr}"


def test_module01_subtype_stratification_forensic_and_crosstalk():
    m1 = json.loads((PROC / "module01_transcriptomics_summary.json").read_text(encoding="utf-8"))
    g305 = m1["gse305684_aiga_scrna"]
    assert g305["total_cells_qc"] >= 18000
    assert g305["concordant_up_in_anhidrotic_n"] >= 80
    assert g305["concordant_down_in_anhidrotic_n"] == 19  # MUCL1/PIP/DCD/SCGB2A2 removed as compositional

    # Subtype-stratified Dark & Clear secretory regression guards (eliminating 115-fold AIGA1 biopsy flip)
    sub = g305["subtype_stratified_de"]
    assert sub["Dark_Secretory"]["concordant_up_dlog025_n"] == 61
    assert sub["Dark_Secretory"]["concordant_down_dlog025_n"] == 3
    assert sub["Clear_Secretory"]["concordant_up_dlog025_n"] == 5
    assert sub["Clear_Secretory"]["concordant_down_dlog025_n"] == 3

    sdf = pd.read_csv(PROC / "gse305684_eccrine_subtype_stratified_de.csv")
    dark = sdf[sdf["subtype"] == "Dark_Secretory"].set_index("gene")
    clear = sdf[sdf["subtype"] == "Clear_Secretory"].set_index("gene")
    assert bool(dark.loc["HSPB1", "both_sig_concordant"]) and float(dark.loc["HSPB1", "delta_log_pool"]) > 1.2
    assert bool(clear.loc["HSPB1", "both_sig_concordant"]) and float(clear.loc["HSPB1", "delta_log_pool"]) > 1.2
    assert bool(dark.loc["XBP1", "both_sig_concordant"]) and float(dark.loc["XBP1", "delta_log_pool"]) < -0.5
    assert bool(clear.loc["HSPA5", "both_sig_concordant"]) and float(clear.loc["HSPA5", "delta_log_pool"]) < -0.3
    for g in ("DCD", "PIP", "MUCL1"):
        assert not bool(dark.loc[g, "both_sig_concordant"])

    # Forensic regression guard against GSE193125 GEO series-matrix label swap + finite BH-FDR
    de193 = pd.read_csv(PROC / "gse193125_anhidrotic_sweat_gland_de.csv").set_index("gene")
    assert float(de193.loc["OR51A7", "log2fc_anhid_vs_hid"]) < -4.0
    assert float(de193.loc["OR51A7", "pval"]) < 0.001
    assert math.isfinite(float(de193.loc["OR51A7", "fdr"]))
    assert float(de193.loc["OR51A7", "fdr"]) < 0.15

    # GSE130973 sender-only 1,000-perm BH-FDR + zero 1/22 CD4 doublet artifact
    lr = pd.read_csv(PROC / "gse130973_eccrine_mast_crosstalk.csv")
    assert "fdr_perm" in lr.columns
    cd4_art = lr[(lr["receiver"] == "Mast_Cell") & (lr["receptor"] == "CD4")]
    assert cd4_art.empty, "1/22 CD4 mast-cell doublet artifact must be excluded by rec_pct >= 10% guard"
    il33 = lr[(lr["sender"] == "Endothelial") & (lr["receiver"] == "Mast_Cell") & (lr["ligand"] == "IL33")]
    kit = lr[(lr["sender"] == "Endothelial") & (lr["receiver"] == "Mast_Cell") & (lr["ligand"] == "KITLG")]
    assert not il33.empty and float(il33.iloc[0]["fdr_perm"]) < 0.05
    assert not kit.empty and float(kit.iloc[0]["fdr_perm"]) < 0.05


def test_module02_finngen_iv_zero_overlap_mhc_collapse_and_gtex():
    m2 = json.loads((PROC / "module02_genetics_summary.json").read_text(encoding="utf-8"))
    fg = m2["finngen_r12_cholu"]
    assert fg["n_variants_total"] > 21_000_000
    assert 0.98 <= fg["lambda_gc_maf01"] <= 1.04
    assert fg["n_gws_5e8"] == 0

    rep = m2["finngen_urticaria_to_cholu_replication"]
    assert rep["n_selection_leaked_loci_removed"] == 14
    strict_common = rep["strict_p1e5_common_mhc_collapsed"]
    assert strict_common["n_loci"] == 40
    assert strict_common["pearson_r"] > 0.30
    assert strict_common["ivw_p"] < 0.01
    strict_common_non_mhc = rep["strict_p1e5_common_non_mhc"]
    assert strict_common_non_mhc["n_loci"] == 39
    assert strict_common_non_mhc["ivw_p"] < 0.05
    strict_all_mhc = rep["strict_p1e5_all_mhc_collapsed"]
    assert strict_all_mhc["n_loci"] == 84
    assert strict_all_mhc["ivw_p"] < 0.005
    strict_all = rep["strict_p1e5_zero_selection_leakage"]
    assert strict_all["n_loci"] == 87
    assert strict_all["ivw_p"] < 0.001
    strict_gws = rep["strict_gws_mhc_collapsed"]
    assert strict_gws["n_loci"] == 5
    assert strict_gws["same_direction_n"] == 4
    assert strict_gws["ivw_p"] < 0.05

    # GTEx v8 54-tissue #1-in-Skin check
    rank1 = set(m2["gtex_v8_skin_selectivity"]["rank1_in_skin"])
    assert {"DCD", "KRT77", "FCER1A", "MRGPRX2"}.issubset(rank1)


def test_module03_faers_ki_priority_specificity_and_verified_trials():
    m3 = json.loads((PROC / "module03_faers_chembl_summary.json").read_text(encoding="utf-8"))
    assert m3["faers_denominators"]["total_reports"] > 20_000_000
    assert m3["faers_denominators"]["total_reports_indication_clean"] < m3["faers_denominators"]["total_reports"]
    dt = m3["chrm3_dose_response_tests"]
    assert dt["n_drugs_exact_only"] == 29
    assert dt["spearman_chrm3_vs_sweat_shutdown_exact"] > 0.35
    assert dt["spearman_p_exact"] < 0.05
    assert dt["non_urticaria_n"] == 26
    assert dt["non_urticaria_chrm3_vs_sweat_shutdown_rho"] > 0.40
    assert dt["non_urticaria_chrm3_vs_sweat_shutdown_p"] < 0.05
    assert abs(dt["specificity_ctrl_chrm3_vs_hyperhidrosis_rho"]) < 0.15
    assert dt["specificity_ctrl_hyperhidrosis_p"] > 0.50

    # Exact pChEMBL <-> Ki_nM mathematical consistency across all exact rows in ChEMBL panel
    panel = pd.read_csv(PROC / "chembl_59drug_receptor_panel.csv")
    for tname in ("HRH1", "CHRM3", "BTK", "MRGPRX2", "ACHE"):
        sub = panel[panel[f"{tname}_pchembl"].notna() & (~panel[f"{tname}_censored_low"])]
        for _, r in sub.iterrows():
            expected_nm = 10.0 ** (9.0 - float(r[f"{tname}_pchembl"]))
            actual_nm = float(r[f"{tname}_nm"])
            assert abs(actual_nm - round(expected_nm, 2)) <= 0.015 or abs(actual_nm - expected_nm) / max(expected_nm, 1e-6) < 0.02, f"pChEMBL/nM mismatch for {r['drug']} {tname}"

    faers = pd.read_csv(PROC / "faers_chembl_chrm3_audit.csv").set_index("drug")
    assert float(faers.loc["Olanzapine", "CHRM3_nm"]) == 100.0
    assert float(faers.loc["Glycopyrrolate", "CHRM3_nm"]) < 0.5
    assert bool(faers.loc["Cetirizine", "CHRM3_censored_low"])
    assert bool(faers.loc["Fexofenadine", "CHRM3_censored_low"])
    assert float(faers.loc["Olanzapine", "ror_cholu_clean"]) > 15.0
    assert float(faers.loc["Clozapine", "ror_cholu_clean"]) > 10.0

    # ClinicalTrials.gov v2 audit: NCT01916967 excluded, n=10 verified, RemIND & ligelizumab exclude anhidrosis
    ct = pd.read_csv(PROC / "clinicaltrials_cholu_landscape.csv").set_index("nct_id")
    assert len(ct) == 10
    assert "NCT01916967" not in ct.index
    assert ct.loc["NCT02012387", "mechanistic_axis"] == "Axis_A_IgE"
    assert bool(ct.loc["NCT05976243", "excludes_anhidrosis"])
    assert bool(ct.loc["NCT05024058", "excludes_anhidrosis"])


def test_module04_mgl1304_evolution_and_four_ph_points():
    orth = pd.read_csv(PROC / "mgl1304_malassezia_orthologs.csv").set_index("slug")
    assert len(orth) == 5
    assert (orth["mature_n_cys"] == 10).all()
    assert "charge_sweat_ph62" in orth.columns
    assert float(orth.loc["M_globosa", "charge_sweat_ph45"]) > 1.0
    assert float(orth.loc["M_globosa", "charge_dermis_ph74"]) < -5.5
    assert float(orth.loc["M_restricta", "charge_sweat_ph45"]) > 2.0
    assert float(orth.loc["M_restricta", "charge_dermis_ph74"]) < -6.5
    assert abs(float(orth.loc["M_furfur", "charge_dermis_ph74"])) < 0.5


def test_module05_boltz2_nw_disulfide_topology_and_chembl():
    m5 = json.loads((PROC / "module05_boltz2_summary.json").read_text(encoding="utf-8"))
    assert m5["total_complexes_completed"] == 114
    af = m5["afdb_vs_boltz2_mgl1304_validation"]
    assert af["tm_score_vs_afdb"] > 0.98
    assert af["ca_rmsd_vs_afdb_a"] < 0.6

    sa = pd.read_csv(PROC / "boltz2_suite_a_mgl1304.csv").set_index("job_id")
    assert int(sa.loc["MGL_02_mature_WT", "n_native_disulfides"]) == 5
    assert float(sa.loc["MGL_11_M_sympodialis", "ca_rmsd_vs_wt_a"]) < 0.75
    assert int(sa.loc["MGL_05_core_65_145", "n_native_disulfides"]) == 0
    assert int(sa.loc["MGL_05_core_65_145", "n_non_native_disulfides"]) == 1

    sb = pd.read_csv(PROC / "boltz2_suite_b_ppi.csv").set_index("job_id")
    assert float(sb.loc["PPI_05_POSCTRL_IL33_x_IL1RL1", "iptm"]) > 0.85
    assert bool(sb.loc["PPI_05_POSCTRL_IL33_x_IL1RL1", "topology_valid"])
    assert not bool(sb.loc["PPI_03_MGL1304_x_CHRM3", "topology_valid"])
    assert int(sb.loc["PPI_03_MGL1304_x_CHRM3", "gsgs_linker_contacts_4p5a"]) >= 50
    assert not bool(sb.loc["PPI_02_MGL1304_x_FCER1A", "topology_valid"])
    assert float(sb.loc["PPI_01_MGL1304_x_MRGPRX2", "iptm"]) < 0.35
    assert float(sb.loc["PPI_04_MGL1304_x_TLR2", "iptm"]) < 0.35

    sc = pd.read_csv(PROC / "boltz2_suite_c_4receptor_drugs.csv")
    assert len(sc) == 96
    assert "cif_archived" in sc.columns
    assert int(sc["cif_archived"].sum()) == 11
    # Unarchived CHRM3 rows must NOT silently inherit stale rat-numbered pocket distances
    unarch_m3 = sc[(sc["receptor"] == "CHRM3_dICL3") & (~sc["cif_archived"])]
    assert unarch_m3["min_pocket_dist_a"].isna().all()
    val_all = m5["suite_c_chembl_validation"]["all_chembl_incl_censored"]
    val_ex = m5["suite_c_chembl_validation"]["exact_chembl_only"]
    assert val_all["n_pairs"] == 37 and val_all["spearman_rho"] > 0.82
    assert val_ex["n_pairs"] == 32 and val_ex["spearman_rho"] > 0.78
    assert m5["suite_c_per_receptor"]["BTK_KD"]["btk_class_auroc_pic50"] == 1.0
    assert m5["suite_c_per_receptor"]["BTK_KD"]["btk_class_auroc_prob"] == 1.0
    ep = m5["suite_c_per_receptor"]["MRGPRX2"]["ep262_pocket_audit"]
    assert ep["subpocket2_f239_f257_min_dist_a"] < 3.0 < ep["subpocket1_e164_d184_min_dist_a"]


def test_module06_biophysical_scenarios_ppb_cfree_and_14param_lhs():
    m6 = json.loads((PROC / "module06_biophysical_summary.json").read_text(encoding="utf-8"))
    vt = m6["virtual_trial_n1000"]
    assert vt["healthy_control_coords"] == {"sigma_ige": 0.0, "r_m3_integrity": 1.0}
    assert vt["healthy_control_peak_wheal"] < 0.05

    rem = vt["remind_eligible_non_anhidrotic_scenario"]
    unr = vt["unrestricted_all_cholu_scenario"]
    assert rem["h1_clean_4x_response_pct"] > 45.0
    assert 60.0 <= rem["btk_monotherapy_response_pct"] <= 75.0
    assert rem["dual_btk_plus_mrgprx2_response_pct"] >= 95.0
    assert unr["h1_clean_4x_response_pct"] > 45.0
    assert 48.0 <= unr["btk_monotherapy_response_pct"] <= 62.0
    assert unr["dual_btk_plus_mrgprx2_response_pct"] > 85.0

    # Clinically appropriate headline regimes: 4x guideline for 2nd-gen H1; strictly 1x clinical for 1st-gen/CNS
    px = pd.read_csv(PROC / "biophysical_anticholinergic_paradox.csv")
    hl = px[px["is_headline_clinical_regime"]].set_index("drug")
    assert len(hl) == 9
    assert hl.loc["Carebastine (Ebastine metab.)", "exposure_regime"] == "4x_plasma_Cfree"
    assert hl.loc["Olanzapine (Plasma Cfree)", "exposure_regime"] == "1x_plasma_Cfree"
    assert hl.loc["Promethazine", "exposure_regime"] == "1x_plasma_Cfree"
    assert float(hl.loc["Carebastine (Ebastine metab.)", "sweat_loss_pct_hypohid"]) < 1.0
    assert float(hl.loc["Promethazine", "stinging_change_pct_axis_b"]) > 150.0

    lhs = m6["lhs_sensitivity_n2000"]
    assert lhs["pct_draws_axisA_beats_axisB_gt0"] == 100.0
    assert lhs["pct_draws_axisA_beats_axisB_by_gt25pts_under_BTK"] > 50.0


def test_core_math_unit_tests():
    """Direct unit tests on core statistical, electrostatic, structural, and biophysical math functions."""
    m03 = _load_script_module("03_analyze_faers_chembl_trials.py", "cholu_m03")
    ror, lo, hi, p = m03.calc_ror(10, 100, 10, 1000)
    assert abs(ror - 10.0) < 1e-6 and lo < ror < hi and p < 0.001
    assert m03.calc_ror(0, 100, 10, 1000) == (0.0, 0.0, 0.0, 1.0)

    m04 = _load_script_module("04_mgl1304_evolution_and_boltz2_prep.py", "cholu_m04")
    # Acidic poly-Asp/Glu peptide must be negative at pH 7.4; basic poly-Lys/Arg must be positive
    assert m04.net_charge("DDDDDEEEEE", 7.4, disulfide_cys=False) < -8.0
    assert m04.net_charge("KKKKKRRRRR", 7.4, disulfide_cys=False) > 8.0

    m05 = _load_script_module("05b_analyze_boltz2_results.py", "cholu_m05b")
    pairs = m05.nw_align_pairs("ACDEFGHIK", "ACDFGHIK")
    assert len(pairs) == 8  # single internal deletion aligned without frame shift
    pts = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 1.5, 0.0], [11.4, 0.0, 1.2]])
    rmsd, tm_val = m05.kabsch_rmsd_and_tm(pts, pts + np.array([5.0, -3.0, 2.0]), l_norm=4)
    assert rmsd < 1e-6 and abs(tm_val - 1.0) < 1e-6

    m06 = _load_script_module("06_biophysical_perieccrine_model.py", "cholu_m06")
    h = m06.simulate_provocation(0.0, 1.0)
    assert h["peak_wheal"] < 0.05 and h["peak_ach_um"] < 1.5


def test_web_atlas_js_syntax_dark_de_and_ode_parity():
    """Verify JS syntax via `node --check`, Within-Dark DOWN gene export (incl. XBP1), and exact Python<->JS ODE parity."""
    html = (WEB_DOCS / "index.html").read_text(encoding="utf-8")
    m_sc = re.search(r"<script>\s*(.*?)\s*</script>", html, flags=re.S)
    assert m_sc is not None
    js_src = m_sc.group(1)

    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(js_src)
        js_path = tf.name
    try:
        chk = subprocess.run(["node", "--check", js_path], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"node --check failed: {chk.stderr}"
    finally:
        Path(js_path).unlink(missing_ok=True)

    # Verify Within-Dark DEG export includes all 61 UP + 3 DOWN including XBP1
    wjson = json.loads((WEB_DOCS / "data" / "cholu_atlas_v1.json").read_text(encoding="utf-8"))
    dark_de = wjson["transcriptomics"]["top_concordant_dark_de"]
    n_up = sum(1 for r in dark_de if float(r["delta_log_pool"]) > 0)
    n_dn = sum(1 for r in dark_de if float(r["delta_log_pool"]) < 0)
    genes = {r["gene"] for r in dark_de}
    assert n_up == 61 and n_dn == 3, f"Expected 61 UP / 3 DOWN Dark DEGs in web JSON, got {n_up}/{n_dn}"
    assert {"HSPB1", "HSPA1A", "XBP1", "ALOX15B", "TTC6"}.issubset(genes)

    # Extract ODE_PARAMS, SIM_DRUGS, and solveODE from index.html and check bit-accurate parity with Python Module 06
    m_p = re.search(r"(const SIM_DRUGS = \{.*?\};.*?const ODE_PARAMS = \{.*?\};)", js_src, flags=re.S)
    m_f = re.search(r"(function solveODE\([^)]*\)\s*\{.*?\n    \})", js_src, flags=re.S)
    assert m_p is not None and m_f is not None
    node_script = (
        m_p.group(1) + "\n" + m_f.group(1) + "\n"
        "const cases = [\n"
        "  {sig:0.0, rm3:1.0, btk:0, mrg:0, h1:0, m3:0},\n"
        "  {sig:0.80, rm3:0.90, btk:0.92, mrg:0, h1:0, m3:0},\n"
        "  {sig:0.25, rm3:0.48, btk:0, mrg:0, h1:6.0/2.88, m3:6.0/9.12},\n"
        "  {sig:0.10, rm3:0.22, btk:0.92, mrg:0.88, h1:0, m3:0},\n"
        "];\n"
        "console.log(JSON.stringify(cases.map(c => solveODE(c.sig, c.rm3, c.btk, c.mrg, c.h1, c.m3))));\n"
    )
    out = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=True)
    js_res = json.loads(out.stdout)

    m06 = _load_script_module("06_biophysical_perieccrine_model.py", "cholu_m06_parity")
    py_cases = [
        m06.simulate_provocation(0.0, 1.0),
        m06.simulate_provocation(0.80, 0.90, eta_btk=0.92),
        m06.simulate_provocation(0.25, 0.48, h1_block_ratio=6.0 / 2.88, m3_block_ratio=6.0 / 9.12),
        m06.simulate_provocation(0.10, 0.22, eta_btk=0.92, eta_mrgprx2=0.88),
    ]
    for j, p in zip(js_res, py_cases):
        assert abs(j["peakW"] - p["peak_wheal"]) < 1e-4
        assert abs(j["peakS"] - p["peak_stinging_pain"]) < 1e-4
        assert abs(j["peakA"] - p["peak_ach_um"]) < 1e-4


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

    assert (WEB_DOCS / "index.html").read_bytes() == (WEB_LOCAL / "index.html").read_bytes()
    assert (WEB_DOCS / "data" / "cholu_atlas_v1.json").read_bytes() == (WEB_LOCAL / "data" / "cholu_atlas_v1.json").read_bytes()
    wjson = json.loads((WEB_DOCS / "data" / "cholu_atlas_v1.json").read_text(encoding="utf-8"))
    assert wjson["schema"] == "08-cholu-mechanistic-atlas-v1.1"
    assert len(list((WEB_DOCS / "cifs").glob("*.cif"))) == 8

    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0"
    assert cff["version"] == "1.1.0"
    assert cff["license"] == "MIT"

    md = (ROOT / "MANUSCRIPT.md").read_text(encoding="utf-8")
    m_abs = re.search(r"## Abstract\s+(.*?)\n---", md, flags=re.S)
    assert m_abs is not None
    abs_ws = len(m_abs.group(1).split())
    abs_rx = len(re.findall(r"\b[\w'-]+\b", m_abs.group(1)))
    assert 150 <= abs_ws <= 300, f"Abstract whitespace count {abs_ws} outside [150, 300]"
    assert 150 <= abs_rx <= 300, f"Abstract regex count {abs_rx} outside [150, 300]"

    pdf = ROOT / "Cholinergic_Urticaria_Two_Axis_Mechanistic_Atlas_Preprint.pdf"
    assert pdf.exists() and pdf.stat().st_size > 200_000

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
    assert checked >= 25
