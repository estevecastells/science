"""Automated Scientific Integrity, Physics QA & Parity Test Suite for Paper #5 v2.0
(`11-cholu-bilayer-physics-design`)."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MD_DIR = PROC / "md_results"
WEB = ROOT / "web"
DOCS = REPO / "docs" / "cholu-bilayer-physics-design"


def test_module01_cryoem_and_chembl_provenance() -> None:
    m1 = json.loads((PROC / "module01_summary.json").read_text(encoding="utf-8"))
    pdb_by_id = {p["pdb_id"]: p for p in m1["pdb_structures"]}
    expected_pdbs = {"9PB5", "9P8Y", "6NR2", "7WRF", "8E4L", "7S8O", "9WVX", "4U15", "8E9Z", "3RZE"}
    assert expected_pdbs <= set(pdb_by_id.keys())
    for p in m1["pdb_structures"]:
        assert (ROOT / p["cif_path"]).exists(), f"Missing experimental CIF {p['cif_path']}"
    # 4U15 is rat CHRM3 (must not be mislabeled as human)
    assert "rat" in pdb_by_id["4U15"]["description"].lower()
    # Strictly post-Boltz-2-cutoff 2026 structures flagged honestly; 7S8O is pre-cutoff 2021
    post26 = {p["pdb_id"] for p in m1["pdb_structures"] if p["post_boltz2_cutoff_2026"]}
    assert {"9PB5", "9P8Y", "9WVX"} <= post26
    assert "7S8O" not in post26
    dc = m1["dataset_counts"]
    assert dc["trpm8_wt_unique"] >= 900
    assert dc["chrm3_unique"] >= 2500
    assert dc["herg_unique"] >= 10000
    assert dc["fda_approved_small_mols"] >= 2300


def test_module02_zero_leakage_ml_nulls_and_authoritative_inchikeys() -> None:
    m2 = json.loads((PROC / "module02_scaffold_ml_metrics.json").read_text(encoding="utf-8"))
    tot = m2["dataset_totals"]
    assert tot["sum_task_rows"] == 15493
    assert tot["unique_compound_target_pairs"] == 15392
    assert tot["unique_compounds_across_targets"] == 14812
    assert tot["trpm8_shared_between_polarity_and_pec50"] == 101

    for tk, t in m2["tasks"].items():
        assert t["zero_shared_scaffolds_verified"] is True, f"Scaffold leakage flag failed on {tk}"
        assert t["inner_val_checkpoint_selection_verified"] is True, f"Inner-val checkpoint flag failed on {tk}"
        assert t["ensemble_weights"] == "unweighted_1_3_1_3_1_3"
        assert t["acyclic_butina_tanimoto_cutoff"] == 0.4
        mk = "auroc" if t["task_type"] == "binary" else "spearman_rho"
        ens = t["ensemble_oof"][mk]
        lo, hi = t["ensemble_bootstrap_95ci"]
        assert lo <= ens <= hi, f"Bootstrap CI does not bracket OOF on {tk}"
        nc = t.get("label_permutation_null_control")
        assert nc is not None, f"Missing full 3-model permuted-label null on {tk}"
        assert t.get("label_permutation_null_model") == "full_3model_ensemble_unweighted"
        if t["task_type"] == "binary":
            assert 0.35 <= nc[mk] <= 0.65 and ens - nc[mk] > 0.35
        else:
            assert abs(nc[mk]) < 0.12 and ens - nc[mk] > 0.50

    assert m2["tasks"]["TRPM8_POLARITY"]["ensemble_oof"]["auroc"] > 0.95
    assert m2["tasks"]["CHRM3_pKi"]["ensemble_oof"]["spearman_rho"] > 0.85

    # Verify authoritative stereoisomer/constitutional InChIKeys in strict out-of-cluster calibration
    ooc = {b["id"]: b for b in m2["trpm8_out_of_cluster_benchmark_calibration"]}
    assert len(ooc) == 12
    expected_iks = {
        "BM_L_MENTHOL": "NOOLISFMXDJSKH-KXUCPTDWSA-N",
        "BM_WS12": "HNSGVPAAXJJOPQ-XOKHGSTOSA-N",
        "BM_WS3": "VUNOFAIHSALQQH-GRYCIOLGSA-N",
        "BM_WS23": "RWAXQWRDVUOOGG-UHFFFAOYSA-N",
        "BM_ICILIN": "RCEFMOGVOYEGJN-UHFFFAOYSA-N",
        "BM_CRYOSIM1": "NKWBJIISHMGTKA-UHFFFAOYSA-N",
        "BM_MENTHYL_LACTATE": "UJNOLBSYLSYIBM-NOOOWODRSA-N",
    }
    for bid, ik in expected_iks.items():
        assert ooc[bid]["inchikey"] == ik, f"Authoritative InChIKey mismatch for {bid}"
        assert ooc[bid]["strict_out_of_cluster"] is True

    # Honest small-N MRGPRX2 restraint (raw AND Butina chemical-series deduplicated Fisher exact)
    diag = m2["mrgprx2_honest_small_n_diagnostic"]
    assert diag["pct_agonists_raw_cationic_basic_n"] > 90.0
    assert diag["pct_antagonists_raw_cationic_basic_n"] < 15.0
    assert diag["fisher_exact_raw_p_two_sided"] < 1e-5
    assert diag["series_clustering_method"] == "Butina_ECFP4_Tanimoto_ge_0p40"
    assert diag["fisher_exact_series_p_two_sided"] < 0.01


def test_module03_denovo_enumeration_redocking_and_fda_gap() -> None:
    m3 = json.loads((PROC / "module03_denovo_and_docking.json").read_text(encoding="utf-8"))
    ec = m3["enumeration_counts"]
    assert ec["total_enumerated_clean"] == ec["track_a_enumerated_clean"] + ec["track_b_enumerated_clean"]
    assert ec["total_enumerated_clean"] > 25000
    assert ec["fda_total_scored"] > 2200

    rd = m3["redocking_validation"]
    assert rd["TRPM8_9PB5_WT"]["pass_lt_2p0A"] is True
    assert rd["TRPM8_9PB5_WT"]["best_of_9_rmsd_A"] < 2.0
    assert rd["CHRM3_4U15"]["pass_lt_2p0A"] is True
    assert rd["CHRM3_4U15"]["top1_cnn_rmsd_A"] < 2.0
    assert rd["MRGPRX2_7S8O"]["pass_lt_2p0A"] is False

    # Experimental 6NR2 -> 9PB5 (1R,2S,5R)-WS-12 pose exported and non-clashing
    ws12_exp = m3["ws12_6nr2_experimental_pose"]
    assert ws12_exp["inchikey_verified"] == "HNSGVPAAXJJOPQ-XOKHGSTOSA-N"
    assert ws12_exp["vina_kcal"] < -6.0
    assert (ROOT / ws12_exp["pose_sdf"]).exists()

    # Experimental EC50-based OEM populated on TRPM8 clinical coolants
    t8_bm = {x["id"]: x for x in m3["trpm8_benchmarks"]}
    assert t8_bm["BM_WS12"]["oem_top_aq_exp"] > 50.0
    assert t8_bm["BM_CRYOSIM1"]["oem_top_aq_exp"] > 100.0

    # All Track B top leads strictly non-cationic (0 basic amines), synthetically accessible, oem_top_aq is None
    for x in m3["track_b_top_leads"][:40]:
        assert x["n_basic_amines"] == 0, f"Track B lead {x['id']} carries basic amine!"
        assert x["sa_score"] <= 3.5
        assert x.get("oem_top_aq") is None, f"Track B lead {x['id']} should not have dummy 1 uM OEM"
    assert any(x["is_soft_drug"] for x in m3["track_b_top_leads"][:5])


def test_module04_boltz2_v2_pre_s1_ablation_and_temporal_integrity() -> None:
    m4 = json.loads((PROC / "module04_boltz2_2026_benchmark.json").read_text(encoding="utf-8"))
    res = {r["job_name"]: r for r in m4["results"]}
    assert len(res) >= 20
    for jn, r in res.items():
        assert "error" not in r, f"Boltz-2 job {jn} errored"
        assert r.get("n_diffusion_samples", 0) == 5, f"Expected 5 diffusion samples in {jn}"
        assert r["clashes_lt_2p0a"] == 0, f"Steric clash in {jn}"
        st = r["stereo_3d"]
        if st.get("n_specified", 0) > 0:
            assert st["status"] == "PRESERVED", f"3D stereo inversion in {jn}: {st}"
        if "7S8O" in jn:
            assert r.get("temporal_split") == "PRE_CUTOFF_2021"
        else:
            assert r.get("temporal_split") == "POST_CUTOFF_2026"
    assert (ROOT / "data" / "structures" / "boltz2_2026_cifs.tar.gz").exists()


def test_module05_v4_zero_defect_popc_bilayer_md_physics_and_qa() -> None:
    m6 = json.loads((PROC / "module06_master_analysis.json").read_text(encoding="utf-8"))
    md_sum = m6["module05_explicit_popc_md_summary"]
    assert md_sum["n_total_replicas"] >= 20
    md_files = sorted(MD_DIR.rglob("metrics.json"))
    assert len(md_files) == md_sum["n_total_replicas"]

    for mp in md_files:
        d = json.loads(mp.read_text(encoding="utf-8"))
        jid = d["job_id"]
        assert d.get("schema_version") == "module05-v4-zero-defect", f"Stale non-v4 MD artifact: {jid}"
        assert d["final_clashes_lt_2p0a"] == 0, f"Post-MD clash in {jid}"
        assert 34.0 <= d["membrane_thickness_P_P_A"] <= 43.0, f"Unphysical POPC thickness in {jid}: {d['membrane_thickness_P_P_A']}"
        assert d["min_periodic_image_dist_A"] >= 12.0, f"Periodic image violation in {jid}: {d['min_periodic_image_dist_A']} A"
        assert d["frac_frames_image_lt_12A"] == 0.0, f"Frames < 12 A image separation in {jid}"
        assert d["protein_ca_rmsd_mean_2nd_A"] < 5.5, f"Unfolded receptor in {jid}"

        # ZERO exemptions for Tiotropium or any chiral ligand!
        if d["stereo_pre_md"]["n_specified"] > 0:
            assert d["stereo_pre_md"]["status"] == "PRESERVED", f"Pre-MD stereo error in {jid}"
            assert d["stereo_post_md"]["status"] == "PRESERVED", f"Post-MD chiral flip in {jid}"

        # Zero-defect SMD invariants: TRPM8 skipped; GPCR non-dissociated pulls uniform k=500 & extracted!
        smd = d.get("smd") or {}
        if d["receptor_key"].startswith("TRPM8"):
            assert smd.get("skipped_buried_vsld_channel") is True
        elif not d["dissociated_flag"] and not smd.get("skipped_already_dissociated"):
            assert smd.get("smd_protocol") == "directed_plusZ_gpcr_extracellular_exit_v4", f"Bad SMD protocol in {jid}"
            assert smd.get("k_pull_kj_mol_nm2") == 500.0, f"Non-uniform k_pull in {jid}"
            assert smd.get("smd_extracted_flag") is True, f"Ligand failed to extract in SMD: {jid}"
            assert smd.get("smd_delta_z_actual_A", 0.0) >= 15.0, f"Insufficient SMD extraction dz in {jid}"

    # Core headline control: (R)-ZINC-3573 vs physiological +1 Metformin (E164/D184 tether yet thermodynamic collapse!)
    assert md_sum["n_total_replicas"] == 29
    assert md_sum["global_min_periodic_image_dist_A"] >= 16.0
    sys_m = md_sum["systems"]
    z = sys_m["MRGPRX2_7S8O__ZINC3573"]
    met = sys_m["MRGPRX2_7S8O__METFORMIN"]
    assert z["n_dissociated"] == 0
    assert z["mmgbsa_dG_mean_kcal_mol"] < -25.0
    assert met["mmgbsa_dG_mean_kcal_mol"] > -10.0
    assert (met["mmgbsa_dG_mean_kcal_mol"] - z["mmgbsa_dG_mean_kcal_mol"]) >= 20.0
    assert z["mean_pocket_contact_occupancy"]["247"] > 0.85
    assert met["mean_pocket_contact_occupancy"]["247"] < 0.35

    # Non-OH control MRGANT_073 relocates (>8 A) while +OH MRGANT_077 stays retained (0/2)
    assert sys_m["MRGPRX2_7S8O__MRGANT_077"]["n_dissociated"] == 0
    assert sys_m["MRGPRX2_7S8O__MRGANT_073"]["n_dissociated"] == 1

    # 8-subunit TRPM8 9PB5 WT vs R842A pos-842 collapse
    wt_occ = sys_m["TRPM8_9PB5_WT__MENTHOL"]["trpm8_4subunit_geometry"]["canonical_trpm8_occ"]
    mut_occ = sys_m["TRPM8_9PB5_R842A__MENTHOL"]["trpm8_4subunit_geometry"]["canonical_trpm8_occ"]
    assert wt_occ["842"] > 0.70 and mut_occ["842"] < 0.35

    # Rat CHRM3 4U15 positive (Tiotropium) vs neutral negative control (Acetaminophen) & MRGANT_077
    tio = sys_m["CHRM3_4U15__TIOTROPIUM"]
    ace = sys_m["CHRM3_4U15__BM_ACETAMINOPHEN"]
    m77_c = sys_m["CHRM3_4U15__MRGANT_077"]
    assert tio["mmgbsa_dG_mean_kcal_mol"] < ace["mmgbsa_dG_mean_kcal_mol"] - 20.0
    assert tio["mmgbsa_dG_mean_kcal_mol"] < m77_c["mmgbsa_dG_mean_kcal_mol"] - 20.0
    assert tio["smd_work_mean_kcal_mol"] > 2.0 * m77_c["smd_work_mean_kcal_mol"]


def test_web_atlas_mirror_parity_and_js_syntax() -> None:
    assert (WEB / "index.html").exists() and (WEB / "data.json").exists()
    assert (DOCS / "index.html").exists() and (DOCS / "data.json").exists()
    assert (WEB / "index.html").read_bytes() == (DOCS / "index.html").read_bytes()
    assert (WEB / "data.json").read_bytes() == (DOCS / "data.json").read_bytes()
    html = (WEB / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert scripts, "No inline script found in web/index.html"
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
        tf.write(scripts[0])
        js_path = tf.name
    try:
        r = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
        assert r.returncode == 0, f"node --check failed: {r.stderr}"
    finally:
        Path(js_path).unlink(missing_ok=True)


def test_no_hardcoded_private_or_colab_paths() -> None:
    forbidden = ["/Users/", "/home/antigravity/", "/content/", "/opt/"]
    check_files = (
        list((ROOT / "scripts").glob("*.py"))
        + [WEB / "index.html"]
        + [
            PROC / "module01_summary.json",
            PROC / "module02_scaffold_ml_metrics.json",
            PROC / "module03_denovo_and_docking.json",
            PROC / "module04_boltz2_2026_benchmark.json",
            PROC / "module06_master_analysis.json",
        ]
    )
    if (ROOT / "MANUSCRIPT.md").exists():
        check_files.append(ROOT / "MANUSCRIPT.md")
    for fp in check_files:
        if not fp.exists():
            continue
        txt = fp.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in txt, f"Hardcoded private/Colab path '{bad}' found in {fp.name}"


def test_exact_pdb_residue_labels_in_code_and_web() -> None:
    """Regression test against mislabeled residue amino-acid letters (e.g., E170/Y247/C250/L1008)."""
    bad_tokens = ["E170", "Y247", "C250", "L1008"]
    for fp in [ROOT / "scripts" / "06_analyze_and_generate_figures.py", WEB / "index.html"]:
        txt = fp.read_text(encoding="utf-8")
        for bad in bad_tokens:
            assert bad not in txt, f"Incorrect residue label '{bad}' found in {fp.name}"


def test_manuscript_and_pdf_parity_if_built() -> None:
    ms_p = ROOT / "MANUSCRIPT.md"
    if not ms_p.exists():
        pytest.skip("MANUSCRIPT.md not yet drafted")
    ms = ms_p.read_text(encoding="utf-8")
    if "[PENDING" in ms:
        pytest.skip("MANUSCRIPT.md is a working draft awaiting final GPU MD completion")
    m2 = json.loads((PROC / "module02_scaffold_ml_metrics.json").read_text(encoding="utf-8"))
    m4 = json.loads((PROC / "module04_boltz2_2026_benchmark.json").read_text(encoding="utf-8"))
    m6 = json.loads((PROC / "module06_master_analysis.json").read_text(encoding="utf-8"))

    assert "25,607" in ms
    for tk, t in m2["tasks"].items():
        mk = "auroc" if t["task_type"] == "binary" else "spearman_rho"
        val_s = f"{t['ensemble_oof'][mk]:.4f}"
        assert val_s in ms, f"Module 02 {tk} ensemble metric ({val_s}) missing from MANUSCRIPT.md"
    for r in m4["results"]:
        if r.get("affinity_prob_binary") is not None:
            p_s = f"{r['affinity_prob_binary']:.4f}"
            assert p_s in ms, f"Module 04 {r['job_name']} P_bind ({p_s}) missing from MANUSCRIPT.md"

    m_abs = re.search(r"## Abstract\s*\n(.*?)\n---", ms, re.S)
    assert m_abs is not None
    abs_plain = re.sub(r"[`*#]", "", m_abs.group(1)).strip()
    words = len(abs_plain.split())
    assert words <= 300, f"Abstract has {words} words (>300 limit)"

    for bad in ["E170", "Y247", "C250", "L1008"]:
        assert bad not in ms, f"Incorrect residue label '{bad}' found in MANUSCRIPT.md"

    pdf = ROOT / "CholU_Bilayer_Physics_Design_Preprint.pdf"
    assert pdf.exists() and pdf.stat().st_size > 200_000
    for fig_rel in re.findall(r"!\[[^\]]*\]\((figures/[^)]+)\)", ms):
        assert (ROOT / fig_rel).exists(), f"Missing figure referenced in MANUSCRIPT.md: {fig_rel}"
    tot_ns = f"{m6['module05_explicit_popc_md_summary']['total_production_ns']:.0f}"
    assert tot_ns in ms, f"Total MD production ns ({tot_ns}) missing from MANUSCRIPT.md"

    # Full 19-row Table 3 cell-by-cell parity verification against module06_master_analysis.json
    sys_m = m6["module05_explicit_popc_md_summary"]["systems"]
    tbl3_rows = []
    in_t3 = False
    for ln in ms.splitlines():
        if ln.startswith("| Receptor | Ligand (Role) |"):
            in_t3 = True
            continue
        if in_t3:
            if not ln.startswith("|"):
                break
            if ln.startswith("|---"):
                continue
            cols = [c.strip() for c in ln.strip().strip("|").split("|")]
            tbl3_rows.append(cols)
    assert len(tbl3_rows) == 19, f"Expected 19 Table 3 rows, got {len(tbl3_rows)}"

    # Map Table 3 row keys to module06 systems in exact order
    expected_keys = [
        "MRGPRX2_7S8O__ZINC3573",
        "MRGPRX2_7S8O__METFORMIN",
        "MRGPRX2_7S8O__BM_EP262",
        "MRGPRX2_7S8O__BM_C9",
        "MRGPRX2_7S8O__MRGANT_050",
        "MRGPRX2_7S8O__MRGANT_077",
        "MRGPRX2_7S8O__MRGANT_073",
        "TRPM8_9PB5_WT__MENTHOL",
        "TRPM8_9PB5_R842A__MENTHOL",
        "TRPM8_9PB5_WT__BM_WS12",
        "TRPM8_9PB5_WT__T8COOL_011",
        "TRPM8_9PB5_WT__T8COOL_001",
        "TRPM8_9PB5_WT__T8COOL_020",
        "TRPM8_9PB5_WT__BM_QUERCETIN",
        "CHRM3_4U15__TIOTROPIUM",
        "CHRM3_4U15__BM_ACETAMINOPHEN",
        "CHRM3_4U15__MRGANT_077",
        "CHRM3_4U15__T8COOL_011",
        "CHRM3_4U15__T8COOL_001",
    ]
    for cols, sk in zip(tbl3_rows, expected_keys):
        s = sys_m[sk]
        ca_cell = cols[3].replace("*", "")
        lig_cell = cols[4].replace("*", "")
        drift_cell = cols[5].replace("*", "")
        dg_cell = cols[6].replace("*", "").replace("−", "-")
        pp_cell = cols[8].replace("*", "")
        img_cell = cols[9].replace("*", "")
        assert f"{s['protein_ca_rmsd_mean_A']:.2f}" in ca_cell, f"Table 3 Cα mismatch on {sk}: {ca_cell} vs {s['protein_ca_rmsd_mean_A']:.2f}"
        assert f"{s['ligand_rmsd_mean_A']:.2f}" in lig_cell, f"Table 3 LigRMSD mismatch on {sk}: {lig_cell} vs {s['ligand_rmsd_mean_A']:.2f}"
        assert f"{s['ligand_com_drift_mean_A']:.2f}" in drift_cell, f"Table 3 Drift mismatch on {sk}: {drift_cell} vs {s['ligand_com_drift_mean_A']:.2f}"
        assert f"{s['mmgbsa_dG_mean_kcal_mol']:.2f}" in dg_cell, f"Table 3 OBC2 mismatch on {sk}: {dg_cell} vs {s['mmgbsa_dG_mean_kcal_mol']:.2f}"
        assert f"{s['membrane_thickness_P_P_mean_A']:.1f}" in pp_cell, f"Table 3 P-P mismatch on {sk}: {pp_cell} vs {s['membrane_thickness_P_P_mean_A']:.1f}"
        assert f"{s['min_periodic_image_dist_A']:.1f}" in img_cell, f"Table 3 min_img mismatch on {sk}: {img_cell} vs {s['min_periodic_image_dist_A']:.1f}"

    # Stereochemical regression test: T8COOL_011 MD SMILES is cis-1,4 (RTIHRSSQAOSKDV-TXEJJXNPSA-N)
    from rdkit import Chem
    t11_md = json.loads((PROC / "md_results" / "TRPM8_9PB5_WT__T8COOL_011__r1" / "metrics.json").read_text(encoding="utf-8"))
    ik = Chem.MolToInchiKey(Chem.MolFromSmiles(t11_md["smiles"]))
    assert ik == "RTIHRSSQAOSKDV-TXEJJXNPSA-N", f"Unexpected T8COOL_011 MD InChIKey: {ik}"
    assert "cis-1,4" in t11_md["ligand_name"]
    assert "trans-1,4" not in t11_md["ligand_name"]
    assert "RTIHRSSQAOSKDV-TXEJJXNPSA-N" in ms

    # Sensitivity checks stored in module06
    sens = m6["module05_explicit_popc_md_summary"]["sensitivity_checks"]
    assert sens["metformin_ambertools_am1bcc_only"]["welch_p"] < 1e-3
    assert sens["trpm8_pos842_independent_replica_means_n2"]["welch_p"] < 0.05

