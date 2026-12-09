"""Regression and scientific invariant test suite for 09-eccrine-neuro-rescue (v1.1 Peer-Review Hardened)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
REPO_ROOT = ROOT.parent


def _load_script(name: str):
    p = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_json_strict_rfc8259_and_node_parse():
    """Every JSON artifact (processed + web + docs) must reject NaN/Infinity and parse cleanly in Node V8."""
    json_files = sorted(OUT.glob("*.json")) + [
        ROOT / "web" / "data" / "eccrine_neuro_rescue_v1.json",
        REPO_ROOT / "docs" / "eccrine-neuro-rescue" / "data" / "eccrine_neuro_rescue_v1.json",
    ]
    assert len(json_files) >= 6

    def _reject_const(tok: str):
        raise ValueError(f"Illegal non-RFC-8259 JSON token: {tok}")

    for jf in json_files:
        assert jf.exists(), f"Missing JSON: {jf}"
        txt = jf.read_text(encoding="utf-8")
        json.loads(txt, parse_constant=_reject_const)

    web_json = REPO_ROOT / "docs" / "eccrine-neuro-rescue" / "data" / "eccrine_neuro_rescue_v1.json"
    p = subprocess.run(
        [
            "node",
            "-e",
            f"const d = JSON.parse(require('fs').readFileSync({json.dumps(str(web_json))}, 'utf8')); "
            f"if (d.schema !== '09-eccrine-neuro-rescue-v1.1') process.exit(2);",
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, f"Node JSON.parse failed: {p.stderr}"


def test_module01_dermal_dilution_leakfree_drg_and_audited_interactome():
    m1 = json.loads((OUT / "module01_neuro_eccrine_summary.json").read_text())

    # 1. GSE192832 dermal-mass normalization & epidermal AQP5 confounding regression
    b2 = m1["gse192832_axis_b2"]
    assert b2["n_samples_total"] == 94
    dil = b2["aqp5_dilution_controlled_audit"]
    assert dil["COL1A1"]["raw_log2fc_LI"] < -1.5
    assert dil["COL1A2"]["raw_log2fc_LI"] < -1.5
    assert dil["AQP5"]["dermal3_normalized_delta_LI"] > 1.0  # Epidermal AQP5 surges vs dermal mass
    assert dil["CHRM3"]["dermal3_normalized_welch_p"] > 0.1  # CHRM3 attenuates to NS after dermal norm
    assert dil["KRT77"]["dermal3_normalized_welch_p"] > 0.05  # KRT77 attenuates to NS in LI
    assert dil["KRT77"]["dermal3_normalized_delta_NS"] < -1.5  # Drops deeper in peeling-skin NS
    assert dil["DCD"]["dermal3_normalized_delta_LI"] < -1.0 and dil["DCD"]["dermal3_normalized_welch_p"] < 0.05
    assert dil["PIP"]["dermal3_normalized_delta_LI"] < -1.0 and dil["PIP"]["dermal3_normalized_welch_p"] < 0.05
    # Round-2: Explicit dermal3 BH-FDR confirms DCD/PIP are nominal (FDR > 0.05) across both 7-eccrine & all-14 families
    assert 0.05 < float(dil["DCD"]["dermal3_normalized_fdr_7eccrine"]) < 0.15
    assert 0.05 < float(dil["PIP"]["dermal3_normalized_fdr_7eccrine"]) < 0.15
    assert 0.05 < float(dil["DCD"]["dermal3_normalized_fdr_all14"]) < 0.15
    assert 0.05 < float(dil["PIP"]["dermal3_normalized_fdr_all14"]) < 0.15

    # GSE305684 ductal KRT16/HSPA1A/DNAJB1 exact FDR = 0.1373 (never stale 0.127)
    duct = pd.read_csv(OUT / "gse305684_eccrine_duct_de.csv").set_index("gene")
    assert abs(float(duct.loc["KRT16", "fdr_mwu"]) - 0.1373) < 0.002

    # GSE130973 keratinocyte AQP5 UMI confounding + endothelial recovery + obligate CALCRL+RAMP1
    g13 = m1["gse305684_and_gse130973"]
    assert g13["gse130973_aqp5_epidermal_confounding"]["keratinocyte_to_eccrine_aqp5_umi_ratio"] > 3.0
    assert g13["gse130973_cell_counts"]["Skin_Endothelial"] >= 500
    assert g13["gse130973_cgrp_heterodimer_audit"]["endothelial_calcrl_and_ramp1_n"] >= 10
    assert g13["gse130973_cgrp_heterodimer_audit"]["mast_calcrl_and_ramp1_n"] == 0

    # GSE192832 forensic orientation check on SPINK5
    p192 = pd.read_csv(OUT / "gse192832_axis_b2_hyperkeratosis_panel.csv").set_index("gene")
    assert float(p192.loc["SPINK5", "log2fc_LI"]) > 0.5
    assert float(p192.loc["SPINK5", "log2fc_NS"]) < -0.5

    # 2. Leak-free held-out human DRG replication (excluding 12 pool-gating markers)
    drg = m1["human_drg_and_tricellular"]
    assert drg["gse249746_n_qc_neurons"] == 1061
    assert drg["gse168243_n_qc_nuclei"] >= 1800
    assert len(drg["gse168243_gating_markers"]) == 12
    rc = drg["cross_cohort_drg_replication"]
    assert rc["n_heldout_non_gating_genes"] >= 60
    assert rc["heldout_mean_expression_spearman_rho"] > 0.80
    assert rc["heldout_pn_vs_ltmr_delta_spearman_rho"] > 0.75
    assert rc["heldout_direction_concordant_pct"] >= 75.0
    # Round-2: ADCYAP1 is explicitly discordant across cohorts (must never be claimed concordant)
    drg_df = pd.read_csv(OUT / "human_drg_specificity_and_gse168243_replication.csv").set_index("gene")
    assert bool(drg_df.loc["ADCYAP1", "replicated_direction"]) is False

    # 3. Biochemically audited interactome: no HPGDS->PTGER3, no KLK7->F2RL1, endothelial CALCRL_RAMP1 passes
    inter = pd.read_csv(OUT / "tricellular_eccrine_mast_drg_interactome.csv")
    assert not ((inter["ligand"] == "HPGDS") & (inter["receptor"] == "PTGER3")).any()
    assert not (inter["ligand"] == "KLK7").any()
    assert ((inter["ligand"] == "HPGDS") & (inter["receptor"] == "PTGDR") & (inter["fdr_perm_vs_ltmr"] < 0.05)).any()
    assert ((inter["ligand"] == "PTGES3") & (inter["receptor"] == "PTGER3") & (inter["fdr_perm_vs_ltmr"] < 0.05)).any()
    assert ((inter["receiver"] == "Skin_Endothelial") & (inter["receptor"] == "CALCRL_RAMP1") & (inter["fdr_perm_vs_ltmr"] < 0.05)).any()
    # SAA1->TLR2 cleanly demoted by max-7 permutation
    saa = inter[(inter["ligand"] == "SAA1") & (inter["receptor"] == "TLR2")].iloc[0]
    assert float(saa["fdr_perm_vs_ltmr"]) > 0.05


def test_module02_memantine_active_comparator_and_ionization_topical_guard():
    m2 = json.loads((OUT / "module02_lincs_faers_summary.json").read_text())
    fdf = pd.read_csv(OUT / "faers_chembl_axis_b_neuro_eccrine_audit.csv").set_index("drug")

    # Round-2: Genuinely size-matched & universe-matched LINCS L1000 random controls (64/61 & 80/80 at limit=250)
    rcp = m2["lincs_l1000"]["random_control_protocol"]
    assert rcp["b1_size"] == [64, 61]
    assert rcp["b2_size"] == [80, 80]
    assert rcp["n_draws_each"] == 5 and rcp["limit"] == 250
    b2_lincs = pd.read_csv(OUT / "lincs_l1000_axis_b2_hyperkeratosis_repurposing.csv")
    for p_name in ("SB-242235", "losmapimod"):
        hit = b2_lincs[b2_lincs["pert_name"].str.lower() == p_name.lower()]
        assert len(hit) >= 1 and int(hit.iloc[0]["random_hit_freq_of_5"]) == 0

    assert m2["faers_chembl_audit"]["faers_denominators"]["total_reports"] > 20_000_000
    assert m2["faers_chembl_audit"]["n_drugs_audited"] >= 70
    assert "Memantine" in fdf.index
    # Live ChEMBL recovery of Desloratadine (CHEMBL1172, CHRM3 Ki < 150 nM)
    assert fdf.loc["Desloratadine", "chembl_id"] == "CHEMBL1172"
    assert float(fdf.loc["Desloratadine", "nm_CHRM3"]) < 150.0

    # Exact geometric-median identity: nm = 10^(9 - pchembl) across all 9 targets
    for t in ("CHRM3", "CHRM2", "HRH1", "MRGPRX2", "TRPV1", "F2RL1", "CACNA2D1", "SCN10A", "CHRNA7"):
        sub = fdf.dropna(subset=[f"pchembl_{t}", f"nm_{t}"])
        for _, r in sub.iterrows():
            expected = 10.0 ** (9.0 - float(r[f"pchembl_{t}"]))
            actual = float(r[f"nm_{t}"])
            assert abs(actual - round(expected, 2)) <= max(0.02, 0.005 * expected)

    # Memantine marginal AND mutually-exclusive active-comparator audit + assay-type export
    mem_aud = m2["faers_chembl_audit"]["dementia_active_comparator_cardiac_audit"]
    assert float(mem_aud["Memantine"]["raw_cardiac_ror"]) > 5.0
    assert float(mem_aud["Donepezil"]["ror_vs_memantine_active_comparator"]) > 1.2
    assert float(mem_aud["Donepezil"]["p_vs_memantine"]) < 1e-5
    assert int(mem_aud["Donepezil"]["n_co_prescribed_with_memantine"]) > 3000
    assert float(mem_aud["Donepezil"]["ror_vs_memantine_mutually_exclusive"]) > 1.2
    assert float(mem_aud["Donepezil"]["p_vs_memantine_mutually_exclusive"]) < 1e-6
    assert float(mem_aud["Rivastigmine"]["ror_vs_memantine_active_comparator"]) < 1.0
    assert int(mem_aud["Rivastigmine"]["n_co_prescribed_with_memantine"]) > 500
    assert float(mem_aud["Rivastigmine"]["ror_vs_memantine_mutually_exclusive"]) < 1.0
    assert fdf.loc["Pilocarpine", "type_CHRM3"] == "EC50"
    assert fdf.loc["Pilocarpine", "type_CHRM2"] == "KI"

    # Aligned topical_viable ionization guard across ALL 70 drugs (ZERO contradictions!)
    contradictions = fdf[fdf["topical_viable"].fillna(False).astype(bool) & fdf["ionizable_dermal_caveat"].fillna(False).astype(bool)]
    assert len(contradictions) == 0, f"Ionizable topical_viable contradictions: {list(contradictions.index)}"
    assert bool(fdf.loc["Pregabalin", "ionizable_dermal_caveat"]) is True
    assert bool(fdf.loc["Pregabalin", "topical_viable"]) is False
    assert bool(fdf.loc["Gabapentin", "topical_viable"]) is False
    assert bool(fdf.loc["Glycopyrrolate", "topical_viable"]) is False
    assert bool(fdf.loc["Salicylic acid", "topical_viable"]) is False
    assert bool(fdf.loc["Lidocaine", "topical_viable"]) is True
    assert float(fdf.loc["Amitriptyline", "ror_sweat_shutdown"]) > 4.0
    assert float(fdf.loc["Pregabalin", "ror_sweat_shutdown"]) < 1.5
    assert float(fdf.loc["Nortriptyline", "p_sweat_shutdown"]) > 0.05  # n=1 NS


def test_module03_06_chrm3_p217_strict_supralid_and_stratified_chembl():
    manifest = json.loads((OUT / "boltz2_rescue_manifest.json").read_text())
    va = manifest["vestibule_structural_audit"]
    assert va["orthosteric_n_contacts_5a"] == 14
    assert va["orthosteric_conservation_pct"] == 100.0
    assert va["allosteric_vestibule_n_contacts_5a"] == 15
    assert len(va["allosteric_selectivity_handles"]) == 8
    # Off-by-one bug fixed: P217 (construct 152), NOT V216 (151)!
    chrm3_rec = manifest["receptors"]["CHRM3_dICL3"]
    assert 152 in chrm3_rec["vestibule_construct_idx"] and 151 not in chrm3_rec["vestibule_construct_idx"]
    assert "P217" in chrm3_rec["vestibule_human_labels"] and "V216" not in chrm3_rec["vestibule_human_labels"]
    assert len(chrm3_rec["upper_vestibule_construct_idx"]) == 11
    assert len(chrm3_rec["orthosteric_core_construct_idx"]) == 5

    # Round-3: PAR2_F2RL1 5NDZ extrahelical labels must match verified 3D contacts (no bogus Phe240/Ala244/Leu211)
    assert manifest["receptors"]["PAR2_F2RL1"]["allosteric_5ndz_extrahelical_labels"] == ["Ala120", "Phe154", "Asn158", "Tyr210"]

    # Aligned topical_viable across manifest ligands, manifest["jobs"], AND md_targets_config.json (ZERO contradictions!)
    for grp in ("suite1_ligands", "suite2_ligands", "jobs"):
        for lig in manifest[grp]:
            nm = lig.get("name", lig.get("job_id"))
            assert not (bool(lig.get("topical_viable")) and bool(lig.get("ionizable_dermal_caveat"))), f"Manifest contradiction: {nm}"
    bqca_man = [l for l in manifest["suite1_ligands"] if l["name"] == "BQCA"][0]
    assert bool(bqca_man["topical_viable"]) is False and bool(bqca_man["ionizable_dermal_caveat"]) is True
    # Pyridine N-oxide CHEMBL5184300 must NOT be falsely flagged as quaternary ammonium
    nox = [l for l in manifest["suite2_ligands"] if l["name"] == "CHEMBL5184300"][0]
    assert bool(nox["ionizable_dermal_caveat"]) is False
    md_cfg = json.loads((OUT / "md_targets_config.json").read_text())
    for t in md_cfg["targets"]:
        assert not (bool(t.get("topical_viable")) and bool(t.get("ionizable_dermal_caveat"))), f"md_targets_config contradiction: {t['job_id']}"
    sal_t = [t for t in md_cfg["targets"] if "Salicylic" in t["ligand_name"]][0]
    assert bool(sal_t["topical_viable"]) is False

    # EP262 stereospecific SMILES
    ep = [l for l in manifest["suite2_ligands"] if l["name"] == "EP262"][0]
    assert ep["has_stereo_tags"] is True and "@" in ep["smiles"]

    # Round-2: scripts/04 must enforce --use_potentials for future Boltz-2 runs
    s04_txt = (ROOT / "scripts" / "04_colab_boltz2_massive_screen.py").read_text(encoding="utf-8")
    assert "--use_potentials" in s04_txt

    # Strict supralid audit: ONLY BQCA passes in CHRM3+ACh; 0/8 congeneric antagonists pass
    m6 = json.loads((OUT / "module06_integrated_rescue_summary.json").read_text())
    assert m6["boltz2_total_completed"] == 265
    assert m6["boltz2_cifs_archived"] == 265
    s1_sum = m6["suite1_ternary_summary"]
    assert s1_sum["chrm3_strict_supralid_ligands"] == ["BQCA"]
    assert s1_sum["n_congeneric_chrm3_antagonists_passing_strict_supralid"] == 0
    assert float(s1_sum["chembl149484_audit"]["chrm3_cand_orth_core_a"]) < 3.5
    assert float(s1_sum["chembl149484_audit"]["chrm3_ach_wn_a"]) > 8.0

    # Round-2 & Round-3 Landmark 265-CIF 3D stereochemistry audit (incl. achiral sub-audit & IUPAC labels)
    c3d = m6["boltz2_stereochemistry_audit"]["cif_3d_stereochemistry_audit"]
    assert c3d["n_complexes_total"] == 265
    assert c3d["n_fully_assigned_chiral"] == 111
    assert c3d["n_tetrahedral_chiral_inverted"] == 70
    assert c3d["n_exact_3d_stereo_match"] == 36
    assert c3d["n_bond_perception_failed_all265"] == 2
    ach = c3d["achiral_sub_audit"]
    assert ach["ring_stereo_inverted_jobs"] == ["S2_MRGPRX2_Abrocitinib"]
    assert set(ach["ez_alkene_inverted_jobs"]) == {"S2_CHRM3_Capsaicin", "S2_MRGPRX2_Acitretin"}
    assert ach["achiral_bond_perception_failed_jobs"] == ["S2_CHRM3_Losmapimod"]
    assert c3d["ep262_across_receptors"]["S2_MRGPRX2_EP262"]["status"] == "tetrahedral_chiral_inverted"
    assert c3d["ep262_across_receptors"]["S2_MRGPRX2_EP262"]["iupac_observed"] == "(1S,3R)"
    assert c3d["ep262_across_receptors"]["S2_CHRM3_EP262"]["status"] == "exact_3d_stereo_match"
    assert c3d["ep262_across_receptors"]["S2_PAR2_EP262"]["status"] == "exact_3d_stereo_match"

    # Stratified ChEMBL audit (no Simpson's pooling; n=8 diverse Ki CHRM3 now significant incl. Desloratadine)
    bm = m6["boltz2_external_chembl_benchmark"]
    assert "muscarinic_all_pooled" not in bm
    assert bm["CHRM3_binary_diverse_ki"]["n"] == 8
    assert float(bm["CHRM3_binary_diverse_ki"]["spearman_rho"]) > 0.70
    assert float(bm["CHRM3_binary_diverse_ki"]["spearman_p"]) < 0.05
    assert float(bm["CHRM3_binary_diverse_ki"]["auroc_p7_pic50"]) > 0.80
    assert bm["PAR2_binary_dedup_scaffolds"]["n"] == 9
    assert bm["congeneric_chrm3_series_audit"]["median_pairwise_morgan2_tanimoto"] > 0.6

    # Strict 3-tier Suite 2 safety: Anticholinergic risks + Desloratadine + Fexofenadine flagged; Cetirizine clean!
    s2 = pd.read_csv(OUT / "suite2_mrgprx2_vs_chrm3_topical_screen.csv").set_index("ligand_name")
    assert len(s2[s2["topical_viable"].fillna(False).astype(bool) & s2["ionizable_dermal_caveat"].fillna(False).astype(bool)]) == 0
    for ac_drug in (
        "Olanzapine", "Promethazine", "Amitriptyline", "Cyproheptadine",
        "Diphenhydramine", "Glycopyrrolate", "Desloratadine", "Fexofenadine",
    ):
        assert s2.loc[ac_drug, "sweat_safety_tier"] == "Anticholinergic_or_FAERS_Sweat_Risk", ac_drug
        assert bool(s2.loc[ac_drug, "faers_sweat_sparing"]) is False
    assert s2.loc["Cetirizine", "sweat_safety_tier"] == "Confirmed_FAERS_Sweat_Sparing"
    assert bool(s2.loc["Cetirizine", "faers_sweat_sparing"]) is True
    # Legacy blacklisted LINCS B1 artifacts relabeled transparently
    for bl in ("Cisapride", "Phenacemide"):
        assert s2.loc[bl, "role"] == "LINCS_AxisB1_Blacklisted_Legacy"
    # Untested low-N preclinical probes cannot be labeled Confirmed_FAERS_Sweat_Sparing
    for probe in ("EP262", "Saracatinib", "Flumatinib"):
        assert s2.loc[probe, "sweat_safety_tier"] == "Unconfirmed_Preclinical_LowN"

    # Integrated matrix BQCA alignment & no silent missing-key False for SB-242235
    mat = pd.read_csv(OUT / "axis_b_integrated_therapeutic_matrix.csv")
    bqca_rows = mat[mat["representative_drug"].astype(str).str.contains("BQCA", na=False)]
    assert len(bqca_rows) == 1 and bool(bqca_rows.iloc[0]["topical_viable"]) is False
    sb_rows = mat[mat["representative_drug"].astype(str).str.contains("SB-242235", na=False)]
    assert len(sb_rows) == 1 and pd.isna(sb_rows.iloc[0]["topical_viable"])


def test_module05_ach_aziridinium_and_3d_stereo_guards_md_audit_and_web_trajectories():
    # 1. Regression tests directly on archived Boltz-2 CIFs + synthetic stereochemistry edge cases!
    m05 = _load_script("05_colab_openmm_explicit_md.py")
    from rdkit import Chem
    from rdkit.Chem import AllChem
    import pytest

    def _embed(smi: str):
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(m, randomSeed=42)
        return m

    # 1-pre. Round-3 synthetic verify_3d_stereochemistry() edge-case guards:
    # (a) Partially-assigned chiral input: faithful center MUST PASS, inverted assigned center MUST FAIL!
    assert m05.verify_3d_stereochemistry(_embed("C[C@H](F)[C@H](Cl)Br"), "C[C@H](F)C(Cl)Br")["stereo_ok"] is True
    assert m05.verify_3d_stereochemistry(_embed("C[C@@H](F)[C@H](Cl)Br"), "C[C@H](F)C(Cl)Br")["stereo_ok"] is False
    # (b) Unassigned alkene CC=CC embedded as E MUST PASS; assigned E alkene embedded as Z MUST FAIL!
    assert m05.verify_3d_stereochemistry(_embed("C/C=C/C"), "CC=CC")["stereo_ok"] is True
    assert m05.verify_3d_stereochemistry(_embed("C/C=C\\C"), "C/C=C/C")["stereo_ok"] is False

    manifest = json.loads((OUT / "boltz2_rescue_manifest.json").read_text())
    smi_by_job = {j["job_id"]: j["smiles"] for j in manifest["jobs"]}

    tar_path = ROOT / "data" / "structures" / "boltz2_rescue_cifs.tar.gz"
    assert tar_path.exists()
    with tarfile.open(tar_path, "r:gz") as tf, tempfile.TemporaryDirectory() as td:
        # 1a. Compressed ACh geometry in S1_CHRM3_CHEMBL149484.cif -> must build exact 26 atoms / 25 bonds
        member = [m for m in tf.getmembers() if m.name.endswith("S1_CHRM3_CHEMBL149484.cif")][0]
        cif_path = Path(td) / "S1_CHRM3_CHEMBL149484.cif"
        cif_path.write_bytes(tf.extractfile(member).read())
        _, lig_chains = m05.parse_boltz_cif(cif_path)
        ach_mol, _ = m05.build_3d_rdkit_ligand_from_cif(lig_chains["B"], "CC(=O)OCC[N+](C)(C)C", resname="ACH")
        assert ach_mol.GetNumAtoms() == 26
        assert ach_mol.GetNumBonds() == 25
        assert Chem.MolToSmiles(Chem.RemoveHs(ach_mol), canonical=True) == "CC(=O)OCC[N+](C)(C)C"

        # 1b. Round-2 3D stereo hard gate MUST REJECT Boltz-2 chiral-inverted S2_MRGPRX2_EP262.cif (IUPAC 1S,3R vs 1R,3S)!
        ep_member = [m for m in tf.getmembers() if m.name.endswith("S2_MRGPRX2_EP262.cif")][0]
        ep_cif = Path(td) / "S2_MRGPRX2_EP262.cif"
        ep_cif.write_bytes(tf.extractfile(ep_member).read())
        _, ep_chains = m05.parse_boltz_cif(ep_cif)
        with pytest.raises(RuntimeError, match="3D stereochemistry verification failed"):
            m05.build_3d_rdkit_ligand_from_cif(ep_chains["B"], smi_by_job["S2_MRGPRX2_EP262"], resname="LIG", require_3d_stereo_match=True)

        # 1c. Round-2 3D stereo hard gate MUST ACCEPT chiral-faithful S2_MRGPRX2_R_ZINC3573.cif ((R))!
        rz_member = [m for m in tf.getmembers() if m.name.endswith("S2_MRGPRX2_R_ZINC3573.cif")][0]
        rz_cif = Path(td) / "S2_MRGPRX2_R_ZINC3573.cif"
        rz_cif.write_bytes(tf.extractfile(rz_member).read())
        _, rz_chains = m05.parse_boltz_cif(rz_cif)
        rz_mol, _ = m05.build_3d_rdkit_ligand_from_cif(rz_chains["B"], smi_by_job["S2_MRGPRX2_R_ZINC3573"], resname="LIG", require_3d_stereo_match=True)
        assert rz_mol.GetNumHeavyAtoms() == 23

        # 1d. Round-3: Achiral adamantane cage S2_MRGPRX2_Adapalene.cif MUST PASS (no false bridgehead failure)!
        ad_member = [m for m in tf.getmembers() if m.name.endswith("S2_MRGPRX2_Adapalene.cif")][0]
        ad_cif = Path(td) / "S2_MRGPRX2_Adapalene.cif"
        ad_cif.write_bytes(tf.extractfile(ad_member).read())
        _, ad_chains = m05.parse_boltz_cif(ad_cif)
        ad_mol, _ = m05.build_3d_rdkit_ligand_from_cif(ad_chains["B"], smi_by_job["S2_MRGPRX2_Adapalene"], resname="LIG", require_3d_stereo_match=True)
        assert ad_mol.GetNumHeavyAtoms() == 31

        # 1e. Round-3: Pseudo-achiral cyclobutane cis->trans inversion S2_MRGPRX2_Abrocitinib.cif MUST FAIL!
        ab_member = [m for m in tf.getmembers() if m.name.endswith("S2_MRGPRX2_Abrocitinib.cif")][0]
        ab_cif = Path(td) / "S2_MRGPRX2_Abrocitinib.cif"
        ab_cif.write_bytes(tf.extractfile(ab_member).read())
        _, ab_chains = m05.parse_boltz_cif(ab_cif)
        with pytest.raises(RuntimeError, match="ring_cis_trans_inversion"):
            m05.build_3d_rdkit_ligand_from_cif(ab_chains["B"], smi_by_job["S2_MRGPRX2_Abrocitinib"], resname="LIG", require_3d_stereo_match=True)

    # 2. Dual covalent + 3D stereochemical MD audit invariants
    m6 = json.loads((OUT / "module06_integrated_rescue_summary.json").read_text())
    md = m6["openmm_explicit_md_summary"]
    assert md["n_complexes_run"] == 12
    assert md["n_complexes_covalently_verified"] == 11
    assert md["n_complexes_cov_and_stereo_verified"] == 9
    assert md["total_production_ns_verified"] == 220.0
    assert md["total_production_ns_cov_and_stereo_verified"] == 180.0
    assert md["n_stable_bound_poses_cov_and_stereo_verified"] == 8
    assert md["quarantined_job_ids"] == ["S1_CHRM3_CHEMBL149484"]
    assert md["stereo_inverted_job_ids"] == ["S2_MRGPRX2_EP262", "S1_CHRM2_CHEMBL149484"]
    assert md["unstable_verified_job_ids"] == ["S1_CHRM2_LY2119620"]
    assert md["mw_confounding_mrgprx2_de_vs_nha"]["pearson_r"] < -0.90
    assert md["mw_confounding_mrgprx2_stereo_verified_de_vs_nha"]["pearson_r"] < -0.90

    # 3. Exact recomputation of scorecard eq10ns metrics directly from openmm_md_trajectories.csv
    sc = pd.read_csv(OUT / "openmm_md_scorecard.csv").set_index("job_id")
    tr = pd.read_csv(OUT / "openmm_md_trajectories.csv")
    for jid, row in sc.iterrows():
        sub = tr[(tr["job_id"] == jid) & (tr["time_ns"] > 10.0)]
        assert len(sub) >= 95
        assert abs(float(sub["lig_heavy_rmsd_a"].mean()) - float(row["eq10ns_lig_rmsd_mean_a"])) < 0.01
        e_sub = sub["e_total_kcal"].dropna()
        assert len(e_sub) >= 45
        assert abs(float(e_sub.mean()) - float(row["eq10ns_e_total_kcal"])) < 0.05

    # 4. Web JSON trajectory e_total_kcal bug regression: MUST be 100% non-null across all 12 complexes!
    web_d = json.loads((REPO_ROOT / "docs" / "eccrine-neuro-rescue" / "data" / "eccrine_neuro_rescue_v1.json").read_text())
    for jid, obj in web_d["openmm_md"]["trajectories"].items():
        et = obj["e_total_kcal"]
        assert len(et) == 100
        assert all(v is not None for v in et), f"Null e_total_kcal found in web trajectory for {jid}"


def test_core_unit_math_and_manuscript_table_parity():
    m02 = _load_script("02_lincs_l1000_repurposing_and_faers_neuro_audit.py")
    m03 = _load_script("03_structural_library_and_allosteric_design.py")
    m06 = _load_script("06_analyze_structural_md_and_triangulate.py")

    ror, lo, hi, pv = m02.calc_ror(20, 80, 10, 990)
    assert abs(ror - 24.75) < 0.05 and lo < ror < hi and pv < 1e-8

    # Potts-Guy dermal permeability + ionization guards (incl. pyridine N-oxide NOT flagged as quat-N)
    assert m02.rdkit_dermal_bbb_props("CCN(CC)CC(=O)Nc1c(C)cccc1C")["topical_viable"] is True
    assert m02.rdkit_dermal_bbb_props("CC(C)C[C@H](CN)CC(=O)O")["topical_viable"] is False  # Pregabalin zwitterion
    assert m02.rdkit_dermal_bbb_props("C[N+]1(C)CCC(OC(=O)C(O)(c2ccccc2)C2CCCC2)C1")["topical_viable"] is False  # Glycopyrrolate
    assert m02.rdkit_dermal_bbb_props("O=C(O)c1ccccc1O")["topical_viable"] is False  # Salicylic acid carboxylic caveat
    assert m02.rdkit_dermal_bbb_props("C[C@@H](C(=O)Nc1cnc(Oc2ccc(F)cc2F)cn1)N1CCC(F)(F)[C@@H](c2cc[n+]([O-])cc2)C1")["ionizable_dermal_caveat"] is False

    pairs = m03.nw_align_pairs("ACDEFGH", "ACDFGH")
    assert len(pairs) == 6
    P = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    R_true = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    Q = P @ R_true + np.array([5.0, -2.0, 1.5])
    rmsd, _, _ = m03.kabsch_align(P, Q)
    assert rmsd < 1e-6
    assert m06.compute_auroc(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1])) == 1.0

    # Manuscript parity regressions (Round-1, Round-2 & Round-3)
    ms = (ROOT / "MANUSCRIPT.md").read_text(encoding="utf-8")
    m_abs = re.search(r"## Abstract\n+(.*?)\n+---", ms, flags=re.S)
    assert m_abs is not None and len(re.findall(r"\S+", m_abs.group(1))) <= 300
    assert "pChEMBL = 6.80" in ms and "pChEMBL 7.72" not in ms and "pChEMBL = 7.72" not in ms
    assert "QUARANTINED" in ms and "Memantine" in ms
    assert "FDR = 0.127" not in ms and "FDR = 0.137" in ms
    assert "70/111" in ms and "180.0 ns" in ms
    assert "IUPAC `(1S,3R)`" in ms and "| `CFTR` |" in ms
    assert "stereospecific EP262 MD" not in ms
    assert "ADCYAP1` was discordant" in ms


def test_web_app_js_full_mirror_figures_pdf_and_checksums():
    web_root = ROOT / "web"
    docs_root = REPO_ROOT / "docs" / "eccrine-neuro-rescue"
    # Every single mirrored file under web/ MUST be byte-identical to docs/eccrine-neuro-rescue/!
    web_files = sorted(p.relative_to(web_root) for p in web_root.rglob("*") if p.is_file())
    assert len(web_files) >= 32  # index.html + JSON + 7 figs + 24 structures
    for rel in web_files:
        assert (docs_root / rel).exists(), f"Missing mirrored file in docs/: {rel}"
        assert (web_root / rel).read_bytes() == (docs_root / rel).read_bytes(), f"Mirror drift: {rel}"

    html_txt = (docs_root / "index.html").read_text(encoding="utf-8")
    assert "Outside Vest." in html_txt
    assert "70/111" in html_txt
    assert "rows.slice(0, 15)" in html_txt  # Rank-13 losmapimod visible in Tab 3 LINCS B2 table!
    assert "MW&gt;450 | HBD&ge;4" in html_txt  # Exact BBB exclusion rule on checkbox!
    assert "r.p_sweat_shutdown" in html_txt  # NS gate on Tab 3 FAERS badges!
    assert html_txt.index('setStyle({ hetflag: true }') < html_txt.index('setStyle({ chain: "C" }')  # Chain C cyan preserved!
    assert "CHRM3 & KRT77 both drop deeper in peeling" not in html_txt
    js = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html_txt, flags=re.S | re.I)[0]
    p = subprocess.run(["node", "--check", "-"], input=js, text=True, capture_output=True)
    assert p.returncode == 0, p.stderr

    figs = sorted((ROOT / "figures").glob("fig*.png"))
    assert len(figs) == 7
    assert (ROOT / "Neuro_Eccrine_Rescue_AxisB_Cholinergic_Urticaria_Preprint.pdf").stat().st_size > 100_000
    assert (ROOT / "CITATION.cff").exists()

    sums = (ROOT / "data" / "SHA256SUMS.txt").read_text().splitlines()
    assert len(sums) >= 25
    for line in sums:
        if not line.strip():
            continue
        expected_hash, rel = line.split("  ", 1)
        target = ROOT / rel
        assert target.exists(), f"Missing checksummed file: {rel}"
        assert hashlib.sha256(target.read_bytes()).hexdigest() == expected_hash
