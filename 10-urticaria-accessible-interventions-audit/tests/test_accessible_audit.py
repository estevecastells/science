#!/usr/bin/env python3
"""
Automated Verification, Manuscript-Table Parity & Regression Suite for Investigation 10:
`10-urticaria-accessible-interventions-audit` (v2.0 Post-Adversarial Review).

Permanent regression guards covering every Round-1 Reviewer #2A & #2B critique:
  1. Exact molecular formula / InChIKey identity + verified amino-acid coordinates on all 4 constructs
     (including MRGPRX2 Leu247 & Tyr279, CHRM3/HRH1 GSGS linkers, and TRPM8 VSLD cleft).
  2. Module 01 programmatic ClinicalTrials.gov adjudication (sweat_therapy == 0 CT.gov, diphenhydramine == 0 CT.gov,
     14/14 phytochemicals 0/0/0, pre-1991 ketotifen RCT capture) + 100% live-verified PMID integrity for MANUSCRIPT.md.
  3. Module 02 unified Ki-priority parity across Modules 02 & 03, exact OEM_oral & conjugate ceiling invariants
     (OEM_oral_conj_ceil >= OEM_oral on 31/31 compounds incl. rupatadine & calcitriol), Cleek-Bunge + Delaney ESOL
     Higuchi aqueous saturation (C_donor <= S_aq), clinical CHRM3 occupancy (ketotifen < 1% vs doxepin/diphenhydramine),
     and zero physical-cooling chemical crosswalk leaks.
  4. Module 03 21.05M openFDA FAERS word-boundary integrity (PS + concom <= crude_a on 33/33 drugs),
     Union-Find 909->713 duplicate-chain forensics (Phillips-2014 collapse -> diphenhydramine therapeutic == 0),
     empirical p_PS role-matched denominators, Pure M3 21.9x/18.8x enrichment, and honest 1st-gen H1 null.
  5. Module 04b 84-complex GPU Boltz-2 (--use_potentials) CIF archive, RDKit FindPotentialStereo separation
     (24 stereospecific + 20 racemates/E-Z + 40 achiral = 84), HRH1/CHRM3 calibration, and honest TRPM8_TM / EP262 limits.
  6. Automated Markdown Table 1, Table 2, Table 3, and Table 4 numeric parity against processed JSON outputs.
  7. Byte-identical web/ <-> docs/ mirror, solubility-clamped simulator logic, node --check, valid Preprint PDF
     (Abstract <= 300 words), SHA256SUMS.txt cryptographic verification, and zero hardcoded private paths.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
STRUCT = ROOT / "data" / "structures"
FIGS = ROOT / "figures"
WEB_LOCAL = ROOT / "web"
WEB_DOCS = ROOT.parent / "docs" / "urticaria-accessible-audit"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse_md_table(md_text: str, heading_prefix: str) -> list[dict[str, str]]:
    """Extract a GitHub-flavored Markdown table immediately following a table caption line."""
    lines = md_text.splitlines()
    start = None
    for idx, ln in enumerate(lines):
        if ln.strip().startswith(heading_prefix):
            start = idx + 1
            break
    assert start is not None, f"Table caption not found: {heading_prefix}"
    while start < len(lines) and not lines[start].strip().startswith("|"):
        start += 1
    tbl = []
    while start < len(lines) and lines[start].strip().startswith("|"):
        tbl.append([c.strip() for c in lines[start].strip().strip("|").split("|")])
        start += 1
    assert len(tbl) >= 3, f"Malformed table under {heading_prefix}"
    headers = tbl[0]
    rows = []
    for r in tbl[2:]:
        rows.append(dict(zip(headers, r)))
    return rows


def clean_num(cell: str) -> float:
    txt = re.sub(r"[*`×†‡§,]", "", cell).strip()
    m = re.search(r"-?\d+(?:\.\d+)?", txt)
    assert m is not None, f"No numeric value found in cell: {cell!r}"
    return float(m.group(0))


def test_01_chembl_molecular_identity_and_receptor_sequences() -> None:
    """Assert exact molecular formulas and verified receptor residue coordinates across all 4 constructs."""
    expected_formulas = {
        "osthole": "C15H16O3",
        "paeoniflorin": "C23H28O11",
        "paeonol": "C9H10O3",
        "shikonin": "C16H16O5",
        "rosmarinic_acid": "C18H16O8",
        "imperatorin": "C16H14O4",
        "baicalein": "C15H10O5",
        "quercetin": "C15H10O7",
        "luteolin": "C15H10O6",
        "egcg": "C22H18O11",
        "curcumin": "C21H20O6",
        "bilastine": "C28H37N3O3",
        "cetirizine": "C21H25ClN2O3",
        "menthol": "C10H20O",
        "cromolyn": "C23H16O11",
    }
    m2 = json.loads((PROC / "chembl_pk_guillotine.json").read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in m2["compounds"]}
    for cid, exp_mf in expected_formulas.items():
        mol = Chem.MolFromSmiles(by_id[cid]["canonical_smiles"])
        assert mol is not None, f"Invalid SMILES for {cid}"
        got_mf = rdMolDescriptors.CalcMolFormula(mol)
        assert got_mf == exp_mf, f"Module 02 formula mismatch for {cid}: got {got_mf}, expected {exp_mf}"

    man = json.loads((PROC / "boltz2_accessible_manifest.json").read_text(encoding="utf-8"))
    seen_ligs = {j["ligand_id"]: j["smiles"] for j in man["jobs"]}
    extra_boltz = {**expected_formulas, "baicalin": "C21H18O11", "icilin": "C16H13N3O4", "ws12": "C18H27NO2"}
    for cid, exp_mf in extra_boltz.items():
        mol = Chem.MolFromSmiles(seen_ligs[cid])
        assert mol is not None
        got_mf = rdMolDescriptors.CalcMolFormula(mol)
        assert got_mf == exp_mf, f"Module 04a manifest mismatch for {cid}: got {got_mf}, expected {exp_mf}"

    # Verify exact receptor residue identities (regression guard against Y247 -> Leu247 bug!)
    recs = man["receptors"]
    mrg_seq = recs["MRGPRX2"]["sequence"]
    assert len(mrg_seq) == 330
    assert mrg_seq[164 - 1] == "E" and mrg_seq[184 - 1] == "D"
    assert mrg_seq[247 - 1] == "L", f"MRGPRX2 pos 247 must be Leu (L), got {mrg_seq[246]}"
    assert mrg_seq[279 - 1] == "Y", f"MRGPRX2 pos 279 must be Tyr (Y), got {mrg_seq[278]}"
    assert recs["CHRM3_dICL3"]["sequence"][192:196] == "GSGS"
    assert recs["HRH1_dICL3"]["sequence"][204:208] == "GSGS"
    trpm8_seq = recs["TRPM8_TM"]["sequence"]
    assert trpm8_seq[745 - 680] == "Y" and trpm8_seq[842 - 680] == "R" and trpm8_seq[1005 - 680] == "Y"


def test_02_module01_adjudication_and_verified_pmid_integrity() -> None:
    m1 = json.loads((PROC / "evidence_synthesis.json").read_text(encoding="utf-8"))
    assert m1["n_interventions"] == 41
    assert m1["n_verified_pmids"] >= 160
    phytos = [x for x in m1["interventions"] if x["category"] in ("Dietary Phytochemical", "Herbal Bioactive")]
    assert len(phytos) == 14
    assert sum(x["pubmed_mastcell_mrgprx2"] for x in phytos) >= 400
    assert sum(x["pubmed_csu_rct_ma"] for x in phytos) == 0
    assert sum(x["pubmed_cholu_rct"] for x in phytos) == 0
    assert sum(x["ctgov_csu_trials"] + x["ctgov_cholu_trials"] for x in phytos) == 0

    # Programmatic CT.gov adjudication regression guards (Reviewer #2B C1 & M2)
    by_id = {x["id"]: x for x in m1["interventions"]}
    assert by_id["sweat_therapy"]["pubmed_cholu_total"] >= 15
    assert by_id["sweat_therapy"]["ctgov_cholu_trials"] == 0, "Sweat therapy CT.gov false positives must be excluded!"
    assert by_id["diphenhydramine"]["ctgov_csu_trials"] == 0, "Diphenhydramine Xolair rescue trials must be excluded!"
    assert by_id["vitamin_d3"]["pubmed_csu_rct_ma"] >= 7
    assert by_id["vitamin_d3"]["pubmed_cholu_rct"] == 0
    assert by_id["ketotifen"]["pubmed_csu_rct_ma"] >= 2, "Pre-1991 ketotifen CSU RCT must be captured"
    assert by_id["ketotifen"]["pubmed_cholu_rct"] >= 1

    # 100% of PMIDs cited anywhere in MANUSCRIPT.md must exist in live-verified pubmed_verified_citations.json
    verified = json.loads((RAW / "pubmed_verified_citations.json").read_text(encoding="utf-8"))
    ms_text = (ROOT / "MANUSCRIPT.md").read_text(encoding="utf-8")
    cited_pmids = set(re.findall(r"PMID:(\d+)", ms_text))
    assert len(cited_pmids) >= 35
    missing = cited_pmids - set(verified.keys())
    assert not missing, f"Unverified PMIDs in MANUSCRIPT.md: {missing}"
    for pmid in cited_pmids:
        rec = verified[pmid]
        assert rec.get("title") and rec.get("first_author"), f"Incomplete esummary metadata for PMID:{pmid}"


def test_03_module02_unified_ki_oral_guillotine_and_cleek_bunge() -> None:
    m2 = json.loads((PROC / "chembl_pk_guillotine.json").read_text(encoding="utf-8"))
    m3 = json.loads((PROC / "silent_aggravators_faers.json").read_text(encoding="utf-8"))
    m5 = json.loads((PROC / "master_triangulation.json").read_text(encoding="utf-8"))
    assert m2["n_compounds"] == 31
    comps = m2["compounds"]
    by_id = {c["id"]: c for c in comps}
    m3_by_id = {d["id"]: d for d in m3["drugs"]}

    # Cross-module ChEMBL Ki-priority exact parity between Modules 02 & 03 (Reviewer #2A M2 / #2B M3)
    for cid, c in by_id.items():
        if cid in m3_by_id:
            d = m3_by_id[cid]
            if c["chembl_hrh1_nM"] is not None and d["chembl_hrh1_nM"] is not None:
                assert math.isclose(c["chembl_hrh1_nM"], d["chembl_hrh1_nM"], rel_tol=1e-3), (
                    f"Cross-module HRH1 Ki mismatch on {cid}: M02={c['chembl_hrh1_nM']} vs M03={d['chembl_hrh1_nM']}"
                )
            if c["chembl_chrm3_nM"] is not None and d["chembl_chrm3_nM"] is not None:
                assert math.isclose(c["chembl_chrm3_nM"], d["chembl_chrm3_nM"], rel_tol=1e-3), (
                    f"Cross-module CHRM3 Ki mismatch on {cid}: M02={c['chembl_chrm3_nM']} vs M03={d['chembl_chrm3_nM']}"
                )

    # Verify exact oral PK, conjugate ceiling >= OEM_oral, and Higuchi aqueous solubility cap on ALL 31 compounds
    cl_cap = m2["model_constants"]["dermal_capillary_clearance_cm_h"]
    for c in comps:
        exp_cu = c["cmax_parent_total_uM"] * c["fu"]
        if c["id"] == "rupatadine":
            deslor_u = 0.0015
            deslor_ki = m2["model_constants"]["desloratadine_chembl1201_hrh1_uM"]
            assert math.isclose(c["cmax_unbound_oral_uM"], exp_cu + deslor_u, rel_tol=1e-2, abs_tol=1e-7)
            exp_rup_oem = (exp_cu / c["primary_ic50_uM"]) + (deslor_u / deslor_ki)
            assert math.isclose(c["oem_oral"], exp_rup_oem, rel_tol=1e-2, abs_tol=1e-3)
        else:
            assert math.isclose(c["cmax_unbound_oral_uM"], exp_cu, rel_tol=1e-2, abs_tol=1e-7), f"Cmax_u mismatch on {c['id']}"
            exp_oem = c["cmax_unbound_oral_uM"] / c["primary_ic50_uM"]
            assert math.isclose(c["oem_oral"], exp_oem, rel_tol=1e-2, abs_tol=1e-4), f"OEM_oral mismatch on {c['id']}"
        assert c["oem_oral_conj_ceil"] >= c["oem_oral"] - 1e-6, f"Inverted conj ceiling on {c['id']}"
        assert c["oem_topical_enhancer"] >= c["oem_topical"] - 1e-6, f"Inverted topical enhancer ceiling on {c['id']}"
        # Cleek-Bunge + Higuchi thermodynamic saturation from first-principles descriptors (C_donor <= S_aq_ESOL)
        assert c["c_donor_mM"] <= c["esol_aq_sol_mM"] + 1e-6, f"Donor exceeded ESOL saturation on {c['id']}"
        kp_sc_exact = (10.0 ** (-2.72 + 0.71 * c["clogp"] - 0.0061 * c["mw"])) * c["f_neutral_ph55"] + 1.5e-4 / math.sqrt(c["mw"])
        kp_ve_exact = 2.6 / math.sqrt(c["mw"])
        kp_eff_exact = 1.0 / (1.0 / kp_sc_exact + 1.0 / kp_ve_exact)
        assert math.isclose(c["kp_eff_cm_h"], kp_eff_exact, rel_tol=1e-2, abs_tol=1e-6), f"Kp_eff formula mismatch on {c['id']}"
        exp_c_derm_u = (c["c_donor_mM"] * 1000.0) * (kp_eff_exact / (kp_eff_exact + cl_cap)) * c["fu"]
        assert math.isclose(c["c_dermis_unbound_uM"], exp_c_derm_u, rel_tol=2e-2, abs_tol=1e-4), f"C_dermis mismatch on {c['id']}"

    # Calcitriol safety guard: pure unbound 0.4 pM systemic & explicit cholecalciferol prodrug label
    assert math.isclose(by_id["calcitriol"]["cmax_unbound_oral_uM"], 0.0000004, rel_tol=1e-2)
    assert "cholecalciferol" in by_id["calcitriol"]["oral_dose_display"].lower()
    assert "0.25" in by_id["calcitriol"]["oral_dose_display"]

    # 0/14 phytochemicals reach OEM_oral >= 0.1; only 1/14 (paeonol) reaches OEM_topical >= 0.1
    phytos = [c for c in comps if c["class"] in ("Dietary Phytochemical", "Herbal Bioactive")]
    assert len(phytos) == 14
    assert all(c["oem_oral"] < 0.1 for c in phytos)
    aq_pass = [c["id"] for c in phytos if c["oem_topical"] >= 0.1]
    assert aq_pass == ["paeonol"], f"Expected only paeonol >=0.1 aq topical, got {aq_pass}"

    # 9/9 approved oral drugs >= 1.40; oral-only drugs suppressed under Higuchi aqueous equilibrium
    for d in ("bilastine", "cetirizine", "fexofenadine", "rupatadine", "ketotifen", "famotidine", "montelukast", "doxepin", "diphenhydramine", "ep262"):
        assert by_id[d]["oem_oral"] >= 1.4, f"{d} expected OEM_oral >= 1.4"
    for d in ("bilastine", "cetirizine", "fexofenadine", "rupatadine", "montelukast", "ep262"):
        assert by_id[d]["oem_topical"] < 0.02, f"Oral-only drug {d} should have low aqueous topical margin"
    assert by_id["cromolyn"]["oem_oral"] < 0.001 and by_id["cromolyn"]["oem_topical"] < 0.001

    # Menthol Cleek-Bunge/Higuchi bypass (>300x aqueous, >1,200x hydroalcoholic gel)
    assert (by_id["menthol"]["oem_topical"] / by_id["menthol"]["oem_oral"]) > 300.0
    assert (by_id["menthol"]["oem_topical_enhancer"] / by_id["menthol"]["oem_oral"]) > 1200.0

    # Clinical CHRM3 occupancy regression guard (ketotifen 0.3% vs doxepin 33% / diphenhydramine 25%)
    assert by_id["ketotifen"]["chrm3_unbound_occupancy_ratio"] < 0.01
    assert by_id["ketotifen"]["chrm3_sweat_suppression_flag"] is False
    assert by_id["doxepin"]["chrm3_sweat_suppression_flag"] is True
    assert by_id["diphenhydramine"]["chrm3_sweat_suppression_flag"] is True

    # Master triangulation crosswalk & tier guards (Reviewer #2A M2/M4, #2B C1/M4)
    iv_by_id = {x["id"]: x for x in m5["interventions"]}
    assert iv_by_id["cooling_trpm8"]["oem_oral"] is None and iv_by_id["cooling_trpm8"]["oem_topical"] is None
    assert iv_by_id["ketotifen"]["research_tier"] == "TIER_2_ADJUNCT_WITH_SAFETY_CAVEAT"
    assert iv_by_id["sweat_therapy"]["research_tier"] == "TIER_3_CHOLU_OBSERVATIONAL_PROTOCOL"
    assert iv_by_id["imperatorin"]["research_tier"] == "TIER_5_ORAL_AND_TOPICAL_GUILLOTINED"


def test_04_module03_faers_union_find_and_denominator_invariants() -> None:
    m3 = json.loads((PROC / "silent_aggravators_faers.json").read_text(encoding="utf-8"))
    assert m3["faers_totals"]["total_reports"] > 20_000_000
    assert m3["faers_totals"]["hypohidrosis_case_universe_fetched"] == m3["faers_totals"]["hypohidrosis_or_anhidrosis"]
    chains = m3["forensic_duplicate_chains_exposed"]
    assert any(c["n_reports_collapsed"] >= 10 and "DIPHENHYDRAMINE" in c["sample_drugs"] for c in chains)
    assert len(m3["drugs"]) == 33

    # Exact word-boundary invariant: PS + concomitant <= crude_a on ALL 33/33 drugs (zero substring leaks!)
    for d in m3["drugs"]:
        assert d["hypo_ps_n"] + d["hypo_concomitant_only_n"] <= d["hypohidrosis_a"], (
            f"Word-boundary/substring leak on {d['id']}: PS({d['hypo_ps_n']})+concom({d['hypo_concomitant_only_n']}) > crude({d['hypohidrosis_a']})"
        )
        assert 0.0 < d["faers_ps_fraction_est"] <= 1.0, f"Invalid empirical p_PS on {d['id']}"

    by_id = {d["id"]: d for d in m3["drugs"]}
    assert by_id["bilastine"]["hypohidrosis_a"] == 0 and by_id["bilastine"]["hypohidrosis_sparse_flag"] is True
    assert by_id["fexofenadine"]["hypohidrosis_a"] >= 10 and by_id["fexofenadine"]["hypo_ps_unique_patients"] <= 2
    # Phillips-2014 10-manufacturer overdose collapse & Metformin 24-report cluster collapse
    assert by_id["diphenhydramine"]["hypo_ps_therapeutic_unique_patients"] == 0
    assert by_id["diphenhydramine"]["hypo_ps_overdose_unique_patients"] >= 3
    assert by_id["acetaminophen"]["hypo_ps_therapeutic_unique_patients"] == 0
    assert by_id["metformin"]["hypo_ps_therapeutic_unique_patients"] == 0

    # Two-sided statistical tests
    st = m3["statistical_tests"]
    assert st["urticaria_aggravators_vs_non_urticarial_controls_no_topiramate"]["mannwhitney_p_two_sided"] < 0.01
    # Pure M3 antimuscarinics survive under BOTH all-role and PS-matched denominators (even after single-drug dedup!)
    assert st["pure_m3_antimuscarinics_vs_second_gen_h1_therapeutic_all_role_denom"]["odds_ratio"] > 20.0
    assert st["pure_m3_antimuscarinics_vs_second_gen_h1_therapeutic_all_role_denom"]["fisher_exact_p_two_sided"] < 1e-6
    assert st["pure_m3_antimuscarinics_vs_second_gen_h1_therapeutic_ps_denom"]["odds_ratio"] > 15.0
    assert st["pure_m3_antimuscarinics_vs_second_gen_h1_therapeutic_ps_denom"]["fisher_exact_p_two_sided"] < 1e-6
    # Honest null on 1st-gen H1 vs 2nd-gen H1 after Phillips-2014 collapse
    assert st["first_gen_vs_second_gen_h1_ps_dedup_therapeutic_only_all_role_denom"]["fisher_exact_p_two_sided"] > 0.05
    assert st["diphenhydramine_vs_second_gen_h1_ps_dedup_therapeutic_only_all_role_denom"]["odds_ratio"] == 0.0


def test_05_module04_boltz2_cif_stereo_and_honest_failure_guards() -> None:
    m4 = json.loads((PROC / "boltz2_accessible_audited.json").read_text(encoding="utf-8"))
    s = m4["summary"]
    assert s["n_complexes_audited"] == 84
    assert s["n_cifs_verified_in_tarball"] == 84
    assert s["n_stereospecific_complexes"] == 24
    assert s["n_stereospecific_exact_preserved"] == 23
    assert s["n_unspecified_racemate_or_ez_complexes"] == 20
    assert s["n_achiral_complexes"] == 40
    assert s["n_clash_free_lt_2p0a"] == 84
    assert s["n_linker_artifacts_lt_5a"] == 0
    assert all(p["use_potentials"] is True and p["seed"] == 42 for p in m4["predictions"])

    tar_p = STRUCT / "boltz2_accessible_cifs.tar.gz"
    assert tar_p.exists()
    with tarfile.open(tar_p, "r:gz") as tf:
        cifs = [m.name for m in tf.getmembers() if m.name.endswith(".cif")]
    assert len(cifs) == 84

    # Calibration & honest exploratory failure guards
    cal = m4["chembl_calibration"]
    assert cal["HRH1_dICL3"]["spearman_p"] < 0.01
    assert cal["CHRM3_dICL3_geometry_verified"]["spearman_p"] < 0.05
    assert "EXPLORATORY" in cal["TRPM8_TM"]["calibration_status"]
    assert cal["TRPM8_TM"]["spearman_p"] > 0.05

    preds = {p["job_id"]: p for p in m4["predictions"]}
    assert preds["TRPM8_TM__ws12"]["pocket_engaged_lt_5a"] is False
    assert preds["TRPM8_TM__ws12"]["pocket_primary_min_a"] > 8.0
    assert preds["MRGPRX2__metformin"]["boltz_pic50"] > preds["MRGPRX2__ep262"]["boltz_pic50"]
    assert preds["MRGPRX2__metformin"]["affinity_prob"] > preds["MRGPRX2__ep262"]["affinity_prob"]


def test_06_manuscript_tables_exact_numeric_parity() -> None:
    """Automated Markdown table parser ensuring ZERO numeric drift between MANUSCRIPT.md Tables 1-4 and JSON."""
    ms = (ROOT / "MANUSCRIPT.md").read_text(encoding="utf-8")
    m1 = {x["id"]: x for x in json.loads((PROC / "evidence_synthesis.json").read_text(encoding="utf-8"))["interventions"]}
    m2 = {c["id"]: c for c in json.loads((PROC / "chembl_pk_guillotine.json").read_text(encoding="utf-8"))["compounds"]}
    m3 = {d["id"]: d for d in json.loads((PROC / "silent_aggravators_faers.json").read_text(encoding="utf-8"))["drugs"]}
    m4 = json.loads((PROC / "boltz2_accessible_audited.json").read_text(encoding="utf-8"))

    # --- Table 1 exact parity ---
    t1_map = {
        "Cetirizine": "cetirizine", "Bilastine": "bilastine", "Ketotifen": "ketotifen",
        "Sweat Therapy / Desens.": "sweat_therapy", "Vitamin D3": "vitamin_d3",
        "Probiotics / Butyrate": "probiotics_butyrate", "Low-Pseudoallergen Diet": "low_pseudoallergen_diet",
        "Low-Histamine Diet": "low_histamine_diet", "Quercetin": "quercetin", "Luteolin": "luteolin",
        "Cromolyn (Oral)": "cromolyn",
    }
    t1_rows = parse_md_table(ms, "**Table 1.")
    for r in t1_rows:
        lbl = re.sub(r"[*`]", "", r["Intervention"]).strip()
        if lbl in t1_map:
            iv = m1[t1_map[lbl]]
            assert int(clean_num(r["Bench Mast-Cell / MRGPRX2"])) == iv["pubmed_mastcell_mrgprx2"], f"T1 bench mismatch: {lbl}"
            csu_nums = [int(x) for x in re.findall(r"\d+", r["Human CSU PubMed (RCT/MA)"])]
            assert csu_nums == [iv["pubmed_csu_total"], iv["pubmed_csu_rct_ma"]], f"T1 CSU mismatch: {lbl}"
            cholu_nums = [int(x) for x in re.findall(r"\d+", r["Human CholU PubMed (RCT)"])]
            assert cholu_nums == [iv["pubmed_cholu_total"], iv["pubmed_cholu_rct"]], f"T1 CholU mismatch: {lbl}"
            ct_nums = [int(x) for x in re.findall(r"\d+", r["Adjud. CT.gov (CSU / CholU)"])]
            assert ct_nums == [iv["ctgov_csu_trials"], iv["ctgov_cholu_trials"]], f"T1 CT.gov mismatch: {lbl}"

    # --- Table 2 exact parity ---
    t2_map = {
        "Bilastine (20 mg PO)": "bilastine", "Cetirizine (10 mg PO)": "cetirizine",
        "Fexofenadine (180 mg PO)": "fexofenadine", "Rupatadine (10 mg PO)": "rupatadine",
        "Ketotifen (1 mg PO)": "ketotifen", "Famotidine (20 mg PO)": "famotidine",
        "Montelukast (10 mg PO)": "montelukast", "Doxepin (25 mg PO)": "doxepin",
        "Diphenhydramine (50 mg)": "diphenhydramine", "L-Menthol (1% Top)": "menthol",
        "Capsaicin (0.075% Top)": "capsaicin", "Pramoxine (1% Top)": "pramoxine",
        "Vit D3 → Calcitriol": "calcitriol", "Paeonol": "paeonol", "Osthole": "osthole",
        "Imperatorin": "imperatorin", "Quercetin (500 mg)": "quercetin", "Luteolin (100 mg)": "luteolin",
        "EGCG (400 mg)": "egcg", "Curcumin (2,400 mg)": "curcumin", "Cromolyn (200 mg)": "cromolyn",
    }
    t2_rows = parse_md_table(ms, "**Table 2.")
    assert len(t2_rows) == len(t2_map)
    for r in t2_rows:
        lbl = re.sub(r"[*`]", "", r["Compound"]).strip()
        c = m2[t2_map[lbl]]
        assert math.isclose(clean_num(r["`OEM_oral`"]), c["oem_oral"], abs_tol=0.015), f"T2 OEM_oral mismatch: {lbl}"
        assert math.isclose(clean_num(r["`OEM_top,aq`"]), c["oem_topical"], abs_tol=0.0015), f"T2 OEM_top,aq mismatch: {lbl}"
        assert math.isclose(clean_num(r["`OEM_top,enh`"]), c["oem_topical_enhancer"], abs_tol=0.02), f"T2 OEM_top,enh mismatch: {lbl}"

    # --- Table 3 exact parity (permanent guard against Reviewer #2A/#2B C2 Hyperhidrosis corruption!) ---
    t3_rows = parse_md_table(ms, "**Table 3.")
    assert len(t3_rows) == 21
    for r in t3_rows:
        drug_id = re.sub(r"[*`]", "", r["Drug"]).strip().lower()
        d = m3[drug_id]
        n_m = re.match(r"([\d,]+)\s*\((\d+\.\d+)\)", r["FAERS `N` (`p_PS`)"].strip())
        assert n_m is not None
        assert int(n_m.group(1).replace(",", "")) == d["faers_n_reports"], f"T3 N mismatch: {drug_id}"
        assert math.isclose(float(n_m.group(2)), d["faers_ps_fraction_est"], abs_tol=0.015), f"T3 p_PS mismatch: {drug_id}"
        assert math.isclose(clean_num(r["Urticaria ROR"]), d["urticaria_ror"], abs_tol=0.015), f"T3 Urt ROR mismatch: {drug_id}"
        assert int(clean_num(r["Crude Hypo (`a`)"])) == d["hypohidrosis_a"], f"T3 crude Hypo mismatch: {drug_id}"
        ps_nums = re.findall(r"\d+(?:\.\d+)?", r["Dedup PS Ther / OD (`th/100k`)"])
        assert int(ps_nums[0]) == d["hypo_ps_therapeutic_unique_patients"], f"T3 PS Ther mismatch: {drug_id}"
        assert int(ps_nums[1]) == d["hypo_ps_overdose_unique_patients"], f"T3 PS OD mismatch: {drug_id}"
        assert math.isclose(float(ps_nums[2]), d["hypo_ps_therapeutic_rate_per_100k"], abs_tol=0.015), f"T3 rate mismatch: {drug_id}"
        assert math.isclose(clean_num(r["Dry Mouth ROR"]), d["drymouth_ror"], abs_tol=0.015), f"T3 DryMouth mismatch: {drug_id}"
        assert math.isclose(clean_num(r["Hyperhid. ROR"]), d["hyperhidrosis_ror"], abs_tol=0.015), f"T3 Hyperhid mismatch: {drug_id}"

    # --- Table 4 exact parity ---
    t4_rows = parse_md_table(ms, "**Table 4.")
    assert len(t4_rows) == 5
    cal = m4["chembl_calibration"]
    assert math.isclose(clean_num(t4_rows[0]["Spearman `ρ` (`p`)"]), cal["HRH1_dICL3"]["spearman_rho"], abs_tol=0.002)
    assert math.isclose(clean_num(t4_rows[1]["Spearman `ρ` (`p`)"]), cal["CHRM3_dICL3"]["spearman_rho"], abs_tol=0.002)
    assert math.isclose(clean_num(t4_rows[2]["Spearman `ρ` (`p`)"]), cal["CHRM3_dICL3_geometry_verified"]["spearman_rho"], abs_tol=0.002)
    assert math.isclose(clean_num(t4_rows[3]["Spearman `ρ` (`p`)"]), cal["TRPM8_TM"]["spearman_rho"], abs_tol=0.002)


def test_07_webapp_mirror_solubility_cap_pdf_checksums_and_hygiene() -> None:
    m5 = json.loads((PROC / "master_triangulation.json").read_text(encoding="utf-8"))
    web = json.loads((WEB_LOCAL / "data" / "urticaria_accessible_audit_v1.json").read_text(encoding="utf-8"))
    assert len(m5["interventions"]) == 41
    assert web["headline_metrics"] == m5["headline_metrics"]

    # CSV row count parity
    with open(PROC / "master_triangulation.csv", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 41

    # All 6 figures exist and are non-empty PNGs
    figs = sorted(FIGS.glob("fig*.png"))
    assert len(figs) == 6
    for fp in figs:
        assert fp.stat().st_size > 40_000, f"Figure too small: {fp.name}"

    # Byte-identical mirror between web/ and docs/urticaria-accessible-audit/
    assert (WEB_LOCAL / "index.html").exists()
    assert sha256(WEB_LOCAL / "index.html") == sha256(WEB_DOCS / "index.html")
    assert sha256(WEB_LOCAL / "data" / "urticaria_accessible_audit_v1.json") == sha256(WEB_DOCS / "data" / "urticaria_accessible_audit_v1.json")
    for fp in figs:
        assert sha256(WEB_LOCAL / "figures" / fp.name) == sha256(WEB_DOCS / "figures" / fp.name)

    # Web simulator thermodynamic solubility-cap guard (Reviewer #2A C3 / #2B M5) + node --check
    html = (WEB_LOCAL / "index.html").read_text(encoding="utf-8")
    assert "esol_aq_sol_mM" in html and "sol_vehicle_mM_cap" in html, "Simulator must enforce ESOL & vehicle solubility caps!"
    js = "\n".join(re.findall(r"<script>(.*?)</script>", html, flags=re.S))
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
        tf.write(js)
        tmp_js = Path(tf.name)
    try:
        res = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True)
        assert res.returncode == 0, f"node --check failed: {res.stderr}"
    finally:
        tmp_js.unlink(missing_ok=True)

    # Preprint PDF exists, >= 10 pages, and Abstract <= 300 words
    ms = (ROOT / "MANUSCRIPT.md").read_text(encoding="utf-8")
    m_abs = re.search(r"## Abstract\s+(.*?)\n---", ms, flags=re.S)
    assert m_abs is not None
    assert len(re.sub(r"[`*#]", "", m_abs.group(1)).split()) <= 300
    pdf_p = ROOT / "Urticaria_Accessible_Interventions_Audit_Preprint.pdf"
    assert pdf_p.exists() and pdf_p.stat().st_size > 200_000
    from pypdf import PdfReader
    assert len(PdfReader(str(pdf_p)).pages) >= 10

    # Cryptographic SHA256SUMS.txt verification (Reviewer #2A M4)
    sums_p = ROOT / "SHA256SUMS.txt"
    assert sums_p.exists(), "SHA256SUMS.txt must exist"
    entries = [ln.strip() for ln in sums_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(entries) >= 20
    for ln in entries:
        exp_hash, rel_path = ln.split(None, 1)
        target = ROOT / rel_path.strip()
        assert target.exists(), f"Missing file in SHA256SUMS.txt: {rel_path}"
        assert sha256(target) == exp_hash, f"SHA-256 mismatch on {rel_path}"

    # Zero hardcoded /home/ or /Users/ paths across scripts, web, README, MANUSCRIPT
    bad_pat = re.compile(r"(/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+)")
    for p in list((ROOT / "scripts").glob("*.py")) + [WEB_LOCAL / "index.html", ROOT / "README.md", ROOT / "MANUSCRIPT.md"]:
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            assert not bad_pat.search(txt), f"Hardcoded private path found in {p.name}"
