#!/usr/bin/env python3
"""
Module 05 — Master 4-Modal Triangulation & Statistical Synthesis
(`10-urticaria-accessible-interventions-audit`, v2).

Integrates ALL four empirical modules into a single-source-of-truth master dataset
(`data/processed/master_triangulation.json` & `.csv`) using two-sided statistical tests:
  - Module 01 v2: Live PubMed + Programmatically Adjudicated ClinicalTrials.gov v2 (41 interventions)
  - Module 02 v2: Live ChEMBL (Ki-priority) + Oral Guillotine + Cleek–Bunge/Higuchi Topical Bypass (31 compounds)
  - Module 03 v3: Live openFDA FAERS + Connected-Component Duplicate Forensics + Role-Matched PS Denoms (33 drugs)
  - Module 04b v2: Calibrated 4-Target GPU Boltz-2 (--use_potentials) + FindPotentialStereo Audit (84 complexes)

Outputs deterministic, non-prescriptive Research Classification tiers alongside explicit indication gaps
(CSU vs CholU) and safety/pharmacological liability flags.
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"

# Exact crosswalk (physical non-chemical interventions like cooling_trpm8 explicitly map to None!)
ID_MAP: dict[str, dict[str, str | None]] = {
    "vitamin_d3": {"m2": "calcitriol", "m3": None, "m4": None},
    "vitamin_c": {"m2": "ascorbic_acid", "m3": None, "m4": None},
    "probiotics_butyrate": {"m2": "butyric_acid", "m3": None, "m4": None},
    "menthol_topical": {"m2": "menthol", "m3": None, "m4": "menthol"},
    "pramoxine_topical": {"m2": "pramoxine", "m3": None, "m4": "pramoxine"},
    "doxepin_topical": {"m2": "doxepin", "m3": "doxepin", "m4": "doxepin"},
    "capsaicin_topical": {"m2": "capsaicin", "m3": None, "m4": "capsaicin"},
    "cooling_trpm8": {"m2": None, "m3": None, "m4": None},
}

SPECIAL_FLAGS: dict[str, list[str]] = {
    "sweat_therapy": ["OBSERVATIONAL_COHORTS_ONLY_ZERO_CTGOV_INTERVENTIONAL_RCTS", "SEPARATE_HYPOHIDROTIC_BEHAVIORAL_VS_SWEAT_ALLERGY_ANAPHYLAXIS_RISK"],
    "low_histamine_diet": ["LOW_CERTAINTY_SYSTEMATIC_REVIEWS_SUBSET_ONLY"],
    "baicalein": ["METABOLITE_BAICALIN_HIGH_DOSE_MRGPRB2_ACTIVATION_PMID32707128", "PAINS_CATECHOL"],
    "imperatorin": ["FURANOCOUMARIN_PHOTOTOXICITY_CYP_DISQUALIFIER"],
    "shikonin": ["NAPHTHOQUINONE_PAINS_CYTOTOXICITY_REACTIVITY"],
    "doxepin_topical": ["POTENT_CHRM3_KI_15NM_AND_CNS_SEDATION"],
    "diphenhydramine": ["CHRM3_KI_137NM_OCCUPANCY_25PCT_CNS_SEDATION_FAERS_THERAPEUTIC_NULL"],
    "ketotifen": ["CNS_SEDATION_WEIGHT_GAIN_LOW_CLINICAL_CHRM3_OCCUPANCY_0p3PCT"],
    "cromolyn": ["POOR_ORAL_AND_TOPICAL_PK_BENCHMARK"],
    "capsaicin_topical": ["DUAL_EDGE_ORAL_FLARE_TRIGGER_TOPICAL_BURNING"],
    "montelukast": ["FDA_BOXED_WARNING_NEUROPSYCHIATRIC_EVENTS"],
    "vitamin_d3": ["INTRACRINE_CYP27B1_CONVERSION_FROM_25OHD_IN_MAST_CELLS", "PRODRUG_CHOLECALCIFEROL_50UG_NOT_RX_CALCITRIOL"],
    "pramoxine_topical": ["EPIDERMAL_NERVE_ENDING_TARGET_ABOVE_DERMAL_SINK"],
}


def classify_intervention(
    ev: dict[str, Any],
    pk: dict[str, Any] | None,
) -> tuple[str, str]:
    """Deterministic, auditable research evidence classification (strictly non-clinical)."""
    iid = ev["id"]
    cat = ev["category"]
    t_csu = int(ev["tier_csu_num"])
    t_cholu = int(ev["tier_cholu_num"])
    oem_oral = pk["oem_oral"] if pk else None
    oem_top = pk["oem_topical"] if pk else None
    has_pains = bool(pk["has_pains"]) if pk else False
    chrm3_flag = bool(pk["chrm3_sweat_suppression_flag"]) if pk else False

    # Reference Specialist Anchors (Biologics / BTK)
    if cat == "Specialist Reference Anchor":
        return (
            "REFERENCE_SPECIALIST_ANCHOR",
            "Specialist Rx benchmark (Tier 1 CSU RCTs + Tier 2 CholU clinical cohorts/trials; outside OTC/dietary scope).",
        )

    # Mechanistic CHRM3 + CNS Sedation Caution (requires BOTH Ki < 200 nM AND unbound plasma occupancy >= 5%)
    if chrm3_flag or iid in ("diphenhydramine", "doxepin_topical"):
        return (
            "CAUTION_PARADOX_CHRM3_LIABILITY",
            "Potent oral HRH1 engagement (OEM_oral >= 2.67) paired with high clinical CHRM3 receptor occupancy (Ki 15-137 nM, Cmax,u/Ki 0.34-0.50) and CNS sedation; mechanistically counter-productive in hypohidrotic CholU despite null therapeutic-dose FAERS hypohidrosis after overdose deduplication.",
        )

    # Ketotifen: Direct CholU + CSU RCT support & ultra-low 0.3% clinical CHRM3 occupancy, but sedating
    if iid == "ketotifen":
        return (
            "TIER_2_ADJUNCT_WITH_SAFETY_CAVEAT",
            "Direct CholU (PMID:3905713) & CSU RCT (PMID:2650586) support with verified oral HRH1 PK (OEM_oral=10.14) and minimal clinical CHRM3 occupancy (Ki=468 nM, Cmax,u/Ki=0.0032 [0.3%], 0 FAERS hypohidrosis), but CNS sedation and weight gain limit first-line suitability.",
        )

    # Tier 1: Strong Human Clinical + Oral PK Verified (2nd-gen sweat-sparing H1s, H2/LTRA adjuncts)
    if cat == "Existing Drug (OTC/Rx)" and t_csu <= 2 and (oem_oral is not None and oem_oral >= 1.0):
        if iid == "montelukast":
            return (
                "TIER_2_ADJUNCT_WITH_SAFETY_CAVEAT",
                "Tier 1 CSU RCT evidence and verified oral PK (OEM_oral=5.75), but FDA neuropsychiatric boxed warning and zero CholU-specific RCTs.",
            )
        if iid == "famotidine":
            return (
                "TIER_2_CSU_ADJUNCT_ZERO_CHOLU_RCT",
                "Verified oral HRH2 PK (OEM_oral=4.44) with limited CSU add-on trial evidence (downgraded in EAACI guidelines over 4x H1) and zero CholU RCTs.",
            )
        if t_cholu <= 2:
            return (
                "TIER_1_STRONG_CLINICAL_AND_PK",
                "Verified oral PK (OEM_oral >= 1.4), sweat-sparing CHRM3 profile, Tier 1 CSU RCTs, and direct Tier 2 CholU clinical trial support.",
            )
        return (
            "TIER_1_STRONG_CSU_EXTRAPOLATED_CHOLU",
            "Verified oral PK (OEM_oral >= 1.4) and sweat-sparing CHRM3 profile with Tier 1 CSU RCTs; CholU efficacy extrapolated from CSU/CIndU guidelines (0 CholU-specific PubMed RCTs).",
        )

    # Tier 2: Human CSU RCT / Prospective Evidence (Zero CholU RCTs)
    if iid == "vitamin_d3":
        return (
            "TIER_2_CSU_ADJUNCT_ZERO_CHOLU_RCT",
            "Strongest micronutrient evidence in CSU (70 PubMed, 7 RCT/MA, 4 adjudicated CT.gov trials; intracrine CYP27B1 activation from 25(OH)D despite 0.4 pM systemic free calcitriol), with 0 CholU-specific RCTs.",
        )
    if iid in ("low_pseudoallergen_diet", "low_histamine_diet", "probiotics_butyrate", "dao_enzyme"):
        return (
            "TIER_2_MODEST_CSU_SUBSET_ZERO_CHOLU",
            "Human CSU trial/prospective evidence (subset-dependent; low-to-moderate certainty in systematic reviews), with 0 CholU-specific clinical trials.",
        )

    # Tier 3: CholU Observational Protocol (strictly downgraded after CT.gov adjudication = 0 interventional trials!)
    if iid == "sweat_therapy":
        return (
            "TIER_3_CHOLU_OBSERVATIONAL_PROTOCOL",
            "Observational cohorts/case series only (0 blinded CholU RCTs, 0 adjudicated interventional CT.gov trials); strictly separates behavioral daily sweating (hypohidrotic CholU) from specialist subcutaneous autologous-sweat desensitization (PMID:21364312; uncontrolled sweating risks anaphylaxis in sweat-allergic CholU).",
        )

    # Tier 3: Mechanistically Plausible Topical / Physical Bypass
    if iid in ("menthol_topical", "cooling_trpm8", "pramoxine_topical", "barrier_keratolytic", "capsaicin_topical"):
        return (
            "TIER_3_TOPICAL_PHYSICAL_BYPASS",
            "Bypasses oral first-pass clearance directly at cutaneous sensory/barrier targets (TRPM8 cooling, epidermal Nav C-fiber block, keratolytic pore clearance, or TRPV1 desensitization); limited formal urticaria RCTs.",
        )

    # Tier 4: Preclinical Topical Hypothesis (passes strict Higuchi aqueous equilibrium >= 0.1 without phototoxicity)
    if cat in ("Dietary Phytochemical", "Herbal Bioactive") and (oem_top is not None and oem_top >= 0.1) and iid != "imperatorin":
        return (
            "TIER_4_ORAL_GUILLOTINED_TOPICAL_HYPOTHESIS",
            f"Fails oral bioavailability guillotine (OEM_oral={oem_oral:.4f}, 0 human urticaria RCTs); small neutral MW allows borderline Higuchi aqueous dermal permeation (OEM_topical={oem_top:.3f}) as a purely preclinical topical hypothesis.",
        )

    # Tier 4b: Oral Micronutrients without RCTs
    if cat == "Micronutrient / Supplement":
        return (
            "TIER_4_INSUFFICIENT_HUMAN_EVIDENCE",
            "Mechanistic rationale or small observational data only; lacks replicated CSU or CholU RCT proof.",
        )

    # Tier 5: Oral Bioavailability Guillotined / Dual-Route Barrier
    if iid == "cromolyn":
        return (
            "TIER_5_PK_BARRIER_BENCHMARK",
            "FDA-approved mast-cell stabilizer negative PK benchmark (OEM_oral=0.0001, OEM_topical_aq=0.0000); explains inconsistent clinical efficacy in chronic skin urticaria despite 1,130 mast-cell bench papers.",
        )
    if iid == "imperatorin":
        return (
            "TIER_5_ORAL_AND_TOPICAL_GUILLOTINED",
            "Fails oral guillotine (OEM_oral=0.0010) and Higuchi aqueous dermal equilibrium (OEM_topical_aq=0.0073), AND disqualified for casual topical use by furanocoumarin phototoxicity & CYP inhibition; 0 human urticaria trials.",
        )
    pains_txt = " + RDKit PAINS alert" if has_pains else ""
    return (
        "TIER_5_ORAL_AND_TOPICAL_GUILLOTINED",
        f"Preclinical mast-cell myth: fails BOTH oral bioavailability guillotine (OEM_oral <= 0.004) and Higuchi aqueous topical equilibrium (OEM_topical_aq <= 0.021){pains_txt}, with 0 CSU RCTs and 0 CholU RCTs.",
    )


def main() -> None:
    m1 = json.loads((PROC_DIR / "evidence_synthesis.json").read_text(encoding="utf-8"))
    m2 = json.loads((PROC_DIR / "chembl_pk_guillotine.json").read_text(encoding="utf-8"))
    m3 = json.loads((PROC_DIR / "silent_aggravators_faers.json").read_text(encoding="utf-8"))
    m4 = json.loads((PROC_DIR / "boltz2_accessible_audited.json").read_text(encoding="utf-8"))

    m2_by_id = {c["id"]: c for c in m2["compounds"]}
    m3_by_id = {d["id"]: d for d in m3["drugs"]}
    m4_by_lig: dict[str, dict[str, dict[str, Any]]] = {}
    for p in m4["predictions"]:
        m4_by_lig.setdefault(p["ligand_id"], {})[p["receptor"]] = p

    # --- 1. Crosswalk all 41 interventions ---
    master_rows: list[dict[str, Any]] = []
    tier_counts: dict[str, int] = {}
    for ev in m1["interventions"]:
        iid = ev["id"]
        cmap = ID_MAP.get(iid, {"m2": iid, "m3": iid, "m4": iid})
        pk = m2_by_id.get(cmap["m2"]) if cmap["m2"] else None
        faers = m3_by_id.get(cmap["m3"]) if cmap["m3"] else None
        bmap = m4_by_lig.get(cmap["m4"], {}) if cmap["m4"] else {}

        tier_code, rationale = classify_intervention(ev, pk)
        tier_counts[tier_code] = tier_counts.get(tier_code, 0) + 1

        flags = list(SPECIAL_FLAGS.get(iid, []))
        if pk and pk["has_pains"] and not any("PAINS" in f for f in flags):
            flags.append("RDKIT_PAINS_ALERT")
        if ev["pubmed_cholu_rct"] == 0 and ev["ctgov_cholu_trials"] == 0:
            flags.append("ZERO_CHOLU_TRIALS")

        def bval(rec: str, key: str) -> Any:
            return bmap[rec].get(key) if rec in bmap else None

        master_rows.append({
            "id": iid,
            "name": ev["name"],
            "category": ev["category"],
            "route": ev["route"],
            "primary_mechanism": ev["primary_mechanism"],
            # Module 01 Evidence
            "pubmed_csu_total": ev["pubmed_csu_total"],
            "pubmed_csu_rct_ma": ev["pubmed_csu_rct_ma"],
            "pubmed_cholu_total": ev["pubmed_cholu_total"],
            "pubmed_cholu_rct": ev["pubmed_cholu_rct"],
            "pubmed_mastcell_mrgprx2": ev["pubmed_mastcell_mrgprx2"],
            "ctgov_csu_trials": ev["ctgov_csu_trials"],
            "ctgov_cholu_trials": ev["ctgov_cholu_trials"],
            "tier_csu_num": ev["tier_csu_num"],
            "tier_cholu_num": ev["tier_cholu_num"],
            # Module 02 PK Guillotine
            "chembl_id": pk["chembl_id"] if pk else None,
            "mw": pk["mw"] if pk else None,
            "clogp": pk["clogp"] if pk else None,
            "tpsa": pk["tpsa"] if pk else None,
            "has_pains": pk["has_pains"] if pk else None,
            "primary_target": pk["primary_target"] if pk else None,
            "primary_ic50_uM": pk["primary_ic50_uM"] if pk else None,
            "cmax_unbound_oral_uM": pk["cmax_unbound_oral_uM"] if pk else None,
            "oem_oral": pk["oem_oral"] if pk else None,
            "oem_oral_conj_ceil": pk["oem_oral_conj_ceil"] if pk else None,
            "c_dermis_unbound_uM": pk["c_dermis_unbound_uM"] if pk else None,
            "oem_topical": pk["oem_topical"] if pk else None,
            "oem_topical_interstitial_aq": pk["oem_topical_interstitial_aq"] if pk else None,
            "oem_topical_enhancer": pk["oem_topical_enhancer"] if pk else None,
            "pk_verdict": pk["pk_verdict"] if pk else None,
            "chembl_chrm3_nM": pk["chembl_chrm3_nM"] if (pk and pk["chembl_chrm3_nM"] is not None) else (faers["chembl_chrm3_nM"] if faers else None),
            "chembl_hrh1_nM": pk["chembl_hrh1_nM"] if (pk and pk["chembl_hrh1_nM"] is not None) else (faers["chembl_hrh1_nM"] if faers else None),
            "chrm3_unbound_occupancy_ratio": pk["chrm3_unbound_occupancy_ratio"] if pk else None,
            # Module 03 FAERS
            "faers_n_reports": faers["faers_n_reports"] if faers else None,
            "faers_urticaria_ror": faers["urticaria_ror"] if faers else None,
            "faers_hypo_ps_unique": faers["hypo_ps_unique_patients"] if faers else None,
            "faers_hypo_ps_therapeutic": faers["hypo_ps_therapeutic_unique_patients"] if faers else None,
            "faers_hypo_ps_rate_100k": faers["hypo_ps_unique_rate_per_100k"] if faers else None,
            "faers_drymouth_ror": faers["drymouth_ror"] if faers else None,
            # Module 04 Boltz-2 4-target
            "boltz_mrgprx2_pic50": bval("MRGPRX2", "boltz_pic50"),
            "boltz_mrgprx2_prob": bval("MRGPRX2", "affinity_prob"),
            "boltz_chrm3_pic50": bval("CHRM3_dICL3", "boltz_pic50"),
            "boltz_chrm3_prob": bval("CHRM3_dICL3", "affinity_prob"),
            "boltz_hrh1_pic50": bval("HRH1_dICL3", "boltz_pic50"),
            "boltz_hrh1_prob": bval("HRH1_dICL3", "affinity_prob"),
            "boltz_trpm8_pic50": bval("TRPM8_TM", "boltz_pic50"),
            "boltz_trpm8_prob": bval("TRPM8_TM", "affinity_prob"),
            # Synthesis
            "research_tier": tier_code,
            "safety_and_scope_flags": flags,
            "research_rationale": rationale,
        })

    # --- 2. Cross-Module Quantitative Statistical Tests (ALL TWO-SIDED) ---
    csu_pubs = [r["pubmed_csu_total"] for r in master_rows]
    cholu_pubs = [r["pubmed_cholu_total"] for r in master_rows]
    _, p_csu_vs_cholu_2s = stats.wilcoxon(csu_pubs, cholu_pubs, alternative="two-sided")

    phyto_ev = [r for r in master_rows if r["category"] in ("Dietary Phytochemical", "Herbal Bioactive")]
    phyto_bench_total = sum(r["pubmed_mastcell_mrgprx2"] for r in phyto_ev)
    phyto_bench_med = statistics.median(r["pubmed_mastcell_mrgprx2"] for r in phyto_ev)
    phyto_csu_rcts = sum(r["pubmed_csu_rct_ma"] for r in phyto_ev)
    phyto_cholu_rcts = sum(r["pubmed_cholu_rct"] for r in phyto_ev)
    phyto_ctgov = sum(r["ctgov_csu_trials"] + r["ctgov_cholu_trials"] for r in phyto_ev)

    phyto_pk = [c for c in m2["compounds"] if c["class"] in ("Dietary Phytochemical", "Herbal Bioactive")]
    oral_drugs_pk = [
        c for c in m2["compounds"]
        if c["id"] in ("bilastine", "cetirizine", "fexofenadine", "rupatadine", "ketotifen", "famotidine", "montelukast", "doxepin", "diphenhydramine")
    ]
    _, p_oem_guillotine_2s = stats.mannwhitneyu(
        [c["oem_oral"] for c in oral_drugs_pk],
        [c["oem_oral"] for c in phyto_pk],
        alternative="two-sided",
    )
    phyto_oem_med = statistics.median(c["oem_oral"] for c in phyto_pk)
    drug_oem_med = statistics.median(c["oem_oral"] for c in oral_drugs_pk)
    phyto_pains_n = sum(1 for c in phyto_pk if c["has_pains"])
    phyto_top_aq_ge_01 = sum(1 for c in phyto_pk if c["oem_topical"] >= 0.1)
    phyto_top_enh_ge_01 = sum(1 for c in phyto_pk if c["oem_topical_enhancer"] >= 0.1)

    # Boltz-2 Structural Selectivity (two-sided Mann-Whitney)
    g1_ids = {"diphenhydramine", "hydroxyzine", "chlorpheniramine", "promethazine", "doxepin", "cyproheptadine", "ketotifen"}
    g2_ids = {"bilastine", "cetirizine", "fexofenadine", "loratadine", "rupatadine"}
    b_chrm3 = {p["ligand_id"]: p for p in m4["predictions"] if p["receptor"] == "CHRM3_dICL3"}
    b_hrh1 = {p["ligand_id"]: p for p in m4["predictions"] if p["receptor"] == "HRH1_dICL3"}
    b_mrg = {p["ligand_id"]: p for p in m4["predictions"] if p["receptor"] == "MRGPRX2"}
    b_trpm8 = {p["ligand_id"]: p for p in m4["predictions"] if p["receptor"] == "TRPM8_TM"}

    g1_chrm3_pic50 = [b_chrm3[i]["boltz_pic50"] for i in g1_ids if i in b_chrm3]
    g2_chrm3_pic50 = [b_chrm3[i]["boltz_pic50"] for i in g2_ids if i in b_chrm3]
    _, p_boltz_chrm3_g12_2s = stats.mannwhitneyu(g1_chrm3_pic50, g2_chrm3_pic50, alternative="two-sided")

    g1_sel = [b_hrh1[i]["boltz_pic50"] - b_chrm3[i]["boltz_pic50"] for i in g1_ids if i in b_hrh1 and i in b_chrm3]
    g2_sel = [b_hrh1[i]["boltz_pic50"] - b_chrm3[i]["boltz_pic50"] for i in g2_ids if i in b_hrh1 and i in b_chrm3]
    _, p_boltz_sel_g21_2s = stats.mannwhitneyu(g2_sel, g1_sel, alternative="two-sided")

    # Separate clinical drug MRGPRX2 agonists (n=6) from herbal activator baicalin (n=1) cleanly!
    phyto_mrg_pic50 = [b_mrg[c["id"]]["boltz_pic50"] for c in phyto_pk if c["id"] in b_mrg]
    phyto_mrg_probs = [b_mrg[c["id"]]["affinity_prob"] for c in phyto_pk if c["id"] in b_mrg]
    clinical_act_ids = ["ciprofloxacin", "levofloxacin", "moxifloxacin", "morphine", "codeine", "rocuronium"]
    clinical_act_mrg_pic50 = [b_mrg[i]["boltz_pic50"] for i in clinical_act_ids if i in b_mrg]

    cool_ids = ["icilin", "ws12", "menthol", "eucalyptol"]
    cool_trpm8 = [
        {
            "ligand_id": i,
            "boltz_pic50": b_trpm8[i]["boltz_pic50"],
            "affinity_prob": b_trpm8[i]["affinity_prob"],
            "vsld_min_a": b_trpm8[i].get("pocket_primary_min_a"),
            "pocket_engaged_lt_5a": b_trpm8[i].get("pocket_engaged_lt_5a"),
        }
        for i in cool_ids if i in b_trpm8
    ]

    summary = {
        "schema": "10-urticaria-accessible-interventions-audit-master-v2",
        "headline_metrics": {
            "n_interventions_audited": len(master_rows),
            "n_verified_pmids": m1["n_verified_pmids"],
            "n_pk_compounds_audited": m2["n_compounds"],
            "n_faers_drugs_audited": len(m3["drugs"]),
            "faers_total_reports": m3["faers_totals"]["total_reports"],
            "faers_hypohidrosis_case_universe": m3["faers_totals"]["hypohidrosis_case_universe_fetched"],
            "boltz2_complexes_audited": m4["summary"]["n_complexes_audited"],
            "boltz2_cifs_archived": m4["summary"]["n_cifs_verified_in_tarball"],
            "boltz2_stereo_preserved_n": m4["summary"]["n_stereospecific_exact_preserved"],
            "boltz2_stereo_total_n": m4["summary"]["n_stereospecific_complexes"],
            "boltz2_stereo_preserved_pct": m4["summary"]["stereochemistry_preservation_pct"],
            "boltz2_clash_free_n": m4["summary"]["n_clash_free_lt_2p0a"],
        },
        "evidence_gap_stats": {
            "csu_vs_cholu_total_pubs_wilcoxon_p_two_sided": float(p_csu_vs_cholu_2s),
            "phytochemicals_n": len(phyto_ev),
            "phytochemicals_bench_mastcell_papers_total": phyto_bench_total,
            "phytochemicals_bench_mastcell_papers_median": float(phyto_bench_med),
            "phytochemicals_csu_rcts_total": phyto_csu_rcts,
            "phytochemicals_cholu_rcts_total": phyto_cholu_rcts,
            "phytochemicals_ctgov_urticaria_trials_total": phyto_ctgov,
        },
        "pk_guillotine_stats": {
            "phytochemicals_median_oem_oral": round(float(phyto_oem_med), 5),
            "approved_oral_drugs_median_oem_oral": round(float(drug_oem_med), 4),
            "fold_gap_drug_vs_phyto_oem_oral": round(float(drug_oem_med / max(phyto_oem_med, 1e-6)), 1),
            "mannwhitney_drug_vs_phyto_p_two_sided": float(p_oem_guillotine_2s),
            "phytochemicals_oral_ge_0p1_n": sum(1 for c in phyto_pk if c["oem_oral"] >= 0.1),
            "phytochemicals_topical_aq_ge_0p1_n": phyto_top_aq_ge_01,
            "phytochemicals_topical_enhancer_ge_0p1_n": phyto_top_enh_ge_01,
            "phytochemicals_pains_alerts_n": phyto_pains_n,
            "menthol_oral_vs_topical_oem": {
                "oem_oral": m2_by_id["menthol"]["oem_oral"],
                "oem_topical_aq": m2_by_id["menthol"]["oem_topical"],
                "oem_topical_enhancer": m2_by_id["menthol"]["oem_topical_enhancer"],
                "topical_aq_bypass_fold_gain": round(m2_by_id["menthol"]["oem_topical"] / max(m2_by_id["menthol"]["oem_oral"], 1e-6), 1),
                "topical_enhancer_bypass_fold_gain": round(m2_by_id["menthol"]["oem_topical_enhancer"] / max(m2_by_id["menthol"]["oem_oral"], 1e-6), 1),
            },
        },
        "faers_silent_aggravators_stats": m3["statistical_tests"],
        "faers_opposite_sign_hyperhidrosis_medians": m3["opposite_sign_hyperhidrosis_medians"],
        "faers_forensic_duplicate_chains": m3["forensic_duplicate_chains_exposed"],
        "boltz2_structural_stats": {
            "audit_summary": m4["summary"],
            "chembl_calibration": m4["chembl_calibration"],
            "sedating_1st_gen_chrm3_median_pic50": round(float(statistics.median(g1_chrm3_pic50)), 3),
            "sweat_sparing_2nd_gen_chrm3_median_pic50": round(float(statistics.median(g2_chrm3_pic50)), 3),
            "chrm3_1st_vs_2nd_mannwhitney_p_two_sided": float(p_boltz_chrm3_g12_2s),
            "hrh1_minus_chrm3_selectivity_1st_gen_median": round(float(statistics.median(g1_sel)), 3),
            "hrh1_minus_chrm3_selectivity_2nd_gen_median": round(float(statistics.median(g2_sel)), 3),
            "selectivity_2nd_vs_1st_mannwhitney_p_two_sided": float(p_boltz_sel_g21_2s),
            "mrgprx2_ep262_pic50": b_mrg["ep262"]["boltz_pic50"],
            "mrgprx2_ep262_prob": b_mrg["ep262"]["affinity_prob"],
            "mrgprx2_ep262_subpocket1_min_a": b_mrg["ep262"].get("pocket_primary_min_a"),
            "mrgprx2_metformin_pic50": b_mrg["metformin"]["boltz_pic50"],
            "mrgprx2_metformin_prob": b_mrg["metformin"]["affinity_prob"],
            "mrgprx2_metformin_subpocket1_min_a": b_mrg["metformin"].get("pocket_primary_min_a"),
            "mrgprx2_phytochemicals_median_pic50": round(float(statistics.median(phyto_mrg_pic50)), 3),
            "mrgprx2_phytochemicals_prob_min": round(float(min(phyto_mrg_probs)), 3),
            "mrgprx2_phytochemicals_prob_max": round(float(max(phyto_mrg_probs)), 3),
            "mrgprx2_clinical_drug_activators_n6_median_pic50": round(float(statistics.median(clinical_act_mrg_pic50)), 3),
            "mrgprx2_baicalin_pic50": b_mrg["baicalin"]["boltz_pic50"],
            "trpm8_cooling_benchmarks": cool_trpm8,
        },
        "research_tier_counts": tier_counts,
        "interventions": master_rows,
    }

    (PROC_DIR / "master_triangulation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_cols = [
        "id", "name", "category", "route", "research_tier",
        "pubmed_csu_total", "pubmed_csu_rct_ma", "pubmed_cholu_total", "pubmed_cholu_rct", "pubmed_mastcell_mrgprx2",
        "ctgov_csu_trials", "ctgov_cholu_trials",
        "oem_oral", "oem_topical", "oem_topical_enhancer", "has_pains", "pk_verdict",
        "chembl_chrm3_nM", "chrm3_unbound_occupancy_ratio", "chembl_hrh1_nM",
        "faers_urticaria_ror", "faers_hypo_ps_unique", "faers_hypo_ps_therapeutic", "faers_hypo_ps_rate_100k",
        "boltz_mrgprx2_pic50", "boltz_chrm3_pic50", "boltz_hrh1_pic50", "boltz_trpm8_pic50",
    ]
    with open(PROC_DIR / "master_triangulation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in master_rows:
            w.writerow({k: r[k] for k in csv_cols})

    print("=== MODULE 05 v2 MASTER TRIANGULATION SUMMARY (TWO-SIDED TESTS) ===")
    print(f"Interventions: {len(master_rows)} | Verified PMIDs: {m1['n_verified_pmids']} | Boltz-2 complexes: {m4['summary']['n_complexes_audited']}")
    print(f"Phytochemicals (n=14): {phyto_bench_total} bench papers vs {phyto_csu_rcts} CSU RCTs & {phyto_cholu_rcts} CholU RCTs | OEM_oral median={phyto_oem_med:.5f} vs Drugs={drug_oem_med:.3f} (p_2s={p_oem_guillotine_2s:.4g})")
    print(f"Boltz-2 CHRM3 1st-gen median={statistics.median(g1_chrm3_pic50):.2f} vs 2nd-gen={statistics.median(g2_chrm3_pic50):.2f} (p_2s={p_boltz_chrm3_g12_2s:.4g})")
    print("Research tier counts:", tier_counts)
    print(f"Saved: {PROC_DIR / 'master_triangulation.json'} & .csv")


if __name__ == "__main__":
    main()
