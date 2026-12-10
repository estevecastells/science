# From Bench Myth to Pharmacokinetic Reality: A Multi-Modal Audit of Accessible Interventions, Silent Drug Aggravators, and Sweat-Sparing Selectivity in Cholinergic and Chronic Spontaneous Urticaria

**Author:** Esteve Castells (Open Science Lab, `estevecastells/science`)  
**Date:** December 2026 · **Version:** v2.0 Preprint (Post-Adversarial Review Revision)  
**Interactive Atlas & 3D Viewer:** https://estevecastells.github.io/science/urticaria-accessible-audit/  
**Repository & Reproducible Pipeline:** https://github.com/estevecastells/science/tree/main/10-urticaria-accessible-interventions-audit  
**Scope Notice:** *Computational pharmacology, evidence synthesis, pharmacovigilance, and structural biophysics research software only—not clinical advice, diagnosis, or prescribing guidance.*

---

## Abstract

Patients with cholinergic urticaria (CholU) and chronic spontaneous urticaria (CSU) confront a crowded landscape of behavioral protocols, diets, micronutrients, "natural mast-cell stabilizer" botanicals, and over-the-counter (OTC) antihistamines while specialist biologics remain restricted to severe disease. We executed a four-modal open-science audit across 41 accessible interventions, 31 pharmacokinetic (PK) profiles, 21,054,159 live openFDA FAERS reports, and 84 GPU `Boltz-2 v2.2.1` (`--use_potentials`) complexes (`MRGPRX2`, `CHRM3`, `HRH1`, `TRPM8`). First, live PubMed and programmatically adjudicated ClinicalTrials.gov synthesis (164 live-verified PMIDs) exposes a stark translational cliff: 14/14 dietary phytochemicals and herbals accumulated 431 mast-cell/`MRGPRX2` bench papers (median 20) yet zero CSU randomized controlled trials (RCTs), zero CholU RCTs, and zero registered urticaria trials, while CSU publications vastly outnumber CholU (two-sided Wilcoxon `p = 1.06 × 10⁻⁵`). Sweat therapy remains observational-only (0 adjudicated ClinicalTrials.gov interventional trials), whereas vitamin D3 leads CSU micronutrients (70 papers; 7 RCTs/meta-analyses; 0 CholU RCTs). Second, under unified live ChEMBL `Ki`-priority potencies, the Oral Bioavailability Guillotine (`OEM_oral = Cmax,u / Ki`) eliminates 14/14 oral phytochemicals (`median 0.00014`; 6/14 PAINS) versus approved oral drugs (`n=9, median 4.44`, `>32,291×` chasm, two-sided `p = 8.18 × 10⁻⁵`). Cleek–Bunge series skin permeability with Higuchi aqueous saturation (`CL_cap = 1.08 cm/h`) rescues `L-menthol` (`349×` aqueous gain; `1,328×` hydroalcoholic) while 13/14 phytochemicals fail both routes. Third, Union-Find deduplication of all 909/909 FAERS Hypohidrosis reports (713 patient clusters) confirms `21.9×` therapeutic enrichment for pure M3 antimuscarinics (`p = 1.25 × 10⁻⁷`; role-matched `18.8×`) while overturning crude 1st-gen H1/diphenhydramine signals to null (`OR = 0.27`, `p = 0.33`; 0 therapeutic diphenhydramine cases) after collapsing a 10-manufacturer literature overdose chain. Fourth, `Boltz-2` preserved 23/24 (`95.8%`) stereocenters and calibrated strongly on `HRH1` (`ρ = +0.809, p = 0.0026`) and QC-verified `CHRM3` (`ρ = +0.767, p = 0.0159`), while exposing monomeric `TRPM8` off-pocket docking (`WS-12 9.23 Å`) and `MRGPRX2` `EP262`/`metformin` inversion.

---

## 1. Introduction

Cholinergic urticaria (CholU) and chronic spontaneous urticaria (CSU) represent distinct yet overlapping cutaneous mast-cell disorders characterized by recurrent pruritus, punctate or confluent wheals, and—in hypohidrotic and sweat-allergic CholU endotypes—painful neurogenic stinging triggered by core body warming and eccrine sweat-gland dysfunction [1, 2]. While international EAACI/GA²LEN/EuroGuiDerm/APAAACI guidelines establish second-generation H1-antihistamines (up to four-fold licensed updosing), omalizumab, dupilumab, and the oral BTK inhibitor remibrutinib as evidence-based therapies for severe CSU [3–5], patients with mild-to-moderate, diagnostic-delay, or antihistamine-incomplete symptoms routinely investigate accessible alternatives: controlled sweating protocols, keratolytic pore care, local cooling, low-histamine or low-pseudoallergen diets, micronutrients (vitamin D3, vitamin C, probiotics, diamine oxidase [DAO]), and over-the-counter "natural mast-cell stabilizers" (`quercetin`, `luteolin`, `apigenin`, `kaempferol`, `EGCG`, `curcumin`, `resveratrol`, `rosmarinic acid`, `osthole`, `paeonol`, `paeoniflorin`, `baicalein`, `shikonin`, `imperatorin`).

Three structural failures distort public and translational discourse around accessible urticaria interventions:

1. **Preclinical-to-Clinical Conflation and CSU-to-CholU Extrapolation:** Hundreds of in vitro rodent and human LAD2 mast-cell studies report that dietary flavonoids, coumarins, and polyphenols inhibit IgE-mediated or `MRGPRX2`-mediated degranulation at `5–72 µM` [6, 7]. Consumer formulations routinely extrapolate these micromolar bench concentrations into human therapeutic claims despite zero randomized clinical trials in CSU or CholU. Simultaneously, evidence generated in CSU is routinely assumed to transfer identically to CholU, even though hypohidrotic CholU involves acrosyringeal sweat-duct plugging and eccrine muscarinic (`CHRM3`) failure absent from autoimmune CSU [1, 2].
2. **The Oral Bioavailability Guillotine vs. Thermodynamic Dermal Bypass:** In humans, oral polyphenolic aglycones undergo near-total gut-wall and hepatic Phase-II UDP-glucuronosyltransferase (UGT) and sulfotransferase (SULT) conjugation, driving unconjugated unbound parent plasma concentrations (`Cmax,u`) into the sub-nanomolar to low-nanomolar regime—orders of magnitude below micromolar mast-cell `IC50` values [8–10]. Conversely, passive topical application directly onto the stratum corneum can bypass hepatic first-pass clearance—*but only* within strict thermodynamic saturation (`Higuchi` activity `a_v ≤ 1`) and series stratum-corneum plus viable-epidermis permeability (`Cleek–Bunge`) limits [11–13], favoring tiny neutral scaffolds (`L-menthol`, `paeonol`) while rejecting bulky polar polyphenols and high-`cLogP` oral drugs alike.
3. **Hidden Iatrogenic Aggravators, Muscarinic Receptor Pharmacology, and Pharmacovigilance Artifacts:** Everyday co-prescribed or OTC medications can aggravate urticaria via direct non-IgE `MRGPRX2` mast-cell activation (fluoroquinolones, opioids, neuromuscular blockers, icatibant) [14, 15] or COX-1 leukotriene shunting (ibuprofen, naproxen, aspirin). Separately, sedating first-generation H1 antihistamines (`diphenhydramine`, `promethazine`, `cyproheptadine`) and tricyclics (`doxepin`, `amitriptyline`) exhibit nanomolar human `CHRM3` antimuscarinic affinity—raising an empirical question of whether therapeutic-dose sweat suppression is detectable in spontaneous FDA adverse event reporting (FAERS) once multi-manufacturer duplicate chains, overdose reports, and heterogeneous Primary-Suspect denominators are rigorously removed.

In this fourth investigation of our open-science CholU/urticaria research program (`10-urticaria-accessible-interventions-audit`), we subject 41 accessible interventions and 33 everyday drugs to an auditable, four-modal quantitative stress test combining programmatically adjudicated clinical-evidence mining, unified `Ki`-priority oral/topical PK modeling, exhaustive connected-component FAERS pharmacovigilance forensics, and calibrated four-target GPU `Boltz-2 v2.2.1` (`--use_potentials`) structural auditing.

---

## 2. Methods

### 2.1 Module 01 — Live PubMed & Programmatically Adjudicated ClinicalTrials.gov v2 Evidence Synthesis

Automated evidence harvesting (`scripts/01_pubmed_ctgov_evidence_synthesis.py`) queried live NCBI E-utilities (`esearch` + `esummary`) and the ClinicalTrials.gov REST API v2 across **41 interventions** spanning six categories: Non-Pharmacological Protocols (`n=5`), Micronutrients & Supplements (`n=6`), Dietary Phytochemicals (`n=9`), Herbal Bioactives (`n=5`), Existing OTC/Pharmacy Drugs (`n=13`), and Specialist Reference Anchors (`n=3`: omalizumab, dupilumab, remibrutinib). Five scoped PubMed queries were issued per intervention: (i) CholU total human publications, (ii) CholU RCTs/controlled trials, (iii) CSU total human publications, (iv) CSU RCTs, controlled clinical trials (capturing pre-1991 classic RCTs such as `ketotifen` `PMID:2650586` indexed before NLM's 1991 `Randomized Controlled Trial[pt]` tag), meta-analyses, and systematic reviews, and (v) preclinical mast-cell/`MRGPRX2` bench publications. Queries for `famotidine` restricted strictly to `"famotidine"[tiab]`; queries for `sweat_therapy` excluded generic diagnostic/trigger papers; queries for local cooling excluded cold-urticaria provocation, allergic rhinitis, and forced-air warming case reports.

Crucially, raw ClinicalTrials.gov keyword hits frequently miscredit biologic trials or rescue medications to accessible interventions (e.g., querying `sweat OR exercise OR bathing` in CholU returned biologic trials `NCT03749148` [dupilumab], `NCT02012387` [omalizumab], and observational infrared-subtyping study `NCT06948188`; querying `diphenhydramine` returned omalizumab rescue-medication trials `NCT01264939` and `NCT00866788`). Module 01 therefore enforces **programmatic interventional adjudication**: a ClinicalTrials.gov record is counted only if `studyType == "INTERVENTIONAL"`, the target intervention regex matches the `briefTitle` or a non-rescue arm intervention name, and another biologic is not the sole titled study drug. All **164 unique PMIDs** (harvested top citations plus every landmark PMID cited in this manuscript) were live-verified against NCBI `esummary` and archived verbatim in `data/raw/pubmed_verified_citations.json`.

### 2.2 Module 02 — Unified ChEMBL `Ki`-Priority Bioactivity, Oral Guillotine & Cleek–Bunge/Higuchi Dermal Bypass

Across **31 chemically defined compounds** (`scripts/02_chembl_pk_bioavailability_guillotine.py`), molecular structures were verified against live ChEMBL v3 and PubChem InChIKeys, stripped to the parent fragment, and profiled with RDKit for `MW`, `cLogP`, `TPSA`, `HBD`, `HBA`, `QED`, Delaney ESOL (2004) aqueous solubility `S_aq` (`log10 S [mol/L] = 0.16 - 0.63·cLogP - 0.0062·MW + 0.066·RB - 0.74·AP`) [13], and PAINS structural alerts [16]. To eliminate cross-module potency contradictions, live human experimental bioactivities across nine targets (`MRGPRX2`, `HRH1`, `CHRM3`, `F2RL1`, `TRPM8`, `TRPV1`, `HRH2`, `CYSLTR1`, `VDR`; querying both salt and `parent_chembl_id`) strictly prioritize binding **`Ki`** over `IC50`/`EC50`/`Kd` identically to Modules 03 and 04a.

For oral systemic exposure, exact unbound parent exposure and target-engagement margins were computed from verified human PK citations and FDA labels:

> `Cmax,u,parent = Cmax,parent_total × fu`  
> `OEM_oral = (Cmax,u,parent / Ki_or_IC50) + Σ (Cmax,u,metabolite / Ki_metabolite)`  
> *(Conjugate sensitivity ceiling: `OEM_oral_conj_ceil = max(OEM_oral, Cmax,total_conj × fu / Ki_or_IC50 + Σ_metabolite)`)*

For **`rupatadine`**, active metabolite `desloratadine` (`~1.5 nM` unbound) is summed via exact additive fractional receptor occupancy using live ChEMBL `desloratadine` (`CHEMBL1201`) `HRH1 Ki = 0.400 nM`. For **`Vitamin D3 → Calcitriol`**, we explicitly distinguish oral cholecalciferol prodrug (`50 µg = 2,000 IU`, NOT prescription oral calcitriol `0.25–0.5 µg`) and compute pure unbound systemic serum calcitriol strictly as `100 pM × 0.004 = 0.4 pM` (`OEM_oral = 0.000315`), documenting local mast-cell intracrine `CYP27B1` conversion of abundant `25(OH)D` (`75–125 nM`) separately [17, 18]. Clinical muscarinic liability is evaluated via **unbound `CHRM3` occupancy ratio** (`Cmax,u,parent / Ki_CHRM3 >= 0.05` alongside `Ki_CHRM3 < 200 nM`) rather than raw `Ki` alone.

To overcome unphysical Potts–Guy extrapolation at high `cLogP` (`> 4`) and enforce thermodynamic consistency (`activity a_v <= 1`), passive transdermal steady-state flux was modeled using **Cleek & Bunge (1993)** series stratum-corneum and viable-epidermis resistance [12], exact **Henderson–Hasselbalch** neutral fraction `f_neut` at skin-surface `pH 5.5` (with `0.01` effective LogD penalty for zwitterions), Kasting's polar/appendageal shunt `Kp,sc,pol`, and papillary-dermis capillary clearance (`CL_cap = 1.08 cm/h = 3 × 10⁻⁴ cm/s`):

> `Kp,sc = 10^(-2.72 + 0.71·cLogP - 0.0061·MW) × f_neut(pH 5.5) + 1.5×10⁻⁴ / sqrt(MW)`  
> `Kp,ve = 2.6 / sqrt(MW)` ;  `Kp,eff = 1 / (1 / Kp,sc + 1 / Kp,ve)`  [cm/h]  
> `C_donor,aq = min(pct × 10,000 / MW, S_aq,ESOL)`  [mM]  
> `C_dermis,u = C_donor,aq × [Kp,eff / (Kp,eff + CL_cap)] × fu`  ;  `OEM_topical,aq = C_dermis,u / Ki_or_IC50`

Every compound additionally reports (i) a **dermal interstitial albumin sensitivity bound** (`fu_int = 1 / [1 + 0.5·(1/fu - 1)]` reflecting ~50% interstitial vs. plasma albumin) and (ii) a **cosolvent/penetration-enhancer formulation ceiling** (`C_donor,enh = min(pct × 10,000 / MW, sol_vehicle_mM_cap)`).

### 2.3 Module 03 — Live 21.05M openFDA FAERS, Union-Find Duplicate-Chain Forensics & Role-Matched PS Denominators

Module 03 (`scripts/03_silent_aggravators_mrgprx2_chrm3_faers.py`) audited **33 drugs** across **21,054,159 live openFDA FAERS reports** for `Urticaria` (`N = 167,698`), `Hypohidrosis OR Anhidrosis` (`N = 909`), `Dry mouth` (`N = 81,219`), and `Hyperhidrosis` (`N = 128,935`), computing RORs (95% Woolf CI), two-sided Fisher exact `p`, BH-FDR `q`, sparse-cell flags (`a < 3`), and reverse-causality indication tags on H1 antihistamines.

We downloaded **100% (`909/909`) of all live FAERS Hypohidrosis/Anhidrosis individual case safety reports** and addressed four classic FAERS traps programmatically:
1. **Exact Word-Boundary Drug Matching (`\bGENERIC\b`):** Eliminates substring leaks (`DESLORATADINE` into `LORATADINE`, `CISATRACURIUM` into `ATRACURIUM`, `APOMORPHINE` into `MORPHINE`, guaranteeing `PS + concomitant <= crude a` across all 33/33 drugs).
2. **Connected-Component Multi-Manufacturer Duplicate Clustering (Union-Find):** Normalizes MedDRA case (fixing pre-2013 uppercase `'ANHIDROSIS'`), never merges reports from different countries or missing-demographic reports across different years, and clusters same-patient follow-ups and multi-manufacturer literature chains via `safetyreportid` prefix, matching `(country, sex, age ± 1 yr)` + `(weight ± 1 kg OR literature reference OR drug/reaction Jaccard overlap)`.
3. **Therapeutic vs. Acute Overdose/Suicide Stratification:** Classifies every unique Primary-Suspect patient cluster into acute overdose/suicide/poisoning (`Overdose`, `Suicide attempt`, `Intentional overdose`, `Drug toxicity`, `Poisoning`) versus therapeutic/unspecified context.
4. **Empirical Role-Matched Primary-Suspect Denominators (`N_PS,est`):** Because openFDA Lucene cannot enforce nested drug-object `drugcharacterization == "1"` in aggregate count denominators, we sampled up to `n = 200` live reports per drug to empirically estimate each drug's Primary-Suspect fraction `p_PS` (`range 0.05–0.78`), running **two-sided** Fisher exact tests under *both* all-role (`N_any`) and role-matched (`N_PS,est = N_any × p_PS`) denominators.

### 2.4 Module 04 — Calibrated 4-Target GPU `Boltz-2 v2.2.1` (`--use_potentials`) & `FindPotentialStereo` Audit

All **84 receptor–ligand complexes** (`scripts/04a_build_boltz2_manifest.py`, `04_colab_boltz2_nutraceutical_otc_screen.py`) were predicted on NVIDIA L4 GPUs (`cuEquivariance` kernels active, `--use_potentials`, `--seed 42`, `--recycling_steps 3`, `--sampling_steps 50`, shared NUL-cleaned MMseqs2 MSAs) across four human constructs:
- **`MRGPRX2`** (`Q96LB1`, 330 aa; subpocket 1 `E164/D184`, subpocket 2 `F170/W243/F244/L247/W248/Y279`; `n = 29` ligands).
- **`CHRM3_dICL3`** (`P20309`, UniProt aa `66–257 + GSGS + 485–548 = 260 aa`; orthosteric `D148/Y149/W504/Y507/N508`, linker `193–196`; `n = 26` ligands including 10 live ChEMBL `Ki` anchors).
- **`HRH1_dICL3`** (`P35367`, UniProt aa `19–222 + GSGS + 405–487 = 291 aa`; orthosteric `D107/T112/N198/W428/Y431/F432/F435`, linker `205–208`; `n = 17` ligands including 11 live ChEMBL `Ki` anchors).
- **`TRPM8_TM`** (`Q7Z2W7`, **monomeric exploratory truncation** aa `680–1020 = 341 aa` lacking the native domain-swapped homotetramer S5–S6 inter-subunit interface, `PIP2`, and obligatory `Ca²⁺` binding site `D781/Q785/N799/D802`; VSLD cooling pocket `Y745/N799/D802/G805/R842/H845/Y1005`; `n = 12` ligands).

100% (`84/84`) of predicted `.cif` structures were archived in `data/structures/boltz2_accessible_cifs.tar.gz` (`5.01 MB`) and audited directly from 3D atomic coordinates (`scripts/04b_audit_boltz2_3d_stereochemistry.py`) via RDKit `FindPotentialStereo` (explicitly distinguishing exact stereocenter preservation, `UNSPECIFIED_RACEMATE_OR_EZ_MIXTURE`, and `ACHIRAL_NO_STEREO_ELEMENTS`), heavy-atom clashes (`< 2.0 Å`), `GSGS` linker proximity (`< 5.0 Å`), pocket engagement (`< 5.0 Å`), and live ChEMBL calibration. All cross-module hypothesis tests (`scripts/05_analyze_and_triangulate.py`) are **two-sided**.

---

## 3. Results

### 3.1 The Translational Chasm: 431 Phytochemical Bench Papers vs. Zero Clinical Trials

Live harvesting across PubMed and programmatically adjudicated ClinicalTrials.gov (`41` interventions, `164` unique live-verified PMIDs; **Figure 1**, **Table 1**) exposed severe asymmetries across classes and endotypes:

- **The Phytochemical Cliff (`14/14` Zero-Trial Rate):** Every dietary phytochemical and herbal bioactive (`quercetin`, `luteolin`, `apigenin`, `kaempferol`, `EGCG`, `curcumin`, `resveratrol`, `rosmarinic acid`, `osthole`, `paeoniflorin`, `paeonol`, `shikonin`, `baicalein`, `imperatorin`) accumulated substantial bench output—**431 mast-cell/`MRGPRX2` papers** (median `20`, led by `quercetin = 123`, `luteolin = 67`, `resveratrol = 47`, `curcumin = 40`, `EGCG = 32`)—yet yielded **0 CSU RCTs/meta-analyses, 0 CholU RCTs, and 0 adjudicated ClinicalTrials.gov urticaria trials**.
- **CSU vs. CholU Evidence Asymmetry:** Across all 41 interventions, CSU literature greatly exceeded CholU (**two-sided Wilcoxon `p = 1.06 × 10⁻⁵`**). First-line **bilastine** (`65` CSU papers, `16` RCT/MA, `4` adjudicated CT.gov trials; `PMID:36380619`, `PMID:38557589` [31, 32]) has **0 PubMed-indexed papers** specifically pairing `bilastine` with `"cholinergic urticaria"[tiab]` (extrapolated from CSU/CIndU guidelines), whereas **cetirizine** (`5` CholU papers, `2` double-blind crossover RCTs: `PMID:7604646`, `PMID:8993958` [26, 27]) and **ketotifen** (`26` CSU papers including classic pre-1991 RCT `PMID:2650586` [29]; `7` CholU papers including double-blind crossover RCT `PMID:3905713` [28] and physical-urticaria trial `PMID:2420246` [30]) possess direct CholU trial provenance.
- **Adjudication Correction on Sweat Therapy & Micronutrients:** Programmatic ClinicalTrials.gov adjudication proved that **Controlled Sweat Therapy / Desensitization** has **`0` registered interventional CholU RCTs** (its raw CT.gov hits were biologic trials `NCT03749148`/`NCT02012387` and diagnostic observational study `NCT06948188`), downgrading it honestly to **Tier 3 observational cohorts/case series (`19` CholU PubMed papers, `0` RCTs)** [1, 19]. Crucially, clinical literature separates two distinct protocols: (i) behavioral daily sweating/bathing in *hypohidrotic* CholU vs. (ii) specialist subcutaneous autologous-sweat rapid desensitization (`PMID:21364312`) [20] for *sweat-allergic* CholU, where uncontrolled thermal sweating can trigger anaphylaxis. Among micronutrients, **Vitamin D3** leads CSU (`70` papers, `7` RCT/MA, `4` adjudicated CT.gov trials; `PMID:24507460`, `PMID:25155458`, `PMID:32345077`, `PMID:40745339` [17, 18, 33, 34]), followed by **Probiotics** (`20` CSU papers, `2` RCT/MA; `PMID:33939347`, `PMID:35103305` [35, 36]) and **Low-Pseudoallergen Diet** (`23` CSU papers, `2` controlled/review publications including the Berlin prospective trial `PMID:19796222` and review `PMID:25981032` [37, 38], `2` adjudicated CT.gov trials), yet all three have **0 CholU RCTs**. **Low-Histamine Diet** systematic reviews (`PMID:30085322`, `PMID:39236849` [39, 40]) themselves grade evidence certainty as low and subset-restricted.

![Figure 1 — Evidence Pyramid](figures/fig01_evidence_pyramid_csu_vs_cholu.png)

**Figure 1. Live PubMed and programmatically adjudicated ClinicalTrials.gov evidence synthesis across 41 accessible urticaria interventions.** **(A)** Log-scaled preclinical mast-cell/`MRGPRX2` bench output (gray), human CSU papers (blue), and human CholU papers (crimson). **(B)** Category totals exposing the 14/14 phytochemical translational cliff (431 bench papers → 0 CSU RCTs, 0 CholU RCTs, 0 CT.gov trials) and the absence of registered interventional CholU trials outside cetirizine, ketotifen, and specialist biologics.

**Table 1. Live PubMed & Programmatically Adjudicated ClinicalTrials.gov Evidence Profiles (Module 01).**

| Intervention | Category | Bench Mast-Cell / MRGPRX2 | Human CSU PubMed (RCT/MA) | Human CholU PubMed (RCT) | Adjud. CT.gov (CSU / CholU) | Key Audit Finding & Verified Citation |
|---|---|---:|---:|---:|---:|---|
| **Cetirizine** | Existing Drug (2nd-gen H1) | 88 | 165 (49) | 5 (2) | 3 / 0 | Direct CholU double-blind crossover RCTs (`PMID:8993958`) |
| **Bilastine** | Existing Drug (2nd-gen H1) | 4 | 65 (16) | 0 (0) | 4 / 0 | Strong CSU RCTs (`PMID:38557589`); CholU extrapolated |
| **Ketotifen** | Existing Drug (H1 + MC) | 413 | 26 (2) | 7 (1) | 0 / 0 | Classic CSU (`PMID:2650586`) & CholU (`PMID:3905713`) RCTs |
| **Sweat Therapy / Desens.** | Non-Pharmacological | 3 | 2 (0) | 19 (0) | 0 / 0 | Observational cohorts only (`PMID:21364312`); 0 CT.gov RCTs |
| **Vitamin D3** | Micronutrient / Supplement | 65 | 70 (7) | 0 (0) | 4 / 0 | Leading CSU micronutrient (`PMID:40745339`); 0 CholU RCTs |
| **Probiotics / Butyrate** | Micronutrient / Supplement | 185 | 20 (2) | 0 (0) | 0 / 0 | Blinded CSU RCT + MA (`PMID:33939347`, `35103305`); 0 CholU |
| **Low-Pseudoallergen Diet** | Non-Pharmacological | 3 | 23 (2) | 0 (0) | 2 / 0 | Prospective CSU trial (`PMID:19796222`, `25981032`); 0 CholU |
| **Low-Histamine Diet** | Non-Pharmacological | 29 | 13 (2) | 0 (0) | 3 / 0 | Low-certainty SRs (`PMID:30085322`, `39236849`); 0 CholU |
| **Quercetin** | Dietary Phytochemical | 123 | 3 (0) | 0 (0) | 0 / 0 | Bench-only (`PMID:39398230`); 0 human urticaria RCTs |
| **Luteolin** | Dietary Phytochemical | 67 | 2 (0) | 0 (0) | 0 / 0 | Bench-only (`PMID:10718847`); 0 human urticaria RCTs |
| **Curcumin / EGCG / Resveratrol** | Dietary Phytochemicals (3) | 119 | 1 (0) | 0 (0) | 0 / 0 | Combined 119 bench papers → 0 CSU/CholU RCTs |
| **Osthole / Paeonol / Paeoniflorin** | Herbal Bioactives (3) | 26 | 2 (0) | 0 (0) | 0 / 0 | Preclinical MRGPRX2 (`PMID:32391014`); 0 human trials |
| **Cromolyn (Oral)** | Existing Drug (MC Stabilizer) | 1,130 | 8 (3) | 2 (0) | 0 / 0 | 1,130 bench papers; negative PK benchmark (`PMID:6770707`) |

---

### 3.2 The Oral Bioavailability Guillotine and Cleek–Bunge/Higuchi Dermal Bypass

Unified `Ki`-priority ChEMBL extraction and Cleek–Bunge/Higuchi pharmacokinetic modeling across all 31 compounds (**Figures 2–3**, **Table 2**) quantitatively explain why oral phytochemicals fail and precisely delimit passive dermal bypass:

- **14/14 Oral Phytochemicals Fail vs. 9/9 Approved Oral Drugs (`>32,291×` Chasm):** Every approved oral urticaria drug (`n = 9`: `bilastine 1.40`, `cetirizine 1.77`, `diphenhydramine 2.67` [`HRH1 Ki = 17.4 nM`], `rupatadine 3.77` [exact additive parent + `desloratadine 0.400 nM` occupancy], `famotidine 4.44`, `montelukast 5.75`, `ketotifen 10.14`, `fexofenadine 12.77`, `doxepin 41.80`; plus clinical anchor `EP262 = 3.00`) achieves **`OEM_oral >= 1.40` (`median = 4.44`)**. Conversely, **0/14 dietary phytochemicals and herbals** reach even `0.1` (**`median = 0.00014`**, range `0.0000–0.0126`, **two-sided Mann–Whitney `p = 8.18 × 10⁻⁵`**)—sitting **`80×` to `>50,000×` below** experimental mast-cell `IC50` values (`quercetin 500 mg PO` unbound `0.4 nM`, `curcumin 2,400 mg` `0.1 nM`, `resveratrol 500 mg` `2.0 nM` [9], `EGCG 400 mg` `97.5 nM`). **6/14 phytochemicals** (`quercetin`, `luteolin`, `EGCG`, `shikonin`, `rosmarinic acid`, `baicalein`) trigger RDKit PAINS alerts [16]. Oral **`baicalein`** (`400 mg`) rapidly glucuronidates in humans into **`baicalin`** (`~1.2 µM` total / `~60 nM` unbound)—orders of magnitude below the high-µM/mM parenteral `baicalin` concentrations that activate murine `MrgprB2` pseudoallergy (`PMID:32707128`, `PMID:41677650`) [21, 22], yet warranting caution against high-dose parenteral botanical extracts.
- **Negative PK Benchmark & Vitamin D3 Intracrine Mechanism:** Oral **`cromolyn`** (`200 mg PO`, `< 1%` bioavailability) collapses to `OEM_oral = 0.0001` and `OEM_topical,aq = 0.0000` (`DUAL_ROUTE_BARRIER`), validating the model [23]. Pure unbound circulating serum **`calcitriol`** (`100 pM × fu 0.004 = 0.4 pM`) yields `OEM_oral = 0.0003` against recombinant `VDR` (`1.27 nM`), whereas oral **cholecalciferol prodrug (`50 µg = 2,000 IU`, distinct from Rx oral calcitriol `0.25–0.5 µg`)** drives clinical CSU benefit via intracrine mast-cell `CYP27B1` conversion of abundant `25(OH)D` (`75–125 nM`) [17, 18]—an enzymatic prohormone mechanism absent from oral polyphenols.
- **Cleek–Bunge + Higuchi Aqueous Equilibrium (`a_v <= 1`) Eliminates Unphysical Topical Artifacts:** Adding Cleek–Bunge viable-epidermis resistance (`Kp,ve = 2.6 / sqrt(MW)`), exact `pH 5.5` Henderson–Hasselbalch ionization, and Delaney ESOL aqueous saturation (`S_aq`) cleanly separates oral-only drugs (`montelukast 0.0000`, `EP262 0.0110`, `bilastine 0.0008`, `cetirizine 0.0041`, `fexofenadine 0.0013`, `rupatadine 0.0004`) from validated topicals: **`doxepin`** (`1.06` aq, explaining FDA 5% cream `Zonalon`), **`L-menthol`** (`TRPM8 35.05 µM`, leaping **`349×`** to `0.45` aq / `0.69` interstitial / `1.71` [`1,328×`] in hydroalcoholic gel), **`capsaicin`** (`TRPV1 Ki = 1.105 µM`, `0.18` aq / `2.40` enhancer; oral triggers flares while repeated topical desensitizes), and **`calcitriol`** (`0.28` aq, matching FDA topical ointment `Vectical`). Commercial 1% **`pramoxine`** (`pKa 8.1`, `OEM_top,aq = 0.0003` at `pH 5.5` deep dermal sink) illustrates an important anatomical distinction: topical local anesthetics target superficial *intraepidermal* free nerve endings above capillary clearance rather than deep dermal mast cells. Among the 14 herbals, **only `1/14` (`paeonol`, `MW 166.2 Da`, `OEM_top,aq = 0.124`, interstitial `0.184`, enhancer `0.407`)** reaches `>= 0.1` under aqueous equilibrium; **13/14 phytochemicals fail both oral and aqueous topical routes** (`osthole 0.0036` aq / `0.162` cosolvent; phototoxicity-disqualified `imperatorin 0.0073` aq / `0.642` cosolvent; all bulky flavones `<= 0.0011` aq).
- **Clinical `CHRM3` Occupancy (`Cmax,u / Ki_CHRM3`) Resolves `Ketotifen` vs. `Diphenhydramine`/`Doxepin`:** Evaluating receptor engagement by unbound exposure ratio rather than raw `Ki` cleanly separates high-occupancy `doxepin` (`Ki = 15.0 nM`, ratio `0.496` [`~33%` M3 occupancy]) and `diphenhydramine` (`Ki = 137.0 nM`, ratio `0.339` [`~25%` M3 occupancy]) from **`ketotifen`** (`1 mg PO`: `Cmax,u = 1.5 nM`, `Ki = 468.0 nM`, **ratio `0.0032` [`0.3%` M3 occupancy]**).

![Figure 2 — Oral Bioavailability Guillotine](figures/fig02_oral_bioavailability_guillotine.png)

**Figure 2. The Oral Bioavailability Guillotine across 30 oral compounds (live ChEMBL `Ki`-priority).** Approved oral urticaria drugs (`n=9`, `median OEM_oral = 4.44`, 9/9 `>= 1.40`; `rupatadine` plotted at effective parent+desloratadine potency) and `EP262` occupy the green viable zone, whereas 14/14 dietary phytochemicals/herbals (`median 0.00014`) and `cromolyn` collapse `80×–50,000×` below target potency (`two-sided p = 8.18 × 10⁻⁵`). Red diamond halos mark RDKit PAINS alerts (`6/14`).

![Figure 3 — Oral vs Topical Dermal Bypass](figures/fig03_oral_vs_topical_dermal_bypass.png)

**Figure 3. Cleek–Bunge series skin permeability and Higuchi thermodynamic aqueous equilibrium (`a_v <= 1`, `pH 5.5`, `CL_cap = 1.08 cm/h`).** **(A)** Oral (`OEM_oral`) vs. aqueous topical (`OEM_topical,aq`) quadrant cleanly isolating the Dermal Bypass Corridor (`L-menthol`, `capsaicin`, `paeonol`, `calcitriol`), Oral-Only Drugs (`bilastine`, `cetirizine`, `fexofenadine`, `montelukast`, `EP262`), and the Dual-Route Barrier (`13/14` phytochemicals + `cromolyn`). **(B)** Physicochemical `MW` vs. `TPSA` map colored by `log10 Kp,eff`.

**Table 2. Unified `Ki`-Priority Oral Guillotine & Cleek–Bunge/Higuchi Topical Bypass Summary (Module 02).**

| Compound | Class | Target (`Ki/IC50`, µM) | Oral `Cmax,u` (µM) | `OEM_oral` | `OEM_top,aq` | `OEM_top,enh` | MW / TPSA | PAINS | PK Verdict |
|---|---|---|---:|---:|---:|---:|---|---|---|
| **Bilastine (20 mg PO)** | 2nd-Gen H1 | `HRH1` (0.0440) | 0.06175 | **1.40** | 0.0008 | 2.36 | 463.6 / 67.6 | No | `ORAL_VIABLE` |
| **Cetirizine (10 mg PO)** | 2nd-Gen H1 | `HRH1` (0.0316) | 0.05600 | **1.77** | 0.0041 | 0.88 | 388.9 / 53.0 | No | `ORAL_VIABLE` |
| **Fexofenadine (180 mg PO)** | 2nd-Gen H1 | `HRH1` (0.0270) | 0.34475 | **12.77** | 0.0013 | 17.05 | 501.7 / 81.0 | No | `ORAL_VIABLE` |
| **Rupatadine (10 mg PO)** | 2nd-Gen H1 | `HRH1` (0.0040) | 0.00158 | **3.77** | 0.0004 | 8.22 | 416.0 / 29.0 | No | `ORAL_VIABLE` (+Deslorat.) |
| **Ketotifen (1 mg PO)** | H1+MC (Sed.) | `HRH1` (0.00015) | 0.00150 | **10.14** | 1.0502 | 477.38 | 309.4 / 20.3 | No | `ORAL_VIABLE` (`M3 occ 0.3%`) |
| **Famotidine (20 mg PO)** | H2 Adjunct | `HRH2` (0.0410) | 0.18204 | **4.44** | 4.6048 | 4.60 | 337.5 / 175.8 | No | `ORAL_VIABLE` |
| **Montelukast (10 mg PO)** | CysLT1 | `CYSLTR1` (0.0011) | 0.00657 | **5.75** | 0.0000 | 1,828.22 | 586.2 / 70.4 | No | `ORAL_VIABLE` |
| **Doxepin (25 mg PO)** | TCA (`M3+`) | `HRH1` (0.0002) | 0.00744 | **41.80** | **1.0619** | 521.67 | 279.4 / 12.5 | No | `ORAL_VIABLE` (`M3 occ 33%`) |
| **Diphenhydramine (50 mg)** | 1st-Gen (`M3+`) | `HRH1` (0.0174) | 0.04644 | **2.67** | 0.0317 | 3.21 | 255.4 / 12.5 | No | `ORAL_VIABLE` (`M3 occ 25%`) |
| **L-Menthol (1% Top)** | Topical OTC | `TRPM8` (35.0500) | 0.04500 | 0.0013 | **0.4478** | **1.71** | 156.3 / 20.2 | No | `TOPICAL_BORDERLINE` (`349×` aq) |
| **Capsaicin (0.075% Top)** | Dual-Edge | `TRPV1` (1.1050) | 0.00080 | 0.0007 | **0.1828** | **2.40** | 305.4 / 58.6 | No | `TOPICAL_BORDERLINE` (`252×` aq) |
| **Pramoxine (1% Top)** | Topical OTC | `SCN9A_Nav` (10.0000) | 0.00000 | 0.0000 | 0.0003 | 0.01 | 293.4 / 30.9 | No | Epidermal nerve target |
| **Vit D3 → Calcitriol** | Prodrug | `VDR` (0.0013) | 0.00000 | 0.0003 | **0.2785** | 1.17 | 416.6 / 60.7 | No | Intracrine `CYP27B1` / Topical |
| **Paeonol** | Herbal | `MRGPRX2` (50.0000) | 0.63000 | 0.0126 | **0.1241** | 0.41 | 166.2 / 46.5 | No | Sole Aq Top. Hypoth. |
| **Osthole** | Herbal | `MRGPRX2` (72.0000) | 0.03000 | 0.0004 | 0.0036 | 0.16 | 244.3 / 39.4 | No | `DUAL_ROUTE_BARRIER` (aq) |
| **Imperatorin** | Herbal | `MRGPRX2` (15.0000) | 0.01500 | 0.0010 | 0.0073 | 0.64 | 270.3 / 52.6 | No | `DUAL_ROUTE` (**Phototox disq.**) |
| **Quercetin (500 mg)** | Phytochem. | `MRGPRX2` (45.5000) | 0.00040 | **0.0000** | **0.0001** | 0.00 | 302.2 / 131.4 | **YES** | `DUAL_ROUTE_BARRIER` |
| **Luteolin (100 mg)** | Phytochem. | `MRGPRX2` (12.5000) | 0.00060 | **0.0000** | **0.0009** | 0.00 | 286.2 / 111.1 | **YES** | `DUAL_ROUTE_BARRIER` |
| **EGCG (400 mg)** | Phytochem. | `MRGPRX2` (30.0000) | 0.09750 | **0.0032** | **0.0000** | 0.01 | 458.4 / 197.4 | **YES** | `DUAL_ROUTE_BARRIER` |
| **Curcumin (2,400 mg)** | Phytochem. | `MRGPRX2` (10.0000) | 0.00010 | **0.0000** | **0.0011** | 0.01 | 368.4 / 93.1 | No* | `DUAL_ROUTE_BARRIER` (*IMP) |
| **Cromolyn (200 mg)** | Neg PK Ctrl | `MRGPRX2` (50.0000) | 0.00665 | **0.0001** | **0.0000** | 0.00 | 468.4 / 173.7 | No | `DUAL_ROUTE_BARRIER` |

---

### 3.3 The Silent Aggravator Atlas and Complete 909-Case FAERS Duplicate-Chain Forensics

Auditing **33 everyday medications across 21,054,159 live openFDA FAERS reports** (**Figure 4**, **Table 3**) revealed two mechanistically interpretable pharmacovigilance patterns—and a landmark cautionary lesson in multi-manufacturer duplicate-chain confounding:

1. **Non-Confounded `MRGPRX2` Agonists & COX-1 Primers Enrich Urticaria Reports:** Excluding H1 antihistamines (indication-confounded reverse causality: `bilastine 44.22×`, `cetirizine 7.05×`, `diphenhydramine 5.24×`), non-confounded `MRGPRX2` activators and COX-1/bradykinin primers (`n = 14`) exhibited significantly higher FAERS Urticaria ROR than strict non-topiramate negative controls (`n = 7`; **median `1.85×` vs. `1.01×`, two-sided Mann–Whitney `p = 0.0042`**; including topiramate `n = 8`: `1.85×` vs. `1.08×`, `p = 0.0128`). Top aggravators included **codeine** (`3.91×`, 95% CI `3.77–4.05`), **naproxen** (`3.71×`), **moxifloxacin** (`3.16×`), **ibuprofen** (`3.04×`), **rocuronium** (`2.99×`), **icatibant** (`2.60×`), **ciprofloxacin** (`1.87×`), and **atracurium** (`1.83×`), versus clean controls (`metformin 1.01×`, `oxybutynin 0.92×`, `solifenacin 0.94×`, `scopolamine 0.89×`).
2. **Union-Find Duplicate Forensics Exposes Three Massive Multi-Manufacturer Duplicate Chains (`909 → 713` Clusters):** Exhaustive case-level clustering of all `909/909` live FAERS Hypohidrosis/Anhidrosis reports (including single-drug same-country/same-year multi-reaction duplicate pairs) exposed severe multi-manufacturer artifacts that break both crude disproportionality and naive reaction-tuple deduplication:
   - **The 10-Manufacturer *Phillips 2014* Literature Overdose Chain (`PMID:24798647`):** Ten distinct generic manufacturers (`Alvogen`, `Cipla`, `Sanofi`, `Perrigo`, `Sandoz`, `Ranbaxy`, `P&G`, `BD`, `Jubilant Cadista`, `Torrent`) independently reported the *same single 13-year-old, 59 kg US female multi-drug suicide attempt* (`diphenhydramine + naproxen + acetaminophen + bupropion + citalopram`) [24]. Because each manufacturer coded slightly different subsets of 20+ MedDRA terms, naive top-4 reaction slicing failed to merge them—falsely inflating **`diphenhydramine`** (`26` crude → `3` unique PS patients, **all 3 acute poisonings/suicides, `0` therapeutic!**), **`naproxen`** (`15` crude → `2` PS, only `1` therapeutic), and **`acetaminophen`** (`33` crude → `1` OD PS, `0` therapeutic).
   - **The 24-Report `Metformin` Duplicate Chain:** A single 22-year-old US female acute intoxication (`Anhidrosis + Delirium + QT prolonged`, co-listing `metformin`, `ibuprofen`, and `meloxicam`) accounted for 24 duplicate reports in the connected component, collapsing **`metformin`** from `46` crude reports to **`1` overdose PS patient (`0` therapeutic)**.
   - **The 6-Report `Fexofenadine/Montelukast` Concomitant Chain:** `13/14` crude **`fexofenadine`** reports were concomitant bystanders or duplicate follow-ups (led by a 6-report UK 66 kg female cluster), collapsing `fexofenadine` (`crude a = 14`) to **`1` unique PS patient**. Exact word-boundary matching also eliminated `DESLORATADINE → LORATADINE` and `CISATRACURIUM → ATRACURIUM` substring leaks.
3. **Replicated Therapeutic Sweat Suppression on Pure M3 Antimuscarinics (`21.9×` / `18.8×`) vs. Honest Null Result on 1st-Gen Sedating H1s in FAERS:**
   - **Pure M3 Antimuscarinics (`oxybutynin`, `solifenacin`, `scopolamine`) vs. 2nd-Gen H1s (Therapeutic-Only):** Survive every denominator, single-drug deduplication, and specificity stress test—**`OR = 21.92×`** under all-role denominators (`11 / 58,815` [`18.70 / 100k`] vs. `3 / 351,575` [`0.85 / 100k`], **two-sided Fisher `p = 1.25 × 10⁻⁷`**) and **`OR = 18.84×`** under empirical role-matched Primary-Suspect denominators (`11 / 27,473` [`40.04 / 100k`] vs. `3 / 141,135` [`2.13 / 100k`], **`p = 4.81 × 10⁻⁷`**), alongside eccrine carbonic anhydrase positive control **topiramate** (`113` therapeutic PS cases, `110.50 / 100k`). Crucially, the opposite-sign **`Hyperhidrosis`** median for pure M3 blockers drops to **`1.17×`** (`oxybutynin 0.97×`, `solifenacin 1.17×`, `scopolamine 1.87×`) versus 2nd-gen H1s (`1.96×`), cleanly separated from `amitriptyline` (`4.40×`, a known paradoxical TCA diaphoresis inducer).
   - **1st-Gen Sedating H1/TCA vs. 2nd-Gen H1s (Honest Null Result):** After collapsing the 10-manufacturer *Phillips 2014* chain, **no FAERS hypohidrosis excess exists for 1st-generation H1s**: all-context **`OR = 1.62×`** (`6 / 434,717` [`1.38 / 100k`] vs. `3 / 351,575` [`0.85 / 100k`], two-sided Fisher `p = 0.740`); therapeutic-only **`OR = 0.27×`** (`1 / 434,717` [`0.23 / 100k`], `p = 0.331`; role-matched PS denom **`OR = 0.29×`**, `p = 0.347`); and **diphenhydramine therapeutic-only `0 / 209,265` (`OR = 0.00`, `p = 0.298`)**. Furthermore, non-anticholinergic fluoroquinolones (`ciprofloxacin`: `5` therapeutic PS cases, `4.62 / 100k`, reflecting peripheral/autonomic neuropathy rather than `CHRM3` blockade) and `cetirizine` `Dry mouth ROR = 5.48×` illustrate spontaneous-reporting noise. Consequently, avoiding sedating 1st-generation H1s (`diphenhydramine`, `doxepin`) in hypohidrotic CholU rests on **direct live ChEMBL `CHRM3 Ki` (`4–137 nM`, `25–33%` clinical receptor occupancy) and CNS sedation**—not on a therapeutic-dose FAERS hypohidrosis signal.

![Figure 4 — Silent Aggravators and FAERS Forensics](figures/fig04_silent_aggravators_and_sedating_paradox.png)

**Figure 4. Silent Aggravator Atlas and exhaustive 909-case FAERS Hypohidrosis duplicate-chain forensics.** **(A)** Non-confounded FAERS Urticaria ROR forest plot (`95% CI`) comparing `MRGPRX2` agonists and COX-1/bradykinin primers against strict non-topiramate controls (`two-sided p = 0.0042`). **(B)** Union-Find cluster-deduplicated Primary-Suspect hypohidrosis rates (`909 → 713` clusters) stratified by therapeutic-only (solid) vs. acute overdose/suicide (hatched), proving `21.9×` therapeutic enrichment for pure M3 antimuscarinics (`p = 1.25 × 10⁻⁷`) while overturning diphenhydramine (`0` therapeutic, `3` overdose after collapsing the 10-manufacturer *Phillips 2014* chain) and 1st-gen H1s to null (`p = 0.33–0.74`).

**Table 3. Live openFDA FAERS Disproportionality, 909-Case Union-Find Hypohidrosis Forensics, Role-Matched `p_PS`, and ChEMBL `CHRM3 Ki` (Module 03).**

| Drug | Group | FAERS `N` (`p_PS`) | Urticaria ROR | Crude Hypo (`a`) | Dedup PS Ther / OD (`th/100k`) | Dry Mouth ROR | Hyperhid. ROR | ChEMBL `CHRM3 Ki` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Codeine** | MRGPRX2 Activator | 101,989 (0.52) | **3.91×** | 2* | 0 / 0 (0.00) | 5.50× | 3.77× | — |
| **Moxifloxacin** | MRGPRX2 Activator | 23,128 (0.59) | **3.16×** | 1* | 1 / 0 (4.32) | 3.13× | 5.12× | — |
| **Rocuronium** | MRGPRX2 Activator | 12,554 (0.59) | **2.99×** | 0* | 0 / 0 (0.00) | 0.17× | 1.03× | — |
| **Icatibant** | MRGPRX2 Activator | 9,208 (0.78) | **2.60×** | 0* | 0 / 0 (0.00) | 0.36× | 0.66× | — |
| **Ciprofloxacin** | MRGPRX2 Activator | 108,242 (0.31) | **1.87×** | 7 | 5 / 1 (4.62) | 1.48× | 1.85× | — |
| **Naproxen** | COX-1 Primer | 173,479 (0.28) | **3.71×** | 15 | 1 / 1 (0.58)§ | 4.93× | 2.51× | — |
| **Ibuprofen** | COX-1 Primer | 302,632 (0.53) | **3.04×** | 31 | 3 / 1 (0.99) | 2.42× | 1.90× | — |
| **Topiramate** | Eccrine CA Pos. Ctrl | 102,264 (0.43) | 1.91× | 150 | **113 / 2 (110.50)** | 4.38× | 2.14× | — |
| **Solifenacin** | Pure M3 Pos. Ctrl | 8,918 (0.18) | 0.94× | 5 | **2 / 0 (22.43)** | 6.97× | 1.17× | **13.2 nM** |
| **Oxybutynin** | Pure M3 Pos. Ctrl | 41,192 (0.54) | 0.92× | 17 | **9 / 2 (21.85)** | 6.60× | 0.97× | **1.04 nM** |
| **Scopolamine** | Pure M3 Pos. Ctrl | 8,705 (0.44) | 0.89× | 1* | 0 / 1 (0.00) | 7.91× | 1.87× | **6.5 nM** |
| **Amitriptyline** | TCA M3 Pos. Ctrl | 95,517 (0.29) | 1.15× | 16 | 2 / 2 (2.09) | 2.88× | 4.40× | **5.4 nM** |
| **Doxepin** | 1st-Gen / TCA | 16,920 (0.38) | 3.81×† | 1* | 0 / 1 (0.00) | 3.12× | 1.93× | **15.0 nM** |
| **Diphenhydramine** | 1st-Gen H1 | 209,265 (0.28) | 5.24×† | 26 | **0 / 3 (0.00)§** | 2.45× | 2.57× | **137.0 nM** |
| **Ketotifen** | H1 + MC (Sed.) | 8,768 (0.73) | 4.21×† | 0* | 0 / 0 (0.00) | 0.95× | 0.52× | **468.0 nM** |
| **Cetirizine** | 2nd-Gen H1 | 184,885 (0.43) | 7.05×† | 10 | 2 / 0 (1.08) | 5.48× | 2.41× | — (>10 µM) |
| **Fexofenadine** | 2nd-Gen H1 | 44,394 (0.36) | 3.33×† | 14‡ | 1 / 0 (2.25)‡ | 2.32× | 1.51× | — (>10 µM) |
| **Loratadine** | 2nd-Gen H1 | 118,247 (0.38) | 2.48×† | 6 | 0 / 0 (0.00) | 2.50× | 1.49× | — (>10 µM) |
| **Bilastine** | 2nd-Gen H1 | 4,049 (0.10) | 44.22×† | 0* | 0 / 0 (0.00) | 1.60× | 2.57× | — (>10 µM) |
| **Metformin** | Negative Control | 469,194 (0.27) | 1.01× | 46 | 0 / 1 (0.00) | 1.60× | 1.73× | — |
| **Acetaminophen** | Non-NSAID Ctrl | 811,565 (0.33) | 1.77× | 33 | 0 / 1 (0.00)§ | 2.29× | 1.73× | — |

*Note: Asterisk (`*`) indicates sparse cell (`a < 3`); `†` reverse-causality confounding by urticaria indication; `‡` 13/14 crude fexofenadine reports are concomitant bystander/duplicate chains collapsing to 1 patient; `§` affected by the 10-manufacturer Phillips-2014 suicide-attempt duplicate chain (`PMID:24798647`). Every numeric cell matches `data/processed/silent_aggravators_faers.json` identically.*

---

### 3.4 Calibrated 4-Target GPU `Boltz-2 v2.2.1` (`--use_potentials`) Structural Audit

All **84 receptor–ligand complexes** across `MRGPRX2` (`n=29`), `CHRM3_dICL3` (`n=26`), `HRH1_dICL3` (`n=17`), and `TRPM8_TM` (`n=12`) yielded **84/84 archived `.cif` structures (`5.01 MB`)**, **0/84 heavy-atom steric clashes (`< 2.0 Å`)**, and **0/84 `GSGS` linker artifacts (`< 5.0 Å`)** (**Figure 5**, **Table 4**). Two validated strengths and three brutally honest AI failure modes emerged:

1. **95.8% (`23/24`) 3D Stereochemistry Preservation & Strained-Bridge Failure Detection:** Direct coordinate-level RDKit `FindPotentialStereo` auditing verified exact preservation of all specified `R/S` and `E/Z` stereocenters in **`23/24 (95.8%)`** stereospecific complexes (separately classifying unspecified chiral racemates/E-Z mixtures such as `cetirizine`, `fexofenadine`, `doxepin`, `oxybutynin`, and `icilin` as `UNSPECIFIED_RACEMATE_OR_EZ_MIXTURE`). The **sole covalent/stereochemical failure (`1/24`)** occurred on `CHRM3_dICL3__scopolamine`, where diffusion crushed the strained fused epoxide–tropane cage (compressed covalent bonds `C43–C39 = 1.32 Å` and `C34–N33 = 1.22 Å`, stretched epoxide `C40–C39 = 1.72 Å`, and spurious transannular contacts `C38–C42 = 1.67 Å`, `C43–C42 = 1.80 Å`, `N33–C39 = 1.89 Å`)—explaining its `-2.11` log-unit calibration error (`6.08` vs. ChEMBL `8.19`).
2. **Statistically Significant Active-Binder Calibration on Human GPCRs (`HRH1` & `CHRM3`):** Against live experimental ChEMBL `Ki` anchors, `Boltz-2` achieved **`HRH1_dICL3` Spearman `ρ = +0.809` (`p = 0.0026`, `n = 11`, Pearson `r = +0.859`, `MAE = 0.85`)** and **`CHRM3_dICL3` full `n = 10` `ρ = +0.624` (`p = 0.0537`, `MAE = 0.76`)**, improving to **`ρ = +0.767` (`p = 0.0159`, `MAE = 0.61`)** upon excluding geometry-distorted `scopolamine` (`n = 9`). On `HRH1_dICL3`, dietary phytochemicals (`quercetin P = 0.07`, `luteolin P = 0.11`, `paeonol P = 0.08`, `EGCG P = 0.26`) cleanly collapsed into non-binder probabilities.
3. **Honest AI Failure #1 — Monomeric `TRPM8_TM` Homotetramer Artifact & Underpowered Calibration (`n = 4, p = 0.200` n.s.):** Native human TRPM8 is a `4 × 1,104 aa` domain-swapped homotetramer requiring inter-subunit pore contacts, `PIP2`, and obligatory `Ca²⁺` (`D781/Q785/N799/D802`) for `icilin` gating. Folding an apo monomeric `aa 680–1020` truncation caused cryo-EM agonist **`WS-12` (`Acoltremon`) to miss the VSLD cooling pocket by `9.23 Å`**, docking onto the exposed N-terminal truncation stump (`Met859/Asn692/Ile696/Phe700`), while `eucalyptol` (`9.27 Å`), `imperatorin` (`8.97 Å`), and `paeonol` (`17.37 Å`) also docked outside the VSLD cleft. Its `n = 4` correlation (`ρ = +0.800, p = 0.200`, non-significant) pools three agonists with one antagonist (`capsaicin`), and non-coolants `quercetin` (`P = 0.51`) and `luteolin` (`P = 0.48`) outscored all three agonists (`icilin P = 0.30`, `WS-12 P = 0.36`, `L-menthol P = 0.22`) even though `icilin` (`2.46 Å`) and `L-menthol` (`3.54 Å`) reached the `Y745/R842/Y1005` cleft. Accordingly, `TRPM8_TM` is reported strictly as an **exploratory negative methodological control for monomeric channel truncation**, never as validated calibration.
4. **Honest AI Failure #2 — `MRGPRX2` Benchmark Inversion (`Metformin` Beats `EP262`) & Agonist/Antagonist Blindness:** On `MRGPRX2`, hydrophilic negative control **`metformin`** (`pIC50 = 6.35`, **`P = 0.484`**, Subpocket-1 `E164 = 2.58 Å`) outscored the clinical nanomolar antagonist **`EP262`** (`pIC50 = 6.12`, **`P = 0.170` [non-binder]**, Subpocket-1 `5.42 Å` away) on every metric! Meanwhile, dietary phytochemicals (`median 4.90`, `P = 0.09–0.34`) scored indistinguishably from clinical `MRGPRX2` drug *agonists* (`n = 6`, `median 4.88`) and glucuronide `baicalin` (`4.34`), proving static co-folding cannot reliably rank `MRGPRX2` antagonists or predict functional polarity.
5. **Honest AI Failure #3 — `CHRM3` Off-Target Regression-to-the-Mean:** While potent 1st-gen/TCA blockers topped `CHRM3_dICL3` (`7.00–7.95`, `P = 0.82–0.97`), Boltz-2 systematically over-scored experimentally inactive (`>10 µM`) 2nd-gen H1s (`loratadine 6.78`, `fexofenadine 6.76`, `rupatadine 6.55`; pooled 1st-gen vs. 2nd-gen median `7.00` vs. `6.55`, two-sided `p = 0.149`; inverted raw `Δ(HRH1−CHRM3)` `+0.39` vs. `+1.16`), proving standalone AI affinity heads cannot replace live ChEMBL `Ki` for off-target safety triage.

![Figure 5 — Boltz-2 4-Target Structural Audit](figures/fig05_boltz2_4target_structural_triangulation.png)

**Figure 5. Calibrated 4-target GPU `Boltz-2 v2.2.1` (`--use_potentials`) structural audit across 84 complexes.** **(A)** Empirical live ChEMBL calibration on `HRH1_dICL3` (`n=11, ρ=+0.81, p=0.0026`) and `CHRM3_dICL3` (`n=10, ρ=+0.62`; QC-verified `n=9, ρ=+0.77, p=0.016`), plus exploratory monomeric `TRPM8_TM` (`n=4, p=0.20 n.s.`, highlighting `WS-12` `9.23 Å` off-pocket miss). **(B)** `HRH1` vs. `CHRM3` plane exposing off-target regression-to-mean on inactive 2nd-gen H1s. **(C)** 4-target `pIC50` and binding probability (`P`) matrix (`23/24 = 95.8%` stereochemistry preserved; `84/84` clash-free; exposing `EP262 P=0.17` miss vs. `Metformin P=0.48` on `MRGPRX2`).

**Table 4. Calibrated 4-Target `Boltz-2 v2.2.1` (`--use_potentials`) Empirical Calibration & Structural QA Gate (Module 04).**

| Receptor Construct (UniProt) | Complexes (`n`) | Live ChEMBL Anchors | Spearman `ρ` (`p`) | MAE (log units) | Clashes `<2.0 Å` | Key Structural Audit Finding |
|---|---:|---:|---|---:|---:|---|
| **`HRH1_dICL3`** (`P35367`) | 17 | 11 | **+0.809** (`0.0026`) | 0.85 | 0/17 | Validated rank calibration (`r=+0.86`); phytochemicals non-binders (`P ≤ 0.26`) |
| **`CHRM3_dICL3`** (`P20309`, all) | 26 | 10 | +0.624 (`0.0537`) | 0.76 | 0/26 | Strained epoxide–tropane collapse on `scopolamine` (`-2.11` error) |
| **`CHRM3_dICL3`** (QC-verified) | 25 | 9 | **+0.767** (`0.0159`) | 0.61 | 0/25 | Validated active ranking; over-scores inactive 2nd-gen H1s (`5.65–6.78`) |
| **`TRPM8_TM`** (`Q7Z2W7`, monomer) | 12 | 4 | +0.800 (`0.200` n.s.) | 0.62 | 0/12 | **Exploratory monomer limit:** lacks `Ca²⁺`/`PIP2`/tetramer; `WS-12` `9.23 Å` off-pocket |
| **`MRGPRX2`** (`Q96LB1`) | 29 | 2 | — | — | 0/29 | **Benchmark failure:** `Metformin` (`6.35, P=0.48`) beats `EP262` (`6.12, P=0.17, 5.42 Å`) |

---

### 3.5 Integrated Research Classification Across All 41 Accessible Interventions

Triangulating Modules 01–04 assigns all 41 interventions into an auditable, strictly non-prescriptive research hierarchy (**Figure 6**):

1. **Tier 1 — Verified Oral PK + Strong Clinical Evidence (Sweat-Sparing):** Second-generation H1 antihistamines (`cetirizine` with direct Tier 2 CholU double-blind crossover RCTs; `bilastine`, `fexofenadine`, `rupatadine` with Tier 1 CSU RCTs and guideline CholU extrapolation) combine confirmed unbound oral exposure (`OEM_oral 1.40–12.77`) with sweat-sparing `CHRM3` profiles (`>10 µM`).
2. **Tier 2 — Human CSU Evidence / Adjuncts With Caveats (Zero or Limited CholU RCTs):** **Vitamin D3** (`70` CSU papers, `7` RCT/MA, `4` adjudicated CT.gov; intracrine `CYP27B1` conversion), **Famotidine** (`OEM_oral = 4.44`, limited CSU add-on evidence), **Probiotics** (`2` CSU RCT/MA), **Low-Pseudoallergen Diet** (`23` CSU papers, `PMID:19796222`), and **Low-Histamine Diet** (subset-only, low-certainty SRs) all lack CholU RCTs. **Ketotifen** (`OEM_oral = 10.14`, direct CholU `PMID:3905713` + CSU `PMID:2650586` RCTs, negligible `0.3%` clinical `CHRM3` occupancy, `0` FAERS hypohidrosis) and **Montelukast** (`OEM_oral = 5.75`, Tier 1 CSU RCTs, FDA neuropsychiatric boxed warning) sit in Tier 2 with explicit CNS/safety caveats.
3. **Tier 3 — Observational CholU Protocol & Topical/Physical Bypass:** **Controlled Sweat Therapy / Desensitization** (`19` CholU papers, `0` RCTs, `0` adjudicated CT.gov trials; separating behavioral hypohidrotic sweating from specialist autologous-sweat desensitization `PMID:21364312`), **`L-Menthol`** (`1%` OTC, `349×` aq / `1,328×` hydroalcoholic dermal gain), **Physical Local Cooling** (non-chemical), **`Capsaicin`** (topical TRPV1 desensitization vs. oral flare trigger), **`Pramoxine`** (superficial epidermal Nav target), and **Keratolytic Barrier Care** (urea/salicylic acid targeting acrosyringeal plugging).
4. **Tier 4 — Oral Guillotined, Preclinical Aqueous Topical Hypothesis Only / Insufficient Data:** Only **`paeonol`** (`MW 166.2 Da`, `OEM_oral = 0.0126`, `OEM_top,aq = 0.124`, non-PAINS, `0` human trials) reaches borderline passive aqueous dermal equilibrium among all 14 botanicals; `vitamin C` (`PMID:8623000` [41]), `omega-3`, and `magnesium/L-theanine/zinc` lack replicated CSU or CholU RCTs.
5. **Tier 5 — Dual-Route Guillotined Myths & Negative PK Benchmark:** **`13/14` dietary phytochemicals/herbals** (`quercetin`, `luteolin`, `apigenin`, `kaempferol`, `EGCG`, `curcumin`, `resveratrol`, `paeoniflorin`, `rosmarinic acid`, `shikonin`, `baicalein`, `osthole`, and **phototoxicity-disqualified `imperatorin`**) plus oral **`cromolyn`** fail both oral and passive aqueous topical delivery with zero human urticaria RCTs.
6. **Caution — High Clinical `CHRM3` Occupancy & CNS Sedation (`Diphenhydramine`, `Doxepin`):** Potent `HRH1` blockade (`OEM_oral = 2.67–41.80`) coupled with `25–33%` clinical `CHRM3` occupancy (`Ki = 15–137 nM`) and CNS sedation—mechanistically counter-productive in hypohidrotic CholU despite null therapeutic-dose FAERS hypohidrosis counts.

![Figure 6 — Master Research Matrix](figures/fig06_master_accessible_research_matrix.png)

**Figure 6. Master multi-modal research evidence matrix across all 41 accessible urticaria interventions.** Strictly research/educational taxonomy combining live PubMed/adjudicated CT.gov evidence, unified oral and Cleek–Bunge/Higuchi aqueous topical margins, clinical `CHRM3` occupancy, and safety/scope flags.

---

## 4. Discussion and Limitations

Applying transparent translational pharmacology across four independent data modalities—adjudicated clinical-trial registries, unified `Ki`-priority oral and thermodynamic dermal PK, connected-component FAERS duplicate forensics, and stereochemically audited structure prediction—sharply partitions accessible urticaria interventions while exposing real methodological failure modes in both pharmacovigilance and AI structure prediction.

Six explicit limitations bound every conclusion:
1. **Static Peak-PK & Indirect Gut/Intracrine Mechanisms:** `OEM_oral` evaluates peak unbound systemic exposure (`Cmax,u`), omitting trough (`Cmin`) coverage, colonic-lumen microbiome signaling (e.g., luminal butyrate `10–20 mM` vs. peripheral `1–10 µM` [25]), or enzymatic prohormone activation (`Vitamin D3` intracrine `CYP27B1`). Even under conjugated-total ceilings (`OEM_oral_conj_ceil`), oral flavones remain orders of magnitude below micromolar mast-cell `IC50`s.
2. **Transdermal Biophysics Approximations:** Cleek–Bunge + Delaney ESOL (`S_aq`) models passive steady-state dermal clearance (`CL_cap = 1.08 cm/h`) in intact skin at `pH 5.5` without active penetration enhancers, follicular shunting, disrupted stratum corneum, or superficial epidermal targeting (explaining why FDA-approved OTC 1% `pramoxine` acts on intraepidermal nerves despite low deep-dermal `OEM_top,aq`). Furthermore, because Delaney ESOL lacks a crystal-lattice melting-point term and Kasting's polar shunt (`1.5×10⁻⁴ / sqrt(MW)`) is TPSA-independent, the model overpredicts aqueous solubility and passive flux for high-melting crystalline polar drugs such as `famotidine` (`OEM_top,aq = 4.60`). Dermal interstitial albumin sensitivity (`~50%` plasma albumin) increases `OEM_top,aq` by `~1.5–1.9×` without changing any class-level barrier conclusion (`13/14` phytochemicals remain `< 0.04` even using `fu_dermis_interstitial`).
3. **English-Indexed Monomer Literature Scope:** PubMed queries on `"cholinergic urticaria"[tiab]` and monomeric phytochemical names may undercount non-English multi-herb clinical trials (e.g., Chinese Total Glucosides of Paeony cohorts) and CIndU umbrella trials not tagging `"cholinergic urticaria"` in title/abstract.
4. **Spontaneous FAERS Reporting Limits:** FAERS cannot establish incidence or causality; empirical `p_PS` sampling (`n <= 200/drug`) mitigates but does not eliminate reporting heterogeneity, polypharmacy co-medication, or rare-event sparsity (`N = 909` total Hypohidrosis/Anhidrosis reports in 21.05M records). Non-muscarinic autonomic neuropathies (e.g., fluoroquinolones) also generate hypohidrosis reports.
5. **Monomeric `TRPM8_TM` Truncation & Static AI Limits:** `TRPM8_TM` omits native homotetramer inter-subunit architecture, `PIP2`, and obligatory `Ca²⁺`, causing `WS-12` off-pocket docking (`9.23 Å`). `Boltz-2` static affinity fails to rank `MRGPRX2` `EP262` above `metformin`, cannot separate agonists from antagonists, and suffers off-target regression-to-mean on inactive GPCR decoys.
6. **Non-Clinical Research Scope:** This work is computational research and open-science evidence auditing only—never clinical advice, diagnosis, or prescribing guidance.

---

## 5. Data & Code Availability

All scripts (`scripts/01`–`08`), raw verified PubMed JSON (`164` PMIDs), processed CSV/JSON tables, all **84 archived Boltz-2 `.cif` structures** (`data/structures/boltz2_accessible_cifs.tar.gz`, `5.01 MB`), cryptographic checksums (`SHA256SUMS.txt`), automated pytest regression and manuscript-table parity suite (`tests/test_accessible_audit.py`), and the interactive 6-tab Web Atlas (`docs/urticaria-accessible-audit/`) are publicly released under the MIT License at https://github.com/estevecastells/science/tree/main/10-urticaria-accessible-interventions-audit.

---

## References

1. Fukunaga A, Oda Y, Imamura S, Mizuno M, Washio K, Nishigori C. Cholinergic Urticaria: Subtype Classification and Clinical Approach. *Am J Clin Dermatol*. 2023;24(1):41–54. `PMID:36107396`.
2. Tokura Y. New Etiology of Cholinergic Urticaria. *Curr Probl Dermatol*. 2016;51:94–100. `PMID:27584968`.
3. Zuberbier T, Abdul Latiff AH, Abuzakouk M, et al. The international EAACI/GA²LEN/EuroGuiDerm/APAAACI guideline for the definition, classification, diagnosis, and management of urticaria. *Allergy*. 2022;77(3):734–766. `PMID:34536239`.
4. Giménez-Arnau AM, Metz M, Saini SS, et al. Remibrutinib in chronic spontaneous urticaria: 52-week results from two phase 3 studies. *J Allergy Clin Immunol*. 2026;157(1). `PMID:41115533`.
5. Casale TB, Maurer M, Saini SS, et al. Dupilumab in Patients With Chronic Spontaneous Urticaria: Phase 3 LIBERTY-CSU CUPID Randomized Clinical Trials. *JAMA Dermatol*. 2026. `PMID:41706458`.
6. Kimata M, Shichijo M, Miura T, Serizawa I, Inagaki N, Nagai H. Effects of luteolin, quercetin and baicalein on immunoglobulin E-mediated mediator release from human cultured mast cells. *Clin Exp Allergy*. 2000;30(4):501–508. `PMID:10718847`.
7. Callahan BN, Kammala AK, Syed M, Yang C, Occhiuto CJ, Nellutla R, Subramanian H. Osthole, a Natural Plant Derivative Inhibits MRGPRX2 Induced Mast Cell Responses. *Front Immunol*. 2020;11:703. `PMID:32391014`.
8. Hollman PC, van Trijp JM, Buysman MN, et al. Relative bioavailability of the antioxidant flavonoid quercetin from various foods in man. *FEBS Lett*. 1997;418(1–2):152–156. `PMID:9414116`.
9. Walle T, Hsieh F, DeLegge MH, Oatis JE Jr, Walle UK. High absorption but very low bioavailability of oral resveratrol in humans. *Drug Metab Dispos*. 2004;32(12):1377–1382. `PMID:15333514`.
10. Zhao C, et al. Quercetin Attenuates MRGPRX2-Mediated Mast Cell Degranulation via the MyD88/IKK/NF-κB and PI3K/AKT/Rac1/Cdc42 Pathway. *J Inflamm Res*. 2024. `PMID:39398230`.
11. Potts RO, Guy RH. Predicting skin permeability. *Pharm Res*. 1992;9(5):663–669. `PMID:1608900`.
12. Cleek RL, Bunge AL. A new method for estimating dermal absorption from chemical exposure. 1. General approach. *Pharm Res*. 1993;10(4):497–506. `PMID:8483831`.
13. Delaney JS. ESOL: estimating aqueous solubility directly from molecular structure. *J Chem Inf Comput Sci*. 2004;44(3):1000–1005. `PMID:15154768`.
14. McNeil BD, Pundir P, Meeker S, et al. Identification of a mast-cell-specific receptor crucial for pseudo-allergic drug reactions. *Nature*. 2015;519(7542):237–241. `PMID:25517090`.
15. Lansu K, Karpiak J, Liu J, et al. In silico design of novel probes for the atypical opioid receptor MRGPRX2. *Nat Chem Biol*. 2017;13(5):529–536. `PMID:28288109`.
16. Baell JB, Holloway GA. New substructure filters for removal of pan assay interference compounds (PAINS) from screening libraries and for their exclusion in bioassays. *J Med Chem*. 2010;53(7):2719–2740. `PMID:20131845`.
17. Rorie A, Goldner WS, Lyden E, Poole JA. Beneficial role for supplemental vitamin D3 treatment in chronic urticaria: a randomized study. *Ann Allergy Asthma Immunol*. 2014;112(4):376–382. `PMID:24507460`.
18. Rorie A, Poole JA. Vitamin D supplementation: a potential booster for urticaria therapy. *Expert Rev Clin Immunol*. 2014;10(10):1269–1271. `PMID:25155458`.
19. Hiragun T, Hide M. Sweat Allergy. *Curr Probl Dermatol*. 2016;51:101–108. `PMID:27584969`.
20. Kozaru T, Fukunaga A, Taguchi K, et al. Rapid desensitization with autologous sweat in cholinergic urticaria. *Allergol Int*. 2011;60(3):277–281. `PMID:21364312`.
21. Wang J, Zhang Y, Li C, et al. Baicalin induces Mrgprb2-dependent pseudo-allergy in mice. *Immunol Lett*. 2020;226:55–61. `PMID:32707128`.
22. Zhang L, et al. Identification of Natural Compounds Triggering MRGPRX2-Mediated Calcium Flux and Degranulation in RBL-2H3 Cells. *Cells*. 2026. `PMID:41677650`.
23. Thormann J, Laurberg G, Zachariae H. Oral sodium cromoglycate in chronic urticaria. *Allergy*. 1980;35(2):139–141. `PMID:6770707`.
24. Phillips MA, Acquisto NM, Gorodetsky RM, Wiegand TJ. Use of a physostigmine continuous infusion for the treatment of severe and recurrent antimuscarinic toxicity in a mixed drug overdose. *J Med Toxicol*. 2014;10(2):205–209. `PMID:24798647`.
25. Folkerts J, Redegeld F, Folkerts G, et al. Butyrate inhibits human mast cell activation via epigenetic regulation of FcεRI-mediated signaling. *Allergy*. 2020;75(8):1966–1978. `PMID:32112426`.
26. Zuberbier T, Münzberger C, Haustein U, et al. Double-blind crossover study of high-dose cetirizine in cholinergic urticaria. *Dermatology*. 1996;193(4):324–327. `PMID:8993958`.
27. Zuberbier T, Aberer W, Burtin B, Rihoux JP, Czarnetzki BM. Efficacy of cetirizine in cholinergic urticaria. *Acta Derm Venereol*. 1995;75(2):147–149. `PMID:7604646`.
28. Cap JP, Schwanitz HJ, Czarnetzki BM. Effect of ketotifen in urticaria factitia and urticaria cholinergica in a crossover double-blind trial. *Hautarzt*. 1985;36(9):509–511. `PMID:3905713`.
29. Kamide R, Niimura M, Ueda H, et al. Clinical evaluation of ketotifen for chronic urticaria: multicenter double-blind comparative study with clemastine. *Ann Allergy*. 1989;62(4):322–325. `PMID:2650586`.
30. Huston DP, Bressler RB, Kaliner M, Sowell LK, Holbrook MW. Prevention of mast-cell degranulation by ketotifen in patients with physical urticarias. *Ann Intern Med*. 1986;104(4):507–510. `PMID:2420246`.
31. Xue X, et al. Effect of Bilastine on Chronic Urticaria: A Systematic Review and Meta-Analysis. *Int Arch Allergy Immunol*. 2023. `PMID:36380619`.
32. Chen X, et al. Efficacy and safety of bilastine vs. levocetirizine for the treatment of chronic idiopathic urticaria. *Chin Med J*. 2024. `PMID:38557589`.
33. Mohamed AA, Hussein MS, Salah EM, et al. Efficacy and safety of active vitamin D supplementation in chronic spontaneous urticaria patients. *J Dermatolog Treat*. 2022;33(1):427–432. `PMID:32345077`.
34. Siddiqui A, et al. Chronic urticaria and vitamin D supplementations: a systematic review. *Eur J Med Res*. 2025. `PMID:40745339`.
35. Atefi N, Fallahpour M, Sharifi S, et al. Probiotic as an adjuvant therapy in chronic urticaria: a blinded randomized controlled clinical trial. *Eur Ann Allergy Clin Immunol*. 2022;54(3):123–130. `PMID:33939347`.
36. Liu CW, Cheng YC, Yu YT, Huang YC. Roles of gut-microbiota and probiotics in chronic urticaria: A systematic review and meta-analysis. *Australas J Dermatol*. 2022;63(2):e166–e170. `PMID:35103305`.
37. Magerl M, Pisarevskaja D, Scheufele R, Zuberbier T, Maurer M. Effects of a pseudoallergen-free diet on chronic spontaneous urticaria: a prospective trial. *Allergy*. 2010;65(1):78–83. `PMID:19796222`.
38. Yeung H, et al. Evidence on pseudoallergen-free diet for chronic urticaria. *J Am Acad Dermatol*. 2015;72(6). `PMID:25981032`.
39. Cornillier H, Giraudeau B, Samimi M, Munck S, Hacard F, Jonville-Bera AP, Machet L. Effect of Diet in Chronic Spontaneous Urticaria: A Systematic Review. *Acta Derm Venereol*. 2019;99(2):127–132. `PMID:30085322`.
40. Cooke Z, et al. Naturally Occurring Food Chemical Components and Extraintestinal and Gastrointestinal Symptoms. *Clin Exp Allergy*. 2024. `PMID:39236849`.
41. Levine M, Conry-Cantilena C, Wang Y, et al. Vitamin C pharmacokinetics in healthy volunteers: evidence for a recommended dietary allowance. *Proc Natl Acad Sci USA*. 1996;93(8):3704–3709. `PMID:8623000`.
