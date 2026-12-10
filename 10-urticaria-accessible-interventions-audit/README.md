# Investigation 10 — Accessible Interventions Audit in Cholinergic & Chronic Spontaneous Urticaria (`v2.0`)

**Open Science Preprint · Clinical Pharmacology · Quantitative Pharmacokinetics · openFDA FAERS Forensics · Calibrated 4-Target GPU `Boltz-2`**

> **Research & Educational Scope Only:** This repository contains reproducible computational research software and open biomedical data analyses. It is **not** clinical advice, diagnosis, or prescribing guidance.

---

## Core Scientific Question

Patients living with **Cholinergic Urticaria (CholU)** or **Chronic Spontaneous Urticaria (CSU)** face an overwhelming marketplace of non-pharmacological protocols, dietary regimes, micronutrients, "natural mast-cell stabilizer" supplements (`quercetin`, `luteolin`, `curcumin`, `EGCG`, `osthole`, `paeonol`), and OTC pharmacy agents—while specialist biologics and BTK inhibitors remain restricted to severe refractory cases.

Which accessible interventions actually survive **simultaneous four-modal scrutiny**:
1. **Live Human Clinical Evidence Pyramid (Module 01):** Live NCBI PubMed E-utilities + programmatically adjudicated ClinicalTrials.gov v2 across **41 interventions** (**164 unique live-verified PMIDs**), separating CSU vs. CholU vs. preclinical mast-cell bench volume and eliminating biologic/diagnostic false-positive trial matches.
2. **The Oral Bioavailability Guillotine & Cleek–Bunge/Higuchi Dermal Bypass (Module 02):** Unified binding **`Ki`-priority** live ChEMBL human receptor potencies across 9 targets + curated human unbound oral `Cmax,u` (`OEM_oral`) + Cleek–Bunge (1993) series skin permeability with `pH 5.5` Henderson–Hasselbalch ionization and Delaney ESOL (2004) Higuchi aqueous saturation (`CL_cap = 1.08 cm/h`) + interstitial albumin & cosolvent sensitivity bounds + RDKit PAINS alerts across **31 compounds**.
3. **The Silent Aggravator Atlas & Exhaustive 909-Case FAERS Forensics (Module 03):** Live **21,054,159 openFDA FAERS** reports across **33 drugs × 4 MedDRA endpoints** (`Urticaria`, `Hypohidrosis/Anhidrosis`, `Dry mouth`, `Hyperhidrosis` opposite-sign control), paired with exact `\bGENERIC\b` word-boundary matching, **Union-Find connected-component multi-manufacturer duplicate clustering (`909 → 713` unique patient clusters)**, therapeutic vs. acute overdose/suicide stratification, empirical drug-level `p_PS` denominators, and live ChEMBL `CHRM3 Ki`.
4. **Calibrated 4-Target GPU `Boltz-2 v2.2.1` (`--use_potentials`) Structural Triangulation (Module 04):** **84 complexes** across verified human `MRGPRX2` (`L247`/`Y279`), `CHRM3_dICL3`, `HRH1_dICL3`, and exploratory monomeric `TRPM8_TM` (100% archived `.cif` tarball + RDKit `FindPotentialStereo` 3D audit + empirical live ChEMBL `Ki` calibration + honest AI failure auditing).

---

## Headline Verified Findings (`v2.0` Post-Adversarial Review)

1. **The Phytochemical & CholU Translational Chasm (`Module 01`):** Across **14/14 dietary phytochemicals and herbal bioactives**, preclinical literature accumulated **431 mast-cell/`MRGPRX2` bench papers** (median `20`), yet **0 CholU RCTs, 0 CSU RCTs/meta-analyses, and 0 adjudicated ClinicalTrials.gov urticaria trials**. Across all 41 interventions, CSU evidence vastly outstrips CholU (**two-sided Wilcoxon `p = 1.06 × 10⁻⁵`**). Programmatic ClinicalTrials.gov adjudication confirmed **Controlled Sweat Therapy / Desensitization** has **`0` registered interventional CholU RCTs** (observational cohorts/case series only: `19` CholU PubMed papers, separating behavioral hypohidrotic sweating from specialist autologous-sweat desensitization `PMID:21364312`). **Vitamin D3** leads all micronutrients in CSU (`70` papers, `7` RCT/MA, `4` adjudicated CT.gov) via intracrine `CYP27B1` conversion, yet has **0 CholU-specific RCTs**. **Cetirizine** (`2` CholU RCTs) and **ketotifen** (`2` CSU RCTs incl. pre-1991 `PMID:2650586`; `1` CholU RCT `PMID:3905713`) hold direct CholU trial provenance.
2. **The Oral Bioavailability Guillotine (`Module 02`):** **0/14** dietary phytochemicals/herbals achieve `OEM_oral >= 0.1` (`median = 0.00014`, range `0.0000–0.0126`, `80×–50,000×` below experimental mast-cell `IC50`; **6/14** also trigger RDKit PAINS alerts). By contrast, **9/9** approved oral urticaria drugs achieve `OEM_oral >= 1.40` (`median = 4.44`, **`>32,291×` chasm**, **two-sided Mann–Whitney `p = 8.18 × 10⁻⁵`**; `rupatadine = 3.77` including live ChEMBL `desloratadine 0.400 nM` additive occupancy), while FDA-approved **cromolyn** validates the model as the negative PK benchmark (`OEM_oral = 0.0001`, `OEM_top,aq = 0.0000`). Pure unbound systemic **calcitriol** (`0.4 pM`, `OEM_oral = 0.0003`) explicitly separates oral cholecalciferol prodrug (`50 µg = 2,000 IU`, NOT Rx calcitriol `0.25–0.5 µg`) intracrine `CYP27B1` biology from polyphenols.
3. **Cleek–Bunge/Higuchi Thermodynamic Dermal Bypass (`Module 02`):** Imposing viable-epidermis resistance (`Kp,ve = 2.6/sqrt(MW)`), `pH 5.5` ionization, and Delaney ESOL aqueous saturation (`a_v <= 1`) keeps high-`cLogP`/zwitterionic oral drugs oral-only (`montelukast 0.0000`, `EP262 0.0110`, `bilastine 0.0008`, `cetirizine 0.0041`) while rescuing **`L-menthol`** (`TRPM8 35.05 µM`: **`349×`** aqueous gain to `0.45`, interstitial `0.69`, hydroalcoholic gel **`1.71` [`1,328×`]**), **`capsaicin`** (`TRPV1 Ki = 1.105 µM`: `0.18` aq / `2.40` enh), **`doxepin`** (`1.06` aq), and **`calcitriol`** (`0.28` aq). Only **`1/14` herbals (`paeonol`, `OEM_top,aq = 0.124`)** reaches `>= 0.1` under aqueous equilibrium (`13/14` fail both routes; `imperatorin` phototoxicity-disqualified). Clinical `CHRM3` occupancy cleanly separates **`doxepin` (`33%` occ, `Ki 15 nM`)** and **`diphenhydramine` (`25%` occ, `Ki 137 nM`)** from **`ketotifen` (`0.3%` occ, `Ki 468 nM`)**.
4. **Silent Aggravators & Complete 909-Case FAERS Duplicate-Chain Forensics (`Module 03`):**
   - Non-confounded **`MRGPRX2` activators** (`codeine 3.91×`, `moxifloxacin 3.16×`, `rocuronium 2.99×`, `icatibant 2.60×`, `ciprofloxacin 1.87×`) and **`COX-1` primers** (`naproxen 3.71×`, `ibuprofen 3.04×`) enrich FAERS Urticaria vs. strict non-topiramate controls (`median 1.85× vs. 1.01×`, **two-sided Mann–Whitney `p = 0.0042`**).
   - Union-Find connected-component clustering of all **909/909 live FAERS Hypohidrosis/Anhidrosis reports (`909 → 713` unique patient clusters)** exposed three massive multi-manufacturer duplicate chains—including a **10-manufacturer *Phillips 2014* (`PMID:24798647`) multi-drug suicide chain** (`diphenhydramine`/`naproxen`/`acetaminophen`), a **24-report `metformin` intoxication chain**, and a **6-report `fexofenadine` concomitant chain**.
   - **Pure M3 Antimuscarinics (`oxybutynin`/`solifenacin`/`scopolamine`) vs. 2nd-Gen H1s (Therapeutic-Only)** survive every check: **`OR = 21.92×`** (`18.70` vs `0.85/100k`, **two-sided Fisher `p = 1.25 × 10⁻⁷`**) and **role-matched PS denominator `OR = 18.84×`** (`40.04` vs `2.13/100k`, **`p = 4.81 × 10⁻⁷`**), with low opposite-sign `Hyperhidrosis` (`1.17×` vs `1.96×`). By contrast, after collapsing the 10-manufacturer *Phillips 2014* chain, **1st-gen sedating H1s vs. 2nd-gen H1s overturn to an honest FAERS null** (all-context `OR = 1.62×, p = 0.740`; therapeutic-only `OR = 0.27×, p = 0.331`; **`diphenhydramine` therapeutic = `0/209,265`, `OR = 0.00`**), proving that avoiding sedating H1s in hypohidrotic CholU rests on direct experimental `CHRM3 Ki` (`25–33%` occupancy) and CNS sedation rather than therapeutic-dose FAERS counts.
5. **Calibrated 4-Target GPU `Boltz-2 v2.2.1` (`--use_potentials`) Structural Audit (`Module 04`):** Across all **84/84 archived `.cif` complexes (`5.01 MB`, `0/84` clashes, `0/84` linker artifacts)**, RDKit `FindPotentialStereo` confirmed **`23/24 (95.8%)`** stereocenter preservation (sole failure: strained epoxide–tropane cage collapse on `scopolamine`). Live ChEMBL calibration validated **`HRH1_dICL3` (`n=11, ρ = +0.809, p = 0.0026, MAE = 0.85`)** and **QC-verified `CHRM3_dICL3` (`n=9, ρ = +0.767, p = 0.0159, MAE = 0.61`; full `n=10 ρ = +0.624`)**, while documenting **three honest AI failures**: (i) monomeric `TRPM8_TM` truncation (`n=4, p=0.200 n.s.`, missing tetramer/`PIP2`/`Ca²⁺`, **`WS-12` `9.23 Å` off-pocket**); (ii) **`MRGPRX2` `metformin` (`6.35, P=0.48`) beating clinical antagonist `EP262` (`6.12, P=0.17, 5.42 Å`)** plus agonist/antagonist blindness; and (iii) `CHRM3` off-target regression-to-mean (`1st-gen 7.00` vs `2nd-gen 6.55, p = 0.149`).

---

## Deliverables & Live Links

- **Interactive 6-Tab Web Atlas (Solubility-Clamped PK Simulator + 3Dmol.js Viewer):** https://estevecastells.github.io/science/urticaria-accessible-audit/
- **Preprint PDF (`v2.0`):** [`Urticaria_Accessible_Interventions_Audit_Preprint.pdf`](./Urticaria_Accessible_Interventions_Audit_Preprint.pdf)
- **Source Manuscript (`v2.0`):** [`MANUSCRIPT.md`](./MANUSCRIPT.md)
- **Archived 3D Structures (100% CIF Tarball):** [`data/structures/boltz2_accessible_cifs.tar.gz`](./data/structures/boltz2_accessible_cifs.tar.gz)
- **Cryptographic Checksums:** [`SHA256SUMS.txt`](./SHA256SUMS.txt)

---

## Reproducible Pipeline

```bash
python3 scripts/01_pubmed_ctgov_evidence_synthesis.py
python3 scripts/02_chembl_pk_bioavailability_guillotine.py
python3 scripts/03_silent_aggravators_mrgprx2_chrm3_faers.py
python3 scripts/04a_build_boltz2_manifest.py
# Run scripts/04_colab_boltz2_nutraceutical_otc_screen.py on Colab L4 GPU (--use_potentials, seed=42)
python3 scripts/04b_audit_boltz2_3d_stereochemistry.py
python3 scripts/05_analyze_and_triangulate.py
python3 scripts/06_generate_figures.py
python3 scripts/07_build_paper_pdf.py
python3 scripts/08_export_webapp_data.py
pytest -v tests/test_accessible_audit.py
sha256sum -c SHA256SUMS.txt
```
