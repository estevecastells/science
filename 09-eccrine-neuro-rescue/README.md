# 09 — Neuro-Eccrine Rescue (v1.1 Peer-Review Hardened): Single-Cell Human DRG Interactomics, Perturbation Transcriptomics & Explicit-Solvent GPU MD for Axis B Cholinergic Urticaria

> **Strict research & educational scope:** Everything in this repository is open-source computational research software built exclusively from public biomedical datasets and molecular simulations. Nothing here is medical advice, clinical diagnosis, or prescribing guidance.

- **Preprint Manuscript (v1.1, Markdown):** [`MANUSCRIPT.md`](./MANUSCRIPT.md)
- **Camera-Ready Preprint PDF (v1.1):** [`Neuro_Eccrine_Rescue_AxisB_Cholinergic_Urticaria_Preprint.pdf`](./Neuro_Eccrine_Rescue_AxisB_Cholinergic_Urticaria_Preprint.pdf)
- **Live Interactive 6-Tab Web Atlas + Before/After 3D `OpenMM` MD Viewer:** [https://estevecastells.github.io/science/eccrine-neuro-rescue/](https://estevecastells.github.io/science/eccrine-neuro-rescue/)
- **Companion Paper #2 (Two-Axis CholU Atlas):** [`08-cholu-mechanistic-atlas`](../08-cholu-mechanistic-atlas)

---

## Core Question

Why do patients with **hypohidrotic cholinergic urticaria (Axis B CholU)**, **acquired idiopathic generalized anhidrosis (AIGA)**, and **no-wheal cholinergic pruritus / transient dermal pain** remain refractory to H1 antihistamines and FcεRI/BTK inhibition—and what survives two rounds of independent adversarial peer-review auditing across human ichthyosis biopsies (`GSE192832`), two human dorsal root ganglion (DRG) atlases (`GSE249746`, `GSE168243`), SigCom LINCS L1000, `21.05M` raw openFDA FAERS reports (`n = 70` drugs incl. mutually-exclusive `Memantine` controls), `265` GPU `Boltz-2` 3D complexes (`70/111` 3D chiral-inversion audit), and `180.0 ns` stereo+covalently verified (`9/12` complexes; `220.0 ns` covalently verified across `11/12`; `2` Boltz-2 chiral-inverted; `1` quarantined) explicit-solvent GPU `OpenMM 8.2` MD?

---

## Headline Discoveries & v1.1 Peer-Review Hardening Audits

1. **Dermal-Dilution Audit of Human Ichthyosis (`GSE192832`, `n = 94`) Exposes Epidermal `AQP5` Confounding While Showing Nominal Selective `DCD`/`PIP` Loss & Axis B1 Orthogonality:**
   - Forensic orientation passes (`SPINK5` UP `+1.25` in Lamellar Ichthyosis [`LI`] vs. DOWN `−1.16` in Netherton Syndrome peeling control [`NS`]).
   - Auditing `GSE130973` raw UMI totals revealed that epidermal keratinocytes (`69` UMIs) contribute **`4.6×` more `AQP5` UMIs** than eccrine secretory cells (`15` UMIs), and in `GSE192832` `LI` true dermal fibroblast mass markers (`COL1A1 −1.744`, `COL1A2 −1.848`, `DCN −1.503`) plunge uniformly while `AQP5` surges `+1.506 log2` relative to dermal mass (`p = 1.49×10⁻⁴`).
   - Under true **dermal-mass normalization (`COL1A1`/`COL1A2`/`DCN`)**, apparent `LI` loss of `CHRM3` (`−0.235, p = 0.516 NS`) and `KRT77` (`−0.626, p = 0.111 NS`; drops deeper in peeling `NS −2.415`) attenuates to null, whereas **only `DCD` (`−1.757, p = 0.026, BH-FDR = 0.093` across 7 eccrine genes; `0.075` across 14 audited genes) and `PIP` (`−1.839, p = 0.027, BH-FDR = 0.093` / `0.075`)** retain nominal attenuation beyond dermal dilution (null in `CIE`/`EI`/`NS`)—orthogonal to Axis B1 (`ρ = −0.135` vs. `GSE305684` within-Dark cells).
2. **Leak-Free Human DRG Replication (`n = 61` Non-Gating Genes) & Biochemically Audited Neuro-Cutaneous Interactome:**
   - Single-soma human DRG deep RNA-seq (`GSE249746`, `n = 1,061`) replicated independently in 10x snRNA-seq (`GSE168243`, `n = 1,837` nuclei) strictly on **`n = 61` held-out non-gating genes** (excluding all `12` pool-gating markers: **`Δρ = +0.8106, p = 2.46×10⁻¹⁵`**, **`mean ρ = +0.8731`**, **`48/61 = 78.7%` concordant**) resolves **`HRH1`-low, `CHRM3`-minimal (`0.004–0.032`) cholinergic/thermal stinging nociceptors (`hPEP.CHRNA7`, `hPEP.TRPV1/A1`)** (`98.6–100%` `SCN10A+`/`CACNA2D1+`/`TAC1+`/`CALCA+`).
   - Recovering `675` dermal vascular endothelial cells in `GSE130973` (`CLDN5`/`VWF`/`CDH5`), enforcing authentic biosynthetic enzyme proxies (`†`: `PTGES3†→PTGER3`, `HPGDS†→PTGDR`, `LTC4S†→CYSLTR2`, `HDC†→HRH1`), removing chymotryptic `KLK7→PAR2`, requiring obligate **`CALCRL+RAMP1`** heterodimer co-expression (`12/675` endothelial vs. `0/10` mast cells), and running **family-wise max-over-7-subtypes permutation (`1,000` iterations)** retains **`12/15`** guarded edges at `FDR < 0.05` (while transparently demoting `SAA1→TLR2`, `EDN1→EDNRB`, and `PTGS2†→PTGER4` to `NS`).
3. **SigCom LINCS L1000 Size-Matched Random Controls & `21.05M` Raw openFDA FAERS Mutually-Exclusive Active-Comparator Audit (`n = 70` Drugs):**
   - Upstream cytotoxic/withdrawn/solvent filtering (`5` B1 / `2` B2 artifacts removed) and genuinely size-matched `5 × 64/61` (eccrine) and `5 × 80/80` (skin) random controls (`limit = 250`) leave `65` Axis B1 (`GSE305684` `Dark+Clear`) and `67` Axis B2 (`GSE192832` `LI`) exploratory cancer-line probes (`0` dual B1+B2); both `SB-242235` and `Losmapimod` achieve **`0/5`** random hits while remaining strictly preclinical cancer-line probes.
   - **Neuropathic TCA Sweat Signal vs. Sweat-Sparing Alternatives:** `Amitriptyline` (`CHRM3 Ki = 5.37 nM`) shows `6.435×` (`95% CI 2.67–15.50, p = 1.26×10⁻³`) sweat shutdown (alongside `6.70×` hyperhidrosis; `Nortriptyline` is `3.888×, n = 1, p = 0.227 NS`), contrasted with sweat-sparing oral `Pregabalin` (`1.014×`, zwitterion `topical_viable = False`) and topical `Lidocaine` (`0.948×`). All `70` drugs have aligned ionization-aware `topical_viable` flags (`0` contradictions; `Salicylic acid` & `BQCA` excluded from passive neutral skin penetration).
   - **Mutually-Exclusive `Memantine` Alzheimer's Active-Comparator Control:** `Memantine` (`raw cardiac ROR = 7.746`) shows `Rivastigmine` (`5.979`; mutually-exclusive excluding `1,096` co-prescribed dual-therapy reports: **`ROR = 0.757, p = 2.65×10⁻⁴`**) reflects elderly baseline confounding, whereas **`Donepezil` (`11.308`; mutually-exclusive excluding `3,863` co-prescribed reports: `ROR = 1.456, 95% CI 1.275–1.663, p = 1.16×10⁻⁸`)** retains genuine excess bradycardia alongside `Pyridostigmine` (`3.201×`) and `Bethanechol` (`2.745×`), versus cardiac-clean `Pilocarpine` (`4.338×` pro-sweat, `0.845×` cardiac; `CHRM3 EC50 = 1,445 nM` vs. `CHRM2 Ki = 12,023 nM`, assay types explicitly separated) and `Cevimeline` (`0.988×`).
4. **Active `CHRM3` (`8E9Z`) vs. `CHRM2` (`4MQT`) Vestibule Blueprint, Strict Supralid Audit, Stratified ChEMBL (`n = 8` Significant `CHRM3 Ki`) & `Boltz-2` 3D Chirality Audit (`265` Complexes):**
   - Orthosteric pocket is **`14/14` (`100.0%`) identical**, whereas the allosteric vestibule is **`7/15` (`46.7%`) conserved** (`8` divergent handles: `F125/I129/P217/F222/L226/D518/K523/N527`).
   - **Strict supralid CIF audit (`60` ternary CIFs):** ONLY **`BQCA` (`1/30`)** passes strict supralid co-occupancy in `CHRM3+ACh` (`4/30` in `CHRM2+ACh`); **`0/8` congeneric `CHEMBL149484`-series antagonists pass** (all invade the orthosteric core `2.15–3.08 Å` and expel `ACh` to `7.76–17.00 Å`), motivating *de novo* supralid PAM design.
   - **Stratified ChEMBL audit (`70/70` drugs resolved, incl. newly recovered `Desloratadine` `CHRM3 Ki = 95.5 nM`):** Diverse `Ki`-only `CHRM3` (`n = 8`: **`ρ = +0.762, p = 0.028, r = +0.738, AUROC = 0.857, MAE = 0.701`**); congeneric `M3`/`M2` series (`n = 8`, median Tanimoto `0.662`, `n_eff ≈ 1`: `ρ = +0.024 / +0.108`); ceiling-compressed `MRGPRX2` (`n = 13, 6@10.0, ρ = +0.133`) & deduplicated `PAR2` (`n = 9, ρ = +0.343`). Strict 3-tier Suite 2 safety flags all `11` anticholinergic/FAERS risks (including `Desloratadine`, `Olanzapine`, `Promethazine`, `Amitriptyline`, `Fexofenadine`) and separates `22` confirmed sweat-sparing drugs (including `Cetirizine`, `N >= 1,000`) from `53` preclinical low-`N` probes.
   - **Empirical `Boltz-2 v2.2.1` 3D stereochemistry audit (`265` CIFs):** Running `Boltz-2` without `--use_potentials` inverted `>= 1` tetrahedral `(R/S)` stereocenter in **`70/111` (`63.1%`)** of fully-assigned chiral CIFs (`36/111` exact match, `4/111` `E/Z`-only, `1/111` bond-perception failure `S2_CHRM3_GB88`; plus within the `121` achiral CIFs: `1` cyclobutane *cis*→*trans* inversion `Abrocitinib`, `2/12` `E/Z` alkene inversions `Capsaicin`/`Acitretin`, and `1` collapsed-bond failure `S2_CHRM3_Losmapimod`), including `S2_MRGPRX2_EP262` IUPAC `(1S,3R)` and `S1_CHRM2_CHEMBL149484` `(R,S)`. Fixed upstream via `--use_potentials` in `scripts/04` and a mandatory graph-automorphism-aware `verify_3d_stereochemistry()` hard gate in `scripts/05`.
5. **Exploratory Explicit-Solvent GPU `OpenMM 8.2` MD (`9/12` Stereo+Cov Verified = `180.0 ns`; `11/12` Cov Verified = `220.0 ns`; `2` Chiral-Inverted; `1` Quarantined; MW & Protonation Audited):**
   - Post-hoc dual covalent + 3D stereochemical auditing verified **`9/12` (`180.0 ns`)** complexes across both covalent topology and exact input `(R/S)` stereochemistry (`11/12 = 220.0 ns` covalently verified), flagged **`2/12`** as `Boltz2_3D_Stereoisomer_Inverted` (`S2_MRGPRX2_EP262` IUPAC `(1S,3R)` and `S1_CHRM2_CHEMBL149484` `(R,S)`), and **quarantined `S1_CHRM3_CHEMBL149484`** for dual `ACh` aziridinium-ring (`24` atoms/`24` bonds) + `(S,R)` stereoinversion errors.
   - Across all `9/9` stereo+cov verified complexes, severe clashes (`< 2.0 Å`) relaxed to `0.00`, `8/9` retained neutral-state poses `< 3.5 Å` (`LY2119620 @ CHRM2` settled to `3.73 ± 0.21 Å`, flagged `Drift >3.5 Å`), and raw `ΔE_total` correlated at **`r = −0.967`** (`p = 0.0016`, `r = −0.964` across 5 stereo+cov `MRGPRX2` runs) with heavy-atom count (`10`-HA neutral `Salicylic acid −2.75 kcal/mol/HA` beats actives' `−1.78` to `−2.33/HA`), strictly scoping this MD panel to exploratory clash relaxation and neutral-state pose retention.

---

## Reproducible Pipeline (`scripts/01`–`scripts/09`)

| Step | Script | Purpose | Key Outputs |
|---|---|---|---|
| 01 | [`scripts/01_axis_b1_b2_and_tricellular_drg_interactome.py`](./scripts/01_axis_b1_b2_and_tricellular_drg_interactome.py) | `GSE192832` (`n=94`) dermal-mass vs `AQP5` audit (incl. BH-FDR) + `GSE305684` duct + held-out `GSE249746`/`GSE168243` DRG + max-7 interactome | `module01_neuro_eccrine_summary.json`, `tricellular_eccrine_mast_drg_interactome.csv` |
| 02 | [`scripts/02_lincs_l1000_repurposing_and_faers_neuro_audit.py`](./scripts/02_lincs_l1000_repurposing_and_faers_neuro_audit.py) | Live SigCom LINCS L1000 (`64/61` & `80/80` size-matched random controls) + `21.05M` raw openFDA FAERS (`n=70`, mutually-exclusive `Memantine`) × assay-tagged ChEMBL (`70/70`) × aligned Potts–Guy | `module02_lincs_faers_summary.json`, `faers_chembl_axis_b_neuro_eccrine_audit.csv` |
| 03 | [`scripts/03_structural_library_and_allosteric_design.py`](./scripts/03_structural_library_and_allosteric_design.py) | `8E9Z` vs `4MQT` superposition (`P217`) + `265`-complex `Boltz-2` manifest | `chrm3_vs_chrm2_allosteric_vestibule_map.csv`, `boltz2_rescue_manifest.json` |
| 04 | [`scripts/04_colab_boltz2_massive_screen.py`](./scripts/04_colab_boltz2_massive_screen.py) | GPU `Boltz-2 v2.2.1` worker (`265` complexes, `100%` CIF archive; hardened with `--use_potentials`) | `boltz2_rescue_results.jsonl`, `data/structures/boltz2_rescue_cifs.tar.gz` |
| 04b | [`scripts/04b_select_openmm_md_targets.py`](./scripts/04b_select_openmm_md_targets.py) | Deterministic selection of `12` MD complexes | `md_targets_config.json` |
| 05 | [`scripts/05_colab_openmm_explicit_md.py`](./scripts/05_colab_openmm_explicit_md.py) | GPU `OpenMM 8.2 CUDA` explicit-solvent MD (hardened `tol=0.15` isomorphism + `verify_3d_stereochemistry()` hard gate + NVT barostat fix) | `openmm_md_summary.json`, `openmm_md_trajectories.csv`, `openmm_md_final_pdbs.tar.gz` |
| 06 | [`scripts/06_analyze_structural_md_and_triangulate.py`](./scripts/06_analyze_structural_md_and_triangulate.py) | Strict supralid CIF audit, 265-CIF 3D chirality audit, stratified ChEMBL (`n=8`), 3-tier safety, dual cov+stereo MD audit & non-directive matrix | `module06_integrated_rescue_summary.json`, `openmm_md_scorecard.csv` |
| 07 | [`scripts/07_generate_figures.py`](./scripts/07_generate_figures.py) | 7 publication-grade 300-DPI figures (v1.1 Round-2 hardened) | `figures/fig01_*.png` – `figures/fig07_*.png` |
| 08 | [`scripts/08_build_paper_pdf.py`](./scripts/08_build_paper_pdf.py) | Camera-ready Preprint v1.1 PDF compiler + Abstract `<= 300`-word gate | `Neuro_Eccrine_Rescue_AxisB_Cholinergic_Urticaria_Preprint.pdf` |
| 09 | [`scripts/09_export_webapp_data.py`](./scripts/09_export_webapp_data.py) | Strict RFC-8259 web JSON (`100%` non-null `e_total_kcal`) + 24 3D structures + 7 figures mirrored to `docs/` | `web/data/eccrine_neuro_rescue_v1.json`, `../docs/eccrine-neuro-rescue/` |

### Verification

```bash
# Run full automated regression suite + RFC-8259 JSON + Node.js syntax + SHA-256 checks
pytest -v 09-eccrine-neuro-rescue/tests/test_eccrine_neuro_rescue.py
```

## License

MIT — audit, fork, reproduce, and build upon freely.
