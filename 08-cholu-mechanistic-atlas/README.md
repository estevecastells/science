# `08-cholu-mechanistic-atlas` — Multi-Modal Single-Cell, Population-Genetic, 3D Structural & Pharmacovigilance Atlas of Cholinergic Urticaria

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

> **Interactive 7-Tab Browser Atlas (with live `3Dmol.js` Boltz-2 viewer & peri-eccrine simulator):** [estevecastells.github.io/science/cholu-atlas/](https://estevecastells.github.io/science/cholu-atlas/)  
> **Camera-Ready Preprint PDF:** [`Cholinergic_Urticaria_Two_Axis_Mechanistic_Atlas_Preprint.pdf`](./Cholinergic_Urticaria_Two_Axis_Mechanistic_Atlas_Preprint.pdf)  
> **Full Manuscript Markdown:** [`MANUSCRIPT.md`](./MANUSCRIPT.md)

## Scientific Question

Why do ~30–42% of patients with **cholinergic urticaria (`CholU`)** remain inadequately controlled even under potent FcεRI/BTK inhibition (Phase III `RemIND` Week-52 `remibrutinib` response `58.2–69.8%` vs `83.3–88.9%` in cold urticaria) and anti-IgE (`omalizumab`), and why do some clinically standard antihistamines and CNS medications paradoxically worsen hypohidrotic stinging flares?

This investigation integrates **five real public biomedical modalities** plus a **114-complex GPU `Boltz-2` structural suite** to quantitatively resolve the **Two-Axis Pathobiology of Cholinergic Urticaria**:

- **Axis A (Sweat-Allergy / IgE–BTK Endotype):** Intact eccrine sweating with ductal tight-junction leak (`CLDN3`/`OCLN`), exposing dermal mast cells to the conserved 5-species *Malassezia* sweat allergen `MGL_1304` (`PF38094/ROW1`) locked by **5 canonical disulfide bridges**, triggering strictly IgE/FcεRI→BTK-dependent degranulation.
- **Axis B (Hypohidrotic / ACh-Spillover & `MRGPRX2` Bypass Endotype):** Eccrine secretory collapse (`FOXA1`/`DCD`/`PIP`/`MUCL1`/`SCGB2A2`↓) and proteotoxic stress (`SAA1`/`BHLHE40`/`HSPA6`/`HSPB1`/`BAG3`↑), silenced sweat-gland olfactory receptors (`OR51A7`/`OR6C74`↓), impaired eccrine `CHRM3` uptake, synaptic acetylcholine overflow, heat-retention stinging pain, and BTK-refractory `MRGPRX2`/neuropeptide mast-cell bypass.

---

## Headline Quantitative Findings (100% Real Public Data)

| Pillar | Public Data Source | Scale | Verified Finding |
|---|---|---|---|
| **01 Human Transcriptomics** | NCBI GEO `GSE305684`, `GSE221927`, `GSE130973`, `GSE193125`, `GSE72540`, `GSE57178` | **48,055 single cells** + 56 biopsies | **82 patient-concordant UP** proteotoxic/stress DEGs (`SAA1 +2.13`, `BHLHE40 +1.78`, `HSPB1 +1.41, FDR=2.7×10⁻⁶⁰`, `BAG3 +1.39`) & **23 DOWN** eccrine-identity DEGs (`MUCL1 −3.57`, `PIP −3.13`, `DCD −3.03`, `FOXA1 −1.50`); statistically significant vascular→mast crosstalk (`IL33:IL1RL1` & `KITLG:KIT`, `perm p = 0.005`); forensic `GSE193125` label-inversion audit (`OR51A7 −5.89 log2FC, p = 1.39×10⁻⁴`); orthogonality to CSU wheals (`ρ = +0.055 / −0.066`). |
| **02 Population Genetics & GTEx** | FinnGen R12 `L12_URTICA_CHOLINERG` & `L12_URTICARIA` + GTEx v8 | **21,326,875 variants** × 54 human tissues | Zero inflation (`λ_GC = 1.0094`), `0` GWS hits at `n=186` cases (**110–310× hospital-coding ascertainment gap** vs 4–11% prevalence). Zero-overlap deconvolved `L12_URTICARIA` (`N≈14,379`) → `CholU` replication confirms **7/8 GWS loci** same direction (`ρ = +0.762, p = 0.028`, IVW slope `1.29 ± 0.41, p = 1.85×10⁻³`) and **63/101 suggestive loci** (IVW `p = 6.19×10⁻¹⁰`). Four axis genes rank **#1 out of 54 tissues in Human Skin** (`DCD` 8,350×, `KRT77` 6,933×, `FCER1A` 207×, `MRGPRX2` 117× with `0.000 TPM` Brain Cortex). |
| **03 Pharmacovigilance & Trials** | openFDA FAERS + human ChEMBL + ClinicalTrials.gov v2 | **21,053,771 FAERS reports** × 59 drugs + 11 trials | Human `CHRM3 pKi` predicts real-world sweat shutdown (`ρ = +0.440, p = 0.031` exact; `ρ = +0.486, p = 0.030` non-urticaria) while remaining strictly **null** for opposite-sign hyperhidrosis (`ρ = −0.059, p = 0.772`). Exposes two sweat-shutdown channels (`CHRM3` blockers: `Glycopyrrolate ROR 56.0×` & `CA2/12` inhibitors: `Topiramate ROR 41.3×`), 2nd-gen H1 `CHRM3` off-targets (`Desloratadine 243 nM`, `Ebastine 392 nM`), zero-urticaria-indication CNS triggers (`Olanzapine ROR 18.6×`, `Clozapine ROR 13.1×`), and **0 dedicated Axis B MRGPRX2/eccrine Phase 2/3 CholU trials**. |
| **04–05 3D Structural Atlas** | UniProt, AlphaFoldDB + NVIDIA L4 `Boltz-2` v2.2.1 | **114 GPU 3D complexes** (13 Suite A + 5 Suite B PPI + 96 Suite C drugs) | First atomic 3D dissection of `MGL_1304` (`PF38094/ROW1`; **Boltz-2 vs AFDB Cα RMSD `0.42 Å`, TM `0.992`**): conserved Kex2 `RR` cleavage + **5 canonical disulfides** (`10/10` Cys invariant across all 5 human-skin *Malassezia* spp., incl. *M. restricta* RMSD `0.64 Å`), sweat-to-dermis pH flip (`+1.4 → −6.1`), Hiragun core truncation collapse (`pTM 0.45, TM 0.23`); direct PPI screen rules out `MRGPRX2` (`ipTM 0.270`) & `TLR2` (`0.218`) vs `IL33:IL1RL1` control (`0.910`); 24×4 drug-receptor ChEMBL benchmark (`n=31`): **`ρ = +0.800 (p = 6.42×10⁻⁸)`, `MAE = 0.64`, `AUROC = 0.899`, `BTK AUROC = 1.000`**. |
| **06 Biophysical ODE Model** | Coupled 6-state peri-eccrine ODE parameterized by ChEMBL Ki | **N=1,000 virtual trial** + **N=2,000 LHS sensitivity** | Healthy control strictly quiescent (`peak wheal = 0.030`); reproduces `RemIND` BTK monotherapy ceiling (`54.4%` overall: `99.1%` Axis A vs `0.0%` Axis B) and predicts **Dual BTK + MRGPRX2 rescue (`92.5%`)**; quantifies the **4× anticholinergic paradox** (`+106–639%` Axis B stinging surge for `Desloratadine`/`Ebastine`/`Diphenhydramine`/`Promethazine`/`Olanzapine` vs `+8–15%` for `Cetirizine`/`Bilastine`/`Fexofenadine`); Axis A beats Axis B under BTK in **91.4%** of `±40%` LHS worlds. |

---

## Repository Structure & Reproducible Pipeline

```text
08-cholu-mechanistic-atlas/
├── MANUSCRIPT.md                                             # Full publication manuscript
├── Cholinergic_Urticaria_Two_Axis_Mechanistic_Atlas_Preprint.pdf  # Camera-ready PDF
├── CITATION.cff                                              # CFF 1.2.0 metadata
├── scripts/
│   ├── 01_analyze_human_transcriptomics.py                   # 5 GEO cohorts (48,055 cells + 56 biopsies)
│   ├── 02_analyze_finngen_gwas_gtex.py                       # FinnGen R12 (21.3M SNPs) + GTEx v8
│   ├── 03_analyze_faers_chembl_trials.py                     # 21.05M openFDA FAERS x ChEMBL + CT.gov v2
│   ├── 04_mgl1304_evolution_and_boltz2_prep.py               # Malassezia pan-allergen + 114-job GPU manifest
│   ├── 05_colab_boltz2_worker.py                             # Resumable Colab GPU Boltz-2 runner
│   ├── 05b_analyze_boltz2_results.py                         # Kabsch RMSD/TM-score + ChEMBL validation
│   ├── 06_biophysical_perieccrine_model.py                   # 6-state ODE, virtual trial & N=2,000 LHS
│   ├── 07_generate_figures.py                                # 7 publication 300-DPI figures
│   ├── 08_build_paper_pdf.py                                 # Headless Chromium PDF builder
│   └── 09_export_webapp_data.py                              # Interactive web atlas JSON + 3D mmCIF export
├── data/
│   ├── processed/                                            # All curated CSV/JSON tables
│   └── SHA256SUMS.txt                                        # Cryptographic provenance checksums
├── figures/                                                  # 7 visually QA'd 300-DPI figures
├── web/                                                      # Byte-identical mirror of docs/cholu-atlas/
└── tests/
    └── test_cholu_atlas.py                                   # Automated pytest verification suite
```

### Verification Commands

```bash
# Run automated scientific & checksum regression tests
pytest 08-cholu-mechanistic-atlas/tests/test_cholu_atlas.py -v

# Regenerate all 7 figures from processed data
python 08-cholu-mechanistic-atlas/scripts/07_generate_figures.py

# Rebuild camera-ready Preprint PDF
python 08-cholu-mechanistic-atlas/scripts/08_build_paper_pdf.py
```

---

## Scope & Ethical Disclaimer

All code, data tables, 3D models, pharmacovigilance statistics, and simulations in `08-cholu-mechanistic-atlas` are **open research and educational software only**. They do not constitute medical advice, clinical diagnosis, or prescribing guidance.
