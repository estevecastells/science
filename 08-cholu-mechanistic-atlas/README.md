# `08-cholu-mechanistic-atlas` — Multi-Modal Single-Cell, Population-Genetic, 3D Structural & Pharmacovigilance Atlas of Cholinergic Urticaria (`v1.1`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

> **Interactive 7-Tab Browser Atlas (with live `3Dmol.js` Boltz-2 viewer & peri-eccrine 5-ODE simulator):** [estevecastells.github.io/science/cholu-atlas/](https://estevecastells.github.io/science/cholu-atlas/)  
> **Camera-Ready Preprint PDF (`v1.1`):** [`Cholinergic_Urticaria_Two_Axis_Mechanistic_Atlas_Preprint.pdf`](./Cholinergic_Urticaria_Two_Axis_Mechanistic_Atlas_Preprint.pdf)  
> **Full Manuscript Markdown (`v1.1`):** [`MANUSCRIPT.md`](./MANUSCRIPT.md)

## Scientific Question

Why do 30–42% of patients with **cholinergic urticaria (`CholU`)** remain refractory even under Phase III FcεRI/BTK inhibition (`RemIND` Week-52 `remibrutinib` response `58.2–69.8%` vs. `83.3–88.9%` in cold urticaria, despite excluding severe anhidrosis via `NCT05976243` Criterion #5), and why do specific muscarinic-active drugs paradoxically worsen hypohidrotic stinging flares?

This investigation integrates **six human transcriptomic cohorts**, **FinnGen R12 GWAS**, **GTEx v8**, **21.05M openFDA FAERS × `Ki`-prioritized ChEMBL**, **ClinicalTrials.gov v2**, and a **114-complex GPU `Boltz-2` 3D structural suite** to support a falsifiable **Two-Axis Research Framework**:

- **Axis A (Sweat-Allergy / IgE–BTK Endotype):** Intact eccrine sweating with ductal barrier permeability (`CLDN3`/`OCLN`), exposing dermal mast cells to the conserved 5-species *Malassezia* sweat allergen `MGL_1304` (`PF38094/ROW1`) locked by **5 canonical disulfide bridges**, driving IgE/FcεRI→BTK-sensitive degranulation.
- **Axis B (Hypohidrotic / ACh-Spillover & `MRGPRX2` Bypass Endotype):** Cell-intrinsic eccrine cytosolic proteotoxic/heat-shock activation (`HSPB1`/`HSPA1A`/`HSPA1B`/`DNAJB1`/`SAA1`/`HSPA6`↑) paired with ER secretory failure (`XBP1`/`HSPA5`↓) and `OR51A7` silencing, reduced Clear-cell `CHRM3` uptake, synaptic acetylcholine overflow, heat-retention stinging, and BTK-refractory `MRGPRX2`/neuropeptide bypass.

---

## Headline Quantitative Findings (`v1.1` Peer-Review Hardened — 100% Real Public Data)

| Pillar | Public Data Source | Scale | Verified Finding |
|---|---|---|---|
| **01 Human Transcriptomics** | NCBI GEO `GSE305684`, `GSE221927`, `GSE130973`, `GSE193125`, `GSE72540`, `GSE57178` | **48,055 single cells** + 56 biopsies | **Subtype-stratified `GSE305684`** isolates a 115-fold `AIGA1` Clear/Dark biopsy flip (`DCD`/`PIP`/`MUCL1` flagged compositional) from cell-intrinsic remodeling: **within-Dark `61` UP** proteotoxic genes (`HSPB1 +1.60, FDR=5.9e-48`; `HSPA1A +1.37`; `HSPA1B +1.13`; `DNAJB1 +0.96`; `SAA1 +0.77`; `HSPA6 +0.57`) & **`3` DOWN** (`XBP1 −0.61, FDR=2.3e-26`); **within-Clear `5` UP** (`HSPB1 +1.87`, `HSPA6 +1.10`) & **`3` DOWN** (ER chaperone `HSPA5 −0.44, FDR=1.3e-3`). Sender-only 1,000-perm `GSE130973` BH-FDR `< 0.05` (`IL33:IL1RL1`, `KITLG:KIT`, `CXCL12:CXCR4`, `MIF:CD74`, zero `CD4` doublet). Forensic `GSE193125` audit (`OR51A7 −5.89, p=1.39e-4, FDR=0.071`); orthogonal to CSU (`ρ=+0.055 / −0.066`). |
| **02 Population Genetics & GTEx** | FinnGen R12 `L12_URTICA_CHOLINERG` & `L12_URTICARIA` + GTEx v8 | **21,326,875 variants** × 54 human tissues | Clean calibration (`λ_GC = 1.0094`), `0` primary GWS hits at `n=186` (**110–310× hospital-coding gap**). Strict inverse-variance zero-overlap deconvolution—removing **`14` selection-leaked loci** and collapsing extended MHC (`chr6:25–34 Mb`)—retains shared risk across **`40` common loci** (`r=+0.325, p=0.041`; **IVW `0.716 ± 0.264, p=0.0066`**; **`39` non-MHC common IVW `p=0.0382`**), `84` all MHC-collapsed loci (`IVW p=1.19e-3`; `87` uncollapsed `1.97e-4`), and `5` MHC-collapsed GWS loci (`4/5`, `IVW p=0.032`; non-MHC `4` GWS `p=0.357` NS openly disclosed). Four genes rank **#1/54 in Skin** (`DCD` 8,350×, `KRT77` 6,933×, `FCER1A` 207×, `MRGPRX2` 117× with `0.000 TPM` Brain Cortex). |
| **03 Pharmacovigilance & Trials** | openFDA FAERS + `Ki`-prioritized ChEMBL + ClinicalTrials.gov v2 | **21.05M FAERS** (`20.98M` matched clean) × 59/59 drugs + **10 verified trials** | Human `CHRM3 pChEMBL` correlates with sweat shutdown in non-urticaria drugs (`n=26, ρ=+0.414, p=0.036`) and exact binders (`n=29, ρ=+0.372, p=0.047`) with a **null hyperhidrosis control (`ρ=−0.047, p=0.775`)**, while class-stratified sensitivity transparently notes between-class dominance (`non-muscarinic ρ=−0.059, p=0.760`). Dual sweat-shutdown channels (`Glycopyrrolate ROR 56.0×` vs. `Topiramate ROR 41.4×`); non-dermatologic CNS triggers (`Olanzapine 18.6×`, `Clozapine 13.1×`); `NCT01916967` excluded (`n=10` verified CholU trials; **0 dedicated Axis B `MRGPRX2` trials**, both Ph3 trials exclude anhidrosis; `EP262`/`EVO756` adjacent audit). |
| **04–05 3D Structural Atlas** | UniProt, ChEMBL `canonical_smiles` (+ PubChem fallback), AlphaFoldDB + L4 `Boltz-2` v2.2.1 | **114 GPU 3D complexes** (13 Suite A + 5 Suite B PPI + 96 Suite C drugs) | NW-aligned `Boltz-2` reproduces AFDB `MGL_1304` (`Cα RMSD 0.416 Å, TM 0.9922`, `5/5` native S–S) and all 4 *Malassezia* orthologs `< 0.65 Å` (*M. restricta* `0.642 Å`, *M. sympodialis* `0.619 Å`, *M. furfur* `0.358 Å`, *M. pachydermatis* `0.346 Å`); Hiragun core `MGL_05` collapses (`0/5` native + `1` misfolded `C68–C136`, `pTM 0.452`); 4-pH curve (`4.5/5.5/6.2/7.4`) contrasts anionic dominant clade (`+1.35 → −6.10`) vs. near-neutral *M. furfur* (`−0.06`). 3D membrane-topology PPI QA flags `CHRM3` (`−21.2 Å` IC / `73` GSGS-linker contacts) & `FCER1A` (IgE-occluded D2) as invalid alongside non-binding `MRGPRX2`/`TLR2`. Suite C vs. `Ki`-prioritized ChEMBL (`11/96` archived CIFs audited): **`n=37` all `ρ=+0.845 (p=5.07e-11), AUROC=0.926`**, `n=32` exact `ρ=+0.799, MAE=0.68`, `BTK AUROC=1.000`, with explicit audits of `Fexofenadine@CHRM3` FP, `BTK Cys481` non-covalent clashes, and `EP262` Subpocket-2 docking (`2.21 Å` sub-vdW contact; connectivity SMILES). |
| **06 Biophysical 5-ODE Model** | Coupled 5-ODE + 2-readout hypothesis model (PPB-corrected `C_free`, `τ=36 h`) | **Dual `N=1,000` scenarios** + **14-param `N=2,000` LHS** | Healthy control `(0.0, 1.0)` quiescent (`peak wheal = 0.0298`, `ACh = 1.08 µM`). Exploratory scenarios contrast **`RemIND`-eligible non-anhidrotic** (`4× H1 55.8%`, `BTK 68.9%`, `Dual 100%`) vs. **unrestricted all-CholU** (`4× H1 53.2%`, `BTK 54.4%`, `Dual 92.0%`). PPB-corrected unbound `C_free` (`R_M3 = 0.48`) separates guideline `4×` clean 2nd-gen `Carebastine` (`−0.1%` sweat) / `Bilastine` (`−0.9%`) / `Cetirizine` (`−1.6%`) and exposure-dependent `Desloratadine` (`−2.3%` plasma / `−10.6%` 5× dermal) from strictly clinical `1×` `Olanzapine` (`−4.9%` / `−20.3%` 5× dermal), `Diphenhydramine` (`−11.3%`), `Cyproheptadine` (`−14.8%`), and `Promethazine` (`−32.2%` sweat / `+231.3%` stinging). Pure `τ=36 h` granule depletion reproduces daily desensitization (`−29.3% / −28.4%`) & cold-break rebound; Axis A > Axis B in **100%** of 14-param LHS worlds (`>25` pts in `58.95%`). |

---

## Repository Structure & Reproducible Pipeline

```text
08-cholu-mechanistic-atlas/
├── MANUSCRIPT.md                                             # Full publication manuscript (Preprint v1.1)
├── Cholinergic_Urticaria_Two_Axis_Mechanistic_Atlas_Preprint.pdf  # Camera-ready PDF (v1.1)
├── CITATION.cff                                              # CFF 1.2.0 metadata (v1.1.0)
├── scripts/
│   ├── 01_analyze_human_transcriptomics.py                   # 6 GEO cohorts (subtype-stratified + 1,000-perm BH-FDR)
│   ├── 02_analyze_finngen_gwas_gtex.py                       # FinnGen R12 (IV zero-overlap + MHC collapse) + GTEx v8
│   ├── 03_analyze_faers_chembl_trials.py                     # 21.05M openFDA FAERS x Ki-prioritized ChEMBL + CT.gov v2
│   ├── 04_mgl1304_evolution_and_boltz2_prep.py               # Malassezia pan-allergen + ChEMBL/PubChem SMILES + 114-job manifest
│   ├── 05_colab_boltz2_worker.py                             # Resumable Colab GPU Boltz-2 runner
│   ├── 05b_analyze_boltz2_results.py                         # NW Kabsch, native S-S, 3D topology QA & ChEMBL benchmark
│   ├── 06_biophysical_perieccrine_model.py                   # 5-ODE scenario model, PPB C_free paradox & 14-param LHS
│   ├── 07_generate_figures.py                                # 7 publication 300-DPI figures
│   ├── 08_build_paper_pdf.py                                 # Headless Chromium PDF builder
│   └── 09_export_webapp_data.py                              # Interactive web atlas v1.1 JSON + 3D mmCIF export
├── data/
│   ├── processed/                                            # All curated CSV/JSON tables
│   └── SHA256SUMS.txt                                        # Cryptographic provenance checksums
├── figures/                                                  # 7 visually QA'd 300-DPI figures
├── web/                                                      # Byte-identical mirror of docs/cholu-atlas/
└── tests/
    └── test_cholu_atlas.py                                   # Automated v1.1 pytest regression suite
```

### Verification Commands

```bash
# Run automated v1.1 scientific & checksum regression tests
pytest 08-cholu-mechanistic-atlas/tests/test_cholu_atlas.py -v

# Regenerate all 7 figures from processed data
python 08-cholu-mechanistic-atlas/scripts/07_generate_figures.py

# Rebuild camera-ready Preprint PDF
python 08-cholu-mechanistic-atlas/scripts/08_build_paper_pdf.py
```

---

## Scope & Ethical Disclaimer

All code, data tables, 3D models, pharmacovigilance statistics, and simulations in `08-cholu-mechanistic-atlas` are **open research and educational software only**. They do not constitute medical advice, clinical diagnosis, or prescribing guidance.
