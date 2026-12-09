# Research Backlog & Roadmap

A living, prioritized backlog of open-science investigations, model upgrades, and browser-local tools planned for [`estevecastells/science`](https://github.com/estevecastells/science).

Every item follows the same operating rules: **real public datasets only**, **reproducible code**, **zero unexplained jargon in public summaries**, **local-first privacy**, and **strict research/educational boundaries** (never clinical advice).

Want to critique a hypothesis, point to a better dataset, or co-author an investigation? Open an Issue or PR.

---

## Priority Legend

- **P0 — Up Next:** Highest-impact new investigations ready to execute next.
- **P1 — Deep-Dive Pipeline:** Specialized modeling, chronobiology, and regulatory genomics studies.
- **P2 — Infrastructure & Community:** Automated reproducibility CI, interactive visual essays, and expert review templates.

---

## P0 — Up Next

### 1. Open-Scholar Preprint & Publication Pipeline (`OSF` / `Preprints.org` / `Zenodo` DOI → Peer-Reviewed Journals)
- **Completed on [`07-cellgemma-stress-test`](./07-cellgemma-stress-test), [`08-cholu-mechanistic-atlas`](./08-cholu-mechanistic-atlas) & [`09-eccrine-neuro-rescue`](./09-eccrine-neuro-rescue):** Camera-ready Preprint PDFs, schema-validated `CITATION.cff`, `SHA256SUMS.txt` provenance manifests, and permanent Zenodo Archive DOI ([`10.5281/zenodo.24974249`](https://doi.org/10.5281/zenodo.24974249)) for Paper #1.
- **Next steps:** Peer-reviewed journal submissions (*Allergy* / *JACI* / *JID* / *PLOS Computational Biology* / *Bioinformatics*), Zenodo DOI minting for Papers #2 & #3, and ORCID/Google Scholar indexing.

### 2. `10-ref-ranges` — Context-Adjusted Reference Atlas for Everyday Lab Outliers
- **Core question:** Which routine blood tests routinely trigger false clinical alarms because population cutoffs ignore germline genetics, ancestry, muscle mass, or sampling time?
- **Initial modules (GWAS Catalog + gnomAD v4.1 + NHANES):**
  - **Duffy-null (`ACKR1`) benign ethnic neutropenia** (low baseline neutrophils without increased infection risk).
  - **`UGT1A1*28` (Gilbert's syndrome)** benign unconjugated bilirubin elevation.
  - **Creatinine vs. lean mass / creatine intake** (cystatin C discrepancy modeling).
  - **Red-cell lifespan variants (`G6PD`, hemoglobinopathies)** shifting `HbA1c` independently of true glycemia.
  - **Circadian sampling bias** in morning vs. afternoon cortisol, testosterone, TSH, and serum iron.

### 3. `11-histamine-kinetics` — Stress-Testing the "Histamine Bucket" Hypothesis with Hard Enzymology
- **Core question:** Separate rigorous biochemistry from internet folklore by modeling `DAO` (`AOC1`) and `HNMT` enzyme kinetics, population allele frequencies in gnomAD v4.1 across 5 world ancestries, and published clinical challenge thresholds.

---

## P1 — Deep-Dive Pipeline

### 4. `12-enamel-whitening-physics` — Enamel Optics, Abrasivity (`RDA`/`PCR`) & Remineralization Chemistry
- **Core question:** Why do some "whitening" toothpastes gradually make teeth look *more* yellow over time (thinning translucent enamel via high `RDA` abrasives to expose underlying yellow dentin), while low-RDA formulations pair optical/anti-stain chemistry (`PVP`, polyphosphates, perlite) with **nano-hydroxyapatite (`n-HAp`)** and fluoride remineralization?
- **Planned modules:**
  - Public **RDA (Relative Dentin Abrasivity) vs. PCR (Pellicle Cleaning Ratio)** evidence database across major EU/US toothpaste formulations (including low-RDA nano-HAp + phosphate systems vs. charcoal/high-RDA whitening pastes).
  - Optical Kubelka–Munk enamel-translucency vs. dentin-yellowness model (how enamel thickness loss in µm shifts `CIE L*a*b*` yellowness `b*`).
  - Salivary pH / critical-pH demineralization kinetics (`pH 5.5` hydroxyapatite vs. `pH 4.5` fluorapatite) + 100% browser-local toothpaste INCI & RDA comparator.

### 5. `13-neuroimmune-stress-axis` — Cutaneous Neuro-Immune Stress Signaling, Pleiotropy & N-of-1 Confounder Separation
- **Core question:** How does chronic psychological/autonomic stress translate into peripheral skin, nerve, and musculoskeletal symptoms — and where does real neuro-immune amplification end and confounding/coincidence begin?
- **Planned modules:**
  - **GTEx v2 54-tissue stress–itch co-expression atlas:** Quantify how peripheral HPA-axis & glucocorticoid-resistance genes (`CRHR1`, `NR3C1`, `FKBP5`, `ADRB2`, `TAC1`, `NGF`) co-express with histaminergic vs. non-histaminergic itch/mast-cell modules (`HRH1`, `MRGPRX2`, `FCER1A`, `IL31RA`, `TRPV1`, `TRPA1`) in Human Skin vs. colon/gut, skeletal muscle, and vascular tissues.
  - **Neuro-immune target trial audit (Open Targets + ChEMBL + ClinicalTrials):** Compare why single-target neuropeptide blockers (e.g., `NK1R`/`TACR1` antagonists) showed mixed Phase 3 outcomes in chronic pruritus relative to `MRGPRX2`, `IL-31`, and `JAK` branches.
  - **GWAS Catalog pleiotropy test:** Measure shared genetic architecture ("systemic gain knob") vs. organ-specific risk loci across chronic back pain, IBS, migraine, urticaria/pruritus, and stress-reactivity traits.
  - **Browser-local N-of-1 Lag & Confounder Analyzer:** 100% local time-series tool testing discordant days and separating true stress lag (immediate sympathetic reflex vs. next-morning sleep/cortisol shift vs. multi-day load) from riding confounders (ambient heat, exertion, caffeine, sleep debt).

### 6. `14-regulatory-audit` — Non-Coding Variant Attribution Across Our Target Loci
- **Core question:** Across top GWAS loci from `01-glycoref`, `02-cholu`, `03-nocturnal-dryness`, and `04-meibomian-lipid-film`, separate true causal regulatory variants from linkage-disequilibrium (LD) bystanders using ENCODE cCREs, GTEx eQTLs, conservation, and deep-learning regulatory models.

### 7. `03-nocturnal-dryness` v0.2 — GTEx eQTL & `FUT2` Salivary Mucin Hydration Analysis
- Test whether `FUT2` secretor status or `AQP5`/`MUC5B` eQTLs modulate baseline salivary mucin viscosity/expression in GTEx Minor Salivary Gland, and expand the ChEMBL `CHRM3` audit to 60+ common evening medications (antihypertensives, decongestants, bronchodilators, sleep aids).

### 8. `01-glycoref` v0.5 — External Prospective Clinical Benchmark & LaTeX Preprint Build
- Compile [`01-glycoref/MANUSCRIPT.md`](./01-glycoref/MANUSCRIPT.md) to submission-ready PDF/LaTeX via the Open-Scholar pipeline and integrate structured feedback from clinical biochemists and statistical geneticists.

---

## P2 — Infrastructure & Community

### 9. Automated Reproducibility CI (GitHub Actions)
- Run `pytest` across all packages, verify JS syntax & link integrity under `docs/`, validate `SHA256SUMS.txt` provenance manifests, and guard against accidental large binaries on every push/PR.

### 10. Interactive Visual Explainers ("Distill-Style" Open Medicine)
- Pair technical preprints with scannable, jargon-free visual essays on `estevecastells.github.io/science/`.

### 11. Structured Expert Review Workflow (`CONTRIBUTING.md` & Issue Templates)
- Lightweight GitHub issue templates (*"Report a biological/statistical flaw"*, *"Suggest a public dataset"*, *"Propose a new investigation"*).

---

## Shipped So Far

| # | Investigation | Milestones Shipped |
|---|---|---|
| 01 | [`01-glycoref`](./01-glycoref) | **v0.4:** 14 GWAS studies → 807k gnomAD rare variants + South Asian `FUT2` blind spot → **2,504 real phased 1000G genomes** + preprint draft → **7 biomarkers** (`CEA`, `CA 19-9`, `AFP`, `CA 125`, `CA 15-3`, `ALP`, `AMY1` amylase) + 100% browser-local 23andMe/Ancestry/VCF drag-and-drop parser + `SHA256SUMS.txt`. |
| 02 | [`02-cholu`](./02-cholu) | **v0.2:** Live Open Targets v4 + ChEMBL 18-target network (3-vs-36 CholU evidence gap & 0–1 safety-flag sweet spot) + live N-of-1 trigger/sweat logger + **v0.2 ChEMBL chemical-space peripheral-restriction audit** (`BTK` 82%, `MRGPRX2` 71% vs. `HRH4` 11%, `HRH1` 29%) & **GTEx v2 tissue selectivity** (`MRGPRX2 = 0.000 TPM` in Brain Cortex!). |
| 03 | [`03-nocturnal-dryness`](./03-nocturnal-dryness) | **v0.1:** Psychrometric **nocturnal evaporation vs. 90% saliva-shutdown simulator** + live **ChEMBL `CHRM3` dry-mouth drug audit** across 29 evening drugs (exposing 2nd-gen `desloratadine 95 nM` & `ebastine 137 nM` vs. clean `cetirizine`/`fexofenadine`) + **GTEx v2 salivary bridge** (`FUT2` #1 tissue in body = Minor Salivary Gland `75.5 TPM`) + live local N-of-1 debugger. |
| 04 | [`04-meibomian-lipid-film`](./04-meibomian-lipid-film) | **v0.3:** **BYOK Gemini 2.5 Flash Camera/Photo OCR + Open Beauty Facts + TFOS-2023 INCI Scanner** with auto-logged scan history & 1-tap share/export + **Why IPL Fails & EU/US RCT Evidence Guide** + **1D Pennes Bioheat eyelid PDE** + **Open Targets v4 / ChEMBL v3 / GTEx v2 18-gene audit** + live **6-tab app with OSDI-6, Blink Coach & printable doctor prep sheet**. |
| 05 | [`05-circadian-immune`](./05-circadian-immune) | **v0.2:** Live **openFDA FAERS** active-comparator audit (`21.05M` reports; cetirizine `6.6×` / levocetirizine `4.2×`) + live **GTEx v2 54-tissue skin-clock atlas** (`NR1D1`, `PER2`, `FCER1A`, `MRGPRX2` all **#1 in Human Skin**) + 24h dawn/H1 simulator + **v0.2 live `google/cellgemma-e4b` audit** (`12` runs: primary 10x human CD14+ PBMC cytokines `IFNG`/`TNF`/`IL4`/`IL13`/`IL31`/zero-shot `IL6` + official `k562` `NR3C1`/`FKBP5`/`NR3C1+FKBP5`/`NR1D1`/`PER2` CRISPRi + GTEx domain-boundary audit & `BMAL1↔ARNTL` alias fix). |
| 06 | [`06-mrgprx2-virtual-screen`](./06-mrgprx2-virtual-screen) | **v0.3:** **11,364 real 3D AutoDock Vina runs** across 4 experimental GPCRs + **75 strict zero-leakage Bemis–Murcko scaffold-CV models** (`19,440` compounds) + honest live openFDA FAERS + **v0.2 live `CellGemma` blind-SMILES audit** + **v0.3 `Boltz-2` (`v2.2.1`, MIT) 92-complex GPU flexible 3D co-folding head-to-head** (honest benchmark on `n=70` ChEMBL `MRGPRX2`: Rigid Vina `AUC 0.657` vs Boltz-2 `ipTM 0.614` / `pIC50 0.577` / `P 0.552`; Consensus `AUC 0.668, p=0.0079`; Vina↔Boltz-2 `ρ=+0.449, p=7.2×10⁻⁶`; independently flagged `Fluorescein` & filtered `Methyltestosterone`/`Testosterone`/`Zoliflodacin`) + Rigid-vs-Flexible `3Dmol.js` toggle. |
| 07 | [`07-cellgemma-stress-test`](./07-cellgemma-stress-test) | **v2.1 (Preprint PDF + [Zenodo DOI `10.5281/zenodo.24974249`](https://doi.org/10.5281/zenodo.24974249), 10 Experiments, 9 Figures):** **805 live native `torch.bfloat16` GPU runs** (`324` Tesla T4 + `308` L4 wet-lab/KG-swap + **`173` full untruncated `2,048`-tok `<eos>` sweeps spanning 100% of all 3 wet-lab suites**) + **>1,250 white-box 42-layer & 16-head forward passes** of `google/cellgemma-e4b`: `40/40` SMILES wins (`SDI = +0.615`, `p = 1.82×10⁻¹²`), **dual-route `1.76×` super-additive `L29` causal circuit (`+67.8%`, `211×` local max; direct-SMILES `L29.H2 +15.0%` + `Source:`-relay `L29.H6 +14.6%`; `ρ = +0.84, p = 3.9×10⁻⁵`)**, BPE bracket artifact (`148.8×` vs chirality), `L23` dose probe (`R² = +0.722`), PBMC `CD3+` `+IGKC` ambient-RNA ablation (`Rank #2→#1`), **Stage-2 `BatchNorm1d` sign-inversion trap (`4/5` decoders flip at `160` tok, `0/7` at `<eos>`)**, **100% OOD `Adamson 2016` (`36/36` untruncated: Strong-26 Top-20 dir `82.5% vs 72.5%`, `p = 0.029`, self-KD `16/36`; Weak-10 hallucinates `4.1×` L2)**, **`Norman 2019` (`30/30` untruncated loses `0/30` to linear additivity, `r = 0.794 vs 0.848, p = 1.86×10⁻⁹`; `88.8%` main vs `34.9%` epistasis; STRING-KG wins `11/12, p = 0.0034`)**, & **`SciPlex 3` (`96/96` untruncated: 100% OOD `LODO Ridge` wins `96/96`, `0.455 vs 0.054, p = 1.78×10⁻¹⁷`)** + 9-tab browser audit explorer. |
| 08 | [`08-cholu-mechanistic-atlas`](./08-cholu-mechanistic-atlas) | **v1.1 (Peer-Review Hardened Preprint PDF + 7 Figures + 7-Tab 3D Web Atlas):** Multi-modal resolution of the Two-Axis Pathobiology of Cholinergic Urticaria across **6 human GEO cohorts (`48,055` single cells + `56` biopsies)** (subtype-stratified `GSE305684` removing 115-fold Clear/Dark flip: within-Dark `61` UP proteotoxic / `XBP1`↓, within-Clear `HSPB1`/`HSPA6`↑ / `HSPA5`↓; sender-only 1,000-perm `GSE130973` BH-FDR `<0.05`; forensic `GSE193125` `OR51A7 −5.89 log2FC` audit; CSU orthogonality), **FinnGen R12** (`21.3M` SNPs, `λ_GC=1.0094`, 110–310× gap, inverse-variance zero-overlap after removing 14 selection-leaked loci & collapsing extended MHC: `40` common loci `r=+0.325, IVW p=0.0066`; `39` non-MHC `p=0.038`; `5` GWS `IVW p=0.032`), **GTEx v8** (`DCD`, `KRT77`, `FCER1A`, `MRGPRX2` `#1/54` in Skin), **21.05M openFDA FAERS × `Ki`-prioritized ChEMBL** (`CHRM3` sweat-shutdown non-urticaria `n=26, ρ=+0.414, p=0.036` vs. null hyperhidrosis `p=0.775`; `Olanzapine` 18.6× / `Clozapine` 13.1×; `n=10` verified CholU trials excl. `NCT01916967`; 0 Axis B trials), **114 GPU `Boltz-2` 3D complexes** (NW-aligned pan-*Malassezia* `MGL_1304` all `<0.65 Å` + 3D topology PPI QA + `n=37` ChEMBL `ρ=+0.845, AUROC=0.926`), & **5-ODE peri-eccrine scenario model** (PPB-corrected `C_free` incl. `Carebastine`, dual `RemIND`-eligible `68.9% → 100%` vs. unrestricted `54.4% → 92.0%`, pure `τ=36 h` granule depletion, 14-param `N=2,000` LHS `100%` sign preservation). |
| 09 | [`09-eccrine-neuro-rescue`](./09-eccrine-neuro-rescue) | **v1.1 (Peer-Review Hardened Preprint PDF + 7 Figures + 6-Tab 3D MD Web Atlas):** End-to-end Axis B hypohidrotic CholU, dermal-mass-audited hyperkeratosis, and no-wheal cholinergic stinging investigation across **human ichthyosis (`GSE192832`, `n=94`)** (dermal-mass `COL1A1`/`COL1A2`/`DCN` exposes `4.6×` epidermal `AQP5` confounding; `CHRM3`/`KRT77` attenuate to `NS` while `DCD −1.76` & `PIP −1.84` show nominal loss `BH-FDR=0.093` orthogonal to Axis B1 `ρ=−0.135`), **2,898 human DRG neurons/nuclei** (leak-free held-out `n=61` non-gating genes `Δρ=+0.8106, p=2.46×10⁻¹⁵, 78.7%` concordant; `HRH1`-low `CHRM3`-minimal `hPEP.CHRNA7`/`TRPV1` + `12/15` max-7-perm edges incl. `TPSAB1→PAR2 6.51×`, `PTGES3†→PTGER3`, `HPGDS†→PTGDR`, vascular endothelial `CALCA/B→CALCRL+RAMP1`), **live SigCom LINCS L1000 (`64/61` & `80/80` size-matched random controls)** (`0` dual B1+B2; `SB-242235` & `Losmapimod` both `0/5` random hits), **21.05M raw FAERS (`n=70`, mutually-exclusive `Memantine` controls)** (`Amitriptyline 6.44×` vs `Pregabalin 1.01×` / `Lidocaine 0.95×`; `Rivastigmine` `0.76×` vs `Memantine 7.75×` while `Donepezil` retains `1.46×, p=1.16×10⁻⁸` excess vs clean `Pilocarpine 0.85×`), **265 GPU `Boltz-2` complexes (`232/265` stereospecific, `100%` CIF archival)** (`8E9Z` vs `4MQT` `14/14` vs `7/15` vestibule; strict supralid `BQCA` `1/30`, `0/8` congeneric antagonists; diverse `CHRM3 Ki` `n=8, ρ=+0.76, p=0.028` & 3-tier sweat safety; **`70/111 = 63.1%` 3D chiral-inversion audit without `--use_potentials`**), & **`180.0 ns` stereo+covalently verified (`9/12`; `220.0 ns` cov-verified `11/12`; `2` Boltz-2 chiral-inverted; `1` quarantined `ACh` aziridinium+chiral bug fixed in `scripts/04`–`05`) exploratory `OpenMM 8.2 CUDA` MD** (`0.00` severe clashes, `8/9` `<3.5 Å`, MW `r=−0.967` & neutral-protonation audited). |

