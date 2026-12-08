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

### 1. Open-Scholar Preprint & Publication Pipeline (`bioRxiv` / `ChemRxiv` / `arXiv` / `Zenodo` DOI)
- **Core goal:** Turn our strongest verified investigations (starting with [`01-glycoref`](./01-glycoref) and [`06-mrgprx2-virtual-screen`](./06-mrgprx2-virtual-screen)) into peer-citable preprints indexed on **Google Scholar**, **Europe PMC**, and **ORCID**.
- **Architecture:**
  - Standardized LaTeX / Quarto manuscript template (`MANUSCRIPT.md` → camera-ready PDF + BibTeX + supplementary reproducibility tables).
  - Automated `CITATION.cff` + **GitHub Releases → Zenodo DOI** minting for permanent citable software/data snapshots.
  - Venue routing matrix & submission checklist: **`bioRxiv` / `medRxiv`** (genomics/biomarkers — no endorsement required, direct Google Scholar/Europe PMC indexing), **`ChemRxiv`** (computational chemistry / 3D docking / ML), and **`arXiv` (`q-bio`)** (quantitative biophysics / modeling, with endorsement workflow).
  - Pre-submission scientific rigor audit: COIs, public-data provenance, AI-disclosure statement per venue policy, statistical power/negative-result transparency, and containerized reproduction check.

### 2. `07-ref-ranges` — Context-Adjusted Reference Atlas for Everyday Lab Outliers
- **Core question:** Which routine blood tests routinely trigger false clinical alarms because population cutoffs ignore germline genetics, ancestry, muscle mass, or sampling time?
- **Initial modules (GWAS Catalog + gnomAD v4.1 + NHANES):**
  - **Duffy-null (`ACKR1`) benign ethnic neutropenia** (low baseline neutrophils without increased infection risk).
  - **`UGT1A1*28` (Gilbert's syndrome)** benign unconjugated bilirubin elevation.
  - **Creatinine vs. lean mass / creatine intake** (cystatin C discrepancy modeling).
  - **Red-cell lifespan variants (`G6PD`, hemoglobinopathies)** shifting `HbA1c` independently of true glycemia.
  - **Circadian sampling bias** in morning vs. afternoon cortisol, testosterone, TSH, and serum iron.

### 3. `08-histamine-kinetics` — Stress-Testing the "Histamine Bucket" Hypothesis with Hard Enzymology
- **Core question:** Separate rigorous biochemistry from internet folklore by modeling `DAO` (`AOC1`) and `HNMT` enzyme kinetics, population allele frequencies in gnomAD v4.1 across 5 world ancestries, and published clinical challenge thresholds.

---

## P1 — Deep-Dive Pipeline

### 4. `09-enamel-whitening-physics` — Enamel Optics, Abrasivity (`RDA`/`PCR`) & Remineralization Chemistry
- **Core question:** Why do some "whitening" toothpastes gradually make teeth look *more* yellow over time (thinning translucent enamel via high `RDA` abrasives to expose underlying yellow dentin), while low-RDA formulations pair optical/anti-stain chemistry (`PVP`, polyphosphates, perlite) with **nano-hydroxyapatite (`n-HAp`)** and fluoride remineralization?
- **Planned modules:**
  - Public **RDA (Relative Dentin Abrasivity) vs. PCR (Pellicle Cleaning Ratio)** evidence database across major EU/US toothpaste formulations (including low-RDA nano-HAp + phosphate systems vs. charcoal/high-RDA whitening pastes).
  - Optical Kubelka–Munk enamel-translucency vs. dentin-yellowness model (how enamel thickness loss in µm shifts `CIE L*a*b*` yellowness `b*`).
  - Salivary pH / critical-pH demineralization kinetics (`pH 5.5` hydroxyapatite vs. `pH 4.5` fluorapatite) + 100% browser-local toothpaste INCI & RDA comparator.

### 5. `10-neuroimmune-stress-axis` — Cutaneous Neuro-Immune Stress Signaling, Pleiotropy & N-of-1 Confounder Separation
- **Core question:** How does chronic psychological/autonomic stress translate into peripheral skin, nerve, and musculoskeletal symptoms — and where does real neuro-immune amplification end and confounding/coincidence begin?
- **Planned modules:**
  - **GTEx v2 54-tissue stress–itch co-expression atlas:** Quantify how peripheral HPA-axis & glucocorticoid-resistance genes (`CRHR1`, `NR3C1`, `FKBP5`, `ADRB2`, `TAC1`, `NGF`) co-express with histaminergic vs. non-histaminergic itch/mast-cell modules (`HRH1`, `MRGPRX2`, `FCER1A`, `IL31RA`, `TRPV1`, `TRPA1`) in Human Skin vs. colon/gut, skeletal muscle, and vascular tissues.
  - **Neuro-immune target trial audit (Open Targets + ChEMBL + ClinicalTrials):** Compare why single-target neuropeptide blockers (e.g., `NK1R`/`TACR1` antagonists) showed mixed Phase 3 outcomes in chronic pruritus relative to `MRGPRX2`, `IL-31`, and `JAK` branches.
  - **GWAS Catalog pleiotropy test:** Measure shared genetic architecture ("systemic gain knob") vs. organ-specific risk loci across chronic back pain, IBS, migraine, urticaria/pruritus, and stress-reactivity traits.
  - **Browser-local N-of-1 Lag & Confounder Analyzer:** 100% local time-series tool testing discordant days and separating true stress lag (immediate sympathetic reflex vs. next-morning sleep/cortisol shift vs. multi-day load) from riding confounders (ambient heat, exertion, caffeine, sleep debt).

### 6. `11-regulatory-audit` — Non-Coding Variant Attribution Across Our Target Loci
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
| 07 | [`07-cellgemma-stress-test`](./07-cellgemma-stress-test) | **v2.0 (`bioRxiv` Preprint Draft, 10 Experiments, 8 Figures):** **654 live native `torch.bfloat16` GPU runs** (`324` Tesla T4 + `308` L4 wet-lab/KG-swap + `22` L4 untruncated `2,048`-tok `<eos>` controls) + **>1,000 white-box 42-layer forward passes** of `google/cellgemma-e4b`: `40/40` SMILES causal wins (`SDI = +0.615`, `p = 1.82×10⁻¹²`), **single-layer `L29` causal bottleneck (`+67.8% ± 5.4%`, `211×` max local layer; `L29.H2 = 24.7%`; Name KO `0.997` vs SMILES KO `0.713`)**, BPE bracket tokenization (`148.8×` vs `@↔@@` chirality), 42-layer dose probe (`L23 R² = +0.722`), PBMC `CD3+` `+IGKC` ambient-RNA ablation (`Rank #2→#1`), **upstream Stage-2 `BatchNorm1d` truncation sign-inversion trap (`4/5` decoders flip at `160` tok, `k562` `7/7`, `0/7` across all `5/5` at natural `<eos>`)**, **100% OOD `Adamson 2016`** (`83.7%` strong UPR sign acc; `2,048`-tok `HSPA5 r = 0.478`, null `HYOU1` hallucination `L2 = 7.94`), **in-distribution `Norman 2019`** (`93.8%` additive double-counting vs `32.3%` true epistasis, `p = 2.13×10⁻⁶`; **CRISPRa STRING-KG beats Symbol `11/12`, `p = 0.0034`**), & **`SciPlex 3` vs 100% OOD `LODO Ridge`** (`0.455` vs `0.055`, `p = 1.78×10⁻¹⁷`, winning `6/6` even at `2,048` tok) + 9-tab browser audit explorer. |
