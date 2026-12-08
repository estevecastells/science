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

### 1. Open-Scholar Preprint & Publication Pipeline (`bioRxiv` / `ChemRxiv` / `arXiv` / `Zenodo` DOI → Peer-Reviewed Journals)
- **Pilot completed on [`07-cellgemma-stress-test`](./07-cellgemma-stress-test):** Camera-ready 19-page `bioRxiv` Preprint PDF, schema-validated `CITATION.cff`, automated GitHub Release `v2.1.0-cellgemma-audit` → permanent Zenodo Archive DOI ([`10.5281/zenodo.24974249`](https://doi.org/10.5281/zenodo.24974249)), and `bioRxiv` submission completed.
- **Next steps:** Peer-reviewed journal formatting & submission (`Bioinformatics`, `PLOS Computational Biology`, `Nature Machine Intelligence`, or `Patterns`), ORCID/Google Scholar indexing, and extending the same pipeline to [`08-cholu-mechanistic-atlas`](#2-08-cholu-mechanistic-atlas--multi-omics-3d-structural--biophysical-atlas-of-cholinergic-urticaria) and [`06-mrgprx2-virtual-screen`](./06-mrgprx2-virtual-screen).

### 2. `08-cholu-mechanistic-atlas` — Multi-Omics, 3D Structural & Biophysical Atlas of Cholinergic Urticaria (Paper #2)
- **Core scientific question:** Why do ~30–42% of cholinergic urticaria (`CholU`) patients remain refractory even to potent Phase III FcεRI/BTK inhibition (`remibrutinib`, `58.2%` response in CholU vs. `83.3%` in cold urticaria at Week 52) and anti-IgE (`omalizumab`), and what separates sweat-allergy (`MGL_1304` / FcεRI-BTK) endotypes from hypohidrotic / ACh-overflow (`CHRM3`↓ / `MRGPRX2` / neuro-mast-cell) endotypes?
- **Planned 5-pillar public-data architecture (100% real public datasets, targeting `bioRxiv` + *Allergy* / *JACI* / *JID* / *PLOS Comp Biol*):**
  1. **Human Eccrine Sweat-Gland & Skin Spatial Multi-Omics:** Re-analysis of human hidrotic vs. anhidrotic eccrine sweat-gland RNA-seq (`NCBI GEO GSE193125`) integrated with adult human skin `scRNA-seq` + 10x Visium spatial transcriptomics to build the first peri-eccrine gland (`DCD`/`PIP`/`KRT77`) ↔ dermal mast-cell (`TPSAB1`/`FCER1A`/`MRGPRX2`) ligand–receptor & tight-junction (`CLDN3`/`OCLN`/`CHRM3`/`AQP5`) communication map.
  2. **Population Genetics & Power Audit:** Systematic evaluation of `FinnGen` (`L12_URTICA_CHOLINERG` / ICD-10 `L50.5`), `GWAS Catalog` urticaria/atopy/anhidrosis loci, and `GTEx` Human Skin eQTLs (with transparent statistical-power auditing).
  3. **3D Structural Dissection of the Fungal Sweat Allergen `MGL_1304` & Dual-Axis Pharmacology (`Boltz-2` GPU):** First 3D structural cleavage (`29 kDa` precursor → `17 kDa` mature IgE-binding core), conformational B-cell epitope, and *Malassezia* cross-species structural homology map of `MGL_1304`, paired with a 3D structural selectivity matrix across `BTK`, `MRGPRX2`, `CHRM3`, and `HRH1`.
  4. **Real-World Pharmacovigilance (`openFDA FAERS` × `ChEMBL`):** Quantitative audit across 21M+ FDA FAERS reports testing whether drug `CHRM3` antagonism (`ChEMBL pKi`) predicts real-world drug-induced anhidrosis/hypohidrosis and cholinergic urticaria reporting odds ratios (`ROR`) — quantifying the anticholinergic antihistamine paradox.
  5. **Coupled Peri-Eccrine Biophysical Threshold Model (ODE/PDE):** Mathematical model linking core-temperature rise, sudomotor ACh burst, eccrine `CHRM3` uptake vs. `AChE` clearance, ductal `MGL_1304` leak, and dermal mast-cell degranulation — mapping the bifurcation boundary between Axis A (BTK/IgE-sensitive) and Axis B (ACh-spillover/`MRGPRX2`/BTK-refractory) phenotypes.

### 3. `09-ref-ranges` — Context-Adjusted Reference Atlas for Everyday Lab Outliers
- **Core question:** Which routine blood tests routinely trigger false clinical alarms because population cutoffs ignore germline genetics, ancestry, muscle mass, or sampling time?
- **Initial modules (GWAS Catalog + gnomAD v4.1 + NHANES):**
  - **Duffy-null (`ACKR1`) benign ethnic neutropenia** (low baseline neutrophils without increased infection risk).
  - **`UGT1A1*28` (Gilbert's syndrome)** benign unconjugated bilirubin elevation.
  - **Creatinine vs. lean mass / creatine intake** (cystatin C discrepancy modeling).
  - **Red-cell lifespan variants (`G6PD`, hemoglobinopathies)** shifting `HbA1c` independently of true glycemia.
  - **Circadian sampling bias** in morning vs. afternoon cortisol, testosterone, TSH, and serum iron.

### 4. `10-histamine-kinetics` — Stress-Testing the "Histamine Bucket" Hypothesis with Hard Enzymology
- **Core question:** Separate rigorous biochemistry from internet folklore by modeling `DAO` (`AOC1`) and `HNMT` enzyme kinetics, population allele frequencies in gnomAD v4.1 across 5 world ancestries, and published clinical challenge thresholds.

---

## P1 — Deep-Dive Pipeline

### 5. `11-enamel-whitening-physics` — Enamel Optics, Abrasivity (`RDA`/`PCR`) & Remineralization Chemistry
- **Core question:** Why do some "whitening" toothpastes gradually make teeth look *more* yellow over time (thinning translucent enamel via high `RDA` abrasives to expose underlying yellow dentin), while low-RDA formulations pair optical/anti-stain chemistry (`PVP`, polyphosphates, perlite) with **nano-hydroxyapatite (`n-HAp`)** and fluoride remineralization?
- **Planned modules:**
  - Public **RDA (Relative Dentin Abrasivity) vs. PCR (Pellicle Cleaning Ratio)** evidence database across major EU/US toothpaste formulations (including low-RDA nano-HAp + phosphate systems vs. charcoal/high-RDA whitening pastes).
  - Optical Kubelka–Munk enamel-translucency vs. dentin-yellowness model (how enamel thickness loss in µm shifts `CIE L*a*b*` yellowness `b*`).
  - Salivary pH / critical-pH demineralization kinetics (`pH 5.5` hydroxyapatite vs. `pH 4.5` fluorapatite) + 100% browser-local toothpaste INCI & RDA comparator.

### 6. `12-neuroimmune-stress-axis` — Cutaneous Neuro-Immune Stress Signaling, Pleiotropy & N-of-1 Confounder Separation
- **Core question:** How does chronic psychological/autonomic stress translate into peripheral skin, nerve, and musculoskeletal symptoms — and where does real neuro-immune amplification end and confounding/coincidence begin?
- **Planned modules:**
  - **GTEx v2 54-tissue stress–itch co-expression atlas:** Quantify how peripheral HPA-axis & glucocorticoid-resistance genes (`CRHR1`, `NR3C1`, `FKBP5`, `ADRB2`, `TAC1`, `NGF`) co-express with histaminergic vs. non-histaminergic itch/mast-cell modules (`HRH1`, `MRGPRX2`, `FCER1A`, `IL31RA`, `TRPV1`, `TRPA1`) in Human Skin vs. colon/gut, skeletal muscle, and vascular tissues.
  - **Neuro-immune target trial audit (Open Targets + ChEMBL + ClinicalTrials):** Compare why single-target neuropeptide blockers (e.g., `NK1R`/`TACR1` antagonists) showed mixed Phase 3 outcomes in chronic pruritus relative to `MRGPRX2`, `IL-31`, and `JAK` branches.
  - **GWAS Catalog pleiotropy test:** Measure shared genetic architecture ("systemic gain knob") vs. organ-specific risk loci across chronic back pain, IBS, migraine, urticaria/pruritus, and stress-reactivity traits.
  - **Browser-local N-of-1 Lag & Confounder Analyzer:** 100% local time-series tool testing discordant days and separating true stress lag (immediate sympathetic reflex vs. next-morning sleep/cortisol shift vs. multi-day load) from riding confounders (ambient heat, exertion, caffeine, sleep debt).

### 7. `13-regulatory-audit` — Non-Coding Variant Attribution Across Our Target Loci
- **Core question:** Across top GWAS loci from `01-glycoref`, `02-cholu`, `03-nocturnal-dryness`, and `04-meibomian-lipid-film`, separate true causal regulatory variants from linkage-disequilibrium (LD) bystanders using ENCODE cCREs, GTEx eQTLs, conservation, and deep-learning regulatory models.

### 8. `03-nocturnal-dryness` v0.2 — GTEx eQTL & `FUT2` Salivary Mucin Hydration Analysis
- Test whether `FUT2` secretor status or `AQP5`/`MUC5B` eQTLs modulate baseline salivary mucin viscosity/expression in GTEx Minor Salivary Gland, and expand the ChEMBL `CHRM3` audit to 60+ common evening medications (antihypertensives, decongestants, bronchodilators, sleep aids).

### 9. `01-glycoref` v0.5 — External Prospective Clinical Benchmark & LaTeX Preprint Build
- Compile [`01-glycoref/MANUSCRIPT.md`](./01-glycoref/MANUSCRIPT.md) to submission-ready PDF/LaTeX via the Open-Scholar pipeline and integrate structured feedback from clinical biochemists and statistical geneticists.

---

## P2 — Infrastructure & Community

### 10. Automated Reproducibility CI (GitHub Actions)
- Run `pytest` across all packages, verify JS syntax & link integrity under `docs/`, validate `SHA256SUMS.txt` provenance manifests, and guard against accidental large binaries on every push/PR.

### 11. Interactive Visual Explainers ("Distill-Style" Open Medicine)
- Pair technical preprints with scannable, jargon-free visual essays on `estevecastells.github.io/science/`.

### 12. Structured Expert Review Workflow (`CONTRIBUTING.md` & Issue Templates)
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
| 07 | [`07-cellgemma-stress-test`](./07-cellgemma-stress-test) | **v2.1 (`bioRxiv` Preprint + [Zenodo DOI `10.5281/zenodo.24974249`](https://doi.org/10.5281/zenodo.24974249), 10 Experiments, 9 Figures):** **805 live native `torch.bfloat16` GPU runs** (`324` Tesla T4 + `308` L4 wet-lab/KG-swap + **`173` full untruncated `2,048`-tok `<eos>` sweeps spanning 100% of all 3 wet-lab suites**) + **>1,250 white-box 42-layer & 16-head forward passes** of `google/cellgemma-e4b`: `40/40` SMILES wins (`SDI = +0.615`, `p = 1.82×10⁻¹²`), **dual-route `1.76×` super-additive `L29` causal circuit (`+67.8%`, `211×` local max; direct-SMILES `L29.H2 +15.0%` + `Source:`-relay `L29.H6 +14.6%`; `ρ = +0.84, p = 3.9×10⁻⁵`)**, BPE bracket artifact (`148.8×` vs chirality), `L23` dose probe (`R² = +0.722`), PBMC `CD3+` `+IGKC` ambient-RNA ablation (`Rank #2→#1`), **Stage-2 `BatchNorm1d` sign-inversion trap (`4/5` decoders flip at `160` tok, `0/7` at `<eos>`)**, **100% OOD `Adamson 2016` (`36/36` untruncated: Strong-26 Top-20 dir `82.5% vs 72.5%`, `p = 0.029`, self-KD `16/36`; Weak-10 hallucinates `4.1×` L2)**, **`Norman 2019` (`30/30` untruncated loses `0/30` to linear additivity, `r = 0.794 vs 0.848, p = 1.86×10⁻⁹`; `88.8%` main vs `34.9%` epistasis; STRING-KG wins `11/12, p = 0.0034`)**, & **`SciPlex 3` (`96/96` untruncated: 100% OOD `LODO Ridge` wins `96/96`, `0.455 vs 0.054, p = 1.78×10⁻¹⁷`)** + 9-tab browser audit explorer. |
