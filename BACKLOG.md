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

### 1. `04-meibomian-lipid-film` — Evaporative Dry Eye & Meibomian Gland Dysfunction (MGD) *(New Investigation)*
- **Core question:** Why do eyelid oil glands clog so that tears evaporate 3×–10× faster, what heat-transfer & lipid-melting physics explain why quick warm washcloths underperform sustained `40–42°C` heat, and which emerging pharmacology targets (`SOAT1`, `PPARG`, `ELOVL4`, `AWAT2`, keratolysis, `perfluorohexyloctane`) address the root mechanical bottleneck instead of merely wetting the surface?
- **Quantitative / Open-Science Plan:**
  1. **Eyelid heat-transfer & lipid phase-transition model:** Model 1D thermal conduction through eyelid tissue against Borchman/Blackie meibum melting curves (`~32–34°C` healthy vs. `40–42°C+` obstructed MGD meibum) to compare washcloth cooling decay vs. sustained thermal masks / clinical pulsation, coupled to a tear-evaporation simulator (ambient RH × airflow × screen blink-rate drop × lipid-layer thickness).
  2. **Open Targets v4 + ChEMBL meibogenesis & MGD drug audit:** Map clinical candidates and druggability across the 4 MGD failure modes: lipid biosynthesis/fluidity (`PPARG`, `SOAT1`, `ELOVL4`, `AWAT2`, `AR`), ductal hyperkeratinization (e.g., selenium-sulfide keratolysis `AZR-MD-001`), external anti-evaporation shields (`perfluorohexyloctane`), and *Demodex* lid-margin inflammation (`lotilaner`), plus systemic drugs that suppress tear/meibum output.
  3. **Browser-local Tear-Evaporation Simulator & N-of-1 Comfort Tracker:** Let users test safe, non-pharmacological environmental/routine variables (room humidity, screen blink breaks, sustained warm-compress timing, lid hygiene) strictly in browser `localStorage` and export structured logs for their ophthalmologist/optometrist.

### 2. `05-ref-ranges` — Context-Adjusted Reference Atlas for Everyday Lab Outliers
- **Core question:** Which routine blood tests routinely trigger false clinical alarms because population cutoffs ignore germline genetics, ancestry, muscle mass, or sampling time?
- **Initial modules (GWAS Catalog + gnomAD v4.1 + NHANES):**
  - **Duffy-null (`ACKR1`) benign ethnic neutropenia** (low baseline neutrophils without increased infection risk).
  - **`UGT1A1*28` (Gilbert's syndrome)** benign unconjugated bilirubin elevation.
  - **Creatinine vs. lean mass / creatine intake** (cystatin C discrepancy modeling).
  - **Red-cell lifespan variants (`G6PD`, hemoglobinopathies)** shifting `HbA1c` independently of true glycemia.
  - **Circadian sampling bias** in morning vs. afternoon cortisol, testosterone, TSH, and serum iron.

### 3. `06-circadian-immune` — Why Allergy, Urticaria & Pruritus Flare at Night
- **Core question:** Quantify how peripheral circadian clock genes (`BMAL1`, `CLOCK`, `PER2`) in mast cells, evening cortisol nadir, and nocturnal skin-temperature / transepidermal water-loss (TEWL) rhythms synchronize nighttime flares—and review chronopharmacology timing data.

### 4. `07-histamine-kinetics` — Stress-Testing the "Histamine Bucket" Hypothesis with Hard Enzymology
- **Core question:** Separate rigorous biochemistry from internet folklore by modeling `DAO` (`AOC1`) and `HNMT` enzyme kinetics, population allele frequencies in gnomAD v4.1 across 5 world ancestries, and published clinical challenge thresholds.

---

## P1 — Deep-Dive Pipeline

### 5. `08-regulatory-audit` — Non-Coding Variant Attribution Across Our Target Loci
- **Core question:** Across top GWAS loci from `01-glycoref`, `02-cholu`, `03-nocturnal-dryness`, and `04-meibomian-lipid-film`, separate true causal regulatory variants from linkage-disequilibrium (LD) bystanders using ENCODE cCREs, GTEx eQTLs, conservation, and deep-learning regulatory models.

### 6. `03-nocturnal-dryness` v0.2 — GTEx eQTL & `FUT2` Salivary Mucin Hydration Analysis
- Test whether `FUT2` secretor status or `AQP5`/`MUC5B` eQTLs modulate baseline salivary mucin viscosity/expression in GTEx Minor Salivary Gland, and expand the ChEMBL `CHRM3` audit to 60+ common evening medications (antihypertensives, decongestants, bronchodilators, sleep aids).

### 7. `01-glycoref` v0.5 — External Prospective Clinical Benchmark & LaTeX Preprint Build
- Compile [`01-glycoref/MANUSCRIPT.md`](./01-glycoref/MANUSCRIPT.md) to submission-ready PDF/LaTeX and integrate structured feedback from clinical biochemists and statistical geneticists.

---

## P2 — Infrastructure & Community

### 8. Automated Reproducibility CI (GitHub Actions)
- Run `pytest` across all packages, verify JS syntax & link integrity under `docs/`, validate `SHA256SUMS.txt` provenance manifests, and guard against accidental large binaries on every push/PR.

### 9. Interactive Visual Explainers ("Distill-Style" Open Medicine)
- Pair technical preprints with scannable, jargon-free visual essays on `estevecastells.github.io/science/`.

### 10. Structured Expert Review Workflow (`CONTRIBUTING.md` & Issue Templates)
- Lightweight GitHub issue templates (*"Report a biological/statistical flaw"*, *"Suggest a public dataset"*, *"Propose a new investigation"*).

---

## Shipped So Far

| # | Investigation | Milestones Shipped |
|---|---|---|
| 01 | [`01-glycoref`](./01-glycoref) | **v0.4:** 14 GWAS studies → 807k gnomAD rare variants + South Asian `FUT2` blind spot → **2,504 real phased 1000G genomes** + preprint draft → **7 biomarkers** (`CEA`, `CA 19-9`, `AFP`, `CA 125`, `CA 15-3`, `ALP`, `AMY1` amylase) + 100% browser-local 23andMe/Ancestry/VCF drag-and-drop parser + `SHA256SUMS.txt`. |
| 02 | [`02-cholu`](./02-cholu) | **v0.2:** Live Open Targets v4 + ChEMBL 18-target network (3-vs-36 CholU evidence gap & 0–1 safety-flag sweet spot) + live N-of-1 trigger/sweat logger + **v0.2 ChEMBL chemical-space peripheral-restriction audit** (`BTK` 82%, `MRGPRX2` 71% vs. `HRH4` 11%, `HRH1` 29%) & **GTEx v2 tissue selectivity** (`MRGPRX2 = 0.000 TPM` in Brain Cortex!). |
| 03 | [`03-nocturnal-dryness`](./03-nocturnal-dryness) | **v0.1:** Psychrometric **nocturnal evaporation vs. 90% saliva-shutdown simulator** + live **ChEMBL `CHRM3` dry-mouth drug audit** across 29 evening drugs (exposing 2nd-gen `desloratadine 95 nM` & `ebastine 137 nM` vs. clean `cetirizine`/`fexofenadine`) + **GTEx v2 salivary bridge** (`FUT2` #1 tissue in body = Minor Salivary Gland `75.5 TPM`) + live local N-of-1 debugger. |
