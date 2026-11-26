# Research Backlog & Roadmap

A living, prioritized backlog of open-science investigations, model upgrades, and browser-local tools planned for [`estevecastells/science`](https://github.com/estevecastells/science).

Every item follows the same operating rules: **real public datasets only**, **reproducible code**, **zero unexplained jargon in public summaries**, **local-first privacy**, and **strict research/educational boundaries** (never clinical advice).

Want to critique a hypothesis, point to a better dataset, or co-author an investigation? Open an Issue or PR.

---

## Priority Legend

- **P0 — Up Next:** Active next investigations and high-leverage upgrades to shipped projects.
- **P1 — High-Impact Pipeline:** Everyday, under-engineered clinical and physiological puzzles with strong public data availability.
- **P2 — Infrastructure & Moonshots:** Cross-repo automation, interactive explainers, and community peer-review workflows.

---

## P0 — Up Next

### 1. `03-nocturnal-dryness` — Euhydrated Nocturnal Xerostomia & Thirst–Hydration Dissociation *(New Investigation)*
- **Core question:** Why do fully hydrated individuals (normal plasma osmolality, zero systemic water deficit) repeatedly experience intense mouth/throat dryness or an urge to drink at night?
- **Mechanistic hypotheses to quantify:**
  1. **Circadian salivary shutdown vs. evaporative loss:** Unstimulated salivary flow drops ~85–95% during sleep (circadian nadir), leaving almost zero margin against evaporative airflow whenever supine nasal resistance triggers partial mouth breathing or bedroom relative humidity falls below ~40%.
  2. **Predictive thirst signaling (the "false hydration alarm"):** Modern neurobiology (Knight/Zimmerman *Nature* 2016, 2019; Bourque/Gizowski *Nature* 2016) demonstrates that the brain's lamina terminalis (`SFO`/`OVLT`) runs a *feedforward* loop driven by oropharyngeal dryness/cooling sensors and clock-driven vasopressin—meaning local oral desiccation feels like systemic thirst even when blood hydration is completely normal.
  3. **Hidden antimuscarinic (`CHRM3`) drug tax:** Quantify off-target `CHRM3` binding affinity (`pChEMBL` / Ki) and nocturnal peak-concentration timing across common evening OTC & prescription medications (first- and second-generation H1 antihistamines, nasal decongestants, reflux drugs, SSRIs, antihypertensives) using ChEMBL and Open Targets.
  4. **Shared exocrine & mucin biology across this repo:** Map GTEx salivary-gland expression and gnomAD variation across `CHRM3` and `AQP5` (the exact cholinergic fluid-secretion axis shared with eccrine sweat glands in [`02-cholu`](./02-cholu)) plus salivary mucins `MUC5B`/`MUC7` and `FUT2` (the secretor fucosylation gene central to [`01-glycoref`](./01-glycoref) that shapes the water-retaining oral mucosal pellicle).
- **Planned deliverables:**
  - Open-source biophysical evaporation model (salivary flow rate × bedroom temperature/RH × oral-breathing fraction → time-to-desiccation).
  - Live ChEMBL antimuscarinic off-target score table for common evening medications.
  - 100% browser-local N-of-1 Nocturnal Dryness Debugger (`docs/nocturnal-dryness/`) to test safe environmental/mechanical levers (bedroom RH, sleep posture, nasal patency, evening timing) one variable at a time without conflating mucosal dryness with systemic dehydration.

### 2. `01-glycoref` v0.4 — Client-Side DNA Parsing + Full Panel in Browser + Preprint Polish
- **Client-side genotype import:** Add 100% local, offline drag-and-drop parsing of 23andMe / AncestryDNA `.txt` and `.vcf` files directly inside [`docs/glycoref/`](https://estevecastells.github.io/science/glycoref/) (runs purely in browser memory—zero network upload).
- **Web parity with v0.3 CLI:** Expose the full 6-marker deCODE panel (`AFP`, `CA 125`, `CA 15-3`, `ALP` alongside `CEA`/`CA 19-9`) and the `AMY1` diploid copy-number serum amylase baseline in the interactive web app.
- **Preprint readiness:** Audit [`01-glycoref/MANUSCRIPT.md`](./01-glycoref/MANUSCRIPT.md) references, add exact dataset SHA-256 checksums, and invite structured review from clinical biochemists and statistical geneticists.

### 3. `02-cholu` v0.2 — `MRGPRX2` / `HRH4` / `BTK` Chemical-Space & Tissue-Specificity Deep Dive
- **Druggability & CNS exclusion audit:** Analyze all 32 potent ChEMBL `MRGPRX2` ligands vs. `HRH4` and `BTK` scaffolds (QED, physicochemical properties, peripheral-restriction vs. brain penetration to avoid H1-style sedation).
- **Single-cell & regulatory expression:** Cross-reference GTEx skin/eccrine tissues and non-coding regulatory signals around prioritized CholU targets (`TSLP`, `HRH4`, `SIGLEC8`, `TRPV1`, `BTK`, `MRGPRX2`).

---

## P1 — High-Impact Pipeline

### 4. `04-ref-ranges` — Context-Adjusted Reference Atlas for Everyday Lab Outliers
- **Core question:** Which common routine blood markers routinely trigger false clinical alarms because population reference intervals ignore germline genetics, ancestry, muscle mass, or collection timing?
- **Initial candidate modules (all backed by public GWAS / gnomAD / NHANES data):**
  - **Duffy-null / `ACKR1` benign ethnic neutropenia** (low baseline neutrophils in African and Middle Eastern ancestries without increased infection risk).
  - **`UGT1A1*28` (Gilbert's syndrome)** benign unconjugated bilirubin elevation.
  - **Creatinine vs. lean mass / creatine intake** (cystatin C discrepancy modeling).
  - **Red-cell lifespan variants (`G6PD`, hemoglobinopathies)** distorting `HbA1c` independently of true glycemia.
  - **Circadian sampling bias** in cortisol, testosterone, TSH, and serum iron.

### 5. `05-circadian-immune` — Why Allergy, Urticaria & Pruritus Flare at Night
- **Core question:** Quantify how peripheral circadian clock genes (`BMAL1`, `CLOCK`, `PER2`) in mast cells, evening cortisol nadir, and nocturnal skin-temperature / transepidermal water-loss (TEWL) rhythms synchronize nighttime flares—and what chronopharmacology data exists for dosing timing.

### 6. `06-histamine-kinetics` — Stress-Testing the "Histamine Bucket" Hypothesis with Hard Enzymology
- **Core question:** Separate rigorous biochemistry from internet folklore by modeling `DAO` (`AOC1`) and `HNMT` enzyme kinetics, population allele frequencies in gnomAD v4.1 across world ancestries, and published clinical challenge thresholds.

### 7. `07-regulatory-audit` — Non-Coding Variant Attribution Across Our Target Loci
- **Core question:** For top GWAS hits in `01-glycoref`, `02-cholu`, and `03-nocturnal-dryness`, separate true causal regulatory variants from linkage-disequilibrium (LD) bystanders using ENCODE cCREs, GTEx eQTLs, evolutionary conservation, and deep-learning variant-effect models.

---

## P2 — Infrastructure & Moonshots

### 8. Automated Reproducibility CI (GitHub Actions)
- Run `pytest` across all investigation packages, verify JS syntax & link integrity under `docs/`, validate raw data manifest checksums, and guard against accidental large binaries on every PR/push.

### 9. Interactive Visual Explainers ("Distill-Style" Open Medicine)
- Pair every technical README/preprint with an interactive, zero-jargon visual essay on `estevecastells.github.io/science/` so both curious non-scientists and domain experts can stress-test the math live in the browser.

### 10. Structured Expert Review Workflow (`CONTRIBUTING.md` & Issue Templates)
- Add lightweight issue templates (*"Report a biological/statistical flaw"*, *"Suggest a public dataset"*, *"Propose a new investigation"*) so clinicians, bioinformaticians, and researchers can plug in fast.

---

## Shipped So Far

| # | Investigation | Key Milestones Shipped |
|---|---|---|
| 01 | [`01-glycoref`](./01-glycoref) | v0.1 GWAS catalog + 500k simulation → v0.2 807k gnomAD rare variants + South Asian `FUT2` blind spot + live web calculator → v0.3 validation on **2,504 real phased 1000G genomes**, preprint draft, 6-marker deCODE panel + `AMY1` amylase. |
| 02 | [`02-cholu`](./02-cholu) | v0.1 live Open Targets v4 + ChEMBL 18-target network audit (quantifying the 3-vs-36 CholU evidence gap & 0–1 safety-flag sweet spot) + live browser-local N-of-1 trigger/sweat logger. |
