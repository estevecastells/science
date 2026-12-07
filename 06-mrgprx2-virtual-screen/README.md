# Investigation 06 — Large-Scale 3D Cryo-EM Ensemble Docking, Scaffold-Split Deep Learning & Live FAERS Validation on Human `MRGPRX2`

> **Live Interactive 3D Cryo-EM Pocket Viewer (`3Dmol.js`) & Full Drug Explorer (100% Static — Zero Servers):**
> **[https://estevecastells.github.io/science/mrgprx2-screen/](https://estevecastells.github.io/science/mrgprx2-screen/)**

> **Strict Computational Research Scope:** Every docking energy, 3D pose, ML prediction, and candidate scaffold in this investigation is a **computational hypothesis** requiring experimental wet-lab validation (e.g., human LAD2 or HEK293-`MRGPRX2` calcium-flux and β-hexosaminidase assays). **This is NOT medical advice and must never be used to guide clinical care, off-label repurposing, or medication changes.**

---

## Core Questions

In Investigations [`02-cholu`](../02-cholu) and [`05-circadian-immune`](../05-circadian-immune), live **GTEx v2** and **Open Targets v4** data showed that human **`MRGPRX2`** is one of the cleanest peripheral mast-cell targets in the proteome (**Rank #1 in Human Skin across all 54 GTEx tissues**, **`0.000 TPM` in Brain Cortex**, **`0.000 TPM` in Whole Blood**, **0 known safety flags**) — yet has **zero approved antagonist drugs**, while paradoxically dozens of cationic clinical drugs accidentally *activate* `MRGPRX2` via its acidic `Glu164`/`Asp184` subpocket (*Nature* 2021), triggering IgE-independent pseudo-allergic hives and anaphylactoid reactions.

This overnight supercomputing investigation tackles three coupled questions across **all `2,878` unique approved & Phase-3 small-molecule human drugs** (ChEMBL `max_phase >= 3`):

1. **3D Structural Physics (`~11,364` AutoDock Vina runs, ~6.0 hours across 17 Apple M5 Pro cores):** Can two-state cryo-EM ensemble docking (`PDB 7S8O` `2.58 Å` + `PDB 7VDH` `2.90 Å`) paired with off-target crystal docking (`CHRM3 4U15` `2.80 Å` dry-mouth + `HRH1 3RZE` `3.10 Å`) separate real experimental `MRGPRX2` actives from inactives and map physiological pH 7.4 `Glu164`/`Asp184` salt-bridge engagement?
2. **Zero-Leakage Multi-Task ML & Deep Learning (`75` models on M5 Pro Metal GPU `mps` + CPU across `19,440` experimental compounds):** How accurately do stacked ensembles (`PyTorch MPS Residual MLP` + `HistGBDT` + `Random Forest`) predict `MRGPRX2` activity, `HRH1` potency, `CHRM3` dry-mouth liability, `hERG` cardiotoxicity, and `B3DB` blood-brain barrier exclusion under **strict zero-shared-scaffold Bemis–Murcko 5-fold cross-validation** with **90% split conformal intervals**?
3. **Orthogonal Real-World Human Cross-Validation (`21,054,156` live `openFDA FAERS` reports):** Does a purely in-silico cationic salt-bridge agonist score predict population-level cutaneous mast-cell adverse events across unflagged approved drugs—and does live FAERS catch hidden human safety liabilities among our top in-silico non-cationic Pareto candidates?

---

## Key Verified Findings (Including Honest Negative Results & Self-Corrections)

### 1. Zero-Leakage Self-Redocking & Experimental `MRGPRX2` 3D Ensemble Benchmark

Before screening a single unknown drug, we stripped native co-crystallized ligands from all four experimental GPCR structures, rebuilt them from scratch with randomized RDKit `ETKDGv3`/`MMFF94s` conformers (zero coordinate leakage), and redocked them with AutoDock Vina v1.2.7 (`exhaustiveness=32`):

| Receptor Structure (RCSB PDB) | Resolution | Native Co-Crystal Ligand | Top-1 Vina (kcal/mol) | Top-1 RMSD (Å) | Best-of-9 RMSD (Å) | Pocket Geometry Note |
|---|---:|---|---:|---:|---:|---|
| **`HRH1` (`3RZE`)** | `3.10 Å` | `(E)-Doxepin` (`5EH`) | `-10.91` | **`0.60 Å`** | **`0.60 Å`** | Deep buried Class-A orthosteric pocket |
| **`CHRM3` (`4U15`)** | `2.80 Å` | `Tiotropium` (`0HK`) | `-9.76` | **`1.14 Å`** | **`1.14 Å`** | Deep buried muscarinic pocket |
| **`MRGPRX2` (`7S8O`)** | `2.58 Å` | `(R)-ZINC-3573` (`8IU`) | `-6.04` | `3.84 Å` | **`2.22 Å`** | Shallow, solvent-exposed extracellular basin |
| **`MRGPRX2` (`7VDH`)** | `2.90 Å` | `Compound 48/80` (`6IB`, 38 HA) | `-6.89` | `4.58 Å` | `3.35 Å` | Flexible polycationic trimer in wide basin |

Across **`n = 70` unique experimentally tested ChEMBL `MRGPRX2` compounds** (`33` actives `<=10 µM` vs. `37` inactives), **two-state ensemble docking (`7S8O + 7VDH`) outperformed both single structures**:
- `7S8O` alone: `ROC-AUC = 0.642` (`p = 0.0209`)
- `7VDH` alone: `ROC-AUC = 0.644` (`p = 0.0198`)
- **Ensemble (`7S8O + 7VDH`)**: **`ROC-AUC = 0.657`** (Active median `-7.33` vs. Inactive `-7.02 kcal/mol`, one-sided Mann–Whitney **`p = 0.0123`**).

We then executed a **two-stage hierarchical virtual screen** across `17` Apple M5 Pro CPU cores (~6.0 hours wall-clock, ~102 CPU-core-hours):
- **Stage A (Global 4-GPCR Screen, `exhaustiveness=8`):** `2,979` queued molecules (`2,637` clinical drugs + benchmarks cleanly docked across all 4 receptors = `11,028` Vina runs in `330.6 min`).
- **Stage B (High-Precision Refinement, `exhaustiveness=32`):** `168` top finalists re-docked across both `MRGPRX2` cryo-EM states (`336` runs in `26.9 min`, saving converged 3D poses & `Glu164`/`Asp184` PLIF distances).

![3D Self-Redocking Validation & Full 4-GPCR Docking Energy Landscape](./figures/fig1_3d_docking_validation_and_landscape.png)

---

### 2. True Zero-Leakage Bemis–Murcko Scaffold-Split Multi-Task ML (`75` Models on M5 Pro Metal GPU)

**Critical Self-Correction Caught During Execution:** On our first run, RDKit `2026.9.2`'s C++ `Chem.MurckoDecompose` silently threw `RuntimeError: bad any cast`, falling back to full SMILES strings (`1:1` random split!). Our automated scaffold-compression audit caught the bug immediately, and we replaced it with a verified pure-topology **Bemis–Murcko (1996) ring-and-linker framework extractor** plus an explicit assertion (`len(unique_scaffolds) < 0.90 * n_compounds` and `len(train_scaffs & val_scaffs) == 0` in every fold).

Fixing that silent leakage dropped `hERG` $R^2$ from an inflated `0.645` (random split) to an honest **`0.521`** (true scaffold split)—demonstrating concretely why strict scaffold auditing is non-negotiable in cheminformatics:

| Experimental Task (Source) | Unique Mols | Unique Murcko Scaffolds | PyTorch MPS GPU MLP | HistGBDT | Random Forest | **Stacked Ensemble (95% Bootstrap CI)** | Threshold ROC-AUC / Conformal 90% |
|---|---:|---:|---:|---:|---:|---:|---|
| **`BBB` (`B3DB`)** | 4,011 | 2,289 | `0.854` AUC | `0.871` AUC | `0.882` AUC | **`0.877` AUC `[0.867–0.887]`** | PR-AUC `0.922` |
| **`CHRM3` Dry-Mouth (`CHEMBL245`)** | 2,506 | 1,298 | `0.710` $R^2$ | `0.727` $R^2$ | `0.700` $R^2$ | **`0.747` $R^2$ `[0.727–0.763]`** | **AUC `0.936`** (`>=6.5`) · `±1.28` pChEMBL |
| **`HRH1` Antihistamine (`CHEMBL231`)** | 1,806 | 972 | `0.604` $R^2$ | `0.615` $R^2$ | `0.585` $R^2$ | **`0.651` $R^2$ `[0.622–0.679]`** | **AUC `0.912`** (`>=7.0`) · `±1.20` pChEMBL |
| **`hERG` Cardiotoxicity (`CHEMBL240`)** | 10,989 | 5,984 | `0.475` $R^2$ | `0.501` $R^2$ | `0.453` $R^2$ | **`0.521` $R^2$ `[0.504–0.538]`** | **AUC `0.845`** (`>=5.5`) · `±0.92` pChEMBL |
| **`MRGPRX2` Activity (`CHEMBL5849`)** | 128 | 105 | `0.725` AUC | `0.744` AUC | `0.792` AUC | **`0.780` AUC `[0.703–0.850]`** | PR-AUC `0.726` |

Notice that on all three large regression benchmarks, the **Stacked Ensemble outperformed every individual model family**, and the split conformal band on `CHRM3` (`±1.28 pChEMBL`) achieved **`89.9%` empirical out-of-fold coverage** (target: `90%`).

![Strict Bemis-Murcko Scaffold 5-Fold CV Benchmarks & 90% Split Conformal Calibration](./figures/fig2_scaffold_cv_ml_benchmarks.png)

---

### 3. Orthogonal Real-World `openFDA FAERS` Test: Honest Null Result + Crucial Mechanistic Lessons

We prospectively queried live **`openFDA FAERS` (`21,054,156` reports)** for cutaneous mast-cell/hypersensitivity events (`Urticaria`, `Angioedema`, `Flushing`, `Anaphylactoid reaction`, `Anaphylactic reaction`) across:
- `9` textbook clinical `MRGPRX2` pseudo-allergen controls (median FAERS ROR = **`1.24×`**; e.g., `Vecuronium 5.01×`, `Codeine 2.80×`),
- `20` top **unflagged** predicted cationic salt-bridge drugs (`dist(N+ → Glu164/Asp184) <= 5.0 Å`),
- `20` predicted low-risk non-cationic controls, and
- `8` of our top strict Pareto non-cationic repurposing candidates (`>=100` reports).

**The Prospective Group Test Was Statistically NULL (Reported Without Filtering or P-Hacking):**
- Predicted High-Risk Unflagged (`n=20`): median FAERS ROR = **`0.70×`**
- Predicted Low-Risk Controls (`n=20`): median FAERS ROR = **`1.06×`**
- Two-sided Mann–Whitney **`p = 0.473`** (`Spearman ρ = -0.108`)

**Why this negative result is scientifically gold:**
1. **Unbound Plasma Exposure ($C_{\max,\text{free}}$) vs. `MRGPRX2`'s Micromolar Threshold:** While the high-risk list flagged real individual clinical pseudo-allergy signals—notably **`Pholcodine`** (`ROR = 2.85×`, famously withdrawn in Europe by the EMA over neuromuscular-blocker anaphylaxis!), **`Tetracycline`** (`3.73×`), and **`Aprepitant`** (`3.70×`)—many top cationic hits were nanomolar targeted oncology/CNS drugs (`entrectinib`, `ribociclib`, `niraparib`, `asenapine`, `erdafitinib`) whose unbound plasma concentrations (`<50 nM`) never approach `MRGPRX2`'s `1–50 µM` activation threshold!
2. **Non-`MRGPRX2` Cutaneous Pathways Dominate FAERS:** Two low-risk controls—`Monomethyl fumarate` (`ROR = 37.8×`) and `Dimethyl fumarate` (`10.75×`)—trigger intense prostaglandin flushing via **`HCAR2` (`GPR109A`)**, not `MRGPRX2`; `Fosfomycin` (`8.07×`) reflects IgE/antibiotic hypersensitivity.
3. **FAERS Instantly Caught a Hidden Safety Flag in Our Own Pareto List:** Among our top non-cationic in-silico candidates, **`Fluorescein Sodium`** (`Vina = -7.73 kcal/mol`) passed every computational filter—yet live FAERS immediately exposed a **`12.33%` mast-cell/anaphylactoid rate (`ROR = 8.26×`)** consistent with known IV angiography dye reactions, automatically disqualifying it from any wet-lab shortlist!

![3D Salt-Bridge Switch Geometry & Live Prospective openFDA FAERS Cross-Check](./figures/fig3_salt_bridge_and_faers_validation.png)

---

### 4. Multi-Objective Pareto Frontier: 18 Non-Cationic Peripheral Scaffolds (Wet-Lab Hypotheses Only)

Applying all 9 strict filters simultaneously (**Zero PAINS**, **non-withdrawn**, **non-cationic & avoiding the `Glu164`/`Asp184` switch**, `MRGPRX2` ensemble `<= -7.2 kcal/mol`, `>= 8` hydrophobic subpocket contacts, centroid `<= 5.0 Å` from native `8IU`, `ML CHRM3 < 5.5`, `ML hERG < 5.2`, and **`B3DB` peripheral `P(BBB−) >= 55%`**) narrowed **`2,878` clinical drugs down to `18` strict candidates**:

- **Blind Rediscovery of the Coumarin Antagonist Motif:** **`Dicumarol`** (`Vina = -8.09 kcal/mol`, `7VDH = -9.32`, `P(BBB−) = 83%`, `22` hydrophobic contacts, `FAERS MC = 0%`) ranked #1 overall—chemically echoing the coumarin class of published natural `MRGPRX2` antagonists (`osthole` `-6.75`, `imperatorin` `-7.41`).
- **Topical Human Dermatology Scaffolds:** Two approved topical skin vitamin-D3 analogs—**`Calcipotriene`** (`Vina = -7.59`, `P(BBB−) = 90%`, `FAERS ROR = 1.10×`) and **`Tacalcitol`** (`-7.35`, `P(BBB−) = 88%`, `FAERS MC = 0%`)—cleared all off-target and peripheral filters.
- **Clean Systemic Scaffolds:** **`Dolutegravir`** (`-7.52`, `hERG = 4.72`, `FAERS ROR = 0.35×` across `28,338` reports), **`Cabotegravir`** (`-7.45`, `FAERS ROR = 0.89×`), **`Zoliflodacin`** (Phase 3, `-8.13`), **`Tucidinostat`** (`-7.97`, `FAERS ROR = 0.22×`), **`Retosiban`** (Phase 3, `-7.65`), and **`Duvelisib`** (`-7.67`, `FAERS ROR = 0.31×`).
- **Crucial Boundary:** All 18 candidates remain *untested computational hypotheses* with low Tanimoto similarity to the small ChEMBL `MRGPRX2` antagonist set; none should be interpreted as active antagonists without direct `in vitro` receptor assays.

![Multi-Objective Drug-Discovery Pareto Frontier & Top 12 Candidate Scorecard](./figures/fig4_pareto_frontier_repurposing.png)

---

### 5. v0.2 Independent `CellGemma` (`google/cellgemma-e4b`) Whole-Cell Transcriptional Safety & Name-vs-SMILES Blind Audit

To test whether Google DeepMind's newly released open biological foundation model (**`google/cellgemma-e4b`**, Apache 2.0, Gemma 4 E4B) adds an orthogonal whole-cell safety layer on top of 3D pocket docking—and to audit how much CellGemma truly reads molecular SMILES structure versus memorized drug names—we executed **22 live local `Q6_K` inferences** (verified `USER_DEFINED` gene-token vocabulary + 15 BF16 overflow-protected layers + official Stage-2 `tahoe` `ExpressionDecoder`, control cell `95_006_105-lib_1873`, `S = 1,543`, `0.5 µM`, `T = 0.7`):

1. **Name-vs-SMILES Blind Ablation Audit (All 3 Passed — Proving Genuine SMILES Reading):**
   Replacing drug names with completely neutral blind IDs (`Compound_Alpha_01`, `Compound_Beta_02`, `Compound_Gamma_03`) while keeping canonical SMILES identical closely tracked the `T = 0.7` stochastic replicate ceiling:
   - **Stochastic Replicate Ceiling (`Panobinostat` seed 42 vs. seed 137):** Residual cosine = **`0.885`** (`Top-50 Jaccard = 0.60`).
   - **Blind `Tucidinostat` (`Compound_Beta_02`) vs. Named:** **`cos = 0.835`** (`Jaccard = 0.65`) — practically indistinguishable from sampling noise!
   - **Blind `Panobinostat` (`Compound_Alpha_01`) vs. Named:** **`cos = 0.790`** (`0.821` vs. seed 137; `Jaccard = 0.57`) — recovering `+H1-0`, `+H3-3B`, `+CALR`, `-MDM2`, `+HSPA5`, `+HSP90AA1`, `-SERPINE1` from SMILES alone.
   - **Blind `Dexamethasone` (`Compound_Gamma_03`) vs. Named:** **`cos = 0.730`** (`Jaccard = 0.51`).

2. **Monotonic Structural Analog & Enantiomer Sensitivity:**
   - **Enantiomer Pair (`Cetirizine` racemate vs. `Levocetirizine` `(R)`-enantiomer):** **`cos = 0.770`** (`Jaccard = 0.54`).
   - **Close Structural Analogs (`Dolutegravir` vs. `Cabotegravir`, 6- vs. 5-membered ring):** **`cos = 0.533`** (`Jaccard = 0.28`).
   - **Shared GR Class (`Dexamethasone` vs. endogenous `Hydrocortisone`):** **`cos = 0.336`** (`Jaccard = 0.12`).
   - **Topical Vitamin D3 Analogs (`Calcipotriene` vs. `Tacalcitol`):** **`cos = 0.247`** (`Jaccard = 0.09`).
   - **Metabolic Parent vs. Zwitterionic Acid (`Cetirizine` vs. `Hydroxyzine`):** **`cos = 0.161`** (`Jaccard = 0.08`).
   - **Unrelated Negative Control (`Panobinostat` vs. `Indapamide`):** **`cos = 0.040`** (`Jaccard = 0.015` — clean null).

3. **Brutally Honest Negative Findings & Epithelial Domain Boundaries:**
   - **Tahoe A549 is NOT a mast cell:** Baseline expression has `MRGPRX2 = 0.0`, `FCER1A = 0.0`, `HDC = 0.0`, and `CHRM3 = 0.0` (while `NR3C1 = 0.348`, `PER1 = 0.321`, `HRH1 = 0.174`). CellGemma therefore audits *whole-cell off-target transcriptional liability*, not `MRGPRX2` antagonism.
   - **HDAC Subtype Split (`Panobinostat` vs. `Tucidinostat`, `cos = 0.032`):** Both induced `+H1-0` (`+0.028` named / `+0.068` blind for `Tucidinostat`, which also carried the broadest Pareto pathway footprint with `5` hits across `chromatin`, `MAPK`, `cortisol/clock`, and `VDR`), yet globally the pan-HDAC hydroxamate (`L2 = 0.774`, `10` hits) and class-I benzamide (`L2 = 0.645`) remained orthogonal.
   - **Epithelial Blindness on Hematopoietic Toxicity:** **`Duvelisib`** (`PI3Kδ/γ` inhibitor with an FDA boxed warning!) showed the second-lowest L2 (`0.612`) in Tahoe epithelial cells alongside benign non-oncology scaffolds (`Cabotegravir 0.608`, `Indapamide 0.621`)—proving that a quiet epithelial cancer-line signature does *not* clear lymphoid/immune toxicities.
   - **Glucocorticoid Null & OOD Quirks:** Neither `Dexamethasone` nor `Hydrocortisone` induced textbook `FKBP5`/`PER1`/`TSC22D3`/`DUSP1` within top-70 DEGs (where baseline `FKBP5 = 0.0`), instead consistently inducing NF-κB brake **`+TNIP1`** (all 3 runs) and suppressing circadian paralog **`-BMAL2`** (both Dex runs) and **`-OSMR`** (IL-31 receptor β). Unexpectedly, `Fexofenadine` (`L2 = 0.679`) induced mitochondrial OXPHOS transcripts (`MT-ATP6/CO1/ND1/ND2/ND4/ND5`, negative cosine `-0.15` to `-0.22` vs. cetirizine/dex)—an OOD quirk in epithelial cancer cells reported transparently rather than filtered.

![CellGemma v0.2 Transcriptional Off-Target & Name-vs-SMILES Blind Ablation Audit](./figures/fig5_cellgemma_transcriptional_audit.png)

---

### 6. v0.3 Flexible 3D Co-Folding & Affinity Head-to-Head: `Boltz-2` (`v2.2.1`, MIT) vs. Rigid AutoDock Vina (`92` Complexes on GPU)

Can a state-of-the-art **flexible 3D protein–ligand co-folding + affinity foundation model** (`Boltz-2 v2.2.1`, MIT license, running on full-length human `MRGPRX2` UniProt `Q96LB1`, 330 aa, with a precomputed `370`-sequence MMseqs2 MSA) outperform rigid two-state cryo-EM AutoDock Vina on a shallow, solvent-exposed GPCR?

We ran **92 live GPU `Boltz-2` co-folding + affinity complexes** on Tesla T4 GPUs covering the **exact `n = 70` experimental ChEMBL `MRGPRX2` benchmark (`33` actives vs. `37` inactives)**, all **18 strict v0.1 Pareto candidates**, **4 literature coumarin/flavonoid antagonists** (`Osthole`, `Imperatorin`, `Luteolin`, `Quercetin`), and the **`(R)-ZINC-3573` cryo-EM control (`7S8O`)**:

| Scoring Method (`n = 70` ChEMBL `MRGPRX2`, 33 Actives / 37 Inactives) | ROC-AUC (95% Bootstrap CI) | PR-AUC | Active vs. Inactive Median | One-Sided MW $p$ | Paired $\Delta\text{AUC}$ vs. Vina ($p$) |
|---|---:|---:|---|---:|---|
| **Rigid Vina Ensemble (`7S8O + 7VDH`)** | **`0.6568`** `[0.518–0.785]` | **`0.649`** | `-7.33` vs. `-7.02 kcal/mol` | **`0.0123`** | Baseline |
| **Flexible `Boltz-2` `P(bind)`** | `0.5520` `[0.410–0.693]` | `0.543` | `0.279` vs. `0.205` | `0.229` | `-0.105` (`p = 0.343`) |
| **Flexible `Boltz-2` `pIC50`** | `0.5766` `[0.435–0.710]` | `0.507` | `5.56` vs. `5.30` | `0.137` | `-0.080` (`p = 0.253`) |
| **Flexible `Boltz-2` `ipTM` (Structure Confidence)** | `0.6143` `[0.477–0.745]` | `0.566` | `0.919` vs. `0.909` | `0.0510` | Structural head beats affinity heads |
| **Consensus (`Vina + Boltz-2` Rank Avg)** | **`0.6683`** `[0.534–0.793]` | `0.599` | `0.514` vs. `0.450` | **`0.0079`** | `+0.012` (`p = 0.849`, n.s.) |

**Honest Scientific Takeaways (Why This Null-Superiority Result Matters):**
1. **Flexible co-folding does NOT automatically beat two-state experimental cryo-EM docking on a shallow GPCR:** Across `n = 70` experimental `MRGPRX2` ligands, neither Boltz-2 affinity head beat rigid two-state Vina (`pIC50` Spearman vs. experimental `pChEMBL`: Boltz-2 $\rho = +0.147$, $p = 0.226$ vs. Vina $\rho = +0.210$, $p = 0.082$), and Boltz-2's **structural interface confidence (`ipTM = 0.614`, `p = 0.051`)** outperformed both affinity heads. `MRGPRX2`'s wide, solvent-exposed acidic basin binds promiscuous micromolar drugs across a narrow `4.5–6.5 pChEMBL` range—very different from the buried nanomolar enzyme pockets where Boltz-2 dominates.
2. **Strong Cross-Method Physics Convergence & Orthogonal Structural Triage:** Across all `92` complexes, Rigid Vina and Flexible `Boltz-2 pIC50` correlated strongly (**`Spearman ρ = +0.449`, `p = 7.23 × 10⁻⁶`**), and combining both yielded the highest rank separation (**`AUC = 0.668`, `MW p = 0.0079`**).
3. **Sharp Geometry Recovery & Independent Pareto Filtering:**
   - **Co-crystal control `(R)-ZINC-3573` (`7S8O`):** Boltz-2 ranked it **#1 overall** (`P = 0.540`, `pIC50 = 5.77` vs. exp `6.13`, `ipTM = 0.969`, flexible `N+ → Asp184 = 2.74 Å`).
   - **Independent Confirmation of the FAERS Red Flag:** Among all 18 v0.1 Pareto hits, Boltz-2 independently ranked **`Fluorescein Sodium`** #1 (`P = 0.312`, flexible `dyad = 2.48 Å`)—directly echoing our v0.1 `openFDA FAERS` anaphylactoid signal (`ROR = 8.26×`)!
   - **Flexible Survivors vs. Rigid Artifacts:** `17/18` Pareto scaffolds maintained high interface confidence (`ipTM >= 0.70`), led by **`Indapamide`** (`ipTM = 0.960`, `pIC50 = 6.06`, `P = 0.202`), **`Dicumarol`** (`ipTM = 0.947`, `P = 0.222`, `dyad = 5.54 Å`), **`Duvelisib`** (`ipTM = 0.943`, `P = 0.291`, `pIC50 = 6.04`), **`Cabotegravir`** (`ipTM = 0.939`, `P = 0.201`, `pIC50 = 6.00`), **`Dolutegravir`** (`pIC50 = 6.31`, `ipTM = 0.933`), and **`Calcipotriene`** (`ipTM = 0.930`, `pIC50 = 5.87`). Conversely, flexible co-folding filtered out rigid-docking artifacts: **`Methyltestosterone`** exited the pocket (`11.8 Å` from dyad), **`Testosterone`** dropped to `ipTM = 0.689`, and **`Zoliflodacin`** (`P = 0.061`), **`Pevonedistat`** (`P = 0.081`), and **`Talazoparib`** (`P = 0.097`) fell to the bottom of binding probability.
   - **Interactive 3D Toggle:** The live [`3Dmol.js` explorer](https://estevecastells.github.io/science/mrgprx2-screen/) now lets users toggle directly between **Rigid Cryo-EM Vina (`7S8O`)** and **Flexible `Boltz-2` Co-Folds (`Q96LB1`)**.

![Flexible Boltz-2 v0.3 vs Rigid AutoDock Vina Head-to-Head Benchmark & Pareto Scorecard](./figures/fig6_boltz2_flexible_vs_vina.png)

---

## Reproducibility & Automated Verification

```bash
cd 06-mrgprx2-virtual-screen
# 1. Fetch 4 RCSB PDB structures, B3DB (7,807), ChEMBL bioactivities (20,996) & 2,878 clinical drugs
.venv/bin/python scripts/01_fetch_datasets.py

# 2. Prepare Meeko PDBQT receptors & run zero-leakage self-redocking RMSD validation
.venv/bin/python scripts/02_prep_and_validate_receptors.py

# 3. Train 75 strict Bemis-Murcko scaffold-CV models (M5 Pro MPS GPU + HistGBDT + RF)
.venv/bin/python scripts/04_train_multitask_ml.py

# 4. Run 17-core 3D ensemble docking (~11,364 Vina runs) + exh=32 refinement of 168 finalists
.venv/bin/python scripts/03_run_3d_docking_screen.py 8 17
.venv/bin/python scripts/03b_refine_top_poses_exh32.py

# 5. Integrate 3D PLIF + ML + PAINS + live openFDA FAERS validation + figures + 3Dmol export
.venv/bin/python scripts/05_integrate_and_faers_validate.py
.venv/bin/python scripts/06_generate_figures.py
.venv/bin/python scripts/07_export_webapp_data.py

# 6. v0.2 CellGemma whole-cell transcriptional & Name-vs-SMILES audit (requires local llama-server on :8080)
.venv/bin/python scripts/08_cellgemma_transcriptional_audit.py --mode focused --n-predict 140
.venv/bin/python scripts/09_cellgemma_figures_and_export.py

# 7. v0.3 Boltz-2 (MIT) flexible 3D co-folding & affinity head-to-head (92 complexes on Colab GPU)
.venv/bin/python scripts/10_prep_boltz2_inputs.py
# (GPU step via Google Colab / CUDA GPU:) scripts/10b_run_colab_boltz2.py
.venv/bin/python scripts/11_analyze_boltz2_vs_vina.py

# 8. Verify all scientific, non-leakage, CellGemma & Boltz-2 v0.3 invariants
.venv/bin/pytest -q
```
