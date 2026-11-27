# 02 — CholU Lab: Target Network, Drug-Gap Audit & Private N-of-1 Tracker for Cholinergic Urticaria

> **Research & Educational Software Only:** This repository maps public pharmacology and target-tractability data from Open Targets Platform v4 and ChEMBL and provides a non-medical self-observation notebook. It is **not** medical advice and must never be used to start, stop, or alter prescribed treatments.

**Live Private N-of-1 Trigger & Sweat Logger (100% Local `localStorage`, Zero Cloud):** https://estevecastells.github.io/science/cholu/

---

## Plain-English Summary (Why This Exists)

**Cholinergic Urticaria (CholU)** affects an estimated 4%–11% of young adults, causing painful stinging, prickling, or hives whenever core body temperature rises (exercise, hot showers, warm rooms, emotional stress). Standard first-line **H1 antihistamines** work inconsistently for a large fraction of patients—because histamine via `HRH1` is only one piece of a wider neuro-immune circuit linking **eccrine sweat glands (`CHRM3`, `AQP5`, `CLDN3`)**, **IgE-independent mast-cell activation (`MRGPRX2`, `BTK`, `SYK`, `HRH4`)**, **eosinophil/Type-2 crosstalk (`TSLP`, `SIGLEC8`, `IL4R`, `IL5RA`)**, and **cutaneous itch neurons (`IL31RA`, `TRPV1`, `TACR1`)**.

We queried live **Open Targets Platform v4** and **ChEMBL** across an 18-gene CholU target network to quantify both the **clinical research neglect** and the **safety-vs-tractability landscape** for non-H1 mechanisms.

---

## Headline Findings (Live Open Targets Platform v4 + ChEMBL Audit)

### 1. Cholinergic Urticaria Is Massively Under-Investigated Relative to Its Burden
- Open Targets v4 indexes only **3 clinical drug candidates** (and **10 associated targets**) specifically for **cholinergic urticaria (`MONDO_0006534`)** and **0 clinical drugs** for physical urticaria (`MONDO_0006599`)—compared to **24 clinical drugs** for chronic idiopathic urticaria and **36** for general urticaria.
- **The `MRGPRX2` Chemical Space Gap:** Despite being the primary receptor mediating IgE-independent cutaneous mast-cell degranulation in response to neuropeptides and sweat peptides, **`MRGPRX2` (`CHEMBL5849`) has 0 approved drugs and only 32 potent small-molecule bioactivities (`pChEMBL >= 6`) in all of ChEMBL**—compared to **15,863** for `BTK`, **6,468** for `SYK`, **4,504** for `TRPV1`, and **1,945** for `HRH4`.

![Clinical drug neglect and ChEMBL chemical space gap](./figures/fig2_cholu_evidence_gap.png)

### 2. Why Selective Mast-Cell / Eosinophil Targets Beat Systemic Cholinergic Drugs on Safety
- Targeting sweat-gland cholinergic signaling systemically (`CHRM3`: **40 safety liabilities**, `ACHE`: **33 safety liabilities**) or broad H1 blockade (`HRH1`: **34 safety liabilities**) carries heavy systemic side-effect burdens.
- By contrast, selective non-H1 immune and neuro-pruritus targets sit in a **0–1 safety-liability sweet spot** in Open Targets:
  - **`TSLP`** (`tezepelumab`, 0 safety flags, priority score **90.4**) — upstream epithelial alarmin driving both mast-cell and eosinophil priming.
  - **`HRH4`** (`adriforant`, `toreforant`; 1,945 potent ChEMBL ligands, 0 safety flags, **87.0**) — regulates mast-cell & eosinophil chemotaxis and H1-resistant itch.
  - **`SIGLEC8`** (`lirentelimab`, 0 safety flags, **84.4**) — simultaneously inhibits mast cells and depletes eosinophils.
  - **`BTK`** (24 clinical drugs incl. remibrutinib/acalabrutinib; 15,863 potent ligands, 1 safety flag, **75.8**) & **`SYK`** (15 clinical drugs, 6,468 potent ligands, 1 safety flag, **75.8**).
  - **`IL4R`** (`dupilumab`, 0 flags), **`IL31RA`** (`nemolizumab`, 0 flags), **`IL5RA`** (`benralizumab`, 0 flags), and **`MRGPRX2`** (1 flag — earliest clinical stage).

![18-gene CholU safety vs translational priority landscape](./figures/fig1_cholu_target_landscape.png)

### 3. v0.2 Deep Chemical-Space & GTEx v2 Tissue-Selectivity Audit (`MRGPRX2` vs. `BTK` vs. `HRH4` vs. `HRH1`)
Pulling physicochemical descriptors (`MW`, `TPSA`, `ALogP`, `QED`) for potent ChEMBL ligands (`pChEMBL >= 6`) alongside live **GTEx v2** human Skin vs. Brain Cortex expression reveals why next-generation non-sedating drugs diverge sharply by target:

| Target | Potent ChEMBL Bioactivities | Sampled Unique Ligands | Median MW (Da) | Median TPSA (Å²) | Median QED | Peripherally Restricted (%) | Brain Cortex GTEx (TPM) | Human Skin GTEx (TPM) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MRGPRX2`** | **32** | **17** | 491.9 | 84.1 | 0.500 | **70.6%** | **0.000 (ZERO!)** | **1.17** *(top tissue in body!)* |
| **`BTK`** | 15,863 | 160 | 534.7 | 105.6 | 0.280 | **81.9%** | 0.66 | 2.90 |
| **`HRH4`** | 1,945 | 160 | 295.4 | 52.2 | 0.740 | **11.2%** *(88.8% CNS!)* | 0.02 | 0.10 |
| **`HRH1`** | 1,817 | 160 | 335.9 | 36.1 | 0.745 | **29.4%** *(70.6% CNS!)* | **4.33** | 5.76 |

- **Two major takeaways:**
  1. **`MRGPRX2` has `0.000 TPM` in human Brain Cortex** (and its #1 tissue across all 54 GTEx tissues is **Skin**), while **70.6%** of its sparse potent ChEMBL series—and **81.9%** of potent `BTK` ligands—already sit in the peripherally restricted chemical zone (`TPSA >= 90 Å²` or `MW >= 450 & TPSA >= 75`).
  2. By contrast, **88.8%** of current potent **`HRH4`** scaffolds in ChEMBL are small, low-TPSA (`median 52.2 Å²`) brain-penetrant molecules—a clear medicinal-chemistry warning that non-sedating `HRH4` candidates for urticaria must be deliberately engineered for peripheral restriction.

![MRGPRX2 BTK HRH4 HRH1 chemical space and GTEx tissue selectivity](./figures/fig3_mrgprx2_chemical_space_gtex.png)

---

## Reproducible 18-Gene Target Prioritization Table

| Gene | Mechanistic Module | Open Targets Clinical Drugs | Safety Liabilities | ChEMBL Potent (`pChEMBL≥6`) | Priority Score | Example Drugs / Candidates |
|---|---|---:|---:|---:|---:|---|
| `TSLP` | Eosinophil / Type-2 | 1 | **0** | 48 | **90.4** | Tezepelumab |
| `HRH4` | Mast-cell activation | 3 | **0** | 1,945 | **87.0** | Adriforant, Toreforant, UR-63325 |
| `SIGLEC8` | Eosinophil / Type-2 | 1 | **0** | 0 | **84.4** | Lirentelimab |
| `TRPV1` | Sensory / Pruritus | 19 | **1** | 4,504 | **80.6** | Capsaicin, Zucapsaicin |
| `BTK` | Mast-cell activation | 24 | **1** | 15,863 | **75.8** | Pirtobrutinib, Acalabrutinib, Zanubrutinib |
| `SYK` | Mast-cell activation | 15 | **1** | 6,468 | **75.8** | Fostamatinib |
| `IL4R` | Eosinophil / Type-2 | 2 | **0** | 0 | **75.0** | Dupilumab |
| `IL31RA` | Sensory / Pruritus | 1 | **0** | 0 | **74.7** | Nemolizumab |
| `IL5RA` | Eosinophil / Type-2 | 1 | **0** | 0 | **73.5** | Benralizumab |
| `MRGPRX2` | Mast-cell activation | 0 | **1** | **32** | **60.0** | *(Emerging Phase 1/2 antagonists)* |
| `CHRM3` | Sweat gland / Cholinergic | 72 | **40** | 2,979 | 50.6 | Glycopyrronium, Bethanechol |
| `ACHE` | Sweat gland / Cholinergic | 32 | **33** | 4,518 | 45.7 | Galantamine, Neostigmine |
| `HRH1` | Mast-cell activation | 95 | **34** | 1,817 | 28.0 | H1 antihistamines (1st-line baseline) |

Full table: [`data/curated/cholu_target_matrix.csv`](./data/curated/cholu_target_matrix.csv) & [`data/curated/cholu_repurposing_candidates.json`](./data/curated/cholu_repurposing_candidates.json).

---

## Safe N-of-1 Observational Web App (100% Local & Private)
Because CholU endotypes (hypohidrotic/sweat-retention vs. sweat-hypersensitivity) differ hugely between individuals, we built a **zero-backend, browser-local N-of-1 Trigger & Sweat-Threshold Logger**:
- **Live tool:** https://estevecastells.github.io/science/cholu/
- **Offline copy:** [`web/index.html`](./web/index.html)
- Tracks trigger context, ambient temperature/humidity, **time-to-prickle vs. time-to-visible-sweat**, whether sweating brings relief, sleep quality, and randomized **harmless behavioral A/B crossover trials** (e.g., gradual warm-up / sweat acclimatization vs. standard routine) with one-click CSV export. All data stays strictly in browser `localStorage`.

## Reproducibility
```bash
# Re-fetch live Open Targets Platform v4 & ChEMBL data
python3 02-cholu/scripts/fetch_cholu_open_targets.py

# Regenerate curated target matrix, candidate JSON, and Figures 1 & 2
01-glycoref/.venv/bin/python 02-cholu/scripts/analyze_cholu_network.py

# v0.2: Fetch live ChEMBL chemical space + GTEx tissue selectivity and regenerate Figure 3
01-glycoref/.venv/bin/python 02-cholu/scripts/fetch_cholu_chemical_space.py
01-glycoref/.venv/bin/python 02-cholu/scripts/analyze_cholu_v02_chemical_space.py
```
