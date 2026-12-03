# Investigation 05 — Circadian Skin Immunity, Antihistamine Withdrawal Pruritus & Morning Vulnerability

> **Live Interactive Browser Tool (100% Local — Zero Servers / Zero Uploads):**
> **[https://estevecastells.github.io/science/circadian-immune/](https://estevecastells.github.io/science/circadian-immune/)**

> **Strict Research & Educational Scope:** This open-science investigation analyzes public pharmacovigilance data (`openFDA FAERS`), human tissue gene expression (`GTEx Portal API v2`), and mechanistic circadian/pharmacokinetic models. **It is NOT medical advice and never substitutes for evaluation by a physician, dermatologist, or allergist.** Never start, stop, taper, or reschedule medications without medical supervision.

---

## Core Questions

1. **Can we independently reproduce the FDA's May 2025 cetirizine / levocetirizine withdrawal pruritus safety signal in live public `openFDA FAERS` data—and does it survive an active-comparator test that eliminates baseline itch indication bias?**
2. **Does human skin actually run a high-amplitude peripheral circadian clock co-localized with cutaneous mast cells across the 54 tissues of `GTEx Portal API v2`?**
3. **Why do cholinergic urticaria and histamine-mediated skin flares frequently spike right after waking (`07:00–09:00`), and how do morning passive thermal transitions, overnight granule recharge, cortisol lag, and H1-antihistamine dosing schedules interact quantitatively?**

---

## Key Verified Findings

### 1. Live openFDA FAERS Active-Comparator Audit (`21,054,156` Reports)

In May 2025, the U.S. FDA issued a formal Drug Safety Communication warning that stopping long-term daily **cetirizine** or **levocetirizine** (typically after months or years of daily use) can trigger severe, widespread **withdrawal pruritus** beginning within days of discontinuation (median ~2 days).

To separate true drug-specific withdrawal from **confounding by indication** (patients taking antihistamines already have baseline pruritus or hives), we queried all **`21,054,156`** public reports in the live openFDA FAERS API across **8 H1 antihistamines** and computed both:
- **Full-FAERS Reporting Odds Ratio (ROR)** vs. all 21.05M safety reports, and
- **Active-Comparator ROR** vs. the pooled non-piperazine H1 comparator class (`448,783` reports across fexofenadine, loratadine, desloratadine, bilastine, hydroxyzine, and diphenhydramine).

![Live openFDA FAERS Antihistamine Withdrawal Pruritus Disproportionality Signal](./figures/fig1_openfda_antihistamine_withdrawal_signal.png)

| Antihistamine | Chemical Class | Total FAERS Reports | Strict `Withdrawal + Pruritus` (per 100k) | Broad `Withdrawal/Rebound + Itch/Hives` (per 100k) | **Active-Comparator ROR (95% CI)** | Full-FAERS ROR (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| **Cetirizine** ★ | 2nd-gen piperazine (FDA May 2025) | 184,887 | **156 (84.4)** | **212 (114.7)** | **6.61× [4.89–8.94]** | **15.65× [13.24–18.50]** |
| **Levocetirizine** ★ | 2nd-gen piperazine (FDA May 2025) | 32,637 | **17 (52.1)** | **26 (79.7)** | **4.19× [2.45–7.15]** | **8.89× [5.55–14.25]** |
| Fexofenadine | 2nd-gen piperidine (control) | 44,394 | 7 (15.8) | 10 (22.5) | 1.35× [0.63–2.91] | 2.78× [1.35–5.69] |
| Loratadine | 2nd-gen piperidine (control) | 118,242 | 17 (14.4) | 24 (20.3) | 1.21× [0.69–2.12] | 2.44× [1.52–3.92] |
| Diphenhydramine | 1st-gen ethanolamine (control) | 209,270 | 26 (12.4) | 43 (20.5) | 0.96× [0.57–1.61] | 2.10× [1.43–3.08] |
| Bilastine | 2nd-gen benzimidazole (EU control) | 4,049 | 0 (0.0) | 3 (74.1*) | 0.95× [0.06–15.45] | 2.02× [0.13–32.35] |
| Desloratadine | 2nd-gen piperidine (control) | 13,002 | 1 (7.7) | 1 (7.7) | 0.89× [0.18–4.50] | 1.89× [0.38–9.37] |
| Hydroxyzine | 1st-gen piperazine parent (control) | 59,826 | 6 (10.0) | 16 (26.7) | 0.82× [0.36–1.86] | 1.78× [0.82–3.85] |

*\*Bilastine is not FDA-approved in the United States, so its FAERS denominator is small (`4,049` international reports, `0` strict `Drug Withdrawal Syndrome + Pruritus` cases).*

**Why this active-comparator control matters:**
- Every single one of the **6 control H1 antihistamines** clusters right around parity (`0.82×` to `1.35×`, all 95% CIs spanning `1.0`) — **including hydroxyzine (`0.82×`), the 1st-gen metabolic parent of cetirizine** (typically taken short-term/PRN rather than daily for months/years).
- Only the chronic daily piperazine enantiomer pair — **cetirizine (`6.61×`)** and **levocetirizine (`4.19×`)** — shows an indication-controlled withdrawal pruritus surge.
- **Honest FAERS Limitations:** Spontaneous reporting systems cannot measure true absolute clinical incidence (denominators are total reports, not total exposed patients), are subject to media/notoriety reporting bias, and include multi-drug reports where concomitant medications appear alongside the index drug.

---

### 2. Live GTEx Portal API v2: Human Skin Is a Peak Peripheral Clock + Mast-Cell Organ

Querying **14 core circadian clock, glucocorticoid-receptor, and mast-cell/histamine genes** across all **54 non-diseased human tissues** in **GTEx Portal API v2** (`data/raw/gtex_circadian_mast_cell.json`) exposes a striking co-localization: **4 of the 14 genes hit Rank #1 in the entire human body in Human Skin**, and 2 more hit Top 4:

| Gene | Pathway | Human Skin Max TPM | Rank Across All 54 Tissues | Whole Blood TPM | Skin / Blood Enrichment |
|---|---|---:|---:|---:|---:|
| **`NR1D1`** (`REV-ERBα`) | Circadian Clock Repressor | **524.54** | **#1 / 54** (`Skin_Sun_Exposed`) | 4.41 | **118.8×** |
| **`PER2`** | Core Circadian Oscillator | **26.48** | **#1 / 54** (`Skin_Sun_Exposed`) | 1.87 | **14.2×** |
| **`FCER1A`** | Mast-Cell IgE Receptor | **15.27** | **#1 / 54** (`Skin_Not_Sun_Exposed`) | 1.86 | **8.2×** |
| **`MRGPRX2`** | Mast-Cell Non-IgE Receptor | **1.17** | **#1 / 54** (`Skin_Not_Sun_Exposed`) | 0.000 | **Skin-only (∞)** |
| **`PER1`** | Glucocorticoid-Entrained Clock | **291.10** | **#2 / 54** (behind Ovary 301.3) | 77.31 | **3.8×** |
| **`ARNTL`** (`BMAL1`) | Master Circadian Activator | **25.70** | **#4 / 54** | 15.77 | **1.6×** |
| **`TPSAB1`** | Mast-Cell Tryptase α/β1 | **68.09** | **#5 / 54** | 0.60 | **113.5×** |
| **`HDC`** | Histamine Synthesis | **8.62** | **#6 / 54** | 1.06 | **8.2×** |
| **`HRH1`** | Histamine H1 Receptor | **5.76** | **#11 / 54** | 0.036 | **159.9×** |
| **`NR3C1`** | Cortisol Nuclear Receptor | **21.30** | **#17 / 54** | 11.07 | **1.9×** |

*Data sourced via the GTEx Portal API v2 (`https://gtexportal.org/home/license`).*

---

### 3. Why Morning Cutaneous Flares Converge at `07:00–09:00` (+ H1 Chronopharmacology)

Combining published cutaneous chronobiology (Nakao/Nakamura circadian mast-cell `CLOCK`/`BMAL1`/`PER2` gating), human cortisol awakening dynamics, mast-cell granule recovery kinetics (`τ ≈ 16 h`), and 1-compartment oral steady-state H1 pharmacokinetics reveals a **4-way morning convergence**:

1. **Overnight Mast-Cell Granule Recharge:** Eight hours of sleep without sweating or degranulation restores preformed cutaneous histamine pools toward peak capacity (`~80–98%`), removing the daytime post-sweat refractory buffer seen in cholinergic urticaria.
2. **Pre-CAR Cortisol Lag:** Plasma cortisol sits near its nadir through late sleep (`~02:00–04:00`) and surges upon waking (Cortisol Awakening Response, peaking ~35 min post-wake), while `NR3C1`-mediated genomic anti-inflammatory repression lags serum cortisol by another ~30–60 minutes.
3. **Abrupt Morning Passive Thermal / Cholinergic Shock:** Jumping straight from a warm duvet microclimate into a hot steamy shower, hot beverage, or brisk rush fires sympathetic cholinergic nerves onto sweat glands and adjacent dermal mast cells *before* morning cortisol suppression finishes ramping up. In our mechanistic model, flattening that abrupt thermal jump to a gradual cool transition cuts peak morning vulnerability from **`77.7 / 100` to `61.3 / 100`**.
4. **Morning PK Trough Gap (Chronopharmacology):** For shorter-half-life H1 antihistamines taken once daily at **`08:00 AM`**, the drug hits its **lowest 24-hour plasma trough right inside the `07:00–09:00` vulnerability window**.

![GTEx v2 Skin Clock Hub, Coupled 24h Morning Vulnerability & H1 Chronopharmacology](./figures/fig2_circadian_mast_cell_morning_window.png)

| Oral H1 Scenario (Steady-State Illustrative Model) | `t_max` (h) | `t_1/2` (h) | Min `07:00–09:00` RO (`08:00` Dose) | Min `07:00–09:00` RO (`22:00` Dose) | Evening Timing Gain | Cross-Audit Notes (`Inv #03` + `Inv #05`) |
|---|---:|---:|---:|---:|---:|---|
| **Cetirizine 10 mg** | 1.0 | 8.3 | `57.3%` | `79.9%` | **`+22.6 pts`** | Clean `CHRM3`; **FDA May 2025 withdrawal pruritus warning (`6.6×`)** |
| **Fexofenadine 180 mg** | 2.0 | 14.4 | `64.9%` | `77.6%` | **`+12.7 pts`** | Clean `CHRM3` (`>30k nM`); baseline FAERS withdrawal (`1.4×`, NS) |
| **Bilastine 20 mg** | 1.3 | 14.5 | `67.7%` | `79.6%` | **`+11.9 pts`** | EU 2nd-gen; `0` strict withdrawal+pruritus reports in FAERS |
| **Desloratadine 5 mg** | 3.0 | 27.0 | `72.7%` | `78.8%` | **`+6.1 pts`** | Flat 24h PK; **strong `95 nM` `CHRM3` dry-mouth liability (Inv #03)** |

---

### 4. v0.2 Live `CellGemma` (`google/cellgemma-e4b`) Perturbation Audit: Human PBMC Cytokines & Cortisol-Clock CRISPRi

To stress-test Google DeepMind's newly released open foundation model (**`google/cellgemma-e4b`**, Apache 2.0, Gemma 4 E4B two-stage residual perturbation model) on immune-stress & circadian biology, we ran **12 live local `Q6_K` inferences** (verified `USER_DEFINED` whole-gene tokens + 15 BF16 overflow-protected layers + official Stage-2 `ExpressionDecoder`s) across two complementary human cellular contexts:

1. **Primary Human CD14+ PBMC Monocyte Cytokine Screen (`n = 354` real 10x Genomics `pbmc3k` cells, official `parse` 10M PBMC decoder normalized to DeepMind's exact Table M.4 library depth `S = 52,998`):**
   - **Th1 Positive Control (`IFNG`):** Nailed textbook human monocyte IFN-γ activation (`9` canonical ISGs in top 80 DEGs; **`+CXCL10` #1, `+CXCL9` #2, `+GBP1` #3, `+GBP5` #4, `+IDO1`, `+STAT1`, `+HLA-DRA`, `+B2M`**; downregulation of `-S100A9`, `-S100A8`, `-JUNB`, `-FOS`, `-DUSP1`), orthogonal to `TNF` (`cos = 0.083`).
   - **Zero-Shot Stress Cytokine (`IL6`, explicitly held out as a zero-shot anchor in CellGemma's Parse benchmark):** Predicted acute-phase pro-inflammatory monocyte activation (**`+MMP9`, `+CXCL8` [IL-8], `+CTSB`, `+PLA2G7`, `+CTSL`**, `-S100A9`, `-S100A8`), clustering tightly with `TNF` (`cos = 0.691`).
   - **Honest Caveats on Type-2 & Pruritic Cytokines (`IL4`, `IL13`, `IL31`):** On resting blood monocytes, `IL4` drove complement `C1q` genes (`+C1QB`, `+C1QA`, `+C1QC`; `‖δ_res‖₂ = 3.39`) while `IL13` drove MHC-II / `TMEM176A/B` (`‖δ_res‖₂ = 1.82`), with low overlap between the two (`cos = 0.117`) and `0` hits on classic tissue-macrophage chemokines (`CCL17`/`CCL22`/`ALOX15`). Meanwhile, `IL31` ("the itch cytokine") triggered **`11` interferon/JAK-STAT genes** (`+IFI27`, `+IFIT2`, `+IFIT3`, `+MMP9`, `+IL1RN`) — highlighting how gp130/JAK-STAT cytokines bleed into ISG responses when modeled in resting blood monocytes lacking dermal sensory-neuron `IL31RA` context.

2. **Official In-Distribution `k562` CRISPRi Stress-Axis & Circadian Knockdowns (`S = 12,142`, official `k562` decoder):**
   - **Positive Control (`MYC` KD):** Cleanly reproduced DeepMind's benchmark signature (**`+GYPB`, `+BLVRB`, `+SLC25A37`, `+HBZ`, `+ALAS2`** erythroid maturation; **`-C1QBP`, `-NOLC1`** ribosome collapse; `10` erythroid/MYC control hits).
   - **Circadian Clock (`NR1D1` KD — `#1` in GTEx Skin):** Ranked **`+BHLHE40` (`DEC1`)** — a core circadian transcriptional regulator directly repressed by `REV-ERBα` — as the **#1 upregulated residual gene**.
   - **Cortisol Receptor (`NR3C1`), Chronic-Stress GR Brake (`FKBP5`), & Dual Combinatorial (`NR3C1 + FKBP5`) KD:** All three converged on **`+HSPA1A` (`HSP70`)** — the exact chaperone complex assembling the `NR3C1`–`FKBP5`–`HSP90` glucocorticoid receptor heterocomplex (with `NR3C1` KD simultaneously suppressing **`-HSP90AA1`**) — while dual `NR3C1 + FKBP5` knockdown diverged strongly from the linear sum (`cos(Dual, Linear Sum) = 0.33`; `‖δ‖₂` `0.63` vs. additive `0.97`).

3. **Honest Domain-Boundary Audit & HGNC Self-Correction (GTEx v2 Skin vs. PBMC vs. `k562`):**
   - During visual QA of Figure 3, we caught a silent HGNC legacy-symbol mismatch where `ARNTL` (2016 `hg19` 10x `pbmc3k`) failed to align to modern `BMAL1` (`parse` vocabulary), displaying `0.0`. Adding an explicit `BMAL1↔ARNTL` alias restored true CD14+ PBMC `ARNTL` expression (`0.493`) and added a permanent pytest regression guard.
   - Across our 14 GTEx skin-clock/mast-cell genes, primary 10x CD14+ PBMC monocytes express `NR3C1` (`1.15`), `PER1` (`1.27`), `ARNTL` (`0.49`), `NR1D1` (`0.25`), `FCER1A` (`1.45`), and `HNMT` (`1.73`) — **but 4 skin-resident mast-cell/histamine genes (`MRGPRX2`, `TPSAB1`, `HDC`, `HRH1`) are strictly `0.0` in both PBMCs and `k562`**, defining the hard boundary of what current single-cell perturbation models can and cannot see without primary cutaneous mast-cell training data.

![CellGemma v0.2 Immune Cytokine, Circadian Clock & Stress-Axis Perturbation Audit](./figures/fig3_cellgemma_immune_stress_perturbations.png)

*GTEx Portal API v2 data used under the [GTEx Portal Terms of Use](https://gtexportal.org/home/license). CellGemma (`google/cellgemma-e4b`) used under Apache 2.0.*

---

## Reproducibility

All live data fetching, statistical analysis, CellGemma inference, and figure generation are 100% reproducible:

```bash
# 1. Fetch live openFDA FAERS pharmacovigilance data (21M+ reports)
python3 05-circadian-immune/scripts/fetch_openfda_withdrawal.py

# 2. Fetch live GTEx Portal API v2 expression across 54 tissues (14 genes)
python3 05-circadian-immune/scripts/fetch_gtex_circadian.py

# 3. Compute active-comparator RORs, circadian ODE/PK model, curated CSV/JSON, and Fig 1–2
python3 05-circadian-immune/scripts/analyze_circadian_immune.py

# 4. Run v0.2 CellGemma immune & stress-clock perturbation audit (requires local llama-server on :8080)
python3 05-circadian-immune/scripts/run_cellgemma_immune_stress_audit.py --mode focused --n-predict 160
python3 05-circadian-immune/scripts/plot_cellgemma_immune_stress.py

# 5. Verify all scientific & HGNC-alias invariants
pytest -q 05-circadian-immune/tests
```

### Folder Structure
- `scripts/fetch_openfda_withdrawal.py` — Live openFDA FAERS API fetcher across 8 H1 antihistamines.
- `scripts/fetch_gtex_circadian.py` — Live GTEx Portal API v2 fetcher across 14 circadian/mast-cell/cortisol genes.
- `scripts/analyze_circadian_immune.py` — Active-comparator ROR engine, GTEx skin ranking, coupled 24h physiology + H1 chronopharmacology model, and 300-DPI Fig 1–2 generator.
- `scripts/run_cellgemma_immune_stress_audit.py` — Live `google/cellgemma-e4b` perturbation runner across 10x primary human CD14+ PBMC monocytes (`parse` decoder) & official `k562` CRISPRi controls.
- `scripts/plot_cellgemma_immune_stress.py` — 300-DPI Fig 3 generator & static JSON exporter for `docs/circadian-immune/data/cellgemma_immune_stress.json`.
- `data/raw/` — Raw API provenance JSON files (`openfda_antihistamine_withdrawal.json`, `gtex_circadian_mast_cell.json`).
- `data/curated/` — Audited tables (`openfda_antihistamine_withdrawal.csv`, `gtex_skin_circadian_mast_cell.csv`, `circadian_immune_summary.json`, `cellgemma_immune_stress_audit.csv`, `cellgemma_immune_stress_audit.json`).
- `figures/` — `fig1_openfda_antihistamine_withdrawal_signal.png`, `fig2_circadian_mast_cell_morning_window.png`, & `fig3_cellgemma_immune_stress_perturbations.png`.
- `tests/` — Automated pytest verification suite (`test_circadian_cellgemma.py`).
- `web/index.html` — Mirror of the live browser app deployed at `docs/circadian-immune/index.html`.
