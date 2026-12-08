# 07 — Mechanistic Circuit Audit & Wet-Lab Ground-Truth Evaluation of CellGemma-E4B (v2.1, Native Unquantized `bfloat16`)

> **Research Software & Open Mechanistic Audit:** All experiments are reproducible computational audits on real public datasets (Tahoe-100M / ChEMBL chemistry, `10x Genomics pbmc3k`, `Adamson et al. Cell 2016` K562 CRISPRi, `Norman et al. Science 2019` K562 CRISPRa, `Srivatsan et al. Science 2020` SciPlex 3 A549, and official `google/cellgemma-e4b` weights & Stage-2 decoders). Outputs are strictly for methodological research and must not be used for clinical decisions or prescribing guidance.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24974249.svg)](https://doi.org/10.5281/zenodo.24974249)

**Interactive v2.1 Browser Explorer (9 Tabs):** https://estevecastells.github.io/science/cellgemma-audit/  
**Camera-Ready `bioRxiv` Preprint PDF (v2.1):** [`CellGemma_E4B_Mechanistic_WetLab_Audit_Preprint.pdf`](CellGemma_E4B_Mechanistic_WetLab_Audit_Preprint.pdf) · **Markdown Source:** [`MANUSCRIPT.md`](MANUSCRIPT.md) · **Citation Metadata:** [`CITATION.cff`](CITATION.cff) · **Zenodo DOI:** [`10.5281/zenodo.24974249`](https://doi.org/10.5281/zenodo.24974249)

---

## Executive Summary

Do single-cell foundation LLMs genuinely **parse molecular graphs (SMILES) and STRING protein-interaction graphs** through an identifiable internal circuit, or do they rely on memorized text shortcuts? And when evaluated against **real wet-lab Perturb-seq and chemical dose-response ground truth**—strictly separating **100% zero-leakage out-of-distribution (OOD)** benchmarks from **in-distribution** audits, both truncated and **100% untruncated to natural `<eos>` (`2,048` tokens)**—where do they truly generalize versus silently break?

We executed **805 live native `torch.bfloat16` GPU inferences** (`324` Phase-1 adversarial runs on Tesla T4 + `308` Phase-2 wet-lab/KG-swap runs + **`173` full untruncated `2,048`-token natural-`<eos>` runs spanning 100% of all three wet-lab suites** on NVIDIA L4; zero weight quantization) **plus >1,250 white-box 42-layer and 16-head forward passes** (42-layer patching, bidirectional single-head denoising/noising across `L29` & `L35`, 56-head global attention attribution, KV-masked span knockouts, and 42-layer Leave-One-Drug-Out linear probing) on Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b), decoding all outputs through all **five official Stage-2 `ExpressionDecoder` checkpoints** (`tahoe`, `parse`, `k562`, `norman`, `sciplex`).

### Complete 10-Experiment Findings Matrix (Positive Capabilities & Honest Failure Modes)

| Experiment | Design & Scope (`805` Native `BF16` Runs + `42`-Layer / `16`-Head White-Box) | Primary Quantitative Result | Verdict |
|---|---|---|---|
| **Exp 1a–c: Causal Name × SMILES Swap** | `2×2` factorial swap across **40 FDA drugs (8 orthogonal classes)** with independent RNG seeds (`42` vs `137`), plus inert butane `CCCC` decoy (`n = 10`) & greedy `T = 0.0` verification (`n = 10`) | `Swap→SMILES = 0.726` (`96.8%` of `0.750` replicate ceiling) vs `Swap→Name = 0.105` (`Cross-Class = 0.109`); **SMILES wins `40/40 (100%)`**, median `SDI = +0.615`, Wilcoxon **`p = 1.82 × 10⁻¹²`**. Butane decoy null (`p = 0.432`); greedy `SDI = +0.848`. | **Genuine SMILES causality** — zero drug-name shortcut |
| **Exp 2 & 6C: Enantiomers & BPE Tokenization** | All **9 FDA ChEMBL clinical enantiomer pairs** (named `T = 0.7`, blinded greedy `T = 0.0` `@ ↔ @@` flip, & white-box Stage-1 logit JSD) | Greedy `@ ↔ @@` median cosine = **`0.947`** (`0/9` bit-exact; bimodal `Levofloxacin 0.125`, `Esketamine 0.169` bifurcating at `L29`). BPE bracket tokenization (`C → [C@H]`) causes up to **`148.8×` larger** logit JSD (`Bupivacaine`: `0.4685` vs `0.00315`; `7/9` pairs bracket > chiral). | **BPE tokenization fragility**, not 3D stereoselectivity |
| **Exp 3 & 6D: Dose–Response & 42-Layer Probe** | **12 FDA drugs** × 4 log10 doses (`0.005–5.0 µM`) + strict LODO Ridge `log10(dose)` probe across all 42 layers (`Target:+` & `Conc` token) | `Target:+` probe is blind in `L0–L4` (`mean R² = -0.516`) → jumps at **`L05` (`+0.190` via `L05.H6`)** → **peaks at `L23` (`R² = +0.722`)** (`Conc` token `0.983`). Yet Stage-1 logit JSD (`0.408` vs `0.345`, `p = 0.818`) and truncated Tahoe `ΔL2` (`p = 0.531`) stay uncalibrated. | **Internal dose encoding lost in output calibration** |
| **Exp 4 & 6E: Primary PBMCs & `+IGKC` Autopsy** | **4 real `10x pbmc3k` lineages** × **8 cytokines** (`n = 32`) + causal ambient-RNA ablation stripping all 10 MHC/myeloid genes (`n = 12`) | `5.9×` lineage dominance (`0.288` vs `0.049`, **`p = 3.43 × 10⁻¹⁰`**); canonical Monocyte/NK signaling, but `CD3+` T cells hallucinate B-cell `+IGKC` in 7/8 runs. Stripping all 10 ambient genes **worsens** TNF `+IGKC` **Rank `#2 → #1` of 19,881 genes** (`IL4` `#2→#2`). | **Intrinsic unseen T-cell holdout collapse** (not ambient RNA) |
| **Exp 5: `BF16` vs `Q6_K` Quantization Parity** | **18 matched perturbations** (12 Tahoe + 6 `CD14+` PBMC) in native GPU `BF16` vs local CPU `Q6_K` GGUF | **`L2 Pearson r = 0.983` (`p = 3.5 × 10⁻¹³`)**, `Spearman ρ = 0.946`, median cosine **`0.772`** (`Tahoe 0.815`, `Parse 0.667`), with 1 low-signal OOD outlier (`IL31 = 0.129`). | **High quantization fidelity**, except low-signal OOD |
| **Exp 6A–B: White-Box 42-Layer & 16-Head Circuit** | 42-layer self-attn/residual patching + **bidirectional single-head denoising & noising across all 16 heads of `L29` & `L35`** (8 cross-class pairs), 56-head attribution (40 drugs), & KV knockouts | **Layer `L29` recovers `+67.8% ± 5.4%`** (**`211×`** max local layer) via a **dual-route, `1.76×` super-additive circuit**: direct SMILES reader **`L29.H2` (`+15.0%` denoise / `+13.8%` noise; `24.7%` SMILES)** + `Source:`-relay reader **`L29.H6` (`+14.6%` / `+12.8%`; `52.9%` `Source:` attn)** + `L35.H2` (`+6.6%`; joint `L29.H2+L35.H2 = +23.7%`, up to `+58.8%`). Attention–causal **Spearman `ρ = +0.844` (`p = 3.9 × 10⁻⁵`)**. Name KO `0.997` vs Shared-4 SMILES KO `0.711` (`p = 0.0078`). | **Dual-route super-additive `L29` KV-shared bottleneck** |
| **Exp 6F: Stage-2 `BatchNorm1d` Truncation Trap** | Exact rank-by-rank audit of all **5 official Stage-2 `ExpressionDecoder`s** at truncated `max_new_tokens = 160` (`40/40`) vs `bn_mean` / `2,048`-tok `<eos>` | At `40/40`, **4/5 official decoders invert signs**: **`k562` flips `7/7` (`100%`) `+UP` ranks negative (`-0.031` to `-0.110`)**, `norman` `3/7`, `parse` `2/7`, `sciplex` `1–2/7` (only `tahoe` `0/7`). At `bn_mean` or `2,048`-tok `<eos>`, **all `5/5` have `0/7` flips**. | **Critical upstream engineering pitfall** (must not truncate Stage-1) |
| **Exp 7 & 10A (100% OOD): Adamson 2016 + Full `36/36` `2,048`-tok** | **Zero-leakage OOD** (`0` training mentions): `36` single K562 knockdowns (`160` & **all `36/36` at `2,048` tok**), `10X005` 3-branch UPR factorial (`7B`), & `12`-pair CRISPRi KG swap (`7C`) | Untruncated `2,048`-tok lifts **Strong-26 Top-20 DEG direction accuracy `72.5% → 82.5%` (`p = 0.029`; all-36 `p = 0.023`)**, boosts **self-KD `2.7×` (`6/36 → 16/36`)**, and rescues UPR hubs (`HSPA5 r = 0.478, L2 7.69 vs 7.71`; `EIF2S1 0.529`). Honest boundary: all-36 whole-transcriptome `r = 0.287 vs 0.275` MS (`p = 0.392`, `15/36` wins) because **Weak-10 OOD knockdowns (`real L2 = 1.87`) fail to stop (`7/10` saturate `2,048`) and hallucinate `L2 = 7.60` (`4.1×`)**. `7B` Real Add `0.924` > `CG 0.636`; `7C` KG strip `0.655 → 0.269`. | **Real Top-DEG OOD transfer on strong UPR; weak-OOD `4.1×` hallucination** |
| **Exp 8 & 10B (In-Dist): Norman 2019 + Full `30/30` `2,048`-tok** | *Explicitly labeled in-distribution*: `33` single TFs, `30` double-gene pairs (`160` & **all `30/30` Mean-Additive at `2,048` tok**), & `12`-pair CRISPRa KG swap (`8B`) | Top-15 single TFs hit **`98.3%`** sign acc. On **all `30/30` untruncated doubles**, double-counting worsens: **`CellGemma-2048` loses to simple linear `Real Additive (ΔA + ΔB)` on `30/30` pairs (`0/30` wins!)**, dropping median `r` **`0.848 → 0.794` (`p = 1.86 × 10⁻⁹`)** (`88.8%` main vs `34.9%` epistasis, **`p = 3.73 × 10⁻⁹`**, L2 `+37.5%`). On `8B`, **STRING-KG beats Gene Symbol `11/12` (`p = 0.0034`)**. | **Double-counting degrades `30/30` pairs + causal STRING-KG readout** |
| **Exp 9 & 10C: SciPlex 3 Full `96/96` `2,048`-tok vs OOD Ridge** | *In-distribution* `SciPlex 3` A549 (`24` drugs × `4` doses = **`96/96` at `160` AND `2,048` tok**) vs **100% OOD `LODO Ridge(Morgan-2048 + log10_dose)`** | Natural `<eos>` separates across-drug potency (`flat 319` vs `strong 10 µM 2,048` tok), yet within-drug `1,000×` dose scaling fails (`24`-drug slope `ρ = +0.209, p = 0.328` NS; strong-12 `ΔL2 = -0.19` vs real `+5.13`). **100% OOD `LODO Ridge` beats in-distribution untruncated `CellGemma-2048` on `96/96 (100%)` conditions (`r = 0.455` vs `0.054`, `p = 1.78 × 10⁻¹⁷`; `12/12` strong `10 µM` `0.512` vs `0.281`; dose slope `ρ = +0.624, p = 0.0011`)**! | **1-second OOD linear baseline beats 4B virtual cell `96/96` even untruncated** |

---

## Key Methodological Safeguards Documented Openly

1. **Shared-Seed RNG Coupling Trap (Phase 1):** Comparing two stochastic (`T = 0.7`) prompt variants under the same RNG seed (`seed = 42`) inflated Blind-vs-True similarity (`0.877`) *above* an independent replicate (`0.750`). All `seed = 42` experimental runs are strictly scored against independent `seed = 137` reference baselines and corroborated at `T = 0.0`.
2. **Stage-2 `BatchNorm1d` Truncation Sign-Inversion Trap (Phase 2 & v2.1):** DeepMind's official `ExpressionDecoder`s normalize `[is_up, rank, N_up, N_down]` via `BatchNorm1d` calibrated on natural `<eos>` lengths (`bn_mean[2] = 454–1,135`) without sign clamping. Capping generation at `max_new_tokens = 160` silently flips `+UP` signs negative in **4/5 official decoders** (`100%` of `+UP` ranks on `k562`). To eliminate any truncation confound, v2.1 ran **100% of all three wet-lab suites (`173` total natural-`<eos>` runs at `max_new_tokens = 2048`)** and decoded every run with unmodified official checkpoints.
3. **Strict Leakage Labeling:** Every benchmark is explicitly tagged as **`100% ZERO-LEAKAGE OOD`** (`Adamson 2016`, `10x pbmc3k`, `LODO Ridge` on `SciPlex 3`) or **`IN-DISTRIBUTION TRAINING-CORPUS AUDIT`** (`Norman 2019`, `SciPlex 3` for CellGemma).

---

## Publication Figures (All 9 Visually QA'd at 300 DPI)

1. **Figure 1 — Causal Drug-Name vs. SMILES Structure Attribution** (`fig1_name_vs_smiles_swap_attribution.png`)  
   ![Figure 1](figures/fig1_name_vs_smiles_swap_attribution.png)
2. **Figure 2 — Clinical Enantiomer & Stereochemistry Audit** (`fig2_enantiomer_stereochemistry_audit.png`)  
   ![Figure 2](figures/fig2_enantiomer_stereochemistry_audit.png)
3. **Figure 3 — 4-Decade Dose–Response Calibration & Monotonicity** (`fig3_dose_response_monotonicity.png`)  
   ![Figure 3](figures/fig3_dose_response_monotonicity.png)
4. **Figure 4 — Multi-Lineage Primary Human PBMC Specificity & `BF16` vs `Q6_K` Quantization Parity** (`fig4_multilin_pbmc_and_quant_parity.png`)  
   ![Figure 4](figures/fig4_multilin_pbmc_and_quant_parity.png)
5. **Figure 5 — White-Box 42-Layer Mechanistic Circuit (`L29` Bottleneck, 56 Heads, BPE Chirality, Dose Probe & `+IGKC` Autopsy)** (`fig5_mech_interp_42layer_circuit.png`)  
   ![Figure 5](figures/fig5_mech_interp_42layer_circuit.png)
6. **Figure 6 — 100% OOD Adamson 2016 CRISPRi, Stage-2 `BatchNorm1d` Trap, 3-Branch UPR & CRISPRi KG-Swap** (`fig6_adamson_ood_and_kg_causality.png`)  
   ![Figure 6](figures/fig6_adamson_ood_and_kg_causality.png)
7. **Figure 7 — In-Distribution Norman 2019 Epistasis Double-Counting & CRISPRa STRING-KG Causality (`11/12`, `p = 0.0034`)** (`fig7_norman_epistasis_and_crispra_kg.png`)  
   ![Figure 7](figures/fig7_norman_epistasis_and_crispra_kg.png)
8. **Figure 8 — SciPlex 3 A549 Dose–Response vs. 100% OOD `LODO Ridge` & Initial `2,048`-Token Pilot Controls** (`fig8_sciplex3_real_dose_vs_ridge.png`)  
   ![Figure 8](figures/fig8_sciplex3_real_dose_vs_ridge.png)
9. **Figure 9 — v2.1 Full-Scale Paper-Shield Verification: Single-Head Causal Patching (`L29`/`L35` Dual-Route + `1.76×` Synergy) & 100% Untruncated `2,048`-Token Sweeps (`Adamson 36/36`, `Norman 30/30`, `SciPlex 96/96`)** (`fig9_head_patching_and_full_eos_2048.png`)  
   ![Figure 9](figures/fig9_head_patching_and_full_eos_2048.png)

---

## Reproducibility & Repository Layout

```text
07-cellgemma-stress-test/
├── CellGemma_E4B_Mechanistic_WetLab_Audit_Preprint.pdf  # Camera-ready bioRxiv preprint PDF (v2.1, 9 embedded figures)
├── MANUSCRIPT.md                         # Full v2.1 bioRxiv-ready preprint source (Exp 1–10, Tables 1–3, 24 DOI refs)
├── CITATION.cff                          # Machine-readable software & preprint citation metadata (v2.1.0, MIT)
├── README.md                             # This v2.1 summary
├── scripts/
│   ├── 01_build_experiment_suite.py      # Phase-1 deterministic 324-run manifest builder (ChEMBL + pbmc3k)
│   ├── 02_run_colab_bf16.py              # Phase-1 native BF16 GPU runner (Tesla T4, zero-copy CPU PLE)
│   ├── 03_analyze_and_plot.py            # Phase-1 Stage-2 decoders, statistics, CSV/JSON & Figs 1–4
│   ├── 04_mech_interp_42layers.py        # Phase-2 white-box 42-layer patching, 56-head, knockout & probe (L4)
│   ├── 05_build_wetlab_benchmarks.py     # Phase-2 Zenodo wet-lab ground truth (Adamson/Norman/SciPlex 3)
│   ├── 06_run_l4_wetlab_bf16.py          # Phase-2 308-run native BF16 GPU runner (NVIDIA L4)
│   ├── 06b_run_l4_natural_eos_audit.py   # Phase-2 22-run pilot natural-<eos> calibration runner (L4)
│   ├── 06c_run_a100_paper_shield.py      # v2.1 single-head L29/L35 causal patching + 173-run full 2,048-tok sweep (L4/A100)
│   ├── 07_analyze_v2_and_plot.py         # Phase-2 official Stage-2 analysis, OOD Ridge, web merge & Figs 5–8
│   ├── 07b_analyze_v21_paper_shield.py   # v2.1 single-head + full 36/30/96 untruncated stats, CSV/JSON, web merge & Fig 9
│   └── 08_build_paper_pdf.py             # Camera-ready headless-Chromium bioRxiv PDF compiler + <=300-word Abstract QA
├── data/
│   ├── SHA256SUMS.txt                    # Cryptographic integrity hashes for all committed curated artifacts
│   └── curated/
│       ├── bf16_results.jsonl            # Phase-1: all 324 native BF16 outputs
│       ├── wetlab_bf16_results.jsonl     # Phase-2: all 308 native BF16 wet-lab & KG-swap outputs
│       ├── natural_eos_bf16_results.jsonl# v2.1: all 173 full untruncated 2,048-tok <eos> outputs
│       ├── mech_interp_42layers.json     # White-box 42-layer patching, 56-head, knockout, probe & autopsy JSON
│       ├── head_patching_l29_l35.json    # v2.1: bidirectional 16-head denoising/noising patching on L29 & L35
│       ├── audit_summary.json            # Phase-1 structured summary
│       ├── v2_frontier_summary.json      # v2.1 structured summary powering tests & v2.1 web explorer
│       ├── exp1_*.csv .. exp5_*.csv      # Phase-1 curated tables
│       ├── exp6a_*.csv .. exp10_*.csv    # Phase-2 curated tables
│       └── exp6b_head_causal_patching.csv, exp10a/b/c_*_2048.csv  # v2.1 Paper-Shield curated tables
├── figures/                              # 300 DPI visually QA'd PNGs (Fig 1–9)
├── tests/
│   └── test_cellgemma_stress_test.py     # Automated v1.0 + v2.0 + v2.1 integrity, statistical, PDF & checksum suite
└── web/index.html                        # Static offline 9-tab explorer (mirrored at docs/cellgemma-audit/)
```

### Reproduce Locally

```bash
# Phase 1 (324 runs + Figs 1–4)
python 07-cellgemma-stress-test/scripts/01_build_experiment_suite.py
# (Optional GPU) python 07-cellgemma-stress-test/scripts/02_run_colab_bf16.py
python 07-cellgemma-stress-test/scripts/03_analyze_and_plot.py

# Phase 2 & v2.1 (42-layer + 16-head white-box + 308 wet-lab + 173 full 2,048-tok <eos> runs + Figs 5–9 + Preprint PDF)
# Rebuild Zenodo ground-truth cache (`wetlab_ground_truth.npz`, gitignored 6.9 MB):
python 07-cellgemma-stress-test/scripts/05_build_wetlab_benchmarks.py
# (Optional L4/A100 GPU) python 07-cellgemma-stress-test/scripts/04_mech_interp_42layers.py
# (Optional L4/A100 GPU) python 07-cellgemma-stress-test/scripts/06_run_l4_wetlab_bf16.py
# (Optional L4/A100 GPU) python 07-cellgemma-stress-test/scripts/06c_run_a100_paper_shield.py
python 07-cellgemma-stress-test/scripts/07_analyze_v2_and_plot.py
python 07-cellgemma-stress-test/scripts/07b_analyze_v21_paper_shield.py
python 07-cellgemma-stress-test/scripts/08_build_paper_pdf.py

# Run complete automated verification, PDF QA & SHA-256 checksum suite
pytest 07-cellgemma-stress-test/tests/test_cellgemma_stress_test.py -v
```
