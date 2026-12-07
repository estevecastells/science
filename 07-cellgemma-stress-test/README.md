# 07 — Causal Mechanistic Stress-Testing of CellGemma-E4B (Native Unquantized `bfloat16`)

> **Research Software & Open Mechanistic Audit:** All experiments are reproducible computational audits on public datasets (Tahoe-100M/ChEMBL drug chemistry, 10x Genomics `pbmc3k`, and official `google/cellgemma-e4b` weights). Outputs are strictly for methodological research and must not be used for clinical decisions or prescribing guidance.

**Interactive Browser Explorer:** https://estevecastells.github.io/science/cellgemma-audit/  
**Full Preprint Draft (`bioRxiv`-ready):** [`MANUSCRIPT.md`](MANUSCRIPT.md)

---

## Executive Summary

Do single-cell foundation LLMs actually **read molecular structure (SMILES)** when predicting transcriptomic drug responses, or do they rely on **memorized drug-name text shortcuts** from pretraining? And where do they succeed versus silently fail on stereochemistry, dose–response scaling, primary human immune lineages, and weight quantization?

We ran **324 live native `torch.bfloat16` GPU inferences** of Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (`4B` parameters, zero weight quantization, all 42 transformer layers resident in `8.75 GiB` VRAM on a Tesla T4 via zero-copy CPU lookup of the `6.07 GB` per-layer embedding table) across five causal stress tests, reconstructing every output through the official Stage-2 Tahoe-100M (`N = 10,000` genes) and Parse-10M (`N = 18,376` genes) decoders.

### Key Findings (Both Positive Capabilities & Honest Failure Modes)

| Stress Test | Experimental Design (`n = 324` BF16 Runs) | Primary Quantitative Result | Verdict |
|---|---|---|---|
| **Exp 1a–c: Causal Name vs. SMILES Swap** | `2×2` factorial drug-name × SMILES swap across **40 FDA drugs** (8 orthogonal classes) using **strictly independent RNG seeds (`42` vs `137`)**, plus inert butane (`CCCC`) decoy (`n = 10`) & deterministic greedy `T = 0.0` verification (`n = 10`) | `Swap→SMILES = 0.726` (`96.8%` of `0.750` replicate ceiling) vs `Swap→Name = 0.105` (`Cross-Class Floor = 0.109`); **Median SDI = `+0.615` (`95% CI [+0.475, +0.666]`)**, **SMILES wins `40/40 (100%)`**, Wilcoxon **`p = 1.82 × 10⁻¹²`**. Inert butane `Name+CCCC` = `0.075` vs `Blind+CCCC` = `0.086` (`p = 0.432`). Greedy `T = 0.0` SDI = **`+0.848`** (`p = 0.00195`). | **Genuine SMILES-driven causality** — zero drug-name hallucination shortcut |
| **Exp 2: Stereochemistry & Enantiomers** | All **9 verified FDA ChEMBL clinical enantiomer pairs** (racemate vs eutomer at `T = 0.7`, plus **zero-noise greedy `T = 0.0` blinded `@ ↔ @@` optical antipode inversion**) | Named `T = 0.7` pair cosine = `0.577` vs replicate `0.818` (`p = 0.0273`); YET under blinded greedy `T = 0.0` `@ ↔ @@` flip, median cosine = **`0.947`** (`Jaccard = 0.667`, `0/9` bit-exact) with **bimodal fragility**: 5/9 nearly invariant (`Bupivacaine 0.984`, `Omeprazole 0.974`, `Modafinil 0.974`), while 2/9 (`Levofloxacin 0.125`, `Esketamine 0.169`) bifurcate sharply. | **Tokenization fragility, not 3D stereoselectivity** (`Bupivacaine` drops to `0.170` between achiral `C` and `[C@H]`, but stays `0.984` between `@` and `@@`) |
| **Exp 3: 4-Decade Dose–Response** | **12 FDA drugs** (6 potent oncology/GR vs 6 benign) × 4 log10 doses (`0.005, 0.05, 0.5, 5.0 µM`, spanning 10× below Tahoe's `[0.05–5.0 µM]` grid) | Potent median `ΔL2 = +0.0344` (`ρ = +0.60`) vs Benign `ΔL2 = +0.0304` (`ρ = +0.40`), **Mann–Whitney `p = 0.531` (null)**. Even inert butane `CCCC` produces `L2 ≈ 0.671` (severe Stage-2 L2 floor compression). | **Flat amplitude calibration** — cannot separate cytotoxic from benign dose slopes |
| **Exp 4: Primary Human PBMC Lineages** | **4 real lineages** from 10x Genomics `pbmc3k` (`CD14+` Monocyte, `CD3+` T, `MS4A1+` B, `NKG7+` NK; exact `S = 52,998` normalization) × **8 cytokines** (`n = 32`) | `Same-Lineage / Diff-Cytokine` median cosine = **`0.288`** vs `Same-Cytokine / Diff-Lineage` = **`0.049`** vs `Diff-Both = 0.056` (**`p = 3.43 × 10⁻¹⁰`**, ~5.9× stronger lineage dominance). Canonical responses in Monocytes (`IFNG→CXCL10/9/GBP5/1`, `IL1B→CCL2/8`, `IL4→C1QA/B/C`) and NK cells, but **ribosomal/IEG template collapse + spurious B-cell `+IGKC` hallucination** in 7/8 `CD3+` T-cell runs. | **Strong myeloid/NK signal, brittle lymphocyte generalization** |
| **Exp 5: Native `BF16` vs `Q6_K` GGUF** | **18 matched perturbations** (12 Tahoe drugs + 6 `CD14+` PBMC cytokines) run natively in GPU `BF16` vs local CPU `Q6_K` GGUF | Median cosine = **`0.772`** (`Tahoe = 0.815`, `Parse = 0.667`), **`L2 Pearson r = 0.983` (`p = 3.5 × 10⁻¹³`)**, `Spearman ρ = 0.946` — with **one honest OOD quantization outlier** (`IL31` in `CD14+` PBMC: `cos = 0.129`). | **High quantization fidelity**, except on low-signal OOD cytokines |

---

## Methodological Discovery: The Shared-Seed RNG Coupling Trap

During audit verification we caught a subtle benchmarking flaw worth documenting openly: comparing two stochastic (`T = 0.7`) prompt variants generated with the **same RNG seed (`seed = 42`)** artificially inflated Blind-vs-True cosine similarity (`0.877`) *above* an independent-seed replicate of the identical prompt (`seed 42 vs 137`, `0.750`). We eliminated this artifact by evaluating **all `seed = 42` experimental conditions strictly against independent `seed = 137` reference baselines**, restoring clean monotonic causal ordering (`Replicate 0.750 ≥ Blind 0.731 ≥ Swap→SMILES 0.726 ≫ Swap→Name 0.105 ≈ Cross-Class 0.109`) and corroborating the finding under zero-noise greedy decoding (`T = 0.0`, `SDI = +0.848`).

---

## Publication Figures (Visually QA'd at 300 DPI)

1. **Figure 1 — Causal Drug-Name vs. SMILES Structure Attribution** (`fig1_name_vs_smiles_swap_attribution.png`)  
   ![Figure 1](figures/fig1_name_vs_smiles_swap_attribution.png)
2. **Figure 2 — Clinical Enantiomer & Stereochemistry Audit** (`fig2_enantiomer_stereochemistry_audit.png`)  
   ![Figure 2](figures/fig2_enantiomer_stereochemistry_audit.png)
3. **Figure 3 — 4-Decade Dose–Response Calibration & Monotonicity** (`fig3_dose_response_calibration.png`)  
   ![Figure 3](figures/fig3_dose_response_monotonicity.png)
4. **Figure 4 — Multi-Lineage Primary Human PBMC Specificity & `BF16` vs `Q6_K` Quantization Parity** (`fig4_multilin_pbmc_and_quant_parity.png`)  
   ![Figure 4](figures/fig4_multilin_pbmc_and_quant_parity.png)

---

## Reproducibility & Repository Layout

```text
07-cellgemma-stress-test/
├── MANUSCRIPT.md                         # bioRxiv-ready preprint draft
├── README.md                             # This summary
├── scripts/
│   ├── 01_build_experiment_suite.py      # Deterministic 324-run manifest builder (ChEMBL + pbmc3k)
│   ├── 02_run_colab_bf16.py              # Native torch.bfloat16 GPU runner (zero-copy CPU PLE lookup)
│   └── 03_analyze_and_plot.py            # Pure-NumPy Stage-2 decoders, statistics, CSV/JSON & Figs 1–4
├── data/
│   ├── SHA256SUMS.txt                    # Cryptographic integrity hashes for all curated artifacts
│   └── curated/
│       ├── bf16_results.jsonl            # Raw token/text outputs for all 324 native BF16 GPU runs
│       ├── bf16_runtime_meta.json        # Hardware, PyTorch/Transformers versions, VRAM footprint
│       ├── all_324_bf16_runs.csv         # Reconstructed Stage-2 metrics for all 324 runs
│       ├── audit_summary.json            # Structured statistical summary powering tests & web app
│       ├── exp1_name_vs_smiles_swap.csv
│       ├── exp1b_butane_hallucination.csv
│       ├── exp1c_greedy_verify.csv
│       ├── exp2_enantiomer_stereochemistry.csv
│       ├── exp3_dose_response_curves.csv
│       ├── exp3_dose_response_summary.csv
│       ├── exp4_pbmc_multilin_cytokines.csv
│       └── exp5_bf16_vs_q6k_parity.csv
├── figures/                              # 300 DPI visually QA'd PNGs (Fig 1–4)
├── tests/
│   └── test_cellgemma_stress_test.py     # Automated integrity, statistical & parity regression suite
└── web/index.html                        # Static offline explorer (mirrored at docs/cellgemma-audit/)
```

### Reproduce Locally

```bash
# 1. Regenerate the deterministic 324-run prompt manifest (requires cached pbmc3k & Tahoe baseline)
python 07-cellgemma-stress-test/scripts/01_build_experiment_suite.py

# 2. (Optional GPU) Re-run native torch.bfloat16 inference on Colab / CUDA GPU (zero quantization)
#    Uses zero-copy CPU lookup on embed_tokens_per_layer so all 42 transformer layers fit in 8.75 GiB VRAM.
python 07-cellgemma-stress-test/scripts/02_run_colab_bf16.py

# 3. Reconstruct all 324 Stage-2 transcriptomic vectors, statistics, web JSON & 4 figures locally
python 07-cellgemma-stress-test/scripts/03_analyze_and_plot.py

# 4. Run automated verification & checksum suite
pytest 07-cellgemma-stress-test/tests/test_cellgemma_stress_test.py -v
```
