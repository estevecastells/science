# Investigation 11 (Paper #5, v2.0): Beyond Static Co-Folding in Cholinergic Urticaria

**Explicit-Bilayer Molecular Dynamics, 2026 Post-Cutoff Cryo-EM (`9PB5`/`9P8Y`/`9WVX`) Benchmarks, and Physics-Validated Design of Topical `TRPM8` Coolants & Sweat-Sparing `MRGPRX2` Antagonists**

- **Live Interactive 3D Web Atlas v2.0 (7 Tabs + 3Dmol.js Bilayer Viewer):** [https://estevecastells.github.io/science/cholu-bilayer-physics-design/](https://estevecastells.github.io/science/cholu-bilayer-physics-design/)
- **Preprint PDF (v2.0 Peer-Review Hardened):** [`CholU_Bilayer_Physics_Design_Preprint.pdf`](./CholU_Bilayer_Physics_Design_Preprint.pdf)
- **Full Manuscript (v2.0):** [`MANUSCRIPT.md`](./MANUSCRIPT.md)

> **Research & Educational Scope Only:** All molecular designs, dermal pharmacokinetic estimates, structural benchmarks, and explicit-bilayer simulations are untested preclinical computational research artifacts—never clinical advice, medical diagnosis, or prescribing guidance.

---

## Core Scientific Findings (v2.0 / Zero-Defect v4 Physics)

1. **Nested Zero-Leakage Bemis–Murcko + Butina (`≥ 0.40`) Multi-Task ML (`14,812` Unique Compounds / `15,493` Rows; Module 02):**
   - `EdgeGINE` (inner-scaffold early stopping) + `LightGBM` + `XGBoost` (`3,254` ECFP4+ECFP6+MACCS+PhysChem features; `500×` bootstrap 95% CIs + full 3-model permuted-label nulls on all 5 tasks): `TRPM8` agonist vs. antagonist polarity **`AUROC = 0.9816`** (`[0.969–0.993]`; null `0.4482`), `TRPM8` agonist `pEC50` `ρ = 0.6379` (null `0.0496`), `CHRM3` sweat-shutdown liability **`ρ = 0.8629`** (null `0.0199`), `HRH1` `ρ = 0.7951` (null `0.0305`), `hERG` `ρ = 0.7088` (null `0.0101`).
   - **Out-of-Cluster Benchmark Honesty:** External calibration (`n = 12` `InChIKey`-verified benchmarks) scores `4/4` strictly `T < 0.40` coolants (`Cooling-10 = 0.823`, `L-Menthol = 0.716`, `Menthyl lactate = 0.661`, `WS-23 = 0.551`) + `WS-3 = 0.848` (`maxT = 0.446`) above `0.50`, rejects `4/4` decoys, and transparently discloses `WS-12 (0.208)`, `Cryosim-1 (0.362)`, and `Icilin (0.005)` out-of-cluster drops.
   - **Honest Small-N Restraint on `MRGPRX2`:** Refuses an overfit small-N classifier (`n = 7` ChEMBL antagonists + `4` anchors = `11`) and confirms the cationic basic-amine divide both raw (`p = 8.88 × 10⁻⁷`) and after **Butina `≥ 0.40` chemical-series collapse (`9/9` vs. `1/6` series, `p = 2.00 × 10⁻³`)**.
2. **25,607 1-Step Commercial-Building-Block De Novo Leads & Full 2,299-Drug FDA Audit (Module 03):**
   - `12,085` Track A `TRPM8` coolants (Pareto-filtered `SA ≤ 4.2`) + `13,522` Track B non-cationic (`basicN = 0`) & ethyl/alkyl benzoate soft-drug ester `MRGPRX2` antagonists (`SA ≤ 3.2`; all 6 MD leads `SA = 1.92–3.26`; zero fabricated `MRGPRX2` OEMs).
   - `GNINA v1.3` redocking: `2026 TRPM8 9PB5` Top-1 `2.45 Å` / Best-9 `1.39 Å`, `CHRM3 4U15` `1.42 Å`, shallow-vestibule `MRGPRX2 7S8O` `4.86 Å`; experimental `6NR2 → 9PB5` `WS-12` pose (`-8.121 kcal/mol`, `HNSGVPAAXJJOPQ-XOKHGSTOSA-N`) and non-clashing best-Vina `Quercetin` (`-9.377 kcal/mol`).
   - Full `2,299`-drug FDA repurposing audit finds **zero safe OTC/dermatological topical hits**.
3. **5-Sample Pre-S1 `Boltz-2 v2.2.1` Temporal Audit (`21 × 5 = 105` Models; `21/21` Clash-Free; `100%` Specified Stereo Preserved; Module 04):**
   - Strictly separates `POST_CUTOFF_2026` (`9PB5`/`9P8Y`/`9WVX`) from `PRE_CUTOFF_2021` (`7S8O`). Intact 4-chain stoichiometry (`4 × 341 aa`) slashes post-cutoff `9PB5` `Cα` RMSD by **`26.8–40.2%`**.
   - Exposes the **Oligomeric `iPTM` Illusion** (`iPTM = 0.9209` ranking a `13.27 Å` off-pocket `WS-12` model above a `3.76 Å` pocket-engaged diffusion sample), `R842A` LOF blindness (`0.2100` vs. `0.1829`), and a **protonation-invariant pre-cutoff `7S8O` `Metformin` mirage** (`P_bind = 0.6195` identically for neutral and `+1` `Metformin`, `2.46×` above Phase 2 `EP262` `0.2519`).
4. **Zero-Defect v4 All-Atom Explicit-`POPC`-Bilayer OpenMM CUDA MD (`19` Systems; `29` Replicas; `580.0 ns` Prod / `637.0 ns` Wall / `820.0 ns` Subunit-Equiv; `0/29` Clashes; `100%` Chirality; Module 05):**
   - **Global 26-neighbor periodic-image separation `≥ 16.66 Å` (`0.0%` frames `< 12 Å`)**, zero chiral exemptions across all 29 trajectories, unique-frame 5-block `OBC2 MM/GBSA`, and uniform `k_pull = 500.0 kJ·mol⁻¹·nm⁻²` (`4 fs` HMR, `2.0 ps` stride) directed `+Z` GPCR SMD (`Δz = 17.3–20.8 Å`, `100%` extracted on pulled runs; buried `TRPM8` VSLD SMD explicitly omitted).
   - **Falsifies Physiological `+1` `Metformin` via Thermodynamic Desolvation Collapse:** Physiological `+1` `Metformin` (`n = 3`) remains kinetically tethered to `E164/D184 (100%/100%)` over 20 ns (`drift = 1.91 ± 1.02 Å`) with a spurious Coulombic SMD drag spike (`81.3 ± 20.8` vs. `48.3 ± 3.2 kcal/mol`), **yet thermodynamic `OBC2 MM/GBSA` collapses by `+22.75 kcal/mol` (`-6.62 ± 3.25` all `n = 3`, Welch `p = 4.30 × 10⁻³`; homogeneous `AmberTools AM1-BCC` `r2/r3` `-8.50 ± 0.08`, `p = 5.27 × 10⁻⁴` vs. `(R)-ZINC-3573 -29.37 ± 0.89 kcal/mol`, explicitly disclosing `r1`'s `OpenFF NAGL` fallback)** alongside loss of `L247 (96% → 20%)` and `F244 (57% → 13%)`.
   - **Non-Cationic `MRGPRX2` Suite:** Plasma-cleavable ethyl-benzoate soft-drug ester **`MRGANT_050`** (`341× C_derm > EP262`, `n = 1` exploratory) leads v4 (`-18.51 ± 0.27 kcal/mol`, `SMD W = 48.1 kcal/mol`, `471 pN`, `L247 100% / W248 98% / W243 95% / E164 0%`); **`MRGANT_077`** (`n = 2`, `3,442× C_derm`) shows `0/2` dissociation (`2.74 ± 1.88 Å`, `1.45×` LE `0.849` vs. `0.586`) while honestly trailing `EP262` on raw `OBC2` (`-13.59 ± 5.42` vs. `-21.10 ± 5.23`, `p = 0.294`); and independent non-hydroxylated indole comparator **`MRGANT_073`** (`n = 1`, non-MMP) loses `100%` of core contacts and relocates **`8.44 Å`** (`F170 = 58.5%`).
   - **4-Chain `TRPM8 9PB5` Suite (`9 × 20 ns = 420` Subunit-ns):** Duplicate-seed `WT` vs. `R842A` (`n = 2 × 4` subunits each) reproducibly collapses pos-842 occupancy across BOTH the 8-subunit pool (**`81.7% → 22.2%`, Welch `p = 3.16 × 10⁻³`**) AND strictly independent trajectory means (**`n = 2` vs. `2`, Welch `p = 0.0236`**) while 8-subunit `OBC2` is null (`p = 0.903`); experimental `6NR2 → 9PB5` `WS-12` reaches `-51.83 kcal/mol` (`63.4% Y745 / 100% R842`); `Quercetin` best-Vina (`-51.82 kcal/mol`, `100% Y745/R842/R1008`, `Cα = 4.14 Å`) proves raw MD cannot replace `TRPM8_POLARITY` ML + PAINS filters; and 3/3 Track A leads show strong VSLD retention (`T8COOL_001` `-37.80`, `100% Y745/Y1005/I846`, `53.7% R842`; chiral `T8COOL_020` `-36.22`, `100% R842 / 97.6% R1008 / 80.5% Y745 / 41.5% Y1005`; **`cis-1,4` `T8COOL_011`** `-40.57`, `82.9% Y745 / 100% Y1005`, noting weak `19.5% R842` and the `Boltz-2` `trans-1,4` vs. MD `cis-1,4` diastereomer distinction).
   - **Calibrated Sweat-Sparing Rat `CHRM3 (4U15)` Counter-MD:** Neutral non-binding control **`Acetaminophen`** (`n = 2`: `-22.23 ± 3.26 kcal/mol`, `p = 0.047` vs. `Tiotropium -49.16 ± 0.61`, `SMD W = 47.8 ± 26.8` vs. `122.2 ± 13.0 kcal/mol`, `0% D147/Y533`) calibrates the non-binding floor. **`MRGANT_077`** (`-23.62 kcal/mol`, **`SMD W = 36.7 kcal/mol`**, strongly reduced `19.5% D147` / `0% Y533`) sits squarely at the neutral non-binding floor (`3.33×` below `Tiotropium`), whereas `cis-1,4` `T8COOL_011` and `T8COOL_001` abolish `D147 (2.4%/0%)` and cut SMD `1.8–2.4×` (`51.1/67.1 kcal/mol`) with intermediate `OBC2` (`-34.58/-37.08`) warranting wet-lab `CHRM3` counter-screening (alongside `MRGANT_050` and `T8COOL_020`).

---

## Repository Structure & Reproducibility

```text
11-cholu-bilayer-physics-design/
├── scripts/
│   ├── 01_harvest_cryoem_and_chembl_polarity.py   # Live RCSB PDB (10 structures) + ChEMBL v3 + 38 verified PMIDs
│   ├── 02_scaffold_ml_and_polarity_oracle.py      # Nested Murcko+Butina CV (EdgeGINE/LGB/XGB + 3-model nulls)
│   ├── 03_synthesizable_denovo_and_fda_screen.py  # 25,607 1-step de novo leads + 2,299 FDA audit + GNINA v1.3
│   ├── 04_boltz2_2026_postcutoff_homotetramer_benchmark.py # 21×5=105 Boltz-2 v2.2.1 pre-S1 & protonation models
│   ├── 05_explicit_bilayer_openmm_md.py           # Zero-defect v4 POPC/Lipid17/Amber14/OpenFF 2.2.0 MD + +Z SMD
│   ├── 06_analyze_and_generate_figures.py         # Master statistical aggregation, DCD geometry & 8 300-DPI figures
│   ├── 07_build_paper_pdf.py                      # Headless Chromium publication preprint PDF builder (<=300w abstract QA)
│   └── 08_export_webapp_data.py                   # Interactive 3Dmol.js Web Atlas v2.0 exporter & docs/ mirror sync
├── data/
│   ├── raw/                                       # 10 experimental PDB .cif files + raw ChEMBL & FDA JSONs
│   ├── processed/                                 # Module 01-06 JSONs, docked SDF poses, 29 v4 MD metrics.json
│   └── structures/                                # boltz2_2026_cifs.tar.gz + explicit_bilayer_md_snapshots.tar.gz (29 v4)
├── figures/                                       # 8 visually QA'd 300-DPI publication figures
├── web/                                           # Interactive 7-tab 3Dmol.js Web Atlas v2.0 (mirrored to docs/)
├── tests/test_bilayer_design.py                   # Automated scientific integrity, v4 physics QA, stereo & 19-row Table 3 parity
├── MANUSCRIPT.md
├── CholU_Bilayer_Physics_Design_Preprint.pdf
└── SHA256SUMS.txt
```

### Run Verification Suite
```bash
pytest -v 11-cholu-bilayer-physics-design/tests/test_bilayer_design.py
```
