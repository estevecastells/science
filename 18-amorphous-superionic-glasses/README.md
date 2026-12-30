# Investigation 18 (v2.0): The Anti-Crystal Revolution — Earth-Abundant, Cold-Press-Conformable Amorphous Dual-Polyhedral Superionic Glasses

**Peer-Review-Hardened High-Throughput Meta-GGA (`MATPES-r2SCAN-L/XL`) In Silico Melt-Quench Discovery of Earth-Abundant Sodium (`Na⁺`) & Divalent (`Mg²⁺`/`Ca²⁺`) Superionic Glasses, `132,752`-Phase Materials Project DFT Windows, Three-Architecture MLIP Audits, and Full v1.0 → v2.0 Bug-Fix Audit**

- **Live Interactive 3D Web Atlas v2.0 (6 Tabs + `3Dmol.js` Glass Viewer):** [https://estevecastells.github.io/science/amorphous-superionic-glasses/](https://estevecastells.github.io/science/amorphous-superionic-glasses/)
- **Preprint PDF (v2.0):** [`Amorphous_Superionic_Glasses_Preprint.pdf`](./Amorphous_Superionic_Glasses_Preprint.pdf)
- **Full Manuscript (v2.0):** [`MANUSCRIPT.md`](./MANUSCRIPT.md)

> **Computational Research Scope Only:** All simulated glass compositions, bulk room-temperature ionic conductivities, `0 K` static elastic moduli, and `0 K` DFT electrochemical windows are computational materials-physics predictions intended to prioritize Ar-glovebox mechanochemical synthesis—never experimentally verified battery safety or device-performance guarantees.

---

## Core Scientific Findings (v2.0 — Peer-Review Hardened)

1. **Strictly RT-Verified Experimental SSE Audit & Polymorphism Wall (`632` Clean RT Records / `520` Formulas; Modules `01` & `02b`):**
   - Harmonized **OBELiX** (`598` Li entries) + **Iwakiri et al.** (`arXiv:2612.33421v2`) after strictly excluding `348` missing-temperature (`NaN`) rows, `138` duplicate `OBX-*` rows, `15` within/cross-source duplicates, `40` non-RT rows outside `15–35 °C`, and `2,532` unverified text-mined `Tier T4` rows: **`100% Li⁺` (`632 / 632`)** and **`0 / 632` (`0.0%`)** non-Li, sulfide-free (`H₂S`-free), earth-abundant (`≥ 10 ppm`) entries reaching `≥ 1 mS/cm`.
   - Across `66` multi-measurement formulas, **`15 / 66` span `≥ 2` decades** (median `0.642` decades, 90th pct `2.673` decades; irreducible formula-only RMSE **`0.7885 log₁₀`**, OBELiX-only **`0.6499`** across `58` formulas). On `43` compositional descriptors, 5-fold `GroupKFold_by_ReducedFormula` (`ρ = 0.8580`, full 3-model null `0.0226`) and `GroupKFold_by_ChemSys` (`ρ = 0.7129`, 3-model null `−0.0106`) predict identical **`10⁻⁵ mS/cm`** for amorphous `a-NaTaOCl4` (`4.0 mS/cm` exp.) and crystalline `c-NaTaOCl4` (`10⁻⁶ mS/cm` exp.).
2. **Exact `132,752`-Phase Materials Project DFT Grand-Potential Windows (`4,663` Active Ambient Phases; Module `02c`):**
   - Analytical convex-hull evaluation (`MP2020Compatibility`, excluding `19` dilute-defect `Mg149X`/`NaSi68` supercells **and `17` non-ambient high-pressure binary polyhalides/subhalides** such as `NaCl3`/`NaCl7`/`MgCl6`; disclosing missing `TaOCl3`) restores canonical **`NaCl` (`0.00–4.21 V`, `E_decomp@4.2V = 0.0000`)** and `MgCl2` (`0.00–3.37 V`) vs. early sulfide oxidation (`Li6PS5Cl`/`Na3PS4` `V_ox = 2.15 V`, `E_decomp@4.2V = 0.718–0.814 eV/atom`).
   - **`42 / 48` (`87.5%`) Track-1 earth-abundant `Na⁺` glasses** pass `4.2 V` cathode kinetic passivation (`E_decomp@4.2V ≤ 0.10 eV/atom`, median `V_red = 2.16 V → V_ox = 4.04 V`), while all `Zr⁴⁺`/`Al³⁺` halides reduce against `0.0 V` Na metal and must operate as catholytes paired with hard-carbon/alloy anodes or a `NaF` anode buffer.
3. **18-Control `MATPES-r2SCAN-L` Calibration & Anti-Crystal Proof (`screen30`, `80 ps/glass`; Module `03`):**
   - Validated honestly as a **high-specificity binary conductor-vs-insulator classifier** (`all n = 18`: `Spearman ρ = +0.7243, p = 6.76 × 10⁻⁴`; **`4 / 4` hard negative insulators + crystalline `c-NaTaOCl4` score strictly `0.0 mS/cm`**, including genuinely amorphous `a-SiO2` `S(q)/N = 0.048`, `G = 20.61 GPa`, `MSD = 0.10 Å²`)—while transparently disclosing **zero within-conductor ranking power (`n = 11` conductors: `ρ = +0.082, p = 0.811`)**.
   - Directly reproduces the **`c-NaTaOCl4 → a-NaTaOCl4`** anti-crystal jump on identical stoichiometry (`S(q)/N = 0.482 → 0.041`, `0 K` static `G = 11.22 → 4.03 GPa`, `σ_solid = 0.0 → 69.5 mS/cm`).
4. **5 Strictly Born-Stable Gold `screen30` Hits (`7` Pre-Born) & 3 Stage-2 Direct-`300 K` Verified Catholytes (`150` MD Runs, `13.031 ns`):**
   - Across `48` Track-1 `Na⁺` glasses (`43/48` solid hopping, `22/48` `σ_300K ≥ 1 mS/cm`), **`5` strictly Born-stable Gold glasses** (`7` pre-Born) simultaneously pass `~any_melted`, `λ_min(C) > 0.0 GPa`, `σ_300K ≥ 1 mS/cm`, cold-press-conformable `0 K` `G ≤ 6 GPa` (interfacial conformability, *not* Monroe–Newman elastic dendrite suppression `G_SSE > 2 G_Na ≈ 6.6 GPa`), `≤ $20/kg`, and `4.2 V` DFT passivation (`4 / 5` used the conservative `Ea = 0.28 eV` bounded `screen30` projection).
   - Stage-2 **`12 × 260 ps` direct-`300 K` MD + multi-`T` consistency + `n = 3` replicas + Tier C (`r2SCAN-XL` / cold-pressed PBE)** verifies **`3` high-voltage `Na⁺` catholytes** (`28×–31×` cheaper than `$386/kg` `a-NaTaOCl4`, synthesized via Ar-glovebox room-temperature mechanochemical milling):
     - **#1 `0.50 Na2SO4–ZrCl4` (`NA_1A_03`, `$12.32/kg`):** Only system out of `12` passing Module `03`'s strict `MSD ≥ 5.0 Å², 0.65 ≤ α ≤ 1.35` gate at `4/4` temperatures (`300–525 K`; `NA_1A_03`, `NA_1F_01`, and `CAL_01` all clear `≥ 3.0 Å²` at `4/4` temperatures); direct `120 ps` **`300 K` `MSD = 7.22 Å²`, `σ_NE = 30.01`, `σ_coll = 75.58 mS/cm`, `H_R = 0.40`, `G = 5.40 GPa (+4.14)`**; `n = 3` replicas `80.3 ± 38.5 mS/cm`, `G = 4.18 ± 0.45 GPa`, `0/9` melts; `r2SCAN-XL` `60.1 mS/cm`, `u300 = 2.37 mS/cm`, `0/3` melts (stiffens to `G = 6.94 GPa`).
     - **#2 `NaF–Na2O–ZrCl4` (`NA_1F_01`, `$13.77/kg`):** Direct `300 K` `3.33 Å²`, `fw = 0.40 Å²`, `σ_NE = 23.57`, `σ_coll = 27.37 mS/cm`, `H_R = 0.86`, `G = 5.21 GPa (+3.96)`, `3/3` higher-`T` solid-diffusive; `n = 3` replicas `93.8 ± 33.5 mS/cm`, `0/9` melts (`r2SCAN-XL`: `75.6 mS/cm` at `525 K`, `G = 3.37 GPa`, `u300 = 0.00`).
     - **#3 `Na2ZrOCl4` (`NA_1E_02`, `$13.69/kg`, Zr twin of `NaTaOCl4`):** Direct `300 K` `3.13 Å²`, `fw = 0.25 Å²`, `σ_NE = 32.19`, `σ_coll = 8.94 mS/cm`, lowest anode driving force (`0.366 eV/atom`), `n = 3` replicas `134.1 ± 27.9 mS/cm`, `G = 7.11 ± 2.02 GPa`, `0/9` melts (`r2SCAN-XL`: `121.5 mS/cm`, `u300 = 1.57`, `G = 7.51 GPa`).
   - **Honest Stage-2 Demotions & Borderline Audits:** After fixing the v1.0 naked-`B` `Na2B4O7` packing bug to intact covalently bridged `[B4O7]²⁻`, `NA_1C_03`/`04`/`07` stiffened to `G = 7.06–11.60 GPa` (dropping `NA_1C_03`/`04` from Gold), and **`NA_1C_06_050Na2B4O7_AlCl3` (`$1.54/kg`, `screen30` plastic slip `λ_min = −18.52 GPa`) dropped in direct `300 K` deep MD from `2.90` to `1.90 Å²` (`G = 7.30 GPa`) and is explicitly demoted** alongside Born-unstable frozen `NA_1F_08` (`0.57 Å²`); `NA_1B_03` (`3.44 Å²`, `α = 0.35`) is flagged borderline sub-diffusive.
5. **Honest Negative Result on Divalent `Mg²⁺`/`Ca²⁺` Moonshot (`n = 30`) — Electrostatic Melt-Before-Hop Trap:**
   - Only **`1 / 30` (`3.3%`)** (`MG_2C_04_MgI2_ZrBr4`, freezing at direct `300 K` `0.73 Å²`) hops in the solid state (`0 / 30` reach `1 mS/cm` at `300 K`), vs. `43 / 48` (`89.6%`) for `Na⁺` (`median max MSD 5.59` vs. `1.54 Å²`, Mann–Whitney **`p = 2.36 × 10⁻¹²`**)—despite Track-2 glasses being softer (`median G = 3.59` vs. `5.44 GPa`).
6. **Universal PBE `+1.20 to +1.36 GPa` Halide Aerogel Artifact (`n = 24`, 3 Architectures × 2 Functionals; Module `03d`):**
   - Same-functional `PBE/OMat24` cross-architecture parity is tight (`Orb-v3` vs. `MACE-OMAT-0` MAE **`59.3 meV/Å`**, `cos = 0.9976`), yet **all three PBE architectures** exert a universal **`+1.198 to +1.356 GPa`** outward pressure bias vs. `r2SCAN-L` (`r2SCAN-XL` agrees within `−0.116 GPa`), driving bare-PBE `+27.1% to +34.1%` aerogel inflation and cold-pressed PBE `+10.1% to +22.3%` volume rebound.
7. **Confounder-Controlled Mechanistic Law (Module `03c` + `04`):**
   - Exact `df = 43` Frisch–Waugh–Lovell partial Spearman regression controlling for `n_carrier_per_A3` and chemical `family` across `n = 55` amorphous `Na⁺` glasses **retracts** v1.0's `Na–Na` spacing tautology (`partial ρ = +0.054, p = 0.725`) and confounded `Na–O`/Baur pinning claims (`p = 0.315–0.912`), identifying **mean atomic volume (`V/atom`: raw `ρ = +0.566, p = 6.55 × 10⁻⁶`; partial `ρ = +0.444, p = 2.25 × 10⁻³`, `df = 43`; vs. `G_VRH` across `n = 96` `ρ = −0.444, p = 5.94 × 10⁻⁶`)** as the sole surviving structural mobility correlate (`1 − PF` NS `p = 0.085`; `80.3%` = `49/61` intact polyanion-bearing glasses after explicit `H2`/`O–H` reactivity checks).

---

## Repository Structure & Reproducibility

```text
18-amorphous-superionic-glasses/
├── scripts/
│   ├── 01_harvest_experimental_sse_benchmarks.py    # Live OBELiX + Iwakiri curation (632 strictly verified RT records)
│   ├── 02_design_earth_abundant_glass_library.py    # 96-glass library, precursor economics & intact [B4O7]2- packing
│   ├── 02b_experimental_ml_and_polymorphism_audit.py # Polymorphism ceiling (n=66) & 43-desc Formula/ChemSys ML + 3-model null
│   ├── 02c_mp_dft_electrochemical_window_audit.py   # 132,752-phase MP DFT hulls (4,663 ambient phases; NaCl 0.00-4.21 V)
│   ├── 03_gpu_mlip_melt_quench_engine.py            # Meta-GGA r2SCAN melt-quench, 300 MPa cold-press, 0 K elastic & MD
│   ├── 03b_colab_gpu_orchestrator.py                # Optional GPU/shard campaign orchestrator
│   ├── 03c_cross_mlip_and_mechanistic_audit.py      # 96-glass local CN, 1-PF free volume, B-Cl & BH4 intactness QA
│   ├── 03d_three_architecture_force_parity.py       # 24-glass 5-model (ILMlip / Orb-v3 / MACE-OMAT-0) parity audit
│   ├── 03e_stage2_deep_and_validation_runner.py     # Stage-2 direct-300 K MD, n=3 replicas & cross-functional selector
│   ├── 04_analyze_and_generate_figures.py           # Unified Gold/Born/partial-Spearman stats & 6 visually QA'd figures
│   ├── 05_build_paper_pdf.py                        # Headless Chromium preprint PDF builder (<=300-word abstract gate)
│   └── 06_export_webapp_data.py                     # Interactive 3Dmol.js Web Atlas v2.0 exporter & byte-identical sync
├── data/
│   ├── curated/                                     # 632-record RT corpus, 18-control panel, 96-glass library & prices
│   ├── processed/                                   # Master 96-glass CSV, MP DFT windows, 3-arch parity, mechanistic & Stage-2
│   ├── structures/initial/                          # 96 clash-free initial .extxyz supercells
│   └── gpu_results/                                 # 150 MD checkpoint JSONs & equilibrated 300 K .extxyz supercells
├── figures/                                         # 6 visually QA'd 300-DPI publication figures
├── web/                                             # Interactive 6-tab 3Dmol.js Web Atlas v2.0 (mirrored to docs/)
├── tests/test_amorphous_sse_pipeline.py             # Automated physics, integrity & v1.0->v2.0 regression tests
├── MANUSCRIPT.md                                    # Full v2.0 manuscript incl. Section 4.3 Before/After Bug-Fix Audit
├── Amorphous_Superionic_Glasses_Preprint.pdf        # Visually QA'd 13-page preprint PDF (v2.0)
└── SHA256SUMS.txt
```

### Run Verification Suite
```bash
pytest -v 18-amorphous-superionic-glasses/tests/test_amorphous_sse_pipeline.py
```
