# Investigation 13 — Fiat Credit, Land Scarcity, or Rent Control? A Four-Scale Empirical Housing Audit (v2.0)

**Interactive Web Atlas:** [https://estevecastells.github.io/science/housing-fiat-supply-audit/](https://estevecastells.github.io/science/housing-fiat-supply-audit/)  
**Full Preprint Manuscript (v2.0 Peer-Review Hardened):** [`MANUSCRIPT.md`](MANUSCRIPT.md) · [`Housing_Fiat_Supply_Audit_Preprint.pdf`](Housing_Fiat_Supply_Audit_Preprint.pdf)

> **Scope Notice:** Open-science empirical economic research for educational and academic purposes only. Not investment, real-estate, legal, or policy advice.

---

## Executive Summary (100% Real Official Public Data Through Late 2026)

| Empirical Scale | Official Public Data | Headline Quantitative Finding (v2.0 Peer-Review Hardened) |
| --- | --- | --- |
| **Scale 1: 150 Years (18 Economies)** | JST Macrohistory R6 (`1870–2020`, `2,718` rows) | Pure Fiat (1972–2020) real house-price growth (`+1.75%/yr`) was **62.4% Price-to-Rent valuation expansion** (`Mort/GDP 10.8% → 57.3%` in QE/ZIRP; `P/R 17.7× → 29.8×`). In causal `JSTtrilemmaIV` Pure Fiat LP-IV (`−100 bps` cut, `h=3`), easing raises **Mortgage/GDP (+1.24 pp; 1-way AR p=0.0002, CGM 2-way AR p=0.010)** and **P/R Multiples (+5.58% full / +6.15% common N=668; 1-way AR p=0.013, 2-way p=0.110)** while leaving **Implied Real Rents flat (−0.32%, p=0.61)**. |
| **Scale 2: Global & EU-27/Eurozone** | BIS `WS_SPP` (58 economies, `1970–2024`), 12 Eurostat tables & ECB `MIR`/`BSI` (`2000–2025`) | Across the full EU-26 cross-section (`2015–2025`, `R²=0.333`, `adj R²=0.166`), Demographics/Income (`46.4%`) and Building-Permit Shortfall vs. `2005–2008` (`42.6%`, `ρ=−0.466, p=0.016`) lead dispersion, and permit scarcity predicts full-year **Eurostat 2022–2025 rate-hike resilience (`r=−0.591, p=0.0012`)** (Portugal `+25.6%`, Spain `+16.5%` vs. Finland `−17.2%`, Germany `−16.3%`). *Confound audit:* controlling for `2008–2015` post-GFC busts attenuates cross-sectional permit slopes (`p=0.386`). |
| **Scale 3A: Spain 17 CCAA & 46 Provinces** | INE `IPV`, Base-2025 `IPC 041`, experimental `VTE`, `ETDP`, `HPT`, Jan-1 `Hogares`, `ETCL`, AEAT `IPVA` (`1996–2026`) | Spain's 2015–2025 real `IPV` rose **+41.9%** while real wages fell **−1.5%** (`+44.0%` wedge) amid **−26.6% real outstanding ECB loan-stock contraction** (`€665.2B → €515.8B`) and a **1.83× Jan-1 household-to-new-deed gap** (`939,615` HH vs. `514,609` `ETDP` deeds). Population growth dominates 15-CCAA AEAT real rents (`r=+0.903, p<0.0001`; ratio-denominator audit shows `New/HH` turns `p=0.937` controlling for pop), while experimental web-scraped `VTE` (`1.33%` nationally) correlates with parent-CCAA deflated provincial real `IPVA` (`r=+0.545, p=0.0001`; pop-controlled `p=0.193`). |
| **Scale 3B: Two-Way Rent Regulation** | INE Base-2025 `IPC 041` (`2013-08..2026-11`), AEAT 46-Prov `IPVA` (`2011–2024`), INDEC Argentina (`2017-Q1..2026-Q3`) | Upgrading to Base-2025 `76137` through Nov 2026 and separating all 3 *Zona Tensionada* CCAA (`Cataluña`, `País Vasco`, `Navarra`) from 14 never-treated CCAA reveals statistically significant 33-month CPI rent moderation (**−2.41 real / −2.29 nominal log pts**, exact `C(17,3)=680` perm `p=0.0029–0.0074`, Ranks `#1, #2, #3/17` nominal), whereas IRPF-only 2024 `IPVA` (9.5 mo) is null (`+1.63` real `p=0.158`). Opposite-sign Argentina `DNU 70/2023` single-country audit shows formal-stock mean-reversion (`+55.7%` from `2023-Q4`) remaining below `2019-Q4` (`155.7` vs. `164.5`) as quarterly real growth cooled (`+9.4% → +1.8%`). |
| **Scale 4: 3-Regime Simulator (v2.0)** | Empirically anchored 40-quarter structural counterfactual (bit-for-bit Python ↔ JS parity) | Under identical macro shocks (`−150 bps`, `+1.2%/yr` pop, `+1.5 pp` real VTE), Elastic Supply holds 10-yr real house prices at `−0.1%` (`0%` queue) vs. `+14.7%` in Inelastic Zoning and `+13.5%` (`8.9%` outsider queue) under a 2nd-gen rent cap; strict *ceteris paribus* zoning reform cuts the price surge from `+14.7%` to `+5.7%` and eliminates the queue (`0.0%`). |

---

## Reproducible Pipeline (`scripts/01` – `scripts/08`)

```bash
python3 scripts/01_harvest_housing_data.py
python3 scripts/02_jst_150yr_housing_cantillon_vs_scarcity.py
python3 scripts/03_eu_bis_fiat_credit_vs_permits_horserace.py
python3 scripts/04_spain_17ccaa_and_rent_control_experiments.py
python3 scripts/05_housing_3regime_structural_simulator.py
python3 scripts/06_generate_figures.py
python3 scripts/07_build_paper_pdf.py
python3 scripts/08_export_webapp_data.py
pytest -v tests/test_housing_fiat_supply_audit.py
```

All raw downloads and processed outputs are cryptographically hashed in [`SHA256SUMS.txt`](SHA256SUMS.txt).
