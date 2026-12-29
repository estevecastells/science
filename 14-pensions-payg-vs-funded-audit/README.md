# Investigation #14 — Pay-As-You-Go vs. Funded Capitalization: Four-Scale Pension Sustainability Audit (v2.0)

**Live Interactive Web Atlas:** [https://estevecastells.github.io/science/pensions-payg-vs-funded-audit/](https://estevecastells.github.io/science/pensions-payg-vs-funded-audit/)  
**Preprint Manuscript:** [`MANUSCRIPT.md`](MANUSCRIPT.md) · [`Pensions_PAYG_vs_Funded_Audit_Preprint.pdf`](Pensions_PAYG_vs_Funded_Audit_Preprint.pdf)  
**Scope:** Empirical macroeconomics, demography, and actuarial science research for open scientific and educational use only — not financial, investment, tax, or retirement advice.

## Headline Findings (v2.0 Peer-Review Hardened)
1. **Scale 1 — 150-Year Samuelson–Aaron Condition (`JST Macrohistory R6`, 16 Economies, 1870–2020):**
   - Historical regime reversal: PAYG payroll growth (`g + n`) beat domestic 60/40 portfolios during 1914–1949 (`-1.17 pp`) and the 1950–1984 baby boom (`-1.15 pp`), then flipped sharply during 1985–2020 (`+5.64 pp`).
   - **Risk-Pricing Reality:** Across 1950–2020 combined (`+2.28 pp`, `14/16` economies, Wilcoxon `p = 0.0003`; splice-clean `15/16`, `p = 0.00015`), the spread is strictly an **equity-risk-premium spread**: safe bills+bonds (`+1.61%`) trailed PAYG (`+2.57%`, `-0.95 pp`, `2/16 > 0`, `p = 0.0008`), CRRA certainty equivalents (`gamma = 3`) shrank to `+0.12 pp`, and 100 bp retail fees erased `18.9%` of wealth—whereas **global 60/40 diversification** lifted post-1950 35-year win rates to `96.1%` (`5th-pct = 1.09x`).
2. **Scale 2 — 37 OECD & EU/EFTA Economies (`OECD FPS 2024`, General Gov `COFOG S13`, `EU-SILC`, `EUROPOP2023`):**
   - Separating General Government `COFOG S13` old-age outlays from mixed ESSPROS totals shows funded buffers substitute for public outlays (`r = -0.455, p = 0.0255`) and strongly reduce 2050 public fiscal stress (`r = -0.624, p = 0.0011`).
   - **Complementary Pillars:** Funded assets associate specifically with late-career `55–64` employment (`r = +0.576, p = 0.0032`; prime-age `25–54` placebo null `p = 0.554`), whereas **General Gov old-age outlays**—not funded assets alone—associate with lower 65+ poverty (working-age `18–64` controlled Student-t `p = 0.0045` vs. `p = 0.327`; excl. CHE `p = 0.0152`). Feldstein (1974) savings effects vanish in contribution flows (`p = 0.368`) and first differences (`p = 0.174`).
3. **Scale 3 — Spain Generational Accounts, AIReF Bridge & 17-CCAA Cliff (`INE PROP` & `EAES 2024`):**
   - Exact LGSS Art. 209 non-indexation drag (`-3.74%`) and continuous annuities show proportional balanced-budget PAYG reduces Cohort 2000 real IRR to `+2.07%` (`-38.7%` cut), while RD-ley 2/2023 *Base Máxima / Pensión Máxima* compression drops 1980 top-base IRR to `+2.60%` (`+1.03%` balanced). Risk-matched sovereign bonds yield `0.96x` balanced PAYG (`1.83x` for 60/40).
   - Pure demographic scaling yields `21.20%–24.40%` GDP (`ESSPROS`) / `16.72%–19.24%` (`COFOG S13`); incorporating employment and CPI-erosion dampeners calibrates to `16.96%` GDP, matching AIReF & the 2024 EC Ageing Report. By 2041, Asturias hits `65.4%` dependency (`1.53` workers/senior) vs. Illes Balears `34.2%`.
4. **Scale 4 — Four-System Transition Simulator & Debt-Interest Reversal (2026–2070):**
   - At `r_debt - g = +1.0%`, overnight 100% capitalization front-loads transition debt to `450.0%` GDP by 2070 (above Pure PAYG `416.7%`), though Pure PAYG's post-2070 perpetuity explodes 2026 infinite-horizon PV to `893.9%` vs. `386.3%`. **Swedish NDC (`195.7%` 2070 debt; `297.6%` PV_inf)** and **50/50 Multi-Pillar (`284.8%`; `284.2%`)** outperform both extremes at every interest rate.

## Reproducing End-to-End
```bash
python3 scripts/01_harvest_pension_data.py
python3 scripts/02_jst_150yr_samuelson_aaron_audit.py
python3 scripts/03_oecd_eu_payg_vs_funded_horserace.py
python3 scripts/04_spain_generational_accounting_and_ccaa.py
python3 scripts/05_pension_4system_actuarial_simulator.py
python3 scripts/06_generate_figures.py
python3 scripts/07_build_paper_pdf.py
python3 scripts/08_export_webapp_data.py
pytest tests/test_pensions_payg_vs_funded_audit.py
sha256sum -c SHA256SUMS.txt
```
