# Investigation #15 — Tax Wedges, Capital Taxation & the Empirical Laffer Curve (v2.0)

**Four-Scale Empirical Public-Finance Audit (150-Year JST R6, 38-OECD & EU-27, Spain 17-CCAA, and De-Rigged Neoclassical 3-Regime Dynamic-Scoring Simulator)**

- **Live Interactive 6-Tab Web Atlas:** [https://estevecastells.github.io/science/taxes-laffer-productivity-audit/](https://estevecastells.github.io/science/taxes-laffer-productivity-audit/)
- **Preprint Manuscript:** [`MANUSCRIPT.md`](MANUSCRIPT.md) & compiled PDF [`Taxes_Laffer_Productivity_Audit_Preprint.pdf`](Taxes_Laffer_Productivity_Audit_Preprint.pdf)
- **Verification Test Suite:** [`tests/test_taxes_laffer_productivity_audit.py`](tests/test_taxes_laffer_productivity_audit.py)
- **Cryptographic Provenance:** [`SHA256SUMS.txt`](SHA256SUMS.txt)

> **Scope Notice:** Empirical macroeconomics and public-finance research software for scientific and educational use only; not tax, legal, or financial advice.

---

## Key Peer-Review-Hardened Findings (v2.0)

1. **Scale 1 — 150-Year Macro-Fiscal Convergence Mirage vs. Sovereign Debt Crowding-Out (`JST R6`, 18 Economies, `1870–2020`):**
   - Raw post-1950 non-overlapping 5-year tax-growth correlations (`r = -0.166, p = 0.0086`) vanish once initial income (`beta`-convergence), debt/GDP, and two-way fixed effects are controlled (`p = 0.073`; Armey-Rahn quadratic `p = 0.662`; `I/Y` revenue crowding-out `p = 0.436`).
   - Conversely, **public debt/GDP strongly crowds out BOTH 5-year physical investment `I/Y` (`beta = -0.0430, p = 0.00018`) and 5-year growth (`beta = -0.0102, p = 0.0056`)**.
2. **Scale 2 — 38-OECD Division-Free Corporate Elasticity, Prescott vs. Alesina–Glaeser & Growth Confounds (`OECD`, `Eurostat`, `WDI`, `V-Dem v14`, `2000–2025`):**
   - Across 31 accrual non-hub OECD economies (excluding profit hubs `IRL`/`LUX`/`CHE`/`NLD`, oil `NOR`, and distributed-profits-only `EST`/`LVA`), **division-free direct corporate revenue elasticity is `+0.504` (`p < 0.00001`, rejecting `1.0` at `p < 0.00001`)** (`0–2` lag FD `+0.501`, `p = 0.034`; semi-elasticity `-1.91%/pp`, `-1.66%/pp` excluding `HUN`), demonstrating substantial partial base recovery without 100% Laffer inversion (Ireland `GNI/GDP = 0.726`).
   - Broad labor wedges (`r = +0.729`; 2WFE `p = 0.0077`) and top PIT rates (`2WFE p = 0.0046`, implied peak `~96.4%`) sit firmly left of Laffer.
   - Prescott's combined labor-plus-consumption wedge strongly predicts lower annual hours cross-sectionally (`-11.46 hrs/pp, p < 0.00001`) yet vanishes inside Europe-26 (`p = 0.430`) and first differences (`p = 0.976`)—supporting Alesina, Glaeser, & Sacerdote (2005)—while ages `15–64` participation is null (`p = 0.868`; Kleven, 2014).
   - Cross-sectional CIT–growth correlations (`-0.084, p = 0.00017`) collapse to null inside Core Western OECD-21 (`p = 0.777`) and lagged contiguous 2WFE (`cit_{t-1} p = 0.376`).
3. **Scale 3 — Spain 17-CCAA Pre-2023 Statutory Audit & Andalucía DiD (`INE`, `2000–2025`):**
   - Madrid's `+2.42 pp` `Total Nacional` GDP-share gain (`17.51% -> 19.93%`) reflects an inseparable capital-city agglomeration + fiscal-competition equilibrium: pre-2023 historical tax schedules (`2015–2022`) flip sign and remain null excluding Madrid (`r = +0.164, p = 0.544`).
   - Against common-regime high-tax comparators (`CAT`/`AST`/`ARA`, excluding Foral Navarra), Andalucía's `2019–2024` tax cuts ranked `#1/16` in new corporations (`+2.29/10k, p_2s = 0.0625`) and `ESA 2010 D.5` household direct tax receipts (`+8.90 idx, p_2s = 0.1875`, closely trailed by high-tax `54%`-IRPF Comunitat Valenciana due to Sun-Belt rebound and unindexed national IRPF bracket creep), while aggregate GDP growth remained flat (`-0.13 pp, p_2s = 0.875`).
4. **Scale 4 — De-Rigged Neoclassical 3-Regime Dynamic Scoring (`2026–2045`):**
   - Preserving the Cobb-Douglas labor-share identity, incorporating VAT into Prescott's combined wedge, starting from Spain's `105.0%` debt stock and `0.6%` primary deficit, and scaling Nordic public-capital/childcare returns with institutional trust yields **`23.8%` empirical dynamic self-financing** (`8.8%` Closed/Pillar-Two to `44.1%` Small Profit Hub)—matching Mankiw–Weinzierl / CBO benchmarks.
   - Neither architecture dominates universally: High-Trust Nordic wins when state efficiency is high (`+2.07%` to `+3.22%` GDP, `121.9%–123.0%` debt), whereas Estonian Supply-Side strictly beats Nordic in **Small Open / High-Mobility (`+2.55%` vs. `+1.61%`)** AND **Low-Trust / Public-Inefficiency (`+1.71%` vs. `+0.15%`)** regimes when paired with spending restraint.

---

## Reproducible Pipeline

```bash
python scripts/01_harvest_tax_data.py
python scripts/02_jst_150yr_fiscal_growth_audit.py
python scripts/03_oecd_eu_laffer_wedge_productivity_audit.py
python scripts/04_spain_17ccaa_fiscal_competition_audit.py
python scripts/05_fiscal_supply_3regime_simulator.py
python scripts/06_generate_figures.py
python scripts/07_build_paper_pdf.py
python scripts/08_export_webapp_data.py
pytest -q tests/test_taxes_laffer_productivity_audit.py
```
