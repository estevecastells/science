# 17 · Minimum Wages, Labor-Market Duality & Youth Unemployment (v2.0)

**Interactive Web Atlas:** [https://estevecastells.github.io/science/minimum-wage-labor-duality-audit/](https://estevecastells.github.io/science/minimum-wage-labor-duality-audit/)  
**Preprint PDF:** [`Minimum_Wage_Labor_Duality_Audit_Preprint.pdf`](Minimum_Wage_Labor_Duality_Audit_Preprint.pdf) · **Manuscript:** [`MANUSCRIPT.md`](MANUSCRIPT.md)  
**Scope Notice:** Empirical labor economics and institutional policy research software for scientific and educational use only; not legal, human-resources, or legislative advice.

---

## Headline Empirical Findings (100% Real Public Data — OECD DBnomics, Eurostat, World Bank/ILO & Spain INE)

| Scale | Empirical Scope | Key Finding (v2.0 Peer-Review Hardened) |
| :--- | :--- | :--- |
| **Scale 1 — 38 OECD & EU-27 Economies** | Pure un-spliced `OECD MIN2AVE` + `DEC_I` + `EPL V1/V4` + `CBC` + `Eurostat` + `WB/ILO` (`1995–2025`) | Pure un-spliced within-country 2WFE (`2000–2024`, `G = 28`, `n = 466–648`) confirms strong bottom-tail compression (`+10 pp` Kaitz `-> -0.134 P50/P10`, `p < 0.0001`), yet yields null aggregate slopes for youth unemployment (`-0.61 pp, p = 0.455`; `+GDP ctrl -0.76, p = 0.358`; `+TotU ctrl +0.17, p = 0.576`; pure Eurostat `2009–2024` `-3.17, p = 0.087`), total unemployment (`-0.41 pp, p = 0.427`), NEET (`-0.22 pp, p = 0.796`), and emp/pop (`+0.26 pp, p = 0.544`). Eight **Zero-Statutory-MW High-CBA** economies achieve Europe's lowest mean NEET (`8.94%`) and tightest `P50/P10` (`1.45`). Honestly discloses bivariate null / negative 2WFE slopes on OECD's *de jure* `EPL_R - EPL_T` paper gap (`ESP = -0.42`, `FRA = -0.44`, `ITA = -0.57`). |
| **Scale 2 — Spain `+60.9%` SMI Regional DiD** | `17` CCAAs (`INE EAES 28191` & `EPA 65319/65334`, `2014–2025`; unrounded OLS + employment-weighted WLS) | Spain's uniform national SMI (`10,302.60 -> 16,576 EUR`, `+65.9%` to `17,094` in `2026`, exact `2021` calendar-year effective `13,370 EUR`) drove regional EAES Kaitz to `76.95%` (Canarias) & `75.94%` (Extremadura) vs. `49.75%` (País Vasco), binding `P25` at `15,876 EUR` in Extremadura & Andalucía and compressing `P50/P25` (`r = -0.621, p_perm = 0.0074`, driven by slower high-bite medians). Zero `2018–2019` macro crash (`OLS +0.0239, p_perm = 0.6752`; `WLS -0.0090, p_t = 0.8889`), though **`N = 17` 80% MDE = `2.23%`** over 15 pp Kaitz (`95% CI: -1.23% to +1.94%`) reconciles with Barceló et al. (2021) (`~6%–11%` affected workers / `~0.6%–1.1%` aggregate). The `2014–2018` pre-trend placebo (`r = -0.584, p_perm = 0.0152`) exposes cyclical convergence (baseline-controlled total unemp `-0.0033, p = 0.933`; WLS youth `+0.4314, p = 0.072`; WLS CAGR accel `-0.0804, p = 0.068`). |
| **Scale 3 — Spain `RD-ley 32/2021` & `Ley 20/2021` Audit** | Quarterly `INE EPA` (`65194–65195`, `65159` sector controls, `65178`, `65328–65330`; `2014Q1–2026Q3`) + 5-spec HAC ITS | Private temporality fell **`-11.17 pp`** (`23.68% -> 12.51%`, `12.26%` in `2026 YTD`; all 5 ITS specs `p < 0.0001`): `84.1%` active ordinary-permanent stock expansion vs. `15.9%` active *fijo-discontinuo* growth (caveated for probation churn & SEPE off-season *demandantes*; 2024 peak-to-trough `188.6k`). Public temporality stayed **`27.41%`** (`2.19x` private, `17/17` CCAAs, País Vasco `+28.37 pp`, missing `Ley 20/2021`'s `8%` ceiling). **v2.0 Falsifications:** (1) `INE 65159` negative controls refute reform hours-dilution—private hours (`-5.33%`) fell *less* than Public (`-5.55%`), Public Admin (`-5.79%`), and Manufacturing (`-6.72%`) alongside `+28.8%` sick/parental leave replacements; (2) normalizing `INE 65178` by `+30.46%` indefinite stock growth shows **indefinite underemployment RATE fell (`6.78% -> 6.66% -> 6.18%` 2026 YTD)** alongside economy-wide underemployment (`8.84% -> 7.63% -> 7.18%`). |
| **Scale 4 — 4-Regime Equilibrium Simulator** | Exact bit-for-bit Python↔JS (`max_abs_diff = 0` across `1,024` fuzz states; softplus floors + OECD EPL + youth-weighted P10 pay) | Exact **2 / 2 / 2 three-way multi-winner matrix**: **Single-Contract Flexicurity** wins Baseline (`85.65`) & Deep Downturn (`78.38`); **Nordic High-CBA** wins 24% Monopsony (`92.48`, YouthU `5.33%`) & Apprenticeship Matching (`90.25`, YouthU `4.57%`); and **Flexible Low-MW** wins Competitive + 30% Regional Gap (`72.78`) & 75% Pass-Through Squeeze (`75.80`). Confirmed across 4-way pillar-weight sensitivity profiles. |

---

## Reproducing the Full Pipeline

```bash
python scripts/01_harvest_labor_data.py
python scripts/02_oecd_eu_kaitz_epl_duality_audit.py
python scripts/03_spain_smi_61pct_regional_did.py
python scripts/04_spain_reforma_laboral_fijo_discontinuo_audit.py
python scripts/05_labor_regime_duality_simulator.py
python scripts/06_generate_figures.py
python scripts/07_build_paper_pdf.py
python scripts/08_export_webapp_data.py
pytest tests/test_minimum_wage_labor_duality_audit.py -v
```

All 23 raw official API datasets, processed CSV/JSON outputs, six 300-DPI figures, PDF preprint, and Web Atlas files are verified via `SHA256SUMS.txt`.
