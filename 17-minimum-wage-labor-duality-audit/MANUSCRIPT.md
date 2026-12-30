# Minimum Wages, Labor-Market Duality & Youth Unemployment: A Four-Scale Empirical Audit of OECD Institutions, Spain's +61% SMI Surge, and the 2021 Reforma Laboral

**Authors:** Open Science Lab Research Collective  
**Date:** December 2026 | **Version:** 2.0 (Peer-Review Hardened)  
**Data Provenance:** 23 cached official public datasets (`SHA256SUMS.txt`): OECD DBnomics (`DSD_EARNINGS@MIN2AVE`, `DSD_EARNINGS@DEC_I`, `DSD_EPL@DF_EPL` `VERSION1` & `VERSION4`, `DSD_TUD_CBC@DF_CBC`), Eurostat SDMX (`earn_mw_cur`, `earn_mw_avgr2`, `une_rt_a`, `lfsa_etpgan`, `edat_lfse_20`), World Bank/ILO (`SL.UEM.1524.ZS`, `SL.UEM.TOTL.ZS`, `SL.EMP.TOTL.SP.ZS`, `NY.GDP.MKTP.KD.ZG`), and Spain INE Official API (`EAES 28191`, `EPA 65319`, `65334`, `65328–65330`, `65194–65195`, `65159` sector controls, `65178`).

---

## Abstract

Minimum-wage floors and employment protection legislation (EPL) divide classical competitive theory from monopsony and institutional bargaining frameworks. We conduct a four-scale audit across 38 OECD/EU economies (1995–2025), a regional difference-in-differences (DiD) study of Spain's +60.9% statutory minimum wage (SMI) hike (2018–2025; +65.9% through 2026) across 17 Autonomous Communities (CCAAs), a quarterly audit of Spain's 2021 labor reform (`RD-ley 32/2021`, 2014Q1–2026Q3), and an OECD-calibrated four-architecture simulator.

At Scale 1, pure un-spliced two-way fixed effects (2WFE, 2000–2024, 28 OECD countries, n = 466–648) confirm lower-tail compression: a +10 percentage-point (pp) Kaitz hike reduces P50/P10 dispersion by -0.134 (p < 0.0001), yet yields null aggregate slopes for youth unemployment (-0.61 pp, p = 0.455; GDP-controlled -0.76 pp, p = 0.358; pure Eurostat 2009–2024 -3.17 pp, p = 0.087), total unemployment (-0.41 pp, p = 0.427), NEET (-0.22 pp, p = 0.796), and employment-to-population (+0.26 pp, p = 0.544). Eight zero-statutory-MW high-bargaining economies achieve Europe's lowest NEET (8.94%) and tightest dispersion (P50/P10 = 1.45). At Scale 2, Spain's uniform SMI pushed regional EAES Kaitz ratios to 76.95% (Canarias) and 75.94% (Extremadura) versus 49.75% (País Vasco), binding P25 at 15,876 EUR in Extremadura and Andalucía without a 2018–2019 macro crash (OLS +0.0239, p_perm = 0.6752; WLS -0.0090, p_t = 0.8889), though N = 17 power limits (80% MDE = 2.23%) reconcile with micro-panel estimates while a 2014–2018 pre-trend placebo (r = -0.584, p_perm = 0.0152) exposes cyclical convergence. At Scale 3, 84.1% of Spain's -11.17 pp private temporality drop reflects active ordinary-permanent expansion and 15.9% active *fijo-discontinuo* growth, while public temporality stays 27.41% (2.19x private). Negative controls falsify reform-induced hours dilution (private -5.33% vs. public -5.55% and manufacturing -6.72%), and indefinite underemployment rates fell (6.78% to 6.66%; 6.18% in 2026 YTD). At Scale 4, optimal policy splits 2–2–2 across regimes.

---

## 1. Introduction & Competing Hypotheses

Few debates in empirical economics separate textbook competitive price theory from modern institutional labor econometrics as sharply as statutory minimum wages and employment protection rules. Under the classical competitive benchmark (Stigler, 1946; Neumark & Wascher, 2008), mandating a wage floor above marginal revenue product displaces younger, lower-skill, and lower-productivity regional workers, while steep firing-cost gaps between permanent and fixed-term contracts entrench dual insider–outsider labor markets (Bentolila & Dolado, 1994; Boeri, 2011; Bentolila et al., 2012). Under dynamic monopsony and search-friction models (Card & Krueger, 1994; Manning, 2003; Cengiz et al., 2019; Dube, 2019; Dustmann et al., 2022), employers possess wage-setting markdown power over low-wage workers; moderate floors up to competitive marginal product can compress lower-tail earnings with limited aggregate job loss, while high-coverage collective bargaining or flexicurity institutions can substitute for statutory decrees.

Rather than judging competing frameworks through a single cherry-picked country or headline indicator, this study tests four falsifiable hypotheses across four nested empirical scales:

1. **Scale 1 (Cross-National OECD & EU-27 Institutions, 1995–2025):** Do higher statutory Kaitz ratios (minimum wage relative to median earnings) systematically raise youth (ages 15–24) unemployment, total unemployment, or NEET (ages 15–29 not in employment, education, or training) across 38 advanced economies—or do zero-statutory-MW Nordic/Alpine bargaining systems, bottom-tail compression (`P50/P10`), and *de facto* versus *de jure* firing-cost institutions explain cross-national labor-market performance?
2. **Scale 2 (Spain's +60.9% SMI Natural Experiment, 2014–2025):** Did Spain's rapid statutory minimum wage escalation—from 10,302.60 EUR/year in 2018 to 12,600.00 EUR (+22.30%) in 2019, 13,370.00 EUR effective calendar-year average in 2021 (8 months at 13,300 EUR and 4 months at 13,510 EUR), 15,876.00 EUR (+54.10%) in 2024, 16,576.00 EUR (+60.89%) in 2025, and 17,094.00 EUR (+65.92%) in 2026—compress regional bottom-tail wages and displace regional employment more severely in high-bite Autonomous Communities than in low-bite regions, and what statistical power do 17-CCAA aggregate regressions have relative to administrative worker micro-panels?
3. **Scale 3 (Spain's 2021 *Reforma Laboral* & *Fijo-Discontinuo* Audit, 2014Q1–2026Q3):** Following Royal Decree-Law 32/2021 (`RD-ley 32/2021`, abolishing *obra o servicio* temporary contracts from Q2 2022) and parallel public-sector stabilization rules (`Ley 20/2021`), what share of Spain's private temporality collapse reflects active ordinary-permanent stock expansion versus active *fijo-discontinuo* reclassification, and do in-sample sector negative controls and denominator-normalized rates confirm or falsify claims that labor slack migrated into shorter private hours or higher indefinite underemployment risk?
4. **Scale 4 (Multi-Regime Equilibrium Simulator):** Across six symmetric macroeconomic environments varying employer monopsony markdown, regional productivity dispersion, cyclical downturns, intensive hours flexibility, apprenticeship/ALMP matching, and consumer price pass-through, which labor-market architecture maximizes employment, youth inclusion, youth-weighted expected net real bottom-decile pay, and contract stability?

---

## 2. Data Sources & Methodology

All 23 raw datasets were programmatically harvested from public statistical APIs (`scripts/01_harvest_labor_data.py`, cryptographic checksums recorded in `SHA256SUMS.txt`):

- **OECD DBnomics:** `DSD_EARNINGS@MIN2AVE` (statutory minimum wage relative to full-time median and mean wages, 1995–2024), `DSD_EARNINGS@DEC_I` (`P50/P10`, `P90/P10`, `P90/P50` gross earnings decile ratios, 1995–2024), `DSD_EPL@DF_EPL` (Employment Protection Legislation strictness for regular dismissals `EPL_R` and temporary contracts `EPL_T`, exporting both `VERSION1` long-panel continuity through the latest 2019 OECD wave and `VERSION4` 2019 robustness scores), and `DSD_TUD_CBC@DF_CBC` (Collective Bargaining Coverage percentage, latest country vintage spanning 2016–2024).
- **Eurostat SDMX-CSV & World Bank/ILO:** Harmonized EU/EFTA unemployment (`une_rt_a`, ages 15–24 and 15–74, 2003–2025), temporary employee shares (`lfsa_etpgan`, ages 15–64 and 15–24, 2000–2025), NEET rates (`edat_lfse_20`, ages 15–29, 2005–2025), statutory minimum wages (`earn_mw_cur`, `earn_mw_avgr2`, 2000–2026), and World Bank/ILO harmonized unemployment, employment-to-population, and annual real GDP growth (`SL.UEM.1524.ZS`, `SL.UEM.TOTL.ZS`, `SL.EMP.TOTL.SP.ZS`, `NY.GDP.MKTP.KD.ZG`, 1995–2025).
- **Spain INE Official API (`servicios.ine.es/wstempus`):** Annual Salary Structure Survey (`EAES` table `28191`, 2009–2024 across Total Nacional and all 17 CCAAs: mean, median, P10, P25, P75, P90) and quarterly Labor Force Survey (`EPA`, 51 quarters from 2014Q1 through 2026Q3: full-time/part-time employment `65319`, unemployment by age `65334`, regional total/private/public temporality `65328–65330`, national total and private granular contract stocks explicitly separating *Indefinido Permanente* versus *Indefinido Discontinuo* and temporary subtypes including *sustitución/interinidad* `65194–65195`, effective weekly hours across private, public, Public Administration, Manufacturing, Hospitality, and Agriculture `65159`, and underemployed workers by contract type `65178`).

**v2.0 Econometric Guardrails & Denominator Separation:**

1. **Zero Mid-Series Provider Splicing or Kaitz Mixing:** All headline 2WFE panel regressions (`2000–2024`, country and year fixed effects, country-clustered standard errors with Student-t `df = G - 1`) use strictly un-spliced World Bank/ILO labor outcomes paired exclusively with pure OECD `MIN2AVE` Kaitz ratios (`G = 28`, `n = 648`), verified alongside real GDP growth and total-unemployment controls, `t - 1` lags constructed *prior* to sample-window filtering (`n = 641`), excluding-USA sensitivity (`G = 27`, `n = 623`), and a strictly pure Eurostat LFS `2009–2024` robustness check (`G = 20`, `n = 299`). Eurostat B–N industry-scoped Kaitz (`earn_mw_avgr2`) is never substituted into OECD `MIN2AVE` columns (excluding Malta from OECD regressions and retaining both Cyprus and Malta transparently in the 38-country processed CSV).
2. **Spain Kaitz Denominator Reconciliation:** Three distinct official Kaitz ratios exist for Spain: (a) **OECD `MIN2AVE`** (statutory full-time minimum divided by full-time equivalent median earnings: **52.32%** average in 2022–2024, **53.39%** in 2024); (b) **Eurostat `earn_mw_avgr2`** (private NACE B–N industry-scoped median: **62.17%** average in 2022–2024, **65.9%** in 2024); and (c) **INE `EAES 28191`** (14-payment annual SMI 15,876.00 EUR divided by all-salaried annual median 24,497.17 EUR, which includes part-time and part-year contracts: **64.81%** nationally in 2024, spanning 49.75%–76.95% across CCAAs). All three denominators are kept strictly separated across scales.
3. **Unrounded Regional OLS/WLS & Power Audit:** Scale 2 runs strictly on unrounded floats with HC3 Student-t p-values (`df = n - k`), 10,000-draw two-sided Monte Carlo permutation p-values (`seed = 42`), employment-weighted WLS (`emp_total_2018_k`) for every headline specification, `2014–2018` pre-trend placebos, and an explicit 80%-power Minimum Detectable Effect (MDE) calculation. Scale 3 pairs Newey–West HAC (`maxlags = 4`) interrupted time series (ITS) regressions (`post >= 2022Q2`, COVID dummy `2020Q2–2021Q1`, quarterly seasonal dummies) with a 5-specification robustness grid (`linear_2014_2026`, `slope_change_post_t`, `quadratic_t2`, `recent_2018_2026`, `excl_2026_ytd`), in-sample sector negative controls, and denominator-normalized underemployment rates.

---

## 3. Empirical Results

### 3.1 Scale 1: Cross-National OECD & EU-27 Institutions (1995–2025)

To prevent post-hoc grouping or cross-source Kaitz mixing, the 36 OECD/EU economies with harmonized pure OECD `MIN2AVE` Kaitz or confirmed zero-statutory-MW status are partitioned strictly by rule into four institutional archetypes (Table 1). Cyprus (national statutory floor introduced in January 2023 without a 2022–2024 OECD median ratio) and Malta (observed only in Eurostat B–N industry-scoped `earn_mw_avgr2`, never substituted into OECD `MIN2AVE`) are retained in the 38-country processed dataset and excluded from Table 1. Latest available OECD EPL vintage is 2019 for all economies except Croatia (`HRV`, 2015); OECD collective bargaining coverage (`CBC`) reflects each country's latest official observation across 2016–2024.

**Table 1. Cross-National Labor Market Outcomes by Rule-Based Institutional Archetype (2022–2024 Averages; Pure OECD `MIN2AVE` Kaitz; Sub-Sample Counts Shown as N [EU/EPL/CBC])**

| Institutional Archetype | N (EU/EPL/CBC) | Mean Kaitz (%) | Youth Unemp. 15–24 (%) | Total Unemp. (%) | NEET 15–29 (%) | Temp Share 15–64 (%) | EPL Regular (2019) | EPL Duality Gap | P50/P10 Ratio | CBC (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero Statutory MW (High-CBA Nordic/Alpine) | 8 (8/8/8) | N/A | 13.89 | 5.56 | 8.94 | 12.32 | 2.02 | 0.40 | 1.45 | 83.74 |
| Low-Kaitz Statutory (<48%) | 9 (7/9/8) | 43.16 | 12.88 | 5.25 | 10.14 | 9.95 | 2.15 | 0.74 | 1.81 | 29.20 |
| Moderate-Kaitz Statutory (48–55%) | 11 (8/10/10) | 50.66 | 14.09 | 5.47 | 11.03 | 7.74 | 1.97 | 0.32 | 1.69 | 51.11 |
| High-Kaitz Statutory (>=55%) | 8 (5/7/7) | 60.17 | 14.03 | 4.59 | 11.63 | 12.17 | 2.21 | 0.56 | 1.55 | 50.17 |

Four core empirical findings govern Scale 1 (Table 1 and Figure 1):

1. **Strong First-Stage Compression, Null Aggregate Statutory Unemployment Slope:** Across all 28 economies with pure OECD `MIN2AVE` Kaitz ratios in 2022–2024, higher statutory floors sharply compress bottom-tail dispersion (`P50/P10`: Pearson r = -0.5430, p = 0.0028; HC3 beta = -0.0150 per +1 pp Kaitz, p_t = 0.0036). Within-country 2WFE over 2000–2024 (`G = 28`, `n = 466`) confirms this first stage precisely (beta = -0.0134, country-clustered SE = 0.0025, p < 0.0001). By contrast, cross-sectional statutory Kaitz shows zero aggregate relationship with youth unemployment (`n = 28`: r = +0.0946, HC3 p_t = 0.5909; excluding the USA low-Kaitz outlier `n = 27`: r = -0.0085, p_t = 0.9603; Eurostat B–N `n = 12`: r = +0.3841, p_t = 0.2186) or total unemployment (r = -0.0332, p_t = 0.8582). Pure un-spliced WB/ILO 2WFE (`2000–2024`, `G = 28`, `n = 648`) yields statistically null aggregate slopes across every macro margin: contemporaneous youth unemployment (-0.0612 pp per +1 pp Kaitz, clustered SE = 0.0808, p = 0.4551), real-GDP-growth controlled (-0.0760, p = 0.3580), total-unemployment controlled (+0.0166, SE = 0.0294, p = 0.5764, `R^2 = 0.9725`), properly lagged `Kaitz_{t-1}` (`n = 641`, -0.0890, p = 0.2389), excluding-USA (`G = 27`, `n = 623`, -0.0617, p = 0.4788), pure Eurostat LFS `2009–2024` (`G = 20`, `n = 299`, -0.3168, p = 0.0870), total unemployment (-0.0413, p = 0.4269; GDP-controlled -0.0481, p = 0.3526), EU/EFTA NEET 15–29 (`G = 20`, `n = 368`, -0.0217, p = 0.7959), and employment-to-population (+0.0261, p = 0.5437).
2. **Overall Wage Compression vs. Student-Search Artifacts:** Pooling all 30 EU/EFTA economies—including the 8 zero-statutory-MW regimes where high collective bargaining coverage (`CBC`, mean 83.74%) strongly compresses lower-tail dispersion (`CBC -> P50/P10`, `n = 25`, r = -0.5879, HC3 p_t = 0.0016)—shows that tighter overall bottom-tail compression (`P50/P10`) correlates with higher headline youth unemployment (r = -0.3263, HC3 beta = -8.4248, p_t = 0.0343). Pairing youth unemployment with NEET exposes a vital compositional distinction: Sweden (`SWE`, zero statutory MW, `CBC = 88.0%`, `P50/P10 = 1.37`) reports 22.70% youth unemployment primarily because full-time students actively search for part-time jobs, yet achieves a remarkably low **5.87% NEET rate**. Conversely, Spain (`ESP`: 28.30% youth unemployment, 12.33% NEET), Greece (`GRC`: 26.87%, 15.20% NEET), and Italy (`ITA`, zero statutory MW but 100% sectoral coverage and dual rigidity: 22.23%, 16.77% NEET) combine high youth unemployment with persistent idleness.
3. **Honest Audit of OECD *De Jure* EPL Indicators (Why Paper Scores Mismeasure Southern Duality):** Cross-nationally, OECD's *de jure* `EPL_R - EPL_T` duality gap yields **null bivariate correlations** with temporary employment (`n = 26`: total temporary share r = +0.1807, HC3 p_t = 0.5932; youth temporary share r = +0.0275, p_t = 0.9184) and **negative within-country 2WFE point estimates** over 2000–2019 (`G = 25`, `n = 442`: total temp beta = -1.5583, p = 0.0632; youth temp beta = -2.8678, p = 0.0784), as well as a negative coefficient in the 18-country EU youth unemployment horse-race (`beta = -4.9202`, p_t = 0.0253). This surprising result reflects a well-known measurement limitation of OECD's statutory *de jure* `EPL_T` index: statutory paper restrictions on temporary renewals assign high `EPL_T` scores to Spain (2.47), France (3.00), and Italy (3.13), yielding *negative* OECD duality gaps (`ESP = -0.42`, `FRA = -0.44`, `ITA = -0.57`) despite severe *de facto* enforcement and severance cliffs (e.g., Spain's pre-2021 33-day unfair permanent dismissal plus judicial litigation versus 12-day temporary termination; Bentolila et al., 2012). Meanwhile, holding EPL constant in the EU statutory temporary-share horse-race, Kaitz shows a positive association under `VERSION1` (`n = 18`: beta = +0.4392, p_t = 0.0237) that attenuates to marginal significance under `VERSION4` (`n = 17`, excluding `HRV`: beta = +0.4948, p_t = 0.0572).
4. **Flexicurity & Descriptive Context on Germany's 2015 `Mindestlohn`:** The Netherlands (`NLD`: `EPL_R = 3.61`, duality gap +2.42, 27.10% total and 62.93% youth temporary share) maintains 8.17% youth unemployment and Europe's lowest NEET (4.60%) through tiered youth sub-minimums and flexible student contracts, while Denmark (`DNK`: zero statutory MW, `EPL_R = 1.53`, `CBC = 81.6%`) delivers 5.27% total unemployment and 8.17% NEET with moderate temporality (11.23%). As descriptive context—not a causal counterfactual, given concurrent German labor-market tightness—following Germany's January 2015 national minimum wage introduction (`Mindestlohn`), `P50/P10` compressed from 1.828 (2012–2014) to 1.800 (2016–2019, `Kaitz = 47.23%`) and 1.647 (2022–2024, `Kaitz = 50.06%`) while youth unemployment declined from 8.37% to 6.85% and 6.17% and total unemployment fell from 4.90% to 3.38% and 3.23%, consistent with Dustmann et al. (2022) showing reallocation toward higher-productivity firms rather than aggregate disemployment.

![Figure 1. Cross-national OECD & Eurostat Kaitz, wage compression, and archetype outcomes](figures/fig1_oecd_eu_kaitz_epl_duality.png)

**Figure 1.** Cross-national pure OECD `MIN2AVE` Kaitz ratios, bottom-tail wage compression (`P50/P10`), and institutional archetype outcomes across 38 OECD and EU-27 economies (2022–2024).

---

### 3.2 Scale 2: Spain's +60.9% SMI Surge Across 17 Autonomous Communities (2014–2025)

Between 2018 and 2025, Spain enacted one of the largest peacetime statutory minimum wage escalations in modern OECD history: from 10,302.60 EUR/year (2018) to 12,600.00 EUR (+22.30% in 2019, `RD 1462/2018`), 13,370.00 EUR effective calendar-year average in 2021 (8 months at 13,300 EUR plus 4 months at 13,510 EUR under `RD 817/2021`), 15,876.00 EUR (+54.10% in 2024), 16,576.00 EUR (+60.89% in 2025), and 17,094.00 EUR (+65.92% in 2026). Because Spain applies a single uniform statutory SMI nationwide—compounded by full employer payroll taxes (*cotizaciones sociales*, roughly 30.5%–33% of gross payroll without French-style *allègements généraux* low-wage rebates)—across a 1.55-fold regional median earnings gap between País Vasco (2024 INE EAES median 31,912 EUR) and Canarias/Extremadura (20,632 EUR / 20,905 EUR), regional Kaitz ratios diverged sharply (Table 2, Figure 2A). By 2024, the statutory SMI reached **76.95%** of median annual pay in Canarias, **75.94%** in Extremadura, **73.65%** in Andalucía, and **73.25%** in Murcia, compared with **56.62%** in Madrid, **54.03%** in Navarra, and **49.75%** in País Vasco. In both **Extremadura** and **Andalucía**, the official 2024 EAES lower quartile (`P25 = 15,876.00 EUR`) equals the exact statutory annual SMI, meaning at least 25% of all salaried workers earn at or below the full-time statutory floor.

**Table 2. Spain +60.9% SMI Regional Continuous-Treatment DiD Across 17 CCAAs (Unrounded OLS & Employment-Weighted WLS; Treatment = Pre-Determined 2018 Kaitz Ratio, %)**

| Econometric Test & Outcome (N = 17 CCAAs) | Window | Estimator | Beta (per +1 pp Kaitz_18) | HC3 SE | HC3 p_t | Perm. p (10k) | Pearson r |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| First Stage (Mechanical): Regional Kaitz Surge (pp) | 2018–2024 | OLS | +0.4597 | 0.0624 | <0.0001 | 0.0001 | +0.828 |
| First Stage: Lower-Quartile Compression (Delta P50/P25) | 2018–2024 | OLS | -0.0059 | 0.0025 | 0.0360 | 0.0074 | -0.621 |
| First Stage: Lower-Quartile Pay Growth (% P25) | 2018–2024 | OLS | +0.1564 | 0.2386 | 0.5222 | 0.3780 | +0.230 |
| First Stage: Bottom-Decile Annual Pay Growth (% P10) | 2018–2024 | OLS | -0.4573 | 0.3147 | 0.1668 | 0.2247 | -0.314 |
| First Stage: Regional Median Wage Growth (% Median) | 2018–2024 | OLS | -0.3805 | 0.1186 | 0.0059 | 0.0257 | -0.538 |
| Pre-Trend Placebo: Total Employment Growth (%) | 2014–2018 | OLS | +0.3340 | 0.2248 | 0.1581 | 0.1115 | +0.403 |
| Pre-Trend Placebo: Total Unemployment Change (pp) | 2014–2018 | OLS | -0.2149 | 0.1097 | 0.0688 | 0.0152 | -0.584 |
| Immediate Pre-COVID: Total Emp. Growth (%) | 2018–2019 | OLS | +0.0239 | 0.0496 | 0.6375 | 0.6752 | +0.106 |
| Immediate Pre-COVID: Total Emp. Growth (%) | 2018–2019 | WLS | -0.0090 | 0.0637 | 0.8889 | N/A | N/A |
| Immediate Pre-COVID: Youth Unemp. <25 (pp) | 2018–2019 | OLS | -0.0597 | 0.1859 | 0.7525 | 0.7031 | -0.098 |
| Cumulative Uncontrolled: Total Emp. Growth (%) | 2018–2025 | OLS | +0.1656 | 0.1707 | 0.3474 | 0.3890 | +0.223 |
| Cumulative Uncontrolled: Total Unemp. Change (pp) | 2018–2025 | OLS | -0.2623 | 0.0825 | 0.0062 | 0.0018 | -0.719 |
| Robustness: Emp. CAGR Acceleration (18–25 vs 14–18) | 2014–2025 | OLS | -0.0547 | 0.0496 | 0.2872 | 0.1822 | -0.336 |
| Robustness: Emp. CAGR Acceleration (18–25 vs 14–18) | 2014–2025 | WLS | -0.0804 | 0.0410 | 0.0684 | N/A | N/A |
| Robustness: Total Unemp. Change (Ctrl: U_2018; R2=0.914) | 2018–2025 | OLS | -0.0033 | 0.0382 | 0.9331 | N/A | N/A |
| Robustness: Youth Unemp. Change (Ctrl: Uy_2018; R2=0.474) | 2018–2025 | OLS | +0.2673 | 0.1712 | 0.1407 | N/A | N/A |
| Robustness: Youth Unemp. Change (Ctrl: Uy_2018; R2=0.597) | 2018–2025 | WLS | +0.4314 | 0.2219 | 0.0723 | N/A | N/A |

Table 2 establishes three critical findings that constrain both partisan extremes:

1. **First-Stage Compression Mechanics (`P50/P25` Driven Primarily by Slower High-Bite Medians):** While `Delta Kaitz` (+0.4597 pp per +1 pp `Kaitz_2018`, p_perm = 0.0001) is largely mechanical given a uniform national numerator, `Delta P50/P25` compressed significantly in high-bite regions (beta = -0.0059, p_perm = 0.0074, r = -0.621). Decomposing numerator and denominator reveals an important nuance: high-bite regions did NOT experience statistically faster `P25` percentage growth (+0.1564, p_perm = 0.3780) or `P10` annual earnings growth (-0.4573, p_perm = 0.2247, reflecting part-time/part-year annual earnings dilution in `EAES`), whereas their *median* wages grew significantly slower (-0.3805, p_perm = 0.0257) as the statutory floor caught up from below.
2. **Zero Aggregate Regional Crash in 2018–2019 — Alongside Explicit Power Limits:** Across Spain's cleanest pre-COVID shock window (2018–2019, +22.3% SMI), pre-2018 regional Kaitz bite exhibits near-zero correlation with aggregate employment growth in both unweighted OLS (+0.0239, p_perm = 0.6752) and employment-weighted WLS (-0.0090, p_t = 0.8889), as well as youth unemployment (-0.0597, p_perm = 0.7031). High-Bite Top-5 CCAAs (`Andalucía`, `Canarias`, `Castilla-La Mancha`, `Extremadura`, `Galicia`) and Low-Bite Bottom-5 CCAAs (`Asturias`, `Cataluña`, `Madrid`, `Navarra`, `País Vasco`) expanded closely in parallel through 2025 (Employment Index 115.0 versus 115.9 relative to 2018 = 100; Figure 2C). However, our explicit **80%-power audit (`N = 17`, `df = 15`)** establishes a Minimum Detectable Effect (MDE) of **2.23%** total employment change across a 15 pp regional Kaitz spread (95% CI: **-1.23% to +1.94%**). Consequently, this regional DiD cleanly rules out catastrophic macro job destruction (>2.3%), yet **cannot reject** concentrated micro-econometric effects—reconciling seamlessly with Banco de España (`MCVL` longitudinal panel; Barceló et al., 2021), AIReF (2020), and Gorjón et al. (2022), which estimate **~6%–11% employment loss or forgone hiring among directly affected SMI workers**, translating to **~0.6%–1.1% of aggregate salaried employment** (~90,000–170,000 positions, readily masked at the CCAA aggregate level by Spain's post-COVID tourism rebound and ~1.5 million net immigration inflow).
3. **Pre-Trend Confound Exposure & Weighted Youth/CAGR Warning Signals:** A naive uncontrolled 2018–2025 regression appears to indicate that higher SMI bite *lowered* regional unemployment (`beta = -0.2623`, p_perm = 0.0018, r = -0.719). The mandatory `2014–2018` pre-trend placebo immediately invalidates that causal reading: high-bite regions were already converging rapidly out of Spain's post-2013 unemployment crisis before 2019 (`beta = -0.2149`, p_perm = 0.0152, r = -0.584). Controlling for 2018 baseline unemployment (`R^2 = 0.914`) annihilates the apparent benefit to **-0.0033** (OLS p_t = 0.9331; WLS +0.0104, p_t = 0.8599). Even more tellingly, weighting by regional workforce size (`WLS`) sharpens two marginally significant cautionary slopes: post-2018 employment CAGR acceleration tilts negative (**-0.0804 pp/yr** per +1 pp Kaitz, p_t = 0.0684), and baseline-controlled youth unemployment tilts positive (**+0.4314 pp** per +1 pp Kaitz, p_t = 0.0723, `R^2 = 0.597`).

![Figure 2. Spain +61% SMI regional Kaitz surge and 17-CCAA DiD](figures/fig2_spain_smi_61pct_regional_did.png)

**Figure 2.** Spain's regional Kaitz bite surge (2018–2024), clean pre-COVID 2018–2019 employment DiD across 17 CCAAs, and 2014–2025 High-Bite Top-5 versus Low-Bite Bottom-5 event study.

---

### 3.3 Scale 3: Spain's 2021 *Reforma Laboral* & *Fijo-Discontinuo* Forensic Audit (2014Q1–2026Q3)

Following Royal Decree-Law 32/2021 (abolishing *obra o servicio determinado* contracts, which plunged -71.10% from 1,488.7k in 2021 to 430.2k in 2025), Spain's labor reform became one of Europe's sharpest policy controversies. Official INE EPA quarterly series through 2026Q3—upgraded in v2.0 with **in-sample sector negative controls** (`INE 65159`), **denominator-normalized underemployment rates** (`INE 65178`), and a **5-specification HAC ITS robustness grid**—separate real structural gains from misattributed narratives (Table 3, Figures 3–4).

**Table 3. Forensic Decomposition of Spain's 2021 Labor Reform, In-Sample Sector Negative Controls, and Denominator-Normalized Underemployment Rates (INE EPA, 2014Q1–2026Q3)**

| Indicator (INE EPA Official Series) | 2019 Mean | 2021 Mean | 2025 Mean | 2026 YTD | Change 21–25 | Change 19–25 | ITS Linear (22Q2) | HAC p_t | 5-Spec ITS Robustness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Private-Sector Temporary Share (%) | 25.92 | 23.68 | 12.51 | 12.26 | -11.17 pp | -13.41 pp | -9.98 pp | <0.0001 | Robust (-9.98 to -6.76 pp, all p<0.0001) |
| Public-Sector Temporary Share (%) | 27.66 | 31.21 | 27.41 | 27.15 | -3.80 pp | -0.25 pp | -3.23 pp | 0.1435 | Null/fragile (-3.45 to +0.69 pp, p=0.05–0.94) |
| Private Ordinary Permanent Share (%) | 71.47 | 73.84 | 83.23 | N/A | +9.39 pp | +11.76 pp | N/A | N/A | Active-stock expansion (84.1% of temp drop) |
| Private Active *Fijo-Discontinuo* (%) | 2.61 | 2.48 | 4.26 | N/A | +1.78 pp | +1.65 pp | +1.44 pp | <0.0001 | Robust (+1.41 to +1.46 pp, all p<0.0001) |
| Combined Private Temp + Active FD (%) | 28.53 | 26.16 | 16.77 | N/A | -9.39 pp | -11.76 pp | -8.54 pp | <0.0001 | Robust (-8.61 to -5.29 pp, all p<0.0001) |
| Private Weekly Hours (Treated, h/wk) | 32.85 | 31.05 | 31.10 | 30.93 | +0.16% | -5.33% | -0.24 h | 0.6253 | Null across all 5 specs (p=0.52–0.80) |
| Public Weekly Hours (Neg. Control, h) | 30.62 | 29.02 | 28.92 | 28.33 | -0.34% | -5.55% | -0.26 h | 0.5138 | Fell MORE than private (-5.55% vs -5.33%) |
| Public Admin Weekly Hours (Neg. Ctrl) | 31.92 | 29.93 | 30.07 | 29.90 | +0.50% | -5.79% | N/A | N/A | Fell MORE than private (zero SMI bind) |
| Manufacturing Weekly Hours (Neg. Ctrl) | 35.70 | 33.65 | 33.30 | 32.97 | -1.04% | -6.72% | N/A | N/A | Fell MOST (-6.72%, high-wage control) |
| Sick/Parental Leave Replacements (k) | 588.5 | 642.3 | 757.9 | 776.6 | +17.99% | +28.79% | N/A | N/A | Surged +28.8% (IT absenteeism & 16w leave) |
| Underemployed Indefinite Count (k) | 833.0 | 875.5 | 1,067.3 | N/A | +21.91% | +28.12% | +301.8k | 0.0007 | Denominator grew +30.46% (12.29M to 16.04M) |
| **Underemp. Rate Among Indefinite (%)** | **6.78** | **7.04** | **6.66** | **6.18** | **-0.38 pp** | **-0.12 pp** | +1.81 pp | 0.0149 | Level FELL; quadratic ITS p=0.0626 |
| **Economy-Wide Underemp. Rate (%)** | **8.84** | **9.34** | **7.63** | **7.18** | **-1.71 pp** | **-1.20 pp** | +1.11 pp | 0.2185 | Null/neg. in t2 (-0.04) & 2018+ (-0.62 pp) |
| Underemployed Temporary Count (k) | 806.6 | 805.1 | 510.3 | N/A | -36.62% | -36.73% | -181.8k | <0.0001 | Robust (-217.6k to -180.5k, all p<0.0001) |

Four decisive findings—including two major peer-review corrections over v1.0—emerge from Table 3:

1. **84.1% Active Ordinary-Permanent Expansion vs. 15.9% Active *Fijo-Discontinuo* Reclassification (With Churn & SEPE Caveats):** Between 2021 and 2025, private-sector temporality dropped **-11.17 pp** (23.68% to 12.51%, reaching 12.26% in 2026 YTD; ITS structural break robust across all 5 specifications from -9.98 pp to -6.76 pp, all p < 0.0001). Active private *fijos-discontinuos* doubled from 328.1k (2.48%) to 655.3k (4.26%; +1.78 pp, ITS +1.41 to +1.46 pp across all 5 specs, p < 0.0001), peaking at 765.7k in summer 2024 (peak-to-trough 2024 swing **188.6k** from 765.7k to 577.1k; average summer-minus-winter amplitude expanded 3.5-fold from 20.7k in 2017–2019 to 71.9k in 2023–2025). Strictly within EPA's active-worker stock, **15.9%** of the 2021–2025 private temporality decline (12.3% on 2019–2025) reflects active *fijo-discontinuo* growth while **84.1%** (+9.39 pp, lifting ordinary permanent share from 73.84% to 83.23%) reflects ordinary-permanent stock expansion. Importantly, active-stock shares do not capture two administrative turnover margins documented by FEDEA (Conde-Ruiz et al., 2023): elevated probation-period (*periodo de prueba*) terminations on newly signed permanent contracts, and inactive off-season *fijos-discontinuos* excluded from SEPE registered unemployment (*demandantes con relación laboral*), whereas INE EPA strictly follows ILO survey rules counting only active working *fijos-discontinuos* in employment.
2. **Public-Sector Temporality Double Standard (17/17 CCAAs & Missed `Ley 20/2021` Target):** While private temporality halved to 12.51%, Spanish public-sector temporality stayed trapped at **27.41%** in 2025 (27.15% in 2026 YTD; **2.19 times** the private rate; ITS null across slope-change, quadratic, and 2018+ specifications, p = 0.47–0.94), far missing `Ley 20/2021`'s statutory 8% end-2024 ceiling despite repeated Court of Justice of the European Union (`TJUE`) rulings against serial *interino* abuse (*Sánchez Ruiz*, C-103/18; C-59/22). In 2025, public temporality exceeded private temporality in **all 17 out of 17 CCAAs**, led by País Vasco (41.18% public versus 12.80% private, +28.37 pp gap) and Canarias (39.17% versus 11.05%, +28.12 pp).
3. **In-Sample Negative Controls Falsify SMI/Reform Attribution for Shorter Weekly Hours:** Between 2019 and 2025, private effective weekly hours (`INE 65159`) declined **-5.33%** (32.85 to 31.10 hrs/wk; flat +0.16% between 2021 and 2025, null post-2022Q2 ITS across all 5 specs, p = 0.52–0.80), causing total weekly person-hours (+6.39%) to lag headcount growth (+12.35%). In v2.0, adding **three untreated negative-control sectors** directly falsifies attributing this decline to the SMI or `RD-ley 32/2021`: private hours fell **less** (-5.33%) than **Public Salaried** (-5.55%, zero SMI bind), **Public Administration** (-5.79%, zero SMI bind and regional 35-hour workweeks), and **High-Wage Manufacturing** (-6.72%, low SMI bite), while Hospitality (-5.52%) and Agriculture (-5.82%) tracked the exact same economy-wide trajectory (Figure 4A). Moreover, economy-wide part-time share *declined* from 14.62% (2019) to 13.68% (2025) and 13.40% (2026 YTD), while temporary contracts substituting sick and parental leaves (`tot_temp_sust_k`) surged **+28.79%** (588.5k in 2019 to 757.9k in 2025 and 776.6k in 2026 YTD)—identifying economy-wide post-2019 absence and leave expansions (`RD-ley 6/2019` 16-week equalized paternity leave, elevated *incapacidad temporal* sick-leave incidence, and negotiated shorter workweeks) rather than employer hours-rationing in response to SMI or `RD-ley 32/2021`.
4. **Denominator Normalization Reverses the Indefinite Underemployment Narrative:** Although raw underemployed indefinite headcount (`INE 65178`) rose +28.12% from 833.0k (2019) to 1,067.3k (2025; ITS +301.8k, p = 0.0007), Spain's total indefinite workforce expanded even faster (**+30.46%**, from 12.29M to 16.04M). Normalizing by the expanding denominator reverses the conclusion: the **underemployment rate among indefinite workers fell** from 6.78% (2019) and 7.04% (2021) to **6.66%** (2025) and **6.18%** (2026 YTD), and the **economy-wide underemployment rate fell** monotonically from 8.84% (2019) to **7.63%** (2025) and **7.18%** (2026 YTD; quadratic ITS -0.04 pp, p = 0.9435; 2018+ ITS -0.62 pp, p = 0.0686; Figure 4B). Thus, the surge in underemployed permanent headcount reflects mechanical compositional reallocation (`47.7% -> 62.9%` of all underemployed now hold permanent contracts) rather than a rising rate of involuntary part-time distress. Similarly, Spain's youth (<25) unemployment fell to 24.88% in 2025 and 23.88% in 2026 YTD (23.33% in 2026Q3), and the apparent linear ITS jump (+5.65 pp, p = 0.1111) was purely a curvature artifact that vanishes under quadratic (`t^2`: +1.66 pp, p = 0.5267) and 2018+ (-1.02 pp, p = 0.5871) specifications.

![Figure 3. Spain 2021 Reforma Laboral public vs private divergence and Fijo-Discontinuo attribution](figures/fig3_spain_reforma_laboral_fijo_discontinuo.png)

**Figure 3.** Quarterly public versus private temporality divergence (2014Q1–2026Q3), active private contract composition attribution (84.1% ordinary permanent versus 15.9% active *fijo-discontinuo*), and 17-CCAA public–private gaps (2025).

![Figure 4. Spain sector negative controls for weekly hours and denominator-normalized underemployment rates](figures/fig4_spain_hours_and_underemployment_valves.png)

**Figure 4.** In-sample `INE 65159` sector negative controls falsifying reform-specific hours dilution alongside `+28.8%` sick/parental leave replacements (Panel A), and denominator-normalized `INE 65178` underemployment rates versus raw indefinite headcount (Panel B).

---

### 3.4 Scale 4: Multi-Regime Equilibrium Simulator (4 Architectures x 6 Scenarios)

To synthesize Scales 1–3 transparently without single-winner rigging, Module 05 v2.0 (`scripts/05_labor_regime_duality_simulator.py`, mirrored bit-for-bit in the interactive Web Atlas via deterministic half-away-from-zero rounding with zero divergence across 1,000 random fuzz states) simulates four OECD-anchored labor-market architectures using smooth asymptotic softplus unemployment floors (eliminating hard-clamp censoring), an explicit 9%-scaled payroll funding wedge for ALMP intensity, our empirical OECD 2WFE `P50/P10` slope (`-0.0134`), and **youth/low-wage-weighted expected net real bottom-decile pay** (`0.60 * youth_unemp + 0.40 * total_unemp` employment discount):

1. **Flexible Low-Floor Market (US / Anglo):** `Kaitz = 36%`, `EPL_R = 0.45`, `EPL_T = 0.30`, `CBA = 15%`, low ALMP wedge (`0.20`).
2. **High Uniform MW + Rigid *De Facto* Dual EPL:** `Kaitz = 66%`, *de facto* Southern severance/litigation cliff (`EPL_R = 2.65`, `EPL_T = 1.40`—explicitly modeling real-world firing-cost dualism rather than OECD's *de jure* paper `EPL_T`), zero regional differentiation.
3. **Single Open-Ended Contract + Backpack Flexicurity:** Literal single-contract parity (`EPL_R = 1.35`, `EPL_T = 1.35`, zero firing-cost cliff), moderate `Kaitz = 50%`, `ALMP = 0.55`, 25% regional differentiation, 3 pp youth entry tier.
4. **Zero Statutory MW + Nordic High-CBA & Apprenticeship:** OECD-aligned Nordic EPL (`EPL_R = 1.90`, `EPL_T = 1.75`, between Denmark and Finland), `CBA = 85%`, high ALMP (`0.90`, paying an explicit 8.1% payroll funding wedge), 55% sectoral/regional differentiation, and an 8 pp dual-apprenticeship youth tier.

**Table 4. Equilibrium Outcomes Across Four Labor-Market Architectures in Key Macro Scenarios (Module 05 v2.0)**

| Scenario & Architecture | Eff. Kaitz (%) | Total Unemp. (%) | Youth Unemp. <25 (%) | Temp / Precarious (%) | Eff. Weekly Hours | Expected Net Real P10 Index | Composite Welfare (0–100) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline: Flexible Low-MW** | 40.13 | 4.20 | 10.40 | 5.62 | 32.82 | 92.98 | 78.95 |
| **Baseline: High-MW Rigid Dual** | 77.65 | 9.24 | 24.81 | 20.80 | 32.15 | 121.01 | 62.10 |
| **Baseline: Single-Contract Flex.** | 56.62 | 3.79 | 8.95 | 5.39 | 32.83 | 111.06 | **85.65** |
| **Baseline: Nordic High-CBA** | 59.37 | 4.05 | 8.02 | 7.56 | 32.77 | 111.85 | 84.58 |
| **High Monopsony (24%): Flexible Low-MW** | 37.23 | 3.73 | 9.36 | 5.62 | 32.83 | 90.05 | 79.30 |
| **High Monopsony (24%): High-MW Rigid Dual** | 69.47 | 3.59 | 11.74 | 17.97 | 32.68 | 148.42 | 82.80 |
| **High Monopsony (24%): Single-Contract Flex.** | 51.97 | 2.52 | 6.33 | 4.96 | 32.85 | 119.25 | 91.33 |
| **High Monopsony (24%): Nordic High-CBA** | 56.30 | 2.32 | 5.33 | 6.80 | 32.83 | 124.80 | **92.48** |
| **Comp. (2%) + 30% Gap: Flexible Low-MW** | 46.03 | 5.00 | 13.07 | 6.00 | 32.81 | 81.02 | **72.78** |
| **Comp. (2%) + 30% Gap: High-MW Rigid Dual** | 94.29 | 17.40 | 45.72 | 25.17 | 31.41 | 85.36 | 26.95 |
| **Comp. (2%) + 30% Gap: Single-Contract Flex.** | 66.07 | 7.36 | 17.93 | 7.58 | 32.55 | 92.85 | 69.45 |
| **Comp. (2%) + 30% Gap: Nordic High-CBA** | 65.61 | 7.58 | 15.86 | 9.53 | 32.53 | 90.63 | 68.35 |
| **Downturn (-8% Cliff): Single-Contract Flex.** | 58.23 | 5.82 | 14.23 | 5.85 | 32.80 | 105.95 | **78.38** |
| **Downturn (-8% Cliff): High-MW Rigid Dual** | 80.49 | 13.44 | 36.08 | 24.91 | 32.18 | 110.05 | 44.55 |
| **75% Pass-Through Squeeze: Flexible Low-MW** | 43.39 | 4.70 | 11.80 | 5.73 | 32.79 | 87.10 | **75.80** |
| **75% Pass-Through Squeeze: High-MW Rigid Dual** | 86.84 | 12.57 | 33.74 | 23.57 | 30.67 | 86.02 | 40.93 |

**Table 5. Full 6-Scenario x 4-Architecture Composite Labor Welfare Matrix (0–100 Equal-Weight 4-Pillar Index; Exact 2–2–2 Multi-Winner Split)**

| Stress Scenario | Flexible Low-MW | High-MW Rigid Dual | Single-Contract Flex. | Nordic High-CBA | Composite Winner | Lowest Youth Unemp. |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| Empirical OECD/EU Baseline | 78.95 | 62.10 | **85.65** | 84.58 | Single-Contract Flex. | Nordic High-CBA (8.02%) |
| High Employer Monopsony (24%) + Boom | 79.30 | 82.80 | 91.33 | **92.48** | Nordic High-CBA | Nordic High-CBA (5.33%) |
| Competitive Market (2%) + 30% Regional Gap | **72.78** | 26.95 | 69.45 | 68.35 | Flexible Low-MW | Flexible Low-MW (13.07%) |
| Deep Cyclical Downturn (-8%) + Cliff Stress | 72.95 | 44.55 | **78.38** | 76.05 | Single-Contract Flex. | Nordic High-CBA (13.81%) |
| High Dual-Apprenticeship & ALMP Matching | 80.83 | 69.28 | 90.20 | **90.25** | Nordic High-CBA | Nordic High-CBA (4.57%) |
| High Pass-Through (75%) + Hours Squeeze | **75.80** | 40.93 | 74.68 | 72.85 | Flexible Low-MW | Flexible Low-MW (11.80%) |

Tables 4–5 and Figure 5 establish an exact **2 / 2 / 2 three-way multi-winner matrix**: **Single-Contract Flexicurity** leads in the Empirical Baseline (85.65) and Deep Cyclical Downturn (78.38); **Nordic High-CBA** wins outright under High Employer Monopsony (92.48, lowest youth unemployment 5.33%) and High Dual-Apprenticeship Matching (90.25, youth unemployment 4.57%), while even **High-MW Rigid Dual** outperforms **Flexible Low-MW** under 24% monopsony (82.80 vs. 79.30); and **Flexible Low-MW** wins outright under Competitive Pricing + 30% Regional Gap (72.78) and 75% Price Pass-Through Squeeze (75.80). Because bottom-decile expected pay now discounts by low-wage/youth unemployment risk, extreme uniform floors causing 45.72% youth unemployment no longer dominate expected real P10 pay (`Single-Contract Flex.` 92.85 beats `High-MW Rigid Dual` 85.36 under the 30% regional gap). Explicit 4-way pillar-weight sensitivity (`simulator_pillar_weight_sensitivity.csv`) confirms full qualitative stability: shifting to `Pro-Employment` (40/35/15/10) preserves the exact 2–2–2 split, `Pro-Real-Pay` (15/15/55/15) shifts the two competitive scenarios from `Flexible Low-MW` to `Single-Contract Flex.`, and `Pro-Stability` (20/20/20/40) shifts the two Nordic wins to `Single-Contract Flex.`

![Figure 5. Multi-regime labor simulator Kaitz curve and 6-scenario matrix](figures/fig5_labor_regime_simulator_and_kaitz_curve.png)

**Figure 5.** Smooth Kaitz equilibrium response under 0%, 12%, and 24% monopsony markdown (Panel A), youth-weighted expected real P10 pay versus youth unemployment frontier (Panel B), and the 6-scenario 2–2–2 multi-winner welfare heatmap (Panel C).

---

## 4. Discussion, Policy Synthesis & Peer-Review Changelog

### 4.1 Reconciling Classical Competitive Theory, Monopsony, and Institutional Duality

Synthesizing all four scales (Figure 6) explains why unidimensional ideological narratives break against real OECD and Spanish data:

- **Moderate Wage Floors Compress Bottom Wages Without Macro Collapse:** Across 28 OECD economies over 25 years (pure un-spliced 2WFE `n = 466–648`), Germany's descriptive 2015 experience, and Spain's clean 2018–2019 +22.3% SMI hike, moderate statutory floors compress `P50/P10` (`p < 0.0001`) without inducing macro employment crashes—consistent with monopsony markdowns, reallocation to higher-productivity firms, and lower turnover.
- **Institutional Design Beats Uniform Statutory Decrees:** Europe's lowest youth idleness (`NEET 15–29`) is achieved by **zero-statutory-MW High-CBA / Flexicurity systems** (Denmark, Norway, Switzerland, Austria) and **dual-apprenticeship systems** (Germany, Netherlands) that adapt entry wages by sector and youth training status while avoiding steep *de facto* insider–outsider firing cliffs.
- **Spain's Verified Structural Tensions (Minus the Debunked Myths):** First, a uniform national SMI—layered on ~30.5%–33% employer *cotizaciones sociales*—creates a 27.2-point regional Kaitz spread (76.95% in Canarias vs. 49.75% in País Vasco), saturating `P25` in Extremadura and Andalucía while weighted post-2018 youth unemployment (+0.431 pp, p = 0.072) and CAGR acceleration (-0.080 pp/yr, p = 0.068) warrant close micro-econometric monitoring. Second, `RD-ley 32/2021` genuinely reduced private temporality by -11.17 pp (84.1% ordinary-permanent active stock expansion, 15.9% active *fijo-discontinuo*), yet left **public-sector temporality at 27.41% (2.19x private)** across all 17 CCAAs in breach of `Ley 20/2021`. Third, rigorous negative controls and rate normalization **refute** two viral talking points: post-2019 effective hours fell across *untreated* public (-5.55%) and high-wage manufacturing (-6.72%) sectors alongside +28.8% sick/parental replacements, and Spain's indefinite underemployment *rate* declined (6.78% to 6.66%; 6.18% in 2026 YTD).

![Figure 6. Four-scale synthesis of minimum wages, labor duality, and youth unemployment](figures/fig6_four_scale_labor_synthesis.png)

**Figure 6.** Four-scale empirical synthesis integrating pure un-spliced OECD 2WFE elasticities with Student-t CIs (Panel A), Spain's 17-CCAA pre-trend confound reveal (Panel B), Spain's 2021 *Reforma Laboral* attribution, negative controls, and rates (Panel C), and baseline four-pillar institutional trade-offs (Panel D).

### 4.2 Limitations & Methodological Caveats

1. **Aggregate vs. Micro-Econometric Resolution:** CCAA-level regressions (`N = 17`, 80% MDE = 2.23% over 15 pp Kaitz spread) test macro regional displacement and cannot replace longitudinal worker panels (`MCVL`; Barceló et al., 2021; Gorjón et al., 2022) for identifying sub-1% aggregate / 6%–11% directly-affected cohort elasticities.
2. **OECD EPL *De Jure* Vintage (2019 Wave):** OECD EPL ends at 2019 (2015 for Croatia), predates `RD-ley 32/2021`, and assigns high paper `EPL_T` scores to Southern Europe that invert *de facto* severance/litigation dualism.
3. **EPA Active Stock vs. SEPE / Social Security Churn:** INE EPA measures active-week working *fijos-discontinuos*; off-season SEPE *demandantes con relación laboral* and probation-period contract churn (Conde-Ruiz et al., 2023) require administrative micro-data beyond EPA stocks.
4. **Stylized Nature of Scale 4:** Module 05 is an illustrative, empirically anchored equilibrium model—not a dynamic general-equilibrium estimation of fiscal multipliers or informality.

### 4.3 Adversarial Peer-Review Changelog (v1.0 to v2.0)

Prior to publication, v1.0 underwent independent dual adversarial audit by an Econometrics & Code Auditor (R2A) and a Labor Theory & Institutional Auditor (R2B). Every valid critique was resolved in code, data, figures, and prose:

- **Eliminated Mid-Series Provider Splicing & Kaitz Mixing (Module 02):** Separated pure WB/ILO (`G = 28, n = 648`) and pure Eurostat (`2009–2024, G = 20, n = 299`) 2WFE models; removed Eurostat B–N Malta substitution into OECD `MIN2AVE`; computed lags prior to window truncation (`n = 641`); added real GDP growth, total-unemployment, excluding-USA, and `VERSION4` EPL controls; disclosed exact EPL/CBC vintages and honest null/negative OECD *de jure* EPL results.
- **Added Unrounded WLS, Power Audit & Barceló et al. Reconciliation (Module 03):** Fixed CSV rounding propagation before OLS; fixed exact 2021 calendar-year effective SMI (13,370 EUR); added employment-weighted WLS, 80% MDE power audit (2.23%), `P25` growth decomposition, employer *cotizaciones sociales* context, and accurate citation of Barceló et al. (2021) (6%–11% affected-worker / 0.6%–1.1% aggregate impact).
- **Added In-Sample Negative Controls, Rate Normalization & 5-Spec ITS Robustness (Module 04):** Harvested `INE 65159` sector controls (Public, Public Admin, Manufacturing, Hospitality, Agriculture) and `tot_temp_sust_k` sick/parental replacements—overturning v1.0's hours-slack claim—normalized `INE 65178` underemployment by total indefinite stock (`6.78% -> 6.66% -> 6.18%`), added 5-spec ITS HAC sensitivity, and cited `Ley 20/2021`, `TJUE` rulings, and FEDEA churn caveats.
- **De-Rigged Simulator & Verified Bit-for-Bit Parity (Module 05 & Web Atlas):** Replaced hard unemployment clamps with smooth softplus floors; aligned Nordic and Single-Contract EPL to OECD benchmarks; fixed ALMP tax wedge consistency (9%); wired empirical `P50/P10` slope (`-0.0134`); switched `expected_p10_index` to youth-weighted employment risk; added 4-way pillar-weight sensitivity; achieved exact 2–2–2 multi-winner split and deterministic half-away-from-zero Python↔JS parity (`max_abs_diff = 0` across 1,000 random fuzz states).

---

## 5. References

1. AIReF (2020). *Impacto sobre el empleo de la subida del Salario Mínimo Interprofesional a 900 euros mensuales*. Autoridad Independiente de Responsabilidad Fiscal, Madrid.
2. Barceló, C., Izquierdo, M., Lacuesta, A., Puente, S., Regil, A., & Villanueva, E. (2021). *Los efectos del salario mínimo interprofesional en el empleo: nueva evidencia para España*. Banco de España Occasional Paper No. 2113.
3. Bentolila, S., Cahuc, P., Dolado, J. J., & Le Barbanchon, T. (2012). Two-tier labour markets in the Great Recession: France versus Spain. *Economic Journal*, 122(562), F155–F187.
4. Bentolila, S., & Dolado, J. J. (1994). Labour flexibility and wages: lessons from Spain. *Economic Policy*, 9(18), 53–99.
5. Boeri, T. (2011). Institutional reforms and dualism in European labor markets. *Handbook of Labor Economics*, Vol. 4B, 1173–1236.
6. Card, D., & Krueger, A. B. (1994). Minimum wages and employment: A case study of the fast-food industry in New Jersey and Pennsylvania. *American Economic Review*, 84(4), 772–793.
7. Cengiz, D., Dube, A., Lindner, A., & Zipperer, B. (2019). The effect of minimum wages on low-wage jobs. *Quarterly Journal of Economics*, 134(3), 1405–1454.
8. Conde-Ruiz, J. I., Felgueroso, F., García-Pérez, J. I., & Jansen, M. (2023). *Balance de la reforma laboral de 2021: contratación indefinida, fijos-discontinuos y rotación*. FEDEA Policy Papers, Madrid.
9. Dube, A. (2019). *Impacts of minimum wages: review of the international evidence*. Independent Report to HM Treasury, UK Government.
10. Dustmann, C., Lindner, A., Schönberg, U., Umkehrer, M., & vom Berge, P. (2022). Reallocation effects of the minimum wage. *Quarterly Journal of Economics*, 137(1), 267–328.
11. Gorjón, L., Martínez de Lafuente, D., & Romero, G. (2022). *The impact of the 2019 minimum wage increase in Spain*. ISEAK Working Paper, Bilbao.
12. Manning, A. (2003). *Monopsony in Motion: Imperfect Competition in Labor Markets*. Princeton University Press.
13. Neumark, D., & Wascher, W. (2008). *Minimum Wages*. MIT Press.
14. Stigler, G. J. (1946). The economics of minimum wage legislation. *American Economic Review*, 36(3), 358–365.
15. OECD (2020–2025). *OECD Employment Outlook & EPL/Earnings Databases (`DSD_EPL@DF_EPL`, `DSD_EARNINGS@MIN2AVE`, `DSD_EARNINGS@DEC_I`, `DSD_TUD_CBC@DF_CBC`)*. Paris: OECD Publishing.
16. Eurostat (2025–2026) & World Bank/ILO (2025). *LFS & Minimum Wage Statistics (`une_rt_a`, `lfsa_etpgan`, `edat_lfse_20`, `earn_mw_cur`, `earn_mw_avgr2`) & WDI (`SL.UEM.*`, `SL.EMP.*`, `NY.GDP.MKTP.KD.ZG`)*.
17. Instituto Nacional de Estadística (INE) (2025–2026). *EAES (28191) & EPA (65159, 65178, 65194–65195, 65319, 65328–65330, 65334)*. Madrid: INE; *Ley 20/2021* & *RD-ley 32/2021* (BOE); CJEU Cases C-103/18 (*Sánchez Ruiz*) & C-59/22.
