# Pay-As-You-Go vs. Funded Capitalization: A 150-Year, 37-Country & Spanish Generational Audit of Pension Sustainability

**Authors:** Open Science Lab Research Collective  
**Date:** December 2026  
**Version:** v2.0 (Independent Peer-Review Hardened — Open Science Reproducible Preprint)  
**Repository & Code:** `estevecastells/science/14-pensions-payg-vs-funded-audit`  
**Interactive Web Atlas:** `https://estevecastells.github.io/science/pensions-payg-vs-funded-audit/`  
**Scope Notice:** Empirical macroeconomics and actuarial research preprint for scientific and educational use only; not financial, investment, tax, or retirement planning advice.

---

## Abstract

Whether aging societies should rely on unfunded Pay-As-You-Go (PAYG) transfers, Notional Defined Contribution (NDC) stabilizers, or funded capitalization hinges on the Samuelson-Aaron condition (`r` vs. `g + n`) and on risk-pricing, transition-debt, fee-drag, and poverty-floor trade-offs. We conduct a four-scale empirical audit combining 150 years of macro-asset histories (Jordà-Schularick-Taylor R6, 16 economies, 2,195 country-years, 1870-2020), cross-national panels across 37 OECD economies and 30 EU/EFTA states plus EU-27 (OECD FPS 1981-2024, Eurostat General Government COFOG S13, ESSPROS, EUROPOP2023, WDI), Spanish generational accounts and 17-CCAA projections (INE PROP 2026-2076, EAES 2024), and an empirically anchored four-system transition simulator (2026-2070). Across 150 years, PAYG payroll growth beat domestic 60/40 portfolios during 1914-1949 (-1.17 pp) and 1950-1984 (-1.15 pp), then flipped sharply during 1985-2020 (+5.64 pp). Yet in 1950-2020 combined, this +2.28 pp advantage (14/16 economies, Wilcoxon p = 0.0003) is strictly an equity-risk-premium spread: safe bills/bonds (+1.61%) trailed PAYG (+2.57%, -0.95 pp; 2/16 > 0, p = 0.0008), CRRA certainty-equivalent spreads (`gamma = 3`) shrank to +0.12 pp, and 100 bp retail fees erased 18.9% of wealth—whereas global 60/40 diversification lifted post-1950 35-year win rates to 96.1% (5th-percentile 1.09x). Using General Government COFOG S13 old-age outlays, funded assets associate with lower 2050 fiscal stress (r = -0.624, p = 0.0011) and higher 55-64 employment (r = +0.576; 25-54 placebo null, p = 0.554), whereas public old-age outlays—not funded assets alone—associate with lower 65+ poverty (working-age 18-64 controlled Student-t p = 0.0045 vs. p = 0.327), and Feldstein savings effects vanish in flow (p = 0.368) and first-difference (p = 0.174) tests. For Spain, debt-interest compounding (`r - g = +1%`) pushes front-loaded Full Funded 2070 debt (450.0% GDP) above Pure PAYG (416.7%), while Swedish NDC (195.7%) and 50/50 Multi-Pillar (284.8%) outperform both extremes across finite and infinite horizons.

---

## 1. Introduction

Public pension architecture represents the largest intertemporal fiscal commitment in advanced economies. Two opposing theoretical traditions dominate public debate. Unfunded Pay-As-You-Go (PAYG) systems pool longevity and capital-market risk across cohorts and delivered high internal rates of return during the post-World War II demographic and productivity expansion (Samuelson, 1958; Aaron, 1966). Conversely, funded capitalization advocates argue that once fertility falls below replacement and population aging depresses real payroll growth `g + n`, unfunded systems generate compounding fiscal deficits, implicit intergenerational transfers, and potential crowding out of national savings (Feldstein, 1974; Kotlikoff, 1996).

Yet stylized ideological debates routinely omit five decisive empirical realities emphasized by modern pension economics (Diamond, 1996; Barr & Diamond, 2008; Holzmann & Palmer, 2006; Geanakoplos et al., 1998):

1. **Historical Regime Dependence & Risk-Adjusted Pricing:** Does `r > g + n` survive after comparing risk-matched safe sovereign assets (`r_safe`, `r_bond`) and CRRA certainty-equivalent returns, and how severely do retail administrative fees (100 bp) versus global diversification alter 35-year career outcomes?
2. **True General Government Outlays vs. Mixed Social-Protection Aggregates:** Measuring "public spending" with Eurostat ESSPROS (`spr_exp_pens`) mixes mandatory private occupational payouts (Netherlands, Switzerland, Iceland, Denmark) with government budgets; isolating General Government (`S13`) COFOG old-age outlays (`gov_10a_exp`) is essential for fiscal stress, substitution, and poverty tests.
3. **Elderly Poverty Floors & Specificity Controls:** Do funded assets alone reduce old-age income poverty once non-overlapping working-age (18-64) poverty and per-capita income are controlled, and is the late-career (55-64) employment correlation specific to older workers rather than prime-age (25-54) labor-market confounding?
4. **Migration as a Demographic Panacea?** Can high immigration eliminate Southern Europe's 2025-2050 dependency cliff under official Eurostat EUROPOP2023 counterfactuals?
5. **The Double-Payment Transition & Sovereign Debt Interest (`r - g`):** When a mature PAYG country shifts contributions into funded accounts, front-loaded legacy transition deficits compound at `r_debt - g`, potentially reversing finite-horizon 2070 rankings relative to infinite-horizon present value.

---

## 2. Data and Empirical Methodology

All datasets were harvested programmatically from official statistical APIs and archival repositories with cryptographic SHA-256 provenance tracking (Module 01):

- **Scale 1 — 150-Year Historical Macro-Returns (`JST Macrohistory R6`, 1870-2020):** 2,718 country-year rows across 18 advanced economies (`eq_tr`, `bond_tr`, `bill_rate`, `safe_tr`, `cpi`, `wage`, `pop`, `rgdpmad`, Jordà et al., 2019). After requiring complete equity, government-bond, wage, and population series, **16 economies** contribute 2,195 non-hyperinflation country-years (1,996 peacetime country-years excluding WWI 1914-1919, WWII 1939-1946, and the Spanish Civil War 1936-1939). We compute exact Fisher real geometric returns for domestic 60/40 portfolios net of multiplicative institutional (20 bp) and retail (120 bp) fees, an equal-weighted **16-country Globally Diversified 60/40** portfolio (20 bp), a lifecycle glide path (80% equity for career years 1-15 tapering linearly to 30% over the final **20** career years, 30 bp), safe assets (`r_safe`, 50/50 bills+bonds), and 100% sovereign bonds (`r_bond`), alongside exact empirical CRRA certainty-equivalent returns (`gamma = 3, 5`). Rolling 35-year DCA careers evaluate **all 1,393 overlapping historical country-cohorts** (retaining hyperinflation episodes Germany 1922 and Japan 1945 via a -99% wipeout cap, zero silent dropping) and 592 post-1950 careers. All spreads are computed on unrounded series prior to rounding, with explicit sensitivity excluding JST wage-series splices (Japan 1957 `-56.8%` break; Spain 1956/1963 jumps).
- **Scale 2 — Cross-National OECD-37 & EU/EFTA Panel (1995-2025):** Combines OECD Global Pension Statistics via DBnomics (`OECD/DSD_FP@DF_FPS`, 843 rows; **37 OECD economies** have funded-asset measure `1000` through 2024, while Norway lacks measure `1000`), Eurostat annual panels across 32 geos (General Government `S13` COFOG old-age outlays `gov_10a_exp` GF1002, ESSPROS total social-protection pension outlays `spr_exp_pens`, EU-SILC replacement `ilc_pnp3` and non-overlapping poverty `ilc_li02` for ages `Y_GE65` and `Y18-64`, life expectancy `demo_mlexpec`, LFS employment `lfsi_emp_a` for ages `Y55-64` and `Y25-54`), Eurostat `proj_23ndbi` EUROPOP2023 projections (14,694 rows across 30 countries + EU-27, 2022-2100), and World Bank WDI (2,772 rows, 42 economies, 1960-2025). All cross-sectional HC3 OLS regressions enforce exact finite-sample Student-t inference (`use_t=True`). The Feldstein (1974) savings panel restricts cleanly to `2001-2024` (eliminating pre-2001 USA singletons) with country-clustered SEs (`df = G - 1`), strict contiguous `year.diff() == 1` lags, contribution-flow (`funded_pension_contrib_gdp`), and first-difference specifications.
- **Scale 3 — Spain Generational Accounts, AIReF/EC Bridge & 17-CCAA Cliff (`INE`):** Harvests official INE demographic projections (`PROP 36670`, `36712`, `36775`, `36769`), historical 52-province dependency (`67305`), 17-CCAA aging indices (`77156`), and empirical earnings by age (`EAES 28201`, 2024 mean 29,540 EUR) and CCAA (`EAES 28191`). For cohorts 1950-2000 (38-year career ages 27-64, retiring at 65, 1.0% real wage growth), we apply Spain's exact **LGSS Art. 209** 24-month non-indexation drag (`0.9626` or `-3.74%` at 2.0% CPI for a 25-year window, capturing both unindexed final 24 months and halting earlier indexation at `t - 25`), continuous fractional retirement durations (eliminating integer rounding sawtooth) plus Gompertz survival-weighted life-annuity cross-checks, exact annuity-due timing alignment between PAYG and funded accounts, proportional post-2026 exposure for Cohort 1960, heterogeneity checks (Male/Female, 40-year Age-67 career, RD-ley 2/2023 *Base Máxima / Pensión Máxima* compression, and risk-matched sovereign-bond counterfactual), and an explicit calibration bridge to AIReF / 2024 EC Ageing Report forecasts.
- **Scale 4 — Empirically Anchored Four-System Transition Simulator (2026-2070):** Deterministic annual simulation anchored strictly to five active empirical parameters from Modules 02-04 (`jst_modern_r6040_net20_pct = 4.85%`, `spain_base_pens_exp_gdp = 13.19%`, `spain_ine_dep_2026_pct = 32.2298%`, `spain_base_le65_2026_yrs = 21.77 yrs` exact 2026 INE value, `spain_funded_assets_2024_gdp = 10.8%`). Features continuous fractional-year accrual (guaranteed bit-for-bit Python-JS parity even on half-integer ages, `max_abs_diff = 0`), true cohort-accrued funded phase-in (`min(career_yrs, t)`), budget-linked NDC expenditure (eliminating double longevity penalties), smooth 10-year retirement-age phase-in, exact 2048 (`t = 22`) correlated macro recession crash, secular lower-return scenario (`r_net = 3.0%`, no crash), and a full **Sovereign Debt-Interest Compounding (`r_debt - g` = 0%, +1%, +2%) & 2026 Infinite-Horizon Present Value Matrix**.

---

## 3. Empirical Results

### 3.1 Scale 1: 150-Year Samuelson-Aaron Condition, Risk Pricing & Global Diversification

Table 1 and Figure 1 document both the historical regime reversal and the decisive role of risk pricing across 150 years of JST Macrohistory R6 data.

**Table 1.** 150-Year Empirical Test of the Samuelson-Aaron Condition Across Regimes, Safe Assets, Global Diversification & CRRA Certainty Equivalents (`JST R6`, 16 Economies, 1870-2020).

| Historical Era | Country-Yrs | Dom. 60/40 20bp (%) | Dom. 60/40 120bp (%) | Safe Assets (%) | Global 60/40 20bp (%) | PAYG `g + n` (%) | Spread 20bp (pp) | Spread Safe (pp) | CRRA g=3 Spread (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All Historical Years (1870-2020, incl. Wars) | 2,195 | 3.82 | 2.78 | 1.29 | 4.44 | 2.39 | +1.42 | -1.11 | -0.24 |
| Peacetime Only (1870-2020) | 1,996 | 4.72 | 3.67 | 2.33 | 5.30 | 2.70 | +2.02 | -0.37 | +0.20 |
| Gold Standard (1870-1913) | 518 | 4.77 | 3.72 | 3.35 | 5.09 | 2.45 | +2.32 | +0.90 | +1.78 |
| Interwar & World Wars (1914-1949) | 541 | 0.81 | -0.20 | -1.32 | 1.75 | 1.97 | -1.17 | -3.29 | -2.59 |
| Post-War Boom (1950-1984) | 560 | 2.59 | 1.56 | -0.36 | 3.40 | 3.74 | -1.15 | -4.10 | -3.23 |
| Aging & Globalization (1985-2020) | 576 | 7.08 | 6.01 | 3.57 | 7.49 | 1.44 | +5.64 | +2.13 | +3.52 |
| Modern Era Combined (1950-2020) | 1,136 | 4.85 | 3.79 | 1.61 | 5.45 | 2.57 | +2.28 | -0.95 | +0.12 |

Three empirical findings replace ideological simplifications:

1. **Historical Regime Reversal:** During **Interwar & World Wars (1914-1949)** (-1.17 pp) and the **Post-War Baby Boom (1950-1984)** (-1.15 pp)—when continental European PAYG systems were institutionalized—real payroll bases (`+3.74%/yr`) beat domestic 60/40 portfolios (`+2.59%/yr`). During **Aging & Globalization (1985-2020)**, payroll growth dropped to `+1.44%/yr` while 60/40 portfolios returned `+7.08%/yr` (aided partly by a one-off secular bond disinflation windfall of `+5.37%/yr` real bond returns that cannot repeat from low starting yields), flipping the Aaron spread to **+5.64 pp**. Across **1950-2020 combined**, low-fee 60/40 beat payroll growth in **14 of 16 economies** (median spread `+2.61 pp`, Wilcoxon p = 0.0003; removing JST wage-splice discontinuities in Japan 1957 and Spain 1956/1963 shifts Spain positive to `+0.52 pp` and yields **15 of 16**, p = 0.00015).
2. **Risk-Matched Safe Assets Do NOT Beat PAYG:** Consistent with Diamond (1996) and Barr & Diamond (2008), the `+2.28 pp` modern spread is strictly an **equity-risk-premium spread**, not a risk-free arbitrage. Across 1950-2020, JST safe assets (`r_safe`, 50/50 bills+bonds = `+1.61%/yr`) **trailed** PAYG payroll growth (`+2.57%`) by **-0.95 pp** (only **2 of 16** countries positive, median `-0.82 pp`, Wilcoxon p = 0.0008), while 100% sovereign bonds (`+2.34%`) were statistically tied (`7/16`, p = 0.495). Evaluating domestic 60/40 (`SD = 15.69%`) versus payroll growth (`SD = 4.34%`) via exact CRRA certainty equivalents at standard risk aversion (`gamma = 3`) compresses the 1950-2020 advantage to **+0.12 pp** (and turns 1870-2020 negative at **-0.24 pp**; at `gamma = 5`, 1950-2020 flips to `-1.92 pp`).
3. **Global Diversification vs. Fee Drag & Tail Risk:** Across 592 overlapping post-1950 35-year careers, domestic 60/40 (20 bp) beat PAYG in **91.6%** of cohorts (median `2.44x`, 5th-percentile tail `0.80x`; across all 1,393 historical cohorts including capped hyperinflations, `68.4%` win rate and `0.38x` 5th-percentile tail). Crucially, **global diversification across all 16 markets** (reducing annual SD from `15.69%` to `10.72%`) lifts post-1950 geometric returns to **`+5.45%/yr`**, raises the 35-year win rate to **96.1%** (median **`2.78x`**), and lifts the 5th-percentile tail above parity to **`1.09x`**—eliminating domestic autarky/repression tails such as Franco-era Spain and 1974 Portugal. Conversely, 100 bp of retail fee extraction confiscates a median **18.9%** of accumulated post-1950 terminal retirement wealth.

![Figure 1](figures/fig1_jst_150yr_samuelson_aaron.png)

**Figure 1.** 150-year empirical audit of the Samuelson-Aaron condition across 16 advanced economies (`JST R6`, 1870-2020). Panel A contrasts Global 60/40, Domestic 60/40, Safe Bills+Bonds, and PAYG payroll growth across five regimes. Panel B plots 35-year DCA wealth distributions including global diversification and capped hyperinflation tails (`n = 1,393` total; `n = 592` post-1950). Panel C compares paired 1950-2020 spreads for 60/40 (`14/16 > 0`) against safe assets (`2/16 > 0`).

---

### 3.2 Scale 2: 37 OECD & EU/EFTA Cross-National Audit (General Government COFOG S13)

Separating **General Government (`S13`) COFOG Old-Age Outlays** from mixed ESSPROS social-protection aggregates (`spr_exp_pens`, which embeds mandatory private occupational payouts in Iceland `10.90%` vs. `2.8%` COFOG, Netherlands `11.25%` vs. `6.1%`, Switzerland `10.73%` vs. `6.2%`, and Denmark `11.16%` vs. `7.2%`) sharpens every cross-national test (Table 2, Figure 2, Figure 4).

**Table 2.** 16-Country Pension Architecture Scorecard (`OECD FPS 2024`, General Government `COFOG S13`, `ESSPROS`, `EU-SILC`, and `EUROPOP2023`).

| Country | Funded Assets (% GDP) | Public COFOG S13 (% GDP) | ESSPROS Total (% GDP) | Elderly Pov. 65+ (%) | Emp. 55-64 (%) | Dep. 2050 BSL (%) | 2050 COFOG Stress (+pp GDP) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Denmark | 206.4 | 7.20 | 11.16 | 12.0 | 74.7 | 42.1 | +1.99 |
| Iceland | 191.3 | 2.80 | 10.90 | 5.4 | 82.1 | 32.0 | +1.05 |
| Switzerland | 166.9 | 6.20 | 10.73 | 24.7 | 75.3 | 45.6 | +3.07 |
| United States | 153.3 | — | — | — | — | — | — |
| Netherlands | 150.9 | 6.10 | 11.25 | 15.2 | 75.8 | 42.3 | +1.84 |
| Australia | 135.1 | — | — | — | — | — | — |
| Sweden | 115.8 | 10.90 | 10.72 | 11.2 | 78.3 | 38.5 | +1.82 |
| United Kingdom | 78.4 | — | 10.85 | 20.4 | — | — | — |
| Chile | 59.3 | — | — | — | — | — | — |
| Japan | 34.5 | — | — | — | — | — | — |
| France | 12.9 | 13.40 | 14.98 | 11.6 | 61.7 | 48.0 | +4.62 |
| Italy | 11.7 | 13.90 | 15.85 | 17.2 | 61.2 | 61.3 | +7.95 |
| Spain | 10.8 | 10.40 | 13.19 | 16.4 | 62.4 | 59.0 | +8.84 |
| Poland | 8.4 | 10.80 | 11.61 | 14.7 | 60.1 | 50.5 | +6.57 |
| Austria | 7.2 | 14.30 | 15.37 | 16.0 | 60.9 | 46.4 | +7.04 |
| Germany | 6.4 | 9.90 | 11.67 | 19.5 | 75.3 | 45.7 | +2.77 |

Five hardened cross-national empirical tests clarify the division of labor across pillars:

1. **Clear Public-Private Substitution & Much Smaller 2050 Fiscal Shock:** Across 24 EU/EFTA economies with both OECD FPS and COFOG S13 data, funded pension assets substitute significantly for General Government old-age outlays (`r = -0.455, p = 0.0255`) and strongly cushion projected 2025-2050 mechanical public fiscal surges (`r = -0.624, p = 0.0011`; Spearman `rho = -0.644, p = 0.0007`; Figure 2A). Median 2050 COFOG fiscal stress is `+1.92 pp` of GDP across the 6 multi-pillar EU/EFTA economies (`>= 50%` GDP funded assets, `n = 12` OECD total) versus `+4.79 pp` across dominant-PAYG peers (`+8.84 pp` in Spain).
2. **Elderly Poverty Associates with Public Old-Age Outlays, Not Funded Assets Alone:** Controlling for **non-overlapping working-age poverty (`18-64`)** and log real GDP per capita with exact finite-sample HC3 Student-t inference (`n = 24, df = 19`), higher General Government COFOG old-age spending is robustly associated with lower elderly (65+) income poverty (`beta = -1.70 pp` per `+1 pp` GDP, `t = -3.22, p_t = 0.0045`; Figure 2B), while funded assets alone show no significant independent association (`beta = -0.026, p_t = 0.327`). This finding survives a leave-one-out check excluding Switzerland (`n = 23`: COFOG `p_t = 0.0152`, funded assets `p_t = 0.196`). Measurement nuances remain important: EU-SILC `ilc_li02` is a relative income threshold (60% of national median) that excludes both lump-sum Pillar 2 capital drawdowns (taken by 30%-50% of Swiss retirees) and imputed rent from owner-occupied housing (flattering high-homeownership Spain relative to renter-heavy Switzerland and Germany).
3. **Specificity-Verified Late-Career Employment (55-64):** Funded pension assets correlate positively with ages 55-64 employment (`n = 24, r = +0.576, p = 0.0032`; Figure 2C), yet exhibit **zero correlation with prime-age (25-54) employment** (`r = +0.127, p = 0.554`, negative specificity control). Even controlling simultaneously for prime-age 25-54 employment, COFOG spending, and log GDP per capita, funded assets retain a positive association with 55-64 employment (`p_t = 0.0449`), consistent with weaker implicit early-retirement taxation alongside Nordic/Dutch labor-market institutions.
4. **Feldstein (1974) National Savings Test Is Inconclusive Under Flow & First-Difference Checks:** Over the clean `2001-2024` OECD panel (`n = 765` country-years, 37 countries, country-clustered SEs), stock funded assets show a modest positive 2WFE association with gross national savings (`beta = +0.0464, t = 2.11, p = 0.0419`; strict contiguous `t-1` lag `beta = +0.0524, p = 0.0124`). However, testing actual **pension contribution flows** (`funded_pension_contrib_gdp`, `n = 528, G = 32`) returns a complete null (`beta = +0.2539, t = +0.91, p = 0.3675`), and **first differences** (`delta_savings` on `delta_assets` with year FE, `n = 725`) turn slightly negative (`beta = -0.0192, t = -1.39, p = 0.1738`). Thus, the stock 2WFE likely reflects asset-valuation and trend co-movement rather than a robust one-for-one boost to national saving.
5. **EUROPOP2023 Migration Reality Check:** Spain's 65+/15-64 dependency rises from `31.9%` in 2025 to **59.0%** in 2050 under Baseline, **55.1%** even under sustained High Migration (+33% net inflows permanently), and **71.3%** under Zero Migration (Figure 2D). In working-age `20-64` terms (`OLDDEP3`), Spain falls from **2.87** workers per senior in 2025 to **1.57** (Baseline) and **1.68** even under High Migration. Immigration cushions—but cannot eliminate—the baby-boom cliff.

![Figure 2](figures/fig2_oecd_eu_architecture_and_migration.png)

**Figure 2.** Cross-national empirical audit across 37 OECD economies and EU/EFTA states (`OECD FPS 2024`, General Government `COFOG S13`, `EU-SILC`, `EUROPOP2023`). Panel A shows strong fiscal-stress cushioning (`r = -0.624, p = 0.0011`). Panel B confirms that General Government old-age outlays—not funded assets alone—associate with lower elderly poverty when controlling for non-overlapping working-age (18-64) poverty. Panel C pairs 55-64 employment against the null 25-54 placebo. Panel D maps EUROPOP2023 migration scenarios.

Real-world reform trajectories from 1995 to 2024 (Figure 4) highlight institutional nuances. **Sweden** combined a 16% NDC pillar (buffered by AP1-AP4 reserve funds via an asset-to-liability *bromsen* balance ratio) with a 2.5% mandatory funded PPM and extensive quasi-mandatory collectively bargained occupational plans (ITP, SAF-LO, PA16, accounting for >80% of GDP), scaling total funded pension assets from **17.8% of GDP (1995) to 115.8% (2024)** while keeping elderly poverty at 11.2%. Conversely, **Chile** privatized in 1981 from an ultra-young ~9% old-age dependency ratio (less than one-third of Spain's 32.2%) with a pre-reform fiscal surplus, yet still incurred ~3.5%-5.5% GDP/yr of transition deficits for over 25 years via *Bono de Reconocimiento* obligations. Its AFP funds peaked at **82.0% of GDP in 2019** before three COVID-19 legislative withdrawals erased **-22.7 pp of GDP** (down to 59.3% in 2024), prompting expansion of its tax-financed universal basic pension (PGU) to offset low contribution rates (10%) and ~50%-60% contribution density.

![Figure 4](figures/fig4_reform_trajectories_and_scorecard.png)

**Figure 4.** Real-world funded pension capital trajectories (1995-2024) and 16-country scorecard pairing OECD FPS 2024 funded assets against General Government COFOG S13 old-age outlays.

---

### 3.3 Scale 3: Spain's Generational Accounts, Heterogeneity, AIReF Bridge & 17-CCAA Cliff

Applying Spain's empirical EAES 2024 age-wage profile (mean 29,540 EUR), exact LGSS Art. 209 non-indexation drag (`0.9626` or `-3.74%` at 2% CPI), continuous fractional retirement durations (INE PROP 36775), and aligned annuity-due timing yields monotonic generational cohort accounts (Table 3, Figure 3A).

**Table 3.** Spain Generational Cohort Accounts (38-Year Career Ages 27-64, Retiring at 65, Exact LGSS Art. 209 Drag, Continuous Annuity-Due, 2024 EUR, `INE PROP` & `EAES 2024`).

| Birth Cohort | Retire Year | LE at 65 (Yrs) | Promised (EUR) | Balanced PAYG (EUR) | Bal. Cut (%) | Funded 60/40 (EUR) | Funded Bond (EUR) | IRR Prom 21.5% | IRR Prom 28.3% | IRR Bal 21.5% | MWR Bal (r=2%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1950 | 2015 | 20.80 | 25,763 | 24,840 | -3.6 | 29,583 | 15,562 | +3.72% | +2.77% | +3.62% | 1.59 |
| 1960 | 2025 | 21.83 | 27,109 | 22,453 | -17.2 | 31,520 | 16,518 | +3.66% | +2.72% | +3.11% | 1.37 |
| 1970 | 2035 | 22.53 | 29,529 | 20,131 | -31.8 | 34,301 | 17,994 | +3.65% | +2.72% | +2.39% | 1.12 |
| 1980 | 2045 | 23.29 | 32,618 | 20,465 | -37.3 | 37,436 | 19,612 | +3.67% | +2.77% | +2.10% | 1.03 |
| 1990 | 2055 | 23.93 | 36,031 | 22,399 | -37.8 | 41,223 | 21,498 | +3.68% | +2.79% | +2.09% | 1.03 |
| 2000 | 2065 | 24.47 | 39,800 | 24,384 | -38.7 | 45,476 | 23,564 | +3.68% | +2.81% | +2.07% | 1.02 |

Four key Spanish actuarial insights emerge:

- **Monotonic Generational Squeeze & Risk-Matched Bond Counterfactual:** Uncut Ley 21/2021 promises real IRRs of **+3.65% to +3.72%** on 21.5% retirement contributions (`+2.72% to +2.81%` on full 28.3% *contingencias comunes*, noting that charging full 28.3% omits disability, temporary-incapacity, and survivor insurance value). Under proportional post-2026 budget balancing, real PAYG IRRs decline smoothly from `+3.62%` (1950) and `+3.11%` (1960, `-17.2%` exposure) to **`+2.07%`** for the 2000 cohort (**`-38.7%`** cut, MWR = `1.02`). While low-fee funded 60/40 (`4.85%` real, annuitized at `2.5%`; Gompertz life-annuity cross-check yields `+6%` higher payout before insurer loads) delivers **`1.83x-1.87x`** balanced PAYG for 1980-2000 cohorts, a **risk-matched sovereign-bond fund** (`2.19%` net 15 bp, annuitized at `1.5%`) delivers only **`0.96x-0.97x`** balanced PAYG (`19,612 EUR` vs. `20,465 EUR` for Cohort 1980)—demonstrating again that funded dominance depends squarely on capturing the equity risk premium.
- **Within-Cohort Heterogeneity (Cohort 1980):** Unisex annuity pricing transfers substantial value across gender (`Male LE65 = 21.62 yrs`: promised IRR **`+3.51%`**, balanced `+1.89%`; `Female LE65 = 24.96 yrs`: promised IRR **`+3.81%`**, balanced `+2.28%`). Extending work to a **40-year career retiring at age 67** yields `+3.24%` promised (`+1.67%` balanced). Most strikingly, under **RD-ley 2/2023**, raising the maximum contribution base (*base máxima*, CPI + 1.2%/yr) far faster than the maximum pension cap (*pensión máxima*, CPI + 0.115%/yr) compresses a top-base 1980 earner's promised IRR from `+3.67%` to **`+2.60%`** (and balanced IRR to **`+1.03%`**, where funded 60/40 reaches `2.56x` and even sovereign bonds reach `1.31x`).
- **Four-Lever Arithmetic & AIReF / 2024 EC Ageing Report Calibration Bridge (Figure 3B):** Pure demographic scaling of Spain's ESSPROS total baseline (`13.19%` GDP) yields **21.20% GDP** (`+8.01 pp`, `-37.8%` cut, or retirement at `71.6`) under INE PROP (51.8% dependency), **22.78%** under EUROPOP High Migration (55.1%), **24.40%** under EUROPOP Baseline (59.0%, `-45.9%` cut, age `73.3`), and **29.48%** under Zero Migration (71.3%, `-55.3%` cut, age `75.3`). Reconciling against official institutional projections bridges the gap cleanly: scaling true **General Government COFOG S13 old-age outlays (`10.40%` GDP)** yields **16.72% GDP** (INE) to **19.24%** (EUROPOP Baseline), and applying the ~0.80x combined dampener for projected employment-rate gains (female cohort participation + Ley 27/2011 shift toward age 67) and CPI-only benefit-ratio erosion calibrates ESSPROS spending to **16.96% GDP** (INE) — aligning closely with the 2024 EC Ageing Report (~16.7%-17.3% GDP) and AIReF (~16.3%-16.5% GDP) while confirming a persistent ~3.5-6.0 pp structural deficit.
- **17-CCAA Aging Bifurcation (`INE PROP 36712`, Figure 3C):** By 2041, **Asturias** reaches **65.4%** dependency (`1.53` working-age residents per senior, followed by Castilla y León at `63.6%` and Galicia at `60.7%`), whereas **Illes Balears** stands at **34.2%** (`2.92` workers/senior) and Madrid at `38.5%`. Across 52 provinces in 2026 (`INE 67305`), Zamora (`57.3%`) and Ourense (`56.1%`) already surpass Spain's 2050 national INE projection. Regional aging shows zero correlation with mean wages (`r = -0.059, p = 0.823`).

![Figure 3](figures/fig3_spain_generational_and_ccaa.png)

**Figure 3.** Spain's generational accounts, AIReF/EC 2050 calibration bridge, and 17-CCAA aging cliff (`INE PROP`, `EAES 2024`, `Eurostat`). Panel A plots continuous-annuity cohort IRRs against JST 60/40 (`4.85%`), risk-matched bonds (`2.19%`), and the 1980 RD-ley 2/2023 *Base Máxima* cap (`2.60%`). Panel B bridges mechanical ESSPROS projections to COFOG S13 and AIReF/EC calibrated outlays. Panel C maps the 2026-2041 shift across all 17 CCAAs.

---

### 3.4 Scale 4: Four-System Transition Simulator & Sovereign Debt-Interest Reversal

Table 4 and Figure 5 report v2.0 transition outcomes across seven stress scenarios featuring true cohort-accrued funded phase-in, budget-linked NDC outlays, smooth 10-year retirement-age phase-in, and correlated 2048 macro recession shocks.

**Table 4.** Four-System Pension Transition Outcomes Across Seven Stress Scenarios (2026-2070, Primary Cumulative Deficit % GDP & True Cohort-Accrued 2050 Replacement %).

| Scenario | Pure PAYG Cum. Def. | Pure PAYG 2050 Repl. | Swedish NDC Cum. Def. | Swedish NDC 2050 Repl. | 50/50 Multi Cum. Def. | 50/50 Multi 2050 Repl. | Full Funded Cum. Def. | Full Funded 2050 Repl. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spain INE Baseline (Dep 51.8%, r_net=4.85%) | +347.1 | 82.0 | +153.7 | 57.3 | +214.4 | 61.1 | +334.3 | 74.2 |
| Eurostat EUROPOP2023 Cliff (Dep 59.0%) | +442.6 | 82.0 | +169.4 | 52.5 | +233.2 | 57.5 | +355.0 | 74.2 |
| EUROPOP2023 Zero Migration (Dep 71.3%) | +605.6 | 82.0 | +196.2 | 46.6 | +265.4 | 53.0 | +390.4 | 74.2 |
| Phased-In Retirement Age 68 (2026-2036) | +203.1 | 86.5 | +125.0 | 71.2 | +179.0 | 74.9 | +294.5 | 84.8 |
| High Retail Fee (1.20% vs. 0.20% Fee) | +347.1 | 82.0 | +153.7 | 56.2 | +214.4 | 57.3 | +334.3 | 66.7 |
| Secular Lower Returns (r_net=3.0%, No Crash) | +347.1 | 82.0 | +153.7 | 55.4 | +214.4 | 54.9 | +334.3 | 61.9 |
| 2048 Correlated Crash (-30% + Recession, r_net=3.0%) | +348.7 | 82.0 | +155.1 | 54.3 | +215.2 | 51.1 | +334.3 | 54.2 |

Crucially, **Table 5** resolves the finite-horizon debt-interest vs. infinite-horizon liability paradox identified during peer review:

**Table 5.** Sovereign Debt-Interest Compounding (`2070 Debt/GDP`) vs. 2026 Infinite-Horizon Present Value (`PV_inf`, incl. Post-2070 Perpetuity, Spain INE Baseline).

| Interest-Growth Differential (`r_debt - g`) | Pure PAYG 2070 Debt | Pure PAYG `PV_inf` | Swedish NDC 2070 Debt | Swedish NDC `PV_inf` | 50/50 Multi 2070 Debt | 50/50 Multi `PV_inf` | Full Funded 2070 Debt | Full Funded `PV_inf` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r_debt - g = 0.0%` (Primary Sum) | +347.1% | — | +153.7% | — | +214.4% | — | +334.3% | — |
| `r_debt - g = +1.0%` | +416.7% | 893.9% | +195.7% | 297.6% | +284.8% | 284.2% | +450.0% | 386.3% |
| `r_debt - g = +2.0%` | +505.5% | 412.1% | +252.2% | 160.5% | +381.6% | 191.9% | +609.9% | 286.0% |

Three decisive transition lessons follow from Tables 4-5 and Figures 5-6:

1. **The Debt-Interest Horizon Reversal:** Because Full Funded Capitalization front-loads 11%-13% GDP/yr of legacy transition deficits during 2026-2040 while Pure PAYG back-loads deficits (`+2.0%` rising to `+9.8%` GDP/yr in 2070), compounding debt at realistic **`r_debt - g = +1.0%` pushes Full Funded 2070 debt (`450.0%` GDP) ABOVE Pure PAYG (`416.7%`)** (and at `+2.0%`, `609.9%` vs. `505.5%`). Yet on a Kotlikoff **2026 infinite-horizon present value** incorporating post-2070 perpetuities, Pure PAYG explodes to **893.9% of GDP** (at `+1.0%`) versus **386.3%** for Full Funded—because Pure PAYG never stabilizes post-2070.
2. **True Cohort-Accrued Replacement & Return Sensitivity:** Accounting accurately for actual years accrued since 2026 (`24 yrs` by 2050) shows Full Funded delivers a realistic **74.2%** replacement in 2050 (maturing to **95.4%** by 2070), falling to **61.9%** under secular lower returns (`r_net = 3.0%`) and **54.2%** under a correlated 2048 `-30%` crash—while the correlated recession also widens Pure PAYG's 2050 deficit by `+0.4 pp` GDP.
3. **Hybrid NDC & 50/50 Multi-Pillar Outperform Both Extremes at Every Interest Rate:** Across `r_debt - g = 0%, +1%, +2%`, **Swedish NDC (`+195.7%` 2070 debt; `297.6%` PV_inf at `+1%`)** and **50/50 Multi-Pillar (`+284.8%` 2070 debt; `284.2%` PV_inf)** strictly dominate BOTH Pure PAYG and overnight 100% Capitalization fiscally, while phased-in retirement at age 68 lifts their 2050 replacements to **71.2%** and **74.9%** (`77.9%` and `96.1%` by 2070).

![Figure 5](figures/fig5_4system_transition_simulator.png)

**Figure 5.** Empirically anchored v2.0 four-system pension transition simulator (2026-2070). Panels A and B show annual public deficits (incl. legacy transition costs) and true cohort-accrued replacement rates. Panel C maps the 7-scenario stress matrix separating secular lower returns (`r_net = 3.0%`) from a correlated 2048 market crash + recession.

---

## 4. Discussion, Synthesis & Peer-Review Audit

### 4.1 Synthesis: Why Hybrid Multi-Pillar + NDC Architecture Offers a Resilient Risk-Return Frontier

Figure 6 synthesizes all four empirical scales. Neither pure ideological extreme survives risk-adjusted, debt-interest, and poverty-floor testing:

- **Where Funded Capitalization Adds Genuine Value:** In aging low-growth eras (`1985-2020`, `+5.64 pp` domestic; `+5.45%/yr` globally diversified 1950-2020 lifting 35-year 5th-percentile tails to `1.09x`), low-fee diversified capitalization strongly cushions 2050 General Government COFOG fiscal stress (`r = -0.624, p = 0.0011`), reduces public budget share (`r = -0.455`), and associates specifically with higher late-career 55-64 employment (`r = +0.576`; 25-54 placebo `p = 0.554`).
- **Where Public Floors & Automatic Stabilizers Are Indispensable:** Safe assets (`r_safe = +1.61%`) and sovereign bonds do **not** beat PAYG `g + n`; CRRA certainty equivalents (`gamma = 3`) shrink domestic 60/40 spreads to `+0.12 pp`; retail fees confiscate `18.9%` of wealth; General Government old-age outlays—not funded assets alone—associate with lower 65+ poverty (`p_t = 0.0045` vs. `0.327`); Feldstein national-savings gains fail flow and first-difference falsification tests; political raids can rapidly draw down private pots (Chile `-22.7 pp`); and overnight 100% funding front-loads transition debt that compounds above Pure PAYG by 2070 whenever `r_debt - g >= +1%`.
- **Resilient Policy Frontier:** Combining (i) a tax-financed basic pension floor for old-age poverty prevention, (ii) automatic longevity/demographic stabilization (NDC + indexed retirement age), and (iii) a gradually phased, globally diversified, low-fee (`<= 25 bp`), legally ring-fenced funded pillar (30%-50% share) outperforms both Pure PAYG and overnight 100% capitalization across fiscal, demographic, and financial stress regimes.

![Figure 6](figures/fig6_four_scale_pension_synthesis.png)

**Figure 6.** Grand four-scale v2.0 synthesis: Scale 1 risk- and fee-adjusted Samuelson-Aaron ladder; Scale 2 COFOG S13 and 25-54 placebo correlations; Scale 3 Spain 1980 cohort risk-matched bond vs. 60/40 and RD-ley 2/2023 *Base Máxima* compression; Scale 4 debt-interest (`r - g = +1%`) 2070 transition debt vs. 2026 infinite-horizon present value.

### 4.2 Methodological Limitations & Caveats

1. **Observational Confounding & EU-SILC Survey Bias:** Cross-national regressions (`n = 24`) remain observational and cannot isolate pension rules from wider Nordic/Dutch labor institutions. EU-SILC poverty (`ilc_li02`) reflects relative income thresholds excluding lump-sum capital drawdowns and imputed housing rent.
2. **JST Demographic Proxy & Disinflation Windfall:** JST `n_pop` measures total rather than working-age (`15-64`) population growth, slightly understating PAYG `g + n` during baby-boom labor entry and overstating it during aging. The 1985-2020 `+5.37%/yr` real bond return embeds a non-repeatable secular disinflation windfall.
3. **Closed-Economy Deterministic Transitions:** Module 05 holds GDP growth, factor prices, and fertility exogenous rather than solving an open-economy general-equilibrium OLG model with endogenous sovereign risk premia.

### 4.3 Independent Adversarial Peer-Review Changelog (v1.0 to v2.0)

Prior to finalization, two independent fresh-context read-only reviewers (Reviewer #2A: Econometrics, Code & Exact-Numeric Audit; Reviewer #2B: Pension Theory & Actuarial Audit) scrutinized all scripts, data, and manuscript claims. Every valid critique was resolved via pipeline fixes, new empirical controls, or explicit caveats:

1. **Upstream Eurostat `spr_exp_pens` vs. General Government `COFOG S13` (`Module 03`):** Corrected v1.0's mislabeling of ESSPROS total spending (which embeds mandatory private occupational payouts in ISL/NLD/CHE/DNK) by switching public-substitution, 2050 fiscal-stress, and elderly-poverty tests to true General Government `COFOG S13` (`cofog_oldage_gdp`) — strengthening 2050 fiscal-stress cushioning from `r = -0.416` to `r = -0.624 (p = 0.0011)` and exposing true public-private substitution (`r = -0.455`).
2. **Finite-Sample Student-t Inference, Working-Age Poverty Control & 25-54 Placebo (`Modules 01 & 03`):** Enforced `use_t=True` across all HC3 OLS regressions; harvested non-overlapping working-age poverty (`Y18-64`) to remove part-whole overlap with `65+` poverty (COFOG `p_t = 0.0045`; excl. CHE `p_t = 0.0152`); and harvested prime-age `25-54` employment showing a clean null placebo (`r = +0.127, p = 0.554`).
3. **Feldstein (1974) Flow & First-Difference Falsification (`Module 03`):** Restricted panel to `2001-2024`, enforced strict contiguous `year.diff() == 1` lags, and added contribution-flow (`p = 0.368`) and first-difference (`p = 0.174`) checks—honestly downgrading Feldstein savings claims to inconclusive.
4. **Risk-Matched Safe Assets, CRRA Certainty Equivalents, Global 60/40 & `bill_rate` Unit Fix (`Module 02`):** Fixed `bill_rate` decimal scaling bug; added `r_safe` (`2/16 > g+n`), `r_bond`, CRRA `gamma = 3, 5` certainty equivalents, equal-weighted Global 60/40 (`96.1%` win rate, `1.09x` 5th-pct tail), wage-splice sensitivity (`JPN 1957`, `ESP 1956/63` -> `15/16`), capped hyperinflation inclusion (`n = 1,393`), and unrounded spread subtraction.
5. **Spain Exact LGSS Art. 209 Drag, Continuous Annuities, Heterogeneity & AIReF Bridge (`Module 04`):** Corrected 24-month non-indexation drag to `-3.74%` (`0.9626`); eliminated integer sawtooth and annuity-due off-by-one; added proportional Cohort-1960 exposure, gender split, 40-yr Age-67 career, RD-ley 2/2023 *Base Máxima* compression (`+2.60%` IRR), risk-matched bond counterfactual (`0.96x` balanced PAYG), and AIReF/EC Ageing Report calibration bridge (`16.96%` GDP).
6. **Simulator Debt-Interest Matrix, True Cohort Phase-In & Exact Half-Integer JS Parity (`Modules 05 & 08`):** Replaced `round()` with continuous fractional accrual (restoring `max_abs_diff = 0` on half-integer ages `62.5..71.5`); fixed `+24.7 pp` 2050 Full Funded overstatement via cohort-accrued years; linked NDC/PAYG expenditure to replacement rates; phased in Age 68 over 10 years; aligned 2048 crash with correlated recession revenue shock; added Secular Lower Return (`r_net = 3.0%`) and the `r_debt - g` debt-interest + infinite-horizon PV matrix (Table 5); and fixed all v1.0 prose/numeric typos (`2.87` ESP workers/senior, `21.20%` INE, `n = 37` OECD, 20-yr glide path).

---

## 5. Reproducibility & Open Data Provenance

All scripts (`scripts/01` through `scripts/08`), processed CSV/JSON outputs, six 300-DPI figures, compiled PDF preprint, interactive Web Atlas (`web/index.html`, mirrored byte-for-byte to `docs/pensions-payg-vs-funded-audit/`), and verification `pytest` suite (`tests/test_pensions_payg_vs_funded_audit.py`) reside in `14-pensions-payg-vs-funded-audit/` with cryptographic checksums in `SHA256SUMS.txt`. No personal, private, or proprietary data are used.

---

## References

1. Aaron, H. (1966). The Social Insurance Paradox. *Canadian Journal of Economics and Political Science*, 32(3), 371-374.
2. AIReF (2023, 2025). *Opinión sobre la Sostenibilidad de las Administraciones Públicas a Largo Plazo y Regla de Gasto de Pensiones*. Autoridad Independiente de Responsabilidad Fiscal, Madrid.
3. Barr, N., & Diamond, P. (2008). *Reforming Pensions: Principles and Policy Choices*. Oxford University Press.
4. Breyer, F. (1989). On the Intergenerational Pareto Efficiency of Pay-as-You-Go Financed Pension Systems. *Journal of Institutional and Theoretical Economics*, 145(4), 643-658.
5. Diamond, P. A. (1996). Proposals to Restructure Social Security. *Journal of Economic Perspectives*, 10(3), 67-88.
6. European Commission (2024). *The 2024 Ageing Report: Economic and Budgetary Projections for the EU Member States (2022-2070)*. Institutional Paper 279, DG ECFIN.
7. Eurostat (2025). *EUROPOP2023 (`proj_23ndbi`), General Government COFOG (`gov_10a_exp` GF1002), ESSPROS (`spr_exp_pens`), EU-SILC (`ilc_pnp3`, `ilc_pnp2`, `ilc_li02` Y_GE65 & Y18-64), Life Expectancy (`demo_mlexpec`), and LFS (`lfsi_emp_a` Y55-64 & Y25-54)*. Statistical Office of the European Union.
8. Feldstein, M. (1974). Social Security, Induced Retirement, and Aggregate Capital Accumulation. *Journal of Political Economy*, 82(5), 905-926.
9. Geanakoplos, J., Mitchell, O. S., & Zeldes, S. P. (1998). Would a Privatized Social Security System Really Pay a Higher Rate of Return? In R. D. Arnold et al. (Eds.), *Framing the Social Security Debate* (pp. 137-156). Brookings Institution.
10. Holzmann, R., & Palmer, E. (Eds.). (2006). *Pension Reform: Issues and Prospects for Non-Financial Defined Contribution (NDC) Schemes*. World Bank.
11. INE (2025-2026). *Proyecciones de Población 2024-2076 (`PROP 36670`, `36712`, `36775`, `36769`), Indicadores Demográficos Básicos (`67305`, `77156`), and Encuesta Anual de Estructura Salarial (`EAES 28201`, `28191`)*. Instituto Nacional de Estadística, Spain.
12. Jordà, Ò., Knoll, K., Kuvshinov, D., Schularick, M., & Taylor, A. M. (2019). The Rate of Return on Everything, 1870-2015 (and Macrohistory Database Release 6, 1870-2020). *Quarterly Journal of Economics*, 134(3), 1225-1298.
13. Kotlikoff, L. J. (1996). Privatization of Social Security: How It Works and Why It Matters. *Tax Policy and the Economy*, 10, 1-32.
14. Mitchell, O. S., Poterba, J. M., Warshawsky, M. J., & Brown, J. R. (1999). New Evidence on the Money's Worth of Individual Annuities. *American Economic Review*, 89(5), 1299-1318.
15. OECD (2025). *OECD Global Pension Statistics (`DSD_FP@DF_FPS`, 1981-2024 via DBnomics)* and *Pensions at a Glance*. Organisation for Economic Co-operation and Development.
16. Orszag, P. R., & Stiglitz, J. E. (2001). Rethinking Pension Reform: Ten Myths About Social Security Systems. In R. Holzmann & J. E. Stiglitz (Eds.), *New Ideas About Old Age Security* (pp. 17-56). World Bank.
17. Samuelson, P. A. (1958). An Exact Consumption-Loan Model of Interest with or without the Social Contrivance of Money. *Journal of Political Economy*, 66(6), 467-482.
18. Sinn, H.-W. (2000). Why a Funded Pension System Is Useful and Why It Is Not Useful. *International Tax and Public Finance*, 7(4), 389-410.
19. World Bank (2025). *World Development Indicators (`SP.POP.DPND.OL`, `SP.DYN.TFRT.IN`, `SP.DYN.LE00.IN`, `NY.GNS.ICTR.ZS`, `NY.GDP.PCAP.KD`)*. World Bank Open Data API.
