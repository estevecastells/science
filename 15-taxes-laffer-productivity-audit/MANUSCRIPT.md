# Tax Wedges, Capital Taxation & the Empirical Laffer Curve: A 150-Year, 38-OECD & Spanish 17-CCAA Audit of Fiscal Supply-Side Economics

**Authors:** Open Science Lab Research Collective  
**Date:** December 2026  
**Version:** v2.0 (Peer-Review Hardened — Open Science Reproducible Preprint)  
**Repository & Code:** `estevecastells/science/15-taxes-laffer-productivity-audit`  
**Interactive Web Atlas:** `https://estevecastells.github.io/science/taxes-laffer-productivity-audit/`  
**Scope Notice:** Empirical public finance and macroeconomics research preprint for scientific and educational use only; not tax, investment, or legal advice.

---

## Abstract

Whether tax cuts self-finance via supply-side growth or high-capacity states sustain productivity depends on tax structure, institutional efficiency, and fiscal solvency rather than aggregate tax size. We conduct a four-scale audit across 150 years of macro-fiscal history (`JST R6`, 18 economies, `1870-2020`), 38 OECD and EU-27 economies (`OECD`, `Eurostat`, `WDI`, `V-Dem v14`, `2000-2025`), Spain's 17 Autonomous Communities (`INE`, `2000-2025`), and a de-rigged neoclassical 3-regime dynamic-scoring simulator (`2026-2045`). Across 150 years, raw negative tax-growth correlations (`r = -0.166, p = 0.0086`) reflect frontier convergence: controlling for initial income, debt/GDP, and two-way fixed effects yields null linear (`p = 0.073`), Armey quadratic (`p = 0.662`), and revenue-investment (`p = 0.436`) effects, whereas public debt/GDP strongly crowds out 5-year investment (`beta = -0.0430, p = 0.00018`) and growth (`p = 0.0056`). Across 31 accrual non-hub OECD economies (`2000-2023`, excluding profit hubs, oil Norway, and distributed-only Estonia/Latvia), division-free direct corporate revenue elasticity is `+0.504` (`p < 0.00001`, rejecting `1.0` at `p < 0.00001`), demonstrating partial base recovery (`-1.91%/pp`, `-1.66%/pp` excluding Hungary) without Laffer inversion; broad labor wedges (`r = +0.729`; 2WFE `p = 0.0077`) and top PIT rates (`2WFE p = 0.0046`) sit left of Laffer. Combined labor-plus-consumption wedges predict fewer annual hours cross-sectionally (`-11.46 hrs/pp, p < 0.00001`) yet vanish within Europe-26 (`p = 0.430`) and first differences (`p = 0.976`), ages `15-64` participation is null (`p = 0.868`), and CIT-growth correlations vanish in Core West-21 (`p = 0.777`) and lagged 2WFE (`p = 0.376`). In Spain, pre-2023 statutory schedules collapse excluding Madrid (`r = +0.164`), and Andalucía's cuts ranked `#1/16` in new firms (`p_2s = 0.0625`) with flat GDP (`p_2s = 0.875`). Pure unfunded cuts self-finance `23.8%` (not `100%`), requiring spending restraint or consumption offsets.

---

## 1. Introduction

Public finance debates frequently polarize around two stylized poles. Supply-side and public-choice models argue that high marginal tax rates on capital and labor depress hours worked, capital accumulation, and entrepreneurship, and can erode the tax base enough to approach or cross the Laffer revenue maximum (Laffer, 2004; Prescott, 2004; Romer & Romer, 2010; Arnold et al., 2011; Alesina et al., 2019). Conversely, modern optimal-taxation and institutional public-finance scholarship emphasizes that broad-based consumption and labor taxes paired with strong governance, labor-complementary childcare, and productive public capital operate far to the left of the Laffer peak (Saez, Slemrod, & Giertz, 2012; Piketty, Saez, & Stantcheva, 2014; Lindert, 2004; Kleven, 2014), that European-US working-hours differences reflect union regulation and mandated leave alongside tax wedges (Alesina, Glaeser, & Sacerdote, 2005), that statutory corporate cuts were historically paired with legislated base broadening (Kawano & Slemrod, 2016), and that small-country corporate tax windfalls heavily reflect multinational profit shifting (Tørsløv, Wier, & Zucman, 2023).

Evaluating these hypotheses symmetrically requires separating five mechanisms that ideological debates routinely conflate:

1. **Aggregate State Size vs. Beta-Convergence & Sovereign Debt Crowding-Out:** Do high central-government revenue shares slow long-run growth once frontier convergence, public debt, and country/period fixed effects are controlled across 150 years—and does sovereign debt itself crowd out physical investment?
2. **Division-Free Corporate Elasticity vs. Broad Labor/PIT Capacity:** Separating genuine accrual corporate base responses from mechanical `-1/tau` division bias, distributed-only regimes (`EST`/`LVA`), `2022-2023` post-pandemic profit windfalls, and profit-shifting hubs (`IRL`/`LUX`/`CHE`/`NLD`), how does corporate elasticity compare with broad labor wedges and top personal income taxes?
3. **Prescott Combined Wedges vs. Alesina-Glaeser Institutions, Kleven Participation & Catch-Up Confounding:** Do combined labor-plus-consumption wedges explain working hours across the OECD or vanish inside Europe and within countries over time, and do cross-sectional CIT-growth correlations survive removing Eastern EU catch-up economies and fixing contemporaneous panel endogeneity?
4. **Sub-National Tax Competition vs. Capital-City Agglomeration & Bracket Creep:** Inside Spain's 17 Autonomous Communities, using pre-2023 historical tax schedules and pension-inclusive household income denominators, how much of Madrid's outperformance reflects capital-city gravity versus regional tax competition, and what does Andalucía's `2019-2024` reform show under exact common-regime permutation tests?
5. **De-Rigged Dynamic Scoring & Symmetric Institutional Stress-Testing:** Inside a disciplined Solow-MRW simulator preserving the Cobb-Douglas labor-share identity, incorporating VAT into the Prescott effective wedge, starting from Spain's actual `105.0%` GDP debt stock, and scaling Nordic public-capital and childcare returns symmetrically with institutional trust, what fraction of an unfunded tax cut actually self-finances, and under what institutional conditions does each regime win?

---

## 2. Data and Empirical Methodology

All datasets were harvested programmatically from official statistical APIs with cryptographic SHA-256 verification (`Module 01`, 31 raw cached files):

- **Scale 1 — 150-Year Historical Macro-Fiscal Panel (`JST Macrohistory R6`, 1870-2020):** `2,718` country-year rows across 18 advanced economies (`revenue`, `expenditure`, `gdp`, `rgdpmad`, `iy`, `debtgdp`; `2,520` valid revenue/GDP observations). JST `revenue` tracks **central-government** revenue (modern mean `24.73%` GDP, excluding sub-national and social-security funds). To eliminate denominator endogeneity and overlapping-window serial correlation, we construct strictly non-overlapping 5-year and 10-year pre-block peacetime panels using exact `(iso, year)` lookups (`rev_gdp_pct` and `debt_gdp_pct` at year `t` predicting compound annualized real GDP/cap growth `t -> t+h` and forward mean `I/Y`), controlling for initial `log(rgdpmad_t)`, `debt_gdp_pct`, Country + Period two-way fixed effects (2WFE), and country-clustered standard errors (`df = G - 1`).
- **Scale 2 — 38-OECD & EU-27 Tax Structure, Hours & Productivity Panel (`2000-2025`):** Integrates DBnomics OECD `DSD_TAX_CIT@DF_CIT`, `DSD_ETR@DF_ETR_BASELINE`, `DSD_TAX_PIT@DF_PIT_TOP_EARN_THRESH`, `DSD_TAX_WAGES_COMP@DF_TW_COMP`, `DSD_REV_COMP_OECD@DF_RSOECD` (General Government `S13` tax revenues `% GDP`, explicitly separating Individual Net Wealth `T_4210` from Corporate Net Wealth `T_4220`), `DSD_HW@DF_AVG_ANN_HRS_WKD`, and `DSD_PDB@DF_PDB_LV`/`DF_PDB_GR`, merged with Eurostat (`gov_10a_taxag`, `nama_10_gdp`, `nama_10_lp_ulc`), World Bank WDI (`NY.GDP.PCAP.KD`, `NE.GDI.FTOT.ZS`, `BX.KLT.DINV.WD.GD.ZS`, `SL.TLF.ACTI.ZS`, and `NY.GNP.MKTP.CD / NY.GDP.MKTP.CD`), and V-Dem v14 institutional indices (Rule of Law and Political Corruption). Corporate elasticity specifications strictly exclude petroleum-rent `NOR`, profit hubs (`IRL`, `LUX`, `CHE`, `NLD`), and distributed-profits-only systems (`EST`, `LVA`, where retained earnings face `0%` CIT), leaving `G = 31` clean accrual economies (`G = 30` excluding `HUN` sensitivity). We estimate division-free direct `ln(rev_cit) ~ ln(cit_rate)` regressions (levels + `0-2` lag first differences) alongside a shuffled-revenue division-bias placebo, construct Prescott's combined labor-plus-consumption wedge `tau_eff = 1 - (1 - tau_l)/(1 + tau_c)`, control cross-sectional hours for `ln_rgdp_pc` (free of `ln_gdphrs` denominator overlap), and enforce lagged contiguous 2WFE (`dyr == 1`, `cit_{t-1}`, `y_{t-1}`) for panel growth tests.
- **Scale 3 — Spain 17-CCAA Natural Experiment (`INE`, 2000-2025):** Combines INE Regional Accounts (`CRE 82284` using official `Total Nacional` GDP denominator, `82285`, `82286`, `83850`, `45600`, and `80156` including taxable social benefits/pensions `Prestaciones sociales distintas de las transferencias en especie` so household direct taxes are normalized by total taxable income `Primary Income + Social Benefits`, removing demographic pension-share distortion), INE Mercantile Corporations (`SM 49259` matched strictly to `"Capital."` and deduplicated across uniprovincial regions), and INE Migration Balances (`EMCR 69762`). Statutory schedules are verified directly against 2024 BOE / Ministerio de Hacienda *Tributos Cedidos* (including Murcia `3.7M` exemption, Balears `3.0M` exemption & `49.25%` IRPF, La Rioja `100%` 2024 bonification, and Foral regimes País Vasco `24%` CIT / Navarra `28%` CIT & `0.8%` ISD). To eliminate look-ahead bias, primary cross-CCAA regressions use a **Pre-2023 Historical Statutory Index (`2015-2022`)**, and the Andalucía `2019-2024` DiD restricts comparators to common-regime high-tax regions (`Cataluña`, `Asturias`, `Aragón`, excluding Foral Navarra) with exact 1-sided and 2-sided permutation p-values (`n = 16`).
- **Scale 4 — De-Rigged Neoclassical 3-Regime Dynamic-Scoring Simulator (`2026-2045`):** Deterministic Solow-MRW transitional simulator anchored to six active empirical v2.0 parameters (`oecd_cit_base_semielast = -0.0191`, `oecd_prescott_hours_beta = -11.46`, `spain_base_cit_pct = 25.0%`, `spain_base_cit_rev_gdp = 2.43%`, `spain_base_wedge_pct = 39.96%`, `spain_base_tax_gdp_pct = 36.31%`). Every v1.0 bias is removed: VAT hikes enter Prescott's combined labor wedge; Nordic `+1.2%` GDP spending is split into `+0.6%` physical `K_pub` (`0.05` Bom & Ligthart elasticity) + `+0.6%` current childcare (`G_C`) with Kleven LFP scaling strictly with institutional trust (`pub_inv_mult`); Cobb-Douglas labor share is preserved (eliminating `ETI x GDP` double-counting); ad-hoc TFP bonuses are deleted; debt tracks Total Public Debt from Spain's `105.0%` stock using Spain's `0.6%` primary deficit (preventing interest double-counting alongside `r - g`); and a symmetric `Low-Trust / Public-Inefficiency (pub_inv_mult = 0.25)` stress scenario directly stress-tests Nordic performance.

---

## 3. Empirical Results

### 3.1 Scale 1: 150-Year Historical Macro-Fiscal Audit, Convergence Mirage & Debt Crowding-Out

Table 1 and Figure 1 trace the secular expansion of the central fiscal state across 18 advanced economies from `1870` to `2020`. Central-government revenue tripled from `7.16%` of GDP under the Gold Standard (`1870-1913`) to `19.98%` during the Post-War Expansion (`1950-1984`) and `24.73%` in the Mature State era (`1985-2020`), while aggregate physical investment (`I/Y`) rose from `13.49%` to `23.82%` and `22.59%` of GDP.

**Table 1.** 150-Year Historical Evolution of Central-Government Fiscal Size, Physical Investment, and Real Per-Capita Growth (`JST R6`, 18 Economies, `1870-2020`).

| Historical Era | Country-Yrs | Mean Rev (% GDP) | Mean Exp (% GDP) | Mean I/Y (% GDP) | Mean GDP/Cap Growth (%/yr) | Median Growth (%/yr) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gold Standard (1870-1913) | 695 | 7.16 | 7.49 | 13.49 | +1.38 | +1.37 |
| Interwar & Wars (1914-1949) | 553 | 12.68 | 16.62 | 14.93 | +1.11 | +2.00 |
| Post-War Expansion (1950-1984) | 626 | 19.98 | 21.24 | 23.82 | +3.19 | +3.17 |
| Modern Mature State (1985-2020) | 646 | 24.73 | 26.60 | 22.59 | +1.46 | +1.61 |
| Modern Combined (1950-2020) | 1,272 | 22.39 | 23.95 | 23.19 | +2.32 | +2.19 |
| All Peacetime (1870-2020) | 2,325 | 16.27 | 17.45 | 19.30 | +2.02 | +2.03 |

Three econometric findings replace simplistic aggregate tax-size slogans with a sharper historical lesson:

1. **The Convergence Mirage (`5-Year` & `10-Year` Non-Overlapping Blocks):** In raw post-1950 peacetime 5-year blocks (`n = 251`), higher initial central revenue/GDP correlates negatively with subsequent growth (`r = -0.166, p = 0.0086`), falling from `2.59%/yr` (`<15%` GDP) to `1.72%/yr` (`>34%` GDP; Figure 1B). Once initial `log(rgdpmad_t)`, debt/GDP, and Country + Period 2WFE are controlled (`n = 250`), the negative tax-size slope vanishes (`beta = +0.0525, t = +1.91, p = 0.073`, null), while the Armey-Rahn quadratic term is completely null (`beta_sq = +0.00054, p = 0.662`). On 10-year modern blocks (`n = 124`), linear revenue is borderline positive (`beta = +0.0898, t = +2.11, p = 0.0502`) and quadratic is null (`p = 0.452`). Across `1985-2019` (`n = 18`, Figure 1C), controlling for 1985 GDP/cap yields a null revenue slope (`beta = +0.0263, p_t = 0.227`).
2. **Sovereign Debt—Not Aggregate Tax Share—Crowds Out Growth and Physical Investment:** Crucially, inside those exact same 2WFE non-overlapping 5-year regressions, **initial public debt/GDP exerts a highly significant negative drag on BOTH subsequent 5-year growth (`beta = -0.0102 pp/yr` per `+1 pp` debt, `t = -3.17, p = 0.0056`) AND 5-year forward physical investment `I/Y` (`beta = -0.0430 pp GDP` per `+1 pp` debt, `t = -4.78, p = 0.00018`)**, whereas central revenue/GDP has zero crowding-out effect on `I/Y` (`beta = -0.086, p = 0.436`). Across 150 years, debt-financed fiscal deficits harm capital formation far more reliably than balanced taxation.
3. **Why Aggregate Ratios Mask Tax Structure:** Central-government revenue totals lump mobile corporate capital taxes together with broad-based VAT and payroll levies. Scale 2 disaggregates these tax bases directly across 38 OECD economies.

![Figure 1](figures/fig1_jst_150yr_fiscal_growth.png)

**Figure 1.** 150-year macro-fiscal audit (`JST R6`, 18 economies). Panel A tracks secular central-state expansion and `I/Y`. Panel B contrasts raw vs. convergence-adjusted 5-year growth across revenue bins (`n = 251`). Panel C shows the unclipped `1985-2019` cross-section (`n = 18`, including `NOR` and `IRL`) alongside the 2WFE debt crowding-out result (`I/Y p = 0.00018`).

---

### 3.2 Scale 2: 38-OECD Division-Free Corporate Elasticity, Prescott vs. Alesina-Glaeser & Growth Confounds

Table 2 and Figures 2-3 dissect corporate tax elasticities, broad labor/PIT Laffer capacity, hours worked, labor-force participation, and growth across all 38 OECD economies (`2000-2025`), cross-checked against Eurostat EU-27 national accounts (`r = 0.9872` on 2023 CIT revenue).

**Table 2.** Twelve-Country OECD Fiscal & Productivity Scorecard (`2019-2023` Averages & `2000-2023` Annualized Growth; `OECD DBnomics` & `WDI`).

| Country | CIT 2000 (%) | CIT 2023 (%) | CIT Rev (% GDP) | Labor Wedge (%) | Prescott Eff. Wedge (%) | Total Tax (% GDP) | Annual Hours | LFP 15-64 (%) | Real GDP/Cap g (%) | Hourly Prod. g (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ireland | 24.00 | 12.50 | 3.69 | 33.58 | 39.41 | 20.49 | 1,677 | 74.85 | +3.41 | +3.65 |
| Estonia | 26.00 | 20.00 | 1.69 | 38.30 | 49.72 | 33.28 | 1,633 | 79.61 | +3.11 | +2.93 |
| United Kingdom | 30.00 | 25.00 | 2.85 | 31.02 | 41.31 | 33.94 | 1,491 | 77.27 | +0.86 | +0.74 |
| Switzerland | 24.93 | 19.65 | 3.15 | 22.84 | 29.22 | 27.41 | 1,529 | 84.03 | +0.94 | +1.09 |
| Sweden | 28.00 | 20.60 | 3.27 | 42.44 | 52.10 | 42.69 | 1,437 | 83.07 | +1.13 | +1.06 |
| Denmark | 32.00 | 22.00 | 3.43 | 35.77 | 47.57 | 45.58 | 1,372 | 79.73 | +0.81 | +0.89 |
| Spain | 35.00 | 25.00 | 2.43 | 39.96 | 48.52 | 36.31 | 1,635 | 73.59 | +0.73 | +0.73 |
| Netherlands | 35.00 | 25.80 | 4.02 | 36.33 | 46.71 | 38.62 | 1,440 | 84.14 | +0.98 | +0.64 |
| United States | 39.34 | 25.77 | 1.80 | 29.12 | 33.97 | 26.19 | 1,811 | 72.71 | +1.31 | +1.53 |
| Italy | 41.25 | 27.81 | 2.25 | 46.39 | 55.17 | 42.13 | 1,650 | 65.30 | +0.28 | +0.09 |
| France | 37.77 | 25.82 | 2.38 | 46.90 | 55.76 | 45.01 | 1,473 | 72.66 | +0.73 | +0.61 |
| Germany | 51.61 | 30.06 | 2.07 | 48.45 | 56.12 | 38.35 | 1,342 | 79.10 | +1.05 | +0.86 |

Five hardened empirical findings establish precise bounds on both supply-side and high-tax arguments:

1. **Division-Free Corporate Elasticity & Pre-Windfall Audit (`Figure 2A-B`):** Separating the pre-pandemic baseline (`2000-2019`) from the `2022-2023` inflation/profit windfall shows that mean OECD statutory CIT (excluding petroleum Norway) fell `-8.37 pp` from `32.37%` (`2000`) to `24.00%` (`2019`) while mean CIT revenue stayed nearly flat (`2.97%` to `2.87%` GDP) before surging to `3.53%` in `2023`. Crucially, a shuffled-revenue placebo confirms that naive `ln(R/tau)` regressions suffer from mechanical `-1/tau` division bias (`-3.92%/pp, t = -10.10`). Removing division bias via direct `ln(rev_cit) ~ ln(cit_rate)` on the clean **Accrual-31** OECD sample (excluding hubs `IRL`/`LUX`/`CHE`/`NLD`, oil `NOR`, and distributed-only `EST`/`LVA`) yields a highly precise direct revenue elasticity of **`+0.504` (`SE = 0.088, t = +5.73, p < 0.00001`)**—robust to excluding Hungary (`+0.537, p = 0.00002`) and `0-2` lag first differences (`+0.501, p = 0.034`). Because `+0.504` is simultaneously strictly greater than `0` (rejecting 100% Laffer self-financing; quadratic peak `~48.0%`, `p = 0.033`) AND strictly less than `1.0` (`H0: beta = 1.0` rejected at `t = -5.64, p < 0.00001`), roughly half of historical statutory CIT cuts were offset by base expansion—reflecting both real investment/incorporation elasticity (`-1.91%/pp` accrual-31; `-1.66%/pp` excluding `HUN`) AND contemporaneous legislated base-broadening reforms (loss-offset caps, accelerated-depreciation rollbacks; Kawano & Slemrod, 2016). Meanwhile, Ireland's World Bank `GNI/GDP = 0.726` demonstrates that `27.4%` of Irish GDP is foreign multinational IP income.
2. **Broad Labor & PIT Taxes Sit Firmly Left of Laffer (`Figure 2C`):** Higher average labor wedges monotonically raise General Government tax collections across all 38 OECD countries (`r = +0.729, p < 0.0001`; 2WFE `beta = +0.297 pp GDP/pp, p = 0.0077`), and top statutory PIT rates raise PIT revenues within countries (`2WFE beta = +0.060 pp GDP/pp, p = 0.0046`; quadratic concavity `p = 0.0085` with implied revenue peak `~96.4%`, far above modern schedules).
3. **Prescott (2004) Combined Wedge vs. Alesina-Glaeser (2005) Institutional Divide (`Figure 3A-B`):** Replacing raw labor wedges with Prescott's theoretically correct **combined labor-plus-consumption wedge (`tau_eff`)** and replacing `ln_gdphrs` (which mechanically shares hours in its denominator) with `ln_rgdp_pc` sharpens the cross-sectional hours slope across all 38 OECD countries to **`-11.46 hrs/yr` per `+1 pp` (`t = -5.60, p < 0.00001`)**—and survives inside Core West-21 (`-10.16 hrs/pp, p_t = 0.0056`) and excluding zero-wedge `COL`/`CHL` (`-7.74, p_t = 0.013`). **Yet three stringent within-sample checks strongly support Alesina, Glaeser, & Sacerdote (2005):** restricting to Europe-26 collapses the slope to null (`-3.06, p_t = 0.430`), within-country 2WFE is null (`-3.56, p = 0.195`), first differences are flat zero (`+0.03, p = 0.976`), and marginal tax wedges are insignificant (`p_t = 0.075`). Cross-country hours gaps reflect BOTH persistent tax-wedge differences (US/Korea/Mexico vs. Europe) AND deeply entrenched collective-bargaining / statutory vacation institutions. Meanwhile, on the extensive margin (`15-64` LFP), wedges are completely null cross-sectionally (`p_t = 0.868`) and in 2WFE (`p = 0.348`), confirming Kleven (2014).
4. **Eastern-EU Catch-Up Confound & Lagged Contiguous 2WFE Null (`Figure 3C`):** Across 36 non-hub OECD countries, total tax/GDP is null (`p_t = 0.624`), while cross-sectional CIT appears strongly negative (`-0.084, p_t = 0.00017`). Removing post-Soviet EU-accession catch-up economies (**Core West-21**) collapses both GDP/cap (`beta = -0.0059, p_t = 0.777`) and hourly productivity (`p_t = 0.627`) to null. Fixing contemporaneous endogeneity via **lagged contiguous 2WFE (`dyr == 1`, `cit_{t-1}`, `y_{t-1}`)** on Accrual-31 likewise confirms a clean within-country null for GDP growth (`beta = -0.035, p = 0.376`), hourly productivity (`+0.027, p = 0.470`), and private GFCF (`-0.065, p = 0.285`), whereas Eurostat EU-25 panel 2WFE detects a modest negative slope from total tax/GDP onto GFCF (`-0.485, p = 0.047`).
5. **Individual (`T_4210`) vs. Corporate (`T_4220`) Net Wealth Taxes:** Disaggregating OECD `T_4200` proves Luxembourg's `2.82%` GDP wealth-tax figure is 100% corporate fund levies (`T_4220 = 2.819%`, `T_4210 = 0.0%`). Only four OECD countries collected nontrivial **individual** net wealth taxes in 2023 (`T_4210`): Switzerland (`1.136%` GDP, paired with `0%` equity capital gains tax), Norway (`0.576%`), Spain (`0.206%`), and France's real-estate IFI (`0.081%`). Nordic high-tax states (`Sweden 20.6%`, `Denmark 22.0%` CIT) systematically pair broad consumption/labor taxation with competitive corporate taxation and zero general individual wealth tax.

![Figure 2](figures/fig2_oecd38_laffer_and_base_elasticity.png)

**Figure 2.** Division-free corporate tax elasticity vs. broad-base Laffer capacity (`OECD-38, 2000-2023`). Panel A separates `2000-2019` flat CIT revenue from the `2022-2023` profit windfall. Panel B separates Accrual-31, distributed-only `EST`/`LVA`, and profit hubs (`IRL GNI/GDP = 0.726`). Panel C confirms broad labor wedges sit left of Laffer (unclipped, including `COL 0%`).

![Figure 3](figures/fig3_prescott_hours_kleven_and_growth_confound.png)

**Figure 3.** Prescott combined wedge vs. Alesina-Glaeser hours null, Kleven LFP, and CIT-growth confound (`OECD 2000-2023`). Panel A contrasts the `-11.46 hrs/pp` cross-sectional combined-wedge slope with Europe-26 (`p = 0.430`) and FD (`p = 0.976`) nulls. Panel B confirms the `15-64` LFP null (unclipped `COL`). Panel C exposes the Eastern-EU catch-up confound (unclipped `LTU 4.71%`) alongside Core West-21 (`p = 0.777`) and lagged 2WFE (`p = 0.376`) nulls.

---

### 3.3 Scale 3: Spain's 17-CCAA Pre-2023 Statutory Audit, Pension-Denominator Fix & Andalucía DiD

Table 3 and Figure 4 audit Spain's decentralized fiscal competition (`2000-2025`) using INE `Total Nacional` GDP shares, pension-inclusive household taxable income (`Primary Income + Social Benefits`, which eliminates the v1.0 demographic pension bias: correlation between tax residual and pension share drops from `+0.390` to `-0.025`, and Asturias drops from `+2.31 pp` to `+0.80 pp`), verified 2024 BOE statutory schedules, and a pre-2023 Historical Statutory Index (`2015-2022`) free of look-ahead bias.

**Table 3.** Spain 17-CCAA Fiscal Competitiveness & INE Economic Scorecard (`INE CRE 82284/82286/83850/80156`, `SM 49259`, `EMCR 69762`, `BOE 2024`).

| Autonomous Community | Top IRPF 2024 (%) | Wealth Exempt 2024 | HH Direct Tax / TotInc 2024 (%) | TotInc Tax Resid. (pp) | GDP Share 2000 (%) | GDP Share 2024 (%) | Real GDP g 11-24 (%) | GFCF/GDP 15-24 (%) | New Firms /10k (15-24) | Internal Mig. /1k (21-25) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comunidad de Madrid | 45.00 | 100% | 13.90 | +1.32 | 17.51 | 19.93 | 2.08 | 23.70 | 32.88 | -2.42 |
| La Rioja | 51.50 | 100% | 10.63 | -0.29 | 0.76 | 0.69 | 0.74 | 18.67 | 13.44 | +1.58 |
| Galicia | 47.00 | 50% | 10.55 | +0.16 | 5.16 | 5.14 | 1.38 | 17.69 | 14.63 | +1.05 |
| Castilla y León | 46.00 | 0% | 10.24 | -0.32 | 5.51 | 4.64 | 0.70 | 19.37 | 11.39 | +0.93 |
| Castilla-La Mancha | 47.00 | 0% | 9.36 | -0.37 | 3.45 | 3.47 | 0.82 | 20.34 | 13.74 | +2.44 |
| Región de Murcia | 47.00 | 100% (3.7M) | 9.26 | -0.41 | 2.48 | 2.63 | 1.66 | 17.98 | 17.31 | -0.52 |
| Canarias | 50.50 | 0% | 9.48 | -0.04 | 3.86 | 3.66 | 1.33 | 17.04 | 16.79 | +0.48 |
| Cantabria | 49.00 | 100% | 10.45 | +0.39 | 1.23 | 1.11 | 1.00 | 18.77 | 13.28 | +1.50 |
| Extremadura | 49.50 | 100% | 8.62 | -0.66 | 1.72 | 1.67 | 0.78 | 20.71 | 11.00 | -0.81 |
| País Vasco (Foral, 24% CIT) | 49.00 | 0% | 10.27 | -1.17 | 6.29 | 5.70 | 1.22 | 18.34 | 13.92 | -0.11 |
| Andalucía | 47.00 | 100% | 9.83 | +0.42 | 13.40 | 13.30 | 1.16 | 17.51 | 19.71 | -0.01 |
| Illes Balears | 49.25 | 100% (3.0M) | 11.73 | +0.28 | 2.55 | 2.82 | 1.87 | 23.99 | 29.60 | +0.62 |
| Aragón | 50.00 | 0% | 10.76 | -0.48 | 3.16 | 3.09 | 0.98 | 21.49 | 15.03 | +0.72 |
| Comunitat Valenciana | 54.00 | 0% | 10.79 | +0.60 | 9.69 | 9.33 | 1.38 | 18.66 | 22.96 | +1.92 |
| Navarra (Foral, 28% CIT) | 52.00 | 0% | 10.70 | -1.23 | 1.75 | 1.65 | 1.27 | 23.32 | 12.43 | +0.04 |
| Cataluña | 50.00 | 0% | 12.84 | +0.99 | 18.93 | 18.98 | 1.51 | 18.48 | 24.89 | -0.88 |
| Asturias | 50.00 | 0% | 10.73 | +0.80 | 2.19 | 1.87 | 0.41 | 18.54 | 12.48 | +2.62 |

Two rigorously balanced regional conclusions emerge from Table 3 and Figure 4:

1. **Madrid vs. Cataluña Divergence & Pre-2023 Leave-Out-Madrid Audit (`Figure 4A-B`):** From `2000` to `2024`, Madrid's share of Spain's `Total Nacional` GDP expanded `+2.42 pp` (`17.51%` to `19.93%`), overtaking flat Cataluña (`18.93%` to `18.98%`, `+0.05 pp`), alongside stronger 2024 investment (`27.54%` vs. `16.87%` GFCF/GDP) and firm creation (`38.38` vs. `28.33/10k`). Yet regressing `2011-2024` outcomes on the **pre-2023 Historical Statutory Index (`2015-2022`)** shows insignificant All-17 correlations (`r = -0.276, p = 0.284` for GDP growth; `r = -0.214, p = 0.411` for firms) that **flip mildly positive and remain null once Madrid is excluded (`n = 16`: `r = +0.164, p = 0.544` for GDP; `r = +0.417, p = 0.108` for firms; `n = 14` common-regime `r = +0.143, p = 0.626`)**. Madrid's long-run divergence reflects an inseparable capital-city agglomeration + fiscal-competition equilibrium. Even on pension-inclusive total taxable income, Madrid households rank `#1` above the income-expected tax curve (`+1.32 pp` vs. Cataluña `+0.99 pp`) due to top-bracket high-earner concentration, while `EMCR 69762` confirms net negative internal domestic migration from BOTH Madrid (`-2.42/1k`) and Cataluña (`-0.88/1k`) driven by metropolitan housing costs.
2. **Andalucía `2019-2024` DiD — `#1/16` Micro-Base Response, Exact Permutation Caveats & Sun-Belt Confound (`Figure 4C`):** Comparing Andalucía against the three common-regime high-tax non-reforming regions (`Cataluña`, `Asturias`, `Aragón`—strictly excluding Foral Navarra) yields a striking split: Andalucía ranked **`#1` of 16 non-Madrid CCAAs** in BOTH new corporation creation (`DiD = +2.29/10k` vs. 3 common-regime, `+1.92` vs. all 15; flat pre-trend `+0.19`; exact permutation `p_1s = 0.0625, p_2s = 0.0625`) AND `ESA 2010 D.5` household direct tax receipts (`DiD = +8.90` idx vs. 3 common-regime, `+5.79` vs. 15; `p_1s = 0.0625, p_2s = 0.1875`, refuting revenue collapse), while real GDP growth (`DiD = -0.13 pp`, rank `9/16`, `p_2s = 0.875`) and GFCF (`-0.99 pp`, rank `13/16`, `p_2s = 0.438`) stayed null. Crucially, honest inspection of the top-5 regional deltas reveals that **high-tax Comunitat Valenciana (`54.0%` top IRPF, active wealth tax) placed `#2` in firm growth (`+1.01` vs. Andalucía `+1.19`) and `#3` in direct tax receipts (`+40.17` vs. Andalucía `+40.94`)**, proving that post-2019 Mediterranean Sun-Belt/tourism rebound plus unindexed national IRPF bracket creep (inflation + `+54%` SMI minimum-wage surge) drove a substantial share of the `D.5` receipt surge—and noting that `INE 80156` tracks `D.5` (IRPF + *Patrimonio*) while excluding capital-transfer *Sucesiones* (`D.91`).

![Figure 4](figures/fig4_spain_17ccaa_competition_and_andalucia.png)

**Figure 4.** Spain 17-CCAA fiscal competition audit (`INE 2000-2025`). Panel A tracks Madrid vs. Cataluña `Total Nacional` GDP shares. Panel B documents the Pre-2023 Historical Index sign-flip excluding Madrid (`r = -0.276` to `+0.164`). Panel C tracks Andalucía's `2019-2024` DiD vs. common-regime comparators (`CAT`/`AST`/`ARA`) with exact `n = 16` two-sided permutation p-values.

---

### 3.4 Scale 4: De-Rigged Neoclassical 3-Regime Dynamic Scoring & Institutional Symmetry

Tables 4-5 and Figure 5 simulate three policy architectures over `2026-2045` using strictly empirical v2.0 anchors (`-1.91%/pp` Accrual-31 CIT base semi-elasticity with a `0.75x` pure-behavioral haircut for Kawano-Slemrod base broadening; `-11.46 hrs/pp` Prescott combined-wedge slope attenuated `0.65x` for Alesina-Glaeser institutions), starting from Spain's actual `105.0%` GDP public debt stock and `0.6%` primary deficit.

**Table 4.** De-Rigged Three-Regime Outcomes Across Seven Symmetric Policy Stress Scenarios (`2045` Real GDP vs. Trend `%`, Total Public Debt `% GDP` from `105.0%` Stock, and Gross-Cut Self-Financing `%`).

| Scenario | High-Wedge GDP (%) | High-Wedge Debt (%) | Nordic Broad GDP (%) | Nordic Broad Debt (%) | Estonian Supply GDP (%) | Estonian Supply Debt (%) | Estonian Self-Fin. (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OECD Empirical Baseline (Cut=1.5% GDP) | -0.51 | 125.5 | +2.07 | 123.0 | +1.75 | 148.0 | 23.6 |
| Unfunded Tax Cuts (Zero Spending Cuts) | -0.51 | 125.5 | +2.07 | 123.0 | +1.34 | 175.7 | 22.4 |
| Small Open Economy (1.6x CIT, Cap=0.85) | -0.72 | 126.2 | +1.61 | 122.3 | +2.55 | 144.2 | 35.8 |
| Closed / Pillar-Two (0.5x CIT, Pub=1.0) | -0.25 | 124.7 | +2.34 | 123.4 | +0.73 | 151.9 | 9.8 |
| Low-Trust / Inefficient State (Pub=0.25) | -0.50 | 125.5 | +0.15 | 124.5 | +1.71 | 148.0 | 23.3 |
| High-Trust Nordic (Pub=1.4, Cut=1.0%) | -0.46 | 125.3 | +3.22 | 121.9 | +1.43 | 157.8 | 21.0 |
| Sovereign Debt Stress (r-g=+2.0%, Cut=0.5%) | -0.68 | 151.7 | +1.93 | 148.9 | +1.01 | 196.3 | 21.2 |

**Table 5.** Pure Unfunded Gross Tax-Cut Dynamic Scoring Matrix (`CIT 25% -> 18%` + `Labor Wedge -4.5 pp`, Zero VAT Offset & Zero Spending Cuts, `2026-2045`).

| Elasticity Regime | Behav. CIT Semi-Elast. | Labor ETI | 2026-2045 Self-Financing (%) | 2045 Real GDP Gain (%) | 2045 Total Debt (% GDP) | Debt vs. Status Quo (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Closed / Pillar-Two Low Elasticity | -0.0072 | 0.12 | 8.8 | +0.19 | 194.4 | +68.9 |
| OECD Empirical Baseline (Accrual-31) | -0.0143 | 0.25 | 23.8 | +1.34 | 190.3 | +64.8 |
| Open European Economy | -0.0215 | 0.32 | 33.5 | +1.97 | 187.3 | +61.8 |
| Small Profit-Shifting Hub | -0.0286 | 0.40 | 44.1 | +2.67 | 184.0 | +58.5 |

Two decisive public-finance lessons emerge once Cobb-Douglas accounting and institutional stress-testing are enforced rigorously:

1. **Dynamic Self-Financing Matches Mankiw-Weinzierl & CBO Benchmarks (`23.8%`, Not `100%`):** Eliminating `ETI x GDP` double-counting and applying a `0.75x` behavioral haircut to Accrual-31 CIT elasticity yields **`23.8%`** empirical self-financing for a pure unfunded CIT + labor-wedge reduction (`8.8%` under OECD Pillar-Two low elasticity; `33.5%` in an open European economy; `44.1%` even in a high-mobility hub)—squarely inside standard neoclassical dynamic-scoring benchmarks (`20%-35%`; Mankiw & Weinzierl, 2006; Trabandt & Uhlig, 2011). Leaving such cuts unfunded pushes Spain's debt stock from `105.0%` to `175.7%-190.3%` GDP (`+50` to `+65 pp` above Status Quo), triggering the exact sovereign debt crowding-out documented in Scale 1 (`JST I/Y p = 0.00018`).
2. **True Institutional Symmetry—Neither Model Dominates Universally (`Figure 5A`, `Figure 6D`):** With VAT properly distorting Prescott's combined labor wedge and Nordic `K_pub`/childcare returns scaled strictly by institutional trust (`pub_inv_mult`), **no single model wins every state of the world**: High-Trust Nordic dominates when state efficiency is high (`+2.07%` to `+3.22%` GDP, stabilizing debt at `121.9%-123.0%`), whereas **Estonian Supply-Side strictly outperforms Nordic on GDP BOTH in Small Open / High-Mobility economies (`+2.55%` vs. `+1.61%`) AND in Low-Trust / Public-Inefficiency states (`+1.71%` vs. Nordic collapsing to `+0.15%`)**, provided current spending is restrained to contain debt. Meanwhile, both competitive-capital models consistently beat the unreformed High-Wedge Continental Status Quo (`-0.51%` GDP).

![Figure 5](figures/fig5_fiscal_supply_3regime_simulator.png)

**Figure 5.** De-rigged neoclassical 3-regime fiscal-supply simulator (`2026-2045`, v2.0). Panel A compares real GDP gains including the symmetric Low-Trust Nordic stress (`+0.15%`). Panel B contrasts Total Public Debt from Spain's `105%` stock across funded vs. unfunded cuts. Panel C quantifies pure unfunded dynamic self-financing (`8.8%` to `44.1%`).

---

## 4. Discussion, Synthesis, Limitations & Peer-Review Changelog

### 4.1 Synthesis: Tax Structure, Sovereign Debt & Institutional Efficiency

Figure 6 synthesizes all four scales. Neither pure supply-side Laffer optimism nor complacent high-wedge statism survives empirical auditing:

- **Where Supply-Side Mechanisms Hold:** Accrual corporate tax bases expand meaningfully when statutory CIT drops (`d ln(R)/d ln(CIT) = +0.504`, `H0 = 1.0` rejected at `p < 0.00001`; semi-elasticity `-1.91%/pp`), combined labor-plus-consumption wedges strongly correlate with lower annual hours across the OECD (`-11.46 hrs/pp`), sovereign debt severely crowds out physical investment across 150 years (`JST I/Y p = 0.00018`), and when public-sector investment efficiency is weak (`pub_inv_mult = 0.25`), cutting distortionary capital/labor wedges decisively beats VAT-funded state expansion (`+1.71%` vs. `+0.15%` GDP).
- **Where High-Capacity Broad-Base Insights Hold:** Aggregate tax/GDP does not slow growth once frontier convergence is controlled (`JST p = 0.073`, Armey quadratic `p = 0.662`; OECD total tax `p = 0.624`), broad labor/PIT bases sit firmly left of Laffer (`r = +0.729`; 2WFE `p = 0.0077`), hours differences vanish within Europe (`p = 0.430`) and first differences (`p = 0.976`), ages `15-64` participation is invariant to wedges (`p = 0.868`), CIT-growth slopes vanish inside Core West-21 (`p = 0.777`) and lagged 2WFE (`p = 0.376`), Ireland's headline embeds `27.4%` foreign IP income (`GNI/GDP = 0.726`), Spain's regional tax correlations flip sign without Madrid (`r = +0.164`), and pure unfunded tax cuts self-finance only `~24%`—never `100%`.

![Figure 6](figures/fig6_four_scale_fiscal_synthesis.png)

**Figure 6.** Grand four-scale synthesis (v2.0): hardened Student-t scorecard, five European archetypes with Prescott combined wedge, Spain pre-2023 statutory sign-flip excluding Madrid, and symmetric 7-scenario growth-vs-total-debt policy frontier.

### 4.2 Methodological Limitations & External Constraints

1. **Observational Panels, Narrative Shocks & Base Broadening:** Even lagged 2WFE regressions cannot completely separate statutory CIT cuts from legislated base broadening (Kawano & Slemrod, 2016) or concurrent labor/product-market reforms without Romer-Romer narrative instruments across all 38 OECD countries.
2. **OECD Pillar Two & Shadow-Economy Omission:** Effective from 2024, the OECD/G20 Pillar Two `15%` global minimum corporate tax compresses future profit-shifting elasticities toward our Closed/Pillar-Two regime (`8.8%-23.8%` self-financing). Additionally, official `S13` and `INE` accounts exclude informal shadow-economy margins (Medina & Schneider, 2018), which may attenuate measured effective tax wedges in Southern and Latin American OECD members.
3. **Central vs. General Government Scope & Sub-National ITSGF:** JST `revenue` measures central-government collections (excluding social-security funds), while Spain's post-2022 central *Impuesto Temporal de Solidaridad de las Grandes Fortunas* (ITSGF `> 3M EUR`) partially overrides autonomic *Patrimonio* bonifications.

### 4.3 Independent Adversarial Peer-Review Changelog (v1.0 to v2.0)

Following Open Science Lab peer-review protocols, v1.0 underwent dual independent read-only adversarial audits (Reviewer #2A: Econometrics, Code & Exact-Numeric Audit; Reviewer #2B: Public Finance, Institutions & Balance Audit). Every major finding was resolved in v2.0:

1. **Eliminated Mechanical `-1/tau` Division Bias & Distributed-CIT Contamination (Scale 2):** Excluded `EST`/`LVA` (`0%` retained-earnings CIT) from accrual regressions (`G = 31` clean accrual; `G = 30` excluding `HUN`), replaced `ln(R/tau)` with division-free direct `ln(rev_cit) ~ ln(cit_rate)` (`+0.504`, `H0 = 1.0` rejected `p < 0.00001`), added `0-2` lag first differences (`+0.501`), added a shuffled-revenue division-bias placebo (`-3.92%/pp`), separated `2000-2019` flat CIT revenue from the `2022-2023` windfall, and disaggregated OECD Individual (`T_4210`) vs. Corporate (`T_4220`) net wealth taxes.
2. **Fixed Contiguous Lagged 2WFE, Prescott Combined Wedge & Alesina-Glaeser Sensitivity (Scale 2):** Corrected contemporaneous endogeneity in annual CIT-growth 2WFE (`dyr == 1`, `cit_{t-1}`, `y_{t-1}` -> null `p = 0.376`), implemented Prescott's combined labor+VAT wedge `tau_eff` with `ln_rgdp_pc` control (`-11.46 hrs/pp`), and reported Europe-26 (`p = 0.430`), first-difference (`p = 0.976`), and marginal-wedge (`p = 0.075`) nulls honestly alongside Alesina, Glaeser, & Sacerdote (2005).
3. **Fixed JST Indexing Bug, Debt Crowding-Out Highlight & Table 1 Exact Sync (Scale 1):** Deleted duplicate-index `fwd_iy10_mean` assignment, removed pre-OLS rounding in `1985-2019` CS, highlighted JST sovereign debt crowding-out (`I/Y p = 0.00018`, growth `p = 0.0056`), and synchronized every Table 1 and Table 2 cell programmatically to CSV outputs.
4. **Fixed Spain Pension-Denominator Distortion, 2024 BOE Schedules, Look-Ahead Bias & Andalucía Comparators (Scale 3):** Added INE `80156` social benefits to total household taxable income (`r(pension)` dropped `+0.390 -> -0.025`, Asturias `+2.31 -> +0.80 pp`), switched GDP denominator to INE `Total Nacional`, corrected 2024 Murcia/Balears/La Rioja/Foral schedules, built the Pre-2023 Historical Statutory Index (`2015-2022`), restricted Andalucía comparators to common-regime `CAT`/`AST`/`ARA` with exact `n = 16` two-sided permutation p-values, flagged `Comunitat Valenciana` Sun-Belt/bracket-creep confounding, and noted `ESA 2010 D.5` vs. `D.91`.
5. **De-Rigged Simulator, Preserved Cobb-Douglas Identity & Fixed Primary-Deficit Accounting (Scale 4):** Fed VAT hikes into Prescott's combined wedge, split Nordic spending into `0.6%` `K_pub` + `0.6%` current childcare (`G_C`), scaled Kleven LFP by `pub_inv_mult`, eliminated `ETI x GDP` double-counting (`50.1% -> 23.8%` empirical self-financing), deleted ad-hoc TFP bonuses, anchored Spain's `2.43%` CIT rev and `105.0%` debt stock with `0.6%` primary deficit (preventing interest double-counting), fixed `low_elasticity_closed` (`pub_inv_mult = 1.0`), added the symmetric `Low-Trust / Inefficient State (pub_inv_mult = 0.25)` stress scenario, and fixed all six clipped plot bounds (`NOR`, `IRL`, `COL`, `LTU`, `2020` COVID trough).

---

## 5. Reproducibility & Open Data Provenance

All pipeline scripts (`scripts/01` through `scripts/08`), processed CSV/JSON outputs, six 300-DPI figures, compiled PDF preprint, interactive 6-tab Web Atlas (`web/index.html`, mirrored byte-for-byte to `docs/taxes-laffer-productivity-audit/`), and verification `pytest` suite reside in `15-taxes-laffer-productivity-audit/` with cryptographic checksums in `SHA256SUMS.txt`. No personal, private, or proprietary data are used.

---

## References

1. Alesina, A., Favero, C., & Giavazzi, F. (2019). *Austerity: When It Works and When It Doesn't*. Princeton University Press.
2. Alesina, A., Glaeser, E., & Sacerdote, B. (2005). Work and Leisure in the United States and Europe: Why So Different? *NBER Macroeconomics Annual*, 20, 1-64.
3. Arnold, J. M., Brys, B., Heady, C., Johansson, Å., Schwellnus, C., & Vartia, L. (2011). Tax Policy for Economic Recovery and Growth. *Economic Journal*, 121(550), F59-F80.
4. Bom, P. R. D., & Ligthart, J. E. (2014). What Have We Learned from Three Decades of Research on the Productivity of Public Capital? *Journal of Economic Surveys*, 28(5), 889-916.
5. Devereux, M. P., & Griffith, R. (2003). Evaluating Tax Policy for Location Decisions. *International Tax and Public Finance*, 10(2), 107-126.
6. Eurostat (2026). *Main National Accounts Tax Aggregates (`gov_10a_taxag`), GDP & Gross Fixed Capital Formation (`nama_10_gdp`), and Labour Productivity per Hour Worked (`nama_10_lp_ulc`)*. Statistical Office of the European Union.
7. INE (2025-2026). *Contabilidad Regional de España (`CRE 82284, 82285, 82286, 83850, 45600, 80156`), Estadística de Sociedades Mercantiles (`SM 49259`), and Estadística de Migraciones y Cambios de Residencia (`EMCR 69762`)*. Instituto Nacional de Estadística, Spain.
8. Jordà, Ò., Schularick, M., & Taylor, A. M. (2017/2022). Macrofinancial History and the New Business Cycle Facts (*JST Macrohistory Database Release 6*, 1870-2020). *NBER Macroeconomics Annual*, 31, 213-263.
9. Kawano, L., & Slemrod, J. (2016). How Do Corporate Tax Bases Change When Corporate Tax Rates Change? With Implications for the Tax Rate Elasticity of Corporate Tax Revenues. *International Tax and Public Finance*, 23(3), 401-433.
10. Kleven, H. J. (2014). How Can Scandinavians Tax So Much? *Journal of Economic Perspectives*, 28(4), 77-98.
11. Laffer, A. B. (2004). The Laffer Curve: Past, Present, and Future. *Heritage Foundation Backgrounder*, No. 1765.
12. Lindert, P. H. (2004). *Growing Public: Social Spending and Economic Growth Since the Eighteenth Century*. Cambridge University Press.
13. Mankiw, N. G., & Weinzierl, M. (2006). Dynamic Scoring: A Back-of-the-Envelope Guide. *Journal of Public Economics*, 90(8-9), 1415-1433.
14. Medina, L., & Schneider, F. (2018). Shadow Economies Around the World: What Did We Learn Over the Last 20 Years? *IMF Working Paper*, WP/18/17.
15. Ministerio de Hacienda (2024). *Tributación Autonómica 2024: Medidas Normativas Aprobadas por las Comunidades Autónomas en los Tributos Cedidos*. Madrid.
16. OECD (2025-2026). *Revenue Statistics (`DSD_REV_COMP_OECD@DF_RSOECD`, incl. `T_4210`/`T_4220`), Corporate Tax Statistics (`DSD_TAX_CIT@DF_CIT`, `DSD_ETR@DF_ETR_BASELINE`), Taxing Wages (`DSD_TAX_WAGES_COMP@DF_TW_COMP`), Top PIT Rates (`DSD_TAX_PIT@DF_PIT_TOP_EARN_THRESH`), Average Annual Hours Worked (`DSD_HW@DF_AVG_ANN_HRS_WKD`), and Productivity Database (`DSD_PDB@DF_PDB_LV`, `DF_PDB_GR`)*. Via DBnomics API.
17. Piketty, T., Saez, E., & Stantcheva, S. (2014). Optimal Taxation of Top Labor Incomes: A Tale of Three Elasticities. *American Economic Journal: Economic Policy*, 6(1), 230-271.
18. Prescott, E. C. (2004). Why Do Americans Work So Much More Than Europeans? *Federal Reserve Bank of Minneapolis Quarterly Review*, 28(1), 2-13.
19. Romer, C. D., & Romer, D. H. (2010). The Macroeconomic Effects of Tax Changes: Estimates Based on a New Measure of Fiscal Shocks. *American Economic Review*, 100(3), 763-801.
20. Saez, E., Slemrod, J., & Giertz, S. H. (2012). The Elasticity of Taxable Income with Respect to Marginal Tax Rates: A Critical Review. *Journal of Economic Literature*, 50(1), 3-50.
21. Tørsløv, T., Wier, L., & Zucman, G. (2023). The Missing Profits of Nations. *Review of Economic Studies*, 90(3), 1499-1534.
22. Trabandt, M., & Uhlig, H. (2011). The Laffer Curve Revisited. *Journal of Monetary Economics*, 58(4), 305-327.
23. V-Dem Institute (2024). *Varieties of Democracy (V-Dem) Dataset v14* (Rule of Law and Political Corruption Indices via OWID). University of Gothenburg.
24. World Bank (2025). *World Development Indicators (`NY.GDP.PCAP.KD`, `NE.GDI.FTOT.ZS`, `BX.KLT.DINV.WD.GD.ZS`, `SL.TLF.ACTI.ZS`, `NY.GNP.MKTP.CD`, `NY.GDP.MKTP.CD`)*. World Bank Open Data API.
