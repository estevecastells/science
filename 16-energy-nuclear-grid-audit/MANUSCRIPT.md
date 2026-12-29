# Nuclear Baseload, Intermittent Renewables & Industrial Grid Costs: A 32-Country European, German Atomausstieg & Spanish REE Empirical Audit

**Authors:** Open Science Lab Research Collective  
**Date:** December 2026  
**Version:** v2.0 (Peer-Review Hardened — Open Science Reproducible Preprint)  
**Repository & Code:** `estevecastells/science/16-energy-nuclear-grid-audit`  
**Interactive Web Atlas:** `https://estevecastells.github.io/science/energy-nuclear-grid-audit/`  
**Scope Notice:** Empirical energy economics and power-system engineering research preprint for scientific and educational use only; not investment, regulatory, or engineering-procurement advice.

---

## Abstract

Energy policy debates routinely pit cheap standalone wind and solar levelized costs (`LCOE`) against the reliability of firm nuclear, hydroelectric, and geothermal baseload. We conduct a four-scale empirical audit across 32 European and 210 global grids (`OWID/Ember` & `Eurostat nrg_pc_205/204/203`, `sts_inpr_a`, `nrg_bal_c`, `2005-2024`), the German *Atomausstieg* vs. French and Nordic natural experiment, Spain's official grid operator `REE` (`2014-2025` generation plus `8,784` exact hourly `2024` and Spring `2025` prices), and a five-architecture Full-System `LCOE` (`LFSCOE`) simulator. Within countries (`2008-2024`, 2WFE, `n = 544`), every `+1 pp` of wind/solar (`-5.62 gCO2/kWh, p = 0.00041`) and nuclear (`-5.38 g, p < 0.00001`) cuts carbon similarly on the margin; yet in levels (`2023-2024`), `100%` of European (`6/6`), `100%` of major global (`8/8`, `>=30 TWh`), and `16/17` mid-size global (`>=10 TWh`, excluding Uruguay) grids below `100 gCO2/kWh` rely on `>=50%` Firm Low-Carbon (`Nuclear + Hydro + Geothermal`, `r = -0.657, p = 0.00004`). Within-country 2WFE (`27` countries) shows short-run bills track natural gas (`+0.92 EUR/MWh` medium `X_TAX, p = 0.030`; `+0.68` large `BesAR, p = 0.036`). Germany's nuclear exit left it `8.31x` dirtier than France (`336.4` vs. `40.5 g`) and shifted net trade `+41.2 TWh` from `2010` (`+78.7 TWh` from `2017`); yet energy-intensive output (`>=3/4` sectors, excluding 1-sector Ireland) fell across Germany (`-15.9%`), France (`-14.7%`), and Sweden (`-16.2%`) alike (`cross-EU r = -0.131, p = 0.572`). In Spain (`8,784` hrs), `784` hours cleared `<=0 EUR/MWh`, imposing a `36.6%` monthly-PV-weighted solar capture discount (`39.94 EUR/MWh`), while post-April 28, 2025 blackout *operación reforzada* boosted May-October CCGT `+51.4%` YoY. Extending existing nuclear (`87.3 EUR/MWh`) dominates baseline, whereas `70%` VRE+Gas (`81.6`) wins under cheap gas and `95%` VRE+LDES (`99.2`) beats greenfield nuclear (`109.2`) and `FOAK` overruns (`238.0`) under 2035 storage breakthroughs.

---

## 1. Introduction

Power-system decarbonization sits at the intersection of two competing engineering-economic paradigms. Renewable-first analyses emphasize that utility-scale solar photovoltaics and onshore wind exhibit the lowest standalone levelized cost of electricity (`LCOE`) in modern history, while first-of-a-kind (`FOAK`) Western nuclear projects (Olkiluoto 3, Flamanville 3, Hinkley Point C, Vogtle 3-4) suffered multi-year delays and capital cost overruns exceeding `10,000 EUR/kW` (Lazard, 2024; Jacobson et al., 2017). Conversely, power-systems economists emphasize that standalone `LCOE` omits profile costs, solar self-cannibalization, grid reinforcement, synchronous inertia, backup capacity, and multi-day winter *Dunkelflaute* storage—costs that rise nonlinearly beyond `70%-80%` variable renewable energy (`VRE`) penetration, making firm low-carbon baseload (nuclear, hydro, geothermal) central to least-cost deep decarbonization (Joskow, 2011; Hirth, 2013; Sepulveda et al., 2018; Ueckerdt et al., 2013; IEA & NEA, 2020; Idel, 2022).

Evaluating both perspectives symmetrically with real public European grid data requires disentangling four empirical mechanisms:

1. **Marginal Displacement vs. Deep-Clean Floors:** Why can intermittent wind and solar cut `gCO2/kWh` sharply on the margin within countries while nearly every large grid globally below `100 gCO2/kWh` relies on `>=50%` firm Nuclear, Hydro, or Geothermal baseload—and how does `OWID/Ember` bioenergy lifecycle accounting (`230 g/kWh`) affect countries like Denmark and Uruguay?
2. **Wholesale Marginal Pricing, Policy Levies & Industrial Spillovers:** How much of Europe's price divergence stems from natural gas setting pay-as-clear wholesale prices (`X_TAX`) versus pre-2022 renewable surcharges (`EEG`), July 2022 off-bill federal subsidies (`KTF`), network fees (`Netzentgelte`), and heavy-industry exemptions (`BesAR` / `ARENH`)—and do power tariffs explain post-2019 European energy-intensive manufacturing contraction?
3. **The German Atomausstieg vs. French & Nordic Counterfactuals:** What happened to carbon intensity, medium vs. large industrial bills, and physical cross-border trade when Germany retired `140.6 TWh/yr` of nuclear, and how must that evidence be weighed against the 2022 Russian gas shock and France's `-104.3 TWh` (`-26.1%`) 2022 reactor stress-corrosion crisis?
4. **High-Frequency Market & Inertia Reality in Spain (`REE`):** What do `8,784` exact hourly `2024` (and Spring `2025`) Spanish spot prices reveal about seasonal solar capture cannibalization, post-April 28, 2025 blackout *operación reforzada* CCGT dispatch, and the social vs. taxed-operator economics of Spain's scheduled `2027-2035` nuclear closure?

---

## 2. Data and Empirical Methodology

All datasets were programmatically harvested from official public APIs with SHA-256 verification (`Module 01`, 33 cached raw files):

- **Scale 1 — 32-Country European & 210-Country Global Grid Panel (`OWID/Ember` & `Eurostat`, 2000-2025):** Combines Our World in Data / Ember / Energy Institute generation by source (including `other_renewables_share_elec_exc_biofuel` for geothermal and `biofuel_share_elec`) and lifecycle grid carbon intensity (`carbon_intensity_elec`, `gCO2/kWh`) with Eurostat semi-annual electricity and gas prices annualized in `EUR/MWh`: `nrg_pc_205` medium (`MWH500-1999`) AND large heavy-industrial (`MWH20000-69999`, capturing Germany's `BesAR` and France's `ARENH` industrial bands) across `X_TAX`, `X_VAT`, and `I_TAX`; `nrg_pc_204` household prices (`KWH2500-4999`); `nrg_pc_203` industrial gas prices (`GJ10000-99999`); `sts_inpr_a` annual calendar-adjusted industrial production (`2021 = 100`) for Total Industry (`B-D`) and energy-intensive sectors (`C17` paper, `C20` chemicals, `C23` non-metallic minerals, `C24` basic metals, requiring `>=3/4` reported sectors—excluding 1-sector Ireland `C23`-only—plus strict `4/4` sensitivity); and `nrg_bal_c` physical electricity trade (`GWh`). Cross-sectional regressions use finite-sample HC3 Student-t (`use_t=True`); panel models (`2008-2024`) use two-way Country + Year fixed effects (2WFE) with country-clustered standard errors (`use_correction=True`, `df = G - 1`), explicitly reporting `n_countries` and dropped states.
- **Scale 2 — Germany vs. France, Sweden, Finland, Spain & Denmark (`2005-2024`):** Compares carbon intensity, medium and large (`BesAR`/`ARENH`) industrial prices, household tariffs, pre-Fukushima (`2010->2024`) and peak-to-trough (`2017->2024`) trade shifts, constant-2010 vs. demand-scaled forgone nuclear output, July 2022 German `EEG` abolition, and France's `-104.3 TWh` (`-26.1%`) 2022 corrosion outage.
- **Scale 3 — Spain Official `REE` Generation & Exact Hourly Spot Audit (`apidatos.ree.es`, 2014-2025):** Pulls 12 annual JSONs of monthly generation (`2014-2025`, explicitly capturing `4.13 TWh` of `Thermal solar` CSP) plus 14 monthly high-frequency price files bucketed by exact UTC hour to preserve all **`8,784` exact leap-year `2024` hours** (avoiding October DST collapse) and collapse 2025's 15-minute spot ticks to hourly means. Computes monthly-PV-weighted clear-sky solar capture prices, audits the post-April 28, 2025 blackout *operación reforzada* CCGT surge, and evaluates Almaraz (`15.31 TWh/yr`) and full-fleet (`52.39 TWh/yr`) marginal replacement distinguishing social engineering cost (`44 EUR/MWh`) from private taxed operator cost (`~62 EUR/MWh`).
- **Scale 4 — Five-Architecture De-Rigged Full-System `LCOE` (`LFSCOE`) Simulator:** Engineering-economic model comparing five architectures—including **Greenfield `NOAK` Nuclear + 50% VRE (`0%` LTO)** for non-nuclear and post-exit states—with exact fuel pricing (zero hidden gas blending), endogenous load-following nuclear capacity factor (`74.5%` at `50%` VRE), split **Diurnal Li-Ion BESS + Multi-Day LDES/H2** storage physics, non-double-counted residual firm capacity, and a C1-smooth `30%->98%` VRE integration curve with exact bit-for-bit Python-JS parity.

---

## 3. Empirical Results

### 3.1 Scale 1: European Grid Decarbonization, Marginal Gas Pricing & Archetype Trade-Offs

Table 1 and Figure 1 synthesize the 32-country European grid landscape (`2023-2024`) across five generation archetypes.

**Table 1.** European Electricity Grid Archetypes: Carbon Intensity, Generation Mix, Medium & Large Industrial and Household Prices, and Energy-Intensive Industry Performance (`OWID/Ember` & `Eurostat`, `2023-2024`, `>=3/4` EI Sectors).

| Grid Archetype | Countries | Mean CO2 (g/kWh) | Firm LC Nuc+Hyd+Geo (%) | Wind+Solar VRE (%) | Ind. Med X_TAX (EUR) | Ind. Med X_VAT (EUR) | Ind. Large X_VAT (EUR) | HH All-In I_TAX (EUR) | EI Ind. Chg 19-24 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hydro / Geo Baseload | 5 | 94.99 | 69.42 | 12.32 | 149.95 | 154.87 | 148.01 | 208.04 | +0.03 |
| Nuclear Core | 10 | 158.39 | 61.76 | 15.00 | 164.05 | 176.37 | 146.08 | 229.33 | -10.06 |
| High-VRE Transition | 9 | 210.36 | 10.23 | 48.59 | 174.32 | 184.99 | 146.02 | 276.71 | -2.95 |
| Mixed Grid | 3 | 280.93 | 22.00 | 26.91 | 145.82 | 160.21 | 147.30 | 207.01 | -6.46 |
| Fossil-Heavy | 5 | 485.32 | 9.03 | 19.45 | 148.88 | 189.64 | 163.12 | 216.61 | +8.76 |

*Note:* `Nuclear Core` unweighted CO2 (`158.39 g`) is elevated by coal-co-firing Central/Eastern nuclear states (`CZE 428 g`, `BGR 309 g`); `Fossil-Heavy` includes non-EU Turkey (`TUR`, `HH 62.8 EUR`, `EI +22.3%`)—excluding `TUR` (`n = 4`), `Fossil-Heavy` averages `HH I_TAX = 255.06 EUR/MWh` and `EI Chg = +2.01%`. `GBR` and `CHE` lack `2023-24` Eurostat prices.

Three empirical findings reconcile competing claims on renewables and firm baseload:

1. **Marginal Carbon Displacement vs. The Empirical Firm Low-Carbon Floor (`Figure 1A-B`):** Within countries over `2008-2024` (2WFE, `n = 544`, `32` economies, `R2 = 0.981`), every `+1 pp` gain in VRE cuts grid carbon by `-5.62 gCO2/kWh` (`t = -3.96, p = 0.00041`), statistically indistinguishable from nuclear (`-5.38 g, t = -7.62, p < 0.00001`) and hydro (`-4.85 g, t = -5.95, p < 0.00001`), and fully robust to controlling explicitly for bioenergy (`VRE -5.81, Nuclear -5.38, Hydro -4.83`, pure fossil omitted baseline). Conditional on Firm Low-Carbon share, VRE strongly predicts lower carbon in the `2023-2024` cross-section as well (`t = -8.02, p < 0.00001`). **Yet in absolute levels, Firm Low-Carbon (`Nuclear + Hydro + Geothermal`) dominates (`r = -0.657, p = 0.00004` vs. raw VRE `r = -0.014, p = 0.939`), and `100%` of European (`6/6`: `ISL 28g` with `29.0%` geothermal, `NOR 30g`, `CHE 35g`, `SWE 37g`, `FRA 47g`, `FIN 74g`) AND major global (`8/8`, `>=30 TWh`—5 overlapping European states plus `Paraguay`, `Venezuela`, and `New Zealand` with `19.2%` geothermal) grids below `100 gCO2/kWh` rely on `>=50%` Firm Low-Carbon baseload.** Lowering the global size cutoff to `>=10 TWh` preserves **`16/17` (`94.1%`)** (including Kenya at `68.3%` hydro+geothermal), with the sole exception being **Uruguay** (`13.1 TWh`, `91.3 g`, pairing `30.6%` hydro + `23.2%` dispatchable pulp-mill bioenergy + `41.9%` wind/solar). Critically, `OWID/Ember` assigns IPCC's `230 gCO2/kWh` lifecycle factor to bioenergy: in `2024`, Denmark (`69.0%` VRE, `20.1%` bioenergy, only `10.8%` fossil) scored `131.8 g` lifecycle, of which `~46.3 g` reflects bioenergy and only `~85.5 g` non-bioenergy—enabled by Nordic hydro cables and dispatchable CHP biomass.
2. **Short-Run European Electricity Prices Track Marginal Natural Gas Across Both Industrial Bands (`Figure 1C`):** Within-country 2WFE (`2008-2024`, `n = 27` economies; `CHE, CYP, ISL, MLT, NOR` lack Eurostat gas/power series) shows industrial natural gas (`nrg_pc_203`) is the primary short-run predictor of medium industrial `X_TAX` (`+0.92 EUR/MWh` per `+1 EUR/MWh_th` gas, `t = +2.30, p = 0.030`, `n_obs = 448`), large heavy-industrial `X_TAX` (`+0.68, t = +2.21, p = 0.036`, `n_obs = 449`), and household `I_TAX` (`+0.94, t = +2.24, p = 0.034`, `n_obs = 450`). On levy-inclusive `X_VAT`, gas pass-through is positive but borderline (`+0.73, p = 0.066` medium; `+0.59, p = 0.055` large) partly because `12` country-years in `2021-2024` recorded negative crisis-rebate wedges (`X_VAT < X_TAX`, down to `-116.15 EUR/MWh` in Bulgaria). Across archetypes, `High-VRE Transition` grids carry the highest average household all-in tariffs (`276.71 EUR/MWh` vs. `208.04` Hydro/Geo and `229.33` Nuclear Core), whereas large heavy-industrial `X_VAT` converges near `~146-148 EUR/MWh` across clean archetypes via targeted industrial exemptions.
3. **Robust Cross-EU Null on Industrial Power Prices vs. Energy-Intensive Contraction (`Figure 3B`):** Requiring `>=3/4` reported NACE sectors (excluding 1-sector Ireland, which reports only `C23` minerals) and retaining hydro-rich Norway yields `n = 21` European economies where `2022-2024` medium power prices show a clean null against `2019-2024` EI contraction (`Pearson r = -0.131, p = 0.572; Spearman rho = -0.234, p = 0.308`), confirmed across every robustness check: excluding Turkey (`r = -0.007, p = 0.977`), using Large `BesAR` tariffs (`r = -0.015, p = 0.950`), restricting to strictly complete `4/4` sectors (`n = 19, r = -0.291, p = 0.227; rho = -0.368, p = 0.121`), and testing gas prices (`r = -0.050, p = 0.834`).

![Figure 1](figures/fig1_europe_carbon_and_price_decomposition.png)

**Figure 1.** European grid decarbonization and price decomposition (`32` economies, `2023-2024`). Panel A documents the `6/6` European, `8/8` global (`>=30 TWh`), and `16/17` (`>=10 TWh`) Firm Low-Carbon (`Nuclear+Hydro+Geo`) threshold for `<100 gCO2/kWh`. Panel B reconciles VRE's strong marginal displacement (`-5.62 g/pp`) with its firming floor. Panel C compares `X_TAX`, `X_VAT`, and `I_TAX` bills across archetypes.

---

### 3.2 Scale 2: The German *Atomausstieg* vs. France, Sweden & Denmark

Table 2 and Figures 2-3 compare nine European power systems across `2010`, `2019`, and `2024`, incorporating BOTH medium (`MWH500-1999`) and heavy-industry (`MWH20000-69999`, `BesAR`/`ARENH`) tariff tiers and both `2010` and `2017` trade baselines.

**Table 2.** Nine-Country European Energy Natural Experiment Scorecard (`OWID/Ember` & `Eurostat`, `2010-2024`; Negative Net Imports = Net Exporter).

| Country | Nuc 2010 (%) | Nuc 2024 (%) | VRE 2024 (%) | CO2 2024 (g/kWh) | Med X_VAT 2019 (EUR) | Med X_VAT 2024 (EUR) | Large X_VAT 2024 (EUR) | HH I_TAX 2024 (EUR) | Net Imp. 2010 (TWh) | Net Imp. 2017 (TWh) | Net Imp. 2024 (TWh) | EI Chg 19-24 (%) | Tot Ind. 19-24 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Germany | 22.52 | 0.00 | 43.49 | 336.38 | 158.25 | 234.35 | 169.85 | 394.70 | -14.96 | -52.46 | +26.27 | -15.89 | -11.70 |
| France | 76.20 | 67.72 | 12.51 | 40.48 | 98.70 | 179.35 | 110.10 | 288.65 | -30.71 | -40.13 | -89.98 | -14.72 | -4.41 |
| Sweden | 38.96 | 29.43 | 25.91 | 34.91 | 73.30 | 89.75 | 66.15 | 239.25 | +2.08 | -18.99 | -33.44 | -16.24 | +3.68 |
| Finland | 28.27 | 39.49 | 25.95 | 66.63 | 71.50 | 82.80 | 64.30 | 240.40 | +10.50 | +20.43 | +3.18 | -5.06 | +1.41 |
| Spain | 20.82 | 19.41 | 42.89 | 146.22 | 112.60 | 139.85 | 107.35 | 242.20 | -8.33 | +9.17 | -10.23 | -5.37 | -1.36 |
| Denmark | 0.00 | 0.00 | 69.00 | 131.77 | 69.40 | 116.95 | 112.80 | 373.55 | -1.14 | +4.56 | +3.71 | -3.74 | +37.11 |
| Norway | 0.00 | 0.00 | 9.63 | 29.66 | 79.40 | 78.00 | 59.00 | 194.75 | +7.55 | -15.16 | -18.44 | -9.25 | +13.46 |
| Poland | 0.00 | 0.00 | 25.30 | 608.18 | 91.55 | 209.15 | 168.00 | 228.35 | -1.35 | +2.29 | +1.97 | +13.60 | +23.87 |
| Italy | 0.00 | 0.00 | 21.76 | 281.40 | 163.15 | 218.20 | 162.40 | 319.25 | +44.16 | +37.76 | +51.00 | -9.58 | -6.16 |

Four balanced findings cut cleanly through one-sided narratives:

1. **Carbon Opportunity Cost & Cross-Border Trade Shift (`Figure 2A, 2C`):** Between `2010` and `2024`, Germany retired `140.56 TWh/yr` of zero-carbon nuclear power while lifting VRE from `8.09%` to `43.49%`. Against an upper-bound constant-2010 baseline, cumulative forgone nuclear output totals `986.7 TWh` (`394.7-641.4 Mt` direct stack CO2 under 100% gas vs. 50/50 coal-gas displacement); scaling conservatively to Germany's falling electricity demand (`22.52%` of annual demand) still implies `818.9 TWh` (`327.6-532.3 Mt`, subject to EU ETS cap-and-trade waterbed interactions). In `2024`, Germany remained **`8.31x` dirtier than France (`336.4` vs. `40.5 gCO2/kWh`) and `9.64x` dirtier than Sweden (`34.9 g`)**, while physical power trade shifted **`+41.22 TWh`** from the pre-Fukushima `2010` baseline (`-14.96 -> +26.27 TWh`) and **`+78.73 TWh`** from its `2017` export peak (`-52.46 -> +26.27 TWh`), leaning on record French exports (`-89.98 TWh`) and Nordic hydro/nuclear (`SWE -33.44, NOR -18.44 TWh`).
2. **Pre-Crisis Policy Levies, `BesAR` Exemptions & July 2022 `EEG` Abolition (`Figure 2B`):** Before the 2022 gas shock (`2010->2019`), Germany's medium-industry price excluding levies (`X_TAX`) fell `-24.85 EUR/MWh` vs. France due to renewable merit-order suppression, yet actual bills including the `EEG` surcharge (`X_VAT`) surged **`+18.75 EUR/MWh` above France** (`+43.60 EUR` levy wedge). Crucially, Germany's `BesAR` exemptions shielded heavy energy-intensive buyers (`MWH20000-69999`), cutting the `2010->2019` large-industry DiD down to **`+4.55 EUR/MWh`**. After Germany **abolished the `EEG` surcharge on bills in July 2022** (shifting `~18-20 Bn EUR/yr` of renewable subsidies off-bill onto the federal *Klima- und Transformationsfonds* budget), medium levies dropped from `89.90 EUR/MWh` (`2021`) to `35.05 EUR/MWh` (`2024`), yet `X_TAX` surged from `93.75` to `199.30 EUR/MWh` due to gas-linked wholesale hedges and rising grid fees (`Netzentgelte`). By `2024`, Germany's large-industry DiD (`2010->2024` vs. France) jumped to **`+32.80 EUR/MWh`** (`169.85` vs. France `110.10`, Spain `107.35`, Sweden `66.15`—while off-bill taxpayer subsidies further understate true system cost).
3. **Dual Confound Audit — France's `-104.3 TWh` 2022 Crisis & Sectoral Composition of European Deindustrialization (`Figure 2C, Figure 3`):** Two major countervailing facts block simplistic nuclear-only explanations: (i) in `2022`, correlated stress-corrosion cracks slashed French nuclear output by **`-104.28 TWh` (`-26.1%`, `399.01 -> 294.73 TWh`; share `70.56% -> 62.92%`)**, swinging France by `+72.61 TWh` into a `+14.94 TWh` net importer at the peak of the gas crisis—and `ARENH` cap exhaustion (`42 EUR/MWh` capped at `100 TWh/yr`) forced retailers for medium industry to hedge at crisis prices (`Med X_VAT 179.35 EUR/MWh` in `2024` vs. `Large X_VAT 110.10` and EDF's `~60.7 EUR/MWh` fleet accounting cost); and (ii) while Germany's total industrial production fell `-11.70%` (`2019->2024`) vs. France (`-4.41%`) and Sweden (`+3.68%`), energy-intensive indices (`>=3/4` sectors) contracted `~15%` across Germany (`-15.89%`), France (`-14.72%`), and low-cost Sweden (`-16.24%`). Sectorally, Sweden lacks Eurostat `C20` chemicals data (its drop reflects construction minerals `C23 -25.15%` and metals `C24 -16.86%`), whereas in actual `C20` chemicals—exposed to both natural gas feedstock and energy costs—Germany fell `-15.36%` vs. France `-8.74%`.

![Figure 2](figures/fig2_germany_france_nordic_experiment.png)

**Figure 2.** Germany *Atomausstieg* vs. France, Sweden, Spain, and Denmark (`2005-2024`). Panel A tracks grid carbon intensity. Panel B contrasts industrial `X_VAT` bills and both medium and large (`BesAR`) DiDs. Panel C documents Germany's trade shift and France's exact `+14.94 TWh` (`-26.1%` nuclear) 2022 outage vs. `-90.0 TWh` 2024 export rebound.

![Figure 3](figures/fig3_deindustrialization_confound_audit.png)

**Figure 3.** Deindustrialization confound audit (`Eurostat sts_inpr_a`, `2015-2024`, `>=3/4` EI sectors). Panel A shows unclipped trajectories across five peers. Panel B documents the cross-EU null (`n = 21` incl. Norway, excl. 1-sector Ireland; `r = -0.131, p = 0.572`). Panel C contrasts Total Industry (`B-D`) against Energy-Intensive sectors.

---

### 3.3 Scale 3: Spain's Official `REE` 8,784-Hour Duck Curve, Post-Blackout Gas Surge & Closure Audit

Table 3 and Figure 4 analyze official Spanish grid data (`apidatos.ree.es`, `2014-2025`), offering Europe's clearest live test of rapid solar expansion paired with an existing `~20%` nuclear fleet (`19.96%` of REE net generation in `2024`; `19.41%` of OWID gross generation).

1. **Solar Expansion, `36.6%` Seasonal Cannibalization & `PVPC` Market Design (`Figure 4A-B`):** From `2014` to `2025`, Spain phased out coal (`43.25 -> 1.41 TWh`), expanded Solar PV `6.2x` (`8.21 -> 50.73 TWh`) alongside `3.68-4.13 TWh` of molten-salt `Thermal solar` CSP, and kept nuclear steady (`52.39 TWh` in `2024`, `51.85 TWh` in `2025`). Across all **`8,784` exact leap-year hourly observations in `2024`**, annual baseload spot averaged `63.04 EUR/MWh`, yet the monthly-PV-weighted clear-sky solar capture proxy fell to **`39.94 EUR/MWh`**—a **`36.6%` cannibalization discount (`capture ratio = 0.634`; flat-month sensitivity `44.58 EUR/MWh`, `29.3%`)**. Midday spot (`11:00-16:00`, `40.21 EUR/MWh`) sat **`2.19x` below evening peaks (`19:00-22:00`, `88.07 EUR/MWh`)**, while **`784` hours (`8.93%` of the year) cleared `<=0 EUR/MWh`** (`247` strictly negative). Comparing exact hourly Spring (`April-May`) periods from `2024` to `2025`, zero/negative hours grew `+20.1%` (`373 -> 448`), pushing the mean `15:00` hour strictly negative (**`-2.51 EUR/MWh`**; `11:00-16:00` mean `-1.52 EUR/MWh`). Simultaneously, Spain's regulated retail `PVPC` averaged **`127.79 EUR/MWh`** (`+64.74 EUR/MWh` above spot)—reflecting **RD 446/2023** (`25%` OMIP futures blending in `2024`, `40%` in `2025`), 3-period time-of-use network tolls (`peajes`/`cargos`), and rising REE ancillary/constraint charges (note also that Spain's *Excepción Ibérica* gas cap cushioned `2022-2023` bills before expiring).
2. **The April 28, 2025 Iberian Blackout & REE *Operación Reforzada* CCGT Surge (`Figure 4A`):** Spain's official REE monthly series reveals a dramatic structural break immediately following the **April 28, 2025 Iberian blackout**. Whereas Jan-Apr 2025 CCGT gas rose moderately (`+17.0%` YoY, `9.82 -> 11.49 TWh`), **May-October 2025 CCGT generation surged `+51.4%` YoY (`16.63 -> 25.16 TWh`, `+8.54 TWh`; `+63.4%` May, `+114.2%` June, `+82.1%` October)**, lifting full-year CCGT `+27.9%` (`35.76 -> 45.73 TWh`), while April 29-30 midday `PVPC` spiked to `159.52 EUR/MWh` despite `-1.90 EUR/MWh` spot—reflecting REE's post-blackout *operación reforzada* constraining synchronous gas turbines online out-of-merit for inertia and dynamic voltage stability.
3. **Almaraz (`2027-2028`) & Full Fleet (`2027-2035`) Marginal Closure Audit (`Table 3`, `Figure 4C`):** Extending Spain's `7.12 GW` (`52.39 TWh/yr`) nuclear fleet carries an engineering resource cost of `~44.0 EUR/MWh` (`2.31 Bn EUR/yr`, including Spain's July 2024 `+30%` `ENRESA` waste fee of `10.36 EUR/MWh` plus LTO capex), whereas non-resource fiscal/ecotaxes (`7%` IVPEE, Law 15/2012 waste taxes, regional *ecotasas*) push **private taxed operator cost** to `~62.0 EUR/MWh` (`3.25 Bn EUR/yr`)—explaining the divergence between social optimality and utility P&L. Replacing `52.39 TWh/yr` on Spain's existing grid (`Gas = 40 EUR/MWh_th`, `ETS = 70 EUR/t`) via existing CCGTs adds **`+19.38 Mt CO2/yr`**, `+9.03 bcm/yr` LNG, and **`+3.17 Bn EUR/yr`** above social LTO (`+0.93 Bn/yr` for Almaraz); marginal `90%` VRE + `8-hr` BESS + `10%` CCGT (`96.0 EUR/MWh`, cheaper than standalone greenfield `95%` VRE because Spain already owns `~26 GW` CCGT, hydro, and interconnectors) still adds **`+2.72 Bn EUR/yr`** above social LTO plus `~37.72 Bn EUR` upfront capital.

**Table 3.** Marginal Replacement Counterfactual for Almaraz (`2027-2028`) & Full Spanish Nuclear Fleet (`2027-2035`, `Gas = 40 EUR/MWh_th`, `ETS = 70 EUR/t`, Anchored to Official REE `2024` Nuclear Output `52.39 TWh`).

| Closure Scope | Replacement Pathway | Replaced (TWh/yr) | Gas Share (%) | Add. CO2 (Mt/yr) | Add. Gas (bcm/yr) | Implied Firm Cost (EUR/MWh) | Annual Cost (Bn EUR/yr) | Delta vs. Social LTO (Bn/yr) | Est. Upfront Capex (Bn EUR) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Almaraz I+II (2027-28) | Baseline: LTO Extension (Social Resource Cost) | 15.31 | 0 | 0.00 | 0.00 | 44.0 | 0.67 | 0.00 | 0.92 |
| Almaraz I+II (2027-28) | Sensitivity: LTO (Private Taxed incl. Ecotaxes) | 15.31 | 0 | 0.00 | 0.00 | 62.0 | 0.95 | +0.28 | 0.92 |
| Almaraz I+II (2027-28) | Path A: 100% CCGT Gas (Existing Fleet) | 15.31 | 100 | 5.66 | 2.64 | 104.6 | 1.60 | +0.93 | 0.00 |
| Almaraz I+II (2027-28) | Path B: 55% VRE + 45% CCGT Transitional | 15.31 | 45 | 2.55 | 1.19 | 84.5 | 1.29 | +0.62 | 4.90 |
| Almaraz I+II (2027-28) | Path C: 90% VRE + 8-hr BESS + 10% CCGT | 15.31 | 10 | 0.57 | 0.26 | 96.0 | 1.47 | +0.80 | 11.02 |
| Full Fleet (2027-35) | Baseline: LTO Extension (Social Resource Cost) | 52.39 | 0 | 0.00 | 0.00 | 44.0 | 2.31 | 0.00 | 3.14 |
| Full Fleet (2027-35) | Sensitivity: LTO (Private Taxed incl. Ecotaxes) | 52.39 | 0 | 0.00 | 0.00 | 62.0 | 3.25 | +0.94 | 3.14 |
| Full Fleet (2027-35) | Path A: 100% CCGT Gas (Existing Fleet) | 52.39 | 100 | 19.38 | 9.03 | 104.6 | 5.48 | +3.17 | 0.00 |
| Full Fleet (2027-35) | Path B: 55% VRE + 45% CCGT Transitional | 52.39 | 45 | 8.72 | 4.06 | 84.5 | 4.43 | +2.12 | 16.77 |
| Full Fleet (2027-35) | Path C: 90% VRE + 8-hr BESS + 10% CCGT | 52.39 | 10 | 1.94 | 0.90 | 96.0 | 5.03 | +2.72 | 37.72 |

![Figure 4](figures/fig4_spain_ree_duck_curve_and_almaraz.png)

**Figure 4.** Spain official REE grid audit (`2014-2025`). Panel A tracks coal exit, solar PV surge, steady nuclear, and the `+51.4%` May-Oct 2025 post-blackout CCGT surge. Panel B shows the `8,784`-hour `2024` duck curve and Spring `2025` `-2.51 EUR/MWh` trough at `15:00`. Panel C compares social vs. taxed LTO against marginal replacement pathways.

---

### 3.4 Scale 4: Five-Architecture De-Rigged Full-System `LFSCOE` Simulator

Tables 4-5 and Figure 5 compare five grid architectures—explicitly adding **Greenfield `NOAK` Nuclear + 50% VRE (`0%` LTO)** for non-nuclear and post-exit states—under exact fuel pricing, endogenous nuclear load-following (`74.5%` CF at `50%` VRE, matching France's `70.7%-74.2%`), split Diurnal Li-Ion BESS + Multi-Day LDES/H2 storage, and non-double-counted residual firm capacity.

**Table 4.** Empirical Baseline Decomposition of Standalone LCOE vs. Full-System `LFSCOE` (`EUR/MWh`, `Gas = 40 EUR/MWh_th`, `ETS = 70 EUR/t`, `BESS = 220 EUR/kWh`, `WACC = 6.5%`).

| Grid Architecture | Nuc CF (%) | Standalone LCOE | Overbuild & Curtail. | Diurnal BESS + LDES | Residual Firm Cap. | Grid & Inertia | Total LFSCOE (EUR/MWh) | CO2 (g/kWh) | 25-Yr Grid Cost (Bn EUR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing LTO + Serial NOAK + 50% VRE | 74.5 | 61.69 | 1.70 | 7.21 | 2.26 | 14.40 | 87.25 | 35.9 | 589.0 |
| Greenfield NOAK Nuclear + 50% VRE (0% LTO) | 74.5 | 70.08 | 1.70 | 7.21 | 2.26 | 14.40 | 95.65 | 35.9 | 645.6 |
| 70% Wind/Solar + CCGT Gas Backup | — | 68.07 | 4.46 | 5.77 | 5.93 | 18.90 | 103.12 | 127.2 | 696.1 |
| Western FOAK New Nuclear (EPR/Hinkley) | 85.8 | 131.60 | 0.21 | 2.88 | 0.74 | 10.80 | 146.24 | 32.8 | 987.1 |
| 95% Wind/Solar + Diurnal BESS + 48h LDES | — | 49.86 | 26.20 | 46.34 | 3.31 | 27.90 | 153.61 | 45.2 | 1,036.9 |

*Note:* Component rows are rounded independently to two decimals and may differ by `0.01` from the unrounded total; existing LTO O&M (`30 EUR/MWh`, incl. `10.36` ENRESA waste fee and aging-plant maintenance) exceeds new Gen-III+ O&M (`22 EUR/MWh`).

**Table 5.** Full-System `LFSCOE` (`EUR/MWh`) Across Six Symmetric Cost, Fuel, Carbon & Financing Scenarios (Distinct Winners Highlighted in Bold).

| Policy / Technology Scenario | LTO+NOAK+50% VRE | Greenfield NOAK+VRE | 70% VRE + Gas | 95% VRE + BESS/LDES | FOAK New Nuclear |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Empirical Baseline (Gas 40, ETS 70, BESS 220) | **87.25** | 95.65 | 103.12 | 153.61 | 146.24 |
| 2022-Style LNG / Gas Crisis (Gas 95, ETS 85) | **92.53** | 100.93 | 134.79 | 158.89 | 151.51 |
| Cheap Gas + Low CO2 (Gas 18, ETS 15, NOAK 6200) | 84.88 | 95.79 | **81.57** | 144.71 | 160.06 |
| 2035 Solar+BESS Breakthrough (65, 600) + Nuc Overrun (8800) | **88.33** | 109.20 | 90.49 | 99.22 | 237.95 |
| Deep Decarbonization Carbon Price (ETS 160 EUR/t) | **86.31** | 94.71 | 110.72 | 144.79 | 146.84 |
| High Interest Rates / Capital Crunch (WACC 9.5%) | **105.40** | 120.04 | 115.77 | 183.58 | 215.07 |

Three balanced engineering-economic results define the policy frontier:

1. **The Integration Premium Inverts Standalone LCOE Rankings (`Table 4`, `Figure 5A-B`):** `95% VRE + BESS/LDES` has the lowest standalone generation LCOE (`49.86 EUR/MWh`), yet incurs **`+103.75 EUR/MWh`** of overbuild (`26.20`), diurnal BESS + `48-hr` LDES (`46.34`), residual firm capacity (`3.31`), and grid/inertia reinforcement (`27.90`)—reaching `153.61 EUR/MWh` (`163.46` at `98%` VRE on the unified C1-smooth curve). Even after penalizing hybrid nuclear capacity factor to `74.5%` for load-following, `LTO + Serial NOAK + 50% VRE` delivers `35.9 gCO2/kWh` at **`87.25 EUR/MWh`** (`95.65` for greenfield `0%` LTO).
2. **Genuinely Different Architectures Win Different Economic Regimes (`Table 5`, `Figure 5C`):** Removing all artificial anchor distortions exposes genuine regime switches: (i) under **Cheap Gas + Low CO2 (`Gas 18, ETS 15`)**, **`70% VRE + Gas` (`81.57 EUR/MWh`) beats every nuclear architecture—including existing LTO (`84.88`)**; (ii) under **High WACC (`9.5%`)**, `70% VRE + Gas` (`115.77`) beats greenfield nuclear (`120.04`); and (iii) under **2035 Solar+BESS Breakthrough (`BESS 65, VRE 600`) + Nuclear Overrun (`NOAK 8800`)**, **`95% VRE + BESS/LDES` drops to `99.22 EUR/MWh`—beating Greenfield `NOAK` Nuclear (`109.20`) by `-10.0 EUR/MWh` and outperforming Western `FOAK` nuclear (`237.95`) by `2.4x`** on the `<50 g` clean frontier.
3. **Existing-Fleet LTO Is Europe's Highest-Value Hedge:** For countries that already own safe, paid-off nuclear plants (Spain, France, Sweden, Finland, Belgium), extending `LTO` alongside `50%` wind/solar (`87.3-92.5 EUR/MWh`) hedges BOTH LNG shocks and nuclear construction-overrun risk simultaneously; for post-exit or non-nuclear countries (`0%` LTO), the optimal clean choice hinges critically on whether Europe can deliver serial `NOAK` reactors (`<=6,000 EUR/kW`, `6-yr` build) or whether cheap LDES outpaces Western nuclear execution.

![Figure 5](figures/fig5_lfscoe_full_system_simulator.png)

**Figure 5.** Five-architecture Standalone LCOE vs. Full-System `LFSCOE` simulator (v2.0). Panel A decomposes integration premiums with load-following nuclear CF and Diurnal BESS + LDES. Panel B maps the C1-smooth VRE wall (`30%-98%`). Panel C shows distinct winners across all six symmetric stress scenarios.

---

## 4. Discussion, Synthesis & Methodological Limitations

### 4.1 Four-Scale Synthesis: Policy Neutrality Across Both Paradigms

Figure 6 synthesizes all four scales, clarifying exactly where each paradigm succeeds and where it breaks down:

- **Why Firm Low-Carbon Baseload Remains Vital:** `100%` of European (`6/6`), `100%` of global `>=30 TWh` (`8/8`), and `16/17` global `>=10 TWh` grids `<100 gCO2/kWh` rely on `>=50%` Nuclear, Hydro, or Geothermal; Germany's exit left it `8.31x` dirtier than France with a `+41.2 TWh` (`2010->2024`) trade shift and `~18-20 Bn EUR/yr` of off-bill federal `EEG` subsidies; Spain's `8,784`-hour market exposes `784` zero/negative hours (`36.6%` seasonal solar capture discount) plus a `+51.4%` May-Oct 2025 post-blackout CCGT surge for synchronous inertia and voltage control; and extending paid-off nuclear (`LTO`) paired with renewables saves `+2.72-3.17 Bn EUR/yr` vs. premature phase-out in Spain.
- **Why Renewable-Heavy Grids & Cost Discipline Challenge Nuclear Triumphalism:** On the margin (`2008-2024` 2WFE), VRE cuts carbon as rapidly per percentage point as nuclear (`-5.62` vs. `-5.38 g/pp`); short-run European bills track natural gas across both medium (`p = 0.030`) and large (`p = 0.036`) bands; post-2019 energy-intensive contraction hit Germany, France, and Sweden symmetrically (`cross-EU r = -0.131, p = 0.572`; `BesAR r = -0.015`); aging fleets carry correlated outage risk (`France 2022 -104.3 TWh`); and for non-nuclear states facing Western `FOAK` overruns (`146-238 EUR/MWh`), 2035 Solar+BESS/LDES breakthroughs (`99.2 EUR/MWh`) beat greenfield nuclear (`109.2`) outright.

![Figure 6](figures/fig6_four_scale_energy_synthesis.png)

**Figure 6.** Grand four-scale empirical synthesis (v2.0): 32-country econometric scorecard (incl. Large `BesAR` 2WFE), five European grid models in `2024`, Spain's monthly zero-price flood vs. evening spikes, and the five-architecture `LFSCOE` vs. carbon frontier.

### 4.2 Methodological Limitations & Caveats

1. **Aggregate Annual Lifecycle Carbon vs. Hourly Dispatch & Bioenergy Accounting:** Scale 1 relies on `OWID/Ember` annual lifecycle intensity (`230 g/kWh` for bioenergy, materially raising Denmark and Uruguay relative to direct fossil Scope-1); Scale 3 closes the intraday gap via `8,784` exact Spanish hourly prices, while hourly solar PV output is approximated via a monthly-PV-weighted clear-sky profile (which captures seasonal covariance but not cloudy-day intraday swings).
2. **Interconnection Externalities & Cross-Border Pooling:** Interconnected small grids (Denmark `69%` VRE) balance surpluses against Norwegian/Swedish hydro reservoirs—an externality that reduces local storage costs but cannot be replicated simultaneously across all continental Europe without HVDC buildout and firm/LDES capacity.
3. **Analytical `LFSCOE` vs. Multi-Node Chronological MILP & Latitude Effects:** Module 05 uses transparent analytical integration formulas with Southern/Central European blended VRE CF (`28%`, higher than Northern solar `~12%` and lower than North Sea offshore wind `~45%`) rather than an 8,760-hour chronological transmission-expansion solver; extreme multi-week winter weather years could raise `95%+` VRE LDES requirements further.
4. **Sovereign WACC, Regulatory Taxes & Waste Siting:** As Spain's `44` vs. `62 EUR/MWh` social-vs.-private LTO gap demonstrates, fiscal policy, regulatory stability, and spent-fuel repository siting strongly govern realized nuclear economics across jurisdictions.

### 4.3 Independent Adversarial Peer-Review Changelog (v1.0 to v2.0)

Prior to finalization, two independent fresh-context read-only reviewers (Econometrics/Code Auditor `R2A` and Power-Systems/Market-Design Auditor `R2B`) audited v1.0. Every critical and major critique was resolved in v2.0:

1. **De-Rigged Five-Architecture `LFSCOE` Simulator (`Module 05`):** Added **Greenfield `NOAK` Nuclear + 50% VRE (`0%` LTO)** for non-nuclear states; eliminated the hidden `15%` gas-price blend (allowing `70% VRE+Gas` to win `Cheap Gas` outright), inverted `fra_co2/deu_co2` CO2 rescaler, `emp_spot_ref/65` transmission fudge, >100% cannibalization double-counting, and CCGT capacity double-counting; split storage into realistic Diurnal Li-Ion BESS + Multi-Day LDES/H2; added endogenous load-following nuclear CF (`74.5%` at `50%` VRE); and unified the `30%-98%` VRE curve (`C1`-smooth, matching `95% VRE+LDES` exactly).
2. **Spain `REE` Hourly Forensics & April 28, 2025 Blackout (`Module 04`):** Fixed October DST collapse via UTC hour bucketing (`8,783 -> 8,784` exact leap-year hours); captured `4.13 TWh` of `Thermal solar` CSP; replaced flat-month weights with REE monthly-PV-weighted seasonal solar capture (`44.58 -> 39.94 EUR/MWh`, `-36.6%` discount); corrected the Spring 2025 trough hour (`14:00 -> 15:00`) and 2025 coal/nuclear decimals; added empirical audit of the post-April 28, 2025 blackout `+51.4%` May-Oct CCGT surge (*operación reforzada*); documented `RD 446/2023` `PVPC` futures blending and *Excepción Ibérica*; and distinguished social (`44`) vs. private taxed (`62 EUR/MWh`) LTO while reconciling marginal replacement (`96.0`) vs. standalone greenfield `95%` VRE (`153.6`).
3. **European Market Design, `BesAR`, `EEG` Abolition & Energy-Intensive Sample Hygiene (`Modules 01-03`):** Required `>=3/4` EI sectors (excluding 1-sector Ireland `C23`-only, retaining Norway; reporting Pearson `r`, Spearman `rho`, `4/4` complete, `BesAR`, and excl.-Turkey sensitivities); integrated Eurostat `MWH20000-69999` (`BesAR`/`ARENH`) across 2WFE and DiDs; documented Germany's July 2022 `EEG` abolition + off-bill `KTF` subsidies; added `2010->2024` trade shift (`+41.2 TWh`) and demand-scaled forgone nuclear (`818.9 TWh`); fixed France 2022 outage numbers (`-104.3 TWh`, `70.56%->62.92%`, `+14.94 TWh`) and Sweden's missing `C20` caption; included geothermal in Firm Low-Carbon (`6/6` EU, `8/8` `>=30 TWh`, `16/17` `>=10 TWh` incl. Uruguay sensitivity) and disclosed OWID's `230 g/kWh` bioenergy factor.
4. **Web Atlas Schema Crash, Visual QA & PDF Typography (`Modules 06-08`):** Fixed all 15 `web/index.html` JSON key mismatches and removed hardcoded values; eliminated clipping in Fig 3A, legend collisions in Figs 4B/5C, tick collisions in Fig 4C, and missing dual-axis legends in Figs 5B/6C; fixed nested bold-italic rendering, table caption pagination, and right-aligned numeric columns in `07_build_paper_pdf.py`.

---

## 5. Reproducibility & Open Data Provenance

All scripts (`scripts/01` through `scripts/08`), 33 raw cached official API files (`OWID`, `Eurostat`, `REE`), processed CSV/JSON tables, six 300-DPI figures, compiled PDF preprint, interactive 6-tab Web Atlas (`web/index.html`, mirrored byte-for-byte to `docs/energy-nuclear-grid-audit/`), and verification `pytest` suite (`tests/test_energy_nuclear_grid_audit.py`) reside in `16-energy-nuclear-grid-audit/` with cryptographic checksums in `SHA256SUMS.txt`.

---

## References

1. Ember & Energy Institute (2025). *Statistical Review of World Energy & Global Electricity Review* (via Our World in Data `owid-energy-data.csv`, 2000-2025).
2. Eurostat (2025-2026). *Electricity Prices for Non-Household (`nrg_pc_205`) and Household (`nrg_pc_204`) Consumers, Gas Prices (`nrg_pc_203`), Industrial Production (`sts_inpr_a`), and Energy Balances (`nrg_bal_c`)*. Statistical Office of the European Union.
3. Hirth, L. (2013). The Market Value of Variable Renewables: The Effect of Solar Wind Power Variability on Their Relative Price. *Energy Economics*, 38, 218-236.
4. Idel, R. (2022). Levelized Full System Costs of Electricity. *Energy*, 259, 124905.
5. IEA & OECD Nuclear Energy Agency (2020). *Projected Costs of Generating Electricity 2020 Edition*. International Energy Agency, Paris.
6. Jacobson, M. Z., et al. (2017). 100% Clean and Renewable Wind, Water, and Sunlight All-Sector Energy Roadmaps for 139 Countries of the World. *Joule*, 1(1), 108-121.
7. Joskow, P. L. (2011). Comparing the Costs of Intermittent and Dispatchable Electricity Generating Technologies. *American Economic Review*, 101(3), 238-241.
8. Lazard (2024). *Levelized Cost of Energy+ (LCOE+ Version 17.0)*. Lazard Financial Advisory.
9. Red Eléctrica de España (REE, 2025-2026). *Official Grid Generation Structure & Real-Time Wholesale/PVPC Market Prices API (`apidatos.ree.es`)*. Madrid.
10. Sepulveda, N. A., Jenkins, J. D., de Sisternes, F. J., & Lester, R. K. (2018). The Role of Firm Low-Carbon Electricity Resources in Deep Decarbonization of Power Generation. *Joule*, 2(11), 2403-2420.
11. Ueckerdt, F., Hirth, L., Luderer, G., & Edenhofer, O. (2013). System LCOE: What Are the Costs of Variable Renewables? *Energy*, 63, 61-75.
