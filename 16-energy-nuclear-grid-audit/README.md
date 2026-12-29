# 16 · Nuclear Baseload, Intermittent Renewables & Industrial Grid Costs (v2.0)

**Interactive Web Atlas:** [https://estevecastells.github.io/science/energy-nuclear-grid-audit/](https://estevecastells.github.io/science/energy-nuclear-grid-audit/)  
**Preprint PDF:** [`Energy_Nuclear_Grid_Audit_Preprint.pdf`](Energy_Nuclear_Grid_Audit_Preprint.pdf) · **Manuscript:** [`MANUSCRIPT.md`](MANUSCRIPT.md)  
**Scope Notice:** Empirical energy economics and power-system engineering research software for scientific and educational use only; not investment, regulatory, or engineering-procurement advice.

---

## Headline Empirical Findings (100% Real Public Data — OWID/Ember, Eurostat & Spain REE)

| Scale | Empirical Scope | Key Finding (v2.0 Peer-Review Hardened) |
| :--- | :--- | :--- |
| **Scale 1 — Europe-32 & Global-210** | `OWID/Ember` + `Eurostat nrg_pc_205/204/203`, `sts_inpr_a`, `nrg_bal_c` (`2005–2024`) | Within countries (2WFE, `n = 544`), `+1 pp` VRE (`-5.62 g/pp`) and Nuclear (`-5.38 g/pp`) cut CO₂ similarly on the margin; yet **`100%` of EU (`6/6`), `100%` of global `>=30 TWh` (`8/8`), and `16/17` global `>=10 TWh` grids `<100 gCO₂/kWh` rely on `>=50%` Nuclear + Hydro + Geothermal** (`r = -0.657, p = 0.00004`). Short-run EU bills track natural gas (`+0.92 EUR/EUR` Med `X_TAX, p = 0.030`; `+0.68` Large `BesAR, p = 0.036`). |
| **Scale 2 — Germany vs. France & Nordics** | `2005–2024` natural experiment incl. `BesAR`/`ARENH` & July 2022 `EEG` abolition | Germany retired `140.6 TWh/yr` nuclear (`986.7 TWh` constant-2010 upper bound; `818.9 TWh` demand-scaled), stayed **`8.31x` dirtier than France** (`336.4` vs. `40.5 g`), and shifted net power trade `+41.2 TWh` from `2010` (`+78.7 TWh` from `2017`). Yet France suffered a `-104.3 TWh` (`-26.1%`) 2022 corrosion outage (`+14.94 TWh` net imports), and energy-intensive output (`>=3/4` sectors, excl. 1-sector Ireland) fell symmetrically across Germany (`-15.9%`), France (`-14.7%`), and Sweden (`-16.2%`) (`cross-EU r = -0.131, p = 0.572`). |
| **Scale 3 — Spain `REE` 8,784-Hr Audit** | `apidatos.ree.es` `2014–2025` mix + `8,784` exact `2024` & Spring `2025` hourly prices | `784` hours cleared `<=0 EUR/MWh` (`247` negative; Spring `2024→2025`: `373→448`), inflicting a **`36.6%` monthly-PV-weighted solar capture discount** (`39.94` vs. `63.04 EUR/MWh`) and `2.19x` evening spikes. After the **April 28, 2025 Iberian blackout**, May–Oct 2025 CCGT gas surged **`+51.4%` YoY** (`16.63→25.16 TWh`) under REE *operación reforzada*. Retiring Spain's `52.39 TWh/yr` nuclear adds `+2.72–3.17 Bn EUR/yr` vs. social LTO (`44 EUR/MWh`; private taxed LTO `~62 EUR/MWh`). |
| **Scale 4 — 5-Arch `LFSCOE` Simulator** | Exact bit-for-bit Python↔JS (`0` diff across `30` scenario-arch runs + `9` VRE curve points) | Baseline: `LTO+NOAK+50% VRE` **`87.25 EUR/MWh`** (`35.9 g`) < `Greenfield NOAK` `95.65` < `70% VRE+Gas` `103.12` < `FOAK Nuclear` `146.24` < `95% VRE+BESS/LDES` `153.61`. Under **Cheap Gas (`18 EUR`)**, `70% VRE+Gas` (`81.57`) **wins outright**; under **2035 Solar+BESS Breakthrough (`65 EUR/kWh`) + Nuclear Overrun**, `95% VRE+LDES` (`99.22`) **beats Greenfield NOAK (`109.20`) and crushes FOAK (`237.95`) by `2.4x`**. |

---

## Reproducing the Full Pipeline

```bash
python scripts/01_harvest_energy_data.py
python scripts/02_europe_grid_prices_carbon_industry_audit.py
python scripts/03_germany_france_nordic_natural_experiment.py
python scripts/04_spain_ree_duck_curve_and_almaraz_counterfactual.py
python scripts/05_lfscoe_full_system_grid_simulator.py
python scripts/06_generate_figures.py
python scripts/07_build_paper_pdf.py
python scripts/08_export_webapp_data.py
pytest tests/test_energy_nuclear_grid_audit.py -v
```

All 33 raw official API files, processed CSV/JSON outputs, six 300-DPI figures, PDF preprint, and Web Atlas files are verified via `SHA256SUMS.txt`.
