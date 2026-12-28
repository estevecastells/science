# 12 — Sound Money, Credit Cycles, and Shock Stabilization: Four-Scale Empirical Audit of Austrian & Monetarist Macroeconomics (v2.0 Peer-Review Hardened)

Open, reproducible empirical macroeconomics investigation evaluating core hypotheses of the **Austrian–Monetarist tradition** (Cantillon, Mises, Hayek, Rothbard, Friedman, Sargent–Wallace, Garrison) head-to-head against **New Keynesian, Post-Keynesian, and IMF counter-hypotheses** across **150 years**, **214 economies**, and **Argentina's 2023–2026 stabilization**.

- **Live Interactive 6-Tab Atlas:** [`https://estevecastells.github.io/science/austrian-monetary-audit/`](https://estevecastells.github.io/science/austrian-monetary-audit/)
- **Camera-Ready Preprint PDF (v2.0):** [`Austrian_Monetary_Audit_Preprint.pdf`](./Austrian_Monetary_Audit_Preprint.pdf)
- **Full Manuscript (v2.0):** [`MANUSCRIPT.md`](./MANUSCRIPT.md)
- **Cryptographic Provenance:** [`SHA256SUMS.txt`](./SHA256SUMS.txt)

## Headline Verified Findings (v2.0 — Including Two Peer-Review Retractions)

| Scale | Dataset | Core Verified Result | Honest Boundary / Null / Retraction |
|---|---|---|---|
| **1. 150-Yr Monetary Regimes & ABCT** | `JST Macrohistory R6` (`18` economies, `1870–2020`, `2,718` cy) | Gold Standard median CPI `0.11%` vs. Pure Fiat `2.59%` (paired Wilcoxon `p=6.56×10⁻⁴`), Credit/GDP `33.9%` vs. `77.6%`, Debt/GDP `39.3%` vs. `52.4%`, balanced 12-country Cantillon drift `−0.16%/yr` vs. `+0.73%/yr` (`p=0.0072`). Walk-forward OOS credit-boom crisis `AUROC=0.7304` (`p_sync=0.002`) beats broad money (`0.6378`), null public debt (`0.5806, p_sync=0.327`), and population (`0.3371`). Post-1950 credit booms (`n=75`) deepen contractions `2.5×` (`5.81%` vs. `2.34%`, `p=0.011`; `r=+0.510, p=2.94×10⁻⁶`). | Gold Standard suffered `39.1%` deflation years (vs. `5.1%`), higher GDP SD (`3.69` vs. `2.59`, noting Romer 1986 caveats), and more crises (`4.81 [36/748]` vs. `2.83 [25/882]`/100cy, paired `p=0.0064`). Balanced 12-country paired Wilcoxon Cantillon `p=0.176`; full-sample war-free (`n=214`) top-Q credit bust is null (`2s p=0.15`, crisis-mediated). |
| **2. War-Free Causal Cantillon Wedge** | `JSTtrilemmaIV` (`F=64.8`, `t(17)` inference, zero war jumps) | Exogenous `−100 bps` rate cut expands credit/GDP (`+0.61 pp, p_t=0.043`), investment (`+0.45 pp`), real house prices (`+3.14%`), while real wages fall (`−0.72%`) → **`+3.78%` Cantillon wedge at 4 years (`p_t=0.0016`)**. **Pure-Fiat exclusivity:** `+5.78%` (`F=45.1, AR p=2.16×10⁻⁵`) in `1972–2020`, vs. null under Gold (`p=0.96`) and Bretton Woods (`p=0.61`). | Strict Year FE collapses first-stage `F` to `1.83–3.01` (**weak IV**, 2SLS suppressed; Anderson–Rubin reduced-form Credit `p=0.069`, Cantillon `p=0.355`, CPI `p=0.319`). |
| **3. Global Monetarism, Primary Fiscal Dominance & Armey Null** | `World Bank WDI` (`214` economies) + `IMF WEO:2025-04` (`≤2024`) + `V-Dem v14` (`174`) | Long-run Friedman neutrality (`1980–2024, n=162`): `β=0.9621, R²=0.9402`. **Primary-deficit** 2WFE selective to Low-RoL states (`+0.249, p=0.0021` vs. High-RoL `+0.047, p=0.213`; **formal interaction `p=0.034`**); sustained 3y primary deficits `≥5%` trigger `≥20%` CPI onset (`OR=2.79×, p=0.00081`). | Non-tail Friedman slopes flatten monotonically (`<20%: 0.809`, `<10%: 0.548`, `<5%: 0.191`, High-Inc QE `0.330`). **Retracted v1.0 Armey curve:** strict pre-block `t₀−1` (`n=930`) collapses to **NULL (`p=0.444` YFE; `p=0.352` 2WFE)**; Large State + Low RoL quadrant has the highest convergence-adjusted growth (`+2.74%/yr`). |
| **4. Consolidations COVID Audit & Argentina `2016–2026`** | `588` WEO episodes (`1985–2022`) + `INDEC/MECON datos.gob.ar` + `BCRA v4` (`132` mo) | Argentina CPI MoM `25.5%→1.5%` (`2026-11`), REM `226.7%→20.1%→23.5%`, `30/33` primary & `28/33` cash financial surpluses (IMIG `452.3`), real BCRA broad liabilities compressed via erosion (`100→66.2` May-24) + Pases→Treasury LEFI transfer (`→29.7` Aug-24), real private credit `74.4→199.6` (`2.0×`). Fair 3-model simulator matches Forward RANK-NKPC (`4.3%`) to Austrian (`4.2%`) shock disinflation. | **Retracted v1.0 High-Income EB advantage:** `40/144` HI EB episodes occurred in 2021 COVID reopening; Pre-COVID (`1985–2019`) flips sign to **NULL (`+8.93%` vs. `+9.31%, p=0.534`)**. Argentina experienced a **15-mo `31.3%–33.8%` YoY plateau**, `−40.0%` ITCRM appreciation from Jan-24 peak (`132.8→79.7, p=2.39×10⁻³⁴`), `2026` EMAE (`−4.4%`) / RIPTE (`−6.8%`) pullback, and `−19.2%` initial formal wage drop (`−23.9%` vs Oct-23); cash IMIG excludes Treasury `LECAP/LEFI` accrual. |

## Reproducing End-to-End

```bash
python3 scripts/01_harvest_public_macro_data.py
python3 scripts/02_jst_austrian_cycle_cantillon.py
python3 scripts/03_global_monetary_fiscal_statesize.py
python3 scripts/04_shock_therapy_and_argentina_forensics.py
python3 scripts/05_austrian_vs_nk_structural_simulator.py
python3 scripts/06_generate_figures.py
python3 scripts/07_build_paper_pdf.py
python3 scripts/08_export_webapp_data.py
pytest -v tests/test_austrian_monetary_audit.py
```

## License & Scope

MIT License. Open research and educational software only—never investment, financial, or policy advice.
