#!/usr/bin/env python3
"""
Module 04 (#16 Energy, Nuclear & Grid Audit, v2.0):
Scale 3 — Spain REE (apidatos.ree.es) 12-Year Generation Shift (2014-2025),
Full-Year 2024 Hourly Spot Market Duck Curve & Seasonal Solar Cannibalization Forensics (8,784 exact hrs),
April 28, 2025 Post-Blackout REE 'Operacion Reforzada' CCGT Surge Audit,
and Quantitative Almaraz (2027-2028) / Full Spanish Nuclear Closure Counterfactual.

v2.0 Peer-Review Hardening:
  - Fixes DST collapse bug via UTC hour bucketing -> preserves ALL 8,784 exact leap-year 2024 hours
    and cleanly rolls up 2025's 15-minute spot ticks to exact hourly means.
  - Fixes `"Thermal solar"` regex -> captures 4.13 TWh (2024) / 3.68 TWh (2025) of Spanish CSP.
  - Fixes flat-month solar capture bias by weighting diurnal clear-sky profiles with REE's actual
    monthly Solar PV TWh (`39.94 EUR/MWh`, `36.6%` cannibalization discount vs flat-month `44.58`),
    labeled transparently as a monthly-PV-weighted clear-sky proxy.
  - Adds direct empirical audit of the post-April 28, 2025 Iberian blackout CCGT surge (+51.4% May-Oct YoY)
    and April 29-30 PVPC spike under REE's synchronous-inertia / voltage-control `operacion reforzada`.
  - Aligns marginal replacement gas price (`40 EUR/MWh_th`, matching Module 05) + distinguishes
    social engineering LTO cost (`44 EUR/MWh` incl. 10.36 ENRESA) vs taxed private operator cost (`~62 EUR/MWh`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "module04_spain_ree"
OUT.mkdir(parents=True, exist_ok=True)


def map_tech(name: str) -> str:
    s = str(name).lower()
    if "nuclear" in s:
        return "nuclear"
    if "photovoltaic" in s or "fotovoltaica" in s:
        return "solar_pv"
    if "thermal solar" in s or "solar thermal" in s or "térmica solar" in s or "solar térmica" in s:
        return "solar_thermal"
    if "wind" in s or "eólica" in s:
        return "wind"
    if "combined cycle" in s or "ciclo combinado" in s:
        return "ccgt_gas"
    if "hydro" in s or "hidráulica" in s:
        if "pumped" in s or "turbinación" in s:
            return "pumped_hydro"
        return "hydro"
    if "coal" in s or "carbón" in s:
        return "coal"
    if "cogeneration" in s or "cogeneración" in s:
        return "cogeneration"
    if "total" in s or "generación total" in s:
        return "total"
    return "other"


def main() -> None:
    print("=== Module 04 (#16 Energy, v2.0): Spain REE 2014-2025 Mix, 8,784-Hr Duck Curve & Post-Blackout Audit ===")
    gen = pd.read_csv(PROC / "spain_ree_monthly_generation_2014_2025.csv")
    prc = pd.read_csv(PROC / "spain_ree_hourly_prices_2024_2025.csv")

    gen["tech_grp"] = gen["technology"].map(map_tech)
    gen_sub = gen[gen["tech_grp"] != "total"].copy()
    ann = gen_sub.pivot_table(index="year", columns="tech_grp", values="mwh", aggfunc="sum", fill_value=0.0) / 1e6
    ann = ann.reset_index()
    tech_cols = [c for c in ann.columns if c != "year"]
    ann["total_twh"] = ann[tech_cols].sum(axis=1)
    for c in ["nuclear", "wind", "solar_pv", "ccgt_gas", "hydro", "coal", "cogeneration", "solar_thermal"]:
        if c not in ann.columns:
            ann[c] = 0.0
        ann[f"{c}_pct"] = 100.0 * ann[c] / ann["total_twh"]
    ann["vre_pv_wind_twh"] = ann["wind"] + ann["solar_pv"]
    ann["vre_pv_wind_pct"] = 100.0 * ann["vre_pv_wind_twh"] / ann["total_twh"]
    ann["vre_twh"] = ann["wind"] + ann["solar_pv"] + ann["solar_thermal"]
    ann["vre_pct"] = 100.0 * ann["vre_twh"] / ann["total_twh"]
    ann["disp_lc_twh"] = ann["nuclear"] + ann["hydro"]
    ann["disp_lc_pct"] = 100.0 * ann["disp_lc_twh"] / ann["total_twh"]
    ann = ann.round(3)
    ann.to_csv(OUT / "spain_ree_annual_mix_2014_2025.csv", index=False)

    # Exact UTC hour bucketing -> preserves ALL 8,784 exact leap-year 2024 hours (no Oct-27 DST collapse!)
    # and collapses 2025's 15-minute spot ticks into exact hourly averages!
    prc["ts_utc"] = pd.to_datetime(prc["datetime"], utc=True)
    prc["ts_utc_hr"] = prc["ts_utc"].dt.floor("h")
    agg_cols = [c for c in ["spot_eur_mwh", "pvpc_eur_mwh"] if c in prc.columns]
    prc_hr = prc.groupby("ts_utc_hr", as_index=False).agg(
        year=("year", "first"),
        month=("month", "first"),
        day=("day", "first"),
        hour=("hour", "first"),
        **{c: (c, "mean") for c in agg_cols},
    )
    p24 = prc_hr[prc_hr["year"] == 2024].dropna(subset=["spot_eur_mwh"]).copy()
    p25_spr = prc_hr[(prc_hr["year"] == 2025) & (prc_hr["month"].isin([4, 5]))].dropna(subset=["spot_eur_mwh"]).copy()
    p24_spr = p24[p24["month"].isin([4, 5])].copy()
    p24_aut = p24[p24["month"].isin([11, 12])].copy()

    # 24-hour duck curve profiles
    duck = pd.DataFrame({"hour": range(24)})
    duck["spot_2024_all"] = duck["hour"].map(p24.groupby("hour")["spot_eur_mwh"].mean()).round(2)
    duck["pvpc_2024_all"] = duck["hour"].map(p24.groupby("hour")["pvpc_eur_mwh"].mean()).round(2) if "pvpc_eur_mwh" in p24.columns else np.nan
    duck["spot_2024_spring_aprmay"] = duck["hour"].map(p24_spr.groupby("hour")["spot_eur_mwh"].mean()).round(2)
    duck["spot_2024_autumn_novdec"] = duck["hour"].map(p24_aut.groupby("hour")["spot_eur_mwh"].mean()).round(2)
    duck["spot_2025_spring_aprmay"] = duck["hour"].map(p25_spr.groupby("hour")["spot_eur_mwh"].mean()).round(2)
    duck.to_csv(OUT / "spain_ree_hourly_duck_curve_2024_2025.csv", index=False)

    # Monthly 2024 generation + prices (for seasonal PV weighting!)
    g24_mo = gen_sub[gen_sub["year"] == 2024].pivot_table(index="month", columns="tech_grp", values="mwh", aggfunc="sum", fill_value=0.0) / 1e6
    g24_mo["total_twh"] = g24_mo.sum(axis=1)
    for c in ["nuclear", "solar_pv", "solar_thermal", "wind", "ccgt_gas", "hydro"]:
        g24_mo[f"{c}_twh"] = g24_mo.get(c, 0.0)
    pv_mo_map = g24_mo["solar_pv_twh"].to_dict()

    # Monthly-PV-weighted clear-sky solar capture proxy (fixes flat-month +4.64 EUR/MWh bias!)
    raw_solar_w = {h: max(0.0, np.sin(np.pi * (h - 7.5) / 12.0)) ** 1.3 if 8 <= h <= 19 else 0.0 for h in range(24)}
    w_sum = sum(raw_solar_w.values())
    solar_w = {h: v / w_sum for h, v in raw_solar_w.items()}
    p24["solar_w_flat"] = p24["hour"].map(solar_w)
    # Scale each month's diurnal weights so the monthly sum equals actual REE monthly PV TWh
    mo_w_totals = p24.groupby("month")["solar_w_flat"].transform("sum")
    p24["solar_w_seasonal"] = p24["solar_w_flat"] * (p24["month"].map(pv_mo_map) / mo_w_totals)

    baseload_24 = float(p24["spot_eur_mwh"].mean())
    solar_capture_seasonal_24 = float((p24["spot_eur_mwh"] * p24["solar_w_seasonal"]).sum() / p24["solar_w_seasonal"].sum())
    capture_ratio_seasonal_24 = solar_capture_seasonal_24 / baseload_24 if baseload_24 > 0 else np.nan
    solar_capture_flat_24 = float((p24["spot_eur_mwh"] * p24["solar_w_flat"]).sum() / p24["solar_w_flat"].sum())
    capture_ratio_flat_24 = solar_capture_flat_24 / baseload_24 if baseload_24 > 0 else np.nan

    midday_24 = float(p24[p24["hour"].between(11, 16)]["spot_eur_mwh"].mean())
    evening_24 = float(p24[p24["hour"].between(19, 22)]["spot_eur_mwh"].mean())
    pvpc_24 = float(p24["pvpc_eur_mwh"].mean()) if "pvpc_eur_mwh" in p24.columns else np.nan

    hrs_le0_24 = int((p24["spot_eur_mwh"] <= 0.0).sum())
    hrs_neg_24 = int((p24["spot_eur_mwh"] < 0.0).sum())
    hrs_le5_24 = int((p24["spot_eur_mwh"] <= 5.0).sum())
    hrs_ge100_24 = int((p24["spot_eur_mwh"] >= 100.0).sum())

    spr24_le0 = int((p24_spr["spot_eur_mwh"] <= 0.0).sum())
    spr25_le0 = int((p25_spr["spot_eur_mwh"] <= 0.0).sum())
    spr24_mid = float(p24_spr[p24_spr["hour"].between(11, 16)]["spot_eur_mwh"].mean())
    spr25_mid = float(p25_spr[p25_spr["hour"].between(11, 16)]["spot_eur_mwh"].mean())
    spr25_eve = float(p25_spr[p25_spr["hour"].between(19, 22)]["spot_eur_mwh"].mean())
    min_row = duck.loc[duck["spot_2025_spring_aprmay"].idxmin()]
    spr25_min_hr = int(min_row["hour"])
    spr25_min_eur = float(min_row["spot_2025_spring_aprmay"])

    # April 28, 2025 Iberian Blackout & Post-Blackout REE "Operacion Reforzada" CCGT Surge Audit
    g25_mo = gen_sub[gen_sub["year"] == 2025].pivot_table(index="month", columns="tech_grp", values="mwh", aggfunc="sum", fill_value=0.0) / 1e6
    ccgt_24_may_oct = float(g24_mo.loc[5:10, "ccgt_gas"].sum())
    ccgt_25_may_oct = float(g25_mo.loc[5:10, "ccgt_gas"].sum())
    ccgt_24_jan_apr = float(g24_mo.loc[1:4, "ccgt_gas"].sum())
    ccgt_25_jan_apr = float(g25_mo.loc[1:4, "ccgt_gas"].sum())
    post_bo_days = p25_spr[(p25_spr["month"] == 4) & (p25_spr["day"].isin([29, 30])) & (p25_spr["hour"].between(11, 16))]
    apr29_30_pvpc_max = round(float(post_bo_days["pvpc_eur_mwh"].max()), 2) if ("pvpc_eur_mwh" in post_bo_days.columns and len(post_bo_days)) else None
    apr29_30_spot_min = round(float(post_bo_days["spot_eur_mwh"].min()), 2) if len(post_bo_days) else None

    monthly_ccgt_yoy = []
    for mo in range(1, 13):
        c24 = float(g24_mo.loc[mo, "ccgt_gas"])
        c25 = float(g25_mo.loc[mo, "ccgt_gas"])
        monthly_ccgt_yoy.append({
            "month": mo,
            "ccgt_2024_twh": round(c24, 3),
            "ccgt_2025_twh": round(c25, 3),
            "yoy_pct": round(100.0 * (c25 - c24) / c24, 1) if c24 > 0 else None,
        })

    m24_prc = p24.groupby("month", as_index=False).agg(
        spot_mean=("spot_eur_mwh", "mean"),
        spot_midday=("spot_eur_mwh", lambda s: float(p24.loc[s.index][p24.loc[s.index, "hour"].between(11, 16)]["spot_eur_mwh"].mean())),
        spot_evening=("spot_eur_mwh", lambda s: float(p24.loc[s.index][p24.loc[s.index, "hour"].between(19, 22)]["spot_eur_mwh"].mean())),
        hrs_le0=("spot_eur_mwh", lambda s: int((s <= 0.0).sum())),
    )
    m24 = m24_prc.merge(g24_mo[["total_twh", "nuclear_twh", "solar_pv_twh", "solar_thermal_twh", "wind_twh", "ccgt_gas_twh", "hydro_twh"]].reset_index(), on="month")
    m24 = m24.round(2)
    m24.to_csv(OUT / "spain_ree_2024_monthly_prices_and_mix.csv", index=False)

    # Quantitative Almaraz (2027-2028) & Full Fleet (2027-2035) Marginal Replacement Counterfactual
    # Aligned with Module 05 baseline fuel/CO2 (Gas = 40 EUR/MWh_th, ETS = 70 EUR/t);
    # distinguishes Social Engineering LTO Cost (44 EUR/MWh incl. 10.36 ENRESA) from Taxed Operator Cost (~62 EUR/MWh).
    # Marginal replacement on Spain's EXISTING grid (which already owns ~26 GW CCGT, hydro & interconnectors)
    # costs less per MWh than a standalone greenfield 95% VRE grid in Module 05.
    nuc_2024_twh = float(ann[ann["year"] == 2024]["nuclear"].iloc[0])
    almaraz_twh = round(nuc_2024_twh * (2.08 / 7.12), 2)
    ccgt_co2_t_per_mwh = 0.37
    ccgt_eff = 0.55
    gas_eur_mwh_th = 40.0
    ets_eur_t = 70.0
    # Marginal CCGT cost (existing Spanish CCGT fleet -> zero new CCGT capex, fuel + ETS + VOM + incremental FOM = 104.6 EUR/MWh)
    ccgt_marg_eur_mwh = round(gas_eur_mwh_th / ccgt_eff + ets_eur_t * ccgt_co2_t_per_mwh + 6.0, 1)
    lto_social_eur_mwh = 44.0      # Engineering resource cost: O&M/fuel ~22 + ENRESA 10.36 + LTO capex ~11.6
    lto_private_taxed_eur_mwh = 62.0  # Including ~18 EUR/MWh non-resource fiscal/ecotaxes (7% IVPEE, Law 15/2012, regional ecotasas)
    # Marginal VRE + 8h diurnal BESS + incremental grid reinforcement replacing a 20% baseload tranche on existing grid
    # (blended VRE 45 + 25% overbuild 11 + 8h BESS @220 EUR/kWh ~27 + grid/inertia reinforcement 12 = 95.0 EUR/MWh)
    vre_bess_marg_eur_mwh = 95.0
    vre_trans_marg_eur_mwh = 68.0  # Blended VRE + 15% overbuild + grid balancing (existing CCGT handles night/dunkelflaute)

    cf_rows = []
    for scope_name, twh_rep in [("Almaraz I+II Closure (2027-28)", almaraz_twh), ("Full Spain Nuclear Fleet (2027-35)", nuc_2024_twh)]:
        for path_name, gas_sh, vre_sh, unit_cost, capex_bn in [
            ("Baseline: LTO Extension (Social Resource Cost)", 0.00, 0.00, lto_social_eur_mwh, round(twh_rep * 0.06, 2)),
            ("Sensitivity: LTO (Private Taxed incl. Ecotaxes)", 0.00, 0.00, lto_private_taxed_eur_mwh, round(twh_rep * 0.06, 2)),
            ("Path A: 100% CCGT Gas Replacement (Existing Fleet)", 1.00, 0.00, ccgt_marg_eur_mwh, 0.0),
            ("Path B: 55% VRE + 45% CCGT Transitional", 0.45, 0.55, round(0.45 * ccgt_marg_eur_mwh + 0.55 * vre_trans_marg_eur_mwh, 1), round(twh_rep * 0.32, 2)),
            ("Path C: 90% VRE + 8-hr BESS + 10% CCGT (Marginal)", 0.10, 0.90, round(0.10 * ccgt_marg_eur_mwh + 0.90 * vre_bess_marg_eur_mwh, 1), round(twh_rep * 0.72, 2)),
        ]:
            gas_twh_e = twh_rep * gas_sh
            co2_mt = gas_twh_e * ccgt_co2_t_per_mwh
            gas_th_twh = gas_twh_e / ccgt_eff
            gas_bcm = gas_th_twh / 10.55
            ann_cost_bn = twh_rep * unit_cost / 1000.0
            delta_vs_lto_bn = twh_rep * (unit_cost - lto_social_eur_mwh) / 1000.0
            cf_rows.append({
                "scope": scope_name,
                "pathway": path_name,
                "twh_replaced": round(twh_rep, 2),
                "gas_share_pct": round(gas_sh * 100.0, 0),
                "add_co2_mt_yr": round(co2_mt, 2),
                "add_gas_twh_th_yr": round(gas_th_twh, 1),
                "add_gas_bcm_yr": round(gas_bcm, 2),
                "implied_lcoe_firm_eur_mwh": round(unit_cost, 1),
                "annual_system_cost_bn_eur": round(ann_cost_bn, 2),
                "annual_delta_vs_lto_bn_eur": round(delta_vs_lto_bn, 2),
                "upfront_capex_est_bn_eur": capex_bn,
            })
    pd.DataFrame(cf_rows).to_csv(OUT / "spain_nuclear_closure_counterfactual.csv", index=False)

    r14 = ann[ann["year"] == 2014].iloc[0]
    r24 = ann[ann["year"] == 2024].iloc[0]
    r25 = ann[ann["year"] == 2025].iloc[0]

    summary: dict[str, Any] = {
        "module": "04_spain_ree_duck_curve_and_almaraz_counterfactual",
        "spain_mix_shift": {
            "2014_total_twh": float(r14["total_twh"]),
            "2024_total_twh": float(r24["total_twh"]),
            "2025_total_twh": float(r25["total_twh"]),
            "nuclear_2014_twh": float(r14["nuclear"]),
            "nuclear_2024_twh": float(r24["nuclear"]),
            "nuclear_2024_pct": float(r24["nuclear_pct"]),
            "nuclear_2025_twh": float(r25["nuclear"]),
            "nuclear_2025_pct": float(r25["nuclear_pct"]),
            "solar_pv_2014_twh": float(r14["solar_pv"]),
            "solar_pv_2024_twh": float(r24["solar_pv"]),
            "solar_pv_2024_pct": float(r24["solar_pv_pct"]),
            "solar_pv_2025_twh": float(r25["solar_pv"]),
            "solar_pv_2025_pct": float(r25["solar_pv_pct"]),
            "solar_thermal_2024_twh": float(r24["solar_thermal"]),
            "solar_thermal_2025_twh": float(r25["solar_thermal"]),
            "wind_2024_twh": float(r24["wind"]),
            "wind_2024_pct": float(r24["wind_pct"]),
            "coal_2014_twh": float(r14["coal"]),
            "coal_2024_twh": float(r24["coal"]),
            "coal_2025_twh": float(r25["coal"]),
            "ccgt_gas_2024_twh": float(r24["ccgt_gas"]),
            "ccgt_gas_2025_twh": float(r25["ccgt_gas"]),
        },
        "hourly_2024_duck_curve": {
            "n_hours_2024": int(len(p24)),
            "baseload_spot_2024_eur_mwh": round(baseload_24, 2),
            "pvpc_2024_eur_mwh": round(pvpc_24, 2) if np.isfinite(pvpc_24) else None,
            "pvpc_minus_spot_spread_eur_mwh": round(pvpc_24 - baseload_24, 2) if np.isfinite(pvpc_24) else None,
            "solar_capture_price_2024_eur_mwh": round(solar_capture_seasonal_24, 2),
            "solar_capture_ratio_2024": round(capture_ratio_seasonal_24, 3),
            "solar_cannibalization_discount_pct": round((1.0 - capture_ratio_seasonal_24) * 100.0, 1),
            "solar_capture_flat_month_sensitivity_eur_mwh": round(solar_capture_flat_24, 2),
            "solar_capture_flat_month_ratio": round(capture_ratio_flat_24, 3),
            "midday_11_16_spot_2024": round(midday_24, 2),
            "evening_19_22_spot_2024": round(evening_24, 2),
            "evening_to_midday_ratio_2024": round(evening_24 / max(1.0, midday_24), 2),
            "hours_le_0_eur_2024": hrs_le0_24,
            "hours_neg_eur_2024": hrs_neg_24,
            "hours_le_5_eur_2024": hrs_le5_24,
            "hours_ge_100_eur_2024": hrs_ge100_24,
            "pct_hours_le_0_2024": round(100.0 * hrs_le0_24 / len(p24), 2),
            "spring_aprmay_2024_hrs_le0": spr24_le0,
            "spring_aprmay_2025_hrs_le0": spr25_le0,
            "spring_hrs_le0_growth_pct": round(100.0 * (spr25_le0 - spr24_le0) / max(1, spr24_le0), 1),
            "spring_aprmay_2024_midday_eur": round(spr24_mid, 2),
            "spring_aprmay_2025_midday_eur": round(spr25_mid, 2),
            "spring_aprmay_2025_evening_eur": round(spr25_eve, 2),
            "spring_2025_min_hour": spr25_min_hr,
            "spring_2025_min_hourly_mean_eur_mwh": round(spr25_min_eur, 2),
        },
        "april_28_2025_blackout_operacion_reforzada": {
            "ccgt_jan_apr_2024_twh": round(ccgt_24_jan_apr, 2),
            "ccgt_jan_apr_2025_twh": round(ccgt_25_jan_apr, 2),
            "ccgt_jan_apr_yoy_pct": round(100.0 * (ccgt_25_jan_apr - ccgt_24_jan_apr) / ccgt_24_jan_apr, 1),
            "ccgt_may_oct_2024_twh": round(ccgt_24_may_oct, 2),
            "ccgt_may_oct_2025_twh": round(ccgt_25_may_oct, 2),
            "ccgt_may_oct_delta_twh": round(ccgt_25_may_oct - ccgt_24_may_oct, 2),
            "ccgt_may_oct_yoy_pct": round(100.0 * (ccgt_25_may_oct - ccgt_24_may_oct) / ccgt_24_may_oct, 1),
            "ccgt_full_year_yoy_pct": round(100.0 * (float(r25["ccgt_gas"]) - float(r24["ccgt_gas"])) / float(r24["ccgt_gas"]), 1),
            "apr_29_30_2025_midday_pvpc_max_eur": apr29_30_pvpc_max,
            "apr_29_30_2025_midday_spot_min_eur": apr29_30_spot_min,
            "monthly_ccgt_yoy": monthly_ccgt_yoy,
        },
        "nuclear_closure_counterfactual": cf_rows,
    }
    (OUT / "module04_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    h = summary["hourly_2024_duck_curve"]
    bo = summary["april_28_2025_blackout_operacion_reforzada"]
    m = summary["spain_mix_shift"]
    print(f"  Spain REE 2024->2025: Nuc={m['nuclear_2024_twh']:.2f}->{m['nuclear_2025_twh']:.2f} | PV={m['solar_pv_2024_twh']:.2f}->{m['solar_pv_2025_twh']:.2f} | CSP={m['solar_thermal_2024_twh']:.2f}->{m['solar_thermal_2025_twh']:.2f} | Coal25={m['coal_2025_twh']:.2f}")
    print(f"  2024 Exact Hours={h['n_hours_2024']} | Baseload={h['baseload_spot_2024_eur_mwh']} | Seasonal SolarCapture={h['solar_capture_price_2024_eur_mwh']} (ratio={h['solar_capture_ratio_2024']}, disc={h['solar_cannibalization_discount_pct']}%) | FlatSens={h['solar_capture_flat_month_sensitivity_eur_mwh']}")
    print(f"  Spring25 trough: {h['spring_2025_min_hourly_mean_eur_mwh']} EUR at {h['spring_2025_min_hour']}:00 | hrs<=0: {h['spring_aprmay_2024_hrs_le0']}->{h['spring_aprmay_2025_hrs_le0']} (+{h['spring_hrs_le0_growth_pct']}%)")
    print(f"  Post-Blackout CCGT May-Oct YoY: {bo['ccgt_may_oct_2024_twh']}->{bo['ccgt_may_oct_2025_twh']} TWh (+{bo['ccgt_may_oct_yoy_pct']}%) | Apr29-30 PVPC max={bo['apr_29_30_2025_midday_pvpc_max_eur']} vs spot min={bo['apr_29_30_2025_midday_spot_min_eur']}")


if __name__ == "__main__":
    main()
