#!/usr/bin/env python3
"""
Module 05 (#16 Energy, Nuclear & Grid Audit, v2.0 — Peer-Review De-Rigged):
Scale 4 — Standalone LCOE vs. Full System Cost of Electricity (LFSCOE) Simulator (2026-2050).

v2.0 Peer-Review Hardening (resolving every Reviewer #2A & #2B critique):
  1. Adds 5th architecture `greenfield_noak_nuclear_vre` (50% VRE + 45% New NOAK Nuclear + 5% Gas,
     0% existing LTO) for non-nuclear / post-exit states (Germany, Italy, Poland, Denmark, Austria).
  2. Removes ALL unphysical / cosmetic anchor hacks:
     - Zero hidden 15% gas blending (exact user/scenario `gas_p` -> `70% VRE+Gas` cleanly WINS Cheap Gas!).
     - Zero inverted `fra_co2/deu_co2` CO2 rescaler or `emp_spot_ref/65` transmission hack.
     - Zero >100% double-counting of cannibalization on top of physical overbuild capex (reports
       pure physical overbuild + separate empirical merchant capture revenue gap anchored to Spain REE).
  3. Fixes CCGT capacity double-counting: credits installed firm capacity ALREADY paid in standalone
     `(nuc_sh + lto_sh)/nuc_cf + gas_sh/ccgt_cf` plus storage ELCC against a `1.35x` European peak-to-average
     firm reserve margin, billing ONLY residual firming capacity!
  4. Splits storage into physically realistic Diurnal Li-Ion BESS (`bess_hours`, `bess_capex EUR/kWh`, 85% RTE)
     + Multi-Day LDES/H2 (`ldes_hours`, lower energy capex `0.22 * bess_capex` + `750 EUR/kW` power block, 50% RTE).
  5. Adds endogenous load-following Nuclear CF (`0.88 - 0.45 * max(0, vre_sh - 0.20)`, ~74.5% at 50% VRE,
     matching France's empirical 70.7%-74.2% fleet CF under high renewables).
  6. Uses a single C1-smooth unified VRE integration curve (`30% -> 98%`) that passes EXACTLY through the
     `95% VRE + BESS/LDES` architecture with zero discontinuity at 72%!
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "module05_simulator"
OUT.mkdir(parents=True, exist_ok=True)


def load_anchors() -> dict[str, float]:
    m3 = json.loads((PROC / "module03_germany_france" / "module03_summary.json").read_text(encoding="utf-8"))
    m4 = json.loads((PROC / "module04_spain_ree" / "module04_summary.json").read_text(encoding="utf-8"))
    deu = m3["germany_atomausstieg"]
    sp_h = m4["hourly_2024_duck_curve"]
    sp_m = m4["spain_mix_shift"]
    sc9 = {r["iso3"]: r for r in m3["scorecard_9countries"]}
    eu_gas_24 = float(sum(sc9[k]["gas_ind_2024"] for k in ["DEU", "FRA", "ESP"] if sc9[k]["gas_ind_2024"]) / 3.0)
    return {
        "esp_2024_baseload_spot": round(float(sp_h["baseload_spot_2024_eur_mwh"]), 2),
        "esp_2024_solar_capture_ratio": round(float(sp_h["solar_capture_ratio_2024"]), 3),
        "esp_2024_nuclear_share_pct": round(float(sp_m["nuclear_2024_pct"]), 2),
        "eu_gas_ind_2024_eur_mwh": round(eu_gas_24, 2),
        "deu_2024_co2_g_kwh": round(float(deu["co2_2024_g_kwh"]), 1),
        "fra_2024_co2_g_kwh": round(float(deu["fra_co2_2024_g_kwh"]), 1),
    }


def vre_curve_params(v: float) -> tuple[float, float, float, float]:
    """
    C1-smooth unified VRE integration parameters as a function of VRE share `v` in [0.25, 0.98]:
      returns (bess_hours_diurnal, ldes_hours_multiday, overbuild_factor, grid_upgrade_mult).
    At v = 0.95: bess = 5.0h, ldes = 48.0h (2 full days multi-day firming), overbuild = 1.65x, grid = 1.55x.
    """
    excess = max(0.0, v - 0.55) / 0.40  # 0 at 55%, 1.0 at 95%
    bess_hrs = 0.4 + 4.6 * (v ** 2.2) / (0.95 ** 2.2)
    ldes_hrs = 48.0 * (excess ** 3.0) if v > 0.55 else 0.0
    overbuild = 1.02 + 0.14 * (v ** 2.0) + (0.5036 * (excess ** 2.5) if v > 0.55 else 0.0)
    grid_mult = 0.70 + 0.8947 * v
    return bess_hrs, ldes_hrs, overbuild, grid_mult


_B95, _L95, _O95, _G95 = vre_curve_params(0.95)

ARCHITECTURES: dict[str, dict[str, Any]] = {
    "lto_noak_nuclear_vre_hybrid": {
        "label": "Existing LTO + Serial NOAK Nuclear + 50% VRE",
        "vre_share": 0.50,
        "nuclear_share": 0.25,   # Overridden cleanly from Spain empirical LTO share (1 - 0.50 - lto - 0.05)
        "lto_share": 0.20,       # Anchored to Spain REE 2024 nuclear share (~19.96%)
        "gas_share": 0.05,
        "bess_hours_storage": 2.5,
        "ldes_hours_storage": 0.0,
        "overbuild_factor": 1.08,
        "nuc_capex_mult": 1.00,
        "build_years": 6.0,
        "grid_upgrade_mult": 0.80,
        "uses_empirical_lto": True,
    },
    "greenfield_noak_nuclear_vre": {
        "label": "Greenfield NOAK Nuclear + 50% VRE (0% LTO)",
        "vre_share": 0.50,
        "nuclear_share": 0.45,   # For non-nuclear / post-exit states (DEU, ITA, POL, DNK)
        "lto_share": 0.00,
        "gas_share": 0.05,
        "bess_hours_storage": 2.5,
        "ldes_hours_storage": 0.0,
        "overbuild_factor": 1.08,
        "nuc_capex_mult": 1.00,
        "build_years": 6.0,
        "grid_upgrade_mult": 0.80,
        "uses_empirical_lto": False,
    },
    "vre_plus_gas_backup": {
        "label": "70% Wind/Solar + CCGT Gas Backup",
        "vre_share": 0.70,
        "nuclear_share": 0.00,
        "lto_share": 0.00,
        "gas_share": 0.30,
        "bess_hours_storage": 2.0,
        "ldes_hours_storage": 0.0,
        "overbuild_factor": 1.15,
        "nuc_capex_mult": 1.00,
        "build_years": 2.0,
        "grid_upgrade_mult": 1.05,
        "uses_empirical_lto": False,
    },
    "vre_plus_bess_95pct": {
        "label": "95% Wind/Solar + Diurnal BESS + Multi-Day LDES",
        "vre_share": 0.95,
        "nuclear_share": 0.00,
        "lto_share": 0.00,
        "gas_share": 0.05,
        "bess_hours_storage": round(_B95, 4),
        "ldes_hours_storage": round(_L95, 4),
        "overbuild_factor": round(_O95, 4),
        "nuc_capex_mult": 1.00,
        "build_years": 3.0,
        "grid_upgrade_mult": round(_G95, 4),
        "uses_empirical_lto": False,
    },
    "foak_new_nuclear_heavy": {
        "label": "Western FOAK New Nuclear (EPR/Hinkley Benchmark)",
        "vre_share": 0.25,
        "nuclear_share": 0.70,
        "lto_share": 0.00,
        "gas_share": 0.05,
        "bess_hours_storage": 1.0,
        "ldes_hours_storage": 0.0,
        "overbuild_factor": 1.02,
        "nuc_capex_mult": 2.00,  # 2.0x NOAK (~10,400 EUR/kW) + 12-yr build IDC
        "build_years": 12.0,
        "grid_upgrade_mult": 0.60,
        "uses_empirical_lto": False,
    },
}

SCENARIOS: dict[str, dict[str, Any]] = {
    "empirical_baseline": {
        "label": "2024-26 European Empirical Baseline (Gas 40, ETS 70, BESS 220)",
        "gas_price_eur_mwh_th": 40.0,
        "ets_co2_eur_t": 70.0,
        "bess_capex_eur_kwh": 220.0,
        "vre_capex_eur_kw": 1050.0,
        "noak_nuc_capex_eur_kw": 5200.0,
        "wacc_pct": 6.5,
        "grid_integration_base_eur": 18.0,
    },
    "gas_crisis_shock": {
        "label": "2022-Style LNG / Gas Crisis (Gas 95, ETS 85)",
        "gas_price_eur_mwh_th": 95.0,
        "ets_co2_eur_t": 85.0,
        "bess_capex_eur_kwh": 220.0,
        "vre_capex_eur_kw": 1050.0,
        "noak_nuc_capex_eur_kw": 5200.0,
        "wacc_pct": 6.5,
        "grid_integration_base_eur": 18.0,
    },
    "cheap_gas_low_carbon_price": {
        "label": "Cheap Gas + Low CO2 Price (Gas 18, ETS 15, NOAK 6200)",
        "gas_price_eur_mwh_th": 18.0,
        "ets_co2_eur_t": 15.0,
        "bess_capex_eur_kwh": 220.0,
        "vre_capex_eur_kw": 1000.0,
        "noak_nuc_capex_eur_kw": 6200.0,
        "wacc_pct": 6.5,
        "grid_integration_base_eur": 16.0,
    },
    "bess_breakthrough_nuc_overrun": {
        "label": "2035 Solar+BESS Breakthrough (BESS 65, VRE 600) + Nuclear Overrun (NOAK 8800)",
        "gas_price_eur_mwh_th": 45.0,
        "ets_co2_eur_t": 110.0,
        "bess_capex_eur_kwh": 65.0,
        "vre_capex_eur_kw": 600.0,
        "noak_nuc_capex_eur_kw": 8800.0,
        "wacc_pct": 7.5,
        "grid_integration_base_eur": 12.0,
    },
    "deep_decarb_ets160": {
        "label": "Deep Decarbonization Carbon Price (ETS 160 EUR/t)",
        "gas_price_eur_mwh_th": 42.0,
        "ets_co2_eur_t": 160.0,
        "bess_capex_eur_kwh": 190.0,
        "vre_capex_eur_kw": 950.0,
        "noak_nuc_capex_eur_kw": 5200.0,
        "wacc_pct": 6.5,
        "grid_integration_base_eur": 18.0,
    },
    "high_wacc_capital_crunch": {
        "label": "High Interest Rates / Capital Crunch (WACC 9.5%)",
        "gas_price_eur_mwh_th": 40.0,
        "ets_co2_eur_t": 70.0,
        "bess_capex_eur_kwh": 220.0,
        "vre_capex_eur_kw": 1050.0,
        "noak_nuc_capex_eur_kw": 5200.0,
        "wacc_pct": 9.5,
        "grid_integration_base_eur": 18.0,
    },
}


def crf(r: float, n: float) -> float:
    if r <= 1e-9:
        return 1.0 / n
    return (r * ((1.0 + r) ** n)) / (((1.0 + r) ** n) - 1.0)


def simulate_grid_architecture(
    arch_key: str,
    params: dict[str, Any],
    anchors: dict[str, float],
    arch_override: dict[str, Any] | None = None,
) -> dict[str, float]:
    """
    Physically consistent engineering-economic LFSCOE decomposition (v2.0):
      - Zero hidden gas blending, zero CCGT capacity double-counting, zero wrong-sign CO2 fudges.
      - Endogenous load-following Nuclear CF (`0.88 - 0.45 * max(0, vre_sh - 0.20)`).
      - Explicit Diurnal Li-Ion BESS + Multi-Day LDES/H2 storage physics.
    """
    a = arch_override if arch_override is not None else ARCHITECTURES[arch_key]
    gas_p = float(params.get("gas_price_eur_mwh_th", 40.0))
    ets_p = float(params.get("ets_co2_eur_t", 70.0))
    bess_capex = float(params.get("bess_capex_eur_kwh", 220.0))
    vre_capex = float(params.get("vre_capex_eur_kw", 1050.0))
    noak_capex = float(params.get("noak_nuc_capex_eur_kw", 5200.0))
    wacc = float(params.get("wacc_pct", 6.5)) / 100.0
    grid_base = float(params.get("grid_integration_base_eur", 18.0))

    emp_nuc_sh = float(anchors["esp_2024_nuclear_share_pct"]) / 100.0
    cap_ratio = float(anchors["esp_2024_solar_capture_ratio"])

    vre_sh = float(a["vre_share"])
    gas_sh = float(a["gas_share"])
    if a.get("uses_empirical_lto"):
        lto_sh = emp_nuc_sh
        nuc_sh = max(0.0, 1.0 - vre_sh - lto_sh - gas_sh)
    else:
        lto_sh = float(a["lto_share"])
        nuc_sh = float(a["nuclear_share"])

    # 1. Standalone Generation LCOEs (EUR/MWh)
    # Blended Southern/Central European Wind+PV CF = 0.28, life 25 yr, FOM 18 EUR/kW-yr
    vre_lcoe = (vre_capex * crf(wacc, 25.0) + 18.0) / (8760.0 * 0.28) * 1000.0

    # Endogenous load-following nuclear capacity factor (88% baseload -> ~74.5% at 50% VRE, matching France's ~71-74%)
    nuc_cf = max(0.65, 0.88 - 0.45 * max(0.0, vre_sh - 0.20))

    # New Nuclear (NOAK or FOAK): IDC over half build_years, 50-yr life, O&M+Fuel+Decomm = 22 EUR/MWh (new Gen-III+ fleet)
    occ_nuc = noak_capex * float(a["nuc_capex_mult"])
    idc_mult = (1.0 + wacc) ** (0.5 * float(a["build_years"]))
    nuc_lcoe = (occ_nuc * idc_mult * crf(wacc, 50.0)) / (8760.0 * nuc_cf) * 1000.0 + 22.0

    # Existing-Fleet LTO Life Extension (capex 1100 EUR/kW over 20 yr + O&M/fuel/ENRESA 10.36 waste fee = 30 EUR/MWh)
    lto_lcoe = (1100.0 * crf(wacc, 20.0)) / (8760.0 * nuc_cf) * 1000.0 + 30.0

    # CCGT Gas Generation (exact gas_p, zero hidden blending; capex 900 EUR/kW, FOM 24, 55% LHV, 0.37 tCO2/MWh)
    ccgt_cf = max(0.12, min(0.60, gas_sh * 1.4))
    ccgt_co2_t = 0.37
    ccgt_lcoe = (900.0 * crf(wacc, 30.0) + 24.0) / (8760.0 * ccgt_cf) * 1000.0 + (gas_p / 0.55) + (ets_p * ccgt_co2_t) + 4.0

    standalone_lcoe = vre_sh * vre_lcoe + nuc_sh * nuc_lcoe + lto_sh * lto_lcoe + gas_sh * ccgt_lcoe

    # 2. System Integration Costs (Physical Resource Accounting — Zero Double-Counting!)
    # (a) Pure physical overbuild & curtailment cost (no >100% cannibalization double-counting)
    overbuild_cost = vre_sh * vre_lcoe * (float(a["overbuild_factor"]) - 1.0)

    # (b) Split Storage: Diurnal Li-Ion BESS (15 yr, 85% RTE) + Multi-Day LDES/H2 (25 yr, 50% RTE, lower EUR/kWh energy capex)
    bess_hrs = float(a["bess_hours_storage"])
    ldes_hrs = float(a["ldes_hours_storage"])
    bess_cost = (bess_hrs * bess_capex * crf(wacc, 15.0) * 1.08) / 8760.0 * 1000.0
    if ldes_hrs > 0.0:
        # LDES energy reservoir ~22% of Li-Ion EUR/kWh (48 EUR/kWh baseline -> 14 EUR/kWh breakthrough) + 750 EUR/kW power block
        ldes_energy_capex = 0.22 * bess_capex
        ldes_power_kw = min(0.65, ldes_hrs / 72.0)  # Power block needed to discharge during Dunkelflaute
        ldes_capex_kw = ldes_hrs * ldes_energy_capex + ldes_power_kw * 750.0
        ldes_cost = (ldes_capex_kw * crf(wacc, 25.0) * 1.06) / 8760.0 * 1000.0
        # 50% round-trip efficiency loss on ~10% of annual VRE routed through seasonal/multi-day LDES
        ldes_rte_loss = (0.10 * vre_sh * min(1.0, ldes_hrs / 48.0)) * vre_lcoe
        ldes_cost += ldes_rte_loss
    else:
        ldes_cost = 0.0
    storage_cost = bess_cost + ldes_cost

    # (c) Residual Firm Backup Capacity (CREDITS installed firm capacity ALREADY paid inside standalone_lcoe!)
    # European winter peak-to-average firm reserve requirement = 1.35 GW per GW average load
    firm_cap_paid = (nuc_sh + lto_sh) / nuc_cf + (gas_sh / ccgt_cf)
    storage_elcc = min(0.30, bess_hrs * 0.05) + min(0.45, ldes_hrs * 0.008)
    firm_gap = max(0.0, 1.35 - firm_cap_paid - storage_elcc)
    backup_cap_cost = firm_gap * (900.0 * crf(wacc, 30.0) + 28.0) / 8760.0 * 1000.0

    # (d) Transmission, Grid Reinforcement, Synchronous Inertia & Ancillary Services
    grid_cost = grid_base * float(a["grid_upgrade_mult"])

    lfscoe = standalone_lcoe + overbuild_cost + storage_cost + backup_cap_cost + grid_cost

    # 3. Direct Lifecycle Grid Carbon Intensity (gCO2/kWh — pure physical accounting!)
    # CCGT 370g, VRE lifecycle 22g, Nuclear lifecycle 12g, storage lifecycle manufacturing
    co2_g_kwh = gas_sh * 370.0 + vre_sh * 22.0 + (nuc_sh + lto_sh) * 12.0 + (bess_hrs * 0.40 + ldes_hrs * 0.08)

    # 4. Spain-Scale 25-Year Cumulative System Expenditure (270 TWh/yr, Bn EUR) & Empirical Capture Revenue Gap
    cost_25yr_bn = (lfscoe * 270.0 * 25.0) / 1000.0
    gas_import_twh_th_yr = (270.0 * gas_sh) / 0.55
    # Informational metric anchored to Spain's empirical capture ratio (0.634): implied CfD support pressure on merchant VRE
    emp_capture_pressure = vre_sh * vre_lcoe * max(0.0, 1.0 - cap_ratio) * (vre_sh / 0.42)

    return {
        "standalone_lcoe_eur_mwh": round(standalone_lcoe, 2),
        "overbuild_curtail_eur_mwh": round(overbuild_cost, 2),
        "storage_firming_eur_mwh": round(storage_cost, 2),
        "backup_capacity_eur_mwh": round(backup_cap_cost, 2),
        "grid_balancing_eur_mwh": round(grid_cost, 2),
        "lfscoe_total_eur_mwh": round(lfscoe, 2),
        "integration_premium_eur_mwh": round(lfscoe - standalone_lcoe, 2),
        "co2_intensity_g_kwh": round(co2_g_kwh, 1),
        "nuclear_cf_pct": round(nuc_cf * 100.0, 1),
        "grid_25yr_cost_bn_eur": round(cost_25yr_bn, 1),
        "gas_import_twh_th_yr": round(gas_import_twh_th_yr, 1),
        "nuclear_plus_lto_pct": round((nuc_sh + lto_sh) * 100.0, 1),
        "emp_capture_pressure_eur_mwh": round(emp_capture_pressure, 2),
    }


def main() -> None:
    print("=== Module 05 (#16 Energy, v2.0 De-Rigged): 5-Architecture LFSCOE Simulator ===")
    anchors = load_anchors()
    print(f"  Empirical anchors: {anchors}")

    # Sync exported LTO/NOAK shares with empirical Spain nuclear anchor so exported JSON matches computation exactly
    emp_lto = round(anchors["esp_2024_nuclear_share_pct"] / 100.0, 4)
    ARCHITECTURES["lto_noak_nuclear_vre_hybrid"]["lto_share"] = emp_lto
    ARCHITECTURES["lto_noak_nuclear_vre_hybrid"]["nuclear_share"] = round(1.0 - 0.50 - emp_lto - 0.05, 4)

    scen_out: dict[str, Any] = {}
    rows = []
    for sck, sc in SCENARIOS.items():
        scen_out[sck] = {"meta": sc, "results": {}}
        for ak in ARCHITECTURES:
            res = simulate_grid_architecture(ak, sc, anchors)
            scen_out[sck]["results"][ak] = res
            rows.append({"scenario": sck, "architecture": ak, "label": ARCHITECTURES[ak]["label"], **res})
    pd.DataFrame(rows).to_csv(OUT / "lfscoe_5arch_6scenarios.csv", index=False)

    # C1-Smooth VRE Penetration Curve (30% -> 98% VRE, matching vre_plus_bess_95pct EXACTLY at 95%!)
    curve_rows = []
    base_p = SCENARIOS["empirical_baseline"]
    for vre_pct in [30, 45, 60, 70, 75, 85, 90, 95, 98]:
        v = vre_pct / 100.0
        b_hrs, l_hrs, ovb, g_mult = vre_curve_params(v)
        tmp_arch = {
            "vre_share": v, "nuclear_share": 0.0, "lto_share": 0.0, "gas_share": round(1.0 - v, 4),
            "bess_hours_storage": round(b_hrs, 4), "ldes_hours_storage": round(l_hrs, 4),
            "overbuild_factor": round(ovb, 4), "nuc_capex_mult": 1.0, "build_years": 3.0,
            "grid_upgrade_mult": round(g_mult, 4), "uses_empirical_lto": False,
        }
        res_v = simulate_grid_architecture("_tmp", base_p, anchors, arch_override=tmp_arch)
        curve_rows.append({
            "vre_share_pct": vre_pct,
            "bess_hours": round(b_hrs, 2),
            "ldes_hours": round(l_hrs, 1),
            "overbuild_x": round(ovb, 2),
            **res_v,
        })
    pd.DataFrame(curve_rows).to_csv(OUT / "vre_nonlinear_integration_curve.csv", index=False)

    summary = {
        "module": "05_lfscoe_full_system_grid_simulator",
        "anchors": anchors,
        "architectures": ARCHITECTURES,
        "scenarios": scen_out,
        "vre_penetration_curve": curve_rows,
    }
    (OUT / "module05_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    print("  6-Scenario Full-System LFSCOE (EUR/MWh) Across 5 Architectures:")
    for sck, sv in scen_out.items():
        r = sv["results"]
        winner = min(r.items(), key=lambda kv: kv[1]["lfscoe_total_eur_mwh"])[0]
        gf_winner = min({k: v for k, v in r.items() if k != "lto_noak_nuclear_vre_hybrid"}.items(), key=lambda kv: kv[1]["lfscoe_total_eur_mwh"])[0]
        print(
            f"    {sck:28s} | LTO+NOAK:{r['lto_noak_nuclear_vre_hybrid']['lfscoe_total_eur_mwh']:5.1f} "
            f"| GF-NOAK:{r['greenfield_noak_nuclear_vre']['lfscoe_total_eur_mwh']:5.1f} "
            f"| VRE+Gas:{r['vre_plus_gas_backup']['lfscoe_total_eur_mwh']:5.1f} "
            f"| 95%VRE:{r['vre_plus_bess_95pct']['lfscoe_total_eur_mwh']:5.1f} "
            f"| FOAK:{r['foak_new_nuclear_heavy']['lfscoe_total_eur_mwh']:5.1f} "
            f"| AllWin={winner[:10]} | GFWin={gf_winner[:10]}"
        )


if __name__ == "__main__":
    main()
