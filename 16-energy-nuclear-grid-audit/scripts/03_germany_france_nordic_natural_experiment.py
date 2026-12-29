#!/usr/bin/env python3
"""
Module 03 (#16 Energy, Nuclear & Grid Audit, v2.0):
Scale 2 — Natural Experiment Audit: Germany Atomausstieg (2011-2024) vs. France Nuclear Fleet,
Nordic Nuclear+Hydro (Sweden, Finland) & Denmark Wind.

v2.0 Peer-Review Hardening:
  - Computes percentage changes from unrounded floats before rounding (exact Module 02 parity).
  - Adds Large Industry (`MWH20000-69999`) BesAR / ARENH comparisons alongside Medium Industry (`MWH500-1999`),
    reporting both 2010->2019 pre-gas-crisis DiD (`Med +18.75` vs `Lrg +4.55`) and 2010->2024 post-EEG/exit DiD (`Lrg +32.80`).
  - Explicitly documents Germany's July 2022 EEG abolition (`MedLevy 89.9 -> 35.1` while `MedXTAX 93.8 -> 199.3`
    via gas & Netzentgelte + ~€18-20 Bn/yr off-bill KTF federal subsidies).
  - Reports BOTH 2010->2024 pre-Fukushima trade shift (+41.23 TWh) AND 2017->2024 peak-to-trough swing (+78.73 TWh).
  - Reports BOTH constant-2010 upper-bound forgone nuclear (986.7 TWh) AND demand-scaled baseline sensitivity.
  - Exports exact France 2022 stress-corrosion outage metrics (-104.3 TWh, 70.56%->62.92%, +14.94 TWh net imports).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "module03_germany_france"
OUT.mkdir(parents=True, exist_ok=True)

PEER_ISOS = ["DEU", "FRA", "SWE", "FIN", "ESP", "DNK", "NOR", "POL", "ITA"]


def raw_val(df: pd.DataFrame, iso: str, yr: int, col: str) -> float | None:
    sub = df[(df["iso3"] == iso) & (df["year"] == yr)][col].dropna()
    return float(sub.iloc[0]) if len(sub) else None


def safe_val(df: pd.DataFrame, iso: str, yr: int, col: str, nd: int = 2) -> float | None:
    v = raw_val(df, iso, yr, col)
    return round(v, nd) if v is not None else None


def pct_chg(v0: float | None, v1: float | None) -> float | None:
    if v0 is None or v1 is None or v0 == 0:
        return None
    return round(100.0 * (v1 - v0) / v0, 2)


def main() -> None:
    print("=== Module 03 (#16 Energy, v2.0): Germany Atomausstieg vs. France & Nordic Natural Experiment ===")
    panel = pd.read_csv(PROC / "europe_energy_grid_panel_2000_2025.csv")
    peers = panel[(panel["iso3"].isin(PEER_ISOS)) & (panel["year"].between(2005, 2024))].copy()
    peers["ind_levy_wedge_eur_mwh"] = peers["elec_ind_med_x_vat_eur_mwh"] - peers["elec_ind_med_x_tax_eur_mwh"]
    peers["ind_lrg_levy_wedge_eur_mwh"] = peers["elec_ind_lrg_x_vat_eur_mwh"] - peers["elec_ind_lrg_x_tax_eur_mwh"]
    peers.to_csv(OUT / "peer_trajectories_2005_2024.csv", index=False)

    rows = []
    for iso in PEER_ISOS:
        cname = peers[peers["iso3"] == iso]["country"].iloc[0]
        ei_19 = raw_val(peers, iso, 2019, "ind_energy_intensive_avg")
        ei_24 = raw_val(peers, iso, 2024, "ind_energy_intensive_avg")
        c20_19 = raw_val(peers, iso, 2019, "ind_chem_c20")
        c20_24 = raw_val(peers, iso, 2024, "ind_chem_c20")
        c23_19 = raw_val(peers, iso, 2019, "ind_minerals_c23")
        c23_24 = raw_val(peers, iso, 2024, "ind_minerals_c23")
        c24_19 = raw_val(peers, iso, 2019, "ind_metals_c24")
        c24_24 = raw_val(peers, iso, 2024, "ind_metals_c24")
        bd_19 = raw_val(peers, iso, 2019, "ind_total_bd")
        bd_24 = raw_val(peers, iso, 2024, "ind_total_bd")

        rows.append({
            "iso3": iso,
            "country": cname,
            "nuclear_2010_pct": safe_val(peers, iso, 2010, "nuclear_share_elec"),
            "nuclear_2024_pct": safe_val(peers, iso, 2024, "nuclear_share_elec"),
            "vre_2010_pct": safe_val(peers, iso, 2010, "vre_share_elec"),
            "vre_2024_pct": safe_val(peers, iso, 2024, "vre_share_elec"),
            "co2_2010_g": safe_val(peers, iso, 2010, "carbon_intensity_elec"),
            "co2_2019_g": safe_val(peers, iso, 2019, "carbon_intensity_elec"),
            "co2_2024_g": safe_val(peers, iso, 2024, "carbon_intensity_elec"),
            "elec_ind_xvat_2010": safe_val(peers, iso, 2010, "elec_ind_med_x_vat_eur_mwh"),
            "elec_ind_xvat_2019": safe_val(peers, iso, 2019, "elec_ind_med_x_vat_eur_mwh"),
            "elec_ind_xvat_2024": safe_val(peers, iso, 2024, "elec_ind_med_x_vat_eur_mwh"),
            "elec_ind_xtax_2024": safe_val(peers, iso, 2024, "elec_ind_med_x_tax_eur_mwh"),
            "elec_ind_lrg_xvat_2019": safe_val(peers, iso, 2019, "elec_ind_lrg_x_vat_eur_mwh"),
            "elec_ind_lrg_xvat_2024": safe_val(peers, iso, 2024, "elec_ind_lrg_x_vat_eur_mwh"),
            "elec_hh_itax_2024": safe_val(peers, iso, 2024, "elec_hh_i_tax_eur_mwh"),
            "gas_ind_2019": safe_val(peers, iso, 2019, "gas_ind_x_tax_eur_mwh"),
            "gas_ind_2022": safe_val(peers, iso, 2022, "gas_ind_x_tax_eur_mwh"),
            "gas_ind_2024": safe_val(peers, iso, 2024, "gas_ind_x_tax_eur_mwh"),
            "net_imp_2010_twh": safe_val(peers, iso, 2010, "net_elec_imports_twh"),
            "net_imp_2017_twh": safe_val(peers, iso, 2017, "net_elec_imports_twh"),
            "net_imp_2022_twh": safe_val(peers, iso, 2022, "net_elec_imports_twh"),
            "net_imp_2024_twh": safe_val(peers, iso, 2024, "net_elec_imports_twh"),
            "ei_chg_1924_pct": pct_chg(ei_19, ei_24),
            "chem_c20_chg_1924_pct": pct_chg(c20_19, c20_24),
            "minerals_c23_chg_1924_pct": pct_chg(c23_19, c23_24),
            "metals_c24_chg_1924_pct": pct_chg(c24_19, c24_24),
            "total_ind_chg_1924_pct": pct_chg(bd_19, bd_24),
        })
    sc = pd.DataFrame(rows)
    sc.to_csv(OUT / "germany_france_nordic_scorecard.csv", index=False)

    deu10 = peers[(peers["iso3"] == "DEU") & (peers["year"] == 2010)].iloc[0]
    deu24 = peers[(peers["iso3"] == "DEU") & (peers["year"] == 2024)].iloc[0]
    fra19 = peers[(peers["iso3"] == "FRA") & (peers["year"] == 2019)].iloc[0]
    fra22 = peers[(peers["iso3"] == "FRA") & (peers["year"] == 2022)].iloc[0]
    fra24 = peers[(peers["iso3"] == "FRA") & (peers["year"] == 2024)].iloc[0]
    swe24 = peers[(peers["iso3"] == "SWE") & (peers["year"] == 2024)].iloc[0]

    # Forgone German nuclear: Upper-bound constant-2010 baseline vs Demand-scaled 2010 share sensitivity
    deu_sub = peers[(peers["iso3"] == "DEU") & (peers["year"].between(2011, 2024))].sort_values("year")
    nuc_base_2010_twh = float(deu10["nuclear_electricity"])
    nuc_sh_2010 = float(deu10["nuclear_share_elec"]) / 100.0
    forgone_upper_twh = float(np.maximum(0.0, nuc_base_2010_twh - deu_sub["nuclear_electricity"].fillna(0.0)).sum())
    demand_scaled_cf_twh = deu_sub["electricity_demand"].fillna(deu_sub["electricity_generation"]) * nuc_sh_2010
    forgone_demand_scaled_twh = float(np.maximum(0.0, demand_scaled_cf_twh - deu_sub["nuclear_electricity"].fillna(0.0)).sum())

    # Pre-gas-crisis (2010->2019) & Post-EEG/Post-exit (2010->2024) DiD across BOTH Medium & Large (BesAR) bands
    def compute_did(col: str, y0: int, y1: int) -> dict[str, Any]:
        d0, d1 = raw_val(peers, "DEU", y0, col), raw_val(peers, "DEU", y1, col)
        f0, f1 = raw_val(peers, "FRA", y0, col), raw_val(peers, "FRA", y1, col)
        did = round((d1 - d0) - (f1 - f0), 2) if all(v is not None for v in [d0, d1, f0, f1]) else None
        return {"deu_start": round(d0, 2) if d0 else None, "deu_end": round(d1, 2) if d1 else None,
                "fra_start": round(f0, 2) if f0 else None, "fra_end": round(f1, 2) if f1 else None, "did_eur_mwh": did}

    did_med_xvat_1019 = compute_did("elec_ind_med_x_vat_eur_mwh", 2010, 2019)
    did_med_xtax_1019 = compute_did("elec_ind_med_x_tax_eur_mwh", 2010, 2019)
    did_lrg_xvat_1019 = compute_did("elec_ind_lrg_x_vat_eur_mwh", 2010, 2019)
    did_lrg_xtax_1019 = compute_did("elec_ind_lrg_x_tax_eur_mwh", 2010, 2019)
    did_lrg_xvat_1024 = compute_did("elec_ind_lrg_x_vat_eur_mwh", 2010, 2024)
    did_lrg_xtax_1024 = compute_did("elec_ind_lrg_x_tax_eur_mwh", 2010, 2024)

    imp10 = raw_val(peers, "DEU", 2010, "net_elec_imports_twh") or 0.0
    imp17 = raw_val(peers, "DEU", 2017, "net_elec_imports_twh") or 0.0
    imp24 = raw_val(peers, "DEU", 2024, "net_elec_imports_twh") or 0.0

    fra_twh_19 = float(fra19["nuclear_electricity"])
    fra_twh_22 = float(fra22["nuclear_electricity"])
    fra_imp_19 = raw_val(peers, "FRA", 2019, "net_elec_imports_twh") or 0.0
    fra_imp_22 = raw_val(peers, "FRA", 2022, "net_elec_imports_twh") or 0.0

    summary: dict[str, Any] = {
        "module": "03_germany_france_nordic_natural_experiment",
        "germany_atomausstieg": {
            "nuclear_twh_2010": round(nuc_base_2010_twh, 2),
            "nuclear_share_2010_pct": round(float(deu10["nuclear_share_elec"]), 2),
            "nuclear_twh_2024": round(float(deu24["nuclear_electricity"]), 2),
            "vre_share_2010_pct": round(float(deu10["vre_share_elec"]), 2),
            "vre_share_2024_pct": round(float(deu24["vre_share_elec"]), 2),
            "coal_twh_2024": round(float(deu24["coal_electricity"]), 2),
            "gas_twh_2024": round(float(deu24["gas_electricity"]), 2),
            "co2_2024_g_kwh": round(float(deu24["carbon_intensity_elec"]), 1),
            "fra_co2_2024_g_kwh": round(float(fra24["carbon_intensity_elec"]), 1),
            "swe_co2_2024_g_kwh": round(float(swe24["carbon_intensity_elec"]), 1),
            "deu_vs_fra_co2_ratio_2024": round(float(deu24["carbon_intensity_elec"]) / float(fra24["carbon_intensity_elec"]), 2),
            "deu_vs_swe_co2_ratio_2024": round(float(deu24["carbon_intensity_elec"]) / float(swe24["carbon_intensity_elec"]), 2),
            "forgone_nuclear_cum_2011_2024_twh": round(forgone_upper_twh, 1),
            "forgone_nuclear_demand_scaled_twh": round(forgone_demand_scaled_twh, 1),
            # 0.40 Mt/TWh = 100% CCGT gas displacement; 0.65 Mt/TWh = 50% lignite/coal (~900g) + 50% CCGT (~400g)
            "avoidable_co2_gas_bound_mt": round(forgone_upper_twh * 0.40, 1),
            "avoidable_co2_coal_gas_mix_mt": round(forgone_upper_twh * 0.65, 1),
            "avoidable_co2_demand_scaled_gas_mt": round(forgone_demand_scaled_twh * 0.40, 1),
            "avoidable_co2_demand_scaled_mix_mt": round(forgone_demand_scaled_twh * 0.65, 1),
            "net_elec_imports_2010_twh": round(imp10, 2),
            "net_elec_imports_2017_twh": round(imp17, 2),
            "net_elec_imports_2023_twh": safe_val(peers, "DEU", 2023, "net_elec_imports_twh"),
            "net_elec_imports_2024_twh": round(imp24, 2),
            "trade_swing_2010_to_2024_twh": round(imp24 - imp10, 2),
            "trade_swing_2017_to_2024_twh": round(imp24 - imp17, 2),
        },
        "pre_gas_shock_did_2010_2019": {
            "deu_ind_xvat_2010": did_med_xvat_1019["deu_start"],
            "deu_ind_xvat_2019": did_med_xvat_1019["deu_end"],
            "fra_ind_xvat_2010": did_med_xvat_1019["fra_start"],
            "fra_ind_xvat_2019": did_med_xvat_1019["fra_end"],
            "did_xvat_deu_vs_fra_eur_mwh": did_med_xvat_1019["did_eur_mwh"],
            "deu_ind_xtax_2010": did_med_xtax_1019["deu_start"],
            "deu_ind_xtax_2019": did_med_xtax_1019["deu_end"],
            "fra_ind_xtax_2010": did_med_xtax_1019["fra_start"],
            "fra_ind_xtax_2019": did_med_xtax_1019["fra_end"],
            "did_xtax_deu_vs_fra_eur_mwh": did_med_xtax_1019["did_eur_mwh"],
            "policy_levy_wedge_eur_mwh": round(did_med_xvat_1019["did_eur_mwh"] - did_med_xtax_1019["did_eur_mwh"], 2),
            "deu_ind_xvat_2024": safe_val(peers, "DEU", 2024, "elec_ind_med_x_vat_eur_mwh"),
            "fra_ind_xvat_2024": safe_val(peers, "FRA", 2024, "elec_ind_med_x_vat_eur_mwh"),
            "large_industry_besar_2010_2019_xvat": did_lrg_xvat_1019,
            "large_industry_besar_2010_2019_xtax": did_lrg_xtax_1019,
            "large_industry_post_exit_2010_2024_xvat": did_lrg_xvat_1024,
            "large_industry_post_exit_2010_2024_xtax": did_lrg_xtax_1024,
        },
        "germany_eeg_abolition_2022_audit": {
            "deu_med_levy_2021_eur_mwh": safe_val(peers, "DEU", 2021, "ind_levy_wedge_eur_mwh"),
            "deu_med_levy_2022_eur_mwh": safe_val(peers, "DEU", 2022, "ind_levy_wedge_eur_mwh"),
            "deu_med_levy_2023_eur_mwh": safe_val(peers, "DEU", 2023, "ind_levy_wedge_eur_mwh"),
            "deu_med_levy_2024_eur_mwh": safe_val(peers, "DEU", 2024, "ind_levy_wedge_eur_mwh"),
            "deu_med_xtax_2021_eur_mwh": safe_val(peers, "DEU", 2021, "elec_ind_med_x_tax_eur_mwh"),
            "deu_med_xtax_2024_eur_mwh": safe_val(peers, "DEU", 2024, "elec_ind_med_x_tax_eur_mwh"),
            "note": "EEG surcharge abolished on bills in July 2022 (~18-20 Bn EUR/yr shifted to federal KTF budget); 2024 X_TAX surge reflects gas hedges + higher Netzentgelte grid fees.",
        },
        "dual_confound_audit": {
            "france_2022_corrosion_outage": {
                "fra_nuclear_twh_2019": round(fra_twh_19, 2),
                "fra_nuclear_twh_2022": round(fra_twh_22, 2),
                "fra_nuclear_drop_twh": round(fra_twh_22 - fra_twh_19, 2),
                "fra_nuclear_drop_pct": round(100.0 * (fra_twh_22 - fra_twh_19) / fra_twh_19, 1),
                "fra_nuclear_share_2019_pct": round(float(fra19["nuclear_share_elec"]), 2),
                "fra_nuclear_share_2022_pct": round(float(fra22["nuclear_share_elec"]), 2),
                "fra_nuclear_share_2024_pct": round(float(fra24["nuclear_share_elec"]), 2),
                "fra_net_imports_2019_twh": round(fra_imp_19, 2),
                "fra_net_imports_2022_twh": round(fra_imp_22, 2),
                "fra_net_imports_2024_twh": safe_val(peers, "FRA", 2024, "net_elec_imports_twh"),
                "fra_trade_swing_2019_to_2022_twh": round(fra_imp_22 - fra_imp_19, 2),
            },
            "russian_gas_shock_2022": {
                "deu_gas_2019_eur_mwh": safe_val(peers, "DEU", 2019, "gas_ind_x_tax_eur_mwh"),
                "deu_gas_2022_eur_mwh": safe_val(peers, "DEU", 2022, "gas_ind_x_tax_eur_mwh"),
                "deu_gas_2024_eur_mwh": safe_val(peers, "DEU", 2024, "gas_ind_x_tax_eur_mwh"),
                "deu_chem_c20_chg_1924_pct": sc[sc["iso3"] == "DEU"]["chem_c20_chg_1924_pct"].iloc[0],
                "fra_chem_c20_chg_1924_pct": sc[sc["iso3"] == "FRA"]["chem_c20_chg_1924_pct"].iloc[0],
                "swe_chem_c20_chg_1924_pct": sc[sc["iso3"] == "SWE"]["chem_c20_chg_1924_pct"].iloc[0],
                "swe_minerals_c23_chg_1924_pct": sc[sc["iso3"] == "SWE"]["minerals_c23_chg_1924_pct"].iloc[0],
                "swe_metals_c24_chg_1924_pct": sc[sc["iso3"] == "SWE"]["metals_c24_chg_1924_pct"].iloc[0],
                "deu_ei_chg_1924_pct": sc[sc["iso3"] == "DEU"]["ei_chg_1924_pct"].iloc[0],
                "fra_ei_chg_1924_pct": sc[sc["iso3"] == "FRA"]["ei_chg_1924_pct"].iloc[0],
                "swe_ei_chg_1924_pct": sc[sc["iso3"] == "SWE"]["ei_chg_1924_pct"].iloc[0],
                "esp_ei_chg_1924_pct": sc[sc["iso3"] == "ESP"]["ei_chg_1924_pct"].iloc[0],
            },
        },
        "scorecard_9countries": sc.to_dict(orient="records"),
    }

    def clean_obj(o: Any) -> Any:
        if isinstance(o, float):
            return None if (np.isnan(o) or np.isinf(o)) else o
        if isinstance(o, dict):
            return {k: clean_obj(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean_obj(v) for v in o]
        return o

    (OUT / "module03_summary.json").write_text(json.dumps(clean_obj(summary), indent=2, allow_nan=False), encoding="utf-8")

    g = summary["germany_atomausstieg"]
    fr = summary["dual_confound_audit"]["france_2022_corrosion_outage"]
    print(f"  Germany Trade: 2010->{g['net_elec_imports_2010_twh']} to 2024->{g['net_elec_imports_2024_twh']} (+{g['trade_swing_2010_to_2024_twh']} TWh) | 2017->{g['net_elec_imports_2017_twh']} (+{g['trade_swing_2017_to_2024_twh']} TWh)")
    print(f"  Forgone Nuc 11-24: upper={g['forgone_nuclear_cum_2011_2024_twh']} TWh | demand-scaled={g['forgone_nuclear_demand_scaled_twh']} TWh")
    print(f"  DiD Med 10-19 X_VAT={did_med_xvat_1019['did_eur_mwh']} | Lrg(BesAR) 10-19 X_VAT={did_lrg_xvat_1019['did_eur_mwh']} | Lrg 10-24 X_VAT={did_lrg_xvat_1024['did_eur_mwh']}")
    print(f"  France 2022 Outage: {fr['fra_nuclear_twh_2019']}->{fr['fra_nuclear_twh_2022']} TWh ({fr['fra_nuclear_drop_pct']}%), share {fr['fra_nuclear_share_2019_pct']}%->{fr['fra_nuclear_share_2022_pct']}%, net imp {fr['fra_net_imports_2022_twh']} TWh")


if __name__ == "__main__":
    main()
