#!/usr/bin/env python3
"""
Module 01 (#16 Nuclear Baseload, Intermittent Renewables & Industrial Grid Costs, v2.0):
Harvest 100% real public energy, electricity price, gas price, industrial production,
cross-border power trade, and Spanish REE hourly spot-market & monthly generation datasets.

v2.0 Peer-Review Hardening:
  - Adds OWID geothermal/other-renewable excl. bioenergy (`other_renewables_share_elec_exc_biofuel`)
    to construct proper Firm Low-Carbon (`Nuclear + Hydro + Geothermal`) alongside `Nuclear + Hydro`.
  - Requires >=3 of 4 energy-intensive NACE sectors (C17/C20/C23/C24) for `ind_energy_intensive_avg`
    so 1-sector countries (e.g., Ireland with only C23) are never silently averaged as a 4-sector index,
    and also exports strict 4/4 `ind_ei_complete4_avg` + `ind_ei_sector_count`.

Official Sources:
  1. Our World in Data / Ember / Energy Institute Statistical Review (owid-energy-data.csv)
  2. Eurostat nrg_pc_205 (Industrial electricity prices MWH500-1999 & MWH20000-69999, X_TAX/X_VAT/I_TAX)
  3. Eurostat nrg_pc_204 (Household electricity prices KWH2500-4999, X_TAX/X_VAT/I_TAX)
  4. Eurostat nrg_pc_203 (Industrial natural gas prices GJ10000-99999, X_TAX/I_TAX — gas shock control)
  5. Eurostat sts_inpr_a (Annual industrial production I21: B-D total + C17/C20/C23/C24 energy-intensive)
  6. Eurostat nrg_bal_c (Electricity IMP/EXP & gross generation GWh, 2005-2024)
  7. Red Eléctrica de España (REE apidatos.ree.es):
     - Monthly generation mix by technology (2014-2025)
     - Full-year 2024 hourly spot market & PVPC prices (12 monthly pulls = 8,784 exact leap-year hrs)
       plus Spring (April-May) 2025 real-time market prices.
"""
from __future__ import annotations

import calendar
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RAW.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "OpenScienceLab-EnergyAudit/2.0 (+https://github.com/estevecastells/science)"}

GEO2_TO_ISO3 = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "HR": "HRV", "CY": "CYP", "CZ": "CZE",
    "DK": "DNK", "EE": "EST", "FI": "FIN", "FR": "FRA", "DE": "DEU", "EL": "GRC",
    "HU": "HUN", "IE": "IRL", "IT": "ITA", "LV": "LVA", "LT": "LTU", "LU": "LUX",
    "MT": "MLT", "NL": "NLD", "PL": "POL", "PT": "PRT", "RO": "ROU", "SK": "SVK",
    "SI": "SVN", "ES": "ESP", "SE": "SWE", "NO": "NOR", "UK": "GBR", "CH": "CHE",
    "IS": "ISL", "TR": "TUR",
}

MANIFEST: dict[str, dict[str, Any]] = {}


def fetch_cached(url: str, filename: str, timeout: int = 60, sleep_s: float = 0.25) -> Path:
    dest = RAW / filename
    if not dest.exists() or dest.stat().st_size == 0:
        for attempt in range(3):
            try:
                r = requests.get(url, headers=HEADERS, timeout=timeout)
                r.raise_for_status()
                dest.write_bytes(r.content)
                time.sleep(sleep_s)
                break
            except Exception as e:
                if attempt == 2:
                    raise RuntimeError(f"Failed fetching {url}: {e}") from e
                time.sleep(2.0 * (attempt + 1))
    data = dest.read_bytes()
    MANIFEST[filename] = {
        "url": url,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    return dest


def parse_eurostat_json(path: Path) -> pd.DataFrame:
    d = json.loads(path.read_text(encoding="utf-8"))
    dims = d["id"]
    sizes = d["size"]
    cat_lists = []
    for dim in dims:
        idx_map = d["dimension"][dim]["category"]["index"]
        ordered = [None] * len(idx_map)
        for k, v in idx_map.items():
            ordered[int(v)] = k
        cat_lists.append(ordered)

    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    rows = []
    for flat_k, val in d.get("value", {}).items():
        if val is None:
            continue
        rem = int(flat_k)
        rec: dict[str, Any] = {}
        for i, dim in enumerate(dims):
            pos = rem // strides[i]
            rem %= strides[i]
            rec[dim] = cat_lists[i][pos]
        rec["value"] = float(val)
        rows.append(rec)
    return pd.DataFrame(rows)


def harvest_owid() -> pd.DataFrame:
    print("[1/4] Harvesting OWID Energy Data (Ember + Energy Institute 2000-2025)...")
    url = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"
    p = fetch_cached(url, "owid_energy_data.csv", timeout=90)
    keep = [
        "country", "year", "iso_code", "population", "gdp",
        "electricity_generation", "electricity_demand", "carbon_intensity_elec",
        "nuclear_electricity", "nuclear_share_elec",
        "hydro_electricity", "hydro_share_elec",
        "wind_electricity", "wind_share_elec",
        "solar_electricity", "solar_share_elec",
        "biofuel_electricity", "biofuel_share_elec",
        "other_renewable_electricity", "other_renewable_exc_biofuel_electricity",
        "other_renewables_share_elec", "other_renewables_share_elec_exc_biofuel",
        "renewables_electricity", "renewables_share_elec",
        "low_carbon_electricity", "low_carbon_share_elec",
        "fossil_electricity", "fossil_share_elec",
        "gas_electricity", "gas_share_elec",
        "coal_electricity", "coal_share_elec",
        "oil_electricity", "oil_share_elec",
        "net_elec_imports", "net_elec_imports_share_demand",
        "per_capita_electricity", "energy_per_gdp",
    ]
    df = pd.read_csv(p, usecols=lambda c: c in keep)
    df = df[df["year"].between(2000, 2025) & df["iso_code"].notna() & (df["iso_code"].str.len() == 3)].copy()
    df["vre_share_elec"] = df["wind_share_elec"].fillna(0.0) + df["solar_share_elec"].fillna(0.0)
    df.loc[df["wind_share_elec"].isna() & df["solar_share_elec"].isna(), "vre_share_elec"] = np.nan

    df["disp_low_carbon_share_elec"] = df["nuclear_share_elec"].fillna(0.0) + df["hydro_share_elec"].fillna(0.0)
    df.loc[df["nuclear_share_elec"].isna() & df["hydro_share_elec"].isna(), "disp_low_carbon_share_elec"] = np.nan

    # Geothermal + wave/tidal (other renewables excluding bioenergy) -> true Firm Zero-Fossil Low-Carbon
    geo_col = "other_renewables_share_elec_exc_biofuel"
    df["geothermal_other_share_elec"] = df[geo_col].fillna(0.0) if geo_col in df.columns else 0.0
    df.loc[df["disp_low_carbon_share_elec"].isna(), "geothermal_other_share_elec"] = np.nan
    df["firm_low_carbon_share_elec"] = df["disp_low_carbon_share_elec"] + df["geothermal_other_share_elec"]
    df["firm_plus_bio_share_elec"] = df["firm_low_carbon_share_elec"] + df["biofuel_share_elec"].fillna(0.0)
    df.loc[df["firm_low_carbon_share_elec"].isna(), "firm_plus_bio_share_elec"] = np.nan

    df.to_csv(PROC / "owid_global_electricity_2000_2025.csv", index=False)
    print(f"  OWID saved: {len(df)} rows across {df['iso_code'].nunique()} countries (max yr={df['year'].max()})")
    return df


def harvest_eurostat() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("[2/4] Harvesting Eurostat Electricity/Gas Prices, Industrial Production & Power Trade...")
    base = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
    p_ind_med = fetch_cached(f"{base}/nrg_pc_205?format=JSON&lang=en&nrg_cons=MWH500-1999&unit=KWH&currency=EUR&sinceTimePeriod=2008-S1", "eurostat_nrg_pc_205_med.json")
    p_ind_lrg = fetch_cached(f"{base}/nrg_pc_205?format=JSON&lang=en&nrg_cons=MWH20000-69999&unit=KWH&currency=EUR&sinceTimePeriod=2008-S1", "eurostat_nrg_pc_205_large.json")
    p_hh = fetch_cached(f"{base}/nrg_pc_204?format=JSON&lang=en&nrg_cons=KWH2500-4999&unit=KWH&currency=EUR&sinceTimePeriod=2008-S1", "eurostat_nrg_pc_204_hh.json")
    p_gas = fetch_cached(f"{base}/nrg_pc_203?format=JSON&lang=en&nrg_cons=GJ10000-99999&unit=KWH&currency=EUR&sinceTimePeriod=2008-S1", "eurostat_nrg_pc_203_gas.json")
    p_ind = fetch_cached(f"{base}/sts_inpr_a?format=JSON&lang=en&nace_r2=B-D&nace_r2=C17&nace_r2=C20&nace_r2=C23&nace_r2=C24&unit=I21&s_adj=CA&sinceTimePeriod=2008", "eurostat_sts_inpr_a.json")
    p_trd = fetch_cached(f"{base}/nrg_bal_c?format=JSON&lang=en&nrg_bal=IMP&nrg_bal=EXP&nrg_bal=GEP&siec=E7000&unit=GWH&sinceTimePeriod=2005", "eurostat_nrg_bal_c_elec.json")

    def annualize_semiannual(path: Path, prefix: str) -> pd.DataFrame:
        df = parse_eurostat_json(path)
        df = df[df["geo"].isin(GEO2_TO_ISO3)].copy()
        df["iso3"] = df["geo"].map(GEO2_TO_ISO3)
        df["year"] = df["time"].str.slice(0, 4).astype(int)
        df["eur_mwh"] = df["value"] * 1000.0
        piv = df.groupby(["iso3", "year", "tax"], as_index=False)["eur_mwh"].mean()
        wide = piv.pivot(index=["iso3", "year"], columns="tax", values="eur_mwh").reset_index()
        wide.columns.name = None
        ren = {c: f"{prefix}_{c.lower()}_eur_mwh" for c in wide.columns if c not in {"iso3", "year"}}
        return wide.rename(columns=ren)

    df_im = annualize_semiannual(p_ind_med, "elec_ind_med")
    df_il = annualize_semiannual(p_ind_lrg, "elec_ind_lrg")
    df_hh = annualize_semiannual(p_hh, "elec_hh")
    df_gs = annualize_semiannual(p_gas, "gas_ind")

    prices = df_im.merge(df_il, on=["iso3", "year"], how="outer").merge(df_hh, on=["iso3", "year"], how="outer").merge(df_gs, on=["iso3", "year"], how="outer")
    prices.to_csv(PROC / "eurostat_energy_prices_2008_2025.csv", index=False)

    ind_df = parse_eurostat_json(p_ind)
    ind_df = ind_df[ind_df["geo"].isin(GEO2_TO_ISO3)].copy()
    ind_df["iso3"] = ind_df["geo"].map(GEO2_TO_ISO3)
    ind_df["year"] = ind_df["time"].astype(int)
    ind_w = ind_df.pivot_table(index=["iso3", "year"], columns="nace_r2", values="value", aggfunc="mean").reset_index()
    ind_w.columns.name = None
    ind_w = ind_w.rename(columns={
        "B-D": "ind_total_bd",
        "C17": "ind_paper_c17",
        "C20": "ind_chem_c20",
        "C23": "ind_minerals_c23",
        "C24": "ind_metals_c24",
    })
    ei_cols = [c for c in ["ind_chem_c20", "ind_metals_c24", "ind_paper_c17", "ind_minerals_c23"] if c in ind_w.columns]
    ind_w["ind_ei_sector_count"] = ind_w[ei_cols].notna().sum(axis=1)
    # v2.0 Reviewer #2A C3 Fix: require >=3 of 4 energy-intensive sectors (excludes 1-sector IRL C23-only!)
    raw_ei_mean = ind_w[ei_cols].mean(axis=1, skipna=True)
    ind_w["ind_energy_intensive_avg"] = np.where(ind_w["ind_ei_sector_count"] >= 3, raw_ei_mean, np.nan)
    ind_w["ind_ei_complete4_avg"] = np.where(ind_w["ind_ei_sector_count"] == 4, raw_ei_mean, np.nan)
    ind_w.to_csv(PROC / "eurostat_industrial_prod_2008_2025.csv", index=False)

    trd_df = parse_eurostat_json(p_trd)
    trd_df = trd_df[trd_df["geo"].isin(GEO2_TO_ISO3)].copy()
    trd_df["iso3"] = trd_df["geo"].map(GEO2_TO_ISO3)
    trd_df["year"] = trd_df["time"].astype(int)
    trd_w = trd_df.pivot_table(index=["iso3", "year"], columns="nrg_bal", values="value", aggfunc="mean").reset_index()
    trd_w.columns.name = None
    trd_w = trd_w.rename(columns={"IMP": "elec_imp_gwh", "EXP": "elec_exp_gwh", "GEP": "elec_gen_gwh"})
    for c in ["elec_imp_gwh", "elec_exp_gwh"]:
        if c in trd_w.columns:
            trd_w[c] = trd_w[c].fillna(0.0)
    trd_w["net_elec_imports_twh"] = (trd_w["elec_imp_gwh"] - trd_w["elec_exp_gwh"]) / 1000.0
    if "elec_gen_gwh" in trd_w.columns:
        trd_w["net_imports_pct_gen"] = 100.0 * (trd_w["elec_imp_gwh"] - trd_w["elec_exp_gwh"]) / trd_w["elec_gen_gwh"].replace(0, np.nan)
    trd_w.to_csv(PROC / "eurostat_elec_trade_2005_2024.csv", index=False)
    print(f"  Eurostat saved: prices={len(prices)} rows, industry={len(ind_w)} rows, trade={len(trd_w)} rows")
    return prices, ind_w, trd_w


def harvest_spain_ree() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[3/4] Harvesting Spain REE Official Generation (2014-2025) & Full-Year 2024 Hourly Spot Prices...")
    gen_rows = []
    for yr in range(2014, 2026):
        url = f"https://apidatos.ree.es/en/datos/generacion/estructura-generacion?start_date={yr}-01-01T00:00&end_date={yr}-12-31T23:59&time_trunc=month"
        p = fetch_cached(url, f"ree_gen_{yr}.json", timeout=45, sleep_s=0.35)
        d = json.loads(p.read_text(encoding="utf-8"))
        for inc in d.get("included", []):
            tech = inc.get("attributes", {}).get("title") or inc.get("type")
            ttype = inc.get("attributes", {}).get("type", "")
            for v in inc.get("attributes", {}).get("values", []):
                dt = v["datetime"][:10]
                gen_rows.append({
                    "year": int(dt[:4]),
                    "month": int(dt[5:7]),
                    "date": dt,
                    "technology": tech,
                    "category": ttype,
                    "mwh": float(v["value"]),
                    "pct_share": float(v.get("percentage", np.nan)) * 100.0,
                })
    gen_df = pd.DataFrame(gen_rows)
    gen_df.to_csv(PROC / "spain_ree_monthly_generation_2014_2025.csv", index=False)

    prc_rows = []
    months_to_fetch = [(2024, m) for m in range(1, 13)] + [(2025, 4), (2025, 5)]
    for yr, mo in months_to_fetch:
        last_day = calendar.monthrange(yr, mo)[1]
        url = (
            f"https://apidatos.ree.es/en/datos/mercados/precios-mercados-tiempo-real"
            f"?start_date={yr}-{mo:02d}-01T00:00&end_date={yr}-{mo:02d}-{last_day:02d}T23:59&time_trunc=hour"
        )
        p = fetch_cached(url, f"ree_hourly_prices_{yr}_{mo:02d}.json", timeout=45, sleep_s=0.35)
        d = json.loads(p.read_text(encoding="utf-8"))
        for inc in d.get("included", []):
            sid = str(inc.get("id", ""))
            title = inc.get("attributes", {}).get("title", "")
            series_tag = "spot_eur_mwh" if sid == "600" or "Spot" in title else ("pvpc_eur_mwh" if sid == "1001" or "PVPC" in title else sid)
            for v in inc.get("attributes", {}).get("values", []):
                dt_str = v["datetime"]
                prc_rows.append({
                    "datetime": dt_str,
                    "year": int(dt_str[:4]),
                    "month": int(dt_str[5:7]),
                    "day": int(dt_str[8:10]),
                    "hour": int(dt_str[11:13]),
                    "series": series_tag,
                    "eur_mwh": float(v["value"]),
                })
    prc_long = pd.DataFrame(prc_rows)
    prc_w = prc_long.pivot_table(index=["datetime", "year", "month", "day", "hour"], columns="series", values="eur_mwh", aggfunc="mean").reset_index()
    prc_w.columns.name = None
    prc_w.to_csv(PROC / "spain_ree_hourly_prices_2024_2025.csv", index=False)
    print(f"  REE saved: monthly_gen={len(gen_df)} rows (2014-2025), hourly_prices={len(prc_w)} rows (2024 full={int((prc_w['year']==2024).sum())} hrs)")
    return gen_df, prc_w


def build_merged_europe_panel(owid: pd.DataFrame, prices: pd.DataFrame, ind_w: pd.DataFrame, trd_w: pd.DataFrame) -> None:
    print("[4/4] Merging European Grid, Price, Carbon, Trade & Industry Panel...")
    eu_isos = set(GEO2_TO_ISO3.values())
    eu_owid = owid[owid["iso_code"].isin(eu_isos)].rename(columns={"iso_code": "iso3"}).copy()
    panel = eu_owid.merge(prices, on=["iso3", "year"], how="left").merge(ind_w, on=["iso3", "year"], how="left").merge(trd_w, on=["iso3", "year"], how="left")
    panel = panel.sort_values(["iso3", "year"]).reset_index(drop=True)
    panel.to_csv(PROC / "europe_energy_grid_panel_2000_2025.csv", index=False)
    (PROC / "harvest_manifest.json").write_text(json.dumps({"sources": MANIFEST}, indent=2), encoding="utf-8")
    print(f"  Merged European panel saved: {len(panel)} rows across {panel['iso3'].nunique()} economies; {len(MANIFEST)} raw files cached.")


def main() -> None:
    owid = harvest_owid()
    prices, ind_w, trd_w = harvest_eurostat()
    harvest_spain_ree()
    build_merged_europe_panel(owid, prices, ind_w, trd_w)
    print("[DONE] Module 01 (#16 Energy, v2.0) completed cleanly.")


if __name__ == "__main__":
    main()
