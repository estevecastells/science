#!/usr/bin/env python3
"""
Module 01 (#17 Minimum Wages, Labor Duality & Youth Unemployment Audit):
Harvest 100% real public labor-market datasets from OECD (via DBnomics), Eurostat SDMX,
and Spain's Instituto Nacional de Estadística (INE EPA & EAES official API).

Official Sources:
  1. OECD DBnomics:
     - DSD_EARNINGS@MIN2AVE (Kaitz ratio: Minimum Wage / Median & Mean full-time earnings)
     - DSD_EARNINGS@DEC_I   (Wage dispersion ratios: P50/P10, P90/P10, P90/P50)
     - DSD_EPL@DF_EPL       (Employment Protection Legislation strictness: Regular vs Temporary)
     - DSD_TUD_CBC@DF_CBC   (Collective Bargaining Coverage % of employees)
  2. Eurostat SDMX-CSV:
     - earn_mw_cur          (Statutory nominal monthly minimum wages in EUR)
     - earn_mw_avgr2        (Minimum wage as % of median/mean earnings, B-N/B-S)
     - une_rt_a             (Annual unemployment rates: Total Y15-74 & Youth Y15-24)
     - lfsa_etpgan          (Temporary employees as % of total employees: Y15-64 & Y15-24)
     - edat_lfse_20         (NEET rate: Young people 15-29 neither in employment nor education)
  3. Spain INE Official JSON API (servicios.ine.es/wstempus):
     - 28191 (EAES Annual Salary Survey: Media, Mediana, P10, P25, P75, P90 by 17 CCAAs, 2008-2024)
     - 65319 (EPA Employed workers: Total, Full-time, Part-time by 17 CCAAs, quarterly)
     - 65334 (EPA Unemployment rate: Total, <25, 25+, 16-19, 20-24, 25-54, 55+ by 17 CCAAs)
     - 65328 (EPA Employees Total: Indefinite vs Temporary by 17 CCAAs)
     - 65329 (EPA Employees Private Sector: Indefinite vs Temporary by 17 CCAAs)
     - 65330 (EPA Employees Public Sector: Indefinite vs Temporary by 17 CCAAs)
     - 65194 (EPA National Employees granular contract breakdown incl. Indefinido Permanente vs Discontinuo)
     - 65195 (EPA Private-Sector National Employees granular breakdown incl. Fijo-Discontinuo)
     - 65159 (EPA Effective weekly hours worked)
     - 65178 (EPA Underemployed workers by contract type)
"""
from __future__ import annotations

import hashlib
import io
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

HEADERS = {"User-Agent": "OpenScienceLab-LaborAudit/1.0 (+https://github.com/estevecastells/science)"}

GEO2_TO_ISO3 = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "HR": "HRV", "CY": "CYP", "CZ": "CZE",
    "DK": "DNK", "EE": "EST", "FI": "FIN", "FR": "FRA", "DE": "DEU", "EL": "GRC",
    "HU": "HUN", "IE": "IRL", "IT": "ITA", "LV": "LVA", "LT": "LTU", "LU": "LUX",
    "MT": "MLT", "NL": "NLD", "PL": "POL", "PT": "PRT", "RO": "ROU", "SK": "SVK",
    "SI": "SVN", "ES": "ESP", "SE": "SWE", "NO": "NOR", "UK": "GBR", "CH": "CHE",
    "IS": "ISL", "TR": "TUR", "US": "USA",
}

CCAA_LIST = [
    "Andalucía", "Aragón", "Asturias, Principado de", "Balears, Illes", "Canarias",
    "Cantabria", "Castilla y León", "Castilla - La Mancha", "Cataluña",
    "Comunitat Valenciana", "Extremadura", "Galicia", "Madrid, Comunidad de",
    "Murcia, Región de", "Navarra, Comunidad Foral de", "País Vasco", "Rioja, La",
]

CCAA_SHORT = {
    "Andalucía": "Andalucía",
    "Aragón": "Aragón",
    "Asturias, Principado de": "Asturias",
    "Balears, Illes": "Baleares",
    "Canarias": "Canarias",
    "Cantabria": "Cantabria",
    "Castilla y León": "Castilla y León",
    "Castilla - La Mancha": "Castilla-La Mancha",
    "Cataluña": "Cataluña",
    "Comunitat Valenciana": "C. Valenciana",
    "Extremadura": "Extremadura",
    "Galicia": "Galicia",
    "Madrid, Comunidad de": "Madrid",
    "Murcia, Región de": "Murcia",
    "Navarra, Comunidad Foral de": "Navarra",
    "País Vasco": "País Vasco",
    "Rioja, La": "La Rioja",
}

# Official Spanish Statutory Minimum Wage (SMI, BOE Royal Decrees — 14 annual payments in EUR/yr)
SPAIN_SMI_ANNUAL_EUR = {
    2008: 8400.00,    # 600.00 x 14 (RD 1763/2007)
    2009: 8736.00,    # 624.00 x 14 (RD 2128/2008)
    2010: 8866.20,    # 633.30 x 14 (RD 2030/2009)
    2011: 8979.60,    # 641.40 x 14 (RD 1795/2010)
    2012: 8979.60,    # 641.40 x 14 (RD 1888/2011)
    2013: 9034.20,    # 645.30 x 14 (RD 1717/2012)
    2014: 9034.20,    # 645.30 x 14 (RD 1046/2013)
    2015: 9080.40,    # 648.60 x 14 (RD 1106/2014)
    2016: 9172.80,    # 655.20 x 14 (RD 1171/2015)
    2017: 9907.80,    # 707.70 x 14 (RD 742/2016)
    2018: 10302.60,   # 735.90 x 14 (RD 1077/2017)
    2019: 12600.00,   # 900.00 x 14 (+22.3% RD 1462/2018)
    2020: 13300.00,   # 950.00 x 14 (RD 231/2020)
    2021: 13370.00,   # Calendar-year effective avg: 8/12 x 13,300 + 4/12 x 13,510 (RD 817/2021 eff. Sep 1, 2021)
    2022: 14000.00,   # 1000.00 x 14 (RD 152/2022)
    2023: 15120.00,   # 1080.00 x 14 (RD 99/2023)
    2024: 15876.00,   # 1134.00 x 14 (RD 145/2024)
    2025: 16576.00,   # 1184.00 x 14 (+60.9% vs 2018, RD 87/2025)
    2026: 17094.00,   # 1221.00 x 14 (+65.9% vs 2018)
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


def fetch_dbnomics_dataset(provider: str, dataset: str, filename: str) -> list[dict[str, Any]]:
    dest = RAW / filename
    if dest.exists() and dest.stat().st_size > 0:
        docs = json.loads(dest.read_text(encoding="utf-8"))
        data = dest.read_bytes()
        MANIFEST[filename] = {
            "url": f"https://api.db.nomics.world/v22/series/{provider}/{dataset}?observations=1",
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        return docs

    all_docs = []
    offset = 0
    limit = 200
    base_url = f"https://api.db.nomics.world/v22/series/{provider}/{dataset}"
    while True:
        r = requests.get(base_url, params={"observations": 1, "limit": limit, "offset": offset}, headers=HEADERS, timeout=60)
        r.raise_for_status()
        j = r.json()
        batch = j["series"]["docs"]
        all_docs.extend(batch)
        num_found = j["series"]["num_found"]
        offset += len(batch)
        if offset >= num_found or not batch:
            break
        time.sleep(0.2)
    dest.write_text(json.dumps(all_docs), encoding="utf-8")
    data = dest.read_bytes()
    MANIFEST[filename] = {
        "url": f"{base_url}?observations=1",
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    return all_docs


def harvest_oecd_dbnomics() -> pd.DataFrame:
    print("[1/4] Harvesting OECD Labor Market Datasets via DBnomics (Kaitz MW, P50/P10, EPL, CBC)...")
    # 1. Minimum wage to median/mean (MIN2AVE)
    docs_mw = fetch_dbnomics_dataset("OECD", "DSD_EARNINGS@MIN2AVE", "oecd_min2ave.json")
    rows_mw = []
    for d in docs_mw:
        dim = d.get("dimensions", {})
        iso3 = dim.get("REF_AREA")
        agg = dim.get("AGGREGATION_OPERATION")
        if agg not in {"MEDIAN", "MEAN"}:
            continue
        col = "oecd_kaitz_median_pct" if agg == "MEDIAN" else "oecd_kaitz_mean_pct"
        for per, val in zip(d.get("period", []), d.get("value", [])):
            if val is None or val == "NA":
                continue
            try:
                yr = int(str(per)[:4])
                v = float(val)
                # Convert ratio (0.55) vs percentage (55.0) consistently to %
                if v <= 1.5:
                    v *= 100.0
                if 1995 <= yr <= 2025:
                    rows_mw.append({"iso3": iso3, "year": yr, "metric": col, "value": v})
            except Exception:
                pass
    df_mw = pd.DataFrame(rows_mw).pivot_table(index=["iso3", "year"], columns="metric", values="value", aggfunc="mean").reset_index()

    # 2. Earnings decile ratios (DEC_I: D5_1 = P50/P10, D9_1 = P90/P10, D9_5 = P90/P50, SEX = _T)
    docs_dec = fetch_dbnomics_dataset("OECD", "DSD_EARNINGS@DEC_I", "oecd_dec_i.json")
    rows_dec = []
    for d in docs_dec:
        dim = d.get("dimensions", {})
        if dim.get("SEX") != "_T":
            continue
        agg = dim.get("AGGREGATION_OPERATION")
        if agg not in {"D5_1", "D9_1", "D9_5"}:
            continue
        iso3 = dim.get("REF_AREA")
        col = {"D5_1": "oecd_p50_p10_ratio", "D9_1": "oecd_p90_p10_ratio", "D9_5": "oecd_p90_p50_ratio"}[agg]
        for per, val in zip(d.get("period", []), d.get("value", [])):
            if val is None or val == "NA":
                continue
            try:
                yr = int(str(per)[:4])
                if 1995 <= yr <= 2025:
                    rows_dec.append({"iso3": iso3, "year": yr, "metric": col, "value": float(val)})
            except Exception:
                pass
    df_dec = pd.DataFrame(rows_dec).pivot_table(index=["iso3", "year"], columns="metric", values="value", aggfunc="mean").reset_index()

    # 3. Employment Protection Legislation (DF_EPL: EPL_R regular, EPL_T temporary, EPL_OV overall)
    docs_epl = fetch_dbnomics_dataset("OECD", "DSD_EPL@DF_EPL", "oecd_epl.json")
    rows_epl = []
    for d in docs_epl:
        dim = d.get("dimensions", {})
        meas = dim.get("MEASURE")
        ver = dim.get("VERSION")
        iso3 = dim.get("REF_AREA")
        # VERSION1 has longest continuous series (1985-2019); VERSION3/4 cover 2008-2019
        if meas in {"EPL_OV", "EPL_R", "EPL_T", "EPL_CD"} and ver in {"VERSION1", "VERSION3", "VERSION4"}:
            col = f"oecd_{meas.lower()}_{ver.lower()}"
            for per, val in zip(d.get("period", []), d.get("value", [])):
                if val is None or val == "NA":
                    continue
                try:
                    yr = int(str(per)[:4])
                    if 1995 <= yr <= 2025:
                        rows_epl.append({"iso3": iso3, "year": yr, "metric": col, "value": float(val)})
                except Exception:
                    pass
    df_epl = pd.DataFrame(rows_epl).pivot_table(index=["iso3", "year"], columns="metric", values="value", aggfunc="mean").reset_index()
    # Best available regular (EPL_R) and temporary (EPL_T) indices per country-year (preferring VERSION1 for long continuity, falling back to VERSION3/4)
    for base_m, out_c in [("oecd_epl_r", "oecd_epl_regular"), ("oecd_epl_t", "oecd_epl_temp"), ("oecd_epl_ov", "oecd_epl_overall")]:
        cands = [c for c in [f"{base_m}_version1", f"{base_m}_version3", f"{base_m}_version4"] if c in df_epl.columns]
        if cands:
            s = df_epl[cands[0]].copy()
            for c in cands[1:]:
                s = s.combine_first(df_epl[c])
            df_epl[out_c] = s
    if "oecd_epl_regular" in df_epl.columns and "oecd_epl_temp" in df_epl.columns:
        df_epl["oecd_epl_duality_gap"] = df_epl["oecd_epl_regular"] - df_epl["oecd_epl_temp"]
    elif "oecd_epl_overall" in df_epl.columns and "oecd_epl_temp" in df_epl.columns:
        df_epl["oecd_epl_regular"] = df_epl["oecd_epl_overall"]
        df_epl["oecd_epl_duality_gap"] = df_epl["oecd_epl_overall"] - df_epl["oecd_epl_temp"]

    if "oecd_epl_r_version4" in df_epl.columns and "oecd_epl_t_version4" in df_epl.columns:
        df_epl["oecd_epl_regular_v4"] = df_epl["oecd_epl_r_version4"]
        df_epl["oecd_epl_temp_v4"] = df_epl["oecd_epl_t_version4"]
        df_epl["oecd_epl_duality_gap_v4"] = df_epl["oecd_epl_regular_v4"] - df_epl["oecd_epl_temp_v4"]

    # 4. Collective Bargaining Coverage (DF_CBC)
    docs_cbc = fetch_dbnomics_dataset("OECD", "DSD_TUD_CBC@DF_CBC", "oecd_cbc.json")
    rows_cbc = []
    for d in docs_cbc:
        iso3 = d.get("dimensions", {}).get("REF_AREA")
        for per, val in zip(d.get("period", []), d.get("value", [])):
            if val is None or val == "NA":
                continue
            try:
                yr = int(str(per)[:4])
                if 1995 <= yr <= 2025:
                    rows_cbc.append({"iso3": iso3, "year": yr, "oecd_cbc_pct": float(val)})
            except Exception:
                pass
    df_cbc = pd.DataFrame(rows_cbc).groupby(["iso3", "year"], as_index=False)["oecd_cbc_pct"].mean()

    oecd = df_mw.merge(df_dec, on=["iso3", "year"], how="outer")
    keep_epl = [c for c in [
        "iso3", "year", "oecd_epl_regular", "oecd_epl_temp", "oecd_epl_overall", "oecd_epl_duality_gap",
        "oecd_epl_regular_v4", "oecd_epl_temp_v4", "oecd_epl_duality_gap_v4",
    ] if c in df_epl.columns]
    oecd = oecd.merge(df_epl[keep_epl], on=["iso3", "year"], how="outer").merge(df_cbc, on=["iso3", "year"], how="outer")
    oecd.to_csv(PROC / "oecd_labor_institutions_panel.csv", index=False)
    print(f"  OECD saved: {len(oecd)} rows across {oecd['iso3'].nunique()} countries (EPL cols={keep_epl[2:]})")
    return oecd


def harvest_eurostat() -> pd.DataFrame:
    print("[2/4] Harvesting Eurostat Minimum Wages, Unemployment (<25 & 15-74), Temp Share & NEET...")
    urls = {
        "mw_cur": ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/earn_mw_cur/S.EUR.?format=SDMX-CSV&startPeriod=2000", "eurostat_earn_mw_cur.csv"),
        "mw_avg": ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/earn_mw_avgr2/A.PC.B-N..?format=SDMX-CSV&startPeriod=2005", "eurostat_earn_mw_avgr2.csv"),
        "une": ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/une_rt_a/A.Y15-24+Y15-74.PC_ACT.T.?format=SDMX-CSV&startPeriod=2000", "eurostat_une_rt_a.csv"),
        "tmp": ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/lfsa_etpgan/A.PC.T.Y15-24+Y15-64.TOTAL.?format=SDMX-CSV&startPeriod=2000", "eurostat_lfsa_etpgan.csv"),
        "neet": ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/edat_lfse_20/A.T.Y15-29.NO_FE_NO_NFE.NEMP.PC.?format=SDMX-CSV&startPeriod=2005", "eurostat_edat_lfse_20.csv"),
    }
    paths = {k: fetch_cached(u, fn, timeout=45) for k, (u, fn) in urls.items()}

    def load_es(p: Path) -> pd.DataFrame:
        df = pd.read_csv(p)
        df = df[df["geo"].isin(GEO2_TO_ISO3)].copy()
        df["iso3"] = df["geo"].map(GEO2_TO_ISO3)
        df["year"] = df["TIME_PERIOD"].astype(str).str.slice(0, 4).astype(int)
        df["val"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
        return df.dropna(subset=["val"])

    # MW nominal EUR/month (annualized mean of S1 & S2)
    mw = load_es(paths["mw_cur"]).groupby(["iso3", "year"], as_index=False)["val"].mean().rename(columns={"val": "es_mw_eur_month"})

    # MW % of mean/median (B-N)
    mwa = load_es(paths["mw_avg"])
    mwa_med = mwa[mwa["indic_se"].str.contains("MED", na=False)].groupby(["iso3", "year"], as_index=False)["val"].mean().rename(columns={"val": "es_mw_pct_median"})
    mwa_mn = mwa[mwa["indic_se"].str.contains("MEAN", na=False)].groupby(["iso3", "year"], as_index=False)["val"].mean().rename(columns={"val": "es_mw_pct_mean"})

    # Unemployment: Youth (Y15-24) & Total (Y15-74)
    une = load_es(paths["une"])
    une_w = une.pivot_table(index=["iso3", "year"], columns="age", values="val", aggfunc="mean").reset_index().rename(
        columns={"Y15-24": "es_unemp_youth_pct", "Y15-74": "es_unemp_total_pct"}
    )

    # Temp share: Youth (Y15-24) & Prime/Total (Y15-64)
    tmp = load_es(paths["tmp"])
    tmp_w = tmp.pivot_table(index=["iso3", "year"], columns="age", values="val", aggfunc="mean").reset_index().rename(
        columns={"Y15-24": "es_temp_youth_pct", "Y15-64": "es_temp_total_pct"}
    )

    # NEET (Y15-29)
    neet = load_es(paths["neet"]).groupby(["iso3", "year"], as_index=False)["val"].mean().rename(columns={"val": "es_neet_15_29_pct"})

    es = une_w.merge(tmp_w, on=["iso3", "year"], how="outer").merge(neet, on=["iso3", "year"], how="outer").merge(mw, on=["iso3", "year"], how="outer").merge(mwa_med, on=["iso3", "year"], how="outer").merge(mwa_mn, on=["iso3", "year"], how="outer")
    es.to_csv(PROC / "eurostat_labor_panel_2000_2025.csv", index=False)
    print(f"  Eurostat saved: {len(es)} rows across {es['iso3'].nunique()} economies (max yr={es['year'].max()})")
    return es


def parse_ine_quarterly_period(fk_periodo: int) -> int:
    # INE EPA quarterly FK_Periodo: 19=T1, 20=T2, 21=T3, 22=T4
    return {19: 1, 20: 2, 21: 3, 22: 4}.get(int(fk_periodo), 0)


def harvest_spain_ine() -> None:
    print("[3/4] Harvesting Spain INE Official EAES Wages & EPA Labor Market Tables (2014-2026)...")
    ine_tables = {
        "eaes_28191": ("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/28191?nult=16", "ine_28191_eaes_ccaa_wages.json"),
        "emp_65319": ("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/65319?nult=52", "ine_65319_epa_emp_ccaa.json"),
        "une_65334": ("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/65334?nult=52", "ine_65334_epa_unemp_ccaa.json"),
        "con_tot_65328": ("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/65328?nult=52", "ine_65328_epa_contract_tot_ccaa.json"),
        "con_prv_65329": ("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/65329?nult=52", "ine_65329_epa_contract_prv_ccaa.json"),
        "con_pub_65330": ("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/65330?nult=52", "ine_65330_epa_contract_pub_ccaa.json"),
        "nat_tot_65194": ("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/65194?nult=52", "ine_65194_epa_nat_contract_detail.json"),
        "nat_prv_65195": ("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/65195?nult=52", "ine_65195_epa_prv_contract_detail.json"),
        "hrs_65159": ("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/65159?nult=52", "ine_65159_epa_effective_hours.json"),
        "sub_65178": ("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/65178?nult=52", "ine_65178_epa_underemployment.json"),
    }
    paths = {k: fetch_cached(u, fn, timeout=60, sleep_s=0.35) for k, (u, fn) in ine_tables.items()}

    # A. EAES Regional Wages (28191): Ambos sexos + Dato base + (Media, Mediana, Percentil 10, Cuartil inferior, Cuartil superior, Percentil 90)
    d_eaes = json.loads(paths["eaes_28191"].read_text(encoding="utf-8"))
    eaes_rows = []
    metric_map = {
        "Media.": "mean_eur",
        "Mediana.": "median_eur",
        "Percentil 10.": "p10_eur",
        "Cuartil inferior.": "p25_eur",
        "Cuartil superior.": "p75_eur",
        "Percentil 90.": "p90_eur",
    }
    for s in d_eaes:
        nm = s["Nombre"].strip()
        if "Ambos sexos." not in nm or "Dato base." not in nm:
            continue
        region = "Total Nacional" if "Total Nacional." in nm else next((c for c in CCAA_LIST if f"{c}." in nm), None)
        if not region:
            continue
        metric = next((v for k, v in metric_map.items() if nm.endswith(k)), None)
        if not metric:
            continue
        for pt in s.get("Data", []):
            if pt.get("Valor") is None:
                continue
            eaes_rows.append({"region": CCAA_SHORT.get(region, region), "year": int(pt["Anyo"]), "metric": metric, "value": float(pt["Valor"])})
    eaes_w = pd.DataFrame(eaes_rows).pivot_table(index=["region", "year"], columns="metric", values="value", aggfunc="mean").reset_index()
    eaes_w["smi_annual_eur"] = eaes_w["year"].map(SPAIN_SMI_ANNUAL_EUR)
    eaes_w["kaitz_median_pct"] = 100.0 * eaes_w["smi_annual_eur"] / eaes_w["median_eur"]
    eaes_w["kaitz_p25_pct"] = 100.0 * eaes_w["smi_annual_eur"] / eaes_w["p25_eur"]
    eaes_w["p50_p10_ratio"] = eaes_w["median_eur"] / eaes_w["p10_eur"]
    eaes_w.to_csv(PROC / "spain_eaes_ccaa_wages_2008_2024.csv", index=False)

    # B. CCAA Quarterly Labor Panel (65319 emp, 65334 unemp, 65328/65329/65330 temp shares)
    def extract_ccaa_series(path: Path, rules: list[tuple[str, Any]]) -> pd.DataFrame:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for s in data:
            nm = s["Nombre"].strip()
            if "Hombres." in nm or "Mujeres." in nm:
                continue
            region = "Total Nacional" if "Total Nacional." in nm else next((c for c in CCAA_LIST if f"{c}." in nm), None)
            if not region:
                continue
            for col_name, fn_match in rules:
                if fn_match(nm):
                    for pt in s.get("Data", []):
                        if pt.get("Valor") is None:
                            continue
                        q = parse_ine_quarterly_period(pt["FK_Periodo"])
                        if q > 0:
                            rows.append({"region": CCAA_SHORT.get(region, region), "year": int(pt["Anyo"]), "quarter": q, "metric": col_name, "value": float(pt["Valor"])})
        if not rows:
            return pd.DataFrame(columns=["region", "year", "quarter"])
        return pd.DataFrame(rows).pivot_table(index=["region", "year", "quarter"], columns="metric", values="value", aggfunc="mean").reset_index()

    df_emp = extract_ccaa_series(paths["emp_65319"], [
        ("emp_total_k", lambda nm: ". Total. Valor absoluto." in nm),
        ("emp_fulltime_k", lambda nm: "Jornada a tiempo completo. Valor absoluto." in nm),
        ("emp_parttime_k", lambda nm: "Jornada a tiempo parcial. Valor absoluto." in nm),
        ("emp_parttime_pct", lambda nm: "Jornada a tiempo parcial. Porcentaje." in nm),
    ])
    df_une = extract_ccaa_series(paths["une_65334"], [
        ("unemp_total_pct", lambda nm: nm.endswith("Total.") and "Ambos sexos." in nm and "25" not in nm and "16" not in nm and "20" not in nm and "55" not in nm),
        ("unemp_youth_lt25_pct", lambda nm: "Menores de 25 años." in nm),
        ("unemp_25plus_pct", lambda nm: "25 y más años." in nm),
        ("unemp_16_19_pct", lambda nm: "De 16 a 19 años." in nm),
        ("unemp_20_24_pct", lambda nm: "De 20 a 24 años." in nm),
    ])
    df_ctot = extract_ccaa_series(paths["con_tot_65328"], [
        ("sal_total_k", lambda nm: ". Total. Valor absoluto." in nm and "indefinida" not in nm and "Temporal" not in nm),
        ("temp_total_pct", lambda nm: "Temporal: Total. Porcentaje." in nm),
    ])
    df_cprv = extract_ccaa_series(paths["con_prv_65329"], [
        ("temp_private_pct", lambda nm: "Temporal: Total. Porcentaje." in nm),
    ])
    df_cpub = extract_ccaa_series(paths["con_pub_65330"], [
        ("temp_public_pct", lambda nm: "Temporal: Total. Porcentaje." in nm),
    ])

    ccaa_q = df_emp.merge(df_une, on=["region", "year", "quarter"], how="outer").merge(df_ctot, on=["region", "year", "quarter"], how="outer").merge(df_cprv, on=["region", "year", "quarter"], how="outer").merge(df_cpub, on=["region", "year", "quarter"], how="outer")
    ccaa_q = ccaa_q.sort_values(["region", "year", "quarter"]).reset_index(drop=True)
    ccaa_q.to_csv(PROC / "spain_epa_ccaa_quarterly_2013_2026.csv", index=False)

    # C. National Granular Contract Breakdown (65194 Total & 65195 Private: Permanente vs Discontinuo vs Temporal + Hours + Underemployment)
    def extract_nat_series(path: Path, rules: list[tuple[str, Any]]) -> pd.DataFrame:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for s in data:
            nm = s["Nombre"].strip()
            if "Ambos sexos." not in nm or "Total Nacional." not in nm:
                continue
            for col_name, fn_match in rules:
                if fn_match(nm):
                    for pt in s.get("Data", []):
                        if pt.get("Valor") is None:
                            continue
                        q = parse_ine_quarterly_period(pt["FK_Periodo"])
                        if q > 0:
                            rows.append({"year": int(pt["Anyo"]), "quarter": q, "metric": col_name, "value": float(pt["Valor"])})
        if not rows:
            return pd.DataFrame(columns=["year", "quarter"])
        return pd.DataFrame(rows).pivot_table(index=["year", "quarter"], columns="metric", values="value", aggfunc="mean").reset_index()

    nat_tot = extract_nat_series(paths["nat_tot_65194"], [
        ("tot_sal_k", lambda nm: ". Ambos sexos. Total. Valor absoluto." in nm),
        ("tot_indef_k", lambda nm: "De duración indefinida: Total. Valor absoluto." in nm),
        ("tot_indef_perm_k", lambda nm: "Permanente a lo largo del tiempo. Valor absoluto." in nm),
        ("tot_indef_disc_k", lambda nm: "Discontinuo. Valor absoluto." in nm),
        ("tot_temp_k", lambda nm: "Temporal: Total. Valor absoluto." in nm),
        ("tot_temp_obra_k", lambda nm: "obra o servicio determinado. Valor absoluto." in nm),
        ("tot_temp_eventual_k", lambda nm: "Eventual por circunstancias" in nm and "Valor absoluto." in nm),
        ("tot_temp_estacional_k", lambda nm: "Estacional o de temporada. Valor absoluto." in nm),
        ("tot_temp_sust_k", lambda nm: "Cubre la ausencia" in nm and "Valor absoluto." in nm),
    ])
    nat_prv = extract_nat_series(paths["nat_prv_65195"], [
        ("prv_sal_k", lambda nm: ". Ambos sexos. Total. Valor absoluto." in nm),
        ("prv_indef_k", lambda nm: "De duración indefinida: Total. Valor absoluto." in nm),
        ("prv_indef_perm_k", lambda nm: "Permanente a lo largo del tiempo. Valor absoluto." in nm),
        ("prv_indef_disc_k", lambda nm: "Discontinuo. Valor absoluto." in nm),
        ("prv_temp_k", lambda nm: "Temporal: Total. Valor absoluto." in nm),
    ])
    nat_hrs = extract_nat_series(paths["hrs_65159"], [
        ("eff_weekly_hours_all", lambda nm: ". Ambos sexos. Total. Total. Ocupados. Hayan o no trabajado" in nm),
        ("eff_weekly_hours_salaried", lambda nm: ". Ambos sexos. Asalariados : Total. Total. Ocupados. Hayan o no trabajado" in nm),
        ("eff_weekly_hours_private", lambda nm: ". Ambos sexos. Asalariado sector privado. Total. Ocupados. Hayan o no trabajado" in nm),
        ("eff_weekly_hours_public", lambda nm: ". Ambos sexos. Asalariado sector público. Total. Ocupados. Hayan o no trabajado" in nm),
        ("eff_weekly_hours_manufacturing", lambda nm: ". Ambos sexos. Total. Industria manufacturera. Ocupados. Hayan o no trabajado" in nm),
        ("eff_weekly_hours_hospitality", lambda nm: ". Ambos sexos. Total. Hostelería. Ocupados. Hayan o no trabajado" in nm),
        ("eff_weekly_hours_agriculture", lambda nm: ". Ambos sexos. Total. Agricultura, ganadería, silvicultura y pesca. Ocupados. Hayan o no trabajado" in nm),
        ("eff_weekly_hours_public_admin", lambda nm: ". Ambos sexos. Total. Administración Pública y defensa; Seguridad Social obligatoria. Ocupados. Hayan o no trabajado" in nm),
    ])
    nat_sub = extract_nat_series(paths["sub_65178"], [
        ("underemp_total_k", lambda nm: ". Ambos sexos. Total. Total. Valor absoluto." in nm),
        ("underemp_indef_k", lambda nm: ". Ambos sexos. Indefinido. Total. Valor absoluto." in nm),
        ("underemp_temp_k", lambda nm: ". Ambos sexos. Temporal. Total. Valor absoluto." in nm),
    ])

    nat_q = nat_tot.merge(nat_prv, on=["year", "quarter"], how="outer").merge(nat_hrs, on=["year", "quarter"], how="outer").merge(nat_sub, on=["year", "quarter"], how="outer")
    nat_q = nat_q.sort_values(["year", "quarter"]).reset_index(drop=True)
    nat_q.to_csv(PROC / "spain_epa_national_duality_quarterly_2013_2026.csv", index=False)
    print(f"  Spain INE saved: eaes={len(eaes_w)} rows (yrs={eaes_w['year'].min()}-{eaes_w['year'].max()}), ccaa_q={len(ccaa_q)} rows, nat_q={len(nat_q)} rows (max yr={nat_q['year'].max()})")


def harvest_worldbank_ilo() -> pd.DataFrame:
    print("[4/5] Harvesting World Bank / ILO Labor & Real GDP Growth Benchmarks for uniform 2000-2025 OECD coverage...")
    indicators = {
        "SL.UEM.1524.ZS": ("wb_unemp_youth_ilo_pct", "wb_sl_uem_1524_zs.json"),
        "SL.UEM.TOTL.ZS": ("wb_unemp_total_ilo_pct", "wb_sl_uem_totl_zs.json"),
        "SL.EMP.TOTL.SP.ZS": ("wb_emp_pop_15plus_pct", "wb_sl_emp_totl_sp_zs.json"),
        "NY.GDP.MKTP.KD.ZG": ("wb_real_gdp_growth_pct", "wb_ny_gdp_mktp_kd_zg.json"),
    }
    dfs = []
    for ind, (col, fn) in indicators.items():
        url = f"https://api.worldbank.org/v2/country/all/indicator/{ind}?format=json&per_page=20000&date=1995:2025"
        p = fetch_cached(url, fn, timeout=60, sleep_s=0.25)
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows = []
        if isinstance(raw, list) and len(raw) >= 2 and isinstance(raw[1], list):
            for rec in raw[1]:
                iso3 = rec.get("countryiso3code")
                val = rec.get("value")
                yr = rec.get("date")
                if iso3 and len(iso3) == 3 and val is not None and yr is not None:
                    rows.append({"iso3": iso3, "year": int(yr), col: float(val)})
        dfs.append(pd.DataFrame(rows))
    wb = dfs[0]
    for d in dfs[1:]:
        wb = wb.merge(d, on=["iso3", "year"], how="outer")
    print(f"  World Bank ILO/GDP saved: {len(wb)} rows across {wb['iso3'].nunique()} ISO3 codes (max yr={wb['year'].max()})")
    return wb


def build_merged_oecd_eu_panel(oecd: pd.DataFrame, es: pd.DataFrame, wb: pd.DataFrame) -> None:
    print("[5/5] Merging Cross-National OECD & EU-27 Labor Market Panel (strictly separating pure sources)...")
    keep_iso = set(oecd["iso3"].dropna().unique()) | set(es["iso3"].dropna().unique())
    wb_sub = wb[wb["iso3"].isin(keep_iso)].copy()
    panel = oecd.merge(es, on=["iso3", "year"], how="outer").merge(wb_sub, on=["iso3", "year"], how="outer")
    panel = panel.sort_values(["iso3", "year"]).reset_index(drop=True)
    # Cross-sectional display convenience columns (2022-2024 EU=Eurostat, non-EU=WB/ILO);
    # Module 02 2WFE NEVER splices providers mid-series: it uses strictly pure wb_unemp_* or pure es_unemp_* and pure oecd_kaitz_median_pct!
    panel["kaitz_median_oecd_pure_pct"] = panel["oecd_kaitz_median_pct"]
    panel["unemp_youth_cs_pct"] = panel["es_unemp_youth_pct"].combine_first(panel.get("wb_unemp_youth_ilo_pct"))
    panel["unemp_total_cs_pct"] = panel["es_unemp_total_pct"].combine_first(panel.get("wb_unemp_total_ilo_pct"))
    panel.to_csv(PROC / "oecd_eu_labor_panel_1995_2025.csv", index=False)
    (PROC / "harvest_manifest.json").write_text(json.dumps({"sources": MANIFEST}, indent=2), encoding="utf-8")
    print(f"  Merged panel saved: {len(panel)} rows across {panel['iso3'].nunique()} economies; {len(MANIFEST)} raw files cached.")


def main() -> None:
    oecd = harvest_oecd_dbnomics()
    es = harvest_eurostat()
    harvest_spain_ine()
    wb = harvest_worldbank_ilo()
    build_merged_oecd_eu_panel(oecd, es, wb)
    print("[DONE] Module 01 (#17 Minimum Wage & Labor Duality) completed cleanly.")


if __name__ == "__main__":
    main()
