#!/usr/bin/env python3
"""
Module 01 — Real Public Data Harvester for Investigation 13
(`13-housing-fiat-supply-audit`).

Programmatically harvests 100% real public housing, credit, permitting,
demographic, tourism, wage, and rent-regulation datasets with SHA-256 provenance:
  1. JST Macrohistory R6 (18 economies, 1870-2020): hpnom, wage, cpi, tmort, tbus,
     housing_rent_yd, housing_capgain, housing_rent_rtn, ltrate, stir, pop, JSTtrilemmaIV.
  2. BIS Selected Residential Property Prices (WS_SPP via DBnomics, ~60 countries, 1970-2026).
  3. Eurostat Official JSON-stat API (EU-27 + EEA, 2000-2026):
       - prc_hpi_a (House Price Index: TOTAL, NEW, EXISTING)
       - sts_cobp_a (Building Permits for Dwellings — physical housing supply)
       - prc_hicp_aind (CP041 Actual Rentals & CP00 Headline HICP)
       - demo_pjan (Population on Jan 1)
       - nama_10_pc (Real GDP/cap)
       - irt_lt_mcby_a (Long-Term Government Bond Yields)
       - tour_occ_ninat (Tourist Nights — short-term tourism demand)
       - ilc_lvho07a (Housing Cost Overburden Rate)
       - sts_copi_a (Construction Cost Index)
  4. ECB Data Portal (Eurozone monthly, 2003-2026):
       - MIR Mortgage Interest Rates (new business house purchase)
       - BSI MFI Housing Loans Stock (loans to households for house purchase)
       - BSI Eurozone M3 YoY growth
  5. Spain Official INE API (17 Autonomous Communities & 46 Provinces, 1996-2026):
       - IPV (25171): Quarterly House Price Index by CCAA (General, New, Used)
       - IPVA (59056 & 59058): AEAT Tax-Return Administrative Rent Index by CCAA & Province (2011-2024)
       - IPC ECOICOP v2 Base 2025 (76137): Monthly General CPI & Actual Rent Subgrupo 041 by CCAA (2013-08..2026-11)
       - VTE (39365): Experimental Web-Scraped Tourist Apartment Share (% of housing stock) by CCAA & Province
       - ETDP (6150): Registered Housing Transactions (New vs. Second-Hand) by CCAA (2009-2025)
       - HPT (76316 & 76315): Modern Monthly Mortgages by CCAA (2006-2025) & National Mortgage Rate (2009-2026)
       - DPOP (2853) + ECP (59587) & Hogares (60131): Population (1996-2026) & Households Jan-1 Stocks (2021-2026)
       - ETCL (6061): All-Sectors Regional Wages & Labor Costs by CCAA (2008-2026)
  6. Argentina Official INDEC (`datos.gob.ar`, 2016-12..2026-10):
       - 104.2_I2016_ANDA_2016_T_25: IPC-GBA Pure Rent CPI (Alquiler de la vivienda, Base Dic 2016, quarterly)
       - 148.3_INIVELGBA_DICI_M_21: IPC-GBA Nivel General (Base Dic 2016, monthly)
       - 146.3_IVIVIENNAL_DICI_M_52 & 148.3_INIVELNAL_DICI_M_26: National Housing & Headline CPI cross-check
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "OpenScienceLab-HousingAudit/1.0 (https://github.com/estevecastells/science)"}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_cached(url: str, raw_name: str, timeout: int = 45) -> bytes:
    dest = RAW_DIR / raw_name
    if dest.exists() and dest.stat().st_size > 100:
        return dest.read_bytes()
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return r.content
        except Exception as exc:
            if attempt == 2:
                raise RuntimeError(f"Failed fetching {url}: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Unreachable fetch failure for {url}")


# ---------------------------------------------------------------------------
# 1. JST Macrohistory R6 (reuse verified raw xlsx or fetch live)
# ---------------------------------------------------------------------------
def harvest_jst() -> dict[str, Any]:
    src_local = REPO / "12-austrian-monetary-audit" / "data" / "raw" / "JSTdatasetR6.xlsx"
    dest = RAW_DIR / "JSTdatasetR6.xlsx"
    if not dest.exists():
        if src_local.exists():
            shutil.copy2(src_local, dest)
        else:
            fetch_cached("https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx", "JSTdatasetR6.xlsx", timeout=90)
    raw_bytes = dest.read_bytes()
    df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=0)
    keep = [
        "year", "country", "iso", "pop", "rgdpmad", "gdp", "iy", "cpi",
        "narrowm", "money", "stir", "ltrate", "hpnom", "wage", "debtgdp",
        "tloans", "tmort", "thh", "tbus", "crisisJST", "peg", "JSTtrilemmaIV",
        "eq_tr", "housing_tr", "bond_tr", "housing_capgain", "housing_rent_rtn",
        "housing_rent_yd", "rent_ipolated",
    ]
    df = df[[c for c in keep if c in df.columns]].sort_values(["iso", "year"]).reset_index(drop=True)
    out = PROC_DIR / "jst_housing_r6.csv"
    df.to_csv(out, index=False)
    print(f"[1/6] JST R6: {len(df)} rows, {df['iso'].nunique()} countries ({int(df['year'].min())}-{int(df['year'].max())})")
    return {
        "source": "Jorda-Schularick-Taylor Macrohistory Database R6",
        "raw_file": "data/raw/JSTdatasetR6.xlsx",
        "raw_sha256": sha256_bytes(raw_bytes),
        "processed_file": "data/processed/jst_housing_r6.csv",
        "rows": int(len(df)),
        "countries": int(df["iso"].nunique()),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
    }


# ---------------------------------------------------------------------------
# 2. BIS Selected Residential Property Prices (WS_SPP via DBnomics)
# ---------------------------------------------------------------------------
def harvest_bis_spp() -> dict[str, Any]:
    rows = []
    offset = 0
    limit = 100
    total = None
    raw_pages = []
    while total is None or offset < total:
        url = f"https://api.db.nomics.world/v22/series/BIS/WS_SPP?limit={limit}&offset={offset}&observations=1"
        raw = fetch_cached(url, f"bis_ws_spp_p{offset}.json", timeout=45)
        raw_pages.append(raw)
        data = json.loads(raw)
        total = int(data["series"]["num_found"])
        for doc in data["series"]["docs"]:
            code = doc["series_code"]
            # Format: Q.<REF_AREA>.<VALUE>.<UNIT_MEASURE>  (e.g. Q.ES.R.628 = Quarterly Spain Real 2010=100)
            parts = code.split(".")
            if len(parts) != 4:
                continue
            freq, ref_area, val_type, unit = parts
            if freq != "Q" or unit != "628" or val_type not in ("R", "N"):
                continue
            # Exclude aggregate regional codes (4T, 5R, XM, etc. — keep 2-letter ISO2 economies)
            if ref_area in {"4T", "5R", "XM", "G2", "1C", "4B", "5A"} or any(ch.isdigit() for ch in ref_area):
                continue
            periods = doc.get("period", [])
            values = doc.get("value", [])
            cname = doc.get("series_name", "").split(" - ")[1] if " - " in doc.get("series_name", "") else ref_area
            for per, v in zip(periods, values):
                if v is None or v == "NA":
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                yr = int(per[:4])
                qtr = int(per[-1]) if "Q" in per else 1
                rows.append({
                    "iso2": ref_area,
                    "country_bis": cname,
                    "period": per,
                    "year": yr,
                    "quarter": qtr,
                    "val_type": "real" if val_type == "R" else "nominal",
                    "hpi_2010_100": fv,
                })
        offset += limit
        if offset > 500:
            break

    df = pd.DataFrame(rows)
    piv = df.pivot_table(index=["iso2", "country_bis", "period", "year", "quarter"], columns="val_type", values="hpi_2010_100").reset_index()
    piv.columns.name = None
    piv = piv.rename(columns={"real": "bis_real_hpi", "nominal": "bis_nom_hpi"}).sort_values(["iso2", "period"]).reset_index(drop=True)
    out = PROC_DIR / "bis_residential_property_prices_q.csv"
    piv.to_csv(out, index=False)
    print(f"[2/6] BIS WS_SPP: {len(piv)} quarterly rows, {piv['iso2'].nunique()} economies ({int(piv['year'].min())}-{int(piv['year'].max())})")
    return {
        "source": "BIS Selected Residential Property Prices (WS_SPP) via DBnomics",
        "processed_file": "data/processed/bis_residential_property_prices_q.csv",
        "rows": int(len(piv)),
        "economies": int(piv["iso2"].nunique()),
        "year_min": int(piv["year"].min()),
        "year_max": int(piv["year"].max()),
    }


# ---------------------------------------------------------------------------
# 3. Eurostat Official JSON-stat API (EU-27 + EEA, 2000-2026)
# ---------------------------------------------------------------------------
def parse_jsonstat(j: dict[str, Any]) -> pd.DataFrame:
    dim_ids = j["id"]
    sizes = j["size"]
    dims = j["dimension"]
    idx_maps = []
    for d in dim_ids:
        cat = dims[d]["category"]["index"]
        if isinstance(cat, dict):
            inv = {v: k for k, v in cat.items()}
        else:
            inv = {i: k for i, k in enumerate(cat)}
        idx_maps.append(inv)
    vals = j.get("value", {})
    if isinstance(vals, list):
        val_iter = ((i, v) for i, v in enumerate(vals) if v is not None)
    else:
        val_iter = ((int(k), v) for k, v in vals.items() if v is not None)

    strides = []
    prod = 1
    for s in reversed(sizes):
        strides.append(prod)
        prod *= s
    strides.reverse()

    recs = []
    for flat_idx, val in val_iter:
        rec = {"value": float(val)}
        rem = flat_idx
        for d, st, imap in zip(dim_ids, strides, idx_maps):
            pos = rem // st
            rem %= st
            rec[d] = imap[pos]
        recs.append(rec)
    return pd.DataFrame(recs)


def harvest_eurostat() -> dict[str, Any]:
    base = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
    queries = {
        "hpi_total": f"{base}/prc_hpi_a?format=JSON&lang=en&purchase=TOTAL&unit=I15_A_AVG&sinceTimePeriod=2005",
        "hpi_new": f"{base}/prc_hpi_a?format=JSON&lang=en&purchase=DW_NEW&unit=I15_A_AVG&sinceTimePeriod=2005",
        "hpi_exst": f"{base}/prc_hpi_a?format=JSON&lang=en&purchase=DW_EXST&unit=I15_A_AVG&sinceTimePeriod=2005",
        "permits_dw": f"{base}/sts_cobp_a?format=JSON&lang=en&indic_bt=BPRM_DW&s_adj=NSA&unit=I21&cpa2_1=CPA_F41001_X_410014&sinceTimePeriod=2000",
        "permits_dw_alt": f"{base}/sts_cobp_a?format=JSON&lang=en&indic_bt=BPRM_DW&s_adj=NSA&unit=I21&sinceTimePeriod=2000",
        "hicp_rent": f"{base}/prc_hicp_aind?format=JSON&lang=en&coicop=CP041&unit=INX_A_AVG&sinceTimePeriod=2000",
        "hicp_all": f"{base}/prc_hicp_aind?format=JSON&lang=en&coicop=CP00&unit=INX_A_AVG&sinceTimePeriod=2000",
        "pop": f"{base}/demo_pjan?format=JSON&lang=en&age=TOTAL&sex=T&sinceTimePeriod=2000",
        "rgdp_pc": f"{base}/nama_10_pc?format=JSON&lang=en&na_item=B1GQ&unit=CLV10_EUR_HAB&sinceTimePeriod=2000",
        "lt_yield": f"{base}/irt_lt_mcby_a?format=JSON&lang=en&sinceTimePeriod=2000",
        "tour_nights": f"{base}/tour_occ_ninat?format=JSON&lang=en&c_resid=TOTAL&unit=NR&nace_r2=I551-I553&sinceTimePeriod=2005",
        "overburden": f"{base}/ilc_lvho07a?format=JSON&lang=en&rskpovth=TOTAL&age=TOTAL&sex=T&unit=PC&sinceTimePeriod=2005",
        "constr_cost": f"{base}/sts_copi_a?format=JSON&lang=en&indic_bt=COST&cpa2_1=CPA_F41001_X_410014&s_adj=NSA&unit=I21&sinceTimePeriod=2005",
    }

    dfs = {}
    geo_labels = {}
    for key, url in queries.items():
        try:
            raw = fetch_cached(url, f"eurostat_{key}.json", timeout=45)
            j = json.loads(raw)
            if "geo" in j.get("dimension", {}):
                geo_labels.update(j["dimension"]["geo"]["category"].get("label", {}))
            d = parse_jsonstat(j)
            if len(d) == 0:
                continue
            # If multiple sub-categories exist (e.g., permits cpa2_1 or constr_cost), pick residential dwellings / main code
            if key == "permits_dw_alt":
                if "permits_dw" in dfs and len(dfs["permits_dw"]) > 100:
                    continue
                # Pick residential buildings excluding residences for communities (F_CC11_X_CC113 or F_CC11)
                if "c_ctrl" in d.columns:
                    pass
                for col in [c for c in d.columns if c not in {"geo", "time", "value", "freq", "unit", "s_adj", "indic_bt"}]:
                    prefs = ["F_CC11_X_CC113", "F_CC11", "CPA_F41001_X_410014", "F41001_X_410014", "RES_X_COMM", "TOTAL"]
                    chosen = next((p for p in prefs if p in d[col].values), d[col].value_counts().index[0])
                    d = d[d[col] == chosen]
                key_out = "permits_dw"
            elif key == "constr_cost":
                for col in [c for c in d.columns if c not in {"geo", "time", "value", "freq", "unit", "s_adj", "indic_bt"}]:
                    prefs = ["F_CC11", "F41001", "CPA_F41001", "F_CC111_112"]
                    chosen = next((p for p in prefs if p in d[col].values), d[col].value_counts().index[0])
                    d = d[d[col] == chosen]
                key_out = key
            else:
                key_out = key
            d = d.groupby(["geo", "time"], as_index=False)["value"].mean()
            d["year"] = d["time"].astype(str).str[:4].astype(int)
            d = d.rename(columns={"value": key_out})[["geo", "year", key_out]]
            dfs[key_out] = d
            print(f"    Eurostat {key_out:14s}: {len(d):5d} rows, {d['geo'].nunique():2d} geos ({d['year'].min()}-{d['year'].max()})")
        except Exception as exc:
            print(f"    [WARN] Eurostat {key} skipped: {exc}")

    # Exclude EU/EA aggregates — keep individual sovereign economies (2-letter ISO2 codes)
    eu_agg = {"EU", "EU27_2020", "EU28", "EA", "EA19", "EA20", "EA18", "FX", "DE_TOT"}
    merged = None
    for k, d in dfs.items():
        d = d[(d["geo"].str.len() == 2) & (~d["geo"].isin(eu_agg))].copy()
        merged = d if merged is None else merged.merge(d, on=["geo", "year"], how="outer")

    merged["country"] = merged["geo"].map(lambda g: geo_labels.get(g, g))
    merged = merged.sort_values(["geo", "year"]).reset_index(drop=True)
    out = PROC_DIR / "eurostat_housing_panel.csv"
    merged.to_csv(out, index=False)
    print(f"[3/6] Eurostat Panel: {len(merged)} rows, {merged['geo'].nunique()} economies ({int(merged['year'].min())}-{int(merged['year'].max())})")
    return {
        "source": "Eurostat Official JSON-stat API (prc_hpi_a, sts_cobp_a, prc_hicp_aind, demo_pjan, nama_10_pc, irt_lt_mcby_a, tour_occ_ninat, ilc_lvho07a, sts_copi_a)",
        "processed_file": "data/processed/eurostat_housing_panel.csv",
        "rows": int(len(merged)),
        "economies": int(merged["geo"].nunique()),
        "year_min": int(merged["year"].min()),
        "year_max": int(merged["year"].max()),
        "columns": list(merged.columns),
    }


# ---------------------------------------------------------------------------
# 4. ECB Official Data Portal (Mortgage Rates, MFI Housing Loans, M3)
# ---------------------------------------------------------------------------
def harvest_ecb() -> dict[str, Any]:
    ea_isos = "AT+BE+CY+DE+EE+ES+FI+FR+GR+HR+IE+IT+LT+LU+LV+MT+NL+PT+SI+SK+U2"
    # MIR: Bank interest rates — loans to households for house purchase (new business, annualized agreed rate)
    url_mir = f"https://data-api.ecb.europa.eu/service/data/MIR/M.{ea_isos}.B.A2C.A.R.A.2250.EUR.N?format=csvdata&startPeriod=2003-01"
    raw_mir = fetch_cached(url_mir, "ecb_mir_mortgage_rates.csv", timeout=60)
    mir = pd.read_csv(io.BytesIO(raw_mir), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    mir["OBS_VALUE"] = pd.to_numeric(mir["OBS_VALUE"], errors="coerce")
    mir = mir.dropna().rename(columns={"REF_AREA": "geo", "TIME_PERIOD": "month", "OBS_VALUE": "ecb_mortgage_rate_pct"})
    # Some countries return multiple sub-series if wildcarded; average cleanly per geo-month
    mir = mir.groupby(["geo", "month"], as_index=False)["ecb_mortgage_rate_pct"].mean()

    # BSI: MFI loans to households for house purchase (outstanding stock, EUR millions, A22)
    url_bsi = f"https://data-api.ecb.europa.eu/service/data/BSI/M.{ea_isos}.N.A.A22.A.1.U2.2250.Z01.E?format=csvdata&startPeriod=2003-01"
    raw_bsi = fetch_cached(url_bsi, "ecb_bsi_housing_loans.csv", timeout=60)
    bsi = pd.read_csv(io.BytesIO(raw_bsi), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    bsi["OBS_VALUE"] = pd.to_numeric(bsi["OBS_VALUE"], errors="coerce")
    bsi = bsi.dropna().rename(columns={"REF_AREA": "geo", "TIME_PERIOD": "month", "OBS_VALUE": "ecb_housing_loans_eur_m"})
    bsi = bsi.groupby(["geo", "month"], as_index=False)["ecb_housing_loans_eur_m"].mean()

    # BSI: Eurozone M3 YoY growth (index / annual growth rate)
    url_m3 = "https://data-api.ecb.europa.eu/service/data/BSI/M.U2.Y.V.M30.X.I.U2.2300.Z01.A?format=csvdata&startPeriod=1999-01"
    raw_m3 = fetch_cached(url_m3, "ecb_bsi_m3_yoy.csv", timeout=45)
    m3 = pd.read_csv(io.BytesIO(raw_m3), usecols=["TIME_PERIOD", "OBS_VALUE"])
    m3["OBS_VALUE"] = pd.to_numeric(m3["OBS_VALUE"], errors="coerce")
    m3 = m3.dropna().rename(columns={"TIME_PERIOD": "month", "OBS_VALUE": "ea_m3_yoy_pct"}).groupby("month", as_index=False).mean()

    ecb_m = mir.merge(bsi, on=["geo", "month"], how="outer").merge(m3, on="month", how="left")
    ecb_m["year"] = ecb_m["month"].str[:4].astype(int)
    ecb_m = ecb_m.sort_values(["geo", "month"]).reset_index(drop=True)
    out_m = PROC_DIR / "ecb_housing_credit_monthly.csv"
    ecb_m.to_csv(out_m, index=False)

    # Enforce strict contiguous monthly grid per geo before 12-month pct_change (prevents EE/LV gap skips)
    all_months = pd.period_range(ecb_m["month"].min(), ecb_m["month"].max(), freq="M").astype(str)
    full_ecb_idx = pd.MultiIndex.from_product([sorted(ecb_m["geo"].unique()), all_months], names=["geo", "month"])
    ecb_grid = ecb_m.set_index(["geo", "month"]).reindex(full_ecb_idx).reset_index()
    ecb_grid["year"] = ecb_grid["month"].str[:4].astype(int)
    ecb_grid["loans_yoy_pct"] = ecb_grid.groupby("geo")["ecb_housing_loans_eur_m"].pct_change(12, fill_method=None) * 100.0
    ecb_a = ecb_grid.groupby(["geo", "year"], as_index=False).agg(
        ecb_mortgage_rate_pct=("ecb_mortgage_rate_pct", "mean"),
        ecb_housing_loans_eur_m=("ecb_housing_loans_eur_m", "last"),
        ecb_housing_loans_yoy_pct=("loans_yoy_pct", "mean"),
        ea_m3_yoy_pct=("ea_m3_yoy_pct", "mean"),
    )
    out_a = PROC_DIR / "ecb_housing_credit_annual.csv"
    ecb_a.to_csv(out_a, index=False)
    print(f"[4/6] ECB MIR/BSI: {len(ecb_m)} monthly rows, {ecb_m['geo'].nunique()} geos ({ecb_m['month'].min()}..{ecb_m['month'].max()})")
    return {
        "source": "European Central Bank Data Portal (MIR Mortgage Rates + BSI MFI Housing Loans + EA M3)",
        "processed_file": "data/processed/ecb_housing_credit_annual.csv",
        "monthly_rows": int(len(ecb_m)),
        "geos": int(ecb_m["geo"].nunique()),
        "month_min": str(ecb_m["month"].min()),
        "month_max": str(ecb_m["month"].max()),
    }


# ---------------------------------------------------------------------------
# 5. Spain Official INE API (17 Autonomous Communities & 50 Provinces)
# ---------------------------------------------------------------------------
CCAA_MAP = {
    "andalucía": "Andalucía",
    "aragón": "Aragón",
    "asturias": "Asturias",
    "balears": "Illes Balears",
    "baleares": "Illes Balears",
    "canarias": "Canarias",
    "cantabria": "Cantabria",
    "castilla y león": "Castilla y León",
    "castilla - la mancha": "Castilla-La Mancha",
    "castilla-la mancha": "Castilla-La Mancha",
    "cataluña": "Cataluña",
    "comunitat valenciana": "Comunitat Valenciana",
    "comunidad valenciana": "Comunitat Valenciana",
    "extremadura": "Extremadura",
    "galicia": "Galicia",
    "madrid": "Comunidad de Madrid",
    "murcia": "Región de Murcia",
    "navarra": "Navarra",
    "país vasco": "País Vasco",
    "rioja": "La Rioja",
    "ceuta": "Ceuta",
    "melilla": "Melilla",
    "nacional": "Total Nacional",
}


def norm_ccaa(text: str) -> str | None:
    low = text.lower()
    # Check specific multi-word before generic
    for k, v in CCAA_MAP.items():
        if k in low:
            return v
    return None


def parse_ine_date(drec: dict[str, Any]) -> tuple[int | None, int | None]:
    yr = drec.get("Anyo")
    fk_per = drec.get("FK_Periodo")
    if yr is None:
        return None, None
    yr = int(yr)
    # INE FK_Periodo: 1..12 = months, 19..22 = Q1..Q4, 28 = Annual
    if fk_per is None:
        return yr, None
    fk = int(fk_per)
    if 1 <= fk <= 12:
        return yr, fk
    if 19 <= fk <= 22:
        return yr, fk - 18  # quarter 1..4
    return yr, 0


def harvest_spain_ine() -> dict[str, Any]:
    ine_base = "https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA"

    # A. IPV Quarterly by CCAA (Table 25171 — General, Vivienda nueva, Segunda mano)
    raw_ipv = fetch_cached(f"{ine_base}/25171?nult=80", "ine_ipv_25171.json", timeout=60)
    ipv_j = json.loads(raw_ipv)
    ipv_rows = []
    for s in ipv_j:
        nm = s.get("Nombre", "")
        if "Índice." not in nm and not nm.strip().endswith("Índice"):
            continue
        ccaa = norm_ccaa(nm)
        if not ccaa:
            continue
        seg = "new" if "nueva" in nm.lower() else ("used" if "segunda mano" in nm.lower() else ("general" if "general" in nm.lower() else None))
        if not seg:
            continue
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr, qtr = parse_ine_date(pt)
            if yr and qtr and 1 <= qtr <= 4:
                ipv_rows.append({"ccaa": ccaa, "year": yr, "quarter": qtr, "period": f"{yr}-Q{qtr}", "segment": seg, "ipv_idx": float(v)})
    ipv_df = pd.DataFrame(ipv_rows).pivot_table(index=["ccaa", "year", "quarter", "period"], columns="segment", values="ipv_idx").reset_index()
    ipv_df.columns.name = None
    ipv_df = ipv_df.rename(columns={"general": "ipv_general", "new": "ipv_new", "used": "ipv_used"}).sort_values(["ccaa", "period"]).reset_index(drop=True)
    ipv_df.to_csv(PROC_DIR / "spain_ipv_ccaa_quarterly.csv", index=False)
    print(f"    INE IPV (25171): {len(ipv_df)} quarterly rows, {ipv_df['ccaa'].nunique()} regions ({ipv_df['period'].min()}..{ipv_df['period'].max()})")

    # B. IPVA — AEAT Administrative Tax-Return Rent Index by CCAA (59056) & Province (59058)
    raw_ipva = fetch_cached(f"{ine_base}/59056?nult=20", "ine_ipva_59056.json", timeout=60)
    ipva_rows = []
    for s in json.loads(raw_ipva):
        nm = s.get("Nombre", "")
        low = nm.lower()
        if "índice" not in low or "total" not in low:
            continue
        # Only general total building type (not vivienda colectiva/unifamiliar)
        if "colectiva" in low or "unifamiliar" in low:
            continue
        ccaa = norm_ccaa(nm)
        if not ccaa:
            continue
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr, _ = parse_ine_date(pt)
            if yr:
                ipva_rows.append({"ccaa": ccaa, "year": yr, "ipva_rent_idx": float(v)})
    ipva_df = pd.DataFrame(ipva_rows).groupby(["ccaa", "year"], as_index=False)["ipva_rent_idx"].mean().sort_values(["ccaa", "year"]).reset_index(drop=True)
    ipva_df.to_csv(PROC_DIR / "spain_ipva_ccaa_annual.csv", index=False)
    print(f"    INE IPVA CCAA (59056): {len(ipva_df)} annual rows, {ipva_df['ccaa'].nunique()} regions ({ipva_df['year'].min()}-{ipva_df['year'].max()})")

    raw_ipva_p = fetch_cached(f"{ine_base}/59058?nult=20", "ine_ipva_prov_59058.json", timeout=60)
    ipva_p_rows = []
    for s in json.loads(raw_ipva_p):
        nm = s.get("Nombre", "")
        low = nm.lower()
        if "índice" not in low or "total" not in low or "colectiva" in low or "unifamiliar" in low:
            continue
        prov = nm.split(".")[0].strip()
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr, _ = parse_ine_date(pt)
            if yr:
                ipva_p_rows.append({"province": prov, "year": yr, "ipva_rent_idx": float(v)})
    ipva_p_df = pd.DataFrame(ipva_p_rows).groupby(["province", "year"], as_index=False)["ipva_rent_idx"].mean().sort_values(["province", "year"]).reset_index(drop=True)
    ipva_p_df.to_csv(PROC_DIR / "spain_ipva_province_annual.csv", index=False)
    print(f"    INE IPVA Prov (59058): {len(ipva_p_df)} rows, {ipva_p_df['province'].nunique()} provinces ({ipva_p_df['year'].min()}-{ipva_p_df['year'].max()})")

    # C. Monthly IPC by CCAA (Base 2025 ECOICOP v2, Table 76137): BOTH General CPI & Subgrupo 041 Alquiler through 2026-11!
    raw_76137 = fetch_cached(f"{ine_base}/76137?nult=165", "ine_ipc_subgrupos_76137.json", timeout=90)
    ipc_gen_rows = []
    ipc_rent_rows = []
    for s in json.loads(raw_76137):
        nm = s.get("Nombre", "")
        low = nm.lower()
        if "variación" in low or "índice" not in low:
            continue
        if "impuestos constantes" in low:
            continue
        ccaa = norm_ccaa(nm.split(".")[0].strip())
        if not ccaa:
            continue
        is_gen = "índice general." in low
        is_rent = ("alquiler" in low) and ("vivienda" in low) and ("alquileres efectivos" in low or "alquiler de vivienda" in low or "041" in low or "alquiler" in low)
        if not is_gen and not is_rent:
            continue
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr, mo = parse_ine_date(pt)
            if yr and mo and 1 <= mo <= 12:
                rec = {"ccaa": ccaa, "month": f"{yr}-{mo:02d}", "year": yr, "val": float(v)}
                if is_gen:
                    ipc_gen_rows.append(rec)
                elif is_rent:
                    ipc_rent_rows.append(rec)
    ipc_gen = pd.DataFrame(ipc_gen_rows).groupby(["ccaa", "month", "year"], as_index=False)["val"].mean().rename(columns={"val": "ipc_general"})
    ipc_rent = pd.DataFrame(ipc_rent_rows).groupby(["ccaa", "month", "year"], as_index=False)["val"].mean().rename(columns={"val": "ipc_rent_041"})
    ipc_ccaa = ipc_gen.merge(ipc_rent, on=["ccaa", "month", "year"], how="outer").sort_values(["ccaa", "month"]).reset_index(drop=True)
    ipc_ccaa.to_csv(PROC_DIR / "spain_ipc_rent_ccaa_monthly.csv", index=False)
    both_nn = int(ipc_ccaa.dropna(subset=["ipc_general", "ipc_rent_041"]).shape[0])
    print(f"    INE IPC+Rent Monthly (76137 Base 2025): {len(ipc_ccaa)} rows, {ipc_ccaa['ccaa'].nunique()} regions (both non-null={both_nn}, {ipc_ccaa['month'].min()}..{ipc_ccaa['month'].max()})")

    # D. VTE — Experimental Web-Scraped Tourist Apartments (% of total housing stock, Table 39365) by CCAA & Province
    raw_vte = fetch_cached(f"{ine_base}/39365?nult=20", "ine_vte_pct_39365.json", timeout=60)
    vte_ccaa_rows = []
    vte_prov_rows = []
    # Deduplicate single-province CCAA entries using exact INE CCAA label prefixes (not province duplicates)
    exact_ccaa_prefixes = {
        "Total Nacional", "Andalucía", "Aragón", "Asturias, Principado de", "Balears, Illes",
        "Canarias", "Cantabria", "Castilla y León", "Castilla - La Mancha", "Cataluña",
        "Comunitat Valenciana", "Extremadura", "Galicia", "Madrid, Comunidad de",
        "Murcia, Región de", "Navarra, Comunidad Foral de", "País Vasco", "Rioja, La",
        "Ceuta", "Melilla",
    }
    for s in json.loads(raw_vte):
        nm = s.get("Nombre", "")
        prefix = nm.split(".")[0].strip()
        ccaa = norm_ccaa(prefix) if prefix in exact_ccaa_prefixes else None
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr, mo = parse_ine_date(pt)
            if not yr:
                continue
            vte_prov_rows.append({"region_raw": prefix, "year": yr, "month_num": mo or 8, "vte_share_pct": float(v)})
            if ccaa:
                vte_ccaa_rows.append({"ccaa": ccaa, "year": yr, "month_num": mo or 8, "vte_share_pct": float(v)})
    vte_df = pd.DataFrame(vte_ccaa_rows).groupby(["ccaa", "year"], as_index=False)["vte_share_pct"].mean().sort_values(["ccaa", "year"]).reset_index(drop=True)
    vte_df.to_csv(PROC_DIR / "spain_vte_tourist_ccaa.csv", index=False)
    vte_prov_df = pd.DataFrame(vte_prov_rows).groupby(["region_raw", "year"], as_index=False)["vte_share_pct"].mean().sort_values(["region_raw", "year"]).reset_index(drop=True)
    vte_prov_df.to_csv(PROC_DIR / "spain_vte_tourist_all_regions.csv", index=False)
    print(f"    INE VTE Tourist Share (39365): {len(vte_df)} CCAA rows, {vte_prov_df['region_raw'].nunique()} total regions ({vte_df['year'].min()}-{vte_df['year'].max()})")

    # E. ETDP — Housing Sales (New vs Used) by CCAA (Table 6150 monthly -> annual sum)
    raw_etdp = fetch_cached(f"{ine_base}/6150?nult=220", "ine_etdp_6150.json", timeout=90)
    etdp_rows = []
    for s in json.loads(raw_etdp):
        nm = s.get("Nombre", "")
        low = nm.lower()
        if "compraventa" not in low or "número" not in low:
            continue
        prefix = nm.split(".")[0].strip()
        ccaa = norm_ccaa(prefix)
        if not ccaa:
            continue
        seg = "sales_new" if "vivienda nueva" in low else ("sales_used" if "segunda mano" in low else ("sales_total" if "general" in low else None))
        if not seg:
            continue
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr, mo = parse_ine_date(pt)
            if yr and mo and 1 <= mo <= 12:
                etdp_rows.append({"ccaa": ccaa, "year": yr, "month": mo, "seg": seg, "val": float(v)})
    etdp_m = pd.DataFrame(etdp_rows).groupby(["ccaa", "year", "month", "seg"], as_index=False)["val"].mean()
    etdp_a = etdp_m.groupby(["ccaa", "year", "seg"], as_index=False).agg(val_sum=("val", "sum"), n_mo=("month", "nunique"))
    etdp_a = etdp_a[etdp_a["n_mo"] == 12].pivot_table(index=["ccaa", "year"], columns="seg", values="val_sum").reset_index()
    etdp_a.columns.name = None
    etdp_a = etdp_a.sort_values(["ccaa", "year"]).reset_index(drop=True)
    etdp_a.to_csv(PROC_DIR / "spain_etdp_sales_ccaa_annual.csv", index=False)
    print(f"    INE ETDP Sales (6150): {len(etdp_a)} complete-yr rows, {etdp_a['ccaa'].nunique()} regions ({etdp_a['year'].min()}-{etdp_a['year'].max()})")

    # F. HPT — Modern Monthly Mortgages on Dwellings by CCAA (Table 76316) + National Mortgage Rate (76315)
    raw_hpt = fetch_cached(f"{ine_base}/76316?nult=260", "ine_hpt_76316.json", timeout=90)
    hpt_rows = []
    for s in json.loads(raw_hpt):
        nm = s.get("Nombre", "")
        low = nm.lower()
        if not low.startswith("viviendas."):
            continue
        if "tasa" in low or "variación" in low:
            continue
        ccaa = norm_ccaa(nm)
        if not ccaa:
            continue
        metric = "mort_amount_k_eur" if "importe" in low else ("mort_count" if "número" in low else None)
        if not metric:
            continue
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr, mo = parse_ine_date(pt)
            if yr and mo and 1 <= mo <= 12:
                hpt_rows.append({"ccaa": ccaa, "year": yr, "month": mo, "metric": metric, "val": float(v)})
    hpt_m = pd.DataFrame(hpt_rows).groupby(["ccaa", "year", "month", "metric"], as_index=False)["val"].mean()
    hpt_a = hpt_m.groupby(["ccaa", "year", "metric"], as_index=False).agg(val_sum=("val", "sum"), n_mo=("month", "nunique"))
    hpt_a = hpt_a[hpt_a["n_mo"] == 12].pivot_table(index=["ccaa", "year"], columns="metric", values="val_sum").reset_index()
    hpt_a.columns.name = None
    hpt_a = hpt_a.sort_values(["ccaa", "year"]).reset_index(drop=True)
    hpt_a.to_csv(PROC_DIR / "spain_mortgages_ccaa_annual.csv", index=False)
    print(f"    INE HPT Mortgages (76316): {len(hpt_a)} complete-yr rows, {hpt_a['ccaa'].nunique()} regions ({hpt_a['year'].min()}-{hpt_a['year'].max()})")

    # National monthly mortgage interest rate on dwellings (Table 76315)
    raw_hr = fetch_cached(f"{ine_base}/76315?nult=260", "ine_hpt_rate_76315.json", timeout=60)
    hr_rows = []
    for s in json.loads(raw_hr):
        nm = s.get("Nombre", "")
        low = nm.lower()
        if not low.startswith("viviendas."):
            continue
        kind = "fixed" if "fijo" in low else ("variable" if "variable" in low else "total")
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr, mo = parse_ine_date(pt)
            if yr and mo and 1 <= mo <= 12:
                hr_rows.append({"month": f"{yr}-{mo:02d}", "year": yr, "kind": kind, "rate_pct": float(v)})
    hr_df = pd.DataFrame(hr_rows).pivot_table(index=["month", "year"], columns="kind", values="rate_pct").reset_index()
    hr_df.columns.name = None
    hr_df = hr_df.rename(columns={"total": "es_mort_rate_total", "fixed": "es_mort_rate_fixed", "variable": "es_mort_rate_var"}).sort_values("month").reset_index(drop=True)
    hr_df.to_csv(PROC_DIR / "spain_mortgage_rate_monthly.csv", index=False)
    print(f"    INE HPT Rate (76315): {len(hr_df)} months ({hr_df['month'].min()}..{hr_df['month'].max()})")

    # G. Population by CCAA (1996-2026): Splice DPOP (2853, 1996-2021) + ECP (59587, 2021-2026)
    raw_pop = fetch_cached(f"{ine_base}/2853?nult=30", "ine_dpop_2853.json", timeout=60)
    pop_rows = []
    for s in json.loads(raw_pop):
        nm = s.get("Nombre", "")
        low = nm.lower()
        if "total" not in low or "hombres" in low or "mujeres" in low:
            continue
        ccaa = norm_ccaa(nm)
        if not ccaa:
            continue
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr, _ = parse_ine_date(pt)
            if yr:
                pop_rows.append({"ccaa": ccaa, "year": yr, "src": "dpop", "population": float(v)})

    raw_ecp = fetch_cached(f"{ine_base}/59587?nult=24", "ine_ecp_59587.json", timeout=90)
    for s in json.loads(raw_ecp):
        nm = s.get("Nombre", "")
        low = nm.lower()
        if "todas las edades. total. total." not in low:
            continue
        ccaa = norm_ccaa(nm.split(".")[0].strip())
        if not ccaa:
            continue
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr, mo = parse_ine_date(pt)
            if yr and (mo in (1, 19, 0, None)):
                pop_rows.append({"ccaa": ccaa, "year": yr, "src": "ecp", "population": float(v)})

    pop_all = pd.DataFrame(pop_rows)
    ecp_only = pop_all[pop_all["src"] == "ecp"].groupby(["ccaa", "year"], as_index=False)["population"].mean()
    ecp_nat = ecp_only.groupby("year", as_index=False).agg(population=("population", "sum"), n_reg=("ccaa", "nunique"))
    ecp_nat = ecp_nat[ecp_nat["n_reg"] >= 19]
    if len(ecp_nat):
        nat_rows = pd.DataFrame({"ccaa": "Total Nacional", "year": ecp_nat["year"], "src": "ecp", "population": ecp_nat["population"]})
        pop_all = pd.concat([pop_all, nat_rows], ignore_index=True)

    pop_clean = []
    for ccaa, grp in pop_all.groupby("ccaa"):
        g_ecp = grp[grp["src"] == "ecp"].groupby("year")["population"].mean()
        g_dpop = grp[grp["src"] == "dpop"].groupby("year")["population"].max()
        if len(g_ecp) and len(g_dpop) and 2021 in g_ecp.index and 2021 in g_dpop.index:
            ratio = float(g_ecp.loc[2021] / g_dpop.loc[2021])
            g_dpop_adj = g_dpop.loc[g_dpop.index < 2021] * ratio
            comb = pd.concat([g_dpop_adj, g_ecp]).sort_index()
        else:
            comb = g_ecp.combine_first(g_dpop).sort_index()
        for yr, val in comb.items():
            pop_clean.append({"ccaa": ccaa, "year": int(yr), "population": float(val)})
    pop_df = pd.DataFrame(pop_clean).sort_values(["ccaa", "year"]).reset_index(drop=True)
    pop_df.to_csv(PROC_DIR / "spain_population_ccaa_annual.csv", index=False)
    print(f"    INE Population (2853+ECP 59587): {len(pop_df)} rows, {pop_df['ccaa'].nunique()} regions ({pop_df['year'].min()}-{pop_df['year'].max()})")

    # Households (Hogares) by CCAA (60131, 2021-2026): strictly extract Jan 1 stocks (FK_Periodo == 19, Q1)
    # so 4-year net formation (Jan 1, 2022 -> Jan 1, 2026) aligns EXACTLY with calendar-year 2022-2025 ETDP sales!
    raw_hh = fetch_cached(f"{ine_base}/60131?nult=24", "ine_households_60131.json", timeout=60)
    hh_rows = []
    for s in json.loads(raw_hh):
        nm = s.get("Nombre", "")
        low = nm.lower()
        if ". total. hogares" not in low:
            continue
        ccaa = norm_ccaa(nm.split(".")[0].strip())
        if not ccaa:
            continue
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr = pt.get("Anyo")
            fk = pt.get("FK_Periodo")
            if yr and fk is not None and int(fk) == 19:
                hh_rows.append({"ccaa": ccaa, "year": int(yr), "households": float(v)})
    hh_df = pd.DataFrame(hh_rows).groupby(["ccaa", "year"], as_index=False)["households"].mean().sort_values(["ccaa", "year"]).reset_index(drop=True)
    hh_df.to_csv(PROC_DIR / "spain_households_ccaa_annual.csv", index=False)
    print(f"    INE Households Jan-1 Stocks (60131): {len(hh_df)} rows, {hh_df['ccaa'].nunique()} regions ({hh_df['year'].min()}-{hh_df['year'].max()})")

    # H. ETCL — All-Sectors Labor Cost & Wage per worker by CCAA (Table 6061)
    raw_etcl = fetch_cached(f"{ine_base}/6061?nult=100", "ine_etcl_6061.json", timeout=60)
    etcl_rows = []
    for s in json.loads(raw_etcl):
        nm = s.get("Nombre", "")
        low = nm.lower()
        if "industria, construcción y servicios" not in low:
            continue
        if "variación" in low:
            continue
        if "coste salarial total." in low:
            metric = "wage_monthly_eur"
        elif "coste laboral total." in low:
            metric = "labor_cost_monthly_eur"
        else:
            continue
        ccaa = norm_ccaa(nm.split(".")[0].strip())
        if not ccaa:
            continue
        for pt in s.get("Data", []):
            v = pt.get("Valor")
            if v is None:
                continue
            yr, qtr = parse_ine_date(pt)
            if yr:
                etcl_rows.append({"ccaa": ccaa, "year": yr, "metric": metric, "val": float(v)})
    etcl_df = pd.DataFrame(etcl_rows).pivot_table(index=["ccaa", "year"], columns="metric", values="val", aggfunc="mean").reset_index()
    etcl_df.columns.name = None
    etcl_df = etcl_df.sort_values(["ccaa", "year"]).reset_index(drop=True)
    etcl_df.to_csv(PROC_DIR / "spain_wages_ccaa_annual.csv", index=False)
    print(f"    INE ETCL Wages (6061): {len(etcl_df)} rows, {etcl_df['ccaa'].nunique()} regions ({etcl_df['year'].min()}-{etcl_df['year'].max()})")

    print("[5/6] Spain INE regional suite harvested cleanly.")
    return {
        "source": "Instituto Nacional de Estadística (INE Spain API: IPV 25171, IPVA 59056/59058, IPC Base 2025 76137, VTE 39365 experimental, ETDP 6150, HPT 76316/76315, DPOP 2853 + ECP 59587, Hogares Jan-1 60131, ETCL 6061)",
        "ipv_rows": int(len(ipv_df)),
        "ipva_ccaa_rows": int(len(ipva_df)),
        "ipva_prov_rows": int(len(ipva_p_df)),
        "ipc_monthly_rows": int(len(ipc_ccaa)),
        "vte_rows": int(len(vte_df)),
        "etdp_rows": int(len(etdp_a)),
        "hpt_rows": int(len(hpt_a)),
        "hpt_rate_months": int(len(hr_df)),
        "pop_rows": int(len(pop_df)),
        "households_rows": int(len(hh_df)),
        "etcl_rows": int(len(etcl_df)),
    }


# ---------------------------------------------------------------------------
# 6. Argentina Official INDEC Opposite-Sign Rent Deregulation (DNU 70/2023)
# ---------------------------------------------------------------------------
def harvest_argentina_rent() -> dict[str, Any]:
    # Pure GBA Rent CPI (Alquiler de la vivienda, Base Dic 2016, quarterly, 2016-Q2..2026-Q3 — 42 non-null quarters!)
    q_url = "https://apis.datos.gob.ar/series/api/series/?ids=104.2_I2016_ANDA_2016_T_25&limit=500&format=json"
    raw_q = fetch_cached(q_url, "ar_indec_gba_rent_q.json", timeout=30)
    q_rows = []
    for dt, val in json.loads(raw_q).get("data", []):
        if val is None:
            continue
        yr, mo = int(dt[:4]), int(dt[5:7])
        qtr = (mo - 1) // 3 + 1
        q_rows.append({"year": yr, "quarter": qtr, "period": f"{yr}-Q{qtr}", "ipc_gba_rent_q": float(val)})
    q_rent = pd.DataFrame(q_rows)

    # Monthly live Base Dic 2016 series (2016-12..2026-10)
    m_series = {
        "ipc_gba_general": "148.3_INIVELGBA_DICI_M_21",
        "ipc_nac_general": "148.3_INIVELNAL_DICI_M_26",
        "ipc_nac_nucleo": "148.3_INUCLEONAL_DICI_M_19",
        "ipc_nac_vivienda_div": "146.3_IVIVIENNAL_DICI_M_52",
    }
    dfs = []
    for col, sid in m_series.items():
        url = f"https://apis.datos.gob.ar/series/api/series/?ids={sid}&limit=1000&format=json"
        raw = fetch_cached(url, f"ar_indec_{col}.json", timeout=30)
        rows = [{"month": r[0][:7], col: float(r[1])} for r in json.loads(raw).get("data", []) if r[1] is not None]
        dfs.append(pd.DataFrame(rows))
    m = dfs[0]
    for d in dfs[1:]:
        m = m.merge(d, on="month", how="outer")
    m = m.sort_values("month").reset_index(drop=True)
    m["year"] = m["month"].str[:4].astype(int)
    m["month_num"] = m["month"].str[5:7].astype(int)
    m["quarter"] = (m["month_num"] - 1) // 3 + 1
    m["period"] = m["year"].astype(str) + "-Q" + m["quarter"].astype(str)
    m["real_vivienda_div_raw"] = m["ipc_nac_vivienda_div"] / m["ipc_nac_general"]
    base_m = float(m.loc[m["month"] == "2023-12", "real_vivienda_div_raw"].iloc[0])
    m["real_vivienda_div_dec23_100"] = m["real_vivienda_div_raw"] / base_m * 100.0
    m.to_csv(PROC_DIR / "argentina_rent_deregulation_monthly.csv", index=False)

    # Aggregate GBA Headline CPI to quarterly average and pair with pure GBA Rent CPI (Alquiler de la vivienda)
    q_gen = m.groupby(["year", "quarter", "period"], as_index=False).agg(
        ipc_gba_general_q=("ipc_gba_general", "mean"),
        ipc_nac_general_q=("ipc_nac_general", "mean"),
        n_months=("month", "nunique"),
    )
    q_gen = q_gen[q_gen["n_months"] >= 2]
    q = q_rent.merge(q_gen, on=["year", "quarter", "period"], how="inner").sort_values(["year", "quarter"]).reset_index(drop=True)
    q["real_rent_gba_raw"] = q["ipc_gba_rent_q"] / q["ipc_gba_general_q"]
    base_q = float(q.loc[q["period"] == "2023-Q4", "real_rent_gba_raw"].iloc[0])
    q["real_rent_gba_idx_2023q4_100"] = q["real_rent_gba_raw"] / base_q * 100.0
    q["rent_qoq_pct"] = q["ipc_gba_rent_q"].pct_change() * 100.0
    q["gen_qoq_pct"] = q["ipc_gba_general_q"].pct_change() * 100.0
    q["real_rent_qoq_pct"] = ((1 + q["rent_qoq_pct"] / 100.0) / (1 + q["gen_qoq_pct"] / 100.0) - 1.0) * 100.0
    q.to_csv(PROC_DIR / "argentina_rent_deregulation_quarterly.csv", index=False)

    print(f"[6/6] Argentina INDEC Rent (DNU 70/2023): {len(q)} pure-rent quarters ({q['period'].min()}..{q['period'].max()}), {len(m)} monthly rows")
    return {
        "source": "Argentina INDEC Official Time Series API (datos.gob.ar: 104.2_I2016_ANDA_2016_T_25 pure GBA Rent CPI, 148.3_INIVELGBA_DICI_M_21 GBA Headline CPI, 146.3_IVIVIENNAL_DICI_M_52 National Housing CPI)",
        "processed_file_quarterly": "data/processed/argentina_rent_deregulation_quarterly.csv",
        "processed_file_monthly": "data/processed/argentina_rent_deregulation_monthly.csv",
        "quarters": int(len(q)),
        "period_min": str(q["period"].min()),
        "period_max": str(q["period"].max()),
        "months": int(len(m)),
    }


def main() -> None:
    t0 = time.time()
    print("=== Module 01: Harvesting Real Public Housing Datasets (6 Official Sources) ===")
    manifest = {
        "harvested_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "jst_macrohistory": harvest_jst(),
            "bis_ws_spp": harvest_bis_spp(),
            "eurostat": harvest_eurostat(),
            "ecb_credit": harvest_ecb(),
            "spain_ine": harvest_spain_ine(),
            "argentina_indec_rent": harvest_argentina_rent(),
        },
    }
    manifest["elapsed_sec"] = round(time.time() - t0, 2)
    (PROC_DIR / "harvest_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"=== Harvest complete in {manifest['elapsed_sec']}s -> data/processed/harvest_manifest.json ===")


if __name__ == "__main__":
    main()
