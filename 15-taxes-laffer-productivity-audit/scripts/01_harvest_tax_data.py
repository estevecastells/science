#!/usr/bin/env python3
"""
Module 01 (#15 Taxes, Laffer & Productivity Audit):
Harvest 100% real public fiscal, tax-rate, productivity, capital-formation,
and Spanish 17-CCAA regional economic datasets from official APIs:
  1. JST Macrohistory Database Release 6 (1870-2020, 18 advanced economies)
  2. DBnomics OECD (38 OECD economies, 1965-2026):
     - Statutory Combined CIT Rates (DSD_TAX_CIT@DF_CIT)
     - Top Statutory PIT Rates & Thresholds (DSD_TAX_PIT@DF_PIT_TOP_EARN_THRESH)
     - Labor Tax Wedges: Average & Marginal at AW100 / AW167 (DSD_TAX_WAGES_COMP@DF_TW_COMP)
     - OECD Comparative Tax Revenues % GDP (DSD_REV_COMP_OECD@DF_RSOECD: Total, PIT, CIT, SSC, Property, Net Wealth, Estate, Goods, VAT)
     - OECD Productivity Levels & Growth (DSD_PDB@DF_PDB_LV & DF_PDB_GR: GDPHRS, GNIHRS, MFPH, HRSPOP, HRSAV)
     - OECD Average Annual Hours Worked (DSD_HW@DF_AVG_ANN_HRS_WKD)
     - OECD Effective Corporate Tax Rates (DSD_ETR@DF_ETR_BASELINE: EATR & EMTR)
  3. Eurostat REST API (EU-27 + EFTA, 2000-2025):
     - Tax Aggregates % GDP (gov_10a_taxag)
     - Gross Fixed Capital Formation % GDP (nama_10_gdp P51G)
     - Real Labor Productivity per Hour Worked (nama_10_lp_ulc RLPR_HW)
  4. World Bank WDI (43 OECD/EU economies, 1980-2025) + V-Dem v14 Institutions (OWID mirror):
     - Real GDP/cap (NY.GDP.PCAP.KD), GNI/GDP ratio (NY.GNP.MKTP.CD / NY.GDP.MKTP.CD),
       GFCF % GDP (NE.GDI.FTOT.ZS), FDI net inflows % GDP (BX.KLT.DINV.WD.GD.ZS),
       R&D % GDP (GB.XPD.RSDV.GD.ZS), Labor Force Participation 15-64 (SL.TLF.ACTI.ZS),
       V-Dem v14 Rule of Law & Clean Governance (1 - Political Corruption)
  5. Spain INE Official REST API (17 CCAAs, 2000-2025):
     - CRE 82285 (GDP/cap by CCAA), 82284 (GDP by CCAA), 82286 (Real GDP volume growth by CCAA)
     - CRE 83850 (Gross Fixed Capital Formation by CCAA), 45600 (Annual productivity growth by CCAA)
     - CRE 80156 (Household Secondary Income Distribution by CCAA: exact direct income/wealth taxes paid & primary income)
     - SM 49259 (New companies incorporated & subscribed capital by CCAA)
     - EMCR 69762 (Inter-CCAA internal & external net migration balances by CCAA)
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "OpenScienceLab/1.0 (https://github.com/estevecastells/science)"})

OECD38 = [
    "AUS", "AUT", "BEL", "CAN", "CHE", "CHL", "COL", "CRI", "CZE", "DEU",
    "DNK", "ESP", "EST", "FIN", "FRA", "GBR", "GRC", "HUN", "IRL", "ISL",
    "ISR", "ITA", "JPN", "KOR", "LTU", "LUX", "LVA", "MEX", "NLD", "NOR",
    "NZL", "POL", "PRT", "SVK", "SVN", "SWE", "TUR", "USA",
]

ISO2_TO_ISO3 = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "CH": "CHE", "CY": "CYP", "CZ": "CZE",
    "DE": "DEU", "DK": "DNK", "EE": "EST", "EL": "GRC", "ES": "ESP", "FI": "FIN",
    "FR": "FRA", "HR": "HRV", "HU": "HUN", "IE": "IRL", "IS": "ISL", "IT": "ITA",
    "LT": "LTU", "LU": "LUX", "LV": "LVA", "MT": "MLT", "NL": "NLD", "NO": "NOR",
    "PL": "POL", "PT": "PRT", "RO": "ROU", "SE": "SWE", "SI": "SVN", "SK": "SVK",
    "UK": "GBR", "EU27_2020": "EU27",
}

CCAA_CANON = {
    "Andalucía": "Andalucía",
    "Aragón": "Aragón",
    "Asturias, Principado de": "Asturias",
    "Asturias (Principado de)": "Asturias",
    "Principado de Asturias": "Asturias",
    "Balears, Illes": "Illes Balears",
    "Balears (Illes)": "Illes Balears",
    "Illes Balears": "Illes Balears",
    "Canarias": "Canarias",
    "Cantabria": "Cantabria",
    "Castilla y León": "Castilla y León",
    "Castilla - La Mancha": "Castilla-La Mancha",
    "Castilla-La Mancha": "Castilla-La Mancha",
    "Cataluña": "Cataluña",
    "Comunitat Valenciana": "Comunitat Valenciana",
    "Extremadura": "Extremadura",
    "Galicia": "Galicia",
    "Madrid, Comunidad de": "Comunidad de Madrid",
    "Madrid (Comunidad de)": "Comunidad de Madrid",
    "Comunidad de Madrid": "Comunidad de Madrid",
    "Murcia, Región de": "Región de Murcia",
    "Murcia (Región de)": "Región de Murcia",
    "Región de Murcia": "Región de Murcia",
    "Navarra, Comunidad Foral de": "Navarra",
    "Navarra (Comunidad Foral de)": "Navarra",
    "Comunidad Foral de Navarra": "Navarra",
    "País Vasco": "País Vasco",
    "Rioja, La": "La Rioja",
    "Rioja (La)": "La Rioja",
    "La Rioja": "La Rioja",
}

MANIFEST: dict[str, Any] = {"sources": {}}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_json_cached(url: str, filename: str, timeout: int = 45) -> Any:
    dest = RAW_DIR / filename
    if not dest.exists():
        for attempt in range(3):
            try:
                r = SESSION.get(url, timeout=timeout)
                r.raise_for_status()
                dest.write_bytes(r.content)
                break
            except Exception as e:
                if attempt == 2:
                    raise RuntimeError(f"Failed fetching {url}: {e}") from e
                time.sleep(1.5 * (attempt + 1))
    MANIFEST["sources"][filename] = {
        "url": url,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }
    return json.loads(dest.read_text(encoding="utf-8"))


def dbnomics_fetch_dim(dataset: str, dims: dict[str, list[str]], tag: str) -> list[dict[str, Any]]:
    dim_str = quote(json.dumps(dims, separators=(",", ":")))
    all_docs: list[dict[str, Any]] = []
    offset = 0
    page = 0
    while True:
        url = (
            f"https://api.db.nomics.world/v22/series/OECD/{dataset}"
            f"?dimensions={dim_str}&observations=1&limit=1000&offset={offset}"
        )
        fn = f"oecd_{tag}_p{page}.json"
        j = fetch_json_cached(url, fn, timeout=45)
        docs = j.get("series", {}).get("docs", [])
        all_docs.extend(docs)
        num_found = j.get("series", {}).get("num_found", 0)
        if offset + len(docs) >= num_found or not docs:
            break
        offset += len(docs)
        page += 1
    return all_docs


def parse_dbnomics_docs(docs: list[dict[str, Any]], col_fn) -> pd.DataFrame:
    rows = []
    for d in docs:
        sc = d.get("series_code", "")
        iso3 = sc.split(".")[0]
        if iso3 not in OECD38:
            continue
        metric = col_fn(sc, d)
        if metric is None:
            continue
        periods = d.get("period", [])
        vals = d.get("value", [])
        for p, v in zip(periods, vals):
            if v in (None, "NA", ""):
                continue
            try:
                yr = int(str(p)[:4])
                fv = float(v)
            except Exception:
                continue
            if 1965 <= yr <= 2026:
                rows.append((iso3, yr, metric, fv))
    if not rows:
        return pd.DataFrame(columns=["iso3", "year"])
    df = pd.DataFrame(rows, columns=["iso3", "year", "metric", "val"])
    piv = df.pivot_table(index=["iso3", "year"], columns="metric", values="val", aggfunc="first").reset_index()
    piv.columns.name = None
    return piv


def harvest_jst() -> pd.DataFrame:
    print("[1/5] Harvesting JST Macrohistory Database Release 6...")
    dest = RAW_DIR / "JSTdatasetR6.xlsx"
    url = "https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx"
    if not dest.exists():
        # Reuse verified raw file from sibling investigation if network mirror slow, else download directly
        sibling = ROOT.parent / "14-pensions-payg-vs-funded-audit" / "data" / "raw" / "JSTdatasetR6.xlsx"
        if sibling.exists() and sibling.stat().st_size > 1_000_000:
            shutil.copy2(sibling, dest)
        else:
            r = SESSION.get(url, timeout=60)
            r.raise_for_status()
            dest.write_bytes(r.content)
    MANIFEST["sources"]["JSTdatasetR6.xlsx"] = {
        "url": url,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }
    raw = pd.read_excel(dest, sheet_name=0)
    cols = ["year", "country", "iso", "pop", "rgdpmad", "rgdpbarro", "gdp", "cpi", "iy", "revenue", "expenditure", "debtgdp", "ltrate", "stir", "wage"]
    keep = [c for c in cols if c in raw.columns]
    df = raw[keep].copy()
    df["rev_gdp_pct"] = 100.0 * df["revenue"] / df["gdp"]
    df["exp_gdp_pct"] = 100.0 * df["expenditure"] / df["gdp"]
    df["prim_bal_approx_gdp"] = df["rev_gdp_pct"] - df["exp_gdp_pct"]
    df["iy_pct"] = 100.0 * df["iy"]
    out = PROC_DIR / "jst_fiscal_growth_r6.csv"
    df.to_csv(out, index=False)
    print(f"  JST R6 saved: {len(df)} rows across {df['iso'].nunique()} economies (valid rev/GDP={df['rev_gdp_pct'].notna().sum()})")
    return df


def harvest_oecd_tax_and_prod() -> pd.DataFrame:
    print("[2/5] Harvesting OECD Tax Rates, Wedges, Revenues, Hours & Productivity (DBnomics)...")
    # A. Combined Statutory CIT (DSD_TAX_CIT@DF_CIT)
    cit_docs = dbnomics_fetch_dim(
        "DSD_TAX_CIT@DF_CIT",
        {"MEASURE": ["CIT_C"], "TARGETING": ["ST"], "SECTOR": ["S13"]},
        "cit_stat",
    )
    df_cit = parse_dbnomics_docs(cit_docs, lambda sc, d: "cit_statutory_pct")

    # B. Top Statutory PIT Rate & Threshold (DSD_TAX_PIT@DF_PIT_TOP_EARN_THRESH)
    pit_docs = dbnomics_fetch_dim(
        "DSD_TAX_PIT@DF_PIT_TOP_EARN_THRESH",
        {"MEASURE": ["TS_PIT", "TS_PIT_TH", "PIT_SSC_R_TH"]},
        "pit_top",
    )
    def pit_col(sc: str, d: dict) -> str | None:
        if ".TS_PIT." in sc:
            return "pit_top_statutory_pct"
        if ".PIT_SSC_R_TH." in sc:
            return "pit_ssc_top_marg_pct"
        if ".TS_PIT_TH." in sc:
            return "pit_top_thresh_aw_mult"
        return None
    df_pit = parse_dbnomics_docs(pit_docs, pit_col)

    # C. Taxing Wages: Average & Marginal Tax Wedge (Single no children AW100 & AW167)
    tw_docs = dbnomics_fetch_dim(
        "DSD_TAX_WAGES_COMP@DF_TW_COMP",
        {
            "MEASURE": ["AV_TW", "MR_TW_PE", "AV_R_EMPER_SSC", "AV_R_EMPEE_SSC", "AV_ITR"],
            "HOUSEHOLD_TYPE": ["S_C0"],
            "INCOME_PRINCIPAL": ["AW100", "AW167"],
        },
        "tax_wages_v2",
    )
    def tw_col(sc: str, d: dict) -> str | None:
        parts = sc.split(".")
        if len(parts) < 5:
            return None
        meas, inc = parts[1], parts[4]
        if inc == "AW100":
            return {
                "AV_TW": "tax_wedge_avg_100",
                "MR_TW_PE": "tax_wedge_marg_100",
                "AV_R_EMPER_SSC": "ssc_employer_100",
                "AV_R_EMPEE_SSC": "ssc_employee_100",
                "AV_ITR": "pit_avg_100",
            }.get(meas)
        if inc == "AW167":
            return {"AV_TW": "tax_wedge_avg_167", "MR_TW_PE": "tax_wedge_marg_167"}.get(meas)
        return None
    df_tw = parse_dbnomics_docs(tw_docs, tw_col)

    # D. Comparative Tax Revenues % GDP (DSD_REV_COMP_OECD@DF_RSOECD)
    #    Explicitly separates Individual (T_4210) vs Corporate (T_4220) Net Wealth Taxes
    rev_docs = dbnomics_fetch_dim(
        "DSD_REV_COMP_OECD@DF_RSOECD",
        {
            "MEASURE": ["TAX_REV"],
            "SECTOR": ["S13"],
            "STANDARD_REVENUE": ["_T", "T_1100", "T_1200", "T_2000", "T_4000", "T_4200", "T_4210", "T_4220", "T_4300", "T_5000", "T_5111"],
            "UNIT_MEASURE": ["PT_B1GQ"],
        },
        "rev_gdp_v2",
    )
    rev_map = {
        "._T._T.": "rev_total_tax_gdp",
        ".T_1100._T.": "rev_pit_gdp",
        ".T_1200._T.": "rev_cit_gdp",
        ".T_2000._T.": "rev_ssc_gdp",
        ".T_4000._T.": "rev_property_gdp",
        ".T_4200._T.": "rev_net_wealth_gdp",
        ".T_4210._T.": "rev_net_wealth_ind_gdp",
        ".T_4220._T.": "rev_net_wealth_corp_gdp",
        ".T_4300._T.": "rev_estate_gift_gdp",
        ".T_5000._T.": "rev_goods_serv_gdp",
        ".T_5111._T.": "rev_vat_gdp",
    }
    def rev_col(sc: str, d: dict) -> str | None:
        for pat, col in rev_map.items():
            if pat in sc:
                return col
        return None
    df_rev = parse_dbnomics_docs(rev_docs, rev_col)

    # E. Effective Corporate Tax Rates EATR & EMTR (DSD_ETR@DF_ETR_BASELINE)
    etr_docs = dbnomics_fetch_dim(
        "DSD_ETR@DF_ETR_BASELINE",
        {"MEASURE": ["EATR", "EMTR"], "ETR_SCENARIO": ["FIXED"], "ETR_TAX_TYPE": ["AWS"]},
        "etr_corp",
    )
    def etr_col(sc: str, d: dict) -> str | None:
        if ".EATR." in sc and ".BASELINE." in sc:
            return "cit_eatr_pct"
        if ".EMTR." in sc and ".BASELINE." in sc:
            return "cit_emtr_pct"
        return None
    df_etr = parse_dbnomics_docs(etr_docs, etr_col)

    # F. OECD Average Annual Hours Worked (DSD_HW@DF_AVG_ANN_HRS_WKD)
    hw_docs = dbnomics_fetch_dim(
        "DSD_HW@DF_AVG_ANN_HRS_WKD",
        {"WORKER_STATUS": ["_T"], "WORK_PERIOD": ["A"]},
        "hours_worked",
    )
    df_hw = parse_dbnomics_docs(hw_docs, lambda sc, d: "annual_hours_worked")

    # G. OECD Productivity Levels (GDPHRS & GNIHRS in Constant PPP USD)
    pdb_lv_docs = dbnomics_fetch_dim(
        "DSD_PDB@DF_PDB_LV",
        {"MEASURE": ["GDPHRS", "GNIHRS", "GDPPOP"], "PRICE_BASE": ["Q", "V"], "ACTIVITY": ["_T"]},
        "pdb_levels_v2",
    )
    def lv_col(sc: str, d: dict) -> str | None:
        if ".GDPHRS." in sc and "USD_PPP_H.Q." in sc:
            return "gdp_per_hour_ppp"
        if ".GNIHRS." in sc and "USD_PPP_H.Q." in sc:
            return "gni_per_hour_ppp"
        if ".GDPHRS." in sc and "USD_PPP_H.V." in sc:
            return "gdp_per_hour_ppp_curr"
        if ".GNIHRS." in sc and "USD_PPP_H.V." in sc:
            return "gni_per_hour_ppp_curr"
        if ".GDPPOP." in sc and "USD_PPP_PS.Q." in sc:
            return "gdp_per_cap_ppp"
        return None
    df_lv = parse_dbnomics_docs(pdb_lv_docs, lv_col)

    # H. OECD Productivity Growth (MFPH, GDPHRS growth, HRSPOP)
    pdb_gr_docs = dbnomics_fetch_dim(
        "DSD_PDB@DF_PDB_GR",
        {"MEASURE": ["MFPH", "GDPHRS", "HRSPOP"], "ACTIVITY": ["_T"], "TRANSFORMATION": ["GY"]},
        "pdb_growth",
    )
    def gr_col(sc: str, d: dict) -> str | None:
        if ".MFPH." in sc and ".PA." in sc:
            return "mfp_growth_pct"
        if ".GDPHRS." in sc and ".PA." in sc:
            return "gdphrs_growth_pct"
        if ".HRSPOP." in sc and ".PA." in sc:
            return "hrspop_growth_pct"
        return None
    df_gr = parse_dbnomics_docs(pdb_gr_docs, gr_col)

    # Merge all OECD tables cleanly
    dfs = [df_rev, df_cit, df_pit, df_tw, df_etr, df_hw, df_lv, df_gr]
    panel = dfs[0]
    for sub in dfs[1:]:
        if not sub.empty:
            panel = panel.merge(sub, on=["iso3", "year"], how="outer")
    panel = panel.sort_values(["iso3", "year"]).reset_index(drop=True)
    out = PROC_DIR / "oecd_tax_productivity_panel.csv"
    panel.to_csv(out, index=False)
    print(f"  OECD panel saved: {len(panel)} rows, {panel['iso3'].nunique()} countries, cols={list(panel.columns)}")
    return panel


def parse_eurostat_json(j: dict[str, Any], value_name: str) -> pd.DataFrame:
    dims = j["id"]
    sizes = j["size"]
    cat_maps = []
    for d in dims:
        idx_map = j["dimension"][d]["category"]["index"]
        inv = {v: k for k, v in idx_map.items()}
        cat_maps.append(inv)
    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]
    rows = []
    for k_str, val in j.get("value", {}).items():
        if val is None:
            continue
        idx = int(k_str)
        rec: dict[str, Any] = {value_name: float(val)}
        for i, d in enumerate(dims):
            pos = (idx // strides[i]) % sizes[i]
            rec[d] = cat_maps[i][pos]
        rows.append(rec)
    return pd.DataFrame(rows)


def harvest_eurostat() -> pd.DataFrame:
    print("[3/5] Harvesting Eurostat EU/EFTA GFCF, Labor Productivity & Tax Aggregates...")
    geos = list(ISO2_TO_ISO3.keys())
    geo_q = "&".join(f"geo={g}" for g in geos)
    specs = [
        ("eurostat_gfcf_gdp.json", f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nama_10_gdp?format=JSON&lang=en&unit=PC_GDP&na_item=P51G&sinceTimePeriod=2000&{geo_q}", "eu_gfcf_gdp"),
        ("eurostat_lprod_hw.json", f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nama_10_lp_ulc?format=JSON&lang=en&unit=I15&na_item=RLPR_HW&sinceTimePeriod=2000&{geo_q}", "eu_rlpr_hw_i15"),
        ("eurostat_tax_total.json", f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/gov_10a_taxag?format=JSON&lang=en&unit=PC_GDP&sector=S13&na_item=D2_D5_D91_D61_M_D995&sinceTimePeriod=2000&{geo_q}", "eu_total_tax_gdp"),
        ("eurostat_tax_cit.json", f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/gov_10a_taxag?format=JSON&lang=en&unit=PC_GDP&sector=S13&na_item=D51B&sinceTimePeriod=2000&{geo_q}", "eu_cit_rev_gdp"),
        ("eurostat_tax_vat.json", f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/gov_10a_taxag?format=JSON&lang=en&unit=PC_GDP&sector=S13&na_item=D211&sinceTimePeriod=2000&{geo_q}", "eu_vat_rev_gdp"),
    ]
    merged = None
    for fn, url, col in specs:
        j = fetch_json_cached(url, fn)
        df = parse_eurostat_json(j, col)
        df["iso3"] = df["geo"].map(ISO2_TO_ISO3)
        df["year"] = df["time"].astype(int)
        df = df[["iso3", "year", col]].dropna()
        merged = df if merged is None else merged.merge(df, on=["iso3", "year"], how="outer")
    merged = merged.sort_values(["iso3", "year"]).reset_index(drop=True)
    out = PROC_DIR / "eurostat_fiscal_prod_panel.csv"
    merged.to_csv(out, index=False)
    print(f"  Eurostat panel saved: {len(merged)} rows across {merged['iso3'].nunique()} geos")
    return merged


def harvest_wdi() -> pd.DataFrame:
    print("[4/5] Harvesting World Bank WDI (GDP/cap, GNI/GDP, GFCF, FDI, R&D, LFP) + V-Dem v14 Institutions...")
    iso_list = ";".join(OECD38 + ["BGR", "HRV", "CYP", "MLT", "ROU"])
    indicators = {
        "NY.GDP.PCAP.KD": "wdi_rgdp_pc",
        "NE.GDI.FTOT.ZS": "wdi_gfcf_gdp",
        "BX.KLT.DINV.WD.GD.ZS": "wdi_fdi_inflow_gdp",
        "GB.XPD.RSDV.GD.ZS": "wdi_rd_gdp",
        "SL.TLF.ACTI.ZS": "wdi_lfp_15_64",
        "NY.GNP.MKTP.CD": "wdi_gni_usd",
        "NY.GDP.MKTP.CD": "wdi_gdp_usd",
    }
    merged = None
    for ind, col in indicators.items():
        url = f"https://api.worldbank.org/v2/country/{iso_list}/indicator/{ind}?format=json&per_page=10000&date=1980:2025"
        j = fetch_json_cached(url, f"wdi_{ind}.json")
        recs = j[1] if isinstance(j, list) and len(j) > 1 and j[1] else []
        rows = []
        for r in recs:
            if r.get("value") is not None and r.get("countryiso3code"):
                rows.append((r["countryiso3code"], int(r["date"]), float(r["value"])))
        df = pd.DataFrame(rows, columns=["iso3", "year", col])
        merged = df if merged is None else merged.merge(df, on=["iso3", "year"], how="outer")

    # Official V-Dem v14 Rule of Law & Clean Governance (1 - Political Corruption) via OWID mirror
    vdem_specs = [
        ("vdem_rule_of_law_owid.csv", "https://ourworldindata.org/grapher/rule-of-law-index.csv?v=1&csvType=full&useColumnShortNames=true", "wdi_rule_of_law"),
        ("vdem_corruption_owid.csv", "https://ourworldindata.org/grapher/political-corruption-index.csv?v=1&csvType=full&useColumnShortNames=true", "vdem_corruption"),
    ]
    for fn, url, col in vdem_specs:
        dest = RAW_DIR / fn
        if not dest.exists():
            sib = ROOT.parent / "12-austrian-monetary-audit" / "data" / "raw" / fn
            if sib.exists() and sib.stat().st_size > 100_000:
                shutil.copy2(sib, dest)
            else:
                r = SESSION.get(url, timeout=45)
                r.raise_for_status()
                dest.write_bytes(r.content)
        MANIFEST["sources"][fn] = {"url": url, "bytes": dest.stat().st_size, "sha256": sha256_file(dest)}
        vdf = pd.read_csv(dest)
        cols_l = {c.lower(): c for c in vdf.columns}
        c_code = cols_l["code"]
        c_year = cols_l["year"]
        val_col = [c for c in vdf.columns if c.lower() not in ("entity", "code", "year", "owid_region")][0]
        vsub = vdf[vdf[c_code].isin(OECD38 + ["BGR", "HRV", "CYP", "MLT", "ROU"])][[c_code, c_year, val_col]].copy()
        vsub.columns = ["iso3", "year", col]
        vsub["year"] = vsub["year"].astype(int)
        vsub = vsub[(vsub["year"] >= 1980) & (vsub["year"] <= 2025)]
        merged = merged.merge(vsub, on=["iso3", "year"], how="outer")

    # Clean governance proxy: average of V-Dem Rule of Law & (1 - Political Corruption), 0-1 scale
    merged["wdi_gov_eff"] = 0.5 * (merged["wdi_rule_of_law"] + (1.0 - merged["vdem_corruption"]))
    merged["wdi_gni_to_gdp_ratio"] = merged["wdi_gni_usd"] / merged["wdi_gdp_usd"]
    merged = merged.sort_values(["iso3", "year"]).reset_index(drop=True)
    out = PROC_DIR / "wdi_macro_governance_panel.csv"
    merged.to_csv(out, index=False)
    print(f"  WDI + V-Dem panel saved: {len(merged)} rows across {merged['iso3'].nunique()} economies")
    return merged


def match_ccaa(name: str) -> str | None:
    for raw_k, canon in CCAA_CANON.items():
        if name.startswith(raw_k + ".") or name.startswith(raw_k + " ") or name == raw_k:
            return canon
    return None


def harvest_spain_ine() -> pd.DataFrame:
    print("[5/5] Harvesting Spain INE 17-CCAA Regional Accounts, Household Direct Tax, Corporations & Migration...")
    # 1. CRE 82285: GDP per capita by CCAA
    j_gdp_pc = fetch_json_cached("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/82285?nult=30", "ine_cre_gdp_pc_82285.json")
    rows_pc = []
    for s in j_gdp_pc:
        nm = s.get("Nombre", "")
        if "Dato base" not in nm or "Precios corrientes" not in nm:
            continue
        ccaa = match_ccaa(nm)
        if not ccaa:
            continue
        for pt in s.get("Data", []):
            if pt.get("Valor") is not None:
                rows_pc.append((ccaa, int(pt["Anyo"]), float(pt["Valor"])))
    df_pc = pd.DataFrame(rows_pc, columns=["ccaa", "year", "gdp_pc_eur"]).drop_duplicates(["ccaa", "year"])

    # 2. CRE 82284: Total GDP by CCAA + Total Nacional (miles de euros)
    j_gdp = fetch_json_cached("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/82284?nult=30", "ine_cre_gdp_tot_82284.json")
    rows_gdp = []
    nat_gdp_rows = {}
    for s in j_gdp:
        nm = s.get("Nombre", "")
        if "Dato base" not in nm or "Precios corrientes" not in nm:
            continue
        if nm.startswith("Total Nacional."):
            for pt in s.get("Data", []):
                if pt.get("Valor") is not None:
                    nat_gdp_rows[int(pt["Anyo"])] = float(pt["Valor"])
            continue
        ccaa = match_ccaa(nm)
        if not ccaa:
            continue
        for pt in s.get("Data", []):
            if pt.get("Valor") is not None:
                rows_gdp.append((ccaa, int(pt["Anyo"]), float(pt["Valor"])))
    df_gdp = pd.DataFrame(rows_gdp, columns=["ccaa", "year", "gdp_keur"]).drop_duplicates(["ccaa", "year"])
    df_gdp["spain_nat_gdp_keur"] = df_gdp["year"].map(nat_gdp_rows)

    # 3. CRE 82286: Real GDP volume annual growth % by CCAA
    j_gvol = fetch_json_cached("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/82286?nult=30", "ine_cre_gdp_vol_82286.json")
    rows_gvol = []
    for s in j_gvol:
        nm = s.get("Nombre", "")
        ccaa = match_ccaa(nm)
        if not ccaa:
            continue
        for pt in s.get("Data", []):
            if pt.get("Valor") is not None:
                rows_gvol.append((ccaa, int(pt["Anyo"]), float(pt["Valor"])))
    df_gvol = pd.DataFrame(rows_gvol, columns=["ccaa", "year", "real_gdp_growth_pct"]).drop_duplicates(["ccaa", "year"])

    # 4. CRE 83850: Gross Fixed Capital Formation by CCAA (miles de euros)
    j_gfcf = fetch_json_cached("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/83850?nult=30", "ine_cre_gfcf_83850.json")
    rows_gfcf = []
    for s in j_gfcf:
        nm = s.get("Nombre", "")
        if "Dato base" not in nm:
            continue
        ccaa = match_ccaa(nm)
        if not ccaa:
            continue
        for pt in s.get("Data", []):
            if pt.get("Valor") is not None:
                rows_gfcf.append((ccaa, int(pt["Anyo"]), float(pt["Valor"])))
    df_gfcf = pd.DataFrame(rows_gfcf, columns=["ccaa", "year", "gfcf_keur"]).drop_duplicates(["ccaa", "year"])

    # 5. CRE 45600: Annual labor productivity growth % by CCAA
    j_prod = fetch_json_cached("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/45600?nult=30", "ine_cre_prod_45600.json")
    rows_prod = []
    for s in j_prod:
        nm = s.get("Nombre", "")
        ccaa = match_ccaa(nm)
        if not ccaa:
            continue
        for pt in s.get("Data", []):
            if pt.get("Valor") is not None:
                rows_prod.append((ccaa, int(pt["Anyo"]), float(pt["Valor"])))
    df_prod = pd.DataFrame(rows_prod, columns=["ccaa", "year", "prod_growth_pct"]).drop_duplicates(["ccaa", "year"])

    # 6. CRE 80156: Household Secondary Income Distribution by CCAA
    #    Captures ESA 2010 D.5 direct income/wealth taxes AND taxable social benefits (pensions) denominator!
    j_sec = fetch_json_cached("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/80156?nult=30", "ine_cre_hh_tax_80156.json")
    rows_sec = []
    for s in j_sec:
        nm = s.get("Nombre", "")
        ccaa = match_ccaa(nm)
        if not ccaa:
            continue
        col = None
        if "RECURSOS: Saldo de rentas primarias brutas" in nm:
            col = "hh_primary_inc_keur"
        elif "RECURSOS: Prestaciones sociales distintas de las transferencias sociales en especie" in nm:
            col = "hh_soc_benefits_keur"
        elif "EMPLEOS: Impuestos corrientes sobre la renta, patrimonio" in nm:
            col = "hh_direct_tax_keur"
        elif "EMPLEOS: Cotizaciones sociales netas" in nm:
            col = "hh_ssc_paid_keur"
        elif "EMPLEOS: Renta disponible bruta" in nm:
            col = "hh_disp_inc_keur"
        if not col:
            continue
        for pt in s.get("Data", []):
            if pt.get("Valor") is not None:
                rows_sec.append((ccaa, int(pt["Anyo"]), col, float(pt["Valor"])))
    df_sec = pd.DataFrame(rows_sec, columns=["ccaa", "year", "col", "val"]).pivot_table(
        index=["ccaa", "year"], columns="col", values="val", aggfunc="first"
    ).reset_index()
    df_sec.columns.name = None

    # 7. SM 49259: New Corporations Created & Subscribed Capital (deduplicate uniprovincial CCAA/province pairs!)
    j_sm = fetch_json_cached("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/49259?nult=180", "ine_sm_created_49259.json")
    rows_sm = []
    seen_sm: set[tuple[str, str]] = set()
    for s in j_sm:
        nm = s.get("Nombre", "")
        if "Sociedades Constituídas. Mercantiles." not in nm:
            continue
        ccaa = match_ccaa(nm)
        if not ccaa:
            continue
        col = None
        if "Número de Sociedades" in nm:
            col = "new_firms_n"
        elif "Capital." in nm or "Capital Suscrito" in nm:
            col = "new_firms_cap_keur"
        if not col or (ccaa, col) in seen_sm:
            continue
        seen_sm.add((ccaa, col))
        for pt in s.get("Data", []):
            if pt.get("Valor") is not None:
                rows_sm.append((ccaa, int(pt["Anyo"]), col, float(pt["Valor"])))
    df_sm_raw = pd.DataFrame(rows_sm, columns=["ccaa", "year", "col", "val"])
    if not df_sm_raw.empty:
        counts = df_sm_raw.groupby(["ccaa", "year", "col"]).size().reset_index(name="n_obs")
        sums = df_sm_raw.groupby(["ccaa", "year", "col"])["val"].sum().reset_index()
        df_sm_agg = sums.merge(counts, on=["ccaa", "year", "col"])
        df_sm_agg = df_sm_agg[df_sm_agg["n_obs"].isin([1, 12])]
        df_sm = df_sm_agg.pivot_table(index=["ccaa", "year"], columns="col", values="val", aggfunc="first").reset_index()
        df_sm.columns.name = None
    else:
        df_sm = pd.DataFrame(columns=["ccaa", "year"])

    # 8. EMCR 69762: Net Migration Balances by CCAA (Saldo total, Saldo interior, Saldo exterior)
    j_mig = fetch_json_cached("https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/69762?nult=15", "ine_emcr_saldos_69762.json")
    rows_mig = []
    for s in j_mig:
        nm = s.get("Nombre", "")
        if ". Total. Total. Ambos sexos." not in nm:
            continue
        ccaa = match_ccaa(nm)
        if not ccaa:
            continue
        col = None
        if "Saldo total." in nm:
            col = "mig_net_total"
        elif "Saldo interior." in nm:
            col = "mig_net_internal"
        elif "Saldo exterior." in nm:
            col = "mig_net_external"
        if not col:
            continue
        for pt in s.get("Data", []):
            if pt.get("Valor") is not None:
                rows_mig.append((ccaa, int(pt["Anyo"]), col, float(pt["Valor"])))
    df_mig = pd.DataFrame(rows_mig, columns=["ccaa", "year", "col", "val"]).pivot_table(
        index=["ccaa", "year"], columns="col", values="val", aggfunc="first"
    ).reset_index()
    df_mig.columns.name = None

    # Merge Spain 17-CCAA panel
    sp = df_pc
    for sub in [df_gdp, df_gvol, df_gfcf, df_prod, df_sec, df_sm, df_mig]:
        if not sub.empty:
            sp = sp.merge(sub, on=["ccaa", "year"], how="outer")
    sp["pop_implied_k"] = sp["gdp_keur"] / sp["gdp_pc_eur"]
    sp["gfcf_gdp_pct"] = 100.0 * sp["gfcf_keur"] / sp["gdp_keur"]
    sp["hh_eff_direct_tax_pct"] = 100.0 * sp["hh_direct_tax_keur"] / sp["hh_primary_inc_keur"]
    sp["hh_eff_direct_tax_totinc_pct"] = 100.0 * sp["hh_direct_tax_keur"] / (sp["hh_primary_inc_keur"] + sp["hh_soc_benefits_keur"])
    sp["hh_pension_share_pct"] = 100.0 * sp["hh_soc_benefits_keur"] / sp["hh_primary_inc_keur"]
    sp["hh_eff_total_wedge_pct"] = 100.0 * (sp["hh_direct_tax_keur"] + sp["hh_ssc_paid_keur"]) / sp["hh_primary_inc_keur"]
    if "new_firms_n" in sp.columns:
        sp["new_firms_per_10k"] = 10.0 * sp["new_firms_n"] / sp["pop_implied_k"]
    if "mig_net_internal" in sp.columns:
        sp["mig_internal_per_1k"] = sp["mig_net_internal"] / sp["pop_implied_k"]
        sp["mig_total_per_1k"] = sp["mig_net_total"] / sp["pop_implied_k"]

    sp = sp.sort_values(["ccaa", "year"]).reset_index(drop=True)
    out = PROC_DIR / "spain_17ccaa_fiscal_panel.csv"
    sp.to_csv(out, index=False)
    print(f"  Spain 17-CCAA panel saved: {len(sp)} rows across {sp['ccaa'].nunique()} CCAAs, yrs {int(sp['year'].min())}-{int(sp['year'].max())}")
    return sp


def main() -> None:
    harvest_jst()
    harvest_oecd_tax_and_prod()
    harvest_eurostat()
    harvest_wdi()
    harvest_spain_ine()

    m_path = PROC_DIR / "harvest_manifest.json"
    m_path.write_text(json.dumps(MANIFEST, indent=2), encoding="utf-8")
    print(f"[DONE] All real public datasets harvested cleanly ({len(MANIFEST['sources'])} raw files cached).")


if __name__ == "__main__":
    main()
