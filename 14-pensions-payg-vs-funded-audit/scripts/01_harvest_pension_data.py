#!/usr/bin/env python3
"""
Module 01 — 100% Real Official Public Data Harvester
(`14-pensions-payg-vs-funded-audit`).

Programmatically harvests, caches, parses, and manifests 5 authoritative public
pension, demographic, and macro-return datasets:
  1. JST Macrohistory Database R6 (1870-2020, 18 economies): equity, bond, bill,
     housing, safe & risky total returns, wages, CPI, population, real GDP/cap
     (for the 150-year Samuelson-Aaron `r` vs. `g + n` empirical test).
  2. Eurostat JSON-stat API (2000-2100): EUROPOP2023 projections (`proj_23ndbi`,
     all 6 sensitivity variants BSL/HMIGR/LMIGR/NMIGR/LFRT/LMRT), pension
     expenditure % GDP (`spr_exp_pens`), COFOG old-age spending (`gov_10a_exp`),
     aggregate replacement ratio (`ilc_pnp3`), relative median income 65+
     (`ilc_pnp2`), elderly poverty 65+ (`ilc_li02`), life expectancy at 65
     (`demo_mlexpec`), employment rate 55-64 (`lfsi_emp_a`), fertility
     (`demo_find`), household pension entitlements % GDP (`nasa_10_f_bs` F63),
     and historical broad-age population (`demo_pjanbroad`).
  3. OECD Global Pension Statistics via DBnomics (`OECD/DSD_FP@DF_FPS`,
     1981-2024): funded pension assets (% GDP), contributions (% GDP), and
     benefits (% GDP) across 38 OECD economies (incl. Chile, Switzerland,
     Netherlands, Denmark, Iceland, Sweden, USA, UK, Australia, Spain, etc.).
  4. World Bank WDI API (1960-2025): old-age dependency (`SP.POP.DPND.OL`),
     fertility (`SP.DYN.TFRT.IN`), life expectancy (`SP.DYN.LE00.IN`), gross
     national savings (`NY.GNS.ICTR.ZS`), and real GDP/cap (`NY.GDP.PCAP.KD`).
  5. INE Spain Tempus API (1998-2076): National long-run old-age dependency
     projection (`36670`, through 2076), 17-CCAA (`36712`) & 52-province
     (`36756`) projections through 2041, historical 52-province dependency
     (`67305`, through 2026), 17-CCAA aging index (`77156`), projected
     mortality/life-expectancy tables (`36775`, through 2075), projected
     fertility (`36769`), and EAES wages by age (`28201`) & CCAA (`80180`).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "OpenScienceLab-PensionsAudit/1.0"}

OECD_38 = [
    "AUS", "AUT", "BEL", "CAN", "CHE", "CHL", "COL", "CRI", "CZE", "DEU",
    "DNK", "ESP", "EST", "FIN", "FRA", "GBR", "GRC", "HUN", "IRL", "ISL",
    "ISR", "ITA", "JPN", "KOR", "LTU", "LUX", "LVA", "MEX", "NLD", "NOR",
    "NZL", "POL", "PRT", "SVK", "SVN", "SWE", "TUR", "USA",
]

ISO2_TO_ISO3 = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "CH": "CHE", "CY": "CYP",
    "CZ": "CZE", "DE": "DEU", "DK": "DNK", "EE": "EST", "EL": "GRC",
    "ES": "ESP", "FI": "FIN", "FR": "FRA", "HR": "HRV", "HU": "HUN",
    "IE": "IRL", "IS": "ISL", "IT": "ITA", "LT": "LTU", "LU": "LUX",
    "LV": "LVA", "MT": "MLT", "NL": "NLD", "NO": "NOR", "PL": "POL",
    "PT": "PRT", "RO": "ROU", "SE": "SWE", "SI": "SVN", "SK": "SVK",
    "UK": "GBR", "EU27_2020": "EU27",
}

CCAA_CANON = {
    "Total Nacional": "Total Nacional",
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
    "Ceuta": "Ceuta",
    "Ceuta (Ciudad Autónoma de)": "Ceuta",
    "Melilla": "Melilla",
    "Melilla (Ciudad Autónoma de)": "Melilla",
}


def fetch_cached(url: str, raw_name: str, timeout: int = 45) -> bytes:
    dest = RAW_DIR / raw_name
    if dest.exists() and dest.stat().st_size > 200:
        return dest.read_bytes()
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return data


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_eurostat_jsonstat(raw: bytes) -> pd.DataFrame:
    j = json.loads(raw.decode("utf-8"))
    dims = j["id"]
    sizes = j["size"]
    cat_lists = []
    for d in dims:
        idx_map = j["dimension"][d]["category"]["index"]
        if isinstance(idx_map, dict):
            ordered = [k for k, _ in sorted(idx_map.items(), key=lambda kv: kv[1])]
        else:
            ordered = list(idx_map)
        cat_lists.append(ordered)

    vals = j.get("value", {})
    rows = []
    if isinstance(vals, dict):
        items = ((int(k), v) for k, v in vals.items() if v is not None)
    else:
        items = ((i, v) for i, v in enumerate(vals) if v is not None)

    for flat_idx, val in items:
        rem = flat_idx
        coords = [None] * len(dims)
        for i in range(len(dims) - 1, -1, -1):
            s = sizes[i]
            coords[i] = cat_lists[i][rem % s]
            rem //= s
        row = dict(zip(dims, coords))
        row["value"] = float(val)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. JST Macrohistory R6 (1870-2020, 18 Economies)
# ---------------------------------------------------------------------------
def harvest_jst_r6() -> dict[str, Any]:
    print("  [1/5] Preparing JST Macrohistory Database R6 (1870-2020)...")
    dest = RAW_DIR / "JSTdatasetR6.xlsx"
    if not dest.exists():
        # Check sibling repo caches before remote download
        for sib in [
            REPO / "13-housing-fiat-supply-audit" / "data" / "raw" / "JSTdatasetR6.xlsx",
            REPO / "12-austrian-monetary-audit" / "data" / "raw" / "JSTdatasetR6.xlsx",
        ]:
            if sib.exists() and sib.stat().st_size > 500_000:
                shutil.copy2(sib, dest)
                break
        if not dest.exists():
            fetch_cached(
                "https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx?t=1662029183",
                "JSTdatasetR6.xlsx",
                timeout=60,
            )

    df = pd.read_excel(dest, sheet_name="Sheet1")
    keep = [
        "year", "country", "iso", "pop", "rgdpmad", "rgdpbarro", "cpi", "wage",
        "ltrate", "bill_rate", "bond_rate", "bond_tr", "eq_tr", "eq_div_rtn",
        "eq_capgain", "housing_tr", "capital_tr", "risky_tr", "safe_tr",
        "eq_tr_interp", "debtgdp", "revenue", "expenditure",
    ]
    keep = [c for c in keep if c in df.columns]
    sub = df[keep].copy().sort_values(["iso", "year"]).reset_index(drop=True)
    out = PROC_DIR / "jst_returns_wages_r6.csv"
    sub.to_csv(out, index=False)
    print(f"    JST R6: {len(sub)} rows, {sub['iso'].nunique()} economies ({int(sub['year'].min())}-{int(sub['year'].max())})")
    return {
        "source": "Jordà-Schularick-Taylor Macrohistory Database R6 (1870-2020, 18 advanced economies; QJE 2019 Rate of Return on Everything)",
        "rows": int(len(sub)),
        "raw_sha256": sha256_file(dest),
    }


# ---------------------------------------------------------------------------
# 2. Eurostat Pensions, Projections (EUROPOP2023), Poverty & Entitlements
# ---------------------------------------------------------------------------
def harvest_eurostat() -> dict[str, Any]:
    print("  [2/5] Harvesting Eurostat official pension, poverty & EUROPOP2023 APIs...")
    base = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"

    # A. EUROPOP2023 Demographic Projections (all 6 scenarios, 2022-2100)
    raw_proj = fetch_cached(
        f"{base}/proj_23ndbi?format=JSON&lang=en&indic_de=OLDDEP1&indic_de=OLDDEP3&indic_de=MEDAGEPOP&indic_de=JAN&indic_de=LBIRTH",
        "eurostat_proj_23ndbi.json",
        timeout=60,
    )
    df_proj = parse_eurostat_jsonstat(raw_proj)
    df_proj["year"] = df_proj["time"].astype(int)
    df_proj["iso3"] = df_proj["geo"].map(ISO2_TO_ISO3)
    df_proj = df_proj[df_proj["iso3"].notna()].copy()
    proj_piv = df_proj.pivot_table(
        index=["geo", "iso3", "projection", "year"],
        columns="indic_de",
        values="value",
        aggfunc="first",
    ).reset_index()
    proj_piv.to_csv(PROC_DIR / "eurostat_proj23_demographics.csv", index=False)

    # B. Annual European Pension Adequacy, Spending, Life Exp, Employment, Fertility, F63 Assets
    specs = [
        ("spr_exp_pens_total", "spr_exp_pens?format=JSON&lang=en&spdepb=TOTAL&spdepm=TOTAL&unit=PC_GDP&sinceTimePeriod=1995", "pension_exp_total_gdp"),
        ("spr_exp_pens_old", "spr_exp_pens?format=JSON&lang=en&spdepb=OLD&spdepm=TOTAL&unit=PC_GDP&sinceTimePeriod=1995", "pension_exp_old_gdp"),
        ("gov_cofog_oldage", "gov_10a_exp?format=JSON&lang=en&cofog99=GF1002&na_item=TE&sector=S13&unit=PC_GDP&sinceTimePeriod=1995", "cofog_oldage_gdp"),
        ("ilc_pnp3_arr", "ilc_pnp3?format=JSON&lang=en&sex=T&sinceTimePeriod=2005", "agg_replacement_ratio"),
        ("ilc_pnp2_relinc", "ilc_pnp2?format=JSON&lang=en&sex=T&sinceTimePeriod=2005", "rel_median_income_65plus"),
        ("ilc_li02_pov65", "ilc_li02?format=JSON&lang=en&age=Y_GE65&sex=T&unit=PC&rskpovth=B_60&statinfo=MED_EI&sinceTimePeriod=2005", "elderly_poverty_65plus_pct"),
        ("ilc_li02_pov_18_64", "ilc_li02?format=JSON&lang=en&age=Y18-64&sex=T&unit=PC&rskpovth=B_60&statinfo=MED_EI&sinceTimePeriod=2005", "working_age_poverty_18_64_pct"),
        ("ilc_li02_pov_all", "ilc_li02?format=JSON&lang=en&age=TOTAL&sex=T&unit=PC&rskpovth=B_60&statinfo=MED_EI&sinceTimePeriod=2005", "total_poverty_pct"),
        ("demo_mlexpec_65", "demo_mlexpec?format=JSON&lang=en&sex=T&age=Y65&sinceTimePeriod=1990", "life_exp_at_65"),
        ("lfsi_emp_55_64", "lfsi_emp_a?format=JSON&lang=en&age=Y55-64&sex=T&indic_em=EMP_LFS&unit=PC_POP&sinceTimePeriod=1995", "emp_rate_55_64_pct"),
        ("lfsi_emp_25_54", "lfsi_emp_a?format=JSON&lang=en&age=Y25-54&sex=T&indic_em=EMP_LFS&unit=PC_POP&sinceTimePeriod=1995", "emp_rate_25_54_pct"),
        ("demo_find_tfr", "demo_find?format=JSON&lang=en&indic_de=TOTFERRT&sinceTimePeriod=1990", "total_fertility_rate"),
        ("nasa_f63_hh", "nasa_10_f_bs?format=JSON&lang=en&na_item=F63&sector=S14_S15&finpos=ASS&unit=PC_GDP&co_nco=NCO&sinceTimePeriod=1995", "hh_pension_entitlements_gdp"),
        ("demo_olddep_hist", "demo_pjanind?format=JSON&lang=en&indic_de=OLDDEP1&sinceTimePeriod=1990", "old_dep_ratio_hist"),
    ]

    merged = None
    for fname, qs, col in specs:
        raw = fetch_cached(f"{base}/{qs}", f"eurostat_{fname}.json", timeout=45)
        df = parse_eurostat_jsonstat(raw)
        if df.empty:
            print(f"    [WARN] Empty Eurostat table {fname}")
            continue
        df["year"] = df["time"].astype(int)
        df["iso3"] = df["geo"].map(ISO2_TO_ISO3)
        df = df[df["iso3"].notna()][["geo", "iso3", "year", "value"]].rename(columns={"value": col})
        df = df.groupby(["geo", "iso3", "year"], as_index=False)[col].mean()
        merged = df if merged is None else merged.merge(df, on=["geo", "iso3", "year"], how="outer")

    assert merged is not None
    merged = merged.sort_values(["geo", "year"]).reset_index(drop=True)
    merged.to_csv(PROC_DIR / "eurostat_pension_panel.csv", index=False)
    print(f"    Eurostat projections: {len(proj_piv)} rows ({proj_piv['geo'].nunique()} geos, {int(proj_piv['year'].min())}-{int(proj_piv['year'].max())})")
    print(f"    Eurostat annual panel: {len(merged)} rows ({merged['geo'].nunique()} geos, {int(merged['year'].min())}-{int(merged['year'].max())})")
    return {
        "source": "Eurostat JSON-stat API (proj_23ndbi EUROPOP2023, spr_exp_pens, gov_10a_exp GF1002, ilc_pnp3, ilc_pnp2, ilc_li02, demo_mlexpec, lfsi_emp_a, demo_find, nasa_10_f_bs F63, demo_pjanind)",
        "rows_proj": int(len(proj_piv)),
        "rows_panel": int(len(merged)),
    }


# ---------------------------------------------------------------------------
# 3. OECD Global Pension Statistics via DBnomics (38 OECD Economies, 1981-2024)
# ---------------------------------------------------------------------------
def harvest_oecd_pensions() -> dict[str, Any]:
    print("  [3/5] Harvesting OECD Global Pension Statistics via DBnomics (38 OECD economies)...")
    measures = [
        ("1000", "funded_pension_assets_gdp"),
        ("3100", "funded_pension_contrib_gdp"),
        ("4000", "funded_pension_benefits_gdp"),
    ]
    all_rows = []
    for mcode, col in measures:
        # Fetch in 2 batches of 19 countries to keep URL compact
        for b_idx, chunk in enumerate([OECD_38[:19], OECD_38[19:]]):
            sids = ",".join(f"OECD/DSD_FP@DF_FPS/{c}.A.{mcode}.PT_B1GQ._T._T._T" for c in chunk)
            raw = fetch_cached(
                f"https://api.db.nomics.world/v22/series?series_ids={sids}&observations=1",
                f"oecd_fps_{mcode}_b{b_idx}.json",
                timeout=45,
            )
            j = json.loads(raw.decode("utf-8"))
            for doc in j.get("series", {}).get("docs", []):
                iso3 = doc["series_code"].split(".")[0]
                for p, v in zip(doc.get("period", []), doc.get("value", [])):
                    if v is not None and v != "NA":
                        all_rows.append({"iso3": iso3, "year": int(str(p)[:4]), "metric": col, "value": float(v)})

    df_long = pd.DataFrame(all_rows)
    df_piv = df_long.pivot_table(index=["iso3", "year"], columns="metric", values="value", aggfunc="first").reset_index()
    df_piv = df_piv.sort_values(["iso3", "year"]).reset_index(drop=True)
    df_piv.to_csv(PROC_DIR / "oecd_funded_pensions_panel.csv", index=False)
    print(f"    OECD FPS: {len(df_piv)} rows, {df_piv['iso3'].nunique()} OECD economies ({int(df_piv['year'].min())}-{int(df_piv['year'].max())})")
    return {
        "source": "OECD Global Pension Statistics via DBnomics API (OECD/DSD_FP@DF_FPS: Total Funded Assets 1000, Contributions 3100, Benefits 4000 % GDP, through 2024)",
        "rows": int(len(df_piv)),
        "countries": int(df_piv["iso3"].nunique()),
    }


# ---------------------------------------------------------------------------
# 4. World Bank WDI (38 OECD + Global Comparators, 1960-2025)
# ---------------------------------------------------------------------------
def harvest_wdi() -> dict[str, Any]:
    print("  [4/5] Harvesting World Bank WDI demographics, fertility, savings & GDP/cap...")
    isos_str = ";".join(OECD_38 + ["ARG", "BRA", "CHN", "SGP"])
    indicators = [
        ("SP.POP.DPND.OL", "wdi_old_dep_ratio"),
        ("SP.DYN.TFRT.IN", "wdi_fertility"),
        ("SP.DYN.LE00.IN", "wdi_life_exp_birth"),
        ("NY.GNS.ICTR.ZS", "wdi_gross_savings_gdp"),
        ("NY.GDP.PCAP.KD", "wdi_rgdp_pc_2015usd"),
    ]
    merged = None
    for ind, col in indicators:
        url = f"https://api.worldbank.org/v2/country/{isos_str}/indicator/{ind}?format=json&per_page=5000&date=1960:2025"
        raw = fetch_cached(url, f"wdi_{ind}.json", timeout=45)
        j = json.loads(raw.decode("utf-8"))
        recs = j[1] if isinstance(j, list) and len(j) > 1 and j[1] else []
        rows = []
        for r in recs:
            if r.get("value") is not None:
                rows.append({
                    "iso3": r["countryiso3code"],
                    "country": r["country"]["value"],
                    "year": int(r["date"]),
                    col: float(r["value"]),
                })
        df = pd.DataFrame(rows)
        merged = df if merged is None else merged.merge(df.drop(columns=["country"]), on=["iso3", "year"], how="outer")

    assert merged is not None
    # Fill country names across outer merges
    cname_map = merged.dropna(subset=["country"]).drop_duplicates("iso3").set_index("iso3")["country"].to_dict()
    merged["country"] = merged["iso3"].map(cname_map)
    merged = merged.sort_values(["iso3", "year"]).reset_index(drop=True)
    merged.to_csv(PROC_DIR / "wdi_demographics_savings_panel.csv", index=False)
    print(f"    WDI panel: {len(merged)} rows, {merged['iso3'].nunique()} economies ({int(merged['year'].min())}-{int(merged['year'].max())})")
    return {
        "source": "World Bank WDI API (SP.POP.DPND.OL, SP.DYN.TFRT.IN, SP.DYN.LE00.IN, NY.GNS.ICTR.ZS, NY.GDP.PCAP.KD, 1960-2025)",
        "rows": int(len(merged)),
    }


# ---------------------------------------------------------------------------
# 5. INE Spain (2026-2076 Projections, 17 CCAA, 52 Provinces & EAES Wages)
# ---------------------------------------------------------------------------
def _canon_ccaa_from_name(name: str) -> str | None:
    parts = [p.strip() for p in name.split(".") if p.strip()]
    for p in parts:
        # Remove leading numeric codes like "01 Andalucía"
        clean = p.lstrip("0123456789 ").strip()
        if clean in CCAA_CANON:
            return CCAA_CANON[clean]
    for k, v in CCAA_CANON.items():
        if k.lower() in name.lower():
            return v
    return None


def harvest_ine_spain() -> dict[str, Any]:
    print("  [5/5] Harvesting INE Spain projections (2026-2076), 17-CCAA aging & EAES age-wages...")
    ine = "https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA"

    # A. National long-run projected old-age dependency >64 (36670, through 2076)
    raw_36670 = fetch_cached(f"{ine}/36670?nult=80", "ine_prop_dep64_nat_36670.json")
    rows_nat_dep = []
    for s in json.loads(raw_36670):
        for d in s.get("Data", []):
            if d.get("Valor") is not None:
                rows_nat_dep.append({"year": int(d["Anyo"]), "old_dep_65plus_over_16_64_pct": float(d["Valor"])})
    df_nat_dep = pd.DataFrame(rows_nat_dep).drop_duplicates("year").sort_values("year")
    df_nat_dep.to_csv(PROC_DIR / "spain_ine_dep64_projected_2076.csv", index=False)

    # B. 17-CCAA projected old-age dependency >64 (36712, through 2041)
    raw_36712 = fetch_cached(f"{ine}/36712?nult=40", "ine_prop_dep64_ccaa_36712.json")
    rows_ccaa_dep = []
    for s in json.loads(raw_36712):
        ccaa = _canon_ccaa_from_name(s.get("Nombre", ""))
        if not ccaa:
            continue
        for d in s.get("Data", []):
            if d.get("Valor") is not None:
                rows_ccaa_dep.append({"ccaa": ccaa, "year": int(d["Anyo"]), "dep64_proj_pct": float(d["Valor"])})
    df_ccaa_dep = pd.DataFrame(rows_ccaa_dep).drop_duplicates(["ccaa", "year"]).sort_values(["ccaa", "year"])
    df_ccaa_dep.to_csv(PROC_DIR / "spain_ine_dep64_ccaa_proj.csv", index=False)

    # C. Historical 52-province old-age dependency >64 (67305, through 2026)
    raw_67305 = fetch_cached(f"{ine}/67305?nult=60", "ine_idb_dep64_prov_67305.json")
    rows_prov_dep = []
    for s in json.loads(raw_67305):
        nm = s.get("Nombre", "")
        parts = [p.strip() for p in nm.split(".") if p.strip()]
        region = parts[-1] if parts else nm
        for d in s.get("Data", []):
            if d.get("Valor") is not None:
                rows_prov_dep.append({"region": region, "year": int(d["Anyo"]), "dep64_hist_pct": float(d["Valor"])})
    df_prov_dep = pd.DataFrame(rows_prov_dep).drop_duplicates(["region", "year"]).sort_values(["region", "year"])
    df_prov_dep.to_csv(PROC_DIR / "spain_ine_dep64_prov_hist.csv", index=False)

    # D. 17-CCAA Historical Aging Index (>64 / <16, 77156)
    raw_77156 = fetch_cached(f"{ine}/77156?nult=60", "ine_idb_aging_ccaa_77156.json")
    rows_aging = []
    for s in json.loads(raw_77156):
        ccaa = _canon_ccaa_from_name(s.get("Nombre", ""))
        if not ccaa:
            continue
        for d in s.get("Data", []):
            if d.get("Valor") is not None:
                rows_aging.append({"ccaa": ccaa, "year": int(d["Anyo"]), "aging_index_pct": float(d["Valor"])})
    df_aging = pd.DataFrame(rows_aging).drop_duplicates(["ccaa", "year"]).sort_values(["ccaa", "year"])
    df_aging.to_csv(PROC_DIR / "spain_ine_aging_ccaa_hist.csv", index=False)

    # E. Projected Life Expectancy by Age & Sex (36775, 2026-2075) — extract Age 0 & Age 65
    raw_36775 = fetch_cached(f"{ine}/36775?nult=60", "ine_prop_life_exp_36775.json")
    rows_le = []
    for s in json.loads(raw_36775):
        nm = s.get("Nombre", "")
        if "Total Nacional" not in nm:
            continue
        sex = "Male" if nm.startswith("Hombres") else ("Female" if nm.startswith("Mujeres") else None)
        age = 0 if ". 0 años." in nm else (65 if ". 65 años." in nm else None)
        if sex is None or age is None:
            continue
        for d in s.get("Data", []):
            if d.get("Valor") is not None:
                rows_le.append({"year": int(d["Anyo"]), "sex": sex, "age": age, "life_exp_yrs": float(d["Valor"])})
    df_le = pd.DataFrame(rows_le).drop_duplicates(["year", "sex", "age"]).sort_values(["age", "sex", "year"])
    df_le.to_csv(PROC_DIR / "spain_ine_life_exp_proj_2075.csv", index=False)

    # F. Projected Fertility Rate by mother's birthplace (36769, 2026-2075)
    raw_36769 = fetch_cached(f"{ine}/36769?nult=60", "ine_prop_fertility_36769.json")
    rows_fr = []
    for s in json.loads(raw_36769):
        nm = s.get("Nombre", "")
        grp = "spain_born" if nm.startswith("España.") else ("foreign_born" if nm.startswith("Extranjero.") else "other")
        for d in s.get("Data", []):
            if d.get("Valor") is not None:
                rows_fr.append({"year": int(d["Anyo"]), "group": grp, "fertility_proj": float(d["Valor"])})
    df_fr = pd.DataFrame(rows_fr).pivot_table(index="year", columns="group", values="fertility_proj", aggfunc="first").reset_index().sort_values("year")
    df_fr.to_csv(PROC_DIR / "spain_ine_fertility_proj_2075.csv", index=False)

    # G. EAES Wages by Age Bracket (28201, through 2024)
    raw_28201 = fetch_cached(f"{ine}/28201?nult=20", "ine_eaes_wages_age_28201.json")
    rows_wa = []
    for s in json.loads(raw_28201):
        nm = s.get("Nombre", "")
        if "Ambos sexos" not in nm or "Dato base" not in nm or "Total Nacional" not in nm:
            continue
        if "Salario medio bruto" not in nm:
            continue
        parts = [p.strip() for p in nm.split(".") if p.strip()]
        age_grp = parts[1] if len(parts) > 1 else "Unknown"
        for d in s.get("Data", []):
            if d.get("Valor") is not None:
                rows_wa.append({"age_group": age_grp, "year": int(d["Anyo"]), "gross_annual_wage_eur": float(d["Valor"])})
    df_wa = pd.DataFrame(rows_wa).drop_duplicates(["age_group", "year"]).sort_values(["age_group", "year"])
    df_wa.to_csv(PROC_DIR / "spain_ine_eaes_wages_by_age.csv", index=False)

    # H. EAES Wages & Percentiles by CCAA (28191)
    raw_28191 = fetch_cached(f"{ine}/28191?nult=20", "ine_eaes_wages_ccaa_28191.json")
    rows_wc = []
    for s in json.loads(raw_28191):
        nm = s.get("Nombre", "")
        if "Ambos sexos" not in nm or "Dato base" not in nm:
            continue
        ccaa = _canon_ccaa_from_name(nm)
        if not ccaa:
            continue
        metric = "mean_wage_eur" if "Media." in nm else ("median_wage_eur" if "Mediana." in nm else None)
        if metric is None:
            continue
        for d in s.get("Data", []):
            if d.get("Valor") is not None:
                rows_wc.append({"ccaa": ccaa, "year": int(d["Anyo"]), "metric": metric, "value": float(d["Valor"])})
    df_wc = pd.DataFrame(rows_wc)
    if not df_wc.empty:
        df_wc = df_wc.pivot_table(index=["ccaa", "year"], columns="metric", values="value", aggfunc="first").reset_index()
    df_wc.to_csv(PROC_DIR / "spain_ine_eaes_wages_by_ccaa.csv", index=False)

    print(f"    INE Spain: nat_dep_proj={len(df_nat_dep)} yrs ({int(df_nat_dep['year'].min())}-{int(df_nat_dep['year'].max())}), "
          f"ccaa_dep_proj={len(df_ccaa_dep)}, prov_dep_hist={len(df_prov_dep)}, life_exp={len(df_le)}, wages_age={len(df_wa)}, wages_ccaa={len(df_wc)}")
    return {
        "source": "INE Spain Official Tempus API (PROP 36670/36712/36775/36769 2026-2076, IDB 67305/77156 through 2026, EAES 28201/28191)",
        "nat_dep_years": f"{int(df_nat_dep['year'].min())}-{int(df_nat_dep['year'].max())}",
        "rows_wages_age": int(len(df_wa)),
    }


def main() -> None:
    print("=== Module 01 (#14 Pensions): Harvesting 100% Real Official Public Datasets ===")
    manifest = {
        "investigation": "14-pensions-payg-vs-funded-audit",
        "harvested_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "jst_r6": harvest_jst_r6(),
            "eurostat": harvest_eurostat(),
            "oecd_fps": harvest_oecd_pensions(),
            "world_bank_wdi": harvest_wdi(),
            "ine_spain": harvest_ine_spain(),
        },
    }
    (PROC_DIR / "harvest_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print(f"=== Module 01 complete -> {PROC_DIR / 'harvest_manifest.json'} ===")


if __name__ == "__main__":
    main()
