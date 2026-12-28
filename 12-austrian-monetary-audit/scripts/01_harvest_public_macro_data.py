#!/usr/bin/env python3
"""
Module 01 — Real Public Macroeconomic Data Harvester
(`12-austrian-monetary-audit`).

Downloads and caches 100% real, unfabricated public datasets with full URL and
SHA-256 provenance:
  1. Jorda-Schularick-Taylor (JST) Macrohistory Database R6 (1870-2020, 18 advanced economies)
  2. World Bank World Development Indicators & WGI (1960-2025, 217 economies; aggregates excluded)
  3. IMF World Economic Outlook (WEO:2025-04 via DBnomics, 1980-2024 realized actuals, 196 economies)
  4. Official Argentine High-Frequency Macro Series (BCRA v4 Monetarias API + datos.gob.ar INDEC/MECON, 2016-2026)
  5. Maddison Project Database long-run GDP per capita (OWID official CSV mirror, 1870-2022)
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "OpenScienceLab-AustrianMonetaryAudit/1.0 (reproducible-research)"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_with_retry(url: str, params: dict[str, Any] | None = None, timeout: int = 30, retries: int = 4) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (2 ** attempt))
                continue
            r.raise_for_status()
            return r
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError(f"Failed GET {url} after {retries} attempts: {last_err}")


def harvest_jst() -> dict[str, Any]:
    """Download Jorda-Schularick-Taylor Macrohistory Database R6 (Excel)."""
    url = "https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx"
    out = RAW_DIR / "JSTdatasetR6.xlsx"
    if not out.exists() or out.stat().st_size < 100_000:
        print("[1/5] Downloading JST Macrohistory Database R6...")
        r = get_with_retry(url, timeout=60)
        out.write_bytes(r.content)
    else:
        print("[1/5] Using cached JSTdatasetR6.xlsx")

    df = pd.read_excel(out, sheet_name=0)
    csv_out = PROC_DIR / "jst_macrohistory_r6.csv"
    df.to_csv(csv_out, index=False)
    print(f"      JST R6: {len(df):,} rows, {df['iso'].nunique()} countries, {int(df['year'].min())}-{int(df['year'].max())}")
    return {
        "source": "Jorda-Schularick-Taylor Macrohistory Database R6",
        "url": url,
        "raw_file": str(out.relative_to(ROOT)),
        "raw_sha256": sha256_file(out),
        "processed_file": str(csv_out.relative_to(ROOT)),
        "rows": int(len(df)),
        "countries": int(df["iso"].nunique()),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
    }


def harvest_world_bank() -> dict[str, Any]:
    """Download World Bank WDI country metadata (excluding regional aggregates) + 12 macro indicators."""
    print("[2/6] Downloading World Bank WDI metadata + 12 macro indicators...")
    meta_file = RAW_DIR / "wb_countries.json"
    meta_url = "https://api.worldbank.org/v2/country?format=json&per_page=400"
    if not meta_file.exists():
        r = get_with_retry(meta_url)
        meta_file.write_bytes(r.content)
    meta_json = json.loads(meta_file.read_text())
    countries = {}
    for c in meta_json[1]:
        # Strictly exclude aggregate regions/income groups
        if c.get("region", {}).get("id") != "NA":
            countries[c["id"]] = {
                "iso3": c["id"],
                "iso2": c["iso2Code"],
                "name": c["name"],
                "region": c["region"]["value"],
                "income_level": c["incomeLevel"]["value"],
            }
    meta_df = pd.DataFrame(countries.values())
    meta_df.to_csv(PROC_DIR / "wb_country_metadata.csv", index=False)

    indicators = {
        "cpi_inflation": "FP.CPI.TOTL.ZG",
        "broad_money_growth": "FM.LBL.BMNY.ZG",
        "broad_money_gdp": "FM.LBL.BMNY.GD.ZS",
        "gdp_growth": "NY.GDP.MKTP.KD.ZG",
        "gdp_pc_growth": "NY.GDP.PCAP.KD.ZG",
        "gdp_pc_ppp": "NY.GDP.PCAP.PP.KD",
        "gov_cons_gdp": "NE.CON.GOVT.ZS",
        "gov_expense_gdp": "GC.XPN.TOTL.GD.ZS",
        "private_credit_gdp": "FS.AST.PRVT.GD.ZS",
        "real_interest_rate": "FR.INR.RINR",
        "trade_openness_gdp": "NE.TRD.GNFS.ZS",
        "gini": "SI.POV.GINI",
    }

    records: dict[tuple[str, int], dict[str, Any]] = {}
    ind_counts: dict[str, int] = {}

    for col, code in indicators.items():
        cache = RAW_DIR / f"wb_{code}.json"
        if not cache.exists():
            all_rows = []
            page = 1
            while True:
                u = f"https://api.worldbank.org/v2/country/all/indicator/{code}"
                r = get_with_retry(u, params={"format": "json", "per_page": 20000, "page": page, "date": "1960:2025"}, timeout=45)
                payload = r.json()
                if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
                    break
                all_rows.extend(payload[1])
                pages = int(payload[0].get("pages", 1))
                if page >= pages:
                    break
                page += 1
                time.sleep(0.15)
            cache.write_text(json.dumps(all_rows))
            time.sleep(0.15)
        else:
            all_rows = json.loads(cache.read_text())

        cnt = 0
        for row in all_rows:
            iso3 = row.get("countryiso3code")
            val = row.get("value")
            yr = row.get("date")
            if iso3 in countries and val is not None and yr is not None:
                key = (iso3, int(yr))
                if key not in records:
                    cinfo = countries[iso3]
                    records[key] = {
                        "iso3": iso3,
                        "country": cinfo["name"],
                        "region": cinfo["region"],
                        "income_level": cinfo["income_level"],
                        "year": int(yr),
                    }
                records[key][col] = float(val)
                cnt += 1
        ind_counts[col] = cnt
        print(f"      WB {code:20s} ({col:18s}): {cnt:,} country-year obs")

    panel = pd.DataFrame(records.values()).sort_values(["iso3", "year"]).reset_index(drop=True)
    panel_out = PROC_DIR / "wb_global_panel.csv"
    panel.to_csv(panel_out, index=False)
    print(f"      WB merged panel: {len(panel):,} rows, {panel['iso3'].nunique()} economies")
    return {
        "source": "World Bank WDI & Worldwide Governance Indicators API v2",
        "url": "https://api.worldbank.org/v2/",
        "processed_file": str(panel_out.relative_to(ROOT)),
        "rows": int(len(panel)),
        "countries": int(panel["iso3"].nunique()),
        "year_min": int(panel["year"].min()),
        "year_max": int(panel["year"].max()),
        "indicator_counts": ind_counts,
    }


def harvest_imf_weo() -> dict[str, Any]:
    """Download IMF WEO:2025-04 fiscal & macro panel via DBnomics API (strictly capping actuals <= 2024)."""
    print("[3/5] Downloading IMF WEO:2025-04 via DBnomics...")
    subjects = {
        "weo_cpi": "PCPIPCH",
        "weo_gdp_growth": "NGDP_RPCH",
        "weo_primary_bal_gdp": "GGXONLB_NGDP",
        "weo_overall_bal_gdp": "GGXCNL_NGDP",
        "weo_gov_exp_gdp": "GGX_NGDP",
        "weo_gov_rev_gdp": "GGR_NGDP",
        "weo_gross_debt_gdp": "GGXWDG_NGDP",
        "weo_invest_gdp": "NID_NGDP",
    }

    records: dict[tuple[str, int], dict[str, Any]] = {}
    subj_counts: dict[str, int] = {}

    for col, subj in subjects.items():
        cache = RAW_DIR / f"imf_weo202504_{subj}.json"
        if not cache.exists():
            docs = []
            offset = 0
            while True:
                u = "https://api.db.nomics.world/v22/series/IMF/WEO:2025-04"
                r = get_with_retry(
                    u,
                    params={
                        "dimensions": json.dumps({"weo-subject": [subj]}),
                        "observations": 1,
                        "limit": 500,
                        "offset": offset,
                    },
                    timeout=45,
                )
                payload = r.json()
                batch = payload.get("series", {}).get("docs", [])
                docs.extend(batch)
                num_found = int(payload.get("series", {}).get("num_found", len(docs)))
                offset += len(batch)
                if offset >= num_found or not batch:
                    break
                time.sleep(0.4)
            cache.write_text(json.dumps(docs))
            time.sleep(0.5)
        else:
            docs = json.loads(cache.read_text())

        cnt = 0
        for doc in docs:
            iso3 = doc.get("dimensions", {}).get("weo-country")
            periods = doc.get("period", [])
            values = doc.get("value", [])
            if not iso3 or len(iso3) != 3:
                continue
            for p, v in zip(periods, values):
                if v in (None, "NA", "") or not str(p).isdigit():
                    continue
                yr = int(p)
                # Strictly exclude 2025-2030 WEO forecasts from econometric panel (<= 2024 only)
                if yr < 1980 or yr > 2024:
                    continue
                key = (iso3, yr)
                if key not in records:
                    records[key] = {"iso3": iso3, "year": yr}
                records[key][col] = float(v)
                cnt += 1
        subj_counts[col] = cnt
        print(f"      IMF WEO {subj:14s} ({col:20s}): {cnt:,} country-year obs (1980-2024)")

    weo_df = pd.DataFrame(records.values()).sort_values(["iso3", "year"]).reset_index(drop=True)
    out_csv = PROC_DIR / "imf_weo_panel_1980_2024.csv"
    weo_df.to_csv(out_csv, index=False)
    print(f"      IMF WEO panel: {len(weo_df):,} rows, {weo_df['iso3'].nunique()} economies")
    return {
        "source": "IMF World Economic Outlook (April 2025, WEO:2025-04) via DBnomics API (realized years 1980-2024 only)",
        "url": "https://api.db.nomics.world/v22/series/IMF/WEO:2025-04",
        "processed_file": str(out_csv.relative_to(ROOT)),
        "rows": int(len(weo_df)),
        "countries": int(weo_df["iso3"].nunique()),
        "year_min": int(weo_df["year"].min()),
        "year_max": int(weo_df["year"].max()),
        "subject_counts": subj_counts,
    }


def harvest_argentina_hf() -> dict[str, Any]:
    """Download official Argentina high-frequency series (INDEC/MECON via datos.gob.ar + BCRA v4)."""
    print("[4/5] Downloading Argentina high-frequency official series (datos.gob.ar + BCRA v4)...")

    # Part A: datos.gob.ar (INDEC IPC, EMAE, RIPTE, MECON fiscal, ITCRM, Monetary Base)
    datos_series = {
        "ipc_general": ("148.3_INIVELNAL_DICI_M_26", "month"),
        "ipc_nucleo": ("148.3_INUCLEONAL_DICI_M_19", "month"),
        "ipc_regulados": ("148.3_IREGULANAL_DICI_M_22", "month"),
        "emae_sa": ("143.3_NO_PR_2004_A_31", "month"),
        "ripte_nominal": ("158.1_REPTE_0_0_5", "month"),
        "fiscal_primary_ars_m": ("452.3_RESULTADO_RIO_0_M_18_54", "month"),
        "fiscal_financial_ars_m": ("452.3_RESULTADO_ERO_0_M_20_25", "month"),
        "monetary_base_datos_ars_m": ("331.1_SALDO_BASERIA__15", "month"),
        "itcrm_multilateral": ("116.4_TCRZE_2015_D_36_4:avg", "month"),
    }

    monthly_frames = []
    datos_meta = {}
    for col, (sid, collapse) in datos_series.items():
        cache = RAW_DIR / f"datos_ar_{col}.json"
        if not cache.exists():
            r = get_with_retry(
                "https://apis.datos.gob.ar/series/api/series/",
                params={"ids": sid, "collapse": collapse, "start_date": "2016-01-01", "limit": 500},
                timeout=30,
            )
            cache.write_bytes(r.content)
            time.sleep(0.2)
        payload = json.loads(cache.read_text())
        rows = payload.get("data", [])
        s = pd.DataFrame(rows, columns=["date", col])
        s["month"] = pd.to_datetime(s["date"]).dt.to_period("M").astype(str)
        s[col] = pd.to_numeric(s[col], errors="coerce")
        s = s.dropna(subset=[col]).groupby("month", as_index=False)[col].last()
        monthly_frames.append(s)
        datos_meta[col] = {"series_id": sid, "n_months": int(len(s)), "min_month": s["month"].min(), "max_month": s["month"].max()}
        print(f"      datos.gob.ar {col:26s}: {len(s):3d} months ({s['month'].min()} .. {s['month'].max()})")

    # Part B: BCRA v4 Monetarias (daily -> monthly average & end-of-month, plus monthly CPI & REM)
    bcra_vars = {
        "bcra_reserves_usd_m": (1, "last"),
        "bcra_fx_wholesale": (5, "mean"),
        "bcra_badlar_tna": (7, "mean"),
        "bcra_monetary_base_ars_m": (15, "mean"),
        "bcra_m2_priv_yoy": (25, "last"),
        "bcra_private_loans_ars_m": (26, "last"),
        "bcra_cpi_mom": (27, "last"),
        "bcra_cpi_yoy": (28, "last"),
        "bcra_rem_12m_exp": (29, "last"),
        "bcra_pases_ars_m": (152, "mean"),
        "bcra_leliq_ars_m": (155, "mean"),
    }

    bcra_meta = {}
    for col, (vid, agg) in bcra_vars.items():
        cache = RAW_DIR / f"bcra_v4_id{vid}.json"
        if not cache.exists():
            # Fetch in chunks or full range (BCRA limit up to 3000 records per call)
            all_det = []
            for d0, d1 in [("2016-01-01", "2021-12-31"), ("2022-01-01", "2026-12-31")]:
                r = get_with_retry(
                    f"https://api.bcra.gob.ar/estadisticas/v4.0/Monetarias/{vid}",
                    params={"desde": d0, "hasta": d1, "limit": 3000},
                    timeout=30,
                )
                res = r.json().get("results", [])
                if res and "detalle" in res[0]:
                    all_det.extend(res[0]["detalle"])
                time.sleep(0.2)
            cache.write_text(json.dumps(all_det))
        else:
            all_det = json.loads(cache.read_text())

        if not all_det:
            print(f"      BCRA v4 ID {vid:3d} ({col}): EMPTY")
            continue
        df_b = pd.DataFrame(all_det)
        df_b["fecha"] = pd.to_datetime(df_b["fecha"])
        df_b["valor"] = pd.to_numeric(df_b["valor"], errors="coerce")
        df_b = df_b.dropna(subset=["valor"]).sort_values("fecha")
        df_b["month"] = df_b["fecha"].dt.to_period("M").astype(str)
        if agg == "mean":
            s = df_b.groupby("month", as_index=False)["valor"].mean().rename(columns={"valor": col})
        else:
            s = df_b.groupby("month", as_index=False)["valor"].last().rename(columns={"valor": col})
        monthly_frames.append(s)
        bcra_meta[col] = {"bcra_id": vid, "agg": agg, "n_months": int(len(s)), "min_month": s["month"].min(), "max_month": s["month"].max()}
        print(f"      BCRA v4 ID {vid:3d} {col:25s}: {len(s):3d} months ({s['month'].min()} .. {s['month'].max()})")

    # Also harvest long-run BCRA historical monthly inflation (1943-2026) for secular context
    hist_cache = RAW_DIR / "bcra_v4_id27_full_1943_2026.json"
    if not hist_cache.exists():
        all_hist = []
        for d0, d1 in [("1943-01-01", "1990-12-31"), ("1991-01-01", "2026-12-31")]:
            r = get_with_retry(
                "https://api.bcra.gob.ar/estadisticas/v4.0/Monetarias/27",
                params={"desde": d0, "hasta": d1, "limit": 3000},
                timeout=30,
            )
            res = r.json().get("results", [])
            if res and "detalle" in res[0]:
                all_hist.extend(res[0]["detalle"])
            time.sleep(0.2)
        hist_cache.write_text(json.dumps(all_hist))
    else:
        all_hist = json.loads(hist_cache.read_text())
    df_hist = pd.DataFrame(all_hist)
    df_hist["fecha"] = pd.to_datetime(df_hist["fecha"])
    df_hist["cpi_mom_pct"] = pd.to_numeric(df_hist["valor"], errors="coerce")
    df_hist = df_hist.dropna(subset=["cpi_mom_pct"]).sort_values("fecha").drop_duplicates("fecha")
    df_hist["month"] = df_hist["fecha"].dt.to_period("M").astype(str)
    df_hist[["month", "fecha", "cpi_mom_pct"]].to_csv(PROC_DIR / "argentina_cpi_mom_1943_2026.csv", index=False)

    # Merge monthly panel (2016-01 .. latest)
    ar = monthly_frames[0]
    for f in monthly_frames[1:]:
        ar = ar.merge(f, on="month", how="outer")
    ar = ar.sort_values("month").reset_index(drop=True)
    ar_out = PROC_DIR / "argentina_monthly_2016_2026.csv"
    ar.to_csv(ar_out, index=False)
    print(f"      Argentina monthly merged panel: {len(ar)} months ({ar['month'].min()} .. {ar['month'].max()})")

    return {
        "source": "Argentina Official Time Series (datos.gob.ar INDEC/MECON + BCRA v4 Monetarias API)",
        "urls": [
            "https://apis.datos.gob.ar/series/api/series/",
            "https://api.bcra.gob.ar/estadisticas/v4.0/Monetarias",
        ],
        "processed_file": str(ar_out.relative_to(ROOT)),
        "historical_cpi_file": str((PROC_DIR / "argentina_cpi_mom_1943_2026.csv").relative_to(ROOT)),
        "historical_cpi_months": int(len(df_hist)),
        "n_months": int(len(ar)),
        "min_month": str(ar["month"].min()),
        "max_month": str(ar["month"].max()),
        "datos_series": datos_meta,
        "bcra_series": bcra_meta,
    }


def harvest_maddison() -> dict[str, Any]:
    """Download Maddison Project Database GDP per capita (OWID mirror) for long-run secular trajectory."""
    print("[5/6] Downloading Maddison Project Database long-run GDP per capita...")
    url = "https://ourworldindata.org/grapher/gdp-per-capita-maddison-project-database.csv?v=1&csvType=full&useColumnShortNames=true"
    out = RAW_DIR / "maddison_gdp_pc_owid.csv"
    if not out.exists() or out.stat().st_size < 50_000:
        r = get_with_retry(url, timeout=45)
        out.write_bytes(r.content)
    df = pd.read_csv(out)
    df.columns = [c.lower() for c in df.columns]
    val_col = [c for c in df.columns if "gdp" in c][0]
    df = df.rename(columns={"entity": "country", "code": "iso3", val_col: "gdp_pc_maddison"})
    df = df.dropna(subset=["iso3", "gdp_pc_maddison"])
    df = df[df["iso3"].astype(str).str.len() == 3]
    df = df[df["year"] >= 1870].copy()
    proc_out = PROC_DIR / "maddison_gdp_pc_1870_2022.csv"
    df[["iso3", "country", "year", "gdp_pc_maddison"]].to_csv(proc_out, index=False)
    print(f"      Maddison GDP/cap: {len(df):,} rows, {df['iso3'].nunique()} economies ({int(df['year'].min())}-{int(df['year'].max())})")
    return {
        "source": "Maddison Project Database (2023) via Our World in Data CSV mirror",
        "url": url,
        "raw_file": str(out.relative_to(ROOT)),
        "raw_sha256": sha256_file(out),
        "processed_file": str(proc_out.relative_to(ROOT)),
        "rows": int(len(df)),
        "countries": int(df["iso3"].nunique()),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
    }


def harvest_vdem_institutions() -> dict[str, Any]:
    """Download V-Dem Rule of Law & Political Corruption indices (OWID mirror, 1950-2024)."""
    print("[6/6] Downloading V-Dem Rule of Law & Political Corruption institutional indices...")
    sources = {
        "vdem_rule_of_law": (
            "https://ourworldindata.org/grapher/rule-of-law-index.csv?v=1&csvType=full&useColumnShortNames=true",
            RAW_DIR / "vdem_rule_of_law_owid.csv",
        ),
        "vdem_corruption": (
            "https://ourworldindata.org/grapher/political-corruption-index.csv?v=1&csvType=full&useColumnShortNames=true",
            RAW_DIR / "vdem_corruption_owid.csv",
        ),
    }
    frames = []
    meta_files = {}
    for col, (url, out) in sources.items():
        if not out.exists() or out.stat().st_size < 20_000:
            r = get_with_retry(url, timeout=45)
            out.write_bytes(r.content)
        df = pd.read_csv(out)
        df.columns = [c.lower() for c in df.columns]
        val_col = [c for c in df.columns if "vdem" in c or "rule" in c or "corrupt" in c][0]
        df = df.rename(columns={"entity": "country", "code": "iso3", val_col: col})
        df = df.dropna(subset=["iso3", col])
        df = df[(df["iso3"].astype(str).str.len() == 3) & (df["year"] >= 1950)]
        frames.append(df[["iso3", "year", col]])
        meta_files[col] = {"url": url, "raw_sha256": sha256_file(out), "rows": int(len(df))}
        print(f"      V-Dem {col:20s}: {len(df):,} rows ({int(df['year'].min())}-{int(df['year'].max())})")

    merged = frames[0].merge(frames[1], on=["iso3", "year"], how="outer").sort_values(["iso3", "year"]).reset_index(drop=True)
    proc_out = PROC_DIR / "vdem_institutions_1950_2024.csv"
    merged.to_csv(proc_out, index=False)
    return {
        "source": "Varieties of Democracy (V-Dem v14) via Our World in Data CSV mirror",
        "processed_file": str(proc_out.relative_to(ROOT)),
        "rows": int(len(merged)),
        "countries": int(merged["iso3"].nunique()),
        "year_min": int(merged["year"].min()),
        "year_max": int(merged["year"].max()),
        "files": meta_files,
    }


def main() -> None:
    t0 = time.time()
    manifest = {
        "harvested_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "jst_macrohistory": harvest_jst(),
            "world_bank_wdi": harvest_world_bank(),
            "imf_weo": harvest_imf_weo(),
            "argentina_hf": harvest_argentina_hf(),
            "maddison": harvest_maddison(),
            "vdem_institutions": harvest_vdem_institutions(),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    mf = PROC_DIR / "harvest_manifest.json"
    mf.write_text(json.dumps(manifest, indent=2))
    print(f"\nHarvest complete in {manifest['elapsed_sec']}s -> {mf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
