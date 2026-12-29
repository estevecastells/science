#!/usr/bin/env python3
"""
Module 04 (v2.0 Peer-Review Hardened) — Scale 3: Spain 17 Autonomous Communities,
46 Provinces (Real & Nominal IPVA), Full 33-Month Catalonia / Zona Tensionada Audit
(through Nov 2026), and Argentina DNU 70/2023 Policy Audit.

v2.0 Peer-Review Hardening Fixes (Reviewer #2A & #2B):
  1. Uses Base-2025 INE Table 76137 for BOTH General CPI & Subgrupo 041 Rent through
     2026-11 (fixing silent 2026 truncation; true 33 post-treatment months 2024-03..2026-11).
  2. Separates all 3 Zona Tensionada CCAA (Cataluña, País Vasco, Navarra) from the
     14 never-treated CCAA control group, computing exact C(17,3)=680 combinatorial
     randomization inference alongside clean 15-CCAA Catalonia DiD & nominal/real pre-trends.
  3. Quantifies Spain's 2021-2025 annual CPI-vs-Rent 041 divergence (RDL 6/2022 2% cap,
     2024 3% cap, 2025 IRAV) explaining why official CPI real rents fell ~10-12%.
  4. Aligns Hogares 60131 strictly to Jan 1, 2022 -> Jan 1, 2026 (939,615 HH; 1.83x
     vs. 514,609 ETDP new sales) AND audits the New/HH ratio-denominator confound
     (1/HH_growth alone r=-0.81; New/HH null p>0.40 controlling for population!).
  5. Deflates 46-province AEAT IPVA by parent-CCAA IPC (reporting both real & nominal
     VTE x IPVA and Catalonia 46-province event studies; real VTE slope feeds Module 05).
  6. Adds piecewise 3-regime slope (t_post_ley + t_post_dnu) to Argentina HAC ITS.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = PROC_DIR / "module04_spain_rent"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CCAA_17 = [
    "Andalucía", "Aragón", "Asturias", "Canarias", "Cantabria",
    "Castilla y León", "Castilla-La Mancha", "Cataluña", "Comunidad de Madrid",
    "Comunitat Valenciana", "Extremadura", "Galicia", "Illes Balears",
    "La Rioja", "Navarra", "País Vasco", "Región de Murcia",
]
ZT_TREATED_3 = {"Cataluña", "País Vasco", "Navarra"}
CAT_PROVS = {"Barcelona", "Girona", "Lleida", "Tarragona"}

# Exact parent CCAA mapping for all 46 régimen común provinces in AEAT IPVA 59058
PROV_TO_CCAA = {
    "Almería": "Andalucía", "Cádiz": "Andalucía", "Córdoba": "Andalucía", "Granada": "Andalucía",
    "Huelva": "Andalucía", "Jaén": "Andalucía", "Málaga": "Andalucía", "Sevilla": "Andalucía",
    "Huesca": "Aragón", "Teruel": "Aragón", "Zaragoza": "Aragón",
    "Asturias": "Asturias",
    "Balears, Illes": "Illes Balears",
    "Palmas, Las": "Canarias", "Santa Cruz de Tenerife": "Canarias",
    "Cantabria": "Cantabria",
    "Ávila": "Castilla y León", "Burgos": "Castilla y León", "León": "Castilla y León",
    "Palencia": "Castilla y León", "Salamanca": "Castilla y León", "Segovia": "Castilla y León",
    "Soria": "Castilla y León", "Valladolid": "Castilla y León", "Zamora": "Castilla y León",
    "Albacete": "Castilla-La Mancha", "Ciudad Real": "Castilla-La Mancha",
    "Cuenca": "Castilla-La Mancha", "Guadalajara": "Castilla-La Mancha", "Toledo": "Castilla-La Mancha",
    "Barcelona": "Cataluña", "Girona": "Cataluña", "Lleida": "Cataluña", "Tarragona": "Cataluña",
    "Alicante/Alacant": "Comunitat Valenciana", "Castellón/Castelló": "Comunitat Valenciana",
    "Valencia/València": "Comunitat Valenciana",
    "Badajoz": "Extremadura", "Cáceres": "Extremadura",
    "Coruña, A": "Galicia", "Lugo": "Galicia", "Ourense": "Galicia", "Pontevedra": "Galicia",
    "Madrid": "Comunidad de Madrid",
    "Murcia": "Región de Murcia",
    "Rioja, La": "La Rioja",
}


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return None if (np.isnan(fv) or np.isinf(fv)) else fv
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def exact_shapley_r2(df_cs: pd.DataFrame, y_col: str, blocks: dict[str, list[str]]) -> dict[str, Any]:
    all_x = [c for cols in blocks.values() for c in cols]
    d = df_cs[[y_col] + all_x].dropna().copy()
    y = d[y_col].values
    n = len(d)
    if n < len(all_x) + 3:
        return {"n": n, "error": "insufficient_n"}

    def r2_for(subset_names: tuple[str, ...]) -> float:
        if not subset_names:
            return 0.0
        cols = [c for b in subset_names for c in blocks[b]]
        X = sm.add_constant(d[cols].values, has_constant="add")
        return float(sm.OLS(y, X).fit().rsquared)

    bnames = list(blocks.keys())
    cache: dict[tuple[str, ...], float] = {}
    for r in range(len(bnames) + 1):
        for comb in itertools.combinations(bnames, r):
            cache[tuple(sorted(comb))] = r2_for(comb)

    shap = {b: 0.0 for b in bnames}
    perms = list(itertools.permutations(bnames))
    for p in perms:
        cur: list[str] = []
        prev_r2 = 0.0
        for b in p:
            cur.append(b)
            r2_now = cache[tuple(sorted(cur))]
            shap[b] += (r2_now - prev_r2)
            prev_r2 = r2_now
    for b in bnames:
        shap[b] /= len(perms)

    full_r2 = cache[tuple(sorted(bnames))]
    full_fit = sm.OLS(d[y_col], sm.add_constant(d[all_x], has_constant="add")).fit(cov_type="HC3")
    biv = {}
    for c in all_x:
        r_p, p_p = stats.pearsonr(d[c], d[y_col])
        r_s, p_s = stats.spearmanr(d[c], d[y_col])
        biv[c] = {
            "pearson_r": round(float(r_p), 3),
            "pearson_p": float(p_p),
            "spearman_rho": round(float(r_s), 3),
            "spearman_p": float(p_s),
            "ols_beta": round(float(full_fit.params[c]), 4),
            "ols_p_hc3": float(full_fit.pvalues[c]),
        }
    return {
        "n_regions": int(n),
        "full_r2": round(float(full_r2), 4),
        "full_adj_r2": round(float(full_fit.rsquared_adj), 4),
        "shapley_r2_abs": {k: round(float(v), 4) for k, v in shap.items()},
        "shapley_share_of_r2_pct": {k: round(float(100.0 * v / full_r2), 1) if full_r2 > 0 else 0.0 for k, v in shap.items()},
        "bivariate_and_ols": biv,
    }


# ---------------------------------------------------------------------------
# 1. Spain National Macro Forensics (2007-2026)
# ---------------------------------------------------------------------------
def analyze_spain_national() -> tuple[dict[str, Any], pd.DataFrame]:
    ipv_q = pd.read_csv(PROC_DIR / "spain_ipv_ccaa_quarterly.csv")
    ipva = pd.read_csv(PROC_DIR / "spain_ipva_ccaa_annual.csv")
    ipc_m = pd.read_csv(PROC_DIR / "spain_ipc_rent_ccaa_monthly.csv")
    vte = pd.read_csv(PROC_DIR / "spain_vte_tourist_ccaa.csv")
    etdp = pd.read_csv(PROC_DIR / "spain_etdp_sales_ccaa_annual.csv")
    hpt = pd.read_csv(PROC_DIR / "spain_mortgages_ccaa_annual.csv")
    hr = pd.read_csv(PROC_DIR / "spain_mortgage_rate_monthly.csv")
    pop = pd.read_csv(PROC_DIR / "spain_population_ccaa_annual.csv")
    hh = pd.read_csv(PROC_DIR / "spain_households_ccaa_annual.csv")  # Strict Jan-1 stocks (2021..2026)
    wage = pd.read_csv(PROC_DIR / "spain_wages_ccaa_annual.csv")
    ecb = pd.read_csv(PROC_DIR / "ecb_housing_credit_annual.csv")

    ipv_a = ipv_q.groupby(["ccaa", "year"], as_index=False)[["ipv_general", "ipv_new", "ipv_used"]].mean()
    ipc_a = ipc_m.groupby(["ccaa", "year"], as_index=False)[["ipc_general", "ipc_rent_041"]].mean()
    hr_a = hr.groupby("year", as_index=False)[["es_mort_rate_total", "es_mort_rate_fixed"]].mean()
    ecb_es = ecb[ecb["geo"] == "ES"][["year", "ecb_mortgage_rate_pct", "ecb_housing_loans_eur_m", "ecb_housing_loans_yoy_pct"]]

    panel = ipv_a.merge(ipva, on=["ccaa", "year"], how="outer")
    for d in [ipc_a, vte, etdp, hpt, pop, hh, wage]:
        panel = panel.merge(d, on=["ccaa", "year"], how="outer")
    panel = panel.sort_values(["ccaa", "year"]).reset_index(drop=True)
    panel["new_share_sales_pct"] = 100.0 * panel["sales_new"] / panel["sales_total"].where(panel["sales_total"] > 0)
    panel["sales_new_per_1k_pop"] = 1000.0 * panel["sales_new"] / panel["population"].where(panel["population"] > 0)
    panel["mort_per_1k_pop"] = 1000.0 * panel["mort_count"] / panel["population"].where(panel["population"] > 0)
    panel.to_csv(OUT_DIR / "spain_ccaa_unified_annual_panel.csv", index=False)

    nat = panel[panel["ccaa"] == "Total Nacional"].merge(hr_a, on="year", how="left").merge(ecb_es, on="year", how="left")
    nat = nat[nat["year"].between(2007, 2026)].sort_values("year").reset_index(drop=True)
    for col, outc in [
        ("ipv_general", "ipv_2015_100"),
        ("wage_monthly_eur", "wage_2015_100"),
        ("ipc_general", "ipc_2015_100"),
        ("ipva_rent_idx", "ipva_2015_100"),
        ("ecb_housing_loans_eur_m", "ecb_loans_nom_2015_100"),
    ]:
        b15 = nat.loc[nat["year"] == 2015, col]
        if len(b15) and pd.notna(b15.iloc[0]) and b15.iloc[0] > 0:
            nat[outc] = nat[col] / float(b15.iloc[0]) * 100.0
    nat["ipv_to_wage_2015_100"] = nat["ipv_2015_100"] / nat["wage_2015_100"] * 100.0
    nat["real_ipv_2015_100"] = nat["ipv_2015_100"] / nat["ipc_2015_100"] * 100.0
    nat["real_wage_2015_100"] = nat["wage_2015_100"] / nat["ipc_2015_100"] * 100.0
    nat["real_ecb_loans_2015_100"] = nat["ecb_loans_nom_2015_100"] / nat["ipc_2015_100"] * 100.0
    nat.to_csv(OUT_DIR / "spain_national_macro_annual.csv", index=False)

    # Spain 2021-2025 CPI vs Rent 041 annual breakdown (quantifies the RDL 6/2022 2%/3%/IRAV cap compression!)
    n_idx = nat.set_index("year")
    cpi_rent_decomp = []
    for yr in range(2020, 2026):
        if yr in n_idx.index and (yr - 1) in n_idx.index:
            g_cpi = (n_idx.loc[yr, "ipc_general"] / n_idx.loc[yr - 1, "ipc_general"] - 1.0) * 100.0
            g_r = (n_idx.loc[yr, "ipc_rent_041"] / n_idx.loc[yr - 1, "ipc_rent_041"] - 1.0) * 100.0
            cpi_rent_decomp.append({
                "year": yr,
                "headline_cpi_yoy_pct": round(float(g_cpi), 2),
                "ipc_rent_041_yoy_pct": round(float(g_r), 2),
                "real_rent_041_yoy_pct": round(float(((1 + g_r / 100.0) / (1 + g_cpi / 100.0) - 1.0) * 100.0), 2),
            })

    # Exact aligned 4.0-year span: Jan 1, 2022 -> Jan 1, 2026 net households vs. calendar-year 2022-2025 ETDP new sales!
    hh_jan22_jan26 = float(n_idx.loc[2026, "households"] - n_idx.loc[2022, "households"])
    pop_jan22_jan26 = float(n_idx.loc[2026, "population"] - n_idx.loc[2022, "population"])
    new_sales_22_25 = float(n_idx.loc[2022:2025, "sales_new"].sum())

    summary = {
        "ipv_nom_chg_2015_2025_pct": round(float(n_idx.loc[2025, "ipv_2015_100"] - 100.0), 1),
        "real_ipv_chg_2015_2025_pct": round(float(n_idx.loc[2025, "real_ipv_2015_100"] - 100.0), 1),
        "wage_nom_chg_2015_2025_pct": round(float(n_idx.loc[2025, "wage_2015_100"] - 100.0), 1),
        "real_wage_chg_2015_2025_pct": round(float(n_idx.loc[2025, "real_wage_2015_100"] - 100.0), 1),
        "ipv_to_wage_wedge_2015_2025_pct": round(float(n_idx.loc[2025, "ipv_to_wage_2015_100"] - 100.0), 1),
        "ipva_nom_chg_2015_2024_pct": round(float(n_idx.loc[2024, "ipva_2015_100"] - 100.0), 1),
        "sales_new_2009": int(n_idx.loc[2009, "sales_new"]),
        "sales_new_2015": int(n_idx.loc[2015, "sales_new"]),
        "sales_new_2025": int(n_idx.loc[2025, "sales_new"]),
        "new_share_sales_2009_pct": round(float(n_idx.loc[2009, "new_share_sales_pct"]), 1),
        "new_share_sales_2025_pct": round(float(n_idx.loc[2025, "new_share_sales_pct"]), 1),
        "net_pop_inflow_2022_2025": int(round(pop_jan22_jan26)),
        "net_hh_formation_2022_2025_jan1": int(round(hh_jan22_jan26)),
        "cum_new_home_sales_2022_2025": int(round(new_sales_22_25)),
        "hh_to_new_sales_ratio_2022_2025": round(float(hh_jan22_jan26 / new_sales_22_25), 2),
        "ecb_es_housing_loans_2010_bn": round(float(n_idx.loc[2010, "ecb_housing_loans_eur_m"] / 1000.0), 1),
        "ecb_es_housing_loans_2015_bn": round(float(n_idx.loc[2015, "ecb_housing_loans_eur_m"] / 1000.0), 1),
        "ecb_es_housing_loans_2025_bn": round(float(n_idx.loc[2025, "ecb_housing_loans_eur_m"] / 1000.0), 1),
        "real_ecb_loans_chg_2015_2025_pct": round(float(n_idx.loc[2025, "real_ecb_loans_2015_100"] - 100.0), 1),
        "vte_national_share_2020_pct": round(float(n_idx.loc[2020, "vte_share_pct"]), 2),
        "vte_national_share_2025_pct": round(float(n_idx.loc[2025, "vte_share_pct"]), 2),
        "cpi_vs_rent_2020_2025_cap_decomp": cpi_rent_decomp,
        "annual_series": nat[[
            "year", "ipv_2015_100", "real_ipv_2015_100", "wage_2015_100", "real_wage_2015_100",
            "ipv_to_wage_2015_100", "real_ecb_loans_2015_100", "ecb_loans_nom_2015_100",
            "sales_new", "sales_total", "new_share_sales_pct", "mort_count",
            "es_mort_rate_total", "ecb_housing_loans_eur_m", "population", "households", "vte_share_pct",
        ]].to_dict(orient="records"),
    }
    return summary, panel


# ---------------------------------------------------------------------------
# 2. Spain 17-CCAA Cross-Section & Ratio-Denominator Audit + 46-Province Real IPVA x VTE
# ---------------------------------------------------------------------------
def analyze_spain_ccaa_and_provinces(panel: pd.DataFrame) -> dict[str, Any]:
    rows = []
    for ccaa in CCAA_17:
        g = panel[panel["ccaa"] == ccaa].sort_values("year").set_index("year")

        def pct(col: str, y0: int, y1: int) -> float | None:
            if y0 in g.index and y1 in g.index and pd.notna(g.loc[y0, col]) and pd.notna(g.loc[y1, col]) and g.loc[y0, col] > 0:
                return float((g.loc[y1, col] / g.loc[y0, col] - 1.0) * 100.0)
            return None

        ipv_c = pct("ipv_general", 2015, 2025)
        ipc_c = pct("ipc_general", 2015, 2025)
        ipc_24 = pct("ipc_general", 2015, 2024)
        ipva_c = pct("ipva_rent_idx", 2015, 2024)
        rent_cpi_c = pct("ipc_rent_041", 2015, 2025)
        pop_c = pct("population", 2015, 2025)
        hh_c_22_26 = pct("households", 2022, 2026)  # Exact Jan-1 2022 -> Jan-1 2026
        wage_c = pct("wage_monthly_eur", 2015, 2025)
        mort_c = pct("mort_amount_k_eur", 2015, 2025)

        real_ipv = ((1 + ipv_c / 100) / (1 + ipc_c / 100) - 1) * 100 if (ipv_c is not None and ipc_c is not None) else None
        real_ipva = ((1 + ipva_c / 100) / (1 + ipc_24 / 100) - 1) * 100 if (ipva_c is not None and ipc_24 is not None) else None
        real_rent_cpi = ((1 + rent_cpi_c / 100) / (1 + ipc_c / 100) - 1) * 100 if (rent_cpi_c is not None and ipc_c is not None) else None
        real_wage = ((1 + wage_c / 100) / (1 + ipc_c / 100) - 1) * 100 if (wage_c is not None and ipc_c is not None) else None
        real_mort = ((1 + mort_c / 100) / (1 + ipc_c / 100) - 1) * 100 if (mort_c is not None and ipc_c is not None) else None

        mean_new_1k = float(g.loc[g.index.isin(range(2015, 2026)), "sales_new_per_1k_pop"].mean())
        cum_new_22_25 = float(g.loc[g.index.isin(range(2022, 2026)), "sales_new"].sum())
        net_hh_22_26 = float(g.loc[2026, "households"] - g.loc[2022, "households"]) if (2026 in g.index and 2022 in g.index) else np.nan
        supply_adequacy_22_25 = float(cum_new_22_25 / net_hh_22_26) if (np.isfinite(net_hh_22_26) and net_hh_22_26 > 0) else np.nan
        vte_mean = float(g.loc[g.index.isin(range(2020, 2026)), "vte_share_pct"].mean())
        vte_2025 = float(g.loc[2025, "vte_share_pct"]) if (2025 in g.index and pd.notna(g.loc[2025, "vte_share_pct"])) else np.nan

        rows.append({
            "ccaa": ccaa,
            "real_ipv_2015_25_pct": round(real_ipv, 1) if real_ipv is not None else None,
            "nom_ipv_2015_25_pct": round(ipv_c, 1) if ipv_c is not None else None,
            "real_ipva_2015_24_pct": round(real_ipva, 1) if real_ipva is not None else None,
            "nom_ipva_2015_24_pct": round(ipva_c, 1) if ipva_c is not None else None,
            "real_rent_cpi_2015_25_pct": round(real_rent_cpi, 1) if real_rent_cpi is not None else None,
            "pop_growth_2015_25_pct": round(pop_c, 2) if pop_c is not None else None,
            "hh_growth_2022_26_pct": round(hh_c_22_26, 2) if hh_c_22_26 is not None else None,
            "sales_new_per_1k_pop": round(mean_new_1k, 2),
            "supply_adequacy_new_per_hh": round(supply_adequacy_22_25, 2) if np.isfinite(supply_adequacy_22_25) else None,
            "real_mort_vol_2015_25_pct": round(real_mort, 1) if real_mort is not None else None,
            "real_wage_2015_25_pct": round(real_wage, 1) if real_wage is not None else None,
            "vte_share_mean_pct": round(vte_mean, 2),
            "vte_share_2025_pct": round(vte_2025, 2) if np.isfinite(vte_2025) else None,
        })

    cs17 = pd.DataFrame(rows).sort_values("real_ipv_2015_25_pct", ascending=False).reset_index(drop=True)
    cs17.to_csv(OUT_DIR / "spain_17ccaa_cross_section_2015_2025.csv", index=False)

    blocks_ccaa = {
        "Population_Demand": ["pop_growth_2015_25_pct"],
        "New_Home_Supply": ["sales_new_per_1k_pop"],
        "Mortgage_Credit": ["real_mort_vol_2015_25_pct"],
        "Regional_Wages": ["real_wage_2015_25_pct"],
        "Tourist_Apartments_VTE": ["vte_share_mean_pct"],
    }
    blocks_ccaa_adeq = {
        "Population_Demand": ["pop_growth_2015_25_pct"],
        "Supply_Adequacy_NewPerHH": ["supply_adequacy_new_per_hh"],
        "Mortgage_Credit": ["real_mort_vol_2015_25_pct"],
        "Regional_Wages": ["real_wage_2015_25_pct"],
        "Tourist_Apartments_VTE": ["vte_share_mean_pct"],
    }
    shap_ipv = exact_shapley_r2(cs17, "real_ipv_2015_25_pct", blocks_ccaa)
    shap_ipva = exact_shapley_r2(cs17, "real_ipva_2015_24_pct", blocks_ccaa)
    shap_rent_cpi = exact_shapley_r2(cs17, "real_rent_cpi_2015_25_pct", blocks_ccaa)
    shap_ipva_adeq = exact_shapley_r2(cs17, "real_ipva_2015_24_pct", blocks_ccaa_adeq)

    # Supply-Adequacy Ratio-Denominator Confound Audit (Reviewer #2B C4)
    d15 = cs17.dropna(subset=["real_ipva_2015_24_pct", "supply_adequacy_new_per_hh", "hh_growth_2022_26_pct", "pop_growth_2015_25_pct"]).copy()
    r_sa, p_sa = stats.pearsonr(d15["supply_adequacy_new_per_hh"], d15["real_ipva_2015_24_pct"])
    rho_sa, prho_sa = stats.spearmanr(d15["supply_adequacy_new_per_hh"], d15["real_ipva_2015_24_pct"])
    r_inv_hh, p_inv_hh = stats.pearsonr(1.0 / d15["hh_growth_2022_26_pct"], d15["real_ipva_2015_24_pct"])
    ols_sa_ctrl = sm.OLS(
        d15["real_ipva_2015_24_pct"],
        sm.add_constant(d15[["supply_adequacy_new_per_hh", "pop_growth_2015_25_pct"]]),
    ).fit(cov_type="HC3")
    ratio_audit = {
        "n_ccaa": int(len(d15)),
        "bivariate_new_per_hh_r": round(float(r_sa), 3),
        "bivariate_new_per_hh_p": float(p_sa),
        "bivariate_new_per_hh_rho": round(float(rho_sa), 3),
        "bivariate_new_per_hh_rho_p": float(prho_sa),
        "pure_inverse_hh_growth_denominator_r": round(float(r_inv_hh), 3),
        "pure_inverse_hh_growth_denominator_p": float(p_inv_hh),
        "ols_new_per_hh_controlling_pop_beta": round(float(ols_sa_ctrl.params["supply_adequacy_new_per_hh"]), 3),
        "ols_new_per_hh_controlling_pop_p_hc3": float(ols_sa_ctrl.pvalues["supply_adequacy_new_per_hh"]),
        "ols_pop_beta": round(float(ols_sa_ctrl.params["pop_growth_2015_25_pct"]), 3),
        "ols_pop_p_hc3": float(ols_sa_ctrl.pvalues["pop_growth_2015_25_pct"]),
    }

    # 46-Province IPVA x VTE Audit — BOTH Nominal AND Real (deflated by parent-CCAA Base-2025 IPC!)
    ipva_p = pd.read_csv(PROC_DIR / "spain_ipva_province_annual.csv")
    vte_p = pd.read_csv(PROC_DIR / "spain_vte_tourist_all_regions.csv")
    ipc_a = panel[["ccaa", "year", "ipc_general", "population"]].dropna(subset=["ipc_general"]).copy()
    ipc_piv = ipc_a.pivot_table(index="year", columns="ccaa", values="ipc_general")
    pop_piv = panel.pivot_table(index="year", columns="ccaa", values="population")

    excl = {"Total Nacional", "Ceuta", "Melilla"}
    ipva_p = ipva_p[~ipva_p["province"].isin(excl)].copy()
    p_rows = []
    for prov, grp in ipva_p.groupby("province"):
        ccaa_parent = PROV_TO_CCAA.get(prov)
        if not ccaa_parent or ccaa_parent not in ipc_piv.columns:
            continue
        g = grp.set_index("year")["ipva_rent_idx"]
        v_sub = vte_p[vte_p["region_raw"] == prov].set_index("year")["vte_share_pct"]
        if 2015 not in g.index or 2024 not in g.index or 2019 not in g.index:
            continue
        nom_15_24 = float((g.loc[2024] / g.loc[2015] - 1.0) * 100.0)
        nom_19_24 = float((g.loc[2024] / g.loc[2019] - 1.0) * 100.0)
        cpi_15_24 = float(ipc_piv.loc[2024, ccaa_parent] / ipc_piv.loc[2015, ccaa_parent])
        cpi_19_24 = float(ipc_piv.loc[2024, ccaa_parent] / ipc_piv.loc[2019, ccaa_parent])
        real_15_24 = float(((1.0 + nom_15_24 / 100.0) / cpi_15_24 - 1.0) * 100.0)
        real_19_24 = float(((1.0 + nom_19_24 / 100.0) / cpi_19_24 - 1.0) * 100.0)
        ccaa_pop_15_24 = float((pop_piv.loc[2024, ccaa_parent] / pop_piv.loc[2015, ccaa_parent] - 1.0) * 100.0)
        p_rows.append({
            "province": prov,
            "parent_ccaa": ccaa_parent,
            "is_catalonia": int(prov in CAT_PROVS),
            "ipva_nom_15_24_pct": round(nom_15_24, 1),
            "ipva_nom_19_24_pct": round(nom_19_24, 1),
            "ipva_real_15_24_pct": round(real_15_24, 1),
            "ipva_real_19_24_pct": round(real_19_24, 1),
            "parent_ccaa_pop_15_24_pct": round(ccaa_pop_15_24, 2),
            "vte_share_mean_pct": round(float(v_sub.mean()), 2) if len(v_sub) else None,
            "vte_share_2024_pct": round(float(v_sub.loc[2024]), 2) if 2024 in v_sub.index else None,
        })
    p46 = pd.DataFrame(p_rows).sort_values("ipva_real_15_24_pct", ascending=False).reset_index(drop=True)
    p46.to_csv(OUT_DIR / "spain_46provinces_ipva_vte.csv", index=False)

    d_p = p46.dropna(subset=["ipva_real_15_24_pct", "vte_share_mean_pct"]).copy()
    r_nom, p_nom = stats.pearsonr(d_p["vte_share_mean_pct"], d_p["ipva_nom_15_24_pct"])
    r_real, p_real = stats.pearsonr(d_p["vte_share_mean_pct"], d_p["ipva_real_15_24_pct"])
    rho_real, prho_real = stats.spearmanr(d_p["vte_share_mean_pct"], d_p["ipva_real_15_24_pct"])
    fit_nom = sm.OLS(d_p["ipva_nom_15_24_pct"], sm.add_constant(d_p[["vte_share_mean_pct", "is_catalonia"]])).fit(cov_type="HC3")
    fit_real = sm.OLS(d_p["ipva_real_15_24_pct"], sm.add_constant(d_p[["vte_share_mean_pct", "is_catalonia"]])).fit(cov_type="HC3")
    fit_real_pop = sm.OLS(d_p["ipva_real_15_24_pct"], sm.add_constant(d_p[["vte_share_mean_pct", "parent_ccaa_pop_15_24_pct", "is_catalonia"]])).fit(cov_type="HC3")

    return {
        "ccaa_17_table": cs17.to_dict(orient="records"),
        "shapley_ccaa_real_ipv": shap_ipv,
        "shapley_ccaa_real_ipva": shap_ipva,
        "shapley_ccaa_real_ipva_supply_adeq": shap_ipva_adeq,
        "shapley_ccaa_real_rent_cpi": shap_rent_cpi,
        "supply_adequacy_ratio_confound_audit": ratio_audit,
        "province_46_tourism_audit": {
            "n_provinces": int(len(d_p)),
            "vte_vs_nom_ipva_15_24_r": round(float(r_nom), 3),
            "vte_vs_nom_ipva_15_24_p": float(p_nom),
            "vte_vs_real_ipva_15_24_r": round(float(r_real), 3),
            "vte_vs_real_ipva_15_24_p": float(p_real),
            "vte_vs_real_ipva_15_24_rho": round(float(rho_real), 3),
            "vte_vs_real_ipva_15_24_rho_p": float(prho_real),
            "ols_beta_vte_nom_pp": round(float(fit_nom.params["vte_share_mean_pct"]), 3),
            "ols_p_vte_nom_hc3": float(fit_nom.pvalues["vte_share_mean_pct"]),
            "ols_beta_vte_real_pp": round(float(fit_real.params["vte_share_mean_pct"]), 3),
            "ols_p_vte_real_hc3": float(fit_real.pvalues["vte_share_mean_pct"]),
            "ols_beta_vte_real_ctrl_pop_pp": round(float(fit_real_pop.params["vte_share_mean_pct"]), 3),
            "ols_p_vte_real_ctrl_pop_hc3": float(fit_real_pop.pvalues["vte_share_mean_pct"]),
            "ols_r2_real": round(float(fit_real.rsquared), 4),
            "ols_r2_real_ctrl_pop": round(float(fit_real_pop.rsquared), 4),
            "top8_provinces": p46.head(8).to_dict(orient="records"),
            "bottom5_provinces": p46.tail(5).to_dict(orient="records"),
        },
    }


# ---------------------------------------------------------------------------
# 3. Natural Experiment A (v2.0): Catalonia + All 3 Zona Tensionada CCAA (Full 2026-11!)
# ---------------------------------------------------------------------------
def analyze_catalonia_rent_controls(panel: pd.DataFrame) -> dict[str, Any]:
    ipc = pd.read_csv(PROC_DIR / "spain_ipc_rent_ccaa_monthly.csv")
    ipc = ipc[ipc["ccaa"].isin(CCAA_17)].dropna(subset=["ipc_general", "ipc_rent_041"]).copy()
    ipc = ipc[ipc["month"] >= "2014-01"].sort_values(["ccaa", "month"]).reset_index(drop=True)
    ipc["real_rent_raw"] = ipc["ipc_rent_041"] / ipc["ipc_general"]
    pre_base = ipc[ipc["month"].between("2019-01", "2020-08")].groupby("ccaa")["real_rent_raw"].mean()
    ipc["real_rent_idx_pre100"] = ipc["real_rent_raw"] / ipc["ccaa"].map(pre_base) * 100.0
    ipc["ln_real_rent_100"] = np.log(ipc["real_rent_idx_pre100"] / 100.0) * 100.0
    pre_nom = ipc[ipc["month"].between("2019-01", "2020-08")].groupby("ccaa")["ipc_rent_041"].mean()
    ipc["nom_rent_idx_pre100"] = ipc["ipc_rent_041"] / ipc["ccaa"].map(pre_nom) * 100.0
    ipc["ln_nom_rent_100"] = np.log(ipc["nom_rent_idx_pre100"] / 100.0) * 100.0

    actual_max_month = str(ipc["month"].max())
    never_treated_14 = [c for c in CCAA_17 if c not in ZT_TREATED_3]

    # Export clean monthly comparison table through actual_max_month (2026-11!)
    cat_m = ipc[ipc["ccaa"] == "Cataluña"].set_index("month")[["real_rent_idx_pre100", "nom_rent_idx_pre100"]].rename(columns={"real_rent_idx_pre100": "cat_real", "nom_rent_idx_pre100": "cat_nom"})
    mad_m = ipc[ipc["ccaa"] == "Comunidad de Madrid"].set_index("month")[["real_rent_idx_pre100", "nom_rent_idx_pre100"]].rename(columns={"real_rent_idx_pre100": "mad_real", "nom_rent_idx_pre100": "mad_nom"})
    val_m = ipc[ipc["ccaa"] == "Comunitat Valenciana"].set_index("month")[["real_rent_idx_pre100", "nom_rent_idx_pre100"]].rename(columns={"real_rent_idx_pre100": "val_real", "nom_rent_idx_pre100": "val_nom"})
    nt14_m = ipc[ipc["ccaa"].isin(never_treated_14)].groupby("month")[["real_rent_idx_pre100", "nom_rent_idx_pre100"]].mean().rename(columns={"real_rent_idx_pre100": "nt14_real", "nom_rent_idx_pre100": "nt14_nom"})
    zt3_m = ipc[ipc["ccaa"].isin(ZT_TREATED_3)].groupby("month")[["real_rent_idx_pre100", "nom_rent_idx_pre100"]].mean().rename(columns={"real_rent_idx_pre100": "zt3_real", "nom_rent_idx_pre100": "zt3_nom"})
    ros16_m = ipc[ipc["ccaa"] != "Cataluña"].groupby("month")[["real_rent_idx_pre100", "nom_rent_idx_pre100"]].mean().rename(columns={"real_rent_idx_pre100": "ros16_real", "nom_rent_idx_pre100": "ros16_nom"})
    comp_m = pd.concat([cat_m, mad_m, val_m, nt14_m, zt3_m, ros16_m], axis=1).reset_index()
    comp_m["diff_cat_vs_nt14_real"] = comp_m["cat_real"] - comp_m["nt14_real"]
    comp_m["diff_cat_vs_nt14_nom"] = comp_m["cat_nom"] - comp_m["nt14_nom"]
    comp_m.to_csv(OUT_DIR / "catalonia_monthly_ipc_rent_did_series.csv", index=False)

    # Pre-trends test (2016-01..2020-08, Cat vs 14 Never-Treated CCAA, HAC maxlags=6)
    pre_df = comp_m[comp_m["month"].between("2016-01", "2020-08")].copy().reset_index(drop=True)
    pre_df["t_yr"] = np.arange(len(pre_df)) / 12.0
    pt_real = sm.OLS(pre_df["diff_cat_vs_nt14_real"], sm.add_constant(pre_df["t_yr"])).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    pt_nom = sm.OLS(pre_df["diff_cat_vs_nt14_nom"], sm.add_constant(pre_df["t_yr"])).fit(cov_type="HAC", cov_kwds={"maxlags": 6})

    def ccaa_perm_did(df_m: pd.DataFrame, col: str, pre_win: tuple[str, str], post_win: tuple[str, str], pool_ccaas: list[str]) -> dict[str, Any]:
        sub = df_m[df_m["ccaa"].isin(pool_ccaas)].copy()
        actual_pre = sub[sub["month"].between(*pre_win)]["month"]
        actual_post = sub[sub["month"].between(*post_win)]["month"]
        effects = {}
        for c in pool_ccaas:
            g_c = sub[sub["ccaa"] == c]
            g_o = sub[sub["ccaa"] != c]
            c_pre = g_c[g_c["month"].between(*pre_win)][col].mean()
            c_post = g_c[g_c["month"].between(*post_win)][col].mean()
            o_pre = g_o[g_o["month"].between(*pre_win)][col].mean()
            o_post = g_o[g_o["month"].between(*post_win)][col].mean()
            effects[c] = float((c_post - c_pre) - (o_post - o_pre))
        cat_eff = effects["Cataluña"]
        abs_ge = sum(abs(v) >= abs(cat_eff) - 1e-12 for v in effects.values())
        neg_le = sum(v <= cat_eff + 1e-12 for v in effects.values())
        ranked = sorted(effects.items(), key=lambda kv: kv[1])
        cat_rank = [k for k, _ in ranked].index("Cataluña") + 1

        def vs_ctrl(ctrl: str) -> float:
            gc = df_m[df_m["ccaa"] == "Cataluña"]
            go = df_m[df_m["ccaa"] == ctrl]
            return float((gc[gc["month"].between(*post_win)][col].mean() - gc[gc["month"].between(*pre_win)][col].mean())
                         - (go[go["month"].between(*post_win)][col].mean() - go[go["month"].between(*pre_win)][col].mean()))

        return {
            "pool_size": len(pool_ccaas),
            "pre_window_actual": f"{actual_pre.min()}..{actual_pre.max()}",
            "post_window_actual": f"{actual_post.min()}..{actual_post.max()}",
            "n_post_months": int(actual_post.nunique()),
            "did_cat_vs_controls_log_pts": round(cat_eff, 3),
            "did_cat_vs_madrid_log_pts": round(vs_ctrl("Comunidad de Madrid"), 3),
            "did_cat_vs_valencia_log_pts": round(vs_ctrl("Comunitat Valenciana"), 3),
            "rank_lowest_first": int(cat_rank),
            "placebo_perm_p_two_sided": round(float(abs_ge / len(pool_ccaas)), 4),
            "placebo_perm_p_one_sided_lower": round(float(neg_le / len(pool_ccaas)), 4),
            "all_placebo_effects": {k: round(v, 3) for k, v in ranked},
        }

    # Exact 3-Treated Zona Tensionada (Cataluña, País Vasco, Navarra) Combinatorial Randomization Test across ALL C(17,3)=680 subsets!
    def joint_zt3_exact_test(df_m: pd.DataFrame, col: str, base_m: str, end_m: str) -> dict[str, Any]:
        # Cumulative log-point change from base_m (2024-02) to end_m (2026-11) AND period-mean DiD (2024-03..2026-11 vs 2022-04..2024-02)
        s0 = df_m[df_m["month"] == base_m].set_index("ccaa")[col]
        s1 = df_m[df_m["month"] == end_m].set_index("ccaa")[col]
        chg_map = {c: float(s1[c] - s0[c]) for c in CCAA_17}
        ranked = sorted(chg_map.items(), key=lambda kv: kv[1])
        zt_ranks = {c: [k for k, _ in ranked].index(c) + 1 for c in sorted(ZT_TREATED_3)}
        obs_diff = float(np.mean([chg_map[c] for c in ZT_TREATED_3]) - np.mean([chg_map[c] for c in never_treated_14]))
        all_diffs = []
        for comb in itertools.combinations(CCAA_17, 3):
            cset = set(comb)
            m1 = np.mean([chg_map[c] for c in cset])
            m0 = np.mean([chg_map[c] for c in CCAA_17 if c not in cset])
            all_diffs.append(m1 - m0)
        p_two = float(np.mean(np.abs(all_diffs) >= abs(obs_diff) - 1e-12))
        p_one = float(np.mean(np.array(all_diffs) <= obs_diff + 1e-12))
        return {
            "window": f"{base_m} -> {end_m}",
            "zt3_mean_chg_log_pts": round(float(np.mean([chg_map[c] for c in ZT_TREATED_3])), 3),
            "never_treated_14_mean_chg_log_pts": round(float(np.mean([chg_map[c] for c in never_treated_14])), 3),
            "diff_zt3_vs_nt14_log_pts": round(obs_diff, 3),
            "zt3_ranks_of_17_lowest_first": zt_ranks,
            "exact_680_perm_p_two_sided": round(p_two, 4),
            "exact_680_perm_p_one_sided_lower": round(p_one, 4),
            "all_17_ccaa_chg_log_pts": {k: round(v, 3) for k, v in ranked},
        }

    # Clean 15-CCAA pool (Cataluña + 14 never-treated, excluding País Vasco & Navarra)
    clean_pool_15 = ["Cataluña"] + never_treated_14
    did_p1_real_17 = ccaa_perm_did(ipc, "ln_real_rent_100", ("2019-01", "2020-08"), ("2020-09", "2022-03"), CCAA_17)
    did_p2_real_clean15 = ccaa_perm_did(ipc, "ln_real_rent_100", ("2022-04", "2024-02"), ("2024-03", actual_max_month), clean_pool_15)
    did_p2_nom_clean15 = ccaa_perm_did(ipc, "ln_nom_rent_100", ("2022-04", "2024-02"), ("2024-03", actual_max_month), clean_pool_15)
    did_p2_real_all17 = ccaa_perm_did(ipc, "ln_real_rent_100", ("2022-04", "2024-02"), ("2024-03", actual_max_month), CCAA_17)
    did_p2_real_pre19_clean15 = ccaa_perm_did(ipc, "ln_real_rent_100", ("2019-01", "2020-08"), ("2024-03", actual_max_month), clean_pool_15)
    zt3_nom_cum = joint_zt3_exact_test(ipc, "ln_nom_rent_100", "2024-02", actual_max_month)
    zt3_real_cum = joint_zt3_exact_test(ipc, "ln_real_rent_100", "2024-02", actual_max_month)

    # --- 46-Province AEAT Tax-Return IPVA Event-Study (BOTH Nominal AND Real!) ---
    ipva_p = pd.read_csv(PROC_DIR / "spain_ipva_province_annual.csv")
    ipva_p = ipva_p[~ipva_p["province"].isin({"Total Nacional", "Ceuta", "Melilla"})].copy()
    ipva_p = ipva_p[ipva_p["year"].between(2015, 2024)].copy()
    ipva_p["parent_ccaa"] = ipva_p["province"].map(PROV_TO_CCAA)
    ipc_a = panel[["ccaa", "year", "ipc_general"]].dropna()
    ipva_p = ipva_p.merge(ipc_a, left_on=["parent_ccaa", "year"], right_on=["ccaa", "year"], how="left")
    ipva_p["real_ipva_idx"] = ipva_p["ipva_rent_idx"] / ipva_p["ipc_general"] * 100.0

    b19_nom = ipva_p[ipva_p["year"] == 2019].set_index("province")["ipva_rent_idx"]
    b19_real = ipva_p[ipva_p["year"] == 2019].set_index("province")["real_ipva_idx"]
    ipva_p["ln_nom_vs_2019"] = np.log(ipva_p["ipva_rent_idx"] / ipva_p["province"].map(b19_nom)) * 100.0
    ipva_p["ln_real_vs_2019"] = np.log(ipva_p["real_ipva_idx"] / ipva_p["province"].map(b19_real)) * 100.0
    ipva_p["is_cat"] = ipva_p["province"].isin(CAT_PROVS).astype(int)

    es_rows = []
    provs_all = sorted(ipva_p["province"].unique())
    rng = np.random.default_rng(42)
    rand_draws = [set(rng.choice(provs_all, size=4, replace=False)) for _ in range(2000)]

    for yr in range(2015, 2025):
        sub = ipva_p[ipva_p["year"] == yr]
        c_nom = sub[sub["is_cat"] == 1]["ln_nom_vs_2019"]
        o_nom = sub[sub["is_cat"] == 0]["ln_nom_vs_2019"]
        c_real = sub[sub["is_cat"] == 1]["ln_real_vs_2019"]
        o_real = sub[sub["is_cat"] == 0]["ln_real_vs_2019"]
        d_nom = float(c_nom.mean() - o_nom.mean())
        d_real = float(c_real.mean() - o_real.mean())
        se_nom = float(np.sqrt(c_nom.var(ddof=1) / len(c_nom) + o_nom.var(ddof=1) / len(o_nom))) if yr != 2019 else 0.0
        se_real = float(np.sqrt(c_real.var(ddof=1) / len(c_real) + o_real.var(ddof=1) / len(o_real))) if yr != 2019 else 0.0
        if yr == 2019:
            p_nom, p_real = 1.0, 1.0
        else:
            sm_n = sub.set_index("province")["ln_nom_vs_2019"].to_dict()
            sm_r = sub.set_index("province")["ln_real_vs_2019"].to_dict()
            pn_list, pr_list = [], []
            for draw in rand_draws:
                pn_list.append(np.mean([sm_n[p] for p in draw]) - np.mean([sm_n[p] for p in provs_all if p not in draw]))
                pr_list.append(np.mean([sm_r[p] for p in draw]) - np.mean([sm_r[p] for p in provs_all if p not in draw]))
            p_nom = float(np.mean(np.abs(pn_list) >= abs(d_nom) - 1e-12))
            p_real = float(np.mean(np.abs(pr_list) >= abs(d_real) - 1e-12))
        sm_n = sub.set_index("province")["ln_nom_vs_2019"].to_dict()
        es_rows.append({
            "year": yr,
            "cat4_nom_vs_2019": round(float(c_nom.mean()), 2),
            "ctrl42_nom_vs_2019": round(float(o_nom.mean()), 2),
            "did_cat4_vs_ctrl42_nom": round(d_nom, 2),
            "se_welch_nom": round(se_nom, 2),
            "p_perm_2000_nom": round(p_nom, 4),
            "did_cat4_vs_ctrl42_real": round(d_real, 2),
            "se_welch_real": round(se_real, 2),
            "p_perm_2000_real": round(p_real, 4),
            "barcelona_vs_2019": round(float(sm_n.get("Barcelona", np.nan)), 2),
            "madrid_vs_2019": round(float(sm_n.get("Madrid", np.nan)), 2),
            "valencia_vs_2019": round(float(sm_n.get("Valencia/València", np.nan)), 2),
        })
    pd.DataFrame(es_rows).to_csv(OUT_DIR / "catalonia_46provinces_ipva_event_study.csv", index=False)

    # Spillover outcomes (15 clean CCAA pool)
    sp = panel[panel["ccaa"].isin(clean_pool_15)].copy()
    sp["ln_real_ipv_100"] = np.log(sp["ipv_general"] / sp["ipc_general"]) * 100.0
    sp["ln_new_1k_100"] = np.log(sp["sales_new_per_1k_pop"].where(sp["sales_new_per_1k_pop"] > 0)) * 100.0

    def annual_ccaa_perm_did(df_a: pd.DataFrame, col: str, pre_yrs: range, post_yrs: range) -> dict[str, Any]:
        eff = {}
        for c in clean_pool_15:
            gc = df_a[df_a["ccaa"] == c]
            go = df_a[df_a["ccaa"] != c]
            eff[c] = float(
                (gc[gc["year"].isin(post_yrs)][col].mean() - gc[gc["year"].isin(pre_yrs)][col].mean())
                - (go[go["year"].isin(post_yrs)][col].mean() - go[go["year"].isin(pre_yrs)][col].mean())
            )
        cat_e = eff["Cataluña"]
        p2 = sum(abs(v) >= abs(cat_e) - 1e-12 for v in eff.values()) / len(clean_pool_15)
        ranked = sorted(eff.items(), key=lambda kv: kv[1])
        return {
            "pool_size": len(clean_pool_15),
            "pre_years": f"{min(pre_yrs)}-{max(pre_yrs)}",
            "post_years": f"{min(post_yrs)}-{max(post_yrs)}",
            "did_cat_vs_nt14_log_pts": round(cat_e, 2),
            "rank_lowest_first": [k for k, _ in ranked].index("Cataluña") + 1,
            "placebo_perm_p_two_sided": round(float(p2), 4),
        }

    return {
        "actual_ipc_month_max": actual_max_month,
        "ipc_monthly_pretrend_2016_2020_vs_nt14": {
            "real_rent_slope_pct_yr": round(float(pt_real.params["t_yr"]), 3),
            "real_rent_hac_p": float(pt_real.pvalues["t_yr"]),
            "nom_rent_slope_pct_yr": round(float(pt_nom.params["t_yr"]), 3),
            "nom_rent_hac_p": float(pt_nom.pvalues["t_yr"]),
            "parallel_pretrend_holds_real": bool(pt_real.pvalues["t_yr"] > 0.05),
            "parallel_pretrend_holds_nom": bool(pt_nom.pvalues["t_yr"] > 0.05),
        },
        "ipc_monthly_did_phase1_ley11_2020_real": did_p1_real_17,
        "ipc_monthly_did_phase2_clean15_real": did_p2_real_clean15,
        "ipc_monthly_did_phase2_clean15_nom": did_p2_nom_clean15,
        "ipc_monthly_did_phase2_all17_real_contaminated_ref": did_p2_real_all17,
        "ipc_monthly_did_phase2_pre19_clean15_real": did_p2_real_pre19_clean15,
        "joint_zt3_cum_nom_2024_02_to_2026_11": zt3_nom_cum,
        "joint_zt3_cum_real_2024_02_to_2026_11": zt3_real_cum,
        "ipva_46provinces_event_study": es_rows,
        "spillovers_ccaa_clean15": {
            "real_ipv_2024_25_vs_2017_19": annual_ccaa_perm_did(sp, "ln_real_ipv_100", range(2017, 2020), range(2024, 2026)),
            "new_home_sales_per_1k_2024_25_vs_2017_19": annual_ccaa_perm_did(sp, "ln_new_1k_100", range(2017, 2020), range(2024, 2026)),
        },
    }


# ---------------------------------------------------------------------------
# 4. Opposite-Sign Policy Audit: Argentina DNU 70/2023 (Piecewise 3-Regime HAC ITS)
# ---------------------------------------------------------------------------
def analyze_argentina_deregulation() -> dict[str, Any]:
    q = pd.read_csv(PROC_DIR / "argentina_rent_deregulation_quarterly.csv").sort_values(["year", "quarter"]).reset_index(drop=True)

    def regime_q(per: str) -> str:
        if per <= "2020-Q2":
            return "Pre-Ley 27.551 (2017-Q1..2020-Q2)"
        if per <= "2023-Q4":
            return "Ley 27.551 Control (2020-Q3..2023-Q4)"
        return "Post-DNU 70/2023 Repeal (2024-Q1..2026-Q3)"

    q["regime"] = q["period"].apply(regime_q)
    q["t_q"] = np.arange(len(q))
    q["d_ley"] = (q["period"].between("2020-Q3", "2023-Q4")).astype(float)
    q["d_dnu"] = (q["period"] >= "2024-Q1").astype(float)
    idx_ley0 = int(q.index[q["period"] == "2020-Q2"][0])
    idx_dnu0 = int(q.index[q["period"] == "2023-Q4"][0])
    # Exact piecewise linear trends for ALL 3 regimes (Reviewer #2A M6!)
    q["t_post_ley"] = np.maximum(q["t_q"] - idx_ley0, 0)
    q["t_post_dnu"] = np.maximum(q["t_q"] - idx_dnu0, 0)
    q["ln_real_rent_100"] = np.log(q["real_rent_gba_idx_2023q4_100"] / 100.0) * 100.0

    reg_rows = []
    for reg in [
        "Pre-Ley 27.551 (2017-Q1..2020-Q2)",
        "Ley 27.551 Control (2020-Q3..2023-Q4)",
        "Post-DNU 70/2023 Repeal (2024-Q1..2026-Q3)",
    ]:
        sub = q[q["regime"] == reg]
        reg_rows.append({
            "regime": reg,
            "n_quarters": int(len(sub)),
            "real_rent_idx_start": round(float(sub["real_rent_gba_idx_2023q4_100"].iloc[0]), 1),
            "real_rent_idx_end": round(float(sub["real_rent_gba_idx_2023q4_100"].iloc[-1]), 1),
            "real_rent_idx_mean": round(float(sub["real_rent_gba_idx_2023q4_100"].mean()), 1),
            "cum_real_rent_chg_pct": round(float((sub["real_rent_gba_idx_2023q4_100"].iloc[-1] / sub["real_rent_gba_idx_2023q4_100"].iloc[0] - 1.0) * 100.0), 1),
            "mean_nom_rent_qoq_pct": round(float(sub["rent_qoq_pct"].dropna().mean()), 2),
            "mean_gen_cpi_qoq_pct": round(float(sub["gen_qoq_pct"].dropna().mean()), 2),
            "mean_real_rent_qoq_pct": round(float(sub["real_rent_qoq_pct"].dropna().mean()), 2),
        })

    # Piecewise 3-regime Newey-West HAC (maxlags=4) ITS
    X_its = sm.add_constant(q[["t_q", "d_ley", "t_post_ley", "d_dnu", "t_post_dnu"]])
    its_lvl = sm.OLS(q["ln_real_rent_100"], X_its).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    q_d = q.dropna(subset=["real_rent_qoq_pct"]).copy()
    its_qoq = sm.OLS(q_d["real_rent_qoq_pct"], sm.add_constant(q_d[["d_ley", "d_dnu"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})

    q_early = q[q["period"].between("2024-Q1", "2024-Q4")]
    q_late = q[q["period"] >= "2025-Q1"]
    q.to_csv(OUT_DIR / "argentina_dnu70_quarterly_audit.csv", index=False)

    return {
        "n_quarters": int(len(q)),
        "period_range": f"{q['period'].min()}..{q['period'].max()}",
        "regimes": reg_rows,
        "its_hac_real_rent_level": {
            "r2": round(float(its_lvl.rsquared), 4),
            "params": {k: round(float(v), 3) for k, v in its_lvl.params.items()},
            "pvalues_hac4": {k: float(v) for k, v in its_lvl.pvalues.items()},
        },
        "its_hac_real_rent_qoq": {
            "r2": round(float(its_qoq.rsquared), 4),
            "params": {k: round(float(v), 3) for k, v in its_qoq.params.items()},
            "pvalues_hac4": {k: float(v) for k, v in its_qoq.pvalues.items()},
        },
        "post_dnu_split": {
            "early_2024_mean_real_qoq_pct": round(float(q_early["real_rent_qoq_pct"].mean()), 2),
            "early_2024_mean_nom_qoq_pct": round(float(q_early["rent_qoq_pct"].mean()), 2),
            "mature_2025_26_mean_real_qoq_pct": round(float(q_late["real_rent_qoq_pct"].mean()), 2),
            "mature_2025_26_mean_nom_qoq_pct": round(float(q_late["rent_qoq_pct"].mean()), 2),
            "latest_quarter": str(q["period"].iloc[-1]),
            "latest_real_rent_idx_2023q4_100": round(float(q["real_rent_gba_idx_2023q4_100"].iloc[-1]), 1),
            "pre_ley_2019q4_real_rent_idx": round(float(q.loc[q["period"] == "2019-Q4", "real_rent_gba_idx_2023q4_100"].iloc[0]), 1),
            "pre_ley_2020q2_real_rent_idx": round(float(q.loc[q["period"] == "2020-Q2", "real_rent_gba_idx_2023q4_100"].iloc[0]), 1),
        },
        "quarterly_series": q[["period", "real_rent_gba_idx_2023q4_100", "rent_qoq_pct", "gen_qoq_pct", "real_rent_qoq_pct", "regime"]].to_dict(orient="records"),
    }


def main() -> None:
    print("=== Module 04 (v2.0): Spain 17-CCAA, 46-Province Real IPVA, Full 2026-11 ZT3 & Argentina ===")
    nat_res, panel = analyze_spain_national()
    print(
        f"  Spain National (2015-2025): Real IPV={nat_res['real_ipv_chg_2015_2025_pct']:+.1f}%, "
        f"Real Wage={nat_res['real_wage_chg_2015_2025_pct']:+.1f}%, Wedge={nat_res['ipv_to_wage_wedge_2015_2025_pct']:+.1f}% | "
        f"Jan-1 HH (22-26)={nat_res['net_hh_formation_2022_2025_jan1']:,} vs New Sales={nat_res['cum_new_home_sales_2022_2025']:,} ({nat_res['hh_to_new_sales_ratio_2022_2025']}x)"
    )

    ccaa_res = analyze_spain_ccaa_and_provinces(panel)
    ra = ccaa_res["supply_adequacy_ratio_confound_audit"]
    print(
        f"  Ratio-Denominator Audit: New/HH r={ra['bivariate_new_per_hh_r']:+.3f} (p={ra['bivariate_new_per_hh_p']:.4f}) vs "
        f"1/HH_growth r={ra['pure_inverse_hh_growth_denominator_r']:+.3f} | ctrl pop p={ra['ols_new_per_hh_controlling_pop_p_hc3']:.3f}"
    )
    p46 = ccaa_res["province_46_tourism_audit"]
    print(
        f"  46-Province Real IPVA x VTE: r={p46['vte_vs_real_ipva_15_24_r']:+.3f}(p={p46['vte_vs_real_ipva_15_24_p']:.4f}), "
        f"real beta={p46['ols_beta_vte_real_pp']:+.3f} (ctrl CCAA pop: {p46['ols_beta_vte_real_ctrl_pop_pp']:+.3f}, p={p46['ols_p_vte_real_ctrl_pop_hc3']:.4f})"
    )

    cat_res = analyze_catalonia_rent_controls(panel)
    print(f"\n--- Zona Tensionada Full 33-Month Audit (actual max month = {cat_res['actual_ipc_month_max']}) ---")
    d_c15 = cat_res["ipc_monthly_did_phase2_clean15_real"]
    d_c15n = cat_res["ipc_monthly_did_phase2_clean15_nom"]
    zt3n = cat_res["joint_zt3_cum_nom_2024_02_to_2026_11"]
    zt3r = cat_res["joint_zt3_cum_real_2024_02_to_2026_11"]
    print(f"  Cat vs 14 Never-Treated REAL ({d_c15['post_window_actual']}, {d_c15['n_post_months']} mo): {d_c15['did_cat_vs_controls_log_pts']:+.3f} lp | rank={d_c15['rank_lowest_first']}/15 | perm p2={d_c15['placebo_perm_p_two_sided']:.4f} (p1={d_c15['placebo_perm_p_one_sided_lower']:.4f})")
    print(f"  Cat vs 14 Never-Treated NOM  ({d_c15n['post_window_actual']}, {d_c15n['n_post_months']} mo): {d_c15n['did_cat_vs_controls_log_pts']:+.3f} lp | vs Mad={d_c15n['did_cat_vs_madrid_log_pts']:+.2f}, vs Val={d_c15n['did_cat_vs_valencia_log_pts']:+.2f} | rank={d_c15n['rank_lowest_first']}/15 | perm p2={d_c15n['placebo_perm_p_two_sided']:.4f}")
    print(f"  JOINT ZT3 (Cat+PV+Nav vs 14 NT) NOM cum 2024-02..2026-11: diff={zt3n['diff_zt3_vs_nt14_log_pts']:+.2f} lp | ranks={zt3n['zt3_ranks_of_17_lowest_first']} | exact 680 perm p2={zt3n['exact_680_perm_p_two_sided']:.4f} (p1={zt3n['exact_680_perm_p_one_sided_lower']:.4f})")
    print(f"  JOINT ZT3 (Cat+PV+Nav vs 14 NT) REAL cum 2024-02..2026-11: diff={zt3r['diff_zt3_vs_nt14_log_pts']:+.2f} lp | ranks={zt3r['zt3_ranks_of_17_lowest_first']} | exact 680 perm p2={zt3r['exact_680_perm_p_two_sided']:.4f} (p1={zt3r['exact_680_perm_p_one_sided_lower']:.4f})")

    ar_res = analyze_argentina_deregulation()
    print(f"\n--- Argentina Piecewise 3-Regime ITS (R2={ar_res['its_hac_real_rent_level']['r2']}) ---")
    print("  Params:", ar_res["its_hac_real_rent_level"]["params"])
    print("  HAC p :", {k: round(v, 4) for k, v in ar_res["its_hac_real_rent_level"]["pvalues_hac4"].items()})

    summary = _clean_json({
        "module": "04_spain_17ccaa_and_rent_control_experiments",
        "version": "2.0_peer_review_hardened",
        "spain_national": nat_res,
        "spain_ccaa_and_provinces": ccaa_res,
        "catalonia_rent_controls": cat_res,
        "argentina_dnu70_deregulation": ar_res,
    })
    (OUT_DIR / "module04_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"\n=== Module 04 (v2.0) complete -> {OUT_DIR / 'module04_summary.json'} ===")


if __name__ == "__main__":
    main()
