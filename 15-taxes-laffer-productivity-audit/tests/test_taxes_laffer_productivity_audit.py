#!/usr/bin/env python3
"""
Verification & Peer-Review Regression Test Suite for Investigation #15 (v2.0):
Tax Wedges, Capital Taxation & the Empirical Laffer Curve.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
FIGS = ROOT / "figures"
WEB = ROOT / "web"
DOCS = ROOT.parent / "docs" / "taxes-laffer-productivity-audit"
MANUSCRIPT = ROOT / "MANUSCRIPT.md"
PDF_PATH = ROOT / "Taxes_Laffer_Productivity_Audit_Preprint.pdf"


def load_module05():
    spec = importlib.util.spec_from_file_location("mod05", ROOT / "scripts" / "05_fiscal_supply_3regime_simulator.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_raw_manifest_and_no_stale_files():
    manifest = json.loads((PROC / "harvest_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["sources"]) >= 30
    # Ensure stale v1.0 oecd_rev_gdp_p*.json files were cleaned up
    assert list(RAW.glob("oecd_rev_gdp_p*.json")) == []
    for fn, meta in manifest["sources"].items():
        p = RAW / fn
        assert p.exists(), f"Missing cached raw file: {fn}"
        assert p.stat().st_size == meta["bytes"]
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == meta["sha256"]


def test_zero_hardcoded_local_paths():
    for folder in [ROOT / "scripts", WEB]:
        for p in folder.iterdir():
            if p.suffix in {".py", ".html", ".js"}:
                txt = p.read_text(encoding="utf-8")
                assert "/home/" not in txt, f"Hardcoded /home/ path in {p.name}"
                assert "/Users/" not in txt, f"Hardcoded /Users/ path in {p.name}"
    for p in [MANUSCRIPT, ROOT / "README.md"]:
        txt = p.read_text(encoding="utf-8")
        assert "/home/" not in txt and "/Users/" not in txt


def test_module02_jst_cleanliness_and_debt_crowding_out():
    m2 = json.loads((PROC / "module02_jst" / "module02_summary.json").read_text(encoding="utf-8"))
    # Reviewer #2A regression guard: fwd_iy10_mean must be strictly numeric float, not stringified Series
    df10 = pd.read_csv(PROC / "module02_jst" / "jst_nonoverlap_10yr_blocks.csv")
    assert pd.api.types.is_numeric_dtype(df10["fwd_iy10_mean"]), "fwd_iy10_mean is not numeric!"
    assert df10["fwd_iy10_mean"].dropna().between(0.0, 60.0).all()

    r5 = m2["nonoverlap_regressions"]["5yr_modern_1950_2020"]
    assert r5["raw_bivariate_r"] < -0.10
    assert r5["linear_2wfe_conv_debt"]["coefs"]["rev_gdp_pct"]["p_t_cluster"] > 0.05
    assert r5["quadratic_rev_2wfe_conv_debt"]["coefs"]["rev_gdp_sq"]["p_t_cluster"] > 0.50
    # Debt crowding-out in both growth and I/Y
    assert r5["linear_2wfe_conv_debt"]["coefs"]["debt_gdp_pct"]["beta"] < 0
    assert r5["linear_2wfe_conv_debt"]["coefs"]["debt_gdp_pct"]["p_t_cluster"] < 0.01
    iy_dbt = m2["investment_channel_5yr"]["modern_1950_2020"]["coefs"]["debt_gdp_pct"]
    assert iy_dbt["beta"] < -0.02 and iy_dbt["p_t_cluster"] < 0.001


def test_module03_oecd_v2_peer_review_guards():
    m3 = json.loads((PROC / "module03_oecd" / "module03_summary.json").read_text(encoding="utf-8"))
    t1 = m3["test1_corporate_laffer"]
    # Accrual-31 excludes EST/LVA + IRL/LUX/CHE/NLD + NOR
    d_el = t1["direct_ln_rev_on_ln_cit_accrual31"]
    assert d_el["n_countries"] == 31
    b_dir = d_el["coefs"]["ln_cit_rate"]["beta"]
    assert 0.30 < b_dir < 0.75
    assert t1["direct_ln_rev_h0_unit_elast_p"] < 0.001
    # Shuffled-revenue division-bias placebo detects negative mechanical artifact
    assert t1["shuffled_revenue_division_bias_placebo"]["coefs"]["cit_statutory_pct"]["beta"] < -0.025
    # Pre-windfall 2019 explicitly tracked
    assert m3["oecd_cit_trend"]["year_2019_mean_cit_rev_gdp"] < 3.0
    assert m3["oecd_cit_trend"]["year_2023_mean_cit_rev_gdp"] > 3.3

    # Broad labor wedge left-of-Laffer
    t2 = m3["test2_broad_pit_and_wedge_laffer"]
    assert t2["wedge_vs_total_tax_cs_r"] > 0.65
    assert t2["wedge_vs_total_tax_2wfe"]["coefs"]["tax_wedge_avg_100"]["p_t_cluster"] < 0.01

    # Prescott combined wedge vs Alesina-Glaeser nulls
    t3 = m3["test3_prescott_hours_vs_kleven_lfp"]
    assert t3["hours_cs_prescott_eff_ctrl_rgdppc"]["coefs"]["prescott_eff_wedge_1923"]["beta"] < -8.0
    assert t3["hours_europe26_ctrl_gdphrs"]["coefs"]["tax_wedge_100_1923"]["p_t"] > 0.30
    assert t3["hours_fd"]["coefs"]["dx0"]["p_t_cluster"] > 0.50
    assert t3["lfp_cs_controlled"]["coefs"]["tax_wedge_100_1923"]["p_t"] > 0.50

    # Lagged contiguous 2WFE CIT -> Growth & Core West-21 null
    t4 = m3["test4_tax_mix_growth_productivity"]
    assert t4["growth_cit_core_west21"]["coefs"]["cit_rate_0023_mean"]["p_t"] > 0.50
    assert t4["growth_cit_2wfe_lagged_accrual31"]["coefs"]["cit_lag1"]["p_t_cluster"] > 0.25

    # Individual T_4210 vs Corporate T_4220 wealth tax split
    t5 = m3["test5_archetypes_and_wealth_tax"]
    ind_isos = {r["iso3"] for r in t5["oecd_individual_net_wealth_tax_T4210_2023"]}
    corp_isos = {r["iso3"] for r in t5["oecd_corporate_net_wealth_tax_T4220_2023"]}
    assert "LUX" not in ind_isos and "LUX" in corp_isos
    assert "ESP" in ind_isos and "CHE" in ind_isos
    assert 0.70 < t5["ireland_gni_to_gdp_ratio"] < 0.76


def test_module04_spain_v2_peer_review_guards():
    m4 = json.loads((PROC / "module04_spain" / "module04_summary.json").read_text(encoding="utf-8"))
    sc = pd.read_csv(PROC / "module04_spain" / "spain_17ccaa_fiscal_scorecard.csv")
    assert len(sc) == 17
    # Pension-denominator fix removes Asturias distortion
    ast = sc[sc["ccaa"] == "Asturias"].iloc[0]
    assert ast["eff_tax_resid_totinc_pp"] < 1.0
    assert abs(m4["pension_denominator_audit"]["totinc_corr_with_pension_share_r"]) < 0.10
    # 2024 BOE statutory corrections
    bal = sc[sc["ccaa"] == "Illes Balears"].iloc[0]
    mur = sc[sc["ccaa"] == "Región de Murcia"].iloc[0]
    rio = sc[sc["ccaa"] == "La Rioja"].iloc[0]
    assert bal["irpf_top_2024"] == pytest.approx(49.25)
    assert bal["patrim_exempt_2024"] == pytest.approx(1.0)
    assert mur["patrim_exempt_2024"] == pytest.approx(1.0)
    assert rio["patrim_exempt_2024"] == pytest.approx(1.0)
    # Pre-2023 Historical Index sign flip excl. Madrid
    assert m4["cross_section_all17"]["real_gdp_growth_1124"]["r_stat_hist1522"] < 0
    assert m4["cross_section_excl_madrid16"]["real_gdp_growth_1124"]["r_stat_hist1522"] > 0
    # Common-regime Andalucía comparators exclude Foral Navarra
    comps = m4["andalucia_2019_2024_did"]["comparators_common_regime"]
    assert "Navarra" not in comps and set(comps) == {"Cataluña", "Asturias", "Aragón"}
    dm = m4["andalucia_2019_2024_did"]["metrics"]
    assert dm["new_firms_per_10k"]["perm_p_two_sided_16"] == pytest.approx(0.0625)
    assert dm["hh_direct_tax_idx18"]["perm_p_two_sided_16"] == pytest.approx(0.1875)


def test_module05_all_anchors_active_and_symmetric_stress():
    mod05 = load_module05()
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text(encoding="utf-8"))
    anchors = m5["anchors"]
    base_params = mod05.SCENARIOS["baseline_empirical"]
    ref = mod05.simulate_fiscal_regime("estonian_supply_side", base_params, anchors, 19)[-1]

    # Every single anchor must strictly affect output
    for k in anchors:
        mod_a = dict(anchors)
        mod_a[k] = round(anchors[k] * 1.15, 5)
        alt = mod05.simulate_fiscal_regime("estonian_supply_side", base_params, mod_a, 19)[-1]
        diffs = [abs(alt[f] - ref[f]) for f in ref if f != "year"]
        assert max(diffs) > 0.01, f"Anchor {k} is inactive in simulate_fiscal_regime!"

    # Symmetry check: Nordic wins High-Trust, Estonian beats Nordic under Low-Trust & Small-Open
    s_ht = m5["scenarios"]["nordic_high_trust"]["summary_2045"]
    s_lt = m5["scenarios"]["low_trust_inefficient_state"]["summary_2045"]
    s_so = m5["scenarios"]["small_open_high_mobility"]["summary_2045"]
    assert s_ht["nordic_broad_base"]["gdp_vs_trend_2045_pct"] > s_ht["estonian_supply_side"]["gdp_vs_trend_2045_pct"]
    assert s_lt["estonian_supply_side"]["gdp_vs_trend_2045_pct"] > s_lt["nordic_broad_base"]["gdp_vs_trend_2045_pct"]
    assert s_lt["nordic_broad_base"]["gdp_vs_trend_2045_pct"] < 0.5
    assert s_so["estonian_supply_side"]["gdp_vs_trend_2045_pct"] > s_so["nordic_broad_base"]["gdp_vs_trend_2045_pct"]
    # Realistic empirical unfunded self-financing (CBO/Mankiw-Weinzierl range, strictly < 50%)
    sf_emp = m5["dynamic_scoring_matrix_unfunded"][1]["self_financing_pct"]
    assert 15.0 <= sf_emp <= 35.0


def test_python_js_bit_for_bit_simulator_parity_and_node_syntax():
    mod05 = load_module05()
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text(encoding="utf-8"))
    html = (WEB / "index.html").read_text(encoding="utf-8")
    m = re.search(r"<script>(.*)</script>", html, re.S)
    assert m, "No inline script in web/index.html"
    js_full = m.group(1)

    # Syntax check via node --check
    chk = subprocess.run(["node", "--check"], input=js_full.encode("utf-8"), capture_output=True)
    assert chk.returncode == 0, f"JS syntax error: {chk.stderr.decode()}"

    # Extract SIM_REGIMES, roundPy, simulateFiscalRegime and execute in Node across ALL scenarios + matrix + edge cases
    start = js_full.index("const SIM_REGIMES")
    end = js_full.index("if (typeof window")
    sim_js = js_full[start:end]

    cases = []
    for sck, sc in mod05.SCENARIOS.items():
        for rk in mod05.REGIMES:
            cases.append((rk, sc, False))
    for cm, eti_v, cpass in [(0.5, 0.12, 0.30), (1.0, 0.25, 0.60), (1.5, 0.32, 0.75), (2.0, 0.40, 0.90)]:
        cases.append(("estonian_supply_side", {"cit_semielast_mult": cm, "labor_eti": eti_v, "capital_pass": cpass, "pub_inv_mult": 1.0, "spending_cut_pct_gdp": 0.0, "r_debt_minus_g_pct": 1.0}, True))
    # Extreme edge cases
    cases.append(("nordic_broad_base", {"cit_semielast_mult": 2.0, "labor_eti": 0.50, "capital_pass": 1.0, "pub_inv_mult": 0.20, "spending_cut_pct_gdp": 3.5, "r_debt_minus_g_pct": 2.5}, False))
    cases.append(("estonian_supply_side", {"cit_semielast_mult": 0.5, "labor_eti": 0.10, "capital_pass": 0.15, "pub_inv_mult": 1.60, "spending_cut_pct_gdp": 0.0, "r_debt_minus_g_pct": 0.0}, False))

    node_runner = sim_js + "\n" + f"""
    const anchors = {json.dumps(m5["anchors"])};
    const cases = {json.dumps(cases)};
    const out = cases.map(([rk, p, pcv]) => simulateFiscalRegime(rk, p, anchors, 19, pcv));
    process.stdout.write(JSON.stringify(out));
    """
    res = subprocess.run(["node", "-e", node_runner], capture_output=True, check=True)
    js_paths = json.loads(res.stdout.decode("utf-8"))

    max_diff = 0.0
    n_checks = 0
    for idx, (rk, p, pcv) in enumerate(cases):
        py_path = mod05.simulate_fiscal_regime(rk, p, m5["anchors"], 19, pure_cut_no_vat_offset=pcv)
        js_path = js_paths[idx]
        assert len(py_path) == len(js_path) == 20
        for r_py, r_js in zip(py_path, js_path):
            for k in r_py:
                diff = abs(float(r_py[k]) - float(r_js[k]))
                max_diff = max(max_diff, diff)
                n_checks += 1
                assert diff < 1e-9, f"Mismatch case={idx} rk={rk} yr={r_py['year']} field={k}: py={r_py[k]} js={r_js[k]}"
    assert n_checks >= 5000 and max_diff < 1e-9


def test_manuscript_tables_exact_numeric_parity_and_hygiene():
    txt = MANUSCRIPT.read_text(encoding="utf-8")
    # Abstract <= 300 words, zero raw $...$, zero ! in prose
    m_abs = re.search(r"## Abstract\s+(.*?)\n---", txt, re.S)
    assert m_abs
    assert len(m_abs.group(1).split()) <= 300
    assert "$" not in txt, "Raw $ found in MANUSCRIPT.md"
    assert "!" not in re.sub(r"!\[[^\]]*\]\([^)]+\)", "", txt), "Exclamation mark found in prose"

    # Table 1 exact sync with jst_era_fiscal_summary.csv
    eras = pd.read_csv(PROC / "module02_jst" / "jst_era_fiscal_summary.csv")
    for _, r in eras.iterrows():
        n_str = f"{int(r['n_country_years']):,}"
        med_str = f"{r['median_rgdp_pc_growth_pct']:+.2f}"
        assert f"| {r['era']} | {n_str} | {r['mean_rev_gdp_pct']:.2f} |" in txt
        assert f"| {med_str} |" in txt

    # Table 2 exact sync with oecd_12country_scorecard.csv (incl. Switzerland 84.03)
    s12 = pd.read_csv(PROC / "module03_oecd" / "oecd_12country_scorecard.csv")
    for _, r in s12.iterrows():
        assert f"| {r['country']} | {r['cit_2000']:.2f} | {r['cit_2023']:.2f} | {r['rev_cit_1923']:.2f} |" in txt
        assert f"| {r['lfp_15_64_1923']:.2f} |" in txt

    # Table 4 & 5 exact sync with module05_summary.json
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text(encoding="utf-8"))
    for sck, sv in m5["scenarios"].items():
        est = sv["summary_2045"]["estonian_supply_side"]
        assert f"| {est['gdp_vs_trend_2045_pct']:+.2f} | {est['total_debt_2045_gdp']:.1f} | {est['self_financing_2045_pct']:.1f} |" in txt
    for row in m5["dynamic_scoring_matrix_unfunded"]:
        assert f"| {row['elasticity_regime']} | {row['cit_semielast_behav']:.4f} | {row['labor_eti']:.2f} | {row['self_financing_pct']:.1f} |" in txt


def test_deliverables_mirror_figures_pdf_and_sha256():
    # Strict RFC-8259 JSON & byte-for-byte mirror
    raw_json = (WEB / "data.json").read_text(encoding="utf-8")
    parsed = json.loads(raw_json, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert parsed["meta"]["version"] == "v2.0"
    assert (WEB / "data.json").read_bytes() == (DOCS / "data.json").read_bytes()
    assert (WEB / "index.html").read_bytes() == (DOCS / "index.html").read_bytes()

    # 6 Figures + compiled PDF
    pngs = sorted(FIGS.glob("*.png"))
    assert len(pngs) == 6
    for p in pngs:
        assert p.stat().st_size > 100_000
    assert PDF_PATH.exists() and PDF_PATH.stat().st_size > 500_000

    # SHA256SUMS.txt integrity & zero __pycache__ entries
    sums_path = ROOT / "SHA256SUMS.txt"
    assert sums_path.exists()
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 50
    for ln in lines:
        assert "__pycache__" not in ln and not ln.endswith(".pyc")
        h_exp, rel = ln.split(None, 1)
        target = ROOT / rel
        assert target.exists(), f"Missing checksummed file: {rel}"
        assert hashlib.sha256(target.read_bytes()).hexdigest() == h_exp
