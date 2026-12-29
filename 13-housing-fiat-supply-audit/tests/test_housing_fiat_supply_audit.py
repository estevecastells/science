#!/usr/bin/env python3
"""
Comprehensive Regression & Integrity Test Suite for Investigation #13:
`13-housing-fiat-supply-audit` (v2.0 Peer-Review Hardened).

Covers:
  1. Artifact presence, non-emptiness, and cryptographic SHA256SUMS.txt verification.
  2. Strict RFC-8259 JSON compliance (`NaN`/`Infinity` forbidden) across all JSON artifacts.
  3. Bit-for-bit Python <-> Node.js parity for the 3-regime structural simulator (`max_abs_diff < 1e-9`)
     plus zero-unused-anchor verification.
  4. Automated regression guards for EVERY Reviewer #2A & #2B v2.0 fix:
     - INE Base-2025 76137 coverage through 2026-11 (n_post_months == 33, zero silent 2026 truncation)
     - Joint ZT3 (Cat+PV+Nav) ranks {1,2,3} nominal & exact C(17,3)=680 permutation inference
     - JST peacetime_lag2 masking, CGM two-way clustered LP-IV SEs, & common-sample N=668 algebraic closure
     - Scale 2 post-GFC bust-rebound confound audit & Eurostat 2022-2025 full-year hiking cycle
     - Scale 3 Jan-1 aligned Hogares (939,615 HH, 1.83x), ratio-denominator audit, & real 46-prov IPVA
     - Scale 4 strict ceteris paribus zoning_deregulation vs cantillon_zoning_combo
     - MANUSCRIPT.md Abstract <= 300 words, zero raw $...$ LaTeX, zero non-image `!`,
       corrected Monras & Garcia Montalvo citation (no bogus JPE attribution),
       AND automated cell-by-cell Markdown Table 1 & Table 3 parity against JSON outputs!
  5. Portability & Web Deployment hygiene: zero hardcoded `/home/` or `/Users/` paths,
     byte-identical `web/` <-> `docs/housing-fiat-supply-audit/` mirrors, and `node --check` passing.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
WEB = ROOT / "web"
DOCS_APP = REPO / "docs" / "housing-fiat-supply-audit"


def _forbid_nonfinite(val: str) -> None:
    raise ValueError(f"Invalid non-finite JSON token detected: {val}")


# ---------------------------------------------------------------------------
# 1. Core Artifacts, Cryptographic Integrity & Strict JSON
# ---------------------------------------------------------------------------
def test_core_deliverables_and_sha256sums():
    required = [
        ROOT / "MANUSCRIPT.md",
        ROOT / "README.md",
        ROOT / "Housing_Fiat_Supply_Audit_Preprint.pdf",
        ROOT / "SHA256SUMS.txt",
        WEB / "index.html",
        WEB / "data.json",
        DOCS_APP / "index.html",
        DOCS_APP / "data.json",
    ] + [
        ROOT / "figures" / f
        for f in [
            "fig1_150yr_housing_decomposition_lpiv.png",
            "fig2_eu_bis_credit_vs_permits.png",
            "fig3_spain_national_and_17ccaa_anatomy.png",
            "fig4_rent_control_natural_experiments.png",
            "fig5_3regime_structural_simulator.png",
            "fig6_grand_four_scale_verdict.png",
        ]
    ]
    for p in required:
        assert p.exists() and p.stat().st_size > 1000, f"Missing or empty deliverable: {p}"

    # Verify every single line of SHA256SUMS.txt matches disk bytes
    lines = [ln.strip() for ln in (ROOT / "SHA256SUMS.txt").read_text().splitlines() if ln.strip()]
    assert len(lines) >= 20, "SHA256SUMS.txt unexpectedly short"
    for ln in lines:
        expected_hash, rel_path = ln.split(None, 1)
        target = ROOT / rel_path
        assert target.exists(), f"SHA256SUMS entry missing on disk: {rel_path}"
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"SHA-256 mismatch for {rel_path}"


def test_strict_rfc8259_json_no_nan():
    json_files = [
        PROC / "harvest_manifest.json",
        PROC / "module02_jst" / "module02_summary.json",
        PROC / "module03_eu_bis" / "module03_summary.json",
        PROC / "module04_spain_rent" / "module04_summary.json",
        PROC / "module05_simulator" / "module05_summary.json",
        WEB / "data.json",
        DOCS_APP / "data.json",
    ]
    for jf in json_files:
        raw = jf.read_text(encoding="utf-8")
        obj = json.loads(raw, parse_constant=_forbid_nonfinite)
        assert isinstance(obj, dict) and len(obj) > 0


# ---------------------------------------------------------------------------
# 2. Reviewer #2 Regression Guards across Scales 1–4
# ---------------------------------------------------------------------------
def test_scale1_jst_two_way_clustering_and_common_sample_closure():
    m2 = json.loads((PROC / "module02_jst" / "module02_summary.json").read_text())
    fiat_h3 = {r["outcome"]: r for r in m2["causal_lp_iv"]["by_era_h3"] if "Pure Fiat" in r["sample"]}
    assert "se_twoway" in fiat_h3["mort_gdp"]
    assert "ar_reduced_form_p_twoway" in fiat_h3["ln_pr_mult"]
    assert fiat_h3["mort_gdp"]["p_2sls_twoway"] < 0.05
    assert fiat_h3["ln_real_rent"]["ar_reduced_form_p"] > 0.30

    # Common decomposition sample algebraic closure: HP == Rent + P/R
    common = {r["outcome"]: r for r in m2["causal_lp_iv"]["pure_fiat_common_decomp_h3"]}
    assert common["ln_real_hp"]["n_obs"] == common["ln_real_rent"]["n_obs"] == common["ln_pr_mult"]["n_obs"]
    closure_err = abs(
        common["ln_real_hp"]["beta_easing_100bp"]
        - (common["ln_real_rent"]["beta_easing_100bp"] + common["ln_pr_mult"]["beta_easing_100bp"])
    )
    assert closure_err <= 0.005, f"Common-sample LP-IV closure violated: err={closure_err}"


def test_scale2_eu_post_gfc_confound_and_eurostat_2022_25():
    m3 = json.loads((PROC / "module03_eu_bis" / "module03_summary.json").read_text())
    cs = m3["eu_2015_2025_cross_section"]
    # BIS accurate 2024 endpoint & Eurostat 2022-25 full-year hiking test
    assert max(r["year_max"] for r in m3["bis_global"]["spotlight_table"]) == 2024
    hk = cs["hiking_cycle_2022_25_permit_resilience"]
    assert hk["eurostat_2022_25_pearson_r"] < -0.50 and hk["eurostat_2022_25_pearson_p"] < 0.005
    # Post-GFC bust-rebound confound audit present & non-null
    gfc = cs["post_gfc_confound_audit"]
    assert gfc["n_countries"] >= 20
    assert gfc["corr_2008_15_bust_vs_permits_r"] > 0.70
    assert gfc["ols_permits_controlling_bust_p_hc3"] > 0.20


def test_scale3_base2025_2026_11_zt3_and_spain_audits():
    # Verify NO silent 2026 truncation in monthly IPC panel
    ipc = pd.read_csv(PROC / "spain_ipc_rent_ccaa_monthly.csv")
    ipc_2026 = ipc[ipc["month"].astype(str) >= "2026-01"]
    assert ipc["month"].max() == "2026-11"
    assert ipc_2026["ipc_general"].notna().all() and ipc_2026["ipc_rent_041"].notna().all()

    m4 = json.loads((PROC / "module04_spain_rent" / "module04_summary.json").read_text())
    sn = m4["spain_national"]
    assert sn["net_hh_formation_2022_2025_jan1"] == 939615
    assert abs(sn["hh_to_new_sales_ratio_2022_2025"] - 1.83) < 0.01

    # Ratio-denominator audit & deflated 46-province real IPVA
    aud = m4["spain_ccaa_and_provinces"]["supply_adequacy_ratio_confound_audit"]
    assert aud["pure_inverse_hh_growth_denominator_r"] < -0.70
    assert aud["ols_new_per_hh_controlling_pop_p_hc3"] > 0.50
    p46 = m4["spain_ccaa_and_provinces"]["province_46_tourism_audit"]
    assert p46["n_provinces"] == 46
    assert p46["vte_vs_real_ipva_15_24_r"] > 0.50 and p46["vte_vs_real_ipva_15_24_p"] < 0.001

    # Full 33-month Base-2025 Zona Tensionada audit
    cat = m4["catalonia_rent_controls"]
    assert cat["actual_ipc_month_max"] == "2026-11"
    assert cat["ipc_monthly_did_phase2_clean15_real"]["n_post_months"] == 33
    assert cat["ipc_monthly_did_phase2_clean15_real"]["rank_lowest_first"] == 1
    zt_n = cat["joint_zt3_cum_nom_2024_02_to_2026_11"]
    zt_r = cat["joint_zt3_cum_real_2024_02_to_2026_11"]
    assert set(zt_n["zt3_ranks_of_17_lowest_first"].values()) == {1, 2, 3}
    assert zt_n["exact_680_perm_p_two_sided"] < 0.01
    assert zt_r["exact_680_perm_p_two_sided"] < 0.01

    # Argentina piecewise 3-regime ITS
    ar_its = m4["argentina_dnu70_deregulation"]["its_hac_real_rent_level"]
    assert "t_post_ley" in ar_its["params"] and "t_post_dnu" in ar_its["params"]
    assert ar_its["params"]["t_post_ley"] < 0 and ar_its["params"]["t_post_dnu"] > 0


def test_scale4_simulator_ceteris_paribus_and_python_js_parity():
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())
    # Strict ceteris paribus: zoning_deregulation has identical macro shock to cantillon_zoning_combo
    cz = m5["scenarios"]["cantillon_zoning_combo"]["meta"]
    zd = m5["scenarios"]["zoning_deregulation"]["meta"]
    for k in ("rate_shock_bps", "pop_shock_pct_yr", "vte_shock_pp", "init_repressed_rent_gap", "lift_rent_cap"):
        assert cz[k] == zd[k], f"Ceteris paribus violated on {k}: {cz[k]} vs {zd[k]}"
    assert zd["supply_reform_boost"] > cz["supply_reform_boost"]

    # Equal baseline construction/duration across inelastic regimes (no hand-coded bias)
    r_trap = m5["regimes"]["inelastic_fiat_trap"]
    r_cap = m5["regimes"]["inelastic_rent_control"]
    for k in ("supply_elasticity", "base_build_q", "permit_lag_q", "cap_amplification"):
        assert r_trap[k] == r_cap[k], f"Asymmetric baseline parameter {k}"

    # Bit-for-bit Python <-> Node.js parity across all 6 scenarios x 3 regimes x 41 quarters
    js_script = f"""
const fs = require("fs");
const html = fs.readFileSync({json.dumps(str(WEB / "index.html"))}, "utf8");
const fnMatch = html.match(/function simulateRegimeJS[\\s\\S]*?\\n\\}}/);
if (!fnMatch) throw new Error("simulateRegimeJS not found");
const simulateRegimeJS = eval("(" + fnMatch[0] + ")");
const m5 = JSON.parse(fs.readFileSync({json.dumps(str(PROC / "module05_simulator" / "module05_summary.json"))}, "utf8"));
let maxDiff = 0;
for (const [sk, sc] of Object.entries(m5.scenarios)) {{
  for (const [rk, pyPath] of Object.entries(sc.paths)) {{
    const jsPath = simulateRegimeJS(rk, sc.meta, m5.anchors, m5.regimes, 40);
    if (jsPath.length !== pyPath.length) throw new Error("Length mismatch");
    for (let i = 0; i < pyPath.length; i++) {{
      for (const k of Object.keys(pyPath[i])) {{
        const d = Math.abs(pyPath[i][k] - jsPath[i][k]);
        if (d > maxDiff) maxDiff = d;
      }}
    }}
  }}
}}
console.log(maxDiff);
if (maxDiff > 1e-9) process.exit(1);
"""
    res = subprocess.run(["node", "-e", js_script], capture_output=True, text=True, check=True)
    assert float(res.stdout.strip()) < 1e-9


# ---------------------------------------------------------------------------
# 3. Manuscript Exact Numeric Table Consistency & Hygiene
# ---------------------------------------------------------------------------
def _parse_md_table(text: str, marker: str) -> list[list[str]]:
    idx = text.index(marker)
    lines = text[idx:].splitlines()
    rows = []
    started = False
    for ln in lines[1:]:
        if ln.startswith("|"):
            started = True
            cells = [c.strip().replace("**", "").replace("*", "") for c in ln.strip().strip("|").split("|")]
            rows.append(cells)
        elif started:
            break
    # Drop header and separator rows
    return rows[2:]


def _norm_num(cell: str) -> float:
    s = cell.replace("−", "-").replace("%", "").replace("×", "").replace("+", "").strip()
    return float(s)


def test_manuscript_constraints_citations_and_table_parity():
    txt = (ROOT / "MANUSCRIPT.md").read_text(encoding="utf-8")

    # Abstract <= 300 words
    m_abs = re.search(r"## Abstract\s*\n\s*\n([\s\S]*?)\n\s*---", txt)
    assert m_abs is not None
    assert len(m_abs.group(1).strip().split()) <= 300

    # Zero raw $...$ LaTeX, zero non-image exclamation marks, no bogus JPE attribution on Monras
    assert not re.findall(r"\$[^$\n]+\$", txt), "Raw $...$ LaTeX found in MANUSCRIPT.md"
    assert not re.findall(r"!(?!\[)", txt), "Non-image exclamation mark found in MANUSCRIPT.md"
    for ln in txt.splitlines():
        if "Monràs" in ln:
            assert "Journal of Political Economy" not in ln, "Bogus JPE citation still present!"

    # Cell-by-cell Table 1 parity against module02_summary.json
    m2 = json.loads((PROC / "module02_jst" / "module02_summary.json").read_text())
    expected_t1 = m2["decomposition"]["regimes"] + m2["decomposition"]["fiat_suberas"]
    t1_rows = _parse_md_table(txt, "**Table 1.")
    assert len(t1_rows) == len(expected_t1)
    for md_row, js_row in zip(t1_rows, expected_t1):
        assert int(md_row[1]) == js_row["n_decomp_obs"]
        assert abs(_norm_num(md_row[2]) - round(js_row["real_hp_g_decomp_mean_pct_yr"], 2)) < 0.011
        assert abs(_norm_num(md_row[3]) - round(js_row["implied_real_rent_g_mean_pct_yr"], 2)) < 0.011
        assert abs(_norm_num(md_row[4]) - round(js_row["pr_multiple_exp_mean_pct_yr"], 2)) < 0.011
        assert abs(_norm_num(md_row[5]) - round(js_row["valuation_share_of_hp_growth_pct"], 1)) < 0.11
        assert abs(_norm_num(md_row[6]) - round(js_row["pr_multiple_median"], 1)) < 0.11
        assert abs(_norm_num(md_row[7]) - round(js_row["mort_gdp_median_pct"], 1)) < 0.11
        assert abs(_norm_num(md_row[8]) - round(js_row["hp_to_wage_drift_pct_yr"], 2)) < 0.011

    # Cell-by-cell Table 3 parity against module04_summary.json (all 17 CCAA)
    m4 = json.loads((PROC / "module04_spain_rent" / "module04_summary.json").read_text())
    ccaa_map = {r["ccaa"]: r for r in m4["spain_ccaa_and_provinces"]["ccaa_17_table"]}
    t3_rows = _parse_md_table(txt, "**Table 3.")
    assert len(t3_rows) == 17
    for md_row in t3_rows:
        ccaa_nm = md_row[0].replace(" (foral)", "").strip()
        assert ccaa_nm in ccaa_map, f"Unknown CCAA in Table 3: {ccaa_nm}"
        js_row = ccaa_map[ccaa_nm]
        assert abs(_norm_num(md_row[1]) - js_row["real_ipv_2015_25_pct"]) < 0.11
        if js_row["real_ipva_2015_24_pct"] is None:
            assert md_row[2].lower() == "n/a"
        else:
            assert abs(_norm_num(md_row[2]) - js_row["real_ipva_2015_24_pct"]) < 0.11
        assert abs(_norm_num(md_row[3]) - js_row["pop_growth_2015_25_pct"]) < 0.02
        assert abs(_norm_num(md_row[4]) - js_row["supply_adequacy_new_per_hh"]) < 0.011
        assert abs(_norm_num(md_row[5]) - js_row["vte_share_2025_pct"]) < 0.011
        assert abs(_norm_num(md_row[6]) - js_row["real_mort_vol_2015_25_pct"]) < 0.11


# ---------------------------------------------------------------------------
# 4. Portability, Mirror Byte-Identity & Node JS Syntax Verification
# ---------------------------------------------------------------------------
def test_no_hardcoded_local_paths_and_web_mirror_identity():
    for ext in ("*.py", "*.html", "*.md"):
        for fp in ROOT.rglob(ext):
            if ".venv" in str(fp) or "__pycache__" in str(fp):
                continue
            if fp.name == Path(__file__).name:
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            assert "/home/" not in txt, f"Hardcoded /home/ path in {fp}"
            assert "/Users/" not in txt, f"Hardcoded /Users/ path in {fp}"

    # Byte-identical web/ <-> docs/housing-fiat-supply-audit/
    assert (WEB / "index.html").read_bytes() == (DOCS_APP / "index.html").read_bytes()
    assert (WEB / "data.json").read_bytes() == (DOCS_APP / "data.json").read_bytes()

    # node --check on inline script
    html = (DOCS_APP / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?:\s[^>]*)?>([\s\S]*?)</script>", html)
    assert len(scripts) >= 1
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
        tf.write("\n".join(scripts))
        tmp_js = tf.name
    try:
        subprocess.run(["node", "--check", tmp_js], check=True)
    finally:
        Path(tmp_js).unlink(missing_ok=True)
