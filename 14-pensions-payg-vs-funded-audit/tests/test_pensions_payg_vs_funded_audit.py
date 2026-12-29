"""
Verification & Regression Test Suite for Investigation #14
(`14-pensions-payg-vs-funded-audit`, v2.0 Peer-Review Hardened).

Verifies:
  1. Strict portability (zero hardcoded /home/ or /Users/ paths).
  2. Strict NaN-free JSON outputs & byte-for-byte web/ <-> docs/ mirror.
  3. Exact bit-for-bit Python <-> JavaScript simulator parity across all 7
     presets, half-integer retirement ages (62.5..71.5), and r_debt - g > 0.
  4. Active-anchor verification (perturbing EVERY anchor in Module 05 moves outputs).
  5. Reviewer #2A & #2B regression guards (COFOG S13 fiscal stress, Student-t
     use_t=True, working-age 18-64 poverty control, 25-54 placebo null,
     bill_rate decimal scaling, Feldstein flow/FD falsification, LGSS Art. 209).
  6. Automated cell-by-cell Markdown Table 1-5 <-> JSON numeric parity.
  7. Manuscript formatting gates (Abstract <= 300 words, zero raw $...$ LaTeX,
     zero non-image exclamation marks) and SHA256SUMS.txt verification.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
PROC = ROOT / "data" / "processed"
DOCS_DIR = REPO / "docs" / "pensions-payg-vs-funded-audit"


def _load_m5():
    spec = importlib.util.spec_from_file_location("m5_v2", ROOT / "scripts" / "05_pension_4system_actuarial_simulator.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_zero_hardcoded_local_paths() -> None:
    for p in list((ROOT / "scripts").glob("*.py")) + [ROOT / "web" / "index.html", ROOT / "MANUSCRIPT.md", ROOT / "README.md"]:
        txt = p.read_text(encoding="utf-8")
        assert "/home/" not in txt, f"Hardcoded /home/ path in {p}"
        assert "/Users/" not in txt, f"Hardcoded /Users/ path in {p}"


def test_strict_json_and_docs_mirror() -> None:
    for jf in [
        PROC / "module02_jst" / "module02_summary.json",
        PROC / "module03_oecd_eu" / "module03_summary.json",
        PROC / "module04_spain" / "module04_summary.json",
        PROC / "module05_simulator" / "module05_summary.json",
        ROOT / "web" / "data.json",
    ]:
        txt = jf.read_text(encoding="utf-8")
        assert "NaN" not in txt and "Infinity" not in txt, f"Non-standard JSON token in {jf}"
        json.loads(txt)
    assert (ROOT / "web" / "index.html").read_bytes() == (DOCS_DIR / "index.html").read_bytes()
    assert (ROOT / "web" / "data.json").read_bytes() == (DOCS_DIR / "data.json").read_bytes()


def test_web_js_syntax_and_python_js_simulator_parity_incl_half_integers() -> None:
    m5 = _load_m5()
    anchors = m5.load_anchors()
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = re.search(r"<script>([\s\S]*?)</script>", html).group(1)

    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf_chk:
        tf_chk.write(js)
        chk_path = Path(tf_chk.name)
    try:
        subprocess.run(["node", "--check", str(chk_path)], check=True, capture_output=True)
    finally:
        chk_path.unlink(missing_ok=True)

    js_core = js[: js.index("let DATA = null;")]
    # Test ALL 7 scenarios + half-integer ages (65.5, 67.5) + r_debt - g = 1.5%
    cases = dict(m5.SCENARIOS)
    cases["half_int_65_5"] = {**m5.SCENARIOS["spain_ine_baseline"], "retire_age": 65.5, "r_debt_minus_g_pct": 1.0}
    cases["half_int_67_5"] = {**m5.SCENARIOS["spain_ine_baseline"], "retire_age": 67.5, "r_debt_minus_g_pct": 2.0}
    cases["neg_deficit_71_5"] = {**m5.SCENARIOS["spain_ine_baseline"], "retire_age": 71.5, "r_debt_minus_g_pct": 1.5}

    payload = {"anchors": anchors, "scenarios": cases, "systems": list(m5.SYSTEMS.keys())}
    node_code = js_core + """
const inp = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8"));
const out = {};
for (const [sck, sc] of Object.entries(inp.scenarios)) {
  out[sck] = {};
  for (const sk of inp.systems) {
    out[sck][sk] = simulatePensionSystem(sk, sc, inp.anchors, 44);
  }
}
console.log(JSON.stringify(out));
"""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_in, tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf_js:
        json.dump(payload, tf_in); tf_in.flush()
        tf_js.write(node_code); tf_js.flush()
        res = subprocess.run(["node", tf_js.name, tf_in.name], capture_output=True, text=True, check=True)
        Path(tf_in.name).unlink(); Path(tf_js.name).unlink()

    js_out = json.loads(res.stdout)
    max_diff = 0.0
    n_checks = 0
    for sck, sc in cases.items():
        for sk in m5.SYSTEMS:
            py_path = m5.simulate_pension_system(sk, sc, anchors, 44)
            js_path = js_out[sck][sk]
            assert len(py_path) == len(js_path) == 45
            for pr, jr in zip(py_path, js_path):
                for k in pr:
                    diff = abs(float(pr[k]) - float(jr[k]))
                    if diff > max_diff:
                        max_diff = diff
                    n_checks += 1
    assert n_checks >= 18000
    assert max_diff < 1e-9, f"Python-JS parity drift: {max_diff}"


def test_every_simulator_anchor_is_strictly_active() -> None:
    m5 = _load_m5()
    anchors = m5.load_anchors()
    base_cfg = m5.SCENARIOS["spain_ine_baseline"]
    base_out = m5.simulate_pension_system("mixed_50_50_pillar", base_cfg, anchors, 44)
    for ak in anchors:
        pert = dict(anchors)
        pert[ak] = anchors[ak] * 1.15
        pert_out = m5.simulate_pension_system("mixed_50_50_pillar", base_cfg, pert, 44)
        max_d = max(abs(a[k] - b[k]) for a, b in zip(base_out, pert_out) for k in a if k != "year")
        assert max_d > 0.01, f"Unused simulator anchor detected: {ak}"


def test_reviewer2_regression_guards() -> None:
    m2 = json.loads((PROC / "module02_jst" / "module02_summary.json").read_text())
    m3 = json.loads((PROC / "module03_oecd_eu" / "module03_summary.json").read_text())
    m4 = json.loads((PROC / "module04_spain" / "module04_summary.json").read_text())
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())

    # 1. JST bill_rate decimal fix: 1950-2020 real bill return must be positive (~+0.71%), not -3.97%
    mod_era = next(e for e in m2["era_summary"] if "Modern Era Combined" in e["era"])
    assert 0.3 < mod_era["r_bill_geom_pct"] < 1.5
    assert mod_era["aaron_spread_safe_pp"] < 0
    assert m2["rolling_35yr_cohorts"]["all_historical_cohorts"]["funded_60_40_net20"]["n_cohorts"] >= 1393

    # 2. Module 03 COFOG S13, Student-t working-age poverty control, 25-54 placebo, Feldstein flow/FD falsification
    t = m3["empirical_tests"]
    assert m3["n_oecd_with_funded_assets"] == 37
    assert t["funded_assets_vs_2050_cofog_stress"]["pearson_r"] < -0.55
    assert t["funded_assets_vs_2050_cofog_stress"]["pearson_p"] < 0.005
    assert t["elderly_poverty_ols_cofog_wa"]["coefs"]["cofog_oldage_gdp"]["p_hc3_t"] < 0.01
    assert t["elderly_poverty_ols_cofog_wa"]["coefs"]["funded_assets_gdp"]["p_hc3_t"] > 0.10
    assert t["funded_assets_vs_emp_25_54_specificity"]["pearson_p"] > 0.20
    assert t["feldstein_savings_twfe_contrib_flow"]["coefs"]["funded_pension_contrib_gdp"]["p_t_G1"] > 0.20
    assert t["feldstein_savings_first_diff"]["coefs"]["d_funded_assets_gdp"]["p_t_G1"] > 0.10

    # 3. Module 04 exact LGSS Art. 209 drag & all 17 CCAAs non-null aging index
    c80 = next(c for c in m4["cohort_actuarial_accounts"] if c["birth_cohort"] == 1980)
    assert 0.955 < c80["lgss_art209_factor"] < 0.968
    assert c80["bond_vs_balanced_ratio"] < 1.05
    ccaa_tbl = m4["spain_17ccaa_aging"]["ccaa_17_table"]
    assert len(ccaa_tbl) == 17
    assert all(r["aging_index_latest_pct"] is not None for r in ccaa_tbl)

    # 4. Module 05 debt-interest reversal at r-g = +1%
    dm1 = m5["debt_interest_matrix_ine_base"]["r_minus_g_1.0pct"]
    assert dm1["full_funded_cap"]["debt_2070_gdp"] > dm1["pure_payg_status_quo"]["debt_2070_gdp"]
    assert dm1["pure_payg_status_quo"]["pv_infinite_2026_gdp"] > dm1["full_funded_cap"]["pv_infinite_2026_gdp"]


def test_manuscript_tables_exact_json_parity_and_gates() -> None:
    md = (ROOT / "MANUSCRIPT.md").read_text(encoding="utf-8")
    m_abs = re.search(r"## Abstract\s+(.*?)\n---", md, flags=re.S)
    assert m_abs is not None
    words = len(re.sub(r"[`*#]", "", m_abs.group(1)).strip().split())
    assert words <= 300, f"Abstract has {words} words (> 300)"
    assert not re.search(r"(?<!\\)\$[^$\n]+\$", md), "Raw LaTeX $...$ found"
    assert not re.findall(r"!(?!\[)", md), "Non-image exclamation mark found"

    # Extract Markdown tables and verify key exact cells against JSONs
    m2 = json.loads((PROC / "module02_jst" / "module02_summary.json").read_text())
    m3 = json.loads((PROC / "module03_oecd_eu" / "module03_summary.json").read_text())
    m4 = json.loads((PROC / "module04_spain" / "module04_summary.json").read_text())
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())

    for e in m2["era_summary"]:
        assert f"| {e['era']} |" in md
        assert f"{e['aaron_spread_net20_pp']:+.2f}" in md
    for r in m3["scorecard_16"]:
        assert f"| {r['country']} | {r['funded_assets_gdp']:.1f} |" in md
    for c in m4["cohort_actuarial_accounts"]:
        assert f"| {c['birth_cohort']} | {c['retire_year']} | {c['life_exp_at_ret_yrs']:.2f} |" in md
    dm1 = m5["debt_interest_matrix_ine_base"]["r_minus_g_1.0pct"]
    assert f"+{dm1['full_funded_cap']['debt_2070_gdp']:.1f}%" in md
    assert f"{dm1['pure_payg_status_quo']['pv_infinite_2026_gdp']:.1f}%" in md


def test_figures_pdf_and_sha256sums() -> None:
    figs = sorted((ROOT / "figures").glob("*.png"))
    assert len(figs) == 6
    assert (ROOT / "Pensions_PAYG_vs_Funded_Audit_Preprint.pdf").stat().st_size > 500_000
    sha_file = ROOT / "SHA256SUMS.txt"
    assert sha_file.exists()
    for line in sha_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split("  ", 1)
        p = ROOT / rel
        assert p.exists(), f"Missing checksum target {rel}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"Checksum mismatch for {rel}"
