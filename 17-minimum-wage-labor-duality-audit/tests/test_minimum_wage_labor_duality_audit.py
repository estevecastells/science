"""
Comprehensive v2.0 Verification & Reviewer #2 Regression Test Suite for
Investigation #17: Minimum Wages, Labor-Market Duality & Youth Unemployment.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import re
import subprocess
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
WEB = ROOT / "web"
DOCS = ROOT.parent / "docs" / "minimum-wage-labor-duality-audit"


def test_core_artifacts_and_no_hardcoded_local_paths() -> None:
    for rel in [
        "MANUSCRIPT.md",
        "README.md",
        "Minimum_Wage_Labor_Duality_Audit_Preprint.pdf",
        "SHA256SUMS.txt",
        "web/index.html",
        "web/data.json",
        "figures/fig1_oecd_eu_kaitz_epl_duality.png",
        "figures/fig2_spain_smi_61pct_regional_did.png",
        "figures/fig3_spain_reforma_laboral_fijo_discontinuo.png",
        "figures/fig4_spain_hours_and_underemployment_valves.png",
        "figures/fig5_labor_regime_simulator_and_kaitz_curve.png",
        "figures/fig6_four_scale_labor_synthesis.png",
    ]:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 1000, f"Missing or tiny artifact: {rel}"

    for pyf in sorted((ROOT / "scripts").glob("*.py")):
        txt = pyf.read_text(encoding="utf-8")
        assert "/home/" not in txt and "/Users/" not in txt, f"Hardcoded local path in {pyf.name}"
        assert "/tmp/" not in txt, f"Hardcoded /tmp path in {pyf.name}"


def test_manuscript_qa_gates_and_exact_table_parity() -> None:
    md = (ROOT / "MANUSCRIPT.md").read_text(encoding="utf-8")
    m_abs = re.search(r"## Abstract\s+(.*?)\n---", md, re.S)
    assert m_abs is not None
    assert len(m_abs.group(1).split()) <= 300
    assert "$" not in md
    assert "!" not in re.sub(r"!\[[^\]]*\]\([^)]+\)", "", md)
    assert "4.3 Adversarial Peer-Review Changelog" in md

    m2 = json.loads((PROC / "module02_oecd_eu" / "module02_summary.json").read_text())
    m3 = json.loads((PROC / "module03_spain_smi" / "module03_summary.json").read_text())
    m4 = json.loads((PROC / "module04_reforma_laboral" / "module04_summary.json").read_text())
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())

    # Table 1 exact check (36 economies, 4 rule-based archetypes)
    for row in m2["archetype_summary"]:
        assert f"{row['mean_unemp_youth_pct']:.2f}" in md
        assert f"{row['mean_neet_15_29_pct']:.2f}" in md
        assert f"{row['mean_p50_p10_ratio']:.2f}" in md

    # Table 2 exact check (unrounded OLS + WLS)
    assert f"{m3['first_stage_wage_compression']['delta_kaitz_18_24_pp_mechanical']['beta_per_1pp_kaitz']:+.4f}" in md
    assert f"{m3['immediate_did_2018_2019']['emp_chg_18_19_pct']['beta_per_1pp_kaitz']:+.4f}" in md
    assert f"{m3['wls_employment_weighted']['emp_chg_18_19_pct_wls']['beta_per_1pp_kaitz']:+.4f}" in md
    assert f"{m3['wls_employment_weighted']['delta_unemp_youth_18_25_ctrl_uy18_wls']['beta_kaitz_ctrl']:+.4f}" in md
    assert f"{m3['power_audit']['mde_80pct_over_15pp_kaitz_spread_pct']:.2f}" in md

    # Table 3 exact check (negative controls & denominator-normalized rates)
    d19 = m4["decomposition_2019_2025"]
    assert f"{d19['underemp_rate_indef_start_pct']:.2f}" in md
    assert f"{d19['underemp_rate_indef_end_pct']:.2f}" in md
    assert f"{m4['snapshot_2026_ytd']['underemp_rate_indef_pct']:.2f}" in md
    for row in m4["hours_negative_controls"]:
        if row["col"] in {"eff_weekly_hours_private", "eff_weekly_hours_public", "eff_weekly_hours_public_admin", "eff_weekly_hours_manufacturing"}:
            assert f"{row['pct_chg_19_25']:.2f}%" in md

    # Tables 4 & 5 exact check (all 6 scenarios x 4 architectures)
    for sck, sv in m5["scenarios"].items():
        for ak, res in sv["results"].items():
            assert f"{res['composite_welfare_score']:.2f}" in md, f"Missing {sck} {ak} {res['composite_welfare_score']:.2f} in MANUSCRIPT.md"


def test_reviewer2_regression_guards_modules_01_to_05() -> None:
    # R2A C2 / R2B C1: Pure un-spliced OECD 2WFE (G=28, n=648), no MLT Eurostat substitution, lagged n=641, 36-economy Table 1
    m2 = json.loads((PROC / "module02_oecd_eu" / "module02_summary.json").read_text())
    assert m2["n_economies_primary"] == 38
    assert m2["n_archetype_table_economies"] == 36
    assert m2["n_statutory_oecd_mw"] == 28
    assert sorted(m2["vintage_notes"]["excluded_from_4archetype_table"]) == ["CYP", "MLT"]
    tw = m2["twfe_panel_tests"]
    assert tw["twfe_wb_youth_on_oecd_kaitz_2000_2024"]["n_countries"] == 28
    assert tw["twfe_wb_youth_on_oecd_kaitz_2000_2024"]["n_obs"] == 648
    assert tw["twfe_wb_youth_on_oecd_kaitz_lag1_2000_2024"]["n_obs"] == 641
    assert tw["twfe_es_pure_youth_on_oecd_kaitz_2009_2024"]["n_countries"] == 20
    assert tw["twfe_oecd_p50_p10_on_oecd_kaitz_2000_2024"]["beta"] == pytest.approx(-0.0134, abs=1e-4)
    assert tw["twfe_oecd_p50_p10_on_oecd_kaitz_2000_2024"]["p_value_cluster_t"] < 0.0001
    assert "eu_horse_race_temp_share_v4" in m2["cross_sectional_tests_2022_2024"]

    # R2A C3 & R2B C5/M2: Exact 2021 effective SMI 13,370 EUR, unrounded OLS/WLS, 80% MDE power audit
    m3 = json.loads((PROC / "module03_spain_smi" / "module03_summary.json").read_text())
    assert m3["smi_trajectory"]["smi_2021_effective_eur"] == pytest.approx(13370.0, abs=0.01)
    assert m3["power_audit"]["mde_80pct_over_15pp_kaitz_spread_pct"] == pytest.approx(2.23, abs=0.02)
    assert m3["pre_trend_placebo_2014_2018"]["delta_unemp_tot_14_18_pp"]["p_value_perm"] < 0.05
    assert abs(m3["pretrend_adjusted_robustness"]["delta_unemp_tot_18_25_ctrl_2018_unemp"]["beta_kaitz_ctrl"]) < 0.01
    assert m3["wls_employment_weighted"]["emp_cagr_accel_wls"]["beta_per_1pp_kaitz"] < 0.0
    assert m3["wls_employment_weighted"]["delta_unemp_youth_18_25_ctrl_uy18_wls"]["beta_kaitz_ctrl"] > 0.3

    # R2A C4/M3 & R2B C2: In-sample sector negative controls, falling indefinite underemployment rate, 5-spec ITS grid
    m4 = json.loads((PROC / "module04_reforma_laboral" / "module04_summary.json").read_text())
    nc = {r["col"]: r for r in m4["hours_negative_controls"]}
    assert nc["eff_weekly_hours_public"]["pct_chg_19_25"] < nc["eff_weekly_hours_private"]["pct_chg_19_25"]
    assert nc["eff_weekly_hours_public_admin"]["pct_chg_19_25"] < nc["eff_weekly_hours_private"]["pct_chg_19_25"]
    assert nc["eff_weekly_hours_manufacturing"]["pct_chg_19_25"] < nc["eff_weekly_hours_private"]["pct_chg_19_25"]
    assert m4["decomposition_2019_2025"]["underemp_rate_indef_end_pct"] < m4["decomposition_2019_2025"]["underemp_rate_indef_start_pct"]
    assert m4["snapshot_2026_ytd"]["underemp_rate_indef_pct"] < m4["decomposition_2019_2025"]["underemp_rate_indef_end_pct"]
    assert m4["decomposition_2019_2025"]["tot_temp_sust_pct_chg"] > 25.0
    assert m4["ccaa_public_vs_private_2025"]["n_ccaa_public_exceeds_private"] == 17
    for spec_k, spec_v in m4["its_robustness_grid"]["prv_temp_pct"].items():
        assert spec_v["post_level_shift"] < -5.0 and spec_v["p_value_hac_t"] < 0.0001

    # R2A M4 & R2B C4: Softplus floors (no hard clamp ties), OECD EPL, exact 2/2/2 three-way multi-winner split
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())
    winners = [sv["winner_composite"] for sv in m5["scenarios"].values()]
    assert winners.count("single_contract_flexicurity") == 2
    assert winners.count("nordic_high_cba_sectoral") == 2
    assert winners.count("flexible_low_floor") == 2
    # Youth-weighted expected P10 pay: High-MW Rigid Dual no longer beats Single-Contract under 30% regional gap!
    comp_res = m5["scenarios"]["competitive_regional_crunch"]["results"]
    assert comp_res["single_contract_flexicurity"]["expected_p10_index"] > comp_res["high_mw_rigid_dual"]["expected_p10_index"]
    # Pillar weight sensitivity CSV exists
    w_csv = pd.read_csv(PROC / "module05_simulator" / "simulator_pillar_weight_sensitivity.csv")
    assert len(w_csv) == 24


def test_web_atlas_mirror_1000pt_fuzz_parity_and_dom_smoke() -> None:
    # Byte-for-byte mirror check
    assert (WEB / "index.html").read_bytes() == (DOCS / "index.html").read_bytes()
    assert (WEB / "data.json").read_bytes() == (DOCS / "data.json").read_bytes()

    # Strict JSON check
    raw = (WEB / "data.json").read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    data = json.loads(raw)

    # Load Python simulator for 1,000-point random fuzz comparison
    spec = importlib.util.spec_from_file_location("m5_mod", ROOT / "scripts" / "05_labor_regime_duality_simulator.py")
    assert spec is not None and spec.loader is not None
    m5_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m5_mod)

    anchors = data["module05"]["anchors"]
    archs = data["module05"]["architectures"]
    rng = random.Random(20261230)
    cases = []
    for sc in data["module05"]["scenarios"].values():
        for ak in archs:
            cases.append([ak, sc["meta"]])
    for _ in range(1000):
        ak = rng.choice(list(archs.keys()))
        cases.append([ak, {
            "monopsony_markdown_pct": rng.uniform(0, 26),
            "regional_prod_gap_pct": rng.uniform(0, 35),
            "demand_shock_pct": rng.uniform(-10, 10),
            "hours_margin_flex": rng.uniform(0, 1),
            "almp_matching_eff": rng.uniform(0.2, 1.4),
            "price_pass_through": rng.uniform(0, 0.9),
        }])
    py_out = [m5_mod.simulate_labor_regime(ak, p, anchors) for ak, p in cases]

    node_code = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[1], "utf8");
const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const m = html.match(/<script>([\s\S]*?)<\/script>/);
if (!m) throw new Error("No script tag");
const fn = new Function(m[1] + "; return { simulateLaborRegime, renderAtlas };")();

let maxDiff = 0, checks = 0;
for (let i = 0; i < payload.cases.length; i++) {
  const [ak, p] = payload.cases[i];
  const jsRes = fn.simulateLaborRegime(ak, p, data.module05.anchors, data.module05.architectures);
  const pyRes = payload.pyOut[i];
  for (const [k, v] of Object.entries(pyRes)) {
    const diff = Math.abs(v - jsRes[k]);
    if (diff > maxDiff) maxDiff = diff;
    if (diff > 0) throw new Error(`Parity mismatch idx=${i} ${ak} ${k}: py=${v} js=${jsRes[k]}`);
    checks++;
  }
}

const els = {};
const sliderDefaults = { "s-mono": "10", "s-reg": "15", "s-dem": "0", "s-hrs": "0.50", "s-almp": "0.80", "s-pass": "0.35" };
function makeEl(id) {
  return {
    id, value: sliderDefaults[id] || "0", innerHTML: "", textContent: "", className: "", dataset: {},
    classList: { add() {}, remove() {} },
    addEventListener() {},
    appendChild() {},
    querySelectorAll() { return []; }
  };
}
global.document = {
  getElementById(id) { if (!els[id]) els[id] = makeEl(id); return els[id]; },
  querySelectorAll() { return []; },
  createElement(tag) { return makeEl(tag); }
};
fn.renderAtlas(data);
for (const [id, el] of Object.entries(els)) {
  const s = String(el.innerHTML || "") + " " + String(el.textContent || "");
  if (s.includes("undefined") || s.includes("NaN")) {
    throw new Error(`Rendered element ${id} contains undefined/NaN: ${s.slice(0, 180)}`);
  }
}
console.log(`OK checks=${checks} maxDiff=${maxDiff} renderedIds=${Object.keys(els).length}`);
"""
    res = subprocess.run(
        ["node", "-e", node_code, str(WEB / "index.html"), str(WEB / "data.json")],
        input=json.dumps({"cases": cases, "pyOut": py_out}),
        text=True, capture_output=True, check=True,
    )
    assert "OK checks=" in res.stdout and "maxDiff=0" in res.stdout


def test_sha256_manifest_integrity() -> None:
    manifest = ROOT / "SHA256SUMS.txt"
    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 45
    for ln in lines:
        digest, rel = ln.split(None, 1)
        assert "__pycache__" not in rel and ".pytest_cache" not in rel and not rel.endswith(".pyc")
        p = ROOT / rel
        assert p.exists(), f"Checksum entry missing on disk: {rel}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == digest, f"SHA-256 mismatch for {rel}"
