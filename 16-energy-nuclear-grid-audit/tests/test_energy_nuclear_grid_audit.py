"""
Comprehensive v2.0 Verification & Reviewer #2 Regression Test Suite for
Investigation #16: Nuclear Baseload, Intermittent Renewables & Industrial Grid Costs.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
WEB = ROOT / "web"
DOCS = ROOT.parent / "docs" / "energy-nuclear-grid-audit"


def test_core_artifacts_and_no_hardcoded_home_paths() -> None:
    for rel in [
        "MANUSCRIPT.md",
        "README.md",
        "Energy_Nuclear_Grid_Audit_Preprint.pdf",
        "SHA256SUMS.txt",
        "web/index.html",
        "web/data.json",
        "figures/fig1_europe_carbon_and_price_decomposition.png",
        "figures/fig2_germany_france_nordic_experiment.png",
        "figures/fig3_deindustrialization_confound_audit.png",
        "figures/fig4_spain_ree_duck_curve_and_almaraz.png",
        "figures/fig5_lfscoe_full_system_simulator.png",
        "figures/fig6_four_scale_energy_synthesis.png",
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
    assert "4.3 Independent Adversarial Peer-Review Changelog" in md

    # Exact parity checks against processed JSON outputs
    m2 = json.loads((PROC / "module02_europe" / "module02_summary.json").read_text())
    m3 = json.loads((PROC / "module03_germany_france" / "module03_summary.json").read_text())
    m4 = json.loads((PROC / "module04_spain_ree" / "module04_summary.json").read_text())
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())

    # Table 1 exact check
    for row in m2["archetype_summary"]:
        assert f"{row['mean_co2_g_kwh']:.2f}" in md
        assert f"{row['mean_hh_itax_eur_mwh']:.2f}" in md
    # Table 2 exact check (Germany, France, Sweden, Spain)
    sc9 = {r["iso3"]: r for r in m3["scorecard_9countries"]}
    for iso in ["DEU", "FRA", "SWE", "ESP"]:
        assert f"{sc9[iso]['elec_ind_lrg_xvat_2024']:.2f}" in md
        assert f"{sc9[iso]['co2_2024_g']:.2f}" in md
    # Table 3 exact check
    for row in m4["nuclear_closure_counterfactual"]:
        assert f"{row['annual_system_cost_bn_eur']:.2f}" in md
    # Table 4 & 5 exact check
    for sck, sv in m5["scenarios"].items():
        for ak, res in sv["results"].items():
            assert f"{res['lfscoe_total_eur_mwh']:.2f}" in md, f"Missing {sck} {ak} {res['lfscoe_total_eur_mwh']:.2f} in MANUSCRIPT.md"


def test_reviewer2_regression_guards_modules_01_to_05() -> None:
    # R2A C3: Ireland (1/4 EI sectors) MUST be NaN in ind_energy_intensive_avg; Norway MUST be retained in Test 3
    eu = pd.read_csv(PROC / "module02_europe" / "europe_32country_grid_scorecard_2023_2024.csv").set_index("iso3")
    assert len(eu) == 32
    assert pd.isna(eu.loc["IRL", "ind_energy_intensive_avg_chg1924_pct"])
    assert pd.notna(eu.loc["NOR", "ind_energy_intensive_avg_chg1924_pct"])

    # R2B M1: Geothermal included in Firm Low-Carbon (Iceland >95% firm LC) + >=10 TWh sensitivity exported
    assert eu.loc["ISL", "firm_low_carbon_share_elec"] > 95.0
    m2 = json.loads((PROC / "module02_europe" / "module02_summary.json").read_text())
    assert m2["global_major_grids_benchmark"]["sensitivity_ge_10twh_firm_ge_50"] == 16
    assert m2["global_major_grids_benchmark"]["sensitivity_ge_10twh_n_below_100"] == 17

    # R2A/R2B M1 & C2: Module 03 BesAR large industry + exact France 2022 outage (+14.94 TWh, 70.56%->62.92%)
    m3 = json.loads((PROC / "module03_germany_france" / "module03_summary.json").read_text())
    fr = m3["dual_confound_audit"]["france_2022_corrosion_outage"]
    assert fr["fra_net_imports_2022_twh"] == pytest.approx(14.94, abs=0.01)
    assert fr["fra_nuclear_share_2019_pct"] == pytest.approx(70.56, abs=0.01)
    assert fr["fra_nuclear_share_2022_pct"] == pytest.approx(62.92, abs=0.01)
    assert m3["pre_gas_shock_did_2010_2019"]["large_industry_besar_2010_2019_xvat"]["did_eur_mwh"] == pytest.approx(4.55, abs=0.01)

    # R2A/R2B C4 & M2: Module 04 exact 8,784 leap-year hours, Thermal solar > 4 TWh, seasonal capture < 41 EUR, post-blackout CCGT > +45%
    m4 = json.loads((PROC / "module04_spain_ree" / "module04_summary.json").read_text())
    h4 = m4["hourly_2024_duck_curve"]
    assert h4["n_hours_2024"] == 8784
    assert h4["spring_2025_min_hour"] == 15
    assert h4["solar_capture_price_2024_eur_mwh"] < 41.0
    assert m4["spain_mix_shift"]["solar_thermal_2024_twh"] > 4.0
    assert m4["april_28_2025_blackout_operacion_reforzada"]["ccgt_may_oct_yoy_pct"] > 45.0

    # R2A/R2B C1 & C5: Module 05 genuine multi-winner symmetry + C1 curve matching 95% architecture exactly!
    m5 = json.loads((PROC / "module05_simulator" / "module05_summary.json").read_text())
    assert len(m5["architectures"]) == 5
    # Cheap Gas -> 70% VRE+Gas beats EVERY architecture including existing LTO!
    cg = m5["scenarios"]["cheap_gas_low_carbon_price"]["results"]
    assert cg["vre_plus_gas_backup"]["lfscoe_total_eur_mwh"] < cg["lto_noak_nuclear_vre_hybrid"]["lfscoe_total_eur_mwh"]
    # 2035 BESS Breakthrough + Nuclear Overrun -> 95% VRE+LDES beats Greenfield NOAK & FOAK by >2x!
    bb = m5["scenarios"]["bess_breakthrough_nuc_overrun"]["results"]
    assert bb["vre_plus_bess_95pct"]["lfscoe_total_eur_mwh"] < bb["greenfield_noak_nuclear_vre"]["lfscoe_total_eur_mwh"]
    assert bb["foak_new_nuclear_heavy"]["lfscoe_total_eur_mwh"] > 2.0 * bb["vre_plus_bess_95pct"]["lfscoe_total_eur_mwh"]
    # Unified C1 curve at 95% matches vre_plus_bess_95pct EXACTLY!
    c95 = [r for r in m5["vre_penetration_curve"] if r["vre_share_pct"] == 95][0]
    b95 = m5["scenarios"]["empirical_baseline"]["results"]["vre_plus_bess_95pct"]
    assert c95["lfscoe_total_eur_mwh"] == b95["lfscoe_total_eur_mwh"]
    assert c95["standalone_lcoe_eur_mwh"] == b95["standalone_lcoe_eur_mwh"]


def test_web_atlas_mirror_js_parity_and_zero_schema_errors() -> None:
    # Byte-for-byte mirror check
    assert (WEB / "index.html").read_bytes() == (DOCS / "index.html").read_bytes()
    assert (WEB / "data.json").read_bytes() == (DOCS / "data.json").read_bytes()

    # Exact strict JSON check (no NaN/Infinity)
    raw = (WEB / "data.json").read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw

    # Node bit-for-bit Python<->JS parity + synthetic DOM smoke execution (catches any broken JSON schema keys!)
    node_code = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[1], "utf8");
const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const m = html.match(/<script>([\s\S]*?)<\/script>/);
if (!m) throw new Error("No script tag");
const fn = new Function(m[1] + "; return { simulateGridArchitecture, vreCurveParams, roundPy, renderAtlas };")();

// 1. Bit-for-bit parity across all 6 scenarios x 5 architectures + 9 curve points + edge grid
let maxDiff = 0, checks = 0;
for (const [sck, sv] of Object.entries(data.module05.scenarios)) {
  for (const [ak, pyRes] of Object.entries(sv.results)) {
    const jsRes = fn.simulateGridArchitecture(ak, sv.meta, data.module05.anchors, data.module05.architectures);
    for (const [k, v] of Object.entries(pyRes)) {
      const diff = Math.abs(v - jsRes[k]);
      if (diff > maxDiff) maxDiff = diff;
      if (diff > 1e-9) throw new Error(`Parity mismatch ${sck} ${ak} ${k}: py=${v} js=${jsRes[k]}`);
      checks++;
    }
  }
}
for (const row of data.module05.vre_curve) {
  const v = row.vre_share_pct / 100.0;
  const cp = fn.vreCurveParams(v);
  const tmp = {
    vre_share: v, nuclear_share: 0.0, lto_share: 0.0, gas_share: fn.roundPy(1.0 - v, 4),
    bess_hours_storage: fn.roundPy(cp.bess_hrs, 4), ldes_hours_storage: fn.roundPy(cp.ldes_hrs, 4),
    overbuild_factor: fn.roundPy(cp.overbuild, 4), nuc_capex_mult: 1.0, build_years: 3.0,
    grid_upgrade_mult: fn.roundPy(cp.grid_mult, 4), uses_empirical_lto: false
  };
  const jsRes = fn.simulateGridArchitecture("_tmp", data.module05.scenarios.empirical_baseline.meta, data.module05.anchors, data.module05.architectures, tmp);
  for (const k of ["standalone_lcoe_eur_mwh", "lfscoe_total_eur_mwh", "co2_intensity_g_kwh"]) {
    const diff = Math.abs(row[k] - jsRes[k]);
    if (diff > maxDiff) maxDiff = diff;
    if (diff > 1e-9) throw new Error(`Curve parity mismatch ${row.vre_share_pct} ${k}`);
    checks++;
  }
}

// 2. Execute renderAtlas() against a lightweight DOM mock to guarantee ZERO undefined/TypeError schema bugs!
const els = {};
function makeEl(id) {
  return {
    id, value: "40", innerHTML: "", textContent: "", className: "", dataset: {},
    classList: { add() {}, remove() {} },
    addEventListener() {},
    appendChild() {},
    querySelectorAll() { return []; }
  };
}
const sliderDefaults = { "s-gas": "40", "s-ets": "70", "s-bess": "220", "s-vre": "1050", "s-nuc": "5200", "s-wacc": "6.5", "s-grid": "18" };
global.document = {
  getElementById(id) {
    if (!els[id]) { els[id] = makeEl(id); if (sliderDefaults[id]) els[id].value = sliderDefaults[id]; }
    return els[id];
  },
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
    out = subprocess.check_output(["node", "-e", node_code, str(WEB / "index.html"), str(WEB / "data.json")], text=True)
    assert "OK checks=" in out and "maxDiff=0" in out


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
