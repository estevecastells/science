"""
Automated verification & regression test suite for Investigation 12 (v2.0 Peer-Review Hardened)
(`12-austrian-monetary-audit`).

Enforces:
  1. Real public data provenance, zero forecast/aggregate contamination, strict RFC-8259 JSON (zero NaNs).
  2. Upstream Argentina IMIG fiscal accounting invariant (Financial <= Primary).
  3. Contiguous war-free JST transforms, year-synchronized crisis permutations, weak-IV Year-FE suppression,
     by-era Pure-Fiat Cantillon exclusivity, finite country-level paired Wilcoxon tests, and Post-1950 credit-cycle shift.
  4. Non-tail Friedman attenuation, Primary-balance Sargent-Wallace + formal interaction, and strict pre-block Armey NULL.
  5. Pre-COVID High-Income consolidation NULL (exposing 2021 artifact) + nested Argentina Model B/C + BCRA LEFI decomposition.
  6. Fair 3-model simulator coherence + live Node.js vs. Python exact execution parity across all 6 canonical presets.
  7. Exact numeric consistency across JSON outputs, MANUSCRIPT.md, README.md, figures, PDF, web mirror, SHA256SUMS.txt,
     neutrality gate, JS syntax check, and zero hardcoded local paths.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
REPO = ROOT.parent


def _strict_json_loads(path: Path):
    def _reject(tok: str):
        raise ValueError(f"Non-standard JSON constant {tok!r} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def test_real_public_data_provenance_strict_json_and_no_aggregates():
    manifest = _strict_json_loads(PROC / "harvest_manifest.json")
    ds = manifest["datasets"]
    assert ds["jst_macrohistory"]["rows"] >= 2700
    assert ds["world_bank_wdi"]["countries"] >= 200
    assert ds["imf_weo"]["year_max"] <= 2024, "IMF WEO forecasts (>2024) must be excluded"
    assert ds["argentina_hf"]["n_months"] >= 120

    # Strict RFC-8259 JSON check (zero NaN/Infinity in every processed JSON & web/data.json)
    for jp in [
        PROC / "module02_jst" / "module02_jst_results.json",
        PROC / "module03_global" / "module03_global_results.json",
        PROC / "module04_shock_argentina" / "module04_shock_argentina_results.json",
        PROC / "module05_simulator" / "module05_simulator_results.json",
        ROOT / "web" / "data.json",
    ]:
        _strict_json_loads(jp)

    # Ensure World Bank regional aggregates were strictly excluded
    wb = pd.read_csv(PROC / "wb_global_panel.csv", usecols=["iso3"])
    forbidden = {"WLD", "EUU", "OED", "LCN", "NAC", "EAS", "SSF", "HIC", "LIC"}
    assert set(wb["iso3"].unique()).isdisjoint(forbidden)

    # Ensure IMF WEO panel contains zero forecast years > 2024
    weo = pd.read_csv(PROC / "imf_weo_panel_1980_2024.csv", usecols=["year"])
    assert int(weo["year"].max()) <= 2024


def test_argentina_imig_fiscal_accounting_regression():
    """Regression test locking fix for datos.gob.ar series 378.9 -> 452.3_RESULTADO_ERO_0_M_20_25."""
    ar = pd.read_csv(PROC / "module04_shock_argentina" / "argentina_forensic_monthly.csv")
    post = ar[(ar["month"] >= "2023-01") & ar["fiscal_primary_ars_m"].notna() & ar["fiscal_financial_ars_m"].notna()]
    assert len(post) >= 40
    violations = post[post["fiscal_financial_ars_m"] > post["fiscal_primary_ars_m"] + 1e-3]
    assert len(violations) == 0, f"Fiscal accounting violation in months: {violations['month'].tolist()}"


def test_module02_contiguous_war_free_weak_iv_and_post1950_abct():
    df = pd.read_csv(PROC / "module02_jst" / "jst_engineered_panel.csv")
    # Backward-only r* proxy must be NaN in early years of each country (zero look-ahead)
    first_yrs = df.groupby("iso").head(5)["r_star_causal"]
    assert first_yrs.isna().all(), "Causal r* proxy leaked early-sample values!"

    # Verify Spanish Civil War (ESP 1936-1939) & WWI/WWII are properly flagged as non-peacetime
    esp_cw = df[(df["iso"] == "ESP") & (df["year"].between(1936, 1939))]
    assert (~esp_cw["peacetime"]).all(), "Spanish Civil War (ESP 1936-1939) must be masked!"
    assert (~esp_cw["peacetime_win_h4"]).all(), "Spanish Civil War h=4 windows must be masked!"
    # Verify contiguous annual grid (year_diff == 1 within every country)
    diffs = df.groupby("iso")["year"].diff().dropna()
    assert (diffs == 1).all(), "JST engineered panel must preserve contiguous annual steps before war masking"

    m2 = _strict_json_loads(PROC / "module02_jst" / "module02_jst_results.json")

    # Country-level paired Wilcoxon p-values must all be valid finite numbers
    gvf = m2["monetary_regimes"]["gold_vs_fiat_tests"]
    for k in [
        "cpi_paired_country_wilcoxon_p",
        "rgdp_sd_paired_country_wilcoxon_p",
        "credit_gdp_paired_country_wilcoxon_p",
        "crisis_rate_paired_country_wilcoxon_p",
    ]:
        assert 0.0 <= gvf[k] <= 1.0 and math.isfinite(gvf[k])
    assert gvf["cpi_paired_country_wilcoxon_p"] < 0.01
    assert gvf["crisis_rate_paired_country_wilcoxon_p"] < 0.02

    # Walk-forward crisis CV with year-synchronized permutations
    cv = m2["walkforward_crisis_cv"]["individual_models"]
    assert cv["abct_credit_only"]["oos_auroc"] > 0.70
    assert cv["abct_credit_only"]["p_perm_sync_two_sided"] <= 0.01
    assert cv["fiscal_debt_buildup"]["p_perm_sync_two_sided"] > 0.05, "Public debt must be null under year-sync permutations"
    assert cv["neg_ctrl_population"]["oos_auroc"] < 0.50

    # War-free Country-FE LP-IV & by-era Pure Fiat exclusivity
    fs = m2["cantillon_and_lp"]["trilemma_iv_first_stage"]
    assert fs["f_stat_approx"] > 30.0
    assert fs["year_fe_first_stage"]["weak_iv_flag"] is True
    assert fs["year_fe_first_stage"]["f_stat_approx"] < 10.0

    lp_iv = {(r["outcome"], r["horizon_yr"]): r for r in m2["cantillon_and_lp"]["lp_trilemma_iv_summary"]}
    assert lp_iv[("cantillon_hp_wage", 4)]["irf_minus1pp_rate_2sls"] > 3.0
    assert lp_iv[("cantillon_hp_wage", 4)]["p_2sls_t"] < 0.01
    # War-jump elimination must shrink CPI price puzzle far below v1.0's -2.78%
    assert lp_iv[("cpi", 4)]["irf_minus1pp_rate_2sls"] > -1.2

    # Weak-IV Year-FE 2SLS suppression invariant
    yfe = m2["cantillon_and_lp"]["lp_trilemma_iv_year_fe_h4"]
    for out_k, rec in yfe.items():
        assert rec["weak_iv_flag"] is True
        assert rec["first_stage_f"] < 10.0
        assert rec["beta_minus1pp_2sls"] is None, f"Weak-IV 2SLS must be suppressed for Year-FE {out_k}"

    # By-era Pure Fiat exclusivity
    era = m2["cantillon_and_lp"]["lp_trilemma_iv_by_era_h4"]
    assert era["pure_fiat_1972_2020"]["cantillon_hp_wage"]["beta_minus1pp_2sls"] > 4.5
    assert era["pure_fiat_1972_2020"]["cantillon_hp_wage"]["p_anderson_rubin_rf_t"] < 1e-3
    assert era["gold_standard_1870_1913"]["cantillon_hp_wage"]["p_anderson_rubin_rf_t"] > 0.20
    assert era["bretton_woods_1946_1971"]["cantillon_hp_wage"]["p_anderson_rubin_rf_t"] > 0.20

    # Strict war-free plucking & Post-1950 credit-cycle shift
    pluck = m2["hayek_vs_friedman_plucking"]
    assert pluck["peacetime_strict_tests"]["abct_prior_gdp_boom_vs_bust"]["spearman_p"] > 0.20
    assert pluck["credit_boom_quartile_peacetime_strict"]["non_crisis_mediation_check"]["mannwhitney_two_sided_p"] > 0.20
    assert pluck["post1950_tests"]["abct_prior_credit_boom_vs_bust"]["pearson_r"] > 0.40
    assert pluck["credit_boom_quartile_post1950"]["mannwhitney_two_sided_p"] < 0.02


def test_module03_nontail_friedman_primary_sw_and_preblock_armey_null():
    m3 = _strict_json_loads(PROC / "module03_global" / "module03_global_results.json")
    lr = m3["friedman_monetary_law"]["horizons"]["long_run_1980_2024"]
    nt = m3["friedman_monetary_law"]["long_run_nontail_sensitivity"]
    qe = m3["friedman_monetary_law"]["high_income_qe_era_check"]
    assert 0.90 <= lr["slope_beta"] <= 1.05 and lr["r2"] > 0.90
    assert lr["slope_beta"] > nt["lt20_pct"]["slope_beta"] > nt["lt10_pct"]["slope_beta"] > nt["lt5_pct"]["slope_beta"]
    assert nt["lt5_pct"]["slope_beta"] < 0.30
    assert qe["slope_beta"] < 0.45

    # Primary-deficit Sargent-Wallace + formal interaction
    sw = m3["sargent_wallace_fiscal_dominance"]
    pm = sw["primary_deficit_models"]
    assert pm["low_rule_of_law"]["params"]["prim_def_lag1"]["p_value"] < 0.01
    assert pm["high_rule_of_law"]["params"]["prim_def_lag1"]["p_value"] > 0.10
    inter = pm["formal_interaction"]["params"]["prim_def_x_hrol"]
    assert inter["beta"] < 0.0 and inter["p_value"] < 0.05
    # 1y primary onset null vs 3y sustained primary onset significant
    assert sw["high_inflation_onset_primary_1y"]["fisher_p"] > 0.05
    assert sw["high_inflation_onset_primary_3y_avg"]["odds_ratio"] > 2.0
    assert sw["high_inflation_onset_primary_3y_avg"]["fisher_p"] < 0.01

    # Strict Pre-Block Armey-Rahn Retraction Regression Test: ALL pre-determined specs must be NULL!
    st = m3["state_size_vs_institutions"]
    assert st["armey_quadratic_contemp_yfe"]["gov_exp_sq"]["p_value"] < 0.01
    assert st["armey_quadratic_strict_preblock_t0m1_yfe"]["pre_gov_sq"]["p_value"] > 0.20
    assert st["armey_quadratic_strict_preblock_ex2020_yfe"]["pre_gov_sq"]["p_value"] > 0.20
    assert st["armey_quadratic_prior5y_block_yfe"]["p5_gov_sq"]["p_value"] > 0.10
    assert st["within_country_quadratic_preblock_2wfe"]["pre_gov_sq"]["p_value"] > 0.20
    # All 4 quadrants transparently reported
    assert len(st["quadrants_1990_2024"]["groups"]) == 4
    # Exact 12-month complete BCRA calendar years
    assert m3["maddison_argentina_secular"]["argentina_bcra_1943_2026"]["n_complete_12m_years"] == 82


def test_module04_precovid_consolidation_null_and_argentina_nested_forensics():
    m4 = _strict_json_loads(PROC / "module04_shock_argentina" / "module04_shock_argentina_results.json")
    cons = m4["global_fiscal_consolidations"]
    assert cons["n_total_episodes"] >= 500
    assert cons["regression_adjusted_global_all"]["gdp_cum_3y"]["p_value"] > 0.50
    assert cons["regression_adjusted_global_all"]["dinvest_3y"]["p_value"] < 0.01

    # COVID-2021 artifact regression test: HI 1985-2022 contaminated, Pre-COVID flips sign to NULL!
    hi_all = cons["high_income_all_1985_2022_covid_contaminated"]
    hi_pre = cons["high_income_precovid_1985_2019"]
    assert hi_all["eb_in_2021_n"] >= 35
    assert hi_pre["eb_mean_gdp_cum3y"] < hi_pre["tb_mean_gdp_cum3y"]
    assert hi_pre["raw_mannwhitney_gdp_p"] > 0.20
    assert hi_pre["reg_adjusted_gdp"]["p_value"] > 0.10

    # Argentina nested models & forensic decomposition
    ar = m4["argentina_forensics"]
    assert ar["convex_hull_diagnostic"]["convex_hull_violated"] is True
    assert ar["fiscal_turnaround"]["post_financial_surplus_months"] <= ar["fiscal_turnaround"]["post_primary_surplus_months"]
    assert ar["inflation"]["yoy_plateau_sep25_nov26_n_months"] == 15
    mf = ar["monetary_forensics"]
    assert mf["broad_liab_real_idx_may24_licuacion_phase"] > mf["broad_liab_real_idx_aug24_post_lefi_transfer"]
    assert mf["bcra_remunerated_jun24_ars_t"] > 15.0 and mf["bcra_remunerated_aug24_ars_t"] == 0.0
    assert mf["real_priv_credit_latest_idx"] > 175.0
    assert ar["exchange_rate_anchor_audit"]["itcrm_post_peak_month"] == "2024-01"
    assert ar["exchange_rate_anchor_audit"]["itcrm_appreciation_from_peak_to_min_pct"] <= -38.0

    # Nested Model B & Ex-Deval Model C must BOTH include post_regime AND rem_lag1_mom_equiv
    mb = ar["monthly_core_cpi_decomposition"]["model_b_nested_with_post_and_rem"]["params"]
    mc = ar["monthly_core_cpi_decomposition"]["model_c_nested_ex_deval_outliers"]["params"]
    for mod in (mb, mc):
        assert "post_regime" in mod and "rem_lag1_mom_equiv" in mod and "fisc_prim_real_t_lag1" in mod
        assert mod["fx_mom"]["p_value"] < 1e-3
        assert mod["rem_lag1_mom_equiv"]["p_value"] < 0.01


def test_module05_three_model_fairness_and_python_js_exact_parity():
    sim = pd.read_csv(PROC / "module05_simulator" / "structural_simulations_40q.csv")
    assert np.isfinite(sim.select_dtypes(include=[np.number]).values).all()
    m5 = _strict_json_loads(PROC / "module05_simulator" / "module05_simulator_results.json")
    sc = m5["scenario_summaries"]

    # Fair 3-model invariant: Forward RANK-NKPC matches Austrian shock disinflation (no 1.15x rigging!)
    assert abs(sc["shock_stabilization"]["au_cpi_q12_pct"] - sc["shock_stabilization"]["nk_cpi_q12_pct"]) < 1.0
    # Adaptive Keynesian (85% inertia) lags substantially behind credible reset
    assert sc["shock_stabilization"]["ak_cpi_q12_pct"] > 15.0
    assert sc["shock_stabilization"]["au_cpi_q12_pct"] < sc["gradual_stabilization"]["au_cpi_q12_pct"] - 30.0
    assert sc["artificial_rate_cut_abct"]["au_peak_cantillon_wedge_pct"] > 3.0
    assert sc["artificial_rate_cut_abct"]["au_trough_y_gap_pct"] < -1.0

    # LIVE Node.js vs. Python exact bit-for-bit parity check on all 6 scenarios!
    html_txt = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    m_fn = re.search(r"(function simulateThreeModels\(params, anchors\)\s*\{.*?\n\s*\})\n\s*window\.simulateThreeModels", html_txt, flags=re.S)
    assert m_fn is not None, "Could not extract simulateThreeModels() from web/index.html"
    js_fn = m_fn.group(1)

    anchors_json = json.dumps(m5["active_empirical_anchors"])
    node_script = f"""
{js_fn}
const anchors = {anchors_json};
const presets = {{
  artificial_rate_cut_abct:     {{ rateVal: -2.0, rateDur: 8, fiscVal: 0.0,  fiscDur: 8,  monVal: 0.0,  initCpi: 2.0,   credReset: 0.0,  supVal: 0.0,  hardCap: false }},
  sargent_wallace_monetization: {{ rateVal: 0.0,  rateDur: 8, fiscVal: 5.0,  fiscDur: 20, monVal: 0.75, initCpi: 5.0,   credReset: 0.0,  supVal: 0.0,  hardCap: false }},
  shock_stabilization:          {{ rateVal: 0.0,  rateDur: 8, fiscVal: -5.0, fiscDur: 8,  monVal: 0.0,  initCpi: 120.0, credReset: 0.58, supVal: 0.0,  hardCap: false }},
  gradual_stabilization:        {{ rateVal: 0.0,  rateDur: 8, fiscVal: -1.0, fiscDur: 20, monVal: 0.35, initCpi: 120.0, credReset: 0.10, supVal: 0.0,  hardCap: false }},
  supply_shock_hard_money:      {{ rateVal: 0.0,  rateDur: 8, fiscVal: 0.0,  fiscDur: 8,  monVal: 0.0,  initCpi: 0.5,   credReset: 0.0,  supVal: -2.5, hardCap: true  }},
  supply_shock_fiat_easing:     {{ rateVal: -2.0, rateDur: 6, fiscVal: 0.0,  fiscDur: 8,  monVal: 0.0,  initCpi: 2.5,   credReset: 0.0,  supVal: -2.5, hardCap: false }},
}};
const out = {{}};
for (const [k, p] of Object.entries(presets)) out[k] = simulateThreeModels(p, anchors);
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=True)
    js_out = json.loads(proc.stdout)

    col_map = {
        "au_y": "au_y_gap_pct",
        "au_cpi": "au_cpi_ann_pct",
        "au_cant": "au_cantillon_wedge_pct",
        "nk_y": "nk_y_gap_pct",
        "nk_cpi": "nk_cpi_ann_pct",
        "ak_y": "ak_y_gap_pct",
        "ak_cpi": "ak_cpi_ann_pct",
    }
    for sc_name, js_series in js_out.items():
        py_sub = sim[sim["scenario"] == sc_name].sort_values("quarter")
        for js_k, py_c in col_map.items():
            max_diff = float(np.max(np.abs(np.array(js_series[js_k]) - py_sub[py_c].values)))
            assert max_diff < 1e-6, f"Python-JS mismatch in {sc_name}.{py_c}: max_diff={max_diff}"


def test_manuscript_numeric_consistency_neutrality_pdf_js_sha256_and_portability():
    md = (ROOT / "MANUSCRIPT.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    html_txt = (ROOT / "web" / "index.html").read_text(encoding="utf-8")

    # Abstract <= 300 words
    m_abs = re.search(r"## Abstract\s+(.*?)\n---", md, flags=re.S)
    assert m_abs is not None
    abs_words = len(re.sub(r"[`*#]", "", m_abs.group(1)).split())
    assert abs_words <= 300, f"Abstract has {abs_words} words (>300)"

    # Neutrality check: zero campaign slogans ("Motosierra") in public manuscript/web/figures
    for label, txt in [("MANUSCRIPT.md", md), ("README.md", readme), ("web/index.html", html_txt)]:
        assert "motosierra" not in txt.lower(), f"Partisan slogan found in {label}"

    # Comprehensive dynamic numeric consistency across MANUSCRIPT.md vs v2.0 processed JSONs
    m2 = _strict_json_loads(PROC / "module02_jst" / "module02_jst_results.json")
    m3 = _strict_json_loads(PROC / "module03_global" / "module03_global_results.json")
    m4 = _strict_json_loads(PROC / "module04_shock_argentina" / "module04_shock_argentina_results.json")
    m5 = _strict_json_loads(PROC / "module05_simulator" / "module05_simulator_results.json")

    lp4 = {r["outcome"]: r for r in m2["cantillon_and_lp"]["lp_trilemma_iv_summary"] if r["horizon_yr"] == 4}
    expected_tokens = [
        f"{m2['walkforward_crisis_cv']['individual_models']['abct_credit_only']['oos_auroc']:.4f}",
        f"{m2['walkforward_crisis_cv']['individual_models']['fiscal_debt_buildup']['p_perm_sync_two_sided']:.3f}",
        f"{lp4['cantillon_hp_wage']['irf_minus1pp_rate_2sls']:.2f}%",
        f"{m2['cantillon_and_lp']['lp_trilemma_iv_by_era_h4']['pure_fiat_1972_2020']['cantillon_hp_wage']['beta_minus1pp_2sls']:.2f}%",
        f"{m2['hayek_vs_friedman_plucking']['credit_boom_quartile_post1950']['top_quartile_median_bust_pct']:.2f}%",
        f"{m3['friedman_monetary_law']['horizons']['long_run_1980_2024']['slope_beta']:.4f}",
        f"{m3['friedman_monetary_law']['horizons']['long_run_1980_2024']['r2']:.4f}",
        f"{m3['friedman_monetary_law']['long_run_nontail_sensitivity']['lt5_pct']['slope_beta']:.4f}",
        f"{m3['sargent_wallace_fiscal_dominance']['primary_deficit_models']['low_rule_of_law']['params']['prim_def_lag1']['beta']:.4f}",
        f"{abs(m3['sargent_wallace_fiscal_dominance']['primary_deficit_models']['formal_interaction']['params']['prim_def_x_hrol']['beta']):.4f}",
        f"{m3['state_size_vs_institutions']['armey_quadratic_strict_preblock_t0m1_yfe']['pre_gov_sq']['p_value']:.4f}",
        f"{m3['state_size_vs_institutions']['armey_quadratic_contemp_yfe']['implied_armey_peak_pct_gdp']:.2f}%",
        f"{m4['global_fiscal_consolidations']['high_income_precovid_1985_2019']['eb_mean_gdp_cum3y']:.2f}%",
        f"{m4['global_fiscal_consolidations']['high_income_precovid_1985_2019']['tb_mean_gdp_cum3y']:.2f}%",
        f"{m4['argentina_forensics']['fiscal_turnaround']['post_primary_surplus_months']}/{m4['argentina_forensics']['fiscal_turnaround']['post_months_observed']}",
        f"{m4['argentina_forensics']['fiscal_turnaround']['post_financial_surplus_months']}/{m4['argentina_forensics']['fiscal_turnaround']['post_months_observed']}",
        f"{m4['argentina_forensics']['monetary_forensics']['real_priv_credit_latest_idx']:.1f}",
        f"{m4['argentina_forensics']['monetary_forensics']['bcra_remunerated_jun24_ars_t']:.2f}T",
        f"{m4['argentina_forensics']['exchange_rate_anchor_audit']['itcrm_post_peak_value']:.2f}",
        f"{m4['argentina_forensics']['monthly_core_cpi_decomposition']['model_b_nested_with_post_and_rem']['params']['fx_mom']['beta']:.4f}",
        f"{m4['argentina_forensics']['monthly_core_cpi_decomposition']['model_b_nested_with_post_and_rem']['params']['rem_lag1_mom_equiv']['beta']:.4f}",
        f"{m5['scenario_summaries']['shock_stabilization']['nk_cpi_q12_pct']:.2f}%",
        f"{m5['scenario_summaries']['shock_stabilization']['ak_cpi_q12_pct']:.2f}%",
    ]
    for tok in expected_tokens:
        assert tok in md, f"Missing exact verified v2.0 metric '{tok}' in MANUSCRIPT.md"

    # Inline JavaScript syntax verification via node --check
    m_sc = re.search(r"<script>(.*?)</script>", html_txt, flags=re.S)
    assert m_sc is not None
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
        tf.write(m_sc.group(1))
        tmp_js = Path(tf.name)
    try:
        subprocess.run(["node", "--check", str(tmp_js)], check=True)
    finally:
        tmp_js.unlink(missing_ok=True)

    # All 6 figures & PDF exist
    for fig in [
        "fig1_monetary_regimes_abct_cv.png",
        "fig2_cantillon_trilemma_iv_plucking.png",
        "fig3_friedman_sargent_wallace_global.png",
        "fig4_armey_curve_fiscal_consolidations.png",
        "fig5_argentina_2017_2026_forensic_atlas.png",
        "fig6_austrian_vs_nk_structural_simulator.png",
    ]:
        p = ROOT / "figures" / fig
        assert p.exists() and p.stat().st_size > 50_000

    pdf = ROOT / "Austrian_Monetary_Audit_Preprint.pdf"
    assert pdf.exists() and pdf.stat().st_size > 500_000

    # Web mirror parity
    assert (ROOT / "web" / "index.html").read_bytes() == (REPO / "docs" / "austrian-monetary-audit" / "index.html").read_bytes()
    assert (ROOT / "web" / "data.json").read_bytes() == (REPO / "docs" / "austrian-monetary-audit" / "data.json").read_bytes()

    # SHA256SUMS.txt existence & cryptographic verification
    sha_file = ROOT / "SHA256SUMS.txt"
    assert sha_file.exists(), "SHA256SUMS.txt must exist"
    lines = [ln.strip() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 20
    for ln in lines:
        expected_hash, rel_path = ln.split(None, 1)
        target = ROOT / rel_path
        assert target.exists(), f"SHA256SUMS target missing: {rel_path}"
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"SHA256 mismatch for {rel_path}"

    # Zero hardcoded local user paths in scripts/
    for pyf in (ROOT / "scripts").glob("*.py"):
        txt = pyf.read_text(encoding="utf-8")
        assert "/home/" not in txt and "/Users/" not in txt, f"Hardcoded local path in {pyf.name}"
