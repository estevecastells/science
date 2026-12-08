"""Automated verification & regression test suite for Investigation 07
(`07-cellgemma-stress-test`: v2.1 Mechanistic Circuit & Wet-Lab Ground-Truth Audit
of CellGemma-E4B in native unquantized bfloat16).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
CURATED = ROOT / "data" / "curated"
FIGURES = ROOT / "figures"
WEB_APP = REPO_ROOT / "docs" / "cellgemma-audit"


def test_curated_tables_and_run_counts() -> None:
    summary = json.loads((CURATED / "audit_summary.json").read_text(encoding="utf-8"))
    all_df = pd.read_csv(CURATED / "all_324_bf16_runs.csv")
    exp1 = pd.read_csv(CURATED / "exp1_name_vs_smiles_swap.csv")
    exp1b = pd.read_csv(CURATED / "exp1b_butane_hallucination.csv")
    exp1c = pd.read_csv(CURATED / "exp1c_greedy_verify.csv")
    exp2 = pd.read_csv(CURATED / "exp2_enantiomer_stereochemistry.csv")
    exp3 = pd.read_csv(CURATED / "exp3_dose_response_summary.csv")
    exp4 = pd.read_csv(CURATED / "exp4_pbmc_multilin_cytokines.csv")
    exp5 = pd.read_csv(CURATED / "exp5_bf16_vs_q6k_parity.csv")

    assert summary["runtime"]["dtype"] == "bfloat16"
    assert summary["runtime"]["quantization"] == "none_native_bf16"
    assert len(all_df) == 324
    assert all_df["run_id"].nunique() == 324
    assert (all_df["n_valid_degs"] > 10).all(), "Every BF16 run should emit valid signed DEGs"
    assert (all_df["l2_residual_norm"] > 0.0).all()

    assert len(exp1) == 40
    assert exp1["smiles_class"].nunique() == 8
    assert len(exp1b) == 10
    assert len(exp1c) == 10
    assert len(exp2) == 9
    assert len(exp3) == 12
    assert len(exp4) == 32
    assert exp4["lineage"].nunique() == 4
    assert exp4["cytokine"].nunique() == 8
    assert len(exp5) >= 16


def test_exp1_sdi_identity_and_bounds() -> None:
    exp1 = pd.read_csv(CURATED / "exp1_name_vs_smiles_swap.csv")
    for col in ("cos_rep", "cos_blind", "cos_swap_to_smiles", "cos_swap_to_name", "cos_cross_floor"):
        assert np.isfinite(exp1[col]).all()
        assert ((exp1[col] >= -1.01) & (exp1[col] <= 1.01)).all()
    diff = np.abs((exp1["cos_swap_to_smiles"] - exp1["cos_swap_to_name"]) - exp1["sdi"])
    assert (diff < 1e-3).all(), "SDI must equal cos_swap_to_smiles - cos_swap_to_name"


def test_enantiomer_smiles_antipode_inversion() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    mod = importlib.import_module("01_build_experiment_suite")
    s = "O=C(O)COCCN1CCN([C@H](c2ccccc2)c2ccc(Cl)cc2)CC1"
    inv = mod.invert_smiles_stereochemistry(s)
    assert "[C@@H]" in inv and "[C@H]" not in inv
    assert mod.invert_smiles_stereochemistry(inv) == s


def test_v2_curated_tables_and_jsonl_counts() -> None:
    wetlab_lines = [
        json.loads(ln)
        for ln in (CURATED / "wetlab_bf16_results.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    eos_lines = [
        json.loads(ln)
        for ln in (CURATED / "natural_eos_bf16_results.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(wetlab_lines) == 308
    assert len({r["run_id"] for r in wetlab_lines}) == 308
    assert len(eos_lines) == 173
    assert len({r["run_id"] for r in eos_lines}) == 173

    expected_csv_rows = {
        "exp6a_layer_patching_42.csv": 42,
        "exp6a_span_knockouts.csv": 8,
        "exp6b_global_56heads.csv": 56,
        "exp6b_head_causal_patching.csv": 16,
        "exp6c_chirality_42layer.csv": 9,
        "exp6d_dose_probe_42layer.csv": 42,
        "exp6d_stage1_dose_shift.csv": 12,
        "exp6e_pbmc_igkc_autopsy.csv": 12,
        "exp6f_stage2_truncation_audit.csv": 10,
        "exp7a_adamson_ood_single.csv": 36,
        "exp7b_adamson_ood_upr_factorial.csv": 7,
        "exp7c_crispri_kg_vs_symbol_swap.csv": 12,
        "exp8a_norman_singles.csv": 33,
        "exp8a_norman_epistasis.csv": 30,
        "exp8b_crispra_kg_vs_symbol_swap.csv": 12,
        "exp9_sciplex3_dose_gt.csv": 96,
        "exp9_sciplex3_per_drug_slopes.csv": 24,
        "exp10_natural_eos_2048.csv": 22,
        "exp10a_adamson36_untrunc_2048.csv": 36,
        "exp10b_norman30_additive_untrunc_2048.csv": 30,
        "exp10c_sciplex96_untrunc_2048.csv": 96,
        "exp10c_sciplex24_slopes_2048.csv": 24,
    }
    for fname, n_rows in expected_csv_rows.items():
        df = pd.read_csv(CURATED / fname)
        assert len(df) == n_rows, f"Expected {n_rows} rows in {fname}, got {len(df)}"


def test_v2_mech_interp_l29_bottleneck_and_stage2_truncation_regression() -> None:
    v2 = json.loads((CURATED / "v2_frontier_summary.json").read_text(encoding="utf-8"))
    assert v2["schema_version"] == "07-cellgemma-frontier-v2.1"
    assert v2["total_bf16_runs_v1_plus_v2"] == 805
    assert v2["v2_wetlab_runs"] == 308
    assert v2["v2_natural_eos_runs"] == 173

    e6 = v2["exp6_summary"]
    assert e6["n_layers"] == 42
    assert e6["global_layers"] == [5, 11, 17, 23, 29, 35, 41]
    assert e6["l29_attn_patch_mean"] > 0.50
    assert e6["local35_max_attn_patch"] < 0.05
    assert e6["l29_vs_local_max_ratio"] > 100.0
    assert e6["knockout_summary"]["median_retain_ko_name_all7"] > 0.95
    assert e6["knockout_summary"]["median_retain_ko_smiles_all7"] < 0.80
    assert e6["wilcoxon_ko_smiles_vs_name_p"] < 0.05
    assert e6["dose_probe_max_r2_layer"] == 23
    assert e6["dose_probe_max_r2_target"] > 0.65
    assert e6["igkc_tcell_tnf_stripped_rank"] == 1
    assert e6["stage2_decoders_sign_flip_at_40_40"] == 4
    assert e6["stage2_decoders_sign_flip_at_bn_mean"] == 0

    # Regression check on Stage-2 BatchNorm1d truncation sign-inversion table
    e6f = pd.read_csv(CURATED / "exp6f_stage2_truncation_audit.csv")
    k562_trunc = e6f[(e6f["decoder"] == "k562") & (e6f["mode"] == "trunc_40_40")].iloc[0]
    assert int(k562_trunc["up_sign_flips_of_7"]) == 7
    assert float(k562_trunc["up_rank0"]) < 0.0
    bn_rows = e6f[e6f["mode"] == "natural_bn_mean"]
    assert len(bn_rows) == 5
    assert (bn_rows["up_sign_flips_of_7"] == 0).all()
    assert (bn_rows["dn_sign_flips_of_7"] == 0).all()


def test_v2_wetlab_ood_epistasis_kg_and_sciplex_invariants() -> None:
    v2 = json.loads((CURATED / "v2_frontier_summary.json").read_text(encoding="utf-8"))

    # Exp 7: 100% OOD Adamson 2016
    e7 = v2["exp7_summary"]
    assert "100% ZERO-LEAKAGE OUT-OF-DISTRIBUTION" in e7["leakage_status"]
    assert e7["exp7a_n_genes"] == 36
    assert e7["exp7a_s1_sign_acc_strong26_median"] > 0.80
    assert e7["exp7a_dir_acc_top20_wilcoxon_p"] < 0.01
    assert e7["exp7c_cos_symonly_median"] < 0.35 < e7["exp7c_cos_rep_median"]

    # Exp 8: In-Distribution Norman 2019 epistasis double-counting & CRISPRa KG causality
    e8 = v2["exp8_summary"]
    assert "IN-DISTRIBUTION" in e8["leakage_status"]
    assert e8["pairs_n"] == 30
    assert e8["pairs_all_s1_align_main_add_median"] > 0.85
    assert e8["pairs_all_s1_align_epistasis_median"] < 0.45
    assert e8["pairs_all_wilcoxon_main_vs_epi_align_p"] < 1e-4
    assert e8["exp8b_kg_wins_count"] == 11
    assert e8["exp8b_wilcoxon_kg_vs_symbol_p"] < 0.01

    # Exp 9 & 10: SciPlex 3 vs strictly OOD LODO Ridge + 2,048-token <eos> controls
    e9 = v2["exp9_summary"]
    assert e9["n_conditions"] == 96
    assert e9["n_drugs"] == 24
    assert e9["all96_pearson_ridge_median_ci"][0] > e9["all96_pearson_cg_median_ci"][0] + 0.30
    assert e9["all96_wilcoxon_cg_vs_ridge_p"] < 1e-10

    e10 = v2["exp10_natural_eos_summary"]
    assert e10["n_runs"] == 22
    sciplex_eos = [r for r in e10["rows"] if r["suite"] == "exp9_sciplex3_dose_gt"]
    assert len(sciplex_eos) == 6
    assert all(r["baseline_pearson_r"] > r["untrunc_pearson_r"] for r in sciplex_eos)
    hspa5 = next(r for r in e10["rows"] if r["run_id"] == "e7a_adamson_kd_hspa5")
    assert hspa5["untrunc_pearson_r"] > 0.45


def test_v21_paper_shield_head_patching_full_eos_and_preprint() -> None:
    v2 = json.loads((CURATED / "v2_frontier_summary.json").read_text(encoding="utf-8"))
    ps = v2["v21_paper_shield"]
    assert ps["total_natural_eos_runs"] == 173
    assert ps["total_bf16_runs_all_phases"] == 805

    # Single-head causal patching (L29 & L35)
    raw_hp = json.loads((CURATED / "head_patching_l29_l35.json").read_text(encoding="utf-8"))
    assert raw_hp["n_pairs_done"] == 8
    hp = ps["exp6b_head_patching"]
    assert hp["n_pairs"] == 8
    assert hp["attn_vs_denoise_spearman_rho"] > 0.75
    assert hp["attn_vs_denoise_spearman_p"] < 1e-3
    assert hp["l29_h2"]["denoise_mean"] > 0.12
    assert hp["l29_h6"]["denoise_mean"] > 0.12
    assert hp["l29_h6"]["source_attn"] > 0.45
    assert hp["joint_summary"]["L29_all8_denoise_mean"] > 0.60
    assert hp["l29_superadditivity_ratio"] > 1.5

    hp_csv = pd.read_csv(CURATED / "exp6b_head_causal_patching.csv")
    assert len(hp_csv) == 16
    assert {"source_attn", "mean_global_attn", "denoise_mean", "noise_mean"}.issubset(hp_csv.columns)

    # Full 100% untruncated sweeps: Adamson 36/36, Norman 30/30, SciPlex 96/96
    e10a = ps["exp10a_adamson36_full_2048"]
    assert e10a["n_genes"] == 36
    assert e10a["strong26_dir_acc_top20_2048_median"] > 0.80
    assert e10a["strong26_dir_acc_top20_wilcoxon_p"] < 0.05
    assert e10a["self_kd_hits_2048"] >= 15
    assert e10a["weak10_pred_l2_2048_median"] > 3.5 * e10a["weak10_real_l2_median"]

    e10b = ps["exp10b_norman30_additive_full_2048"]
    assert e10b["n_pairs"] == 30
    assert e10b["all30_2048_beats_real_add_count"] == 0
    assert e10b["all30_wilcoxon_2048_vs_real_add_p"] < 1e-6
    assert e10b["all30_s1_align_main_add_2048_median_ci"][0] > 0.85
    assert e10b["all30_s1_align_epistasis_2048_median_ci"][0] < 0.45

    e10c = ps["exp10c_sciplex96_full_2048"]
    assert e10c["n_conditions"] == 96
    assert e10c["all96_ridge_beats_cg2048_count"] == 96
    assert e10c["strong10uM_ridge_beats_cg2048_count"] == 12
    assert e10c["all96_wilcoxon_ridge_vs_cg2048_p"] < 1e-12
    assert e10c["slope24_spearman_ridge_p"] < 0.01

    # Preprint & citation artifacts QA (bioRxiv <= 300-word Abstract + valid multi-page PDF)
    cff = ROOT / "CITATION.cff"
    assert cff.exists() and "cff-version:" in cff.read_text(encoding="utf-8")

    md = (ROOT / "MANUSCRIPT.md").read_text(encoding="utf-8")
    m_abs = re.search(r"## Abstract\s+(.*?)\n---", md, flags=re.S)
    assert m_abs is not None, "MANUSCRIPT.md must contain a structured Abstract"
    abs_words = len(re.sub(r"[`*#]", "", m_abs.group(1)).split())
    assert 150 <= abs_words <= 300, f"bioRxiv Abstract must be <= 300 words, got {abs_words}"

    pdf_path = ROOT / "CellGemma_E4B_Mechanistic_WetLab_Audit_Preprint.pdf"
    assert pdf_path.exists() and pdf_path.stat().st_size > 1_000_000
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    assert 15 <= len(reader.pages) <= 22


def test_figures_web_bundle_and_checksums_present() -> None:
    expected_figs = [
        "fig1_name_vs_smiles_swap_attribution.png",
        "fig2_enantiomer_stereochemistry_audit.png",
        "fig3_dose_response_monotonicity.png",
        "fig4_multilin_pbmc_and_quant_parity.png",
        "fig5_mech_interp_42layer_circuit.png",
        "fig6_adamson_ood_and_kg_causality.png",
        "fig7_norman_epistasis_and_crispra_kg.png",
        "fig8_sciplex3_real_dose_vs_ridge.png",
        "fig9_head_patching_and_full_eos_2048.png",
    ]
    for fn in expected_figs:
        p = FIGURES / fn
        assert p.exists() and p.stat().st_size > 50_000, f"Missing or tiny figure: {fn}"

    assert (WEB_APP / "index.html").exists()
    assert (WEB_APP / "data" / "audit_data.json").exists()
    assert (ROOT / "web" / "index.html").exists()
    assert (WEB_APP / "index.html").read_text(encoding="utf-8") == (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    sums_path = ROOT / "data" / "SHA256SUMS.txt"
    assert sums_path.exists()

    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_hash, rel = line.split(None, 1)
        target = ROOT / "data" / rel.strip()
        assert target.exists(), f"Checksummed file missing: {target}"
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual == expected_hash, f"SHA-256 mismatch for {rel}: {actual} != {expected_hash}"
        checked += 1
    assert checked >= 42

    # Ensure web bundle matches both v1.0 curated summary and v2.1 frontier summary
    web_j = json.loads((WEB_APP / "data" / "audit_data.json").read_text(encoding="utf-8"))
    cur_j = json.loads((CURATED / "audit_summary.json").read_text(encoding="utf-8"))
    v2_j = json.loads((CURATED / "v2_frontier_summary.json").read_text(encoding="utf-8"))
    assert web_j["n_total_runs"] == cur_j["n_total_runs"] == 324
    assert web_j["exp1_summary"]["sdi_median_ci"] == cur_j["exp1_summary"]["sdi_median_ci"]
    assert "v2_frontier" in web_j
    v2_web = web_j["v2_frontier"]
    assert v2_web["summary"] == v2_j
    assert len(v2_web["exp6a_layers"]) == 42
    assert len(v2_web["exp6b_heads"]) == 56
    assert len(v2_web["exp6b_head_patch"]) == 16
    assert len(v2_web["exp7a_rows"]) == 36
    assert len(v2_web["exp8a_pairs"]) == 30
    assert len(v2_web["exp9_rows"]) == 96
    assert len(v2_web["exp10_eos"]) == 22
    assert len(v2_web["exp10a_adamson36"]) == 36
    assert len(v2_web["exp10b_norman30"]) == 30
    assert len(v2_web["exp10c_sciplex96"]) == 96
