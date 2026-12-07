"""Automated verification & regression test suite for Investigation 07
(`07-cellgemma-stress-test`: Native BF16 Adversarial & Pharmacological Audit of CellGemma-E4B).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib

    mod = importlib.import_module("01_build_experiment_suite")
    s = "O=C(O)COCCN1CCN([C@H](c2ccccc2)c2ccc(Cl)cc2)CC1"
    inv = mod.invert_smiles_stereochemistry(s)
    assert "[C@@H]" in inv and "[C@H]" not in inv
    assert mod.invert_smiles_stereochemistry(inv) == s


def test_figures_web_bundle_and_checksums_present() -> None:
    expected_figs = [
        "fig1_name_vs_smiles_swap_attribution.png",
        "fig2_enantiomer_stereochemistry_audit.png",
        "fig3_dose_response_monotonicity.png",
        "fig4_multilin_pbmc_and_quant_parity.png",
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

    import hashlib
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
    assert checked >= 12

    # Ensure web bundle matches curated audit summary
    web_j = json.loads((WEB_APP / "data" / "audit_data.json").read_text(encoding="utf-8"))
    cur_j = json.loads((CURATED / "audit_summary.json").read_text(encoding="utf-8"))
    assert web_j["n_total_runs"] == cur_j["n_total_runs"] == 324
    assert web_j["exp1_summary"]["sdi_median_ci"] == cur_j["exp1_summary"]["sdi_median_ci"]
