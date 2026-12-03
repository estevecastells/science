"""Unit tests for the CellGemma Stage-1 prompt builder and Stage-2 pure-NumPy ExpressionDecoder."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cellgemma_engine as cg


def test_prompt_builder_contract():
    genes = ["ACTB", "GAPDH", "MYC", "FKBP5"]
    ctrl = np.array([1.0, 3.0, 0.0, 2.0], dtype=np.float32)
    baseline = np.array([1.2, 2.8, 0.5, 2.1], dtype=np.float32)
    pert = cg.format_drug_perturbation("TestDrug", "CCO", 0.5)
    prompt = cg.build_prompt(pert, genes, ctrl, baseline)

    assert prompt.startswith(cg.PREAMBLE)
    assert "Drug name: TestDrug\nDrug SMILES: CCO\nConcentration: 0.5 uM" in prompt
    # Zero-expression gene MYC excluded from Source, included in Mean Global prediction
    assert "Source: GAPDH FKBP5 ACTB\n\n" in prompt
    assert "Mean Global prediction: GAPDH FKBP5 ACTB MYC\nTarget: " in prompt


def test_parse_residual_tokens_dedup_and_filter():
    g2i = {"H1-0": 0, "CALR": 1, "MDM2": 2, "FKBP5": 3}
    raw = "+H1-0 -MDM2 +CALR +H1-0 -UNKNOWN nonsense -FKBP5"
    up, down, interleaved, stats = cg.parse_residual_tokens(raw, g2i)
    assert up == ["H1-0", "CALR"]
    assert down == ["MDM2", "FKBP5"]
    assert stats["duplicates"] == 1
    assert stats["unknown_genes"] == 1
    assert stats["malformed"] == 1
    assert stats["valid_signed"] == 4
    assert [sym for sym, _, _ in interleaved] == ["+H1-0", "-MDM2", "+CALR", "-FKBP5"]


def test_numpy_decoder_non_negative_bound():
    # Synthetic decoder weights producing large negative raw MLP output -> must stay >= -ctrl
    weights = {
        "bn0.running_mean": np.zeros(13, dtype=np.float32),
        "bn0.running_var": np.ones(13, dtype=np.float32),
        "bn0.weight": np.ones(13, dtype=np.float32),
        "bn0.bias": np.zeros(13, dtype=np.float32),
        "mlp.1.weight": np.zeros((4, 13), dtype=np.float32),
        "mlp.1.bias": np.zeros(4, dtype=np.float32),
        "mlp.3.weight": np.zeros((1, 4), dtype=np.float32),
        "mlp.3.bias": np.array([-50.0], dtype=np.float32),
    }
    dec = cg.NumpyExpressionDecoder(weights, hidden_dims=[4])
    feats = np.zeros((3, 12), dtype=np.float32)
    ctrl = np.array([0.0, 0.25, 2.5], dtype=np.float32)
    deltas = dec.forward(feats, ctrl)
    pred = ctrl + deltas
    assert np.all(pred >= 0.0), f"Predicted expression dropped below zero: {pred}"
    assert np.all(deltas < 0.01)


def test_cellgemma_v02_audit_invariants():
    import json

    root = Path(__file__).resolve().parents[1]
    audit_path = root / "data" / "curated" / "cellgemma_transcriptional_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    runs = {r["run_id"]: r for r in audit["runs"]}
    assert len(runs) >= 22

    # Every run must produce valid signed residual DEGs with zero malformed tokens
    for rid, r in runs.items():
        assert r["n_valid_degs"] >= 60, f"{rid} emitted too few DEGs"
        assert r["parse_stats"]["malformed"] == 0, f"{rid} had malformed tokens"

    # Positive control Panobinostat must recover canonical HDACi markers (+H1-0, +H3-3B, +CALR, -MDM2)
    pano = runs["ctrl_panobinostat"]
    assert {"H1-0", "H3-3B", "CALR"}.issubset(set(pano["up_genes"]))
    assert "MDM2" in set(pano["down_genes"])

    # Name-vs-SMILES blind ablations must demonstrate strong structure-driven recall (>= 0.70 cosine)
    pairs = audit["key_pair_comparisons"]
    assert pairs["panobinostat_seed42_vs_seed137"]["cosine_residual"] >= 0.80
    assert pairs["panobinostat_named_vs_blind_smiles"]["cosine_residual"] >= 0.70
    assert pairs["tucidinostat_named_vs_blind_smiles"]["cosine_residual"] >= 0.70
    assert pairs["dexamethasone_named_vs_blind_smiles"]["cosine_residual"] >= 0.70
    # Unrelated negative pair must remain near-orthogonal
    assert abs(pairs["panobinostat_vs_indapamide_negative_pair"]["cosine_residual"]) < 0.15

    # Honest domain boundary check: Tahoe A549 control has zero MRGPRX2 & FCER1A
    dom = audit["domain_boundary_audit_tahoe_ctrl"]
    assert dom["MRGPRX2"] == 0.0
    assert dom["FCER1A"] == 0.0

    # Visually verified Figure 5 and static webapp JSON must exist
    fig5 = root / "figures" / "fig5_cellgemma_transcriptional_audit.png"
    assert fig5.exists() and fig5.stat().st_size > 100_000
    web_json = root.parent / "docs" / "mrgprx2-screen" / "data" / "cellgemma_audit.json"
    assert web_json.exists() and web_json.stat().st_size > 5_000
