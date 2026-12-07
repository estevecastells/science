"""Automated verification & regression test suite for Investigation 06 v0.3
(Boltz-2 MIT flexible 3D co-folding & affinity head-to-head vs. rigid AutoDock Vina).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
CURATED = ROOT / "data" / "curated"
FIGURES = ROOT / "figures"
WEB_DATA = REPO_ROOT / "docs" / "mrgprx2-screen" / "data"


def test_boltz2_v03_outputs_and_benchmark_integrity() -> None:
    summary = json.loads((CURATED / "boltz2_vs_vina_summary.json").read_text(encoding="utf-8"))
    all_df = pd.read_csv(CURATED / "boltz2_mrgprx2_all_results.csv")
    pareto_df = pd.read_csv(CURATED / "boltz2_pareto18_scorecard.csv")

    assert summary["n_benchmark"] == 70
    assert summary["n_benchmark_actives"] == 33
    assert summary["n_complexes_completed"] >= 90
    assert len(pareto_df) == 18

    # Verify exact rigid Vina baseline reproduces v0.1 (0.6568)
    vina_auc = summary["benchmark_metrics"]["vina_ensemble"]["roc_auc"]
    assert abs(vina_auc - 0.6568) < 1e-3, f"Vina baseline drifted: {vina_auc}"

    # Verify Boltz-2 metrics are finite and bounded
    for key in ("boltz2_prob", "boltz2_pic50", "boltz2_iptm", "consensus_vina_boltz2"):
        m = summary["benchmark_metrics"][key]
        assert 0.0 <= m["roc_auc"] <= 1.0
        assert 0.0 <= m["pr_auc"] <= 1.0
        assert np.isfinite(m["mannwhitney_p_one_sided"])

    assert np.isfinite(all_df["affinity_probability_binary"]).all()
    assert ((all_df["affinity_probability_binary"] >= 0.0) & (all_df["affinity_probability_binary"] <= 1.0)).all()
    assert np.isfinite(all_df["iptm"]).all()


def test_boltz2_v03_figure_and_web_3d_poses() -> None:
    fig6 = FIGURES / "fig6_boltz2_flexible_vs_vina.png"
    assert fig6.exists() and fig6.stat().st_size > 50_000

    web_sum = json.loads((WEB_DATA / "boltz2_vs_vina_summary.json").read_text(encoding="utf-8"))
    cur_sum = json.loads((CURATED / "boltz2_vs_vina_summary.json").read_text(encoding="utf-8"))
    assert web_sum["n_complexes_completed"] == cur_sum["n_complexes_completed"]

    poses_3d = json.loads((WEB_DATA / "boltz2_poses_3d.json").read_text(encoding="utf-8"))
    assert len(poses_3d) >= 10
    assert "lit_zinc3573" in poses_3d
    for bid, entry in poses_3d.items():
        assert "ATOM  " in entry["pdb"] and "HETATM" in entry["pdb"], f"Malformed PDB for {bid}"
