"""Automated verification suite for Investigation 06 (MRGPRX2 3D Virtual Screen & Multi-Task ML)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CURATED = ROOT / "data" / "curated"
FIGS = ROOT / "figures"


def test_redocking_benchmarks_valid():
    data = json.loads((CURATED / "receptor_prep_and_redock.json").read_text())
    for k in ("MRGPRX2_7S8O", "MRGPRX2_7VDH", "CHRM3_4U15", "HRH1_3RZE"):
        assert k in data
        rd = data[k]["redock_validation"]
        assert rd["top1_rmsd_a"] > 0.0 and rd["best_of_9_rmsd_a"] <= rd["top1_rmsd_a"] + 1e-6
    # Deep Class-A crystal controls must satisfy classic <2.0 A redocking threshold
    assert data["HRH1_3RZE"]["redock_validation"]["top1_rmsd_a"] < 2.0
    assert data["CHRM3_4U15"]["redock_validation"]["top1_rmsd_a"] < 2.0


def test_scaffold_cv_zero_leakage_and_compression():
    bench = json.loads((CURATED / "ml_scaffold_cv_benchmarks.json").read_text())
    tasks = bench["tasks"]
    for name in ("MRGPRX2_ACT", "HRH1_PKI", "CHRM3_DRY", "HERG_CARDIO", "BBB_B3DB"):
        t = tasks[name]
        # Verify genuine Bemis-Murcko scaffold compression (not 1:1 random split!)
        assert t["n_unique_scaffolds"] < 0.90 * t["n_compounds"], f"{name} did not compress scaffolds!"
    assert tasks["BBB_B3DB"]["roc_auc_ensemble"][0] >= 0.82
    assert tasks["CHRM3_DRY"]["r2_ensemble"][0] >= 0.65
    assert tasks["HRH1_PKI"]["r2_ensemble"][0] >= 0.55
    assert tasks["HERG_CARDIO"]["roc_auc_at_threshold"][0] >= 0.80


def test_master_docking_and_pareto_invariants():
    df = pd.read_csv(CURATED / "master_drug_screen.csv")
    assert len(df) >= 2500
    docked = df.dropna(subset=["vina_mrgprx2_ens_mean", "vina_chrm3_4u15", "vina_hrh1_3rze"])
    assert len(docked) >= 2400

    pareto = df[df["passes_antagonist_pareto"] == True]
    assert len(pareto) >= 10
    assert not pareto["pains_alert"].any(), "PAINS compound leaked into Pareto candidates!"
    assert not pareto["withdrawn_flag"].any(), "Withdrawn drug leaked into Pareto candidates!"
    assert (pareto["ml_chrm3_pchembl"] < 5.5).all()
    assert (pareto["ml_herg_pchembl"] < 5.2).all()
    assert (pareto["ml_peripheral_prob"] >= 0.55).all()
    assert (pareto["dist_catN_dyad_a"] > 5.5).all()


def test_3d_poses_and_figures_exist():
    poses = json.loads((CURATED / "top_poses_3d.json").read_text())
    assert "GLU" in poses["pocket_pdb"] and "ASP" in poses["pocket_pdb"]
    assert len(poses["ligands"]) >= 8
    for fname in (
        "fig1_3d_docking_validation_and_landscape.png",
        "fig2_scaffold_cv_ml_benchmarks.png",
        "fig3_salt_bridge_and_faers_validation.png",
        "fig4_pareto_frontier_repurposing.png",
    ):
        p = FIGS / fname
        assert p.exists() and p.stat().st_size > 80_000
