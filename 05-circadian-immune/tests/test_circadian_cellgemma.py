"""Automated verification suite for Investigation 05 v0.2 (openFDA FAERS + GTEx v2 + CellGemma Audit)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CURATED = ROOT / "data" / "curated"
FIGS = ROOT / "figures"
WEB_DATA = ROOT.parent / "docs" / "circadian-immune" / "data"


def test_faers_and_gtex_invariants():
    faers = pd.read_csv(CURATED / "openfda_antihistamine_withdrawal.csv")
    cet = faers[faers["drug"] == "CETIRIZINE"].iloc[0]
    levo = faers[faers["drug"] == "LEVOCETIRIZINE"].iloc[0]
    assert cet["active_comp_ror_wd_prur"] > 4.0
    assert levo["active_comp_ror_wd_prur"] > 2.5

    gtex = pd.read_csv(CURATED / "gtex_skin_circadian_mast_cell.csv")
    rank1 = set(gtex[gtex["skin_rank_of_54"] == 1]["gene"])
    assert {"NR1D1", "PER2", "FCER1A", "MRGPRX2"}.issubset(rank1)


def test_cellgemma_immune_stress_audit_invariants():
    audit = json.loads((CURATED / "cellgemma_immune_stress_audit.json").read_text(encoding="utf-8"))
    runs = {r["run_id"]: r for r in audit["runs"]}
    assert len(runs) >= 12

    # Positive control 1: k562 MYC knockdown must recover erythroid maturation (+GYPB/+HBZ/+ALAS2)
    myc = runs["k562_kd_myc"]
    assert myc["n_valid_degs"] >= 60
    assert set(myc["up_genes"][:10]) & {"GYPB", "HBZ", "ALAS2", "BLVRB"}

    # Positive control 2: 10x primary human CD14+ PBMC IFNG must induce canonical ISGs
    ifng = runs["pbmc_cyto_ifng"]
    assert ifng["n_valid_degs"] >= 60
    assert {"CXCL10", "CXCL9", "GBP1", "GBP5"}.issubset(set(ifng["up_genes"][:10]))
    assert ifng["pathways"]["interferon_isg"]["n_hits"] >= 6

    # Domain-boundary check: MRGPRX2 is 0.0 in both PBMC and k562, while ARNTL/BMAL1 alias is nonzero in PBMC
    dom = {d["gene"]: d for d in audit["gtex_domain_boundary_comparison"]}
    assert dom["MRGPRX2"]["pbmc_cd14_monocyte_log1p"] == 0.0
    assert dom["MRGPRX2"]["k562_ctrl_log1p"] == 0.0
    assert dom["ARNTL"]["pbmc_cd14_monocyte_log1p"] > 0.1, "HGNC alias BMAL1->ARNTL regression!"

    # Epistasis metrics and figure + static webapp export must exist
    epi = audit["combinatorial_epistasis_nr3c1_fkbp5"]
    assert -1.0 <= epi["cosine_dual_vs_linear_sum"] <= 1.0
    fig3 = FIGS / "fig3_cellgemma_immune_stress_perturbations.png"
    assert fig3.exists() and fig3.stat().st_size > 100_000
    assert (WEB_DATA / "cellgemma_immune_stress.json").exists()
