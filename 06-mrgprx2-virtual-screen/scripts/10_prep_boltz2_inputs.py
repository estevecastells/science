#!/usr/bin/env python3
"""Step 10 (v0.3) — Prepare exact Boltz-2 (MIT) flexible 3D co-folding & affinity
inputs for Investigation 06 (`06-mrgprx2-virtual-screen`).

Constructs the exact head-to-head ligand panel against rigid AutoDock Vina (v0.1):
  1. Exact n=70 experimental ChEMBL MRGPRX2 benchmark (33 actives, 37 inactives;
     matched via RDKit non-isomeric canonical join identical to `05_integrate_and_faers_validate.py`,
     verifying exact baseline Vina ensemble ROC-AUC = 0.6568).
  2. All 18 strict v0.1 MRGPRX2 Pareto repurposing candidates (`top_repurposing_candidates.csv`).
  3. 4 literature coumarin/flavonoid MRGPRX2 antagonists + (R)-ZINC-3573 co-crystal control (7S8O).

Receptor sequence: Canonical full-length human MRGPRX2 (UniProt Q96LB1, 330 aa;
catalytic acidic dyad Glu164 = pos 164, Asp184 = pos 184).

Strict computational research software only — never clinical advice.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
CURATED = ROOT / "data" / "curated"

# UniProt Q96LB1 (MRGX2_HUMAN, 330 aa): verified pos 164 = E (Glu164), pos 184 = D (Asp184)
MRGPRX2_Q96LB1_SEQ = (
    "MDPTTPAWGTESTTVNGNDQALLLLCGKETLIPVFLILFIALVGLVGNGFVLWLLGFRMR"
    "RNAFSVYVLSLAGADFLFLCFQIINCLVYLSNFFCSISINFPSFFTTVMTCAYLAGLSML"
    "STVSTERCLSVLWPIWYRCRRPRHLSAVVCVLLWALSLLLSILEGKFCGFLFSDGDSGWC"
    "QTFDFITAAWLIFLFMVLCGSSLALLVRILCGSRGLPLTRLYLTILLTVLVFLLCGLPFG"
    "IQWFLILWIWKDSDVLFCHIHPVSVVLSSLNSSANPIIYFFVGSFRKQWRLQQPILKLAL"
    "QRALQDIAEVDHSEGCFRQGTPEMSRSSLV"
)
assert len(MRGPRX2_Q96LB1_SEQ) == 330
assert MRGPRX2_Q96LB1_SEQ[163] == "E" and MRGPRX2_Q96LB1_SEQ[183] == "D"


def to_noiso(smi: str) -> str | None:
    m = Chem.MolFromSmiles(str(smi))
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True) if m else None


def safe_id(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", raw.strip()).strip("_").lower()


def main() -> None:
    dock_df = pd.read_csv(CURATED / "docking_results_all.csv")
    mrg_exp = pd.read_csv(CURATED / "chembl_mrgprx2_curated.csv")
    pareto_df = pd.read_csv(CURATED / "top_repurposing_candidates.csv")

    # 1. Exact n=70 ChEMBL MRGPRX2 benchmark matching 05_integrate_and_faers_validate.py bit-for-bit
    dock_df["smi_noiso"] = dock_df["canonical_smiles"].apply(to_noiso)
    mrg_exp["smi_noiso"] = mrg_exp["canonical_smiles"].apply(to_noiso)

    dock_dedup = dock_df[
        [
            "smi_noiso",
            "mol_id",
            "pref_name",
            "source_set",
            "canonical_smiles",
            "vina_mrgprx2_7s8o",
            "vina_mrgprx2_7vdh",
            "vina_mrgprx2_ens_mean",
            "dist_catN_dyad_a",
            "dist_any_dyad_a",
            "hydro_contacts_4p5a",
        ]
    ].drop_duplicates("smi_noiso")

    mrg_dock = mrg_exp.merge(dock_dedup, on="smi_noiso", how="inner", suffixes=("_exp", "_dock"))
    mrg_dock_ok = mrg_dock.dropna(subset=["vina_mrgprx2_ens_mean"]).copy().reset_index(drop=True)

    y_exp = mrg_dock_ok["target"].astype(int).to_numpy()
    auc_ens = round(float(roc_auc_score(y_exp, -mrg_dock_ok["vina_mrgprx2_ens_mean"])), 4)
    print(f"[verify] ChEMBL MRGPRX2 benchmark: n={len(mrg_dock_ok)}, actives={int(y_exp.sum())}, Vina ensemble AUC={auc_ens}")
    assert len(mrg_dock_ok) == 70 and int(y_exp.sum()) == 33, f"Unexpected benchmark size: {len(mrg_dock_ok)}/{int(y_exp.sum())}"
    assert abs(auc_ens - 0.6568) < 1e-3, f"Vina baseline AUC mismatch: {auc_ens}"

    ligands_by_noiso: dict[str, dict[str, Any]] = {}

    def register(entry: dict[str, Any], role: str) -> None:
        key = to_noiso(entry["smiles"])
        assert key is not None, f"Invalid SMILES: {entry}"
        if key in ligands_by_noiso:
            existing = ligands_by_noiso[key]
            if role not in existing["roles"]:
                existing["roles"].append(role)
            for k, v in entry.items():
                if k not in existing or existing[k] is None:
                    existing[k] = v
        else:
            entry["smi_noiso"] = key
            entry["roles"] = [role]
            ligands_by_noiso[key] = entry

    # First register co-crystal control (so it runs first & seeds the shared MRGPRX2 MSA!)
    lit_df = dock_df[dock_df["source_set"].isin(["cocrystal_agonist", "literature_antagonist"])].copy()
    lit_df = lit_df.sort_values(by="source_set", key=lambda s: s.map({"cocrystal_agonist": 0, "literature_antagonist": 1}))
    for _, r in lit_df.iterrows():
        role = str(r["source_set"])
        register(
            {
                "boltz_id": safe_id(str(r["mol_id"])),
                "mol_id": str(r["mol_id"]),
                "pref_name": str(r["pref_name"]),
                "smiles": str(r["canonical_smiles"]),
                "vina_7s8o": float(r["vina_mrgprx2_7s8o"]),
                "vina_7vdh": float(r["vina_mrgprx2_7vdh"]),
                "vina_ens_mean": float(r["vina_mrgprx2_ens_mean"]),
                "vina_dist_any_dyad_a": float(r["dist_any_dyad_a"]) if pd.notna(r["dist_any_dyad_a"]) else None,
                "exp_target": None,
                "exp_pchembl": None,
            },
            role=role,
        )

    # Register all 18 strict Pareto repurposing candidates
    for rank, (_, r) in enumerate(pareto_df.iterrows(), start=1):
        register(
            {
                "boltz_id": f"pareto_{rank:02d}_{safe_id(str(r['molecule_chembl_id']))}",
                "mol_id": str(r["molecule_chembl_id"]),
                "pref_name": str(r["pref_name"]),
                "smiles": str(r["canonical_smiles"]),
                "pareto_rank": rank,
                "pareto_score": float(r["antagonist_pareto_score"]),
                "vina_7s8o": float(r["vina_mrgprx2_7s8o"]),
                "vina_7vdh": float(r["vina_mrgprx2_7vdh"]),
                "vina_ens_mean": float(r["vina_mrgprx2_ens_mean"]),
                "vina_dist_any_dyad_a": float(r["dist_any_dyad_a"]) if pd.notna(r["dist_any_dyad_a"]) else None,
                "exp_target": None,
                "exp_pchembl": None,
            },
            role="pareto_candidate",
        )

    # Register exact n=70 experimental ChEMBL MRGPRX2 benchmark compounds
    for i, (_, r) in enumerate(mrg_dock_ok.iterrows(), start=1):
        # Use canonical_smiles from experimental table (clean RDKit SMILES)
        smi = str(r["canonical_smiles_exp"])
        mid = str(r["mol_id"]) if pd.notna(r["mol_id"]) else f"CHEMBL_EXP_{i:02d}"
        pname = str(r["pref_name"]) if pd.notna(r["pref_name"]) and str(r["pref_name"]) != "nan" else mid
        register(
            {
                "boltz_id": f"exp_{i:02d}_{safe_id(mid)}",
                "mol_id": mid,
                "pref_name": pname,
                "smiles": smi,
                "vina_7s8o": float(r["vina_mrgprx2_7s8o"]),
                "vina_7vdh": float(r["vina_mrgprx2_7vdh"]),
                "vina_ens_mean": float(r["vina_mrgprx2_ens_mean"]),
                "vina_dist_any_dyad_a": float(r["dist_any_dyad_a"]) if pd.notna(r["dist_any_dyad_a"]) else None,
                "exp_target": int(r["target"]),
                "exp_pchembl": float(r["max_pchembl"]) if pd.notna(r["max_pchembl"]) else None,
                "is_agonist_tagged": bool(r["is_agonist_tagged"]),
                "is_antagonist_tagged": bool(r["is_antagonist_tagged"]),
            },
            role="chembl_exp_benchmark",
        )

    ligands = list(ligands_by_noiso.values())
    # Ensure exact 70 benchmark rows are tagged
    n_bench = sum("chembl_exp_benchmark" in x["roles"] for x in ligands)
    n_pareto = sum("pareto_candidate" in x["roles"] for x in ligands)
    assert n_bench == 70, f"Expected 70 benchmark compounds, got {n_bench}"
    assert n_pareto == 18, f"Expected 18 Pareto candidates, got {n_pareto}"

    out = {
        "schema_version": "06-mrgprx2-boltz2-v0.3",
        "receptor_uniprot": "Q96LB1",
        "receptor_name": "MRGPRX2_HUMAN",
        "receptor_sequence": MRGPRX2_Q96LB1_SEQ,
        "dyad_positions_1idx": {"GLU164": 164, "ASP184": 184},
        "n_unique_complexes": len(ligands),
        "n_chembl_exp_benchmark": n_bench,
        "n_pareto_candidates": n_pareto,
        "vina_baseline_auc_ens": auc_ens,
        "ligands": ligands,
    }
    out_path = CURATED / "boltz2_manifest.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}: {len(ligands)} unique complexes ({n_bench} ChEMBL exp + {n_pareto} Pareto + lit/co-crystal)")


if __name__ == "__main__":
    main()
