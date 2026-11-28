#!/usr/bin/env python3
"""Step 3B — High-Precision Hierarchical Refinement Docking (exhaustiveness=32, num_modes=9)
on the Top Finalist Clinical Drugs (Top 100 strongest MRGPRX2 binders + Top 40 non-cationic
Pareto candidates + Top 40 cationic salt-bridge agonist-risk + 5 literature benchmarks).

Re-docks every finalist into MRGPRX2_7S8O and MRGPRX2_7VDH at exhaustiveness=32 across 17 cores,
updating their final scores, 3D PLIF Glu164/Asp184 geometries, and converged 3D PDBQT poses!
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util

_spec = importlib.util.spec_from_file_location("dock03", Path(__file__).resolve().parent / "03_run_3d_docking_screen.py")
dock03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dock03)

ROOT = Path(__file__).resolve().parents[1]
CURATED = ROOT / "data" / "curated"
POSES_DIR = ROOT / "data" / "poses"
POSES_DIR.mkdir(parents=True, exist_ok=True)


def refine_one(row: dict) -> dict:
    mol_id = str(row["mol_id"])
    smi = str(row["canonical_smiles"])
    pdbqt_str, cat_idx, status = dock03.build_3d_pdbqt(smi)
    out = dict(row)
    if pdbqt_str is None:
        return out
    with tempfile.TemporaryDirectory(prefix=f"ref32_{mol_id}_") as tmpd:
        tmp = Path(tmpd)
        lig_in = tmp / "lig.pdbqt"
        lig_in.write_text(pdbqt_str)
        s_7s8o, txt_7s8o = dock03.run_vina_one("MRGPRX2_7S8O", lig_in, tmp / "out_7s8o.pdbqt", exhaustiveness=32)
        s_7vdh, _ = dock03.run_vina_one("MRGPRX2_7VDH", lig_in, tmp / "out_7vdh.pdbqt", exhaustiveness=32)
        if s_7s8o is not None:
            out["vina_mrgprx2_7s8o"] = round(s_7s8o, 3)
        if s_7vdh is not None:
            out["vina_mrgprx2_7vdh"] = round(s_7vdh, 3)
        if out.get("vina_mrgprx2_7s8o") is not None and out.get("vina_mrgprx2_7vdh") is not None:
            out["vina_mrgprx2_ens_mean"] = round(0.5 * (out["vina_mrgprx2_7s8o"] + out["vina_mrgprx2_7vdh"]), 3)
            out["vina_mrgprx2_ens_best"] = round(min(out["vina_mrgprx2_7s8o"], out["vina_mrgprx2_7vdh"]), 3)
            if pd.notna(out.get("vina_chrm3_4u15")):
                out["sel_mrgprx2_vs_chrm3"] = round(out["vina_mrgprx2_ens_mean"] - float(out["vina_chrm3_4u15"]), 3)
            if pd.notna(out.get("vina_hrh1_3rze")):
                out["sel_mrgprx2_vs_hrh1"] = round(out["vina_mrgprx2_ens_mean"] - float(out["vina_hrh1_3rze"]), 3)
        if txt_7s8o:
            plif = dock03.extract_7s8o_plif(txt_7s8o, has_cation=len(cat_idx) > 0)
            out.update(plif)
            m1 = []
            for line in txt_7s8o.splitlines():
                m1.append(line)
                if line.startswith("ENDMDL"):
                    break
            (POSES_DIR / f"{mol_id}_7S8O.pdbqt").write_text("\n".join(m1) + "\n")
    out["refined_exh32"] = True
    return out


def main() -> None:
    dock_csv = CURATED / "docking_results_all.csv"
    df = pd.read_csv(dock_csv)
    ml = pd.read_csv(CURATED / "ml_predictions_clinical_drugs.csv")
    merged = df.merge(
        ml[["canonical_smiles", "charge_class", "ml_mrgprx2_prob", "ml_chrm3_pchembl", "ml_herg_pchembl", "ml_peripheral_prob"]].drop_duplicates("canonical_smiles"),
        on="canonical_smiles",
        how="left",
    )

    ok = merged.dropna(subset=["vina_mrgprx2_ens_mean"]).copy()
    sel_ids = set()
    # 1. Literature benchmarks
    sel_ids.update(ok.loc[ok["source_set"].isin(["literature_antagonist", "cocrystal_agonist"]), "mol_id"].astype(str))
    # 2. Top 80 overall strongest MRGPRX2 ensemble binders
    sel_ids.update(ok.sort_values("vina_mrgprx2_ens_mean").head(80)["mol_id"].astype(str))
    # 3. Top 50 non-cationic peripheral clean candidates
    non_cat = ok[
        ok["charge_class"].isin(["neutral", "zwitterion", "anionic_acid"])
        & (ok["ml_chrm3_pchembl"] < 5.5)
        & (ok["ml_herg_pchembl"] < 5.2)
        & (ok["ml_peripheral_prob"] >= 0.55)
    ]
    sel_ids.update(non_cat.sort_values("vina_mrgprx2_ens_mean").head(50)["mol_id"].astype(str))
    # 4. Top 45 cationic Glu164/Asp184 salt-bridge hits
    cat_hits = ok[(ok["has_cation_ph74"] == True) & (ok["dist_catN_dyad_a"] <= 5.0)]
    sel_ids.update(cat_hits.sort_values("vina_mrgprx2_ens_mean").head(45)["mol_id"].astype(str))

    rows_to_refine = df[df["mol_id"].astype(str).isin(sel_ids)].to_dict("records")
    n_workers = min(17, max(4, (os.cpu_count() or 8) - 1))
    print(f"=== Stage B High-Precision Refinement: {len(rows_to_refine)} finalists × 2 MRGPRX2 states at exhaustiveness=32 ({n_workers} cores) ===")

    t0 = time.time()
    refined_map = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(refine_one, r) for r in rows_to_refine]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            refined_map[str(res["mol_id"])] = res
            done += 1
            if done % 25 == 0 or done == len(rows_to_refine):
                print(f"  [Refined {done:3d}/{len(rows_to_refine):3d}] elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    # Update master docking CSV cleanly
    if "refined_exh32" not in df.columns:
        df["refined_exh32"] = False
    new_rows = []
    for rec in df.to_dict("records"):
        mid = str(rec["mol_id"])
        if mid in refined_map:
            new_rows.append(refined_map[mid])
        else:
            rec["refined_exh32"] = False
            new_rows.append(rec)
    pd.DataFrame(new_rows).to_csv(dock_csv, index=False)
    print(f"=== Stage B Refinement Complete in {(time.time()-t0)/60:.1f}m! Updated {len(refined_map)} finalist poses & scores. ===")


if __name__ == "__main__":
    main()
