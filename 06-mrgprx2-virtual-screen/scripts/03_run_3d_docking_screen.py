#!/usr/bin/env python3
"""Step 3 — Large-Scale 16-Core 3D Ensemble Molecular Docking & 3D PLIF Geometry Engine
(AutoDock Vina v1.2.7 + RDKit ETKDGv3/MMFF94s + Meeko pH 7.4 protonation).

Docks ALL ~2,878 approved & Phase-3 human drugs + all 145 experimental ChEMBL MRGPRX2
ligands + curated literature benchmark antagonists/agonists across 4 experimental GPCR
structures:
  1. MRGPRX2 (PDB 7S8O, 2.58 A, small-molecule pocket) + full 3D PLIF geometry!
  2. MRGPRX2 (PDB 7VDH, 2.90 A, alternate cryo-EM state — ensemble flexibility)
  3. CHRM3   (PDB 4U15, 2.80 A, salivary dry-mouth off-target)
  4. HRH1    (PDB 3RZE, 3.10 A, classical histamine H1 receptor)

Saves checkpoints every 100 molecules to data/curated/docking_results_all.csv
and stores exact 3D docked PDBQT poses in data/poses_all/ for top hits & benchmarks.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdChemReactions
from meeko import MoleculePreparation, PDBQTWriterLegacy

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
CURATED = ROOT / "data" / "curated"
RAW = ROOT / "data" / "raw"
STRUCT = ROOT / "data" / "structures"
POSES_DIR = ROOT / "data" / "poses"
VINA_BIN = ROOT / ".venv" / "bin" / "vina"

POSES_DIR.mkdir(parents=True, exist_ok=True)

RECEPTOR_META = json.loads((CURATED / "receptor_prep_and_redock.json").read_text())

# Published literature reference MRGPRX2 antagonists/modulators (verified canonical SMILES)
LIT_BENCHMARKS = [
    ("LIT_OSTHOLE", "OSTHOLE", "literature_antagonist", "COc1ccc2ccc(=O)oc2c1CC=C(C)C"),
    ("LIT_QUERCETIN", "QUERCETIN", "literature_antagonist", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"),
    ("LIT_LUTEOLIN", "LUTEOLIN", "literature_antagonist", "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"),
    ("LIT_IMPERATORIN", "IMPERATORIN", "literature_antagonist", "CC(C)=CCOc1c2occc2cc2ccc(=O)oc12"),
    ("LIT_ZINC3573", "(R)-ZINC-3573", "cocrystal_agonist", "CN(C)[C@@H]1CCN(C1)c2cc(nc3n2ncc3)c4ccccc4"),
]

# Pre-build pH 7.4 protonation/deprotonation reactions (deterministic, GPCR-safe)
RXN_PROT_TERT = rdChemReactions.ReactionFromSmarts("[NX3;H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*);!$(N-[O,N,F,Cl,Br,I]):1]>>[N+H1:1]")
RXN_PROT_SEC = rdChemReactions.ReactionFromSmarts("[NX3;H1;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*);!$(N-[O,N,F,Cl,Br,I]):1]>>[N+H2:1]")
RXN_PROT_PRI = rdChemReactions.ReactionFromSmarts("[NX3;H2;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*);!$(N-[O,N,F,Cl,Br,I]):1]>>[N+H3:1]")
RXN_DEPROT_COOH = rdChemReactions.ReactionFromSmarts("[CX3:1](=[OX1:2])[OX2H1:3]>>[C:1](=[O:2])[O-:3]")


def protonate_ph74(mol: Chem.Mol) -> tuple[Chem.Mol, set[int]]:
    """Apply physiological pH 7.4 ionization rules and return (protonated_mol, set of cationic N atom indices)."""
    m = Chem.Mol(mol)
    for rxn in (RXN_DEPROT_COOH, RXN_PROT_TERT, RXN_PROT_SEC, RXN_PROT_PRI):
        for _ in range(4):
            prods = rxn.RunReactants((m,))
            if not prods:
                break
            cand = prods[0][0]
            try:
                Chem.SanitizeMol(cand)
                m = cand
            except Exception:
                break
    cationic_n = {a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0}
    return m, cationic_n


def build_3d_pdbqt(smiles: str) -> tuple[str | None, list[int], str]:
    """Generate pH 7.4 MMFF94s-minimized 3D conformer and Meeko PDBQT string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, [], "invalid_smiles"
    mol_ph74, cat_idx = protonate_ph74(mol)
    mol_h = Chem.AddHs(mol_ph74)

    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    params.maxIterations = 200
    rc = AllChem.EmbedMolecule(mol_h, params)
    if rc != 0:
        params.useRandomCoords = True
        rc = AllChem.EmbedMolecule(mol_h, params)
    if rc != 0:
        return None, [], "embed_failed"

    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=300)
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=300)
    except Exception:
        pass

    try:
        prep = MoleculePreparation()
        setups = prep.prepare(mol_h)
        pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0])
        if not is_ok:
            return None, [], f"meeko_err:{err}"
    except Exception as e:
        return None, [], f"meeko_exc:{type(e).__name__}"

    return pdbqt_str, sorted(cat_idx), "ok"


def extract_7s8o_plif(pdbqt_out_text: str, has_cation: bool) -> dict:
    """Compute exact 3D heavy-atom PLIF geometry for the top-1 docked pose inside MRGPRX2 7S8O."""
    pocket = RECEPTOR_META["MRGPRX2_7S8O"]["pocket_coords"]
    center_8iu = np.array(RECEPTOR_META["MRGPRX2_7S8O"]["center"], dtype=float)

    glu164_o = np.array([pocket["GLU164"][k] for k in ("OE1", "OE2") if k in pocket["GLU164"]], dtype=float)
    asp184_o = np.array([pocket["ASP184"][k] for k in ("OD1", "OD2") if k in pocket["ASP184"]], dtype=float)
    hydro_pts = []
    for res in ("PHE170", "TRP243", "PHE244", "LEU247", "TRP248"):
        for aname, xyz in pocket.get(res, {}).items():
            if aname not in ("N", "CA", "C", "O"):
                hydro_pts.append(xyz)
    hydro_pts = np.array(hydro_pts, dtype=float)

    heavy_xyz = []
    nitrogen_xyz = []
    charged_n_xyz = []
    for line in pdbqt_out_text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")):
            ad = line[77:79].strip()
            if ad in ("H", "HD"):
                continue
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            q = 0.0
            try:
                q = float(line[70:76].strip())
            except Exception:
                pass
            heavy_xyz.append(xyz)
            if ad.startswith("N"):
                nitrogen_xyz.append(xyz)
                # Protonated/quaternary nitrogens carry positive/elevated charge or donor N type
                if ad == "N" or q > 0.05:
                    charged_n_xyz.append(xyz)

    if not heavy_xyz:
        return {
            "dist_catN_glu164_a": 99.0,
            "dist_catN_asp184_a": 99.0,
            "dist_catN_dyad_a": 99.0,
            "dist_any_dyad_a": 99.0,
            "hydro_contacts_4p5a": 0,
            "centroid_dist_8iu_a": 99.0,
        }

    h_arr = np.array(heavy_xyz, dtype=float)
    # Any-atom min distance to acidic dyad
    d_any_glu = float(np.min(np.linalg.norm(h_arr[:, None, :] - glu164_o[None, :, :], axis=2)))
    d_any_asp = float(np.min(np.linalg.norm(h_arr[:, None, :] - asp184_o[None, :, :], axis=2)))
    d_any_dyad = min(d_any_glu, d_any_asp)

    # Cationic-N min distance to Glu164 / Asp184
    if has_cation and (charged_n_xyz or nitrogen_xyz):
        n_arr = np.array(charged_n_xyz if charged_n_xyz else nitrogen_xyz, dtype=float)
        d_n_glu = float(np.min(np.linalg.norm(n_arr[:, None, :] - glu164_o[None, :, :], axis=2)))
        d_n_asp = float(np.min(np.linalg.norm(n_arr[:, None, :] - asp184_o[None, :, :], axis=2)))
        d_n_dyad = min(d_n_glu, d_n_asp)
    else:
        d_n_glu, d_n_asp, d_n_dyad = 99.0, 99.0, 99.0

    # Hydrophobic subpocket contacts (heavy atoms within 4.5 A of Phe170/Trp243/Phe244/Leu247/Trp248 sidechains)
    d_hydro = np.min(np.linalg.norm(h_arr[:, None, :] - hydro_pts[None, :, :], axis=2), axis=1)
    n_hydro = int(np.sum(d_hydro <= 4.5))
    cent_dist = float(np.linalg.norm(h_arr.mean(axis=0) - center_8iu))

    return {
        "dist_catN_glu164_a": round(d_n_glu, 2),
        "dist_catN_asp184_a": round(d_n_asp, 2),
        "dist_catN_dyad_a": round(d_n_dyad, 2),
        "dist_any_dyad_a": round(d_any_dyad, 2),
        "hydro_contacts_4p5a": n_hydro,
        "centroid_dist_8iu_a": round(cent_dist, 2),
    }


def run_vina_one(receptor_key: str, lig_pdbqt_path: Path, out_pdbqt_path: Path, exhaustiveness: int = 8) -> tuple[float | None, str]:
    meta = RECEPTOR_META[receptor_key]
    cx, cy, cz = meta["center"]
    sx, sy, sz = meta["box_size"]
    cmd = [
        str(VINA_BIN),
        "--receptor", str(ROOT / meta["receptor_pdbqt"]),
        "--ligand", str(lig_pdbqt_path),
        "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
        "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
        "--exhaustiveness", str(exhaustiveness),
        "--num_modes", "3",
        "--cpu", "1",
        "--seed", "42",
        "--out", str(out_pdbqt_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        return None, ""
    if res.returncode != 0 or not out_pdbqt_path.exists():
        return None, ""
    txt = out_pdbqt_path.read_text()
    for line in txt.splitlines():
        if line.startswith("REMARK VINA RESULT:"):
            return float(line.split()[3]), txt
    return None, txt


def dock_single_molecule(task: dict) -> dict:
    """Worker function: prepare 3D pH 7.4 conformer and dock across all 4 GPCRs."""
    mol_id = task["mol_id"]
    smiles = task["canonical_smiles"]
    exhaustiveness = task["exhaustiveness"]

    pdbqt_str, cat_idx, status = build_3d_pdbqt(smiles)
    out_row = {
        "mol_id": mol_id,
        "pref_name": task["pref_name"],
        "source_set": task["source_set"],
        "canonical_smiles": smiles,
        "prep_status": status,
        "has_cation_ph74": len(cat_idx) > 0,
        "vina_mrgprx2_7s8o": None,
        "vina_mrgprx2_7vdh": None,
        "vina_mrgprx2_ens_mean": None,
        "vina_mrgprx2_ens_best": None,
        "vina_chrm3_4u15": None,
        "vina_hrh1_3rze": None,
        "sel_mrgprx2_vs_chrm3": None,
        "sel_mrgprx2_vs_hrh1": None,
        "dist_catN_glu164_a": 99.0,
        "dist_catN_asp184_a": 99.0,
        "dist_catN_dyad_a": 99.0,
        "dist_any_dyad_a": 99.0,
        "hydro_contacts_4p5a": 0,
        "centroid_dist_8iu_a": 99.0,
    }
    if pdbqt_str is None:
        return out_row

    with tempfile.TemporaryDirectory(prefix=f"vina_{mol_id}_") as tmpd:
        tmp = Path(tmpd)
        lig_in = tmp / "lig.pdbqt"
        lig_in.write_text(pdbqt_str)

        s_7s8o, txt_7s8o = run_vina_one("MRGPRX2_7S8O", lig_in, tmp / "out_7s8o.pdbqt", exhaustiveness)
        s_7vdh, _ = run_vina_one("MRGPRX2_7VDH", lig_in, tmp / "out_7vdh.pdbqt", exhaustiveness)
        s_chrm3, _ = run_vina_one("CHRM3_4U15", lig_in, tmp / "out_chrm3.pdbqt", exhaustiveness)
        s_hrh1, _ = run_vina_one("HRH1_3RZE", lig_in, tmp / "out_hrh1.pdbqt", exhaustiveness)

        out_row["vina_mrgprx2_7s8o"] = round(s_7s8o, 3) if s_7s8o is not None else None
        out_row["vina_mrgprx2_7vdh"] = round(s_7vdh, 3) if s_7vdh is not None else None
        out_row["vina_chrm3_4u15"] = round(s_chrm3, 3) if s_chrm3 is not None else None
        out_row["vina_hrh1_3rze"] = round(s_hrh1, 3) if s_hrh1 is not None else None

        if s_7s8o is not None and s_7vdh is not None:
            out_row["vina_mrgprx2_ens_mean"] = round(0.5 * (s_7s8o + s_7vdh), 3)
            out_row["vina_mrgprx2_ens_best"] = round(min(s_7s8o, s_7vdh), 3)
            if s_chrm3 is not None:
                # Negative means MORE favorable on MRGPRX2 than CHRM3
                out_row["sel_mrgprx2_vs_chrm3"] = round(out_row["vina_mrgprx2_ens_mean"] - s_chrm3, 3)
            if s_hrh1 is not None:
                out_row["sel_mrgprx2_vs_hrh1"] = round(out_row["vina_mrgprx2_ens_mean"] - s_hrh1, 3)

        if txt_7s8o:
            plif = extract_7s8o_plif(txt_7s8o, has_cation=len(cat_idx) > 0)
            out_row.update(plif)
            # Save top-1 3D pose on disk for strong MRGPRX2 7S8O binders (<= -7.0 kcal/mol) or benchmarks
            if (s_7s8o is not None and s_7s8o <= -7.0) or task["source_set"] in ("literature_antagonist", "cocrystal_agonist"):
                # Keep only MODEL 1 for clean compact storage
                m1 = []
                for line in txt_7s8o.splitlines():
                    m1.append(line)
                    if line.startswith("ENDMDL"):
                        break
                (POSES_DIR / f"{mol_id}_7S8O.pdbqt").write_text("\n".join(m1) + "\n")

    return out_row


def build_task_queue(exhaustiveness: int = 12) -> list[dict]:
    """Combine ALL 2,878 clinical drugs + all ChEMBL MRGPRX2 ligands + literature benchmarks."""
    tasks = []
    seen_smi = set()

    # 1. Curated literature benchmarks first
    for mid, name, src, smi in LIT_BENCHMARKS:
        m = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True) if m else smi
        seen_smi.add(can)
        tasks.append({"mol_id": mid, "pref_name": name, "source_set": src, "canonical_smiles": can, "exhaustiveness": exhaustiveness})

    # 2. All clinical Phase 3 & 4 human drugs (2,878 drugs)
    drugs_df = pd.read_csv(CURATED / "clinical_drug_library.csv")
    for _, row in drugs_df.iterrows():
        can = row["canonical_smiles"]
        if can in seen_smi:
            continue
        seen_smi.add(can)
        tasks.append({
            "mol_id": str(row["molecule_chembl_id"]),
            "pref_name": str(row["pref_name"] if pd.notna(row["pref_name"]) else ""),
            "source_set": f"clinical_phase{int(row['max_phase'])}",
            "canonical_smiles": can,
            "exhaustiveness": exhaustiveness,
        })

    # 3. Any additional ChEMBL MRGPRX2 experimentally tested molecules not already in clinical drugs
    raw_m = json.loads((RAW / "chembl_mrgprx2_activities.json").read_text())
    for rec in raw_m:
        smi = rec.get("canonical_smiles")
        cid = rec.get("molecule_chembl_id")
        if not smi or not cid:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        can = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
        if can in seen_smi:
            continue
        if m.GetNumHeavyAtoms() > 60 or m.GetNumHeavyAtoms() < 8:
            continue
        seen_smi.add(can)
        tasks.append({
            "mol_id": str(cid),
            "pref_name": str(cid),
            "source_set": "chembl_mrgprx2_benchmark",
            "canonical_smiles": can,
            "exhaustiveness": exhaustiveness,
        })

    return tasks


def main() -> None:
    exhaustiveness = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else min(17, max(4, (os.cpu_count() or 8) - 1))
    out_csv = CURATED / "docking_results_all.csv"

    tasks = build_task_queue(exhaustiveness=exhaustiveness)
    done_ids = set()
    existing_rows = []
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done_ids = set(prev["mol_id"].astype(str))
        existing_rows = prev.to_dict("records")
        print(f"[Resume] Loaded {len(done_ids):,} already-docked molecules from {out_csv.name}")

    todo = [t for t in tasks if t["mol_id"] not in done_ids]
    print(f"=== 3D Ensemble Docking Launch: {len(todo):,} molecules × 4 GPCRs = {len(todo)*4:,} AutoDock Vina runs ===")
    print(f"    Workers: {n_workers} CPU cores | Exhaustiveness: {exhaustiveness} | Total queue: {len(tasks):,}")

    t0 = time.time()
    rows = list(existing_rows)
    completed = 0

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(dock_single_molecule, t) for t in todo]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                rows.append(res)
            except Exception as e:
                print(f"  [worker err]: {e}")
            completed += 1
            if completed % 100 == 0 or completed == len(todo):
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                el = time.time() - t0
                rate = completed / max(el, 1e-3)
                eta_min = (len(todo) - completed) / max(rate, 1e-6) / 60.0
                ok_n = sum(1 for r in rows if r.get("vina_mrgprx2_7s8o") is not None)
                print(
                    f"  [{completed:4d}/{len(todo):4d} | {100*completed/max(1,len(todo)):5.1f}%] "
                    f"docked_ok={ok_n:,} | rate={rate:.2f} mol/s ({rate*4:.1f} Vina/s) | "
                    f"elapsed={el/60:.1f}m | ETA={eta_min:.1f}m",
                    flush=True,
                )

    df_final = pd.DataFrame(rows)
    df_final.to_csv(out_csv, index=False)
    print(f"\n=== 3D ENSEMBLE DOCKING COMPLETE in {(time.time()-t0)/60:.1f} min! Saved {len(df_final):,} molecules to {out_csv} ===")


if __name__ == "__main__":
    main()
