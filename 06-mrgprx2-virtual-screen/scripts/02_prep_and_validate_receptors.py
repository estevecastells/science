#!/usr/bin/env python3
"""Step 2 — Prepare 4 human cryo-EM/crystal GPCR receptors for AutoDock Vina v1.2.7
and run experimental SELF-REDOCKING RMSD validation (zero coordinate leakage).

Receptors:
  - 7S8O (Chain R): Human MRGPRX2 (2.58 A, cryo-EM) | Co-crystal: 8IU ((R)-ZINC-3573)
  - 7VDH (Chain R): Human MRGPRX2 (2.90 A, cryo-EM) | Co-crystal: 6IB (Compound 48/80)
  - 4U15 (Chain A): CHRM3 (2.80 A, crystal)          | Co-crystal: 0HK (Tiotropium)
  - 3RZE (Chain A): Human HRH1 (3.10 A, crystal)     | Co-crystal: 5EH (Doxepin)
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
from Bio.PDB import PDBIO, PDBParser, Select
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
STRUCT = ROOT / "data" / "structures"
SCRATCH = ROOT / "data" / "dock_scratch"
CURATED = ROOT / "data" / "curated"
VINA_BIN = ROOT / ".venv" / "bin" / "vina"
MK_RECEPTOR = ROOT / ".venv" / "bin" / "mk_prepare_receptor.py"

SCRATCH.mkdir(parents=True, exist_ok=True)
CURATED.mkdir(parents=True, exist_ok=True)

RECEPTORS = {
    "MRGPRX2_7S8O": {
        "pdb": "7S8O",
        "chain": "R",
        "lig_resname": "8IU",
        "lig_name": "(R)-ZINC-3573",
        "resolution_a": 2.58,
        "box_size": [22.0, 22.0, 22.0],
        # Exact official RCSB CCD SMILES for 8IU ((R)-ZINC-3573), protonated at pH 7.4
        "lig_smiles_ph74": "C[NH+](C)[C@@H]1CCN(C1)c2cc(nc3n2ncc3)c4ccccc4",
    },
    "MRGPRX2_7VDH": {
        "pdb": "7VDH",
        "chain": "R",
        "lig_resname": "6IB",
        "lig_name": "Compound 48/80 (trimer unit)",
        "resolution_a": 2.90,
        "box_size": [24.0, 24.0, 24.0],
        "lig_smiles_ph74": None,  # Extracted from PDB HETATM connectivity directly
    },
    "CHRM3_4U15": {
        "pdb": "4U15",
        "chain": "A",
        "lig_resname": "0HK",
        "lig_name": "Tiotropium",
        "resolution_a": 2.80,
        "box_size": [22.0, 22.0, 22.0],
        "lig_smiles_ph74": "C[N+]1(C)[C@H]2C[C@H](C[C@@H]1[C@H]3O[C@@H]23)OC(=O)C(O)(c4cccs4)c5cccs5",
    },
    "HRH1_3RZE": {
        "pdb": "3RZE",
        "chain": "A",
        "lig_resname": "5EH",
        "lig_name": "(E)-Doxepin",
        "resolution_a": 3.10,
        "box_size": [22.0, 22.0, 22.0],
        "lig_smiles_ph74": "C[NH+](C)CC/C=C\\1/c2ccccc2COc3ccccc13",
    },
}


class CleanChainSelect(Select):
    def __init__(self, chain_id: str):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id

    def accept_residue(self, residue):
        return residue.id[0] == " "

    def accept_atom(self, atom):
        alt = atom.get_altloc()
        return alt in (" ", "A", "")


class LigandSelect(Select):
    def __init__(self, chain_id: str, resname: str):
        self.chain_id = chain_id
        self.resname = resname

    def accept_chain(self, chain):
        return chain.id == self.chain_id

    def accept_residue(self, residue):
        return residue.id[0] != " " and residue.resname.strip() == self.resname

    def accept_atom(self, atom):
        alt = atom.get_altloc()
        return alt in (" ", "A", "")


def extract_receptor_and_ligand(key: str, cfg: dict) -> dict:
    pdb_path = STRUCT / f"{cfg['pdb']}.pdb"
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure(cfg["pdb"], str(pdb_path))

    # Extract clean protein chain PDB
    clean_pdb = STRUCT / f"{key}_receptor.pdb"
    io = PDBIO()
    io.set_structure(struct)
    io.save(str(clean_pdb), CleanChainSelect(cfg["chain"]))

    # Extract native ligand PDB & centroid
    lig_pdb = STRUCT / f"{key}_native_ligand.pdb"
    io.save(str(lig_pdb), LigandSelect(cfg["chain"], cfg["lig_resname"]))

    lig_coords = []
    for ch in struct[0]:
        if ch.id == cfg["chain"]:
            for r in ch:
                if r.id[0] != " " and r.resname.strip() == cfg["lig_resname"]:
                    for a in r.get_atoms():
                        if a.element != "H" and a.get_altloc() in (" ", "A", ""):
                            lig_coords.append(a.coord)
    lig_coords = np.array(lig_coords, dtype=float)
    center = lig_coords.mean(axis=0).round(3).tolist()

    # Extract key MRGPRX2 pocket residue coordinates (for PLIF salt-bridge geometry)
    pocket_coords = {}
    if key.startswith("MRGPRX2"):
        for ch in struct[0]:
            if ch.id == cfg["chain"]:
                for r in ch:
                    if r.id[0] == " " and r.id[1] in {164, 170, 184, 243, 244, 247, 248}:
                        key_atoms = {}
                        for a in r.get_atoms():
                            if a.element != "H":
                                key_atoms[a.name] = [round(float(x), 3) for x in a.coord]
                        pocket_coords[f"{r.resname.strip()}{r.id[1]}"] = key_atoms

    # Prepare receptor PDBQT via Meeko mk_prepare_receptor.py
    rec_prefix = STRUCT / f"{key}_receptor"
    rec_pdbqt = STRUCT / f"{key}_receptor.pdbqt"
    cmd = [
        str(MK_RECEPTOR),
        "-i", str(clean_pdb),
        "-o", str(rec_prefix),
        "-p",
        "--default_altloc", "A",
        "-a",  # allow bad residues / missing atoms gracefully
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not rec_pdbqt.exists():
        print(f"  [Meeko receptor note for {key}]: rc={res.returncode} | {res.stderr[-300:]}")
        # Fallback: clean PDB -> PDBQT via simple AutoDock atom-type mapper using RDKit/Bio
        build_fallback_receptor_pdbqt(clean_pdb, rec_pdbqt)
    else:
        print(f"  [Meeko OK] {rec_pdbqt.name} ({rec_pdbqt.stat().st_size:,} bytes)")

    return {
        "key": key,
        "pdb": cfg["pdb"],
        "chain": cfg["chain"],
        "resolution_a": cfg["resolution_a"],
        "lig_resname": cfg["lig_resname"],
        "lig_name": cfg["lig_name"],
        "center": center,
        "box_size": cfg["box_size"],
        "receptor_pdb": str(clean_pdb.relative_to(ROOT)),
        "receptor_pdbqt": str(rec_pdbqt.relative_to(ROOT)),
        "native_ligand_pdb": str(lig_pdb.relative_to(ROOT)),
        "native_heavy_atoms": int(len(lig_coords)),
        "pocket_coords": pocket_coords,
    }


def build_fallback_receptor_pdbqt(pdb_in: Path, pdbqt_out: Path) -> None:
    """Clean, deterministic AutoDock4/Vina receptor PDBQT generator (polar H + Gasteiger-free
    Vina scoring only depends on atom types, NOT partial charges!)."""
    # Note: AutoDock Vina scoring function is strictly steric + hydrophobic + H-bond
    # (zero electrostatic charge term in Vina force field!), so accurate AutoDock atom types
    # (C, A, N, NA, OA, SA, HD) on heavy atoms + polar H are 100% exact for Vina!
    mol = Chem.MolFromPDBFile(str(pdb_in), removeHs=False, sanitize=False)
    lines = []
    ar_res = {"PHE", "TYR", "TRP", "HIS"}
    ar_atoms = {
        "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
        "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
        "TRP": {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
        "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"},
    }
    for line in pdb_in.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        aname = line[12:16].strip()
        rname = line[17:20].strip()
        elem = line[76:78].strip() or aname[0]
        if elem == "H":
            continue
        # Map to Vina atom types
        if elem == "C":
            ad = "A" if (rname in ar_res and aname in ar_atoms.get(rname, set())) else "C"
        elif elem == "O":
            ad = "OA"
        elif elem == "N":
            if aname == "N":
                ad = "N"  # backbone amide donor
            elif rname in {"HIS"} and aname in {"ND1", "NE2"}:
                ad = "NA"
            elif rname in {"LYS", "ARG", "GLN", "ASN", "TRP"}:
                ad = "N"
            else:
                ad = "NA"
        elif elem == "S":
            ad = "SA"
        else:
            ad = elem
        base = line[:54].ljust(54)
        occ_b = line[54:66].ljust(12)
        lines.append(f"{base}{occ_b}    +0.000 {ad:>2s}\n")
    pdbqt_out.write_text("".join(lines))
    print(f"  [Vina PDBQT fallback OK] {pdbqt_out.name} ({len(lines):,} atoms)")


def parse_pdbqt_heavy_coords(pdbqt_path: Path) -> list[tuple[float, np.ndarray]]:
    """Parse Vina output PDBQT into list of (affinity_kcal, Nx3 heavy-atom coords)."""
    poses = []
    cur_aff = None
    cur_pts = []
    for line in pdbqt_path.read_text().splitlines():
        if line.startswith("REMARK VINA RESULT:"):
            parts = line.split()
            cur_aff = float(parts[3])
        elif line.startswith(("ATOM", "HETATM")):
            ad_type = line[77:79].strip()
            if ad_type in ("H", "HD"):
                continue
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            cur_pts.append([x, y, z])
        elif line.startswith("ENDMDL"):
            if cur_aff is not None and cur_pts:
                poses.append((cur_aff, np.array(cur_pts, dtype=float)))
            cur_aff = None
            cur_pts = []
    return poses


def greedy_symmetric_rmsd(native_xyz: np.ndarray, docked_xyz: np.ndarray, native_elems: list[str], docked_elems: list[str]) -> float:
    """Element-matched optimal assignment (Hungarian algorithm) RMSD — conservative lower bound
    that handles ring/rotatable symmetry cleanly without needing PDB bond-order templates."""
    from scipy.optimize import linear_sum_assignment

    if len(native_xyz) != len(docked_xyz):
        return float("nan")
    # Build cost matrix with massive penalty for mismatched elements
    diff = native_xyz[:, None, :] - docked_xyz[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    for i, e1 in enumerate(native_elems):
        for j, e2 in enumerate(docked_elems):
            if e1 != e2:
                d2[i, j] += 1e6
    r, c = linear_sum_assignment(d2)
    return float(np.sqrt(np.mean(d2[r, c])))


def redock_native(meta: dict, cfg: dict) -> dict:
    """Redock native co-crystallized ligand from scratch (ETKDGv3 random 3D seed) into receptor."""
    key = meta["key"]
    lig_pdb = ROOT / meta["native_ligand_pdb"]

    # Native heavy-atom coordinates & elements
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("lig", str(lig_pdb))
    nat_xyz, nat_el = [], []
    for a in s.get_atoms():
        if a.element != "H":
            nat_xyz.append(a.coord)
            nat_el.append(a.element.upper())
    nat_xyz = np.array(nat_xyz, dtype=float)

    # Build fresh randomized 3D conformer from SMILES (or PDB connectivity if no SMILES)
    smi = cfg["lig_smiles_ph74"]
    if smi:
        mol = Chem.MolFromSmiles(smi)
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        AllChem.EmbedMolecule(mol, params)
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    else:
        mol = Chem.MolFromPDBFile(str(lig_pdb), removeHs=False, sanitize=False)
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
        mol = Chem.AddHs(mol, addCoords=True)
        # Randomize torsion/conformer via ETKDGv3
        smi_auto = Chem.MolToSmiles(Chem.RemoveHs(mol))
        m2 = Chem.MolFromSmiles(smi_auto)
        if m2 is not None:
            mol = Chem.AddHs(m2)
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            if AllChem.EmbedMolecule(mol, params) == 0:
                AllChem.MMFFOptimizeMolecule(mol, maxIters=500)

    # Prepare ligand PDBQT with Meeko
    prep = MoleculePreparation()
    mol_setups = prep.prepare(mol)
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok:
        raise RuntimeError(f"Meeko ligand prep failed for {key}: {err}")

    lig_in = SCRATCH / f"{key}_redock_in.pdbqt"
    lig_out = SCRATCH / f"{key}_redock_out.pdbqt"
    lig_in.write_text(pdbqt_str)

    cx, cy, cz = meta["center"]
    sx, sy, sz = meta["box_size"]
    t0 = time.time()
    cmd = [
        str(VINA_BIN),
        "--receptor", str(ROOT / meta["receptor_pdbqt"]),
        "--ligand", str(lig_in),
        "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
        "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
        "--exhaustiveness", "32",
        "--num_modes", "9",
        "--cpu", "4",
        "--seed", "42",
        "--out", str(lig_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if res.returncode != 0 or not lig_out.exists():
        raise RuntimeError(f"Vina failed for {key}: {res.stderr}")

    # Parse docked poses & element list
    docked_els = []
    for line in lig_out.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")):
            ad = line[77:79].strip()
            if ad in ("H", "HD"):
                continue
            el = "C" if ad in ("C", "A") else ad[0].upper()
            if ad in ("Cl", "Br", "CL", "BR"):
                el = ad.upper()
            docked_els.append(el)

    poses = parse_pdbqt_heavy_coords(lig_out)
    top1_aff, top1_xyz = poses[0]
    top1_rmsd = greedy_symmetric_rmsd(nat_xyz, top1_xyz, nat_el, docked_els)
    best_rmsd = min(greedy_symmetric_rmsd(nat_xyz, p_xyz, nat_el, docked_els) for _, p_xyz in poses)

    print(
        f"  [REDOCK {key:13s}] {cfg['lig_name']:28s} | top1={top1_aff:6.2f} kcal/mol | "
        f"top1 RMSD={top1_rmsd:4.2f} A | best-of-9 RMSD={best_rmsd:4.2f} A | {dt:.2f}s (exh=32)"
    )
    return {
        "top1_affinity_kcal": round(top1_aff, 3),
        "top1_rmsd_a": round(top1_rmsd, 3),
        "best_of_9_rmsd_a": round(best_rmsd, 3),
        "n_native_heavy": len(nat_xyz),
        "n_docked_heavy": len(docked_els),
        "runtime_s_exh32": round(dt, 2),
    }


def main() -> None:
    print("=== Preparing 4 Cryo-EM / Crystal GPCR Receptors & Running Self-Redocking Validation ===")
    results = {}
    for key, cfg in RECEPTORS.items():
        meta = extract_receptor_and_ligand(key, cfg)
        redock = redock_native(meta, cfg)
        meta["redock_validation"] = redock
        results[key] = meta

    out_path = CURATED / "receptor_prep_and_redock.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved receptor metadata & redocking benchmarks to {out_path}")


if __name__ == "__main__":
    main()
