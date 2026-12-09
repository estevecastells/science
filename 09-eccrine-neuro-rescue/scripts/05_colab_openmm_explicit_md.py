#!/usr/bin/env python3
"""
Module 05 — Colab GPU Worker for Explicit-Solvent All-Atom Molecular Dynamics (`OpenMM` CUDA)
on Top Axis B Complexes (`09-eccrine-neuro-rescue`).

Runs 12 x 20.0 ns = 240.0 ns total real all-atom explicit-solvent (TIP3P-FB + 0.15 M NaCl)
GPU Molecular Dynamics using Amber14 (protein) + OpenFF 2.1.0 Sage (small molecules) on Colab A100/L4:
  - Soft transmembrane C-alpha scaffold restraints (2.0 kcal/mol/A^2 outside pocket, 0.5 kcal/mol/A^2 on
    pocket C-alpha; 100% of protein sidechains, waters, ions, and ligands completely UNRESTRAINED).
  - Directly tests:
    (1) Stereospecific EP262 @ MRGPRX2 Subpocket-2 clash relaxation (raw Boltz-2 vs equilibrated MD)
    (2) Experimental co-crystal controls ((R)-ZINC-3573 @ MRGPRX2, LY2119620 @ CHRM2+ACh, AZ8838 @ PAR2)
    (3) Top CHRM3-clean topical/repurposed MRGPRX2 & PAR2 hits vs negative non-binder decoy
    (4) Paired CHRM3+ACh+PAM vs cardiac CHRM2+ACh+PAM vestibule residence & selectivity

Outputs:
  - `/content/openmm_md_summary.json`
  - `/content/openmm_md_trajectories.csv` (200 frames x 12 complexes)
  - `/content/openmm_md_final_pdbs.tar.gz` (equilibrated 3D receptor+ligand PDBs for Web 3Dmol.js viewer)
"""
from __future__ import annotations

import json
import math
import os
os.environ["MPLBACKEND"] = "Agg"
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CONFIG_PATH = Path("/content/md_targets_config.json")
CIFS_DIR = Path("/content/boltz2_rescue_all_cifs")
MD_WORK = Path("/content/openmm_md_work")
SUMMARY_JSON = Path("/content/openmm_md_summary.json")
TRAJ_CSV = Path("/content/openmm_md_trajectories.csv")
FINAL_PDBS_TAR = Path("/content/openmm_md_final_pdbs.tar.gz")


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return obj


def parse_boltz_cif(cif_path: Path) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Return (protein_atoms, {chain_id: ligand_heavy_atoms}) from Boltz-2 mmCIF."""
    prot: list[dict[str, Any]] = []
    ligs: dict[str, list[dict[str, Any]]] = {}
    cols: list[str] = []
    in_loop = False
    for raw in cif_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line == "loop_":
            cols = []
            in_loop = False
            continue
        if line.startswith("_atom_site."):
            cols.append(line.split(".", 1)[1])
            in_loop = True
            continue
        if in_loop:
            if not line or line.startswith("#") or line.startswith("_") or line.startswith("loop_"):
                if prot or ligs:
                    break
                in_loop = False
                continue
            parts = line.split()
            if len(parts) < len(cols):
                continue
            rec = dict(zip(cols, parts))
            elem = rec.get("type_symbol", "").upper()
            if elem == "H":
                continue
            ch = rec.get("label_asym_id", rec.get("auth_asym_id", "A"))
            seq_s = rec.get("label_seq_id", rec.get("auth_seq_id", "1"))
            seq_i = int(seq_s) if seq_s.lstrip("-").isdigit() else 1
            item = {
                "group": rec.get("group_PDB", "ATOM"),
                "chain": ch,
                "resname": rec.get("label_comp_id", "UNK"),
                "resnum": seq_i,
                "atom": rec.get("label_atom_id", "C"),
                "elem": elem,
                "x": float(rec["Cartn_x"]),
                "y": float(rec["Cartn_y"]),
                "z": float(rec["Cartn_z"]),
            }
            if ch == "A":
                prot.append(item)
            else:
                ligs.setdefault(ch, []).append(item)
    return prot, ligs


def write_protein_pdb(prot_atoms: list[dict[str, Any]], pdb_path: Path) -> None:
    lines = []
    for idx, a in enumerate(prot_atoms, 1):
        an = a["atom"]
        an_fmt = f" {an:<3s}" if len(an) < 4 else f"{an:<4s}"
        lines.append(
            f"ATOM  {idx:5d} {an_fmt} {a['resname']:>3s} A{a['resnum']:4d}    "
            f"{a['x']:8.3f}{a['y']:8.3f}{a['z']:8.3f}  1.00  0.00          {a['elem']:>2s}"
        )
    lines.append("END")
    pdb_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_3d_stereochemistry(mol_with_h: Any, input_smiles: str) -> dict[str, Any]:
    """
    Verify that 3D coordinates of a rebuilt RDKit ligand faithfully preserve every explicitly assigned
    tetrahedral (R/S), ring cis/trans, and double-bond (E/Z) stereoelement from `input_smiles`,
    while permitting unassigned/racemic centers (`?`), unassigned alkenes, and symmetric non-stereogenic
    cage bridgeheads (e.g., adamantane in Adapalene).

    Uses exact graph-automorphism-aware stereochemical isomorphism (`GetSubstructMatches(..., useChirality=True)`
    on equal-atom/equal-bond graphs after `AssignStereochemistryFrom3D` + `AssignStereochemistry(cleanIt=True)`).
    Catches Boltz-2 diffusion inversions observed when `--use_potentials` is omitted
    (70/111 = 63.1% tetrahedral R/S inversion rate across fully-assigned chiral complexes).
    """
    from rdkit import Chem

    tmpl = Chem.MolFromSmiles(input_smiles)
    assert tmpl is not None, f"Invalid SMILES: {input_smiles}"
    frags = Chem.GetMolFrags(tmpl, asMols=True)
    if len(frags) > 1:
        tmpl = max(frags, key=lambda m: m.GetNumHeavyAtoms())

    Chem.AssignStereochemistry(tmpl, cleanIt=True, force=True)
    cc_exp = Chem.FindMolChiralCenters(tmpl, includeUnassigned=True)
    n_tot = len(cc_exp)
    n_unassigned = sum(1 for _, c in cc_exp if c == "?")
    has_ring_stereo = any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in tmpl.GetAtoms()) and (n_tot == 0)
    has_explicit_ez = any(b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ) for b in tmpl.GetBonds())

    m3 = Chem.Mol(mol_with_h)
    Chem.AssignStereochemistryFrom3D(m3, replaceExistingTags=True)
    m3_noh = Chem.RemoveHs(m3)
    Chem.AssignStereochemistryFrom3D(m3_noh, replaceExistingTags=True)
    Chem.AssignStereochemistry(m3_noh, cleanIt=True, force=True)
    cc_got = Chem.FindMolChiralCenters(m3_noh, includeUnassigned=True)

    def _strip_ez_mol(m: Any) -> Any:
        mc = Chem.Mol(m)
        for b in mc.GetBonds():
            b.SetStereo(Chem.BondStereo.STEREONONE)
        return mc

    same_graph = (
        m3_noh.GetNumAtoms() == tmpl.GetNumAtoms()
        and m3_noh.GetNumBonds() == tmpl.GetNumBonds()
        and len(m3_noh.GetSubstructMatches(tmpl, uniquify=False, useChirality=False)) > 0
    )
    ok = bool(
        same_graph
        and len(m3_noh.GetSubstructMatches(tmpl, uniquify=False, useChirality=True)) > 0
    )
    ez_stripped_ok = bool(
        same_graph
        and len(_strip_ez_mol(m3_noh).GetSubstructMatches(_strip_ez_mol(tmpl), uniquify=False, useChirality=True)) > 0
    )

    exp_iso = Chem.MolToSmiles(tmpl, isomericSmiles=True, canonical=True)
    got_iso = Chem.MolToSmiles(m3_noh, isomericSmiles=True, canonical=True)

    if ok:
        if n_tot == 0:
            status = "achiral_exact_match"
        elif n_unassigned > 0:
            status = "racemic_unassigned_folded_3d"
        else:
            status = "exact_3d_stereo_match"
    elif not same_graph:
        status = "graph_topology_mismatch"
    elif ez_stripped_ok and has_explicit_ez:
        status = "ez_double_bond_mismatch"
    elif has_ring_stereo:
        status = "ring_cis_trans_inversion"
    else:
        status = "tetrahedral_chiral_inversion"

    return {
        "stereo_ok": bool(ok),
        "status": status,
        "expected_chiral_centers": [[int(i), str(c)] for i, c in cc_exp],
        "observed_chiral_centers": [[int(i), str(c)] for i, c in cc_got],
        "expected_isomeric_smiles": exp_iso,
        "observed_isomeric_smiles": got_iso,
    }


def build_3d_rdkit_ligand_from_cif(
    lig_atoms: list[dict[str, Any]],
    smiles: str,
    resname: str = "LIG",
    require_3d_stereo_match: bool = True,
) -> tuple[Any, str]:
    """
    Transfer exact 3D heavy-atom coordinates from Boltz-2 CIF onto the stereospecific RDKit molecule
    and add explicit 3D hydrogens. Uses distance-based connectivity + MCS / bond-order assignment,
    enforcing BOTH covalent topology isomorphism AND 3D stereochemical fidelity (`require_3d_stereo_match=True`).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    tmpl = Chem.MolFromSmiles(smiles)
    assert tmpl is not None, f"Invalid SMILES: {smiles}"
    # Desalt if needed
    frags = Chem.GetMolFrags(tmpl, asMols=True)
    if len(frags) > 1:
        tmpl = max(frags, key=lambda m: m.GetNumHeavyAtoms())

    # Build a 3D XYZ-inferred RWMol from Boltz-2 CIF heavy atoms using covalent radii
    pt = Chem.GetPeriodicTable()
    coords = np.array([[a["x"], a["y"], a["z"]] for a in lig_atoms], dtype=float)
    elems = [a["elem"].capitalize() for a in lig_atoms]
    n = len(lig_atoms)
    cov_r = [pt.GetRcovalent(pt.GetAtomicNumber(e)) for e in elems]

    def _build_mol3d(tol: float) -> Any:
        rw = Chem.RWMol()
        for el in elems:
            rw.AddAtom(Chem.Atom(el))
        for i in range(n):
            for j in range(i + 1, n):
                d = float(np.linalg.norm(coords[i] - coords[j]))
                if 0.6 < d <= (cov_r[i] + cov_r[j] + tol):
                    rw.AddBond(i, j, Chem.BondType.SINGLE)
        m3 = rw.GetMol()
        conf = Chem.Conformer(n)
        for i in range(n):
            conf.SetAtomPosition(i, coords[i].tolist())
        m3.AddConformer(conf, assignId=True)
        return m3

    # Assign exact bond orders & formal charges from stereospecific SMILES template!
    # CRITICAL TOPOLOGY GUARD (v1.1 fix for ACh methyl-methyl compression -> aziridinium artifact):
    # Try tighter covalent tolerances first, require exact heavy-atom bond count match before
    # AssignBondOrdersFromTemplate, fall back to direct template graph coordinate transfer,
    # and strictly assert exact total atom count, bond count, and connectivity SMILES isomorphism!
    tmpl_h = Chem.AddHs(tmpl)
    exp_n_atoms = tmpl_h.GetNumAtoms()
    exp_n_bonds = tmpl_h.GetNumBonds()
    exp_heavy_bonds = tmpl.GetNumBonds()
    exp_conn_smi = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(tmpl, isomericSmiles=False)), isomericSmiles=False)

    def _topology_matches(m_with_h: Any) -> bool:
        if m_with_h is None:
            return False
        if m_with_h.GetNumAtoms() != exp_n_atoms or m_with_h.GetNumBonds() != exp_n_bonds:
            return False
        try:
            m_noh = Chem.RemoveHs(m_with_h)
            if m_noh.GetNumHeavyAtoms() != tmpl.GetNumHeavyAtoms() or m_noh.GetNumBonds() != exp_heavy_bonds:
                return False
            got_smi = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(m_noh, isomericSmiles=False)), isomericSmiles=False)
            return got_smi == exp_conn_smi
        except Exception:
            return False

    mol_h = None
    method = ""
    last_exc: Exception | None = None
    for tol in (0.15, 0.20, 0.25, 0.30, 0.42):
        mol_3d = _build_mol3d(tol)
        # Path A: Exact heavy-bond-count match -> AssignBondOrdersFromTemplate
        if mol_3d.GetNumBonds() == exp_heavy_bonds:
            try:
                matched = AllChem.AssignBondOrdersFromTemplate(tmpl, mol_3d)
                Chem.SanitizeMol(matched)
                Chem.AssignStereochemistryFrom3D(matched, replaceExistingTags=True)
                cand_h = Chem.AddHs(matched, addCoords=True)
                if _topology_matches(cand_h):
                    mol_h = cand_h
                    method = f"AssignBondOrdersFromTemplate(tol={tol})"
                    break
            except Exception as exc:
                last_exc = exc
        # Path B: Skeleton subgraph match transferring 3D coords directly onto intact tmpl graph
        # (guaranteed immune to spurious extra bonds from compressed nonbonded contacts!)
        try:
            q_tmpl = Chem.Mol(tmpl)
            for b in q_tmpl.GetBonds():
                b.SetBondType(Chem.BondType.SINGLE)
                b.SetIsAromatic(False)
            for a in q_tmpl.GetAtoms():
                a.SetIsAromatic(False)
                a.SetFormalCharge(0)
            hit = mol_3d.GetSubstructMatch(q_tmpl)
            if len(hit) == tmpl.GetNumHeavyAtoms():
                mol_copy = Chem.Mol(tmpl)
                c2 = Chem.Conformer(mol_copy.GetNumAtoms())
                for tmpl_idx, cif_idx in enumerate(hit):
                    c2.SetAtomPosition(tmpl_idx, coords[cif_idx].tolist())
                mol_copy.AddConformer(c2, assignId=True)
                Chem.SanitizeMol(mol_copy)
                Chem.AssignStereochemistryFrom3D(mol_copy, replaceExistingTags=True)
                cand_h = Chem.AddHs(mol_copy, addCoords=True)
                if _topology_matches(cand_h):
                    mol_h = cand_h
                    method = f"SkeletonSubstructMatch(tol={tol})"
                    break
        except Exception as exc:
            last_exc = exc
    if mol_h is None or not _topology_matches(mol_h):
        raise RuntimeError(
            f"Covalent topology verification failed for {len(lig_atoms)} CIF heavy atoms vs SMILES "
            f"({tmpl.GetNumHeavyAtoms()} heavy, {exp_n_atoms} total, {exp_n_bonds} bonds): {smiles} ({last_exc})"
        )

    # CRITICAL 3D STEREOCHEMISTRY GUARD (v1.1 fix for Boltz-2 diffusion chiral inversions without --use_potentials):
    if require_3d_stereo_match:
        st_chk = verify_3d_stereochemistry(mol_h, smiles)
        if not st_chk["stereo_ok"]:
            raise RuntimeError(
                f"3D stereochemistry verification failed ({st_chk['status']}): expected chiral centers "
                f"{st_chk['expected_chiral_centers']} ({st_chk['expected_isomeric_smiles']}) vs observed 3D "
                f"{st_chk['observed_chiral_centers']} ({st_chk['observed_isomeric_smiles']}). "
                f"Re-run Boltz-2 with --use_potentials before OpenMM MD."
            )

    # Set PDB residue info cleanly
    for idx, atom in enumerate(mol_h.GetAtoms()):
        mi = Chem.AtomPDBResidueInfo()
        mi.SetName(f"{atom.GetSymbol()}{idx+1:<3d}"[:4])
        mi.SetResidueName(resname)
        mi.SetResidueNumber(1)
        mi.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(mi)
    return mol_h, method


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (rmsd, R, t) aligning P onto Q."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    Pc = P - cP
    Qc = Q - cQ
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ S @ Vt
    P_al = Pc @ R + cQ
    return float(np.sqrt(((P_al - Q) ** 2).sum(axis=1).mean())), R, cQ - cP @ R


def compute_nonbonded_interaction_kcal(
    pos_nm: np.ndarray,
    prot_idx: np.ndarray,
    lig_idx: np.ndarray,
    charges: np.ndarray,
    sigmas: np.ndarray,
    epsilons: np.ndarray,
    box_diag_nm: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """
    Compute exact protein-ligand nonbonded interaction enthalpy (kcal/mol):
      - LJ vdW (4*eps*[(sig/r)^12 - (sig/r)^6])
      - Distance-dependent solvent-screened Coulomb (eps_r = 4 * r_A, standard MM/PBSA-proxy screening)
    """
    P = pos_nm[prot_idx]  # (Np, 3) nm
    L = pos_nm[lig_idx]   # (Nl, 3) nm
    diff = P[:, None, :] - L[None, :, :]
    if box_diag_nm is not None:
        diff = diff - np.round(diff / box_diag_nm[None, None, :]) * box_diag_nm[None, None, :]
    r2 = np.sum(diff * diff, axis=-1)
    r = np.sqrt(np.maximum(r2, 1e-8))
    # Mask within 1.2 nm cutoff
    mask = r < 1.2
    if not np.any(mask):
        return 0.0, 0.0, 0.0
    pi, li = np.where(mask)
    rm = r[pi, li]
    sig_ij = 0.5 * (sigmas[prot_idx[pi]] + sigmas[lig_idx[li]])
    eps_ij = np.sqrt(epsilons[prot_idx[pi]] * epsilons[lig_idx[li]])
    sr = sig_ij / rm
    sr6 = sr ** 6
    e_vdw_kj = float(np.sum(4.0 * eps_ij * (sr6 * sr6 - sr6)))

    # Coulomb constant in kJ*nm/(mol*e^2) = 138.935458; screened with eps_eff = 4.0 * (r_nm * 10)
    qq = charges[prot_idx[pi]] * charges[lig_idx[li]]
    eps_eff = np.maximum(4.0 * (rm * 10.0), 4.0)
    e_elec_kj = float(np.sum(138.935458 * qq / (eps_eff * rm)))
    kcal = 1.0 / 4.184
    return round(e_vdw_kj * kcal, 2), round(e_elec_kj * kcal, 2), round((e_vdw_kj + e_elec_kj) * kcal, 2)


def run_one_md(job: dict[str, Any], prod_ns: float = 20.0) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit
    from openff.toolkit.topology import Molecule as OFFMolecule
    from openmmforcefields.generators import SystemGenerator
    from pdbfixer import PDBFixer

    jid = job["job_id"]
    wdir = MD_WORK / jid
    wdir.mkdir(parents=True, exist_ok=True)
    cif_p = CIFS_DIR / f"{jid}.cif"
    assert cif_p.exists(), f"Missing CIF: {cif_p}"

    t0 = time.perf_counter()
    print(f"\n[MD] === {jid} ({job['receptor']} + {job['ligand_name']}, ternary={job['is_ternary']}, prod={prod_ns} ns) ===", flush=True)
    prot_atoms, lig_dict = parse_boltz_cif(cif_p)

    # Pre-MD raw Boltz-2 clash audit (heavy atoms only)
    cand_chain = "C" if job["is_ternary"] else "B"
    raw_prot_xyz = np.array([[a["x"], a["y"], a["z"]] for a in prot_atoms], dtype=float)
    raw_cand_xyz = np.array([[a["x"], a["y"], a["z"]] for a in lig_dict[cand_chain]], dtype=float)
    raw_dmat = np.linalg.norm(raw_prot_xyz[:, None, :] - raw_cand_xyz[None, :, :], axis=-1)
    pre_min_dist = round(float(raw_dmat.min()), 3)
    pre_clash_2p0 = int((raw_dmat < 2.0).sum())
    pre_clash_2p5 = int((raw_dmat < 2.5).sum())

    # 1. Fix protein & add hydrogens at pH 7.4
    raw_pdb = wdir / "prot_raw.pdb"
    write_protein_pdb(prot_atoms, raw_pdb)
    fixer = PDBFixer(filename=str(raw_pdb))
    fixer.findMissingResidues()
    fixer.missingResidues = {}  # Boltz-2 already built full chain A
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)

    # 2. Build 3D OpenFF ligand molecule(s) directly from Boltz-2 CIF coordinates
    off_mols = []
    lig_top_pos: list[tuple[str, Any, Any]] = []
    charge_method = "openff_nagl_or_am1bcc"
    if job["is_ternary"]:
        mol_ach, _ = build_3d_rdkit_ligand_from_cif(lig_dict["B"], job["co_ligand_smiles"], resname="ACH")
        off_ach = OFFMolecule.from_rdkit(mol_ach, allow_undefined_stereo=True)
        off_ach.name = "ACH"
        off_mols.append(off_ach)
        lig_top_pos.append(("ACH", off_ach.to_topology().to_openmm(), off_ach.conformers[0].to_openmm()))

    mol_cand, match_method = build_3d_rdkit_ligand_from_cif(lig_dict[cand_chain], job["smiles"], resname="LIG")
    off_cand = OFFMolecule.from_rdkit(mol_cand, allow_undefined_stereo=True)
    off_cand.name = "LIG"
    # Pre-assign fast partial charges (try nagl -> am1bcc -> gasteiger)
    for m_off in off_mols + [off_cand]:
        assigned = False
        for cm in ("openff-gnn-am1bcc-0.1.0-rc.3.pt", "am1bcc", "gasteiger"):
            try:
                if cm.endswith(".pt"):
                    m_off.assign_partial_charges(partial_charge_method=cm)
                    charge_method = "NAGL_GNN_AM1BCC"
                else:
                    m_off.assign_partial_charges(partial_charge_method=cm)
                    charge_method = cm.upper()
                assigned = True
                break
            except Exception:
                continue
        if not assigned:
            raise RuntimeError(f"Failed to assign partial charges for {jid}")

    off_mols.append(off_cand)
    lig_top_pos.append(("LIG", off_cand.to_topology().to_openmm(), off_cand.conformers[0].to_openmm()))

    # 3. Combine receptor + ligand(s) into OpenMM Modeller, align along principal axes (proper SO(3) rotation, det=+1)
    #    so we use a tight orthorhombic box with exact 0.9 nm water padding on ALL 6 faces (cutting wasted cubic corner waters by ~2.1x!)
    modeller = app.Modeller(fixer.topology, fixer.positions)
    for _, ltop, lpos in lig_top_pos:
        modeller.add(ltop, lpos)

    def _pos_nm_arr(pos_obj: Any) -> np.ndarray:
        vals = pos_obj.value_in_unit(unit.nanometer)
        if isinstance(vals, np.ndarray):
            return np.asarray(vals, dtype=float).reshape(-1, 3)
        return np.array([[p[0], p[1], p[2]] for p in vals], dtype=float)

    solute_nm = _pos_nm_arr(modeller.positions)
    solute_c0 = solute_nm.mean(axis=0)
    solute_centered = solute_nm - solute_c0
    _, _, vt_pca = np.linalg.svd(solute_centered, full_matrices=False)
    R_pca = vt_pca.T
    if np.linalg.det(R_pca) < 0:
        R_pca[:, -1] *= -1.0
    solute_rot = solute_centered @ R_pca
    lo_rot = solute_rot.min(axis=0)
    hi_rot = solute_rot.max(axis=0)
    pad_nm = 0.9
    box_vec_nm = (hi_rot - lo_rot) + (2.0 * pad_nm)
    shift_to_center = (0.5 * box_vec_nm) - (0.5 * (lo_rot + hi_rot))
    solute_in_box = solute_rot + shift_to_center
    modeller.positions = [mm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in solute_in_box] * unit.nanometer

    sysgen = SystemGenerator(
        forcefields=["amber14-all.xml", "amber14/tip3pfb.xml"],
        small_molecule_forcefield="openff-2.1.0",
        molecules=off_mols,
        forcefield_kwargs={
            "constraints": app.HBonds,
            "rigidWater": True,
            "hydrogenMass": 1.5 * unit.amu,
        },
        periodic_forcefield_kwargs={
            "nonbondedMethod": app.PME,
            "nonbondedCutoff": 0.9 * unit.nanometer,
        },
    )
    modeller.addSolvent(
        sysgen.forcefield,
        model="tip3p",
        boxSize=mm.Vec3(float(box_vec_nm[0]), float(box_vec_nm[1]), float(box_vec_nm[2])) * unit.nanometer,
        ionicStrength=0.15 * unit.molar,
    )
    system = sysgen.create_system(modeller.topology, molecules=off_mols)
    n_atoms_total = modeller.topology.getNumAtoms()

    # Map atom indices cleanly
    prot_all_idx, prot_heavy_idx, prot_ca_idx, prot_ca_resnums = [], [], [], []
    prot_res_heavy: dict[int, list[int]] = {}
    cand_all_idx, cand_heavy_idx = [], []
    ach_all_idx, ach_heavy_idx = [], []
    solute_idx = []

    res_list = list(modeller.topology.residues())
    # Identify receptor chain (chain 0) vs ligand residues by residue name / chain index
    chains = list(modeller.topology.chains())
    prot_chain_idx = chains[0].index
    for atom in modeller.topology.atoms():
        rname = atom.residue.name
        cidx = atom.residue.chain.index
        is_h = (atom.element is not None and atom.element.symbol == "H")
        if cidx == prot_chain_idx:
            prot_all_idx.append(atom.index)
            solute_idx.append(atom.index)
            if not is_h:
                prot_heavy_idx.append(atom.index)
                rnum = int(atom.residue.id)
                prot_res_heavy.setdefault(rnum, []).append(atom.index)
            if atom.name == "CA":
                prot_ca_idx.append(atom.index)
                prot_ca_resnums.append(int(atom.residue.id))
        elif rname not in ("HOH", "NA", "CL", "Na+", "Cl-"):
            solute_idx.append(atom.index)
            if job["is_ternary"] and cidx == chains[1].index:
                ach_all_idx.append(atom.index)
                if not is_h:
                    ach_heavy_idx.append(atom.index)
            else:
                cand_all_idx.append(atom.index)
                if not is_h:
                    cand_heavy_idx.append(atom.index)

    prot_all_arr = np.array(prot_all_idx, dtype=int)
    prot_heavy_arr = np.array(prot_heavy_idx, dtype=int)
    prot_ca_arr = np.array(prot_ca_idx, dtype=int)
    cand_all_arr = np.array(cand_all_idx, dtype=int)
    cand_heavy_arr = np.array(cand_heavy_idx, dtype=int)
    ach_heavy_arr = np.array(ach_heavy_idx, dtype=int)

    # Extract NonbondedForce parameters for interaction enthalpy calculations
    nb_force = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    charges = np.zeros(n_atoms_total, dtype=float)
    sigmas = np.zeros(n_atoms_total, dtype=float)
    epsilons = np.zeros(n_atoms_total, dtype=float)
    for i in range(n_atoms_total):
        q, sig, eps = nb_force.getParticleParameters(i)
        charges[i] = q.value_in_unit(unit.elementary_charge)
        sigmas[i] = sig.value_in_unit(unit.nanometer)
        epsilons[i] = eps.value_in_unit(unit.kilojoule_per_mole)

    # Add membrane-mimetic C-alpha harmonic restraints (soft 0.5 kcal/mol/A^2 within 6.5 A of ligand or ACh, 2.0 kcal/mol/A^2 on TM scaffold)
    # Sidechains, loops, waters, ions, and ALL ligand atoms are 100% UNRESTRAINED!
    pos0_nm = _pos_nm_arr(modeller.positions)
    pocket_ref_arr = np.concatenate([cand_heavy_arr, ach_heavy_arr]) if len(ach_heavy_arr) else cand_heavy_arr
    pocket_pos0 = pos0_nm[pocket_ref_arr]
    restraint = mm.CustomExternalForce("0.5 * k * periodicdistance(x, y, z, x0, y0, z0)^2")
    restraint.addPerParticleParameter("k")
    restraint.addPerParticleParameter("x0")
    restraint.addPerParticleParameter("y0")
    restraint.addPerParticleParameter("z0")
    k_scaffold = 2.0 * 418.4  # 836.8 kJ/mol/nm^2 (2.0 kcal/mol/A^2)
    k_pocket = 0.5 * 418.4    # 209.2 kJ/mol/nm^2 (0.5 kcal/mol/A^2)
    for ai in prot_ca_arr:
        d_min_nm = float(np.linalg.norm(pocket_pos0 - pos0_nm[ai], axis=1).min())
        k_val = k_pocket if d_min_nm < 0.65 else k_scaffold
        x0, y0, z0 = pos0_nm[ai]
        restraint.addParticle(int(ai), [k_val, x0, y0, z0])
    system.addForce(restraint)

    # Barostat starts disabled (frequency=0) during Stage 2 NVT heating and is enabled for Stage 3-4 NPT!
    barostat = mm.MonteCarloBarostat(1.0 * unit.bar, 310.0 * unit.kelvin, 0)
    system.addForce(barostat)

    # Build CUDA Simulation
    platform = mm.Platform.getPlatformByName("CUDA")
    props_cuda = {"Precision": "mixed"}
    integrator = mm.LangevinMiddleIntegrator(310.0 * unit.kelvin, 1.0 / unit.picosecond, 2.0 * unit.femtosecond)
    sim = app.Simulation(modeller.topology, system, integrator, platform, props_cuda)
    sim.context.setPositions(modeller.positions)

    # Stage 1: Energy minimization
    print(f"  [1/4] Minimizing {n_atoms_total:,} atoms (charge={charge_method}, match={match_method})...", flush=True)
    sim.minimizeEnergy(maxIterations=5000)
    st_min = sim.context.getState(getPositions=True, getEnergy=True)
    pos_min_nm = _pos_nm_arr(st_min.getPositions())
    pe_min = st_min.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    # Post-minimization clash audit
    pm_dmat = np.linalg.norm(pos_min_nm[prot_heavy_arr][:, None, :] - pos_min_nm[cand_heavy_arr][None, :, :], axis=-1) * 10.0
    postmin_min_dist = round(float(pm_dmat.min()), 3)
    postmin_clash_2p0 = int((pm_dmat < 2.0).sum())
    postmin_clash_2p5 = int((pm_dmat < 2.5).sum())

    # Stage 2: Strict NVT Heating 50 K -> 310 K (50 ps, 2 fs, barostat frequency=0)
    sim.context.setVelocitiesToTemperature(50.0 * unit.kelvin)
    for temp in (50.0, 150.0, 250.0, 310.0):
        integrator.setTemperature(temp * unit.kelvin)
        sim.step(6250)  # 12.5 ps each -> 50 ps total

    # Stage 3: Enable MonteCarloBarostat (freq=100) and run NPT Equilibration (250 ps, 2 fs)
    barostat.setFrequency(100)
    sim.context.reinitialize(preserveState=True)
    print("  [2/4] Equilibrating NPT (250 ps @ 310 K, 1 bar)...", flush=True)
    sim.step(125000)

    # Stage 4: Production NPT (prod_ns @ 4 fs HMR -> 200 frames!)
    integrator.setStepSize(4.0 * unit.femtosecond)
    n_frames = 200
    total_steps = int(round(prod_ns * 1e6 / 4.0))
    steps_per_frame = max(1, total_steps // n_frames)
    print(f"  [3/4] Running {prod_ns:.1f} ns production ({total_steps:,} steps @ 4 fs HMR, {n_frames} frames)...", flush=True)

    ref_ca_a = pos_min_nm[prot_ca_arr] * 10.0
    ref_cand_a = pos_min_nm[cand_heavy_arr] * 10.0
    ref_ach_a = pos_min_nm[ach_heavy_arr] * 10.0 if len(ach_heavy_arr) else np.empty((0, 3))
    key_groups = job.get("monitor_residue_groups", {})
    key_group_atom_idx = {
        gname: np.array([ai for rnum in rlist for ai in prot_res_heavy.get(int(rnum), [])], dtype=int)
        for gname, rlist in key_groups.items()
    }

    traj_rows: list[dict[str, Any]] = []
    t_prod0 = time.perf_counter()
    for fi in range(1, n_frames + 1):
        sim.step(steps_per_frame)
        st = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
        pos_nm = _pos_nm_arr(st.getPositions())
        bv = st.getPeriodicBoxVectors()
        box_diag_nm = np.array([
            bv[0][0].value_in_unit(unit.nanometer),
            bv[1][1].value_in_unit(unit.nanometer),
            bv[2][2].value_in_unit(unit.nanometer),
        ], dtype=float)
        pos_a = pos_nm * 10.0

        # Align protein C-alpha to minimized reference to compute receptor & ligand RMSD
        ca_rmsd, R, t = kabsch_rmsd(pos_a[prot_ca_arr], ref_ca_a)
        cand_al = pos_a[cand_heavy_arr] @ R + t
        lig_rmsd = float(np.sqrt(((cand_al - ref_cand_a) ** 2).sum(axis=1).mean()))
        ach_rmsd = None
        if len(ach_heavy_arr):
            ach_al = pos_a[ach_heavy_arr] @ R + t
            ach_rmsd = round(float(np.sqrt(((ach_al - ref_ach_a) ** 2).sum(axis=1).mean())), 3)

        # Heavy-atom clash check & min distance
        dmat_a = np.linalg.norm(pos_a[prot_heavy_arr][:, None, :] - pos_a[cand_heavy_arr][None, :, :], axis=-1)
        f_min_d = round(float(dmat_a.min()), 3)
        f_c20 = int((dmat_a < 2.0).sum())
        f_c25 = int((dmat_a < 2.5).sum())

        # Interaction enthalpy (every 2nd frame for speed, i.e., 100 samples over 20 ns)
        e_vdw, e_elec, e_tot = (None, None, None)
        if fi % 2 == 0:
            e_vdw, e_elec, e_tot = compute_nonbonded_interaction_kcal(
                pos_nm, prot_all_arr, cand_all_arr, charges, sigmas, epsilons, box_diag_nm=box_diag_nm
            )

        row: dict[str, Any] = {
            "job_id": jid,
            "receptor": job["receptor"],
            "ligand_name": job["ligand_name"],
            "frame": fi,
            "time_ns": round(fi * prod_ns / n_frames, 3),
            "prot_ca_rmsd_a": round(ca_rmsd, 3),
            "lig_heavy_rmsd_a": round(lig_rmsd, 3),
            "ach_heavy_rmsd_a": ach_rmsd,
            "min_prot_lig_dist_a": f_min_d,
            "n_clashes_lt_2p0a": f_c20,
            "n_clashes_lt_2p5a": f_c25,
            "e_vdw_kcal": e_vdw,
            "e_elec_screened_kcal": e_elec,
            "e_total_kcal": e_tot,
        }
        # Monitored pharmacophore residue group minimum heavy-atom distances
        for gname, gidx in key_group_atom_idx.items():
            if len(gidx):
                if gname.startswith("ach_to_") and len(ach_heavy_arr):
                    gd = float(np.linalg.norm(pos_a[gidx][:, None, :] - pos_a[ach_heavy_arr][None, :, :], axis=-1).min())
                else:
                    gd = float(np.linalg.norm(pos_a[gidx][:, None, :] - pos_a[cand_heavy_arr][None, :, :], axis=-1).min())
                row[f"dist_{gname}_a"] = round(gd, 3)
        traj_rows.append(row)
        if fi % 20 == 0:
            el_s = time.perf_counter() - t_prod0
            ns_now = fi * prod_ns / n_frames
            spd_now = ns_now / max(el_s / 86400.0, 1e-9)
            print(f"    [t={ns_now:4.1f}/{prod_ns:.1f} ns] lig_RMSD={lig_rmsd:.2f} A | cl<2.5={f_c25} | speed={spd_now:.0f} ns/d ({el_s/60:.1f}m)", flush=True)

    dt_prod = time.perf_counter() - t_prod0
    ns_per_day = prod_ns / (dt_prod / 86400.0)

    # Save final equilibrated dry solute PDB back-transformed to original Boltz-2 3D frame for 3Dmol.js toggle!
    st_fin = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
    fin_nm = _pos_nm_arr(st_fin.getPositions())
    fin_orig_nm = ((fin_nm - shift_to_center) @ R_pca.T) + solute_c0
    fin_pos_orig = [mm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in fin_orig_nm] * unit.nanometer
    dry_mod = app.Modeller(modeller.topology, fin_pos_orig)
    dry_mod.deleteWater()
    # Also remove NA/CL ions
    ions = [r for r in dry_mod.topology.residues() if r.name in ("NA", "CL", "Na+", "Cl-")]
    if ions:
        dry_mod.delete(ions)
    final_pdb = wdir / f"{jid}_md_final.pdb"
    with open(final_pdb, "w", encoding="utf-8") as f:
        app.PDBFile.writeFile(dry_mod.topology, dry_mod.positions, f)

    # Summarize final 50% (equilibrated last 10 ns = frames 101..200)
    tdf = pd.DataFrame(traj_rows)
    eq = tdf[tdf["frame"] > (n_frames // 2)]
    eq_e = eq.dropna(subset=["e_total_kcal"])

    contact_occ = {}
    for gname in key_groups:
        col = f"dist_{gname}_a"
        if col in eq.columns:
            contact_occ[gname] = {
                "mean_dist_a": round(float(eq[col].mean()), 3),
                "sd_dist_a": round(float(eq[col].std()), 3),
                "pct_frames_lt_4p0a": round(float((eq[col] < 4.0).mean() * 100.0), 1),
                "pct_frames_lt_4p5a": round(float((eq[col] < 4.5).mean() * 100.0), 1),
            }

    rec = {
        "job_id": jid,
        "receptor": job["receptor"],
        "ligand_name": job["ligand_name"],
        "role": job["role"],
        "is_ternary": bool(job["is_ternary"]),
        "n_atoms_solvated": int(n_atoms_total),
        "charge_method": charge_method,
        "lig_match_method": match_method,
        "prod_ns": prod_ns,
        "wall_s": round(time.perf_counter() - t0, 1),
        "speed_ns_per_day": round(ns_per_day, 1),
        "pe_minimized_kj": round(float(pe_min), 1),
        "pre_md_min_dist_a": pre_min_dist,
        "pre_md_clashes_lt_2p0a": pre_clash_2p0,
        "pre_md_clashes_lt_2p5a": pre_clash_2p5,
        "post_min_min_dist_a": postmin_min_dist,
        "post_min_clashes_lt_2p0a": postmin_clash_2p0,
        "post_min_clashes_lt_2p5a": postmin_clash_2p5,
        "eq10ns_prot_ca_rmsd_mean_a": round(float(eq["prot_ca_rmsd_a"].mean()), 3),
        "eq10ns_lig_rmsd_mean_a": round(float(eq["lig_heavy_rmsd_a"].mean()), 3),
        "eq10ns_lig_rmsd_sd_a": round(float(eq["lig_heavy_rmsd_a"].std()), 3),
        "eq10ns_lig_rmsd_max_a": round(float(eq["lig_heavy_rmsd_a"].max()), 3),
        "eq10ns_ach_rmsd_mean_a": round(float(eq["ach_heavy_rmsd_a"].mean()), 3) if eq["ach_heavy_rmsd_a"].notna().any() else None,
        "eq10ns_min_dist_mean_a": round(float(eq["min_prot_lig_dist_a"].mean()), 3),
        "eq10ns_clashes_lt_2p0a_mean": round(float(eq["n_clashes_lt_2p0a"].mean()), 3),
        "eq10ns_clashes_lt_2p5a_mean": round(float(eq["n_clashes_lt_2p5a"].mean()), 3),
        "eq10ns_e_vdw_mean_kcal": round(float(eq_e["e_vdw_kcal"].mean()), 2),
        "eq10ns_e_elec_mean_kcal": round(float(eq_e["e_elec_screened_kcal"].mean()), 2),
        "eq10ns_e_total_mean_kcal": round(float(eq_e["e_total_kcal"].mean()), 2),
        "eq10ns_e_total_sd_kcal": round(float(eq_e["e_total_kcal"].std()), 2),
        "stable_bound_pose": bool(float(eq["lig_heavy_rmsd_a"].mean()) < 3.5),
        "contact_occupancy": contact_occ,
    }
    print(f"  [4/4] DONE {jid}: lig_RMSD={rec['eq10ns_lig_rmsd_mean_a']}±{rec['eq10ns_lig_rmsd_sd_a']} A | "
          f"clashes<2.5A: {pre_clash_2p5} -> {rec['eq10ns_clashes_lt_2p5a_mean']:.1f} | "
          f"E_tot={rec['eq10ns_e_total_mean_kcal']} kcal/mol ({ns_per_day:.0f} ns/day, {rec['wall_s']}s)", flush=True)
    return rec, traj_rows, final_pdb


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    prod_ns = float(os.environ.get("MD_PROD_NS", str(cfg.get("prod_ns", 20.0))))
    MD_WORK.mkdir(parents=True, exist_ok=True)

    # Load resumable progress if present
    summaries: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    all_traj: list[dict[str, Any]] = []
    final_pdbs: list[Path] = []
    if SUMMARY_JSON.exists():
        prev = json.loads(SUMMARY_JSON.read_text())
        summaries = prev.get("complexes", [])
        done_ids = {x["job_id"] for x in summaries}
    if TRAJ_CSV.exists():
        all_traj = pd.read_csv(TRAJ_CSV).to_dict(orient="records")

    import openmm as mm
    meta = {
        "openmm_version": mm.__version__,
        "platform": "CUDA",
        "forcefield_protein": "amber14-all.xml",
        "forcefield_water": "amber14/tip3pfb.xml",
        "forcefield_ligand": "openff-2.1.0",
        "temperature_k": 310.0,
        "pressure_bar": 1.0,
        "ionic_strength_m": 0.15,
        "hmr_amu": 1.5,
        "timestep_fs": 4.0,
        "prod_ns_per_complex": prod_ns,
        "restraint_protocol": "C-alpha harmonic only (2.0 kcal/mol/A^2 TM scaffold, 0.5 kcal/mol/A^2 pocket <6.5 A); 100% sidechains, waters, ions, and ligands unrestrained",
    }

    for job in cfg["targets"]:
        jid = job["job_id"]
        if jid in done_ids:
            p = MD_WORK / jid / f"{jid}_md_final.pdb"
            if p.exists():
                final_pdbs.append(p)
            print(f"[skip] {jid} already completed.", flush=True)
            continue
        try:
            rec, trows, fpdb = run_one_md(job, prod_ns=prod_ns)
            summaries.append(rec)
            all_traj.extend(trows)
            final_pdbs.append(fpdb)
            # Save incremental checkpoint after every complex!
            pd.DataFrame(all_traj).to_csv(TRAJ_CSV, index=False)
            SUMMARY_JSON.write_text(json.dumps(sanitize_json({"meta": meta, "complexes": summaries}), indent=2, allow_nan=False) + "\n")
        except Exception as exc:
            print(f"[ERROR] MD failed for {jid}: {exc}", flush=True)
            import traceback
            traceback.print_exc()

    with tarfile.open(FINAL_PDBS_TAR, "w:gz") as tf:
        for p in sorted(set(final_pdbs)):
            if p.exists():
                tf.add(p, arcname=p.name)
    print(f"\n=== OPENMM EXPLICIT-SOLVENT GPU MD COMPLETE: {len(summaries)}/{len(cfg['targets'])} complexes ({len(summaries)*prod_ns:.1f} ns total) ===", flush=True)


if __name__ == "__main__":
    main()
