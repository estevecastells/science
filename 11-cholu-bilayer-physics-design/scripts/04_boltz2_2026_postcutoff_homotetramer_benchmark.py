#!/usr/bin/env python3
"""
Module 04 — 2026 Post-Cutoff Cryo-EM (`9PB5`, `9P8Y`, `9WVX`) Boltz-2 v2.2.1
Intact Pre-S1 (`aa 680-1020`) vs. Truncated (`aa 725-1016`) Homotetramer Ablation,
5-Sample Diffusion Audit, & De Novo Lead Co-Folding (`11-cholu-bilayer-physics-design`, v2).

Tests five direct biophysical hypotheses using `boltz predict --use_potentials --diffusion_samples 5`:
  1. Pre-S1 Truncation Ablation (aa 725-1016 vs. Intact aa 680-1020): Does restoring the native
     pre-S1 helix (aa 680-724, packing 3.0-3.9 A against S1 PRO734-TRP740) eliminate the artificial
     hydrophobic cleft artifact observed under aa 725-1016 truncation for true (1R,2S,5R)-WS-12 and
     de novo coolants?
  2. True 2026 Post-Cutoff Accuracy (`9PB5` menthol-bound & `9P8Y` closed apo homotetramers,
     released 2026-03-25; `9WVX` MRGPRX2 + peptide agonist DKD2, released 2026-09-30): Monomer vs.
     4-subunit biological homotetramer C-alpha RMSD, heavy-atom ligand RMSD, and 5-sample spread.
  3. R842A Mutagenesis & Decoy Calibration: Does intact homotetrameric TRPM8 respond to R842A and
     reject Quercetin (monomer P=0.51 decoy)?
  4. Protonation-State Audit on Pre-Cutoff 7S8O MRGPRX2 (`PRE_CUTOFF_2021`): Compare neutral vs.
     physiological +1 monocationic Metformin alongside EP262 and Top 3 Track B leads.
  5. Cross-Method Pose Concordance & 3D Stereo/Clash Audit across all 5 diffusion samples.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign

os.environ["MPLBACKEND"] = "Agg"
RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("PAPER5_ROOT", Path(__file__).resolve().parents[1])).resolve()
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
BOLTZ_DIR = PROC / "boltz2_2026_benchmark_v2"
BOLTZ_DIR.mkdir(parents=True, exist_ok=True)
BOLTZ_BIN = os.environ.get("BOLTZ_BIN") or shutil.which("boltz") or "boltz"

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def _rel_path(p: Path | str | None) -> str | None:
    if p is None:
        return None
    pp = Path(p).resolve()
    try:
        return pp.relative_to(ROOT).as_posix()
    except ValueError:
        return pp.as_posix()


def parse_cif_atoms(path: Path) -> list[dict[str, str]]:
    cols, atoms, in_atom = [], [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("_atom_site."):
            cols.append(s.split(".", 1)[1])
            in_atom = True
        elif in_atom:
            if not s or s.startswith("#") or s.startswith("_") or s.startswith("loop_"):
                if atoms:
                    break
                continue
            parts = s.split()
            if len(parts) >= len(cols):
                atoms.append(dict(zip(cols, parts)))
    return atoms


def extract_sequence_from_cif(cif_path: Path, chain_id: str, res_min: int, res_max: int) -> tuple[str, dict[int, int]]:
    """Extract FULL contiguous canonical 1-letter sequence (including unresolved loops) from _pdbx_poly_seq_scheme."""
    cols, rows, in_blk = [], [], False
    for line in cif_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("_pdbx_poly_seq_scheme."):
            cols.append(s.split(".", 1)[1])
            in_blk = True
        elif in_blk:
            if not s or s.startswith("#") or s.startswith("_") or s.startswith("loop_"):
                if rows:
                    break
                continue
            parts = s.split()
            if len(parts) >= len(cols):
                rows.append(dict(zip(cols, parts)))
    out: list[tuple[int, str]] = []
    seen: set[int] = set()
    for r in rows:
        if r.get("asym_id") == chain_id:
            try:
                rseq = int(r["pdb_seq_num"])
            except ValueError:
                continue
            if res_min <= rseq <= res_max and rseq not in seen:
                seen.add(rseq)
                out.append((rseq, AA3_TO_1.get(r["mon_id"], "A")))
    out.sort()
    seq = "".join(aa for _, aa in out)
    idx_to_pdb = {i + 1: rseq for i, (rseq, _) in enumerate(out)}
    return seq, idx_to_pdb


def audit_3d_stereo_cif(smiles: str, lig_atoms: list[tuple[str, str, np.ndarray]]) -> dict[str, Any]:
    ref = Chem.RemoveHs(Chem.MolFromSmiles(smiles))
    if ref is None:
        return {"status": "INVALID_SMILES"}
    si_ref = Chem.FindPotentialStereo(ref)
    spec_ref = [(s.type, s.centeredOn, s.descriptor) for s in si_ref if s.specified == Chem.StereoSpecified.Specified]
    if not spec_ref:
        if si_ref:
            return {
                "status": "UNSPECIFIED_STEREO",
                "n_specified": 0,
                "n_unspecified": len(si_ref),
                "n_preserved": 0,
            }
        return {"status": "ACHIRAL", "n_specified": 0, "n_preserved": 0}
    pdb_lines = [
        f"HETATM{i:5d} {nm:>4s} LIG L   1    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {el:>2s}"
        for i, (nm, el, xyz) in enumerate(lig_atoms, 1)
    ] + ["END"]
    raw_rd = Chem.MolFromPDBBlock("\n".join(pdb_lines), removeHs=True, sanitize=False)
    if raw_rd is None:
        return {"status": "PARSE_FAIL", "n_specified": len(spec_ref)}
    try:
        assigned = AllChem.AssignBondOrdersFromTemplate(ref, raw_rd)
        Chem.AssignStereochemistryFrom3D(assigned, replaceExistingTags=True)
        s_ref = Chem.MolToSmiles(ref, isomericSmiles=True)
        s_obs = Chem.MolToSmiles(Chem.RemoveHs(assigned), isomericSmiles=True)
        if s_ref == s_obs:
            return {"status": "PRESERVED", "n_specified": len(spec_ref), "n_preserved": len(spec_ref)}
        match = assigned.GetSubstructMatch(ref)
        si_obs = Chem.FindPotentialStereo(assigned)
        obs_map = {(s.type, s.centeredOn): s.descriptor for s in si_obs}
        n_pres = sum(1 for t, c, d in spec_ref if match and obs_map.get((t, match[c])) == d)
        return {
            "status": "PRESERVED" if n_pres == len(spec_ref) else "INVERTED",
            "n_specified": len(spec_ref),
            "n_preserved": n_pres,
        }
    except Exception as e:
        return {"status": f"ERR:{e}", "n_specified": len(spec_ref)}


def write_boltz_yaml(
    out_yaml: Path,
    protein_chains: list[tuple[list[str] | str, str]],
    ligands: list[tuple[list[str] | str, str]],
    ca_ions: list[str],
    affinity_binder: str | None = None,
) -> None:
    lines = ["version: 1", "sequences:"]
    for cid, seq in protein_chains:
        cid_str = f"[{', '.join(cid)}]" if isinstance(cid, list) else cid
        lines.extend([
            "  - protein:",
            f"      id: {cid_str}",
            f"      sequence: {seq}",
        ])
    for cid, smi in ligands:
        cid_str = f"[{', '.join(cid)}]" if isinstance(cid, list) else cid
        lines.extend([
            "  - ligand:",
            f"      id: {cid_str}",
            f"      smiles: '{smi}'",
        ])
    if ca_ions:
        cid_str = f"[{', '.join(ca_ions)}]" if len(ca_ions) > 1 else ca_ions[0]
        lines.extend([
            "  - ligand:",
            f"      id: {cid_str}",
            "      ccd: CA",
        ])
    if affinity_binder:
        lines.extend([
            "properties:",
            "  - affinity:",
            f"      binder: {affinity_binder}",
        ])
    out_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    Pc, Qc = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    rmsd = float(np.sqrt(np.mean(np.sum(((P - Pc) @ R.T + Qc - Q) ** 2, axis=1))))
    return R, Pc, Qc, rmsd


def _analyze_single_model_cif(
    pred_cif: Path,
    smiles: str | None,
    ref_ca: dict[int, np.ndarray],
    ref_lig_atoms: list[tuple[str, str, np.ndarray]],
    idx_to_pdb: dict[int, int],
    pocket_resnums: list[int],
    peptide_ref_ca: dict[int, np.ndarray] | None = None,
    peptide_pred_chain: str | None = None,
    peptide_idx_to_pdb: dict[int, int] | None = None,
) -> dict[str, Any]:
    pa = parse_cif_atoms(pred_cif)
    pred_ca_by_ch: dict[str, dict[int, np.ndarray]] = {}
    pred_pk_by_ch: dict[str, list[np.ndarray]] = {}
    pred_prot_res_atoms: dict[tuple[str, int, str], list[np.ndarray]] = {}
    pred_prot_heavy: list[np.ndarray] = []
    lig_chains: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    pep_ca: dict[int, np.ndarray] = {}
    pk_set = set(pocket_resnums)

    for r in pa:
        if r.get("type_symbol") == "H":
            continue
        xyz = np.array([float(r["Cartn_x"]), float(r["Cartn_y"]), float(r["Cartn_z"])], dtype=np.float64)
        ch = r.get("label_asym_id", "")
        if r.get("group_PDB") == "ATOM":
            if peptide_pred_chain and ch == peptide_pred_chain:
                if r.get("label_atom_id") == "CA" and peptide_idx_to_pdb:
                    pseq = peptide_idx_to_pdb.get(int(r["label_seq_id"]), -1)
                    if pseq >= 0:
                        pep_ca[pseq] = xyz
                continue
            pred_prot_heavy.append(xyz)
            rseq_pdb = idx_to_pdb.get(int(r["label_seq_id"]), -1)
            if r.get("label_atom_id") == "CA":
                pred_ca_by_ch.setdefault(ch, {})[rseq_pdb] = xyz
            if rseq_pdb in pk_set:
                pred_pk_by_ch.setdefault(ch, []).append(xyz)
            pred_prot_res_atoms.setdefault((ch, rseq_pdb, r.get("label_comp_id", "")), []).append(xyz)
        elif r.get("group_PDB") == "HETATM" and r.get("label_comp_id") != "CA":
            lig_chains.setdefault(ch, []).append((r["label_atom_id"], r["type_symbol"], xyz))

    # Handle apo or protein-peptide mode (no small-molecule ligand)
    if smiles is None:
        ch_rmsds = []
        best_pch = sorted(pred_ca_by_ch.keys())[0]
        for ch, cmap in sorted(pred_ca_by_ch.items()):
            common = sorted(set(cmap.keys()) & set(ref_ca.keys()))
            if len(common) >= 20:
                _, _, _, r_v = _kabsch(np.array([cmap[i] for i in common]), np.array([ref_ca[i] for i in common]))
                ch_rmsds.append(r_v)
        # Re-align best_pch to compute peptide RMSD in receptor frame if peptide benchmark (9WVX)
        cmap0 = pred_ca_by_ch[best_pch]
        common0 = sorted(set(cmap0.keys()) & set(ref_ca.keys()))
        R, Pc, Qc, ca_rmsd = _kabsch(np.array([cmap0[i] for i in common0]), np.array([ref_ca[i] for i in common0]))
        pep_rmsd = None
        if peptide_ref_ca and pep_ca:
            p_common = sorted(set(pep_ca.keys()) & set(peptide_ref_ca.keys()))
            if p_common:
                P_pep = np.array([pep_ca[i] for i in p_common])
                Q_pep = np.array([peptide_ref_ca[i] for i in p_common])
                P_pep_al = (P_pep - Pc) @ R.T + Qc
                pep_rmsd = round(float(np.sqrt(np.mean(np.sum((P_pep_al - Q_pep) ** 2, axis=1)))), 2)
        return {
            "ca_rmsd_vs_cryoem_A": round(float(np.mean(ch_rmsds)) if ch_rmsds else ca_rmsd, 2),
            "peptide_ca_rmsd_vs_cryoem_A": pep_rmsd,
            "pocket_min_dist_A": None,
            "pocket_com_dist_A": None,
            "lig_com_shift_vs_cryoem_A": None,
            "exact_heavy_atom_rmsd_vs_cryoem_A": None,
            "clashes_lt_2p0a": 0,
            "nearest_residues": [],
            "stereo_3d": {"status": "APO_OR_PEPTIDE"},
        }

    # Symmetry-exact pairing: find (protein_chain, ligand_chain) with minimum pocket distance
    best_pch, best_lch, best_ldist = "A", None, 999.0
    for pch, pk_list in pred_pk_by_ch.items():
        if not pk_list:
            continue
        pk_arr_c = np.array(pk_list)
        for lch, latoms in lig_chains.items():
            lxyz_c = np.array([x[2] for x in latoms])
            d = float(np.min(np.linalg.norm(lxyz_c[:, None, :] - pk_arr_c[None, :, :], axis=2)))
            if d < best_ldist:
                best_ldist = d
                best_pch = pch
                best_lch = lch
    pred_ca_A = pred_ca_by_ch.get(best_pch, {})
    pk_arr = np.array(pred_pk_by_ch.get(best_pch, [np.zeros(3)]))
    chosen_lig = lig_chains[best_lch] if best_lch else []
    lxyz = np.array([x[2] for x in chosen_lig]) if chosen_lig else np.zeros((1, 3))

    prot_arr = np.array(pred_prot_heavy)
    n_clashes = int(np.sum(np.linalg.norm(prot_arr[:, None, :] - lxyz[None, :, :], axis=2) < 2.0)) if len(chosen_lig) else -1
    pk_com_dist = float(np.linalg.norm(lxyz.mean(axis=0) - pk_arr.mean(axis=0))) if len(chosen_lig) else 99.0

    # Top-5 nearest protein residues (explicitly detects pre-S1 cleft artifacts like SER739/PHE738!)
    res_dists = []
    for (ch, rnum, rname), rpts in pred_prot_res_atoms.items():
        if ch != best_pch or rnum < 0:
            continue
        ra = np.array(rpts)
        dm = float(np.min(np.linalg.norm(ra[:, None, :] - lxyz[None, :, :], axis=2)))
        if dm < 6.0:
            res_dists.append((dm, f"{rname}{rnum}"))
    res_dists.sort()
    nearest_5 = [f"{rn}({d:.2f}A)" for d, rn in res_dists[:5]]

    common = sorted(set(pred_ca_A.keys()) & set(ref_ca.keys()))
    R, Pc, Qc, ca_rmsd = _kabsch(np.array([pred_ca_A[i] for i in common]), np.array([ref_ca[i] for i in common]))

    lig_al = (lxyz - Pc) @ R.T + Qc
    lig_com_shift_vs_exp = None
    exact_heavy_rmsd = None
    if ref_lig_atoms and len(chosen_lig):
        ref_lxyz = np.array([x[2] for x in ref_lig_atoms])
        lig_com_shift_vs_exp = round(float(np.linalg.norm(lig_al.mean(axis=0) - ref_lxyz.mean(axis=0))), 2)
        if len(ref_lig_atoms) == len(chosen_lig):
            try:
                tmpl = Chem.RemoveHs(Chem.MolFromSmiles(smiles))
                p_pdb = "\n".join(
                    f"HETATM{i:5d} {nm:>4s} LIG L   1    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {el:>2s}"
                    for i, ((nm, el, _), xyz) in enumerate(zip(chosen_lig, lig_al), 1)
                ) + "\nEND"
                r_pdb = "\n".join(
                    f"HETATM{i:5d} {nm:>4s} LIG L   1    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {el:>2s}"
                    for i, (nm, el, xyz) in enumerate(ref_lig_atoms, 1)
                ) + "\nEND"
                mp = AllChem.AssignBondOrdersFromTemplate(tmpl, Chem.MolFromPDBBlock(p_pdb, removeHs=True, sanitize=False))
                mr = AllChem.AssignBondOrdersFromTemplate(tmpl, Chem.MolFromPDBBlock(r_pdb, removeHs=True, sanitize=False))
                exact_heavy_rmsd = round(float(rdMolAlign.CalcRMS(mp, mr)), 2)
            except Exception:
                pass

    return {
        "ca_rmsd_vs_cryoem_A": round(ca_rmsd, 2),
        "pocket_min_dist_A": round(best_ldist, 2),
        "pocket_com_dist_A": round(pk_com_dist, 2),
        "lig_com_shift_vs_cryoem_A": lig_com_shift_vs_exp,
        "exact_heavy_atom_rmsd_vs_cryoem_A": exact_heavy_rmsd,
        "clashes_lt_2p0a": n_clashes,
        "nearest_residues": nearest_5,
        "stereo_3d": audit_3d_stereo_cif(smiles, chosen_lig),
    }


def analyze_boltz_output(
    job_name: str,
    out_root: Path,
    smiles: str | None,
    ref_cif: Path,
    ref_chain: str,
    ref_lig_chain: str | None,
    ref_lig_resname: str | None,
    idx_to_pdb: dict[int, int],
    pocket_resnums: list[int],
    n_protein_chains: int = 1,
    peptide_ref_chain: str | None = None,
    peptide_pred_chain: str | None = None,
    peptide_idx_to_pdb: dict[int, int] | None = None,
) -> dict[str, Any]:
    pred_dir = out_root / f"boltz_results_{job_name}" / "predictions" / job_name
    cif_files = sorted(pred_dir.glob(f"{job_name}_model_*.cif"))
    if not cif_files:
        return {"job_name": job_name, "error": f"No CIF found in {pred_dir}"}

    # Parse reference cryo-EM atoms ONCE
    ref_atoms = parse_cif_atoms(ref_cif)
    ref_ca: dict[int, np.ndarray] = {}
    ref_lig_atoms: list[tuple[str, str, np.ndarray]] = []
    pep_ref_ca: dict[int, np.ndarray] = {}
    for r in ref_atoms:
        if r.get("type_symbol") == "H":
            continue
        xyz = np.array([float(r["Cartn_x"]), float(r["Cartn_y"]), float(r["Cartn_z"])], dtype=np.float64)
        if r.get("group_PDB") == "ATOM" and r.get("label_asym_id") == ref_chain and r.get("label_atom_id") == "CA":
            ref_ca[int(r["auth_seq_id"])] = xyz
        elif peptide_ref_chain and r.get("group_PDB") == "ATOM" and r.get("label_asym_id") == peptide_ref_chain and r.get("label_atom_id") == "CA":
            pep_ref_ca[int(r["auth_seq_id"])] = xyz
        elif ref_lig_resname and r.get("group_PDB") == "HETATM" and r.get("label_comp_id") == ref_lig_resname and r.get("label_asym_id") == ref_lig_chain:
            ref_lig_atoms.append((r["label_atom_id"], r["type_symbol"], xyz))

    aff = {}
    aff_p = pred_dir / f"affinity_{job_name}.json"
    if aff_p.exists():
        aff = json.loads(aff_p.read_text(encoding="utf-8"))

    # Evaluate ALL diffusion samples (model_0 .. model_4)
    sample_metrics = []
    for cf in cif_files:
        m_idx = cf.stem.rsplit("_model_", 1)[-1]
        conf_p = pred_dir / f"confidence_{job_name}_model_{m_idx}.json"
        conf = json.loads(conf_p.read_text(encoding="utf-8")) if conf_p.exists() else {}
        sm = _analyze_single_model_cif(
            cf, smiles, ref_ca, ref_lig_atoms, idx_to_pdb, pocket_resnums,
            peptide_ref_ca=pep_ref_ca or None,
            peptide_pred_chain=peptide_pred_chain,
            peptide_idx_to_pdb=peptide_idx_to_pdb,
        )
        sm["model_idx"] = int(m_idx)
        sm["confidence_score"] = round(float(conf.get("confidence_score", 0.0)), 4)
        sm["iptm"] = round(float(conf.get("iptm", 0.0)), 4)
        sm["ligand_iptm"] = round(float(conf.get("ligand_iptm", 0.0)), 4)
        sample_metrics.append(sm)

    sample_metrics.sort(key=lambda x: x["model_idx"])
    m0 = sample_metrics[0]

    shifts = [x["lig_com_shift_vs_cryoem_A"] for x in sample_metrics if x.get("lig_com_shift_vs_cryoem_A") is not None]
    rmsds = [x["exact_heavy_atom_rmsd_vs_cryoem_A"] for x in sample_metrics if x.get("exact_heavy_atom_rmsd_vs_cryoem_A") is not None]
    ca_rmsds = [x["ca_rmsd_vs_cryoem_A"] for x in sample_metrics if x.get("ca_rmsd_vs_cryoem_A") is not None]
    pep_rmsds = [x["peptide_ca_rmsd_vs_cryoem_A"] for x in sample_metrics if x.get("peptide_ca_rmsd_vs_cryoem_A") is not None]

    return {
        "job_name": job_name,
        "n_protein_chains": n_protein_chains,
        "n_diffusion_samples": len(sample_metrics),
        "cif_path": _rel_path(cif_files[0]),
        "confidence_score": m0["confidence_score"],
        "iptm": m0["iptm"],
        "ligand_iptm": m0["ligand_iptm"],
        "affinity_prob_binary": round(float(aff.get("affinity_probability_binary", 0.0)), 4) if aff else None,
        "affinity_pred_value_log10uM": round(float(aff.get("affinity_pred_value", 0.0)), 4) if aff else None,
        "ca_rmsd_vs_cryoem_A": m0["ca_rmsd_vs_cryoem_A"],
        "ca_rmsd_5sample_mean_A": round(float(np.mean(ca_rmsds)), 2) if ca_rmsds else None,
        "ca_rmsd_5sample_sd_A": round(float(np.std(ca_rmsds)), 2) if ca_rmsds else None,
        "peptide_ca_rmsd_vs_cryoem_A": m0.get("peptide_ca_rmsd_vs_cryoem_A"),
        "peptide_ca_rmsd_best_of_5_A": round(float(min(pep_rmsds)), 2) if pep_rmsds else None,
        "pocket_min_dist_A": m0["pocket_min_dist_A"],
        "pocket_com_dist_A": m0["pocket_com_dist_A"],
        "lig_com_shift_vs_cryoem_A": m0["lig_com_shift_vs_cryoem_A"],
        "lig_com_shift_best_of_5_A": round(float(min(shifts)), 2) if shifts else None,
        "lig_com_shift_5sample_mean_A": round(float(np.mean(shifts)), 2) if shifts else None,
        "lig_com_shift_5sample_sd_A": round(float(np.std(shifts)), 2) if shifts else None,
        "exact_heavy_atom_rmsd_vs_cryoem_A": m0["exact_heavy_atom_rmsd_vs_cryoem_A"],
        "exact_heavy_atom_rmsd_best_of_5_A": round(float(min(rmsds)), 2) if rmsds else None,
        "clashes_lt_2p0a": m0["clashes_lt_2p0a"],
        "nearest_residues_model0": m0["nearest_residues"],
        "stereo_3d": m0["stereo_3d"],
        "all_samples_summary": [
            {
                "model": s["model_idx"],
                "conf": s["confidence_score"],
                "ca_rmsd_A": s["ca_rmsd_vs_cryoem_A"],
                "lig_shift_A": s["lig_com_shift_vs_cryoem_A"],
                "heavy_rmsd_A": s["exact_heavy_atom_rmsd_vs_cryoem_A"],
                "nearest": s["nearest_residues"][:3],
            }
            for s in sample_metrics
        ],
    }


def main() -> None:
    t0 = time.time()
    m3_path = PROC / "module03_denovo_and_docking.json"
    m3 = json.loads(m3_path.read_text(encoding="utf-8"))

    cif_9pb5 = RAW / "pdb" / "9PB5.cif"
    cif_9p8y = RAW / "pdb" / "9P8Y.cif"
    cif_7s8o = RAW / "pdb" / "7S8O.cif"
    cif_9wvx = RAW / "pdb" / "9WVX.cif"

    # Both TRUNCATED (aa 725-1016, missing pre-S1) AND INTACT (aa 680-1020, full pre-S1 + S1-S6 + TRP!)
    t8_trunc_seq, t8_trunc_map = extract_sequence_from_cif(cif_9pb5, "A", 725, 1016)
    t8_intact_seq, t8_intact_map = extract_sequence_from_cif(cif_9pb5, "A", 680, 1020)
    t8_9p8y_seq, t8_9p8y_map = extract_sequence_from_cif(cif_9p8y, "A", 680, 1020)
    mrg_7s8o_seq, mrg_7s8o_map = extract_sequence_from_cif(cif_7s8o, "A", 27, 285)
    mrg_9wvx_seq, mrg_9wvx_map = extract_sequence_from_cif(cif_9wvx, "E", 29, 285)
    dkd2_9wvx_seq, dkd2_9wvx_map = extract_sequence_from_cif(cif_9wvx, "A", 25, 33)

    r842_idx = [k for k, v in t8_intact_map.items() if v == 842][0] - 1
    assert t8_intact_seq[r842_idx] == "R", f"Expected R at 842, got {t8_intact_seq[r842_idx]}"
    t8_intact_r842a_seq = t8_intact_seq[:r842_idx] + "A" + t8_intact_seq[r842_idx + 1:]

    print(
        f"[04 v2] Sequences: 9PB5_INTACT={len(t8_intact_seq)} aa | 9PB5_TRUNC={len(t8_trunc_seq)} aa | "
        f"9P8Y_INTACT={len(t8_9p8y_seq)} aa | 7S8O={len(mrg_7s8o_seq)} aa | 9WVX={len(mrg_9wvx_seq)}+{len(dkd2_9wvx_seq)} aa ({dkd2_9wvx_seq})",
        flush=True,
    )

    # Verify authoritative stereoisomer SMILES via InChIKey!
    menthol_smi = "C[C@@H]1CC[C@H]([C@@H](C1)O)C(C)C"
    ws12_smi = "C[C@@H]1CC[C@H]([C@@H](C1)C(=O)Nc2ccc(cc2)OC)C(C)C"
    assert Chem.MolToInchiKey(Chem.MolFromSmiles(menthol_smi)) == "NOOLISFMXDJSKH-KXUCPTDWSA-N"
    assert Chem.MolToInchiKey(Chem.MolFromSmiles(ws12_smi)) == "HNSGVPAAXJJOPQ-XOKHGSTOSA-N"

    top_t8 = m3["track_a_top_leads"][:3]
    top_mrg = m3["track_b_top_leads"][:3]
    ep262_smi = [x["smiles"] for x in m3["mrgprx2_benchmarks"] if x["id"] == "BM_EP262"][0]

    # Build comprehensive v2 Boltz-2 benchmark matrix (--diffusion_samples 5 everywhere!)
    jobs: list[dict[str, Any]] = [
        # --- 1. TRUE 2026 Post-Cutoff 9PB5: Monomer vs Intact (aa 680-1020) vs Truncated (aa 725-1016) Pre-S1 Ablation ---
        {"name": "TRPM8_MONO_INTACT__menthol", "mode": "TRPM8_9PB5", "construct": "INTACT_680_1020", "n_chains": 1, "mutant": False, "temporal": "POST_CUTOFF_2026", "smiles": menthol_smi, "ligand_label": "(-)-L-Menthol (Monomer Intact pre-S1)"},
        {"name": "TRPM8_TETRA_TRUNC__menthol", "mode": "TRPM8_9PB5", "construct": "TRUNC_725_1016", "n_chains": 4, "mutant": False, "temporal": "POST_CUTOFF_2026", "smiles": menthol_smi, "ligand_label": "(-)-L-Menthol (4-Chain Truncated aa 725-1016)"},
        {"name": "TRPM8_TETRA_INTACT__menthol", "mode": "TRPM8_9PB5", "construct": "INTACT_680_1020", "n_chains": 4, "mutant": False, "temporal": "POST_CUTOFF_2026", "smiles": menthol_smi, "ligand_label": "(-)-L-Menthol (4-Chain Intact pre-S1 aa 680-1020)"},
        {"name": "TRPM8_TETRA_INTACT_R842A__menthol", "mode": "TRPM8_9PB5", "construct": "INTACT_680_1020", "n_chains": 4, "mutant": True, "temporal": "POST_CUTOFF_2026", "smiles": menthol_smi, "ligand_label": "(-)-L-Menthol in R842A Mutant (Intact pre-S1)"},
        {"name": "TRPM8_MONO_INTACT__ws12", "mode": "TRPM8_9PB5", "construct": "INTACT_680_1020", "n_chains": 1, "mutant": False, "temporal": "POST_CUTOFF_2026", "smiles": ws12_smi, "ligand_label": "WS-12 (1R,2S,5R) Monomer Intact pre-S1"},
        {"name": "TRPM8_TETRA_TRUNC__ws12", "mode": "TRPM8_9PB5", "construct": "TRUNC_725_1016", "n_chains": 4, "mutant": False, "temporal": "POST_CUTOFF_2026", "smiles": ws12_smi, "ligand_label": "WS-12 (1R,2S,5R) 4-Chain Truncated (Ablation)"},
        {"name": "TRPM8_TETRA_INTACT__ws12", "mode": "TRPM8_9PB5", "construct": "INTACT_680_1020", "n_chains": 4, "mutant": False, "temporal": "POST_CUTOFF_2026", "smiles": ws12_smi, "ligand_label": "WS-12 (1R,2S,5R) 4-Chain Intact pre-S1"},
        {"name": "TRPM8_MONO_INTACT__quercetin", "mode": "TRPM8_9PB5", "construct": "INTACT_680_1020", "n_chains": 1, "mutant": False, "temporal": "POST_CUTOFF_2026", "smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "ligand_label": "Quercetin Decoy (Monomer Intact)"},
        {"name": "TRPM8_TETRA_INTACT__quercetin", "mode": "TRPM8_9PB5", "construct": "INTACT_680_1020", "n_chains": 4, "mutant": False, "temporal": "POST_CUTOFF_2026", "smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "ligand_label": "Quercetin Decoy (4-Chain Intact)"},
        # --- 2. TRUE 2026 Post-Cutoff Apo 9P8Y (TRPM8) & 9WVX (MRGPRX2 + DKD2) ---
        {"name": "TRPM8_9P8Y_TETRA_INTACT__apo", "mode": "TRPM8_9P8Y_APO", "construct": "INTACT_680_1020", "n_chains": 4, "mutant": False, "temporal": "POST_CUTOFF_2026", "smiles": None, "ligand_label": "9P8Y (2026-03-25) Human TRPM8 Closed Apo Homotetramer"},
        {"name": "MRGPRX2_9WVX__dkd2_peptide", "mode": "MRGPRX2_9WVX_DKD2", "construct": "FULL_TM_29_285", "n_chains": 2, "mutant": False, "temporal": "POST_CUTOFF_2026", "smiles": None, "ligand_label": "9WVX (2026-09-30) Human MRGPRX2 + DKD2 Peptide Agonist"},
    ]
    # Top 3 Track A de novo leads in INTACT pre-S1 4-chain tetramer (+ lead #1 in TRUNC ablation!)
    jobs.append({
        "name": f"TRPM8_TETRA_TRUNC__{top_t8[0]['id']}", "mode": "TRPM8_9PB5", "construct": "TRUNC_725_1016",
        "n_chains": 4, "mutant": False, "temporal": "POST_CUTOFF_2026",
        "smiles": top_t8[0]["smiles"], "ligand_label": f"De Novo Coolant #1 ({top_t8[0]['id']}) Truncated Ablation",
    })
    for k, lead in enumerate(top_t8, 1):
        jobs.append({
            "name": f"TRPM8_TETRA_INTACT__{lead['id']}", "mode": "TRPM8_9PB5", "construct": "INTACT_680_1020",
            "n_chains": 4, "mutant": False, "temporal": "POST_CUTOFF_2026",
            "smiles": lead["smiles"], "ligand_label": f"De Novo Coolant #{k} ({lead['id']}) Intact pre-S1",
        })
    # --- 3. Pre-Cutoff 7S8O MRGPRX2 Benchmarks (explicitly tagged PRE_CUTOFF_2021!) + Neutral & +1 Metformin ---
    jobs.extend([
        {"name": "MRGPRX2_7S8O__ep262", "mode": "MRGPRX2_7S8O", "construct": "FULL_TM_27_285", "n_chains": 1, "mutant": False, "temporal": "PRE_CUTOFF_2021", "smiles": ep262_smi, "ligand_label": "EP262 (Clinical Phase 2 Antagonist)"},
        {"name": "MRGPRX2_7S8O__metformin_neutral", "mode": "MRGPRX2_7S8O", "construct": "FULL_TM_27_285", "n_chains": 1, "mutant": False, "temporal": "PRE_CUTOFF_2021", "smiles": "CN(C)C(=N)NC(=N)N", "ligand_label": "Metformin Neutral (False-Positive Control)"},
        {"name": "MRGPRX2_7S8O__metformin_p1", "mode": "MRGPRX2_7S8O", "construct": "FULL_TM_27_285", "n_chains": 1, "mutant": False, "temporal": "PRE_CUTOFF_2021", "smiles": "CN(C)C(=[NH2+])NC(=N)N", "ligand_label": "Metformin +1 Monocation (pH 7.4 Control)"},
    ])
    for k, lead in enumerate(top_mrg, 1):
        jobs.append({
            "name": f"MRGPRX2_7S8O__{lead['id']}", "mode": "MRGPRX2_7S8O", "construct": "FULL_TM_27_285",
            "n_chains": 1, "mutant": False, "temporal": "PRE_CUTOFF_2021",
            "smiles": lead["smiles"], "ligand_label": f"De Novo MRGPRX2 Lead #{k} ({lead['id']})",
        })

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["all", "small", "tetramer"], default="all",
                    help="Run all jobs, small (<=2 chains, fits 24 GB VRAM), or tetramer (4 chains, 96 GB VRAM)")
    args = ap.parse_args()
    if args.subset == "small":
        jobs = [j for j in jobs if j["n_chains"] <= 2]
    elif args.subset == "tetramer":
        jobs = [j for j in jobs if j["n_chains"] >= 4]
    print(f"[04 v2] Running subset={args.subset} ({len(jobs)} jobs)", flush=True)

    yaml_dir = BOLTZ_DIR / "yamls"
    yaml_dir.mkdir(exist_ok=True)
    results = []
    t8_pocket = [745, 799, 802, 842, 845, 846, 1005, 1008]
    mrg_pocket = [164, 170, 184, 243, 244, 247, 248, 250, 279]

    for jb in jobs:
        nm = jb["name"]
        ypath = yaml_dir / f"{nm}.yaml"
        mode = jb["mode"]
        if mode == "TRPM8_9PB5":
            if jb["construct"] == "TRUNC_725_1016":
                seq_use, idx_map = t8_trunc_seq, t8_trunc_map
            else:
                seq_use = t8_intact_r842a_seq if jb.get("mutant") else t8_intact_seq
                idx_map = t8_intact_map
            if jb["n_chains"] == 1:
                write_boltz_yaml(ypath, [("A", seq_use)], [("E", jb["smiles"])], [], affinity_binder="E")
            else:
                write_boltz_yaml(ypath, [(["A", "B", "C", "D"], seq_use)], [("E", jb["smiles"])], [], affinity_binder="E")
        elif mode == "TRPM8_9P8Y_APO":
            idx_map = t8_9p8y_map
            write_boltz_yaml(ypath, [(["A", "B", "C", "D"], t8_9p8y_seq)], [], [], affinity_binder=None)
        elif mode == "MRGPRX2_9WVX_DKD2":
            idx_map = mrg_9wvx_map
            write_boltz_yaml(ypath, [("A", mrg_9wvx_seq), ("B", dkd2_9wvx_seq)], [], [], affinity_binder=None)
        else:
            idx_map = mrg_7s8o_map
            write_boltz_yaml(ypath, [("A", mrg_7s8o_seq)], [("L", jb["smiles"])], [], affinity_binder="L")

        pred_cif4 = BOLTZ_DIR / f"boltz_results_{nm}" / "predictions" / nm / f"{nm}_model_4.cif"
        if not pred_cif4.exists():
            print(f"\n[Boltz-2 v2] Running {nm} (5 diffusion samples)...", flush=True)
            cmd = [
                BOLTZ_BIN, "predict", str(ypath),
                "--out_dir", str(BOLTZ_DIR),
                "--use_msa_server",
                "--no_kernels",
                "--recycling_steps", "3",
                "--sampling_steps", "100",
                "--diffusion_samples", "5",
                "--use_potentials",
                "--seed", "42",
                "--accelerator", "gpu",
                "--devices", "1",
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  [ERR] {nm} failed rc={r.returncode}: {r.stderr[-600:]}", flush=True)
                results.append({"job_name": nm, "error": r.stderr[-400:]})
                continue

        if mode == "TRPM8_9PB5":
            res = analyze_boltz_output(
                nm, BOLTZ_DIR, jb["smiles"], cif_9pb5, "A", "E", "XUQ",
                idx_map, t8_pocket, n_protein_chains=jb["n_chains"],
            )
        elif mode == "TRPM8_9P8Y_APO":
            res = analyze_boltz_output(
                nm, BOLTZ_DIR, None, cif_9p8y, "A", None, None,
                idx_map, t8_pocket, n_protein_chains=4,
            )
        elif mode == "MRGPRX2_9WVX_DKD2":
            res = analyze_boltz_output(
                nm, BOLTZ_DIR, None, cif_9wvx, "E", None, None,
                idx_map, mrg_pocket, n_protein_chains=2,
                peptide_ref_chain="A", peptide_pred_chain="B", peptide_idx_to_pdb=dkd2_9wvx_map,
            )
        else:
            res = analyze_boltz_output(
                nm, BOLTZ_DIR, jb["smiles"], cif_7s8o, "A", "F", "8IU",
                idx_map, mrg_pocket, n_protein_chains=1,
            )
        res["ligand_label"] = jb["ligand_label"]
        res["construct"] = jb["construct"]
        res["temporal_split"] = jb["temporal"]
        res["smiles"] = jb["smiles"]
        results.append(res)
        print(
            f"  [RESULT {nm}] split={jb['temporal']} | CA_RMSD={res.get('ca_rmsd_vs_cryoem_A')} A | "
            f"P_bind={res.get('affinity_prob_binary')} | shift0={res.get('lig_com_shift_vs_cryoem_A')} (best5={res.get('lig_com_shift_best_of_5_A')}) A | "
            f"RMSD0={res.get('exact_heavy_atom_rmsd_vs_cryoem_A')} (best5={res.get('exact_heavy_atom_rmsd_best_of_5_A')}) A | "
            f"nearest={res.get('nearest_residues_model0', [])[:3]}",
            flush=True,
        )

    out_name = "module04_boltz2_2026_benchmark.json" if args.subset == "all" else f"module04_boltz2_{args.subset}.json"
    out = {
        "schema": "11-cholu-bilayer-physics-design-module04-v2",
        "subset": args.subset,
        "boltz_version": "boltz==2.2.1 (--use_potentials, --diffusion_samples 5, seed=42)",
        "post_cutoff_targets_2026": [
            "9PB5 (Human TRPM8 + L-menthol in native vesicles, released 2026-03-25)",
            "9P8Y (Human TRPM8 closed apo homotetramer, released 2026-03-25)",
            "9WVX (Human MRGPRX2 + peptide agonist DKD2, released 2026-09-30)",
        ],
        "pre_cutoff_target_note": "7S8O (MRGPRX2 + (R)-ZINC-3573, released 2021-11-17) is explicitly tagged PRE_CUTOFF_2021 and never claimed as post-cutoff.",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "results": results,
    }
    (PROC / out_name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== MODULE 04 (v2 subset={args.subset}) COMPLETE ({len(results)} jobs) ===", flush=True)


if __name__ == "__main__":
    main()
