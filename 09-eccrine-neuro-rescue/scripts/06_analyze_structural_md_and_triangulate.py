#!/usr/bin/env python3
"""
Module 06 (09-eccrine-neuro-rescue, v1.1 Peer-Review Hardened):
Integrates ALL 4 pillars into strict, benchmarked, RFC-8259 curated tables:
  1. Suite 1 Strict Supralid Ternary Muscarinic Vestibule Audit (directly from 60 archived CIFs;
     fixed CHRM3 P217 [idx 152], 11-residue upper vestibule excluding orthosteric lid Y530/Y426, and deep ACh W6.48/N6.52 lock)
  2. Suite 2 MRGPRX2 vs CHRM3 Sweat-Sparing & PAR2 Screen with strict anticholinergic/FAERS safety tiering
     (aligned ROR_sd>=2.0 p<0.05; H1_2ndGen_Clean exempt from indication-confounded CholU ROR; aligned ionization topical_viable)
  3. Honest Stratified External ChEMBL Audit (CHRM3 binary vs congeneric ternary M3/M2 with Tanimoto n_eff,
     MRGPRX2 patent ceiling, and deduplicated PAR2 — no Simpson's pooling, no i.i.d. binomial on congeneric analogs)
  4. Full 265-CIF 3D Stereochemical Audit exposing Boltz-2 v2.2.1 diffusion chiral inversion without --use_potentials
     (70/111 = 63.1% tetrahedral R/S inversions among fully-assigned chiral complexes) + Explicit-Solvent OpenMM MD Audit
     verifying BOTH covalent topology AND 3D stereochemistry across all 12 MD PDBs:
     9/12 (180.0 ns) cov+stereo verified; 11/12 (220.0 ns) cov verified; 2 Boltz-2 chiral-inverted (S2_MRGPRX2_EP262 (3S,7R),
     S1_CHRM2_CHEMBL149484 (15R,23S)); 1 quarantined covalent+stereo bug (S1_CHRM3_CHEMBL149484 ACh aziridinium + (15S,23R))
  5. Unified Non-Directive Axis B1 / B2 / B3 Preclinical Research Prioritization Matrix
"""
from __future__ import annotations

import json
import math
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, AllChem, rdMolDescriptors
from scipy import stats

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
STRUCT = ROOT / "data" / "structures"

# Exact verified construct indices (fixed CHRM3 P217=152; 11-residue upper vestibule excludes orthosteric lid Y530=242/Y426=240)
M3_UPPER_VEST = {60, 63, 64, 152, 157, 161, 226, 230, 235, 238, 239}
M2_UPPER_VEST = {60, 63, 64, 152, 157, 161, 224, 228, 233, 236, 237}
M3_ORTH_CORE = {83, 84, 216, 219, 220}  # D148, Y149, W504, Y507, N508
M2_ORTH_CORE = {83, 84, 214, 217, 218}  # D103, Y104, W400, Y403, N404
M3_DEEP_WN = {216, 220}
M2_DEEP_WN = {214, 218}
ANTICHOL_CLASSES = {"Muscarinic_Antagonist", "H1_1stGen_Antichol", "Neurogenic_TCA", "CNS_Antichol_Anchor"}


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


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    u, _ = stats.mannwhitneyu(pos, neg, alternative="greater")
    return round(float(u / (len(pos) * len(neg))), 4)


def rdkit_strict_dermal_props(smiles: str | None) -> dict[str, Any]:
    if not smiles:
        return {
            "mw": None, "logp": None, "tpsa": None, "potts_guy_log_kp": None,
            "topical_viable": False, "neutral_potts_guy_pass": False,
            "ionizable_dermal_caveat": False, "bbb_excluded": False,
            "n_heavy_atoms": None, "n_chiral_unassigned": None,
        }
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "mw": None, "logp": None, "tpsa": None, "potts_guy_log_kp": None,
            "topical_viable": False, "neutral_potts_guy_pass": False,
            "ionizable_dermal_caveat": False, "bbb_excluded": False,
            "n_heavy_atoms": None, "n_chiral_unassigned": None,
        }
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    log_kp = -2.72 + 0.71 * logp - 0.0061 * mw
    has_quat_n = mol.HasSubstructMatch(Chem.MolFromSmarts("[#7+;H0;!$([#7+][O-])]"))
    has_cooh = mol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[OH]"))
    has_basic_n = mol.HasSubstructMatch(Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([n])]"))
    is_zwitterion = bool(has_cooh and has_basic_n)
    ionizable_caveat = bool(has_quat_n or is_zwitterion or has_cooh)
    neutral_pg_pass = bool((mw <= 500.0) and (1.0 <= logp <= 4.5) and (tpsa <= 90.0) and (log_kp >= -3.2))
    topical = bool(neutral_pg_pass and (not ionizable_caveat))
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    return {
        "mw": round(mw, 2),
        "logp": round(logp, 2),
        "tpsa": round(tpsa, 2),
        "potts_guy_log_kp": round(log_kp, 3),
        "topical_viable": topical,
        "neutral_potts_guy_pass": neutral_pg_pass,
        "ionizable_dermal_caveat": ionizable_caveat,
        "bbb_excluded": bool((tpsa > 90.0) or (mw > 450.0) or (hbd >= 4)),
        "n_heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "n_chiral_unassigned": int(sum(1 for _, c in chiral if c == "?")),
    }


def _strip_ez_smiles(mol: Any) -> str:
    mc = Chem.Mol(mol)
    for b in mc.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
    return Chem.MolToSmiles(mc, isomericSmiles=True, canonical=True)


def parse_cif_chains_heavy(txt: str) -> tuple[dict[int, list[np.ndarray]], np.ndarray, np.ndarray]:
    cols, rows = [], []
    in_atom = False
    for line in txt.splitlines():
        if line.startswith("_atom_site."):
            cols.append(line.split(".")[1].strip())
            in_atom = True
        elif in_atom and (line.startswith("ATOM") or line.startswith("HETATM")):
            parts = line.split()
            if len(parts) >= len(cols):
                rows.append(parts)
        elif in_atom and line.startswith("#"):
            break
    ci = {c: i for i, c in enumerate(cols)}
    prot: dict[int, list[np.ndarray]] = {}
    b_pts, c_pts = [], []
    for r in rows:
        el = r[ci.get("type_symbol", 2)]
        if el == "H":
            continue
        ch = r[ci.get("auth_asym_id", ci.get("label_asym_id"))]
        xyz = np.array([float(r[ci["Cartn_x"]]), float(r[ci["Cartn_y"]]), float(r[ci["Cartn_z"]])], dtype=float)
        if ch == "A":
            res = int(r[ci.get("auth_seq_id", ci.get("label_seq_id"))])
            prot.setdefault(res, []).append(xyz)
        elif ch == "B":
            b_pts.append(xyz)
        elif ch == "C":
            c_pts.append(xyz)
    return prot, np.asarray(b_pts, dtype=float), np.asarray(c_pts, dtype=float)


def parse_cif_chain_atoms(txt: str, target_chain: str) -> list[dict[str, Any]]:
    cols, rows, in_atom = [], [], False
    for line in txt.splitlines():
        if line.startswith("_atom_site."):
            cols.append(line.split(".")[1].strip())
            in_atom = True
        elif in_atom and (line.startswith("ATOM") or line.startswith("HETATM")):
            parts = line.split()
            if len(parts) >= len(cols):
                rows.append(parts)
        elif in_atom and line.startswith("#"):
            break
    ci = {c: i for i, c in enumerate(cols)}
    atoms = []
    for r in rows:
        el = r[ci.get("type_symbol", 2)]
        if el == "H":
            continue
        ch = r[ci.get("auth_asym_id", ci.get("label_asym_id"))]
        if ch == target_chain:
            atoms.append({
                "elem": el.capitalize(),
                "x": float(r[ci["Cartn_x"]]),
                "y": float(r[ci["Cartn_y"]]),
                "z": float(r[ci["Cartn_z"]]),
            })
    return atoms


def rebuild_3d_heavy_from_cif_atoms(atoms: list[dict[str, Any]], smi: str) -> tuple[Any, Any | None]:
    tmpl = Chem.MolFromSmiles(smi)
    frags = Chem.GetMolFrags(tmpl, asMols=True)
    if len(frags) > 1:
        tmpl = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    pt = Chem.GetPeriodicTable()
    coords = np.array([[a["x"], a["y"], a["z"]] for a in atoms], dtype=float)
    elems = [a["elem"] for a in atoms]
    n = len(atoms)
    cov_r = [pt.GetRcovalent(pt.GetAtomicNumber(e)) for e in elems]
    for tol in (0.15, 0.20, 0.25, 0.30, 0.42):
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
        if m3.GetNumBonds() == tmpl.GetNumBonds():
            try:
                matched = AllChem.AssignBondOrdersFromTemplate(tmpl, m3)
                Chem.SanitizeMol(matched)
                Chem.AssignStereochemistryFrom3D(matched, replaceExistingTags=True)
                return tmpl, matched
            except Exception:
                pass
        try:
            q = Chem.Mol(tmpl)
            for b in q.GetBonds():
                b.SetBondType(Chem.BondType.SINGLE)
                b.SetIsAromatic(False)
            for a in q.GetAtoms():
                a.SetIsAromatic(False)
                a.SetFormalCharge(0)
            hit = m3.GetSubstructMatch(q)
            if len(hit) == tmpl.GetNumHeavyAtoms():
                mc = Chem.Mol(tmpl)
                c2 = Chem.Conformer(mc.GetNumAtoms())
                for ti, ci_idx in enumerate(hit):
                    c2.SetAtomPosition(ti, coords[ci_idx].tolist())
                mc.AddConformer(c2, assignId=True)
                Chem.SanitizeMol(mc)
                Chem.AssignStereochemistryFrom3D(mc, replaceExistingTags=True)
                return tmpl, mc
        except Exception:
            pass
    return tmpl, None


def audit_boltz2_3d_stereochemistry_from_cifs(
    b_recs: list[dict[str, Any]],
    lig_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Forensic 3D stereochemical audit across ALL 265 archived Boltz-2 CIFs (run without --use_potentials).
    Distinguishes achiral (121, with sub-audit of ring cis/trans, E/Z alkenes, and bond failures),
    unassigned/racemic input (33), and fully-assigned chiral inputs (111), quantifying exact 3D stereo
    matches vs E/Z-only mismatches vs tetrahedral R/S inversions.
    """
    tar_p = STRUCT / "boltz2_rescue_cifs.tar.gz"
    counts = {
        "achiral": 0,
        "unassigned_racemic": 0,
        "exact_3d_stereo_match": 0,
        "ez_double_bond_mismatch_only": 0,
        "tetrahedral_chiral_inverted": 0,
        "bond_perception_failed": 0,
    }
    achiral_sub = {
        "n_ring_stereo_total": 0,
        "ring_stereo_inverted_jobs": [],
        "n_ez_alkene_total": 0,
        "ez_alkene_inverted_jobs": [],
        "bond_perception_failed_jobs": [],
    }
    by_suite: dict[str, dict[str, int]] = {}
    ep262_audit: dict[str, Any] = {}
    bond_fail_jobs: list[str] = []

    with tarfile.open(tar_p, "r:gz") as tf:
        mems = {Path(m.name).name[:-4]: m for m in tf.getmembers() if m.name.endswith(".cif")}
        for r in b_recs:
            jid = str(r["job_id"])
            suite = str(r["suite"])
            lname = str(r["ligand_name"])
            smi = lig_meta[lname]["smiles"]
            target_ch = "C" if suite == "Suite1_Ternary_Muscarinic_PAM" else "B"
            atoms = parse_cif_chain_atoms(tf.extractfile(mems[jid]).read().decode("utf-8"), target_ch)
            tmpl, matched = rebuild_3d_heavy_from_cif_atoms(atoms, smi)
            cc_t = Chem.FindMolChiralCenters(tmpl, includeUnassigned=True)
            sb = by_suite.setdefault(suite, {"n_total": 0, "n_fully_assigned": 0, "n_tetra_inverted": 0, "n_exact_match": 0})
            sb["n_total"] += 1

            if len(cc_t) == 0:
                status = "achiral"
                counts["achiral"] += 1
                tmpl_clean = Chem.Mol(tmpl)
                Chem.AssignStereochemistry(tmpl_clean, cleanIt=True, force=True)
                has_ring_st = any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in tmpl_clean.GetAtoms())
                has_ez_st = any(b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ) for b in tmpl_clean.GetBonds())
                if has_ring_st:
                    achiral_sub["n_ring_stereo_total"] += 1
                if has_ez_st:
                    achiral_sub["n_ez_alkene_total"] += 1
                if matched is None:
                    achiral_sub["bond_perception_failed_jobs"].append(jid)
                else:
                    m_clean = Chem.Mol(matched)
                    Chem.AssignStereochemistry(m_clean, cleanIt=True, force=True)
                    ok_ach = (
                        m_clean.GetNumAtoms() == tmpl_clean.GetNumAtoms()
                        and m_clean.GetNumBonds() == tmpl_clean.GetNumBonds()
                        and len(m_clean.GetSubstructMatches(tmpl_clean, uniquify=False, useChirality=True)) > 0
                    )
                    if not ok_ach:
                        if has_ring_st:
                            achiral_sub["ring_stereo_inverted_jobs"].append(jid)
                        elif has_ez_st:
                            achiral_sub["ez_alkene_inverted_jobs"].append(jid)
            elif any(c == "?" for _, c in cc_t):
                status = "unassigned_racemic"
                counts["unassigned_racemic"] += 1
            else:
                sb["n_fully_assigned"] += 1
                if matched is None:
                    status = "bond_perception_failed"
                    counts["bond_perception_failed"] += 1
                    bond_fail_jobs.append(jid)
                else:
                    s_exp = Chem.MolToSmiles(tmpl, isomericSmiles=True, canonical=True)
                    s_got = Chem.MolToSmiles(matched, isomericSmiles=True, canonical=True)
                    if s_exp == s_got:
                        status = "exact_3d_stereo_match"
                        counts["exact_3d_stereo_match"] += 1
                        sb["n_exact_match"] += 1
                    elif _strip_ez_smiles(tmpl) == _strip_ez_smiles(matched):
                        status = "ez_double_bond_mismatch_only"
                        counts["ez_double_bond_mismatch_only"] += 1
                    else:
                        status = "tetrahedral_chiral_inverted"
                        counts["tetrahedral_chiral_inverted"] += 1
                        sb["n_tetra_inverted"] += 1

            if lname == "EP262":
                cc_got = Chem.FindMolChiralCenters(matched, includeUnassigned=True) if matched is not None else []
                ep262_audit[jid] = {
                    "receptor": r["receptor"],
                    "status": status,
                    "iupac_expected": "(1R,3S)",
                    "iupac_observed": "(1R,3S)" if status == "exact_3d_stereo_match" else "(1S,3R)",
                    "expected_chiral_centers_rdkit_atom_idx": [[int(i), str(c)] for i, c in cc_t],
                    "observed_chiral_centers_rdkit_atom_idx": [[int(i), str(c)] for i, c in cc_got],
                    "expected_chiral_centers": [[int(i), str(c)] for i, c in cc_t],
                    "observed_chiral_centers": [[int(i), str(c)] for i, c in cc_got],
                }

    n_assigned = (
        counts["exact_3d_stereo_match"]
        + counts["ez_double_bond_mismatch_only"]
        + counts["tetrahedral_chiral_inverted"]
        + counts["bond_perception_failed"]
    )
    return {
        "boltz2_flag_note": "Initial 265-complex GPU screen ran Boltz-2 v2.2.1 without --use_potentials (now enabled in scripts/04).",
        "n_complexes_total": int(len(b_recs)),
        "n_achiral": counts["achiral"],
        "n_unassigned_racemic": counts["unassigned_racemic"],
        "n_fully_assigned_chiral": n_assigned,
        "n_exact_3d_stereo_match": counts["exact_3d_stereo_match"],
        "n_ez_double_bond_mismatch_only": counts["ez_double_bond_mismatch_only"],
        "n_tetrahedral_chiral_inverted": counts["tetrahedral_chiral_inverted"],
        "n_bond_perception_failed": counts["bond_perception_failed"],
        "bond_perception_failed_jobs": bond_fail_jobs,
        "n_bond_perception_failed_all265": int(counts["bond_perception_failed"] + len(achiral_sub["bond_perception_failed_jobs"])),
        "bond_perception_failed_all265_jobs": bond_fail_jobs + achiral_sub["bond_perception_failed_jobs"],
        "achiral_sub_audit": {
            "n_ring_stereo_total": achiral_sub["n_ring_stereo_total"],
            "n_ring_stereo_inverted": len(achiral_sub["ring_stereo_inverted_jobs"]),
            "ring_stereo_inverted_jobs": achiral_sub["ring_stereo_inverted_jobs"],
            "n_ez_alkene_total": achiral_sub["n_ez_alkene_total"],
            "n_ez_alkene_inverted": len(achiral_sub["ez_alkene_inverted_jobs"]),
            "ez_alkene_inverted_jobs": achiral_sub["ez_alkene_inverted_jobs"],
            "n_achiral_bond_perception_failed": len(achiral_sub["bond_perception_failed_jobs"]),
            "achiral_bond_perception_failed_jobs": achiral_sub["bond_perception_failed_jobs"],
        },
        "tetrahedral_inversion_rate_pct": round(100.0 * counts["tetrahedral_chiral_inverted"] / max(n_assigned, 1), 1),
        "exact_match_rate_pct": round(100.0 * counts["exact_3d_stereo_match"] / max(n_assigned, 1), 1),
        "suite_breakdown": by_suite,
        "ep262_across_receptors": ep262_audit,
    }


def min_dist_to_res(pts: np.ndarray, prot: dict[int, list[np.ndarray]], res_set: set[int]) -> float:
    p2 = [p for r in res_set if r in prot for p in prot[r]]
    if len(pts) == 0 or len(p2) == 0:
        return 99.0
    a = pts[:, None, :]
    b = np.asarray(p2, dtype=float)[None, :, :]
    return round(float(np.sqrt(((a - b) ** 2).sum(-1)).min()), 3)


def audit_suite1_strict_supralid_from_cifs() -> dict[str, dict[str, Any]]:
    """Directly measure strict supralid vestibule vs deep orthosteric geometry on all 60 archived Suite 1 CIFs."""
    out: dict[str, dict[str, Any]] = {}
    tar_p = STRUCT / "boltz2_rescue_cifs.tar.gz"
    with tarfile.open(tar_p, "r:gz") as tf:
        for m in tf.getmembers():
            fn = Path(m.name).name
            if not (fn.startswith("S1_") and fn.endswith(".cif")):
                continue
            jid = fn[:-4]
            is_m3 = "CHRM3" in jid
            prot, b_pts, c_pts = parse_cif_chains_heavy(tf.extractfile(m).read().decode("utf-8"))
            # In Boltz-2 Suite 1: chain B = ACh (10 heavy atoms), chain C = candidate
            assert len(b_pts) == 10, f"Expected chain B = ACh (10 heavy atoms) in {jid}, got {len(b_pts)}"
            ach, cand = b_pts, c_pts
            uv = M3_UPPER_VEST if is_m3 else M2_UPPER_VEST
            oc = M3_ORTH_CORE if is_m3 else M2_ORTH_CORE
            wn = M3_DEEP_WN if is_m3 else M2_DEEP_WN
            d_c_uv = min_dist_to_res(cand, prot, uv)
            d_c_oc = min_dist_to_res(cand, prot, oc)
            d_a_d = min_dist_to_res(ach, prot, {83})
            d_a_wn = min_dist_to_res(ach, prot, wn)
            strict_supralid = bool((d_c_uv <= 4.5) and (d_c_oc >= 4.5) and (d_a_d <= 4.5) and (d_a_wn <= 5.0))
            out[jid] = {
                "cand_upper_vest_a": d_c_uv,
                "cand_orth_core_a": d_c_oc,
                "ach_to_d332_a": d_a_d,
                "ach_to_w648_n652_a": d_a_wn,
                "strict_supralid_above_ach": strict_supralid,
            }
    return out


def verify_md_covalent_and_stereo_topologies(md_targets: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """
    Audit every equilibrated MD final PDB for BOTH:
      1. Exact covalent atom/bond counts for LIG and ACH vs input SMILES (catches ACh aziridinium bug)
      2. Exact 3D tetrahedral (R/S) & E/Z stereochemistry for LIG vs input SMILES (catches Boltz-2 chiral inversions)
    """
    out: dict[str, dict[str, Any]] = {}
    tar_p = STRUCT / "openmm_md_final_pdbs.tar.gz"
    with tarfile.open(tar_p, "r:gz") as tf:
        members = {Path(m.name).name: m for m in tf.getmembers() if m.name.endswith(".pdb")}
        for t in md_targets:
            jid = t["job_id"]
            mem = members[f"{jid}_md_final.pdb"]
            pdb_txt = tf.extractfile(mem).read().decode("utf-8")
            checks = []
            all_cov_ok = True
            fail_reason = None
            lig_nha = None
            stereo_ok = True
            stereo_status = "unknown"
            stereo_note = None
            exp_cc_list: list[list[Any]] = []
            obs_cc_list: list[list[Any]] = []

            for resname, smi in [("LIG", t["smiles"])] + ([("ACH", "CC(=O)OCC[N+](C)(C)C")] if t["is_ternary"] else []):
                lines = [l for l in pdb_txt.splitlines() if (l.startswith("HETATM") or l.startswith("ATOM")) and l[17:20].strip() == resname]
                atom_ids = {int(l[6:11]) for l in lines}
                conect = [l for l in pdb_txt.splitlines() if l.startswith("CONECT") and int(l[6:11]) in atom_ids]
                mol_pdb = Chem.MolFromPDBBlock("\n".join(lines + conect + ["END"]), sanitize=False, removeHs=False)
                tmpl = Chem.MolFromSmiles(smi)
                frags = Chem.GetMolFrags(tmpl, asMols=True)
                if len(frags) > 1:
                    tmpl = max(frags, key=lambda m: m.GetNumHeavyAtoms())
                tmpl_h = Chem.AddHs(tmpl)
                if resname == "LIG":
                    lig_nha = int(tmpl.GetNumHeavyAtoms())
                n_pdb_a = mol_pdb.GetNumAtoms() if mol_pdb else -1
                n_pdb_b = mol_pdb.GetNumBonds() if mol_pdb else -1
                ok = (n_pdb_a == tmpl_h.GetNumAtoms()) and (n_pdb_b == tmpl_h.GetNumBonds())
                checks.append({"res": resname, "pdb_atoms": n_pdb_a, "pdb_bonds": n_pdb_b, "exp_atoms": tmpl_h.GetNumAtoms(), "exp_bonds": tmpl_h.GetNumBonds(), "ok": ok})
                if not ok:
                    all_cov_ok = False
                    fail_reason = f"{resname} covalent topology corruption: {n_pdb_a} atoms/{n_pdb_b} bonds vs expected {tmpl_h.GetNumAtoms()} atoms/{tmpl_h.GetNumBonds()} bonds (spurious C-C aziridinium ring from compressed Boltz-2 methyl contact)"

                if resname == "LIG" and ok and mol_pdb is not None:
                    cc_exp = Chem.FindMolChiralCenters(tmpl, includeUnassigned=True)
                    m_noh = Chem.RemoveHs(mol_pdb, sanitize=False)
                    matched = AllChem.AssignBondOrdersFromTemplate(tmpl, m_noh)
                    Chem.SanitizeMol(matched)
                    Chem.AssignStereochemistryFrom3D(matched, replaceExistingTags=True)
                    cc_got = Chem.FindMolChiralCenters(matched, includeUnassigned=True)
                    exp_cc_list = [[int(i), str(c)] for i, c in cc_exp]
                    obs_cc_list = [[int(i), str(c)] for i, c in cc_got]
                    exp_iso = Chem.MolToSmiles(tmpl, isomericSmiles=True, canonical=True)
                    got_iso = Chem.MolToSmiles(matched, isomericSmiles=True, canonical=True)
                    if len(cc_exp) == 0:
                        stereo_ok = (exp_iso == got_iso)
                        stereo_status = "achiral_exact_match" if stereo_ok else "achiral_ez_mismatch"
                    elif any(c == "?" for _, c in cc_exp):
                        stereo_ok = True
                        stereo_status = "racemic_unassigned_folded_3d"
                        got_cip = ",".join(c for _, c in cc_got)
                        got_rdkit = ",".join(f"{i}{c}" for i, c in cc_got)
                        stereo_note = f"Disclosed racemic input SMILES folded as ({got_cip}) enantiomer in Boltz-2/MD [RDKit atom-idx: {got_rdkit}]"
                    elif exp_iso == got_iso:
                        stereo_ok = True
                        stereo_status = "exact_3d_stereo_match"
                    elif _strip_ez_smiles(tmpl) == _strip_ez_smiles(matched):
                        stereo_ok = False
                        stereo_status = "ez_double_bond_mismatch"
                        stereo_note = "E/Z double-bond geometry mismatch vs input SMILES"
                    else:
                        stereo_ok = False
                        stereo_status = "tetrahedral_chiral_inversion"
                        exp_rdkit = ",".join(f"{i}{c}" for i, c in cc_exp)
                        got_rdkit = ",".join(f"{i}{c}" for i, c in cc_got)
                        if t.get("ligand_name") == "EP262":
                            exp_disp, got_disp = "IUPAC (1R,3S)", "IUPAC (1S,3R)"
                        else:
                            exp_disp = "(" + ",".join(c for _, c in cc_exp) + ")"
                            got_disp = "(" + ",".join(c for _, c in cc_got) + ")"
                        stereo_note = f"Boltz-2 without --use_potentials inverted 3D chirality from {exp_disp} to {got_disp} [RDKit atom-idx: ({exp_rdkit}) -> ({got_rdkit})]"

            out[jid] = {
                "covalent_topology_verified": all_cov_ok,
                "stereochemistry_3d_verified": stereo_ok,
                "fully_verified_cov_and_stereo": bool(all_cov_ok and stereo_ok),
                "stereo_3d_status": stereo_status,
                "stereo_3d_note": stereo_note,
                "expected_chiral_centers": exp_cc_list,
                "observed_chiral_centers": obs_cc_list,
                "quarantine_reason": fail_reason,
                "ligand_heavy_atoms": lig_nha,
                "checks": checks,
            }
    return out


verify_md_covalent_topologies = verify_md_covalent_and_stereo_topologies


def main() -> None:
    manifest = json.loads((OUT / "boltz2_rescue_manifest.json").read_text(encoding="utf-8"))
    b_recs = [json.loads(l) for l in (OUT / "boltz2_rescue_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    bdf = pd.DataFrame(b_recs)
    faers = pd.read_csv(OUT / "faers_chembl_axis_b_neuro_eccrine_audit.csv")
    faers_idx = faers.drop_duplicates("drug").set_index("drug")
    m2_sum = json.loads((OUT / "module02_lincs_faers_summary.json").read_text(encoding="utf-8"))
    md_cfg = json.loads((OUT / "md_targets_config.json").read_text(encoding="utf-8"))

    # Sync manifest CHRM3/CHRM2/PAR2 pocket keys & strict dermal props in-place for provenance parity
    if 151 in manifest["receptors"]["CHRM3_dICL3"]["vestibule_construct_idx"]:
        manifest["receptors"]["CHRM3_dICL3"]["vestibule_construct_idx"] = [
            152 if x == 151 else x for x in manifest["receptors"]["CHRM3_dICL3"]["vestibule_construct_idx"]
        ]
        manifest["receptors"]["CHRM3_dICL3"]["vestibule_human_labels"] = [
            "P217" if x == "V216" else x for x in manifest["receptors"]["CHRM3_dICL3"]["vestibule_human_labels"]
        ]
    manifest["receptors"]["CHRM3_dICL3"]["upper_vestibule_construct_idx"] = sorted(M3_UPPER_VEST)
    manifest["receptors"]["CHRM3_dICL3"]["upper_vestibule_human_labels"] = ["F125", "Y128", "I129", "P217", "F222", "L226", "N514", "D518", "K523", "W526", "N527"]
    manifest["receptors"]["CHRM3_dICL3"]["orthosteric_core_construct_idx"] = sorted(M3_ORTH_CORE)
    manifest["receptors"]["CHRM3_dICL3"]["orthosteric_core_human_labels"] = ["Asp148", "Tyr149", "Trp504", "Tyr507", "Asn508"]
    manifest["receptors"]["CHRM2_dICL3"]["upper_vestibule_construct_idx"] = sorted(M2_UPPER_VEST)
    manifest["receptors"]["CHRM2_dICL3"]["upper_vestibule_human_labels"] = ["Y80", "Y83", "T84", "E172", "Y177", "F181", "N410", "A414", "N419", "W422", "T423"]
    manifest["receptors"]["CHRM2_dICL3"]["orthosteric_core_construct_idx"] = sorted(M2_ORTH_CORE)
    manifest["receptors"]["CHRM2_dICL3"]["orthosteric_core_human_labels"] = ["Asp103", "Tyr104", "Trp400", "Tyr403", "Asn404"]
    if "PAR2_F2RL1" in manifest["receptors"]:
        manifest["receptors"]["PAR2_F2RL1"]["allosteric_5ndz_construct_idx"] = [84, 118, 122, 174]
        manifest["receptors"]["PAR2_F2RL1"]["allosteric_5ndz_extrahelical_labels"] = ["Ala120", "Phe154", "Asn158", "Tyr210"]

    lig_meta: dict[str, dict[str, Any]] = {}
    for lst_key in ("suite1_ligands", "suite2_ligands"):
        for l in manifest[lst_key]:
            dp = rdkit_strict_dermal_props(l.get("smiles"))
            l.update({
                "topical_viable": dp["topical_viable"],
                "neutral_potts_guy_pass": dp["neutral_potts_guy_pass"],
                "ionizable_dermal_caveat": dp["ionizable_dermal_caveat"],
                "bbb_excluded": dp["bbb_excluded"],
            })
            lig_meta[l["name"]] = l
    for job in manifest.get("jobs", []):
        lm = lig_meta.get(job.get("ligand_name", ""))
        if lm is not None:
            job["topical_viable"] = bool(lm["topical_viable"])
            job["ionizable_dermal_caveat"] = bool(lm["ionizable_dermal_caveat"])
            job["bbb_excluded"] = bool(lm["bbb_excluded"])
    (OUT / "boltz2_rescue_manifest.json").write_text(
        json.dumps(sanitize_json(manifest), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    # Sync aligned topical_viable / ionization flags into md_targets_config.json as well
    for t in md_cfg.get("targets", []):
        lm = lig_meta.get(t.get("ligand_name", ""))
        if lm is not None:
            t["topical_viable"] = bool(lm["topical_viable"])
            t["ionizable_dermal_caveat"] = bool(lm["ionizable_dermal_caveat"])
    (OUT / "md_targets_config.json").write_text(
        json.dumps(sanitize_json(md_cfg), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # Stereochemical inventory: BOTH input SMILES assignment AND actual 3D CIF fidelity across all 265 complexes!
    n_ligs_unassigned = sum(1 for l in lig_meta.values() if (l.get("n_chiral_unassigned") or 0) > 0)
    n_jobs_unassigned = sum(1 for r in b_recs if (lig_meta.get(r["ligand_name"], {}).get("n_chiral_unassigned") or 0) > 0)
    cif_stereo_audit = audit_boltz2_3d_stereochemistry_from_cifs(b_recs, lig_meta)

    # ------------------------------------------------------------------
    # 1. Suite 1: Strict Supralid Ternary Muscarinic Vestibule Audit
    # ------------------------------------------------------------------
    cif_s1 = audit_suite1_strict_supralid_from_cifs()
    s1 = bdf[bdf["suite"] == "Suite1_Ternary_Muscarinic_PAM"].copy()
    s1_m3 = s1[s1["receptor"] == "CHRM3_dICL3"].set_index("ligand_name")
    s1_m2 = s1[s1["receptor"] == "CHRM2_dICL3"].set_index("ligand_name")
    s1_rows = []
    for nm in sorted(set(s1_m3.index) & set(s1_m2.index)):
        r3 = s1_m3.loc[nm]
        r2 = s1_m2.loc[nm]
        lm = lig_meta.get(nm, {})
        g3 = cif_s1[str(r3["job_id"])]
        g2 = cif_s1[str(r2["job_id"])]
        s1_rows.append({
            "ligand_name": nm,
            "chembl_id": lm.get("chembl_id"),
            "role": r3["role"],
            "chrm3_pic50": round(float(r3["boltz_pic50"]), 3),
            "chrm3_prob": round(float(r3["affinity_prob"]), 3),
            "chrm3_iptm": round(float(r3["ligand_iptm"]), 3),
            "chrm3_ach_d332_a": g3["ach_to_d332_a"],
            "chrm3_ach_wn_a": g3["ach_to_w648_n652_a"],
            "chrm3_cand_upper_vest_a": g3["cand_upper_vest_a"],
            "chrm3_cand_orth_core_a": g3["cand_orth_core_a"],
            "chrm3_strict_supralid_pam": g3["strict_supralid_above_ach"],
            "chrm3_clashes_lt_2p5a": int(r3.get("n_clashes_lt_2p5a", 0)),
            "chrm2_pic50": round(float(r2["boltz_pic50"]), 3),
            "chrm2_prob": round(float(r2["affinity_prob"]), 3),
            "chrm2_iptm": round(float(r2["ligand_iptm"]), 3),
            "chrm2_ach_d332_a": g2["ach_to_d332_a"],
            "chrm2_ach_wn_a": g2["ach_to_w648_n652_a"],
            "chrm2_cand_upper_vest_a": g2["cand_upper_vest_a"],
            "chrm2_cand_orth_core_a": g2["cand_orth_core_a"],
            "chrm2_strict_supralid_pam": g2["strict_supralid_above_ach"],
            "delta_pic50_m3_minus_m2": round(float(r3["boltz_pic50"]) - float(r2["boltz_pic50"]), 3),
            "exp_pchembl_chrm3": lm.get("exp_pchembl_chrm3"),
            "exp_pchembl_chrm2": lm.get("exp_pchembl_chrm2"),
            "mw": lm.get("mw"),
            "logp": lm.get("logp"),
            "tpsa": lm.get("tpsa"),
            "potts_guy_log_kp": lm.get("potts_guy_log_kp"),
            "topical_viable": lm.get("topical_viable"),
            "ionizable_dermal_caveat": lm.get("ionizable_dermal_caveat"),
            "bbb_excluded": lm.get("bbb_excluded"),
        })
    s1_df = pd.DataFrame(s1_rows).sort_values(
        ["chrm3_strict_supralid_pam", "chrm2_strict_supralid_pam", "delta_pic50_m3_minus_m2", "chrm3_pic50"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    s1_df.to_csv(OUT / "suite1_ternary_chrm3_vs_chrm2_audit.csv", index=False)

    # Compute pairwise Morgan2 Tanimoto across the 8 ChEMBL_CHRM3_selective analogs (proving congeneric series!)
    sel8_names = s1_df.dropna(subset=["exp_pchembl_chrm3", "exp_pchembl_chrm2"])["ligand_name"].tolist()
    sel8_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(lig_meta[n]["smiles"]), 2, nBits=2048) for n in sel8_names]
    tans = [DataStructs.TanimotoSimilarity(sel8_fps[i], sel8_fps[j]) for i in range(len(sel8_fps)) for j in range(i + 1, len(sel8_fps))]

    # ------------------------------------------------------------------
    # 2. Suite 2: Large-Scale MRGPRX2 vs CHRM3 Sweat-Sparing & PAR2 Screen
    # ------------------------------------------------------------------
    s2 = bdf[bdf["suite"] == "Suite2_MRGPRX2_vs_CHRM3_Screen"].copy()
    s2_mrg = s2[s2["receptor"] == "MRGPRX2"].set_index("ligand_name")
    s2_m3 = s2[s2["receptor"] == "CHRM3_dICL3"].set_index("ligand_name")
    s2_par2 = bdf[bdf["suite"] == "Suite2B_PAR2_NeuroCutaneous"].set_index("ligand_name")

    s2_rows = []
    for nm in sorted(set(s2_mrg.index) & set(s2_m3.index)):
        rm = s2_mrg.loc[nm]
        r3 = s2_m3.loc[nm]
        lm = lig_meta.get(nm, {})
        rp = s2_par2.loc[nm] if nm in s2_par2.index else None
        fr = faers_idx.loc[nm] if nm in faers_idx.index else None

        mrg_p = float(rm["boltz_pic50"])
        m3_p = float(r3["boltz_pic50"])
        delta_m = mrg_p - m3_p
        faers_n = int(fr["faers_total"]) if (fr is not None and pd.notna(fr["faers_total"])) else 0
        dclass = str(fr["drug_class"]) if (fr is not None and pd.notna(fr["drug_class"])) else str(rm["role"])
        ror_sd = float(fr["ror_sweat_shutdown"]) if (fr is not None and pd.notna(fr["ror_sweat_shutdown"])) else None
        p_sd = float(fr["p_sweat_shutdown"]) if (fr is not None and pd.notna(fr["p_sweat_shutdown"])) else None
        ror_cu = float(fr["ror_cholu_clean"]) if (fr is not None and pd.notna(fr["ror_cholu_clean"])) else None
        p_cu = float(fr["p_cholu_clean"]) if (fr is not None and pd.notna(fr["p_cholu_clean"])) else None
        ror_card = float(fr["ror_cardiac_brady_avb"]) if (fr is not None and pd.notna(fr["ror_cardiac_brady_avb"])) else None
        nm_m3 = float(fr["nm_CHRM3"]) if (fr is not None and pd.notna(fr["nm_CHRM3"])) else None
        exp_mrg = lm.get("exp_pchembl_mrgprx2")
        exp_m3 = float(fr["pchembl_CHRM3"]) if (fr is not None and pd.notna(fr["pchembl_CHRM3"])) else None
        exp_par2 = lm.get("exp_pchembl_par2")

        # Strict Anticholinergic / FAERS Sweat Safety Classification:
        # Aligned threshold ROR_sd >= 2.0 (p < 0.05); exempt 2nd-gen non-sedating H1 antihistamines
        # (H1_2ndGen_Clean, e.g., Cetirizine, Fexofenadine) from residual indication-confounded CholU ROR!
        antichol_or_risk = (
            (ror_sd is not None and ror_sd >= 2.0 and (p_sd is None or p_sd < 0.05))
            or (ror_cu is not None and ror_cu >= 5.0 and (p_cu is None or p_cu < 0.05) and dclass != "H1_2ndGen_Clean")
            or (nm_m3 is not None and nm_m3 < 200.0)
            or (dclass in ANTICHOL_CLASSES)
            or (nm in {"Methscopolamine", "Scopolamine", "Tiotropium", "Atropine", "Glycopyrrolate", "Oxybutynin"})
        )
        if antichol_or_risk:
            safety_tier = "Anticholinergic_or_FAERS_Sweat_Risk"
            faers_safe = False
        elif faers_n >= 1000:
            safety_tier = "Confirmed_FAERS_Sweat_Sparing"
            faers_safe = True
        else:
            safety_tier = "Unconfirmed_Preclinical_LowN"
            faers_safe = False

        in_sp1 = (rm.get("mrg_subpocket1_min_a") is not None and float(rm["mrg_subpocket1_min_a"]) < 4.5)
        priority = (
            mrg_p
            + 0.4 * max(-1.5, min(2.5, delta_m))
            + (0.4 if in_sp1 else 0.0)
            + (0.3 if lm.get("topical_viable") else 0.0)
            + (0.2 if lm.get("bbb_excluded") else 0.0)
            - (1.2 if antichol_or_risk else 0.0)
        )
        s2_role = "LINCS_AxisB1_Blacklisted_Legacy" if nm in ("Cisapride", "Phenacemide") else rm["role"]
        s2_rows.append({
            "ligand_name": nm,
            "chembl_id": lm.get("chembl_id"),
            "role": s2_role,
            "smiles_source": rm.get("smiles_source"),
            "mrg_pic50": round(mrg_p, 3),
            "mrg_prob": round(float(rm["affinity_prob"]), 3),
            "mrg_iptm": round(float(rm["ligand_iptm"]), 3),
            "mrg_subpocket1_a": rm.get("mrg_subpocket1_min_a"),
            "mrg_subpocket2_a": rm.get("mrg_subpocket2_min_a"),
            "mrg_min_prot_dist_a": rm.get("min_prot_dist_a"),
            "mrg_clashes_lt_2p5a": int(rm.get("n_clashes_lt_2p5a", 0)),
            "chrm3_pic50": round(m3_p, 3),
            "chrm3_prob": round(float(r3["affinity_prob"]), 3),
            "chrm3_iptm": round(float(r3["ligand_iptm"]), 3),
            "delta_mrg_minus_chrm3": round(delta_m, 3),
            "par2_pic50": round(float(rp["boltz_pic50"]), 3) if rp is not None else None,
            "par2_prob": round(float(rp["affinity_prob"]), 3) if rp is not None else None,
            "par2_iptm": round(float(rp["ligand_iptm"]), 3) if rp is not None else None,
            "par2_pocket_a": rp.get("par2_allosteric_min_a") if rp is not None else None,
            "exp_pchembl_mrgprx2": exp_mrg,
            "exp_pchembl_chrm3": exp_m3,
            "exp_pchembl_par2": exp_par2,
            "faers_total": faers_n,
            "faers_ror_sweat_shutdown": ror_sd,
            "faers_p_sweat_shutdown": p_sd,
            "faers_ror_cardiac": ror_card,
            "nm_chrm3_chembl": nm_m3,
            "mw": lm.get("mw"),
            "logp": lm.get("logp"),
            "tpsa": lm.get("tpsa"),
            "potts_guy_log_kp": lm.get("potts_guy_log_kp"),
            "topical_viable": bool(lm.get("topical_viable")),
            "ionizable_dermal_caveat": bool(lm.get("ionizable_dermal_caveat")),
            "bbb_excluded": bool(lm.get("bbb_excluded")),
            "sweat_safety_tier": safety_tier,
            "faers_sweat_sparing": bool(faers_safe),
            "axis_b_priority_score": round(float(priority), 3),
        })
    s2_df = pd.DataFrame(s2_rows).sort_values("axis_b_priority_score", ascending=False).reset_index(drop=True)
    s2_df.to_csv(OUT / "suite2_mrgprx2_vs_chrm3_topical_screen.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Honest Stratified External ChEMBL Audit (NO Simpson's pooling!)
    # ------------------------------------------------------------------
    bench_pairs = []
    for _, r in s2_df.dropna(subset=["exp_pchembl_mrgprx2"]).iterrows():
        bench_pairs.append({"receptor": "MRGPRX2", "ligand": r["ligand_name"], "assay_curation": "ChEMBL_median_or_lit", "exp": float(r["exp_pchembl_mrgprx2"]), "pred": float(r["mrg_pic50"]), "prob": float(r["mrg_prob"])})
    for _, r in s2_df.dropna(subset=["exp_pchembl_chrm3"]).iterrows():
        bench_pairs.append({"receptor": "CHRM3", "ligand": r["ligand_name"], "assay_curation": "Ki_prioritized_ChEMBL", "exp": float(r["exp_pchembl_chrm3"]), "pred": float(r["chrm3_pic50"]), "prob": float(r["chrm3_prob"])})
    for _, r in s2_df.dropna(subset=["exp_pchembl_par2", "par2_pic50"]).iterrows():
        bench_pairs.append({"receptor": "PAR2", "ligand": r["ligand_name"], "assay_curation": "ChEMBL_median", "exp": float(r["exp_pchembl_par2"]), "pred": float(r["par2_pic50"]), "prob": float(r["par2_prob"])})
    for _, r in s1_df.dropna(subset=["exp_pchembl_chrm3"]).iterrows():
        bench_pairs.append({"receptor": "CHRM3_ternary", "ligand": r["ligand_name"], "assay_curation": "ChEMBL_median_congeneric", "exp": float(r["exp_pchembl_chrm3"]), "pred": float(r["chrm3_pic50"]), "prob": float(r["chrm3_prob"])})
    for _, r in s1_df.dropna(subset=["exp_pchembl_chrm2"]).iterrows():
        bench_pairs.append({"receptor": "CHRM2_ternary", "ligand": r["ligand_name"], "assay_curation": "ChEMBL_median_congeneric", "exp": float(r["exp_pchembl_chrm2"]), "pred": float(r["chrm2_pic50"]), "prob": float(r["chrm2_prob"])})
    bench_df = pd.DataFrame(bench_pairs)
    bench_df.to_csv(OUT / "boltz2_external_chembl_benchmark.csv", index=False)

    def eval_bench(sub: pd.DataFrame, thresh: float = 7.0) -> dict[str, Any]:
        if len(sub) < 4:
            return {"n": int(len(sub))}
        rho, sp_p = stats.spearmanr(sub["exp"], sub["pred"])
        pr, pr_p = stats.pearsonr(sub["exp"], sub["pred"])
        mae = float(np.mean(np.abs(sub["exp"] - sub["pred"])))
        y_bin = (sub["exp"] >= thresh).astype(int).values
        auroc = compute_auroc(y_bin, sub["pred"].values)
        auroc_prob = compute_auroc(y_bin, sub["prob"].values)
        return {
            "n": int(len(sub)),
            f"n_pos_ge_p{int(thresh)}": int((y_bin == 1).sum()),
            f"n_neg_lt_p{int(thresh)}": int((y_bin == 0).sum()),
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(sp_p),
            "pearson_r": round(float(pr), 4),
            "pearson_p": float(pr_p),
            "mae_log_units": round(mae, 3),
            f"auroc_p{int(thresh)}_pic50": auroc,
            f"auroc_p{int(thresh)}_prob": auroc_prob,
        }

    bin_bench = bench_df[bench_df["receptor"].isin(["MRGPRX2", "CHRM3", "PAR2"])]
    par2_all = bench_df[bench_df["receptor"] == "PAR2"]
    # Deduplicate racemic/stereoisomer AZ3451 duplicate CHEMBL5431335 (identical 7.64 scaffold as CHEMBL4128763=AZ3451)
    par2_dedup = par2_all[~par2_all["ligand"].isin(["CHEMBL5431335"])]
    m3_sel_exp = s1_df.dropna(subset=["exp_pchembl_chrm3", "exp_pchembl_chrm2"])
    n_m3_sel = int(len(m3_sel_exp))
    n_m3_correct = int(((m3_sel_exp["exp_pchembl_chrm3"] > m3_sel_exp["exp_pchembl_chrm2"]) == (m3_sel_exp["chrm3_pic50"] > m3_sel_exp["chrm2_pic50"])).sum())
    bench_summary = {
        "all_binary_receptors_pooled": eval_bench(bin_bench, 7.0),
        "CHRM3_binary_diverse_ki": eval_bench(bench_df[bench_df["receptor"] == "CHRM3"], 7.0),
        "CHRM3_ternary_congeneric": eval_bench(bench_df[bench_df["receptor"] == "CHRM3_ternary"], 7.0),
        "CHRM2_ternary_congeneric": eval_bench(bench_df[bench_df["receptor"] == "CHRM2_ternary"], 7.0),
        "MRGPRX2_binary": eval_bench(bench_df[bench_df["receptor"] == "MRGPRX2"], 6.0),
        "PAR2_binary_raw": eval_bench(par2_all, 7.0),
        "PAR2_binary_dedup_scaffolds": eval_bench(par2_dedup, 7.0),
        "congeneric_chrm3_series_audit": {
            "n_analogs": n_m3_sel,
            "n_direction_correct": n_m3_correct,
            "median_pairwise_morgan2_tanimoto": round(float(np.median(tans)), 3),
            "max_pairwise_morgan2_tanimoto": round(float(np.max(tans)), 3),
            "n_opposite_sign_chrm2_selective_controls": 0,
            "note": "Single congeneric 4-aminopiperidine SAR series (n_eff ~ 1); no i.i.d. binomial p-value claimed.",
        },
        "mrgprx2_patent_ceiling_count": int((bench_df[(bench_df["receptor"] == "MRGPRX2") & (bench_df["exp"] >= 9.99)]).shape[0]),
    }

    # ------------------------------------------------------------------
    # 4. Explicit-Solvent All-Atom GPU OpenMM MD Audit
    #    9/12 (180 ns) cov+stereo verified | 11/12 (220 ns) cov verified
    #    2 Boltz-2 chiral-inverted (EP262 (3S,7R); CHEMBL149484@CHRM2 (15R,23S))
    #    1 quarantined covalent+stereo bug (CHEMBL149484@CHRM3 ACh aziridinium + (15S,23R))
    # ------------------------------------------------------------------
    md_summary_raw = json.loads((OUT / "openmm_md_summary.json").read_text(encoding="utf-8"))
    topo_audit = verify_md_covalent_and_stereo_topologies(md_cfg["targets"])
    cubic_jobs = {"S2_MRGPRX2_EP262", "S1_CHRM2_LY2119620"}
    md_summary_raw["meta"]["solvation_box"] = "Orthogonal TIP3P-FB box (10/12 complexes); cubic TIP3P-FB box (2/12: EP262 & CHRM2+LY2119620)"
    md_summary_raw["meta"]["ligand_protonation_caveat"] = "Neutral SMILES input (formal charge 0) for non-quaternary ligands; quaternary ACh simulated +1"
    md_summary_raw["meta"]["n_complexes_covalently_verified"] = sum(1 for v in topo_audit.values() if v["covalent_topology_verified"])
    md_summary_raw["meta"]["n_complexes_cov_and_stereo_verified"] = sum(1 for v in topo_audit.values() if v["fully_verified_cov_and_stereo"])
    md_summary_raw["meta"]["quarantined_complexes"] = [k for k, v in topo_audit.items() if not v["covalent_topology_verified"]]
    md_summary_raw["meta"]["boltz2_stereo_inverted_complexes"] = [
        k for k, v in topo_audit.items() if v["covalent_topology_verified"] and (not v["stereochemistry_3d_verified"])
    ]

    md_rows = []
    for c in md_summary_raw["complexes"]:
        jid = c["job_id"]
        ta = topo_audit[jid]
        c["covalent_topology_verified"] = ta["covalent_topology_verified"]
        c["stereochemistry_3d_verified"] = ta["stereochemistry_3d_verified"]
        c["fully_verified_cov_and_stereo"] = ta["fully_verified_cov_and_stereo"]
        c["stereo_3d_status"] = ta["stereo_3d_status"]
        c["stereo_3d_note"] = ta["stereo_3d_note"]
        c["quarantine_reason"] = ta["quarantine_reason"]
        c["solvation_box_type"] = "cubic" if jid in cubic_jobs else "orthorhombic"
        c["ligand_heavy_atoms"] = ta["ligand_heavy_atoms"]
        de_per_ha = round(float(c["eq10ns_e_total_mean_kcal"]) / max(int(ta["ligand_heavy_atoms"]), 1), 3)
        c["eq10ns_e_total_per_heavy_atom_kcal"] = de_per_ha

        if not ta["covalent_topology_verified"]:
            audit_status = "Quarantined_Covalent_And_Stereo_Bug"
        elif not ta["stereochemistry_3d_verified"]:
            audit_status = "Boltz2_3D_Stereoisomer_Inverted"
        elif bool(c["stable_bound_pose"]):
            audit_status = "Verified_Pose_Retained"
        else:
            audit_status = "Verified_Pose_Drift"
        c["audit_status"] = audit_status

        co = c.get("contact_occupancy", {})
        prim_occ, prim_dist, sec_occ, ach_occ, cand_orth_occ, cand_orth_dist = None, None, None, None, None, None
        for k, v in co.items():
            if k == "subpocket1_e164_d184":
                prim_occ, prim_dist = v["pct_frames_lt_4p0a"], v["mean_dist_a"]
            elif k == "subpocket2_f239_f257":
                sec_occ = v["pct_frames_lt_4p0a"]
            elif k == "cand_to_vestibule":
                prim_occ, prim_dist = v["pct_frames_lt_4p0a"], v["mean_dist_a"]
            elif k == "cand_to_orthosteric":
                cand_orth_occ, cand_orth_dist = v["pct_frames_lt_4p0a"], v["mean_dist_a"]
            elif k == "ach_to_orthosteric":
                ach_occ = v["pct_frames_lt_4p0a"]
            elif k == "par2_allosteric_pocket":
                prim_occ, prim_dist = v["pct_frames_lt_4p0a"], v["mean_dist_a"]
        md_rows.append({
            "job_id": jid,
            "receptor": c["receptor"],
            "ligand_name": c["ligand_name"],
            "role": c["role"],
            "is_ternary": c["is_ternary"],
            "solvation_box_type": c["solvation_box_type"],
            "covalent_topology_verified": ta["covalent_topology_verified"],
            "stereochemistry_3d_verified": ta["stereochemistry_3d_verified"],
            "fully_verified_cov_and_stereo": ta["fully_verified_cov_and_stereo"],
            "stereo_3d_status": ta["stereo_3d_status"],
            "stereo_3d_note": ta["stereo_3d_note"],
            "audit_status": audit_status,
            "quarantine_reason": ta["quarantine_reason"],
            "ligand_heavy_atoms": ta["ligand_heavy_atoms"],
            "n_atoms_solvated": c["n_atoms_solvated"],
            "prod_ns": c["prod_ns"],
            "speed_ns_per_day": c["speed_ns_per_day"],
            "pre_md_min_dist_a": c["pre_md_min_dist_a"],
            "pre_md_clashes_lt_2p5a": c["pre_md_clashes_lt_2p5a"],
            "post_min_min_dist_a": c["post_min_min_dist_a"],
            "post_min_clashes_lt_2p5a": c["post_min_clashes_lt_2p5a"],
            "eq10ns_prot_ca_rmsd_a": c["eq10ns_prot_ca_rmsd_mean_a"],
            "eq10ns_lig_rmsd_mean_a": c["eq10ns_lig_rmsd_mean_a"],
            "eq10ns_lig_rmsd_sd_a": c["eq10ns_lig_rmsd_sd_a"],
            "eq10ns_ach_rmsd_mean_a": c["eq10ns_ach_rmsd_mean_a"],
            "eq10ns_clashes_lt_2p0a": c["eq10ns_clashes_lt_2p0a_mean"],
            "eq10ns_clashes_lt_2p5a": c["eq10ns_clashes_lt_2p5a_mean"],
            "eq10ns_e_vdw_kcal": c["eq10ns_e_vdw_mean_kcal"],
            "eq10ns_e_elec_kcal": c["eq10ns_e_elec_mean_kcal"],
            "eq10ns_e_total_kcal": c["eq10ns_e_total_mean_kcal"],
            "eq10ns_e_total_sd_kcal": c["eq10ns_e_total_sd_kcal"],
            "eq10ns_de_per_heavy_atom_kcal": de_per_ha,
            "primary_pocket_occ_4a_pct": prim_occ,
            "primary_pocket_mean_dist_a": prim_dist,
            "secondary_pocket_occ_4a_pct": sec_occ,
            "cand_orthosteric_occ_4a_pct": cand_orth_occ,
            "cand_orthosteric_mean_dist_a": cand_orth_dist,
            "ach_orthosteric_occ_4a_pct": ach_occ,
            "stable_bound_pose": c["stable_bound_pose"] if ta["covalent_topology_verified"] else False,
        })
    (OUT / "openmm_md_summary.json").write_text(
        json.dumps(sanitize_json(md_summary_raw), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    md_df = pd.DataFrame(md_rows)
    md_df.to_csv(OUT / "openmm_md_scorecard.csv", index=False)

    md_valid = md_df[md_df["covalent_topology_verified"]].copy()
    md_full = md_df[md_df["fully_verified_cov_and_stereo"]].copy()
    ep_md = md_valid[md_valid["job_id"] == "S2_MRGPRX2_EP262"].iloc[0].to_dict()
    mrg_md = md_valid[md_valid["receptor"] == "MRGPRX2"]
    mrg_full = md_full[md_full["receptor"] == "MRGPRX2"]
    decoy_md = mrg_md[mrg_md["ligand_name"].str.contains("Salicylic", case=False, na=False)]
    actives_md = mrg_md[~mrg_md["ligand_name"].str.contains("Salicylic", case=False, na=False)]
    actives_full = mrg_full[~mrg_full["ligand_name"].str.contains("Salicylic", case=False, na=False)]
    r_mrg_nha, p_mrg_nha = stats.pearsonr(mrg_md["ligand_heavy_atoms"], mrg_md["eq10ns_e_total_kcal"])
    r_mrg_full_nha, p_mrg_full_nha = stats.pearsonr(mrg_full["ligand_heavy_atoms"], mrg_full["eq10ns_e_total_kcal"])
    r_all_nha, p_all_nha = stats.pearsonr(md_valid["ligand_heavy_atoms"], md_valid["eq10ns_e_total_kcal"])
    r_full_nha, p_full_nha = stats.pearsonr(md_full["ligand_heavy_atoms"], md_full["eq10ns_e_total_kcal"])

    # ------------------------------------------------------------------
    # 5. Unified Non-Directive Axis B1 / B2 / B3 Preclinical Research Matrix
    # ------------------------------------------------------------------
    def get_f(drug: str, col: str) -> Any:
        if drug in faers_idx.index:
            v = faers_idx.loc[drug, col]
            return None if pd.isna(v) else (round(float(v), 3) if isinstance(v, (int, float, np.number)) else v)
        return None

    b2_revs_list = m2_sum["lincs_l1000"]["axis_b2_top15_clean_reversers"]
    sb_row = next((x for x in b2_revs_list if x["pert_name"].lower() == "sb-242235"), None)
    los_row = next((x for x in b2_revs_list if x["pert_name"].lower() == "losmapimod"), None)
    sb_rand = sb_row["random_hit_freq_of_5"] if sb_row else 0
    los_rand = los_row["random_hit_freq_of_5"] if los_row else "?"

    matrix_rows = [
        {"sub_endotype": "Axis_B1_Eccrine_ER_CHRM3", "strategy": "Systemic Glucocorticoid Pulse (Empirical Clinical Anchor)", "representative_drug": "Methylprednisolone", "molecular_target": "NR3C1 (peri-eccrine anti-inflammatory; 0 L1000 epithelial hits)", "faers_sweat_shutdown_ror": get_f("Methylprednisolone", "ror_sweat_shutdown"), "faers_pro_sweat_ror": get_f("Methylprednisolone", "ror_pro_sweat"), "faers_cardiac_ror": get_f("Methylprednisolone", "ror_cardiac_brady_avb"), "topical_viable": False, "evidence_tier": "Published AIGA guideline anchor (high relapse)"},
        {"sub_endotype": "Axis_B1_Eccrine_ER_CHRM3", "strategy": "Pro-Sudomotor Muscarinic Partial Agonist (FAERS-Clean)", "representative_drug": "Pilocarpine", "molecular_target": "CHRM3/M3 partial agonist (FAERS 4.34x pro-sweat, 0.85x cardiac)", "faers_sweat_shutdown_ror": get_f("Pilocarpine", "ror_sweat_shutdown"), "faers_pro_sweat_ror": get_f("Pilocarpine", "ror_pro_sweat"), "faers_cardiac_ror": get_f("Pilocarpine", "ror_cardiac_brady_avb"), "topical_viable": bool(get_f("Pilocarpine", "topical_viable")), "evidence_tier": "Off-label AIGA case reports + FAERS vs AChEI/Memantine"},
        {"sub_endotype": "Axis_B1_Eccrine_ER_CHRM3", "strategy": "De Novo Supralid CHRM3 Vestibule PAM Design Blueprint", "representative_drug": "BQCA (template)", "molecular_target": "8 divergent CHRM3 vestibule handles (F125/I129/P217/F222/L226/D518/K523/N527)", "faers_sweat_shutdown_ror": None, "faers_pro_sweat_ror": None, "faers_cardiac_ror": None, "topical_viable": bool(lig_meta.get("BQCA", {}).get("topical_viable")), "evidence_tier": "8E9Z vs 4MQT blueprint; only 1/30 (BQCA) passes strict M3 supralid"},
        {"sub_endotype": "Axis_B1_Eccrine_ER_CHRM3", "strategy": "Exploratory L1000 Pathway Probes (Non-Clinical)", "representative_drug": "Saracatinib (probe)", "molecular_target": "SRC/FYN L1000 probe (z=-7.11; oncology TKI, agonist risk untested)", "faers_sweat_shutdown_ror": get_f("Saracatinib", "ror_sweat_shutdown"), "faers_pro_sweat_ror": get_f("Saracatinib", "ror_pro_sweat"), "faers_cardiac_ror": get_f("Saracatinib", "ror_cardiac_brady_avb"), "topical_viable": False, "evidence_tier": "Hypothesis-generating L1000 cancer-line probe only (FAERS N=5)"},
        {"sub_endotype": "Axis_B2_Acrosyringeal_Plug", "strategy": "Superficial Ostial Retinoid (Published Case Rationale)", "representative_drug": "Adapalene", "molecular_target": "RAR-beta/gamma (superficial follicular/ostial keratin normalization)", "faers_sweat_shutdown_ror": get_f("Adapalene", "ror_sweat_shutdown"), "faers_pro_sweat_ror": get_f("Adapalene", "ror_pro_sweat"), "faers_cardiac_ror": get_f("Adapalene", "ror_cardiac_brady_avb"), "topical_viable": False, "evidence_tier": "Published partial-anhidrosis case report; 0 FAERS sweat-shutdown"},
        {"sub_endotype": "Axis_B2_Acrosyringeal_Plug", "strategy": "Exploratory p38 MAPK Pathway Probe (LINCS L1000)", "representative_drug": "SB-242235 (probe)", "molecular_target": f"MAPK14/p38 (L1000 B2 z=-7.93, rand={sb_rand}/5; Losmapimod rand={los_rand}/5)", "faers_sweat_shutdown_ror": None, "faers_pro_sweat_ror": None, "faers_cardiac_ror": None, "topical_viable": None, "evidence_tier": "Hypothesis-generating L1000 barrier-model probe (preclinical; unscreened in Boltz-2)"},
        {"sub_endotype": "Axis_B2_Acrosyringeal_Plug", "strategy": "Mast Tryptase (TPSAB1) -> hNP1 PAR2 Allosteric Blockade", "representative_drug": "AZ8838 / AZ3451", "molecular_target": "F2RL1/PAR2 (5NDD buried + 5NDZ extrahelical; blocks tryptase-PAR2)", "faers_sweat_shutdown_ror": None, "faers_pro_sweat_ror": None, "faers_cardiac_ror": None, "topical_viable": None, "evidence_tier": "Preclinical dual-site PAR2 crystallography + stereo-verified MD (AZ8838 topical-viable; AZ3451 systemic)"},
        {"sub_endotype": "Axis_B3_NoWheal_NeuroSting", "strategy": "Sweat-Sparing Oral Neuronal a2d-1 Modulator", "representative_drug": "Pregabalin", "molecular_target": "CACNA2D1 (100% hPEP.CHRNA7/TRPV1/hNP1; FAERS ROR_sd=1.01x)", "faers_sweat_shutdown_ror": get_f("Pregabalin", "ror_sweat_shutdown"), "faers_pro_sweat_ror": get_f("Pregabalin", "ror_pro_sweat"), "faers_cardiac_ror": get_f("Pregabalin", "ror_cardiac_brady_avb"), "topical_viable": False, "evidence_tier": "Takahagi dermal-pain series + confirmed sweat-sparing FAERS (oral)"},
        {"sub_endotype": "Axis_B3_NoWheal_NeuroSting", "strategy": "Topical NaV1.7/1.8 Nociceptor Silencing", "representative_drug": "Lidocaine", "molecular_target": "SCN9A/SCN10A (topical logKp=-2.32; FAERS sweat ROR=0.95x)", "faers_sweat_shutdown_ror": get_f("Lidocaine", "ror_sweat_shutdown"), "faers_pro_sweat_ror": get_f("Lidocaine", "ror_pro_sweat"), "faers_cardiac_ror": get_f("Lidocaine", "ror_cardiac_brady_avb"), "topical_viable": True, "evidence_tier": "FDA-approved topical patch + DRG NaV1.8 enrichment"},
        {"sub_endotype": "Axis_B3_NoWheal_NeuroSting", "strategy": "MRGPRX2 Structural Selectivity Benchmark", "representative_drug": "EP262 (benchmark)", "molecular_target": "MRGPRX2 SP1 benchmark (CALM-CSU null; next-gen EVO756 in Ph2)", "faers_sweat_shutdown_ror": None, "faers_pro_sweat_ror": None, "faers_cardiac_ror": None, "topical_viable": False, "evidence_tier": "Discontinued benchmark; Boltz-2 3D inverted IUPAC (1S,3R) in MD (--use_potentials fix)"},
        {"sub_endotype": "FAERS_Anticholinergic_Signal", "strategy": "Anticholinergic TCA Pharmacovigilance Signal", "representative_drug": "Amitriptyline", "molecular_target": "CHRM3 Ki=5.37 nM -> 6.435x FAERS sweat shutdown (6.70x hyperhidrosis)", "faers_sweat_shutdown_ror": get_f("Amitriptyline", "ror_sweat_shutdown"), "faers_pro_sweat_ror": get_f("Amitriptyline", "ror_pro_sweat"), "faers_cardiac_ror": get_f("Amitriptyline", "ror_cardiac_brady_avb"), "topical_viable": True, "evidence_tier": "Pharmacovigilance hypothesis (anticholinergic sweat-shutdown risk)"},
    ]
    mat_df = pd.DataFrame(matrix_rows)
    mat_df.to_csv(OUT / "axis_b_integrated_therapeutic_matrix.csv", index=False)

    summary = sanitize_json({
        "module": "06_analyze_structural_md_and_triangulate",
        "boltz2_total_completed": int(len(bdf)),
        "boltz2_cifs_archived": int(bdf["cif_archived"].sum()) if "cif_archived" in bdf.columns else int(len(bdf)),
        "boltz2_stereochemistry_audit": {
            "n_ligands_total": int(len(lig_meta)),
            "n_ligands_fully_assigned": int(len(lig_meta) - n_ligs_unassigned),
            "n_ligands_unassigned_racemic": int(n_ligs_unassigned),
            "n_complexes_fully_assigned": int(len(b_recs) - n_jobs_unassigned),
            "n_complexes_unassigned_racemic": int(n_jobs_unassigned),
            "cif_3d_stereochemistry_audit": cif_stereo_audit,
        },
        "boltz2_external_chembl_benchmark": bench_summary,
        "suite1_ternary_summary": {
            "n_paired_ligands": int(len(s1_df)),
            "n_chrm3_strict_supralid_above_ach": int(s1_df["chrm3_strict_supralid_pam"].sum()),
            "n_chrm2_strict_supralid_above_ach": int(s1_df["chrm2_strict_supralid_pam"].sum()),
            "chrm3_strict_supralid_ligands": s1_df[s1_df["chrm3_strict_supralid_pam"]]["ligand_name"].tolist(),
            "chrm2_strict_supralid_ligands": s1_df[s1_df["chrm2_strict_supralid_pam"]]["ligand_name"].tolist(),
            "n_congeneric_chrm3_antagonists_passing_strict_supralid": int(s1_df[s1_df["ligand_name"].isin(sel8_names)]["chrm3_strict_supralid_pam"].sum()),
            "ly2119620_audit": s1_df[s1_df["ligand_name"] == "LY2119620"].iloc[0].to_dict(),
            "bqca_audit": s1_df[s1_df["ligand_name"] == "BQCA"].iloc[0].to_dict(),
            "chembl149484_audit": s1_df[s1_df["ligand_name"] == "CHEMBL149484"].iloc[0].to_dict(),
        },
        "suite2_mrgprx2_summary": {
            "n_paired_ligands": int(len(s2_df)),
            "safety_tier_counts": s2_df["sweat_safety_tier"].value_counts().to_dict(),
            "ep262_stereospecific_boltz2": s2_df[s2_df["ligand_name"] == "EP262"].iloc[0].to_dict(),
            "top10_confirmed_sweat_sparing_mrgprx2": s2_df[s2_df["faers_sweat_sparing"]].head(10)[
                ["ligand_name", "role", "mrg_pic50", "chrm3_pic50", "delta_mrg_minus_chrm3", "mrg_subpocket1_a", "potts_guy_log_kp", "topical_viable", "bbb_excluded", "axis_b_priority_score"]
            ].to_dict(orient="records"),
            "top5_par2_antagonists": s2_df.dropna(subset=["par2_pic50"]).sort_values("par2_pic50", ascending=False).head(5)[
                ["ligand_name", "role", "par2_pic50", "par2_prob", "par2_pocket_a", "chrm3_pic50", "topical_viable"]
            ].to_dict(orient="records"),
        },
        "openmm_explicit_md_summary": {
            "meta": md_summary_raw["meta"],
            "n_complexes_run": int(len(md_df)),
            "n_complexes_covalently_verified": int(len(md_valid)),
            "n_complexes_cov_and_stereo_verified": int(len(md_full)),
            "n_complexes_quarantined": int(len(md_df) - len(md_valid)),
            "n_complexes_stereo_inverted_cov_valid": int((md_df["covalent_topology_verified"] & (~md_df["stereochemistry_3d_verified"])).sum()),
            "quarantined_job_ids": md_df[~md_df["covalent_topology_verified"]]["job_id"].tolist(),
            "stereo_inverted_job_ids": md_df[md_df["covalent_topology_verified"] & (~md_df["stereochemistry_3d_verified"])]["job_id"].tolist(),
            "total_production_ns_run": round(float(md_df["prod_ns"].sum()), 1),
            "total_production_ns_verified": round(float(md_valid["prod_ns"].sum()), 1),
            "total_production_ns_cov_and_stereo_verified": round(float(md_full["prod_ns"].sum()), 1),
            "n_stable_bound_poses_verified": int(md_valid["stable_bound_pose"].sum()),
            "n_stable_bound_poses_cov_and_stereo_verified": int(md_full["stable_bound_pose"].sum()),
            "unstable_verified_job_ids": md_valid[~md_valid["stable_bound_pose"]]["job_id"].tolist(),
            "ep262_clash_relaxation": ep_md,
            "mrgprx2_actives_mean_rmsd_a": round(float(actives_md["eq10ns_lig_rmsd_mean_a"].mean()), 3),
            "mrgprx2_actives_mean_e_tot_kcal": round(float(actives_md["eq10ns_e_total_kcal"].mean()), 2),
            "mrgprx2_actives_mean_de_per_ha_kcal": round(float(actives_md["eq10ns_de_per_heavy_atom_kcal"].mean()), 3),
            "mrgprx2_actives_stereo_verified_mean_rmsd_a": round(float(actives_full["eq10ns_lig_rmsd_mean_a"].mean()), 3),
            "mrgprx2_actives_stereo_verified_mean_e_tot_kcal": round(float(actives_full["eq10ns_e_total_kcal"].mean()), 2),
            "mrgprx2_actives_stereo_verified_mean_de_per_ha_kcal": round(float(actives_full["eq10ns_de_per_heavy_atom_kcal"].mean()), 3),
            "mrgprx2_decoy_rmsd_a": round(float(decoy_md["eq10ns_lig_rmsd_mean_a"].iloc[0]), 3),
            "mrgprx2_decoy_e_tot_kcal": round(float(decoy_md["eq10ns_e_total_kcal"].iloc[0]), 2),
            "mrgprx2_decoy_de_per_ha_kcal": round(float(decoy_md["eq10ns_de_per_heavy_atom_kcal"].iloc[0]), 3),
            "mw_confounding_mrgprx2_de_vs_nha": {"pearson_r": round(float(r_mrg_nha), 4), "p": float(p_mrg_nha)},
            "mw_confounding_mrgprx2_stereo_verified_de_vs_nha": {"pearson_r": round(float(r_mrg_full_nha), 4), "p": float(p_mrg_full_nha)},
            "mw_confounding_all_valid_de_vs_nha": {"pearson_r": round(float(r_all_nha), 4), "p": float(p_all_nha)},
            "mw_confounding_all_cov_stereo_verified_de_vs_nha": {"pearson_r": round(float(r_full_nha), 4), "p": float(p_full_nha)},
            "scorecard": md_rows,
        },
    })
    (OUT / "module06_integrated_rescue_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("=== MODULE 06 (v1.1 HARDENED) COMPLETE ===")
    print("265-CIF 3D Stereochemistry Audit:", json.dumps(cif_stereo_audit, indent=2))
    print("External ChEMBL Benchmark:", json.dumps(bench_summary, indent=2))
    print("\nSuite 1 Strict Supralid CHRM3:", summary["suite1_ternary_summary"]["chrm3_strict_supralid_ligands"],
          "| CHRM2:", summary["suite1_ternary_summary"]["chrm2_strict_supralid_ligands"])
    print("Suite 2 Safety Tiers:", summary["suite2_mrgprx2_summary"]["safety_tier_counts"])
    print("\nOpenMM MD Scorecard (9/12 Cov+Stereo Verified = 180 ns | 11/12 Cov Verified = 220 ns | 2 Chiral-Inv | 1 Quar):")
    print(md_df[["job_id", "audit_status", "ligand_heavy_atoms", "eq10ns_lig_rmsd_mean_a", "eq10ns_e_total_kcal", "eq10ns_de_per_heavy_atom_kcal"]].to_string(index=False))


if __name__ == "__main__":
    main()
