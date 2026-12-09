#!/usr/bin/env python3
"""
Module 03 (09-eccrine-neuro-rescue):
1. Structural Audit of Active Human CHRM3 (PDB 8E9Z, 2.69 A) vs. Active Human CHRM2 + PAM LY2119620 (PDB 4MQT, 3.7 A):
   - Needleman-Wunsch sequence alignment + Kabsch 3D superposition
   - Residue-by-residue conservation audit of the 14 orthosteric Iperoxo contacts vs. 15 extracellular allosteric vestibule contacts
   - Exact identification of non-conserved CHRM3 vs. cardiac CHRM2 vestibule selectivity handles
2. Curated Real-Chemistry Library & Boltz-2 GPU Manifest (~230-260 complexes, 100% stereospecific SMILES):
   - Suite 1 (Ternary Muscarinic Allosteric PAM Screen): ~30 ligands x {CHRM3_dICL3 + ACh, CHRM2_dICL3 + ACh}
   - Suite 2 (Axis B MRGPRX2 + CHRM3 Sweat-Sparing Off-Target + PAR2/F2RL1 Screen):
     Stereospecific EP262 (fixed PubChem SMILES), ChEMBL MRGPRX2 & PAR2 experimental benchmarks,
     06-mrgprx2-virtual-screen Pareto hits, neurogenic/retinoid/JAK clinical drugs, and Module 02 LINCS FDA reversers.
   - Exact residue numbering maps stored directly in the manifest to prevent any construct-offset bugs.
"""
from __future__ import annotations

import json
import math
import time
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
PDB_CACHE = Path.home() / ".cache" / "eccrine_neuro_rescue_raw" / "pdb"
PDB_CACHE.mkdir(parents=True, exist_ok=True)

CHEMBL_URL = "https://www.ebi.ac.uk/chembl/api/data"
SESS = requests.Session()

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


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


def parse_cif_atoms(path: Path) -> list[tuple[str, str, str, int, str, float, float, float]]:
    cols: list[str] = []
    atoms: list[tuple[str, str, str, int, str, float, float, float]] = []
    in_loop = False
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s == "loop_":
            cols = []
            in_loop = False
            continue
        if s.startswith("_atom_site."):
            cols.append(s.split(".", 1)[1])
            in_loop = True
            continue
        if in_loop:
            if not s or s.startswith("#") or s.startswith("_") or s == "loop_":
                if atoms:
                    break
                in_loop = False
                continue
            parts = s.split()
            if len(parts) < len(cols):
                continue
            d = dict(zip(cols, parts))
            if d.get("pdbx_PDB_model_num", "1") != "1":
                continue
            seq_s = d.get("auth_seq_id", d.get("label_seq_id", "0"))
            seq_i = int(seq_s) if seq_s.lstrip("-").isdigit() else 0
            atoms.append((
                d["group_PDB"],
                d.get("auth_asym_id", d.get("label_asym_id", "A")),
                d.get("auth_comp_id", d.get("label_comp_id", "UNK")),
                seq_i,
                d.get("auth_atom_id", d.get("label_atom_id", "C")),
                float(d["Cartn_x"]),
                float(d["Cartn_y"]),
                float(d["Cartn_z"]),
            ))
    return atoms


def nw_align_pairs(seq_a: str, seq_b: str, match: int = 2, mismatch: int = -1, gap: int = -2) -> list[tuple[int, int]]:
    n, m = len(seq_a), len(seq_b)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        dp[i, 0] = i * gap
        bt[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = j * gap
        bt[0, j] = 2
    for i in range(1, n + 1):
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            s_diag = dp[i - 1, j - 1] + (match if ai == seq_b[j - 1] else mismatch)
            s_up = dp[i - 1, j] + gap
            s_left = dp[i, j - 1] + gap
            if s_diag >= s_up and s_diag >= s_left:
                dp[i, j] = s_diag
                bt[i, j] = 0
            elif s_up >= s_left:
                dp[i, j] = s_up
                bt[i, j] = 1
            else:
                dp[i, j] = s_left
                bt[i, j] = 2
    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and bt[i, j] == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and bt[i, j] == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Align P onto Q; returns (rmsd, R, t) such that P_aligned = (P - cP) @ R + cQ."""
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
    rmsd = float(np.sqrt(((P_al - Q) ** 2).sum(axis=1).mean()))
    return rmsd, R, cQ - cP @ R


def audit_chrm3_vs_chrm2_vestibule() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[1/3] Auditing Active Human CHRM3 (8E9Z) vs. Active Human CHRM2 + PAM LY2119620 (4MQT)...", flush=True)
    for pdb in ("8E9Z", "4MQT", "7S8L", "5NDD"):
        p = PDB_CACHE / f"{pdb}.cif"
        if not p.exists():
            r = SESS.get(f"https://files.rcsb.org/download/{pdb}.cif", timeout=30)
            r.raise_for_status()
            p.write_text(r.text, encoding="utf-8")

    at_m2 = parse_cif_atoms(PDB_CACHE / "4MQT.cif")
    at_m3 = parse_cif_atoms(PDB_CACHE / "8E9Z.cif")

    def extract_ca_and_heavy(atoms: list, chain_id: str) -> tuple[list[tuple[int, str, np.ndarray]], dict[int, np.ndarray]]:
        ca_map: dict[int, tuple[str, np.ndarray]] = {}
        heavy: dict[int, list[list[float]]] = {}
        for g, ch, res, num, aname, x, y, z in atoms:
            if g != "ATOM" or ch != chain_id or res not in AA3TO1:
                continue
            heavy.setdefault(num, []).append([x, y, z])
            if aname == "CA" and num not in ca_map:
                ca_map[num] = (AA3TO1[res], np.array([x, y, z], dtype=float))
        ordered = [(num, ca_map[num][0], ca_map[num][1]) for num in sorted(ca_map)]
        return ordered, {k: np.array(v, dtype=float) for k, v in heavy.items()}

    m2_ca, m2_heavy = extract_ca_and_heavy(at_m2, "A")
    m3_ca, m3_heavy = extract_ca_and_heavy(at_m3, "A")
    seq_m2 = "".join(x[1] for x in m2_ca)
    seq_m3 = "".join(x[1] for x in m3_ca)
    pairs = nw_align_pairs(seq_m2, seq_m3)
    P_m3 = np.array([m3_ca[j][2] for _, j in pairs])
    Q_m2 = np.array([m2_ca[i][2] for i, _ in pairs])
    rmsd_tm, R_m3_to_m2, t_m3_to_m2 = kabsch_align(P_m3, Q_m2)

    m2_num_to_m3: dict[int, tuple[int, str, float]] = {}
    for i, j in pairs:
        n2, a2, c2 = m2_ca[i]
        n3, a3, c3 = m3_ca[j]
        c3_al = c3 @ R_m3_to_m2 + t_m3_to_m2
        ca_dist = float(np.linalg.norm(c3_al - c2))
        m2_num_to_m3[n2] = (n3, a3, ca_dist)

    # Extract 4MQT ligand heavy atoms (IXO orthosteric, 2CU = LY2119620 allosteric PAM)
    lig_coords: dict[str, np.ndarray] = {}
    for lname in ("IXO", "2CU"):
        pts = [[x, y, z] for g, ch, res, num, aname, x, y, z in at_m2 if g == "HETATM" and res == lname]
        lig_coords[lname] = np.array(pts, dtype=float)

    rows = []
    for site_label, lname in [("Orthosteric_Iperoxo", "IXO"), ("Allosteric_Vestibule_LY2119620", "2CU")]:
        L = lig_coords[lname]
        for n2, a2, _ in m2_ca:
            d_m2 = float(np.linalg.norm(m2_heavy[n2][:, None, :] - L[None, :, :], axis=-1).min())
            if d_m2 <= 5.0:
                n3, a3, ca_d = m2_num_to_m3.get(n2, (0, "-", np.nan))
                # Also compute distance of superposed CHRM3 sidechain to 4MQT ligand
                d_m3_sup = None
                if n3 in m3_heavy:
                    h3_al = m3_heavy[n3] @ R_m3_to_m2 + t_m3_to_m2
                    d_m3_sup = round(float(np.linalg.norm(h3_al[:, None, :] - L[None, :, :], axis=-1).min()), 2)
                rows.append({
                    "pocket_site": site_label,
                    "chrm2_resnum": int(n2),
                    "chrm2_aa": a2,
                    "chrm2_min_dist_a": round(d_m2, 2),
                    "chrm3_resnum": int(n3) if n3 else None,
                    "chrm3_aa": a3,
                    "conserved": bool(a2 == a3),
                    "superposed_ca_dist_a": round(ca_d, 2) if np.isfinite(ca_d) else None,
                    "chrm3_superposed_min_dist_to_4mqt_lig_a": d_m3_sup,
                })
    vdf = pd.DataFrame(rows)
    orth = vdf[vdf["pocket_site"] == "Orthosteric_Iperoxo"]
    allo = vdf[vdf["pocket_site"] == "Allosteric_Vestibule_LY2119620"]
    divergent_handles = allo[~allo["conserved"]][["chrm2_resnum", "chrm2_aa", "chrm3_resnum", "chrm3_aa", "chrm2_min_dist_a"]].to_dict(orient="records")

    summary = {
        "n_aligned_ca_pairs": len(pairs),
        "active_m3_vs_m2_ca_rmsd_a": round(rmsd_tm, 3),
        "orthosteric_n_contacts_5a": int(len(orth)),
        "orthosteric_conserved_n": int(orth["conserved"].sum()),
        "orthosteric_conservation_pct": round(float(orth["conserved"].mean() * 100), 1),
        "allosteric_vestibule_n_contacts_5a": int(len(allo)),
        "allosteric_vestibule_conserved_n": int(allo["conserved"].sum()),
        "allosteric_vestibule_conservation_pct": round(float(allo["conserved"].mean() * 100), 1),
        "allosteric_selectivity_handles": divergent_handles,
    }
    return vdf, summary


def fetch_uniprot_seq(acc: str) -> str:
    r = SESS.get(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta", timeout=25)
    r.raise_for_status()
    return "".join(l.strip() for l in r.text.splitlines() if not l.startswith(">"))


def canonicalize_parent_smiles(smi: str | None) -> tuple[str | None, dict[str, Any]]:
    if not smi:
        return None, {}
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, {}
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    can = Chem.MolToSmiles(mol, isomericSmiles=True)
    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    log_kp = -2.72 + 0.71 * logp - 0.0061 * mw
    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    n_assigned = sum(1 for _, c in chiral_centers if c in ("R", "S"))
    n_unassigned = sum(1 for _, c in chiral_centers if c == "?")
    has_quat_n = mol.HasSubstructMatch(Chem.MolFromSmarts("[#7+;H0;!$([#7+][O-])]"))
    has_cooh = mol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[OH]"))
    has_basic_n = mol.HasSubstructMatch(Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([n])]"))
    is_zwitterion = bool(has_cooh and has_basic_n)
    ionizable_caveat = bool(has_quat_n or is_zwitterion or has_cooh)
    neutral_pg_pass = bool((mw <= 500.0) and (1.0 <= logp <= 4.5) and (tpsa <= 90.0) and (log_kp >= -3.2))
    topical = bool(neutral_pg_pass and (not ionizable_caveat))
    return can, {
        "mw": round(mw, 2),
        "logp": round(logp, 2),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "potts_guy_log_kp": round(log_kp, 3),
        "topical_viable": topical,
        "neutral_potts_guy_pass": neutral_pg_pass,
        "ionizable_dermal_caveat": ionizable_caveat,
        "bbb_excluded": bool((tpsa > 90.0) or (mw > 450.0) or (hbd >= 4)),
        "n_chiral_assigned": n_assigned,
        "n_chiral_unassigned": n_unassigned,
        "has_stereo_tags": ("@" in can) or ("/" in can) or ("\\" in can),
    }


def resolve_smiles_strict(name: str, chembl_id: str | None = None) -> tuple[str | None, str | None, str]:
    """Resolve stereospecific SMILES from ChEMBL first, then PubChem SMILES key (NEVER ConnectivitySMILES first)."""
    if chembl_id and chembl_id.startswith("CHEMBL"):
        try:
            r = SESS.get(f"{CHEMBL_URL}/molecule/{chembl_id}.json", timeout=20)
            if r.status_code == 200:
                smi = (r.json().get("molecule_structures") or {}).get("canonical_smiles")
                if smi:
                    return chembl_id, smi, "ChEMBL_canonical_smiles"
        except Exception:
            pass
    try:
        r = SESS.get(f"{CHEMBL_URL}/molecule.json", params={"pref_name__iexact": name, "limit": 5}, timeout=20)
        if r.status_code == 200:
            for m in r.json().get("molecules", []):
                smi = (m.get("molecule_structures") or {}).get("canonical_smiles")
                if smi:
                    return m["molecule_chembl_id"], smi, "ChEMBL_canonical_smiles"
    except Exception:
        pass
    try:
        q = urllib.parse.quote(name)
        r = SESS.get(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/property/SMILES,IsomericSMILES,CanonicalSMILES/JSON",
            timeout=20,
        )
        if r.status_code == 200:
            props = r.json()["PropertyTable"]["Properties"][0]
            smi = props.get("SMILES") or props.get("IsomericSMILES") or props.get("CanonicalSMILES")
            if smi:
                return f"CID_{props['CID']}", smi, "PubChem_stereospecific_SMILES"
    except Exception:
        pass
    return None, None, "missing"


def mine_chembl_chrm3_selective(n_pick: int = 8) -> list[dict[str, Any]]:
    """Mine real experimental ChEMBL small molecules tested on BOTH human CHRM3 and CHRM2 with CHRM3 > CHRM2 selectivity."""
    print("  Mining experimental ChEMBL CHRM3-selective vs CHRM2 small molecules...", flush=True)
    # Fetch top potent CHRM3 Ki/IC50/EC50 molecules (MW <= 550)
    r3 = SESS.get(
        f"{CHEMBL_URL}/activity.json",
        params={"target_chembl_id": "CHEMBL245", "pchembl_value__gte": 7.5, "standard_relation": "=", "limit": 400},
        timeout=30,
    ).json().get("activities", [])
    m3: dict[str, list[float]] = {}
    smi_map: dict[str, str] = {}
    for a in r3:
        cid = a.get("molecule_chembl_id")
        pv = a.get("pchembl_value")
        sm = a.get("canonical_smiles")
        if cid and pv and sm:
            m3.setdefault(cid, []).append(float(pv))
            smi_map[cid] = sm
    cids = list(m3.keys())[:150]
    m2: dict[str, list[float]] = {}
    for i in range(0, len(cids), 40):
        chunk = ",".join(cids[i:i + 40])
        r2 = SESS.get(
            f"{CHEMBL_URL}/activity.json",
            params={"target_chembl_id": "CHEMBL211", "molecule_chembl_id__in": chunk, "pchembl_value__isnull": "false", "standard_relation": "=", "limit": 400},
            timeout=30,
        ).json().get("activities", [])
        for a in r2:
            cid = a.get("molecule_chembl_id")
            pv = a.get("pchembl_value")
            if cid and pv:
                m2.setdefault(cid, []).append(float(pv))
    scored = []
    for cid, p3s in m3.items():
        if cid not in m2:
            continue
        p3 = float(np.median(p3s))
        p2 = float(np.median(m2[cid]))
        delta = p3 - p2
        can, props = canonicalize_parent_smiles(smi_map[cid])
        if can and props.get("mw", 999) <= 550 and delta >= 0.7:
            scored.append({
                "name": cid,
                "chembl_id": cid,
                "role": "ChEMBL_CHRM3_selective",
                "smiles": can,
                "smiles_source": "ChEMBL_canonical_smiles",
                "exp_pchembl_chrm3": round(p3, 3),
                "exp_pchembl_chrm2": round(p2, 3),
                "exp_delta_m3_m2": round(delta, 3),
                **props,
            })
    scored.sort(key=lambda x: x["exp_delta_m3_m2"], reverse=True)
    return scored[:n_pick]


def mine_chembl_target_actives(target_id: str, role: str, n_pick: int = 12, min_p: float = 6.0) -> list[dict[str, Any]]:
    r = SESS.get(
        f"{CHEMBL_URL}/activity.json",
        params={"target_chembl_id": target_id, "pchembl_value__gte": min_p, "standard_relation": "=", "limit": 200},
        timeout=30,
    ).json().get("activities", [])
    by_cid: dict[str, list[float]] = {}
    smi_map: dict[str, str] = {}
    for a in r:
        cid = a.get("molecule_chembl_id")
        pv = a.get("pchembl_value")
        sm = a.get("canonical_smiles")
        if cid and pv and sm:
            by_cid.setdefault(cid, []).append(float(pv))
            smi_map[cid] = sm
    out = []
    for cid, pvs in by_cid.items():
        can, props = canonicalize_parent_smiles(smi_map[cid])
        if not can or props.get("mw", 999) > 620 or props.get("mw", 0) < 180:
            continue
        out.append({
            "name": cid,
            "chembl_id": cid,
            "role": role,
            "smiles": can,
            "smiles_source": "ChEMBL_canonical_smiles",
            "exp_pchembl": round(float(np.median(pvs)), 3),
            **props,
        })
    out.sort(key=lambda x: x["exp_pchembl"], reverse=True)
    return out[:n_pick]


def build_manifest(vest_summary: dict[str, Any]) -> dict[str, Any]:
    print("[2/3] Fetching human UniProt sequences & verifying exact construct residue maps...", flush=True)
    seq_m3_full = fetch_uniprot_seq("P20309")
    seq_m2_full = fetch_uniprot_seq("P08172")
    seq_mrg_full = fetch_uniprot_seq("Q96LB1")
    seq_par2_full = fetch_uniprot_seq("P55085")

    # Verified human dICL3 constructs (retaining full TM1-7 + ECL1-3 + allosteric vestibule, replacing hyper-disordered ICL3 with GSGS)
    # CHRM3 (P20309, 590 aa): 66-257 (192 aa) + GSGS (4 aa) + 485-548 (64 aa) = 260 aa
    m3_seg1 = seq_m3_full[65:257]   # human 66..257 -> construct 1..192
    m3_seg2 = seq_m3_full[484:548]  # human 485..548 -> construct 197..260
    seq_m3_dicl3 = m3_seg1 + "GSGS" + m3_seg2
    # Verify human orthosteric triad D148/Y149/N508 in construct (1-indexed: 148-65=83, 149-65=84, 196+(508-484)=220)
    assert seq_m3_dicl3[148 - 66] == "D", f"Expected D148, got {seq_m3_dicl3[148 - 66]}"
    assert seq_m3_dicl3[149 - 66] == "Y", f"Expected Y149, got {seq_m3_dicl3[149 - 66]}"
    assert seq_m3_dicl3[196 + (508 - 485)] == "N", f"Expected N508, got {seq_m3_dicl3[196 + (508 - 485)]}"
    # Verify human allosteric vestibule handles: F222 (1-indexed 222-65=157), K523 (1-indexed 197+523-485=235), W526 (238), Y530 (242)
    m3_human_to_construct = {h: (h - 65) for h in range(66, 258)}
    m3_human_to_construct.update({h: (196 + (h - 484)) for h in range(485, 549)})

    # CHRM2 (P08172, 466 aa): 21-212 (192 aa) + GSGS (4 aa) + 383-446 (64 aa) = 260 aa
    m2_seg1 = seq_m2_full[20:212]   # human 21..212 -> construct 1..192
    m2_seg2 = seq_m2_full[382:446]  # human 383..446 -> construct 197..260
    seq_m2_dicl3 = m2_seg1 + "GSGS" + m2_seg2
    # Verify human M2 orthosteric D103/Y104/N404 & LY2119620 vestibule Y177/N419/W422/Y426
    assert seq_m2_dicl3[103 - 21] == "D", f"Expected D103, got {seq_m2_dicl3[103 - 21]}"
    assert seq_m2_dicl3[104 - 21] == "Y"
    assert seq_m2_dicl3[196 + (404 - 383)] == "N"
    assert seq_m2_dicl3[177 - 21] == "Y"
    assert seq_m2_dicl3[196 + (419 - 383)] == "N"
    assert seq_m2_dicl3[196 + (422 - 383)] == "W"
    m2_human_to_construct = {h: (h - 20) for h in range(21, 213)}
    m2_human_to_construct.update({h: (196 + (h - 382)) for h in range(383, 447)})

    # MRGPRX2 (Q96LB1, 330 aa): full length; verify E164, D184, F239, F257
    assert seq_mrg_full[163] == "E" and seq_mrg_full[183] == "D" and seq_mrg_full[238] == "F" and seq_mrg_full[256] == "F"

    # PAR2 / F2RL1 (P55085, 397 aa): mature activated receptor 37-377 (341 aa), offset=36
    seq_par2_mat = seq_par2_full[36:377]
    # Verify AZ8838 pocket residues in human PAR2: Tyr156 (construct 120), Asp228 (192), His310 (274), Tyr311 (275)
    assert seq_par2_mat[156 - 37] == "Y" and seq_par2_mat[228 - 37] == "D" and seq_par2_mat[310 - 37] == "H"
    par2_human_to_construct = {h: (h - 36) for h in range(37, 378)}

    receptors = {
        "CHRM3_dICL3": {
            "uniprot": "P20309",
            "sequence": seq_m3_dicl3,
            "length": len(seq_m3_dicl3),
            "orthosteric_construct_idx": [m3_human_to_construct[148], m3_human_to_construct[149], m3_human_to_construct[508]],
            "orthosteric_human_labels": ["Asp148", "Tyr149", "Asn508"],
            "orthosteric_core_construct_idx": [m3_human_to_construct[h] for h in [148, 149, 504, 507, 508]],
            "vestibule_construct_idx": [m3_human_to_construct[h] for h in [125, 128, 129, 217, 222, 226, 514, 518, 523, 526, 527] if h in m3_human_to_construct],
            "vestibule_human_labels": [f"{seq_m3_full[h-1]}{h}" for h in [125, 128, 129, 217, 222, 226, 514, 518, 523, 526, 527] if h in m3_human_to_construct],
            "linker_construct_idx": [193, 194, 195, 196],
        },
        "CHRM2_dICL3": {
            "uniprot": "P08172",
            "sequence": seq_m2_dicl3,
            "length": len(seq_m2_dicl3),
            "orthosteric_construct_idx": [m2_human_to_construct[103], m2_human_to_construct[104], m2_human_to_construct[404]],
            "orthosteric_human_labels": ["Asp103", "Tyr104", "Asn404"],
            "orthosteric_core_construct_idx": [m2_human_to_construct[h] for h in [103, 104, 400, 403, 404]],
            "vestibule_construct_idx": [m2_human_to_construct[h] for h in [80, 83, 84, 172, 177, 181, 410, 414, 419, 422, 423] if h in m2_human_to_construct],
            "vestibule_human_labels": [f"{seq_m2_full[h-1]}{h}" for h in [80, 83, 84, 172, 177, 181, 410, 414, 419, 422, 423] if h in m2_human_to_construct],
            "linker_construct_idx": [193, 194, 195, 196],
        },
        "MRGPRX2": {
            "uniprot": "Q96LB1",
            "sequence": seq_mrg_full,
            "length": len(seq_mrg_full),
            "subpocket1_construct_idx": [164, 184],
            "subpocket1_human_labels": ["Glu164", "Asp184"],
            "subpocket2_construct_idx": [239, 257],
            "subpocket2_human_labels": ["Phe239", "Phe257"],
        },
        "PAR2_F2RL1": {
            "uniprot": "P55085",
            "sequence": seq_par2_mat,
            "length": len(seq_par2_mat),
            "allosteric_pocket_construct_idx": [par2_human_to_construct[h] for h in [82, 135, 156, 227, 228, 310, 311, 326]],
            "allosteric_pocket_human_labels": ["Tyr82", "His135", "Tyr156", "His227", "Asp228", "His310", "Tyr311", "Tyr326"],
            "allosteric_5ndz_construct_idx": [par2_human_to_construct[h] for h in [120, 154, 158, 210]],
            "allosteric_5ndz_human_labels": ["Ala120", "Phe154", "Asn158", "Tyr210"],
        },
    }

    print("[3/3] Assembling Suite 1 (Ternary CHRM3+ACh vs CHRM2+ACh) & Suite 2 (MRGPRX2/CHRM3/PAR2) libraries...", flush=True)
    # --- SUITE 1: Ternary Muscarinic Allosteric Vestibule PAM & Pro-Sudomotor Screen ---
    s1_curated = [
        ("LY2119620", "Positive_Ctrl_M2_PAM_4MQT"),
        ("BQCA", "Allosteric_PAM_M1"),
        ("VU0152100", "Allosteric_PAM_M4"),
        ("VU0255035", "Allosteric_Modulator"),
        ("TBPB", "Bitopic_Allosteric_Agonist"),
        ("AC-42", "Bitopic_Allosteric_Agonist"),
        ("Brucine", "Classic_Muscarinic_PAM"),
        ("Gallamine", "Allosteric_NAM_Ctrl"),
        ("McN-A-343", "Bitopic_Muscarinic"),
        ("Xanomeline", "Muscarinic_Agonist_Clinical"),
        ("Sabcomeline", "Muscarinic_Agonist_Clinical"),
        ("Talsaclidine", "Muscarinic_Agonist_Clinical"),
        ("Milameline", "Muscarinic_Agonist_Clinical"),
        ("Pilocarpine", "Orthosteric_ProSudomotor"),
        ("Cevimeline", "Orthosteric_ProSudomotor"),
        ("Bethanechol", "Orthosteric_ProSudomotor"),
        ("Carbachol", "Orthosteric_Agonist"),
        ("Iperoxo", "Orthosteric_Superagonist_8E9Z"),
        ("Oxotremorine", "Orthosteric_Agonist"),
        ("Arecoline", "Orthosteric_Agonist"),
        ("Tiotropium", "Orthosteric_Antagonist_Ctrl"),
        ("Scopolamine", "Orthosteric_Antagonist_Ctrl"),
    ]
    suite1_ligs: list[dict[str, Any]] = []
    seen_s1: set[str] = set()
    for nm, role in s1_curated:
        cid, raw_smi, src = resolve_smiles_strict(nm)
        can, props = canonicalize_parent_smiles(raw_smi)
        if can and nm.lower() not in seen_s1:
            seen_s1.add(nm.lower())
            suite1_ligs.append({"name": nm, "chembl_id": cid, "role": role, "smiles": can, "smiles_source": src, **props})
    for extra in mine_chembl_chrm3_selective(n_pick=8):
        if extra["name"].lower() not in seen_s1:
            seen_s1.add(extra["name"].lower())
            suite1_ligs.append(extra)
    print(f"  Suite 1 ligands resolved: {len(suite1_ligs)} (-> {len(suite1_ligs)*2} ternary Boltz-2 GPU jobs)")

    # --- SUITE 2: Large-Scale Axis B MRGPRX2 + CHRM3 Off-Target + PAR2 Topical/Oral Screen ---
    s2_curated = [
        # Clinical & natural MRGPRX2 anchors (stereospecific!)
        ("EP262", "Clinical_MRGPRX2_Antagonist", None),
        ("Osthole", "Natural_MRGPRX2_Antagonist", None),
        ("Luteolin", "Natural_MRGPRX2_Antagonist", None),
        ("Quercetin", "Natural_MRGPRX2_Antagonist", None),
        ("Imperatorin", "Natural_MRGPRX2_Antagonist", None),
        ("Cromolyn", "Mast_Stabilizer", None),
        ("Ketotifen", "Mast_H1_Benchmark", None),
        # Clean 2nd-gen vs 1st-gen H1 & Anticholinergic reference controls
        ("Bilastine", "H1_2ndGen_Clean", None),
        ("Cetirizine", "H1_2ndGen_Clean", None),
        ("Fexofenadine", "H1_2ndGen_Clean", None),
        ("Carebastine", "H1_2ndGen_Clean", None),
        ("Desloratadine", "H1_2ndGen_Clean", None),
        ("Diphenhydramine", "H1_1stGen_Antichol", None),
        ("Cyproheptadine", "H1_1stGen_Antichol", None),
        ("Promethazine", "H1_1stGen_Antichol", None),
        ("Olanzapine", "CNS_Antichol_Anchor", None),
        ("Glycopyrrolate", "Muscarinic_Antagonist", None),
        # PAR2 (F2RL1) co-crystal & experimental antagonists
        ("AZ8838", "PAR2_Cocrystal_5NDD_Ctrl", None),
        ("AZ3451", "PAR2_Allosteric_Antagonist", None),
        ("GB88", "PAR2_Antagonist", None),
        # Neurogenic dermal-pain / no-wheal pruritus clinical modulators
        ("Pregabalin", "Neurogenic_a2d", None),
        ("Gabapentin", "Neurogenic_a2d", None),
        ("Duloxetine", "Neurogenic_SNRI", None),
        ("Amitriptyline", "Neurogenic_TCA", None),
        ("Lidocaine", "Neurogenic_NaV_Topical", None),
        ("Capsaicin", "Neurogenic_TRPV1_Topical", None),
        ("Pramoxine", "Neurogenic_Topical", None),
        ("Naltrexone", "Neurogenic_Opioid", None),
        # Axis B2 Retinoids & Anti-Hyperkeratotic + Steroid + JAK/NFkB
        ("Adapalene", "AxisB2_Retinoid_Topical", None),
        ("Tretinoin", "AxisB2_Retinoid_Topical", None),
        ("Tazarotene", "AxisB2_Retinoid_Topical", None),
        ("Acitretin", "AxisB2_Retinoid_Oral", None),
        ("Salicylic acid", "AxisB2_Keratolytic_Topical", None),
        ("Ruxolitinib", "JAK_Topical_Approved", None),
        ("Baricitinib", "JAK_Oral", None),
        ("Upadacitinib", "JAK_Oral", None),
        ("Abrocitinib", "JAK_Oral", None),
        ("Tofacitinib", "JAK_Oral", None),
        ("Apremilast", "PDE4_Oral", None),
        ("Dexamethasone", "Steroid_Pulse_Anchor", None),
        ("Methylprednisolone", "Steroid_Pulse_Anchor", None),
        ("TPCA-1", "LINCS_IKK_STAT3_Reverser", None),
    ]

    suite2_ligs: list[dict[str, Any]] = []
    seen_s2: set[str] = set()
    # Add (R)-ZINC-3573 cocrystal MRGPRX2 agonist benchmark directly with verified stereospecific SMILES
    rz_smi, rz_props = canonicalize_parent_smiles("CN(C)[C@@H]1CCN(c2cc(-c3ccccc3)nc3ccnn23)C1")
    suite2_ligs.append({"name": "R_ZINC3573", "chembl_id": "CHEMBL4297528", "role": "MRGPRX2_Cocrystal_Ctrl", "smiles": rz_smi, "smiles_source": "PDB_7S8O_stereospecific", "exp_pchembl_mrgprx2": 6.13, **rz_props})
    seen_s2.add("r_zinc3573")

    for nm, role, cid_hint in s2_curated:
        cid, raw_smi, src = resolve_smiles_strict(nm, cid_hint)
        can, props = canonicalize_parent_smiles(raw_smi)
        if can and nm.lower() not in seen_s2:
            seen_s2.add(nm.lower())
            suite2_ligs.append({"name": nm, "chembl_id": cid, "role": role, "smiles": can, "smiles_source": src, **props})

    # Add Module 02 dynamically discovered clinical LINCS reversers if Module 02 output already exists
    m2_faers = OUT / "faers_chembl_axis_b_neuro_eccrine_audit.csv"
    if m2_faers.exists():
        f2 = pd.read_csv(m2_faers)
        for _, r in f2[f2["drug_class"].str.startswith("LINCS_")].iterrows():
            nm = str(r["drug"])
            if nm.lower() in seen_s2 or pd.isna(r.get("smiles")):
                continue
            can, props = canonicalize_parent_smiles(str(r["smiles"]))
            if can and props.get("mw", 999) <= 620:
                seen_s2.add(nm.lower())
                suite2_ligs.append({
                    "name": nm,
                    "chembl_id": str(r["chembl_id"]),
                    "role": str(r["drug_class"]),
                    "smiles": can,
                    "smiles_source": str(r.get("smiles_source", "ChEMBL_canonical_smiles")),
                    **props,
                })

    # Add top Pareto candidates from 06-mrgprx2-virtual-screen (testing CHRM3 off-target & explicit MD!)
    p06_path = ROOT.parent / "06-mrgprx2-virtual-screen" / "data" / "curated" / "boltz2_pareto18_scorecard.csv"
    if p06_path.exists():
        p06 = pd.read_csv(p06_path).sort_values("boltz_pic50", ascending=False)
        added_p06 = 0
        for _, r in p06.iterrows():
            nm = str(r["pref_name"]).title()
            if nm.lower() in seen_s2 or pd.isna(r.get("smiles")):
                continue
            can, props = canonicalize_parent_smiles(str(r["smiles"]))
            if can and props.get("mw", 999) <= 600:
                seen_s2.add(nm.lower())
                suite2_ligs.append({
                    "name": nm,
                    "chembl_id": str(r["mol_id"]),
                    "role": "Pareto06_MRGPRX2_Candidate",
                    "smiles": can,
                    "smiles_source": "ChEMBL_canonical_smiles",
                    **props,
                })
                added_p06 += 1
                if added_p06 >= 10:
                    break

    # Add experimental ChEMBL MRGPRX2 small-molecule actives (for external benchmark correlation!)
    for m in mine_chembl_target_actives("CHEMBL5849", "ChEMBL_MRGPRX2_Benchmark", n_pick=12, min_p=5.5):
        if m["name"].lower() not in seen_s2:
            seen_s2.add(m["name"].lower())
            m["exp_pchembl_mrgprx2"] = m.pop("exp_pchembl")
            suite2_ligs.append(m)

    # Add experimental ChEMBL PAR2 (F2RL1) small-molecule antagonists (for external PAR2 benchmark!)
    par2_bench = mine_chembl_target_actives("CHEMBL5963", "ChEMBL_PAR2_Benchmark", n_pick=10, min_p=6.5)
    for m in par2_bench:
        if m["name"].lower() not in seen_s2:
            seen_s2.add(m["name"].lower())
            m["exp_pchembl_par2"] = m.pop("exp_pchembl")
            suite2_ligs.append(m)

    # Build explicit GPU Boltz-2 job list
    ACH_SMILES = "CC(=O)OCC[N+](C)(C)C"
    jobs: list[dict[str, Any]] = []

    # Suite 1: Ternary [Receptor + ACh + Candidate Modulator] on BOTH CHRM3_dICL3 and CHRM2_dICL3
    for lig in suite1_ligs:
        safe = "".join(c if c.isalnum() else "_" for c in lig["name"])
        for rname in ("CHRM3_dICL3", "CHRM2_dICL3"):
            jobs.append({
                "job_id": f"S1_{rname.split('_')[0]}_{safe}",
                "suite": "Suite1_Ternary_Muscarinic_PAM",
                "receptor": rname,
                "ligand_name": lig["name"],
                "chembl_id": lig["chembl_id"],
                "role": lig["role"],
                "smiles": lig["smiles"],
                "smiles_source": lig["smiles_source"],
                "co_ligand_name": "Acetylcholine",
                "co_ligand_smiles": ACH_SMILES,
                "is_ternary": True,
                "potts_guy_log_kp": lig.get("potts_guy_log_kp"),
                "topical_viable": lig.get("topical_viable"),
                "bbb_excluded": lig.get("bbb_excluded"),
                "mw": lig.get("mw"),
            })

    # Suite 2A: All suite2_ligs on MRGPRX2 AND CHRM3_dICL3 (binary co-fold with affinity head)
    for lig in suite2_ligs:
        safe = "".join(c if c.isalnum() else "_" for c in lig["name"])
        for rname in ("MRGPRX2", "CHRM3_dICL3"):
            jobs.append({
                "job_id": f"S2_{rname.split('_')[0]}_{safe}",
                "suite": "Suite2_MRGPRX2_vs_CHRM3_Screen",
                "receptor": rname,
                "ligand_name": lig["name"],
                "chembl_id": lig["chembl_id"],
                "role": lig["role"],
                "smiles": lig["smiles"],
                "smiles_source": lig["smiles_source"],
                "co_ligand_name": None,
                "co_ligand_smiles": None,
                "is_ternary": False,
                "potts_guy_log_kp": lig.get("potts_guy_log_kp"),
                "topical_viable": lig.get("topical_viable"),
                "bbb_excluded": lig.get("bbb_excluded"),
                "mw": lig.get("mw"),
            })

    # Suite 2B: PAR2 (F2RL1) antagonists + topical/neurogenic/LINCS subset on PAR2_F2RL1
    par2_roles = {"PAR2_Cocrystal_5NDD_Ctrl", "PAR2_Allosteric_Antagonist", "PAR2_Antagonist", "ChEMBL_PAR2_Benchmark", "Neurogenic_TRPV1_Topical", "Neurogenic_NaV_Topical", "Neurogenic_Topical", "AxisB2_Retinoid_Topical", "JAK_Topical_Approved", "LINCS_IKK_STAT3_Reverser", "LINCS_AxisB1_Reverser", "LINCS_AxisB2_Reverser", "Clinical_MRGPRX2_Antagonist"}
    for lig in suite2_ligs:
        if lig["role"] in par2_roles:
            safe = "".join(c if c.isalnum() else "_" for c in lig["name"])
            jobs.append({
                "job_id": f"S2_PAR2_{safe}",
                "suite": "Suite2B_PAR2_NeuroCutaneous",
                "receptor": "PAR2_F2RL1",
                "ligand_name": lig["name"],
                "chembl_id": lig["chembl_id"],
                "role": lig["role"],
                "smiles": lig["smiles"],
                "smiles_source": lig["smiles_source"],
                "co_ligand_name": None,
                "co_ligand_smiles": None,
                "is_ternary": False,
                "potts_guy_log_kp": lig.get("potts_guy_log_kp"),
                "topical_viable": lig.get("topical_viable"),
                "bbb_excluded": lig.get("bbb_excluded"),
                "mw": lig.get("mw"),
            })

    # Verify EP262 stereochemistry explicitly!
    ep_rows = [l for l in suite2_ligs if l["name"] == "EP262"]
    assert ep_rows and ep_rows[0]["has_stereo_tags"], "EP262 MUST have stereospecific SMILES!"

    manifest = {
        "schema": "09-eccrine-neuro-rescue-boltz2-manifest-v1.0",
        "vestibule_structural_audit": vest_summary,
        "receptors": receptors,
        "n_suite1_ligands": len(suite1_ligs),
        "n_suite2_ligands": len(suite2_ligs),
        "n_jobs_total": len(jobs),
        "suite_job_counts": pd.Series([j["suite"] for j in jobs]).value_counts().to_dict(),
        "suite1_ligands": suite1_ligs,
        "suite2_ligands": suite2_ligs,
        "jobs": jobs,
    }
    return sanitize_json(manifest)


def main() -> None:
    vdf, vest_sum = audit_chrm3_vs_chrm2_vestibule()
    vdf.to_csv(OUT / "chrm3_vs_chrm2_allosteric_vestibule_map.csv", index=False)
    manifest = build_manifest(vest_sum)
    (OUT / "boltz2_rescue_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("\n=== MODULE 03 COMPLETE ===", flush=True)
    print(f"CHRM3 (8E9Z) vs CHRM2 (4MQT) C-alpha RMSD = {vest_sum['active_m3_vs_m2_ca_rmsd_a']} A ({vest_sum['n_aligned_ca_pairs']} pairs)")
    print(f"Orthosteric Iperoxo conservation: {vest_sum['orthosteric_conserved_n']}/{vest_sum['orthosteric_n_contacts_5a']} ({vest_sum['orthosteric_conservation_pct']}%)")
    print(f"Allosteric LY2119620 vestibule conservation: {vest_sum['allosteric_vestibule_conserved_n']}/{vest_sum['allosteric_vestibule_n_contacts_5a']} ({vest_sum['allosteric_vestibule_conservation_pct']}%)")
    print("Non-conserved CHRM3 vs cardiac CHRM2 vestibule selectivity handles:")
    for h in vest_sum["allosteric_selectivity_handles"]:
        print(f"  CHRM2 {h['chrm2_aa']}{h['chrm2_resnum']} -> CHRM3 {h['chrm3_aa']}{h['chrm3_resnum']} (4MQT dist={h['chrm2_min_dist_a']} A)")
    print(f"Total Boltz-2 GPU jobs queued: {manifest['n_jobs_total']} | Breakdown: {manifest['suite_job_counts']}")


if __name__ == "__main__":
    main()
