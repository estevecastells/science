#!/usr/bin/env python3
"""Step 1 — Fetch ALL live public structural, bioactivity, drug-library & BBB datasets
for Investigation 06 (MRGPRX2 Large-Scale 3D Ensemble Docking + Multi-Task ML).

Sources (100% public, zero credentials required):
  1. RCSB PDB: 7S8O (hMRGPRX2 2.58A), 7VDH (hMRGPRX2 2.90A), 4U15 (CHRM3 2.80A), 3RZE (hHRH1 3.10A)
  2. B3DB (Meng et al., Scientific Data 2021): 7,807 experimental BBB+/BBB- compounds
  3. ChEMBL v3 REST API:
       - CHEMBL5849 (MRGPRX2) — all bioactivities (preserving agonist vs antagonist assay text)
       - CHEMBL231  (HRH1)    — IC50/Ki pChEMBL bioactivities
       - CHEMBL245  (CHRM3)   — IC50/Ki pChEMBL bioactivities
       - CHEMBL240  (hERG)    — IC50/Ki pChEMBL bioactivities
       - Human clinical small-molecule drug library (max_phase >= 3, ~4,600 drugs)
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
STRUCT = ROOT / "data" / "structures"
CURATED = ROOT / "data" / "curated"
for d in (RAW, STRUCT, CURATED):
    d.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "science-open-lab/0.6", "Accept": "application/json"})

PDB_IDS = ["7S8O", "7VDH", "4U15", "3RZE"]
B3DB_URL = "https://raw.githubusercontent.com/theochem/B3DB/main/B3DB/B3DB_classification.tsv"
CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"

ALLOWED_ELEMENTS = {1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53}  # H,B,C,N,O,F,P,S,Cl,Br,I


def fetch_pdbs() -> None:
    print("=== 1. Downloading Cryo-EM & Crystal PDB Structures from RCSB ===")
    for pid in PDB_IDS:
        out = STRUCT / f"{pid}.pdb"
        if out.exists() and out.stat().st_size > 10_000:
            print(f"  [cached] {out.name} ({out.stat().st_size:,} bytes)")
            continue
        url = f"https://files.rcsb.org/download/{pid}.pdb"
        r = SESSION.get(url, timeout=60)
        r.raise_for_status()
        out.write_text(r.text, encoding="utf-8")
        print(f"  [downloaded] {out.name} ({out.stat().st_size:,} bytes)")


def fetch_b3db() -> None:
    print("\n=== 2. Downloading B3DB Experimental Blood-Brain Barrier Dataset ===")
    out = RAW / "B3DB_classification.tsv"
    if out.exists() and out.stat().st_size > 100_000:
        print(f"  [cached] {out.name} ({out.stat().st_size:,} bytes)")
        return
    r = requests.get(B3DB_URL, timeout=60)
    r.raise_for_status()
    out.write_text(r.text, encoding="utf-8")
    df = pd.read_csv(out, sep="\t")
    print(f"  [downloaded] {out.name} | {len(df):,} compounds | BBB+: {(df['BBB+/BBB-']=='BBB+').sum():,} | BBB-: {(df['BBB+/BBB-']=='BBB-').sum():,}")


def fetch_chembl_paginated(endpoint: str, params: dict, max_records: int = 25000, label: str = "") -> list[dict]:
    """Paginate ChEMBL v3 cleanly with retry and progress."""
    records: list[dict] = []
    limit = 1000
    offset = 0
    while offset < max_records:
        p = dict(params)
        p["limit"] = limit
        p["offset"] = offset
        url = f"{CHEMBL_BASE}/{endpoint}.json"
        for attempt in range(4):
            try:
                r = SESSION.get(url, params=p, timeout=45)
                r.raise_for_status()
                data = r.json()
                break
            except Exception as e:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        key = "activities" if endpoint == "activity" else "molecules"
        batch = data.get(key, [])
        if not batch:
            break
        records.extend(batch)
        total = (data.get("page_meta") or {}).get("total_count", len(records))
        if len(records) >= total or len(batch) < limit:
            break
        offset += limit
        if offset % 5000 == 0:
            print(f"    [{label}] fetched {len(records):,} / {min(total, max_records):,}...")
    print(f"  [{label}] total fetched: {len(records):,}")
    return records


def fetch_chembl_targets() -> None:
    print("\n=== 3. Fetching Live ChEMBL v3 Experimental Bioactivities ===")
    targets = [
        ("mrgprx2", "CHEMBL5849", {"target_chembl_id": "CHEMBL5849"}, 5000),
        ("hrh1", "CHEMBL231", {"target_chembl_id": "CHEMBL231", "pchembl_value__isnull": "false"}, 12000),
        ("chrm3", "CHEMBL245", {"target_chembl_id": "CHEMBL245", "pchembl_value__isnull": "false"}, 12000),
        ("herg", "CHEMBL240", {"target_chembl_id": "CHEMBL240", "pchembl_value__isnull": "false"}, 20000),
    ]
    for name, tid, params, cap in targets:
        out = RAW / f"chembl_{name}_activities.json"
        if out.exists() and out.stat().st_size > 5000:
            cached = json.loads(out.read_text())
            print(f"  [cached] {out.name}: {len(cached):,} records")
            continue
        recs = fetch_chembl_paginated("activity", params, max_records=cap, label=f"{name.upper()} ({tid})")
        # Keep only clean fields needed for analysis & ML
        slim = [
            {
                "molecule_chembl_id": x.get("molecule_chembl_id"),
                "canonical_smiles": x.get("canonical_smiles"),
                "standard_type": x.get("standard_type"),
                "standard_relation": x.get("standard_relation"),
                "standard_value": x.get("standard_value"),
                "standard_units": x.get("standard_units"),
                "pchembl_value": x.get("pchembl_value"),
                "action_type": (x.get("action_type") or {}).get("action_type") if isinstance(x.get("action_type"), dict) else x.get("action_type"),
                "assay_chembl_id": x.get("assay_chembl_id"),
                "assay_type": x.get("assay_type"),
                "assay_description": x.get("assay_description"),
                "document_chembl_id": x.get("document_chembl_id"),
                "data_validity_comment": x.get("data_validity_comment"),
            }
            for x in recs
        ]
        out.write_text(json.dumps(slim))
        print(f"  [saved] {out.name} ({len(slim):,} records)")


def standardize_drug(mol_rec: dict) -> dict | None:
    """Desalt, canonicalize, and compute clean drug-likeness / protonation flags."""
    structs = mol_rec.get("molecule_structures") or {}
    smi = structs.get("canonical_smiles")
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        lfc = rdMolStandardize.LargestFragmentChooser()
        mol = lfc.choose(mol)
        uncharger = rdMolStandardize.Uncharger()
        mol_neutral = uncharger.uncharge(mol)
    except Exception:
        mol_neutral = mol

    atoms = [a.GetAtomicNum() for a in mol_neutral.GetAtoms()]
    if not atoms or any(z not in ALLOWED_ELEMENTS for z in atoms):
        return None
    mw = Descriptors.MolWt(mol_neutral)
    rot = rdMolDescriptors.CalcNumRotatableBonds(mol_neutral)
    if mw < 120.0 or mw > 750.0 or rot > 14:
        return None

    can_smi = Chem.MolToSmiles(mol_neutral, isomericSmiles=True, canonical=True)
    props = mol_rec.get("molecule_properties") or {}

    # Detect basic nitrogen (likely protonated at pH 7.4 -> cationic salt-bridge risk on MRGPRX2 Glu164/Asp184)
    # Aliphatic amines, amidines, guanidines, piperazines, piperidines (excluding amides/anilines/sulfonamides)
    basic_smarts = [
        Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*);!$(N-[O,N,F,Cl,Br,I])]"),
        Chem.MolFromSmarts("[NX3;H2,H1,H0][CX3](=[NX2])[NX3]"),  # guanidine
        Chem.MolFromSmarts("[CX3](=[NX2])[NX3]"),  # amidine
        Chem.MolFromSmarts("[nX2;r5;H0]"),  # imidazole-like (weak)
        Chem.MolFromSmarts("[N+]"),  # quaternary ammonium
    ]
    n_aliph_basic = len(mol_neutral.GetSubstructMatches(basic_smarts[0]))
    n_quat = len(mol_neutral.GetSubstructMatches(basic_smarts[4]))
    n_guan_amid = len(mol_neutral.GetSubstructMatches(basic_smarts[1])) + len(mol_neutral.GetSubstructMatches(basic_smarts[2]))
    acid_smarts = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")
    n_acid = len(mol_neutral.GetSubstructMatches(acid_smarts))

    # Estimate formal charge class at physiological pH 7.4
    net_charge_est = (1 if (n_aliph_basic + n_guan_amid) > 0 else 0) + n_quat - (1 if n_acid > 0 else 0)
    if n_quat > 0 and n_acid == 0:
        charge_class = "quaternary_cation"
    elif (n_aliph_basic + n_guan_amid) > 0 and n_acid > 0:
        charge_class = "zwitterion"
    elif (n_aliph_basic + n_guan_amid) > 0:
        charge_class = "cationic_base"
    elif n_acid > 0:
        charge_class = "anionic_acid"
    else:
        charge_class = "neutral"

    return {
        "molecule_chembl_id": mol_rec.get("molecule_chembl_id"),
        "pref_name": (mol_rec.get("pref_name") or "").strip(),
        "max_phase": float(mol_rec.get("max_phase") or 0),
        "first_approval": mol_rec.get("first_approval"),
        "oral": bool(mol_rec.get("oral")),
        "topical": bool(mol_rec.get("topical")),
        "withdrawn_flag": bool(mol_rec.get("withdrawn_flag")),
        "black_box_warning": bool(mol_rec.get("black_box_warning")),
        "atc_codes": ";".join(mol_rec.get("atc_classifications") or []),
        "canonical_smiles": can_smi,
        "mw": round(mw, 2),
        "clogp": round(Descriptors.MolLogP(mol_neutral), 2),
        "tpsa": round(rdMolDescriptors.CalcTPSA(mol_neutral), 1),
        "hbd": int(rdMolDescriptors.CalcNumHBD(mol_neutral)),
        "hba": int(rdMolDescriptors.CalcNumHBA(mol_neutral)),
        "rot_bonds": int(rot),
        "n_basic_aliph": int(n_aliph_basic + n_guan_amid),
        "n_quat": int(n_quat),
        "n_acid": int(n_acid),
        "est_charge_ph74": int(net_charge_est),
        "charge_class": charge_class,
        "cx_most_bpka": props.get("cx_most_bpka"),
        "cx_most_apka": props.get("cx_most_apka"),
    }


def fetch_drug_library() -> None:
    print("\n=== 4. Fetching Full Approved & Phase 3 Small-Molecule Drug Library (ChEMBL max_phase >= 3) ===")
    raw_out = RAW / "chembl_clinical_drugs_raw.json"
    if raw_out.exists() and raw_out.stat().st_size > 100_000:
        raw_drugs = json.loads(raw_out.read_text())
        print(f"  [cached] {raw_out.name}: {len(raw_drugs):,} drugs")
    else:
        raw_drugs = fetch_chembl_paginated(
            "molecule",
            {"max_phase__gte": 3, "molecule_type": "Small molecule"},
            max_records=6000,
            label="CLINICAL_DRUGS_PHASE3_4",
        )
        raw_out.write_text(json.dumps(raw_drugs))

    clean_rows = []
    seen_smi = set()
    for rec in raw_drugs:
        row = standardize_drug(rec)
        if row is None:
            continue
        if row["canonical_smiles"] in seen_smi:
            continue
        seen_smi.add(row["canonical_smiles"])
        clean_rows.append(row)

    df = pd.DataFrame(clean_rows)
    df = df.sort_values(["max_phase", "pref_name"], ascending=[False, True]).reset_index(drop=True)
    out_csv = CURATED / "clinical_drug_library.csv"
    df.to_csv(out_csv, index=False)
    print(f"  [curated] {out_csv.name}: {len(df):,} unique dockable drugs (Phase 4: {(df['max_phase']==4).sum():,}, Phase 3: {(df['max_phase']==3).sum():,})")
    print("  Charge class breakdown:\n", df["charge_class"].value_counts().to_string())


def main() -> None:
    t0 = time.time()
    fetch_pdbs()
    fetch_b3db()
    fetch_chembl_targets()
    fetch_drug_library()
    print(f"\nALL DATASETS READY in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
