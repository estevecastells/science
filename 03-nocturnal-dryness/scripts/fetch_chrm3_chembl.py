#!/usr/bin/env python3
"""Fetch live ChEMBL human CHRM3 (M3 muscarinic) and HRH1 (H1 histamine) affinities
for common evening OTC and prescription medications to quantify the molecular
antimuscarinic 'nocturnal dry-mouth tax'.

All data fetched directly from EMBL-EBI ChEMBL REST API v3.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://www.ebi.ac.uk/chembl/api/data"
OUT_RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "chembl_chrm3_drug_panel.json"

TARGETS = {
    "CHRM3": "CHEMBL245",   # Human Muscarinic acetylcholine receptor M3 (primary salivary secretion receptor)
    "HRH1": "CHEMBL231",    # Human Histamine H1 receptor (primary allergy target)
}

# Curated panel of widely used evening OTC & prescription medications across therapeutic classes
DRUG_PANEL = [
    # 1st-gen H1 antihistamines (sedating, classic dry-mouth culprits)
    ("DIPHENHYDRAMINE", "1st-gen H1 Antihistamine (Sleep/Allergy)"),
    ("DOXYLAMINE", "1st-gen H1 Antihistamine (Sleep/Allergy)"),
    ("PROMETHAZINE", "1st-gen H1 Antihistamine (Sleep/Allergy)"),
    ("HYDROXYZINE", "1st-gen H1 Antihistamine (Sleep/Allergy)"),
    ("CHLORPHENIRAMINE", "1st-gen H1 Antihistamine (Sleep/Allergy)"),
    ("CYPROHEPTADINE", "1st-gen H1 Antihistamine (Sleep/Allergy)"),
    ("KETOTIFEN", "1st-gen H1 Antihistamine (Sleep/Allergy)"),
    # 2nd-gen H1 antihistamines (modern non/low-sedating allergy drugs)
    ("CETIRIZINE", "2nd-gen H1 Antihistamine (Modern Allergy)"),
    ("LEVOCETIRIZINE", "2nd-gen H1 Antihistamine (Modern Allergy)"),
    ("DESLORATADINE", "2nd-gen H1 Antihistamine (Modern Allergy)"),
    ("LORATADINE", "2nd-gen H1 Antihistamine (Modern Allergy)"),
    ("FEXOFENADINE", "2nd-gen H1 Antihistamine (Modern Allergy)"),
    ("BILASTINE", "2nd-gen H1 Antihistamine (Modern Allergy)"),
    ("EBASTINE", "2nd-gen H1 Antihistamine (Modern Allergy)"),
    ("RUPATADINE", "2nd-gen H1 Antihistamine (Modern Allergy)"),
    ("AZELASTINE", "2nd-gen H1 Antihistamine (Modern Allergy)"),
    # Tricyclics / Sleep / Psychiatric evening meds
    ("AMITRIPTYLINE", "Tricyclic / Evening Sleep-Mood"),
    ("DOXEPIN", "Tricyclic / Evening Sleep-Mood"),
    ("QUETIAPINE", "Atypical Antipsychotic / Evening"),
    ("PAROXETINE", "SSRI Antidepressant"),
    ("FLUOXETINE", "SSRI Antidepressant"),
    ("SERTRALINE", "SSRI Antidepressant"),
    ("TRAZODONE", "Atypical Sleep/Mood"),
    # Positive controls: Bladder antimuscarinics (known potent CHRM3 blockers)
    ("OXYBUTYNIN", "Urinary Antimuscarinic (Positive Control)"),
    ("TOLTERODINE", "Urinary Antimuscarinic (Positive Control)"),
    ("SOLIFENACIN", "Urinary Antimuscarinic (Positive Control)"),
    # Negative/low-CHRM3 controls: Reflux / Melatonin
    ("OMEPRAZOLE", "Reflux / PPI (Control)"),
    ("FAMOTIDINE", "Reflux / H2 Blocker (Control)"),
    ("MELATONIN", "Circadian Hormone (Control)"),
]


def get_json(url: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "science-open-lab/0.1"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_parent_chembl(pref_name: str) -> dict | None:
    q = urllib.parse.urlencode({"pref_name__iexact": pref_name, "format": "json", "limit": 5})
    data = get_json(f"{BASE}/molecule.json?{q}")
    mols = data.get("molecules", [])
    if not mols:
        return None
    # Prefer parent molecule with highest max_phase and molecule_hierarchy.parent_chembl_id == molecule_chembl_id
    mols.sort(
        key=lambda m: (
            (m.get("molecule_hierarchy") or {}).get("parent_chembl_id") == m.get("molecule_chembl_id"),
            float(m.get("max_phase") or 0),
        ),
        reverse=True,
    )
    m = mols[0]
    parent_id = (m.get("molecule_hierarchy") or {}).get("parent_chembl_id") or m.get("molecule_chembl_id")
    props = m.get("molecule_properties") or {}
    return {
        "pref_name": m.get("pref_name"),
        "chembl_id": parent_id,
        "max_phase": m.get("max_phase"),
        "mw": float(props["full_mwt"]) if props.get("full_mwt") else None,
        "alogp": float(props["alogp"]) if props.get("alogp") else None,
        "psa": float(props["psa"]) if props.get("psa") else None,
        "hbd": props.get("hbd"),
        "hba": props.get("hba"),
        "qed": float(props["qed_weighted"]) if props.get("qed_weighted") else None,
    }


def fetch_binding_stats(parent_chembl_id: str, target_chembl_id: str) -> dict:
    # Query activities across parent + salt forms via molecule_chembl_id or parent search
    # First get salt family IDs for parent
    q_fam = urllib.parse.urlencode({"molecule_hierarchy__parent_chembl_id": parent_chembl_id, "format": "json", "limit": 50})
    fam = get_json(f"{BASE}/molecule.json?{q_fam}")
    mol_ids = sorted({m["molecule_chembl_id"] for m in fam.get("molecules", [])} | {parent_chembl_id})

    # Query activities in one call using __in (cap at 25 salt IDs to keep URL short)
    mol_in = ",".join(mol_ids[:25])
    q_act = urllib.parse.urlencode(
        {
            "molecule_chembl_id__in": mol_in,
            "target_chembl_id": target_chembl_id,
            "standard_type__in": "Ki,IC50,Kb,Kd,EC50",
            "standard_units": "nM",
            "format": "json",
            "limit": 200,
        }
    )
    act_data = get_json(f"{BASE}/activity.json?{q_act}")
    rows = act_data.get("activities", [])

    exact_ki_nm = []
    exact_pchembl = []
    censored_gt_nm = []
    for r in rows:
        rel = r.get("standard_relation")
        val = r.get("standard_value")
        pch = r.get("pchembl_value")
        stype = r.get("standard_type")
        if val is None:
            continue
        try:
            fval = float(val)
        except ValueError:
            continue
        if rel == "=" and fval > 0:
            exact_ki_nm.append((fval, stype, float(pch) if pch else None))
            if pch is not None:
                exact_pchembl.append(float(pch))
        elif rel in (">", ">=") and fval > 0:
            censored_gt_nm.append(fval)

    # Prefer median Ki if available, else median of all exact nM binding/functional measurements
    ki_only = sorted(v for v, t, _ in exact_ki_nm if t in ("Ki", "Kb", "Kd"))
    all_exact = sorted(v for v, _, _ in exact_ki_nm)
    chosen = ki_only if ki_only else all_exact

    median_nm = None
    best_pchembl = None
    median_pchembl = None
    if chosen:
        median_nm = chosen[len(chosen) // 2]
        import math
        median_pchembl = round(-math.log10(median_nm * 1e-9), 2)
        best_pchembl = round(max(exact_pchembl), 2) if exact_pchembl else median_pchembl

    return {
        "n_records": len(rows),
        "n_exact": len(exact_ki_nm),
        "n_ki_kb_kd": len(ki_only),
        "n_censored_inactive": len(censored_gt_nm),
        "median_nm": round(median_nm, 2) if median_nm is not None else None,
        "median_pchembl": median_pchembl,
        "max_pchembl": best_pchembl,
        "max_censored_gt_nm": round(max(censored_gt_nm), 1) if censored_gt_nm else None,
    }


def main() -> None:
    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for name, drug_class in DRUG_PANEL:
        mol = resolve_parent_chembl(name)
        if not mol:
            print(f"[WARN] Could not resolve {name}")
            continue
        chrm3 = fetch_binding_stats(mol["chembl_id"], TARGETS["CHRM3"])
        hrh1 = fetch_binding_stats(mol["chembl_id"], TARGETS["HRH1"])
        rec = {
            **mol,
            "drug_class": drug_class,
            "CHRM3": chrm3,
            "HRH1": hrh1,
        }
        results.append(rec)
        print(
            f"{name:18s} | {mol['chembl_id']:12s} | "
            f"CHRM3: {str(chrm3['median_nm']):>9s} nM (pChEMBL {chrm3['median_pchembl']}, n={chrm3['n_exact']}, >={chrm3['max_censored_gt_nm']}) | "
            f"HRH1: {str(hrh1['median_nm']):>8s} nM (pChEMBL {hrh1['median_pchembl']})"
        )
        time.sleep(0.15)

    payload = {
        "source": "EMBL-EBI ChEMBL REST API v3",
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "targets": TARGETS,
        "drugs": results,
    }
    OUT_RAW.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {len(results)} drugs to {OUT_RAW}")


if __name__ == "__main__":
    main()
