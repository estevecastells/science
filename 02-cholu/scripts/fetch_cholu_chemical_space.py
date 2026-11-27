#!/usr/bin/env python3
"""Fetch live ChEMBL chemical-space descriptors for potent ligands (pChEMBL >= 6)
across MRGPRX2, HRH4, BTK, and HRH1 to compare druggability (QED) and
peripheral-restriction vs. CNS penetration (TPSA, MW, ALogP, HBD).
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://www.ebi.ac.uk/chembl/api/data"
OUT_RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "chembl_chemical_space_v02.json"

TARGETS = {
    "MRGPRX2": {"chembl_id": "CHEMBL5849", "role": "IgE-independent mast-cell activation (unexploited)", "act_limit": 500},
    "HRH4":    {"chembl_id": "CHEMBL3759", "role": "Selective histamine/mast-cell/eosinophil receptor", "act_limit": 400},
    "BTK":     {"chembl_id": "CHEMBL5251", "role": "Intracellular mast-cell signaling kinase", "act_limit": 400},
    "HRH1":    {"chembl_id": "CHEMBL231",  "role": "Classical H1 receptor (sedating CNS control)", "act_limit": 400},
}


def get_json(url: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "science-open-lab/0.2"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_target_ligands(symbol: str, cfg: dict) -> dict:
    tid = cfg["chembl_id"]
    q = urllib.parse.urlencode(
        {
            "target_chembl_id": tid,
            "pchembl_value__gte": "6.0",
            "standard_relation": "=",
            "format": "json",
            "limit": cfg["act_limit"],
        }
    )
    data = get_json(f"{BASE}/activity.json?{q}")
    total_potent_records = (data.get("page_meta") or {}).get("total_count", 0)
    rows = data.get("activities", [])

    # Deduplicate to best pChEMBL per molecule_chembl_id
    best_by_mol: dict[str, dict] = {}
    for r in rows:
        mid = r.get("molecule_chembl_id")
        pch = r.get("pchembl_value")
        if not mid or pch is None:
            continue
        fpch = float(pch)
        if mid not in best_by_mol or fpch > best_by_mol[mid]["pchembl"]:
            best_by_mol[mid] = {
                "molecule_chembl_id": mid,
                "pchembl": fpch,
                "standard_type": r.get("standard_type"),
                "standard_value_nm": float(r["standard_value"]) if r.get("standard_value") else None,
            }

    # Fetch molecule properties in batches of 40 (cap at 160 unique ligands per target for speed)
    mol_ids = sorted(best_by_mol.keys(), key=lambda m: best_by_mol[m]["pchembl"], reverse=True)[:160]
    enriched = []
    for i in range(0, len(mol_ids), 40):
        chunk = mol_ids[i : i + 40]
        qm = urllib.parse.urlencode({"molecule_chembl_id__in": ",".join(chunk), "format": "json", "limit": 50})
        mdata = get_json(f"{BASE}/molecule.json?{qm}")
        for m in mdata.get("molecules", []):
            mid = m.get("molecule_chembl_id")
            props = m.get("molecule_properties") or {}
            if not props or props.get("psa") is None or props.get("full_mwt") is None:
                continue
            mw = float(props["full_mwt"])
            psa = float(props["psa"])
            alogp = float(props["alogp"]) if props.get("alogp") is not None else None
            hbd = int(props["hbd"]) if props.get("hbd") is not None else None
            hba = int(props["hba"]) if props.get("hba") is not None else None
            qed = float(props["qed_weighted"]) if props.get("qed_weighted") is not None else None
            ro5 = int(props["num_ro5_violations"]) if props.get("num_ro5_violations") is not None else None
            # Standard medicinal chemistry peripheral-restriction heuristic:
            # Blood-brain barrier (BBB) penetration drops sharply when TPSA >= 90 A^2 or HBD >= 3 or MW > 450
            peripherally_restricted = (psa >= 90.0) or (mw >= 450.0 and psa >= 75.0)
            enriched.append(
                {
                    **best_by_mol[mid],
                    "pref_name": m.get("pref_name"),
                    "max_phase": m.get("max_phase"),
                    "mw": round(mw, 1),
                    "alogp": round(alogp, 2) if alogp is not None else None,
                    "tpsa": round(psa, 1),
                    "hbd": hbd,
                    "hba": hba,
                    "qed": round(qed, 3) if qed is not None else None,
                    "ro5_violations": ro5,
                    "peripherally_restricted": peripherally_restricted,
                }
            )
        time.sleep(0.1)

    print(
        f"{symbol:8s} ({tid}) | total potent bioactivities={total_potent_records:6d} | "
        f"sampled unique ligands w/ props={len(enriched):3d} | "
        f"peripherally restricted (TPSA>=90 or MW>=450&TPSA>=75)={sum(x['peripherally_restricted'] for x in enriched):3d}"
    )
    return {
        "symbol": symbol,
        "chembl_id": tid,
        "role": cfg["role"],
        "total_potent_bioactivities": total_potent_records,
        "ligands": enriched,
    }


def main() -> None:
    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "source": "EMBL-EBI ChEMBL REST API v3",
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "targets": {},
    }
    for sym, cfg in TARGETS.items():
        out["targets"][sym] = fetch_target_ligands(sym, cfg)
    OUT_RAW.write_text(json.dumps(out, indent=2))
    print(f"\nSaved chemical space dataset to {OUT_RAW}")


if __name__ == "__main__":
    main()
