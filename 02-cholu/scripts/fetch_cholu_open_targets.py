"""Fetch LIVE Open Targets Platform v4 GraphQL & ChEMBL bioactivity/drug data
for Investigation 02: Cholinergic Urticaria (CholU) & IgE-Independent Mast-Cell /
Sweat-Gland / Eosinophil Neuro-Immune Axis.

Zero private data. 100% public Open Targets & ChEMBL scientific APIs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import requests

OT_API = "https://api.platform.opentargets.org/api/v4/graphql"
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# 18-gene CholU biological target network across 4 mechanistic modules
TARGET_NETWORK = {
    # Module 1: Autonomic cholinergic sweat-gland axis
    "CHRM3": ("ENSG00000133019", "sweat_gland_cholinergic"),
    "AQP5": ("ENSG00000161798", "sweat_gland_cholinergic"),
    "ACHE": ("ENSG00000087085", "sweat_gland_cholinergic"),
    "CLDN3": ("ENSG00000165215", "sweat_gland_cholinergic"),
    # Module 2: IgE-independent & canonical mast-cell activation/degranulation
    "MRGPRX2": ("ENSG00000183695", "mast_cell_activation"),
    "BTK": ("ENSG00000010671", "mast_cell_activation"),
    "KIT": ("ENSG00000157404", "mast_cell_activation"),
    "SYK": ("ENSG00000165025", "mast_cell_activation"),
    "HRH1": ("ENSG00000196639", "mast_cell_activation"),
    "HRH4": ("ENSG00000134489", "mast_cell_activation"),
    "FCER1A": ("ENSG00000179639", "mast_cell_activation"),
    # Module 3: Eosinophil & type-2 / alarmin crosstalk
    "IL5RA": ("ENSG00000091181", "eosinophil_type2"),
    "SIGLEC8": ("ENSG00000105366", "eosinophil_type2"),
    "IL4R": ("ENSG00000077238", "eosinophil_type2"),
    "TSLP": ("ENSG00000145777", "eosinophil_type2"),
    # Module 4: Cutaneous sensory neuron / pruritus signaling
    "IL31RA": ("ENSG00000164509", "sensory_pruritus"),
    "TRPV1": ("ENSG00000196689", "sensory_pruritus"),
    "TACR1": ("ENSG00000115353", "sensory_pruritus"),
}

OT_TARGET_QUERY = """
query TargetInfo($ensg: String!) {
  target(ensemblId: $ensg) {
    id
    approvedSymbol
    approvedName
    tractability {
      label
      modality
      value
    }
    safetyLiabilities {
      event
      effects {
        direction
        dosing
      }
    }
    drugAndClinicalCandidates {
      count
      rows {
        maxClinicalStage
        drug {
          id
          name
          drugType
          maximumClinicalStage
        }
        diseases {
          disease {
            id
            name
          }
        }
      }
    }
    associatedDiseases(page: {index: 0, size: 40}) {
      count
      rows {
        score
        disease {
          id
          name
        }
      }
    }
  }
}
"""

OT_DISEASE_SEARCH = """
query DiseaseSearch($q: String!) {
  search(queryString: $q, entityNames: ["disease"], page: {index: 0, size: 10}) {
    hits {
      id
      name
      description
    }
  }
}
"""

OT_DISEASE_TARGETS = """
query DiseaseTargets($efo: String!) {
  disease(efoId: $efo) {
    id
    name
    associatedTargets(page: {index: 0, size: 50}) {
      count
      rows {
        score
        target {
          id
          approvedSymbol
          approvedName
        }
      }
    }
    drugAndClinicalCandidates {
      count
      rows {
        maxClinicalStage
        drug {
          id
          name
          drugType
        }
      }
    }
  }
}
"""


def ot_query(query: str, variables: dict) -> dict:
    time.sleep(0.2)
    resp = requests.post(
        OT_API,
        json={"query": query, "variables": variables},
        headers={"Content-Type": "application/json"},
        timeout=45,
    )
    resp.raise_for_status()
    return resp.json()


def fetch_chembl_target_summary(symbol: str) -> dict:
    """Query ChEMBL REST API for human single-protein target & active small-molecule count."""
    time.sleep(0.2)
    try:
        r = requests.get(
            f"{CHEMBL_API}/target.json",
            params={"target_synonym__icontains": symbol, "organism": "Homo sapiens", "limit": 10},
            timeout=30,
        )
        if r.status_code != 200:
            return {}
        targets = r.json().get("targets", [])
        # Prefer exact pref_name or gene symbol match with SINGLE PROTEIN
        chosen = None
        for t in targets:
            if t.get("target_type") != "SINGLE PROTEIN":
                continue
            for comp in t.get("target_components", []):
                syns = [s.get("component_synonym", "").upper() for s in comp.get("target_component_synonyms", [])]
                if symbol.upper() in syns:
                    chosen = t
                    break
            if chosen:
                break
        if not chosen:
            return {}
        tid = chosen["target_chembl_id"]
        # Count potent bioactivities (pChEMBL >= 6.0 -> <= 1 uM) & mechanisms
        time.sleep(0.15)
        r_act = requests.get(
            f"{CHEMBL_API}/activity.json",
            params={"target_chembl_id": tid, "pchembl_value__gte": 6, "limit": 1},
            timeout=30,
        )
        n_potent = r_act.json().get("page_meta", {}).get("total_count", 0) if r_act.status_code == 200 else 0
        time.sleep(0.15)
        r_mech = requests.get(
            f"{CHEMBL_API}/mechanism.json",
            params={"target_chembl_id": tid, "limit": 50},
            timeout=30,
        )
        mechs = r_mech.json().get("mechanisms", []) if r_mech.status_code == 200 else []
        return {
            "target_chembl_id": tid,
            "pref_name": chosen.get("pref_name"),
            "potent_bioactivities_pchembl_ge_6": n_potent,
            "approved_mechanisms_count": len(mechs),
            "mechanisms_sample": [
                {
                    "molecule_chembl_id": m.get("molecule_chembl_id"),
                    "action_type": m.get("action_type"),
                    "mechanism_of_action": m.get("mechanism_of_action"),
                    "max_phase": m.get("max_phase"),
                }
                for m in mechs[:20]
            ],
        }
    except Exception as exc:
        return {"error": str(exc)}


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Querying Open Targets Platform v4 for 18 CholU/mast-cell/sweat-gland targets...")
    target_results: dict[str, dict] = {}
    for sym, (ensg, module) in TARGET_NETWORK.items():
        data = ot_query(OT_TARGET_QUERY, {"ensg": ensg})
        t = data.get("data", {}).get("target")
        if t:
            t["cholu_module"] = module
            n_drugs = (t.get("drugAndClinicalCandidates") or {}).get("count", 0)
            n_dis = (t.get("associatedDiseases") or {}).get("count", 0)
            n_safe = len(t.get("safetyLiabilities") or [])
            print(f"   [OK] {sym:8s} ({module:22s}) | drugs={n_drugs:3d} | assoc_diseases={n_dis:4d} | safety_flags={n_safe}")
            target_results[sym] = t
        else:
            print(f"   [WARN] {sym} ({ensg}) not found: {data.get('errors')}")

    print("\n2. Searching Open Targets for urticaria / cholinergic urticaria disease IDs...")
    disease_hits: dict[str, list] = {}
    disease_details: dict[str, dict] = {}
    for q in ("cholinergic urticaria", "chronic urticaria", "urticaria", "non-allergic rhinitis"):
        res = ot_query(OT_DISEASE_SEARCH, {"q": q})
        hits = res.get("data", {}).get("search", {}).get("hits", [])
        disease_hits[q] = hits
        for h in hits[:2]:
            eid = h["id"]
            if eid not in disease_details:
                det = ot_query(OT_DISEASE_TARGETS, {"efo": eid}).get("data", {}).get("disease")
                if det:
                    disease_details[eid] = det
                    n_d = (det.get("drugAndClinicalCandidates") or {}).get("count", 0)
                    print(
                        f"   [OK] {eid:16s} {det['name']:38s} | targets={det['associatedTargets']['count']:4d} | drugs={n_d:3d}"
                    )

    print("\n3. Querying ChEMBL REST API for chemical tractability & drug mechanisms...")
    chembl_results: dict[str, dict] = {}
    for sym in TARGET_NETWORK:
        ch = fetch_chembl_target_summary(sym)
        chembl_results[sym] = ch
        if ch.get("target_chembl_id"):
            print(
                f"   [OK] {sym:8s} -> {ch['target_chembl_id']:12s} | pChEMBL>=6: {ch['potent_bioactivities_pchembl_ge_6']:5d} | mechanisms={ch['approved_mechanisms_count']}"
            )
        else:
            print(f"   [--] {sym:8s} -> no single-protein ChEMBL entry")

    (RAW_DIR / "opentargets_cholu_network.json").write_text(
        json.dumps({"targets": target_results, "disease_hits": disease_hits, "diseases": disease_details}, indent=2),
        encoding="utf-8",
    )
    (RAW_DIR / "chembl_cholu_targets.json").write_text(
        json.dumps(chembl_results, indent=2),
        encoding="utf-8",
    )
    print("\nDone! Saved Open Targets & ChEMBL snapshots to", RAW_DIR)


if __name__ == "__main__":
    main()
