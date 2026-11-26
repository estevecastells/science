"""Fetch live EMBL-EBI GWAS Catalog v2 associations for the full Olafsson et al. (2020, deCODE)
tumor biomarker panel (AFP, CA 19-9, CA 125 / MUC16, CEA, CA 15-3 / MUC1, ALP)
plus Ensembl multi-ancestry allele frequencies for GlycoRef v0.3.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import requests

GWAS_V2 = "https://www.ebi.ac.uk/gwas/rest/api/v2"
ENSEMBL = "https://rest.ensembl.org/variation/human"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Olafsson et al. (2020, PMID 31666285) study accessions in GWAS Catalog
DECODE_ACCESSIONS = [
    "GCST009647",
    "GCST009648",
    "GCST009649",
    "GCST009650",
    "GCST009651",
    "GCST009652",
]


def get_json(url: str, params: dict | None = None) -> dict:
    time.sleep(0.25)
    resp = requests.get(url, params=params, headers={"Accept": "application/json"}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    studies: dict[str, dict] = {}
    assocs_by_acc: dict[str, list[dict]] = {}
    rsids: set[str] = set()

    print("1. Fetching Olafsson et al. (2020, deCODE) GCST009647-GCST009652 studies & associations...")
    for acc in DECODE_ACCESSIONS:
        try:
            st = get_json(f"{GWAS_V2}/studies/{acc}")
            studies[acc] = st
            assoc_data = get_json(f"{GWAS_V2}/associations", params={"accession_id": acc, "size": 200})
            rows = assoc_data.get("_embedded", {}).get("associations", [])
            assocs_by_acc[acc] = rows
            print(f"   {acc} | {st.get('disease_trait')} | N={st.get('initial_sample_size')} | {len(rows)} assocs")
            for a in rows:
                for sa in a.get("snp_allele", []):
                    rs = sa.get("rs_id")
                    if rs and rs.startswith("rs"):
                        rsids.add(rs)
        except Exception as exc:
            print(f"   [ERR] {acc}: {exc}")

    # Annotate all discovered rsIDs via Ensembl in chunks of 8
    ens_out: dict[str, dict] = {}
    rsid_list = sorted(rsids)
    print(f"\n2. Annotating {len(rsid_list)} multi-marker rsIDs via Ensembl...")
    for i in range(0, len(rsid_list), 8):
        chunk = rsid_list[i : i + 8]
        time.sleep(0.25)
        resp = requests.post(
            ENSEMBL,
            params={"pops": 1},
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            json={"ids": chunk},
            timeout=45,
        )
        if resp.status_code != 200:
            print(f"   [WARN] Ensembl chunk HTTP {resp.status_code}")
            continue
        raw = resp.json()
        for rs in chunk:
            if rs not in raw:
                continue
            entry = raw[rs]
            mapping = next(
                (m for m in entry.get("mappings", []) if m.get("coord_system") == "chromosome" and str(m.get("seq_region_name", "")).isdigit()),
                entry.get("mappings", [{}])[0],
            )
            freqs: dict[str, dict[str, float]] = {}
            for p in entry.get("populations", []):
                pname = p.get("population", "")
                if pname.startswith("1000GENOMES:phase_3:") and pname.split(":")[-1] in {"EUR", "EAS", "AFR", "AMR", "SAS"}:
                    freqs.setdefault(pname.split(":")[-1], {})[p["allele"]] = round(float(p["frequency"]), 6)
            ens_out[rs] = {
                "rsid": rs,
                "chr": mapping.get("seq_region_name"),
                "pos_grch38": mapping.get("start"),
                "allele_string": mapping.get("allele_string"),
                "consequence": entry.get("most_severe_consequence"),
                "freqs_1000g": freqs,
            }

    payload = {
        "studies": studies,
        "associations_by_accession": assocs_by_acc,
        "ensembl": ens_out,
    }
    out_path = RAW_DIR / "decode_full_panel_v03.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full deCODE tumor biomarker panel to {out_path}")


if __name__ == "__main__":
    main()
