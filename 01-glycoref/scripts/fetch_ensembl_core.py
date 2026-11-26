"""Fetch exact GRCh38 coordinates, alleles, consequences, and multi-ancestry
1000 Genomes + gnomAD allele frequencies from Ensembl REST API in small chunks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import requests

ENSEMBL = "https://rest.ensembl.org/variation/human"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

CORE_RSIDS = [
    # FUT2 (Secretor)
    "rs601338",
    "rs1047781",
    "rs602662",
    "rs492602",
    # FUT3 (Lewis)
    "rs28362459",
    "rs812936",
    "rs778986",
    "rs3745635",
    "rs3894326",
    "rs2608894",
    # FUT6 / FUT3 cluster
    "rs708686",
    "rs3760775",
    "rs74421545",
    # B3GNT3 / ST3GAL4 / ST6GAL1 / B3GALT5 (glycan synthesis & sialylation)
    "rs34262244",
    "rs948054",
    "rs11220477",
    "rs73187787",
    "rs4818069",
    "rs2837113",
    # ABO
    "rs8176719",
    "rs8176746",
    "rs8176747",
    "rs1053878",
    "rs505922",
    "rs635634",
    "rs8176749",
    "rs2519093",
    "rs10901252",
    # CEACAM5 / CEACAM6 / CEACAM7
    "rs9621",
    "rs12971352",
    "rs12985771",
    "rs59654817",
    "rs7247317",
    "rs770162662",
    # ASGR1 / FAM3B / LINC01505
    "rs55714927",
    "rs186021206",
    "rs12483517",
    "rs441810",
    "rs7041150",
]

TARGET_POPS = {
    "1000GENOMES:phase_3:EUR": "1000G_EUR",
    "1000GENOMES:phase_3:EAS": "1000G_EAS",
    "1000GENOMES:phase_3:AFR": "1000G_AFR",
    "1000GENOMES:phase_3:AMR": "1000G_AMR",
    "1000GENOMES:phase_3:SAS": "1000G_SAS",
    "1000GENOMES:phase_3:ALL": "1000G_ALL",
    "gnomADg:nfe": "gnomAD_NFE",
    "gnomADg:eas": "gnomAD_EAS",
    "gnomADg:afr": "gnomAD_AFR",
    "gnomADg:amr": "gnomAD_AMR",
    "gnomADg:sas": "gnomAD_SAS",
    "gnomADg:ALL": "gnomAD_ALL",
}


def simplify_entry(rsid: str, entry: dict) -> dict:
    # Pick primary chromosome mapping
    mapping = None
    for m in entry.get("mappings", []):
        if m.get("coord_system") == "chromosome" and str(m.get("seq_region_name", "")).isdigit():
            mapping = m
            break
    if not mapping and entry.get("mappings"):
        mapping = entry["mappings"][0]

    freqs: dict[str, dict[str, float]] = {}
    for p in entry.get("populations", []):
        pop_name = p.get("population", "")
        if pop_name in TARGET_POPS:
            short = TARGET_POPS[pop_name]
            allele = p.get("allele")
            freq = p.get("frequency")
            if allele is not None and freq is not None:
                freqs.setdefault(short, {})[allele] = round(float(freq), 6)

    return {
        "rsid": rsid,
        "most_severe_consequence": entry.get("most_severe_consequence"),
        "chr": mapping.get("seq_region_name") if mapping else None,
        "pos_grch38": mapping.get("start") if mapping else None,
        "end_grch38": mapping.get("end") if mapping else None,
        "strand": mapping.get("strand") if mapping else None,
        "allele_string": mapping.get("allele_string") if mapping else None,
        "ancestral_allele": mapping.get("ancestral_allele") if mapping else None,
        "frequencies": freqs,
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict] = {}
    chunk_size = 8
    for i in range(0, len(CORE_RSIDS), chunk_size):
        chunk = CORE_RSIDS[i : i + chunk_size]
        time.sleep(0.25)
        resp = requests.post(
            ENSEMBL,
            params={"pops": 1},
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            json={"ids": chunk},
            timeout=45,
        )
        resp.raise_for_status()
        raw = resp.json()
        for rsid in chunk:
            if rsid in raw:
                out[rsid] = simplify_entry(rsid, raw[rsid])
                m = out[rsid]
                eur = m["frequencies"].get("1000G_EUR", {})
                eas = m["frequencies"].get("1000G_EAS", {})
                print(
                    f"  {rsid:12s} chr{str(m['chr']):>2s}:{str(m['pos_grch38']):<10s} "
                    f"{str(m['allele_string']):<8s} EUR={eur} EAS={eas}"
                )
            else:
                print(f"  [MISS] {rsid}")

    out_path = RAW_DIR / "ensembl_core_variants.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {len(out)} variants to {out_path}")


if __name__ == "__main__":
    main()
