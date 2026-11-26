"""Fetch real CEA and CA 19-9 GWAS associations from EMBL-EBI GWAS Catalog v2
and multi-ancestry allele frequencies + GRCh38 coordinates from Ensembl REST API.

All raw API responses are persisted in data/raw/ for full reproducibility.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import requests

GWAS_V2 = "https://www.ebi.ac.uk/gwas/rest/api/v2"
ENSEMBL = "https://rest.ensembl.org"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Core functional & landmark GWAS variants across FUT2, FUT3, FUT6, ABO, ASGR1, CEACAM5
CORE_RSIDS = [
    # FUT2 (Secretor status)
    "rs601338",     # p.Trp154Ter (EUR/AFR primary non-secretor null allele)
    "rs1047781",    # p.Ile129Phe (EAS primary hypomorphic/non-secretor allele)
    "rs602662",     # p.Gly258Ser (linked/functional missense)
    "rs492602",     # synonymous tag SNP in strong LD with rs601338 in EUR
    # FUT3 (Lewis blood group enzyme — chr19p13.3)
    "rs28362459",   # T59G (p.Leu20Arg)
    "rs812936",     # T202C (p.Trp68Arg) — strong inactivating
    "rs778986",     # C314T (p.Thr105Met) — strong inactivating
    "rs3745635",    # G508A (p.Gly170Ser) — EAS/AFR/EUR inactivating
    "rs3894326",    # T1067A (p.Ile356Lys) — inactivating
    # FUT6 / FUT3 cluster (pleiotropic CEA & CA 19-9 GWAS hits)
    "rs708686",     # Olafsson 2020 (CA 19-9 beta=-0.84 SD, CEA beta=+0.10 SD)
    "rs3760775",    # He 2014 Gut (CA 19-9 & CEA)
    "rs17271883",   # He 2014 Gut (CA 19-9)
    # ABO blood group locus (chr9q34.2)
    "rs8176719",    # O allele (261delG frameshift)
    "rs8176746",    # B allele (p.Leu266Met)
    "rs8176747",    # B allele (p.Gly268Ala)
    "rs1053878",    # A2 allele
    "rs505922",     # ABO tag SNP
    "rs635634",     # Olafsson 2020 CEA
    "rs8176749",    # He 2014 Gut CEA top hit
    # CEACAM5 (cis-pQTLs for CEA)
    "rs9621",       # Olafsson 2020 CEACAM5 top hit (beta=+0.71 SD)
    "rs10407503",   # CEACAM5 region
    # ASGR1 (hepatic asialoglycoprotein clearance receptor)
    "rs186021206",  # ASGR1 del12 / classic LoF
    "rs55714927",   # ASGR1 missense / glycoprotein clearance
    "rs314253",     # ASGR1/DLG4 region
    # FAM3B / other replicated CEA loci
    "rs441810",     # He 2014 Gut (FAM3B — CEA)
    "rs265548",     # He 2014 Gut (CA 19-9)
]


def get_json(url: str, params: dict | None = None) -> dict:
    time.sleep(0.2)
    resp = requests.get(url, params=params, headers={"Accept": "application/json"}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def discover_efo_traits() -> dict[str, dict]:
    """Find exact EFO/OBA trait IDs for CEA and CA 19-9."""
    found: dict[str, dict] = {}
    queries = [
        ("carcinoembryonic", 0),
        ("carcinoembryonic", 1),
        ("cancer antigen 19", 0),
        ("CA 19-9", 0),
        ("CA19-9", 0),
        ("CEA", 0),
    ]
    for q, page in queries:
        try:
            data = get_json(f"{GWAS_V2}/efo-traits", params={"trait": q, "page": page, "size": 50})
            for item in data.get("_embedded", {}).get("efo_traits", []):
                eid = item.get("efo_id")
                label = item.get("efo_trait", "")
                if eid and any(
                    kw in label.lower()
                    for kw in (
                        "carcinoembryonic antigen measurement",
                        "molecule 5",
                        "19.9",
                        "19-9",
                        "cea ",
                    )
                ):
                    found[eid] = item
        except Exception as exc:
            print(f"[WARN] efo-traits query '{q}' page={page}: {exc}")
    # Ensure known core traits are included
    for eid in ("EFO_0010584", "OBA_2051089", "EFO_0008023", "EFO_0004732"):
        if eid not in found:
            try:
                item = get_json(f"{GWAS_V2}/efo-traits/{eid}")
                if item.get("efo_id"):
                    found[eid] = item
            except Exception:
                pass
    return found


def fetch_paginated(endpoint: str, params: dict, embedded_key: str, max_pages: int = 10) -> list[dict]:
    items: list[dict] = []
    for page in range(max_pages):
        p = dict(params, page=page, size=200)
        data = get_json(endpoint, params=p)
        batch = data.get("_embedded", {}).get(embedded_key, [])
        items.extend(batch)
        page_info = data.get("page", {})
        total_pages = page_info.get("totalPages", 1)
        if page + 1 >= total_pages or not batch:
            break
    return items


def fetch_ensembl_variants(rsids: list[str]) -> dict[str, dict]:
    """Batch-fetch GRCh38 coordinates, alleles, consequences, and 1000G/gnomAD frequencies."""
    results: dict[str, dict] = {}
    # Ensembl POST endpoint allows up to 200 ids at once with pops=1
    time.sleep(0.2)
    resp = requests.post(
        f"{ENSEMBL}/variation/human",
        params={"pops": 1},
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        json={"ids": rsids},
        timeout=60,
    )
    resp.raise_for_status()
    raw = resp.json()
    for rsid, entry in raw.items():
        results[rsid] = entry
    return results


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Discovering EFO traits for CEA and CA 19-9...")
    traits = discover_efo_traits()
    for eid, info in sorted(traits.items()):
        print(f"   {eid}: {info.get('efo_trait')}")
    (RAW_DIR / "discovered_efo_traits.json").write_text(json.dumps(traits, indent=2), encoding="utf-8")

    # Also explicitly fetch Olafsson 2020 (PMID 31988071) and He 2014 (PMID 24366391) studies
    landmark_pmids = {"Olafsson_2020": "31988071", "He_2014": "24366391"}
    all_studies: dict[str, dict] = {}
    all_associations: dict[str, list[dict]] = {}

    print("\n2. Fetching GWAS Catalog v2 studies & associations by EFO trait...")
    for eid, info in sorted(traits.items()):
        label = info.get("efo_trait", "")
        if not any(k in label.lower() for k in ("19.9", "19-9", "carcinoembryonic antigen measurement", "molecule 5")):
            continue
        try:
            studies = fetch_paginated(f"{GWAS_V2}/studies", {"efo_id": eid}, "studies", max_pages=5)
            assocs = fetch_paginated(f"{GWAS_V2}/associations", {"efo_id": eid}, "associations", max_pages=10)
            print(f"   {eid} ({label}): {len(studies)} studies, {len(assocs)} associations")
            for s in studies:
                acc = s.get("accession_id")
                if acc:
                    all_studies[acc] = s
            all_associations[eid] = assocs
        except Exception as exc:
            print(f"   [ERR] {eid}: {exc}")

    print("\n3. Fetching landmark publications (He 2014, Olafsson 2020)...")
    for name, pmid in landmark_pmids.items():
        try:
            studies = fetch_paginated(f"{GWAS_V2}/studies", {"pubmed_id": pmid}, "studies", max_pages=5)
            assocs = fetch_paginated(f"{GWAS_V2}/associations", {"pubmed_id": pmid}, "associations", max_pages=10)
            print(f"   {name} (PMID {pmid}): {len(studies)} studies, {len(assocs)} associations")
            for s in studies:
                acc = s.get("accession_id")
                if acc:
                    all_studies[acc] = s
            all_associations[f"PMID_{pmid}"] = assocs
        except Exception as exc:
            print(f"   [ERR] {name}: {exc}")

    (RAW_DIR / "gwas_studies.json").write_text(json.dumps(all_studies, indent=2), encoding="utf-8")
    (RAW_DIR / "gwas_associations.json").write_text(json.dumps(all_associations, indent=2), encoding="utf-8")

    # Extract any extra rsIDs found in CEA / CA 19-9 associations so Ensembl annotates them too
    extra_rsids: set[str] = set(CORE_RSIDS)
    for key, assocs in all_associations.items():
        for a in assocs:
            for snp_allele in a.get("snp_allele", []):
                rs = snp_allele.get("rs_id")
                if rs and rs.startswith("rs"):
                    extra_rsids.add(rs)
            for locus in a.get("loci", []):
                for ra in locus.get("strongest_risk_alleles", []):
                    name = ra.get("risk_allele_name", "")
                    rs = name.split("-")[0]
                    if rs.startswith("rs"):
                        extra_rsids.add(rs)

    rsid_list = sorted(extra_rsids)[:180]
    print(f"\n4. Fetching Ensembl GRCh38 coordinates & 1000G/gnomAD frequencies for {len(rsid_list)} rsIDs...")
    try:
        ens_data = fetch_ensembl_variants(rsid_list)
        (RAW_DIR / "ensembl_variants.json").write_text(json.dumps(ens_data, indent=2), encoding="utf-8")
        print(f"   [OK] Annotated {len(ens_data)} variants from Ensembl.")
    except Exception as exc:
        print(f"   [ERR] Ensembl fetch failed: {exc}")

    print("\nDone! Raw data saved in", RAW_DIR)


if __name__ == "__main__":
    main()
