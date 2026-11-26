"""Fetch REAL individual-level phased diploid genotypes for all 2,504 human genomes
in the 1000 Genomes Project Phase 3 via Ensembl REST API (?genotypes=1) plus the
official IGSR 1000G Phase 3 sample-to-superpopulation panel.

Outputs:
  data/raw/1000g_phase3_samples.tsv
  data/raw/1000g_phase3_genotypes.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import requests

ENSEMBL = "https://rest.ensembl.org/variation/human"
PANEL_URLS = [
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel",
    "https://raw.githubusercontent.com/igsr/1000Genomes_data_indexes/master/data_collections/1000_genomes_project/release/20130502/integrated_call_samples_v3.20130502.ALL.panel",
]
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Exact core SNPs covering FUT2 (EUR + EAS + SAS se302), FUT3 (all 4 haplotypes + AFR 484A),
# FUT3/6 pleiotropy, B3GNT3, CEACAM5 cis (common + rare), ABO, FAM3B, B3GALT5, ST3GAL4, ASGR1, LINC01505
VALIDATION_RSIDS = [
    # FUT2 (3 major continental non-secretor alleles!)
    "rs601338",
    "rs1047781",
    "rs200157007",
    # FUT3 (cis-linked haplotype test!)
    "rs28362459",
    "rs812936",
    "rs778986",
    "rs3745635",
    "rs3894326",
    "rs28362463",
    # Pleiotropic & CEA/CA19-9 polygenic core
    "rs708686",
    "rs34262244",
    "rs9621",
    "rs41309437",
    "rs12985771",
    "rs59654817",
    "rs7247317",
    "rs2519093",
    "rs10901252",
    "rs441810",
    "rs2837113",
    "rs11220477",
    "rs55714927",
    "rs7041150",
    "rs200489612",
]


def fetch_panel() -> dict[str, dict[str, str]]:
    for url in PANEL_URLS:
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200 and "sample" in resp.text[:100].lower():
                (RAW_DIR / "1000g_phase3_samples.tsv").write_text(resp.text, encoding="utf-8")
                samples: dict[str, dict[str, str]] = {}
                for line in resp.text.splitlines()[1:]:
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        samples[parts[0]] = {
                            "pop": parts[1],
                            "super_pop": parts[2],
                            "gender": parts[3],
                        }
                print(f"[OK] Loaded 1000G Phase 3 panel: {len(samples)} real human samples from {url}")
                return samples
        except Exception as exc:
            print(f"[WARN] Panel URL failed ({url}): {exc}")
    raise RuntimeError("Could not download 1000G Phase 3 sample panel")


def fetch_genotypes_for_rsid(rsid: str) -> dict[str, str]:
    time.sleep(0.2)
    resp = requests.get(
        f"{ENSEMBL}/{rsid}",
        params={"genotypes": 1},
        headers={"Accept": "application/json"},
        timeout=45,
    )
    resp.raise_for_status()
    data = resp.json()
    sample_gts: dict[str, str] = {}
    for g in data.get("genotypes", []):
        sample_raw = g.get("sample", "")
        if "1000GENOMES:phase_3:" not in sample_raw:
            continue
        sid = sample_raw.split(":")[-1]
        gt = g.get("genotype")
        if gt:
            sample_gts[sid] = gt
    return sample_gts


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    samples = fetch_panel()

    by_rsid: dict[str, dict[str, str]] = {}
    for rsid in VALIDATION_RSIDS:
        try:
            gts = fetch_genotypes_for_rsid(rsid)
            by_rsid[rsid] = gts
            print(f"  [OK] {rsid:12s}: {len(gts)} 1000G Phase 3 genotypes")
        except Exception as exc:
            print(f"  [ERR] {rsid:12s}: {exc}")
            by_rsid[rsid] = {}

    out = {
        "n_panel_samples": len(samples),
        "samples": samples,
        "genotypes_by_rsid": by_rsid,
    }
    out_path = RAW_DIR / "1000g_phase3_genotypes.json"
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"\nSaved real 1000G Phase 3 dataset ({len(by_rsid)} variants x {len(samples)} samples) to {out_path}")


if __name__ == "__main__":
    main()
