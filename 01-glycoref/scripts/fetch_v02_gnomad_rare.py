"""Fetch real gnomAD v4 rare pLoF & missense variants (+ AlphaMissense / CADD / REVEL)
for FUT2, FUT3, CEACAM5, and ASGR1, plus extract rare large-effect UKB/deCODE pQTLs.

Saves audited raw snapshots to data/raw/gnomad_v4_rare_variants.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import requests

GNOMAD_API = "https://gnomad.broadinstitute.org/api"
ENSEMBL_VAR = "https://rest.ensembl.org/variation/human"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

GENES = ["FUT2", "FUT3", "CEACAM5", "ASGR1"]

# gnomAD v4 GraphQL query for coding variants + ancestry counts + in-silico predictors
GENE_QUERY = """
query GeneVariants($symbol: String!) {
  gene(gene_symbol: $symbol, reference_genome: GRCh38) {
    gene_id
    symbol
    chrom
    start
    stop
    variants(dataset: gnomad_r4) {
      variant_id
      pos
      ref
      alt
      rsids
      consequence
      hgvsc
      hgvsp
      lof
      flags
      exome {
        ac
        an
        af
        homozygote_count
        populations {
          id
          ac
          an
        }
      }
      genome {
        ac
        an
        af
        homozygote_count
        populations {
          id
          ac
          an
        }
      }
      in_silico_predictors {
        id
        value
        flags
      }
    }
  }
}
"""

# Minimal fallback query in case in_silico_predictors schema differs
GENE_QUERY_MINIMAL = """
query GeneVariants($symbol: String!) {
  gene(gene_symbol: $symbol, reference_genome: GRCh38) {
    gene_id
    symbol
    chrom
    start
    stop
    variants(dataset: gnomad_r4) {
      variant_id
      pos
      ref
      alt
      rsids
      consequence
      hgvsc
      hgvsp
      lof
      exome {
        ac
        an
        af
        populations {
          id
          ac
          an
        }
      }
      genome {
        ac
        an
        af
        populations {
          id
          ac
          an
        }
      }
    }
  }
}
"""


def query_gnomad_gene(symbol: str) -> dict:
    for qname, query in [("full", GENE_QUERY), ("minimal", GENE_QUERY_MINIMAL)]:
        time.sleep(0.4)
        resp = requests.post(
            GNOMAD_API,
            json={"query": query, "variables": {"symbol": symbol}},
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            timeout=60,
        )
        if resp.status_code == 200:
            payload = resp.json()
            if payload.get("data", {}).get("gene"):
                print(f"  [OK gnomAD {qname}] {symbol}: {len(payload['data']['gene']['variants'])} total variants")
                return payload["data"]["gene"]
            print(f"  [WARN gnomAD {qname}] {symbol}: errors={payload.get('errors', [])[:1]}")
        else:
            print(f"  [WARN gnomAD {qname}] {symbol}: HTTP {resp.status_code}")
    raise RuntimeError(f"Failed to query gnomAD v4 for {symbol}")


def extract_ukb_rare_pqtls() -> list[dict]:
    """Extract all large-effect (|beta| >= 0.25 SD) or rare CEACAM5/CEA pQTLs from our GWAS snapshot."""
    assocs = json.loads((RAW_DIR / "gwas_associations.json").read_text(encoding="utf-8"))
    rare_hits: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for eid in ("EFO_0005760", "OBA_2051089", "EFO_0010584"):
        for a in assocs.get(eid, []):
            beta_str = str(a.get("beta", ""))
            parts = beta_str.split()
            try:
                mag = float(parts[0])
            except (ValueError, IndexError):
                continue
            sign = -1.0 if "decrease" in beta_str.lower() else 1.0
            beta_val = round(sign * mag, 4)
            acc = str(a.get("accession_id", ""))
            for sa in a.get("snp_allele", []):
                rs = sa.get("rs_id")
                if not rs or not rs.startswith("rs"):
                    continue
                if abs(beta_val) >= 0.25 and (rs, acc) not in seen:
                    seen.add((rs, acc))
                    rare_hits.append(
                        {
                            "rsid": rs,
                            "effect_allele": sa.get("effect_allele"),
                            "trait_efo": eid,
                            "accession": acc,
                            "genes": a.get("mapped_genes", []),
                            "beta_sd": beta_val,
                            "beta_raw": beta_str,
                            "raf": a.get("risk_frequency"),
                            "p_value": a.get("p_value"),
                        }
                    )
    return sorted(rare_hits, key=lambda x: abs(x["beta_sd"]), reverse=True)


def annotate_pqtls_ensembl(rsids: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    unique = sorted(set(rsids))
    for i in range(0, len(unique), 8):
        chunk = unique[i : i + 8]
        time.sleep(0.25)
        resp = requests.post(
            ENSEMBL_VAR,
            params={"pops": 1},
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            json={"ids": chunk},
            timeout=45,
        )
        if resp.status_code != 200:
            print(f"  [WARN Ensembl chunk]: HTTP {resp.status_code}")
            continue
        raw = resp.json()
        for rsid in chunk:
            if rsid not in raw:
                continue
            entry = raw[rsid]
            mapping = next(
                (m for m in entry.get("mappings", []) if m.get("coord_system") == "chromosome" and str(m.get("seq_region_name", "")).isdigit()),
                entry.get("mappings", [{}])[0],
            )
            freqs: dict[str, dict[str, float]] = {}
            for p in entry.get("populations", []):
                pname = p.get("population", "")
                if pname.startswith("gnomADe:") or pname.startswith("gnomADg:") or pname.startswith("1000GENOMES:phase_3:"):
                    if any(pname.endswith(s) for s in (":nfe", ":eas", ":afr", ":amr", ":sas", ":EUR", ":EAS", ":AFR", ":AMR", ":SAS", ":ALL")):
                        freqs.setdefault(pname, {})[p["allele"]] = round(float(p["frequency"]), 7)
            out[rsid] = {
                "rsid": rsid,
                "chr": mapping.get("seq_region_name"),
                "pos_grch38": mapping.get("start"),
                "allele_string": mapping.get("allele_string"),
                "consequence": entry.get("most_severe_consequence"),
                "frequencies": freqs,
            }
    return out


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Querying gnomAD v4.1 GraphQL API for FUT2, FUT3, CEACAM5, ASGR1...")
    gnomad_data: dict[str, dict] = {}
    for sym in GENES:
        gene_obj = query_gnomad_gene(sym)
        # Keep coding pLoF, splice, missense, inframe variants to keep JSON compact & focused
        keep_csq = {
            "stop_gained",
            "frameshift_variant",
            "splice_acceptor_variant",
            "splice_donor_variant",
            "start_lost",
            "stop_lost",
            "missense_variant",
            "inframe_deletion",
            "inframe_insertion",
        }
        filtered = [
            v
            for v in gene_obj.get("variants", [])
            if v.get("consequence") in keep_csq or v.get("lof") in ("HC", "LC")
        ]
        gene_obj["variants"] = filtered
        gnomad_data[sym] = gene_obj
        print(f"     -> Retained {len(filtered)} coding/LoF variants for {sym}")

    (RAW_DIR / "gnomad_v4_coding_variants.json").write_text(
        json.dumps(gnomad_data, indent=2), encoding="utf-8"
    )

    print("\n2. Extracting large-effect (|beta| >= 0.25 SD) UKB/deCODE pQTLs...")
    rare_pqtls = extract_ukb_rare_pqtls()
    print(f"   Found {len(rare_pqtls)} large-effect GWAS associations across CEA/CA 19-9.")
    rsids = [x["rsid"] for x in rare_pqtls]
    print(f"   Annotating {len(set(rsids))} unique rsIDs via Ensembl...")
    ens_annot = annotate_pqtls_ensembl(rsids)
    (RAW_DIR / "ukb_large_effect_pqtls.json").write_text(
        json.dumps({"associations": rare_pqtls, "ensembl": ens_annot}, indent=2),
        encoding="utf-8",
    )
    print("Done! Saved v0.2 raw snapshots to", RAW_DIR)


if __name__ == "__main__":
    main()
