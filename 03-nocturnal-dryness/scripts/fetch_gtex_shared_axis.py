#!/usr/bin/env python3
"""Fetch GTEx v2 median TPM expression across key human tissues using the official
gtex_cli.py skill wrapper (rate-limited, compliant with GTEx Portal API Terms).
Saves curated raw snapshots for both 03-nocturnal-dryness and 02-cholu.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

GTEX_SKILL_DIR = Path("/Users/esteve/.gemini/config/plugins/genomics/skills/gtex_database")
GTEX_CLI = GTEX_SKILL_DIR / "scripts" / "gtex_cli.py"

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DRY = REPO_ROOT / "03-nocturnal-dryness" / "data" / "raw" / "gtex_exocrine_mucosal_expression.json"
OUT_CHOLU = REPO_ROOT / "02-cholu" / "data" / "raw" / "gtex_cholu_tissue_expression.json"

GENES_DRY = ["CHRM3", "AQP5", "MUC5B", "MUC7", "FUT2", "TRPM8", "TRPV1", "HRH1", "CFTR", "SCNN1A"]
GENES_CHOLU = ["TSLP", "HRH4", "SIGLEC8", "TRPV1", "BTK", "SYK", "IL4R", "IL31RA", "IL5RA", "MRGPRX2", "CHRM3", "AQP5", "HRH1", "KIT", "ACHE"]
ALL_GENES = sorted(set(GENES_DRY) | set(GENES_CHOLU))

KEY_TISSUES = [
    "Minor Salivary Gland",
    "Skin - Sun Exposed (Lower leg)",
    "Skin - Not Sun Exposed (Suprapubic)",
    "Whole Blood",
    "Lung",
    "Nerve - Tibial",
    "Brain - Cortex",
    "Esophagus - Mucosa",
]


def run_gtex(args: list[str], out_tmp: Path) -> dict | list | None:
    cmd = ["uv", "run", str(GTEX_CLI), *args, "--output", str(out_tmp)]
    res = subprocess.run(cmd, cwd=str(GTEX_SKILL_DIR), capture_output=True, text=True)
    if res.returncode != 0 or not out_tmp.exists():
        print(f"[WARN] gtex_cli failed for {args}: {res.stderr.strip()[:200]}")
        return None
    return json.loads(out_tmp.read_text(encoding="utf-8"))


def extract_gencode_id(payload, symbol: str) -> str | None:
    # Handle various wrapper output structures
    rows = payload if isinstance(payload, list) else payload.get("data", payload.get("results", [payload]))
    if isinstance(rows, dict):
        rows = [rows]
    for r in rows:
        if not isinstance(r, dict):
            continue
        if (r.get("geneSymbol") or r.get("gene_symbol") or "").upper() == symbol.upper():
            return r.get("gencodeId") or r.get("gencode_id")
    for r in rows:
        if isinstance(r, dict) and (r.get("gencodeId") or r.get("gencode_id")):
            return r.get("gencodeId") or r.get("gencode_id")
    return None


def main() -> None:
    all_records: dict[str, dict] = {}
    for sym in ALL_GENES:
        id_tmp = Path(f"/tmp/gtex_id_{sym}.json")
        id_data = run_gtex(["resolve-gencode-id", sym], id_tmp)
        gid = extract_gencode_id(id_data, sym) if id_data else None
        if not gid:
            print(f"[WARN] Could not resolve GENCODE ID for {sym}")
            continue

        expr_tmp = Path(f"/tmp/gtex_expr_{sym}.json")
        expr_data = run_gtex(["get-median-expression", gid], expr_tmp)
        rows = expr_data if isinstance(expr_data, list) else (expr_data or {}).get("data", [])

        by_tissue = {}
        for r in rows:
            tname = r.get("tissueSiteDetailId") or r.get("tissue_site_detail_id") or r.get("tissue")
            med = r.get("median")
            if tname is not None and med is not None:
                by_tissue[tname] = round(float(med), 3)

        top5 = sorted(by_tissue.items(), key=lambda kv: kv[1], reverse=True)[:5]
        all_records[sym] = {
            "symbol": sym,
            "gencode_id": gid,
            "top5_tissues": [{"tissue": t, "median_tpm": v} for t, v in top5],
            "all_tissues_tpm": by_tissue,
        }
        sal = by_tissue.get("Minor_Salivary_Gland", by_tissue.get("Minor Salivary Gland", None))
        skin = by_tissue.get("Skin_Sun_Exposed_Lower_leg", by_tissue.get("Skin - Sun Exposed (Lower leg)", None))
        brain = by_tissue.get("Brain_Cortex", by_tissue.get("Brain - Cortex", None))
        print(f"{sym:8s} ({gid:18s}) | Top: {top5[0][0] if top5 else 'N/A'} ({top5[0][1] if top5 else 0} TPM) | Salivary={sal} | Skin={skin} | Brain={brain}")

    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    OUT_DRY.parent.mkdir(parents=True, exist_ok=True)
    OUT_CHOLU.parent.mkdir(parents=True, exist_ok=True)

    OUT_DRY.write_text(
        json.dumps(
            {
                "source": "GTEx Portal API v2 (via gtex_cli.py wrapper)",
                "fetched_at": ts,
                "genes": {g: all_records[g] for g in GENES_DRY if g in all_records},
            },
            indent=2,
        )
    )
    OUT_CHOLU.write_text(
        json.dumps(
            {
                "source": "GTEx Portal API v2 (via gtex_cli.py wrapper)",
                "fetched_at": ts,
                "genes": {g: all_records[g] for g in GENES_CHOLU if g in all_records},
            },
            indent=2,
        )
    )
    print(f"\nSaved {len(all_records)} genes to {OUT_DRY} and {OUT_CHOLU}")


if __name__ == "__main__":
    main()
