#!/usr/bin/env python3
"""Fetch GTEx v2 54-tissue median expression for MGD lipid-biosynthesis, hormonal,
keratinization, and ocular-surface genes using the official rate-limited gtex_cli.py wrapper.

Note: GTEx does not dissect eyelid tarsal plate separately; human Skin (sebaceous-gland rich,
homologous holocrine lipid-secreting tissue), Minor Salivary Gland, Liver, and Whole Blood
serve as transparent reference tissues.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

GTEX_SKILL_DIR = Path("/Users/esteve/.gemini/config/plugins/genomics/skills/gtex_database")
GTEX_CLI = GTEX_SKILL_DIR / "scripts" / "gtex_cli.py"
OUT_GTEX = Path(__file__).resolve().parents[1] / "data" / "raw" / "gtex_mgd_lipid_expression.json"

GENES = ["PPARG", "SOAT1", "SCD", "ELOVL4", "AWAT2", "CYP4F22", "AR", "ESR1", "KRT1", "TGM1", "RARA", "MMP9", "ITGAL", "PPIA"]


def run_gtex(args: list[str], out_tmp: Path) -> dict | list | None:
    cmd = ["uv", "run", str(GTEX_CLI), *args, "--output", str(out_tmp)]
    res = subprocess.run(cmd, cwd=str(GTEX_SKILL_DIR), capture_output=True, text=True)
    if res.returncode != 0 or not out_tmp.exists():
        print(f"[WARN] gtex_cli failed for {args}: {res.stderr.strip()[:200]}")
        return None
    return json.loads(out_tmp.read_text(encoding="utf-8"))


def extract_gid(payload, sym: str) -> str | None:
    rows = payload if isinstance(payload, list) else payload.get("data", payload.get("results", [payload]))
    if isinstance(rows, dict):
        rows = [rows]
    for r in rows:
        if isinstance(r, dict) and (r.get("geneSymbol") or r.get("gene_symbol") or "").upper() == sym.upper():
            return r.get("gencodeId") or r.get("gencode_id")
    for r in rows:
        if isinstance(r, dict) and (r.get("gencodeId") or r.get("gencode_id")):
            return r.get("gencodeId") or r.get("gencode_id")
    return None


def main() -> None:
    OUT_GTEX.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    for sym in GENES:
        id_data = run_gtex(["resolve-gencode-id", sym], Path(f"/tmp/gtex_mgd_id_{sym}.json"))
        gid = extract_gid(id_data, sym) if id_data else None
        if not gid:
            continue
        expr_data = run_gtex(["get-median-expression", gid], Path(f"/tmp/gtex_mgd_expr_{sym}.json"))
        rows = expr_data if isinstance(expr_data, list) else (expr_data or {}).get("data", [])
        by_tissue = {}
        for r in rows:
            tname = r.get("tissueSiteDetailId") or r.get("tissue_site_detail_id") or r.get("tissue")
            med = r.get("median")
            if tname and med is not None:
                by_tissue[tname] = round(float(med), 3)
        top5 = sorted(by_tissue.items(), key=lambda kv: kv[1], reverse=True)[:5]
        records[sym] = {
            "symbol": sym,
            "gencode_id": gid,
            "top5_tissues": [{"tissue": t, "median_tpm": v} for t, v in top5],
            "all_tissues_tpm": by_tissue,
        }
        skin = by_tissue.get("Skin_Sun_Exposed_Lower_leg", 0)
        sal = by_tissue.get("Minor_Salivary_Gland", 0)
        print(f"{sym:8s} ({gid:18s}) | Top: {top5[0][0] if top5 else 'N/A'} ({top5[0][1] if top5 else 0} TPM) | Skin={skin} | Salivary={sal}")

    OUT_GTEX.write_text(
        json.dumps(
            {
                "source": "GTEx Portal API v2 (via gtex_cli.py wrapper)",
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "genes": records,
            },
            indent=2,
        )
    )
    print(f"\nSaved {len(records)} MGD genes to {OUT_GTEX}")


if __name__ == "__main__":
    main()
