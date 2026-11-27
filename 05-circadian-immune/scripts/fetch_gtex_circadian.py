#!/usr/bin/env python3
"""Fetch GTEx v2 54-tissue median expression for core circadian clock genes & mast-cell /
histamine / glucocorticoid-receptor axis using the official rate-limited gtex_cli.py wrapper.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

GTEX_SKILL_DIR = Path.home() / ".gemini" / "config" / "plugins" / "genomics" / "skills" / "gtex_database"
GTEX_CLI = GTEX_SKILL_DIR / "scripts" / "gtex_cli.py"
OUT_GTEX = Path(__file__).resolve().parents[1] / "data" / "raw" / "gtex_circadian_mast_cell.json"

GENES = [
    "CLOCK", "ARNTL", "PER1", "PER2", "CRY1", "NR1D1",
    "NR3C1", "HDC", "HNMT", "HRH1", "HRH4", "FCER1A", "MRGPRX2", "TPSAB1",
]


def run_gtex(args: list[str], out_tmp: Path):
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
        id_data = run_gtex(["resolve-gencode-id", sym], Path(f"/tmp/gtex_circ_id_{sym}.json"))
        gid = extract_gid(id_data, sym) if id_data else None
        if not gid:
            continue
        expr_data = run_gtex(["get-median-expression", gid], Path(f"/tmp/gtex_circ_expr_{sym}.json"))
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
        blood = by_tissue.get("Whole_Blood", 0)
        print(f"{sym:8s} ({gid:18s}) | Top: {top5[0][0] if top5 else 'N/A'} ({top5[0][1] if top5 else 0} TPM) | Skin={skin} | Blood={blood}")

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
    print(f"\nSaved {len(records)} circadian/mast-cell genes to {OUT_GTEX}")


if __name__ == "__main__":
    main()
