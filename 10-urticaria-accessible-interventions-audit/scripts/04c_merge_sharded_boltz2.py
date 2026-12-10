#!/usr/bin/env python3
"""
Helper: Merge sharded Colab GPU Boltz-2 outputs (`*.jsonl` + `*.tar.gz`) into canonical
`data/processed/boltz2_accessible_results.jsonl` and `data/structures/boltz2_accessible_cifs.tar.gz`,
deduplicating by `job_id` and verifying exact 84/84 manifest coverage.
"""
from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
STRUCT = ROOT / "data" / "structures"
SHARDS = STRUCT / "shards"


def main() -> None:
    manifest = json.loads((PROC / "boltz2_accessible_manifest.json").read_text(encoding="utf-8"))
    expected_ids = [j["job_id"] for j in manifest["jobs"]]

    by_id: dict[str, dict] = {}
    for jp in sorted(SHARDS.glob("*.jsonl")):
        for line in jp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                by_id[rec["job_id"]] = rec

    cifs: dict[str, bytes] = {}
    for tp in sorted(SHARDS.glob("*.tar.gz")):
        with tarfile.open(tp, "r:gz") as tf:
            for member in tf.getmembers():
                if member.name.endswith(".cif"):
                    f = tf.extractfile(member)
                    if f is not None:
                        cifs[Path(member.name).stem] = f.read()

    missing_res = [jid for jid in expected_ids if jid not in by_id]
    missing_cif = [jid for jid in expected_ids if jid not in cifs]
    print(f"[merge] Found {len(by_id)}/{len(expected_ids)} JSONL results and {len(cifs)}/{len(expected_ids)} CIFs")
    if missing_res:
        print(f"  MISSING results ({len(missing_res)}): {missing_res[:10]}")
    if missing_cif:
        print(f"  MISSING CIFs ({len(missing_cif)}): {missing_cif[:10]}")
    if missing_res or missing_cif:
        sys.exit(1)

    out_jsonl = PROC / "boltz2_accessible_results.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for jid in expected_ids:
            f.write(json.dumps(by_id[jid], allow_nan=False) + "\n")

    out_tar = STRUCT / "boltz2_accessible_cifs.tar.gz"
    tmp_dir = SHARDS / "_merged_cifs"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for jid in expected_ids:
            p = tmp_dir / f"{jid}.cif"
            p.write_bytes(cifs[jid])
            tf.add(p, arcname=f"{jid}.cif")
    print(f"[merge OK] Wrote {out_jsonl} ({len(expected_ids)} lines) & {out_tar} ({out_tar.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
