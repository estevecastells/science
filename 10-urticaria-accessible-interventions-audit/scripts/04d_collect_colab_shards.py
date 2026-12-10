#!/usr/bin/env python3
"""
Helper: Wait for the two parallel Colab L4 Boltz-2 GPU shards (`paper4_boltz` = MRGPRX2 + CHRM3_dICL3 [55],
`paper4_l4b` = HRH1_dICL3 + TRPM8_TM [29]), download all 84 verified `.cif`s and `.jsonl` records the
instant each shard reaches its target count, immediately stop each GPU (`colab stop`), merge into the
canonical 84-complex dataset + tarball, and execute Module 04b 3D stereochemistry + ChEMBL audit.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
STRUCT = ROOT / "data" / "structures"
SHARDS = STRUCT / "shards"
SHARDS.mkdir(parents=True, exist_ok=True)

COLAB_BIN = Path(sys.executable).parent / "colab"


def colab_ls(session: str, remote_path: str) -> list[str]:
    res = subprocess.run(
        [str(COLAB_BIN), "ls", "-s", session, remote_path],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        return []
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def colab_download(session: str, remote_path: str, local_path: Path) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [str(COLAB_BIN), "download", "-s", session, remote_path, str(local_path)],
        capture_output=True, text=True, check=False,
    )
    return res.returncode == 0 and local_path.exists()


def colab_stop(session: str) -> None:
    subprocess.run([str(COLAB_BIN), "stop", "-s", session], check=False)


def main() -> None:
    manifest = json.loads((PROC / "boltz2_accessible_manifest.json").read_text(encoding="utf-8"))
    exp_l4a = {j["job_id"] for j in manifest["jobs"] if j["receptor"] in ("MRGPRX2", "CHRM3_dICL3", "HRH1_dICL3")}
    exp_l4b = {j["job_id"] for j in manifest["jobs"] if j["receptor"] == "TRPM8_TM"}
    assert len(exp_l4a) == 72 and len(exp_l4b) == 12

    l4a_done = False
    l4b_done = False
    cifs_dir = SHARDS / "all_cifs"
    cifs_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    while not (l4a_done and l4b_done):
        if not l4b_done:
            files_b = colab_ls("paper4_l4b", "/content/boltz2_accessible_all_cifs")
            got_b = {Path(f).stem for f in files_b if f.endswith(".cif")}
            root_b = colab_ls("paper4_l4b", "/content")
            has_tar_b = "boltz2_accessible_cifs.tar.gz" in root_b
            print(f"[{(time.time()-t0)/60:4.1f}m] paper4_l4b (TRPM8): {len(got_b & exp_l4b)}/12 CIFs | tar={has_tar_b}", flush=True)
            if exp_l4b.issubset(got_b) and has_tar_b:
                print("[collect] paper4_l4b COMPLETE! Downloading JSONL + tarball and stopping L4b...", flush=True)
                assert colab_download("paper4_l4b", "/content/boltz2_accessible_results.jsonl", SHARDS / "l4b.jsonl")
                assert colab_download("paper4_l4b", "/content/boltz2_accessible_cifs.tar.gz", SHARDS / "l4b_cifs.tar.gz")
                colab_download("paper4_l4b", "/content/boltz2_accessible_meta.json", PROC / "boltz2_accessible_meta_l4b.json")
                with tarfile.open(SHARDS / "l4b_cifs.tar.gz", "r:gz") as tf:
                    for m in tf.getmembers():
                        if m.name.endswith(".cif"):
                            f = tf.extractfile(m)
                            if f is not None:
                                (cifs_dir / Path(m.name).name).write_bytes(f.read())
                colab_stop("paper4_l4b")
                l4b_done = True
                print("[collect] paper4_l4b downloaded & STOPPED!", flush=True)

        if not l4a_done:
            files_a = colab_ls("paper4_boltz", "/content/boltz2_accessible_all_cifs")
            got_a = {Path(f).stem for f in files_a if f.endswith(".cif")}
            print(f"[{(time.time()-t0)/60:4.1f}m] paper4_boltz (MRG+M3+H1): {len(got_a & exp_l4a)}/72 CIFs", flush=True)
            if exp_l4a.issubset(got_a):
                print("[collect] paper4_boltz reached 72/72 (MRGPRX2+CHRM3+HRH1)! Downloading JSONL + 72 CIFs...", flush=True)
                assert colab_download("paper4_boltz", "/content/boltz2_accessible_results.jsonl", SHARDS / "l4a.jsonl")
                colab_download("paper4_boltz", "/content/boltz2_accessible_meta.json", PROC / "boltz2_accessible_meta.json")
                for idx, jid in enumerate(sorted(exp_l4a), 1):
                    ok = colab_download("paper4_boltz", f"/content/boltz2_accessible_all_cifs/{jid}.cif", cifs_dir / f"{jid}.cif")
                    if not ok:
                        raise RuntimeError(f"Failed downloading {jid}.cif from paper4_boltz")
                    if idx % 15 == 0 or idx == len(exp_l4a):
                        print(f"  downloaded {idx}/{len(exp_l4a)} CIFs from paper4_boltz", flush=True)
                colab_stop("paper4_boltz")
                l4a_done = True
                print("[collect] paper4_boltz downloaded & STOPPED!", flush=True)

        if not (l4a_done and l4b_done):
            time.sleep(60)

    # Safety stop all
    subprocess.run([str(COLAB_BIN), "stop", "--all"], check=False)

    # Merge into canonical 84-complex JSONL + 84-CIF tarball
    expected_ids = [j["job_id"] for j in manifest["jobs"]]
    by_id: dict[str, dict] = {}
    for jp in (SHARDS / "l4a.jsonl", SHARDS / "l4b.jsonl"):
        for line in jp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                by_id[rec["job_id"]] = rec
    missing_res = [j for j in expected_ids if j not in by_id]
    missing_cif = [j for j in expected_ids if not (cifs_dir / f"{j}.cif").exists()]
    assert not missing_res, f"Missing JSONL results: {missing_res}"
    assert not missing_cif, f"Missing CIFs: {missing_cif}"

    out_jsonl = PROC / "boltz2_accessible_results.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for jid in expected_ids:
            f.write(json.dumps(by_id[jid], allow_nan=False) + "\n")

    out_tar = STRUCT / "boltz2_accessible_cifs.tar.gz"
    with tarfile.open(out_tar, "w:gz") as tf:
        for jid in expected_ids:
            p = cifs_dir / f"{jid}.cif"
            tf.add(p, arcname=f"{jid}.cif")

    print(f"[collect COMPLETE] Merged 84/84 results -> {out_jsonl} & {out_tar} ({out_tar.stat().st_size/1e6:.2f} MB)", flush=True)
    # Run Module 04b 3D stereochemistry & ChEMBL calibration audit!
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "04b_audit_boltz2_3d_stereochemistry.py")])


if __name__ == "__main__":
    main()
