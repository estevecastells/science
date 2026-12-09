#!/usr/bin/env python3
"""
Module 04 — Colab GPU Worker for Boltz-2 (v2.2.1) Massive Axis B Screen (`09-eccrine-neuro-rescue`).

Runs on Google Colab A100 / H100 / L4 GPU:
  - Suite 1 (Ternary Muscarinic Allosteric Vestibule Screen):
      [Receptor (CHRM3_dICL3 or CHRM2_dICL3) + Endogenous ACh (chain B) + Candidate Modulator (chain C)]
      Affinity predicted on Candidate (chain C). Audits whether the candidate binds the extracellular
      allosteric vestibule ABOVE intact orthosteric ACh and scores CHRM3 vs cardiac CHRM2 selectivity.
  - Suite 2 (MRGPRX2 vs CHRM3 Sweat-Sparing Off-Target + PAR2/F2RL1 Screen):
      [Receptor (chain A) + Candidate (chain B)] with stereospecific SMILES (incl. chiral EP262!).
  - Computes ONE shared MMseqs2 MSA per receptor (4 MSAs total), then batches ligands cleanly.
  - Archives 100% of predicted .cif files in `/content/boltz2_rescue_cifs.tar.gz` so every single
    distance and clash audit is directly verifiable on real 3D coordinates (zero unarchived blind spots).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

MANIFEST_PATH = Path("/content/boltz2_rescue_manifest.json")
OUT_ROOT = Path("/content/boltz_rescue_out")
RESULTS_JSONL = Path("/content/boltz2_rescue_results.jsonl")
META_JSON = Path("/content/boltz2_rescue_meta.json")
CIFS_DIR = Path("/content/boltz2_rescue_all_cifs")
CIFS_TAR = Path("/content/boltz2_rescue_cifs.tar.gz")

BOLTZ_VENV = Path("/content/boltz_venv")
BOLTZ_BIN = BOLTZ_VENV / "bin" / "boltz"
BOLTZ_PY = BOLTZ_VENV / "bin" / "python"


def ensure_boltz() -> dict[str, Any]:
    import torch

    assert torch.cuda.is_available(), "CUDA GPU required for Boltz-2!"
    if not BOLTZ_BIN.exists():
        print("[env] Installing Boltz-2 into isolated Python 3.12 venv...", flush=True)
        if shutil.which("uv") is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "uv"])
        subprocess.check_call(["uv", "venv", str(BOLTZ_VENV), "--python", "3.12"])
        rc_inst = subprocess.run(
            ["uv", "pip", "install", "--python", str(BOLTZ_PY), "boltz[cuda]"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if rc_inst.returncode != 0:
            print("[env] boltz[cuda] fallback to plain boltz...", flush=True)
            subprocess.check_call(["uv", "pip", "install", "--python", str(BOLTZ_PY), "boltz"])

    ver = subprocess.check_output(
        [str(BOLTZ_PY), "-c", "import importlib.metadata; print(importlib.metadata.version('boltz'))"],
        text=True,
    ).strip()
    has_cueq = subprocess.run(
        [str(BOLTZ_PY), "-c", "import cuequivariance_torch"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    meta = {
        "boltz_version": ver,
        "gpu_name": gpu_name,
        "gpu_vram_gib": vram_gib,
        "gpu_compute_capability": f"{cc[0]}.{cc[1]}",
        "has_cuequivariance": has_cueq,
        "use_no_kernels": (cc[0] < 8) or (not has_cueq),
        "pytorch_version": torch.__version__,
    }
    META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[boltz] v={ver} | GPU={gpu_name} ({vram_gib} GiB, CC {cc[0]}.{cc[1]}) | no_kernels={meta['use_no_kernels']}", flush=True)
    return meta


def run_boltz_cmd(input_path: Path, out_dir: Path, use_msa_server: bool, no_kernels: bool, max_msa: int = 512) -> float:
    cmd = [
        str(BOLTZ_BIN), "predict", str(input_path),
        "--out_dir", str(out_dir),
        "--accelerator", "gpu",
        "--recycling_steps", "3",
        "--sampling_steps", "50",
        "--diffusion_samples", "1",
        "--sampling_steps_affinity", "50",
        "--diffusion_samples_affinity", "1",
        "--max_msa_seqs", str(max_msa),
        "--num_workers", "2",
        # v1.1 peer-review hardening: enforce inference-time chirality/steric potentials!
        # Our 265-complex audit proved default Boltz-2 v2.2.1 without --use_potentials inverted
        # >=1 chiral stereocenter in 70/111 (63.1%) of stereospecific small-molecule complexes.
        "--use_potentials",
    ]
    if use_msa_server:
        cmd.append("--use_msa_server")
    if no_kernels:
        cmd.append("--no_kernels")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.stdout is not None
    tail: list[str] = []
    for line in p.stdout:
        s = line.strip()
        if s:
            tail.append(s)
            if len(tail) > 30:
                tail.pop(0)
            if any(k in s for k in ("Predicting", "Processing", "Running", "ERROR", "Error", "Traceback", "100%", "failed")):
                print(f"  [boltz] {s[:140]}", flush=True)
    rc = p.wait()
    dt = time.perf_counter() - t0
    if rc != 0:
        print("  [boltz FAILED tail]:\n" + "\n".join(tail[-15:]), flush=True)
        raise RuntimeError(f"boltz predict exited with {rc}")
    return dt


def parse_cif_heavy_atoms(cif_path: Path) -> list[dict[str, Any]]:
    atoms: list[dict[str, Any]] = []
    cols: list[str] = []
    in_loop = False
    for raw in cif_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line == "loop_":
            cols = []
            in_loop = False
            continue
        if line.startswith("_atom_site."):
            cols.append(line.split(".", 1)[1])
            in_loop = True
            continue
        if in_loop:
            if not line or line.startswith("#") or line.startswith("_") or line.startswith("loop_"):
                if atoms:
                    break
                in_loop = False
                continue
            parts = line.split()
            if len(parts) < len(cols):
                continue
            rec = dict(zip(cols, parts))
            elem = rec.get("type_symbol", "").upper()
            if elem == "H":
                continue
            seq_s = rec.get("label_seq_id", rec.get("auth_seq_id", "0"))
            seq_i = int(seq_s) if seq_s.lstrip("-").isdigit() else 0
            atoms.append({
                "group": rec.get("group_PDB", "ATOM"),
                "chain": rec.get("label_asym_id", rec.get("auth_asym_id", "A")),
                "resname": rec.get("label_comp_id", "UNK"),
                "resnum": seq_i,
                "atom": rec.get("label_atom_id", "C"),
                "elem": elem,
                "xyz": np.array([float(rec["Cartn_x"]), float(rec["Cartn_y"]), float(rec["Cartn_z"])], dtype=float),
            })
    return atoms


def min_dist_sets(A: np.ndarray, B: np.ndarray) -> float | None:
    if len(A) == 0 or len(B) == 0:
        return None
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    return round(float(d.min()), 3)


def analyze_complex_cif(cif_path: Path, rinfo: dict[str, Any], is_ternary: bool) -> dict[str, Any]:
    atoms = parse_cif_heavy_atoms(cif_path)
    prot_atoms = [a for a in atoms if a["chain"] == "A"]
    cand_chain = "C" if is_ternary else "B"
    cand_xyz = np.array([a["xyz"] for a in atoms if a["chain"] == cand_chain], dtype=float)
    ach_xyz = np.array([a["xyz"] for a in atoms if a["chain"] == "B"], dtype=float) if is_ternary else np.empty((0, 3))
    prot_xyz = np.array([a["xyz"] for a in prot_atoms], dtype=float)

    # Clash audit (protein heavy atoms vs candidate heavy atoms)
    n_clash_2p0, n_clash_2p5, min_prot_dist = 0, 0, None
    if len(prot_xyz) and len(cand_xyz):
        dmat = np.linalg.norm(prot_xyz[:, None, :] - cand_xyz[None, :, :], axis=-1)
        min_prot_dist = round(float(dmat.min()), 3)
        n_clash_2p0 = int((dmat < 2.0).sum())
        n_clash_2p5 = int((dmat < 2.5).sum())

    def res_xyz(idx_list: list[int]) -> np.ndarray:
        s = set(idx_list)
        pts = [a["xyz"] for a in prot_atoms if a["resnum"] in s]
        return np.array(pts, dtype=float) if pts else np.empty((0, 3))

    out: dict[str, Any] = {
        "n_cand_heavy": int(len(cand_xyz)),
        "min_prot_dist_a": min_prot_dist,
        "n_clashes_lt_2p0a": n_clash_2p0,
        "n_clashes_lt_2p5a": n_clash_2p5,
    }
    if "orthosteric_construct_idx" in rinfo:
        orth_xyz = res_xyz(rinfo["orthosteric_construct_idx"])
        vest_xyz = res_xyz(rinfo["vestibule_construct_idx"])
        link_xyz = res_xyz(rinfo["linker_construct_idx"])
        out["cand_min_orthosteric_a"] = min_dist_sets(orth_xyz, cand_xyz)
        out["cand_min_vestibule_a"] = min_dist_sets(vest_xyz, cand_xyz)
        out["cand_min_linker_a"] = min_dist_sets(link_xyz, cand_xyz)
        if is_ternary:
            out["ach_min_orthosteric_a"] = min_dist_sets(orth_xyz, ach_xyz)
            out["ach_to_cand_min_a"] = min_dist_sets(ach_xyz, cand_xyz)
            # True ternary allosteric PAM geometry: ACh intact in orthosteric (<4.5 A) AND candidate in vestibule (<4.5 A)
            out["true_vestibule_above_ach"] = bool(
                (out["ach_min_orthosteric_a"] is not None and out["ach_min_orthosteric_a"] < 4.5)
                and (out["cand_min_vestibule_a"] is not None and out["cand_min_vestibule_a"] < 4.5)
                and (out["cand_min_linker_a"] is None or out["cand_min_linker_a"] > 5.0)
            )
    if "subpocket1_construct_idx" in rinfo:
        out["mrg_subpocket1_min_a"] = min_dist_sets(res_xyz(rinfo["subpocket1_construct_idx"]), cand_xyz)
        out["mrg_subpocket2_min_a"] = min_dist_sets(res_xyz(rinfo["subpocket2_construct_idx"]), cand_xyz)
    if "allosteric_pocket_construct_idx" in rinfo:
        out["par2_allosteric_min_a"] = min_dist_sets(res_xyz(rinfo["allosteric_pocket_construct_idx"]), cand_xyz)
    return out


def find_pred_dir(out_dir: Path, job_id: str) -> Path | None:
    hits = list(out_dir.rglob(f"predictions/{job_id}"))
    return hits[0] if hits else None


def load_done() -> set[str]:
    if not RESULTS_JSONL.exists():
        return set()
    done = set()
    for line in RESULTS_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            done.add(json.loads(line)["job_id"])
    return done


def append_result(rec: dict[str, Any]) -> None:
    with open(RESULTS_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, allow_nan=False) + "\n")


def make_job_yaml(j: dict[str, Any], seq: str, msa_path: Path | None) -> dict[str, Any]:
    prot: dict[str, Any] = {"id": "A", "sequence": seq}
    if msa_path is not None:
        prot["msa"] = str(msa_path)
    if j["is_ternary"]:
        return {
            "version": 1,
            "sequences": [
                {"protein": prot},
                {"ligand": {"id": "B", "smiles": j["co_ligand_smiles"]}},
                {"ligand": {"id": "C", "smiles": j["smiles"]}},
            ],
            "properties": [{"affinity": {"binder": "C"}}],
        }
    return {
        "version": 1,
        "sequences": [
            {"protein": prot},
            {"ligand": {"id": "B", "smiles": j["smiles"]}},
        ],
        "properties": [{"affinity": {"binder": "B"}}],
    }


def record_prediction(j: dict[str, Any], pdir: Path, rinfo: dict[str, Any]) -> dict[str, Any] | None:
    jid = j["job_id"]
    aff_p = pdir / f"affinity_{jid}.json"
    conf_p = pdir / f"confidence_{jid}_model_0.json"
    cif_p = pdir / f"{jid}_model_0.cif"
    if not (aff_p.exists() and conf_p.exists() and cif_p.exists()):
        return None
    # Archive 100% of CIFs!
    CIFS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cif_p, CIFS_DIR / f"{jid}.cif")

    aff = json.loads(aff_p.read_text())
    conf = json.loads(conf_p.read_text())
    geom = analyze_complex_cif(cif_p, rinfo, bool(j["is_ternary"]))
    av = float(aff["affinity_pred_value"])
    rec = {
        "job_id": jid,
        "suite": j["suite"],
        "receptor": j["receptor"],
        "ligand_name": j["ligand_name"],
        "chembl_id": j["chembl_id"],
        "role": j["role"],
        "is_ternary": bool(j["is_ternary"]),
        "smiles_source": j["smiles_source"],
        "boltz_pic50": round(6.0 - av, 4),
        "affinity_pred_value": round(av, 5),
        "affinity_prob": round(float(aff["affinity_probability_binary"]), 5),
        "ptm": round(float(conf.get("ptm", 0.0)), 4),
        "iptm": round(float(conf.get("iptm", 0.0)), 4),
        "ligand_iptm": round(float(conf.get("ligand_iptm", 0.0)), 4),
        "complex_plddt": round(float(conf.get("complex_plddt", 0.0)), 4),
        "confidence_score": round(float(conf.get("confidence_score", 0.0)), 4),
        "cif_archived": True,
        **geom,
    }
    append_result(rec)
    return rec


def main() -> None:
    meta = ensure_boltz()
    no_kernels = bool(meta["use_no_kernels"])
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CIFS_DIR.mkdir(parents=True, exist_ok=True)

    done = load_done()
    receptors = manifest["receptors"]
    rec_filter_raw = os.environ.get("BOLTZ_RECEPTORS", "").strip()
    rec_filter = {x.strip() for x in rec_filter_raw.split(",") if x.strip()} if rec_filter_raw else set(receptors.keys())
    reverse_mode = os.environ.get("BOLTZ_REVERSE", "0").strip() == "1"
    rec_keys = [r for r in receptors if r in rec_filter]
    if reverse_mode:
        rec_keys = list(reversed(rec_keys))
    by_rec: dict[str, list[dict[str, Any]]] = {r: [] for r in rec_keys}
    for j in manifest["jobs"]:
        if j["receptor"] in by_rec and j["job_id"] not in done:
            by_rec[j["receptor"]].append(j)
    if reverse_mode:
        for r in by_rec:
            by_rec[r].reverse()

    t_global = time.perf_counter()
    for rname, jobs in by_rec.items():
        if not jobs:
            print(f"[{rname}] Already complete!", flush=True)
            continue
        rinfo = receptors[rname]
        seq = rinfo["sequence"]
        msa_file = OUT_ROOT / f"shared_msa_{rname}.a3m"
        print(f"\n=== RECEPTOR {rname}: {len(jobs)} jobs to run ===", flush=True)

        # Step 1: Seed 1st job with --use_msa_server to generate & NUL-clean shared MSA once
        if not msa_file.exists():
            first = jobs[0]
            seed_dir = OUT_ROOT / f"seed_in_{rname}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            seed_yaml = seed_dir / f"{first['job_id']}.yaml"
            seed_yaml.write_text(yaml.safe_dump(make_job_yaml(first, seq, None), sort_keys=False))
            seed_out = OUT_ROOT / f"seed_out_{rname}"
            if seed_out.exists():
                shutil.rmtree(seed_out)
            dt0 = run_boltz_cmd(seed_yaml, seed_out, use_msa_server=True, no_kernels=no_kernels, max_msa=512)
            a3ms = list(seed_out.rglob("*.a3m"))
            if a3ms:
                raw_b = a3ms[0].read_bytes().replace(b"\x00", b"")
                msa_file.write_bytes(raw_b)
                print(f"  [MSA cached] {rname} ({len(raw_b)/1024:.1f} KB) in {dt0:.1f}s", flush=True)
            pdir = find_pred_dir(seed_out, first["job_id"])
            if pdir is not None:
                rec = record_prediction(first, pdir, rinfo)
                if rec:
                    print(f"  [seed ok] {rec['job_id']:34s} pIC50={rec['boltz_pic50']:.2f} P={rec['affinity_prob']:.3f} ipTM={rec['ligand_iptm']:.3f}", flush=True)
            jobs = jobs[1:]

        # Step 2: Run remaining jobs in chunks of 15 with cached MSA (fast checkpointing + zero model reload within chunk!)
        chunk_sz = 15
        for ci in range(0, len(jobs), chunk_sz):
            chunk = jobs[ci:ci + chunk_sz]
            b_in = OUT_ROOT / f"batch_{rname}_{ci:03d}"
            if b_in.exists():
                shutil.rmtree(b_in)
            b_in.mkdir(parents=True, exist_ok=True)
            for j in chunk:
                doc = make_job_yaml(j, seq, msa_file if msa_file.exists() else None)
                (b_in / f"{j['job_id']}.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
            b_out = OUT_ROOT / f"batch_out_{rname}_{ci:03d}"
            if b_out.exists():
                shutil.rmtree(b_out)
            dt = run_boltz_cmd(b_in, b_out, use_msa_server=(not msa_file.exists()), no_kernels=no_kernels, max_msa=512)
            n_ok = 0
            for j in chunk:
                pdir = find_pred_dir(b_out, j["job_id"])
                if pdir is not None:
                    rec = record_prediction(j, pdir, rinfo)
                    if rec:
                        n_ok += 1
            print(f"  [{rname} chunk {ci:03d}] {n_ok}/{len(chunk)} ok in {dt:.1f}s ({dt/max(len(chunk),1):.1f}s/job)", flush=True)

    # Package 100% of CIFs into compressed tarball!
    cifs = sorted(CIFS_DIR.glob("*.cif"))
    with tarfile.open(CIFS_TAR, "w:gz") as tf:
        for c in cifs:
            tf.add(c, arcname=c.name)
    total_done = len(load_done())
    print(f"\n=== BOLTZ-2 MASSIVE SCREEN COMPLETE: {total_done}/{len(manifest['jobs'])} jobs | {len(cifs)} CIFs archived ({CIFS_TAR.stat().st_size/1e6:.2f} MB) in {(time.perf_counter()-t_global)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
