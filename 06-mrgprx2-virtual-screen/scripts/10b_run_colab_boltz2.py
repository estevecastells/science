#!/usr/bin/env python3
"""Step 10b (v0.3) — Colab GPU Runner for Boltz-2 (MIT) Flexible 3D Co-Folding
& Affinity Prediction on Human MRGPRX2 (UniProt Q96LB1).

Features:
- Computes the MMseqs2 MSA ONCE on the co-crystal control `(R)-ZINC-3573` and reuses
  that exact `.a3m` file across all remaining 91 ligands (zero redundant server calls).
- Automatically detects GPU Compute Capability (`cc < 8` e.g. Tesla T4 -> passes `--no_kernels`
  so Boltz-2 runs cleanly without Ampere-only cuequivariance kernels; L4/A100/H100 use fast kernels).
- Runs in checkpointed batches (`boltz2_results.jsonl`), extracting affinity, confidence (`ipTM`,
  `pTM`, `pLDDT`), and flexible 3D ligand-to-Glu164/Asp184 distances directly from mmCIF outputs.
"""

from __future__ import annotations

import json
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

MANIFEST_PATH = Path("/content/boltz2_manifest.json")
OUT_ROOT = Path("/content/boltz_out")
SHARED_MSA = Path("/content/mrgprx2_q96lb1.a3m")
RESULTS_JSONL = Path("/content/boltz2_results.jsonl")
META_JSON = Path("/content/boltz2_runtime_meta.json")
TOP_CIFS_TAR = Path("/content/boltz2_top_cifs.tar.gz")


BOLTZ_VENV = Path("/content/boltz_venv")
BOLTZ_BIN = BOLTZ_VENV / "bin" / "boltz"
BOLTZ_PY = BOLTZ_VENV / "bin" / "python"


def ensure_boltz() -> dict[str, Any]:
    import torch

    assert torch.cuda.is_available(), "CUDA GPU required for Boltz-2!"
    if not BOLTZ_BIN.exists():
        print("[env] Installing Boltz-2 into isolated Python 3.12 venv (boltz requires >=3.10,<3.13)...", flush=True)
        if shutil.which("uv") is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "uv"])
        subprocess.check_call(["uv", "venv", str(BOLTZ_VENV), "--python", "3.12"])
        p = subprocess.Popen(
            ["uv", "pip", "install", "--python", str(BOLTZ_PY), "boltz"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="", flush=True)
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"uv pip install boltz failed with exit code {rc}")

    ver = subprocess.check_output(
        [str(BOLTZ_PY), "-c", "import importlib.metadata; print(importlib.metadata.version('boltz'))"],
        text=True,
    ).strip()
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    meta = {
        "boltz_version": ver,
        "gpu_name": gpu_name,
        "gpu_vram_gib": vram_gib,
        "gpu_compute_capability": f"{cc[0]}.{cc[1]}",
        "use_no_kernels": cc[0] < 8,
        "pytorch_version": torch.__version__,
    }
    META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[boltz] version={ver} | GPU={gpu_name} ({vram_gib} GiB, CC {cc[0]}.{cc[1]}) | no_kernels={meta['use_no_kernels']}", flush=True)
    return meta


def write_complex_yaml(path: Path, seq: str, smiles: str, msa_path: Path | None = None) -> None:
    prot: dict[str, Any] = {"id": "A", "sequence": seq}
    if msa_path is not None:
        prot["msa"] = str(msa_path)
    doc = {
        "version": 1,
        "sequences": [
            {"protein": prot},
            {"ligand": {"id": "B", "smiles": smiles}},
        ],
        "properties": [
            {"affinity": {"binder": "B"}},
        ],
    }
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def parse_mmcif_geometry(cif_path: Path) -> dict[str, Any]:
    """Compute flexible 3D distances from ligand (chain B) to MRGPRX2 Glu164 & Asp184 carboxylate oxygens."""
    glu164_o = []
    asp184_o = []
    lig_heavy = []
    lig_n = []

    cols: list[str] = []
    in_atom_loop = False
    for raw in cif_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line == "loop_":
            cols = []
            in_atom_loop = False
            continue
        if line.startswith("_atom_site."):
            cols.append(line.split(".")[1])
            in_atom_loop = True
            continue
        if in_atom_loop:
            if not line or line.startswith("#") or line.startswith("_") or line.startswith("loop_"):
                in_atom_loop = False
                continue
            parts = line.split()
            if len(parts) < len(cols):
                continue
            rec = dict(zip(cols, parts))
            group = rec.get("group_PDB", "")
            chain = rec.get("auth_asym_id", rec.get("label_asym_id", ""))
            elem = rec.get("type_symbol", "").upper()
            if elem == "H":
                continue
            try:
                xyz = np.array(
                    [float(rec["Cartn_x"]), float(rec["Cartn_y"]), float(rec["Cartn_z"])],
                    dtype=np.float64,
                )
            except Exception:
                continue

            if group == "ATOM" and chain == "A":
                try:
                    seq_id = int(rec.get("auth_seq_id", rec.get("label_seq_id", "-1")))
                except ValueError:
                    continue
                aname = rec.get("label_atom_id", rec.get("auth_atom_id", "")).strip('"')
                if seq_id == 164 and aname in ("OE1", "OE2"):
                    glu164_o.append(xyz)
                elif seq_id == 184 and aname in ("OD1", "OD2"):
                    asp184_o.append(xyz)
            elif chain == "B" or group == "HETATM":
                lig_heavy.append(xyz)
                if elem == "N":
                    lig_n.append(xyz)

    def min_dist(a: list[np.ndarray], b: list[np.ndarray]) -> float | None:
        if not a or not b:
            return None
        A = np.vstack(a)
        B = np.vstack(b)
        d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
        return round(float(d.min()), 3)

    d_any_glu164 = min_dist(lig_heavy, glu164_o)
    d_any_asp184 = min_dist(lig_heavy, asp184_o)
    d_n_glu164 = min_dist(lig_n, glu164_o)
    d_n_asp184 = min_dist(lig_n, asp184_o)
    dyad_any = [d for d in (d_any_glu164, d_any_asp184) if d is not None]
    dyad_n = [d for d in (d_n_glu164, d_n_asp184) if d is not None]
    return {
        "n_lig_heavy": len(lig_heavy),
        "n_lig_nitrogen": len(lig_n),
        "boltz_dist_any_glu164_a": d_any_glu164,
        "boltz_dist_any_asp184_a": d_any_asp184,
        "boltz_dist_any_dyad_a": min(dyad_any) if dyad_any else None,
        "boltz_dist_N_glu164_a": d_n_glu164,
        "boltz_dist_N_asp184_a": d_n_asp184,
        "boltz_dist_N_dyad_a": min(dyad_n) if dyad_n else None,
    }


def collect_prediction(pred_dir: Path, lig: dict[str, Any], wall_s: float) -> dict[str, Any] | None:
    bid = lig["boltz_id"]
    aff_path = pred_dir / f"affinity_{bid}.json"
    conf_path = pred_dir / f"confidence_{bid}_model_0.json"
    cif_path = pred_dir / f"{bid}_model_0.cif"
    if not (aff_path.exists() and conf_path.exists() and cif_path.exists()):
        return None
    aff = json.loads(aff_path.read_text(encoding="utf-8"))
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    geom = parse_mmcif_geometry(cif_path)
    aff_val = float(aff["affinity_pred_value"])
    return {
        "boltz_id": bid,
        "mol_id": lig["mol_id"],
        "pref_name": lig["pref_name"],
        "roles": lig["roles"],
        "smiles": lig["smiles"],
        "exp_target": lig.get("exp_target"),
        "exp_pchembl": lig.get("exp_pchembl"),
        "vina_ens_mean": lig.get("vina_ens_mean"),
        "vina_7s8o": lig.get("vina_7s8o"),
        "vina_7vdh": lig.get("vina_7vdh"),
        "pareto_rank": lig.get("pareto_rank"),
        "affinity_pred_value": round(aff_val, 5),
        "boltz_pic50": round(6.0 - aff_val, 4),
        "affinity_probability_binary": round(float(aff["affinity_probability_binary"]), 5),
        "affinity_pred_value1": round(float(aff.get("affinity_pred_value1", aff_val)), 5),
        "affinity_pred_value2": round(float(aff.get("affinity_pred_value2", aff_val)), 5),
        "confidence_score": round(float(conf.get("confidence_score", 0.0)), 4),
        "ptm": round(float(conf.get("ptm", 0.0)), 4),
        "iptm": round(float(conf.get("iptm", 0.0)), 4),
        "ligand_iptm": round(float(conf.get("ligand_iptm", 0.0)), 4),
        "complex_plddt": round(float(conf.get("complex_plddt", 0.0)), 4),
        "complex_iplddt": round(float(conf.get("complex_iplddt", 0.0)), 4),
        **geom,
        "cif_path": str(cif_path),
        "batch_per_item_s": round(wall_s, 2),
    }


def run_boltz_cmd(
    input_path: Path,
    out_dir: Path,
    use_msa_server: bool,
    no_kernels: bool,
    use_potentials: bool = True,
) -> float:
    import threading

    cmd = [
        str(BOLTZ_BIN),
        "predict",
        str(input_path),
        "--out_dir",
        str(out_dir),
        "--accelerator",
        "gpu",
        "--recycling_steps",
        "3",
        "--diffusion_samples",
        "1",
        "--sampling_steps",
        "50",
        "--sampling_steps_affinity",
        "50",
        "--diffusion_samples_affinity",
        "1",
        "--max_msa_seqs",
        "512",
        "--output_format",
        "mmcif",
        "--num_workers",
        "2",
    ]
    if use_potentials:
        cmd.append("--use_potentials")
    if use_msa_server:
        cmd.append("--use_msa_server")
    if no_kernels:
        cmd.append("--no_kernels")
    print("[cmd]", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    stop_hb = threading.Event()

    def _hb() -> None:
        while not stop_hb.wait(30.0):
            print(f"  [heartbeat] boltz predict running ({time.perf_counter()-t0:.0f}s elapsed)...", flush=True)

    hb_t = threading.Thread(target=_hb, daemon=True)
    hb_t.start()
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="", flush=True)
        rc = p.wait()
    finally:
        stop_hb.set()
    if rc != 0:
        raise RuntimeError(f"boltz predict exited with code {rc}")
    return time.perf_counter() - t0


def get_results_path() -> Path:
    return Path(os.environ.get("BOLTZ_RESULTS_FILE", str(RESULTS_JSONL)))


def load_done_ids(results_path: Path | None = None) -> set[str]:
    rp = results_path or get_results_path()
    done: set[str] = set()
    if rp.exists():
        for line in rp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["boltz_id"])
    return done


def seed_msa_and_first() -> None:
    meta = ensure_boltz()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    seq = manifest["receptor_sequence"]
    first = manifest["ligands"][0]  # lit_zinc3573 co-crystal agonist!
    bid = first["boltz_id"]

    seed_dir = Path("/content/boltz_seed")
    seed_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = seed_dir / f"{bid}.yaml"
    write_complex_yaml(yaml_path, seq, first["smiles"], msa_path=None)

    wall_s = run_boltz_cmd(yaml_path, OUT_ROOT, use_msa_server=True, no_kernels=meta["use_no_kernels"])

    # Locate generated .a3m MSA file (prefer Boltz's cleaned CSV if present, otherwise sanitize NUL bytes from raw .a3m)
    a3m_candidates = sorted(OUT_ROOT.rglob("*.a3m"))
    assert a3m_candidates, f"No .a3m MSA file found under {OUT_ROOT}!"
    clean_a3m = a3m_candidates[0].read_bytes().replace(b"\x00", b"").decode("utf-8", errors="ignore")
    SHARED_MSA.write_text(clean_a3m, encoding="utf-8")
    n_seqs = sum(1 for l in clean_a3m.splitlines() if l.startswith(">"))
    print(f"[msa] Cached sanitized shared MRGPRX2 MSA -> {SHARED_MSA} ({n_seqs} sequences, {SHARED_MSA.stat().st_size/1024:.1f} KB)")

    # Record first prediction
    pred_dirs = list(OUT_ROOT.rglob(f"predictions/{bid}"))
    assert pred_dirs, f"Missing prediction dir for {bid}"
    rec = collect_prediction(pred_dirs[0], first, wall_s)
    assert rec is not None, f"Failed to parse output for {bid}"
    rp = get_results_path()
    done = load_done_ids(rp)
    if bid not in done:
        with rp.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    print(
        f"[seed] {bid}: pIC50={rec['boltz_pic50']:.2f} | P(bind)={rec['affinity_probability_binary']:.3f} "
        f"| ipTM={rec['iptm']:.3f} | N->dyad={rec['boltz_dist_N_dyad_a']} A | {wall_s:.1f}s"
    )


def run_chunk(max_complexes: int = 20) -> dict[str, Any]:
    meta = ensure_boltz()
    assert SHARED_MSA.exists(), "Run seed_msa_and_first() before run_chunk()!"
    # Ensure cached .a3m has no MMseqs2 NUL (\x00) separator bytes that crash boltz parse_a3m
    raw_msa = SHARED_MSA.read_bytes()
    if b"\x00" in raw_msa:
        SHARED_MSA.write_bytes(raw_msa.replace(b"\x00", b""))
        print("[msa] Stripped NUL (\\x00) bytes from cached .a3m MSA", flush=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    seq = manifest["receptor_sequence"]
    ligands = manifest["ligands"]
    id_filter_raw = os.environ.get("BOLTZ_IDS", "").strip()
    if id_filter_raw:
        wanted = {s.strip() for s in id_filter_raw.split(",") if s.strip()}
        ligands = [x for x in ligands if x["boltz_id"] in wanted]
    else:
        s_idx = int(os.environ.get("BOLTZ_SLICE_START", "0"))
        e_idx = int(os.environ.get("BOLTZ_SLICE_END", str(len(ligands))))
        ligands = ligands[s_idx:e_idx]

    rp = get_results_path()
    force_rerun = os.environ.get("BOLTZ_FORCE_RERUN", "0") == "1"
    done = set() if force_rerun else load_done_ids(rp)
    pending = [x for x in ligands if x["boltz_id"] not in done]
    print(f"[boltz-status] ShardTotal={len(ligands)} | Done={len(done)} | Pending={len(pending)} | Chunk={max_complexes}")
    if not pending:
        print("[boltz-status] ALL SHARD COMPLEXES COMPLETE!")
        return {"done": len(done), "pending": 0}

    chunk = pending[:max_complexes]
    tag = os.environ.get("BOLTZ_TAG", "batch")
    batch_name = f"{tag}_{len(done):03d}_{int(time.time()) % 10000}"
    batch_dir = Path(f"/content/boltz_inputs_{batch_name}")
    if batch_dir.exists():
        shutil.rmtree(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)

    for lig in chunk:
        write_complex_yaml(batch_dir / f"{lig['boltz_id']}.yaml", seq, lig["smiles"], msa_path=SHARED_MSA)

    use_pot = os.environ.get("BOLTZ_POTENTIALS", "1") != "0"
    wall_s = run_boltz_cmd(batch_dir, OUT_ROOT, use_msa_server=False, no_kernels=meta["use_no_kernels"], use_potentials=use_pot)
    per_s = wall_s / max(len(chunk), 1)

    res_root = OUT_ROOT / f"boltz_results_{batch_dir.name}" / "predictions"
    added = 0
    with rp.open("a", encoding="utf-8") as fh:
        for lig in chunk:
            rec = collect_prediction(res_root / lig["boltz_id"], lig, per_s)
            if rec is None:
                print(f"  [WARN] Missing prediction output for {lig['boltz_id']} ({lig['pref_name']})")
                continue
            fh.write(json.dumps(rec) + "\n")
            added += 1
            print(
                f"  [ok] {lig['boltz_id']:26s} | {lig['pref_name'][:18]:18s} | "
                f"pIC50={rec['boltz_pic50']:5.2f} P={rec['affinity_probability_binary']:.3f} "
                f"ipTM={rec['iptm']:.3f} dyad={rec['boltz_dist_any_dyad_a']} A"
            )
        fh.flush()
        os.fsync(fh.fileno())

    total_done = len(done) + added
    print(f"[boltz-chunk] Added {added}/{len(chunk)} in {wall_s:.1f}s ({per_s:.1f}s/complex) | Done={total_done}/{len(ligands)}")
    return {"done": total_done, "pending": len(ligands) - total_done}


def run_cifs_only() -> None:
    """Generate structure-only flexible 3D mmCIFs (skipping affinity head) for requested BOLTZ_IDS and pack into a tar.gz."""
    meta = ensure_boltz()
    assert SHARED_MSA.exists(), "Missing shared MSA!"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    seq = manifest["receptor_sequence"]
    wanted = {s.strip() for s in os.environ.get("BOLTZ_IDS", "").split(",") if s.strip()}
    ligs = [x for x in manifest["ligands"] if x["boltz_id"] in wanted]
    assert ligs, f"No ligands matched BOLTZ_IDS={wanted}"
    tag = os.environ.get("BOLTZ_TAG", "cifs")
    batch_dir = Path(f"/content/boltz_inputs_{tag}_{int(time.time()) % 10000}")
    batch_dir.mkdir(parents=True, exist_ok=True)
    for lig in ligs:
        doc = {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": seq, "msa": str(SHARED_MSA)}},
                {"ligand": {"id": "B", "smiles": lig["smiles"]}},
            ],
        }
        (batch_dir / f"{lig['boltz_id']}.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    use_pot = os.environ.get("BOLTZ_POTENTIALS", "1") != "0"
    wall_s = run_boltz_cmd(batch_dir, OUT_ROOT, use_msa_server=False, no_kernels=meta["use_no_kernels"], use_potentials=use_pot)
    tar_out = Path(os.environ.get("BOLTZ_TAR_OUT", f"/content/boltz2_{tag}_cifs.tar.gz"))
    res_root = OUT_ROOT / f"boltz_results_{batch_dir.name}" / "predictions"
    added = 0
    with tarfile.open(tar_out, "w:gz") as tf:
        for lig in ligs:
            cif_p = res_root / lig["boltz_id"] / f"{lig['boltz_id']}_model_0.cif"
            if cif_p.exists():
                tf.add(cif_p, arcname=cif_p.name)
                added += 1
    print(f"[cifs] Generated & packed {added}/{len(ligs)} flexible 3D mmCIFs in {wall_s:.1f}s -> {tar_out} ({tar_out.stat().st_size/1024:.1f} KB)")


def pack_top_cifs() -> None:
    """Tarball all available flexible 3D mmCIF files under OUT_ROOT matching Pareto/lit/control/top actives."""
    tar_out = Path(os.environ.get("BOLTZ_TAR_OUT", str(TOP_CIFS_TAR)))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    priority_ids = {
        x["boltz_id"]
        for x in manifest["ligands"]
        if set(x.get("roles", [])) & {"pareto_candidate", "cocrystal_agonist", "literature_antagonist"}
    }
    if RESULTS_JSONL.exists():
        recs = [json.loads(l) for l in RESULTS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
        exp_actives = sorted([r for r in recs if r.get("exp_target") == 1], key=lambda r: r["boltz_pic50"], reverse=True)
        priority_ids |= {r["boltz_id"] for r in exp_actives[:10]}

    found: dict[str, Path] = {}
    for p in sorted(OUT_ROOT.rglob("*_model_0.cif")):
        bid = p.name.replace("_model_0.cif", "")
        if bid in priority_ids:
            found[bid] = p

    with tarfile.open(tar_out, "w:gz") as tf:
        for bid, p in sorted(found.items()):
            tf.add(p, arcname=f"{bid}_model_0.cif")
    print(f"[pack] Wrote {tar_out} with {len(found)} flexible 3D mmCIFs ({tar_out.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    mode = os.environ.get("BOLTZ_MODE", "chunk")
    if mode == "seed":
        seed_msa_and_first()
    elif mode == "pack":
        pack_top_cifs()
    elif mode == "cifs":
        run_cifs_only()
    else:
        run_chunk(max_complexes=int(os.environ.get("BOLTZ_MAX", "20")))
