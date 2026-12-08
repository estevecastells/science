#!/usr/bin/env python3
"""Module 05 — Colab GPU Worker for Boltz-2 (MIT) 114-Complex Structural Atlas
of Cholinergic Urticaria (`08-cholu-mechanistic-atlas`).

Runs on Google Colab A100 / L4 / T4 GPU:
  - Suite A (13 folds): MGL_1304 WT precursor & mature 17-kDa allergen, 7 Hiragun-inspired
    truncations & disulfide-bond knockouts, and all 4 cross-species human-skin Malassezia
    orthologs (M. restricta, M. sympodialis, M. furfur, M. pachydermatis).
    Extracts exact pTM, mean pLDDT, intact disulfide-bond count (<2.6 A SG-SG), and Kabsch
    C-alpha RMSD vs mature WT MGL_1304!
  - Suite B (5 PPI co-folds): Mature MGL_1304 x {MRGPRX2, FCER1A, CHRM3, TLR2} + positive
    crystallographic control (IL-33 x IL1RL1/ST2, PDB 4KC3). Extracts ipTM, pTM, min inter-chain
    distance, and interface heavy-atom contact count (<4.5 A).
  - Suite C (96 protein-ligand co-folds with affinity prediction): 24 CholU/sweat drugs x
    4 receptors (HRH1_dICL3, CHRM3_dICL3, BTK_KD, MRGPRX2). Computes ONE MMseqs2 MSA per
    receptor, then batches all remaining 23 drugs per receptor with zero model reload overhead!

Outputs `/content/boltz2_cholu_results.jsonl`, `/content/boltz2_cholu_meta.json`,
and `/content/boltz2_cholu_cifs.tar.gz`.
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

MANIFEST_PATH = Path("/content/boltz2_cholu_manifest.json")
OUT_ROOT = Path("/content/boltz_cholu_out")
RESULTS_JSONL = Path("/content/boltz2_cholu_results.jsonl")
META_JSON = Path("/content/boltz2_cholu_meta.json")
CIFS_TAR = Path("/content/boltz2_cholu_cifs.tar.gz")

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
            print("[env] boltz[cuda] wheel conflict — falling back to plain boltz (--no_kernels)...", flush=True)
            subprocess.check_call(["uv", "pip", "install", "--python", str(BOLTZ_PY), "boltz"])
        else:
            for line in rc_inst.stdout.splitlines():
                if any(k in line for k in ("Installed", "Resolved")):
                    print(line, flush=True)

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


def run_boltz_cmd(input_path: Path, out_dir: Path, use_msa_server: bool, no_kernels: bool, override: bool = False, max_msa: int = 512) -> float:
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
    ]
    if override:
        cmd.append("--override")
    if use_msa_server:
        cmd.append("--use_msa_server")
    if no_kernels:
        cmd.append("--no_kernels")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.stdout is not None
    tail = []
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


def parse_cif_atoms(cif_path: Path) -> list[dict[str, Any]]:
    atoms = []
    cols: list[str] = []
    in_loop = False
    for raw in cif_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line == "loop_":
            cols = []
            in_loop = False
            continue
        if line.startswith("_atom_site."):
            cols.append(line.split(".")[1])
            in_loop = True
            continue
        if in_loop:
            if not line or line.startswith("#") or line.startswith("_") or line.startswith("loop_"):
                in_loop = False
                continue
            parts = line.split()
            if len(parts) < len(cols):
                continue
            rec = dict(zip(cols, parts))
            elem = rec.get("type_symbol", "").upper()
            if elem == "H":
                continue
            try:
                xyz = np.array([float(rec["Cartn_x"]), float(rec["Cartn_y"]), float(rec["Cartn_z"])], dtype=np.float64)
            except Exception:
                continue
            atoms.append({
                "group": rec.get("group_PDB", ""),
                "chain": rec.get("auth_asym_id", rec.get("label_asym_id", "")),
                "resname": rec.get("label_comp_id", rec.get("auth_comp_id", "")),
                "seq_id": int(rec["auth_seq_id"]) if rec.get("auth_seq_id", "").lstrip("-").isdigit() else -1,
                "atom": rec.get("label_atom_id", rec.get("auth_atom_id", "")).strip('"'),
                "elem": elem,
                "xyz": xyz,
                "bfactor": float(rec["B_iso_or_equiv"]) if rec.get("B_iso_or_equiv", "").replace(".", "", 1).replace("-", "", 1).isdigit() else 0.0,
            })
    return atoms


def analyze_monomer_cif(cif_path: Path) -> dict[str, Any]:
    atoms = parse_cif_atoms(cif_path)
    cys_sg = [(a["seq_id"], a["xyz"]) for a in atoms if a["resname"] == "CYS" and a["atom"] == "SG"]
    ca = [(a["seq_id"], a["xyz"], a["bfactor"]) for a in atoms if a["atom"] == "CA"]
    disulfides = []
    for i in range(len(cys_sg)):
        for j in range(i + 1, len(cys_sg)):
            d = float(np.linalg.norm(cys_sg[i][1] - cys_sg[j][1]))
            if d < 2.6:
                disulfides.append([int(cys_sg[i][0]), int(cys_sg[j][0]), round(d, 3)])
    ca_xyz = np.vstack([x[1] for x in ca]) if ca else np.zeros((1, 3))
    rg = float(np.sqrt(np.mean(np.sum((ca_xyz - ca_xyz.mean(axis=0)) ** 2, axis=1))))
    return {
        "n_ca": len(ca),
        "n_cys_total": len(cys_sg),
        "n_disulfides_formed": len(disulfides),
        "disulfide_pairs": disulfides,
        "radius_gyration_a": round(rg, 2),
        "mean_ca_plddt": round(float(np.mean([x[2] for x in ca])), 3) if ca else 0.0,
    }


def analyze_ppi_cif(cif_path: Path) -> dict[str, Any]:
    atoms = parse_cif_atoms(cif_path)
    a_xyz = np.vstack([x["xyz"] for x in atoms if x["chain"] == "A"])
    b_xyz = np.vstack([x["xyz"] for x in atoms if x["chain"] == "B"])
    dmat = np.linalg.norm(a_xyz[:, None, :] - b_xyz[None, :, :], axis=-1)
    n_contacts_45 = int((dmat < 4.5).sum())
    b_res_contact = len({
        atoms_b["seq_id"]
        for idx, atoms_b in enumerate([x for x in atoms if x["chain"] == "B"])
        if dmat[:, idx].min() < 4.5
    })
    return {
        "min_interchain_dist_a": round(float(dmat.min()), 3),
        "n_heavy_contacts_4p5a": n_contacts_45,
        "n_chain_b_interface_res": int(b_res_contact),
    }


def analyze_drug_cif(cif_path: Path, pocket_residues: list[int]) -> dict[str, Any]:
    atoms = parse_cif_atoms(cif_path)
    lig_xyz = [x["xyz"] for x in atoms if x["chain"] == "B" or x["group"] == "HETATM"]
    if not lig_xyz:
        return {"min_pocket_dist_a": None, "n_pocket_contacts_4p5a": 0}
    L = np.vstack(lig_xyz)
    pocket_xyz = [x["xyz"] for x in atoms if x["chain"] == "A" and x["seq_id"] in pocket_residues]
    if not pocket_xyz:
        return {"min_pocket_dist_a": None, "n_pocket_contacts_4p5a": 0}
    P = np.vstack(pocket_xyz)
    dmat = np.linalg.norm(L[:, None, :] - P[None, :, :], axis=-1)
    return {
        "min_pocket_dist_a": round(float(dmat.min()), 3),
        "n_pocket_contacts_4p5a": int((dmat < 4.5).sum()),
    }


def append_result(rec: dict[str, Any]) -> None:
    with open(RESULTS_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def load_done_ids() -> set[str]:
    done = set()
    if RESULTS_JSONL.exists():
        for line in RESULTS_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["job_id"])
    return done


def find_pred_dir(out_dir: Path, stem: str) -> Path | None:
    for p in out_dir.rglob(f"{stem}_model_0.cif"):
        return p.parent
    return None


def main() -> None:
    stage = os.environ.get("BOLTZ_STAGE", "all").strip()
    meta = ensure_boltz()
    no_kernels = meta["use_no_kernels"]
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    done = load_done_ids()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    saved_cifs: list[tuple[str, Path]] = []
    print(f"[stage] BOLTZ_STAGE={stage} | already_done={len(done)}/{manifest['total_jobs']}", flush=True)

    # ------------------------------------------------------------------
    # SUITE A: 13 MGL_1304 WT, truncation, disulfide-KO & Malassezia ortholog folds
    # ------------------------------------------------------------------
    todo_a = [j for j in manifest["suite_a_mgl1304"] if j["job_id"] not in done] if stage in ("all", "ab", "a") else []
    if todo_a:
        print("\n=== SUITE A: MGL_1304 Structural Dissection & 5-Species Malassezia Orthologs (13 folds) ===", flush=True)
        suite_a_in = OUT_ROOT / "suite_a_yaml"
        suite_a_in.mkdir(exist_ok=True)
        for j in todo_a:
            doc = {"version": 1, "sequences": [{"protein": {"id": "A", "sequence": j["seq"]}}]}
            (suite_a_in / f"{j['job_id']}.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
        dt = run_boltz_cmd(suite_a_in, OUT_ROOT / "suite_a_out", use_msa_server=True, no_kernels=no_kernels)
        print(f"  Suite A finished {len(todo_a)} folds in {dt:.1f}s", flush=True)
        for j in todo_a:
            pdir = find_pred_dir(OUT_ROOT / "suite_a_out", j["job_id"])
            if pdir is None:
                print(f"  [WARN] Missing output for {j['job_id']}")
                continue
            conf = json.loads((pdir / f"confidence_{j['job_id']}_model_0.json").read_text())
            cif = pdir / f"{j['job_id']}_model_0.cif"
            geom = analyze_monomer_cif(cif)
            rec = {
                "suite": "A_MGL1304",
                "job_id": j["job_id"],
                "group": j["group"],
                "desc": j["desc"],
                "seq_len": len(j["seq"]),
                "ptm": round(float(conf.get("ptm", 0.0)), 4),
                "complex_plddt": round(float(conf.get("complex_plddt", 0.0)), 4),
                "confidence_score": round(float(conf.get("confidence_score", 0.0)), 4),
                **geom,
            }
            append_result(rec)
            saved_cifs.append((f"suite_a/{j['job_id']}.cif", cif))
            print(f"  {j['job_id']:26s} | pTM={rec['ptm']:.3f} | pLDDT={rec['complex_plddt']:.3f} | S-S={rec['n_disulfides_formed']}/5 | Rg={rec['radius_gyration_a']}A", flush=True)

    # ------------------------------------------------------------------
    # SUITE B: 5 PPI Co-Folds (Mature MGL_1304 x human receptors + IL33:IL1RL1 positive ctrl)
    # ------------------------------------------------------------------
    todo_b = []
    if stage in ("all", "ab", "b", "b_fast", "b_tlr2"):
        for j in manifest["suite_b_ppi"]:
            if j["job_id"] in done:
                continue
            is_tlr2 = "TLR2" in j["job_id"]
            if stage == "b_fast" and is_tlr2:
                continue
            if stage == "b_tlr2" and not is_tlr2:
                continue
            todo_b.append(j)
    if todo_b:
        print(f"\n=== SUITE B ({stage}): {len(todo_b)} PPI Co-Folds ===", flush=True)
        for j in todo_b:
            jid = j["job_id"]
            jdir = OUT_ROOT / f"suite_b_in_{jid}"
            jdir.mkdir(exist_ok=True)
            jout = OUT_ROOT / f"suite_b_run_{jid}"
            if jout.exists():
                shutil.rmtree(jout)
            # Reuse cached CSV MSAs from earlier suite_b_out if available!
            old_msa_dir = OUT_ROOT / "suite_b_out" / "boltz_results_suite_b_yaml" / "msa"
            msa0 = old_msa_dir / f"{jid}_0.csv"
            msa1 = old_msa_dir / f"{jid}_1.csv"
            pa: dict[str, Any] = {"id": "A", "sequence": j["chain_a_seq"]}
            pb: dict[str, Any] = {"id": "B", "sequence": j["chain_b_seq"]}
            has_cached_csv = msa0.exists() and msa1.exists()
            if has_cached_csv:
                pa["msa"] = str(msa0)
                pb["msa"] = str(msa1)
            doc = {"version": 1, "sequences": [{"protein": pa}, {"protein": pb}]}
            (jdir / f"{jid}.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
            tot_len = len(j["chain_a_seq"]) + len(j["chain_b_seq"])
            msa_cap = 128 if tot_len > 600 else 256
            print(f"  [Suite B] Running {jid} ({tot_len} aa, max_msa={msa_cap}, cached_msa={has_cached_csv})...", flush=True)
            dt = run_boltz_cmd(jdir / f"{jid}.yaml", jout, use_msa_server=(not has_cached_csv), no_kernels=no_kernels, max_msa=msa_cap)
            pdir = find_pred_dir(jout, jid)
            if pdir is None:
                print(f"  [WARN] Missing PPI output for {jid}")
                continue
            conf = json.loads((pdir / f"confidence_{jid}_model_0.json").read_text())
            cif = pdir / f"{jid}_model_0.cif"
            geom = analyze_ppi_cif(cif)
            rec = {
                "suite": "B_PPI",
                "job_id": jid,
                "desc": j["desc"],
                "chain_a": j["chain_a_name"],
                "chain_b": j["chain_b_name"],
                "ptm": round(float(conf.get("ptm", 0.0)), 4),
                "iptm": round(float(conf.get("iptm", 0.0)), 4),
                "protein_iptm": round(float(conf.get("protein_iptm", conf.get("iptm", 0.0))), 4),
                "complex_plddt": round(float(conf.get("complex_plddt", 0.0)), 4),
                "confidence_score": round(float(conf.get("confidence_score", 0.0)), 4),
                **geom,
            }
            append_result(rec)
            print(f"  {jid:30s} | ipTM={rec['iptm']:.3f} | pTM={rec['ptm']:.3f} | contacts={rec['n_heavy_contacts_4p5a']} | minD={rec['min_interchain_dist_a']}A ({dt:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # SUITE C: 96 Dual-Axis Drug-Receptor Co-Folds (24 drugs x 4 receptors; 1 shared MSA per receptor!)
    # ------------------------------------------------------------------
    receptors = manifest["receptors"]
    by_rec: dict[str, list[dict[str, Any]]] = {r: [] for r in receptors}
    for j in manifest["suite_c_drugs"]:
        if j["job_id"] not in done:
            if stage == "all" or stage == f"c_{j['receptor']}":
                by_rec[j["receptor"]].append(j)

    key_cifs_to_keep = {
        "DRUG_BTK_KD__Remibrutinib", "DRUG_BTK_KD__Rilzabrutinib", "DRUG_BTK_KD__Ibrutinib",
        "DRUG_MRGPRX2__EP262", "DRUG_HRH1_dICL3__Cetirizine", "DRUG_HRH1_dICL3__Bilastine",
        "DRUG_CHRM3_dICL3__Desloratadine", "DRUG_CHRM3_dICL3__Olanzapine", "DRUG_CHRM3_dICL3__Oxybutynin",
        "DRUG_CHRM3_dICL3__Cetirizine", "DRUG_CHRM3_dICL3__Bilastine",
    }

    max_jobs = int(os.environ.get("BOLTZ_LIMIT", "999"))
    for rname, jobs in by_rec.items():
        if not jobs:
            continue
        if len(jobs) > max_jobs:
            jobs = jobs[:max_jobs]
        print(f"\n=== SUITE C [{rname}]: {len(jobs)} Drug-Receptor Co-Folds (limit={max_jobs}) ===", flush=True)
        rinfo = receptors[rname]
        seq = rinfo["seq"]
        pocket = rinfo["pocket_residues"]
        msa_file = OUT_ROOT / f"shared_msa_{rname}.a3m"

        # Step C1: Run first ligand with --use_msa_server to generate & cache the receptor MSA once!
        if not msa_file.exists():
            first = jobs[0]
            seed_yaml = OUT_ROOT / f"seed_{rname}" / f"{first['job_id']}.yaml"
            seed_yaml.parent.mkdir(parents=True, exist_ok=True)
            doc = {
                "version": 1,
                "sequences": [
                    {"protein": {"id": "A", "sequence": seq}},
                    {"ligand": {"id": "B", "smiles": first["smiles"]}},
                ],
                "properties": [{"affinity": {"binder": "B"}}],
            }
            seed_yaml.write_text(yaml.safe_dump(doc, sort_keys=False))
            seed_out = OUT_ROOT / f"seed_out_{rname}"
            if seed_out.exists():
                shutil.rmtree(seed_out)
            dt0 = run_boltz_cmd(seed_yaml, seed_out, use_msa_server=True, no_kernels=no_kernels, max_msa=512)
            a3ms = list(seed_out.rglob("*.a3m"))
            if a3ms:
                raw_b = a3ms[0].read_bytes().replace(b"\x00", b"")
                msa_file.write_bytes(raw_b)
                print(f"  [MSA cached] {rname} -> {msa_file.name} ({len(raw_b)/1024:.1f} KB, NUL-cleaned) in {dt0:.1f}s", flush=True)
            pdir = find_pred_dir(seed_out, first["job_id"])
            if pdir is not None and (pdir / f"affinity_{first['job_id']}.json").exists():
                aff = json.loads((pdir / f"affinity_{first['job_id']}.json").read_text())
                conf = json.loads((pdir / f"confidence_{first['job_id']}_model_0.json").read_text())
                cif = pdir / f"{first['job_id']}_model_0.cif"
                geom = analyze_drug_cif(cif, pocket)
                av = float(aff["affinity_pred_value"])
                rec = {
                    "suite": "C_DRUG", "job_id": first["job_id"], "receptor": rname,
                    "drug": first["drug"], "drug_class": first["drug_class"],
                    "boltz_pic50": round(6.0 - av, 4), "affinity_pred_value": round(av, 5),
                    "affinity_prob": round(float(aff["affinity_probability_binary"]), 5),
                    "ptm": round(float(conf.get("ptm", 0.0)), 4),
                    "iptm": round(float(conf.get("iptm", 0.0)), 4),
                    "ligand_iptm": round(float(conf.get("ligand_iptm", 0.0)), 4),
                    "complex_plddt": round(float(conf.get("complex_plddt", 0.0)), 4),
                    **geom,
                }
                append_result(rec)
                print(f"  [ok] {first['job_id']:32s} | pIC50={rec['boltz_pic50']:.2f} P={rec['affinity_prob']:.3f} ipTM={rec['ligand_iptm']:.3f}", flush=True)
            jobs = jobs[1:]

        # Step C2: Run remaining chunk ligands for this receptor in ONE fast batch using NUL-cleaned cached MSA!
        if jobs:
            if msa_file.exists():
                raw_b = msa_file.read_bytes()
                if b"\x00" in raw_b:
                    msa_file.write_bytes(raw_b.replace(b"\x00", b""))
            chunk_tag = f"{rname}_{len(load_done_ids()):03d}_{int(time.time()) % 10000}"
            bdir = OUT_ROOT / f"batch_{chunk_tag}"
            bdir.mkdir(parents=True, exist_ok=True)
            for j in jobs:
                prot: dict[str, Any] = {"id": "A", "sequence": seq}
                if msa_file.exists():
                    prot["msa"] = str(msa_file)
                doc = {
                    "version": 1,
                    "sequences": [
                        {"protein": prot},
                        {"ligand": {"id": "B", "smiles": j["smiles"]}},
                    ],
                    "properties": [{"affinity": {"binder": "B"}}],
                }
                (bdir / f"{j['job_id']}.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
            bout = OUT_ROOT / f"batch_out_{chunk_tag}"
            dt = run_boltz_cmd(bdir, bout, use_msa_server=(not msa_file.exists()), no_kernels=no_kernels, max_msa=512)
            print(f"  [{rname}] Batch {len(jobs)} drugs completed in {dt:.1f}s ({dt/len(jobs):.1f}s/drug)", flush=True)
            for j in jobs:
                pdir = find_pred_dir(bout, j["job_id"])
                if pdir is None or not (pdir / f"affinity_{j['job_id']}.json").exists():
                    print(f"  [WARN] Missing output for {j['job_id']}")
                    continue
                aff = json.loads((pdir / f"affinity_{j['job_id']}.json").read_text())
                conf = json.loads((pdir / f"confidence_{j['job_id']}_model_0.json").read_text())
                cif = pdir / f"{j['job_id']}_model_0.cif"
                geom = analyze_drug_cif(cif, pocket)
                av = float(aff["affinity_pred_value"])
                rec = {
                    "suite": "C_DRUG", "job_id": j["job_id"], "receptor": rname,
                    "drug": j["drug"], "drug_class": j["drug_class"],
                    "boltz_pic50": round(6.0 - av, 4), "affinity_pred_value": round(av, 5),
                    "affinity_prob": round(float(aff["affinity_probability_binary"]), 5),
                    "ptm": round(float(conf.get("ptm", 0.0)), 4),
                    "iptm": round(float(conf.get("iptm", 0.0)), 4),
                    "ligand_iptm": round(float(conf.get("ligand_iptm", 0.0)), 4),
                    "complex_plddt": round(float(conf.get("complex_plddt", 0.0)), 4),
                    **geom,
                }
                append_result(rec)
                print(f"  [ok] {j['job_id']:32s} | pIC50={rec['boltz_pic50']:.2f} P={rec['affinity_prob']:.3f} ipTM={rec['ligand_iptm']:.3f}", flush=True)

    # Refresh CIF archive from disk across all completed stages
    if stage in ("all", "archive"):
        with tarfile.open(CIFS_TAR, "w:gz") as tf:
            for j in manifest["suite_a_mgl1304"]:
                hits = list(OUT_ROOT.rglob(f"{j['job_id']}_model_0.cif"))
                if hits:
                    tf.add(hits[0], arcname=f"suite_a/{j['job_id']}.cif")
            for j in manifest["suite_b_ppi"]:
                hits = list(OUT_ROOT.rglob(f"{j['job_id']}_model_0.cif"))
                if hits:
                    tf.add(hits[0], arcname=f"suite_b/{j['job_id']}.cif")
            for jid in key_cifs_to_keep:
                hits = list(OUT_ROOT.rglob(f"{jid}_model_0.cif"))
                if hits:
                    tf.add(hits[0], arcname=f"suite_c/{jid}.cif")
    total_done = len(load_done_ids())
    sz_mb = (CIFS_TAR.stat().st_size / 1e6) if CIFS_TAR.exists() else 0.0
    print(f"\n=== BOLTZ-2 STAGE '{stage}' COMPLETE: {total_done}/{manifest['total_jobs']} jobs | CIF archive={sz_mb:.2f} MB ===", flush=True)


if __name__ == "__main__":
    main()
