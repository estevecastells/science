#!/usr/bin/env python3
"""
Module 03d — Three-Architecture, Two-Functional Cross-MLIP Force & Stress Parity Audit
(`18-amorphous-superionic-glasses`).

Evaluates identical thermally perturbed 300 K quenched glass configurations across
THREE completely independent 2026 neural MLIP architectures and TWO DFT functionals:
  1. ILMlip MATPES-r2SCAN-L   (4-body equivariant multi-ACE, meta-GGA r2SCAN)
  2. ILMlip MATPES-r2SCAN-XL  (larger capacity meta-GGA r2SCAN)
  3. ILMlip OAM-L-omat        (4-body equivariant multi-ACE, PBE/OMat24+sAlex+MPtrj)
  4. Orb-v3-conservative-inf  (non-equivariant equigrad GNN, PBE/OMat24)
  5. MACE-OMAT-0              (higher-order equivariant Clebsch-Gordan tensor network, PBE/OMat24)

Runs each isolated dependency stack cleanly via subprocess so `e3nn==0.4.4` (MACE),
`orb-models==0.7.0`, and `ilmlip==1.0.0` never conflict, and computes exact pairwise:
  - Per-atom Force RMSE (meV/A) & MAE (meV/A)
  - Vector Force Cosine Similarity
  - 6-Component Stress RMSE (GPa) & Hydrostatic Pressure Offset (PBE vs r2SCAN dispersion signature!)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read as ase_read
from ase.io import write as ase_write

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)


def _eval_batch_in_venv(venv_py: Path, model_tag: str, xyz_paths: list[Path], out_npz: Path) -> None:
    """Run single-point force + stress evaluation for a list of .extxyz files inside a specific venv."""
    helper = f"""
import json, pathlib, numpy as np
from ase.io import read

model_tag = {model_tag!r}
paths = {[str(p) for p in xyz_paths]!r}

if model_tag.startswith("ilmlip:"):
    mname = model_tag.split(":", 1)[1]
    from ilmlip.cpu import CpuCalculator
    from ilmlip.pretrained import path as ilmlip_path
    calc = CpuCalculator(ilmlip_path(mname), n_threads=4)
elif model_tag == "orb_v3_omat":
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator
    orbff, adapter = pretrained.orb_v3_conservative_inf_omat(device="cpu", precision="float32-high", compile=False)
    calc = ORBCalculator(orbff, atoms_adapter=adapter, device="cpu")
elif model_tag == "mace_omat0":
    from mace.calculators import mace_mp
    calc = mace_mp(model="medium-omat-0", device="cpu", default_dtype="float32")
else:
    raise ValueError(model_tag)

out = {{}}
for p in paths:
    cid = pathlib.Path(p).stem.replace("_pert", "")
    atoms = read(p)
    atoms.calc = calc
    e = float(atoms.get_potential_energy()) / len(atoms)
    f = np.asarray(atoms.get_forces(), dtype=np.float64)
    s = np.asarray(atoms.get_stress(voigt=True), dtype=np.float64) * 160.2176634  # GPa
    out[f"{{cid}}__e"] = np.array([e])
    out[f"{{cid}}__f"] = f
    out[f"{{cid}}__s"] = s
    print(f"  [{{model_tag}}] {{cid}}: E={{e:.4f}} eV/at | F_rms={{np.sqrt(np.mean(f**2))*1000:.1f}} meV/A | P={{-np.mean(s[:3]):+.2f}} GPa", flush=True)
np.savez({str(out_npz)!r}, **out)
"""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "4"
    proc = subprocess.run([str(venv_py), "-c", helper], env=env, capture_output=True, text=True, check=True)
    print(proc.stdout.strip(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Architecture, 2-Functional Cross-MLIP Force & Stress Parity Audit")
    parser.add_argument("--eq-dir", type=Path, required=True, help="Directory with *_300K.extxyz equilibrated glasses")
    parser.add_argument("--ids", type=str, required=True, help="Comma-separated candidate_ids to audit")
    parser.add_argument("--ilmlip-py", type=Path, default=ROOT.parent / ".venv" / "bin" / "python")
    parser.add_argument("--orb-py", type=Path, default=Path(tempfile.gettempdir()) / "glass12_venv_orb" / "bin" / "python")
    parser.add_argument("--mace-py", type=Path, default=Path(tempfile.gettempdir()) / "glass12_venv_mace" / "bin" / "python")
    parser.add_argument("--out-csv", type=Path, default=PROC / "three_arch_force_stress_parity.csv")
    args = parser.parse_args()

    cids = [x.strip() for x in args.ids.split(",") if x.strip()]
    rng = np.random.default_rng(20261227)

    with tempfile.TemporaryDirectory(prefix="glass12_parity_") as td:
        tdir = Path(td)
        pert_paths: list[Path] = []
        valid_cids: list[str] = []
        for cid in cids:
            src = args.eq_dir / f"{cid}_300K.extxyz"
            if not src.exists():
                print(f"[03d] Warning: missing {src}, skipping")
                continue
            atoms = ase_read(str(src))
            # Realistic 0.05 A Gaussian thermal displacement (~300-400 K MD force magnitude ~0.8-2.0 eV/A)
            atoms.positions += rng.normal(0.0, 0.05, size=atoms.positions.shape)
            dst = tdir / f"{cid}_pert.extxyz"
            ase_write(str(dst), atoms, format="extxyz")
            pert_paths.append(dst)
            valid_cids.append(cid)

        model_specs = [
            ("ILMlip_r2SCAN_L", args.ilmlip_py, "ilmlip:MATPES-r2SCAN-L"),
            ("ILMlip_r2SCAN_XL", args.ilmlip_py, "ilmlip:MATPES-r2SCAN-XL"),
            ("ILMlip_OAM_L_omat", args.ilmlip_py, "ilmlip:OAM-L-omat"),
        ]
        if args.orb_py.exists():
            model_specs.append(("Orb_v3_cons_omat", args.orb_py, "orb_v3_omat"))
        if args.mace_py.exists():
            model_specs.append(("MACE_OMAT_0", args.mace_py, "mace_omat0"))

        loaded: dict[str, dict[str, np.ndarray]] = {}
        for label, py_bin, tag in model_specs:
            print(f"[03d] Evaluating {len(valid_cids)} thermally perturbed 300 K glasses with {label}...", flush=True)
            npz_path = tdir / f"{label}.npz"
            _eval_batch_in_venv(py_bin, tag, pert_paths, npz_path)
            loaded[label] = dict(np.load(npz_path))

        # Compute pairwise parity against both primary r2SCAN-L AND same-functional OMat24 (PBE) pairs!
        pairs = [
            ("ILMlip_r2SCAN_L", "ILMlip_r2SCAN_XL", "same_functional_r2SCAN_capacity"),
            ("ILMlip_r2SCAN_L", "ILMlip_OAM_L_omat", "cross_functional_r2SCAN_vs_PBE"),
            ("ILMlip_r2SCAN_L", "Orb_v3_cons_omat", "cross_arch_and_func_r2SCAN_vs_OrbV3"),
            ("ILMlip_r2SCAN_L", "MACE_OMAT_0", "cross_arch_and_func_r2SCAN_vs_MACE"),
            ("ILMlip_OAM_L_omat", "Orb_v3_cons_omat", "same_OMat24_cross_arch_ILMlip_vs_OrbV3"),
            ("ILMlip_OAM_L_omat", "MACE_OMAT_0", "same_OMat24_cross_arch_ILMlip_vs_MACE"),
            ("Orb_v3_cons_omat", "MACE_OMAT_0", "same_OMat24_cross_arch_OrbV3_vs_MACE"),
        ]

        rows = []
        for cid in valid_cids:
            for m1, m2, ptype in pairs:
                if m1 not in loaded or m2 not in loaded:
                    continue
                f1, s1 = loaded[m1][f"{cid}__f"], loaded[m1][f"{cid}__s"]
                f2, s2 = loaded[m2][f"{cid}__f"], loaded[m2][f"{cid}__s"]
                df = (f1 - f2) * 1000.0  # meV/A
                f_rmse = float(np.sqrt(np.mean(df ** 2)))
                f_mae = float(np.mean(np.abs(df)))
                f1_rms = float(np.sqrt(np.mean((f1 * 1000.0) ** 2)))
                cos_sim = float(np.sum(f1 * f2) / (np.linalg.norm(f1) * np.linalg.norm(f2) + 1e-12))
                s_rmse = float(np.sqrt(np.mean((s1 - s2) ** 2)))
                # Pressure convention: P = -Tr(sigma)/3 (positive = compressive/wants to expand!)
                p1 = float(-np.mean(s1[:3]))
                p2 = float(-np.mean(s2[:3]))
                rows.append({
                    "candidate_id": cid,
                    "model_a": m1,
                    "model_b": m2,
                    "comparison_type": ptype,
                    "force_rms_a_meV_A": round(f1_rms, 2),
                    "force_rmse_meV_A": round(f_rmse, 2),
                    "force_mae_meV_A": round(f_mae, 2),
                    "force_cosine_sim": round(cos_sim, 5),
                    "stress_rmse_GPa": round(s_rmse, 4),
                    "pressure_a_GPa": round(p1, 4),
                    "pressure_b_GPa": round(p2, 4),
                    "delta_pressure_b_minus_a_GPa": round(p2 - p1, 4),
                })

        df_out = pd.DataFrame(rows)
        df_out.to_csv(args.out_csv, index=False)
        summary = df_out.groupby(["model_a", "model_b", "comparison_type"]).agg(
            n=("candidate_id", "count"),
            median_force_rmse_meV_A=("force_rmse_meV_A", "median"),
            median_force_mae_meV_A=("force_mae_meV_A", "median"),
            median_cosine_sim=("force_cosine_sim", "median"),
            median_stress_rmse_GPa=("stress_rmse_GPa", "median"),
            median_delta_P_GPa=("delta_pressure_b_minus_a_GPa", "median"),
        ).reset_index()
        print("\n=== Three-Architecture, Two-Functional Force & Stress Parity Summary ===")
        print(summary.to_string(index=False))
        (PROC / "module03d_three_arch_parity_summary.json").write_text(
            json.dumps(summary.to_dict(orient="records"), indent=2)
        )


if __name__ == "__main__":
    main()
