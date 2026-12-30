#!/usr/bin/env python3
"""
Module 06 — Interactive 3Dmol.js Amorphous Glass Atlas Data Exporter & Mirror Synchronizer
(`18-amorphous-superionic-glasses`).

Bundles all real computed outputs from Modules 01–04, Stage-2 deep 300 K trajectories,
independent melt-quench replicas, 3-architecture/2-functional cross-MLIP parity,
and compact 3D `.xyz` atomic supercells (from equilibrated 300 K `MATPES-r2SCAN-L` MD)
into `web/data.json` and mirrors `web/` byte-identically to `docs/amorphous-superionic-glasses/`.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from ase.io import read as ase_read

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
CURATED = ROOT / "data" / "curated"
PROC = ROOT / "data" / "processed"
GPU_DIR = ROOT / "data" / "gpu_results"
WEB_DIR = ROOT / "web"
DOCS_DIR = REPO / "docs" / "amorphous-superionic-glasses"
WEB_DIR.mkdir(parents=True, exist_ok=True)


def _clean_val(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):
        v = v.item()
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
    return v


def atoms_to_compact_xyz(xyz_path: Path) -> str:
    """Convert .extxyz supercell to clean standard XYZ text for 3Dmol.js (includes cell dimensions in comment)."""
    atoms = ase_read(str(xyz_path))
    cell = atoms.get_cell().lengths()
    lines = [str(len(atoms)), f"{xyz_path.stem} | cell=({cell[0]:.2f},{cell[1]:.2f},{cell[2]:.2f}) A"]
    for sym, pos in zip(atoms.get_chemical_symbols(), atoms.get_positions()):
        lines.append(f"{sym} {pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}")
    return "\n".join(lines) + "\n"


def main() -> None:
    master_csv = PROC / "glass96_master_table.csv"
    if not master_csv.exists():
        raise FileNotFoundError(f"Run scripts/04_analyze_and_generate_figures.py first ({master_csv} missing)")

    df = pd.read_csv(master_csv)
    master_records = [{k: _clean_val(v) for k, v in rec.items()} for rec in df.to_dict(orient="records")]

    m01 = json.loads((CURATED / "module01_harvest_summary.json").read_text()) if (CURATED / "module01_harvest_summary.json").exists() else {}
    m02b = json.loads((PROC / "module02b_experimental_ml_audit.json").read_text()) if (PROC / "module02b_experimental_ml_audit.json").exists() else {}
    m02c = json.loads((PROC / "module02c_mp_dft_summary.json").read_text()) if (PROC / "module02c_mp_dft_summary.json").exists() else {}
    m04 = json.loads((PROC / "module04_master_results.json").read_text()) if (PROC / "module04_master_results.json").exists() else {}

    # 3-architecture parity
    par_path = PROC / "three_arch_force_stress_parity.csv"
    if not par_path.exists():
        par_path = PROC / "calibration_three_arch_parity.csv"
    parity_rows = []
    if par_path.exists():
        pdf = pd.read_csv(par_path)
        parity_rows = [{k: _clean_val(v) for k, v in rec.items()} for rec in pdf.to_dict(orient="records")]
    par_summ = json.loads((PROC / "module03d_three_arch_parity_summary.json").read_text()) if (PROC / "module03d_three_arch_parity_summary.json").exists() else []

    # Calibration experimental reference table
    cal_ref = pd.read_csv(CURATED / "amorphous_calibration_panel.csv")
    cal_rows = [{k: _clean_val(v) for k, v in rec.items()} for rec in cal_ref.to_dict(orient="records")]

    # Stage-2 deep 300 K MSD curves + replica & cross-functional records
    deep_summary_map: dict[str, dict[str, Any]] = {}
    s2_path = PROC / "stage2_deep_300K_summary.csv"
    if s2_path.exists():
        for rec in pd.read_csv(s2_path).to_dict(orient="records"):
            deep_summary_map[str(rec["candidate_id"])] = {k: _clean_val(v) for k, v in rec.items()}

    deep_curves: dict[str, Any] = {}
    deep_dir = GPU_DIR / "ckpt_ilmlip_r2scan_l_deep_s0"
    if deep_dir.exists():
        for p in sorted(deep_dir.glob("*.json")):
            d = json.loads(p.read_text())
            if d.get("status") != "ok":
                continue
            cid = d["candidate_id"]
            s2_row = deep_summary_map.get(cid, {})
            d_el = d.get("elastic_300K", {})
            min_eig = d_el.get("min_C_eigenvalue_GPa", d_el.get("min_eigenvalue_GPa"))
            deep_curves[cid] = {
                "reduced_formula": d["reduced_formula"],
                "track": d["track"],
                "carrier_ion": d["carrier_ion"],
                "G_VRH_GPa": d_el.get("G_VRH_GPa"),
                "min_eigenvalue_GPa": min_eig,
                "strict_born_stable": bool(min_eig is not None and float(min_eig) > 0.0),
                "mobile_300K_strict": bool(s2_row.get("deep_300K_mobile_strict", False)),
                "multiT_consistent": bool(s2_row.get("deep_multiT_consistent", True)),
                "deep_Ea_eV": s2_row.get("deep_Ea_eV"),
                "density_g_cm3": d["structure_qa_300K"].get("density_300K_g_cm3"),
                "S_q_over_N": d["structure_qa_300K"].get("S_q_over_N"),
                "temperatures": {
                    tk: {
                        "msd_end_A2": tv.get("carrier_msd_end_A2"),
                        "sigma_NE_mS_cm": tv.get("sigma_NE_mS_cm"),
                        "alpha": tv.get("carrier_alpha"),
                        "r2": tv.get("carrier_r2_lin"),
                        "fw_msd_A2": tv.get("fw_cation_msd_end_A2"),
                        "melted": tv.get("framework_melted"),
                        "haven_ratio": tv.get("haven_ratio"),
                        "msd_curve": tv.get("msd_curve"),
                    }
                    for tk, tv in d.get("temperatures", {}).items()
                },
            }

    # Independent replicas & cross-functional MD summaries
    stage2_extra: dict[str, list[dict[str, Any]]] = {}
    for label, dirname in [
        ("r2scan_l_rep101", "ckpt_ilmlip_r2scan_l_screen30_s101"),
        ("r2scan_l_rep202", "ckpt_ilmlip_r2scan_l_screen30_s202"),
        ("r2scan_xl_s0", "ckpt_ilmlip_r2scan_xl_screen30_s0"),
        ("pbe_oam_l_s0", "ckpt_ilmlip_oam_l_screen30_s0"),
        ("pbe_nocoldpress_ablation", "pbe_nocoldpress_ablation/ckpt_ilmlip_oam_l_screen_s0"),
    ]:
        cdir = GPU_DIR / dirname
        if not cdir.exists():
            continue
        recs = []
        for p in sorted(cdir.glob("*.json")):
            d = json.loads(p.read_text())
            if d.get("status") != "ok":
                continue
            recs.append({
                "candidate_id": d["candidate_id"],
                "density_g_cm3": d["structure_qa_300K"].get("density_300K_g_cm3"),
                "S_q_over_N": d["structure_qa_300K"].get("S_q_over_N"),
                "G_VRH_GPa": d["elastic_300K"].get("G_VRH_GPa"),
                "K_VRH_GPa": d["elastic_300K"].get("K_VRH_GPa"),
                "min_eigenvalue_GPa": d["elastic_300K"].get("min_C_eigenvalue_GPa", d["elastic_300K"].get("min_eigenvalue_GPa")),
                "npt_vol_ratio": d.get("npt_vol_ratio"),
                "sigma_300K_best_mS_cm": d.get("sigma_300K_best_mS_cm"),
                "melted_flags": d.get("melted_flags"),
                "msds": {tk: tv.get("carrier_msd_end_A2") for tk, tv in d.get("temperatures", {}).items()},
                "sigmas": {tk: tv.get("sigma_NE_mS_cm") for tk, tv in d.get("temperatures", {}).items()},
            })
        stage2_extra[label] = recs

    # Export 3D atomic XYZ structures for interactive 3Dmol.js browser viewer:
    # Include key controls + all Gold Track-1 hits + top Track-1 Na+ + top Track-2 Mg2+/Ca2+ glasses
    eq_dir = GPU_DIR / "eq300K_ilmlip_r2scan_l_screen30_s0"
    gold_ids = df[df["gold_hit"] == True]["candidate_id"].tolist() if "gold_hit" in df.columns else []
    sel_3d_ids = [
        "CAL_01_a_NaTaOCl4", "CAL_02_c_NaTaOCl4", "CAL_03_a_NaNbOCl4",
        "CAL_04_a_NaBF4_ZrCl4", "CAL_05_a_LiZrCl4_SO4", "CAL_10_c_Li6PS5Cl",
        "CAL_15_c_NaCl_NEG", "CAL_17_a_SiO2_NEG",
        "NA_1A_03_050Na2SO4_ZrCl4", "NA_1F_01_NaF_Na2O_ZrCl4", "NA_1E_02_100Na2O_ZrCl4",
        "NA_1C_06_050Na2B4O7_AlCl3", "NA_1B_03_050NaPO3_ZrCl4", "NA_1A_08_040Na2SO4_ZrBr4",
        "NA_1D_08_050NaBF4_ZrBr4",
    ] + gold_ids
    t1_top = df[df["track"] == "Track1_Na_EarthAbundant"].sort_values("sigma_solid_mean_mS_cm", ascending=False)["candidate_id"].head(10).tolist()
    t2_top = df[df["track"] == "Track2_Divalent_Moonshot"].sort_values("msd_solid_max_A2", ascending=False)["candidate_id"].head(6).tolist()
    sel_3d_ids = list(dict.fromkeys(sel_3d_ids + t1_top + t2_top))

    structures_3d: dict[str, dict[str, Any]] = {}
    df_idx = df.set_index("candidate_id")
    for cid in sel_3d_ids:
        xyz_p = eq_dir / f"{cid}_300K.extxyz"
        if not xyz_p.exists() or cid not in df_idx.index:
            continue
        r = df_idx.loc[cid]
        structures_3d[cid] = {
            "candidate_id": cid,
            "reduced_formula": str(r["reduced_formula"]),
            "track": str(r["track"]),
            "family": str(r["family"]),
            "carrier_ion": str(r["carrier_ion"]),
            "phase_state": str(r["phase_state"]),
            "precursor_cost_usd_kg": _clean_val(r["precursor_cost_usd_kg"]),
            "sigma_solid_mean_mS_cm": _clean_val(r["sigma_solid_mean_mS_cm"]),
            "sigma_300K_unified_mS_cm": _clean_val(r["sigma_300K_unified_mS_cm"]),
            "G_VRH_GPa": _clean_val(r["G_VRH_GPa"]),
            "density_300K_g_cm3": _clean_val(r["density_300K_g_cm3"]),
            "S_q_over_N": _clean_val(r["S_q_over_N"]),
            "dft_V_ox_V": _clean_val(r.get("dft_V_ox_V")),
            "vol_per_atom_A3": _clean_val(r.get("vol_per_atom_A3")),
            "dual_poly_frac": _clean_val(r.get("carrier_dual_polyhedral_frac")),
            "xyz": atoms_to_compact_xyz(xyz_p),
        }

    # Also grab anti-crystal pair screen30 MSD curves for interactive chart
    anticrystal_curves: dict[str, Any] = {}
    for cid in ("CAL_01_a_NaTaOCl4", "CAL_02_c_NaTaOCl4"):
        ck = GPU_DIR / "ckpt_ilmlip_r2scan_l_screen30_s0" / f"{cid}.json"
        if ck.exists():
            d = json.loads(ck.read_text())
            anticrystal_curves[cid] = {
                tk: d["temperatures"][tk]["msd_curve"]
                for tk in ("450K", "525K", "600K")
                if tk in d.get("temperatures", {})
            }

    payload = {
        "schema": "18-amorphous-superionic-glasses-web-v2",
        "title": "The Anti-Crystal Revolution — Earth-Abundant Amorphous Dual-Polyhedral Superionic Glass Atlas (v2.0)",
        "module01": m01,
        "module02b": m02b,
        "module02c": m02c,
        "module04": m04,
        "calibration_ref": cal_rows,
        "glasses_96": master_records,
        "three_arch_parity_summary": par_summ,
        "three_arch_parity_rows": parity_rows,
        "stage2_deep_300K": deep_curves,
        "stage2_extra": stage2_extra,
        "anticrystal_msd_curves": anticrystal_curves,
        "structures_3d": structures_3d,
    }
    data_path = WEB_DIR / "data.json"
    data_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"[06] Wrote {data_path} ({data_path.stat().st_size / 1e6:.2f} MB | {len(master_records)} glasses | {len(structures_3d)} 3D structures)")

    if (WEB_DIR / "index.html").exists():
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        for fn in ["index.html", "data.json"]:
            src = WEB_DIR / fn
            if src.exists():
                shutil.copy2(src, DOCS_DIR / fn)
        print(f"[06] Mirrored web/ -> {DOCS_DIR} byte-identically.")


if __name__ == "__main__":
    main()
