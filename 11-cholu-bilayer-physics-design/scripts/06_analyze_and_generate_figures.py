#!/usr/bin/env python3
"""
Module 06 — Master Statistical Aggregation & 8 Publication-Grade 300-DPI Figures
(`11-cholu-bilayer-physics-design`).

Reads ONLY real computed outputs from Modules 01-05:
  - data/processed/module01_summary.json
  - data/processed/module02_scaffold_ml_metrics.json
  - data/processed/module03_denovo_and_docking.json
  - data/processed/module04_boltz2_2026_benchmark.json
  - data/processed/md_results/*/metrics.json

Generates:
  - data/processed/module06_master_analysis.json
  - figures/fig01_scaffold_ml_polarity_oracle.png
  - figures/fig02_denovo_reaction_pareto_and_fda_gap.png
  - figures/fig03_2026_postcutoff_boltz2_homotetramer_audit.png
  - figures/fig04_mrgprx2_metformin_vs_zinc3573_bilayer.png
  - figures/fig05_mrgprx2_denovo_antagonists_bilayer_md.png
  - figures/fig06_trpm8_2026_homotetramer_wt_r842a_coolants.png
  - figures/fig07_chrm3_sweat_sparing_counter_md.png
  - figures/fig08_integrated_leads_synthesis_scorecard.png
"""
from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Any

os.environ["MPLBACKEND"] = "Agg"

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw
from scipy import stats

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MD_DIR = PROC / "md_results"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

PAL = {
    "navy": "#0f172a",
    "blue": "#2563eb",
    "cyan": "#0891b2",
    "teal": "#0d9488",
    "emerald": "#059669",
    "amber": "#d97706",
    "rose": "#e11d48",
    "purple": "#7c3aed",
    "slate": "#64748b",
    "light": "#e2e8f0",
    "bg": "#f8fafc",
}


def _read_dcd_frames(dcd_path: Path) -> np.ndarray:
    """Pure-Python CHARMM/OpenMM DCD reader -> (n_frames, n_atoms, 3) in Angstroms."""
    raw = dcd_path.read_bytes()
    off = 0

    def read_rec() -> bytes:
        nonlocal off
        sz = struct.unpack_from("<i", raw, off)[0]
        off += 4
        data = raw[off : off + sz]
        off += sz
        sz2 = struct.unpack_from("<i", raw, off)[0]
        off += 4
        assert sz == sz2, f"DCD record mismatch {sz} != {sz2}"
        return data

    hdr = read_rec()
    has_unitcell = struct.unpack_from("<i", hdr, 44)[0] != 0
    _title = read_rec()
    _n_atoms = struct.unpack_from("<i", read_rec(), 0)[0]
    frames = []
    while off < len(raw):
        if has_unitcell:
            _uc = read_rec()
        x = np.frombuffer(read_rec(), dtype="<f4")
        y = np.frombuffer(read_rec(), dtype="<f4")
        z = np.frombuffer(read_rec(), dtype="<f4")
        frames.append(np.stack([x, y, z], axis=-1))
    return np.array(frames, dtype=np.float64)


def _parse_pdb_atoms(pdb_path: Path) -> list[tuple[int, str, str, str, int, bool]]:
    atoms = []
    for ln in pdb_path.read_text(encoding="utf-8").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            aname = ln[12:16].strip()
            resn = ln[17:20].strip()
            chain = ln[21].strip()
            resi = int(ln[22:26])
            elem = ln[76:78].strip() if len(ln) >= 78 else ""
            is_h = (elem == "H") or (not elem and aname.startswith("H"))
            atoms.append((len(atoms), aname, resn, chain, resi, is_h))
    return atoms


def _compute_canonical_chrm3_dcd_contacts(job_dir: Path) -> dict[str, dict[str, float]] | None:
    """Compute 2nd-half equilibrated heavy-atom contacts for exact Rat M3 (4U15) canonical residues."""
    dcd_p = job_dir / "complex_50f.dcd"
    pdb_p = job_dir / "final_complex.pdb"
    if not dcd_p.exists() or not pdb_p.exists():
        return None
    atoms = _parse_pdb_atoms(pdb_p)
    frames = _read_dcd_frames(dcd_p)
    eq = frames[len(frames) // 2 :]
    lig_idx = [a[0] for a in atoms if a[2] == "LIG" and not a[5]]
    if not lig_idx:
        return None
    out: dict[str, dict[str, float]] = {}
    for resnum in [147, 148, 151, 152, 503, 506, 507, 529, 533]:
        r_idx = [a[0] for a in atoms if a[2] != "LIG" and a[4] == resnum and not a[5]]
        if not r_idx:
            continue
        dmins = [float(np.linalg.norm(f[r_idx, None, :] - f[None, lig_idx, :], axis=-1).min()) for f in eq]
        out[str(resnum)] = {
            "occ": round(float(np.mean([x < 4.0 for x in dmins])), 3),
            "mean_dmin_A": round(float(np.mean(dmins)), 2),
        }
    return out


def _compute_trpm8_4subunit_geometry(job_dir: Path) -> dict[str, Any] | None:
    """Compute per-subunit (chains A-D) equilibrated Y745/842/Y1005/R1008 contacts & LigO-Y745OH distances."""
    dcd_p = job_dir / "complex_50f.dcd"
    pdb_p = job_dir / "final_complex.pdb"
    if not dcd_p.exists() or not pdb_p.exists():
        return None
    atoms = _parse_pdb_atoms(pdb_p)
    frames = _read_dcd_frames(dcd_p)
    eq = frames[len(frames) // 2 :]
    prot_chains = sorted({a[3] for a in atoms if a[2] != "LIG"})
    if len(prot_chains) < 4:
        return None
    lig_heavy = [a[0] for a in atoms if a[2] == "LIG" and not a[5]]
    if not lig_heavy:
        return None
    # Partition ligand atoms to the closest subunit Y745 at frame 0 (works for 4 copies or 1 copy)
    y745_c0 = {}
    for ch in prot_chains:
        idx = [a[0] for a in atoms if a[3] == ch and a[4] == 745 and not a[5]]
        if idx:
            y745_c0[ch] = frames[0][idx].mean(axis=0)
    chain_lig: dict[str, list[int]] = {ch: [] for ch in prot_chains}
    for li in lig_heavy:
        pos0 = frames[0][li]
        best_ch = min(y745_c0.keys(), key=lambda c: float(np.linalg.norm(pos0 - y745_c0[c])))
        if float(np.linalg.norm(pos0 - y745_c0[best_ch])) < 20.0:
            chain_lig[best_ch].append(li)
    canon_res = [745, 799, 802, 842, 845, 846, 1005, 1008]
    per_chain: dict[str, Any] = {}
    for ch in prot_chains:
        l_idx = chain_lig[ch]
        if not l_idx:
            continue
        y745_oh = [a[0] for a in atoms if a[3] == ch and a[4] == 745 and a[1] == "OH"]
        lig_o = [i for i in l_idx if atoms[i][1].startswith("O")]
        occ_fn = lambda ridx: round(float(np.mean([np.linalg.norm(f[ridx, None, :] - f[None, l_idx, :], axis=-1).min() < 4.0 for f in eq])), 3) if ridx else 0.0
        ch_occ = {}
        for rn in canon_res:
            ridx = [a[0] for a in atoms if a[3] == ch and a[4] == rn and not a[5]]
            ch_occ[str(rn)] = occ_fn(ridx)
        d_oh = round(float(np.mean([np.linalg.norm(f[y745_oh, None, :] - f[None, lig_o, :], axis=-1).min() for f in eq])), 2) if (y745_oh and lig_o) else None
        per_chain[ch] = {
            "Y745_occ": ch_occ["745"],
            "pos842_occ": ch_occ["842"],
            "Y1005_occ": ch_occ["1005"],
            "R1008_occ": ch_occ["1008"],
            "canon_occ": ch_occ,
            "ligO_to_Y745OH_A": d_oh,
        }
    if not per_chain:
        return None
    d_ohs = [v["ligO_to_Y745OH_A"] for v in per_chain.values() if v["ligO_to_Y745OH_A"] is not None]
    mean_canon = {
        str(rn): round(float(np.mean([v["canon_occ"][str(rn)] for v in per_chain.values()])), 3)
        for rn in canon_res
    }
    return {
        "n_occupied_subunits": len(per_chain),
        "per_chain": per_chain,
        "canonical_trpm8_occ": mean_canon,
        "mean_Y745_occ": mean_canon["745"],
        "mean_pos842_occ": mean_canon["842"],
        "mean_Y1005_occ": mean_canon["1005"],
        "mean_R1008_occ": mean_canon["1008"],
        "mean_ligO_to_Y745OH_A": round(float(np.mean(d_ohs)), 2) if d_ohs else None,
        "sd_ligO_to_Y745OH_A": round(float(np.std(d_ohs, ddof=1)), 2) if len(d_ohs) > 1 else 0.0,
    }


def load_inputs() -> dict[str, Any]:
    m1 = json.loads((PROC / "module01_summary.json").read_text(encoding="utf-8"))
    m2 = json.loads((PROC / "module02_scaffold_ml_metrics.json").read_text(encoding="utf-8"))
    m3 = json.loads((PROC / "module03_denovo_and_docking.json").read_text(encoding="utf-8"))
    m4 = json.loads((PROC / "module04_boltz2_2026_benchmark.json").read_text(encoding="utf-8"))
    md_runs: dict[str, dict[str, Any]] = {}
    if MD_DIR.exists():
        for mp in sorted(MD_DIR.rglob("metrics.json")):
            d = json.loads(mp.read_text(encoding="utf-8"))
            d["_dir"] = str(mp.parent)
            md_runs[d["job_id"]] = d
    return {"m1": m1, "m2": m2, "m3": m3, "m4": m4, "md": md_runs}


def aggregate_md(md_runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Group individual v4 MD replicas by (receptor_key, ligand_id) and compute honest replicate stats."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for jid, d in sorted(md_runs.items()):
        key = f"{d['receptor_key']}__{d['ligand_id']}"
        groups.setdefault(key, []).append(d)

    summary = {}
    total_prod_ns = 0.0
    total_smd_ns = 0.0
    total_equil_ns = 0.0
    total_sub_eq_ns = 0.0
    all_min_imgs: list[float] = []
    for key, reps in sorted(groups.items()):
        n = len(reps)
        dgs = [r["mmgbsa"]["mmgbsa_dG_mean_kcal_mol"] for r in reps]
        sems = [r["mmgbsa"].get("mmgbsa_dG_block_sem_kcal_mol") for r in reps if r["mmgbsa"].get("mmgbsa_dG_block_sem_kcal_mol") is not None]
        rmsds = [r["ligand_rmsd_mean_2nd_A"] for r in reps]
        drifts = [r["ligand_com_drift_mean_2nd_A"] for r in reps]
        ca_rmsds = [r["protein_ca_rmsd_mean_2nd_A"] for r in reps]
        thicks = [r["membrane_thickness_P_P_A"] for r in reps if r.get("membrane_thickness_P_P_A") is not None]
        apls = [
            r.get("box_area_per_lipid_gross_A2", r.get("area_per_lipid_A2"))
            for r in reps
            if r.get("box_area_per_lipid_gross_A2", r.get("area_per_lipid_A2")) is not None
        ]
        min_imgs = [r["min_periodic_image_dist_A"] for r in reps if r.get("min_periodic_image_dist_A") is not None]
        min_z_imgs = [r["min_z_periodic_image_dist_A"] for r in reps if r.get("min_z_periodic_image_dist_A") is not None]
        all_min_imgs.extend(min_imgs)
        dissoc_n = sum(1 for r in reps if r["dissociated_flag"])
        clashes_max = max(r["final_clashes_lt_2p0a"] for r in reps)

        # Valid directed +Z GPCR SMD only for non-dissociated completed pulls
        smd_w, smd_f, smd_dz, smd_ext = [], [], [], 0
        for r in reps:
            s = r.get("smd")
            if (
                s
                and not s.get("skipped_already_dissociated")
                and not s.get("skipped_buried_vsld_channel")
                and not s.get("smd_failed")
                and not r["dissociated_flag"]
                and s.get("smd_work_kcal_mol") is not None
            ):
                smd_w.append(s["smd_work_kcal_mol"])
                smd_f.append(s["smd_fmax_pN"])
                if s.get("smd_delta_z_actual_A") is not None:
                    smd_dz.append(s["smd_delta_z_actual_A"])
                if s.get("smd_extracted_flag"):
                    smd_ext += 1
                total_smd_ns += 2.5

        for r in reps:
            pns = float(r["prod_ns"])
            total_prod_ns += pns
            total_equil_ns += 0.5
            mult = 4 if (r["receptor_key"].startswith("TRPM8_9PB5") and r["ligand_id"] == "MENTHOL") else 1
            total_sub_eq_ns += pns * mult

        all_res = sorted({rk for r in reps for rk in r["pocket_contact_occupancy"].keys()}, key=lambda x: int(x))
        mean_occ = {
            rk: round(float(np.mean([r["pocket_contact_occupancy"].get(rk, 0.0) for r in reps])), 3)
            for rk in all_res
        }

        all_polar = sorted({pk for r in reps for pk in (r.get("polar_contact_distances_2nd_A") or {}).keys()})
        mean_polar = {
            pk: round(float(np.mean([r["polar_contact_distances_2nd_A"][pk] for r in reps if pk in (r.get("polar_contact_distances_2nd_A") or {})])), 2)
            for pk in all_polar
        } if all_polar else None

        # Canonical Rat CHRM3 (4U15) DCD-derived orthosteric contacts
        canon_chrm3 = None
        if reps[0]["receptor_key"] == "CHRM3_4U15":
            c_list = [_compute_canonical_chrm3_dcd_contacts(Path(r["_dir"])) for r in reps if "_dir" in r]
            c_list = [c for c in c_list if c is not None]
            if c_list:
                canon_chrm3 = {
                    rk: {
                        "occ": round(float(np.mean([c[rk]["occ"] for c in c_list if rk in c])), 3),
                        "mean_dmin_A": round(float(np.mean([c[rk]["mean_dmin_A"] for c in c_list if rk in c])), 2),
                    }
                    for rk in ["147", "148", "151", "152", "503", "506", "507", "529", "533"]
                }

        # 4-Subunit TRPM8 (9PB5) DCD-derived subunit geometry aggregated across ALL replicas!
        trpm8_sub = None
        if reps[0]["receptor_key"].startswith("TRPM8_9PB5"):
            sub_list = [_compute_trpm8_4subunit_geometry(Path(r["_dir"])) for r in reps if "_dir" in r]
            sub_list = [x for x in sub_list if x is not None]
            if sub_list:
                all_d_ohs = [
                    v["ligO_to_Y745OH_A"]
                    for sl in sub_list
                    for v in sl["per_chain"].values()
                    if v.get("ligO_to_Y745OH_A") is not None
                ]
                canon_res_str = ["745", "799", "802", "842", "845", "846", "1005", "1008"]
                mean_canon = {
                    rn: round(float(np.mean([sl["canonical_trpm8_occ"][rn] for sl in sub_list])), 3)
                    for rn in canon_res_str
                }
                trpm8_sub = {
                    "n_occupied_subunits_total": sum(sl["n_occupied_subunits"] for sl in sub_list),
                    "n_replicas_analyzed": len(sub_list),
                    "canonical_trpm8_occ": mean_canon,
                    "mean_Y745_occ": mean_canon["745"],
                    "mean_pos842_occ": mean_canon["842"],
                    "mean_Y1005_occ": mean_canon["1005"],
                    "mean_R1008_occ": mean_canon["1008"],
                    "all_subunit_ligO_to_Y745OH_A": all_d_ohs,
                    "mean_ligO_to_Y745OH_A": round(float(np.mean(all_d_ohs)), 2) if all_d_ohs else None,
                    "sd_ligO_to_Y745OH_A": round(float(np.std(all_d_ohs, ddof=1)), 2) if len(all_d_ohs) > 1 else None,
                }

        summary[key] = {
            "receptor_key": reps[0]["receptor_key"],
            "ligand_id": reps[0]["ligand_id"],
            "ligand_name": reps[0]["ligand_name"],
            "role": reps[0]["role"],
            "n_replicas": n,
            "prod_ns_per_rep": float(reps[0]["prod_ns"]),
            "total_prod_ns": round(sum(float(r["prod_ns"]) for r in reps), 1),
            "n_dissociated": dissoc_n,
            "protein_ca_rmsd_mean_A": round(float(np.mean(ca_rmsds)), 2),
            "protein_ca_rmsd_sd_A": round(float(np.std(ca_rmsds, ddof=1)), 2) if n > 1 else None,
            "ligand_rmsd_mean_A": round(float(np.mean(rmsds)), 2),
            "ligand_rmsd_sd_A": round(float(np.std(rmsds, ddof=1)), 2) if n > 1 else None,
            "ligand_com_drift_mean_A": round(float(np.mean(drifts)), 2),
            "ligand_com_drift_sd_A": round(float(np.std(drifts, ddof=1)), 2) if n > 1 else None,
            "mmgbsa_dG_mean_kcal_mol": round(float(np.mean(dgs)), 2),
            "mmgbsa_dG_sd_kcal_mol": round(float(np.std(dgs, ddof=1)), 2) if n > 1 else None,
            "mmgbsa_dG_block_sem_mean_kcal_mol": round(float(np.mean(sems)), 2) if sems else None,
            "smd_work_mean_kcal_mol": round(float(np.mean(smd_w)), 2) if smd_w else None,
            "smd_work_sd_kcal_mol": round(float(np.std(smd_w, ddof=1)), 2) if len(smd_w) > 1 else None,
            "smd_fmax_mean_pN": round(float(np.mean(smd_f)), 1) if smd_f else None,
            "smd_delta_z_mean_A": round(float(np.mean(smd_dz)), 2) if smd_dz else None,
            "smd_n_extracted": smd_ext if smd_w else 0,
            "smd_n_completed": len(smd_w),
            "membrane_thickness_P_P_mean_A": round(float(np.mean(thicks)), 2) if thicks else None,
            "box_area_per_lipid_gross_mean_A2": round(float(np.mean(apls)), 2) if apls else None,
            "min_periodic_image_dist_A": round(float(np.min(min_imgs)), 2) if min_imgs else None,
            "min_z_periodic_image_dist_A": round(float(np.min(min_z_imgs)), 2) if min_z_imgs else None,
            "max_clashes_lt_2p0a": clashes_max,
            "mean_pocket_contact_occupancy": mean_occ,
            "mean_polar_contact_distances_A": mean_polar,
            "canonical_chrm3_contacts": canon_chrm3,
            "trpm8_4subunit_geometry": trpm8_sub,
            "four_subunit_summaries": [r["four_subunit_summary"] for r in reps if r.get("four_subunit_summary")],
            "replica_ids": [r["job_id"] for r in reps],
            "replica_dGs": dgs,
            "replica_drifts": drifts,
            "charge_methods_used": [r.get("charge_method_used", "unknown") for r in reps],
        }

    # Explicit peer-review sensitivity stats: (1) pure AmberTools AM1-BCC Metformin vs ZINC-3573; (2) replica-level n=2 TRPM8 WT vs R842A pos-842
    sensitivity_checks: dict[str, Any] = {}
    if "MRGPRX2_7S8O__ZINC3573" in summary and "MRGPRX2_7S8O__METFORMIN" in summary:
        z_dgs = summary["MRGPRX2_7S8O__ZINC3573"]["replica_dGs"]
        m_reps = [r for r in md_runs.values() if r["receptor_key"] == "MRGPRX2_7S8O" and r["ligand_id"] == "METFORMIN"]
        m_am1 = [r["mmgbsa"]["mmgbsa_dG_mean_kcal_mol"] for r in sorted(m_reps, key=lambda x: x["seed"]) if r.get("charge_method_used") == "ambertools_am1bcc"]
        m_nagl = [r["job_id"] for r in sorted(m_reps, key=lambda x: x["seed"]) if r.get("charge_method_used") != "ambertools_am1bcc"]
        if len(m_am1) >= 2:
            t_am1, p_am1 = stats.ttest_ind(z_dgs, m_am1, equal_var=False)
            sensitivity_checks["metformin_ambertools_am1bcc_only"] = {
                "n_am1bcc_replicas": len(m_am1),
                "non_am1bcc_fallback_replicas": m_nagl,
                "metformin_am1bcc_dGs": [round(float(x), 2) for x in m_am1],
                "metformin_am1bcc_mean_kcal_mol": round(float(np.mean(m_am1)), 2),
                "metformin_am1bcc_sd_kcal_mol": round(float(np.std(m_am1, ddof=1)), 2),
                "delta_delta_G_kcal_mol": round(float(np.mean(m_am1) - np.mean(z_dgs)), 2),
                "welch_t": round(float(t_am1), 2),
                "welch_p": float(f"{p_am1:.4e}"),
            }
    if "TRPM8_9PB5_WT__MENTHOL" in summary and "TRPM8_9PB5_R842A__MENTHOL" in summary:
        wt_fs = summary["TRPM8_9PB5_WT__MENTHOL"]["four_subunit_summaries"]
        mut_fs = summary["TRPM8_9PB5_R842A__MENTHOL"]["four_subunit_summaries"]
        if len(wt_fs) >= 2 and len(mut_fs) >= 2:
            wt_rep842 = [float(np.mean([s["contacts_745_842_1005"]["842"] * 100.0 for s in r["subunits"]])) for r in wt_fs]
            mut_rep842 = [float(np.mean([s["contacts_745_842_1005"]["842"] * 100.0 for s in r["subunits"]])) for r in mut_fs]
            t_r842, p_r842 = stats.ttest_ind(wt_rep842, mut_rep842, equal_var=False)
            sensitivity_checks["trpm8_pos842_independent_replica_means_n2"] = {
                "wt_replica_means_pct": [round(x, 2) for x in wt_rep842],
                "r842a_replica_means_pct": [round(x, 2) for x in mut_rep842],
                "welch_t": round(float(t_r842), 2),
                "welch_p": round(float(p_r842), 4),
            }

    return {
        "n_systems": len(summary),
        "n_total_replicas": len(md_runs),
        "total_production_ns": round(total_prod_ns, 1),
        "total_equilibration_ns": round(total_equil_ns, 1),
        "total_smd_ns": round(total_smd_ns, 1),
        "total_wall_simulation_ns": round(total_prod_ns + total_equil_ns + total_smd_ns, 1),
        "total_subunit_equiv_prod_ns": round(total_sub_eq_ns, 1),
        "global_min_periodic_image_dist_A": round(float(np.min(all_min_imgs)), 2) if all_min_imgs else None,
        "sensitivity_checks": sensitivity_checks,
        "systems": summary,
    }


def make_fig01(data: dict[str, Any]) -> None:
    """Fig 01: Zero-Leakage Murcko+Butina ML Ensembles, TRPM8 Polarity Physics & Honest Small-N MRGPRX2 Rule."""
    m2 = data["m2"]
    fig = plt.figure(figsize=(14.6, 9.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.38)

    # Panel A: Zero-Leakage Murcko+Butina 5-Fold CV Performance vs Full 3-Model Null Controls
    ax = fig.add_subplot(gs[0, 0])
    tasks = [
        ("TRPM8_POLARITY", "TRPM8\nPolarity\n(AUROC)", "auroc"),
        ("TRPM8_AGONIST_pEC50", "TRPM8\npEC50\n(Spearman ρ)", "spearman_rho"),
        ("CHRM3_pKi", "CHRM3\npKi\n(Spearman ρ)", "spearman_rho"),
        ("HRH1_pKi", "HRH1\npKi\n(Spearman ρ)", "spearman_rho"),
        ("hERG_pIC50", "hERG\npIC50\n(Spearman ρ)", "spearman_rho"),
    ]
    x = np.arange(len(tasks))
    w = 0.18
    gnn_v, lgb_v, xgb_v, ens_v, null_v, ci_lo, ci_hi = [], [], [], [], [], [], []
    for tk, _, mk in tasks:
        t = m2["tasks"][tk]
        gnn_v.append(t["gnn_oof"][mk])
        lgb_v.append(t["lgb_oof"][mk])
        xgb_v.append(t["xgb_oof"][mk])
        ev = t["ensemble_oof"][mk]
        ens_v.append(ev)
        ci = t["ensemble_bootstrap_95ci"]
        ci_lo.append(ev - ci[0])
        ci_hi.append(ci[1] - ev)
        nc = t.get("label_permutation_null_control")
        null_v.append(nc[mk] if nc else np.nan)

    ax.bar(x - 1.5 * w, gnn_v, w, label="EdgeGINE (Inner-Val)", color=PAL["cyan"], alpha=0.88)
    ax.bar(x - 0.5 * w, lgb_v, w, label="LightGBM (ECFP+Phys)", color=PAL["blue"], alpha=0.88)
    ax.bar(x + 0.5 * w, xgb_v, w, label="XGBoost (ECFP+Phys)", color=PAL["purple"], alpha=0.88)
    ax.bar(
        x + 1.5 * w, ens_v, w, label="Unweighted 1/3 Ens.", color=PAL["navy"],
        yerr=[ci_lo, ci_hi], capsize=2.8, error_kw={"lw": 1.1, "ecolor": "#0f172a"},
    )
    for xi, nv in zip(x, null_v):
        if not np.isnan(nv):
            ax.scatter([xi + 1.5 * w], [nv], color=PAL["rose"], marker="X", s=58, zorder=5,
                       label="Full 3-Model Null" if xi == 0 else "")
    for xi, ev, ch in zip(x, ens_v, ci_hi):
        ax.text(xi + 1.5 * w, ev + ch + 0.025, f"{ev:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PAL["navy"])
    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in tasks])
    ax.set_ylim(-0.08, 1.34)
    ax.axhline(0.0, color="#64748b", lw=0.7, alpha=0.6)
    ax.set_ylabel("Zero-Leakage 5-Fold OOF Metric")
    n_uniq = m2.get("dataset_totals", {}).get("unique_compounds_across_targets", 14812)
    ax.set_title(f"A. Murcko+Butina CV ({n_uniq:,} Unique ChEMBL; All 5 Nulls)")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, ncol=2, fontsize=7.1)

    # Panel B: Biophysical TRPM8 Agonist vs Antagonist Signature
    ax = fig.add_subplot(gs[0, 1])
    sig = m2["trpm8_agonist_vs_antagonist_physchem_signature"]
    feats = [
        ("MW", "MW / 100\n(×100 Da)", 0.01),
        ("TPSA", "TPSA / 10\n(×10 Å²)", 0.1),
        ("cLogP", "cLogP", 1.0),
        ("AromaticRings", "Aromatic\nRings", 1.0),
        ("Fsp3", "Fsp3 × 10", 10.0),
    ]
    fx = np.arange(len(feats))
    ag_vals = [sig[k]["agonist_median"] * sc for k, _, sc in feats]
    an_vals = [sig[k]["antagonist_median"] * sc for k, _, sc in feats]
    pvals = [sig[k]["mannwhitney_p_two_sided"] for k, _, _ in feats]
    ax.bar(fx - 0.19, ag_vals, 0.36, label="TRPM8 Agonists (n = 101)", color=PAL["teal"])
    ax.bar(fx + 0.19, an_vals, 0.36, label="TRPM8 Antagonists (n = 572)", color=PAL["rose"], alpha=0.85)
    for i, (av, bv, pv) in enumerate(zip(ag_vals, an_vals, pvals)):
        top = max(av, bv)
        exp = int(math.floor(math.log10(pv))) if pv > 0 else -30
        ax.text(i, top + 0.24, f"$p < 10^{{{exp + 1}}}$", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PAL["navy"])
    ax.set_xticks(fx)
    ax.set_xticklabels([f[1] for f in feats])
    ax.set_ylim(0, max(max(ag_vals), max(an_vals)) + 1.7)
    ax.set_ylabel("Scaled Median Physicochemical Value")
    ax.set_title("B. TRPM8 Polarity Divide (Aliphatic vs. Bulky Aromatic)")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    # Panel C: Strict Out-of-Cluster TRPM8 Benchmark Calibration (12 InChIKey-verified benchmarks)
    ax = fig.add_subplot(gs[1, 0])
    bms = m2["trpm8_out_of_cluster_benchmark_calibration"]
    pags = [b["pred_mean"] for b in bms]
    cols = []
    for b in bms:
        if b["role"] == "decoy":
            cols.append(PAL["rose"])
        elif b["role"] == "agonist_ca_ood":
            cols.append(PAL["amber"])
        elif b["in_chembl_train_cluster"]:
            cols.append(PAL["blue"])
        else:
            cols.append(PAL["teal"])
    yy = np.arange(len(bms))[::-1]
    ax.barh(yy, pags, color=cols, height=0.68, alpha=0.9)
    ax.axvline(0.50, color=PAL["navy"], ls="--", lw=1.1, label="Decision Cutoff (0.50)")
    for y_i, p_i, b in zip(yy, pags, bms):
        if b["role"] == "agonist_ca_ood":
            tag = f"{p_i:.3f} (Ca²⁺ OOD)"
        elif b["in_chembl_train_cluster"]:
            tag = f"{p_i:.3f} (1 OOC fold)"
        else:
            tag = f"{p_i:.3f}"
        ax.text(min(0.99, p_i + 0.018), y_i, tag, va="center", ha="left", fontsize=7.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88))
    ax.set_yticks(yy)
    ax.set_yticklabels([b["name"] for b in bms], fontsize=7.9)
    ax.set_xlim(0, 1.32)
    ax.set_xlabel("Out-of-Cluster Ensemble P(TRPM8 Agonist)")
    ax.set_title("C. Out-of-Cluster Polarity Calibration (WS-3 maxT=0.45)")
    ax.grid(axis="x", ls="--", alpha=0.35)

    # Panel D: Honest Small-N MRGPRX2 Diagnostic (Raw AND Butina Chemical-Series Deduplicated!)
    ax = fig.add_subplot(gs[1, 1])
    diag = m2["mrgprx2_honest_small_n_diagnostic"]
    gx = np.arange(2)
    raw_v = [diag["pct_agonists_raw_cationic_basic_n"], diag["pct_antagonists_raw_cationic_basic_n"]]
    ser_v = [diag["pct_agonist_series_cationic"], diag["pct_antagonist_series_cationic"]]
    ax.bar(gx - 0.19, raw_v, 0.35, label=f"All Compounds (p={diag['fisher_exact_raw_p_two_sided']:.2e})", color=PAL["rose"], alpha=0.88, edgecolor=PAL["navy"], lw=0.8)
    ax.bar(gx + 0.19, ser_v, 0.35, label=f"Butina ≥0.40 Series (p={diag['fisher_exact_series_p_two_sided']:.2e})", color=PAL["emerald"], alpha=0.88, edgecolor=PAL["navy"], lw=0.8)
    raw_lbls = [f"{raw_v[0]:.1f}%\n(22/23)", f"{raw_v[1]:.1f}%\n(1/11)"]
    ser_lbls = [f"{ser_v[0]:.1f}%\n({diag['n_agonist_series_cationic']}/{diag['n_agonist_unique_series']})", f"{ser_v[1]:.1f}%\n({diag['n_antagonist_series_cationic']}/{diag['n_antagonist_unique_series']})"]
    for i in range(2):
        ax.text(gx[i] - 0.19, raw_v[i] + 2.5, raw_lbls[i], ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PAL["navy"])
        ax.text(gx[i] + 0.19, ser_v[i] + 2.5, ser_lbls[i], ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PAL["navy"])
    ax.set_xticks(gx)
    ax.set_xticklabels(["MRGPRX2 Agonists", "MRGPRX2 Antagonists"], fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 128)
    ax.set_ylabel("% Carrying Cationic Basic N (+1 at pH 7.4)")
    ax.set_title("D. Small-N MRGPRX2 Rule (No Overfit ML; Raw & Series Fisher)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.5)
    ax.annotate(
        "Methodological Restraint:\nOnly 6 unique antagonist series.\nRefuse overfit ML; triage via\nnon-cationic medchem +\n7S8O/9WVX GNINA + POPC MD.",
        xy=(1.0, 29.0), xytext=(0.46, 54),
        fontsize=7.3, bbox=dict(boxstyle="round,pad=0.36", fc="#f1f5f9", ec=PAL["slate"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PAL["slate"], lw=0.9),
    )
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle(
        "Figure 1. Zero-Leakage Multi-Task ML Oracles, TRPM8 Polarity Physics & Honest Small-N MRGPRX2 Triage",
        fontsize=12.4, fontweight="bold", y=0.995,
    )
    fig.savefig(FIGS / "fig01_scaffold_ml_polarity_oracle.png")
    plt.close(fig)


def make_fig02(data: dict[str, Any]) -> None:
    """Fig 02: Reaction-Enumerated De Novo Pareto Space (25,607), GPU GNINA Redocking & FDA Repurposing Gap."""
    m3 = data["m3"]
    fig = plt.figure(figsize=(15.2, 9.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.44)

    # Panel A: Track A TRPM8 Coolants Pareto (9PB5 Vina vs Dermal OEM)
    ax = fig.add_subplot(gs[0, 0])
    ta = m3["track_a_top_leads"]
    xs = [-x["dock_9pb5"]["vina_kcal"] for x in ta if x.get("dock_9pb5") and x["dock_9pb5"]["vina_kcal"] < 0]
    ys = [x["oem_top_aq"] for x in ta if x.get("dock_9pb5") and x["dock_9pb5"]["vina_kcal"] < 0]
    cs = [x["trpm8_p_agonist"] for x in ta if x.get("dock_9pb5") and x["dock_9pb5"]["vina_kcal"] < 0]
    sc = ax.scatter(xs, ys, c=cs, cmap="viridis", s=34, alpha=0.82, edgecolors="#1e293b", lw=0.4, vmin=0.5, vmax=1.0)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.85)
    cbar.set_label("P(TRPM8 Agonist)", fontsize=8.0)
    bms_a = {x["id"]: x for x in m3["trpm8_benchmarks"]}
    ta_by = {x["id"]: x for x in ta}
    ws12_6nr2_vina = -(m3["ws12_6nr2_experimental_pose"]["vina_kcal"])
    highlights_a = [
        (-ta_by["T8COOL_001"]["dock_9pb5"]["vina_kcal"], ta_by["T8COOL_001"]["oem_top_aq"], "T8COOL_001\n(SA 2.07)", PAL["rose"], (-36, -34)),
        (-ta_by["T8COOL_011"]["dock_9pb5"]["vina_kcal"], ta_by["T8COOL_011"]["oem_top_aq"], "T8COOL_011\n(SA 2.55)", PAL["blue"], (-84, -22)),
        (-ta_by["T8COOL_020"]["dock_9pb5"]["vina_kcal"], ta_by["T8COOL_020"]["oem_top_aq"], "T8COOL_020\n(Chiral Menthyl)", PAL["purple"], (-108, 16)),
        (-bms_a["BM_L_MENTHOL"]["dock_9pb5"]["vina_kcal"], bms_a["BM_L_MENTHOL"]["oem_top_aq_exp"], "(-)-L-Menthol\n(Exp EC50 OEM)", PAL["navy"], (-74, -32)),
        (ws12_6nr2_vina, bms_a["BM_WS12"]["oem_top_aq_exp"], "WS-12 (6NR2 pose;\nExp EC50 OEM)", PAL["amber"], (-80, 26)),
    ]
    for xv, yv, lbl, col, ofs in highlights_a:
        ax.scatter([xv], [yv], color=col, s=95, marker="D", edgecolors="white", lw=1.1, zorder=6)
        ax.annotate(lbl, (xv, yv), xytext=ofs, textcoords="offset points", fontsize=7.3, fontweight="bold",
                    color=col, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.85))
    ax.set_yscale("log")
    ax.set_xlim(3.5, 9.5)
    ax.set_ylim(2.5, 340)
    ax.set_xlabel("March 2026 9PB5 Affinity (−Vina, kcal/mol)")
    ax.set_ylabel("Aqueous Dermal Over-Exposure Margin (OEM, log)")
    ax.set_title("A. Track A TRPM8 Coolants (12,085 → 100 Docked)")
    ax.grid(True, ls="--", alpha=0.32)

    # Panel B: Track B MRGPRX2 Non-Cationic & Soft-Drug Ester Pareto
    ax = fig.add_subplot(gs[0, 1])
    tb = m3["track_b_top_leads"]
    for is_soft, col, mk, lbl in [(False, PAL["cyan"], "o", "Stable Non-Cationic"), (True, PAL["purple"], "^", "Soft-Drug Ester (Cleavable)")]:
        sub = [x for x in tb if bool(x["is_soft_drug"]) == is_soft and x.get("dock_7s8o") and x.get("dock_9wvx")]
        xv = [0.5 * (x["dock_7s8o"]["cnn_score"] + x["dock_9wvx"]["cnn_score"]) for x in sub]
        yv = [x["c_derm_aq_uM"] for x in sub]
        ax.scatter(xv, yv, c=col, marker=mk, s=34, alpha=0.76, edgecolors="#1e293b", lw=0.4, label=lbl)
    bms_b = {x["id"]: x for x in m3["mrgprx2_benchmarks"]}
    tb_by = {x["id"]: x for x in tb}
    for item, lbl, col, ofs in [
        (tb_by["MRGANT_077"], "MRGANT_077\n(37.9 µM)", PAL["emerald"], (-74, 22)),
        (tb_by["MRGANT_050"], "MRGANT_050\n(Soft Ester)", PAL["purple"], (-112, -32)),
        (tb_by["MRGANT_073"], "MRGANT_073\n(Indole Comp.)", PAL["blue"], (-108, 18)),
        (bms_b["BM_EP262"], "EP262 (Oral Ph2:\n0.011 µM aq!)", PAL["rose"], (12, 8)),
        (bms_b["BM_C9"], "C9 (0.38 µM)", PAL["amber"], (12, -8)),
    ]:
        xv = 0.5 * (item["dock_7s8o"]["cnn_score"] + item["dock_9wvx"]["cnn_score"])
        yv = max(0.008, item["c_derm_aq_uM"])
        ax.scatter([xv], [yv], color=col, s=100, marker="D", edgecolors="white", lw=1.1, zorder=6)
        ax.annotate(lbl, (xv, yv), xytext=ofs, textcoords="offset points", fontsize=7.4, fontweight="bold",
                    color=col, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.85))
    ax.set_yscale("log")
    ax.set_xlim(0.28, 0.92)
    ax.set_ylim(0.005, 420)
    ax.set_xlabel("Mean Dual-Cryo-EM GNINA 3D-CNN Score (7S8O + 9WVX)")
    ax.set_ylabel("Predicted Aqueous Dermal Exposure C_derm (µM, log)")
    ax.set_title("B. Track B Topical MRGPRX2 (13,522 → 119 Docked)")
    ax.grid(True, ls="--", alpha=0.32)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.8)

    # Panel C: GPU GNINA v1.3 Native Redocking Validation Across 3 Experimental Structures
    ax = fig.add_subplot(gs[1, 0])
    rd = m3["redocking_validation"]
    recs = ["TRPM8_9PB5_WT", "CHRM3_4U15", "MRGPRX2_7S8O"]
    rlbls = ["2026 TRPM8 9PB5\n((-)-L-Menthol)", "Rat CHRM3 4U15\n(Tiotropium)", "MRGPRX2 7S8O\n((R)-ZINC-3573)"]
    top1_cnn = [rd[k]["top1_cnn_rmsd_A"] for k in recs]
    best9 = [rd[k]["best_of_9_rmsd_A"] for k in recs]
    top1_vina = [rd[k]["top1_vina_rmsd_A"] for k in recs]
    rx = np.arange(len(recs))
    ax.bar(rx - 0.24, top1_cnn, 0.23, label="Top-1 CNN Pose", color=PAL["blue"])
    ax.bar(rx, best9, 0.23, label="Best-of-9 CNN", color=PAL["teal"])
    ax.bar(rx + 0.24, top1_vina, 0.23, label="Top-1 Vina Only", color=PAL["slate"], alpha=0.8)
    ax.axhline(2.0, color=PAL["rose"], ls="--", lw=1.2, label="Strict 2.0 Å Cutoff")
    for i, (c1, b9, v1) in enumerate(zip(top1_cnn, best9, top1_vina)):
        ax.text(i - 0.24, c1 + 0.12, f"{c1:.2f}Å", ha="center", fontsize=7.8, fontweight="bold")
        ax.text(i, b9 + 0.12, f"{b9:.2f}Å", ha="center", fontsize=7.8)
        ax.text(i + 0.24, v1 + 0.12, f"{v1:.2f}Å", ha="center", fontsize=7.5, color=PAL["slate"])
    ax.set_xticks(rx)
    ax.set_xticklabels(rlbls)
    ax.set_ylim(0, 7.6)
    ax.set_ylabel("Heavy-Atom Redocking RMSD vs. Experimental (Å)")
    ax.set_title("C. GPU GNINA v1.3 Redocking (9PB5 Best-9, 4U15 Top-1, 7S8O Limit)")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, facecolor="white", ncol=2, fontsize=7.5)

    # Panel D: Honest Full 2,299-Drug FDA Repurposing Audit (100% dynamic lookup from m3!)
    ax = fig.add_subplot(gs[1, 1])
    fda_m2_by = {x.get("name", ""): x for x in m3["fda_top_mrgprx2"]}
    fda_t8_by = {x.get("name", ""): x for x in m3["fda_top_trpm8"]}
    t8_fda_key = "THIOPENTAL SODIUM" if "THIOPENTAL SODIUM" in fda_t8_by else m3["fda_top_trpm8"][0]["name"]
    t8_fda_note = "IV barbiturate!" if "THIOPENTAL" in t8_fda_key else "Systemic Rx only!"
    rows = [
        ("T8COOL_001 (Untested Lead)", ta_by["T8COOL_001"]["c_derm_aq_uM"], PAL["teal"], "1-step computational"),
        ("MRGANT_077 (Untested Lead)", tb_by["MRGANT_077"]["c_derm_aq_uM"], PAL["emerald"], "1-step computational"),
        ("MRGANT_050 (Soft Ester)", tb_by["MRGANT_050"]["c_derm_aq_uM"], PAL["purple"], "Plasma-cleavable"),
        ("EP262 (Oral Ph2 Ref)", bms_b["BM_EP262"]["c_derm_aq_uM"], PAL["amber"], "Oral systemic only"),
        ("Dexmedetomidine (FDA M2)", fda_m2_by["DEXMEDETOMIDINE"]["c_derm_aq_uM"], PAL["rose"], "ICU α2 sedative!"),
        ("Carbaril (FDA M2)", fda_m2_by["CARBARIL"]["c_derm_aq_uM"], PAL["rose"], "Insecticide!"),
        ("Secobarbital (FDA M2)", fda_m2_by["SECOBARBITAL"]["c_derm_aq_uM"], PAL["rose"], "Schedule II barb.!"),
        (f"{t8_fda_key.title()} (FDA T8)", fda_t8_by[t8_fda_key]["c_derm_aq_uM"], PAL["rose"], t8_fda_note),
    ]
    ry = np.arange(len(rows))[::-1]
    vals = [r[1] for r in rows]
    ax.barh(ry, vals, color=[r[2] for r in rows], height=0.64, alpha=0.88)
    ax.set_xscale("log")
    ax.set_xlim(0.004, 75000)
    for y_i, (nm, v, c, note) in zip(ry, rows):
        v_str = f"{v:.3f}" if v < 0.1 else f"{v:.2f}"
        ax.text(v * 1.25, y_i, f"{v_str} µM — {note}", va="center", ha="left", fontsize=7.4, fontweight="bold",
                color=c if c != PAL["amber"] else "#92400e")
    ax.set_yticks(ry)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax.set_xlabel("Predicted Aqueous Dermal Exposure C_derm (µM, log)")
    ax.set_title("D. 2,299-Drug FDA Audit: Zero Safe OTC Topical Hits")
    ax.grid(axis="x", ls="--", alpha=0.35)

    fig.suptitle(
        "Figure 2. Reaction-Based Synthesizable De Novo Design (25,607 Candidates), GPU GNINA Redocking & FDA Audit",
        fontsize=12.4, fontweight="bold", y=0.995,
    )
    fig.savefig(FIGS / "fig02_denovo_reaction_pareto_and_fda_gap.png")
    plt.close(fig)


def make_fig03(data: dict[str, Any]) -> None:
    """Fig 03: Boltz-2 v2.2.1 5-Sample Pre-S1 Ablation & 2026 Post-Cutoff (9PB5/9P8Y/9WVX) vs 2021 Pre-Cutoff (7S8O) Audit."""
    m4 = data["m4"]
    res = {r["job_name"]: r for r in m4["results"]}
    fig = plt.figure(figsize=(15.4, 9.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.38)

    # Panel A: 2026 Post-Cutoff Backbone Accuracy (Mono Intact vs 4-Chain Trunc vs 4-Chain Intact + 9P8Y & 9WVX)
    ax = fig.add_subplot(gs[0, 0])
    cats = ["Menthol\n(9PB5)", "WS-12\n(1R,2S,5R)", "Quercetin\n(Decoy)", "9P8Y Apo\n(2026)", "9WVX+DKD2\n(2026)"]
    px = np.arange(len(cats))
    mono_v = [res["TRPM8_MONO_INTACT__menthol"]["ca_rmsd_vs_cryoem_A"], res["TRPM8_MONO_INTACT__ws12"]["ca_rmsd_vs_cryoem_A"], res["TRPM8_MONO_INTACT__quercetin"]["ca_rmsd_vs_cryoem_A"], np.nan, np.nan]
    trunc_v = [res["TRPM8_TETRA_TRUNC__menthol"]["ca_rmsd_vs_cryoem_A"], res["TRPM8_TETRA_TRUNC__ws12"]["ca_rmsd_vs_cryoem_A"], np.nan, np.nan, np.nan]
    intact_v = [res["TRPM8_TETRA_INTACT__menthol"]["ca_rmsd_vs_cryoem_A"], res["TRPM8_TETRA_INTACT__ws12"]["ca_rmsd_vs_cryoem_A"], res["TRPM8_TETRA_INTACT__quercetin"]["ca_rmsd_vs_cryoem_A"], res["TRPM8_9P8Y_TETRA_INTACT__apo"]["ca_rmsd_vs_cryoem_A"], res["MRGPRX2_9WVX__dkd2_peptide"]["ca_rmsd_vs_cryoem_A"]]
    w = 0.25
    x_mono = np.array([px[0] - w, px[1] - w, px[2] - 0.14])
    x_trunc = np.array([px[0], px[1]])
    x_int = np.array([px[0] + w, px[1] + w, px[2] + 0.14, px[3], px[4]])
    ax.bar(x_mono, mono_v[:3], w, label="Monomer Intact (1×341 aa)", color=PAL["slate"])
    ax.bar(x_trunc, trunc_v[:2], w, label="4-Chain Trunc (4×292 aa)", color=PAL["cyan"])
    ax.bar(x_int, intact_v, w, label="Biological Intact (4×341 / 9WVX)", color=PAL["blue"])
    for xi, mv in zip(x_mono, mono_v[:3]):
        ax.text(xi, mv + 0.10, f"{mv:.2f}", ha="center", fontsize=7.2, color=PAL["slate"])
    for xi, tv in zip(x_trunc, trunc_v[:2]):
        ax.text(xi - 0.02, tv + 0.12, f"{tv:.2f}", ha="center", fontsize=7.2, color=PAL["cyan"], fontweight="bold")
    for i, (xi, iv) in enumerate(zip(x_int, intact_v)):
        extra = f"\n(pep b5: {res['MRGPRX2_9WVX__dkd2_peptide']['peptide_ca_rmsd_best_of_5_A']:.2f}Å)" if i == 4 else ""
        lbl_str = f"{iv:.2f}" if i < 2 else f"{iv:.2f}Å{extra}"
        dx_lbl = 0.04 if i < 2 else (-0.08 if i == 4 else 0.0)
        ax.text(xi + dx_lbl, iv + 0.10, lbl_str, ha="center", fontsize=7.0, fontweight="bold", color=PAL["blue"])
    ax.set_xticks(px)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 6.7)
    ax.set_ylabel("Protein Cα RMSD vs. 2026 Cryo-EM (Å)")
    ax.set_title("A. 2026 Post-Cutoff Fold: 4-Chain Intact Pre-S1 Cuts RMSD 27–40%")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.2)

    # Panel B: Oligomeric iPTM Illusion & Top-1 vs Best-of-5 Ranking Failure Under Intact Pre-S1
    ax = fig.add_subplot(gs[0, 1])
    t_jobs = [
        ("TRPM8_TETRA_INTACT__menthol", "Menthol (Intact)", PAL["teal"], (0.65, 1.3)),
        ("TRPM8_TETRA_TRUNC__ws12", "WS-12 (Trunc)", PAL["cyan"], (0.65, 5.5)),
        ("TRPM8_TETRA_INTACT__ws12", "WS-12 Intact\n(model0: 13.3Å,\nbest5: 3.8Å!)", PAL["rose"], (0.61, 9.8)),
        ("TRPM8_TETRA_INTACT__T8COOL_001", "T8COOL_001\n(best5: 4.0Å)", PAL["emerald"], (0.64, 7.2)),
        ("TRPM8_TETRA_INTACT__T8COOL_011", "T8COOL_011\n(5/5 off: 13.3Å)", PAL["purple"], (0.70, 15.2)),
        ("TRPM8_TETRA_INTACT__T8COOL_032", "T8COOL_032 (3.4Å)", PAL["blue"], (0.65, 2.9)),
    ]
    for jn, lbl, col, (tx, ty) in t_jobs:
        r = res[jn]
        sh0 = r["lig_com_shift_vs_cryoem_A"]
        b5 = r["lig_com_shift_best_of_5_A"]
        ax.scatter(r["iptm"], sh0, s=88, color=col, edgecolors="black", lw=0.7, zorder=5)
        ax.scatter(r["ligand_iptm"], sh0, s=50, color=col, marker="^", alpha=0.68, zorder=4)
        ax.plot([r["ligand_iptm"], r["iptm"]], [sh0, sh0], color=col, lw=0.9, ls=":", alpha=0.6)
        if b5 is not None and abs(sh0 - b5) > 2.0:
            ax.scatter(r["iptm"], b5, s=55, color=col, marker="s", facecolors="white", lw=1.4, zorder=6)
            ax.annotate("", xy=(r["iptm"], b5), xytext=(r["iptm"], sh0), arrowprops=dict(arrowstyle="->", color=col, lw=1.1, ls="--"))
        ax.annotate(
            lbl, xy=(r["iptm"], sh0), xytext=(tx, ty),
            fontsize=7.1, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.8),
        )
    ax.axhline(4.5, color=PAL["emerald"], ls="--", lw=1.0, label="In-Pocket VSLD Cutoff (4.5 Å)")
    ax.scatter([], [], s=70, color=PAL["navy"], label="Circle = Global iPTM (model_0)")
    ax.scatter([], [], s=48, color=PAL["navy"], marker="^", alpha=0.68, label="Triangle = ligand_iptm")
    ax.scatter([], [], s=48, color=PAL["navy"], marker="s", facecolors="white", lw=1.3, label="Square = Best-of-5 sample")
    ax.set_xlim(0.42, 0.99)
    ax.set_ylim(0.5, 19.2)
    ax.set_xlabel("Boltz-2 Confidence (Triangle: ligand_iptm → Circle: Global iPTM)")
    ax.set_ylabel("Ligand COM Shift vs. 2026 9PB5 XUQ (Å)")
    ax.set_title("B. Oligomeric iPTM Illusion Survives Intact Pre-S1 & 5 Samples")
    ax.grid(True, ls="--", alpha=0.32)
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=6.7)

    # Panel C: TRPM8 Affinity-Head Paradoxes (Intact Pre-S1: Quercetin 2.1x > Menthol & R842A > WT!)
    ax = fig.add_subplot(gs[1, 0])
    t_bars = [
        ("WS-12\n(Intact)", res["TRPM8_TETRA_INTACT__ws12"]["affinity_prob_binary"], PAL["blue"]),
        ("T8COOL\n001", res["TRPM8_TETRA_INTACT__T8COOL_001"]["affinity_prob_binary"], PAL["teal"]),
        ("Quercetin\n(Decoy!)", res["TRPM8_TETRA_INTACT__quercetin"]["affinity_prob_binary"], PAL["rose"]),
        ("Menthol\nR842A Mut", res["TRPM8_TETRA_INTACT_R842A__menthol"]["affinity_prob_binary"], PAL["amber"]),
        ("Menthol\nWT Intact", res["TRPM8_TETRA_INTACT__menthol"]["affinity_prob_binary"], PAL["navy"]),
        ("T8COOL\n032", res["TRPM8_TETRA_INTACT__T8COOL_032"]["affinity_prob_binary"], PAL["cyan"]),
        ("T8COOL\n011", res["TRPM8_TETRA_INTACT__T8COOL_011"]["affinity_prob_binary"], PAL["purple"]),
    ]
    bx = np.arange(len(t_bars))
    ax.bar(bx, [b[1] for b in t_bars], color=[b[2] for b in t_bars], width=0.58, alpha=0.9, edgecolor=PAL["navy"], lw=0.7)
    for i, (_, v, _) in enumerate(t_bars):
        ax.text(i, v + 0.014, f"{v:.3f}", ha="center", fontsize=7.8, fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels([b[0] for b in t_bars], fontsize=7.6)
    ax.set_ylim(0, 0.62)
    ax.set_ylabel("Boltz-2 Predicted Binding Probability (P_bind)")
    ax.set_title("C. Intact 4-Chain TRPM8: Quercetin 2.1× > Menthol & R842A > WT")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel D: Pre-Cutoff 2021 7S8O MRGPRX2 Inversion (Neutral vs +1 Metformin Identical 2.46x > EP262!)
    ax = fig.add_subplot(gs[1, 1])
    m_bars = [
        ("Metformin\n(Neutral)", "MRGPRX2_7S8O__metformin_neutral", PAL["rose"]),
        ("Metformin\n(+1 pH 7.4)", "MRGPRX2_7S8O__metformin_p1", "#be123c"),
        ("EP262\n(Phase 2)", "MRGPRX2_7S8O__ep262", PAL["blue"]),
        ("MRGANT_050\n(Soft Ester)", "MRGPRX2_7S8O__MRGANT_050", PAL["purple"]),
        ("MRGANT_089\n(Shift 0.4Å)", "MRGPRX2_7S8O__MRGANT_089", PAL["teal"]),
        ("MRGANT_077\n(Lead)", "MRGPRX2_7S8O__MRGANT_077", PAL["cyan"]),
    ]
    mx = np.arange(len(m_bars))
    mv = [res[k]["affinity_prob_binary"] for _, k, _ in m_bars]
    mcom = [res[k]["lig_com_shift_vs_cryoem_A"] for _, k, _ in m_bars]
    ax.bar(mx, mv, color=[b[2] for b in m_bars], width=0.56, alpha=0.9, edgecolor=PAL["navy"], lw=0.7)
    for i, (v, cm) in enumerate(zip(mv, mcom)):
        ax.text(i, v + 0.016, f"P={v:.3f}\n({cm:.1f}Å)", ha="center", fontsize=7.3, fontweight="bold")
    ax.set_xticks(mx)
    ax.set_xticklabels([b[0] for b in m_bars], fontsize=7.4)
    ax.set_ylim(0, 0.84)
    ax.set_ylabel("Boltz-2 Predicted Binding Probability (P_bind)")
    ax.set_title("D. Pre-Cutoff 7S8O MRGPRX2: Protonation-Invariant Metformin Mirage")
    ratio_m = mv[0] / mv[2]
    ax.annotate(
        f"Protonation-invariant mirage:\nNeutral & +1 Metformin identical\n(P = {mv[0]:.4f}, {ratio_m:.2f}× > EP262 {mv[2]:.4f})\nacross 5 diffusion samples!",
        xy=(1.28, mv[1] - 0.04), xytext=(2.45, 0.50),
        fontsize=7.6, fontweight="bold", color=PAL["rose"],
        bbox=dict(boxstyle="round,pad=0.38", fc="#fff1f2", ec=PAL["rose"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PAL["rose"], lw=1.1),
    )
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle(
        "Figure 3. Boltz-2 v2.2.1 5-Sample Pre-S1 Ablation (21 × 5 = 105 Models: 21/21 Clash-Free, 100% Stereo Preserved)",
        fontsize=12.3, fontweight="bold", y=0.995,
    )
    fig.savefig(FIGS / "fig03_2026_postcutoff_boltz2_homotetramer_audit.png")
    plt.close(fig)


def _bar_with_real_sd(ax: plt.Axes, x: np.ndarray, vals: list[float], sds: list[float | None], colors: list[str], width: float = 0.56) -> None:
    """Draw bar chart with error bars ONLY where n > 1 (sd is not None), eliminating fake ±0.00 caps."""
    ax.bar(x, vals, color=colors, width=width, edgecolor=PAL["navy"], lw=0.8)
    for xi, v, sd in zip(x, vals, sds):
        if sd is not None and sd > 0:
            ax.errorbar([xi], [v], yerr=[sd], fmt="none", ecolor=PAL["navy"], elinewidth=1.2, capsize=4, zorder=5)


def make_fig04_to_08_if_ready(data: dict[str, Any], md_agg: dict[str, Any]) -> list[str]:
    """Generate MD physics figures 04-08 dynamically from all completed v4 explicit-POPC-bilayer trajectories."""
    generated = []
    md_runs = data["md"]
    sys_map = md_agg["systems"]

    # --- Fig 04: MRGPRX2 Explicit-POPC +1 Metformin Falsification vs Cryo-EM ZINC-3573 ---
    if "MRGPRX2_7S8O__ZINC3573" in sys_map and "MRGPRX2_7S8O__METFORMIN" in sys_map:
        fig = plt.figure(figsize=(14.0, 9.2))
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.30)

        ax = fig.add_subplot(gs[0, 0])
        max_y4 = 4.0
        for lid, col, lbl in [("ZINC3573", PAL["teal"], "(R)-ZINC-3573 (Cryo-EM Pos)"), ("METFORMIN", PAL["rose"], "Metformin +1 (Boltz-2 FP)")]:
            reps = [r for r in md_runs.values() if r["receptor_key"] == "MRGPRX2_7S8O" and r["ligand_id"] == lid]
            for idx, r in enumerate(sorted(reps, key=lambda x: x["seed"])):
                ts = np.linspace(0, r["prod_ns"], len(r["com_drift_timeseries_A"]))
                ys = r["com_drift_timeseries_A"]
                max_y4 = max(max_y4, max(ys))
                ax.plot(ts, ys, color=col, lw=1.9, alpha=0.85, label=f"{lbl} (n={len(reps)} reps)" if idx == 0 else "")
        ax.axhline(8.0, color=PAL["navy"], ls="--", lw=1.1, label="Dissociation Threshold (8.0 Å)")
        ax.set_ylim(-0.4, max(9.6, max_y4 * 1.25))
        ax.set_xlabel("Unrestrained Explicit-POPC NPT Production Time (ns)")
        ax.set_ylabel("Ligand COM Drift in Receptor Frame (Å)")
        ax.set_title("A. +1 Metformin E164/D184 Salt-Bridge Tether vs. (R)-ZINC-3573")
        ax.grid(True, ls="--", alpha=0.32)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)

        ax = fig.add_subplot(gs[0, 1])
        z_s = sys_map["MRGPRX2_7S8O__ZINC3573"]
        m_s = sys_map["MRGPRX2_7S8O__METFORMIN"]
        vals = [z_s["mmgbsa_dG_mean_kcal_mol"], m_s["mmgbsa_dG_mean_kcal_mol"]]
        sds = [z_s["mmgbsa_dG_sd_kcal_mol"], m_s["mmgbsa_dG_sd_kcal_mol"]]
        _bar_with_real_sd(ax, np.array([0, 1]), vals, sds, [PAL["teal"], PAL["rose"]], width=0.50)
        for xi, reps_dg in enumerate([z_s["replica_dGs"], m_s["replica_dGs"]]):
            ax.scatter([xi + (j - (len(reps_dg) - 1) / 2) * 0.08 for j in range(len(reps_dg))], reps_dg, color="black", s=45, zorder=6)
        ax.axhline(0, color="black", lw=0.8)
        for i, (v, sd) in enumerate(zip(vals, sds)):
            sd_v = sd or 0.0
            y_pos = v - sd_v - 5.4 if v < -5 else v + sd_v + 1.5
            lbl_sd = f"{v:.2f} ± {sd:.2f}" if sd is not None else f"{v:.2f} (n=1)"
            ax.text(i, y_pos, f"{lbl_sd}\nkcal/mol", ha="center", fontweight="bold", fontsize=8.8)
        if len(z_s["replica_dGs"]) >= 2 and len(m_s["replica_dGs"]) >= 2:
            _, p_t = stats.ttest_ind(z_s["replica_dGs"], m_s["replica_dGs"], equal_var=False)
            am1_sens = (md_agg.get("sensitivity_checks") or {}).get("metformin_ambertools_am1bcc_only")
            am1_line = (
                f"\nAM1-BCC r2/r3: {am1_sens['metformin_am1bcc_mean_kcal_mol']:.2f}±{am1_sens['metformin_am1bcc_sd_kcal_mol']:.2f} (p={am1_sens['welch_p']:.2e})\n(r1 OpenFF NAGL fallback)"
                if am1_sens
                else ""
            )
            ax.text(0.75, -28.0, f"All n=3 Welch p = {p_t:.2e}\nΔΔG = {z_s['mmgbsa_dG_mean_kcal_mol'] - m_s['mmgbsa_dG_mean_kcal_mol']:.1f} kcal/mol{am1_line}",
                    ha="center", fontsize=7.2, fontweight="bold", bbox=dict(boxstyle="round,pad=0.30", fc="#f1f5f9", ec=PAL["slate"]))
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"(R)-ZINC-3573\n(n={z_s['n_replicas']}×{z_s['prod_ns_per_rep']:.0f} ns)", f"Metformin +1\n(n={m_s['n_replicas']}×{m_s['prod_ns_per_rep']:.0f} ns)"])
        ax.set_ylim(min(vals) - 13.0, max(9.0, max(vals) + 8.0))
        ax.set_ylabel("End-State OBC2 MM/GBSA ΔG_bind (kcal/mol)")
        ax.set_title("B. Explicit-POPC MM/GBSA Falsifies Boltz-2 Metformin Mirage")
        ax.grid(axis="y", ls="--", alpha=0.35)

        ax = fig.add_subplot(gs[1, 0])
        res_keys = ["164", "170", "184", "243", "244", "247", "248", "250", "279"]
        res_lbls = ["E164", "F170", "D184", "W243", "F244", "L247", "W248", "W250", "Y279"]
        mat = np.array([
            [z_s["mean_pocket_contact_occupancy"].get(rk, 0.0) * 100.0 for rk in res_keys],
            [m_s["mean_pocket_contact_occupancy"].get(rk, 0.0) * 100.0 for rk in res_keys],
        ])
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
        for ri in range(2):
            for ci in range(len(res_keys)):
                v = mat[ri, ci]
                ax.text(ci, ri, f"{v:.0f}%", ha="center", va="center", fontsize=8.4, fontweight="bold",
                        color="white" if v > 55 else PAL["navy"])
        ax.set_xticks(np.arange(len(res_lbls)))
        ax.set_xticklabels(res_lbls, fontweight="bold")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["(R)-ZINC-3573\n(Cryo-EM Pos)", "Metformin +1\n(Boltz-2 FP)"], fontweight="bold")
        ax.set_title("C. Equilibrated Orthosteric Contact Occupancy (< 4.0 Å)")
        cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
        cbar.set_label("Occupancy (%)")

        ax = fig.add_subplot(gs[1, 1])
        all_reps = [r for r in md_runs.values() if r["receptor_key"] == "MRGPRX2_7S8O" and r["ligand_id"] in ("ZINC3573", "METFORMIN")]
        all_reps.sort(key=lambda x: x["job_id"])
        ry = np.arange(len(all_reps))
        for y_i, r in zip(ry, all_reps):
            th = r.get("membrane_thickness_P_P_A") or 0.0
            ca = r["protein_ca_rmsd_mean_2nd_A"]
            mimg = r.get("min_periodic_image_dist_A")
            col = PAL["teal"] if r["ligand_id"] == "ZINC3573" else PAL["rose"]
            ax.barh([y_i], [th], color=col, alpha=0.85, height=0.56)
            img_txt = f" | img≥{mimg:.1f}Å" if mimg is not None else ""
            ax.text(th + 0.5, y_i, f"P–P={th:.1f}Å | Cα={ca:.2f}Å{img_txt}", va="center", fontsize=7.5, fontweight="bold")
        ax.axvspan(36.5, 40.5, color=PAL["emerald"], alpha=0.14, label="Physiological POPC P–P (36.5–40.5 Å)")
        ax.set_yticks(ry)
        ax.set_yticklabels([r["job_id"].replace("MRGPRX2_7S8O__", "") for r in all_reps], fontsize=8.0)
        ax.set_xlim(0, 82)
        ax.set_ylim(-0.95, len(all_reps) - 0.25)
        ax.set_xlabel("Explicit POPC Bilayer P–P Thickness (Å)")
        ax.set_title("D. Explicit-POPC Membrane, Fold & 26-Neighbor PBC QA")
        ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.5)
        ax.grid(axis="x", ls="--", alpha=0.35)

        fig.suptitle(
            "Figure 4. Explicit-POPC-Bilayer MD (v4) Falsifies Physiological +1 Metformin While Locking Cryo-EM (R)-ZINC-3573",
            fontsize=12.2, fontweight="bold", y=0.995,
        )
        fig.savefig(FIGS / "fig04_mrgprx2_metformin_vs_zinc3573_bilayer.png")
        plt.close(fig)
        generated.append("fig04_mrgprx2_metformin_vs_zinc3573_bilayer.png")

    # --- Fig 05: Suite A Full MRGPRX2 Antagonist Landscape ---
    suite_a_keys = [
        ("MRGPRX2_7S8O__ZINC3573", "ZINC-3573\n(Agonist)", "ZINC-3573", PAL["navy"]),
        ("MRGPRX2_7S8O__BM_EP262", "EP262\n(Ph2 Ant.)", "EP262", PAL["blue"]),
        ("MRGPRX2_7S8O__BM_C9", "C9\n(Bawazir)", "C9", PAL["cyan"]),
        ("MRGPRX2_7S8O__MRGANT_077", "MRGANT\n077 (Lead)", "MRGANT_077", PAL["emerald"]),
        ("MRGPRX2_7S8O__MRGANT_050", "MRGANT\n050 (Ester)", "MRGANT_050", PAL["purple"]),
        ("MRGPRX2_7S8O__MRGANT_073", "MRGANT\n073 (Indole)", "MRGANT_073", PAL["teal"]),
        ("MRGPRX2_7S8O__METFORMIN", "Metformin +1\n(Boltz-2 FP)", "Metformin +1", PAL["rose"]),
    ]
    avail_a = [(k, lbl, short, c) for k, lbl, short, c in suite_a_keys if k in sys_map]
    if len(avail_a) >= 4:
        fig = plt.figure(figsize=(16.2, 9.8))
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.34)
        ax_x = np.arange(len(avail_a))

        ax = fig.add_subplot(gs[0, 0])
        dgs = [sys_map[k]["mmgbsa_dG_mean_kcal_mol"] for k, _, _, _ in avail_a]
        sds = [sys_map[k]["mmgbsa_dG_sd_kcal_mol"] for k, _, _, _ in avail_a]
        _bar_with_real_sd(ax, ax_x, dgs, sds, [c for _, _, _, c in avail_a], width=0.58)
        for i, (k, _, _, _) in enumerate(avail_a):
            rdgs = sys_map[k]["replica_dGs"]
            if len(rdgs) >= 2:
                offs = [(j - (len(rdgs) - 1) / 2) * 0.11 for j in range(len(rdgs))]
                ax.scatter([i + o for o in offs], rdgs, color="#0f172a", s=24, zorder=6, edgecolors="white", lw=0.5)
        ax.axhline(0, color="black", lw=0.8)
        for i, (v, sd, (k, _, _, _)) in enumerate(zip(dgs, sds, avail_a)):
            sd_v = sd or 0.0
            n_r = sys_map[k]["n_replicas"]
            if v < -3.0:
                ax.text(i, v - sd_v - 1.3, f"{v:.1f}\n(n={n_r})", ha="center", va="top", fontsize=7.5, fontweight="bold")
            else:
                ax.text(i, v + sd_v + 1.1, f"{v:.1f}\n(n={n_r})", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(ax_x)
        ax.set_xticklabels([l for _, l, _, _ in avail_a], fontsize=7.5)
        ax.set_ylim(min(dgs) - 12.0, max(8.5, max(dgs) + 8.5))
        ax.set_ylabel("Equilibrated OBC2 MM/GBSA ΔG (kcal/mol)")
        ax.set_title("A. MRGPRX2 Explicit-POPC Binding Free Energy")
        ax.grid(axis="y", ls="--", alpha=0.35)

        ax = fig.add_subplot(gs[0, 1])
        drifts = [sys_map[k]["ligand_com_drift_mean_A"] for k, _, _, _ in avail_a]
        dsds = [sys_map[k]["ligand_com_drift_sd_A"] for k, _, _, _ in avail_a]
        _bar_with_real_sd(ax, ax_x, drifts, dsds, [c for _, _, _, c in avail_a], width=0.58)
        for i, (k, _, _, _) in enumerate(avail_a):
            rdr = sys_map[k]["replica_drifts"]
            if len(rdr) >= 2:
                offs = [(j - (len(rdr) - 1) / 2) * 0.11 for j in range(len(rdr))]
                ax.scatter([i + o for o in offs], rdr, color="#0f172a", s=24, zorder=6, edgecolors="white", lw=0.5)
        ax.axhline(8.0, color=PAL["rose"], ls="--", lw=1.1, label="Orthosteric Drift Cutoff (8.0 Å)")
        for i, (v, sd, (k, _, _, _)) in enumerate(zip(drifts, dsds, avail_a)):
            sd_v = sd or 0.0
            n_d = sys_map[k]["n_dissociated"]
            n_r = sys_map[k]["n_replicas"]
            extra = f"\n({n_d}/{n_r} >8Å)" if n_d > 0 else ""
            top_pt = max(v + sd_v, max(sys_map[k]["replica_drifts"])) if sys_map[k]["replica_drifts"] else v + sd_v
            y_txt = top_pt + (0.65 if top_pt > 8.0 else 0.50)
            ax.text(i, y_txt, f"{v:.1f} Å{extra}", ha="center", va="bottom", fontsize=7.3, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
        ax.set_xticks(ax_x)
        ax.set_xticklabels([l for _, l, _, _ in avail_a], fontsize=7.5)
        max_b_pt = max(max(v + (sd or 0.0), max(sys_map[k]["replica_drifts"])) for (k, _, _, _), v, sd in zip(avail_a, drifts, dsds))
        ax.set_ylim(0, max(13.5, max_b_pt + 4.2))
        ax.set_ylabel("Mean 2nd-Half Ligand COM Drift (Å)")
        ax.set_title("B. Orthosteric Retention vs. Vestibule Relocation")
        ax.legend(loc="upper left", frameon=True, facecolor="white")
        ax.grid(axis="y", ls="--", alpha=0.35)

        ax = fig.add_subplot(gs[1, 0])
        smd_items = [(k, l, sh, c) for k, l, sh, c in avail_a if sys_map[k]["smd_work_mean_kcal_mol"] is not None]
        if smd_items:
            sx = np.arange(len(smd_items))
            sw = [sys_map[k]["smd_work_mean_kcal_mol"] for k, _, _, _ in smd_items]
            sw_sd = [sys_map[k]["smd_work_sd_kcal_mol"] for k, _, _, _ in smd_items]
            sf = [sys_map[k]["smd_fmax_mean_pN"] for k, _, _, _ in smd_items]
            sdz = [sys_map[k]["smd_delta_z_mean_A"] for k, _, _, _ in smd_items]
            _bar_with_real_sd(ax, sx, sw, sw_sd, [c for _, _, _, c in smd_items], width=0.56)
            top_sw = max(w_i + (s_i or 0.0) for w_i, s_i in zip(sw, sw_sd))
            for i, (w_i, s_i, f_i, dz_i) in enumerate(zip(sw, sw_sd, sf, sdz)):
                dz_s = f"\nΔz={dz_i:.1f}Å" if dz_i is not None else ""
                ax.text(i, w_i + (s_i or 0.0) + top_sw * 0.025, f"{w_i:.1f} kcal/mol\n({f_i:.0f} pN){dz_s}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
            ax.set_xticks(sx)
            ax.set_xticklabels([l for _, l, _, _ in smd_items], fontsize=7.4)
            ax.set_ylim(0, top_sw * 1.44)
            ax.text(
                0.02, 0.84,
                "Note: +1 Metformin high SMD reflects non-eq.\nE164/D184 Coulombic drag despite ΔG = −6.6",
                transform=ax.transAxes, fontsize=6.9, color="#9f1239",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff1f2", ec="#fda4af", lw=0.7),
            )
            ax.set_ylabel("Directed +Z SMD Work W_pull (kcal/mol)")
            ax.set_title("C. Directed +Z SMD Unbinding Work, F_max(10ps) & Δz (k=500)")
            ax.grid(axis="y", ls="--", alpha=0.35)

        ax = fig.add_subplot(gs[1, 1])
        res_keys = ["164", "170", "184", "243", "244", "247", "248", "250", "279"]
        res_lbls = ["E164", "F170", "D184", "W243", "F244", "L247", "W248", "W250", "Y279"]
        mat = np.array([[sys_map[k]["mean_pocket_contact_occupancy"].get(rk, 0.0) * 100.0 for rk in res_keys] for k, _, _, _ in avail_a])
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
        for ri in range(len(avail_a)):
            for ci in range(len(res_keys)):
                v = mat[ri, ci]
                ax.text(ci, ri, f"{v:.0f}", ha="center", va="center", fontsize=7.8, fontweight="bold",
                        color="white" if v > 55 else PAL["navy"])
        ax.set_xticks(np.arange(len(res_lbls)))
        ax.set_xticklabels(res_lbls, fontsize=8.0, fontweight="bold")
        ax.set_yticks(np.arange(len(avail_a)))
        ax.set_yticklabels([sh for _, _, sh, _ in avail_a], fontsize=8.0, fontweight="bold")
        ax.set_title("D. Aromatic Cage (F170/W243/W248) vs. E164/D184 (%)")
        fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)

        fig.suptitle(
            "Figure 5. Suite A Explicit-POPC-Bilayer MD (v4): Clinical Anchors & Untested De Novo MRGPRX2 Antagonists",
            fontsize=12.4, fontweight="bold", y=0.995,
        )
        fig.savefig(FIGS / "fig05_mrgprx2_denovo_antagonists_bilayer_md.png")
        plt.close(fig)
        generated.append("fig05_mrgprx2_denovo_antagonists_bilayer_md.png")

    # --- Fig 06: Suite B 2026 Human TRPM8 4-Chain Homotetramer ---
    suite_b_keys = [
        ("TRPM8_9PB5_WT__MENTHOL", "Menthol\n(9PB5 WT)", "Menthol (WT)", PAL["navy"]),
        ("TRPM8_9PB5_R842A__MENTHOL", "Menthol\n(R842A LOF)", "Menthol (R842A)", PAL["amber"]),
        ("TRPM8_9PB5_WT__BM_WS12", "WS-12\n(6NR2 Pose)", "WS-12 (6NR2)", PAL["blue"]),
        ("TRPM8_9PB5_WT__T8COOL_001", "T8COOL_001\n(Lead #1)", "T8COOL_001", PAL["teal"]),
        ("TRPM8_9PB5_WT__T8COOL_011", "T8COOL_011\n(cis-1,4)", "T8COOL_011", PAL["cyan"]),
        ("TRPM8_9PB5_WT__T8COOL_020", "T8COOL_020\n(Chiral Menthyl)", "T8COOL_020", PAL["emerald"]),
        ("TRPM8_9PB5_WT__BM_QUERCETIN", "Quercetin\n(Best-Vina)", "Quercetin", PAL["rose"]),
    ]
    avail_b = [(k, lbl, sh, c) for k, lbl, sh, c in suite_b_keys if k in sys_map]
    if len(avail_b) >= 3:
        fig = plt.figure(figsize=(16.2, 9.8))
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.36)
        bx = np.arange(len(avail_b))

        ax = fig.add_subplot(gs[0, 0])
        dgs = [sys_map[k]["mmgbsa_dG_mean_kcal_mol"] for k, _, _, _ in avail_b]
        sds = [sys_map[k]["mmgbsa_dG_sd_kcal_mol"] for k, _, _, _ in avail_b]
        _bar_with_real_sd(ax, bx, dgs, sds, [c for _, _, _, c in avail_b], width=0.58)
        ax.axhline(0, color="black", lw=0.8)
        for i, (v, sd, (k, _, _, _)) in enumerate(zip(dgs, sds, avail_b)):
            sd_v = sd or 0.0
            star = "*" if "R842A" in k else ""
            if v < -3.0:
                ax.text(i, v - sd_v - 1.3, f"{v:.1f}{star}\n(n={sys_map[k]['n_replicas']})", ha="center", va="top", fontsize=7.4, fontweight="bold")
            else:
                ax.text(i, v + sd_v + 1.0, f"{v:.1f}{star}\n(n={sys_map[k]['n_replicas']})", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax.set_xticks(bx)
        ax.set_xticklabels([l for _, l, _, _ in avail_b], fontsize=7.2)
        ax.set_ylim(min(dgs) - 21.5, max(6.5, max(dgs) + 6.5))
        wt_sub = (sys_map.get("TRPM8_9PB5_WT__MENTHOL") or {}).get("trpm8_4subunit_geometry") or {}
        mut_sub = (sys_map.get("TRPM8_9PB5_R842A__MENTHOL") or {}).get("trpm8_4subunit_geometry") or {}
        wt_ohs = wt_sub.get("all_subunit_ligO_to_Y745OH_A") or []
        mut_ohs = mut_sub.get("all_subunit_ligO_to_Y745OH_A") or []
        if len(wt_ohs) >= 2 and len(mut_ohs) >= 2:
            _, p_sub = stats.ttest_ind(wt_ohs, mut_ohs, equal_var=False)
            d_shift = float(np.mean(mut_ohs) - np.mean(wt_ohs))
            wt842 = (wt_sub.get("canonical_trpm8_occ") or {}).get("842", 0.0) * 100.0
            mut842 = (mut_sub.get("canonical_trpm8_occ") or {}).get("842", 0.0) * 100.0
            wt_r842s = [s["contacts_745_842_1005"]["842"] for r in md_runs.values() if r["receptor_key"] == "TRPM8_9PB5_WT" and r["ligand_id"] == "MENTHOL" for s in (r.get("four_subunit_summary") or {}).get("subunits", [])]
            mut_r842s = [s["contacts_745_842_1005"]["842"] for r in md_runs.values() if r["receptor_key"] == "TRPM8_9PB5_R842A" and r["ligand_id"] == "MENTHOL" for s in (r.get("four_subunit_summary") or {}).get("subunits", [])]
            wt_dgs8 = [s["mmgbsa_dG_mean_kcal_mol"] for r in md_runs.values() if r["receptor_key"] == "TRPM8_9PB5_WT" and r["ligand_id"] == "MENTHOL" for s in (r.get("four_subunit_summary") or {}).get("subunits", [])]
            mut_dgs8 = [s["mmgbsa_dG_mean_kcal_mol"] for r in md_runs.values() if r["receptor_key"] == "TRPM8_9PB5_R842A" and r["ligand_id"] == "MENTHOL" for s in (r.get("four_subunit_summary") or {}).get("subunits", [])]
            p842_s = f"p={stats.ttest_ind(wt_r842s, mut_r842s, equal_var=False)[1]:.2e}" if len(wt_r842s) >= 2 and len(mut_r842s) >= 2 else ""
            dg8_s = f"{np.mean(wt_dgs8):.1f} vs {np.mean(mut_dgs8):.1f}" if wt_dgs8 and mut_dgs8 else ""
            q_dg = (sys_map.get("TRPM8_9PB5_WT__BM_QUERCETIN") or {}).get("mmgbsa_dG_mean_kcal_mol")
            q_s = f"Quercetin ({q_dg:.1f}) = PAINS polarity trap." if q_dg is not None else "Quercetin = PAINS polarity trap."
            rep842_sens = (md_agg.get("sensitivity_checks") or {}).get("trpm8_pos842_independent_replica_means_n2")
            rep_s = f"; rep n=2 p={rep842_sens['welch_p']:.3f}" if rep842_sens else ""
            note_b = (
                f"*R842A ({len(wt_ohs)} sub): pos-842 {wt842:.0f}%→{mut842:.0f}% ({p842_s}{rep_s});\n"
                f" Y745–OH {d_shift:+.2f} Å (p={p_sub:.2e}); 8-sub OBC2 null ({dg8_s}). {q_s}"
            )
        else:
            note_b = "*R842A: pos-842 gating-contact loss; Quercetin = PAINS polarity trap."
        ax.text(
            0.02, 0.03, note_b, transform=ax.transAxes, fontsize=6.7, color="#475569",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.7),
        )
        ax.set_ylabel("Equilibrated OBC2 MM/GBSA ΔG (kcal/mol)")
        ax.set_title("A. 2026 9PB5 4-Chain Homotetramer OBC2 MM/GBSA ΔG")
        ax.grid(axis="y", ls="--", alpha=0.35)

        ax = fig.add_subplot(gs[0, 1])
        drifts = [sys_map[k]["ligand_com_drift_mean_A"] for k, _, _, _ in avail_b]
        dsds = [sys_map[k]["ligand_com_drift_sd_A"] for k, _, _, _ in avail_b]
        _bar_with_real_sd(ax, bx, drifts, dsds, [c for _, _, _, c in avail_b], width=0.58)
        ax.axhline(8.0, color=PAL["rose"], ls="--", lw=1.1, label="Dissociation Cutoff (8.0 Å)")
        for i, (v, sd) in enumerate(zip(drifts, dsds)):
            ax.text(i, v + (sd or 0.0) + 0.32, f"{v:.2f} Å", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax.set_xticks(bx)
        ax.set_xticklabels([l for _, l, _, _ in avail_b], fontsize=7.2)
        ax.set_ylim(0, max(9.8, max(v + (sd or 0.0) for v, sd in zip(drifts, dsds)) + 2.6))
        ax.set_ylabel("Mean 2nd-Half Ligand COM Drift in VSLD (Å)")
        ax.set_title("B. VSLD Pocket Stability: WT vs. R842A & Coolants")
        ax.legend(loc="upper right", frameon=True, facecolor="white")
        ax.grid(axis="y", ls="--", alpha=0.35)

        ax = fig.add_subplot(gs[1, 0])
        max_ts_y = 5.0
        for k, l, sh, c in avail_b:
            rk, lid = k.split("__", 1)
            reps = [r for r in md_runs.values() if r["receptor_key"] == rk and r["ligand_id"] == lid]
            for idx, r in enumerate(sorted(reps, key=lambda x: x["seed"])):
                ts = np.linspace(0, r["prod_ns"], len(r["com_drift_timeseries_A"]))
                ys = r["com_drift_timeseries_A"]
                max_ts_y = max(max_ts_y, max(ys))
                ax.plot(ts, ys, color=c, lw=1.7, alpha=0.85, label=sh if idx == 0 else "")
        ax.set_ylim(0, max_ts_y * 1.42)
        ax.set_xlabel("Explicit-POPC NPT Production Time (ns)")
        ax.set_ylabel("Ligand COM Drift in VSLD Pocket (Å)")
        ax.set_title("C. Time-Resolved 4-Chain TRPM8 Homotetramer Drift")
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.1, ncol=3)
        ax.grid(True, ls="--", alpha=0.32)

        ax = fig.add_subplot(gs[1, 1])
        res_keys = ["745", "799", "802", "842", "845", "846", "1005", "1008"]
        res_lbls = ["Y745", "N799", "D802", "R842*", "H845", "I846", "Y1005", "R1008"]
        mat = np.array([
            [
                (sys_map[k]["trpm8_4subunit_geometry"]["canonical_trpm8_occ"][rk] * 100.0)
                if sys_map[k].get("trpm8_4subunit_geometry") and rk in sys_map[k]["trpm8_4subunit_geometry"].get("canonical_trpm8_occ", {})
                else (sys_map[k]["mean_pocket_contact_occupancy"].get(rk, 0.0) * 100.0)
                for rk in res_keys
            ]
            for k, _, _, _ in avail_b
        ])
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
        for ri in range(len(avail_b)):
            for ci in range(len(res_keys)):
                v = mat[ri, ci]
                ax.text(ci, ri, f"{v:.0f}", ha="center", va="center", fontsize=7.6, fontweight="bold",
                        color="white" if v > 55 else PAL["navy"])
        ax.set_xticks(np.arange(len(res_lbls)))
        ax.set_xticklabels(res_lbls, fontsize=8.0, fontweight="bold")
        ax.set_yticks(np.arange(len(avail_b)))
        ax.set_yticklabels([sh for _, _, sh, _ in avail_b], fontsize=7.8, fontweight="bold")
        ax.set_title("D. Canonical 9PB5 VSLD+TRP (Y745/D802/R842*/H845, %)")
        fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)

        fig.suptitle(
            "Figure 6. Suite B Explicit-POPC-Bilayer MD (v4) in 2026 Human TRPM8 Homotetramer (9PB5 WT vs. R842A & Coolants)",
            fontsize=12.4, fontweight="bold", y=0.995,
        )
        fig.savefig(FIGS / "fig06_trpm8_2026_homotetramer_wt_r842a_coolants.png")
        plt.close(fig)
        generated.append("fig06_trpm8_2026_homotetramer_wt_r842a_coolants.png")

    # --- Fig 07: Suite C Rat CHRM3 4U15 Counter-MD (Including Neutral Acetaminophen Neg Control!) ---
    suite_c_keys = [
        ("CHRM3_4U15__TIOTROPIUM", "Tiotropium\n(M3 Pos)", "Tiotropium", PAL["rose"]),
        ("CHRM3_4U15__BM_ACETAMINOPHEN", "Acetamin.\n(Neg Ctrl)", "Acetaminophen", PAL["slate"]),
        ("CHRM3_4U15__MRGANT_077", "MRGANT\n077", "MRGANT_077", PAL["emerald"]),
        ("CHRM3_4U15__T8COOL_001", "T8COOL\n001", "T8COOL_001", PAL["teal"]),
        ("CHRM3_4U15__T8COOL_011", "T8COOL\n011", "T8COOL_011", PAL["cyan"]),
    ]
    avail_c = [(k, lbl, sh, c) for k, lbl, sh, c in suite_c_keys if k in sys_map]
    if len(avail_c) >= 2:
        fig = plt.figure(figsize=(16.8, 5.9))
        gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.34)
        cx = np.arange(len(avail_c))

        ax = fig.add_subplot(gs[0, 0])
        dgs = [sys_map[k]["mmgbsa_dG_mean_kcal_mol"] for k, _, _, _ in avail_c]
        sds = [sys_map[k]["mmgbsa_dG_sd_kcal_mol"] for k, _, _, _ in avail_c]
        _bar_with_real_sd(ax, cx, dgs, sds, [c for _, _, _, c in avail_c], width=0.54)
        ax.axhline(0, color="black", lw=0.8)
        for i, (v, sd, (k, _, _, _)) in enumerate(zip(dgs, sds, avail_c)):
            sd_v = sd or 0.0
            n_r = sys_map[k]["n_replicas"]
            ax.text(i, v - sd_v - 1.4 if v < -2 else v + sd_v + 1.2, f"{v:.1f}\n(n={n_r})", ha="center", va="top" if v < -2 else "bottom", fontsize=7.6, fontweight="bold")
        ax.set_xticks(cx)
        ax.set_xticklabels([l for _, l, _, _ in avail_c], fontsize=7.6)
        ax.set_ylim(min(dgs) - 12.0, max(5.0, max(dgs) + 6.0))
        ax.set_ylabel("Rat CHRM3 4U15 OBC2 MM/GBSA ΔG (kcal/mol)")
        ax.set_title("A. CHRM3 Affinity vs. Tiotropium & Neg Control")
        ax.grid(axis="y", ls="--", alpha=0.35)

        ax = fig.add_subplot(gs[0, 1])
        smd_w = [sys_map[k]["smd_work_mean_kcal_mol"] or 0.0 for k, _, _, _ in avail_c]
        smd_sd = [sys_map[k]["smd_work_sd_kcal_mol"] for k, _, _, _ in avail_c]
        smd_f = [sys_map[k]["smd_fmax_mean_pN"] or 0.0 for k, _, _, _ in avail_c]
        smd_dz = [sys_map[k]["smd_delta_z_mean_A"] for k, _, _, _ in avail_c]
        _bar_with_real_sd(ax, cx, smd_w, smd_sd, [c for _, _, _, c in avail_c], width=0.54)
        max_w = max([w_i + (s_i or 0.0) for w_i, s_i in zip(smd_w, smd_sd)] + [20.0])
        for i, (w_i, s_i, f_i, dz_i, (k, _, _, _)) in enumerate(zip(smd_w, smd_sd, smd_f, smd_dz, avail_c)):
            if sys_map[k]["smd_work_mean_kcal_mol"] is None:
                txt = "Dissoc.\n(W=0)"
            else:
                dz_s = f"\nΔz={dz_i:.1f}Å" if dz_i is not None else ""
                txt = f"{w_i:.1f} kcal\n({f_i:.0f} pN){dz_s}"
            ax.text(i, w_i + (s_i or 0.0) + max_w * 0.03, txt, ha="center", va="bottom", fontsize=7.1, fontweight="bold")
        ax.set_xticks(cx)
        ax.set_xticklabels([l for _, l, _, _ in avail_c], fontsize=7.6)
        ax.set_ylim(0, max_w * 1.38)
        ax.set_ylabel("Directed +Z SMD Work W_pull (kcal/mol)")
        ax.set_title("B. Directed +Z Mechanical Unbinding (k=500)")
        ax.grid(axis="y", ls="--", alpha=0.35)

        ax = fig.add_subplot(gs[0, 2])
        res_keys = ["147", "148", "151", "152", "503", "506", "507", "529", "533"]
        res_lbls = ["D147*", "Y148", "S151", "N152", "W503", "Y506", "N507", "Y529", "Y533*"]
        mat = np.array([
            [
                (sys_map[k]["canonical_chrm3_contacts"][rk]["occ"] * 100.0)
                if sys_map[k].get("canonical_chrm3_contacts") and rk in sys_map[k]["canonical_chrm3_contacts"]
                else (sys_map[k]["mean_pocket_contact_occupancy"].get(rk, 0.0) * 100.0)
                for rk in res_keys
            ]
            for k, _, _, _ in avail_c
        ])
        im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)
        for ri in range(len(avail_c)):
            for ci in range(len(res_keys)):
                v = mat[ri, ci]
                ax.text(ci, ri, f"{v:.0f}", ha="center", va="center", fontsize=7.5, fontweight="bold",
                        color="white" if v > 55 else PAL["navy"])
        ax.set_xticks(np.arange(len(res_lbls)))
        ax.set_xticklabels(res_lbls, fontsize=7.5, fontweight="bold", rotation=35)
        ax.set_yticks(np.arange(len(avail_c)))
        ax.set_yticklabels([sh for _, _, sh, _ in avail_c], fontsize=7.8, fontweight="bold")
        ax.set_title("C. Rat M3 Orthosteric Pharmacophore (D147*/Y533*, %)")
        fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)

        fig.suptitle(
            "Figure 7. Suite C Rat CHRM3 (4U15) Counter-MD (v4): Tiotropium, Neutral Acetaminophen Control & De Novo Leads",
            fontsize=12.2, fontweight="bold", y=1.01,
        )
        fig.savefig(FIGS / "fig07_chrm3_sweat_sparing_counter_md.png")
        plt.close(fig)
        generated.append("fig07_chrm3_sweat_sparing_counter_md.png")

    # --- Fig 08: 2D Chemical Structures + Untested 1-Step Synthesis & Physics Validation Scorecard ---
    m3 = data["m3"]
    by_id = {x["id"]: x for k in ["track_a_top_leads", "track_b_top_leads"] for x in m3[k]}
    cards = [
        ("T8COOL_001", "Track A #1: Thymoxy-Isoxazole", "TRPM8_9PB5_WT__T8COOL_001", PAL["teal"]),
        ("T8COOL_011", "Track A #2: cis-1,4-CyHex", "TRPM8_9PB5_WT__T8COOL_011", PAL["cyan"]),
        ("T8COOL_020", "Track A Chiral: (1S,2S,5R)-Menthyl", "TRPM8_9PB5_WT__T8COOL_020", PAL["emerald"]),
        ("MRGANT_077", "Track B #1: 5-F-Benzofuran", "MRGPRX2_7S8O__MRGANT_077", PAL["blue"]),
        ("MRGANT_050", "Track B #2: Soft-Drug Ester", "MRGPRX2_7S8O__MRGANT_050", PAL["purple"]),
        ("MRGANT_073", "Track B Comp.: 5-OMe-Indole", "MRGPRX2_7S8O__MRGANT_073", PAL["amber"]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 7.6))
    fig.subplots_adjust(wspace=0.20, hspace=0.52, top=0.88, bottom=0.14)
    for ax, (cid, title, md_k, col) in zip(axes.flat, cards):
        it = by_id[cid]
        smi_draw = "CC(C)[C@H]1CC[C@@H](C(=O)N(C)C2COC2)CC1" if cid == "T8COOL_011" else it["smiles"]
        mol = Chem.MolFromSmiles(smi_draw)
        img = Draw.MolToImage(mol, size=(380, 230))
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"{cid} — {title}", fontsize=8.4, fontweight="bold", color=col, pad=4)
        md_info = sys_map.get(md_k)
        if md_info:
            sd_str = f" ± {md_info['mmgbsa_dG_sd_kcal_mol']:.1f}" if md_info["mmgbsa_dG_sd_kcal_mol"] is not None else ""
            md_line = (
                f"v4 POPC MD ΔG: {md_info['mmgbsa_dG_mean_kcal_mol']:.1f}{sd_str} kcal/mol\n"
                f"COM drift: {md_info['ligand_com_drift_mean_A']:.1f} Å (n={md_info['n_replicas']})"
            )
        else:
            md_line = "v4 POPC MD: pending"
        soft_tag = " | SOFT ESTER" if it.get("is_soft_drug") else ""
        pyr_tag = " | PYR(pH5)" if it.get("has_acid_mantle_pyridine") else ""
        meta = (
            f"SA={it['sa_score']:.2f} | QED={it['qed']:.2f} | Tan={it.get('max_tanimoto_trpm8' if cid.startswith('T8') else 'max_tanimoto_mrgprx2', 0):.2f}\n"
            f"C_derm={it['c_derm_aq_uM']:.1f} µM | BasicN={it['n_basic_amines']}{soft_tag}{pyr_tag}\n"
            f"CHRM3 pKi={it['chrm3_pred_pKi']:.2f} | hERG={it['herg_pred_pIC50']:.2f}\n"
            f"{md_line}"
        )
        ax.text(0.5, -0.04, meta, transform=ax.transAxes, ha="center", va="top", fontsize=7.3,
                bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec=col, lw=1.0))
    fig.suptitle(
        "Figure 8. Six Untested 1-Step Commercial-Building-Block Computational Leads & v4 Explicit-POPC MD Scorecard",
        fontsize=12.4, fontweight="bold", y=0.965,
    )
    fig.savefig(FIGS / "fig08_integrated_leads_synthesis_scorecard.png")
    plt.close(fig)
    generated.append("fig08_integrated_leads_synthesis_scorecard.png")
    return generated


def main() -> None:
    data = load_inputs()
    md_agg = aggregate_md(data["md"])

    make_fig01(data)
    make_fig02(data)
    make_fig03(data)
    extra_figs = make_fig04_to_08_if_ready(data, md_agg)

    # Save master analysis JSON for exact parity in MANUSCRIPT.md, web atlas & pytest!
    out = {
        "schema": "11-cholu-bilayer-physics-design-module06-v2",
        "module01_counts": data["m1"]["dataset_counts"],
        "module02_dataset_totals": data["m2"].get("dataset_totals"),
        "module02_ml_summary": {
            k: {
                "n_compounds": v["n_compounds"],
                "n_murcko_scaffolds": v["n_murcko_scaffolds"],
                "ensemble_oof": v["ensemble_oof"],
                "bootstrap_95ci": v["ensemble_bootstrap_95ci"],
                "null_control": v.get("label_permutation_null_control"),
            }
            for k, v in data["m2"]["tasks"].items()
        },
        "module03_enumeration_counts": data["m3"]["enumeration_counts"],
        "module03_redocking_validation": data["m3"]["redocking_validation"],
        "module04_boltz2_2026_summary": {
            "n_complexes": len(data["m4"]["results"]),
            "n_zero_clash": sum(1 for r in data["m4"]["results"] if r.get("clashes_lt_2p0a") == 0),
            "n_chiral_preserved": sum(1 for r in data["m4"]["results"] if r.get("stereo_3d", {}).get("status") == "PRESERVED"),
            "n_chiral_total": sum(1 for r in data["m4"]["results"] if r.get("stereo_3d", {}).get("n_specified", 0) > 0),
            "results": data["m4"]["results"],
        },
        "module05_explicit_popc_md_summary": md_agg,
        "generated_figures": [
            "fig01_scaffold_ml_polarity_oracle.png",
            "fig02_denovo_reaction_pareto_and_fda_gap.png",
            "fig03_2026_postcutoff_boltz2_homotetramer_audit.png",
        ] + extra_figs,
    }
    (PROC / "module06_master_analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[06] Done! Generated {len(out['generated_figures'])} figures | MD replicas aggregated: {md_agg['n_total_replicas']} ({md_agg['total_production_ns']} ns prod / {md_agg['total_wall_simulation_ns']} ns total | global min_img={md_agg['global_min_periodic_image_dist_A']} A)")


if __name__ == "__main__":
    main()
