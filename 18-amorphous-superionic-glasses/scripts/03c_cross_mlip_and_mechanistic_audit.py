#!/usr/bin/env python3
"""
Module 03c — Atomic-Scale Dual-Polyhedral Mechanistic Descriptor & Multi-MLIP
Cross-Architecture / Cross-Functional Force-Parity Engine (`18-amorphous-superionic-glasses`).

Quantifies the physical mechanisms governing amorphous superionicity & divalent trapping
on the exact 300 K quenched structures (`eq300K_*/*.extxyz`):
  1. Dual-Polyhedral Mixed-Ligand Shell Fraction: fraction of mobile carrier ions
     simultaneously coordinated by BOTH halide (F/Cl/Br/I) AND polyanion/oxo (O/H) ligands.
  2. Carrier Coordination Shannon Entropy (H_CN) & Bond-Length Baur Distortion Index (D_poly).
  3. Covalent Polyanion Retention Audit: verifies intact SO4, PO4, BO3, BF4, PF6, BH4, SiO3
     molecular units after high-temperature melt-quench (zero unphysical decomposition).
  4. Multi-Functional & Cross-Architecture Force/Stress Parity: compares per-atom forces
     (meV/A), force cosine similarity, and hydrostatic/shear stress (GPa) between
     MATPES-r2SCAN-L (meta-GGA), MATPES-r2SCAN-XL (large meta-GGA), OAM-L-omat (PBE/OMat24),
     and OAM-L-mpa (PBE/MPtrj+sAlex) on identical thermally perturbed 300 K glasses.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase.io import read as ase_read
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
CURATED = ROOT / "data" / "curated"
GPU_DIR = ROOT / "data" / "gpu_results"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

HALIDES = {"F", "Cl", "Br", "I"}
OXO_HYD = {"O", "H", "S", "Se"}
ALL_ANIONS = HALIDES | OXO_HYD
NETWORK_METALS = {"Zr", "Al", "Ti", "Zn", "Ta", "Nb", "Sc"}
# Shannon effective ionic radii (Angstroms) for true hard-sphere packing fraction (PF)
# & fractional free volume (1 - PF), distinct from mean atomic volume (V/atom).
SHANNON_RADII_A: dict[str, float] = {
    "Li": 0.76, "Na": 1.02, "K": 1.38, "Mg": 0.72, "Ca": 1.00, "Zn": 0.74,
    "Al": 0.535, "Zr": 0.72, "Ti": 0.605, "Ta": 0.64, "Nb": 0.64, "Sc": 0.745,
    "B": 0.11, "P": 0.17, "Si": 0.26,
    "O": 1.40, "F": 1.33, "Cl": 1.81, "Br": 1.96, "I": 2.20, "Se": 1.98, "H": 1.30,
    "S_sulfate": 0.12, "S_sulfide": 1.84,
}


def analyze_local_structure(atoms, carrier: str) -> dict[str, Any]:
    """Compute dual-polyhedral frustration, Baur distortion, true packing fraction, and intact polyanion metrics."""
    syms = atoms.get_chemical_symbols()
    dists = atoms.get_all_distances(mic=True)
    np.fill_diagonal(dists, 999.0)

    c_idx = [i for i, s in enumerate(syms) if s == carrier]
    hal_idx = [i for i, s in enumerate(syms) if s in HALIDES]
    oxo_idx = [i for i, s in enumerate(syms) if s in ("O", "H", "Se") or (s == "S" and "O" not in syms)]
    an_idx = sorted(set(hal_idx) | set(oxo_idx))

    # Carrier first-shell cutoff (element-appropriate)
    has_heavy_hal = ("Br" in syms) or ("I" in syms)
    c_cut = 3.45 if has_heavy_hal else 3.15
    if carrier == "Li":
        c_cut = 3.10 if has_heavy_hal else 2.85
    elif carrier == "Mg":
        c_cut = 3.15 if has_heavy_hal else 2.85
    elif carrier == "Ca":
        c_cut = 3.50 if has_heavy_hal else 3.20

    cns: list[int] = []
    mixed_oxo_hal_count = 0
    heteroanion_count = 0
    dual_poly_count = 0
    baur_carrier: list[float] = []
    nearest_carrier_anion: list[float] = []

    # Tag each anion as polyanion/oxo-linked (bonded to B/P/S/Si or oxo O/H) vs halide-network-linked
    poly_center_idx = [i for i, s in enumerate(syms) if s in ("B", "P", "S", "Si") and not (s == "S" and "O" not in syms)]
    net_metal_idx = [i for i, s in enumerate(syms) if s in NETWORK_METALS]
    anion_role: dict[int, set[str]] = {}
    for a in an_idx:
        roles: set[str] = set()
        if syms[a] in ("O", "H"):
            roles.add("oxo_poly")
        if poly_center_idx and np.min(dists[a, poly_center_idx]) <= 1.95:
            roles.add("oxo_poly")
        if syms[a] in ("Cl", "Br", "I") or (net_metal_idx and np.min(dists[a, net_metal_idx]) <= (3.15 if has_heavy_hal else 2.85)):
            if syms[a] in HALIDES:
                roles.add("halide_net")
        anion_role[a] = roles

    for i in c_idx:
        nbr_hal = [j for j in hal_idx if dists[i, j] <= c_cut]
        nbr_oxo = [j for j in oxo_idx if dists[i, j] <= c_cut]
        nbr_all = sorted(set(nbr_hal) | set(nbr_oxo))
        cns.append(len(nbr_all))
        if len(nbr_hal) >= 1 and len(nbr_oxo) >= 1:
            mixed_oxo_hal_count += 1
        distinct_an_species = {syms[j] for j in nbr_all}
        if len(distinct_an_species) >= 2:
            heteroanion_count += 1
        has_poly_lig = any("oxo_poly" in anion_role[j] for j in nbr_all)
        has_hal_lig = any("halide_net" in anion_role[j] for j in nbr_all)
        if has_poly_lig and has_hal_lig:
            dual_poly_count += 1
        if len(nbr_all) >= 2:
            ds = np.array([dists[i, j] for j in nbr_all], dtype=float)
            mean_d = float(np.mean(ds))
            baur_carrier.append(float(np.mean(np.abs(ds - mean_d)) / mean_d))
            nearest_carrier_anion.append(float(np.min(ds)))
        elif len(nbr_all) == 1:
            nearest_carrier_anion.append(float(dists[i, nbr_all[0]]))

    # Shannon coordination entropy H_CN
    if cns:
        cnt = Counter(cns)
        probs = np.array([v / len(cns) for v in cnt.values()], dtype=float)
        h_cn = float(max(0.0, -np.sum(probs * np.log(probs + 1e-12))))
        cn_mean = float(np.mean(cns))
        cn_std = float(np.std(cns))
        mixed_frac = float(mixed_oxo_hal_count / len(cns))
        hetero_frac = float(heteroanion_count / len(cns))
        dual_poly_frac = float(dual_poly_count / len(cns))
    else:
        h_cn, cn_mean, cn_std, mixed_frac, hetero_frac, dual_poly_frac = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    # Network-metal polyhedral distortion (Zr/Al/Ti/Zn/Ta/Nb)
    net_baur: list[float] = []
    net_cns: list[int] = []
    net_cut = 3.10 if has_heavy_hal else 2.85
    for i, s in enumerate(syms):
        if s in NETWORK_METALS:
            nbrs = [j for j in an_idx if dists[i, j] <= net_cut]
            net_cns.append(len(nbrs))
            if len(nbrs) >= 2:
                ds = np.array([dists[i, j] for j in nbrs], dtype=float)
                md = float(np.mean(ds))
                net_baur.append(float(np.mean(np.abs(ds - md)) / md))

    # Chemistry-specific covalent polyanion integrity check (v2.0 audit fix:
    # distinguishes BH4- [CN >= 3.5 @ 1.55 A] and BF4- [CN >= 3.5 @ 1.75 A] from BO3/B4O7 [CN >= 2.8 @ 1.75 A]!)
    polyanion_cns: dict[str, float] = {}
    polyanion_intact = True
    has_o = "O" in syms
    has_f = "F" in syms
    has_h = "H" in syms

    # S (SO4^2-)
    if "S" in syms and has_o:
        s_idx = [i for i, s in enumerate(syms) if s == "S"]
        o_idx = [j for j, s in enumerate(syms) if s == "O"]
        mean_cn = float(np.mean([int(np.sum(dists[i, o_idx] <= 1.80)) for i in s_idx]))
        polyanion_cns["S"] = round(mean_cn, 2)
        if mean_cn < 3.5:
            polyanion_intact = False

    # P (PO4^3- / PO3- / PF6-)
    if "P" in syms and (has_o or has_f):
        p_idx = [i for i, s in enumerate(syms) if s == "P"]
        if has_f and not has_o:
            lig_idx = [j for j, s in enumerate(syms) if s == "F"]
            mean_cn = float(np.mean([int(np.sum(dists[i, lig_idx] <= 1.85)) for i in p_idx]))
            polyanion_cns["P"] = round(mean_cn, 2)
            if mean_cn < 5.0:
                polyanion_intact = False
        else:
            lig_idx = [j for j, s in enumerate(syms) if s in ("O", "F")]
            mean_cn = float(np.mean([int(np.sum(dists[i, lig_idx] <= 1.85)) for i in p_idx]))
            polyanion_cns["P"] = round(mean_cn, 2)
            if mean_cn < 3.0:
                polyanion_intact = False

    # B (BH4- vs BF4- vs BO3/B4O7) + explicit B-Cl bonding, H2 evolution & O-H redox audit
    b_cl_bond_frac: float | None = None
    n_h2_bonds = 0
    n_oh_bonds = 0
    if has_h:
        h_idx = [j for j, s in enumerate(syms) if s == "H"]
        if len(h_idx) >= 2:
            hh = dists[np.ix_(h_idx, h_idx)]
            n_h2_bonds = int(np.sum(hh < 1.00) // 2)
        if has_o:
            o_idx_all = [j for j, s in enumerate(syms) if s == "O"]
            oh = dists[np.ix_(o_idx_all, h_idx)]
            n_oh_bonds = int(np.sum(oh < 1.15))
        if n_h2_bonds > 0 or n_oh_bonds > 0:
            polyanion_intact = False

    if "B" in syms:
        b_idx = [i for i, s in enumerate(syms) if s == "B"]
        cl_idx = [j for j, s in enumerate(syms) if s == "Cl"]
        if cl_idx:
            b_cl_bond_frac = round(float(np.mean([int(np.any(dists[i, cl_idx] <= 2.05)) for i in b_idx])), 4)
        if has_h and has_o:
            # Mixed BH4- + B2O3/borate glass: audit B-H subset separately from B-O subset
            h_idx = [j for j, s in enumerate(syms) if s == "H"]
            o_idx = [j for j, s in enumerate(syms) if s == "O"]
            bh_cns = [int(np.sum(dists[i, h_idx] <= 1.55)) for i in b_idx if int(np.sum(dists[i, h_idx] <= 1.55)) > 0]
            bo_cns = [int(np.sum(dists[i, o_idx] <= 1.75)) for i in b_idx if int(np.sum(dists[i, o_idx] <= 1.75)) > 0]
            if bh_cns:
                polyanion_cns["B_H"] = round(float(np.mean(bh_cns)), 2)
                if float(np.mean(bh_cns)) < 3.5:
                    polyanion_intact = False
            if bo_cns:
                polyanion_cns["B_O"] = round(float(np.mean(bo_cns)), 2)
                if float(np.mean(bo_cns)) < 2.8:
                    polyanion_intact = False
        elif has_h:
            h_idx = [j for j, s in enumerate(syms) if s == "H"]
            mean_cn = float(np.mean([int(np.sum(dists[i, h_idx] <= 1.55)) for i in b_idx]))
            polyanion_cns["B_H"] = round(mean_cn, 2)
            if mean_cn < 3.5:
                polyanion_intact = False
        elif has_f and not has_o:
            f_idx = [j for j, s in enumerate(syms) if s == "F"]
            mean_cn = float(np.mean([int(np.sum(dists[i, f_idx] <= 1.75)) for i in b_idx]))
            polyanion_cns["B_F"] = round(mean_cn, 2)
            if mean_cn < 3.5:
                polyanion_intact = False
        elif has_o or has_f:
            lig_idx = [j for j, s in enumerate(syms) if s in ("O", "F")]
            mean_cn = float(np.mean([int(np.sum(dists[i, lig_idx] <= 1.75)) for i in b_idx]))
            polyanion_cns["B"] = round(mean_cn, 2)
            if mean_cn < 2.8:
                polyanion_intact = False

    # Si (SiO3 / SiO4)
    if "Si" in syms and has_o:
        si_idx = [i for i, s in enumerate(syms) if s == "Si"]
        o_idx = [j for j, s in enumerate(syms) if s == "O"]
        mean_cn = float(np.mean([int(np.sum(dists[i, o_idx] <= 1.90)) for i in si_idx]))
        polyanion_cns["Si"] = round(mean_cn, 2)
        if mean_cn < 3.5:
            polyanion_intact = False

    # Carrier-carrier nearest-neighbor hopping distance
    if len(c_idx) >= 2:
        c_sub = dists[np.ix_(c_idx, c_idx)]
        min_cc = float(np.mean(np.min(c_sub, axis=1)))
    else:
        min_cc = float("nan")

    # Mean atomic volume (V/atom), carrier number density (n_carrier/A^3),
    # and true Shannon ionic packing fraction (PF) + fractional free volume (1 - PF).
    vol_cell = float(atoms.get_volume())
    vol_per_atom = vol_cell / len(atoms)
    n_carrier_per_A3 = len(c_idx) / vol_cell if vol_cell > 0 else 0.0
    ion_vol_sum = 0.0
    for s in syms:
        if s == "S":
            r_ion = SHANNON_RADII_A["S_sulfate"] if has_o else SHANNON_RADII_A["S_sulfide"]
        else:
            r_ion = SHANNON_RADII_A.get(s, 1.0)
        ion_vol_sum += (4.0 / 3.0) * math.pi * (r_ion ** 3)
    packing_frac = ion_vol_sum / vol_cell if vol_cell > 0 else 0.0
    frac_free_vol = 1.0 - packing_frac

    return {
        "carrier_CN_mean": round(cn_mean, 3),
        "carrier_CN_std": round(cn_std, 3),
        "carrier_CN_entropy": round(h_cn, 4),
        "carrier_mixed_ligand_frac": round(mixed_frac, 4),
        "carrier_heteroanion_frac": round(hetero_frac, 4),
        "carrier_dual_polyhedral_frac": round(dual_poly_frac, 4),
        "carrier_baur_distortion": round(float(np.mean(baur_carrier)) if baur_carrier else 0.0, 4),
        "carrier_min_anion_dist_A": round(float(np.mean(nearest_carrier_anion)) if nearest_carrier_anion else 0.0, 4),
        "carrier_nn_hop_dist_A": round(min_cc, 4) if not math.isnan(min_cc) else None,
        "network_CN_mean": round(float(np.mean(net_cns)) if net_cns else 0.0, 3),
        "network_baur_distortion": round(float(np.mean(net_baur)) if net_baur else 0.0, 4),
        "polyanion_CNs": json.dumps(polyanion_cns),
        "polyanion_intact": polyanion_intact,
        "n_H2_bonds": n_h2_bonds,
        "n_OH_bonds": n_oh_bonds,
        "b_cl_bond_frac": b_cl_bond_frac,
        "vol_per_atom_A3": round(vol_per_atom, 3),
        "n_carrier_per_A3": round(n_carrier_per_A3, 6),
        "packing_fraction": round(packing_frac, 4),
        "frac_free_volume": round(frac_free_vol, 4),
    }


def run_cross_mlip_force_parity(
    eq_dir: Path,
    candidate_ids: list[str],
    engines: list[str],
) -> pd.DataFrame:
    """
    Evaluate identical thermally perturbed 300 K quenched glasses across multiple
    independent universal MLIPs (meta-GGA r2SCAN-L vs r2SCAN-XL vs PBE OAM-L-omat vs OAM-L-mpa)
    and compute force RMSE (meV/A), force cosine similarity, and stress RMSE (GPa).
    """
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("mod03", ROOT / "scripts" / "03_gpu_mlip_melt_quench_engine.py")
    mod03 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod03)

    calcs = {eng: mod03.load_calculator(eng, device="cpu", n_threads=4) for eng in engines}
    ref_eng = engines[0]

    rows = []
    rng = np.random.default_rng(202612)
    for cid in candidate_ids:
        xyz = eq_dir / f"{cid}_300K.extxyz"
        if not xyz.exists():
            continue
        base_atoms = ase_read(str(xyz))
        # Apply realistic 0.04 A thermal rattle so forces are non-zero (~0.5-1.5 eV/A, realistic MD regime!)
        atoms_pert = base_atoms.copy()
        atoms_pert.positions += rng.normal(0.0, 0.04, size=atoms_pert.positions.shape)

        evals: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for eng, calc in calcs.items():
            a = atoms_pert.copy()
            a.calc = calc
            f = a.get_forces()
            s = a.get_stress(voigt=True) * 160.2176634  # GPa
            evals[eng] = (f, s)

        f_ref, s_ref = evals[ref_eng]
        f_ref_norm = float(np.sqrt(np.mean(f_ref ** 2))) * 1000.0
        for eng in engines[1:]:
            f_cmp, s_cmp = evals[eng]
            df = (f_ref - f_cmp) * 1000.0
            f_rmse = float(np.sqrt(np.mean(df ** 2)))
            f_mae = float(np.mean(np.abs(df)))
            cos_sim = float(np.sum(f_ref * f_cmp) / (np.linalg.norm(f_ref) * np.linalg.norm(f_cmp) + 1e-12))
            s_rmse = float(np.sqrt(np.mean((s_ref - s_cmp) ** 2)))
            p_diff = float(abs(np.mean(s_ref[:3]) - np.mean(s_cmp[:3])))
            rows.append({
                "candidate_id": cid,
                "ref_engine": ref_eng,
                "cmp_engine": eng,
                "ref_force_rms_meV_A": round(f_ref_norm, 2),
                "force_rmse_meV_A": round(f_rmse, 2),
                "force_mae_meV_A": round(f_mae, 2),
                "force_cosine_sim": round(cos_sim, 5),
                "stress_rmse_GPa": round(s_rmse, 4),
                "pressure_diff_GPa": round(p_diff, 4),
            })

    out_df = pd.DataFrame(rows)
    if len(out_df) > 0:
        out_df.to_csv(PROC / "cross_mlip_force_parity.csv", index=False)
        print(f"[03c] Saved cross-MLIP force parity ({len(out_df)} comparisons) -> cross_mlip_force_parity.csv")
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Mechanistic Descriptor & Cross-MLIP Force Parity Audit")
    parser.add_argument("--primary-engine", type=str, default="ilmlip_r2scan_l")
    parser.add_argument("--mode", type=str, default="screen30")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--run-force-parity", action="store_true")
    parser.add_argument("--parity-engines", type=str, default="ilmlip_r2scan_l,ilmlip_r2scan_xl,ilmlip_oam_l,ilmlip_oam_l_mpa")
    args = parser.parse_args()

    ckpt_dir = GPU_DIR / f"ckpt_{args.primary_engine}_{args.mode}_s{args.seed_offset}"
    eq_dir = GPU_DIR / f"eq300K_{args.primary_engine}_{args.mode}_s{args.seed_offset}"

    lib = pd.read_csv(CURATED / "amorphous_glass_library_96.csv")
    rows = []
    for _, r in lib.iterrows():
        cid = r["candidate_id"]
        xyz = eq_dir / f"{cid}_300K.extxyz"
        ck = ckpt_dir / f"{cid}.json"
        if not xyz.exists() or not ck.exists():
            continue
        d = json.loads(ck.read_text())
        if d.get("status") != "ok":
            continue
        atoms = ase_read(str(xyz))
        mech = analyze_local_structure(atoms, r["carrier_ion"])
        rows.append({
            "candidate_id": cid,
            "track": r["track"],
            "family": r["family"],
            "carrier_ion": r["carrier_ion"],
            "phase_state": r["phase_state"],
            "sigma_300K_best_mS_cm": d["sigma_300K_best_mS_cm"],
            "sigma_300K_method": d.get("sigma_300K_method"),
            "sigma_highestT_solid_mS_cm": d.get("sigma_highestT_solid_mS_cm"),
            "msd_highestT_solid_A2": d.get("msd_highestT_solid_A2"),
            "Ea_eV": d.get("arrhenius", {}).get("Ea_eV"),
            "K_VRH_GPa": d["elastic_300K"].get("K_VRH_GPa"),
            "G_VRH_GPa": d["elastic_300K"].get("G_VRH_GPa"),
            "density_300K_g_cm3": d["structure_qa_300K"].get("density_300K_g_cm3"),
            "S_q_over_N": d["structure_qa_300K"].get("S_q_over_N"),
            **mech,
        })

    mech_df = pd.DataFrame(rows)
    if len(mech_df) > 0:
        mech_df.to_csv(PROC / f"mechanistic_descriptors_{args.primary_engine}.csv", index=False)
        print(f"[03c] Computed local structural descriptors for {len(mech_df)} glasses -> mechanistic_descriptors_{args.primary_engine}.csv")
        intact_pct = 100.0 * mech_df["polyanion_intact"].mean()
        print(f"      Polyanion retention rate: {intact_pct:.1f}% ({mech_df['polyanion_intact'].sum()}/{len(mech_df)})")

    if args.run_force_parity and len(mech_df) > 0:
        # Select top 12 Na+ hits + top 4 divalent + 6 key calibration controls
        cal_ids = ["CAL_01_a_NaTaOCl4", "CAL_02_c_NaTaOCl4", "CAL_04_a_NaBF4_ZrCl4", "CAL_05_a_LiZrCl4_SO4", "CAL_10_c_Li6PS5Cl", "CAL_15_c_NaCl_NEG"]
        top_na = mech_df[mech_df["track"] == "Track1_Na_EarthAbundant"].sort_values("sigma_300K_best_mS_cm", ascending=False)["candidate_id"].head(12).tolist()
        top_div = mech_df[mech_df["track"] == "Track2_Divalent_Moonshot"].sort_values("sigma_300K_best_mS_cm", ascending=False)["candidate_id"].head(6).tolist()
        sel_ids = list(dict.fromkeys(cal_ids + top_na + top_div))
        engs = [e.strip() for e in args.parity_engines.split(",") if e.strip()]
        run_cross_mlip_force_parity(eq_dir, sel_ids, engs)


if __name__ == "__main__":
    main()
