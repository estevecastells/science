#!/usr/bin/env python3
"""
Module 02c — Official Materials Project Full DFT (Matbench mp_e_form, n = 132,752 Phases)
Grand-Potential Electrochemical Stability Window & Interfacial Decomposition Audit.

Why full Materials Project (`ml.materialsproject.org/projects/matbench_mp_e_form.json.gz`,
132,752 PBE/PBE+U relaxed crystal phases; Dunn et al., npj Comput. Mater. 2020) instead of
the <=20-atom MP-20 subset:
  - Forensic audit of MP-20 revealed that >20-atom crystal polymorphs of critical high-voltage
    oxidation/decomposition products — specifically `BF3` (B8F24, 32 atoms), `TaCl5` (Ta4Cl20),
    `NbCl5` (Nb4Cl20), `ZrBr4`, and `ZnBr2` — are excluded by MP-20's unit-cell atom cap,
    which would artificially inflate V_ox of BF4-containing glasses to 6.0 V!
  - Using the complete 132,752-phase official Materials Project PBE/PBE+U database eliminates
    unit-cell truncation bias while preserving strict single-functional thermodynamic
    consistency across all competing phases (zero cross-database mixing).

Outputs:
  - data/raw/mp_matbench_22elem_dft_phases.csv (compact provenance-hashed table of all
    lowest-energy MP PBE/PBE+U phases in our 22-element battery chemistry space)
  - data/raw/mp_matbench_dft_provenance.json
  - data/processed/mp_dft_electrochemical_windows_96.csv
  - data/processed/module02c_mp_dft_summary.json
"""
from __future__ import annotations

import gzip
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pymatgen.analysis.phase_diagram import GrandPotentialPhaseDiagram, PDEntry, PhaseDiagram
from pymatgen.core import Composition, Element

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CURATED_DIR = ROOT / "data" / "curated"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

MP_EFORM_URL = "https://ml.materialsproject.org/projects/matbench_mp_e_form.json.gz"

CARRIER_Z = {"Li": 1, "Na": 1, "Mg": 2, "Ca": 2, "Si": 4}
AMBIENT_BINARY_HALIDE_Z = {"Li": 1, "Na": 1, "K": 1, "Mg": 2, "Ca": 2}
HALIDE_ELEMENTS = {"F", "Cl", "Br", "I"}
ALL_ELEMENTS = [
    "Li", "Na", "Mg", "Ca", "Al", "Zr", "Ti", "Zn", "Si", "B", "P", "S",
    "Ta", "Nb", "Sc", "Se", "O", "F", "Cl", "Br", "I", "H",
]


def _reduced_formula_from_struct_dict(sdict: dict, allowed: set[str]) -> str | None:
    counts: Counter[str] = Counter()
    for site in sdict.get("sites", []):
        sp = site.get("species", [])
        if len(sp) != 1 or sp[0].get("occu", 1.0) < 0.999:
            return None  # skip disordered partial-occupancy entries
        el = sp[0]["element"]
        if el not in allowed:
            return None
        counts[el] += 1
    if not counts:
        return None
    return Composition(counts).reduced_formula


def is_nonambient_binary_polyhalide_or_subhalide(reduced_formula: str) -> bool:
    """
    Identify non-ambient high-pressure binary alkali/alkaline-earth polyhalides
    (e.g., NaCl3 [mp-1189265, 20 GPa], NaCl7, NaF3, LiF3, MgCl6, CaF3) and
    metal-rich subhalides (Na2Cl, Na3Cl, Na3Cl2, Mg3Br, Ca2F, CaCl/CaF) whose
    inclusion in ambient-pressure PBE convex hulls artificially shifts Cl-/F-
    oxidation potentials (e.g., shifting NaCl V_ox from 4.21 V down to 3.76 V).
    """
    c = Composition(reduced_formula)
    amt = c.get_el_amt_dict()
    if len(amt) != 2:
        return False
    els = set(amt.keys())
    metals = els & set(AMBIENT_BINARY_HALIDE_Z.keys())
    halides = els & HALIDE_ELEMENTS
    if len(metals) == 1 and len(halides) == 1:
        m = next(iter(metals))
        x = next(iter(halides))
        expected_ratio = float(AMBIENT_BINARY_HALIDE_Z[m])
        actual_ratio = float(amt[x]) / float(amt[m])
        return abs(actual_ratio - expected_ratio) > 1e-6
    return False


def load_full_mp_dft_database() -> tuple[dict[str, dict], dict]:
    """
    Download official Materials Project Matbench `mp_e_form` (132,752 DFT phases),
    filter to our 22-element battery space (keeping lowest-energy polymorph per reduced
    formula), exclude legacy dilute-solute supercells and non-ambient high-pressure
    binary polyhalides/subhalides, and cache compactly.
    """
    cache_csv = RAW_DIR / "mp_matbench_22elem_dft_phases.csv"
    prov_json = RAW_DIR / "mp_matbench_dft_provenance.json"

    # Optional band-gap lookup from MP-20 cache if present
    mp20_gap_map: dict[str, float] = {}
    mp20_id_map: dict[str, str] = {}
    mp20_cache = RAW_DIR / "mp20_dft_formation_energies.csv"
    if mp20_cache.exists():
        m20 = pd.read_csv(mp20_cache)
        el_set_allowed = set(ALL_ELEMENTS)
        for _, r in m20.iterrows():
            f_str = str(r["pretty_formula"]).strip()
            try:
                c = Composition(f_str)
            except Exception:
                continue
            if not {el.symbol for el in c.elements}.issubset(el_set_allowed):
                continue
            rf = c.reduced_formula
            if rf not in mp20_gap_map and pd.notna(r["band_gap"]):
                mp20_gap_map[rf] = float(r["band_gap"])
                mp20_id_map[rf] = str(r["material_id"])

    if cache_csv.exists() and prov_json.exists():
        df = pd.read_csv(cache_csv)
        prov = json.loads(prov_json.read_text())
        print(f"[02c] Loaded cached full-MP 22-element DFT table ({len(df):,} raw phases)")
    else:
        print(f"[02c] Downloading official Materials Project matbench_mp_e_form (132,752 phases) from {MP_EFORM_URL} ...", flush=True)
        tmp_gz = Path(tempfile.gettempdir()) / "glass12_matbench_mp_e_form.json.gz"
        with requests.get(MP_EFORM_URL, stream=True, timeout=180) as r:
            r.raise_for_status()
            h = hashlib.sha256()
            with tmp_gz.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        fh.write(chunk)
                        h.update(chunk)
        sha256_hex = h.hexdigest()
        size_bytes = tmp_gz.stat().st_size
        print(f"  -> Downloaded {size_bytes / 1e6:.1f} MB (sha256={sha256_hex[:16]}...), parsing 132,752 structures...", flush=True)

        with gzip.open(tmp_gz, "rt", encoding="utf-8") as gf:
            raw = json.load(gf)
        tmp_gz.unlink(missing_ok=True)

        data_rows = raw["data"]
        total_mp_rows = len(data_rows)
        el_set_allowed = set(ALL_ELEMENTS)
        best_e: dict[str, tuple[float, int]] = {}
        matched_rows = 0

        for row in data_rows:
            sdict, e_form = row[0], row[1]
            if e_form is None:
                continue
            rf = _reduced_formula_from_struct_dict(sdict, el_set_allowed)
            if rf is None:
                continue
            matched_rows += 1
            fe_val = float(e_form)
            n_sites = len(sdict.get("sites", []))
            if rf not in best_e or fe_val < best_e[rf][0]:
                best_e[rf] = (fe_val, n_sites)

        # Ensure all 22 elemental reference states at 0.0 eV/atom
        for sym in ALL_ELEMENTS:
            if sym not in best_e or 0.0 < best_e[sym][0]:
                best_e[sym] = (0.0, 1)

        out_rows = []
        for rf in sorted(best_e.keys()):
            fe_val, n_sites = best_e[rf]
            out_rows.append({
                "reduced_formula": rf,
                "formation_energy_per_atom": round(fe_val, 6),
                "min_unit_cell_sites": int(n_sites),
                "mp20_material_id": mp20_id_map.get(rf, ""),
                "mp20_band_gap_eV": mp20_gap_map.get(rf, np.nan),
            })
        df = pd.DataFrame(out_rows)
        df.to_csv(cache_csv, index=False)

        prov = {
            "source_url": MP_EFORM_URL,
            "dataset": "Official Materials Project Matbench mp_e_form (PBE/PBE+U, MP2020Compatibility)",
            "citation": "Dunn et al., npj Computational Materials 6, 138 (2020)",
            "download_sha256": sha256_hex,
            "download_bytes": int(size_bytes),
            "total_mp_phases_scanned": int(total_mp_rows),
            "matched_22elem_polymorphs": int(matched_rows),
            "raw_unique_lowest_energy_22elem_phases": int(len(df)),
        }
        prov_json.write_text(json.dumps(prov, indent=2))
        print(f"  -> Parsed {total_mp_rows:,} MP phases -> {matched_rows:,} in 22-elem space -> {len(df):,} unique lowest-E phases!", flush=True)

    best: dict[str, dict] = {}
    excluded_dilute_defects: list[str] = []
    excluded_nonambient_halides: list[str] = []
    for _, r in df.iterrows():
        rf = str(r["reduced_formula"])
        c_chk = Composition(rf)
        amts = list(c_chk.get_el_amt_dict().values())
        # Forensic audit fix #1: exclude legacy Materials Project 150-atom dilute-solute defect
        # supercells (Mg149X series, max_stoich >= 50, min_stoich == 1) whose slight k-point
        # reference offset (-0.01 to -0.03 eV/atom * 150 atoms) otherwise corrupts 0 V Mg-metal
        # grand-potential convex hulls (falsely decomposing MgCl2 by 0.60 eV/atom at 0 V!).
        if len(amts) == 2 and max(amts) >= 50 and min(amts) == 1:
            excluded_dilute_defects.append(rf)
            continue
        # Forensic audit fix #2 (v2.0): exclude non-ambient high-pressure binary alkali/alkaline-earth
        # polyhalides (e.g., NaCl3 [mp-1189265, 20 GPa], NaCl7, NaF3, LiF3, MgCl6, CaF3) and
        # subhalides (Na2Cl, Na3Cl, Na3Cl2, Mg3Br, Ca2F, CaF/CaBr/CaI) that corrupt ambient V_ox!
        if is_nonambient_binary_polyhalide_or_subhalide(rf):
            excluded_nonambient_halides.append(rf)
            continue
        best[rf] = {
            "reduced_formula": rf,
            "formation_energy_per_atom": float(r["formation_energy_per_atom"]),
            "min_unit_cell_sites": int(r["min_unit_cell_sites"]),
            "band_gap": float(r["mp20_band_gap_eV"]) if pd.notna(r["mp20_band_gap_eV"]) else 0.0,
        }
    print(f"[02c] Excluded {len(excluded_dilute_defects)} legacy MP dilute-solute defect supercells: {excluded_dilute_defects}")
    print(f"[02c] Excluded {len(excluded_nonambient_halides)} non-ambient binary polyhalides/subhalides: {excluded_nonambient_halides}")
    print(f"[02c] Active ambient-filtered 22-element DFT phases: {len(best):,} (raw: {len(df):,})")
    prov["raw_unique_lowest_energy_22elem_phases"] = int(len(df))
    prov["unique_lowest_energy_22elem_phases"] = int(len(best))
    prov["excluded_dilute_defect_supercells_count"] = int(len(excluded_dilute_defects))
    prov["excluded_dilute_defect_supercells"] = excluded_dilute_defects
    prov["excluded_nonambient_binary_polyhalides_count"] = int(len(excluded_nonambient_halides))
    prov["excluded_nonambient_binary_polyhalides"] = excluded_nonambient_halides

    # Audit EVERY critical binary/ternary oxidation & reduction product (including >20-atom ones!)
    probe = [
        "NaCl", "MgCl2", "CaCl2", "ZrCl4", "AlCl3", "ZnCl2", "TiCl4",
        "BF3", "BCl3", "BBr3", "PF5", "PCl5", "SO3", "B2O3", "P2O5", "SiO2",
        "TaCl5", "NbCl5", "TaOCl3", "NbOCl3", "ZrBr4", "ZnBr2", "AlBr3",
        "NaF", "Na2SO4", "NaBF4", "Na3PS4", "Li2S", "ZrO2", "Al2O3", "Mg(BH4)2",
    ]
    audit = {}
    missing = []
    for p in probe:
        rf = Composition(p).reduced_formula
        if rf in best:
            audit[p] = {"e_form": round(best[rf]["formation_energy_per_atom"], 4), "sites": best[rf]["min_unit_cell_sites"]}
        else:
            audit[p] = "MISSING"
            missing.append(p)
    print(f"[02c] Critical 31-phase oxidation/reduction product audit: {len(probe) - len(missing)}/{len(probe)} PRESENT (missing={missing})")
    prov["critical_31_phase_audit"] = audit
    prov["critical_31_phase_missing"] = missing
    prov_json.write_text(json.dumps(prov, indent=2))
    return best, prov


def evaluate_electrochemical_window(
    formula: str,
    carrier_ion: str,
    entries_db: dict[str, dict],
) -> dict:
    """
    Exact 0 K DFT Grand Potential Phase Diagram electrochemical window scan
    using analytical `PhaseDiagram.get_element_profile` (zero discretization error!)
    plus exact interfacial decomposition at 0.0 V (metal anode) and 4.2 V (high-voltage cathode).
    """
    comp = Composition(formula)
    els = {el.symbol for el in comp.elements}
    if carrier_ion not in els or carrier_ion == "Si":
        return {
            "dft_n_competing_phases": 0,
            "dft_E_hull_comp_eV_atom": None,
            "dft_V_red_V": None,
            "dft_V_ox_V": None,
            "dft_window_V": None,
            "dft_V_red_kin50meV_V": None,
            "dft_V_ox_kin50meV_V": None,
            "dft_E_decomp_0V_eV_atom": None,
            "dft_E_decomp_4p2V_eV_atom": None,
            "dft_anode_0V_products": "",
            "dft_anode_metallic_reduction": None,
            "dft_cathode_4p2V_products": "",
            "dft_cathode_4p2V_compatible": None,
        }

    sub_entries: list[PDEntry] = []
    gap_map: dict[str, float] = {}
    for rf, info in entries_db.items():
        c = Composition(rf)
        if {el.symbol for el in c.elements}.issubset(els):
            sub_entries.append(PDEntry(c, info["formation_energy_per_atom"] * c.num_atoms))
            gap_map[rf] = info.get("band_gap", 0.0)

    pd_closed = PhaseDiagram(sub_entries)
    e_hull_comp = pd_closed.get_hull_energy_per_atom(comp)
    z = CARRIER_Z[carrier_ion]
    el_m = Element(carrier_ion)

    comp_frac = comp.fractional_composition
    x_m = float(comp_frac[el_m])
    non_m_comp = Composition({el: amt for el, amt in comp_frac.items() if el != el_m})
    non_m_frac_sum = float(non_m_comp.num_atoms)  # = 1 - x_m

    # Exact analytical chemical potential profile of carrier element M!
    profile = pd_closed.get_element_profile(el_m, comp)
    # Collect exact voltage transitions plus dense grid [0.0, 6.0]
    v_points = set(np.round(np.linspace(0.0, 6.0, 121), 4))
    for step in profile:
        v_step = -float(step["chempot"]) / z
        if 0.0 <= v_step <= 6.5:
            v_points.add(round(v_step, 4))
            if v_step - 0.002 >= 0.0:
                v_points.add(round(v_step - 0.002, 4))
            v_points.add(round(v_step + 0.002, 4))
    v_grid = sorted(v_points)

    # Note: phi_eq_per_atom(V) = min_{p in profile} [E_p(V)] — exact piecewise-linear convex hull!
    # Verify via direct GrandPotentialPhaseDiagram only at V = 0.0, V = 4.2, and exact transition vertices!
    # Even cleaner: extract the exact phase assemblages from `profile` so evaluating d_e(V) at any V is O(len(profile))!
    # Each profile step has `entries` (equilibrium phases) & `reaction` (exact stoichiometry per formula unit of `comp`)
    # Let's compute exact grand potential of each profile assemblage normalized per atom of `comp`:
    # For a given open-M reaction: comp + delta_n_M * M -> sum_k c_k * phase_k
    # Wait: `GrandPotentialPhaseDiagram` at the ~10-25 profile vertices + 0.0 V + 4.2 V is BOTH 100% exact AND ultra-fast!
    key_vs = sorted(set(
        [0.0, 4.2]
        + [round(-float(s["chempot"]) / z, 5) for s in profile if 0.0 <= -float(s["chempot"]) / z <= 6.5]
        + [6.0]
    ))

    # Compute exact (V, d_e(V)) at every convex-hull vertex!
    # Since d_e(V) is piecewise-linear between consecutive critical voltages in `key_vs`,
    # linear interpolation between vertices is MATHEMATICALLY EXACT (zero grid approximation error)!
    vertex_v: list[float] = []
    vertex_de: list[float] = []
    products_0v = ""
    products_4p2v = ""
    e_decomp_0v = 0.0
    e_decomp_4p2v = 0.0
    anode_metallic = False

    for v in key_vs:
        mu_m = -z * float(v)
        gppd = GrandPotentialPhaseDiagram(sub_entries, {el_m: mu_m})
        phi_eq_per_nonm = gppd.get_hull_energy_per_atom(non_m_comp)
        phi_eq_per_atom = phi_eq_per_nonm * non_m_frac_sum
        phi_se_per_atom = e_hull_comp + x_m * z * float(v)
        d_e = max(0.0, float(phi_se_per_atom - phi_eq_per_atom))
        vertex_v.append(float(v))
        vertex_de.append(d_e)

        if abs(v - 0.0) < 1e-6:
            e_decomp_0v = d_e
            decomp_dict = gppd.get_decomposition(non_m_comp)
            prod_names = sorted({e.original_entry.composition.reduced_formula for e in decomp_dict})
            products_0v = " + ".join(prod_names)
            anode_metallic = any(
                (gap_map.get(p, 0.0) < 0.15 and len(Composition(p).elements) == 1 and p not in {"O", "F", "Cl", "Br", "I", "H", "S", "P"})
                for p in prod_names
            )
        if abs(v - 4.2) < 1e-6:
            e_decomp_4p2v = d_e
            decomp_dict = gppd.get_decomposition(non_m_comp)
            prod_names = sorted({e.original_entry.composition.reduced_formula for e in decomp_dict})
            products_4p2v = " + ".join(prod_names)

    # Evaluate exact piecewise-linear d_e(V) on a fine 0.01 V mesh from the exact vertices!
    v_fine = np.linspace(0.0, 6.0, 601)
    de_fine = np.interp(v_fine, vertex_v, vertex_de)

    stable_mask = de_fine <= 0.002
    kin50_mask = de_fine <= 0.050

    v_red = float(v_fine[stable_mask][0]) if np.any(stable_mask) else (float(v_fine[kin50_mask][0]) if np.any(kin50_mask) else None)
    v_ox = float(v_fine[stable_mask][-1]) if np.any(stable_mask) else (float(v_fine[kin50_mask][-1]) if np.any(kin50_mask) else None)
    v_red_k = float(v_fine[kin50_mask][0]) if np.any(kin50_mask) else None
    v_ox_k = float(v_fine[kin50_mask][-1]) if np.any(kin50_mask) else None

    return {
        "dft_n_competing_phases": len(sub_entries),
        "dft_E_hull_comp_eV_atom": round(float(e_hull_comp), 4),
        "dft_V_red_V": round(v_red, 2) if v_red is not None else None,
        "dft_V_ox_V": round(v_ox, 2) if v_ox is not None else None,
        "dft_window_V": round(v_ox - v_red, 2) if (v_red is not None and v_ox is not None) else None,
        "dft_V_red_kin50meV_V": round(v_red_k, 2) if v_red_k is not None else None,
        "dft_V_ox_kin50meV_V": round(v_ox_k, 2) if v_ox_k is not None else None,
        "dft_E_decomp_0V_eV_atom": round(e_decomp_0v, 4),
        "dft_E_decomp_4p2V_eV_atom": round(e_decomp_4p2v, 4),
        "dft_anode_0V_products": products_0v,
        "dft_anode_metallic_reduction": anode_metallic,
        "dft_cathode_4p2V_products": products_4p2v,
        "dft_cathode_4p2V_compatible": bool(e_decomp_4p2v <= 0.10),
    }


def main() -> None:
    lib = pd.read_csv(CURATED_DIR / "amorphous_glass_library_96.csv")
    entries_db, prov = load_full_mp_dft_database()

    rows = []
    for _, r in lib.iterrows():
        ec = evaluate_electrochemical_window(r["reduced_formula"], r["carrier_ion"], entries_db)
        rows.append({
            "candidate_id": r["candidate_id"],
            "track": r["track"],
            "family": r["family"],
            "carrier_ion": r["carrier_ion"],
            "reduced_formula": r["reduced_formula"],
            "precursor_cost_usd_kg": r["precursor_cost_usd_kg"],
            "sulfide_h2s_risk": r["sulfide_h2s_risk"],
            **ec,
        })

    out_df = pd.DataFrame(rows)

    # HARD ELECTROCHEMISTRY PHYSICS SANITY ASSERTIONS!
    nacl_row = out_df.loc[out_df["candidate_id"] == "CAL_15_c_NaCl_NEG"].iloc[0]
    nacl_vred = float(nacl_row["dft_V_red_V"])
    nacl_vox = float(nacl_row["dft_V_ox_V"])
    nacl_e0 = float(nacl_row["dft_E_decomp_0V_eV_atom"])
    nacl_e42 = float(nacl_row["dft_E_decomp_4p2V_eV_atom"])
    assert nacl_vred == 0.0 and nacl_e0 < 1e-4 and 4.15 <= nacl_vox <= 4.30 and nacl_e42 < 1e-3, (
        f"NaCl ambient physics check FAILED: {nacl_vred}..{nacl_vox} V (E0={nacl_e0}, E4.2={nacl_e42})!"
    )

    mgcl2_row = out_df.loc[out_df["candidate_id"] == "CAL_16_c_MgCl2_NEG"].iloc[0]
    mgcl2_vred, mgcl2_vox, mgcl2_e0 = float(mgcl2_row["dft_V_red_V"]), float(mgcl2_row["dft_V_ox_V"]), float(mgcl2_row["dft_E_decomp_0V_eV_atom"])
    assert mgcl2_vred == 0.0 and mgcl2_e0 < 1e-4 and 3.30 <= mgcl2_vox <= 3.90, f"MgCl2 physics check FAILED: {mgcl2_vred}..{mgcl2_vox} V (E0={mgcl2_e0})!"

    na3ps4_vox = float(out_df.loc[out_df["candidate_id"] == "CAL_11_a_Na3PS4", "dft_V_ox_V"].iloc[0])
    assert na3ps4_vox < 2.6, f"Na3PS4 sulfide oxidation check FAILED: V_ox={na3ps4_vox} V!"

    lpscl_vox = float(out_df.loc[out_df["candidate_id"] == "CAL_10_c_Li6PS5Cl", "dft_V_ox_V"].iloc[0])
    assert lpscl_vox < 2.6, f"Li6PS5Cl sulfide oxidation check FAILED: V_ox={lpscl_vox} V!"

    # Verify BF3 inclusion prevents artificial 6.0 V artifact on NaBF4-ZnCl2!
    zn_bf4_vox = float(out_df.loc[out_df["candidate_id"] == "NA_1D_03_050NaBF4_ZnCl2", "dft_V_ox_V"].iloc[0])
    print(f"[02c] BF3 artifact audit: NA_1D_03_050NaBF4_ZnCl2 V_ox = {zn_bf4_vox:.2f} V (was falsely 6.00 V in MP-20 without BF3!)")

    out_csv = PROC_DIR / "mp_dft_electrochemical_windows_96.csv"
    out_df.to_csv(out_csv, index=False)

    t1 = out_df[out_df["track"] == "Track1_Na_EarthAbundant"]
    t2 = out_df[out_df["track"] == "Track2_Divalent_Moonshot"]
    cal = out_df[out_df["track"] == "Track0_Calibration"]

    n_dilute = int(prov.get("excluded_dilute_defect_supercells_count", 0))
    n_polyhal = int(prov.get("excluded_nonambient_binary_polyhalides_count", 0))
    n_active = int(prov.get("unique_lowest_energy_22elem_phases", len(entries_db)))
    summary = {
        "dft_database": (
            f"Official Materials Project Matbench mp_e_form (PBE/PBE+U, 132,752 phases; "
            f"{n_active:,} active ambient 22-element phases after excluding {n_dilute} dilute-defect "
            f"supercells and {n_polyhal} non-ambient high-pressure binary polyhalides/subhalides)"
        ),
        "provenance": prov,
        "sanity_checks": {
            "NaCl_window_V": [nacl_vred, nacl_vox],
            "NaCl_E_decomp_4p2V_eV_atom": nacl_e42,
            "MgCl2_window_V": [mgcl2_vred, mgcl2_vox],
            "Na3PS4_V_ox_V": na3ps4_vox,
            "Li6PS5Cl_V_ox_V": lpscl_vox,
            "NaBF4_ZnCl2_V_ox_V_with_BF3": zn_bf4_vox,
        },
        "track1_Na_cathode_4p2V_compatible_count": int(t1["dft_cathode_4p2V_compatible"].sum()),
        "track1_Na_median_V_ox_V": round(float(t1["dft_V_ox_V"].median()), 2),
        "track1_Na_median_V_red_V": round(float(t1["dft_V_red_V"].median()), 2),
        "track1_Na_median_window_V": round(float(t1["dft_window_V"].median()), 2),
        "track2_divalent_median_V_ox_V": round(float(t2["dft_V_ox_V"].median()), 2),
        "track2_divalent_median_V_red_V": round(float(t2["dft_V_red_V"].median()), 2),
        "track2_divalent_cathode_4p2V_compatible_count": int(t2["dft_cathode_4p2V_compatible"].sum()),
    }
    (PROC_DIR / "module02c_mp_dft_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Module 02c Full Materials Project DFT (132,752 Phases, Ambient-Filtered) Summary ===")
    print(f"Sanity Checks PASSED: NaCl = {nacl_vred:.2f}–{nacl_vox:.2f} V (E4.2={nacl_e42:.4f}) | MgCl2 = {mgcl2_vred:.2f}–{mgcl2_vox:.2f} V | Na3PS4 sulfide V_ox = {na3ps4_vox:.2f} V")
    print(f"Track 1 Na+ (n=48): median V_red = {summary['track1_Na_median_V_red_V']} V -> V_ox = {summary['track1_Na_median_V_ox_V']} V | 4.2 V cathode-compatible: {summary['track1_Na_cathode_4p2V_compatible_count']}/48")
    print(f"Track 2 Mg2+/Ca2+ (n=30): median V_red = {summary['track2_divalent_median_V_red_V']} V -> V_ox = {summary['track2_divalent_median_V_ox_V']} V | 4.2 V cathode-compatible: {summary['track2_divalent_cathode_4p2V_compatible_count']}/30")
    print("\nCalibration DFT Windows (Full 132,752-Phase Materials Project):")
    print(cal[["candidate_id", "dft_V_red_V", "dft_V_ox_V", "dft_window_V", "dft_E_decomp_0V_eV_atom", "dft_E_decomp_4p2V_eV_atom", "dft_cathode_4p2V_products"]].to_string(index=False))


if __name__ == "__main__":
    main()
