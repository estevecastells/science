#!/usr/bin/env python3
"""
Unit, Integration & v1.0->v2.0 Regression Verification Suite for Investigation 18
(`18-amorphous-superionic-glasses`).

Tests:
  1. Module 01 real public dataset provenance, strict NaN-temperature rejection (348 rows),
     sulfate classification regression (Na2SO4 -> polyanion_oxide), & 18 calibration controls.
  2. Module 02 96-system library invariants + intact bicyclic [B4O7]2- packing regression
     (zero naked B atoms across all 4 Na2B4O7 supercells).
  3. Module 03 analytical transport & mechanics invariants:
     - Periodic unwrapping + global COM-drift subtraction (zero fake t^2 drift)
     - Exact synthetic Brownian diffusion recovery (D_tr, alpha ~ 1.0, Haven ratio ~ 1.0)
     - Divalent z^2 = 4 scaling in Nernst-Einstein conductivity
     - Exact Arrhenius Ea & 300 K extrapolation recovery
     - Sub-diffusive cage-rattling & bounded plateau rejection
     - Exact isotropic Voigt-Reuss-Hill elastic tensor recovery
     - End-to-end CPU smoke run of the full melt-quench + elastic + MD CLI
  4. Module 02c 132,752-phase MP DFT windows + 19 dilute-defect & 17 non-ambient
     binary polyhalide/subhalide exclusion regressions (NaCl 0.00-4.21 V).
  5. Module 03c & 04 v2.0 regressions: BH4- B-H intactness, frozen/sub-diffusive 300 K
     no-fallback guard, steep Ea > 0.90 preservation, strict Born eigenvalue > 0.0,
     unified ~any_melted Gold gate, confounder-controlled partial Spearman law,
     three-architecture PBE aerogel bias, Stage-2 verification, Web Atlas mirror,
     and SHA256SUMS.txt integrity.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod01 = _load_mod("mod01", "01_harvest_experimental_sse_benchmarks.py")
mod03 = _load_mod("mod03", "03_gpu_mlip_melt_quench_engine.py")
mod04 = _load_mod("mod04", "04_analyze_and_generate_figures.py")


def test_module01_harvest_rt_filter_and_sulfate_regression():
    corpus = pd.read_csv(ROOT / "data" / "curated" / "experimental_sse_corpus.csv")
    cal = pd.read_csv(ROOT / "data" / "curated" / "amorphous_calibration_panel.csv")
    summary = json.loads((ROOT / "data" / "curated" / "module01_harvest_summary.json").read_text())

    # Strict v2.0 RT-verified corpus: zero NaN-temperature leaks
    assert len(corpus) == 632
    assert "OBELiX_2026" in set(corpus["source_db"])
    assert corpus["temp_C"].notna().all()
    assert corpus["temp_C"].min() >= 15.0
    assert corpus["temp_C"].max() <= 35.0
    assert summary["filter_audit"]["excluded_iwakiri_obx_duplicates"] == 138
    assert summary["filter_audit"]["excluded_iwakiri_t4_unverified_textmined"] >= 2500
    assert summary["filter_audit"]["excluded_missing_temperature_rows"] == 348
    assert summary["filter_audit"]["excluded_within_and_cross_source_duplicates"] == 15
    assert summary["experimental_corpus"]["superionic_earth_abundant_ge_10ppm_no_Li_S"] == 0
    assert len(cal) == 18
    assert (cal["control_class"] == "hard_negative_amorphous_glass").sum() == 1

    # v2.0 Bug #1 regression: sulfates (S+O) must be polyanion_oxide, NOT sulfide_chalcogenide
    assert mod01.classify_anion_family({"Na", "S", "O"}) == "polyanion_oxide"
    assert mod01.classify_anion_family({"Li", "S", "O"}) == "polyanion_oxide"
    assert mod01.classify_anion_family({"Na", "P", "S"}) == "sulfide_chalcogenide"


def test_module02_96_library_and_intact_borax_packing_regression():
    from ase.io import read as ase_read

    df = pd.read_csv(ROOT / "data" / "curated" / "amorphous_glass_library_96.csv")
    assert len(df) == 96
    assert (df["track"] == "Track0_Calibration").sum() == 18
    assert (df["track"] == "Track1_Na_EarthAbundant").sum() == 48
    assert (df["track"] == "Track2_Divalent_Moonshot").sum() == 30

    # Anti-crystal pair must have 100% identical reduced formula
    f_am = df.loc[df["candidate_id"] == "CAL_01_a_NaTaOCl4", "reduced_formula"].iloc[0]
    f_cr = df.loc[df["candidate_id"] == "CAL_02_c_NaTaOCl4", "reduced_formula"].iloc[0]
    assert f_am == f_cr == "NaTaCl4O"

    novel = df[df["track"].isin(["Track1_Na_EarthAbundant", "Track2_Divalent_Moonshot"])]
    assert not novel["contains_scarce_element"].any()
    assert not novel["sulfide_h2s_risk"].any()
    assert (df["init_r_min_A"] >= 1.15).all()

    for rel in df["init_structure_file"]:
        assert (ROOT / rel).exists(), f"Missing structure file: {rel}"

    # v2.0 Bug #2 regression: all 4 Na2B4O7 initial boxes must have intact [B4O7]2- (CN(B-O) == 3, zero naked B!)
    for cid in (
        "NA_1C_03_025Na2B4O7_ZrCl4",
        "NA_1C_04_050Na2B4O7_ZrCl4",
        "NA_1C_06_050Na2B4O7_AlCl3",
        "NA_1C_07_033Na2B4O7_ZrAlCl",
    ):
        atoms = ase_read(str(ROOT / "data" / "structures" / "initial" / f"{cid}.extxyz"))
        syms = np.array(atoms.get_chemical_symbols())
        dm = atoms.get_all_distances(mic=True)
        b_idx = np.where(syms == "B")[0]
        o_idx = np.where(syms == "O")[0]
        assert len(b_idx) > 0 and len(o_idx) > 0
        cns = [int((dm[i, o_idx] < 1.75).sum()) for i in b_idx]
        assert min(cns) == 3 and max(cns) == 3, f"Naked or distorted B in {cid}: CNs={cns}"


def test_unwrap_and_com_drift_cancellation():
    rng = np.random.default_rng(123)
    L = 15.0
    cell = np.diag([L, L, L])
    n_frames, n_atoms = 80, 20
    masses = np.ones(n_atoms)
    base = rng.uniform(0.0, L, size=(n_atoms, 3))

    pos = np.empty((n_frames, n_atoms, 3))
    for f in range(n_frames):
        pos[f] = (base + np.array([0.5 * f, 0.0, 0.0])) % L

    unw = mod03.unwrap_and_remove_com(pos, cell, masses)
    disp = unw[-1] - unw[0]
    assert float(np.max(np.abs(disp))) < 1e-10, "COM drift was not cancelled!"


def test_synthetic_brownian_diffusion_and_nernst_einstein():
    rng = np.random.default_rng(7)
    n_frames = 400
    n_carriers = 64
    dt_ps = 0.25
    D_true_A2_ps = 0.12
    sigma_step = math.sqrt(2.0 * D_true_A2_ps * dt_ps)

    steps = rng.normal(0.0, sigma_step, size=(n_frames - 1, n_carriers, 3))
    n_fw = 64
    pos = np.zeros((n_frames, n_carriers + n_fw, 3))
    pos[1:, :n_carriers, :] = np.cumsum(steps, axis=0)

    res = mod03.compute_msd_and_collective(pos, np.arange(n_carriers), dt_ps=dt_ps)
    D_true_cm2_s = D_true_A2_ps * 1e-4
    assert res["is_diffusive"] is True
    assert 0.80 <= res["alpha_exponent"] <= 1.20
    assert abs(res["D_tr_cm2_s"] - D_true_cm2_s) / D_true_cm2_s < 0.15

    s1 = mod03.nernst_einstein_sigma_mS_cm(1e-5, 20, 3000.0, 300.0, charge_z=1)
    s2 = mod03.nernst_einstein_sigma_mS_cm(1e-5, 20, 3000.0, 300.0, charge_z=2)
    assert abs(s2 / s1 - 4.0) < 1e-12


def test_subdiffusive_rattling_rejected():
    rng = np.random.default_rng(99)
    n_frames, n_atoms = 200, 30
    pos = rng.normal(0.0, 0.3, size=(n_frames, n_atoms, 3))
    res = mod03.compute_msd_and_collective(pos, np.arange(n_atoms), dt_ps=0.1)
    assert res["is_diffusive"] is False
    assert res["msd_end_A2"] < 1.0


def test_exact_arrhenius_recovery():
    Ea_true = 0.28
    D0 = 2.0e-3
    temps = [400.0, 500.0, 600.0]
    D_vals = [D0 * math.exp(-Ea_true / (mod03.K_B_EV_K * T)) for T in temps]
    fit = mod03.fit_arrhenius(temps, D_vals, n_carriers=24, volume_A3=3000.0, charge_z=1)
    assert abs(fit["Ea_eV"] - Ea_true) < 1e-4
    assert fit["r2_arrhenius"] > 0.9999
    D300_true = D0 * math.exp(-Ea_true / (mod03.K_B_EV_K * 300.0))
    assert abs(fit["D_300K_extrap_cm2_s"] - D300_true) / D300_true < 1e-6


def test_isotropic_elastic_moduli_vrh():
    K_true, G_true = 20.0, 8.0
    lam = K_true - (2.0 / 3.0) * G_true
    c11 = lam + 2.0 * G_true
    c12 = lam
    c44 = G_true
    C = np.array([
        [c11, c12, c12, 0, 0, 0],
        [c12, c11, c12, 0, 0, 0],
        [c12, c12, c11, 0, 0, 0],
        [0, 0, 0, c44, 0, 0],
        [0, 0, 0, 0, c44, 0],
        [0, 0, 0, 0, 0, c44],
    ], dtype=float)
    m = mod03.compute_elastic_moduli_vrh(C)
    assert abs(m["K_VRH_GPa"] - K_true) < 1e-3
    assert abs(m["G_VRH_GPa"] - G_true) < 1e-3
    assert abs(m["pugh_K_over_G"] - (K_true / G_true)) < 1e-3
    assert m["born_mechanically_stable"] is True
    assert m["min_C_eigenvalue_GPa"] > 0.0


def test_end_to_end_cpu_smoke_engine(tmp_path: Path):
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "03_gpu_mlip_melt_quench_engine.py"),
        "--manifest", str(ROOT / "data" / "curated" / "colab_campaign_manifest.json"),
        "--struct-dir", str(ROOT / "data" / "structures" / "initial"),
        "--out-dir", str(tmp_path),
        "--engine", "lj_smoke",
        "--device", "cpu",
        "--mode", "smoke",
        "--ids", "CAL_15_c_NaCl_NEG,CAL_04_a_NaBF4_ZrCl4",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "Finished 2/2 candidates" in proc.stdout
    ckpt1 = json.loads((tmp_path / "ckpt_lj_smoke_smoke_s0" / "CAL_15_c_NaCl_NEG.json").read_text())
    ckpt2 = json.loads((tmp_path / "ckpt_lj_smoke_smoke_s0" / "CAL_04_a_NaBF4_ZrCl4.json").read_text())
    assert ckpt1["status"] == "ok"
    assert ckpt2["status"] == "ok"
    assert "K_VRH_GPa" in ckpt1["elastic_300K"]
    assert "min_C_eigenvalue_GPa" in ckpt1["elastic_300K"]
    assert "S_q_max" in ckpt2["structure_qa_300K"]
    assert "npt_used_fallback" in ckpt1


def test_module02c_mp_dft_windows_and_polyhalide_filter_regression():
    dft = pd.read_csv(ROOT / "data" / "processed" / "mp_dft_electrochemical_windows_96.csv")
    summ = json.loads((ROOT / "data" / "processed" / "module02c_mp_dft_summary.json").read_text())
    assert len(dft) == 96
    # Verify legacy Mg149X dilute-defect supercells AND 17 non-ambient binary polyhalides were excluded
    excl_def = set(summ["provenance"]["excluded_dilute_defect_supercells"])
    assert "Mg149Cl" in excl_def and "Mg149Se" in excl_def and "Mg149H" in excl_def
    excl_poly = set(summ["provenance"]["excluded_nonambient_binary_polyhalides"])
    assert len(excl_poly) == 17
    assert {"NaCl3", "NaCl7", "MgCl6", "NaF3", "LiF3"}.issubset(excl_poly)
    assert summ["provenance"]["unique_lowest_energy_22elem_phases"] == 4663

    # v2.0 Bug #3 regression: NaCl oxidation restored to canonical 0.00-4.21 V (not 3.76 V!)
    nacl = dft.loc[dft["candidate_id"] == "CAL_15_c_NaCl_NEG"].iloc[0]
    assert nacl["dft_V_red_V"] == 0.0 and nacl["dft_E_decomp_0V_eV_atom"] < 1e-4
    assert 4.15 <= nacl["dft_V_ox_V"] <= 4.30
    assert nacl["dft_E_decomp_4p2V_eV_atom"] < 1e-4
    mgcl2 = dft.loc[dft["candidate_id"] == "CAL_16_c_MgCl2_NEG"].iloc[0]
    assert mgcl2["dft_V_red_V"] == 0.0 and mgcl2["dft_E_decomp_0V_eV_atom"] < 1e-4
    assert 3.2 <= mgcl2["dft_V_ox_V"] <= 3.9
    na3ps4 = dft.loc[dft["candidate_id"] == "CAL_11_a_Na3PS4"].iloc[0]
    nabf4_zr = dft.loc[dft["candidate_id"] == "CAL_04_a_NaBF4_ZrCl4"].iloc[0]
    assert na3ps4["dft_V_ox_V"] < 2.5
    assert nabf4_zr["dft_V_ox_V"] >= 4.4


def test_bragg_sq_crystal_vs_amorphous():
    from ase.io import read as ase_read
    c_atoms = ase_read(str(ROOT / "data" / "structures" / "initial" / "CAL_15_c_NaCl_NEG.extxyz"))
    a_atoms = ase_read(str(ROOT / "data" / "structures" / "initial" / "CAL_01_a_NaTaOCl4.extxyz"))
    qa_c = mod03.compute_structure_qa(c_atoms, "Na")
    qa_a = mod03.compute_structure_qa(a_atoms, "Na")
    assert qa_c["is_amorphous_sq"] is False and qa_c["S_q_over_N"] > 0.30
    assert qa_a["is_amorphous_sq"] is True and qa_a["S_q_over_N"] < 0.12


def test_bounded_cage_hop_plateau_rejected():
    n_frames, n_atoms = 160, 20
    pos = np.zeros((n_frames, n_atoms, 3))
    ramp = np.minimum(1.0, np.arange(n_frames) / 20.0)
    pos[:, :, 0] = ramp[:, None] * 2.6
    res = mod03.compute_msd_and_collective(pos, np.arange(n_atoms), dt_ps=0.1)
    assert res["is_diffusive"] is False


def test_module04_v2_aggregation_regressions():
    # Bug #4a: Frozen 300 K deep trajectory must NEVER fall back to 525 K extrapolation
    fake_frozen_300 = {
        "temperatures": {
            "300K": {
                "temp_K": 300.0, "framework_melted": False,
                "carrier_msd_end_A2": 0.60, "carrier_alpha": 0.10, "carrier_r2_lin": 0.40,
                "carrier_D_tr_cm2_s": 1e-8, "carrier_D_tr_err_cm2_s": 1e-8,
                "carrier_msd_growing": False, "sigma_NE_mS_cm": 0.5,
            },
            "525K": {
                "temp_K": 525.0, "framework_melted": False,
                "carrier_msd_end_A2": 8.50, "carrier_alpha": 0.85, "carrier_r2_lin": 0.99,
                "carrier_D_tr_cm2_s": 5e-6, "carrier_D_tr_err_cm2_s": 5e-7,
                "carrier_msd_growing": True, "sigma_NE_mS_cm": 80.0,
            },
        }
    }
    res_frz = mod04._compute_continuous_solid_metrics(fake_frozen_300)
    assert res_frz["sigma_300K_unified_mS_cm"] == 0.0
    assert res_frz["sigma_300K_unified_method"] == "direct_300K_caged_or_melted"

    # Bug #4b: Sub-diffusive 300 K (alpha < 0.45) must fail strict direct 300 K gate
    fake_subdiff_300 = {
        "temperatures": {
            "300K": {
                "temp_K": 300.0, "framework_melted": False,
                "carrier_msd_end_A2": 3.44, "carrier_alpha": 0.35, "carrier_r2_lin": 0.87,
                "carrier_D_tr_cm2_s": 5e-7, "carrier_D_tr_err_cm2_s": 1e-7,
                "carrier_msd_growing": True, "sigma_NE_mS_cm": 4.35,
            },
        }
    }
    res_sub = mod04._compute_continuous_solid_metrics(fake_subdiff_300)
    assert res_sub["sigma_300K_unified_mS_cm"] == 0.0

    # Bug #4c: Steep Arrhenius decay (Ea = 1.25 eV > 0.90) must NOT be inflated to Ea = 0.28 eV!
    k_b = 8.617333262e-5
    ea_steep = 1.25
    d450 = 1e-2 * math.exp(-ea_steep / (k_b * 450.0))
    d600 = 1e-2 * math.exp(-ea_steep / (k_b * 600.0))
    sig450 = 1e8 * d450 / 450.0
    sig600 = 1e8 * d600 / 600.0
    fake_steep = {
        "temperatures": {
            "450K": {
                "temp_K": 450.0, "framework_melted": False,
                "carrier_msd_end_A2": 4.0, "carrier_alpha": 0.80, "carrier_r2_lin": 0.98,
                "carrier_D_tr_cm2_s": d450, "carrier_D_tr_err_cm2_s": d450 * 0.1,
                "carrier_msd_growing": True, "sigma_NE_mS_cm": sig450,
            },
            "600K": {
                "temp_K": 600.0, "framework_melted": False,
                "carrier_msd_end_A2": 12.0, "carrier_alpha": 0.90, "carrier_r2_lin": 0.99,
                "carrier_D_tr_cm2_s": d600, "carrier_D_tr_err_cm2_s": d600 * 0.1,
                "carrier_msd_growing": True, "sigma_NE_mS_cm": sig600,
            },
        }
    }
    res_steep = mod04._compute_continuous_solid_metrics(fake_steep)
    assert res_steep["used_Ea028_fallback"] is False
    assert res_steep["Ea_unified_eV"] > 1.0
    assert res_steep["sigma_300K_unified_mS_cm"] < 1e-3


def test_dual_polyhedral_and_bh4_intactness_regressions():
    from ase.io import read as ase_read
    mod03c = _load_mod("mod03c", "03c_cross_mlip_and_mechanistic_audit.py")
    nacl = ase_read(str(ROOT / "data" / "structures" / "initial" / "CAL_15_c_NaCl_NEG.extxyz"))
    m_nacl = mod03c.analyze_local_structure(nacl, "Na")
    assert m_nacl["carrier_heteroanion_frac"] == 0.0
    assert m_nacl["carrier_dual_polyhedral_frac"] == 0.0
    assert m_nacl["carrier_CN_entropy"] == 0.0
    assert 0.0 < m_nacl["packing_fraction"] < 1.0
    assert abs((m_nacl["packing_fraction"] + m_nacl["frac_free_volume"]) - 1.0) < 1e-3

    eq_dir = ROOT / "data" / "gpu_results" / "eq300K_ilmlip_r2scan_l_screen30_s0"
    eq_nabf4 = eq_dir / "CAL_04_a_NaBF4_ZrCl4_300K.extxyz"
    if eq_nabf4.exists():
        m_dual = mod03c.analyze_local_structure(ase_read(str(eq_nabf4)), "Na")
        assert m_dual["carrier_dual_polyhedral_frac"] > 0.30
        assert m_dual["polyanion_intact"] is True

    # v2.0 Bug #5 regression: literal H2-evolving borohydride AND BH4/B2O3 O-H redox must fail intactness!
    eq_h2 = eq_dir / "MG_2C_05_MgI2_MgBH4_AlBr3_300K.extxyz"
    if eq_h2.exists():
        m_h2 = mod03c.analyze_local_structure(ase_read(str(eq_h2)), "Mg")
        assert m_h2["n_H2_bonds"] >= 1
        assert m_h2["polyanion_intact"] is False
    eq_oh = eq_dir / "MG_2A_08_MgBH4_B2O3_AlBr3_300K.extxyz"
    if eq_oh.exists():
        m_oh = mod03c.analyze_local_structure(ase_read(str(eq_oh)), "Mg")
        assert m_oh["n_OH_bonds"] >= 1
        assert m_oh["polyanion_intact"] is False


def test_partial_spearman_exact_residual_df_regression():
    # Verify _partial_spearman_ctrl matches exact full rank-OLS t-test with df = n - 2 - k_covs
    from scipy.stats import t as student_t
    df = pd.read_csv(ROOT / "data" / "processed" / "glass96_master_table.csv")
    na_am = df[(df["phase_state"] == "amorphous") & (df["carrier_ion"] == "Na")].copy()
    r_part, p_part, n = mod04._partial_spearman_ctrl(na_am, "vol_per_atom_A3", "msd_solid_max_A2", ["n_carrier_per_A3"], "family")
    sub = na_am[["vol_per_atom_A3", "msd_solid_max_A2", "n_carrier_per_A3", "family"]].dropna()
    rx = sub["vol_per_atom_A3"].rank().to_numpy(dtype=float)
    ry = sub["msd_solid_max_A2"].rank().to_numpy(dtype=float)
    dum = pd.get_dummies(sub["family"], drop_first=True, dtype=float).to_numpy()
    X_full = np.hstack([np.ones((len(sub), 1)), rx.reshape(-1, 1), sub["n_carrier_per_A3"].rank().to_numpy(dtype=float).reshape(-1, 1), dum])
    beta, _, _, _ = np.linalg.lstsq(X_full, ry, rcond=None)
    resid = ry - X_full @ beta
    df_exact = len(sub) - int(np.linalg.matrix_rank(X_full))
    s2 = float(np.dot(resid, resid) / df_exact)
    cov_b = s2 * np.linalg.pinv(X_full.T @ X_full)
    t_exact = float(beta[1] / math.sqrt(cov_b[1, 1]))
    p_exact = float(2.0 * student_t.sf(abs(t_exact), df=df_exact))
    assert df_exact == 43
    assert abs(p_part - p_exact) < 1e-10
    assert 0.0020 < p_part < 0.0025


def test_module04_master_table_v2_calibration_and_mechanistic_law():
    df = pd.read_csv(ROOT / "data" / "processed" / "glass96_master_table.csv")
    m04 = json.loads((ROOT / "data" / "processed" / "module04_master_results.json").read_text())
    assert len(df) == 96
    assert (df["G_VRH_GPa"] > 0.0).all()
    assert df.loc[df["phase_state"] == "amorphous", "is_amorphous_sq"].all()
    assert (~df.loc[df["phase_state"] == "crystalline", "is_amorphous_sq"]).all()

    # Strict Born stability > 0.0 separated cleanly from -0.5 GPa tolerance
    assert m04["n_strict_born_stable_pos_eig"] == 82
    assert m04["n_born_stable_tol_neg0p5"] == 88
    assert (df.loc[df["strict_born_stable"] == True, "min_eigenvalue_GPa"] > 0.0).all()

    # Fixed borax [B4O7]2- stiffening check
    for cid in ("NA_1C_03_025Na2B4O7_ZrCl4", "NA_1C_04_050Na2B4O7_ZrCl4", "NA_1C_07_033Na2B4O7_ZrAlCl"):
        row = df.loc[df["candidate_id"] == cid].iloc[0]
        assert float(row["G_VRH_GPa"]) > 6.5 and bool(row["strict_born_stable"]) is True
        assert bool(row["gold_hit"]) is False

    # 18-control calibration & honest within-conductor audit
    cal = m04["calibration_18"]
    assert cal["n"] == 18
    assert cal["spearman_rho_all18_solid_hiT"] >= 0.70
    assert cal["p_all18_solid_hiT"] < 0.005
    assert cal["hard_negative_insulators_n"] == 4 and cal["hard_negative_insulators_all_zero"] is True
    assert cal["all_negatives_incl_cNaTaOCl4_n"] == 5 and cal["all_negatives_incl_cNaTaOCl4_all_zero"] is True
    assert cal["n_conductors_only"] == 11 and cal["p_conductors_only"] > 0.50
    for neg_id in ("CAL_02_c_NaTaOCl4", "CAL_15_c_NaCl_NEG", "CAL_16_c_MgCl2_NEG", "CAL_17_a_SiO2_NEG", "CAL_18_c_Na2SO4_NEG"):
        row = df.loc[df["candidate_id"] == neg_id].iloc[0]
        assert float(row["sigma_solid_mean_mS_cm"]) == 0.0
        assert float(row["sigma_300K_unified_mS_cm"]) == 0.0

    # Track 1 vs Track 2 + unified ~any_melted & strict Born Gold gate
    tv = m04["track1_vs_track2"]
    assert tv["track1_n_gold_pre_born"] == 7
    assert tv["track1_n_strict_gold"] == 5
    assert tv["track1_n_strict_gold_strict_born"] == 5
    assert not df.loc[df["gold_hit"] == True, "any_melted"].any()
    assert df.loc[df["gold_hit"] == True, "strict_born_stable"].all()
    assert tv["track2_n_solid_hopping"] == 1
    assert tv["track2_n_unified300K_ge_1mS"] == 0
    assert tv["track2_median_G_GPa"] < tv["track1_median_G_GPa"]
    assert tv["mwu_msd_p"] < 1e-9

    # Strict zero-H2/O-H polyanion retention (excluding pure network SiO2)
    assert m04["polyanion_bearing_count"] == 61
    assert m04["polyanion_intact_count_bearing"] == 49
    assert m04["n_H2_evolving_glasses"] == 5
    assert m04["n_OH_redox_glasses"] == 1

    # Confounder-controlled mechanistic law (exact df=43): V/atom sole survivor; 1-PF, Na-Na, dual-polyhedral all NS
    mc = m04["mechanistic_correlations_Na_amorphous"]
    assert mc["vol_per_atom_A3"]["partial_rho_vs_msd_ctrl_nNa_fam"] > 0.35
    assert 0.0020 < mc["vol_per_atom_A3"]["partial_p_vs_msd_ctrl_nNa_fam"] < 0.0025
    assert mc["frac_free_volume"]["partial_p_vs_msd_ctrl_nNa_fam"] > 0.05
    assert mc["frac_free_volume"]["partial_p_vs_D_ctrl_nNa_fam"] > 0.05
    assert mc["carrier_nn_hop_dist_A"]["partial_p_vs_msd_ctrl_nNa_fam"] > 0.20
    assert mc["carrier_dual_polyhedral_frac"]["partial_p_vs_msd_ctrl_nNa_fam"] > 0.20


def test_three_architecture_parity_and_pbe_aerogel_bias():
    par = json.loads((ROOT / "data" / "processed" / "module03d_three_arch_parity_summary.json").read_text())
    by_type = {r["comparison_type"]: r for r in par}
    om = by_type["same_OMat24_cross_arch_OrbV3_vs_MACE"]
    assert om["n"] == 24
    assert om["median_force_mae_meV_A"] < 80.0
    assert om["median_cosine_sim"] > 0.99
    for k in ("cross_functional_r2SCAN_vs_PBE", "cross_arch_and_func_r2SCAN_vs_MACE", "cross_arch_and_func_r2SCAN_vs_OrbV3"):
        assert 1.0 <= by_type[k]["median_delta_P_GPa"] <= 1.6
    assert abs(by_type["same_functional_r2SCAN_capacity"]["median_delta_P_GPa"]) < 0.30


def test_stage2_deep_replicas_tier_c_web_mirror_and_checksums():
    gpu = ROOT / "data" / "gpu_results"
    deep_jsons = sorted((gpu / "ckpt_ilmlip_r2scan_l_deep_s0").glob("*.json"))
    assert len(deep_jsons) == 12
    deep_df = pd.read_csv(ROOT / "data" / "processed" / "stage2_deep_300K_summary.csv")
    na1a03 = deep_df.loc[deep_df["candidate_id"] == "NA_1A_03_050Na2SO4_ZrCl4"].iloc[0]
    na1f08 = deep_df.loc[deep_df["candidate_id"] == "NA_1F_08_PO4_BF4_AlCl3"].iloc[0]
    na1c06 = deep_df.loc[deep_df["candidate_id"] == "NA_1C_06_050Na2B4O7_AlCl3"].iloc[0]
    assert float(na1a03["deep_msd_300K_A2"]) > 6.0 and bool(na1a03["deep_is_diffusive_300K"]) is True
    assert float(na1f08["deep_msd_300K_A2"]) < 1.0
    # Fixed [B4O7]2- NA_1C_06 honestly demoted at direct 300 K
    assert float(na1c06["deep_msd_300K_A2"]) < 2.5 and bool(na1c06["deep_300K_mobile_strict"]) is False

    assert len(list((gpu / "ckpt_ilmlip_r2scan_l_screen30_s101").glob("*.json"))) == 6
    assert len(list((gpu / "ckpt_ilmlip_r2scan_l_screen30_s202").glob("*.json"))) == 6
    assert len(list((gpu / "ckpt_ilmlip_r2scan_xl_screen30_s0").glob("*.json"))) == 4
    assert len(list((gpu / "ckpt_ilmlip_oam_l_screen30_s0").glob("*.json"))) == 4

    docs_dir = ROOT.parent / "docs" / "amorphous-superionic-glasses"
    for fn in ("index.html", "data.json"):
        w_p = ROOT / "web" / fn
        d_p = docs_dir / fn
        assert w_p.exists() and d_p.exists(), f"Missing web/docs file: {fn}"
        assert w_p.read_bytes() == d_p.read_bytes(), f"web/{fn} and docs/{fn} diverged!"

    # Verify SHA256SUMS.txt covers key deliverables and every digest matches
    sha_p = ROOT / "SHA256SUMS.txt"
    assert sha_p.exists()
    lines = [ln.strip() for ln in sha_p.read_text().splitlines() if ln.strip()]
    assert len(lines) >= 25
    for ln in lines:
        digest, rel = ln.split(None, 1)
        target = ROOT / rel
        assert target.exists(), f"Missing checksummed file: {rel}"
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual == digest, f"SHA256 mismatch on {rel}"
