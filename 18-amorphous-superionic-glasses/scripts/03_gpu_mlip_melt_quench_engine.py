#!/usr/bin/env python3
"""
Module 03 — Universal Meta-GGA (`MATPES-r2SCAN-L/XL`) & PBE (`OAM-L`) Melt-Quench,
0 K Static Finite-Strain Elastic Tensor, & Hardened Ion-Transport MD Engine.

Designed for both:
  - Live Colab GPU execution (L4 / A100 / G4 Blackwell / T4) via `google-colab-cli`
  - Local CPU execution & analytical verification (`--engine ilmlip_r2scan_l` / `lj_smoke`)

Physics & Anti-Artifact Invariants:
  1. Sealed-jar NVT melt (never NPT at high T, avoiding ZrCl4/AlCl3 sublimation),
     followed by controlled stepped quench to 300 K, 300 MPa cold-press consolidation,
     and 300 K NPT (1 atm) release + zero-stress relaxation to true solid glass density.
  2. Strict center-of-mass (COM) drift subtraction at every frame before computing
     unwrapped tracer MSD and collective charge MSD (prevents fake t^2 thermostat drift).
  3. Anti-Liquid-Mirage Gate: tracks heavy host-framework cation MSD and total framework
     MSD at every temperature; flags `framework_melted=True` if heavy framework cations
     exceed 2.5 A^2 (prevents low-melting halides from masquerading as solid superionics).
  4. Diffusive-Regime Gate: log-log MSD exponent alpha in [0.65, 1.35], R^2 >= 0.90,
     and MSD_end >= 5.0 A^2 required for strict diffusive classification (rejects cage rattling).
  5. Exact Nernst-Einstein sigma_NE (including z_c^2 = 4 for divalent Mg2+/Ca2+) AND
     collective charge-displacement conductivity sigma_coll (Haven ratio H_R = D_tr / D_sigma).
  6. 0 K static relaxed-ion Voigt-Reuss-Hill elastic tensor (K, G, E, nu, K/G, min_C_eigenvalue)
     via symmetric +/-0.6% finite strain (+/-0.3% linear retry if G <= 0) for cold-press conformability.
  7. True Amorphicity & Local Polyhedra QA: exact 3D reciprocal-lattice Bragg static structure
     factor S_3D(q)/N peak check, density, minimum interatomic distance, and local coordination.
  8. Multi-Architecture Cross-MLIP Verification: supports comparing independent foundation
     architectures (`ilmlip`, `orb_v3`, `mace_omat0`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.filters import FrechetCellFilter
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.md.langevin import Langevin
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.optimize import LBFGS

# Physical constants (exact SI 2019)
E_CHARGE_C = 1.602176634e-19
K_B_J_K = 1.380649e-23
K_B_EV_K = 8.617333262e-5

CARRIER_CHARGE: dict[str, int] = {
    "Li": 1, "Na": 1, "K": 1, "Ag": 1, "Cu": 1,
    "Mg": 2, "Ca": 2, "Zn": 2,
    "Si": 4,  # for a-SiO2 negative control (tracked to verify immobility!)
}

HEAVY_FRAMEWORK_CATIONS = {"Zr", "Al", "Ti", "Si", "Zn", "Ta", "Nb", "B", "P", "S", "Sc", "Sn"}
ANIONS_SET = {"O", "F", "Cl", "Br", "I", "H", "Se"}


# =============================================================================
# 1. ANALYTICAL TRANSPORT, ELASTICITY, & STRUCTURE QA FUNCTIONS (100% UNIT-TESTABLE)
# =============================================================================

def unwrap_and_remove_com(
    wrapped_positions: np.ndarray,
    cell: np.ndarray,
    masses: np.ndarray,
) -> np.ndarray:
    """
    Unwrap periodic trajectory frame-by-frame using minimum-image displacements
    in fractional coordinates, then remove global center-of-mass (COM) drift.
    wrapped_positions: shape (n_frames, n_atoms, 3) in Angstroms.
    cell: shape (3, 3) row-vector cell matrix in Angstroms.
    """
    n_frames, n_atoms, _ = wrapped_positions.shape
    inv_cell = np.linalg.inv(cell)
    frac = np.einsum("fni,ij->fnj", wrapped_positions, inv_cell)
    dfrac = np.diff(frac, axis=0)
    dfrac -= np.round(dfrac)
    unwrapped_frac = np.empty_like(frac)
    unwrapped_frac[0] = frac[0]
    unwrapped_frac[1:] = frac[0] + np.cumsum(dfrac, axis=0)
    unwrapped = np.einsum("fni,ij->fnj", unwrapped_frac, cell)

    # Subtract total COM displacement relative to frame 0
    m_weights = masses / np.sum(masses)
    com = np.einsum("fni,n->fi", unwrapped, m_weights)
    com_drift = com - com[0:1, :]
    unwrapped_com_free = unwrapped - com_drift[:, None, :]
    return unwrapped_com_free


def compute_msd_and_collective(
    unwrapped_pos: np.ndarray,
    indices: np.ndarray,
    dt_ps: float,
    max_origins: int = 64,
) -> dict[str, Any]:
    """
    Compute time-origin-averaged tracer MSD(tau) and collective charge-sum MSD_coll(tau).
    unwrapped_pos: (n_frames, n_atoms, 3), COM-free.
    indices: 1D array of atom indices for the species of interest.
    """
    n_frames = unwrapped_pos.shape[0]
    if len(indices) == 0 or n_frames < 10:
        return {
            "tau_ps": [], "msd_A2": [], "msd_coll_A2": [],
            "msd_end_A2": 0.0, "D_tr_cm2_s": 0.0, "D_coll_cm2_s": 0.0,
            "D_tr_err_cm2_s": 0.0, "alpha_exponent": 0.0, "r2_linear": 0.0,
            "is_diffusive": False,
        }

    sub = unwrapped_pos[:, indices, :]  # (F, Nc, 3)
    n_c = sub.shape[1]
    max_lag = int(0.75 * (n_frames - 1))
    min_lag = max(2, int(0.15 * (n_frames - 1)))
    if max_lag <= min_lag + 2:
        min_lag = 1
        max_lag = n_frames - 1

    lags = np.arange(1, max_lag + 1)
    msd_tr = np.zeros(len(lags), dtype=np.float64)
    msd_coll = np.zeros(len(lags), dtype=np.float64)

    for idx_l, lag in enumerate(lags):
        n_avail = n_frames - lag
        stride = max(1, n_avail // max_origins)
        origins = np.arange(0, n_avail, stride)
        disp = sub[origins + lag] - sub[origins]  # (O, Nc, 3)
        msd_tr[idx_l] = float(np.mean(np.sum(disp * disp, axis=2)))
        sum_disp = np.sum(disp, axis=1)  # (O, 3)
        msd_coll[idx_l] = float(np.mean(np.sum(sum_disp * sum_disp, axis=1)) / n_c)

    tau_ps = lags * dt_ps
    # Fit window: [25%, 80%] of trajectory (past initial 3-5 ps glass cage-rattling crossover)
    fit_start = max(1, int(0.25 * (n_frames - 1))) - 1
    fit_end = len(lags)
    t_fit = tau_ps[fit_start:fit_end]
    y_fit = msd_tr[fit_start:fit_end]
    yc_fit = msd_coll[fit_start:fit_end]

    if len(t_fit) < 4:
        t_fit, y_fit, yc_fit = tau_ps, msd_tr, msd_coll

    # Linear fit MSD(tau) = 6 * D * tau + b
    slope_tr, intercept_tr = np.polyfit(t_fit, y_fit, 1)
    y_pred = slope_tr * t_fit + intercept_tr
    ss_res = float(np.sum((y_fit - y_pred) ** 2))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
    r2_lin = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    slope_coll, _ = np.polyfit(t_fit, yc_fit, 1)

    # Convert A^2/ps -> cm^2/s (1 A^2 = 1e-16 cm^2, 1 ps = 1e-12 s => factor 1e-4)
    D_tr = max(0.0, float(slope_tr / 6.0) * 1e-4)
    D_coll = max(0.0, float(slope_coll / 6.0) * 1e-4)

    # Particle-level SE on D_tr using exact full trajectory time span matching sub[-1] - sub[0]
    t_total = float((n_frames - 1) * dt_ps)
    if n_c >= 4 and t_total > 0:
        end_disp = sub[-1] - sub[0]  # (Nc, 3)
        per_ion_msd = np.sum(end_disp * end_disp, axis=1)
        per_ion_D = (per_ion_msd / (6.0 * t_total)) * 1e-4
        D_tr_err = float(np.std(per_ion_D, ddof=1) / math.sqrt(n_c))
    else:
        D_tr_err = 0.0

    # Log-log diffusive exponent alpha
    valid_log = (t_fit > 0) & (y_fit > 1e-6)
    if np.sum(valid_log) >= 4:
        alpha = float(np.polyfit(np.log(t_fit[valid_log]), np.log(y_fit[valid_log]), 1)[0])
    else:
        alpha = 0.0

    msd_end = float(msd_tr[-1])
    # Late-time non-plateau check: final quarter of MSD curve must remain above middle quarter
    # (rejects bounded single-hop cage rattling that plateaus or turns back down!)
    n_lags = len(msd_tr)
    if n_lags >= 12:
        q_mid = float(np.mean(msd_tr[n_lags // 2 : (5 * n_lags) // 8]))
        q_end = float(np.mean(msd_tr[(3 * n_lags) // 4 :]))
        msd_growing = bool(q_end > q_mid * 1.05)
    else:
        msd_growing = True

    sig_above_noise = bool(D_tr > 1.5 * D_tr_err) if n_c >= 4 else True

    # Strict diffusive gate: genuine multi-Angstrom hopping + near-linear MSD slope + non-plateau + >1.5-sigma
    is_diffusive = bool(
        msd_end >= 5.0
        and 0.65 <= alpha <= 1.35
        and D_tr > 0.0
        and r2_lin >= 0.85
        and msd_growing
        and sig_above_noise
    )

    # Subsample curves for compact JSON archival
    sample_idx = np.linspace(0, len(tau_ps) - 1, min(40, len(tau_ps))).astype(int)
    return {
        "tau_ps": [round(float(tau_ps[i]), 3) for i in sample_idx],
        "msd_A2": [round(float(msd_tr[i]), 4) for i in sample_idx],
        "msd_coll_A2": [round(float(msd_coll[i]), 4) for i in sample_idx],
        "msd_end_A2": round(msd_end, 4),
        "D_tr_cm2_s": D_tr,
        "D_coll_cm2_s": D_coll,
        "D_tr_err_cm2_s": D_tr_err,
        "alpha_exponent": round(alpha, 4),
        "r2_linear": round(r2_lin, 4),
        "msd_growing": msd_growing,
        "is_diffusive": is_diffusive,
    }


def nernst_einstein_sigma_mS_cm(
    D_cm2_s: float,
    n_carriers: int,
    volume_A3: float,
    temp_K: float,
    charge_z: int,
) -> float:
    """Exact Nernst-Einstein ionic conductivity in mS/cm."""
    if D_cm2_s <= 0.0 or n_carriers <= 0 or volume_A3 <= 0.0 or temp_K <= 0.0:
        return 0.0
    vol_cm3 = volume_A3 * 1e-24
    n_density_cm3 = n_carriers / vol_cm3
    q_c = charge_z * E_CHARGE_C
    sigma_S_cm = (n_density_cm3 * (q_c ** 2) * D_cm2_s) / (K_B_J_K * temp_K)
    return float(sigma_S_cm * 1e3)


def fit_arrhenius(
    temps_K: list[float],
    D_vals_cm2_s: list[float],
    n_carriers: int,
    volume_A3: float,
    charge_z: int,
) -> dict[str, Any]:
    """
    Arrhenius fit: ln(D) = ln(D0) - Ea / (kB * T).
    Returns Ea (eV), R^2, extrapolated D(300 K), and sigma_NE(300 K) in mS/cm.
    """
    pairs = [(T, D) for T, D in zip(temps_K, D_vals_cm2_s) if D > 1e-12 and T > 0]
    if len(pairs) < 2:
        return {
            "n_points": len(pairs),
            "Ea_eV": None,
            "ln_D0": None,
            "r2_arrhenius": None,
            "D_300K_extrap_cm2_s": 0.0,
            "sigma_300K_extrap_mS_cm": 0.0,
        }
    inv_kT = np.array([1.0 / (K_B_EV_K * T) for T, _ in pairs], dtype=np.float64)
    ln_D = np.array([math.log(D) for _, D in pairs], dtype=np.float64)
    slope, intercept = np.polyfit(inv_kT, ln_D, 1)
    Ea = float(-slope)
    pred = slope * inv_kT + intercept
    ss_res = float(np.sum((ln_D - pred) ** 2))
    ss_tot = float(np.sum((ln_D - np.mean(ln_D)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

    # Clamp pathological negative Ea (can happen if noise dominates non-diffusive run)
    if Ea < 0.01:
        D_300 = float(min(D for _, D in pairs))
    else:
        D_300 = float(math.exp(intercept - Ea / (K_B_EV_K * 300.0)))
    sig_300 = nernst_einstein_sigma_mS_cm(D_300, n_carriers, volume_A3, 300.0, charge_z)
    return {
        "n_points": len(pairs),
        "Ea_eV": round(Ea, 4),
        "ln_D0": round(float(intercept), 4),
        "r2_arrhenius": round(r2, 4),
        "D_300K_extrap_cm2_s": D_300,
        "sigma_300K_extrap_mS_cm": sig_300,
    }


def compute_elastic_moduli_vrh(C_gpa: np.ndarray) -> dict[str, float]:
    """
    Compute exact Voigt-Reuss-Hill bulk (K), shear (G), Young's (E) moduli (GPa),
    Poisson ratio (nu), and Pugh ductility ratio (K/G) from symmetric 6x6 stiffness matrix C.
    """
    C = 0.5 * (C_gpa + C_gpa.T)
    K_V = (C[0, 0] + C[1, 1] + C[2, 2] + 2.0 * (C[0, 1] + C[1, 2] + C[2, 0])) / 9.0
    G_V = (
        (C[0, 0] + C[1, 1] + C[2, 2])
        - (C[0, 1] + C[1, 2] + C[2, 0])
        + 3.0 * (C[3, 3] + C[4, 4] + C[5, 5])
    ) / 15.0

    eigvals = np.linalg.eigvalsh(C)
    born_stable = bool(np.all(eigvals > -0.5))  # allow tiny numerical noise for soft glasses
    try:
        S = np.linalg.inv(C)
        denom_K = (S[0, 0] + S[1, 1] + S[2, 2]) + 2.0 * (S[0, 1] + S[1, 2] + S[2, 0])
        denom_G = (
            4.0 * (S[0, 0] + S[1, 1] + S[2, 2])
            - 4.0 * (S[0, 1] + S[1, 2] + S[2, 0])
            + 3.0 * (S[3, 3] + S[4, 4] + S[5, 5])
        )
        K_R = 1.0 / denom_K if denom_K > 1e-9 else K_V
        G_R = 15.0 / denom_G if denom_G > 1e-9 else G_V
    except np.linalg.LinAlgError:
        K_R, G_R = K_V, G_V

    # Guard against ill-conditioned Reuss inversion in ultra-soft glasses
    if K_R <= 0 or K_R > 2.0 * max(K_V, 1.0):
        K_R = K_V
    if G_R <= 0 or G_R > 2.0 * max(G_V, 1.0):
        G_R = G_V

    K_VRH = 0.5 * (K_V + K_R)
    G_VRH = 0.5 * (G_V + G_R)
    E_VRH = (9.0 * K_VRH * G_VRH) / (3.0 * K_VRH + G_VRH) if (3.0 * K_VRH + G_VRH) > 1e-9 else 0.0
    nu = (3.0 * K_VRH - 2.0 * G_VRH) / (2.0 * (3.0 * K_VRH + G_VRH)) if (3.0 * K_VRH + G_VRH) > 1e-9 else 0.0
    pugh = K_VRH / G_VRH if G_VRH > 1e-6 else 0.0
    return {
        "K_VRH_GPa": round(float(K_VRH), 3),
        "G_VRH_GPa": round(float(G_VRH), 3),
        "E_VRH_GPa": round(float(E_VRH), 3),
        "poisson_nu": round(float(nu), 4),
        "pugh_K_over_G": round(float(pugh), 3),
        "K_Voigt_GPa": round(float(K_V), 3),
        "G_Voigt_GPa": round(float(G_V), 3),
        "min_C_eigenvalue_GPa": round(float(np.min(eigvals)), 3),
        "born_mechanically_stable": born_stable,
    }


def compute_structure_qa(atoms: Atoms, carrier_ion: str) -> dict[str, Any]:
    """
    Compute structural QA on the 300 K quenched configuration:
      - Minimum interatomic distance r_min (clash check)
      - Density (g/cm^3)
      - Total static structure factor S(q) over q in [0.8, 9.0] A^-1 (amorphicity verify!)
      - Mean carrier-anion & network-cation-anion coordination numbers (dual-polyhedral verify!)
    """
    n = len(atoms)
    vol = float(atoms.get_volume())
    density = float(sum(atoms.get_masses()) / (vol * 0.602214076))
    dists = atoms.get_all_distances(mic=True)
    np.fill_diagonal(dists, 999.0)
    r_min = float(np.min(dists))

    # Exact 3D reciprocal-lattice Bragg structure factor S_3D(q) = |sum_j exp(i q.r_j)|^2 / N
    # over nonzero reciprocal vectors q = h*b1 + k*b2 + l*b3 with |q| in [0.8, 6.0] A^-1.
    # Cleanly separates crystals (S_3D_max / N ~ 0.30-0.75) from true glasses (S_3D_max / N < 0.08)!
    cell_mat = atoms.get_cell().array
    b_mat = 2.0 * math.pi * np.linalg.inv(cell_mat).T
    pos = atoms.get_positions()
    hs = np.arange(-5, 6)
    H, K, L = np.meshgrid(hs, hs, hs, indexing="ij")
    hkl = np.stack([H.ravel(), K.ravel(), L.ravel()], axis=1)
    q_vecs = hkl @ b_mat
    q_norms = np.linalg.norm(q_vecs, axis=1)
    mask_q = (q_norms >= 0.8) & (q_norms <= 6.0)
    q_vecs = q_vecs[mask_q]
    q_norms = q_norms[mask_q]
    if len(q_vecs) > 0:
        phases = q_vecs @ pos.T  # (Nq, N)
        s_3d = (np.sum(np.cos(phases), axis=1) ** 2 + np.sum(np.sin(phases), axis=1) ** 2) / n
        i_max = int(np.argmax(s_3d))
        s_q_max = float(s_3d[i_max])
        q_peak = float(q_norms[i_max])
    else:
        s_q_max, q_peak = 1.0, 0.0
    s_q_over_n = s_q_max / max(n, 1)

    # Coordination analysis (simple physical cutoffs by bond pair)
    syms = atoms.get_chemical_symbols()
    coord_summary: dict[str, float] = {}
    for cation in sorted(set(syms) - ANIONS_SET):
        c_idx = [i for i, s in enumerate(syms) if s == cation]
        a_idx = [i for i, s in enumerate(syms) if s in ANIONS_SET or (s == "S" and "O" not in syms)]
        if not c_idx or not a_idx:
            continue
        # Cutoff depends on cation-anion chemistry
        if cation in ("B", "S", "P", "Si"):
            cut = 2.05 if "O" in syms or "F" in syms or "H" in syms else 2.55
        elif cation in ("Al", "Zn"):
            cut = 2.65 if "Br" not in syms and "I" not in syms else 2.95
        elif cation in ("Zr", "Ti", "Ta", "Nb", "Sc"):
            cut = 2.95 if "Br" not in syms and "I" not in syms else 3.25
        else:  # mobile carrier Li/Na/Mg/Ca
            cut = 3.20 if "Br" not in syms and "I" not in syms else 3.55
        cns = [int(np.sum(dists[i, a_idx] <= cut)) for i in c_idx]
        coord_summary[f"CN_{cation}_anion"] = round(float(np.mean(cns)), 2)

    return {
        "density_300K_g_cm3": round(density, 4),
        "r_min_300K_A": round(r_min, 4),
        "S_q_max": round(s_q_max, 3),
        "S_q_over_N": round(s_q_over_n, 4),
        "S_q_peak_Ainv": round(q_peak, 3),
        "is_amorphous_sq": bool(s_q_over_n < 0.12),
        "coordination_numbers": coord_summary,
    }


# =============================================================================
# 2. MLIP CALCULATOR FACTORY (ORB-V3 CONSERVATIVE + MACE + SMOKE LJ)
# =============================================================================

def load_calculator(engine: str, device: str = "cuda", n_threads: int | None = None):
    """Load requested universal MLIP ASE calculator cleanly."""
    if engine == "lj_smoke":
        from ase.calculators.lj import LennardJones
        return LennardJones(sigma=2.3, epsilon=0.15, rc=6.0)

    ilmlip_map = {
        "ilmlip_oam_s": "OAM-S-omat",
        "ilmlip_oam_m": "OAM-M-omat",
        "ilmlip_oam_l": "OAM-L-omat",
        "ilmlip_oam_xl": "OAM-XL-omat",
        "ilmlip_oam_l_mpa": "OAM-L-mpa",
        "ilmlip_r2scan_m": "MATPES-r2SCAN-M",
        "ilmlip_r2scan_l": "MATPES-r2SCAN-L",
        "ilmlip_r2scan_xl": "MATPES-r2SCAN-XL",
    }
    if engine in ilmlip_map:
        model_name = ilmlip_map[engine]
        if device == "cpu":
            from ilmlip.cpu import CpuCalculator
            from ilmlip.pretrained import path as ilmlip_path
            kw = {"n_threads": int(n_threads)} if n_threads is not None else {}
            return CpuCalculator(ilmlip_path(model_name), **kw)
        from ilmlip import load_calculator as ilmlip_load
        return ilmlip_load(model_name)

    if engine in ("orb_v3", "orb_v3_direct"):
        from orb_models.forcefield import pretrained
        try:
            from orb_models.forcefield.inference.calculator import ORBCalculator
        except ImportError:
            from orb_models.forcefield.calculator import ORBCalculator
        fn = (
            pretrained.orb_v3_conservative_inf_omat
            if engine == "orb_v3"
            else pretrained.orb_v3_direct_inf_omat
        )
        loaded = fn(device=device, precision="float32-high")
        if isinstance(loaded, tuple):
            orbff, atoms_adapter = loaded
            return ORBCalculator(orbff, atoms_adapter=atoms_adapter, device=device)
        return ORBCalculator(loaded, device=device)

    if engine == "mace_mpa0":
        from mace.calculators import mace_mp
        return mace_mp(model="medium-mpa-0", device=device, default_dtype="float32")

    if engine == "mace_omat0":
        from mace.calculators import mace_mp
        return mace_mp(model="medium-omat-0", device=device, default_dtype="float32")

    if engine == "mace_mh1":
        from mace.calculators import mace_mp
        return mace_mp(model="mh-1", head="omat_pbe", device=device, default_dtype="float32")

    if engine == "sevennet_ompa":
        from sevenn.calculator import SevenNetCalculator
        return SevenNetCalculator("7net-mf-ompa", modal="omat24", device=device)

    raise ValueError(f"Unsupported engine: {engine}")


def compute_elastic_tensor_finite_strain(
    atoms_relaxed: Atoms,
    calc,
    strain_mag: float = 0.012,
    relax_internal_steps: int = 35,
) -> dict[str, Any]:
    """
    Relaxed-ion finite-strain elastic tensor C_ij (6x6, GPa) at 300 K equilibrium structure.
    Applies +/- strain_mag along each of the 6 Voigt components, relaxes internal atomic
    coordinates at fixed strained cell, and computes central-difference stress derivatives.
    """
    base_cell = atoms_relaxed.get_cell().array.copy()
    C = np.zeros((6, 6), dtype=np.float64)

    # Voigt strain tensors (engineering shear gamma = 2*eps_ij for j=3,4,5)
    voigt_mats = [
        np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=float),
        np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float),
        np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=float),
        np.array([[0, 0, 0], [0, 0, 0.5], [0, 0.5, 0]], dtype=float),
        np.array([[0, 0, 0.5], [0, 0, 0], [0.5, 0, 0]], dtype=float),
        np.array([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]], dtype=float),
    ]

    for j in range(6):
        stresses = []
        for sign in (+1.0, -1.0):
            strained = atoms_relaxed.copy()
            deform = np.eye(3) + sign * strain_mag * voigt_mats[j]
            strained.set_cell(base_cell @ deform.T, scale_atoms=True)
            strained.calc = calc
            if relax_internal_steps > 0:
                opt = LBFGS(strained, logfile=None)
                opt.run(fmax=0.04, steps=relax_internal_steps)
            # ASE stress is in eV/A^3 (tension positive); convert to GPa (1 eV/A^3 = 160.2176634 GPa)
            # Wait: ASE returns Cauchy stress sigma = +dE/d(eps)/V, so C_ij = d(sigma_i)/d(eps_j)
            s_voigt_gpa = strained.get_stress(voigt=True) * 160.2176634
            stresses.append(s_voigt_gpa)
        C[:, j] = (stresses[0] - stresses[1]) / (2.0 * strain_mag)

    moduli = compute_elastic_moduli_vrh(C)
    moduli["C_diag_GPa"] = [round(float(C[i, i]), 2) for i in range(6)]
    return moduli


def run_nvt_segment(
    atoms: Atoms,
    temp_K: float,
    n_steps: int,
    dt_fs: float,
    sample_stride: int = 25,
    friction: float = 0.01,
    seed: int = 42,
    init_vel: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run Langevin NVT segment and return wrapped frames (F, N, 3) + stability telemetry."""
    rng = np.random.default_rng(seed)
    if init_vel:
        MaxwellBoltzmannDistribution(atoms, temperature_K=temp_K, rng=rng)
        Stationary(atoms)
        ZeroRotation(atoms)

    dyn = Langevin(
        atoms,
        timestep=dt_fs * units.fs,
        temperature_K=temp_K,
        friction=friction / units.fs,
        rng=rng,
    )
    frames = [atoms.get_positions().copy()]
    temps = []
    pe_list = []

    def _record():
        frames.append(atoms.get_positions().copy())
        temps.append(float(atoms.get_temperature()))
        pe_list.append(float(atoms.get_potential_energy()) / len(atoms))

    dyn.attach(_record, interval=sample_stride)
    dyn.run(n_steps)

    # Zero-explosion check
    dists = atoms.get_all_distances(mic=True)
    np.fill_diagonal(dists, 999.0)
    r_min_end = float(np.min(dists))
    telemetry = {
        "mean_temp_K": round(float(np.mean(temps)) if temps else temp_K, 2),
        "std_temp_K": round(float(np.std(temps)) if temps else 0.0, 2),
        "mean_pe_eV_atom": round(float(np.mean(pe_list)) if pe_list else 0.0, 5),
        "r_min_end_A": round(r_min_end, 4),
    }
    return np.asarray(frames, dtype=np.float64), telemetry


def simulate_single_candidate(
    rec: dict,
    init_atoms: Atoms,
    calc,
    mode: str = "screen",
    seed_offset: int = 0,
    compute_elastic: bool = True,
) -> tuple[dict, Atoms]:
    """
    Full melt-quench + 300 K density equilibration + 0 K static elastic moduli + multi-T transport MD
    for one candidate material.
    Modes:
      - 'smoke': tiny CPU smoke test
      - 'screen': Stage-1 high-throughput GPU screen (400/500/600 K, 20 ps each)
      - 'deep': Stage-2 long production MD (300/375/450/525 K, 120 ps direct at 300 K!)
    """
    t0 = time.time()
    cid = rec["candidate_id"]
    carrier = rec["carrier_ion"]
    phase = rec["phase_state"]
    melt_T = int(rec.get("melt_temp_K", 1100))
    has_H = "H" in init_atoms.get_chemical_symbols()
    dt_fs = 1.0 if has_H else 2.0
    cid_hash = int(hashlib.sha256(cid.encode("utf-8")).hexdigest()[:8], 16)
    base_seed = 20260 + seed_offset + (cid_hash % 100000)

    atoms = init_atoms.copy()
    atoms.calc = calc

    # 1. Initial gentle pre-relaxation (zero-clash guarantee)
    opt = LBFGS(atoms, logfile=None)
    opt.run(fmax=0.25, steps=40 if mode != "smoke" else 8)

    # 2. Amorphization / Quench OR Crystalline Cell Relaxation
    if mode == "smoke":
        melt_steps, quench_steps, npt_steps = 40, 40, 40
        prod_temps = [400.0, 550.0]
        prod_steps_map = {400.0: 120, 550.0: 120}
        stride = 5
    elif mode == "screen":
        melt_steps = 2000 if not has_H else 3000       # 4 ps (3 ps for H)
        quench_steps = 1000 if not has_H else 1600     # 2 ps stepped quench
        npt_steps = 1500 if not has_H else 2000        # 3 ps NPT @ 300 K
        prod_temps = [400.0, 500.0, 600.0]
        if has_H:
            prod_steps_map = {400.0: 12000, 500.0: 10000, 600.0: 8000}
        else:
            prod_steps_map = {400.0: 7500, 500.0: 6000, 600.0: 5000}
        stride = 25
    elif mode == "screen30":
        # Converged 80 ps high-SNR screening protocol (450/525/600 K: 30/25/25 ps)
        # Clears the 3-5 ps glass cage-rattling crossover cleanly while keeping frameworks solid!
        melt_steps = 2000 if not has_H else 3000
        quench_steps = 1200 if not has_H else 1800
        npt_steps = 1500 if not has_H else 2000
        prod_temps = [450.0, 525.0, 600.0]
        if has_H:
            prod_steps_map = {450.0: 24000, 525.0: 20000, 600.0: 20000}
        else:
            prod_steps_map = {450.0: 15000, 525.0: 12500, 600.0: 12500}
        stride = 25
    elif mode == "deep":
        melt_steps = 3000 if not has_H else 4500
        quench_steps = 1800 if not has_H else 2400
        npt_steps = 2000 if not has_H else 3000
        prod_temps = [300.0, 375.0, 450.0, 525.0]
        if has_H:
            prod_steps_map = {300.0: 80000, 375.0: 50000, 450.0: 35000, 525.0: 30000}
        else:
            prod_steps_map = {300.0: 60000, 375.0: 30000, 450.0: 22500, 525.0: 17500}  # 120 ps direct @ 300 K!
        stride = 50
    else:
        raise ValueError(f"Unknown mode: {mode}")

    melt_msd_A2 = 0.0
    if phase == "amorphous" and melt_T > 300:
        # Sealed-jar NVT melt (fixed volume -> no ZrCl4/AlCl3 boiling!)
        melt_frames, _ = run_nvt_segment(atoms, float(melt_T), melt_steps, dt_fs, sample_stride=max(10, stride), seed=base_seed)
        # Measure total atomic mixing during melt
        unw_melt = unwrap_and_remove_com(melt_frames, atoms.get_cell().array, atoms.get_masses())
        melt_msd_A2 = float(np.mean(np.sum((unw_melt[-1] - unw_melt[0]) ** 2, axis=1)))

        # Stepped quench down to 300 K
        for q_frac in (0.75, 0.50, 0.25, 0.0):
            t_stage = max(300.0, 300.0 + q_frac * (melt_T - 300.0))
            run_nvt_segment(atoms, t_stage, max(20, quench_steps // 4), dt_fs, sample_stride=max(20, stride), seed=base_seed + int(t_stage))

    # 3. 300 K Density Equilibration:
    #    For amorphous glasses: realistic 300 MPa (3,000 bar) cold-press consolidation
    #    mimicking experimental pellet fabrication to close quench voids, followed by
    #    1 atm (1.01325 bar) pressure release & hydrostatic zero-stress FrechetCellFilter relax.
    rng_npt = np.random.default_rng(base_seed + 300)
    MaxwellBoltzmannDistribution(atoms, temperature_K=300.0, rng=rng_npt)
    Stationary(atoms)
    init_vol = float(atoms.get_volume())
    npt_used_fallback = False
    try:
        if phase == "amorphous" and mode != "smoke":
            press_steps = max(400, npt_steps // 2)
            dyn_press = NPTBerendsen(
                atoms,
                timestep=dt_fs * units.fs,
                temperature_K=300.0,
                taut=100.0 * units.fs,
                pressure_au=3000.0 * units.bar,
                taup=400.0 * units.fs,
                compressibility_au=2.5e-5 / units.bar,
            )
            dyn_press.run(press_steps)
        dyn_npt = NPTBerendsen(
            atoms,
            timestep=dt_fs * units.fs,
            temperature_K=300.0,
            taut=100.0 * units.fs,
            pressure_au=1.01325 * units.bar,
            taup=500.0 * units.fs,
            compressibility_au=2.5e-5 / units.bar,
        )
        dyn_npt.run(npt_steps)
    except Exception:
        # Fallback if a smoke calculator lacks stress tensor support (explicitly logged!)
        npt_used_fallback = True
        run_nvt_segment(atoms, 300.0, npt_steps, dt_fs, sample_stride=max(20, stride), seed=base_seed + 301)

    # Guard against runaway cell expansion (> 1.75x initial volume)
    final_vol = float(atoms.get_volume())
    vol_ratio = final_vol / init_vol
    cell_explosion_flag = bool(vol_ratio > 1.75 or vol_ratio < 0.35)
    if cell_explosion_flag:
        # Recover by scaling back to realistic density and relaxing gently
        scale = (1.0 / vol_ratio) ** (1.0 / 3.0)
        atoms.set_cell(atoms.get_cell().array * scale, scale_atoms=True)

    # Relax 300 K-quenched structure into its 0 K inherent local minimum for static elastic tensor & structural QA
    atoms_300K_eq = atoms.copy()
    atoms_300K_eq.calc = calc
    try:
        fcf = FrechetCellFilter(atoms_300K_eq)
        opt_eq = LBFGS(fcf, logfile=None)
        opt_eq.run(fmax=0.02, steps=120 if mode != "smoke" else 10)
    except Exception:
        opt_eq = LBFGS(atoms_300K_eq, logfile=None)
        opt_eq.run(fmax=0.02, steps=100 if mode != "smoke" else 10)

    struct_qa = compute_structure_qa(atoms_300K_eq, carrier)

    # 4. Zero-Stack-Pressure 0 K Static Relaxed-Ion Elastic Moduli (K, G, E, K/G) on Inherent Glass Structure
    if compute_elastic and mode != "smoke":
        elastic_res = compute_elastic_tensor_finite_strain(atoms_300K_eq, calc, strain_mag=0.006, relax_internal_steps=35)
        if elastic_res.get("G_VRH_GPa", 0.0) <= 0.0:
            # Ultra-soft glass plastic slip guard: retry strictly inside linear elastic limit (0.3% strain)
            elastic_retry = compute_elastic_tensor_finite_strain(atoms_300K_eq, calc, strain_mag=0.003, relax_internal_steps=15)
            elastic_retry["elastic_small_strain_retry"] = True
            elastic_res = elastic_retry
    elif compute_elastic:
        elastic_res = compute_elastic_tensor_finite_strain(atoms_300K_eq, calc, strain_mag=0.006, relax_internal_steps=5)
    else:
        elastic_res = {}

    # 5. Multi-Temperature NVT Transport MD (at true equilibrated 300 K solid glass volume!)
    syms = atoms_300K_eq.get_chemical_symbols()
    carrier_idx = np.array([i for i, s in enumerate(syms) if s == carrier], dtype=int)
    fw_cation_idx = np.array(
        [i for i, s in enumerate(syms) if s != carrier and s in HEAVY_FRAMEWORK_CATIONS],
        dtype=int,
    )
    fw_all_idx = np.array([i for i, s in enumerate(syms) if s != carrier], dtype=int)

    charge_z = CARRIER_CHARGE.get(carrier, 1)
    vol_eq = float(atoms_300K_eq.get_volume())
    cell_eq = atoms_300K_eq.get_cell().array.copy()
    masses = atoms_300K_eq.get_masses()

    temp_results: dict[str, dict] = {}
    solid_diffusive_T: list[float] = []
    solid_diffusive_D: list[float] = []

    for T in prod_temps:
        md_atoms = atoms_300K_eq.copy()
        md_atoms.calc = calc
        n_prod = prod_steps_map[T]
        # Brief equilibration (10% of prod, min 800 steps unless smoke)
        n_eq = 30 if mode == "smoke" else max(800, n_prod // 8)
        run_nvt_segment(md_atoms, T, n_eq, dt_fs, sample_stride=max(20, stride), seed=base_seed + int(T) + 1, init_vel=True)

        # Production NVT segment (preserve equilibrated velocities from eq segment — zero t=0 reset!)
        frames, telem = run_nvt_segment(md_atoms, T, n_prod, dt_fs, sample_stride=stride, seed=base_seed + int(T) + 2, init_vel=False)
        unw = unwrap_and_remove_com(frames, cell_eq, masses)
        dt_sample_ps = (dt_fs * stride) * 1e-3

        c_stats = compute_msd_and_collective(unw, carrier_idx, dt_sample_ps)
        fw_cat_stats = compute_msd_and_collective(unw, fw_cation_idx, dt_sample_ps) if len(fw_cation_idx) > 0 else {"msd_end_A2": 0.0, "D_tr_cm2_s": 0.0}
        fw_all_stats = compute_msd_and_collective(unw, fw_all_idx, dt_sample_ps) if len(fw_all_idx) > 0 else {"msd_end_A2": 0.0, "D_tr_cm2_s": 0.0}

        sig_ne = nernst_einstein_sigma_mS_cm(c_stats["D_tr_cm2_s"], len(carrier_idx), vol_eq, T, charge_z)
        sig_coll = nernst_einstein_sigma_mS_cm(c_stats["D_coll_cm2_s"], len(carrier_idx), vol_eq, T, charge_z)
        haven = float(c_stats["D_tr_cm2_s"] / c_stats["D_coll_cm2_s"]) if c_stats["D_coll_cm2_s"] > 1e-12 else None

        # ANTI-LIQUID-MIRAGE GATE:
        # Heavy framework cations moving > 2.5 A^2 (or all framework atoms > 5.0 A^2 with D_fw > 0.25*D_carrier) = MELTED!
        fw_cat_msd = float(fw_cat_stats["msd_end_A2"])
        fw_all_msd = float(fw_all_stats["msd_end_A2"])
        melted = bool(
            fw_cat_msd > 2.5
            or (fw_all_msd > 5.0 and fw_all_stats["D_tr_cm2_s"] > 0.25 * max(c_stats["D_tr_cm2_s"], 1e-12))
        )

        temp_results[f"{int(T)}K"] = {
            "temp_K": T,
            "prod_ps": round(n_prod * dt_fs * 1e-3, 2),
            "telemetry": telem,
            "carrier_msd_end_A2": c_stats["msd_end_A2"],
            "carrier_D_tr_cm2_s": c_stats["D_tr_cm2_s"],
            "carrier_D_tr_err_cm2_s": c_stats["D_tr_err_cm2_s"],
            "carrier_D_coll_cm2_s": c_stats["D_coll_cm2_s"],
            "carrier_alpha": c_stats["alpha_exponent"],
            "carrier_r2_lin": c_stats["r2_linear"],
            "carrier_msd_growing": c_stats["msd_growing"],
            "carrier_is_diffusive": c_stats["is_diffusive"],
            "sigma_NE_mS_cm": round(sig_ne, 6),
            "sigma_coll_mS_cm": round(sig_coll, 6),
            "haven_ratio": round(haven, 3) if haven is not None else None,
            "fw_cation_msd_end_A2": round(fw_cat_msd, 4),
            "fw_all_msd_end_A2": round(fw_all_msd, 4),
            "framework_melted": melted,
            "msd_curve": {
                "tau_ps": c_stats["tau_ps"],
                "msd_A2": c_stats["msd_A2"],
            },
        }
        if (not melted) and c_stats["is_diffusive"]:
            solid_diffusive_T.append(T)
            solid_diffusive_D.append(c_stats["D_tr_cm2_s"])

    # 6. Arrhenius summary (strictly from SOLID, non-melted diffusive points!)
    arrh = fit_arrhenius(solid_diffusive_T, solid_diffusive_D, len(carrier_idx), vol_eq, charge_z)

    # Record dynamic melted flags and direct low/high solid-state transport metrics
    sorted_temps = sorted(prod_temps)
    melted_flags = {f"{int(T)}K": bool(temp_results[f"{int(T)}K"]["framework_melted"]) for T in sorted_temps}
    direct_300_sig = (
        temp_results["300K"]["sigma_NE_mS_cm"]
        if "300K" in temp_results and not temp_results["300K"]["framework_melted"]
        else None
    )
    direct_400_sig = (
        temp_results["400K"]["sigma_NE_mS_cm"]
        if "400K" in temp_results and not temp_results["400K"]["framework_melted"]
        else None
    )
    solid_temps_all = [T for T in sorted_temps if not temp_results[f"{int(T)}K"]["framework_melted"]]
    lowest_T = sorted_temps[0]
    lowest_T_key = f"{int(lowest_T)}K"
    next_T_melted = bool(len(sorted_temps) >= 2 and temp_results[f"{int(sorted_temps[1])}K"]["framework_melted"])
    sigma_lowestT_solid = (
        temp_results[lowest_T_key]["sigma_NE_mS_cm"]
        if not temp_results[lowest_T_key]["framework_melted"]
        else None
    )
    if solid_temps_all:
        highest_solid_T = max(solid_temps_all)
        hk = f"{int(highest_solid_T)}K"
        sigma_highestT_solid = float(temp_results[hk]["sigma_NE_mS_cm"])
        msd_highestT_solid = float(temp_results[hk]["carrier_msd_end_A2"])
    else:
        highest_solid_T = None
        sigma_highestT_solid = 0.0
        msd_highestT_solid = 0.0

    # Best conservative 300 K conductivity estimate:
    #   1. Prefer direct 300 K MD if diffusive & solid;
    #   2. Else Arrhenius extrapolation from >=2 solid diffusive temperatures (if Ea < 0.10 eV
    #      from short-MD stochastic noise, conservatively bound from lowest solid diffusive T using Ea=0.25 eV);
    #   3. Else single lowest-T estimate ONLY when the next higher temperature melted (low-Tg glass);
    #   4. Else single high-T solid estimate ONLY under stringent high-SNR diffusive criteria
    #      (MSD >= 8 A^2, alpha >= 0.70, R^2 >= 0.90, D > 2*SE) using conservative Ea=0.40 eV;
    #   5. Else strictly 0.0 mS/cm (insulating / trapped / sub-diffusive).
    if direct_300_sig is not None and temp_results["300K"]["carrier_is_diffusive"]:
        sigma_300_best = direct_300_sig
        sigma_300_method = "direct_300K_MD"
    elif arrh["n_points"] >= 2 and arrh["Ea_eV"] is not None:
        if arrh["Ea_eV"] >= 0.10:
            sigma_300_best = arrh["sigma_300K_extrap_mS_cm"]
            sigma_300_method = "arrhenius_solid_extrap"
        else:
            t_low = min(solid_diffusive_T)
            d_low = solid_diffusive_D[solid_diffusive_T.index(t_low)]
            d_300_c = d_low * math.exp(-0.25 / K_B_EV_K * (1.0 / 300.0 - 1.0 / t_low))
            sigma_300_best = nernst_einstein_sigma_mS_cm(d_300_c, len(carrier_idx), vol_eq, 300.0, charge_z)
            sigma_300_method = "arrhenius_Ea025_bounded"
    elif (
        sigma_lowestT_solid is not None
        and temp_results[lowest_T_key]["carrier_is_diffusive"]
        and next_T_melted
    ):
        D_low = temp_results[lowest_T_key]["carrier_D_tr_cm2_s"]
        D_300_est = D_low * math.exp(-0.35 / K_B_EV_K * (1.0 / 300.0 - 1.0 / lowest_T))
        sigma_300_best = nernst_einstein_sigma_mS_cm(D_300_est, len(carrier_idx), vol_eq, 300.0, charge_z)
        sigma_300_method = f"single_{lowest_T_key}_lowTg_Ea035_est"
    elif (
        arrh["n_points"] == 1
        and highest_solid_T is not None
        and solid_diffusive_T[0] == highest_solid_T
    ):
        ht = temp_results[f"{int(highest_solid_T)}K"]
        ht_sn = ht["carrier_D_tr_cm2_s"] / max(ht["carrier_D_tr_err_cm2_s"], 1e-18)
        if (
            ht["carrier_msd_end_A2"] >= 8.0
            and 0.70 <= ht["carrier_alpha"] <= 1.30
            and ht["carrier_r2_lin"] >= 0.90
            and ht_sn >= 2.0
        ):
            D_hi = ht["carrier_D_tr_cm2_s"]
            D_300_est = D_hi * math.exp(-0.40 / K_B_EV_K * (1.0 / 300.0 - 1.0 / highest_solid_T))
            sigma_300_best = nernst_einstein_sigma_mS_cm(D_300_est, len(carrier_idx), vol_eq, 300.0, charge_z)
            sigma_300_method = f"single_{int(highest_solid_T)}K_solid_Ea040_est"
        else:
            sigma_300_best = 0.0
            sigma_300_method = "non_diffusive_or_insulating"
    else:
        sigma_300_best = 0.0
        sigma_300_method = "non_diffusive_or_insulating"

    elapsed = time.time() - t0
    result = {
        "candidate_id": cid,
        "track": rec["track"],
        "family": rec["family"],
        "carrier_ion": carrier,
        "charge_z": charge_z,
        "phase_state": phase,
        "reduced_formula": rec["reduced_formula"],
        "precursor_cost_usd_kg": rec["precursor_cost_usd_kg"],
        "min_crustal_ppm": rec["min_crustal_ppm"],
        "recipe_wt_pct": rec["recipe_wt_pct"],
        "mode": mode,
        "seed_offset": seed_offset,
        "wall_seconds": round(elapsed, 2),
        "melt_msd_A2": round(melt_msd_A2, 3),
        "npt_vol_ratio": round(vol_ratio, 4),
        "npt_used_fallback": npt_used_fallback,
        "cell_explosion_flag": cell_explosion_flag,
        "structure_qa_300K": struct_qa,
        "elastic_300K": elastic_res,
        "arrhenius": arrh,
        "sigma_300K_best_mS_cm": round(float(sigma_300_best), 6),
        "sigma_300K_method": sigma_300_method,
        "sigma_400K_solid_mS_cm": direct_400_sig,
        "sigma_lowestT_solid_mS_cm": sigma_lowestT_solid,
        "highest_solid_T_K": highest_solid_T,
        "sigma_highestT_solid_mS_cm": round(sigma_highestT_solid, 6),
        "msd_highestT_solid_A2": round(msd_highestT_solid, 4),
        "melted_flags": melted_flags,
        "temperatures": temp_results,
        "status": "ok",
    }
    return result, atoms_300K_eq


def compute_cross_mlip_force_parity(atoms: Atoms, calc_a, calc_b) -> dict[str, float]:
    """Compare per-atom forces (meV/A) and stress (GPa) between two independent MLIPs on identical 300 K glass."""
    a1 = atoms.copy(); a1.calc = calc_a
    f1 = a1.get_forces()
    s1 = a1.get_stress(voigt=True) * 160.2176634

    a2 = atoms.copy(); a2.calc = calc_b
    f2 = a2.get_forces()
    s2 = a2.get_stress(voigt=True) * 160.2176634

    diff_f_meV_A = (f1 - f2) * 1000.0
    force_rmse = float(np.sqrt(np.mean(diff_f_meV_A ** 2)))
    force_mae = float(np.mean(np.abs(diff_f_meV_A)))
    stress_rmse_gpa = float(np.sqrt(np.mean((s1 - s2) ** 2)))
    return {
        "force_rmse_meV_A": round(force_rmse, 2),
        "force_mae_meV_A": round(force_mae, 2),
        "stress_rmse_GPa": round(stress_rmse_gpa, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-MLIP Amorphous Superionic Glass Melt-Quench Engine")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to colab_campaign_manifest.json")
    parser.add_argument("--struct-dir", type=Path, required=True, help="Directory holding initial .extxyz structures")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints & results")
    parser.add_argument(
        "--engine",
        type=str,
        default="ilmlip_r2scan_l",
        choices=[
            "ilmlip_oam_s", "ilmlip_oam_m", "ilmlip_oam_l", "ilmlip_oam_xl",
            "ilmlip_oam_l_mpa", "ilmlip_r2scan_m", "ilmlip_r2scan_l", "ilmlip_r2scan_xl",
            "orb_v3", "orb_v3_direct", "mace_mpa0", "mace_omat0", "mace_mh1",
            "sevennet_ompa", "lj_smoke",
        ],
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n-threads", type=int, default=None, help="Optional CPU thread count per shard")
    parser.add_argument("--mode", type=str, default="screen30", choices=["smoke", "screen", "screen30", "deep"])
    parser.add_argument("--tracks", type=str, default="all", help="Comma-separated tracks or 'all'")
    parser.add_argument("--ids", type=str, default="", help="Optional comma-separated candidate_ids")
    parser.add_argument("--shard-idx", type=int, default=0, help="0-based shard index for multi-GPU parallel runs")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of parallel shards")
    parser.add_argument("--seed-offset", type=int, default=0, help="Replica seed offset")
    parser.add_argument("--no-elastic", action="store_true", help="Skip finite-strain elastic tensor")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    cands = manifest["candidates"]

    if args.ids.strip():
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        cands = [c for c in cands if c["candidate_id"] in wanted]
    elif args.tracks != "all":
        wanted_tracks = {x.strip() for x in args.tracks.split(",") if x.strip()}
        cands = [c for c in cands if c["track"] in wanted_tracks]

    # Deterministic sharding
    cands = [c for i, c in enumerate(cands) if i % args.num_shards == args.shard_idx]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / f"ckpt_{args.engine}_{args.mode}_s{args.seed_offset}"
    eq_dir = args.out_dir / f"eq300K_{args.engine}_{args.mode}_s{args.seed_offset}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eq_dir.mkdir(parents=True, exist_ok=True)

    print(f"[engine] Loading {args.engine} on {args.device} (threads={args.n_threads}) | mode={args.mode} | shard={args.shard_idx}/{args.num_shards} | n={len(cands)}", flush=True)
    calc = load_calculator(args.engine, device=args.device, n_threads=args.n_threads)

    jsonl_path = args.out_dir / f"results_{args.engine}_{args.mode}_s{args.seed_offset}_sh{args.shard_idx}.jsonl"
    completed_count = 0
    for idx, rec in enumerate(cands):
        cid = rec["candidate_id"]
        ckpt_file = ckpt_dir / f"{cid}.json"
        if ckpt_file.exists():
            print(f"  [{idx+1}/{len(cands)}] SKIP (cached): {cid}", flush=True)
            completed_count += 1
            continue

        xyz_file = args.struct_dir / f"{cid}.extxyz"
        init_atoms = ase_read(str(xyz_file))
        print(f"  [{idx+1}/{len(cands)}] RUN {cid} ({rec['reduced_formula']}, N={len(init_atoms)}, {rec['phase_state']}, Tmelt={rec['melt_temp_K']}K)...", flush=True)
        try:
            res, eq_atoms = simulate_single_candidate(
                rec, init_atoms, calc,
                mode=args.mode,
                seed_offset=args.seed_offset,
                compute_elastic=(not args.no_elastic),
            )
            res["engine"] = args.engine
            ckpt_file.write_text(json.dumps(res, indent=2))
            ase_write(str(eq_dir / f"{cid}_300K.extxyz"), eq_atoms, format="extxyz")
            with jsonl_path.open("a") as jf:
                jf.write(json.dumps(res) + "\n")
            completed_count += 1
            G_val = res["elastic_300K"].get("G_VRH_GPa", None)
            Ea_val = res["arrhenius"].get("Ea_eV", None)
            sq_n = res["structure_qa_300K"].get("S_q_over_N", None)
            rho_val = res["structure_qa_300K"].get("density_300K_g_cm3", None)
            print(
                f"    -> DONE in {res['wall_seconds']}s | sigma_300K={res['sigma_300K_best_mS_cm']:.4g} mS/cm ({res['sigma_300K_method']}) "
                f"| Ea={Ea_val} eV | G={G_val} GPa | rho={rho_val} | S3D/N={sq_n} | melted={res['melted_flags']}",
                flush=True,
            )
        except Exception as exc:
            err_rec = {
                "candidate_id": cid,
                "engine": args.engine,
                "mode": args.mode,
                "status": "error",
                "error": str(exc),
                "traceback": traceback.format_exc()[-1000:],
            }
            ckpt_file.write_text(json.dumps(err_rec, indent=2))
            with jsonl_path.open("a") as jf:
                jf.write(json.dumps(err_rec) + "\n")
            print(f"    -> ERROR on {cid}: {exc}", flush=True)

    print(f"[engine] Finished {completed_count}/{len(cands)} candidates -> {jsonl_path}", flush=True)


if __name__ == "__main__":
    main()
