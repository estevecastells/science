#!/usr/bin/env python3
"""Module 06 — Coupled Peri-Eccrine Neuro-Mast-Cell Biophysical Scenario Model (v1.1).

Mechanistic 5-ODE + 2-readout hypothesis model (unified verbatim with Methods 2.5 & browser simulator):
  1. Exploratory Endotype-Mixture Scenario Analysis across TWO explicit cohorts:
       - Scenario A (RemIND-Eligible Non-Anhidrotic CholU, excluding severe anhidrosis R_M3 < 0.35 per
         NCT05976243 Inclusion Criterion #5): examines partial hypohidrosis / mixed non-IgE bypass
       - Scenario B (Unrestricted All-CholU incl. severe anhidrotic CholU-Anhd excluded from Phase III trials)
     Note: Explicitly framed as mechanistic scenario exploration, NOT blind clinical prediction!
  2. Unbound Plasma PK (`C_free`, accounting for 65-95% plasma protein binding & ebastine -> carebastine
     first-pass metabolism) Anticholinergic Paradox Audit, paired with an explicit 5x dermal-accumulation
     sensitivity check and reporting BOTH histaminergic wheal suppression AND neurogenic stinging shift.
  3. Pure Mast-Cell Granule Depletion Sweat-Desensitization & Cold-Break Rebound (unified tau=36h resynthesis
     constant inside ODE and inter-day recovery, zero ad-hoc r_m3 priming hacks!).
  4. Expanded N=2,000 Latin Hypercube Global Sensitivity (±40% across all 11 kinetic rates PLUS drug efficacy
     and Hill cooperativity n in [3, 7]).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# Unified physiological parameter set (dimensionless or uM / nM / min)
# Granule resynthesis time constant unified at tau = 36 h -> k_g_resyn = 1 / (36 * 60) = 0.000463 / min
BASE_PARAMS: dict[str, float] = {
    "j_ach_max": 3.2,
    "j_pep_max": 1.2,
    "k_ache": 0.45,
    "k_m3_sink": 2.4,
    "km_m3": 0.6,
    "s_max": 1.0,
    "k_mgl_clear": 0.14,
    "k_deg_a": 0.16,
    "k_deg_b": 0.16,
    "k_m_half": 0.40,
    "k_a_spill_half": 2.75,
    "hill_n": 5.0,
    "k_h_clear": 0.11,
    "k_g_resyn": 1.0 / (36.0 * 60.0),  # Unified tau = 36 h (0.000463 / min)
    "w_non_h1": 0.30,
}


def simulate_provocation(
    sigma_ige: float,
    r_m3_integrity: float,
    eta_btk: float = 0.0,
    eta_ige: float = 0.0,
    eta_mrgprx2: float = 0.0,
    h1_block_ratio: float = 0.0,
    m3_block_ratio: float = 0.0,
    g_init: float = 1.0,
    dt_peak_c: float = 0.85,
    params: dict[str, float] | None = None,
    t_end: float = 60.0,
    dt: float = 0.25,
) -> dict[str, Any]:
    """Euler integration of the 5-state coupled peri-eccrine ODE (A, M, G, H, H_non) + 2 readouts (W, S_pain)."""
    p = BASE_PARAMS if params is None else params
    n_steps = int(t_end / dt)
    t_arr = np.linspace(0.0, t_end, n_steps + 1)

    A = 0.0
    M = 0.0
    G = g_init
    H = 0.0
    H_non = 0.0

    # Competitive receptor occupancy reduction of glandular CHRM3 sink: R_eff = R_M3 / (1 + [D]/Ki_M3)
    r_m3_eff = r_m3_integrity / (1.0 + m3_block_ratio)
    hill_n = p.get("hill_n", 5.0)

    A_hist = np.zeros(n_steps + 1)
    S_hist = np.zeros(n_steps + 1)
    M_hist = np.zeros(n_steps + 1)
    G_hist = np.zeros(n_steps + 1)
    W_hist = np.zeros(n_steps + 1)
    P_hist = np.zeros(n_steps + 1)
    rA_cum = 0.0
    rB_cum = 0.0

    for k in range(n_steps):
        t = t_arr[k]
        if t <= 20.0:
            dT = dt_peak_c * (1.0 - math.exp(-t / 6.0))
        else:
            dT = dt_peak_c * (1.0 - math.exp(-20.0 / 6.0)) * math.exp(-(t - 20.0) / 12.0)

        drive = max(0.0, (dT - 0.12) / 0.73)
        j_ach = p["j_ach_max"] * drive
        heat_retention = 1.0 + 1.2 * max(0.0, 0.85 - r_m3_eff)
        pep = p["j_pep_max"] * drive * heat_retention

        # 1. Cleft ACh dynamics (linear eccrine CHRM3 sink + AChE hydrolysis)
        dA = j_ach - (p["k_m3_sink"] * r_m3_eff + p["k_ache"]) * A
        A = max(0.0, A + dt * dA)

        # 2. Eccrine sweat production S(t)
        S = p["s_max"] * r_m3_eff * (A / (p["km_m3"] + A))

        # 3. Dermal MGL_1304 micro-leakage proportional to active sweat flux
        dM = 0.95 * S - p["k_mgl_clear"] * M
        M = max(0.0, M + dt * dM)

        # 4. Dual-axis mast-cell degranulation
        rA = p["k_deg_a"] * (1.0 - eta_btk) * (1.0 - eta_ige) * sigma_ige * (M * M) / (p["k_m_half"] ** 2 + M * M)
        ach_act = (A ** hill_n) / (p["k_a_spill_half"] ** hill_n + A ** hill_n)
        hypo_pen = max(0.0, (0.75 - r_m3_eff) / 0.75) ** 2
        pep_act = 0.55 * (pep ** 2) / (1.5 ** 2 + pep ** 2) * hypo_pen
        rB = p["k_deg_b"] * (1.0 - eta_mrgprx2) * (ach_act + pep_act)

        deg = (rA + rB) * G
        rA_cum += rA * G * dt
        rB_cum += rB * G * dt
        dG = -deg + p["k_g_resyn"] * (1.0 - G)
        G = float(np.clip(G + dt * dG, 0.0, 1.0))

        # 5. Dermal histamine & non-H1 mast-cell mediators
        dH = 2.0 * deg - p["k_h_clear"] * H
        H = max(0.0, H + dt * dH)
        dH_non = 2.0 * deg - 0.08 * H_non
        H_non = max(0.0, H_non + dt * dH_non)

        # 6. Algebraic clinical readouts: wheal W(t) & non-histaminergic neurogenic stinging S_pain(t)
        h1_sig = (H / 0.50) / (1.0 + (H / 0.50) + h1_block_ratio)
        non_h1_sig = (H_non / 0.55) / (1.0 + (H_non / 0.55))
        W = (1.0 - p["w_non_h1"]) * h1_sig + p["w_non_h1"] * non_h1_sig
        S_pain = 0.65 * ach_act + 0.35 * (pep ** 2) / (1.5 ** 2 + pep ** 2) * hypo_pen

        A_hist[k + 1] = A
        S_hist[k + 1] = S
        M_hist[k + 1] = M
        G_hist[k + 1] = G
        W_hist[k + 1] = W
        P_hist[k + 1] = S_pain

    tot_deg = max(rA_cum + rB_cum, 1e-9)
    return {
        "peak_wheal": round(float(W_hist.max()), 4),
        "peak_stinging_pain": round(float(P_hist.max()), 4),
        "composite_symptom": round(float(0.75 * W_hist.max() + 0.25 * P_hist.max()), 4),
        "auc_wheal": round(float(np.trapezoid(W_hist, t_arr)), 3),
        "peak_ach_um": round(float(A_hist.max()), 4),
        "total_sweat": round(float(np.trapezoid(S_hist, t_arr)), 3),
        "end_granules": round(float(G_hist[-1]), 4),
        "axis_a_fraction": round(float(rA_cum / tot_deg), 4),
        "axis_b_fraction": round(float(rB_cum / tot_deg), 4),
        "t": t_arr,
        "W": W_hist,
        "A": A_hist,
        "S": S_hist,
        "G": G_hist,
    }


def run_phase_diagram_and_scenarios() -> dict[str, Any]:
    """Exp 6.1: 2D Endotype Phase Diagram + Dual Exploratory Scenario Analysis (RemIND-Eligible vs Unrestricted)."""
    # Exact physiological quiescence control at (sigma_ige = 0.0, r_m3 = 1.0)
    healthy = simulate_provocation(0.0, 1.0)
    assert healthy["peak_wheal"] < 0.05, f"Healthy control (0.0, 1.0) must not flare! Got {healthy['peak_wheal']}"
    print(f"[1/4] Healthy control (sigma=0.0, R_M3=1.0) verified: peak_wheal={healthy['peak_wheal']:.4f}, peak_ACh={healthy['peak_ach_um']:.2f} uM", flush=True)

    # Consistent 4x clean H1 occupancy ratio (Cetirizine 4x C_free=216 nM / Ki=31.6 nM = 6.84; Bilastine 4x=248/44=5.64 -> median ~6.5)
    h1_4x_clean = 6.5

    sig_grid = np.linspace(0.0, 1.0, 40)
    rm3_grid = np.linspace(0.10, 1.0, 40)
    rows = []
    for sig in sig_grid:
        for rm3 in rm3_grid:
            r0 = simulate_provocation(float(sig), float(rm3))
            r_h1 = simulate_provocation(float(sig), float(rm3), h1_block_ratio=h1_4x_clean, m3_block_ratio=0.0)
            r_btk = simulate_provocation(float(sig), float(rm3), eta_btk=0.92)
            r_mrg = simulate_provocation(float(sig), float(rm3), eta_mrgprx2=0.88)
            r_dual = simulate_provocation(float(sig), float(rm3), eta_btk=0.92, eta_mrgprx2=0.88)
            rows.append({
                "sigma_ige": round(float(sig), 4),
                "r_m3_integrity": round(float(rm3), 4),
                "wheal_untreated": r0["peak_wheal"],
                "stinging_untreated": r0["peak_stinging_pain"],
                "wheal_h1_clean": r_h1["peak_wheal"],
                "wheal_btk_remibrutinib": r_btk["peak_wheal"],
                "wheal_mrgprx2_ep262": r_mrg["peak_wheal"],
                "wheal_dual_btk_mrgprx2": r_dual["peak_wheal"],
                "peak_ach_um": r0["peak_ach_um"],
                "axis_a_fraction": r0["axis_a_fraction"],
                "axis_b_fraction": r0["axis_b_fraction"],
                "btk_pct_reduction": round(100.0 * (r0["peak_wheal"] - r_btk["peak_wheal"]) / max(r0["peak_wheal"], 1e-6), 2),
                "dual_pct_reduction": round(100.0 * (r0["peak_wheal"] - r_dual["peak_wheal"]) / max(r0["peak_wheal"], 1e-6), 2),
            })
    pd.DataFrame(rows).to_csv(OUT / "biophysical_phase_diagram_2d.csv", index=False)

    # Scenario Analysis (illustrative mechanistic mixtures — NOT blind clinical predictions!):
    # (1) Unrestricted Real-World CholU (58% Axis A, 22% Mixed partial hypohidrosis, 20% Severe Anhidrotic Axis B)
    # (2) RemIND-Eligible Non-Anhidrotic Cohort (NCT05976243 Inclusion Criterion #5 explicitly EXCLUDED anhidrosis:
    #     70% Axis A sweat-allergy + 30% Mixed/partial subclinical hypohidrosis with R_M3 in [0.36, 0.64] that still sweats on ergometry!)
    def run_cohort(name: str, probs: list[float], seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
        rng = np.random.default_rng(seed)
        n_pat = 1000
        subtypes = rng.choice(["AxisA_SweatAllergy", "Mixed_PartialHypohid", "AxisB_SevereAnhidrotic"], size=n_pat, p=probs)
        trows = []
        for st in subtypes:
            if st == "AxisA_SweatAllergy":
                sig = float(np.clip(rng.normal(0.80, 0.14), 0.35, 1.0))
                rm3 = float(np.clip(rng.normal(0.86, 0.10), 0.65, 1.0))
            elif st == "Mixed_PartialHypohid":
                sig = float(np.clip(rng.normal(0.55, 0.16), 0.25, 0.90))
                rm3 = float(np.clip(rng.normal(0.46, 0.08), 0.36, 0.64))
            else:
                sig = float(np.clip(rng.normal(0.10, 0.07), 0.0, 0.25))
                rm3 = float(np.clip(rng.normal(0.22, 0.07), 0.08, 0.35))
            w0 = simulate_provocation(sig, rm3)["peak_wheal"]
            w_h1 = simulate_provocation(sig, rm3, h1_block_ratio=h1_4x_clean)["peak_wheal"]
            w_btk = simulate_provocation(sig, rm3, eta_btk=0.92)["peak_wheal"]
            w_mrg = simulate_provocation(sig, rm3, eta_mrgprx2=0.88)["peak_wheal"]
            w_dual = simulate_provocation(sig, rm3, eta_btk=0.92, eta_mrgprx2=0.88)["peak_wheal"]
            trows.append({
                "scenario": name, "subtype": st, "sigma_ige": round(sig, 3), "r_m3": round(rm3, 3),
                "w0": w0, "w_h1": w_h1, "w_btk": w_btk, "w_mrg": w_mrg, "w_dual": w_dual,
                "h1_pct_red": round(100.0 * (w0 - w_h1) / max(w0, 1e-6), 1),
                "resp_h1": (w_h1 <= 0.50 * w0) or (w_h1 < 0.20),
                "resp_btk": (w_btk <= 0.50 * w0) or (w_btk < 0.20),
                "resp_mrg": (w_mrg <= 0.50 * w0) or (w_mrg < 0.20),
                "resp_dual": (w_dual <= 0.50 * w0) or (w_dual < 0.20),
            })
        tdf = pd.DataFrame(trows)
        summ = {
            "cohort_composition_input": {"AxisA": probs[0], "Mixed_PartialHypohid": probs[1], "AxisB_SevereAnhidrotic": probs[2]},
            "h1_clean_4x_response_pct": round(100.0 * tdf["resp_h1"].mean(), 1),
            "h1_clean_4x_mean_wheal_red_pct": round(float(tdf["h1_pct_red"].mean()), 1),
            "btk_monotherapy_response_pct": round(100.0 * tdf["resp_btk"].mean(), 1),
            "mrgprx2_monotherapy_response_pct": round(100.0 * tdf["resp_mrg"].mean(), 1),
            "dual_btk_plus_mrgprx2_response_pct": round(100.0 * tdf["resp_dual"].mean(), 1),
            "by_subtype_btk_response_pct": (tdf.groupby("subtype")["resp_btk"].mean() * 100.0).round(1).to_dict(),
            "by_subtype_mrgprx2_response_pct": (tdf.groupby("subtype")["resp_mrg"].mean() * 100.0).round(1).to_dict(),
            "by_subtype_dual_response_pct": (tdf.groupby("subtype")["resp_dual"].mean() * 100.0).round(1).to_dict(),
        }
        return tdf, summ

    tdf_all, summ_all = run_cohort("Unrestricted_AllCholU", [0.58, 0.22, 0.20], seed=2026)
    tdf_rem, summ_rem = run_cohort("RemIND_Eligible_NonAnhidrotic", [0.70, 0.30, 0.00], seed=2027)
    pd.concat([tdf_all, tdf_rem], ignore_index=True).to_csv(OUT / "biophysical_virtual_trial_n1000.csv", index=False)

    out = {
        "healthy_control_coords": {"sigma_ige": 0.0, "r_m3_integrity": 1.0},
        "healthy_control_peak_wheal": healthy["peak_wheal"],
        "healthy_control_peak_ach_um": healthy["peak_ach_um"],
        "h1_4x_block_ratio_used": h1_4x_clean,
        "framing_note": "Illustrative endotype-mixture scenario exploration; RemIND (NCT05976243) explicitly excluded severe anhidrosis via Inclusion Criterion #5.",
        "benchmark_remind_phase3_wk52_cholu_pct": "58.2 - 69.8% (Gimenez-Arnau et al., Ann Allergy Asthma Immunol 2026;137(5):S4-S5)",
        "unrestricted_all_cholu_scenario": summ_all,
        "remind_eligible_non_anhidrotic_scenario": summ_rem,
    }
    print("  Unrestricted All-CholU:", json.dumps(summ_all, indent=2), flush=True)
    print("  RemIND-Eligible Non-Anhidrotic:", json.dumps(summ_rem, indent=2), flush=True)
    return out


def run_anticholinergic_paradox() -> list[dict[str, Any]]:
    """Exp 6.2: Realistic Human Unbound Plasma C_free (PPB-corrected, exact geometric-median Ki = 10^(9-pChEMBL))."""
    print("[2/4] Simulating Anticholinergic Paradox with realistic unbound plasma C_free (PPB-corrected)...", flush=True)
    # Columns: (drug, class, HRH1_Ki_nM, CHRM3_Ki_nM, total_Cmax_1x_nM, ppb_pct, C_free_1x_nM, headline_regime, pk_provenance)
    # All ChEMBL affinities match Module 03 exact geometric medians: Ki_nM = 10^(9 - median(pChEMBL)).
    # Guideline 4x up-dosing applies ONLY to 2nd-gen H1 antihistamines; 1st-gen H1s & Olanzapine headline at strictly clinical 1x C_free!
    drugs = [
        ("Cetirizine", "H1_2nd_Clean", 31.62, 10000.0, 770.0, 93.0, 54.0, "4x_plasma_Cfree", "ChEMBL HRH1 31.62nM + AC50>10uM; 10mg Cmax~770nM, 93% PPB"),
        ("Fexofenadine", "H1_2nd_Clean", 77.62, 30000.0, 850.0, 65.0, 295.0, "4x_plasma_Cfree", "ChEMBL HRH1 77.62nM + AC50>30uM; 180mg Cmax~850nM, 65% PPB"),
        ("Bilastine", "H1_2nd_Clean", 44.00, 20000.0, 475.0, 87.0, 62.0, "4x_plasma_Cfree", "Published lit HRH1 44nM/M3>20uM (absent in ChEMBL); 20mg 87% PPB"),
        ("Carebastine (Ebastine metab.)", "H1_2nd_Clean", 12.00, 10000.0, 220.0, 98.0, 4.4, "4x_plasma_Cfree", "Active oral metabolite (>95% first-pass from Ebastine); 98% PPB, negligible M3"),
        ("Desloratadine", "H1_2nd_CHRM3Active", 1.58, 245.47, 13.0, 85.0, 2.0, "4x_plasma_Cfree", "ChEMBL HRH1 1.58nM / CHRM3 245.47nM; 5mg Cmax~13nM, 85% PPB -> Cfree~2nM"),
        ("Olanzapine (Plasma Cfree)", "CNS_CHRM3_Trigger", 3.47, 100.00, 100.0, 93.0, 7.0, "1x_plasma_Cfree", "ChEMBL HRH1 3.47nM / CHRM3 100.0nM; clinical 10-20mg total~100nM, 93% PPB -> Cfree~7nM"),
        ("Diphenhydramine", "H1_1st_Gen", 169.82, 298.54, 260.0, 80.0, 52.0, "1x_plasma_Cfree", "ChEMBL HRH1 169.82nM / CHRM3 298.54nM; clinical 50mg Cmax~260nM, 80% PPB"),
        ("Cyproheptadine", "H1_1st_Gen", 1.26, 20.89, 100.0, 95.0, 5.0, "1x_plasma_Cfree", "ChEMBL HRH1 1.26nM / CHRM3 20.89nM; clinical 4mg total~100nM, 95% PPB"),
        ("Promethazine", "H1_1st_Gen", 2.88, 9.12, 85.0, 93.0, 6.0, "1x_plasma_Cfree", "ChEMBL HRH1 2.88nM / CHRM3 9.12nM; clinical 25mg total~85nM, 93% PPB"),
    ]
    # Borderline partial hypohidrosis (sigma_ige = 0.25, R_M3 = 0.48) vs Normohidrotic Axis A (0.80, 0.90)
    rows = []
    base_a = simulate_provocation(0.80, 0.90)
    base_b = simulate_provocation(0.25, 0.48)
    for nm, dclass, ki_h1, ki_m3, c_tot, ppb, c_free_1x, headline_reg, prov in drugs:
        regimes = [
            ("1x_plasma_Cfree", 1.0),
            ("1x_plus_5x_dermal_accum", 5.0),
            ("4x_plasma_Cfree", 4.0),
            ("4x_plus_5x_dermal_accum", 20.0),
        ]
        for mult_lbl, mult in regimes:
            c = c_free_1x * mult
            h1_r = c / ki_h1
            m3_r = c / ki_m3
            res_a = simulate_provocation(0.80, 0.90, h1_block_ratio=h1_r, m3_block_ratio=m3_r)
            res_b = simulate_provocation(0.25, 0.48, h1_block_ratio=h1_r, m3_block_ratio=m3_r)
            is_suprather = (dclass in ("H1_1st_Gen", "CNS_CHRM3_Trigger")) and mult_lbl.startswith("4x")
            rows.append({
                "drug": nm, "drug_class": dclass, "exposure_regime": mult_lbl,
                "is_headline_clinical_regime": (mult_lbl == headline_reg),
                "supratherapeutic_sensitivity_only": is_suprather,
                "ki_hrh1_nm": ki_h1, "ki_chrm3_nm": ki_m3,
                "c_free_nm": round(c, 2), "ppb_pct": ppb, "pk_provenance": prov,
                "m3_occupancy_pct": round(100.0 * m3_r / (1.0 + m3_r), 1),
                "sweat_loss_pct_hypohid": round(100.0 * (1.0 - res_b["total_sweat"] / max(base_b["total_sweat"], 1e-6)), 1),
                "ach_spill_fold_hypohid": round(res_b["peak_ach_um"] / max(base_b["peak_ach_um"], 1e-6), 2),
                "wheal_axis_a": res_a["peak_wheal"],
                "wheal_axis_b_hypohid": res_b["peak_wheal"],
                "wheal_change_pct_axis_b": round(100.0 * (res_b["peak_wheal"] - base_b["peak_wheal"]) / max(base_b["peak_wheal"], 1e-6), 1),
                "stinging_axis_b_hypohid": res_b["peak_stinging_pain"],
                "stinging_change_pct_axis_b": round(100.0 * (res_b["peak_stinging_pain"] - base_b["peak_stinging_pain"]) / max(base_b["peak_stinging_pain"], 1e-6), 1),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "biophysical_anticholinergic_paradox.csv", index=False)
    print("  Headline clinical regimes (4x guideline for 2nd-gen H1; 1x clinical for 1st-gen/CNS):")
    print(df[df["is_headline_clinical_regime"]][["drug", "exposure_regime", "c_free_nm", "m3_occupancy_pct", "sweat_loss_pct_hypohid", "wheal_change_pct_axis_b", "stinging_change_pct_axis_b"]].to_string(index=False))
    return rows


def run_sweat_desensitization_hysteresis() -> dict[str, Any]:
    """Exp 6.3: Pure Mast-Cell Granule Depletion Sweat Desensitization & Cold-Break Rebound (unified tau=36h, no ad-hoc r_m3 hack!)."""
    print("[3/4] Simulating 15-day pure granule-depletion desensitization & 7-day cold-break rebound (tau=36h)...", flush=True)
    tau_h = 36.0
    rows = []
    for label, sig, rm3 in [("AxisA_SweatAllergy", 0.85, 0.88), ("AxisB_Hypohidrotic", 0.15, 0.28)]:
        g_curr = 1.0
        for day in range(1, 16):
            if day <= 7 or day == 15:
                res = simulate_provocation(sig, rm3, g_init=g_curr)
                rows.append({
                    "endotype": label, "day": day, "event": "provocation",
                    "start_granules": round(g_curr, 3), "end_granules": res["end_granules"],
                    "eff_r_m3": round(rm3, 3), "peak_wheal": res["peak_wheal"],
                })
                # Exact analytic inter-day 23h granule resynthesis using identical tau = 36h as ODE k_g_resyn!
                g_after = res["end_granules"]
                g_curr = min(1.0, g_after + (1.0 - g_after) * (1.0 - math.exp(-23.0 / tau_h)))
            else:
                g_curr = min(1.0, g_curr + (1.0 - g_curr) * (1.0 - math.exp(-24.0 / tau_h)))
                rows.append({
                    "endotype": label, "day": day, "event": "cold_rest",
                    "start_granules": round(g_curr, 3), "end_granules": round(g_curr, 3),
                    "eff_r_m3": round(rm3, 3), "peak_wheal": None,
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "biophysical_sweat_desensitization.csv", index=False)
    summ = {}
    for lab in ["AxisA_SweatAllergy", "AxisB_Hypohidrotic"]:
        sub = df[(df["endotype"] == lab) & (df["event"] == "provocation")]
        d1 = float(sub[sub["day"] == 1]["peak_wheal"].iloc[0])
        d7 = float(sub[sub["day"] == 7]["peak_wheal"].iloc[0])
        d15 = float(sub[sub["day"] == 15]["peak_wheal"].iloc[0])
        summ[lab] = {
            "day1_peak_wheal": d1, "day7_desensitized_wheal": d7,
            "day7_reduction_pct": round(100.0 * (d1 - d7) / d1, 1),
            "day15_post_break_rebound_wheal": d15,
        }
    print("  Pure granule desensitization & rebound:", json.dumps(summ, indent=2), flush=True)
    return summ


def run_global_sensitivity_lhs() -> dict[str, Any]:
    """Exp 6.4: Expanded N=2,000 Latin Hypercube Sensitivity (±40% on 11 kinetic rates + eta_btk, eta_mrgprx2, hill_n)."""
    print("[4/4] Running expanded N=2,000 Latin Hypercube global sensitivity analysis (14 parameters)...", flush=True)
    rng = np.random.default_rng(777)
    pkeys = ["j_ach_max", "k_ache", "k_m3_sink", "km_m3", "k_mgl_clear", "k_deg_a", "k_deg_b", "k_m_half", "k_a_spill_half", "k_h_clear", "w_non_h1", "hill_n", "eta_btk", "eta_mrgprx2"]
    n_draws = 2000
    lhs = np.zeros((n_draws, len(pkeys)))
    for j, k in enumerate(pkeys):
        u = (np.arange(n_draws) + rng.random(n_draws)) / n_draws
        rng.shuffle(u)
        if k == "hill_n":
            lhs[:, j] = 3.0 + 4.0 * u          # Hill cooperativity n in [3.0, 7.0]
        elif k in ("eta_btk", "eta_mrgprx2"):
            lhs[:, j] = 0.65 + 0.30 * u        # Pharmacologic target inhibition in [65%, 95%]
        else:
            lhs[:, j] = 0.6 + 0.8 * u          # +/- 40% kinetic rate multipliers

    gap_btk = np.zeros(n_draws)
    dual_gain_b = np.zeros(n_draws)
    for i in range(n_draws):
        p = dict(BASE_PARAMS)
        for j in range(11):
            p[pkeys[j]] = BASE_PARAMS[pkeys[j]] * float(lhs[i, j])
        p["hill_n"] = float(lhs[i, 11])
        ebtk = float(lhs[i, 12])
        emrg = float(lhs[i, 13])

        wA0 = simulate_provocation(0.85, 0.88, params=p)["peak_wheal"]
        wA_btk = simulate_provocation(0.85, 0.88, eta_btk=ebtk, params=p)["peak_wheal"]
        wB0 = simulate_provocation(0.12, 0.25, params=p)["peak_wheal"]
        wB_btk = simulate_provocation(0.12, 0.25, eta_btk=ebtk, params=p)["peak_wheal"]
        wB_dual = simulate_provocation(0.12, 0.25, eta_btk=ebtk, eta_mrgprx2=emrg, params=p)["peak_wheal"]
        eff_A = (wA0 - wA_btk) / max(wA0, 1e-6)
        eff_B = (wB0 - wB_btk) / max(wB0, 1e-6)
        gap_btk[i] = 100.0 * (eff_A - eff_B)
        dual_gain_b[i] = 100.0 * (wB_btk - wB_dual) / max(wB0, 1e-6)

    prcc = {}
    for j, k in enumerate(pkeys):
        r1, _ = stats.spearmanr(lhs[:, j], gap_btk)
        r2, _ = stats.spearmanr(lhs[:, j], dual_gain_b)
        prcc[k] = {"rho_btk_gap": round(float(r1), 3), "rho_dual_gain_axisB": round(float(r2), 3)}

    res = {
        "n_lhs_draws": n_draws,
        "perturbation_range": "+/- 40% across 11 kinetic constants + Hill n in [3,7] + eta_btk/eta_mrgprx2 in [0.65,0.95]",
        "criterion_pct_pts": 25.0,
        "pct_draws_axisA_beats_axisB_by_gt25pts_under_BTK": round(100.0 * float((gap_btk > 25.0).mean()), 2),
        "pct_draws_axisA_beats_axisB_gt0": round(100.0 * float((gap_btk > 0.0).mean()), 2),
        "btk_efficacy_gap_median_pct_pts": round(float(np.median(gap_btk)), 1),
        "btk_efficacy_gap_iqr_pct_pts": [round(float(np.percentile(gap_btk, 25)), 1), round(float(np.percentile(gap_btk, 75)), 1)],
        "dual_gain_on_axisB_median_pct_pts": round(float(np.median(dual_gain_b)), 1),
        "dual_gain_on_axisB_iqr_pct_pts": [round(float(np.percentile(dual_gain_b, 25)), 1), round(float(np.percentile(dual_gain_b, 75)), 1)],
        "parameter_spearman_sensitivity": prcc,
    }
    print("  Expanded LHS Sensitivity N=2000:", json.dumps({k: v for k, v in res.items() if k != "parameter_spearman_sensitivity"}, indent=2), flush=True)
    return res


def main() -> None:
    trial = run_phase_diagram_and_scenarios()
    paradox = run_anticholinergic_paradox()
    desens = run_sweat_desensitization_hysteresis()
    lhs = run_global_sensitivity_lhs()

    summary = {
        "virtual_trial_n1000": trial,
        "anticholinergic_paradox_headline_clinical": [r for r in paradox if r["is_headline_clinical_regime"]],
        "anticholinergic_paradox_1x_plasma_cfree": [r for r in paradox if r["exposure_regime"] == "1x_plasma_Cfree"],
        "anticholinergic_paradox_1x_plus_5x_dermal": [r for r in paradox if r["exposure_regime"] == "1x_plus_5x_dermal_accum"],
        "anticholinergic_paradox_4x_plasma_cfree": [r for r in paradox if r["exposure_regime"] == "4x_plasma_Cfree"],
        "anticholinergic_paradox_dermal_5x_sensitivity": [r for r in paradox if r["exposure_regime"] == "4x_plus_5x_dermal_accum"],
        "sweat_desensitization": desens,
        "lhs_sensitivity_n2000": lhs,
    }
    (OUT / "module06_biophysical_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("\n=== MODULE 06 v1.1 COMPLETE ===")


if __name__ == "__main__":
    main()
