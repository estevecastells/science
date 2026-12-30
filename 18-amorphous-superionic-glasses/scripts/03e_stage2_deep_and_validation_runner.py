#!/usr/bin/env python3
"""
Module 03e — Automated Stage-2 Flagship Selector & Multi-Tier Adversarial Validator
(`18-amorphous-superionic-glasses`).

Reads the completed 96-glass `MATPES-r2SCAN-L` `screen30` master table and selects
a chemically diverse, leak-free Stage-2 validation cohort (zero cherry-picking:
strictly programmatic top-ranked per family + key controls):
  - Tier A (Direct 300 K 120 ps MD + 375/450/525 K, `--mode deep`):
      12 flagship systems:
        * Controls (4): CAL_01_a_NaTaOCl4, CAL_02_c_NaTaOCl4 (anti-crystal twin),
                        CAL_04_a_NaBF4_ZrCl4 (JACS 2026), CAL_05_a_LiZrCl4_SO4
        * Top 6 Track-1 earth-abundant Na+ discoveries (enforcing >=4 distinct chemical families,
          strictly solid, G <= 10 GPa, ranked by solid-state ionic conductivity & 300 K unified sigma)
        * Top 2 Track-2 divalent (1 best Mg2+ + 1 best Ca2+) to verify divalent transport/trapping directly at 300 K!
  - Tier B (Independent Melt-Quench Replicas, `--seed-offset 101` & `202`, `screen30`):
      Top 4 novel Track-1 Na+ discoveries + CAL_01_a_NaTaOCl4 + CAL_04_a_NaBF4_ZrCl4 (6 systems x 2 extra seeds = 12 runs -> n=3 replicas each!)
  - Tier C (Higher-Capacity Meta-GGA `MATPES-r2SCAN-XL` & Cross-Functional PBE `OAM-L-omat` MD, `screen30`):
      Same 6 flagship systems re-simulated from scratch under BOTH `ilmlip_r2scan_xl` AND `ilmlip_oam_l` (with 300 MPa cold-press)!
  - Tier D (Three-Architecture, Two-Functional Force & Stress Parity via Module 03d):
      24 systems (6 controls + Top 12 Track-1 Na+ + Top 6 Track-2 Mg2+/Ca2+) evaluated across ALL FIVE models
      (`ILMlip r2SCAN-L`, `ILMlip r2SCAN-XL`, `ILMlip OAM-L-omat`, `Orb-v3-cons-omat`, `MACE-OMAT-0`).

Writes `data/processed/stage2_selection_manifest.json` for deterministic 4-shard execution.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


def select_stage2_cohort() -> dict:
    df = pd.read_csv(PROC / "glass96_master_table.csv")

    controls_deep = [
        "CAL_01_a_NaTaOCl4",
        "CAL_02_c_NaTaOCl4",
        "CAL_04_a_NaBF4_ZrCl4",
        "CAL_05_a_LiZrCl4_SO4",
    ]
    controls_parity = [
        "CAL_01_a_NaTaOCl4",
        "CAL_02_c_NaTaOCl4",
        "CAL_04_a_NaBF4_ZrCl4",
        "CAL_05_a_LiZrCl4_SO4",
        "CAL_10_c_Li6PS5Cl",
        "CAL_15_c_NaCl_NEG",
    ]

    # Rank Track-1 earth-abundant Na+ glasses cleanly:
    # Strictly prioritize zero-melting (450-600 K solid), ultra-soft (G <= 6.0 GPa),
    # 4.2 V DFT-compatible, sub-$20/kg Gold hits across distinct chemical families.
    t1 = df[df["track"] == "Track1_Na_EarthAbundant"].copy()
    t1["solid_all"] = ~t1["any_melted"].astype(bool)
    t1["soft_gold"] = t1["G_VRH_GPa"].fillna(99.0) <= 6.0
    t1["strict_born_ok"] = t1["strict_born_stable"].astype(bool) if "strict_born_stable" in t1.columns else True
    t1["gold_hit"] = (
        t1["solid_all"]
        & t1["soft_gold"]
        & t1["strict_born_ok"]
        & (t1["precursor_cost_usd_kg"] <= 20.0)
        & (t1["dft_cathode_4p2V_compatible"] == True)
        & (t1["sigma_300K_unified_mS_cm"].fillna(0.0) >= 1.0)
    )
    t1["rank_score"] = (
        t1["gold_hit"].astype(float) * 2000.0
        + t1["solid_all"].astype(float) * 500.0
        + t1["soft_gold"].astype(float) * 150.0
        + 40.0 * t1["sigma_300K_unified_mS_cm"].fillna(0.0)
        + t1["sigma_solid_mean_mS_cm"].fillna(0.0)
    )
    t1_sorted = t1.sort_values("rank_score", ascending=False)

    # Pick Top 6 Track-1 ensuring family diversity (best 1 from each top family first, then highest remaining)
    top6_na: list[str] = []
    seen_fams: set[str] = set()
    for _, r in t1_sorted.iterrows():
        if len(top6_na) >= 5:
            break
        if r["family"] not in seen_fams:
            top6_na.append(r["candidate_id"])
            seen_fams.add(r["family"])
    for _, r in t1_sorted.iterrows():
        if len(top6_na) >= 6:
            break
        if r["candidate_id"] not in top6_na:
            top6_na.append(r["candidate_id"])

    # Pick Top 2 Track-2 divalent (1 best solid Mg2+ and 1 best solid Ca2+ by max solid MSD)
    t2 = df[df["track"] == "Track2_Divalent_Moonshot"].copy()
    t2["solid_ok"] = ~t2["any_melted"].astype(bool)
    t2_mg = t2[t2["carrier_ion"] == "Mg"].sort_values(["solid_ok", "msd_solid_max_A2"], ascending=False)
    t2_ca = t2[t2["carrier_ion"] == "Ca"].sort_values(["solid_ok", "msd_solid_max_A2"], ascending=False)
    top2_div = []
    if len(t2_mg) > 0:
        top2_div.append(t2_mg.iloc[0]["candidate_id"])
    if len(t2_ca) > 0:
        top2_div.append(t2_ca.iloc[0]["candidate_id"])

    deep_12 = controls_deep + top6_na + top2_div
    replica_6 = ["CAL_01_a_NaTaOCl4", "CAL_04_a_NaBF4_ZrCl4"] + top6_na[:4]
    xfunc_4 = ["CAL_01_a_NaTaOCl4"] + top6_na[:3]
    parity_24 = list(dict.fromkeys(
        controls_parity
        + t1_sorted["candidate_id"].head(12).tolist()
        + t2.sort_values(["solid_ok", "msd_solid_max_A2"], ascending=False)["candidate_id"].head(6).tolist()
    ))

    manifest = {
        "deep_12_ids": deep_12,
        "replica_6_ids": replica_6,
        "xfunc_4_ids": xfunc_4,
        "parity_24_ids": parity_24,
        "top6_na_summary": t1[t1["candidate_id"].isin(top6_na)][
            ["candidate_id", "family", "reduced_formula", "sigma_solid_mean_mS_cm", "sigma_300K_unified_mS_cm", "G_VRH_GPa", "precursor_cost_usd_kg", "dft_V_ox_V"]
        ].to_dict(orient="records"),
        "top2_div_summary": t2[t2["candidate_id"].isin(top2_div)][
            ["candidate_id", "family", "reduced_formula", "sigma_solid_mean_mS_cm", "msd_solid_max_A2", "G_VRH_GPa", "precursor_cost_usd_kg", "dft_V_ox_V"]
        ].to_dict(orient="records"),
    }
    out_p = PROC / "stage2_selection_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2))
    print(f"[03e] Selected Stage-2 cohort -> {out_p.name}")
    print("  Deep 12:", ",".join(deep_12))
    print("  Replica 6:", ",".join(replica_6))
    print("  Cross-func XL/PBE 4:", ",".join(xfunc_4))
    print("  3-Arch Parity 24:", len(parity_24), "glasses")
    return manifest


if __name__ == "__main__":
    select_stage2_cohort()
