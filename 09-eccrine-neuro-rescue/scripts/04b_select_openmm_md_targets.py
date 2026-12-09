#!/usr/bin/env python3
"""
Module 04b (09-eccrine-neuro-rescue):
Deterministically selects the 12 scientifically pivotal complexes from the completed 265-complex
Boltz-2 screen for 12 x 20.0 ns = 240.0 ns explicit-solvent all-atom GPU OpenMM Molecular Dynamics:
  - 6 MRGPRX2 complexes (stereospecific EP262 clash relaxation, cryo-EM positive ctrl (R)-ZINC-3573,
    top 2 CHRM3-clean clinical/topical candidates, top ChEMBL MRGPRX2 benchmark, and 1 negative decoy)
  - 4 Ternary Muscarinic complexes (2 paired CHRM3+ACh vs cardiac CHRM2+ACh: cryo-EM PAM LY2119620 +
    top vestibule-valid CHRM3-selective allosteric modulator)
  - 2 PAR2 (F2RL1) complexes (X-ray positive ctrl AZ8838 [PDB 5NDD] + top PAR2 allosteric/topical hit)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"


def main() -> None:
    manifest = json.loads((OUT / "boltz2_rescue_manifest.json").read_text(encoding="utf-8"))
    recs = [json.loads(line) for line in (OUT / "boltz2_rescue_results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(recs)
    jobs_by_id = {j["job_id"]: j for j in manifest["jobs"]}
    receptors = manifest["receptors"]

    # Build receptor-specific monitor residue groups (construct 1-indexed matching Boltz-2 CIF chain A!)
    def monitor_groups(rname: str, is_ternary: bool) -> dict[str, list[int]]:
        rinfo = receptors[rname]
        if rname == "MRGPRX2":
            return {
                "subpocket1_e164_d184": rinfo["subpocket1_construct_idx"],
                "subpocket2_f239_f257": rinfo["subpocket2_construct_idx"],
            }
        if rname in ("CHRM3_dICL3", "CHRM2_dICL3"):
            g = {
                "cand_to_vestibule": rinfo["vestibule_construct_idx"],
                "cand_to_orthosteric": rinfo["orthosteric_construct_idx"],
            }
            if is_ternary:
                g["ach_to_orthosteric"] = rinfo["orthosteric_construct_idx"]
            return g
        if rname == "PAR2_F2RL1":
            return {
                "par2_allosteric_pocket": rinfo["allosteric_pocket_construct_idx"],
            }
        return {}

    selected_ids: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add_id(jid: str, reason: str) -> None:
        if jid in jobs_by_id and jid in set(df["job_id"]) and jid not in seen:
            seen.add(jid)
            selected_ids.append((jid, reason))

    # --- 1. MRGPRX2 (6 complexes) ---
    add_id("S2_MRGPRX2_EP262", "Stereospecific EP262 clinical antagonist (Subpocket-2 clash relaxation test)")
    add_id("S2_MRGPRX2_R_ZINC3573", "Cryo-EM co-crystal positive control (R)-ZINC-3573 (PDB 7S8O)")

    # Pivot Suite 2 MRGPRX2 vs CHRM3 to pick top CHRM3-clean clinical/topical/Pareto hits
    s2 = df[df["suite"] == "Suite2_MRGPRX2_vs_CHRM3_Screen"].copy()
    mrg = s2[s2["receptor"] == "MRGPRX2"].set_index("ligand_name")
    m3 = s2[s2["receptor"] == "CHRM3_dICL3"].set_index("ligand_name")
    shared_l = sorted(set(mrg.index) & set(m3.index))
    comp = pd.DataFrame({
        "ligand_name": shared_l,
        "job_id": [mrg.loc[l, "job_id"] for l in shared_l],
        "role": [mrg.loc[l, "role"] for l in shared_l],
        "mrg_pic50": [float(mrg.loc[l, "boltz_pic50"]) for l in shared_l],
        "mrg_prob": [float(mrg.loc[l, "affinity_prob"]) for l in shared_l],
        "mrg_iptm": [float(mrg.loc[l, "ligand_iptm"]) for l in shared_l],
        "m3_pic50": [float(m3.loc[l, "boltz_pic50"]) for l in shared_l],
        "delta_mrg_m3": [float(mrg.loc[l, "boltz_pic50"]) - float(m3.loc[l, "boltz_pic50"]) for l in shared_l],
        "sp1_dist": [float(mrg.loc[l, "mrg_subpocket1_min_a"]) if pd.notna(mrg.loc[l, "mrg_subpocket1_min_a"]) else 99.0 for l in shared_l],
    })
    # Top 2 CHRM3-clean clinical / topical / LINCS / Pareto candidates (excluding anchors & ChEMBL non-drugs)
    clin_exclude_roles = {"Clinical_MRGPRX2_Antagonist", "MRGPRX2_Cocrystal_Ctrl", "ChEMBL_MRGPRX2_Benchmark", "ChEMBL_PAR2_Benchmark", "PAR2_Cocrystal_5NDD_Ctrl", "PAR2_Allosteric_Antagonist", "PAR2_Antagonist", "H1_1stGen_Antichol", "CNS_Antichol_Anchor", "Muscarinic_Antagonist"}
    cand_pool = comp[(~comp["role"].isin(clin_exclude_roles)) & (comp["m3_pic50"] < 6.5) & (comp["sp1_dist"] < 6.0) & (comp["mrg_prob"] >= 0.10)].sort_values(
        ["mrg_pic50", "delta_mrg_m3"], ascending=[False, False]
    )
    if len(cand_pool) < 2:
        cand_pool = comp[~comp["role"].isin(clin_exclude_roles)].sort_values("mrg_pic50", ascending=False)
    for _, r in cand_pool.head(2).iterrows():
        add_id(str(r["job_id"]), f"Top CHRM3-clean Axis B MRGPRX2 candidate ({r['role']}, pIC50={r['mrg_pic50']:.2f}, dM3={r['delta_mrg_m3']:+.2f})")

    # Top ChEMBL MRGPRX2 experimental active
    ch_mrg = comp[comp["role"] == "ChEMBL_MRGPRX2_Benchmark"].sort_values("mrg_pic50", ascending=False)
    if not ch_mrg.empty:
        r0 = ch_mrg.iloc[0]
        add_id(str(r0["job_id"]), f"Top experimental ChEMBL MRGPRX2 active ({r0['ligand_name']}, pIC50={r0['mrg_pic50']:.2f})")

    # Negative non-binder decoy control in MRGPRX2 (Salicylic acid or lowest affinity_prob clinical drug)
    if "S2_MRGPRX2_Salicylic_acid" in jobs_by_id and "S2_MRGPRX2_Salicylic_acid" in set(df["job_id"]):
        add_id("S2_MRGPRX2_Salicylic_acid", "Negative non-binder decoy control in MRGPRX2 (Salicylic acid)")
    else:
        neg = comp.sort_values(["mrg_prob", "mrg_pic50"], ascending=[True, True]).iloc[0]
        add_id(str(neg["job_id"]), f"Negative non-binder decoy control ({neg['ligand_name']})")

    # --- 2. Ternary Muscarinic Allosteric Vestibule Pairs (4 complexes = 2 paired CHRM3+ACh vs CHRM2+ACh) ---
    add_id("S1_CHRM2_LY2119620", "Cryo-EM positive control ternary PAM (PDB 4MQT: CHRM2+ACh+LY2119620)")
    add_id("S1_CHRM3_LY2119620", "Paired CHRM3+ACh+LY2119620 ternary allosteric reference")

    s1 = df[df["suite"] == "Suite1_Ternary_Muscarinic_PAM"].copy()
    s1_m3 = s1[s1["receptor"] == "CHRM3_dICL3"].set_index("ligand_name")
    s1_m2 = s1[s1["receptor"] == "CHRM2_dICL3"].set_index("ligand_name")
    s1_shared = [l for l in sorted(set(s1_m3.index) & set(s1_m2.index)) if l not in ("LY2119620", "Tiotropium", "Scopolamine", "Gallamine")]
    s1_rows = []
    for l in s1_shared:
        r3 = s1_m3.loc[l]
        r2 = s1_m2.loc[l]
        s1_rows.append({
            "ligand_name": l,
            "jid_m3": r3["job_id"],
            "jid_m2": r2["job_id"],
            "role": r3["role"],
            "m3_pic50": float(r3["boltz_pic50"]),
            "m2_pic50": float(r2["boltz_pic50"]),
            "delta_m3_m2": float(r3["boltz_pic50"]) - float(r2["boltz_pic50"]),
            "m3_vest_ok": bool(r3.get("true_vestibule_above_ach", False)),
            "m2_vest_ok": bool(r2.get("true_vestibule_above_ach", False)),
        })
    s1_comp = pd.DataFrame(s1_rows)
    allo_only = s1_comp[~s1_comp["role"].str.startswith("Orthosteric_")]
    vest_pref = allo_only[allo_only["m3_vest_ok"]].sort_values(["delta_m3_m2", "m3_pic50"], ascending=[False, False])
    if vest_pref.empty:
        vest_pref = allo_only.sort_values(["delta_m3_m2", "m3_pic50"], ascending=[False, False])
    top_pam = vest_pref.iloc[0]
    add_id(str(top_pam["jid_m3"]), f"Top vestibule-valid CHRM3-preferring ternary modulator ({top_pam['ligand_name']}, dM3-M2={top_pam['delta_m3_m2']:+.2f})")
    add_id(str(top_pam["jid_m2"]), f"Paired cardiac CHRM2+ACh off-target trajectory ({top_pam['ligand_name']})")

    # --- 3. PAR2 (F2RL1) Neuro-Cutaneous Protease-Itch Axis (2 complexes) ---
    add_id("S2_PAR2_AZ8838", "Experimental X-ray co-crystal positive control (PDB 5NDD: AZ8838 @ PAR2)")
    s2b = df[df["suite"] == "Suite2B_PAR2_NeuroCutaneous"].copy()
    par2_cands = s2b[s2b["ligand_name"] != "AZ8838"].sort_values(["boltz_pic50", "affinity_prob"], ascending=[False, False])
    if "S2_PAR2_AZ3451" in set(par2_cands["job_id"]):
        add_id("S2_PAR2_AZ3451", "Allosteric PAR2 antagonist clinical benchmark (AZ3451)")
    elif not par2_cands.empty:
        r_p2 = par2_cands.iloc[0]
        add_id(str(r_p2["job_id"]), f"Top PAR2 antagonist candidate ({r_p2['ligand_name']})")

    targets = []
    for jid, reason in selected_ids:
        j = dict(jobs_by_id[jid])
        j["selection_reason"] = reason
        j["monitor_residue_groups"] = monitor_groups(j["receptor"], bool(j["is_ternary"]))
        targets.append(j)

    cfg = {
        "schema": "09-eccrine-neuro-rescue-openmm-md-config-v1.0",
        "prod_ns": 20.0,
        "n_targets": len(targets),
        "total_ns_planned": round(len(targets) * 20.0, 1),
        "targets": targets,
    }
    (OUT / "md_targets_config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"=== SELECTED {len(targets)} COMPLEXES ({cfg['total_ns_planned']} ns EXPLICIT-SOLVENT GPU MD) ===")
    for i, t in enumerate(targets, 1):
        print(f"  {i:2d}. {t['job_id']:34s} | {t['receptor']:12s} | {t['selection_reason']}")


if __name__ == "__main__":
    main()
