#!/usr/bin/env python3
"""Module 05b — Quantitative Structural Analysis of the 114-Complex Colab L4 Boltz-2 GPU Atlas.

Analyzes `/content/boltz2_cholu_results.jsonl` + extracted mmCIFs:
  1. Suite A (MGL_1304 + 7 mutants + 4 Malassezia orthologs):
       - Cross-validates Boltz-2 mature WT fold vs AlphaFoldDB AF-A8PX28-F1 (Kabsch C-alpha RMSD, TM-score, 5/5 disulfides)
       - Computes exact structural fold conservation (TM-score & C-alpha RMSD) across all 5 human-skin Malassezia species
       - Quantifies fold collapse (delta pTM, delta pLDDT, intact disulfides) under Hiragun truncations & Cys->Ala KOs
  2. Suite B (Direct Receptor PPI Co-Folding vs IL-33:IL1RL1 positive calibration control)
  3. Suite C (96 complexes: 24 drugs x 4 CholU receptors HRH1, CHRM3, BTK, MRGPRX2):
       - Head-to-head validation against experimental human ChEMBL pChEMBL (Spearman rho, Pearson r, AUROC, MAE)
       - 4-receptor selectivity matrix highlighting Remibrutinib (BTK), EP262 (MRGPRX2), clean vs CHRM3-active H1s
"""

from __future__ import annotations

import json
import math
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW = Path.home() / ".cache" / "cholu_atlas_raw"
OUT = ROOT / "data" / "processed"
CIF_DIR = RAW / "boltz2_cholu_cifs"


def extract_ca_dict(cif_path: Path, chain: str = "A") -> dict[int, np.ndarray]:
    ca: dict[int, np.ndarray] = {}
    cols: list[str] = []
    in_loop = False
    for raw in cif_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line == "loop_":
            cols = []
            in_loop = False
            continue
        if line.startswith("_atom_site."):
            cols.append(line.split(".")[1])
            in_loop = True
            continue
        if in_loop:
            if not line or line.startswith("#") or line.startswith("_") or line.startswith("loop_"):
                in_loop = False
                continue
            parts = line.split()
            if len(parts) < len(cols):
                continue
            rec = dict(zip(cols, parts))
            if rec.get("group_PDB") != "ATOM":
                continue
            ch = rec.get("auth_asym_id", rec.get("label_asym_id", ""))
            if ch != chain:
                continue
            aname = rec.get("label_atom_id", rec.get("auth_atom_id", "")).strip('"')
            if aname != "CA":
                continue
            try:
                resi = int(rec.get("auth_seq_id", rec.get("label_seq_id", "-1")))
                xyz = np.array([float(rec["Cartn_x"]), float(rec["Cartn_y"]), float(rec["Cartn_z"])], dtype=np.float64)
                ca[resi] = xyz
            except Exception:
                continue
    return ca


def kabsch_rmsd_and_tm(P: np.ndarray, Q: np.ndarray, l_norm: int) -> tuple[float, float]:
    """Optimal Kabsch superposition returning (C-alpha RMSD in Angstrom, TM-score)."""
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    P_rot = Pc @ R.T
    diff2 = np.sum((P_rot - Qc) ** 2, axis=1)
    rmsd = float(np.sqrt(np.mean(diff2)))
    d0 = max(0.5, 1.24 * ((max(l_norm, 16) - 15) ** (1.0 / 3.0)) - 1.8)
    tm = float(np.sum(1.0 / (1.0 + diff2 / (d0 ** 2))) / l_norm)
    return round(rmsd, 3), round(tm, 4)


def main() -> None:
    res_jsonl = OUT / "boltz2_cholu_results.jsonl"
    assert res_jsonl.exists(), f"Missing {res_jsonl} — wait for Colab GPU worker!"
    records = [json.loads(l) for l in res_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(records)} Boltz-2 GPU records.", flush=True)

    # Extract CIF archive locally
    cifs_tar = RAW / "boltz2_cholu_cifs.tar.gz"
    if cifs_tar.exists():
        CIF_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(cifs_tar, "r:gz") as tf:
            tf.extractall(CIF_DIR)

    # --- SUITE A ANALYSIS ---
    sa = pd.DataFrame([r for r in records if r["suite"] == "A_MGL1304"])
    wt_cif = CIF_DIR / "suite_a" / "MGL_02_mature_WT.cif"
    af_cif = RAW / "AF-A8PX28-F1-model_v6.cif"
    afdb_validation = {}
    if wt_cif.exists() and af_cif.exists():
        wt_ca = extract_ca_dict(wt_cif)
        af_ca = extract_ca_dict(af_cif)
        # Align mature WT (1..154) with AlphaFoldDB (30..183)
        P = np.vstack([wt_ca[i] for i in range(1, 155) if i in wt_ca and (i + 29) in af_ca])
        Q = np.vstack([af_ca[i + 29] for i in range(1, 155) if i in wt_ca and (i + 29) in af_ca])
        rmsd_af, tm_af = kabsch_rmsd_and_tm(P, Q, len(P))
        afdb_validation = {"n_aligned_ca": int(len(P)), "ca_rmsd_vs_afdb_a": rmsd_af, "tm_score_vs_afdb": tm_af}
        print(f"  Boltz-2 vs AlphaFoldDB MGL_1304 mature (154 aa): C-alpha RMSD = {rmsd_af} A, TM-score = {tm_af}", flush=True)

        # Compute Kabsch RMSD & TM-score of every Suite A mutant/ortholog vs Boltz-2 mature WT
        rmsd_col, tm_col = [], []
        for _, row in sa.iterrows():
            jid = row["job_id"]
            cpath = CIF_DIR / "suite_a" / f"{jid}.cif"
            if not cpath.exists():
                rmsd_col.append(None); tm_col.append(None); continue
            ca_m = extract_ca_dict(cpath)
            if jid == "MGL_02_mature_WT":
                rmsd_col.append(0.0); tm_col.append(1.0); continue
            if jid == "MGL_01_full_precursor":
                P1 = np.vstack([ca_m[i + 29] for i in range(1, 155) if (i + 29) in ca_m and i in wt_ca])
                Q1 = np.vstack([wt_ca[i] for i in range(1, 155) if (i + 29) in ca_m and i in wt_ca])
            elif jid == "MGL_03_delN_69_183":
                # residues 69..183 correspond to mature 40..154
                n_len = len(ca_m)
                P1 = np.vstack([ca_m[i] for i in range(1, n_len + 1) if i in ca_m and (i + 39) in wt_ca])
                Q1 = np.vstack([wt_ca[i + 39] for i in range(1, n_len + 1) if i in ca_m and (i + 39) in wt_ca])
            elif jid == "MGL_04_delC_30_145":
                n_len = len(ca_m)
                P1 = np.vstack([ca_m[i] for i in range(1, n_len + 1) if i in ca_m and i in wt_ca])
                Q1 = np.vstack([wt_ca[i] for i in range(1, n_len + 1) if i in ca_m and i in wt_ca])
            elif jid == "MGL_05_core_65_145":
                n_len = len(ca_m)
                P1 = np.vstack([ca_m[i] for i in range(1, n_len + 1) if i in ca_m and (i + 35) in wt_ca])
                Q1 = np.vstack([wt_ca[i + 35] for i in range(1, n_len + 1) if i in ca_m and (i + 35) in wt_ca])
            else:
                # Same-length mutants or ~152-155 aa Malassezia orthologs: align common N-to-C core (first min_len residues)
                n_min = min(len(ca_m), len(wt_ca))
                P1 = np.vstack([ca_m[i] for i in range(1, n_min + 1) if i in ca_m and i in wt_ca])
                Q1 = np.vstack([wt_ca[i] for i in range(1, n_min + 1) if i in ca_m and i in wt_ca])
            rm, tm = kabsch_rmsd_and_tm(P1, Q1, 154)
            rmsd_col.append(rm); tm_col.append(tm)
        sa["ca_rmsd_vs_wt_a"] = rmsd_col
        sa["tm_score_vs_wt"] = tm_col

    sa.to_csv(OUT / "boltz2_suite_a_mgl1304.csv", index=False)

    # --- SUITE B ANALYSIS (PPIs) ---
    sb = pd.DataFrame([r for r in records if r["suite"] == "B_PPI"]).sort_values("iptm", ascending=False)
    sb.to_csv(OUT / "boltz2_suite_b_ppi.csv", index=False)

    # --- SUITE C ANALYSIS (96 DRUG-RECEPTOR COMPLEXES vs ChEMBL EXPERIMENTAL GROUND TRUTH) ---
    sc = pd.DataFrame([r for r in records if r["suite"] == "C_DRUG"])
    chembl = pd.read_csv(OUT / "chembl_59drug_receptor_panel.csv")
    # Attach experimental human ChEMBL pChEMBL for each (drug, receptor) pair!
    rec_to_col = {"HRH1_dICL3": "HRH1", "CHRM3_dICL3": "CHRM3", "BTK_KD": "BTK", "MRGPRX2": "MRGPRX2"}
    exp_vals, exp_cens = [], []
    # Also supplement well-known published human Ki/IC50 for EP262@MRGPRX2 (3 nM -> pIC50=8.52, Escient Phase 2)
    # and Bilastine@HRH1 (44 nM -> pKi=7.36) ONLY as documented reference flag if missing from ChEMBL — keep strict ChEMBL-only validation separate!
    for _, row in sc.iterrows():
        tcol = rec_to_col[row["receptor"]]
        cm = chembl[chembl["drug"] == row["drug"]]
        if cm.empty or pd.isna(cm.iloc[0][f"{tcol}_pchembl"]):
            exp_vals.append(np.nan)
            exp_cens.append(False)
        else:
            exp_vals.append(float(cm.iloc[0][f"{tcol}_pchembl"]))
            exp_cens.append(bool(cm.iloc[0][f"{tcol}_censored_low"]))
    sc["chembl_pchembl"] = exp_vals
    sc["chembl_censored_low"] = exp_cens
    sc.to_csv(OUT / "boltz2_suite_c_4receptor_drugs.csv", index=False)

    # Strict ChEMBL-only validation across ALL 4 receptors + per receptor
    val_all = sc[sc["chembl_pchembl"].notna()].copy()
    val_exact = val_all[~val_all["chembl_censored_low"]].copy()
    val_metrics: dict[str, Any] = {}
    if len(val_all) >= 5:
        rho_a, p_a = stats.spearmanr(val_all["chembl_pchembl"], val_all["boltz_pic50"])
        r_a, pr_a = stats.pearsonr(val_all["chembl_pchembl"], val_all["boltz_pic50"])
        mae_a = float(np.mean(np.abs(val_all["chembl_pchembl"] - val_all["boltz_pic50"])))
        y_bin = (val_all["chembl_pchembl"] >= 7.0).astype(int)
        auc_pic50 = float(roc_auc_score(y_bin, val_all["boltz_pic50"])) if y_bin.nunique() == 2 else None
        auc_prob = float(roc_auc_score(y_bin, val_all["affinity_prob"])) if y_bin.nunique() == 2 else None
        val_metrics["all_chembl_incl_censored"] = {
            "n_pairs": int(len(val_all)),
            "spearman_rho": round(float(rho_a), 4), "spearman_p": float(p_a),
            "pearson_r": round(float(r_a), 4), "pearson_p": float(pr_a),
            "mae_log_units": round(mae_a, 3),
            "auroc_potent_p7_pic50": None if auc_pic50 is None else round(auc_pic50, 4),
            "auroc_potent_p7_prob": None if auc_prob is None else round(auc_prob, 4),
        }
    if len(val_exact) >= 5:
        rho_e, p_e = stats.spearmanr(val_exact["chembl_pchembl"], val_exact["boltz_pic50"])
        r_e, pr_e = stats.pearsonr(val_exact["chembl_pchembl"], val_exact["boltz_pic50"])
        val_metrics["exact_chembl_only"] = {
            "n_pairs": int(len(val_exact)),
            "spearman_rho": round(float(rho_e), 4), "spearman_p": float(p_e),
            "pearson_r": round(float(r_e), 4), "pearson_p": float(pr_e),
            "mae_log_units": round(float(np.mean(np.abs(val_exact["chembl_pchembl"] - val_exact["boltz_pic50"]))), 3),
        }
    # Per-receptor metrics & known-target specificity (e.g. BTK inhibitors on BTK vs non-BTK drugs on BTK!)
    per_rec = {}
    for rname in ["HRH1_dICL3", "CHRM3_dICL3", "BTK_KD", "MRGPRX2"]:
        sub = sc[sc["receptor"] == rname]
        vsub = sub[sub["chembl_pchembl"].notna()]
        entry: dict[str, Any] = {
            "n_drugs": int(len(sub)),
            "top3_by_boltz_pic50": sub.sort_values("boltz_pic50", ascending=False).head(3)[["drug", "boltz_pic50", "affinity_prob", "ligand_iptm", "min_pocket_dist_a"]].to_dict("records"),
            "top3_by_prob": sub.sort_values("affinity_prob", ascending=False).head(3)[["drug", "boltz_pic50", "affinity_prob", "ligand_iptm", "min_pocket_dist_a"]].to_dict("records"),
        }
        if len(vsub) >= 4:
            rho_r, p_r = stats.spearmanr(vsub["chembl_pchembl"], vsub["boltz_pic50"])
            entry["chembl_n"] = int(len(vsub))
            entry["chembl_spearman_rho"] = round(float(rho_r), 4)
            entry["chembl_spearman_p"] = float(p_r)
        # Class separation AUROC for BTK_KD (AxisA_BTK vs rest)
        if rname == "BTK_KD":
            yb = (sub["drug_class"] == "AxisA_BTK").astype(int)
            entry["btk_class_auroc_prob"] = round(float(roc_auc_score(yb, sub["affinity_prob"])), 4)
            entry["btk_class_auroc_pic50"] = round(float(roc_auc_score(yb, sub["boltz_pic50"])), 4)
        per_rec[rname] = entry

    # Pivot selectivity matrix (drugs x 4 receptors)
    piv_pic50 = sc.pivot(index="drug", columns="receptor", values="boltz_pic50").round(3)
    piv_prob = sc.pivot(index="drug", columns="receptor", values="affinity_prob").round(3)
    piv_pic50.to_csv(OUT / "boltz2_selectivity_matrix_pic50.csv")
    piv_prob.to_csv(OUT / "boltz2_selectivity_matrix_prob.csv")

    meta = json.loads((OUT / "boltz2_cholu_meta.json").read_text()) if (OUT / "boltz2_cholu_meta.json").exists() else {}
    summary = {
        "runtime_meta": meta,
        "total_complexes_completed": int(len(records)),
        "afdb_vs_boltz2_mgl1304_validation": afdb_validation,
        "suite_a_mgl1304": sa[["job_id", "group", "seq_len", "ptm", "complex_plddt", "n_disulfides_formed", "radius_gyration_a"] + ([c for c in ["ca_rmsd_vs_wt_a", "tm_score_vs_wt"] if c in sa.columns])].to_dict("records"),
        "suite_b_ppi": sb[["job_id", "chain_a", "chain_b", "iptm", "ptm", "min_interchain_dist_a", "n_heavy_contacts_4p5a", "n_chain_b_interface_res"]].to_dict("records"),
        "suite_c_chembl_validation": val_metrics,
        "suite_c_per_receptor": per_rec,
    }
    (OUT / "module05_boltz2_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== MODULE 05b COMPLETE ===")
    print("Suite A MGL_1304:\n", sa[["job_id", "ptm", "complex_plddt", "n_disulfides_formed"] + ([c for c in ["ca_rmsd_vs_wt_a", "tm_score_vs_wt"] if c in sa.columns])].to_string(index=False))
    print("\nSuite B PPI:\n", sb[["job_id", "iptm", "ptm", "min_interchain_dist_a", "n_heavy_contacts_4p5a"]].to_string(index=False))
    print("\nSuite C ChEMBL Validation:\n", json.dumps(val_metrics, indent=2))


if __name__ == "__main__":
    main()
