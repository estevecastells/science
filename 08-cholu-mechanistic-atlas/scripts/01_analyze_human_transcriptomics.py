#!/usr/bin/env python3
"""Module 01 — Multi-Cohort Human Eccrine Sweat-Gland & Urticaria Transcriptomics Atlas.

Integrates 5 real public human NCBI GEO cohorts (48,055 human single cells + 56 bulk/microarray biopsies):
  1. GSE305684 (18,409 QC-passed single cells): Paired human AIGA / CholU-Anhd skin scRNA-seq
     (AIGA1 & AIGA2, pre-pulse anhidrotic vs. post-corticosteroid-pulse recovered hidrotic).
  2. GSE221927 (13,584 single cells): Isolated healthy human eccrine sweat gland scRNA-seq (3 donors),
     resolving secretory clear/dark coil vs. ductal vs. myoepithelial compartments.
  3. GSE130973 (16,062 single cells): Full-thickness adult human skin scRNA-seq (5 donors),
     resolving both eccrine sweat glands and intact dermal mast cells for ligand-receptor crosstalk.
  4. GSE193125 (n=7 laser-microdissected eccrine sweat glands, 4 AIGA patients: 3 paired + 1 anhidrotic):
     Independent bulk RNA-seq replication of anhidrotic vs. hidrotic eccrine sweat glands.
  5. GSE72540 (n=31) & GSE57178 (n=18): Human Chronic Spontaneous Urticaria (CSU) lesional wheal vs.
     non-lesional vs. healthy skin biopsies, quantifying shared vs. CholU-Anhd-specific signatures.

Outputs deterministic JSON & CSV tables under `08-cholu-mechanistic-atlas/data/processed/`.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import urllib.request
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import openpyxl
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
RAW = Path.home() / ".cache" / "cholu_atlas_raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

PANEL_GENES = [
    # Eccrine secretory / muscarinic / water-ion transport
    "CHRM3", "AQP5", "ANO1", "SLC12A2", "ATP1A1", "ATP1B1", "CA2", "CA6", "CA12",
    "CFTR", "SCNN1A", "SCNN1B", "SCNN1G", "DCD", "PIP", "SCGB2A2", "SCGB1D2", "MUCL1", "KRT77", "KRT7", "KRT19",
    # Cholinergic degradation & olfactory sweat GPCRs
    "ACHE", "BCHE", "OR51A7", "OR51E2", "GNAQ", "GNAL",
    # Ductal tight junctions & sweat barrier
    "CLDN3", "CLDN10", "CLDN1", "CLDN4", "OCLN", "TJP1", "TJP2", "CEACAM5", "CEACAM6",
    # Cellular / heat-shock / ER / AP-1 stress (AIGA hallmark)
    "HSPA1A", "HSPA1B", "HSP90AA1", "HSPB1", "DNAJB1", "JUN", "FOS", "FOSB", "ATF3", "CCN1", "XBP1", "DDIT3", "HSPA5", "ERN1",
    # Mast-cell / neuro-immune / vascular crosstalk
    "TPSAB1", "TPSB2", "CPA3", "KIT", "FCER1A", "MS4A2", "HDC", "HPGDS", "BTK", "SYK", "HRH1", "HRH2", "HRH4",
    "MRGPRX2", "VIPR1", "VIPR2", "TACR1", "CALCRL", "RAMP1", "TRPV1", "TRPA1", "IL1RL1",
    "KITLG", "IL33", "TSLP", "CCL2", "CXCL8", "CXCL12", "IL6", "TNF", "IL1B", "PTGS2", "ICAM1", "SELE", "NFKBIA",
    "HLA-DRA", "HLA-DRB1", "HLA-DQA1", "HLA-A", "HLA-B", "B2M", "CD74",
]


def log1p_cp10k(mat_csr: sp.csr_matrix) -> sp.csr_matrix:
    """Column-wise CP10K + log1p normalization on a (genes x cells) matrix."""
    mat_csc = mat_csr.tocsc().astype(np.float64)
    col_sums = np.asarray(mat_csc.sum(axis=0)).ravel()
    scale = 10000.0 / np.maximum(col_sums, 1.0)
    mat_csc.data *= np.repeat(scale, np.diff(mat_csc.indptr))
    mat_csc.data = np.log1p(mat_csc.data)
    return mat_csc.tocsr()


def get_gene_vec(norm_csr: sp.csr_matrix, g2i: dict[str, int], gene: str) -> np.ndarray:
    if gene not in g2i:
        return np.zeros(norm_csr.shape[1], dtype=np.float64)
    return np.asarray(norm_csr[g2i[gene], :].todense()).ravel()


def score_module(norm_csr: sp.csr_matrix, g2i: dict[str, int], genes: list[str]) -> np.ndarray:
    vecs = [get_gene_vec(norm_csr, g2i, g) for g in genes if g in g2i]
    if not vecs:
        return np.zeros(norm_csr.shape[1], dtype=np.float64)
    return np.mean(vecs, axis=0)


def annotate_skin_cells(norm_csr: sp.csr_matrix, g2i: dict[str, int]) -> np.ndarray:
    """Transparent marker-score lineage assignment for human skin/eccrine scRNA-seq."""
    n = norm_csr.shape[1]
    scores = {
        "Eccrine_Secretory": score_module(norm_csr, g2i, ["DCD", "PIP", "SCGB2A2", "AQP5", "SCGB1D2", "MUCL1"]),
        "Eccrine_Duct": score_module(norm_csr, g2i, ["KRT77", "KRT19", "SCNN1A", "CFTR", "CLDN3"]),
        "Myoepithelial_SMC": score_module(norm_csr, g2i, ["ACTA2", "MYH11", "TAGLN", "MYL9", "TPM2"]),
        "Keratinocyte": score_module(norm_csr, g2i, ["KRT14", "KRT5", "KRT10", "KRT1", "DSP", "DMKN"]),
        "Fibroblast": score_module(norm_csr, g2i, ["COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA"]),
        "Endothelial": score_module(norm_csr, g2i, ["PECAM1", "VWF", "CLDN5", "CDH5", "ACKR1"]),
        "Mast_Cell": score_module(norm_csr, g2i, ["TPSAB1", "TPSB2", "CPA3", "KIT", "HDC", "MS4A2"]),
        "Myeloid": score_module(norm_csr, g2i, ["LYZ", "CD68", "C1QA", "AIF1", "HLA-DRA", "CD14"]),
        "T_Lymphocyte": score_module(norm_csr, g2i, ["CD3D", "CD3E", "TRAC", "IL7R", "CD2"]),
        "Melanocyte_Schwann": score_module(norm_csr, g2i, ["DCT", "MLANA", "PMEL", "SOX10", "S100B", "MPZ"]),
    }
    labels = np.full(n, "Other", dtype=object)

    # High-specificity overrides first for rare/key biological populations
    tps = get_gene_vec(norm_csr, g2i, "TPSAB1")
    cpa3 = get_gene_vec(norm_csr, g2i, "CPA3")
    kit = get_gene_vec(norm_csr, g2i, "KIT")
    dcd = get_gene_vec(norm_csr, g2i, "DCD")
    pip = get_gene_vec(norm_csr, g2i, "PIP")
    aqp5 = get_gene_vec(norm_csr, g2i, "AQP5")
    krt77 = get_gene_vec(norm_csr, g2i, "KRT77")

    order = list(scores.keys())
    mat = np.vstack([scores[k] for k in order])  # (K, n)
    best_idx = np.argmax(mat, axis=0)
    best_val = mat[best_idx, np.arange(n)]
    for i in range(n):
        if best_val[i] >= 0.35:
            labels[i] = order[best_idx[i]]

    # Refine high-confidence Mast Cells & Eccrine compartments
    mast_mask = (tps > 1.5) & ((cpa3 > 0) | (kit > 0) | (scores["Mast_Cell"] > 0.7))
    labels[mast_mask] = "Mast_Cell"

    ecc_sec_mask = ((dcd > 1.0) | (pip > 1.0) | (aqp5 > 0.8)) & (scores["Eccrine_Secretory"] >= scores["Keratinocyte"])
    labels[ecc_sec_mask] = "Eccrine_Secretory"

    ecc_duc_mask = (krt77 > 0.5) & (~ecc_sec_mask)
    labels[ecc_duc_mask] = "Eccrine_Duct"

    return labels


def analyze_gse305684() -> dict[str, Any]:
    """Paired pre-pulse anhidrotic vs. post-pulse hidrotic human AIGA/CholU-Anhd skin scRNA-seq."""
    print("[1/5] Analyzing GSE305684 (paired AIGA pre/post human skin scRNA-seq)...", flush=True)
    g30 = RAW / "GSE305684"
    samples = [
        ("AIGA1_pre", "AIGA1", "anhidrotic_pre", "GSM9181770_1_AIGA_pre"),
        ("AIGA1_post", "AIGA1", "hidrotic_post", "GSM9181771_2_AIGA1_post"),
        ("AIGA2_pre", "AIGA2", "anhidrotic_pre", "GSM9181772_3_AIGA2_pre"),
        ("AIGA2_post", "AIGA2", "hidrotic_post", "GSM9181773_4_AIGA2_post"),
    ]
    sample_data = {}
    comp_rows = []
    genes_ref = None
    g2i_ref = None

    for sid, patient, state, prefix in samples:
        with gzip.open(g30 / f"{prefix}_features.tsv.gz", "rt") as f:
            genes = [l.strip().split("\t")[1] for l in f]
        if genes_ref is None:
            genes_ref = genes
            g2i_ref = {g: i for i, g in enumerate(genes)}
        g2i = {g: i for i, g in enumerate(genes)}
        mat = scipy.io.mmread(g30 / f"{prefix}_matrix.mtx.gz").tocsc()
        umi = np.asarray(mat.sum(axis=0)).ravel()
        ngenes = np.diff(mat.indptr)
        mt_idx = [i for i, g in enumerate(genes) if g.startswith("MT-")]
        pct_mt = np.asarray(mat[mt_idx, :].sum(axis=0)).ravel() / np.maximum(umi, 1)
        keep = (umi >= 500) & (ngenes >= 250) & (pct_mt < 0.25)
        sub = mat[:, keep].tocsr()
        norm = log1p_cp10k(sub)
        labels = annotate_skin_cells(norm, g2i)
        sample_data[sid] = {
            "patient": patient, "state": state, "norm": norm, "labels": labels,
            "n_cells": int(keep.sum()), "med_umi": float(np.median(umi[keep])),
            "med_genes": float(np.median(ngenes[keep])),
        }
        vc = pd.Series(labels).value_counts().to_dict()
        for ct, cnt in vc.items():
            comp_rows.append({
                "sample": sid, "patient": patient, "state": state, "cell_type": ct,
                "n_cells": int(cnt), "pct_cells": round(100.0 * cnt / keep.sum(), 3),
            })
        print(f"  {sid}: {keep.sum()} cells | EccSec={(labels=='Eccrine_Secretory').sum()} | EccDuc={(labels=='Eccrine_Duct').sum()} | Endo={(labels=='Endothelial').sum()} | Kera={(labels=='Keratinocyte').sum()} | Fib={(labels=='Fibroblast').sum()}", flush=True)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT / "gse305684_cell_composition.csv", index=False)

    # Clear vs Dark Secretory sub-classification inside Eccrine_Secretory (audits compositional shift!)
    assert genes_ref is not None and g2i_ref is not None
    sub_comp: dict[str, dict[str, Any]] = {}
    for sid, sdict in sample_data.items():
        ecc_mask = sdict["labels"] == "Eccrine_Secretory"
        ecc_mat = sdict["norm"][:, ecc_mask]
        sc_clear = score_module(ecc_mat, g2i_ref, ["AQP5", "SLC12A2", "CHRM3", "CLDN10"])
        sc_dark = score_module(ecc_mat, g2i_ref, ["DCD", "PIP", "SCGB2A2", "MUCL1"])
        sub_lbl = np.full(ecc_mat.shape[1], "Eccrine_Other", dtype=object)
        sub_lbl[(sc_clear > sc_dark) & (sc_clear > 0.25)] = "Clear_Secretory"
        sub_lbl[(sc_dark >= sc_clear) & (sc_dark > 0.25)] = "Dark_Secretory"
        sdict["ecc_norm"] = ecc_mat
        sdict["ecc_sublabels"] = sub_lbl
        n_cl = int((sub_lbl == "Clear_Secretory").sum())
        n_dk = int((sub_lbl == "Dark_Secretory").sum())
        n_tot_e = int(ecc_mat.shape[1])
        sub_comp[sid] = {
            "n_eccrine_secretory": n_tot_e,
            "n_clear": n_cl, "pct_clear": round(100.0 * n_cl / max(n_tot_e, 1), 1),
            "n_dark": n_dk, "pct_dark": round(100.0 * n_dk / max(n_tot_e, 1), 1),
            "clear_to_dark_ratio": round(n_cl / max(n_dk, 1), 3),
        }
        print(f"    {sid} EccSec split: Clear={n_cl} ({sub_comp[sid]['pct_clear']}%) | Dark={n_dk} ({sub_comp[sid]['pct_dark']}%) | ratio={sub_comp[sid]['clear_to_dark_ratio']}", flush=True)

    # Focused within-cell-type DE: Eccrine_Secretory (anhidrotic_pre vs hidrotic_post)
    # BOTH per-patient (AIGA1, AIGA2) AND pooled — tracking BOTH log1p(CP10K) delta (rank-consistent!) and linear CP10K log2FC!
    ecc_pre_1 = sample_data["AIGA1_pre"]["ecc_norm"]
    ecc_post_1 = sample_data["AIGA1_post"]["ecc_norm"]
    ecc_pre_2 = sample_data["AIGA2_pre"]["ecc_norm"]
    ecc_post_2 = sample_data["AIGA2_post"]["ecc_norm"]

    ecc_pre_all = sp.hstack([ecc_pre_1, ecc_pre_2], format="csr")
    ecc_post_all = sp.hstack([ecc_post_1, ecc_post_2], format="csr")

    expr_pre_pct = np.asarray((ecc_pre_all > 0).mean(axis=1)).ravel()
    expr_post_pct = np.asarray((ecc_post_all > 0).mean(axis=1)).ravel()
    mean_pre = np.asarray(ecc_pre_all.mean(axis=1)).ravel()
    mean_post = np.asarray(ecc_post_all.mean(axis=1)).ravel()

    cand_idx = set(np.where((expr_pre_pct >= 0.05) | (expr_post_pct >= 0.05))[0].tolist())
    for g in PANEL_GENES:
        if g in g2i_ref:
            cand_idx.add(g2i_ref[g])
    cand_idx = sorted(cand_idx)
    print(f"  Running pooled + Clear/Dark subtype-stratified DE across {len(cand_idx)} expressed genes...", flush=True)

    de_rows = []
    for idx in cand_idx:
        g = genes_ref[idx]
        x_pre = np.asarray(ecc_pre_all[idx, :].todense()).ravel()
        x_post = np.asarray(ecc_post_all[idx, :].todense()).ravel()
        lin_pre = float(np.mean(np.expm1(x_pre)))
        lin_post = float(np.mean(np.expm1(x_post)))
        lfc_pool = math.log2((lin_pre + 0.1) / (lin_post + 0.1))
        dlog_pool = float(np.mean(x_pre) - np.mean(x_post))

        x1_pre = np.asarray(ecc_pre_1[idx, :].todense()).ravel()
        x1_post = np.asarray(ecc_post_1[idx, :].todense()).ravel()
        x2_pre = np.asarray(ecc_pre_2[idx, :].todense()).ravel()
        x2_post = np.asarray(ecc_post_2[idx, :].todense()).ravel()
        lfc_p1 = math.log2((float(np.mean(np.expm1(x1_pre))) + 0.1) / (float(np.mean(np.expm1(x1_post))) + 0.1))
        lfc_p2 = math.log2((float(np.mean(np.expm1(x2_pre))) + 0.1) / (float(np.mean(np.expm1(x2_post))) + 0.1))
        dlog_p1 = float(np.mean(x1_pre) - np.mean(x1_post))
        dlog_p2 = float(np.mean(x2_pre) - np.mean(x2_post))
        # Strict rank/log-scale concordance (prevents linear-mean vs Mann-Whitney sign inversion!)
        concordant_log = (dlog_p1 > 0 and dlog_p2 > 0 and lfc_p1 > 0 and lfc_p2 > 0) or (
            dlog_p1 < 0 and dlog_p2 < 0 and lfc_p1 < 0 and lfc_p2 < 0
        )

        if np.all(x_pre == x_post[0]) and np.all(x_post == x_post[0]):
            pval = 1.0
        else:
            _, pval = stats.mannwhitneyu(x_pre, x_post, alternative="two-sided")
            pval = float(pval)

        p1_p = float(stats.mannwhitneyu(x1_pre, x1_post, alternative="two-sided")[1]) if (np.std(x1_pre) + np.std(x1_post) > 0) else 1.0
        p2_p = float(stats.mannwhitneyu(x2_pre, x2_post, alternative="two-sided")[1]) if (np.std(x2_pre) + np.std(x2_post) > 0) else 1.0

        de_rows.append({
            "gene": g,
            "in_panel": g in PANEL_GENES,
            "pct_pre": round(float(expr_pre_pct[idx]), 4),
            "pct_post": round(float(expr_post_pct[idx]), 4),
            "mean_log_pre": round(float(mean_pre[idx]), 4),
            "mean_log_post": round(float(mean_post[idx]), 4),
            "delta_log_pre_vs_post": round(dlog_pool, 4),
            "delta_log_aiga1": round(dlog_p1, 4),
            "delta_log_aiga2": round(dlog_p2, 4),
            "log2fc_pre_vs_post": round(lfc_pool, 4),
            "log2fc_aiga1": round(lfc_p1, 4),
            "log2fc_aiga2": round(lfc_p2, 4),
            "patient_concordant": bool(concordant_log),
            "pval_pool": pval,
            "pval_aiga1": p1_p,
            "pval_aiga2": p2_p,
        })

    de_df = pd.DataFrame(de_rows)
    de_df["fdr_pool"] = multipletests(de_df["pval_pool"].values, method="fdr_bh")[1]
    de_df["both_sig_concordant"] = (
        de_df["patient_concordant"]
        & (de_df["pval_aiga1"] < 0.05)
        & (de_df["pval_aiga2"] < 0.05)
        & (de_df["fdr_pool"] < 0.05)
    )
    de_df.sort_values(["both_sig_concordant", "fdr_pool", "log2fc_pre_vs_post"], ascending=[False, True, False], inplace=True)
    de_df.to_csv(OUT / "gse305684_eccrine_secretory_de.csv", index=False)

    # Subtype-stratified DE strictly WITHIN Dark_Secretory and WITHIN Clear_Secretory (eliminates 115-fold Clear/Dark shift!)
    strat_rows = []
    strat_summary: dict[str, Any] = {}
    for stype in ["Dark_Secretory", "Clear_Secretory"]:
        m1_pre = sample_data["AIGA1_pre"]["ecc_norm"][:, sample_data["AIGA1_pre"]["ecc_sublabels"] == stype]
        m1_post = sample_data["AIGA1_post"]["ecc_norm"][:, sample_data["AIGA1_post"]["ecc_sublabels"] == stype]
        m2_pre = sample_data["AIGA2_pre"]["ecc_norm"][:, sample_data["AIGA2_pre"]["ecc_sublabels"] == stype]
        m2_post = sample_data["AIGA2_post"]["ecc_norm"][:, sample_data["AIGA2_post"]["ecc_sublabels"] == stype]
        m_pre_all = sp.hstack([m1_pre, m2_pre], format="csr")
        m_post_all = sp.hstack([m1_post, m2_post], format="csr")
        s_rows_local = []
        for idx in cand_idx:
            g = genes_ref[idx]
            xp = np.asarray(m_pre_all[idx, :].todense()).ravel()
            xq = np.asarray(m_post_all[idx, :].todense()).ravel()
            if (xp > 0).mean() < 0.05 and (xq > 0).mean() < 0.05 and g not in PANEL_GENES:
                continue
            x1p = np.asarray(m1_pre[idx, :].todense()).ravel()
            x1q = np.asarray(m1_post[idx, :].todense()).ravel()
            x2p = np.asarray(m2_pre[idx, :].todense()).ravel()
            x2q = np.asarray(m2_post[idx, :].todense()).ravel()
            dlog = float(np.mean(xp) - np.mean(xq))
            d1 = float(np.mean(x1p) - np.mean(x1q))
            d2 = float(np.mean(x2p) - np.mean(x2q))
            lfc = math.log2((float(np.mean(np.expm1(xp))) + 0.1) / (float(np.mean(np.expm1(xq))) + 0.1))
            lfc1 = math.log2((float(np.mean(np.expm1(x1p))) + 0.1) / (float(np.mean(np.expm1(x1q))) + 0.1))
            lfc2 = math.log2((float(np.mean(np.expm1(x2p))) + 0.1) / (float(np.mean(np.expm1(x2q))) + 0.1))
            pv = float(stats.mannwhitneyu(xp, xq, alternative="two-sided")[1]) if (np.std(xp) + np.std(xq) > 0) else 1.0
            p1 = float(stats.mannwhitneyu(x1p, x1q, alternative="two-sided")[1]) if (np.std(x1p) + np.std(x1q) > 0) else 1.0
            p2 = float(stats.mannwhitneyu(x2p, x2q, alternative="two-sided")[1]) if (np.std(x2p) + np.std(x2q) > 0) else 1.0
            conc = (d1 > 0 and d2 > 0 and lfc1 > 0 and lfc2 > 0) or (d1 < 0 and d2 < 0 and lfc1 < 0 and lfc2 < 0)
            s_rows_local.append({
                "subtype": stype, "gene": g, "in_panel": g in PANEL_GENES,
                "n_pre_aiga1": int(len(x1p)), "n_post_aiga1": int(len(x1q)),
                "n_pre_aiga2": int(len(x2p)), "n_post_aiga2": int(len(x2q)),
                "delta_log_pool": round(dlog, 4), "delta_log_aiga1": round(d1, 4), "delta_log_aiga2": round(d2, 4),
                "log2fc_pool": round(lfc, 4), "log2fc_aiga1": round(lfc1, 4), "log2fc_aiga2": round(lfc2, 4),
                "patient_concordant_log": bool(conc),
                "pval_pool": pv, "pval_aiga1": p1, "pval_aiga2": p2,
            })
        sdf = pd.DataFrame(s_rows_local)
        sdf["fdr_pool"] = multipletests(sdf["pval_pool"].values, method="fdr_bh")[1]
        sdf["both_sig_concordant"] = (
            sdf["patient_concordant_log"]
            & (sdf["pval_aiga1"] < 0.05)
            & (sdf["pval_aiga2"] < 0.05)
            & (sdf["fdr_pool"] < 0.05)
        )
        strat_rows.append(sdf)
        up_s = sdf[sdf["both_sig_concordant"] & (sdf["delta_log_pool"] > 0.25)].sort_values("delta_log_pool", ascending=False)
        dn_s = sdf[sdf["both_sig_concordant"] & (sdf["delta_log_pool"] < -0.25)].sort_values("delta_log_pool", ascending=True)
        strat_summary[stype] = {
            "n_pre": int(m_pre_all.shape[1]), "n_post": int(m_post_all.shape[1]),
            "n_genes_tested": int(len(sdf)),
            "concordant_up_dlog025_n": int(len(up_s)),
            "concordant_down_dlog025_n": int(len(dn_s)),
            "top_up": up_s.head(15)[["gene", "delta_log_pool", "delta_log_aiga1", "delta_log_aiga2", "log2fc_pool", "fdr_pool"]].to_dict("records"),
            "top_down": dn_s.head(15)[["gene", "delta_log_pool", "delta_log_aiga1", "delta_log_aiga2", "log2fc_pool", "fdr_pool"]].to_dict("records"),
        }
        print(f"    Within-{stype} DE ({len(sdf)} genes): {len(up_s)} concordant UP, {len(dn_s)} concordant DOWN (dLog>0.25 & both p<0.05)", flush=True)
    strat_df = pd.concat(strat_rows, ignore_index=True)
    strat_df.to_csv(OUT / "gse305684_eccrine_subtype_stratified_de.csv", index=False)

    # Also compute within-Endothelial & within-Fibroblast & within-Eccrine_Duct panel shifts (niche remodeling!)
    niche_rows = []
    for ct in ["Eccrine_Secretory", "Eccrine_Duct", "Endothelial", "Fibroblast", "Keratinocyte"]:
        m_pre_1 = sample_data["AIGA1_pre"]["norm"][:, sample_data["AIGA1_pre"]["labels"] == ct]
        m_post_1 = sample_data["AIGA1_post"]["norm"][:, sample_data["AIGA1_post"]["labels"] == ct]
        m_pre_2 = sample_data["AIGA2_pre"]["norm"][:, sample_data["AIGA2_pre"]["labels"] == ct]
        m_post_2 = sample_data["AIGA2_post"]["norm"][:, sample_data["AIGA2_post"]["labels"] == ct]
        m_pre = sp.hstack([m_pre_1, m_pre_2], format="csr")
        m_post = sp.hstack([m_post_1, m_post_2], format="csr")
        for g in ["CHRM3", "AQP5", "ANO1", "CFTR", "CLDN3", "OCLN", "ACHE", "DCD", "PIP", "KRT77",
                  "HSPA1A", "HSPA1B", "DNAJB1", "JUN", "FOS", "ATF3", "CCN1", "XBP1", "DDIT3",
                  "IL33", "KITLG", "CCL2", "CXCL8", "NFKBIA", "HLA-DRA", "HLA-A", "B2M", "ICAM1", "SELE", "HRH1"]:
            if g not in g2i_ref:
                continue
            idx = g2i_ref[g]
            xp = np.asarray(m_pre[idx, :].todense()).ravel()
            xq = np.asarray(m_post[idx, :].todense()).ravel()
            if len(xp) < 5 or len(xq) < 5:
                continue
            lfc = math.log2((float(np.mean(np.expm1(xp))) + 0.1) / (float(np.mean(np.expm1(xq))) + 0.1))
            lfc1 = math.log2((float(np.mean(np.expm1(np.asarray(m_pre_1[idx, :].todense()).ravel()))) + 0.1) / (float(np.mean(np.expm1(np.asarray(m_post_1[idx, :].todense()).ravel()))) + 0.1)) if (m_pre_1.shape[1] >= 3 and m_post_1.shape[1] >= 3) else np.nan
            lfc2 = math.log2((float(np.mean(np.expm1(np.asarray(m_pre_2[idx, :].todense()).ravel()))) + 0.1) / (float(np.mean(np.expm1(np.asarray(m_post_2[idx, :].todense()).ravel()))) + 0.1)) if (m_pre_2.shape[1] >= 3 and m_post_2.shape[1] >= 3) else np.nan
            pv = float(stats.mannwhitneyu(xp, xq, alternative="two-sided")[1]) if (np.std(xp) + np.std(xq) > 0) else 1.0
            niche_rows.append({
                "cell_type": ct, "gene": g, "n_pre": int(len(xp)), "n_post": int(len(xq)),
                "pct_pre": round(float((xp > 0).mean()), 4), "pct_post": round(float((xq > 0).mean()), 4),
                "log2fc_pre_vs_post": round(lfc, 4),
                "log2fc_aiga1": None if np.isnan(lfc1) else round(lfc1, 4),
                "log2fc_aiga2": None if np.isnan(lfc2) else round(lfc2, 4),
                "pval": pv,
            })
    niche_df = pd.DataFrame(niche_rows)
    niche_df["fdr"] = multipletests(niche_df["pval"].values, method="fdr_bh")[1]
    niche_df.to_csv(OUT / "gse305684_niche_panel_shifts.csv", index=False)

    n_conc_up = int(((de_df["both_sig_concordant"]) & (de_df["log2fc_pre_vs_post"] > 0.5)).sum())
    n_conc_dn = int(((de_df["both_sig_concordant"]) & (de_df["log2fc_pre_vs_post"] < -0.5)).sum())
    top_up = de_df[(de_df["both_sig_concordant"]) & (de_df["log2fc_pre_vs_post"] > 0)].sort_values("log2fc_pre_vs_post", ascending=False).head(15)[["gene", "log2fc_pre_vs_post", "log2fc_aiga1", "log2fc_aiga2", "delta_log_aiga1", "delta_log_aiga2", "fdr_pool"]].to_dict("records")
    top_dn = de_df[(de_df["both_sig_concordant"]) & (de_df["log2fc_pre_vs_post"] < 0)].sort_values("log2fc_pre_vs_post", ascending=True).head(15)[["gene", "log2fc_pre_vs_post", "log2fc_aiga1", "log2fc_aiga2", "delta_log_aiga1", "delta_log_aiga2", "fdr_pool"]].to_dict("records")

    return {
        "total_cells_qc": int(sum(v["n_cells"] for v in sample_data.values())),
        "eccrine_secretory_pre": int(ecc_pre_all.shape[1]),
        "eccrine_secretory_post": int(ecc_post_all.shape[1]),
        "eccrine_secretory_tested_genes": int(len(de_df)),
        "clear_vs_dark_composition_audit": sub_comp,
        "subtype_stratified_de": strat_summary,
        "concordant_up_in_anhidrotic_n": n_conc_up,
        "concordant_down_in_anhidrotic_n": n_conc_dn,
        "top_concordant_up_in_anhidrotic": top_up,
        "top_concordant_down_in_anhidrotic": top_dn,
        "duct_recovery_ratio_aiga1": round(
            float((sample_data["AIGA1_post"]["labels"] == "Eccrine_Duct").mean() / max((sample_data["AIGA1_pre"]["labels"] == "Eccrine_Duct").mean(), 1e-9)), 2
        ),
        "duct_recovery_ratio_aiga2": round(
            float((sample_data["AIGA2_post"]["labels"] == "Eccrine_Duct").mean() / max((sample_data["AIGA2_pre"]["labels"] == "Eccrine_Duct").mean(), 1e-9)), 2
        ),
    }


def analyze_gse221927() -> dict[str, Any]:
    """Isolated healthy human eccrine sweat gland scRNA-seq (13,584 cells, 3 donors)."""
    print("[2/5] Analyzing GSE221927 (isolated healthy human eccrine sweat gland scRNA-seq)...", flush=True)
    mats, labels_all = [], []
    genes_ref = None
    for h5p in sorted((RAW / "GSE221927").glob("*.h5")):
        with h5py.File(h5p, "r") as f:
            g = f["matrix"]
            genes = [x.decode() for x in g["features"]["name"][:]]
            if genes_ref is None:
                genes_ref = genes
            mat = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=g["shape"][:]).tocsr()
            norm = log1p_cp10k(mat)
            g2i = {nm: i for i, nm in enumerate(genes)}
            # Sub-compartmentalize eccrine sweat gland: Clear Secretory, Dark Secretory, Ductal, Myoepithelial, Stroma/Immune
            aqp5 = get_gene_vec(norm, g2i, "AQP5")
            chrm3 = get_gene_vec(norm, g2i, "CHRM3")
            slc12a2 = get_gene_vec(norm, g2i, "SLC12A2")
            dcd = get_gene_vec(norm, g2i, "DCD")
            pip = get_gene_vec(norm, g2i, "PIP")
            scgb2a2 = get_gene_vec(norm, g2i, "SCGB2A2")
            krt77 = get_gene_vec(norm, g2i, "KRT77")
            cftr = get_gene_vec(norm, g2i, "CFTR")
            acta2 = get_gene_vec(norm, g2i, "ACTA2")
            myh11 = get_gene_vec(norm, g2i, "MYH11")
            col1a1 = get_gene_vec(norm, g2i, "COL1A1")
            pecam1 = get_gene_vec(norm, g2i, "PECAM1")
            tps = get_gene_vec(norm, g2i, "TPSAB1")
            cd3d = get_gene_vec(norm, g2i, "CD3D")
            lyz = get_gene_vec(norm, g2i, "LYZ")

            n = norm.shape[1]
            lbl = np.full(n, "Other_Stroma", dtype=object)
            s_clear = (aqp5 + slc12a2 + chrm3) / 3.0
            s_dark = (dcd + pip + scgb2a2) / 3.0
            s_duct = (krt77 + cftr + get_gene_vec(norm, g2i, "KRT19")) / 3.0
            s_myo = (acta2 + myh11 + get_gene_vec(norm, g2i, "TAGLN")) / 3.0
            for i in range(n):
                if tps[i] > 1.0:
                    lbl[i] = "Mast_Cell"
                elif cd3d[i] > 1.0 or lyz[i] > 1.5:
                    lbl[i] = "Immune_Other"
                elif pecam1[i] > 1.0:
                    lbl[i] = "Endothelial"
                elif col1a1[i] > 1.5 and max(s_clear[i], s_dark[i], s_duct[i]) < 0.5:
                    lbl[i] = "Fibroblast"
                elif krt77[i] > 0.3 and s_duct[i] >= s_clear[i] and s_duct[i] >= s_dark[i]:
                    lbl[i] = "Eccrine_Duct"
                elif s_clear[i] > 0.4 and aqp5[i] > 0 and s_clear[i] >= s_dark[i] * 0.7:
                    lbl[i] = "Eccrine_Clear_Secretory"
                elif s_dark[i] > 0.5:
                    lbl[i] = "Eccrine_Dark_Secretory"
                elif s_myo[i] > 0.8:
                    lbl[i] = "Eccrine_Myoepithelial"
            mats.append(norm)
            labels_all.append(lbl)

    assert genes_ref is not None
    norm_all = sp.hstack(mats, format="csr")
    labels = np.concatenate(labels_all)
    g2i = {nm: i for i, nm in enumerate(genes_ref)}

    key_genes = [
        "CHRM3", "AQP5", "ANO1", "SLC12A2", "CFTR", "SCNN1A", "CLDN3", "CLDN10", "OCLN", "TJP1",
        "DCD", "PIP", "SCGB2A2", "KRT77", "ACTA2", "MYH11", "ACHE", "BCHE", "OR51A7", "OR51E2",
        "CA2", "CA6", "CA12", "KITLG", "IL33", "CCL2", "VIPR1", "VIPR2", "HRH1", "MRGPRX2", "FCER1A",
    ]
    rows = []
    for ct in ["Eccrine_Clear_Secretory", "Eccrine_Dark_Secretory", "Eccrine_Duct", "Eccrine_Myoepithelial", "Endothelial", "Fibroblast"]:
        mask = labels == ct
        sub = norm_all[:, mask]
        for g in key_genes:
            if g not in g2i:
                continue
            v = np.asarray(sub[g2i[g], :].todense()).ravel()
            rows.append({
                "compartment": ct, "n_cells": int(mask.sum()), "gene": g,
                "pct_expressed": round(float((v > 0).mean() * 100.0), 2),
                "mean_log1p_cp10k": round(float(v.mean()), 4),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gse221927_eccrine_compartments.csv", index=False)
    vc = pd.Series(labels).value_counts().to_dict()
    print(f"  GSE221927 total={len(labels)} | compartments={vc}", flush=True)
    return {"total_cells": int(len(labels)), "compartments": {str(k): int(v) for k, v in vc.items()}}


def analyze_gse130973_crosstalk() -> dict[str, Any]:
    """Full-thickness adult human skin scRNA-seq (16,062 cells): Eccrine <-> Mast Cell L-R crosstalk."""
    print("[3/5] Analyzing GSE130973 (16,062 full-thickness adult human skin cells + Mast Cells)...", flush=True)
    g13 = RAW / "GSE130973"
    with gzip.open(g13 / "GSE130973_genes_filtered.tsv.gz", "rt") as f:
        genes = [l.strip().split("\t")[1] for l in f]
    g2i = {g: i for i, g in enumerate(genes)}
    mat = scipy.io.mmread(g13 / "GSE130973_matrix_filtered.mtx.gz").tocsr()
    norm = log1p_cp10k(mat)
    labels = annotate_skin_cells(norm, g2i)
    vc = pd.Series(labels).value_counts().to_dict()
    print(f"  GSE130973 lineages: {vc}", flush=True)

    # Expression of CholU Axis A + Axis B genes across all skin lineages
    focus_genes = [
        "FCER1A", "MS4A2", "BTK", "SYK", "KIT", "TPSAB1", "CPA3", "HDC", "HPGDS",
        "MRGPRX2", "HRH1", "CHRM3", "ACHE", "VIPR1", "VIPR2", "TACR1", "CALCRL", "IL1RL1",
        "DCD", "AQP5", "KRT77", "CLDN3", "OCLN", "ANO1", "KITLG", "IL33", "CCL2", "CXCL12", "VEGFA", "ADM",
    ]
    lin_rows = []
    for ct in ["Mast_Cell", "Eccrine_Secretory", "Eccrine_Duct", "Endothelial", "Fibroblast", "Keratinocyte", "Myeloid", "T_Lymphocyte", "Myoepithelial_SMC"]:
        mask = labels == ct
        if mask.sum() < 5:
            continue
        sub = norm[:, mask]
        for g in focus_genes:
            if g not in g2i:
                continue
            v = np.asarray(sub[g2i[g], :].todense()).ravel()
            lin_rows.append({
                "cell_type": ct, "n_cells": int(mask.sum()), "gene": g,
                "pct_expressed": round(float((v > 0).mean() * 100.0), 2),
                "mean_log1p_cp10k": round(float(v.mean()), 4),
            })
    pd.DataFrame(lin_rows).to_csv(OUT / "gse130973_skin_lineage_expression.csv", index=False)

    # Curated ligand-receptor communication scores (geometric mean of sender ligand & receiver receptor + permutation p)
    lr_pairs = [
        ("KITLG", "KIT", "Mast-cell survival & priming"),
        ("IL33", "IL1RL1", "Alarmin mast-cell sensitization (Th2/BTK-bypass)"),
        ("CCL2", "CCR2", "Monocyte/mast-cell recruitment"),
        ("CXCL12", "CXCR4", "Peri-glandular mast-cell retention"),
        ("ADM", "CALCRL", "Vasodilation & neurogenic flare"),
        ("VEGFA", "FLT1", "Dermal vascular permeability / wheal"),
        ("VEGFA", "KDR", "Endothelial wheal leakage"),
        ("EDN1", "EDNRA", "Cutaneous nociception & pruritus"),
        ("C3", "C3AR1", "Complement anaphylatoxin mast-cell degranulation"),
        ("C5", "C5AR1", "Complement C5a mast-cell degranulation"),
        ("PTN", "SDC4", "Neuro-epithelial trophic signaling"),
        ("MDK", "NCL", "Epithelial-immune remodeling"),
        ("MIF", "CD74", "Pro-inflammatory macrophage/mast activation"),
        ("LGALS9", "HAVCR2", "Immune checkpoint / mast modulation"),
        ("HLA-DRA", "CD4", "Antigen presentation (Axis A)"),
        ("TAC1", "TACR1", "Substance P neurogenic itch"),
    ]
    senders = ["Eccrine_Secretory", "Eccrine_Duct", "Endothelial", "Fibroblast", "Keratinocyte", "Myeloid"]
    receivers = ["Mast_Cell", "Endothelial", "T_Lymphocyte"]
    rng = np.random.default_rng(42)
    lr_rows = []
    for lig, rec, pathway in lr_pairs:
        if lig not in g2i or rec not in g2i:
            continue
        v_lig = get_gene_vec(norm, g2i, lig)
        v_rec = get_gene_vec(norm, g2i, rec)
        for s_ct in senders:
            s_mask = labels == s_ct
            if s_mask.sum() < 10:
                continue
            lm = float(v_lig[s_mask].mean())
            lp = float((v_lig[s_mask] > 0).mean())
            for r_ct in receivers:
                r_mask = labels == r_ct
                if r_mask.sum() < 10:
                    continue
                rm = float(v_rec[r_mask].mean())
                rp = float((v_rec[r_mask] > 0).mean())
                score = math.sqrt(max(lm, 0.0) * max(rm, 0.0))
                # Guard against 1-cell ambient/doublet artifacts (e.g. 1/22 mast cells = 4.5% CD4)
                if score < 0.02 or rp < 0.10 or lp < 0.05:
                    continue
                # Sender-only specificity permutation test (1,000 draws holding receiver fixed, testing whether
                # sender s_ct genuinely enriches ligand L over random non-receiver skin cells, preventing
                # mast-cell receiver restriction from inflating every sender!)
                non_rec_idx = np.where(~r_mask)[0]
                n_s = int(s_mask.sum())
                v_lig_pool = v_lig[non_rec_idx]
                null_ge = 0
                for _ in range(1000):
                    idx_s = rng.integers(0, len(v_lig_pool), size=n_s)
                    sc0 = math.sqrt(max(float(v_lig_pool[idx_s].mean()), 0.0) * max(rm, 0.0))
                    if sc0 >= score:
                        null_ge += 1
                p_perm = (null_ge + 1) / 1001.0
                lr_rows.append({
                    "sender": s_ct, "receiver": r_ct, "ligand": lig, "receptor": rec,
                    "pathway": pathway, "lig_mean": round(lm, 4), "lig_pct": round(lp * 100, 1),
                    "rec_mean": round(rm, 4), "rec_pct": round(rp * 100, 1),
                    "lr_score": round(score, 4), "p_perm": round(p_perm, 4),
                })
    lr_df = pd.DataFrame(lr_rows).sort_values("lr_score", ascending=False)
    lr_df["fdr_perm"] = multipletests(lr_df["p_perm"].values, method="fdr_bh")[1]
    lr_df.to_csv(OUT / "gse130973_eccrine_mast_crosstalk.csv", index=False)
    return {
        "total_cells": int(len(labels)),
        "mast_cells": int((labels == "Mast_Cell").sum()),
        "eccrine_secretory": int((labels == "Eccrine_Secretory").sum()),
        "eccrine_duct": int((labels == "Eccrine_Duct").sum()),
        "permutation_design": "Sender-only 1,000-draw permutation holding receiver fixed (rec_pct>=10%, lig_pct>=5%) with BH-FDR",
        "top_mast_crosstalk": lr_df[lr_df["receiver"] == "Mast_Cell"].head(12).to_dict("records"),
    }


def analyze_gse193125() -> dict[str, Any]:
    """Laser-microdissected human AIGA eccrine sweat glands (anhidrotic vs hidrotic, n=7)."""
    print("[4/5] Analyzing GSE193125 (laser-microdissected human AIGA eccrine sweat glands)...", flush=True)
    wb = openpyxl.load_workbook(RAW / "GSE193125_RNAseq_GEO.xlsx", read_only=True, data_only=True)
    ws = wb["All measurements"]
    rows = []
    sm = gzip.open(RAW / "GSE193125_series_matrix.txt.gz", "rt", errors="ignore").read()
    titles, types = [], []
    for line in sm.splitlines():
        if line.startswith("!Sample_title\t"):
            titles = [x.strip('"') for x in line.split("\t")[1:]]
        if line.startswith("!Sample_characteristics_ch1\t") and "tissue type:" in line:
            types = [x.strip('"') for x in line.split("\t")[1:]]
    sample_map = dict(zip(titles, types))
    print("  GSE193125 verified sample map:", sample_map)

    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i < 3:
            continue
        sym = r[7] if len(r) > 7 and r[7] else r[0]
        if not sym or not isinstance(sym, str):
            continue
        fc_ab = r[4]
        pval = r[5]
        if fc_ab is None or pval is None:
            continue
        def gs_fc_to_log2(val):
            if val is None or val == 0:
                return np.nan
            v = float(val)
            return math.log2(v) if v > 0 else -math.log2(abs(v))

        sig_a = [float(r[c]) for c in (11, 12, 13) if r[c] is not None]
        sig_b = [float(r[c]) for c in (14, 15, 16, 17) if r[c] is not None]
        # FORENSIC METADATA QA: In Murayama et al. (JID Innovations 2023;3(4):100196, PMID 37533582 / PMC10392076),
        # RNA was analyzed from n=3 HIDROTIC lesions (Group A: 340-1, 654-1, 172-1) and n=4 ANHIDROTIC lesions
        # (Group B: 448-1, 340-2, 654-2, 172-2), with OR51A7, OR6C74, and OR4A15 strictly zero in ALL 4 Group B samples.
        lfc_ab = -gs_fc_to_log2(fc_ab)
        lfc_340 = -gs_fc_to_log2(r[1])
        lfc_654 = -gs_fc_to_log2(r[2])
        lfc_172 = -gs_fc_to_log2(r[3])
        rows.append({
            "gene": sym.strip(),
            "log2fc_anhid_vs_hid": round(lfc_ab, 4),
            "log2fc_p340": round(lfc_340, 4) if not np.isnan(lfc_340) else None,
            "log2fc_p654": round(lfc_654, 4) if not np.isnan(lfc_654) else None,
            "log2fc_p172": round(lfc_172, 4) if not np.isnan(lfc_172) else None,
            "pval": float(pval),
            "mean_sig_anhid": round(float(np.mean(sig_b)), 4) if sig_b else None,
            "mean_sig_hid": round(float(np.mean(sig_a)), 4) if sig_a else None,
            "in_panel": sym.strip() in PANEL_GENES,
        })
    wb.close()
    df = pd.DataFrame(rows).drop_duplicates(subset=["gene"], keep="first").reset_index(drop=True)
    # Fix NaN-poisoning bug: apply BH-FDR strictly over finite p-values!
    df["fdr"] = np.nan
    fin_mask = np.isfinite(df["pval"].values)
    df.loc[fin_mask, "fdr"] = multipletests(df.loc[fin_mask, "pval"].values, method="fdr_bh")[1]
    valid = df.dropna(subset=["mean_sig_anhid", "mean_sig_hid"])
    r_sign = stats.pearsonr(valid["log2fc_anhid_vs_hid"], valid["mean_sig_anhid"] - valid["mean_sig_hid"])[0]
    or51a7_row = df.loc[df["gene"] == "OR51A7"].iloc[0]
    or51a7_lfc = float(or51a7_row["log2fc_anhid_vs_hid"])
    assert or51a7_lfc < -4.0, f"OR51A7 must be strongly downregulated in anhidrotic lesions (got {or51a7_lfc})"
    assert np.isfinite(or51a7_row["fdr"]), "GSE193125 BH-FDR must not be NaN!"
    print(f"  GSE193125 loaded {len(df)} unique genes ({int(fin_mask.sum())} finite pvals) | verified Group B vs Group A: r={r_sign:+.4f}, OR51A7={or51a7_lfc:+.2f} (p={or51a7_row['pval']:.2e}, FDR={or51a7_row['fdr']:.3f})", flush=True)
    df.to_csv(OUT / "gse193125_anhidrotic_sweat_gland_de.csv", index=False)

    panel_sub = df[df["in_panel"]].sort_values("log2fc_anhid_vs_hid")[["gene", "log2fc_anhid_vs_hid", "log2fc_p340", "log2fc_p654", "log2fc_p172", "pval", "fdr"]]
    return {
        "n_genes": int(len(df)),
        "n_finite_pvals": int(fin_mask.sum()),
        "n_fdr05": int((df["fdr"] < 0.05).sum()),
        "or51a7_pval": float(or51a7_row["pval"]),
        "or51a7_fdr": round(float(or51a7_row["fdr"]), 4),
        "sample_map": sample_map,
        "sign_check_r": round(float(r_sign), 4),
        "n_p05_fc1": int(((df["pval"] < 0.05) & (df["log2fc_anhid_vs_hid"].abs() >= 1.0)).sum()),
        "panel_top_down": panel_sub.head(12).to_dict("records"),
        "panel_top_up": panel_sub.tail(12).to_dict("records"),
    }


def fetch_gpl_map(gpl: str) -> dict[str, str]:
    """Download & parse GEO GPL platform probe->gene symbol mapping (cached)."""
    cache = RAW / f"{gpl}_probe2gene.json"
    if cache.exists():
        return json.loads(cache.read_text())
    url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl}&targ=self&form=text&view=data"
    print(f"  Downloading {gpl} probe annotation table...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "OpenScienceLab/1.0"})
    txt = urllib.request.urlopen(req, timeout=120).read().decode(errors="ignore")
    mapping: dict[str, str] = {}
    in_table = False
    header = []
    sym_col = None
    for line in txt.splitlines():
        if line.startswith("!platform_table_begin"):
            in_table = True
            continue
        if line.startswith("!platform_table_end"):
            break
        if not in_table:
            continue
        parts = line.split("\t")
        if not header:
            header = [h.strip() for h in parts]
            for idx, h in enumerate(header):
                hl = h.lower()
                if hl in ("gene_symbol", "gene symbol", "symbol") or "gene_assignment" in hl:
                    sym_col = idx
                    break
            continue
        if sym_col is None or len(parts) <= sym_col:
            continue
        pid = parts[0].strip()
        raw_sym = parts[sym_col].strip()
        if not raw_sym or raw_sym == "---":
            continue
        if "//" in raw_sym:  # Affymetrix gene_assignment: NM_... // SYMBOL // desc
            toks = [t.strip() for t in raw_sym.split("//")]
            sym = toks[1] if len(toks) > 1 else ""
        else:
            sym = raw_sym.split("///")[0].strip()
        if sym and re.match(r"^[A-Za-z0-9][A-Za-z0-9\-_.]{0,20}$", sym):
            mapping[pid] = sym
    cache.write_text(json.dumps(mapping))
    print(f"  Mapped {len(mapping)} probes for {gpl}", flush=True)
    return mapping


def analyze_csu_cohort(gse: str, gpl: str) -> pd.DataFrame:
    """Parse GEO series_matrix for CSU lesional vs non-lesional vs healthy skin biopsies."""
    probe2gene = fetch_gpl_map(gpl)
    raw = gzip.open(RAW / f"{gse}_series_matrix.txt.gz", "rt", errors="ignore").read().splitlines()
    titles, groups = [], []
    in_mat = False
    header = []
    expr_rows = []
    for line in raw:
        if line.startswith("!Sample_title\t"):
            titles = [x.strip('"') for x in line.split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1\t") and ("tissue:" in line.lower()):
            groups = [x.strip('"').lower() for x in line.split("\t")[1:]]
        elif line.startswith("!series_matrix_table_begin"):
            in_mat = True
            continue
        elif line.startswith("!series_matrix_table_end"):
            break
        elif in_mat:
            parts = line.split("\t")
            if not header:
                header = [x.strip('"') for x in parts]
                continue
            pid = parts[0].strip('"')
            sym = probe2gene.get(pid)
            if not sym:
                continue
            try:
                vals = [float(x) if x not in ("", "null", "NA") else np.nan for x in parts[1:]]
                expr_rows.append((sym, vals))
            except ValueError:
                continue

    # Classify samples: lesional ("wheal" or "lesional skin"), non-lesional, healthy ("skin" without non-lesional)
    g_clean = []
    for t, g in zip(titles, groups):
        if "wheal" in g or ("lesional" in g and "non-lesional" not in g):
            g_clean.append("LS")
        elif "non-lesional" in g:
            g_clean.append("NL")
        else:
            g_clean.append("NS")
    g_arr = np.array(g_clean)
    print(f"  {gse} groups: {pd.Series(g_clean).value_counts().to_dict()}", flush=True)

    # Collapse multiple probes per gene by max mean intensity
    gene_best: dict[str, tuple[float, np.ndarray]] = {}
    for sym, vals in expr_rows:
        arr = np.array(vals, dtype=np.float64)
        if np.isnan(arr).mean() > 0.2:
            continue
        # Ensure log2 scale
        if np.nanmax(arr) > 50:
            arr = np.log2(np.maximum(arr, 1.0))
        m = float(np.nanmean(arr))
        if sym not in gene_best or m > gene_best[sym][0]:
            gene_best[sym] = (m, arr)

    ls_idx = np.where(g_arr == "LS")[0]
    nl_idx = np.where(g_arr == "NL")[0]
    ns_idx = np.where(g_arr == "NS")[0]
    out_rows = []
    for sym, (_, arr) in gene_best.items():
        v_ls = arr[ls_idx][~np.isnan(arr[ls_idx])]
        v_nl = arr[nl_idx][~np.isnan(arr[nl_idx])]
        v_ns = arr[ns_idx][~np.isnan(arr[ns_idx])]
        if len(v_ls) < 3 or len(v_ns) < 3:
            continue
        lfc_ls_ns = float(v_ls.mean() - v_ns.mean())
        lfc_ls_nl = float(v_ls.mean() - v_nl.mean()) if len(v_nl) >= 3 else np.nan
        _, p_ls_ns = stats.ttest_ind(v_ls, v_ns, equal_var=False)
        _, p_ls_nl = stats.ttest_ind(v_ls, v_nl, equal_var=False) if len(v_nl) >= 3 else (0.0, 1.0)
        out_rows.append({
            "gene": sym,
            f"{gse}_lfc_ls_vs_ns": round(lfc_ls_ns, 4),
            f"{gse}_p_ls_vs_ns": float(p_ls_ns),
            f"{gse}_lfc_ls_vs_nl": None if np.isnan(lfc_ls_nl) else round(lfc_ls_nl, 4),
            f"{gse}_p_ls_vs_nl": float(p_ls_nl),
        })
    df = pd.DataFrame(out_rows)
    df[f"{gse}_fdr_ls_vs_ns"] = multipletests(df[f"{gse}_p_ls_vs_ns"].values, method="fdr_bh")[1]
    return df


def main() -> None:
    res_305 = analyze_gse305684()
    res_221 = analyze_gse221927()
    res_130 = analyze_gse130973_crosstalk()
    res_193 = analyze_gse193125()

    print("[5/5] Analyzing CSU cohorts (GSE72540 + GSE57178) & Cross-Cohort Orthogonality...", flush=True)
    df_725 = analyze_csu_cohort("GSE72540", "GPL16699")
    df_571 = analyze_csu_cohort("GSE57178", "GPL6244")
    csu = df_725.merge(df_571, on="gene", how="inner")
    csu["csu_mean_lfc_ls_vs_ns"] = ((csu["GSE72540_lfc_ls_vs_ns"] + csu["GSE57178_lfc_ls_vs_ns"]) / 2.0).round(4)
    csu.to_csv(OUT / "csu_meta_lesional_de.csv", index=False)

    # Cross-cohort meta comparison:
    # (1) GSE305684 Eccrine Secretory (pre anhidrotic vs post hidrotic) vs GSE193125 (laser eccrine anhidrotic vs hidrotic)
    # (2) Eccrine Anhidrosis vs CSU Lesional Wheal (GSE72540 + GSE57178)
    de305 = pd.read_csv(OUT / "gse305684_eccrine_secretory_de.csv")
    de193 = pd.read_csv(OUT / "gse193125_anhidrotic_sweat_gland_de.csv")

    m_ecc = de305.merge(de193, on="gene", how="inner")
    m_ecc_sig = m_ecc[m_ecc["both_sig_concordant"] & (m_ecc["pval"] < 0.1)]
    r_ecc_all = stats.spearmanr(m_ecc["log2fc_pre_vs_post"], m_ecc["log2fc_anhid_vs_hid"])
    r_ecc_sig = stats.spearmanr(m_ecc_sig["log2fc_pre_vs_post"], m_ecc_sig["log2fc_anhid_vs_hid"]) if len(m_ecc_sig) >= 5 else (np.nan, np.nan)

    m_csu_305 = de305.merge(csu, on="gene", how="inner")
    r_305_csu = stats.spearmanr(m_csu_305["log2fc_pre_vs_post"], m_csu_305["csu_mean_lfc_ls_vs_ns"])

    m_csu_193 = de193.merge(csu, on="gene", how="inner")
    r_193_csu = stats.spearmanr(m_csu_193["log2fc_anhid_vs_hid"], m_csu_193["csu_mean_lfc_ls_vs_ns"])

    # Build unified 5-cohort comparison table for our key mechanistic panel!
    panel_df = pd.DataFrame({"gene": PANEL_GENES})
    panel_df = panel_df.merge(de305[["gene", "log2fc_pre_vs_post", "log2fc_aiga1", "log2fc_aiga2", "fdr_pool", "both_sig_concordant"]], on="gene", how="left")
    panel_df = panel_df.merge(de193[["gene", "log2fc_anhid_vs_hid", "pval"]].rename(columns={"pval": "gse193125_pval"}), on="gene", how="left")
    panel_df = panel_df.merge(csu[["gene", "GSE72540_lfc_ls_vs_ns", "GSE57178_lfc_ls_vs_ns", "csu_mean_lfc_ls_vs_ns"]], on="gene", how="left")
    panel_df.to_csv(OUT / "cross_cohort_mechanistic_panel.csv", index=False)

    summary = {
        "gse305684_aiga_scrna": res_305,
        "gse221927_healthy_eccrine_scrna": res_221,
        "gse130973_human_skin_crosstalk": res_130,
        "gse193125_aiga_bulk_eccrine": res_193,
        "csu_cohorts": {
            "gse72540_genes": int(len(df_725)),
            "gse57178_genes": int(len(df_571)),
            "shared_genes": int(len(csu)),
            "csu_between_cohort_spearman_rho": round(float(stats.spearmanr(csu["GSE72540_lfc_ls_vs_ns"], csu["GSE57178_lfc_ls_vs_ns"])[0]), 4),
        },
        "cross_cohort_orthogonality": {
            "gse305684_vs_gse193125_all_n": int(len(m_ecc)),
            "gse305684_vs_gse193125_all_rho": round(float(r_ecc_all[0]), 4),
            "gse305684_vs_gse193125_all_p": float(r_ecc_all[1]),
            "gse305684_vs_gse193125_sig_n": int(len(m_ecc_sig)),
            "gse305684_vs_gse193125_sig_rho": None if np.isnan(r_ecc_sig[0]) else round(float(r_ecc_sig[0]), 4),
            "gse305684_vs_csu_all_n": int(len(m_csu_305)),
            "gse305684_vs_csu_all_rho": round(float(r_305_csu[0]), 4),
            "gse305684_vs_csu_all_p": float(r_305_csu[1]),
            "gse193125_vs_csu_all_n": int(len(m_csu_193)),
            "gse193125_vs_csu_all_rho": round(float(r_193_csu[0]), 4),
            "gse193125_vs_csu_all_p": float(r_193_csu[1]),
        },
    }
    (OUT / "module01_transcriptomics_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("\n=== MODULE 01 COMPLETE ===")
    print(json.dumps({k: summary[k] for k in ["csu_cohorts", "cross_cohort_orthogonality"]}, indent=2))
    print("\nKey Panel Highlights (Eccrine scRNA vs Bulk AIGA vs CSU):")
    show = panel_df.dropna(subset=["log2fc_pre_vs_post"]).sort_values("log2fc_pre_vs_post")
    print(show[["gene", "log2fc_pre_vs_post", "log2fc_aiga1", "log2fc_aiga2", "log2fc_anhid_vs_hid", "csu_mean_lfc_ls_vs_ns"]].to_string(index=False))


if __name__ == "__main__":
    main()
