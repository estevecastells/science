#!/usr/bin/env python3
"""
Module 01 (09-eccrine-neuro-rescue):
1. Axis B1 (Deep Eccrine ER/CHRM3 Collapse: GSE305684 + GSE193125) vs.
   Axis B2 (Acrosyringeal/Epidermal Retention Hyperkeratosis: GSE192832 + GSE305684 Duct)
   with explicit dermal-mass (COL1A1/COL1A2/DCN) vs. AQP5 normalization audit and Netherton SPINK5 contrast.
2. Biochemically Audited Neuro-Cutaneous Interactome:
   Eccrine/Mast/Fibroblast/Endothelial (GSE305684/GSE130973) <-> Human DRG Sensory Neurons
   (Primary: GSE249746 deep single-soma, n=1,061 QC-passing neurons; Leak-Free Replication: GSE168243 10x snRNA-seq, n=1,837)
   with 1,000-iteration family-wise max-over-7-subtypes permutations vs. hAb.LTMR/hPropr controls.

All datasets are 100% real public human NCBI GEO cohorts. Zero personal data.
"""
from __future__ import annotations

import gzip
import json
import math
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import io as sp_io
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

CACHE_NEW = Path.home() / ".cache" / "eccrine_neuro_rescue_raw"
CACHE_CHOLU = Path.home() / ".cache" / "cholu_atlas_raw"
CACHE_NEW.mkdir(parents=True, exist_ok=True)


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return obj


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    pv = p[valid]
    n = len(pv)
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty(n, dtype=float)
    res[order] = adj
    out[valid] = res
    return out


def ensure_download(dst: Path, url: str) -> Path:
    if not dst.exists():
        print(f"Downloading {dst.name}...", flush=True)
        with requests.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(dst, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
    return dst


def parse_series_matrix(path: Path) -> pd.DataFrame:
    rows: dict[str, list[str]] = {}
    chars: list[list[str]] = []
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                rows["title"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                rows["gsm"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                chars.append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
    df = pd.DataFrame(rows)
    for i, c in enumerate(chars):
        key = c[0].split(":")[0].strip() if ":" in c[0] else f"char_{i}"
        vals = [x.split(":", 1)[1].strip() if ":" in x else x for x in c]
        if key in df.columns:
            key = f"{key}_{i}"
        df[key] = vals
    return df


def load_10x_mtx_prefix(folder: Path, prefix: str) -> tuple[sparse.csc_matrix, np.ndarray, np.ndarray]:
    mat = sp_io.mmread(folder / f"{prefix}matrix.mtx.gz").tocsc()
    genes = pd.read_csv(folder / f"{prefix}features.tsv.gz", sep="\t", header=None)
    gene_names = genes[1].astype(str).values if genes.shape[1] >= 2 else genes[0].astype(str).values
    barcodes = pd.read_csv(folder / f"{prefix}barcodes.tsv.gz", sep="\t", header=None)[0].astype(str).values
    return mat, gene_names, barcodes


def normalize_log1p_cp10k_dense(counts: np.ndarray) -> np.ndarray:
    """counts shape: (n_genes, n_cells) -> returns log1p(CP10K) float32."""
    lib = counts.sum(axis=0, keepdims=True).astype(np.float64)
    lib[lib == 0] = 1.0
    return np.log1p(counts * (1e4 / lib)).astype(np.float32)


def analyze_gse192832_axis_b2() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    print("[1/4] Analyzing GSE192832 (n=94 human hyperkeratosis/ichthyosis vs healthy skin)...", flush=True)
    expr_p = ensure_download(
        CACHE_NEW / "GSE192832_expression_v2.csv.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE192nnn/GSE192832/suppl/GSE192832_expression_v2.csv.gz",
    )
    meta_p = ensure_download(
        CACHE_NEW / "GSE192832_series_matrix.txt.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE192nnn/GSE192832/matrix/GSE192832_series_matrix.txt.gz",
    )
    meta = parse_series_matrix(meta_p)
    meta["ptid"] = meta["ptid"].astype(str)
    df = pd.read_csv(expr_p, index_col=0)
    df.columns = df.columns.astype(str)
    assert set(meta["ptid"]) == set(df.columns), "GSE192832 sample ID mismatch"
    meta = meta.set_index("ptid").loc[df.columns]

    # Forensic orientation assertions (prevent silent GEO metadata swap)
    ctl_cols = meta.index[meta["subtype"] == "Control"].tolist()
    li_cols = meta.index[meta["subtype"] == "LI"].tolist()
    cie_cols = meta.index[meta["subtype"] == "CIE"].tolist()
    ei_cols = meta.index[meta["subtype"] == "EI"].tolist()
    ns_cols = meta.index[meta["subtype"] == "NS"].tolist()
    assert float(df.loc["SPRR2A", li_cols].mean() - df.loc["SPRR2A", ctl_cols].mean()) > 5.0
    assert float(df.loc["SPINK5", ns_cols].mean() - df.loc["SPINK5", ctl_cols].mean()) < -0.5

    # Full genome DE for Lamellar Ichthyosis (LI, retention hyperkeratosis) vs Control
    # and Netherton Syndrome (NS, SPINK5 over-desquamation contrast) vs Control
    X_ctl = df[ctl_cols].values
    X_li = df[li_cols].values
    X_cie = df[cie_cols].values
    X_ei = df[ei_cols].values
    X_ns = df[ns_cols].values

    t_li, p_li = stats.ttest_ind(X_li, X_ctl, axis=1, equal_var=False)
    fdr_li = bh_fdr(p_li)
    lfc_li = X_li.mean(axis=1) - X_ctl.mean(axis=1)

    t_cie, p_cie = stats.ttest_ind(X_cie, X_ctl, axis=1, equal_var=False)
    fdr_cie = bh_fdr(p_cie)
    lfc_cie = X_cie.mean(axis=1) - X_ctl.mean(axis=1)

    t_ei, p_ei = stats.ttest_ind(X_ei, X_ctl, axis=1, equal_var=False)
    fdr_ei = bh_fdr(p_ei)
    lfc_ei = X_ei.mean(axis=1) - X_ctl.mean(axis=1)

    t_ns, p_ns = stats.ttest_ind(X_ns, X_ctl, axis=1, equal_var=False)
    fdr_ns = bh_fdr(p_ns)
    lfc_ns = X_ns.mean(axis=1) - X_ctl.mean(axis=1)

    de_all = pd.DataFrame({
        "gene": df.index.astype(str),
        "mean_control": X_ctl.mean(axis=1),
        "mean_LI": X_li.mean(axis=1),
        "log2fc_LI": lfc_li,
        "p_LI": p_li,
        "fdr_LI": fdr_li,
        "log2fc_CIE": lfc_cie,
        "fdr_CIE": fdr_cie,
        "log2fc_EI": lfc_ei,
        "fdr_EI": fdr_ei,
        "log2fc_NS": lfc_ns,
        "p_NS": p_ns,
        "fdr_NS": fdr_ns,
    })

    # Curated mechanistic panel dissecting Axis B1 (ER/proteotoxic), Axis B2 (keratinization/desquamation/duct),
    # Dermal dilution control (AQP5/SLC12A2/CHRM3/DCD/KRT77), and Neuro-pruritic signaling
    panel_groups = [
        ("Axis_B2_Cornification_Plug", ["SPRR2A", "SPRR1B", "SPRR2D", "TGM1", "IVL", "FLG", "LORICRIN", "KRT6A", "KRT16", "S100A8", "S100A9"]),
        ("Axis_B2_Desquamation_Protease", ["SPINK5", "KLK5", "KLK6", "KLK7", "KLK8", "KLK13", "KLK14", "CST6", "SERPINB3", "SERPINB4"]),
        ("Eccrine_Duct_Acrosyringium", ["KRT77", "KRT19", "CFTR", "CLDN3", "OCLN", "AQP3", "S100A2"]),
        ("Eccrine_Secretory_Machinery", ["CHRM3", "AQP5", "SLC12A2", "ANO1", "DCD", "PIP", "SCGB2A2", "MUCL1", "CA2", "CA12"]),
        ("Dermal_Mass_Control", ["COL1A1", "COL1A2", "DCN"]),
        ("Axis_B1_Proteotoxic_ER_Stress", ["HSPB1", "HSPA1A", "HSPA1B", "DNAJB1", "HSPA6", "SAA1", "XBP1", "HSPA5", "DDIT3", "ATF4"]),
        ("Neuro_Mast_Cutaneous", ["F2RL1", "MRGPRX2", "TPSAB1", "KIT", "FCER1A", "IL33", "TSLP", "NGF", "IL31", "OSM", "TRPV1"]),
    ]
    rows = []
    de_idx = de_all.set_index("gene")
    for grp, glist in panel_groups:
        for g in glist:
            if g not in de_idx.index:
                continue
            r = de_idx.loc[g]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            rows.append({
                "module_group": grp,
                "gene": g,
                "mean_control": round(float(r["mean_control"]), 3),
                "mean_LI": round(float(r["mean_LI"]), 3),
                "log2fc_LI": round(float(r["log2fc_LI"]), 3),
                "p_LI": float(r["p_LI"]),
                "fdr_LI": float(r["fdr_LI"]),
                "log2fc_CIE": round(float(r["log2fc_CIE"]), 3),
                "fdr_CIE": float(r["fdr_CIE"]),
                "log2fc_EI": round(float(r["log2fc_EI"]), 3),
                "fdr_EI": float(r["fdr_EI"]),
                "log2fc_NS": round(float(r["log2fc_NS"]), 3),
                "fdr_NS": float(r["fdr_NS"]),
            })
    panel_df = pd.DataFrame(rows)

    # Explicit dermal-dilution audit: compare AQP5 (confounded by epidermal keratinocytes!) against true
    # dermal fibroblast mass markers (COL1A1, COL1A2, DCN) across ALL 4 subtypes (LI, CIE, EI, NS)
    aqp5 = df.loc["AQP5"]
    col1a1 = df.loc["COL1A1"]
    col1a2 = df.loc["COL1A2"]
    dcn = df.loc["DCN"]
    dermal_comp = (col1a1 + col1a2 + dcn) / 3.0

    def _norm_stats(gene_series: pd.Series, ref_series: pd.Series, case_cols: list[str]) -> tuple[float, float, float]:
        ratio = gene_series - ref_series
        r_ctl = ratio[ctl_cols].values
        r_cas = ratio[case_cols].values
        _, pv_w = stats.ttest_ind(r_cas, r_ctl, equal_var=False)
        _, pv_m = stats.mannwhitneyu(r_cas, r_ctl, alternative="two-sided")
        return round(float(r_cas.mean() - r_ctl.mean()), 3), float(pv_w), float(pv_m)

    dilution_audit = {}
    for g in ["AQP5", "CHRM3", "KRT77", "DCD", "SLC12A2", "PIP", "SCGB2A2", "CFTR", "TPSAB1", "COL1A1", "COL1A2", "DCN", "XBP1", "HSPB1"]:
        if g not in df.index:
            continue
        gs = df.loc[g]
        _, pv_raw = stats.ttest_ind(gs[li_cols].values, gs[ctl_cols].values, equal_var=False)
        aq_d_li, aq_pw_li, aq_pm_li = _norm_stats(gs, aqp5, li_cols) if g != "AQP5" else (0.0, 1.0, 1.0)
        c1_d_li, c1_pw_li, c1_pm_li = _norm_stats(gs, col1a1, li_cols) if g != "COL1A1" else (0.0, 1.0, 1.0)
        c2_d_li, c2_pw_li, c2_pm_li = _norm_stats(gs, col1a2, li_cols) if g != "COL1A2" else (0.0, 1.0, 1.0)
        dc_d_li, dc_pw_li, dc_pm_li = _norm_stats(gs, dermal_comp, li_cols)
        # Opposite-sign Netherton peeling control (NS) and Epidermolytic Ichthyosis (EI)
        aq_d_ns, aq_pw_ns, _ = _norm_stats(gs, aqp5, ns_cols) if g != "AQP5" else (0.0, 1.0, 1.0)
        dc_d_ns, dc_pw_ns, _ = _norm_stats(gs, dermal_comp, ns_cols)
        aq_d_ei, aq_pw_ei, _ = _norm_stats(gs, aqp5, ei_cols) if g != "AQP5" else (0.0, 1.0, 1.0)
        dc_d_ei, dc_pw_ei, _ = _norm_stats(gs, dermal_comp, ei_cols)
        aq_d_cie, aq_pw_cie, _ = _norm_stats(gs, aqp5, cie_cols) if g != "AQP5" else (0.0, 1.0, 1.0)
        dc_d_cie, dc_pw_cie, _ = _norm_stats(gs, dermal_comp, cie_cols)
        dilution_audit[g] = {
            "raw_log2fc_LI": round(float(gs[li_cols].mean() - gs[ctl_cols].mean()), 3),
            "raw_p_LI": float(pv_raw),
            "aqp5_normalized_delta_LI": aq_d_li,
            "aqp5_normalized_welch_p": aq_pw_li,
            "aqp5_normalized_mwu_p": aq_pm_li,
            "col1a1_normalized_delta_LI": c1_d_li,
            "col1a1_normalized_welch_p": c1_pw_li,
            "col1a2_normalized_delta_LI": c2_d_li,
            "col1a2_normalized_welch_p": c2_pw_li,
            "dermal3_normalized_delta_LI": dc_d_li,
            "dermal3_normalized_welch_p": dc_pw_li,
            "dermal3_normalized_mwu_p": dc_pm_li,
            "aqp5_normalized_delta_NS": aq_d_ns,
            "aqp5_normalized_welch_p_NS": aq_pw_ns,
            "dermal3_normalized_delta_NS": dc_d_ns,
            "dermal3_normalized_welch_p_NS": dc_pw_ns,
            "aqp5_normalized_delta_EI": aq_d_ei,
            "aqp5_normalized_welch_p_EI": aq_pw_ei,
            "dermal3_normalized_delta_EI": dc_d_ei,
            "dermal3_normalized_welch_p_EI": dc_pw_ei,
            "aqp5_normalized_delta_CIE": aq_d_cie,
            "aqp5_normalized_welch_p_CIE": aq_pw_cie,
            "dermal3_normalized_delta_CIE": dc_d_cie,
            "dermal3_normalized_welch_p_CIE": dc_pw_cie,
        }

    # Explicit BH-FDR across dermal3 Welch p-values (7 non-AQP5 eccrine genes + all 14 audited genes)
    ecc7_genes = [g for g in ["CHRM3", "KRT77", "DCD", "SLC12A2", "PIP", "SCGB2A2", "CFTR"] if g in dilution_audit]
    fdr_ecc7 = bh_fdr([dilution_audit[g]["dermal3_normalized_welch_p"] for g in ecc7_genes])
    fdr_ecc7_map = dict(zip(ecc7_genes, fdr_ecc7))
    all14_genes = list(dilution_audit.keys())
    fdr_all14 = bh_fdr([dilution_audit[g]["dermal3_normalized_welch_p"] for g in all14_genes])
    fdr_all14_map = dict(zip(all14_genes, fdr_all14))
    for g in dilution_audit:
        dilution_audit[g]["dermal3_normalized_fdr_7eccrine"] = float(fdr_ecc7_map[g]) if g in fdr_ecc7_map else None
        dilution_audit[g]["dermal3_normalized_fdr_all14"] = float(fdr_all14_map[g])

    # Cross-cohort orthogonality vs Paper #2 processed tables (GSE305684 Within-Dark, GSE193125 AIGA, CSU meta)
    orthogonality = {}
    p2_dir = ROOT.parent / "08-cholu-mechanistic-atlas" / "data" / "processed"
    if (p2_dir / "gse305684_eccrine_subtype_stratified_de.csv").exists():
        dark = pd.read_csv(p2_dir / "gse305684_eccrine_subtype_stratified_de.csv")
        dark_only = dark[dark["subtype"] == "Dark_Secretory"].set_index("gene")
        shared = sorted(set(dark_only.index) & set(de_idx.index))
        rho, pv = stats.spearmanr(dark_only.loc[shared, "delta_log_pool"], de_idx.loc[shared, "log2fc_LI"])
        orthogonality["LI_vs_GSE305684_WithinDark"] = {"n_genes": len(shared), "spearman_rho": round(float(rho), 4), "p": float(pv)}
    if (p2_dir / "gse193125_anhidrotic_sweat_gland_de.csv").exists():
        g193 = pd.read_csv(p2_dir / "gse193125_anhidrotic_sweat_gland_de.csv").dropna(subset=["log2fc_anhid_vs_hid"]).drop_duplicates("gene").set_index("gene")
        shared = sorted(set(g193.index) & set(de_idx.index))
        rho, pv = stats.spearmanr(g193.loc[shared, "log2fc_anhid_vs_hid"], de_idx.loc[shared, "log2fc_LI"])
        orthogonality["LI_vs_GSE193125_AIGA"] = {"n_genes": len(shared), "spearman_rho": round(float(rho), 4), "p": float(pv)}
    if (p2_dir / "csu_meta_lesional_de.csv").exists():
        csu = pd.read_csv(p2_dir / "csu_meta_lesional_de.csv").dropna(subset=["csu_mean_lfc_ls_vs_ns"]).drop_duplicates("gene").set_index("gene")
        shared = sorted(set(csu.index) & set(de_idx.index))
        rho, pv = stats.spearmanr(csu.loc[shared, "csu_mean_lfc_ls_vs_ns"], de_idx.loc[shared, "log2fc_LI"])
        orthogonality["LI_vs_CSU_Meta"] = {"n_genes": len(shared), "spearman_rho": round(float(rho), 4), "p": float(pv)}

    summary = {
        "n_samples_total": int(len(meta)),
        "subtype_counts": meta["subtype"].value_counts().to_dict(),
        "n_genes": int(len(de_all)),
        "li_sig_up_fdr05_lfc1": int(((de_all["fdr_LI"] < 0.05) & (de_all["log2fc_LI"] > 1.0)).sum()),
        "li_sig_down_fdr05_lfc1": int(((de_all["fdr_LI"] < 0.05) & (de_all["log2fc_LI"] < -1.0)).sum()),
        "aqp5_dilution_controlled_audit": dilution_audit,
        "cross_disease_orthogonality": orthogonality,
    }
    return de_all, panel_df, summary


def analyze_gse305684_eccrine_duct_and_gse130973_senders() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any]]:
    """
    1. Audit Eccrine Duct (KRT77+) pre vs post inside GSE305684 (testing whether AIGA has ductal hyperkeratosis
       or purely deep secretory ER collapse).
    2. Extract exact sender expression profiles from GSE305684 (Anhidrotic vs Hidrotic Secretory & Duct)
       and GSE130973 (Human Skin: Dermal Mast Cell, Eccrine Secretory, Eccrine Duct, Keratinocyte, Endothelial, Fibroblast).
    """
    print("[2/4] Auditing GSE305684 Eccrine Duct (AIGA pre vs post) & GSE130973 dermal mast/eccrine senders...", flush=True)
    # Load GSE305684
    g305_dir = CACHE_CHOLU / "GSE305684"
    sample_specs = [
        ("GSM9181770_1_AIGA_pre_", "AIGA1", "pre"),
        ("GSM9181771_2_AIGA1_post_", "AIGA1", "post"),
        ("GSM9181772_3_AIGA2_pre_", "AIGA2", "pre"),
        ("GSM9181773_4_AIGA2_post_", "AIGA2", "post"),
    ]
    duct_dfs = []
    sec_pre_list = []
    sec_post_list = []
    duct_counts = {}

    panel_genes = [
        "KRT77", "KRT19", "CFTR", "CLDN3", "OCLN", "AQP3", "AQP5", "CHRM3", "SLC12A2", "DCD", "PIP", "SCGB2A2", "MUCL1",
        "HSPB1", "HSPA1A", "HSPA1B", "DNAJB1", "HSPA6", "SAA1", "XBP1", "HSPA5", "DDIT3",
        "SPRR2A", "SPRR1B", "TGM1", "IVL", "FLG", "KRT6A", "KRT16", "S100A8", "S100A9",
        "SPINK5", "KLK5", "KLK6", "KLK7", "KLK8", "KLK13", "KLK14",
        "IL33", "TSLP", "NGF", "BDNF", "NTF3", "KITLG", "OSM", "IL31", "CXCL12", "CCL2", "CCL20", "EDN1", "PTGS2", "PTGES", "PTGES2", "PTGES3", "HPGDS",
        "TPSAB1", "TPSB2", "CMA1", "HDC", "ALOX5", "LTC4S", "CPA3", "KIT", "FCER1A", "MRGPRX2",
        "CALCRL", "RAMP1", "TACR1", "VIPR1", "VIPR2", "ADCYAP1R1", "SSTR1", "SSTR2", "F2RL1", "IL1RL1", "CXCR4", "CD74", "MIF",
        "ACHE", "BCHE", "CHAT", "SLC18A3", "TAC1", "CALCA", "VIP", "ADCYAP1", "SST", "VEGFA", "TGFB1", "IGF1", "BMP4", "NPY",
        "KRT14", "KRT10", "KRT1", "PECAM1", "VWF", "CLDN5", "CDH5", "COL1A1", "DCN",
    ]
    panel_genes = list(dict.fromkeys(panel_genes))

    for pref, pat, cond in sample_specs:
        mat, gnames, bcs = load_10x_mtx_prefix(g305_dir, pref)
        # QC identical to Paper #2
        umis = np.asarray(mat.sum(axis=0)).ravel()
        ng = np.asarray((mat > 0).sum(axis=0)).ravel()
        mt_mask = np.array([g.startswith("MT-") for g in gnames])
        mt_frac = np.asarray(mat[mt_mask, :].sum(axis=0)).ravel() / np.maximum(umis, 1)
        keep = (umis >= 500) & (ng >= 250) & (mt_frac < 0.25)
        mat = mat[:, keep].tocsr()
        umis_k = umis[keep]

        gmap = {}
        for idx, gn in enumerate(gnames):
            if gn not in gmap:
                gmap[gn] = idx

        def get_log1p_vec(g: str) -> np.ndarray:
            if g not in gmap:
                return np.zeros(mat.shape[1], dtype=np.float32)
            row = mat[gmap[g], :].toarray().ravel()
            return np.log1p(row * (1e4 / np.maximum(umis_k, 1.0))).astype(np.float32)

        sec_score = (get_log1p_vec("DCD") + get_log1p_vec("PIP") + get_log1p_vec("SCGB2A2") + get_log1p_vec("MUCL1") + get_log1p_vec("AQP5")) / 5.0
        duct_score = (get_log1p_vec("KRT77") + get_log1p_vec("KRT19") + get_log1p_vec("CFTR")) / 3.0
        krt77 = get_log1p_vec("KRT77")
        is_sec = sec_score > 1.2
        is_duct = (krt77 > 0.5) & (~is_sec) & (duct_score > 0.6)
        duct_counts[f"{pat}_{cond}"] = {"n_qc": int(mat.shape[1]), "n_secretory": int(is_sec.sum()), "n_duct": int(is_duct.sum())}

        if is_duct.sum() > 0:
            sub = {g: get_log1p_vec(g)[is_duct] for g in panel_genes}
            sub_df = pd.DataFrame(sub)
            sub_df["patient"] = pat
            sub_df["condition"] = cond
            duct_dfs.append(sub_df)
        if is_sec.sum() > 0:
            sub_s = pd.DataFrame({g: get_log1p_vec(g)[is_sec] for g in panel_genes})
            sub_s["patient"] = pat
            sub_s["condition"] = cond
            if cond == "pre":
                sec_pre_list.append(sub_s)
            else:
                sec_post_list.append(sub_s)

    duct_all = pd.concat(duct_dfs, ignore_index=True)
    sec_pre_df = pd.concat(sec_pre_list, ignore_index=True)
    sec_post_df = pd.concat(sec_post_list, ignore_index=True)

    duct_de_rows = []
    d_pre = duct_all[duct_all["condition"] == "pre"]
    d_post = duct_all[duct_all["condition"] == "post"]
    for g in panel_genes:
        x1 = d_pre[g].values
        x0 = d_post[g].values
        if x1.mean() < 0.01 and x0.mean() < 0.01:
            continue
        _, pv = stats.mannwhitneyu(x1, x0, alternative="two-sided")
        p1_pre = d_pre[d_pre["patient"] == "AIGA1"][g].values
        p1_post = d_post[d_post["patient"] == "AIGA1"][g].values
        p2_pre = d_pre[d_pre["patient"] == "AIGA2"][g].values
        p2_post = d_post[d_post["patient"] == "AIGA2"][g].values
        d1 = float(p1_pre.mean() - p1_post.mean()) if len(p1_pre) and len(p1_post) else np.nan
        d2 = float(p2_pre.mean() - p2_post.mean()) if len(p2_pre) and len(p2_post) else np.nan
        duct_de_rows.append({
            "gene": g,
            "n_duct_pre": int(len(x1)),
            "n_duct_post": int(len(x0)),
            "mean_duct_pre": round(float(x1.mean()), 4),
            "mean_duct_post": round(float(x0.mean()), 4),
            "pct_duct_pre": round(float((x1 > 0).mean()), 4),
            "pct_duct_post": round(float((x0 > 0).mean()), 4),
            "delta_log_duct": round(float(x1.mean() - x0.mean()), 4),
            "delta_AIGA1": round(d1, 4) if np.isfinite(d1) else None,
            "delta_AIGA2": round(d2, 4) if np.isfinite(d2) else None,
            "concordant_patients": bool(np.isfinite(d1) and np.isfinite(d2) and (d1 * d2 > 0)),
            "p_mwu": float(pv),
        })
    duct_de_df = pd.DataFrame(duct_de_rows)
    duct_de_df["fdr_mwu"] = bh_fdr(duct_de_df["p_mwu"].values)

    # Load GSE130973 full-thickness human skin (single filtered matrix)
    g130_dir = CACHE_CHOLU / "GSE130973"
    mat = sp_io.mmread(g130_dir / "GSE130973_matrix_filtered.mtx.gz").tocsc()
    genes130 = pd.read_csv(g130_dir / "GSE130973_genes_filtered.tsv.gz", sep="\t", header=None)
    gnames = genes130[1].astype(str).values if genes130.shape[1] >= 2 else genes130[0].astype(str).values
    skin_buckets: dict[str, list[pd.DataFrame]] = {
        "Skin_Dermal_Mast": [],
        "Skin_Eccrine_Secretory": [],
        "Skin_Eccrine_Duct": [],
        "Skin_Keratinocyte": [],
        "Skin_Endothelial": [],
        "Skin_Fibroblast": [],
    }
    umis = np.asarray(mat.sum(axis=0)).ravel()
    ng = np.asarray((mat > 0).sum(axis=0)).ravel()
    mt_mask = np.array([g.startswith("MT-") for g in gnames])
    mt_frac = np.asarray(mat[mt_mask, :].sum(axis=0)).ravel() / np.maximum(umis, 1)
    keep = (umis >= 500) & (ng >= 250) & (mt_frac < 0.25)
    mat = mat[:, keep].tocsr()
    umis_k = umis[keep]
    gmap = {}
    for idx, gn in enumerate(gnames):
        if gn not in gmap:
            gmap[gn] = idx

    def gv(g: str) -> np.ndarray:
        if g not in gmap:
            return np.zeros(mat.shape[1], dtype=np.float32)
        row = mat[gmap[g], :].toarray().ravel()
        return np.log1p(row * (1e4 / np.maximum(umis_k, 1.0))).astype(np.float32)

    mast = (gv("TPSAB1") > 2.0) & ((gv("KIT") > 0.5) | (gv("CPA3") > 1.0))
    ecc_sec = ((gv("DCD") + gv("PIP") + gv("SCGB2A2") + gv("MUCL1")) / 4.0 > 1.2) & (~mast)
    ecc_duct = (gv("KRT77") > 0.8) & (~ecc_sec) & (~mast)
    kerat = ((gv("KRT14") > 1.5) | (gv("KRT10") > 1.5) | (gv("KRT1") > 1.5)) & (~ecc_sec) & (~ecc_duct) & (~mast)
    # Note: PECAM1 is absent from GSE130973 filtered gene symbols; use canonical endothelial markers CLDN5 + VWF/CDH5
    endo = ((gv("CLDN5") > 1.0) & ((gv("VWF") > 0.5) | (gv("CDH5") > 0.5))) & (~mast) & (~ecc_sec)
    fib = ((gv("COL1A1") > 2.0) & (gv("DCN") > 1.5)) & (~mast) & (~ecc_sec) & (~endo) & (~kerat)

    # Audit epidermal keratinocyte vs eccrine secretory raw AQP5 UMIs (explaining bulk AQP5 confounding!)
    aqp5_raw = mat[gmap["AQP5"], :].toarray().ravel() if "AQP5" in gmap else np.zeros(mat.shape[1], dtype=np.float32)
    aqp5_kerat_umis = int(aqp5_raw[kerat].sum())
    aqp5_ecc_umis = int(aqp5_raw[ecc_sec].sum())

    # Audit obligate CGRP heterodimer (CALCRL + RAMP1) co-expression in Dermal Mast vs Vascular Endothelium
    calcrl_v = gv("CALCRL")
    ramp1_v = gv("RAMP1")
    mast_calcrl_ramp1 = int(((calcrl_v[mast] > 0) & (ramp1_v[mast] > 0)).sum())
    endo_calcrl_ramp1 = int(((calcrl_v[endo] > 0) & (ramp1_v[endo] > 0)).sum())

    masks = {
        "Skin_Dermal_Mast": mast,
        "Skin_Eccrine_Secretory": ecc_sec,
        "Skin_Eccrine_Duct": ecc_duct,
        "Skin_Keratinocyte": kerat,
        "Skin_Endothelial": endo,
        "Skin_Fibroblast": fib,
    }
    for cname, m in masks.items():
        if m.sum() > 0:
            df_c = pd.DataFrame({g: gv(g)[m] for g in panel_genes})
            # Explicit obligate heterodimer expression per cell: sqrt(CALCRL * RAMP1)
            df_c["CALCRL_RAMP1"] = np.sqrt(df_c["CALCRL"].values * df_c["RAMP1"].values)
            skin_buckets[cname].append(df_c)

    skin_profiles = {k: pd.concat(v, ignore_index=True) for k, v in skin_buckets.items() if v}
    for key, src_df in [
        ("AIGA_Anhidrotic_Secretory", sec_pre_df),
        ("AIGA_Hidrotic_Secretory", sec_post_df),
        ("AIGA_Anhidrotic_Duct", d_pre),
        ("AIGA_Hidrotic_Duct", d_post),
    ]:
        tmp = src_df[panel_genes].copy()
        tmp["CALCRL_RAMP1"] = np.sqrt(tmp["CALCRL"].values * tmp["RAMP1"].values)
        skin_profiles[key] = tmp

    meta_out = {
        "gse305684_counts": duct_counts,
        "gse305684_duct_total_pre": int(len(d_pre)),
        "gse305684_duct_total_post": int(len(d_post)),
        "gse130973_cell_counts": {k: int(len(v)) for k, v in skin_profiles.items() if k.startswith("Skin_")},
        "gse130973_aqp5_epidermal_confounding": {
            "keratinocyte_n_cells": int(kerat.sum()),
            "keratinocyte_total_aqp5_umis": aqp5_kerat_umis,
            "eccrine_secretory_n_cells": int(ecc_sec.sum()),
            "eccrine_secretory_total_aqp5_umis": aqp5_ecc_umis,
            "keratinocyte_to_eccrine_aqp5_umi_ratio": round(aqp5_kerat_umis / max(aqp5_ecc_umis, 1), 2),
        },
        "gse130973_cgrp_heterodimer_audit": {
            "mast_n_cells": int(mast.sum()),
            "mast_calcrl_only_n": int((calcrl_v[mast] > 0).sum()),
            "mast_ramp1_only_n": int((ramp1_v[mast] > 0).sum()),
            "mast_calcrl_and_ramp1_n": mast_calcrl_ramp1,
            "endothelial_n_cells": int(endo.sum()),
            "endothelial_calcrl_only_n": int((calcrl_v[endo] > 0).sum()),
            "endothelial_ramp1_only_n": int((ramp1_v[endo] > 0).sum()),
            "endothelial_calcrl_and_ramp1_n": endo_calcrl_ramp1,
            "endothelial_il33_n": int((gv("IL33")[endo] > 0).sum()),
        },
    }
    return duct_de_df, skin_profiles, meta_out


def analyze_human_drg_and_tricellular_interactome(
    skin_profiles: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    print("[3/4] Analyzing Human DRG Single-Soma (GSE249746) + Independent Replication (GSE168243)...", flush=True)
    # Primary: GSE249746 (Yu et al., Nature Neuroscience 2024; 1,136 raw -> 1,061 QC-passing human DRG neurons)
    cnt_p = ensure_download(
        CACHE_NEW / "GSE249746_Expression_matrix_raw_counts.csv.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE249nnn/GSE249746/suppl/GSE249746_Expression_matrix_raw_counts.csv.gz",
    )
    meta_p = ensure_download(
        CACHE_NEW / "GSE249746_series_matrix.txt.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE249nnn/GSE249746/matrix/GSE249746_series_matrix.txt.gz",
    )
    meta249 = parse_series_matrix(meta_p)
    meta249 = meta249.set_index("title")
    raw249 = pd.read_csv(cnt_p, index_col=0)
    shared_cells = [c for c in raw249.columns if c in meta249.index]
    meta249 = meta249.loc[shared_cells]
    raw249 = raw249[shared_cells]

    # Exclude Glia.cont and unlabeled cells strictly per author cell_identity annotation
    valid_mask = (~meta249["cell identity"].isin(["Glia.cont", "", "NA"])) & (meta249["cell identity"].notna())
    meta249 = meta249[valid_mask].copy()
    raw249 = raw249.loc[:, valid_mask]
    meta249["soma_size_um"] = pd.to_numeric(meta249["dissected soma size"], errors="coerce")

    # Normalize to log1p(CP10K) (and also compute TPM-like log1p(CPM/100))
    lib = raw249.values.sum(axis=0, keepdims=True).astype(np.float64)
    lib[lib == 0] = 1.0
    log249 = pd.DataFrame(
        np.log1p(raw249.values * (1e4 / lib)).astype(np.float32),
        index=raw249.index.astype(str),
        columns=raw249.columns,
    )

    drg_panel = [
        # Cholinergic receptors (direct ACh sensing!)
        "CHRNA7", "CHRNA3", "CHRNA4", "CHRNA5", "CHRNA6", "CHRNB2", "CHRNB4", "CHRM2", "CHRM3",
        # Histaminergic & Mast-cell receptors
        "HRH1", "HRH2", "HRH3", "HRH4", "F2RL1", "IL1RL1", "IL31RA", "OSMR", "IL4R", "IL13RA1", "JAK1",
        "NTRK1", "NTRK2", "NTRK3", "KIT", "CYSLTR1", "CYSLTR2", "PTGDR", "PTGDR2", "PTGER1", "PTGER2", "PTGER3", "PTGER4",
        # Non-histaminergic pruriceptors & thermal/stinging channels
        "MRGPRX1", "MRGPRD", "MRGPRX3", "MRGPRX4", "TRPV1", "TRPA1", "TRPM8", "TRPM3", "TRPC3",
        "SCN9A", "SCN10A", "SCN11A", "CACNA2D1", "CACNA2D2", "P2RX3", "ASIC1", "ASIC3", "PIEZO2",
        "KCNQ2", "KCNQ3", "OPRM1", "OPRK1", "EDNRA", "EDNRB", "CXCR4", "CD74", "FPR1", "TLR2", "GFRA3",
        # Retrograde neuropeptides (DRG -> Dermal Mast Cell MRGPRX2 / vasculature!)
        "TAC1", "CALCA", "CALCB", "VIP", "ADCYAP1", "SST", "NPPB", "NPY",
        # Lineage anchors
        "NEFH", "PVALB", "SNAP25", "ATF3",
    ]
    drg_panel = [g for g in dict.fromkeys(drg_panel) if g in log249.index]

    # Functional supergroups for Axis B stinging/pruritus vs negative mechanoreceptor control
    pruri_noci_subtypes = ["hPEP.SST", "hNP2", "hNP1", "hPEP.TRPV1/A1.1", "hPEP.TRPV1/A1.2", "hPEP.CHRNA7", "hPEP.KIT"]
    neg_ctrl_subtypes = ["hAb.LTMR", "hPropr"]
    all_subtypes = sorted(meta249["cell identity"].unique())

    sub_rows = []
    for st in all_subtypes:
        cells = meta249.index[meta249["cell identity"] == st]
        soma_med = float(meta249.loc[cells, "soma_size_um"].median())
        n_donors = int(meta249.loc[cells, "donor id"].nunique())
        for g in drg_panel:
            vals = log249.loc[g, cells].values
            sub_rows.append({
                "subtype": st,
                "n_cells": int(len(cells)),
                "n_donors": n_donors,
                "median_soma_um": round(soma_med, 2) if np.isfinite(soma_med) else None,
                "gene": g,
                "mean_log_cp10k": round(float(vals.mean()), 4),
                "pct_expressed": round(float((vals > 0).mean()), 4),
                "is_pruri_noci": st in pruri_noci_subtypes,
                "is_neg_ctrl_ltmr": st in neg_ctrl_subtypes,
            })
    drg249_df = pd.DataFrame(sub_rows)

    # Subtype specificity vs Negative Control (hAb.LTMR + hPropr) + soma-size correlation
    pn_cells = meta249.index[meta249["cell identity"].isin(pruri_noci_subtypes)]
    nc_cells = meta249.index[meta249["cell identity"].isin(neg_ctrl_subtypes)]
    soma_valid = meta249["soma_size_um"].notna()
    soma_vals = meta249.loc[soma_valid, "soma_size_um"].values

    spec_rows = []
    for g in drg_panel:
        x_pn = log249.loc[g, pn_cells].values
        x_nc = log249.loc[g, nc_cells].values
        _, pv = stats.mannwhitneyu(x_pn, x_nc, alternative="two-sided")
        # Donor concordance across N2, N3, N4
        d_deltas = []
        for dn in ["N2", "N3", "N4"]:
            c_pn_d = meta249.index[(meta249["donor id"] == dn) & (meta249["cell identity"].isin(pruri_noci_subtypes))]
            c_nc_d = meta249.index[(meta249["donor id"] == dn) & (meta249["cell identity"].isin(neg_ctrl_subtypes))]
            if len(c_pn_d) >= 5 and len(c_nc_d) >= 5:
                d_deltas.append(float(log249.loc[g, c_pn_d].mean() - log249.loc[g, c_nc_d].mean()))
        rho_soma, p_soma = stats.spearmanr(log249.loc[g, soma_valid].values, soma_vals)
        # Top expressing subtype
        st_means = {st: float(log249.loc[g, meta249.index[meta249["cell identity"] == st]].mean()) for st in all_subtypes}
        top_st = max(st_means, key=st_means.get)
        spec_rows.append({
            "gene": g,
            "mean_pruri_noci": round(float(x_pn.mean()), 4),
            "pct_pruri_noci": round(float((x_pn > 0).mean()), 4),
            "mean_neg_ctrl_ltmr": round(float(x_nc.mean()), 4),
            "pct_neg_ctrl_ltmr": round(float((x_nc > 0).mean()), 4),
            "delta_pn_vs_ltmr": round(float(x_pn.mean() - x_nc.mean()), 4),
            "all_3_donors_same_sign": bool(len(d_deltas) == 3 and (all(d > 0 for d in d_deltas) or all(d < 0 for d in d_deltas))),
            "p_mwu": float(pv),
            "soma_size_spearman_rho": round(float(rho_soma), 4) if np.isfinite(rho_soma) else None,
            "top_subtype": top_st,
            "top_subtype_mean": round(st_means[top_st], 4),
        })
    spec_df = pd.DataFrame(spec_rows)
    spec_df["fdr_mwu"] = bh_fdr(spec_df["p_mwu"].values)

    # Independent Replication: GSE168243 (Nguyen et al., eLife 2021; 6 human DRG 10x snRNA-seq preps, 5 donors)
    g168_dir = CACHE_NEW / "GSE168243"
    if not any(g168_dir.glob("*.csv.gz")):
        tar_p = ensure_download(
            CACHE_NEW / "GSE168243_RAW.tar",
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE168nnn/GSE168243/suppl/GSE168243_RAW.tar",
        )
        g168_dir.mkdir(exist_ok=True)
        with tarfile.open(tar_p) as tf:
            tf.extractall(g168_dir)

    g168_dfs = []
    for p in sorted(g168_dir.glob("*.csv.gz")):
        df_p = pd.read_csv(p, index_col=0)
        # Keep genes in drg_panel + total library size
        lib_p = df_p.values.sum(axis=0).astype(np.float64)
        ng_p = (df_p.values > 0).sum(axis=0)
        keep_p = (lib_p >= 500) & (ng_p >= 300)
        df_p = df_p.loc[:, keep_p]
        lib_p = lib_p[keep_p]
        sub_genes = [g for g in drg_panel if g in df_p.index]
        mat_sub = np.log1p(df_p.loc[sub_genes].values * (1e4 / np.maximum(lib_p[None, :], 1.0))).astype(np.float32)
        tdf = pd.DataFrame(mat_sub.T, columns=sub_genes, index=df_p.columns)
        tdf["prep"] = p.name.split("_")[0]
        g168_dfs.append(tdf)
    g168_all = pd.concat(g168_dfs, ignore_index=True).fillna(0.0)

    # Classify GSE168243 nuclei into Pruriceptor/Nociceptor vs LTMR/Proprioceptor negative control
    def col(df_: pd.DataFrame, g: str) -> np.ndarray:
        return df_[g].values if g in df_.columns else np.zeros(len(df_), dtype=np.float32)

    gating_markers_168 = {
        "MRGPRX1", "MRGPRD", "SST", "OSMR", "IL31RA",
        "TRPV1", "TRPA1", "CHRNA7", "SCN10A",
        "NEFH", "PVALB", "NTRK3",
    }
    is_np_pruri_168 = (col(g168_all, "MRGPRX1") > 0) | (col(g168_all, "MRGPRD") > 0) | ((col(g168_all, "SST") > 0.5) & (col(g168_all, "OSMR") > 0)) | (col(g168_all, "IL31RA") > 0)
    is_pep_noci_168 = ((col(g168_all, "TRPV1") > 0.5) | (col(g168_all, "TRPA1") > 0.5) | (col(g168_all, "CHRNA7") > 0.5) | (col(g168_all, "SCN10A") > 0.8)) & (~is_np_pruri_168)
    is_ltmr_168 = ((col(g168_all, "NEFH") > 1.0) | (col(g168_all, "PVALB") > 0.5) | (col(g168_all, "NTRK3") > 0.8)) & (~is_np_pruri_168) & (~is_pep_noci_168)
    is_pn_168 = is_np_pruri_168 | is_pep_noci_168

    rep_rows = []
    for g in drg_panel:
        if g not in g168_all.columns:
            continue
        x_pn = g168_all.loc[is_pn_168, g].values
        x_nc = g168_all.loc[is_ltmr_168, g].values
        _, pv = stats.mannwhitneyu(x_pn, x_nc, alternative="two-sided") if len(x_pn) > 5 and len(x_nc) > 5 else (0, np.nan)
        row249 = spec_df[spec_df["gene"] == g].iloc[0]
        rep_rows.append({
            "gene": g,
            "is_gating_marker": bool(g in gating_markers_168),
            "gse249746_mean_pn": float(row249["mean_pruri_noci"]),
            "gse249746_delta_pn_vs_ltmr": float(row249["delta_pn_vs_ltmr"]),
            "gse249746_fdr": float(row249["fdr_mwu"]),
            "gse168243_mean_pn": round(float(x_pn.mean()), 4),
            "gse168243_pct_pn": round(float((x_pn > 0).mean()), 4),
            "gse168243_mean_ltmr": round(float(x_nc.mean()), 4),
            "gse168243_delta_pn_vs_ltmr": round(float(x_pn.mean() - x_nc.mean()), 4),
            "gse168243_p_mwu": float(pv),
            "replicated_direction": bool((row249["delta_pn_vs_ltmr"] * (x_pn.mean() - x_nc.mean())) > 0),
        })
    rep_df = pd.DataFrame(rep_rows)
    rep_df["gse168243_fdr"] = bh_fdr(rep_df["gse168243_p_mwu"].values)

    # Primary unbiased replication: HELD-OUT non-gating genes (eliminating 12-marker circularity!)
    ho_df = rep_df[~rep_df["is_gating_marker"]].copy()
    rho_mean_ho, p_mean_ho = stats.spearmanr(ho_df["gse249746_mean_pn"], ho_df["gse168243_mean_pn"])
    rho_delta_ho, p_delta_ho = stats.spearmanr(ho_df["gse249746_delta_pn_vs_ltmr"], ho_df["gse168243_delta_pn_vs_ltmr"])
    # Secondary full-panel reference (all genes including 12 gating markers, disclosed transparently)
    rho_mean_drg, p_mean_drg = stats.spearmanr(rep_df["gse249746_mean_pn"], rep_df["gse168243_mean_pn"])
    rho_delta_drg, p_delta_drg = stats.spearmanr(rep_df["gse249746_delta_pn_vs_ltmr"], rep_df["gse168243_delta_pn_vs_ltmr"])

    # ------------------------------------------------------------------
    # Tri-Cellular (+ Vascular Endothelial) Interactome
    # ------------------------------------------------------------------
    print("[4/4] Computing Human Tri-Cellular Interactome (max-over-7-subtypes 1,000-perm vs LTMR)...", flush=True)
    # Curated, biochemically verified ligand-receptor edges across all 3 arms:
    # (arm, skin_pop, ligand, receptor, is_enzyme_proxy, biological_role)
    # Fixes from Reviewer #2A/2B:
    #  - Replaced invalid HPGDS->PTGER3 with authentic HPGDS->PTGDR/PTGDR2 (PGD2) and PTGES3->PTGER3 (PGE2)
    #  - Removed chymotryptic KLK7->F2RL1 (KLK7 does not canonically cleave tryptic Arg36|Ser37 on PAR2; keep tryptic KLK5/KLK14/TPSAB1/TPSB2)
    #  - Enforced obligate heterodimer CALCRL_RAMP1 for CGRP retrograde signaling on both Mast (0/10) and Endothelium (675 cells)
    edges = [
        # Arm 1: Eccrine / Keratinocyte / Vascular Endothelium / Fibroblast -> Human DRG
        ("Eccrine_to_DRG", "AIGA_Anhidrotic_Secretory", "SAA1", "TLR2", False, "Proteotoxic SAA1 alarmin -> neuronal TLR2"),
        ("Eccrine_to_DRG", "AIGA_Anhidrotic_Secretory", "IL33", "IL1RL1", False, "Eccrine/niche IL-33 alarmin -> DRG ST2"),
        ("Eccrine_to_DRG", "AIGA_Anhidrotic_Secretory", "NGF", "NTRK1", False, "Eccrine NGF -> peptidergic nociceptor TrkA"),
        ("Eccrine_to_DRG", "AIGA_Anhidrotic_Secretory", "KITLG", "KIT", False, "Eccrine/stromal SCF -> hPEP.KIT sensory neurons"),
        ("Eccrine_to_DRG", "AIGA_Anhidrotic_Secretory", "MIF", "CD74", False, "Eccrine MIF -> DRG CD74 (low-specificity ubiquitous)"),
        ("Eccrine_to_DRG", "AIGA_Anhidrotic_Secretory", "CXCL12", "CXCR4", False, "Peri-eccrine CXCL12 -> DRG CXCR4"),
        ("Eccrine_to_DRG", "AIGA_Anhidrotic_Secretory", "EDN1", "EDNRA", False, "Peri-eccrine Endothelin-1 -> DRG EDNRA (itch/pain)"),
        ("Eccrine_to_DRG", "AIGA_Anhidrotic_Secretory", "EDN1", "EDNRB", False, "Peri-eccrine Endothelin-1 -> DRG EDNRB"),
        ("Eccrine_to_DRG", "Skin_Eccrine_Duct", "KLK5", "F2RL1", False, "Acrosyringeal tryptic KLK5 protease -> DRG PAR2"),
        ("Eccrine_to_DRG", "Skin_Keratinocyte", "KLK5", "F2RL1", False, "Epidermal tryptic KLK5 protease -> DRG PAR2"),
        ("Eccrine_to_DRG", "Skin_Keratinocyte", "KLK14", "F2RL1", False, "Epidermal tryptic KLK14 protease -> DRG PAR2"),
        ("Eccrine_to_DRG", "Skin_Keratinocyte", "IL33", "IL1RL1", False, "Epidermal IL-33 -> DRG ST2"),
        ("Eccrine_to_DRG", "Skin_Endothelial", "IL33", "IL1RL1", False, "Dermal vascular endothelial IL-33 -> DRG ST2"),
        ("Eccrine_to_DRG", "Skin_Fibroblast", "NGF", "NTRK1", False, "Dermal fibroblast NGF -> DRG TrkA"),
        ("Eccrine_to_DRG", "Skin_Fibroblast", "KITLG", "KIT", False, "Dermal fibroblast SCF -> hPEP.KIT"),
        # Arm 2: Dermal Mast Cell -> Human DRG (Histaminergic vs Non-Histaminergic; enzyme proxies flagged!)
        ("Mast_to_DRG_Histaminergic", "Skin_Dermal_Mast", "HDC", "HRH1", True, "Mast histamine proxy (HDC) -> DRG H1R (H1-sensitive)"),
        ("Mast_to_DRG_NonHist", "Skin_Dermal_Mast", "TPSAB1", "F2RL1", False, "Mast beta-tryptase -> DRG PAR2 (H1-refractory sting/itch)"),
        ("Mast_to_DRG_NonHist", "Skin_Dermal_Mast", "TPSB2", "F2RL1", False, "Mast tryptase-B2 -> DRG PAR2 (H1-refractory)"),
        ("Mast_to_DRG_NonHist", "Skin_Dermal_Mast", "HPGDS", "PTGDR", True, "Mast PGD2 proxy (HPGDS) -> DRG DP1 (PTGDR)"),
        ("Mast_to_DRG_NonHist", "Skin_Dermal_Mast", "HPGDS", "PTGDR2", True, "Mast PGD2 proxy (HPGDS) -> DRG CRTH2 (PTGDR2)"),
        ("Mast_to_DRG_NonHist", "Skin_Dermal_Mast", "PTGES3", "PTGER3", True, "Mast PGE2 proxy (PTGES3) -> DRG EP3 (PTGER3)"),
        ("Mast_to_DRG_NonHist", "Skin_Dermal_Mast", "PTGS2", "PTGER4", True, "Mast COX-2/PGE2 proxy (PTGS2) -> DRG EP4 sensitization"),
        ("Mast_to_DRG_NonHist", "Skin_Dermal_Mast", "LTC4S", "CYSLTR2", True, "Mast leukotriene C4 proxy (LTC4S) -> DRG CysLT2R itch"),
        ("Mast_to_DRG_NonHist", "Skin_Dermal_Mast", "OSM", "OSMR", False, "Mast Oncostatin M -> DRG OSMR (hPEP.SST/hNP2)"),
        ("Mast_to_DRG_NonHist", "Skin_Dermal_Mast", "NGF", "NTRK1", False, "Mast NGF -> DRG TrkA thermal sensitization"),
        ("Mast_to_DRG_NonHist", "Skin_Dermal_Mast", "MIF", "CD74", False, "Mast MIF -> DRG CD74 (low-specificity ubiquitous)"),
        # Arm 3: Retrograde Human DRG Neuropeptides -> Dermal Mast Cell & Vascular Endothelium
        ("DRG_to_Mast_Retrograde", "Skin_Dermal_Mast", "TAC1", "MRGPRX2", False, "DRG Substance P (TAC1) -> Mast MRGPRX2 (10x dropout)"),
        ("DRG_to_Mast_Retrograde", "Skin_Dermal_Mast", "VIP", "MRGPRX2", False, "DRG VIP -> Mast MRGPRX2 (10x dropout)"),
        ("DRG_to_Mast_Retrograde", "Skin_Dermal_Mast", "ADCYAP1", "MRGPRX2", False, "DRG PACAP (ADCYAP1) -> Mast MRGPRX2 (10x dropout)"),
        ("DRG_to_Mast_Retrograde", "Skin_Dermal_Mast", "CALCA", "CALCRL_RAMP1", False, "DRG CGRP-alpha -> Mast obligate CALCRL+RAMP1 (0/10)"),
        ("DRG_to_Mast_Retrograde", "Skin_Dermal_Mast", "CALCB", "CALCRL_RAMP1", False, "DRG CGRP-beta -> Mast obligate CALCRL+RAMP1 (0/10)"),
        ("DRG_to_Endo_Retrograde", "Skin_Endothelial", "CALCA", "CALCRL_RAMP1", False, "DRG CGRP-alpha -> Vascular endothelial CALCRL+RAMP1"),
        ("DRG_to_Endo_Retrograde", "Skin_Endothelial", "CALCB", "CALCRL_RAMP1", False, "DRG CGRP-beta -> Vascular endothelial CALCRL+RAMP1"),
        ("DRG_to_Mast_Retrograde", "Skin_Dermal_Mast", "TAC1", "TACR1", False, "DRG Substance P -> Mast NK1R"),
        ("DRG_to_Mast_Retrograde", "Skin_Dermal_Mast", "VIP", "VIPR2", False, "DRG VIP -> Mast VPAC2"),
    ]

    rng = np.random.default_rng(42)
    n_perm = 1000
    target_drg_subtypes = ["hPEP.SST", "hNP2", "hNP1", "hPEP.TRPV1/A1.1", "hPEP.TRPV1/A1.2", "hPEP.CHRNA7", "hPEP.KIT"]
    pool_subtypes = target_drg_subtypes + neg_ctrl_subtypes
    pool_cells = meta249.index[meta249["cell identity"].isin(pool_subtypes)].values
    pool_labels = meta249.loc[pool_cells, "cell identity"].values
    # Precompute subtype group sizes for exact max-over-7-subtypes permutation null!
    st_masks = [pool_labels == st for st in target_drg_subtypes]
    st_sizes = [int(m.sum()) for m in st_masks]
    neg_m = np.isin(pool_labels, neg_ctrl_subtypes)
    neg_size = int(neg_m.sum())
    n_pool_total = len(pool_cells)
    # Build contiguous slice offsets for fast vectorized max-over-7-subtypes permutation
    offsets = []
    cur = 0
    for sz in st_sizes:
        offsets.append((cur, cur + sz))
        cur += sz
    neg_slice = (cur, cur + neg_size)
    assert cur + neg_size == n_pool_total

    def max_subtype_perm_p(vals_pool: np.ndarray, obs_max_diff: float, active_score: float) -> float:
        """Family-wise max-over-7-subtypes permutation test vs LTMR/Propr negative control."""
        if active_score <= 0.0 or obs_max_diff <= 0.0:
            return 1.0
        ge = 0
        for _ in range(n_perm):
            perm = rng.permutation(vals_pool)
            neg_mu = perm[neg_slice[0]:neg_slice[1]].mean()
            max_d = max(perm[a:b].mean() - neg_mu for a, b in offsets)
            if max_d >= obs_max_diff:
                ge += 1
        return float((ge + 1.0) / (n_perm + 1.0))

    inter_rows = []
    for arm, skin_pop, lig, rec, is_enz, note in edges:
        if not arm.startswith("DRG_to_"):
            # Skin sender -> DRG receiver
            if skin_pop not in skin_profiles or lig not in skin_profiles[skin_pop].columns or rec not in log249.index:
                continue
            s_vals = skin_profiles[skin_pop][lig].values
            s_mean = float(s_vals.mean())
            s_pct = float((s_vals > 0).mean())
            r_pool = log249.loc[rec, pool_cells].values
            # Select best target DRG subtype by receptor mean (avoids zero-score tie-breaking bias!)
            best_st, best_score, best_r_mean, best_r_pct = None, -1.0, -1.0, 0.0
            for st, m_st in zip(target_drg_subtypes, st_masks):
                rm = float(r_pool[m_st].mean())
                rp = float((r_pool[m_st] > 0).mean())
                sc = math.sqrt(max(s_mean, 0.0) * max(rm, 0.0))
                if rm > best_r_mean:
                    best_st, best_score, best_r_mean, best_r_pct = st, sc, rm, rp
            neg_r_mean = float(r_pool[neg_m].mean())
            neg_score = math.sqrt(max(s_mean, 0.0) * max(neg_r_mean, 0.0))
            obs_diff = best_r_mean - neg_r_mean
            passed_prev = (s_pct >= 0.05) and (best_r_pct >= 0.10) and (best_score > 0.0)
            p_perm = max_subtype_perm_p(r_pool, obs_diff, best_score) if passed_prev else 1.0
            inter_rows.append({
                "arm": arm,
                "sender": skin_pop,
                "receiver": best_st,
                "ligand": lig,
                "receptor": rec,
                "is_enzyme_proxy": bool(is_enz),
                "sender_mean": round(s_mean, 4),
                "sender_pct": round(s_pct, 4),
                "receiver_mean": round(best_r_mean, 4),
                "receiver_pct": round(best_r_pct, 4),
                "interaction_score": round(best_score, 4),
                "neg_ctrl_ltmr_score": round(neg_score, 4),
                "specificity_ratio": round(best_score / max(neg_score, 1e-4), 3),
                "p_perm_vs_ltmr": float(p_perm),
                "passed_prevalence_guard": bool(passed_prev),
                "biological_role": note,
            })
        else:
            # Retrograde: DRG sender -> Skin receiver (Mast or Vascular Endothelium)
            if skin_pop not in skin_profiles or lig not in log249.index or rec not in skin_profiles[skin_pop].columns:
                continue
            r_vals = skin_profiles[skin_pop][rec].values
            r_mean = float(r_vals.mean())
            r_pct = float((r_vals > 0).mean())
            s_pool = log249.loc[lig, pool_cells].values
            best_st, best_score, best_s_mean, best_s_pct = None, -1.0, -1.0, 0.0
            for st, m_st in zip(target_drg_subtypes, st_masks):
                sm = float(s_pool[m_st].mean())
                sp = float((s_pool[m_st] > 0).mean())
                sc = math.sqrt(max(sm, 0.0) * max(r_mean, 0.0))
                if sm > best_s_mean:
                    best_st, best_score, best_s_mean, best_s_pct = st, sc, sm, sp
            neg_s_mean = float(s_pool[neg_m].mean())
            neg_score = math.sqrt(max(neg_s_mean, 0.0) * max(r_mean, 0.0))
            obs_diff = best_s_mean - neg_s_mean
            # For obligate heterodimer on large endothelial cluster (675 cells), require >=10 cells & >=1.5% co-expression OR >=10% for small clusters
            min_rec_pct = 0.015 if (rec == "CALCRL_RAMP1" and len(r_vals) >= 100) else 0.10
            min_rec_n = 10 if len(r_vals) >= 100 else 2
            passed_prev = (best_s_pct >= 0.05) and (r_pct >= min_rec_pct) and (int((r_vals > 0).sum()) >= min_rec_n) and (best_score > 0.0)
            p_perm = max_subtype_perm_p(s_pool, obs_diff, best_score) if passed_prev else 1.0
            inter_rows.append({
                "arm": arm,
                "sender": best_st,
                "receiver": skin_pop,
                "ligand": lig,
                "receptor": rec,
                "is_enzyme_proxy": bool(is_enz),
                "sender_mean": round(best_s_mean, 4),
                "sender_pct": round(best_s_pct, 4),
                "receiver_mean": round(r_mean, 4),
                "receiver_pct": round(r_pct, 4),
                "interaction_score": round(best_score, 4),
                "neg_ctrl_ltmr_score": round(neg_score, 4),
                "specificity_ratio": round(best_score / max(neg_score, 1e-4), 3),
                "p_perm_vs_ltmr": float(p_perm),
                "passed_prevalence_guard": bool(passed_prev),
                "biological_role": note,
            })

    inter_df = pd.DataFrame(inter_rows)
    # Apply BH-FDR strictly across prevalence-guarded edges (avoiding zero-score / unguarded distortion!)
    inter_df["fdr_perm_vs_ltmr"] = np.nan
    g_mask = inter_df["passed_prevalence_guard"].values
    if g_mask.sum() > 0:
        inter_df.loc[g_mask, "fdr_perm_vs_ltmr"] = bh_fdr(inter_df.loc[g_mask, "p_perm_vs_ltmr"].values)
    inter_df = inter_df.sort_values(["passed_prevalence_guard", "interaction_score"], ascending=[False, False]).reset_index(drop=True)

    # Also compute direct cholinergic receptor profile across DRG subtypes (key for Axis B ACh spillover!)
    chol_genes = [g for g in ["CHRNA7", "CHRNA3", "CHRNB2", "CHRNB4", "CHRM2", "CHRM3", "HRH1", "TRPV1", "TRPA1", "SCN10A", "CACNA2D1", "F2RL1", "MRGPRX1", "MRGPRD", "OSMR", "IL31RA", "TAC1", "CALCA", "VIP", "ADCYAP1"] if g in log249.index]
    chol_matrix = {}
    for st in target_drg_subtypes + neg_ctrl_subtypes:
        cells = meta249.index[meta249["cell identity"] == st]
        chol_matrix[st] = {
            "n_cells": int(len(cells)),
            "median_soma_um": round(float(meta249.loc[cells, "soma_size_um"].median()), 1),
            "means": {g: round(float(log249.loc[g, cells].mean()), 3) for g in chol_genes},
            "pcts": {g: round(float((log249.loc[g, cells] > 0).mean()), 3) for g in chol_genes},
        }
    all_chrm3_means = [float(log249.loc["CHRM3", meta249.index[meta249["cell identity"] == st]].mean()) for st in all_subtypes]

    drg_summary = {
        "gse249746_n_qc_neurons": int(len(meta249)),
        "gse249746_n_donors": int(meta249["donor id"].nunique()),
        "gse249746_n_subtypes": int(len(all_subtypes)),
        "gse249746_subtype_counts": meta249["cell identity"].value_counts().to_dict(),
        "gse249746_all16_chrm3_mean_range": [round(min(all_chrm3_means), 4), round(max(all_chrm3_means), 4)],
        "gse168243_n_qc_nuclei": int(len(g168_all)),
        "gse168243_n_pruri_noci": int(is_pn_168.sum()),
        "gse168243_n_ltmr_ctrl": int(is_ltmr_168.sum()),
        "gse168243_gating_markers": sorted(gating_markers_168),
        "cross_cohort_drg_replication": {
            "n_heldout_non_gating_genes": int(len(ho_df)),
            "heldout_mean_expression_spearman_rho": round(float(rho_mean_ho), 4),
            "heldout_mean_expression_p": float(p_mean_ho),
            "heldout_pn_vs_ltmr_delta_spearman_rho": round(float(rho_delta_ho), 4),
            "heldout_pn_vs_ltmr_delta_p": float(p_delta_ho),
            "heldout_direction_concordant_n": int(ho_df["replicated_direction"].sum()),
            "heldout_direction_concordant_pct": round(float(ho_df["replicated_direction"].mean() * 100), 1),
            "n_panel_genes_all": int(len(rep_df)),
            "all_mean_expression_spearman_rho": round(float(rho_mean_drg), 4),
            "all_mean_expression_p": float(p_mean_drg),
            "all_pn_vs_ltmr_delta_spearman_rho": round(float(rho_delta_drg), 4),
            "all_pn_vs_ltmr_delta_p": float(p_delta_drg),
            "all_direction_concordant_pct": round(float(rep_df["replicated_direction"].mean() * 100), 1),
        },
        "key_drg_subtype_receptor_matrix": chol_matrix,
        "n_tricellular_edges_tested": int(len(inter_df)),
        "n_tricellular_edges_passed_guard": int(inter_df["passed_prevalence_guard"].sum()),
        "n_tricellular_edges_passed_guard_fdr05": int((inter_df["passed_prevalence_guard"] & (inter_df["fdr_perm_vs_ltmr"] < 0.05)).sum()),
    }
    return drg249_df, spec_df.merge(rep_df, on="gene", how="left"), inter_df, drg_summary


def main() -> None:
    de192_all, panel192_df, sum192 = analyze_gse192832_axis_b2()
    duct_de_df, skin_profiles, sum_skin = analyze_gse305684_eccrine_duct_and_gse130973_senders()
    drg249_df, drg_rep_df, inter_df, sum_drg = analyze_human_drg_and_tricellular_interactome(skin_profiles)

    panel192_df.to_csv(OUT / "gse192832_axis_b2_hyperkeratosis_panel.csv", index=False)
    # Save top 200 LI DEGs (for LINCS L1000 Axis B2 reversal query in Module 02!)
    li_top = de192_all.dropna(subset=["fdr_LI"]).sort_values("p_LI").head(400)
    li_top.to_csv(OUT / "gse192832_li_top400_de.csv", index=False)
    duct_de_df.to_csv(OUT / "gse305684_eccrine_duct_de.csv", index=False)
    drg249_df.to_csv(OUT / "human_drg_gse249746_subtype_profiles.csv", index=False)
    drg_rep_df.to_csv(OUT / "human_drg_specificity_and_gse168243_replication.csv", index=False)
    inter_df.to_csv(OUT / "tricellular_eccrine_mast_drg_interactome.csv", index=False)

    summary = sanitize_json({
        "module": "01_axis_b1_b2_and_tricellular_drg_interactome",
        "gse192832_axis_b2": sum192,
        "gse305684_and_gse130973": sum_skin,
        "human_drg_and_tricellular": sum_drg,
    })
    (OUT / "module01_neuro_eccrine_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print("\n=== MODULE 01 COMPLETE ===", flush=True)
    print("1) GSE192832 AQP5-Dilution-Controlled Audit (LI vs Control):")
    for g, d in sum192["aqp5_dilution_controlled_audit"].items():
        print(f"   {g:8s}: raw={d['raw_log2fc_LI']:+.3f} (p={d['raw_p_LI']:.2e}) | AQP5-norm={d['aqp5_normalized_delta_LI']:+.3f} (Welch p={d['aqp5_normalized_welch_p']:.2e})")
    print("   Orthogonality:", sum192["cross_disease_orthogonality"])
    print("\n2) GSE305684 Eccrine Duct (pre vs post):", sum_skin["gse305684_duct_total_pre"], "pre vs", sum_skin["gse305684_duct_total_post"], "post")
    print(duct_de_df[duct_de_df["fdr_mwu"] < 0.05].sort_values("delta_log_duct", ascending=False)[["gene", "mean_duct_pre", "mean_duct_post", "delta_log_duct", "concordant_patients", "fdr_mwu"]].head(15).to_string(index=False))
    print("\n3) Human DRG Cross-Cohort Replication (GSE249746 single-soma vs GSE168243 10x snRNA-seq):")
    print("  ", sum_drg["cross_cohort_drg_replication"])
    print("\n4) Top Human DRG Subtype Cholinergic & Pruritus Receptor Means (GSE249746):")
    for st in ["hPEP.CHRNA7", "hPEP.TRPV1/A1.1", "hPEP.TRPV1/A1.2", "hPEP.SST", "hNP2", "hNP1", "hAb.LTMR", "hPropr"]:
        m = sum_drg["key_drg_subtype_receptor_matrix"][st]["means"]
        print(f"   {st:16s} (n={sum_drg['key_drg_subtype_receptor_matrix'][st]['n_cells']:3d}, {sum_drg['key_drg_subtype_receptor_matrix'][st]['median_soma_um']:4.1f}um): "
              f"CHRNA7={m.get('CHRNA7',0):.2f} HRH1={m.get('HRH1',0):.2f} TRPV1={m.get('TRPV1',0):.2f} TRPA1={m.get('TRPA1',0):.2f} "
              f"PAR2={m.get('F2RL1',0):.2f} MRGPRX1={m.get('MRGPRX1',0):.2f} NaV1.8={m.get('SCN10A',0):.2f} a2d1={m.get('CACNA2D1',0):.2f} TAC1={m.get('TAC1',0):.2f}")
    print("\n5) Top Tri-Cellular Interactome Edges (passed guard, sorted by score):")
    print(inter_df[inter_df["passed_prevalence_guard"]].head(18)[["arm", "sender", "receiver", "ligand", "receptor", "interaction_score", "specificity_ratio", "fdr_perm_vs_ltmr"]].to_string(index=False))


if __name__ == "__main__":
    main()
