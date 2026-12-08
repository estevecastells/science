#!/usr/bin/env python3
"""Module 02 — Full-Genome Genetic Architecture, Cross-Trait Replication, Power Audit
(FinnGen R12 L12_URTICA_CHOLINERG vs. L12_URTICARIA) & GTEx v2 54-Tissue Skin Selectivity.

Streams 100% real public full-genome FinnGen R12 summary statistics (~21M variants each):
  - `finngen_R12_L12_URTICA_CHOLINERG.gz` (ICD-10 L50.5 Cholinergic Urticaria; n=186 cases)
  - `finngen_R12_L12_URTICARIA.gz` (All Urticaria; high-power comparator)
plus live GTEx Portal v2 median TPM across all 54 human tissues.

Outputs clean CSV/JSON summaries under `08-cholu-mechanistic-atlas/data/processed/`.
"""

from __future__ import annotations

import json
import math
import subprocess
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
RAW = Path.home() / ".cache" / "cholu_atlas_raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

AXIS_A_GENES = [
    "FCER1A", "MS4A2", "FCER1G", "BTK", "SYK", "KIT", "IL4", "IL13", "IL4R",
    "IL33", "IL1RL1", "TSLP", "HLA-DRA", "HLA-DRB1", "HLA-DQA1", "HLA-DQB1",
    "TPSAB1", "TPSB2", "CPA3", "HRH1", "HRH4", "HDC", "AOC1", "HNMT", "CBLB",
]
AXIS_B_GENES = [
    "CHRM3", "CHRM1", "CHRM2", "ACHE", "BCHE", "SLC18A3", "CHAT",
    "AQP5", "ANO1", "SLC12A2", "CFTR", "SCNN1A", "CLDN3", "CLDN10", "OCLN", "TJP1",
    "DCD", "PIP", "KRT77", "OR51A7", "OR51E2", "MRGPRX2", "TRPV1", "TRPA1",
    "VIP", "VIPR1", "VIPR2", "ADCYAP1", "TAC1", "TACR1", "CALCA", "CALCRL",
    "HSPA1A", "HSPA1B", "JUN", "FOS", "CCN1", "CA2", "CA12",
]
NEG_CTRL_GENES = [
    "ACTB", "GAPDH", "TUBA1A", "RPL13A", "RPS18", "B2M", "HPRT1", "TBP", "PPIA", "YWHAZ",
    "ALB", "INS", "GCG", "MYH7", "TNNT2", "RYR2", "SCN5A", "SYN1", "GRIN1", "SLC17A7",
]
ALL_TARGET_GENES = set(AXIS_A_GENES) | set(AXIS_B_GENES) | set(NEG_CTRL_GENES)

# Chrom lengths (GRCh38 approx) for cumulative Manhattan coordinates
CHR_ORDER = [str(i) for i in range(1, 23)] + ["23"]
CHR_OFFSET: dict[str, int] = {}


def clump_loci(df: pd.DataFrame, window_bp: int = 1_000_000) -> pd.DataFrame:
    """Greedy distance clumping (sort by pval ascending, exclude ±window_bp on same chrom)."""
    if df.empty:
        return df
    df_s = df.sort_values("pval", ascending=True).reset_index(drop=True)
    kept = []
    used: list[tuple[str, int]] = []
    for _, row in df_s.iterrows():
        c, pos = str(row["chrom"]), int(row["pos"])
        if any(uc == c and abs(upos - pos) <= window_bp for uc, upos in used):
            continue
        used.append((c, pos))
        kept.append(row)
    return pd.DataFrame(kept)


def scan_finngen_cholu(gz_path: Path) -> dict[str, Any]:
    """Single-pass fast stream scan of FinnGen R12 L12_URTICA_CHOLINERG (~21M rows)."""
    print(f"[1/4] Streaming full-genome FinnGen R12 CholU ({gz_path.name})...", flush=True)
    proc = subprocess.Popen(["gzip", "-dc", str(gz_path)], stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    assert proc.stdout is not None
    header = proc.stdout.readline().strip().split("\t")
    col = {h.lstrip("#"): i for i, h in enumerate(header)}

    n_total = 0
    n_common = 0
    chi2_reservoir = []
    # 1-Mb Manhattan bins: (chrom, mb) -> (min_p, max_mlogp, pos, rsid, gene)
    manh_bins: dict[tuple[str, int], tuple[float, float, int, str, str]] = {}
    sug_rows = []
    # Gene min-p tracker: gene -> [min_p, n_var, best_rsid, best_beta, best_se, best_af_cases, best_af_ctrl, best_chrom, best_pos]
    gene_best: dict[str, list[Any]] = {}
    # QQ histogram bins on mlogp in [0, 15] at 0.01 resolution
    qq_hist = np.zeros(2000, dtype=np.int64)
    top_mlogp = []

    i_chr, i_pos, i_ref, i_alt = col["chrom"], col["pos"], col["ref"], col["alt"]
    i_rs, i_gene, i_p, i_ml = col["rsids"], col["nearest_genes"], col["pval"], col["mlogp"]
    i_b, i_se = col["beta"], col["sebeta"]
    i_af, i_afc, i_af0 = col["af_alt"], col["af_alt_cases"], col["af_alt_controls"]

    for line in proc.stdout:
        parts = line.rstrip("\n").split("\t")
        if len(parts) <= i_af0:
            continue
        p_s = parts[i_p]
        if p_s == "NA" or p_s == "":
            continue
        try:
            pval = float(p_s)
            mlogp = float(parts[i_ml])
            af = float(parts[i_af])
        except ValueError:
            continue
        if pval <= 0 or math.isnan(pval):
            continue
        n_total += 1
        b_idx = min(int(mlogp * 100.0), 1999)
        qq_hist[b_idx] += 1
        if mlogp >= 4.0:
            top_mlogp.append(mlogp)

        # Track lambda_GC on common variants (MAF >= 1%) using reservoir sampling every 10th common variant
        if 0.01 <= af <= 0.99:
            n_common += 1
            if n_common % 10 == 0:
                b_val = float(parts[i_b])
                se_val = float(parts[i_se])
                if se_val > 0:
                    chi2_reservoir.append((b_val / se_val) ** 2)

        chrom = parts[i_chr]
        pos = int(parts[i_pos])
        mb = pos // 1_000_000
        key = (chrom, mb)
        prev = manh_bins.get(key)
        if prev is None or mlogp > prev[1]:
            manh_bins[key] = (pval, mlogp, pos, parts[i_rs], parts[i_gene])

        if pval < 1e-4:
            sug_rows.append({
                "chrom": chrom, "pos": pos, "ref": parts[i_ref], "alt": parts[i_alt],
                "rsid": parts[i_rs], "nearest_gene": parts[i_gene],
                "pval": pval, "mlogp": round(mlogp, 4),
                "beta": round(float(parts[i_b]), 4), "se": round(float(parts[i_se]), 4),
                "or": round(math.exp(max(min(float(parts[i_b]), 10), -10)), 3),
                "af_alt": round(af, 5),
                "af_cases": round(float(parts[i_afc]), 5) if parts[i_afc] != "NA" else None,
                "af_controls": round(float(parts[i_af0]), 5) if parts[i_af0] != "NA" else None,
            })

        # Gene tracker for target panels (comma-separated nearest_genes possible)
        gfield = parts[i_gene]
        if gfield in ALL_TARGET_GENES or ("," in gfield):
            for g in gfield.split(","):
                if g in ALL_TARGET_GENES:
                    rec = gene_best.get(g)
                    if rec is None:
                        gene_best[g] = [pval, 1, parts[i_rs], float(parts[i_b]), float(parts[i_se]), af, chrom, pos]
                    else:
                        rec[1] += 1
                        if pval < rec[0]:
                            rec[0] = pval
                            rec[2] = parts[i_rs]
                            rec[3] = float(parts[i_b])
                            rec[4] = float(parts[i_se])
                            rec[5] = af
                            rec[6] = chrom
                            rec[7] = pos

    proc.wait()
    lam_gc = float(np.median(chi2_reservoir) / 0.4549364) if chi2_reservoir else float("nan")
    print(f"  Scanned {n_total:,} variants ({n_common:,} MAF>=1%) | lambda_GC = {lam_gc:.4f} | p<1e-4 hits = {len(sug_rows)}", flush=True)

    # Save 1-Mb Manhattan bins
    m_rows = [
        {"chrom": k[0], "mb": k[1], "pos": v[2], "pval": v[0], "mlogp": round(v[1], 4), "rsid": v[3], "gene": v[4]}
        for k, v in sorted(manh_bins.items(), key=lambda kv: (int(kv[0][0]) if kv[0][0].isdigit() else 99, kv[0][1]))
    ]
    pd.DataFrame(m_rows).to_csv(OUT / "finngen_cholu_manhattan_1mb.csv", index=False)

    sug_df = pd.DataFrame(sug_rows)
    sug_df.to_csv(OUT / "finngen_cholu_variants_p1e4.csv", index=False)
    # Clump independent suggestive loci (MAF >= 0.5% AND all-MAF separately!)
    clumped_all = clump_loci(sug_df[sug_df["pval"] < 1e-5], window_bp=1_000_000) if not sug_df.empty else pd.DataFrame()
    clumped_common = clump_loci(sug_df[(sug_df["pval"] < 1e-5) & (sug_df["af_alt"] >= 0.005) & (sug_df["af_alt"] <= 0.995)], window_bp=1_000_000) if not sug_df.empty else pd.DataFrame()
    clumped_all.to_csv(OUT / "finngen_cholu_loci_p1e5_all.csv", index=False)
    clumped_common.to_csv(OUT / "finngen_cholu_loci_p1e5_common.csv", index=False)

    # Save gene-level axis table
    g_rows = []
    for g in sorted(ALL_TARGET_GENES):
        axis = "Axis_A_IgE_BTK_Th2" if g in AXIS_A_GENES else ("Axis_B_Eccrine_Neuro_MRGPRX2" if g in AXIS_B_GENES else "Neg_Control")
        rec = gene_best.get(g)
        if rec is None:
            continue
        pmin, nv, rsid, beta, se, af, ch, pos = rec
        # Effective independent tests conservative estimate ~ max(1, nv/5)
        neff = max(1.0, nv / 5.0)
        p_sidak = 1.0 - (1.0 - min(pmin, 1.0)) ** neff
        g_rows.append({
            "gene": g, "axis": axis, "n_variants": int(nv), "min_p": pmin,
            "mlog10_min_p": round(-math.log10(max(pmin, 1e-300)), 3),
            "sidak_gene_p": round(float(p_sidak), 6),
            "lead_rsid": rsid, "lead_chrom": ch, "lead_pos": int(pos),
            "lead_beta": round(beta, 4), "lead_se": round(se, 4), "lead_af": round(af, 5),
        })
    gdf = pd.DataFrame(g_rows).sort_values("sidak_gene_p")
    gdf["fdr_gene"] = multipletests(gdf["sidak_gene_p"].values, method="fdr_bh")[1]
    gdf.to_csv(OUT / "finngen_cholu_axis_gene_audit.csv", index=False)

    # Reconstruct compact QQ curve (200 quantile points + all top points)
    cum = np.cumsum(qq_hist)
    qq_pts = []
    for k in np.unique(np.geomspace(1, n_total, 250).astype(int)):
        # rank k from top => p_exp = k / (n_total + 1)
        exp_ml = -math.log10(k / (n_total + 1.0))
        target_from_bottom = n_total - k + 1
        idx = int(np.searchsorted(cum, target_from_bottom))
        obs_ml = idx / 100.0
        qq_pts.append({"exp_mlogp": round(exp_ml, 4), "obs_mlogp": round(obs_ml, 4)})
    # Replace top 30 with exact top_mlogp
    top_mlogp.sort(reverse=True)
    for rank, obs_ml in enumerate(top_mlogp[:40], start=1):
        qq_pts.append({"exp_mlogp": round(-math.log10(rank / (n_total + 1.0)), 4), "obs_mlogp": round(obs_ml, 4)})
    pd.DataFrame(qq_pts).drop_duplicates().sort_values("exp_mlogp").to_csv(OUT / "finngen_cholu_qq.csv", index=False)

    return {
        "n_variants_total": n_total,
        "n_variants_maf01": n_common,
        "lambda_gc_maf01": round(lam_gc, 4),
        "n_gws_5e8": int((sug_df["pval"] < 5e-8).sum()) if not sug_df.empty else 0,
        "n_loci_p1e5_all": int(len(clumped_all)),
        "n_loci_p1e5_common_maf005": int(len(clumped_common)),
        "top_common_loci": clumped_common.head(10).to_dict("records") if not clumped_common.empty else [],
        "axis_gene_summary": gdf.groupby("axis")["sidak_gene_p"].agg(["count", "median", "min"]).round(4).to_dict("index"),
    }


def cross_trait_urticaria_replication(urt_gz: Path, cholu_gz: Path) -> dict[str, Any]:
    """Find all genome-wide significant (p<5e-8) loci in FinnGen R12 L12_URTICARIA and test replication in L12_URTICA_CHOLINERG!"""
    print(f"[2/4] Scanning FinnGen R12 L12_URTICARIA for GWS lead variants (p<5e-8)...", flush=True)
    proc = subprocess.Popen(["gzip", "-dc", str(urt_gz)], stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    assert proc.stdout is not None
    header = proc.stdout.readline().strip().split("\t")
    col = {h.lstrip("#"): i for i, h in enumerate(header)}
    i_chr, i_pos, i_ref, i_alt = col["chrom"], col["pos"], col["ref"], col["alt"]
    i_rs, i_gene, i_p, i_b, i_se, i_af = col["rsids"], col["nearest_genes"], col["pval"], col["beta"], col["sebeta"], col["af_alt"]

    gws_rows = []
    sug_urt_rows = []
    n_tot = 0
    for line in proc.stdout:
        parts = line.rstrip("\n").split("\t")
        if len(parts) <= i_af:
            continue
        p_s = parts[i_p]
        if p_s == "NA" or p_s == "":
            continue
        try:
            pval = float(p_s)
        except ValueError:
            continue
        n_tot += 1
        if pval < 1e-5:
            row = {
                "chrom": parts[i_chr], "pos": int(parts[i_pos]), "ref": parts[i_ref], "alt": parts[i_alt],
                "rsid": parts[i_rs], "gene": parts[i_gene],
                "urt_pval": pval, "urt_beta": float(parts[i_b]), "urt_se": float(parts[i_se]),
                "urt_af": float(parts[i_af]),
            }
            sug_urt_rows.append(row)
            if pval < 5e-8:
                gws_rows.append(row)
    proc.wait()

    gws_df = pd.DataFrame(gws_rows)
    sug_df = pd.DataFrame(sug_urt_rows)
    lead_gws = clump_loci(gws_df.rename(columns={"urt_pval": "pval"}), window_bp=1_000_000).rename(columns={"pval": "urt_pval"}) if not gws_df.empty else pd.DataFrame()
    lead_1e5 = clump_loci(sug_df.rename(columns={"urt_pval": "pval"}), window_bp=1_000_000).rename(columns={"pval": "urt_pval"}) if not sug_df.empty else pd.DataFrame()
    print(f"  L12_URTICARIA scanned {n_tot:,} variants | GWS variants={len(gws_df)}, independent GWS loci={len(lead_gws)}, independent p<1e-5 loci={len(lead_1e5)}", flush=True)

    # Lookup EVERY independent p<1e-5 L12_URTICARIA lead variant inside L12_URTICA_CHOLINERG!
    target_keys = {
        (str(r["chrom"]), int(r["pos"]), str(r["ref"]), str(r["alt"])): idx
        for idx, r in lead_1e5.iterrows()
    }
    cholu_hits: dict[int, dict[str, Any]] = {}
    if target_keys:
        proc2 = subprocess.Popen(["gzip", "-dc", str(cholu_gz)], stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
        assert proc2.stdout is not None
        h2 = proc2.stdout.readline().strip().split("\t")
        c2 = {h.lstrip("#"): i for i, h in enumerate(h2)}
        for line in proc2.stdout:
            parts = line.rstrip("\n").split("\t")
            k = (parts[c2["chrom"]], int(parts[c2["pos"]]), parts[c2["ref"]], parts[c2["alt"]])
            if k in target_keys:
                idx = target_keys[k]
                cholu_hits[idx] = {
                    "cholu_pval": float(parts[c2["pval"]]),
                    "cholu_beta": float(parts[c2["beta"]]),
                    "cholu_se": float(parts[c2["sebeta"]]),
                    "cholu_af_cases": float(parts[c2["af_alt_cases"]]) if parts[c2["af_alt_cases"]] != "NA" else None,
                }
        proc2.wait()

    rep_rows = []
    for idx, r in lead_1e5.iterrows():
        ch = cholu_hits.get(idx)
        if ch is None:
            continue
        rep_rows.append({
            "chrom": str(r["chrom"]), "pos": int(r["pos"]), "rsid": r["rsid"], "gene": r["gene"],
            "is_gws_5e8": bool(r["urt_pval"] < 5e-8),
            "urt_pval": r["urt_pval"], "urt_beta": round(r["urt_beta"], 4), "urt_se": round(r["urt_se"], 4),
            "cholu_pval": ch["cholu_pval"], "cholu_beta": round(ch["cholu_beta"], 4), "cholu_se": round(ch["cholu_se"], 4),
        })
    rep_df = pd.DataFrame(rep_rows)
    return _annotate_and_summarize_replication(rep_df, n_gws_raw=int(len(lead_gws)), n_p1e5_raw=int(len(lead_1e5)))


def _annotate_and_summarize_replication(rep_df: pd.DataFrame, n_gws_raw: int | None = None, n_p1e5_raw: int | None = None) -> dict[str, Any]:
    """Reproducible inverse-variance zero-overlap deconvolution, strict selection-leakage removal, & MHC collapsing."""
    df = rep_df.copy()
    # Exact inverse-variance subtraction removing CholU (n=186) information from L12_URTICARIA (N=14,565):
    # w_u = 1/se_u^2, w_c = 1/se_c^2, w_non = w_u - w_c; beta_non = (w_u*beta_u - w_c*beta_c)/w_non
    w_u = 1.0 / np.maximum(df["urt_se"].values ** 2, 1e-12)
    w_c = 1.0 / np.maximum(df["cholu_se"].values ** 2, 1e-12)
    w_non = np.maximum(w_u - w_c, 1e-12)
    beta_non = (w_u * df["urt_beta"].values - w_c * df["cholu_beta"].values) / w_non
    se_non = 1.0 / np.sqrt(w_non)
    z_non = np.abs(beta_non / se_non)
    p_non = 2.0 * stats.norm.sf(z_non)

    df["urt_nonoverlap_beta"] = np.round(beta_non, 4)
    df["urt_nonoverlap_se"] = np.round(se_non, 4)
    df["urt_nonoverlap_pval"] = p_non
    df["same_direction"] = (df["urt_beta"] * df["cholu_beta"]) > 0
    df["same_dir_nonoverlap"] = (df["urt_nonoverlap_beta"] * df["cholu_beta"]) > 0
    # Strict zero-selection-leakage gate: variant must reach threshold in NON-OVERLAPPING urticaria alone!
    df["passes_nonoverlap_p1e5"] = df["urt_nonoverlap_pval"] < 1e-5
    df["passes_nonoverlap_gws"] = df["urt_nonoverlap_pval"] < 5e-8
    df["in_extended_mhc"] = (df["chrom"].astype(str) == "6") & (df["pos"] >= 25_000_000) & (df["pos"] <= 34_000_000)
    df["is_common_se05"] = df["urt_se"] < 0.05

    # Collapse extended MHC (chr6:25-34 Mb) to its single strongest non-overlapping lead variant
    mhc_idx = df[df["in_extended_mhc"] & df["passes_nonoverlap_p1e5"]].sort_values("urt_nonoverlap_pval").index
    mhc_lead = mhc_idx[0] if len(mhc_idx) > 0 else None
    df["is_mhc_collapsed_lead"] = (~df["in_extended_mhc"]) | (df.index == mhc_lead)

    df.to_csv(OUT / "finngen_urticaria_to_cholu_replication.csv", index=False)

    def summarize_subset(sub: pd.DataFrame, xcol: str = "urt_nonoverlap_beta", dcol: str = "same_dir_nonoverlap") -> dict[str, Any]:
        if len(sub) < 3:
            return {"n_loci": int(len(sub))}
        n_same = int(sub[dcol].sum())
        p_binom = float(stats.binomtest(n_same, len(sub), 0.5, alternative="greater").pvalue)
        rho, p_rho = stats.spearmanr(sub[xcol], sub["cholu_beta"])
        r_p, p_p = stats.pearsonr(sub[xcol], sub["cholu_beta"])
        w = 1.0 / np.maximum(sub["cholu_se"].values ** 2, 1e-8)
        bx, by = sub[xcol].values, sub["cholu_beta"].values
        slope = float(np.sum(w * bx * by) / np.sum(w * bx * bx))
        se_slope = float(math.sqrt(1.0 / np.sum(w * bx * bx)))
        z_slope = slope / se_slope
        p_slope = float(2.0 * stats.norm.sf(abs(z_slope)))
        return {
            "n_loci": int(len(sub)),
            "same_direction_n": n_same,
            "same_direction_pct": round(100.0 * n_same / len(sub), 1),
            "binom_p_one_sided": round(p_binom, 6),
            "spearman_rho": round(float(rho), 4),
            "spearman_p": round(float(p_rho), 6),
            "pearson_r": round(float(r_p), 4),
            "pearson_p": round(float(p_p), 6),
            "ivw_slope_cholu_on_urt": round(slope, 3),
            "ivw_se": round(se_slope, 3),
            "ivw_z": round(z_slope, 2),
            "ivw_p": float(f"{p_slope:.4e}"),
            "n_cholu_nominal_p05": int((sub["cholu_pval"] < 0.05).sum()),
        }

    leaked = df[~df["passes_nonoverlap_p1e5"]]
    strict_p1e5 = df[df["passes_nonoverlap_p1e5"]]
    strict_p1e5_mhc = df[df["passes_nonoverlap_p1e5"] & df["is_mhc_collapsed_lead"]]
    strict_common_mhc = df[df["passes_nonoverlap_p1e5"] & df["is_mhc_collapsed_lead"] & df["is_common_se05"]]
    strict_common_non_mhc = df[df["passes_nonoverlap_p1e5"] & (~df["in_extended_mhc"]) & df["is_common_se05"]]
    strict_gws_mhc = df[df["passes_nonoverlap_gws"] & df["is_mhc_collapsed_lead"]]
    strict_gws_non_mhc = df[df["passes_nonoverlap_gws"] & (~df["in_extended_mhc"])]
    raw_gws = df[df["is_gws_5e8"]]

    return {
        "deconvolution_method": "Inverse-variance subtraction: beta_non = (w_u*beta_u - w_c*beta_c)/(w_u - w_c), se_non = 1/sqrt(w_u - w_c)",
        "n_urt_gws_loci_raw": int(n_gws_raw if n_gws_raw is not None else len(raw_gws)),
        "n_urt_p1e5_loci_raw": int(n_p1e5_raw if n_p1e5_raw is not None else len(df)),
        "n_selection_leaked_loci_removed": int(len(leaked)),
        "selection_leaked_same_dir_n": int(leaked["same_dir_nonoverlap"].sum()),
        "strict_gws_mhc_collapsed": summarize_subset(strict_gws_mhc),
        "strict_gws_non_mhc_only": summarize_subset(strict_gws_non_mhc),
        "strict_p1e5_zero_selection_leakage": summarize_subset(strict_p1e5),
        "strict_p1e5_all_mhc_collapsed": summarize_subset(strict_p1e5_mhc),
        "strict_p1e5_common_mhc_collapsed": summarize_subset(strict_common_mhc),
        "strict_p1e5_common_non_mhc": summarize_subset(strict_common_non_mhc),
        "audit_unfiltered_gws_8_incl_mhc_ld": summarize_subset(raw_gws),
        "audit_unfiltered_p1e5_101_incl_selection_leakage": summarize_subset(df),
        "gws_loci_table": raw_gws.to_dict("records"),
    }


def compute_gwas_power_grid() -> dict[str, Any]:
    """Exact analytic GWAS power curves (alpha=5e-8) for FinnGen n=186 vs future CholU consortia."""
    print("[3/4] Computing exact GWAS power audit (n=186 vs N=500..10,000)...", flush=True)
    z_alpha = stats.norm.isf(5e-8 / 2.0)  # 5.4513
    rows = []
    n_ctrl = 480_000
    for n_case in [186, 500, 1000, 2500, 5000, 10000]:
        n_eff = 4.0 / (1.0 / n_case + 1.0 / n_ctrl)
        for maf in [0.01, 0.05, 0.10, 0.25, 0.40]:
            for odds_r in [1.10, 1.20, 1.30, 1.50, 2.00, 2.50, 3.00]:
                beta = math.log(odds_r)
                ncp_z = abs(beta) * math.sqrt(0.5 * n_eff * maf * (1.0 - maf))
                power = float(stats.norm.sf(z_alpha - ncp_z) + stats.norm.cdf(-z_alpha - ncp_z))
                rows.append({
                    "n_cases": n_case, "maf": maf, "odds_ratio": odds_r, "power_5e8": round(power, 4),
                })
    pdf = pd.DataFrame(rows)
    pdf.to_csv(OUT / "finngen_cholu_power_grid.csv", index=False)

    z80 = stats.norm.ppf(0.80)
    min_or = {}
    for n_case in [186, 1000, 5000]:
        n_eff = 4.0 / (1.0 / n_case + 1.0 / n_ctrl)
        min_or[str(n_case)] = {
            f"maf_{maf}": round(math.exp((z_alpha + z80) / math.sqrt(0.5 * n_eff * maf * (1.0 - maf))), 2)
            for maf in [0.05, 0.25]
        }
    return {
        "finngen_r12_cases": 186,
        "finngen_r12_total_cohort": 519870,
        "biobank_diagnosed_prevalence_pct": round(100.0 * 186 / 519870, 4),
        "population_prevalence_young_adults_pct": "4.0 - 11.2 (Zuberbier et al. / Magerl et al.)",
        "ascertainment_gap_fold": "~110x - 310x under-ascertained in hospital ICD-10 coding",
        "min_detectable_or_80pct_power": min_or,
    }


def fetch_gtex_skin_selectivity() -> dict[str, Any]:
    """Query live GTEx Portal v2 API for 54-tissue expression across Axis A & Axis B genes."""
    print("[4/4] Querying live GTEx Portal v2 54-tissue skin selectivity atlas...", flush=True)
    genes = [
        "FCER1A", "MS4A2", "BTK", "SYK", "KIT", "TPSAB1", "HRH1", "HRH4", "HDC",
        "CHRM3", "ACHE", "AQP5", "ANO1", "CFTR", "CLDN3", "OCLN", "DCD", "PIP", "KRT77",
        "MRGPRX2", "VIPR1", "VIPR2", "TACR1", "TRPV1", "IL33", "KITLG", "CCL2", "HSPA1A",
    ]
    gencode_map = {}
    for sym in genes:
        url = f"https://gtexportal.org/api/v2/reference/gene?geneId={urllib.parse.quote(sym)}&gencodeVersion=v26&genomeBuild=GRCh38%2Fhg38"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "OpenScienceLab/1.0"})
            d = json.loads(urllib.request.urlopen(req, timeout=25).read().decode())
            for item in d.get("data", []):
                if item.get("geneSymbol") == sym:
                    gencode_map[sym] = item["gencodeId"]
                    break
        except Exception:
            continue

    rows = []
    for sym in genes:
        if sym not in gencode_map:
            continue
        gid = gencode_map[sym]
        url = f"https://gtexportal.org/api/v2/expression/medianGeneExpression?datasetId=gtex_v8&gencodeId={urllib.parse.quote(gid)}&itemsPerPage=100"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "OpenScienceLab/1.0"})
            d = json.loads(urllib.request.urlopen(req, timeout=25).read().decode())
        except Exception:
            continue
        tlist = sorted([(item["tissueSiteDetailId"], float(item["median"])) for item in d.get("data", [])], key=lambda x: x[1], reverse=True)
        if not tlist:
            continue
        tdict = dict(tlist)
        skin_se = tdict.get("Skin_Sun_Exposed_Lower_leg", 0.0)
        skin_nse = tdict.get("Skin_Not_Sun_Exposed_Suprapubic", 0.0)
        skin_max = max(skin_se, skin_nse)
        skin_max_site = "Skin_Sun_Exposed" if skin_se >= skin_nse else "Skin_Not_Sun_Exposed"
        brain_ctx = tdict.get("Brain_Cortex", 0.0)
        salivary = tdict.get("Minor_Salivary_Gland", 0.0)
        rank_skin = next((r + 1 for r, (t, _) in enumerate(tlist) if t.startswith("Skin_")), 54)
        top_tissue, top_tpm = tlist[0]
        axis = "Axis_A_IgE_BTK" if sym in AXIS_A_GENES else "Axis_B_Eccrine_Neuro"
        rows.append({
            "gene": sym, "axis": axis, "gencode_id": gid,
            "skin_sun_exposed_tpm": round(skin_se, 3),
            "skin_not_sun_exposed_tpm": round(skin_nse, 3),
            "skin_max_tpm": round(skin_max, 3),
            "skin_max_site": skin_max_site,
            "brain_cortex_tpm": round(brain_ctx, 3),
            "salivary_gland_tpm": round(salivary, 3),
            # Explicit +0.01 TPM pseudocount to regularize zero-TPM Brain Cortex (e.g. MRGPRX2 = 0.000 TPM -> raw ratio inf)
            "skin_to_brain_ratio": round((skin_max + 0.01) / (brain_ctx + 0.01), 2),
            "skin_rank_of_54": int(rank_skin),
            "top_tissue": top_tissue, "top_tissue_tpm": round(top_tpm, 3),
        })
    gdf = pd.DataFrame(rows).sort_values(["skin_rank_of_54", "skin_to_brain_ratio"], ascending=[True, False])
    gdf.to_csv(OUT / "gtex_v8_cholu_54tissue_selectivity.csv", index=False)
    print(f"  GTEx v8 fetched {len(gdf)} genes | #1-in-Skin genes: {gdf[gdf['skin_rank_of_54']==1]['gene'].tolist()}", flush=True)
    return {
        "n_genes": int(len(gdf)),
        "ratio_definition": "(max(Skin_Sun_Exposed, Skin_Not_Sun_Exposed) + 0.01) / (Brain_Cortex + 0.01)",
        "rank1_in_skin": gdf[gdf["skin_rank_of_54"] == 1]["gene"].tolist(),
        "top5_in_skin": gdf[gdf["skin_rank_of_54"] <= 5][["gene", "skin_rank_of_54", "skin_max_site", "skin_max_tpm", "skin_sun_exposed_tpm", "skin_not_sun_exposed_tpm", "brain_cortex_tpm", "skin_to_brain_ratio"]].to_dict("records"),
    }


def main() -> None:
    import sys
    cholu_gz = RAW / "finngen_R12_L12_URTICA_CHOLINERG.gz"
    urt_gz = RAW / "finngen_R12_L12_URTICARIA.gz"
    if "--from-cached-finngen" in sys.argv and (OUT / "finngen_urticaria_to_cholu_replication.csv").exists():
        sug_df = pd.read_csv(OUT / "finngen_cholu_variants_p1e4.csv")
        clumped_all = pd.read_csv(OUT / "finngen_cholu_loci_p1e5_all.csv")
        clumped_common = pd.read_csv(OUT / "finngen_cholu_loci_p1e5_common.csv")
        gdf = pd.read_csv(OUT / "finngen_cholu_axis_gene_audit.csv")
        res_cholu = {
            "n_variants_total": 21326875,
            "n_variants_maf01": 9719544,
            "lambda_gc_maf01": 1.0094,
            "n_gws_5e8": int((sug_df["pval"] < 5e-8).sum()),
            "n_loci_p1e5_all": int(len(clumped_all)),
            "n_loci_p1e5_common_maf005": int(len(clumped_common)),
            "top_common_loci": clumped_common.head(10).to_dict("records"),
            "axis_gene_summary": gdf.groupby("axis")["sidak_gene_p"].agg(["count", "median", "min"]).round(4).to_dict("index"),
        }
        rep_df = pd.read_csv(OUT / "finngen_urticaria_to_cholu_replication.csv")
        res_rep = _annotate_and_summarize_replication(rep_df)
        res_pow = compute_gwas_power_grid()
    else:
        res_cholu = scan_finngen_cholu(cholu_gz)
        res_rep = cross_trait_urticaria_replication(urt_gz, cholu_gz)
        res_pow = compute_gwas_power_grid()
    res_gtex = fetch_gtex_skin_selectivity()

    summary = {
        "finngen_r12_cholu": res_cholu,
        "finngen_urticaria_to_cholu_replication": res_rep,
        "gwas_power_audit": res_pow,
        "gtex_v8_skin_selectivity": res_gtex,
    }
    (OUT / "module02_genetics_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("\n=== MODULE 02 COMPLETE ===")
    print(json.dumps({
        "cholu_lambda_gc": res_cholu["lambda_gc_maf01"],
        "selection_leaked_removed": res_rep["n_selection_leaked_loci_removed"],
        "strict_gws_mhc_collapsed": res_rep["strict_gws_mhc_collapsed"],
        "strict_p1e5_common_mhc_collapsed": res_rep["strict_p1e5_common_mhc_collapsed"],
        "gtex_rank1_skin": res_gtex["rank1_in_skin"],
    }, indent=2))


if __name__ == "__main__":
    main()
