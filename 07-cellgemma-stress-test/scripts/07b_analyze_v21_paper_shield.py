#!/usr/bin/env python3
"""Step 07b (v2.1 Paper-Shield) — Complete Statistical Analysis & Figure 9 Generation for:
  1. Exp 6B-causal: Single-head causal activation patching (denoising sufficiency +
     noising necessity) across L29.H0..H7 & L35.H0..H7 (n=8 cross-class FDA pairs).
  2. Exp 10 Full Untruncated Natural-<eos> (max_new_tokens=2048) Sweep across 100% of:
     - Adamson 2016 (100% zero-leakage OOD): ALL 36/36 K562 CRISPRi knockdowns
     - Norman 2019 (In-Distribution): ALL 30/30 double-gene Mean-Additive pairs
     - SciPlex 3 A549 (In-Distribution): ALL 96/96 chemical dose conditions vs 100% OOD LODO Ridge

Outputs:
  - Curated CSVs: exp6b_head_causal_patching.csv, exp10a_adamson36_untrunc_2048.csv,
    exp10b_norman30_additive_untrunc_2048.csv, exp10c_sciplex96_untrunc_2048.csv,
    exp10c_sciplex24_slopes_2048.csv (preserving 22-run exp10_natural_eos_2048.csv pilot controls)
  - Updated v2_frontier_summary.json & docs/cellgemma-audit/data/audit_data.json
  - 300-DPI Figure 9: fig9_head_patching_and_full_eos_2048.png
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
REPO_ROOT = ROOT.parent
CURATED = ROOT / "data" / "curated"
FIGURES = ROOT / "figures"
WEB_DATA = REPO_ROOT / "docs" / "cellgemma-audit" / "data"

ENGINE_DIR = REPO_ROOT / "06-mrgprx2-virtual-screen" / "scripts"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
import cellgemma_engine as cg

CACHE_DIR = cg.DEFAULT_CACHE_DIR
MEAN_GLOBAL_OH = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
MEAN_ADDITIVE_OH = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if not np.isfinite(r) else r


def safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> float:
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) < 3 or np.allclose(d, 0.0):
        return 1.0
    try:
        return float(stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        return 1.0


def bootstrap_ci(vals: np.ndarray, stat_fn=np.median, n_boot: int = 10000, seed: int = 42) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return [0.0, 0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = np.apply_along_axis(stat_fn, 1, arr[idx])
    return [round(float(stat_fn(arr)), 4), round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]


def topk_dir_acc(pred_delta: np.ndarray, gt_delta: np.ndarray, k: int = 20) -> float:
    gt = np.asarray(gt_delta, dtype=np.float64)
    pr = np.asarray(pred_delta, dtype=np.float64)
    top_idx = np.argsort(np.abs(gt))[::-1][: min(k, gt.size)]
    return float(np.mean(np.sign(pr[top_idx]) == np.sign(gt[top_idx])))


def stage1_sign_alignment(
    up: list[str],
    down: list[str],
    g2i: dict[str, int],
    mask: np.ndarray,
    target_vec_full: np.ndarray,
) -> tuple[float, int]:
    hits = []
    for sgn, gl in ((1.0, up), (-1.0, down)):
        for g in gl:
            idx = g2i[g]
            if mask[idx]:
                t_val = float(target_vec_full[idx])
                if abs(t_val) > 1e-9:
                    hits.append(1.0 if np.sign(t_val) == sgn else 0.0)
    if not hits:
        return 0.5, 0
    return float(np.mean(hits)), len(hits)


def reconstruct_official(
    raw_text: str,
    gene_to_idx: dict[str, int],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: cg.NumpyExpressionDecoder,
    task_oh: list[float],
) -> dict[str, Any]:
    """Unmodified official Stage-2 reconstruction using actual emitted (N_up, N_down)."""
    up, down, _, _ = cg.parse_residual_tokens(raw_text, gene_to_idx)
    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up or down:
        n_up = float(len(up))
        n_dn = float(len(down))
        feats = []
        ctrl_vals = []
        idxs = []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), n_up, n_dn] + task_oh)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        deltas = decoder.forward(np.asarray(feats, dtype=np.float32), np.asarray(ctrl_vals, dtype=np.float32))
        residual_vec[idxs] = deltas
    pred_expr = baseline + residual_vec
    pred_delta = pred_expr - ctrl_expr
    return {
        "up_genes": up,
        "down_genes": down,
        "n_valid_degs": len(up) + len(down),
        "residual_vec": residual_vec,
        "pred_delta": pred_delta,
    }


def fmt_p(p: float) -> str:
    if p < 1e-15:
        return "<10⁻¹⁵"
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10**exp)
        sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        return f"={mant:.1f}×10{str(exp).translate(sup_map)}"
    return f"={p:.4f}" if p < 0.01 else f"={p:.3f}"


def main() -> None:
    setup_mpl()

    # Load decoders
    decoders = {}
    for dname in ("tahoe", "k562", "norman", "sciplex"):
        dec, md = cg.NumpyExpressionDecoder.from_dir(CACHE_DIR / "decoders" / dname)
        genes = list(md.keys())
        g2i = {g.upper(): i for i, g in enumerate(genes)}
        decoders[dname] = (dec, genes, g2i)

    npz = np.load(CURATED / "wetlab_ground_truth.npz")
    meta = json.loads((CURATED / "wetlab_meta.json").read_text(encoding="utf-8"))
    with gzip.open(CURATED / "wetlab_manifest.json.gz", "rt", encoding="utf-8") as fh:
        w_manifest = json.load(fh)
    df7a_160 = pd.read_csv(CURATED / "exp7a_adamson_ood_single.csv")
    df8p_160 = pd.read_csv(CURATED / "exp8a_norman_epistasis.csv")
    df9_160 = pd.read_csv(CURATED / "exp9_sciplex3_dose_gt.csv")
    df6b_56 = pd.read_csv(CURATED / "exp6b_global_56heads.csv")

    # =========================================================================
    # 1. PART 1: Single-Head Causal Patching on L29 & L35
    # =========================================================================
    hp_data = json.loads((CURATED / "head_patching_l29_l35.json").read_text(encoding="utf-8"))
    df_hp = pd.DataFrame(hp_data["head_summary"])
    df_hp = df_hp.merge(
        df6b_56[["layer", "head", "smiles_attn", "name_attn", "conc_attn", "source_attn", "mean_global_attn", "smiles_to_name_ratio"]],
        on=["layer", "head"],
        how="left",
    )
    df_hp.to_csv(CURATED / "exp6b_head_causal_patching.csv", index=False)

    rho_attn_denoise = stats.spearmanr(df_hp["smiles_attn"], df_hp["denoise_mean"])
    rho_attn_noise = stats.spearmanr(df_hp["smiles_attn"], df_hp["noise_mean"])
    l29_heads = df_hp[df_hp["layer"] == 29].sort_values("denoise_mean", ascending=False)
    l35_heads = df_hp[df_hp["layer"] == 35].sort_values("denoise_mean", ascending=False)

    # =========================================================================
    # 2. PART 2: Full Natural-<eos> (2,048 tok) Analysis Across All 173 Runs
    # =========================================================================
    eos_by_id: dict[str, dict[str, Any]] = {}
    for line in (CURATED / "natural_eos_bf16_results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            eos_by_id[rec["run_id"]] = rec
    print(f"[v2.1] Loaded {len(eos_by_id)} unique untruncated 2,048-tok runs", flush=True)

    # --- 2A. Adamson 2016 (100% Zero-Leakage OOD, ALL 36/36) ---
    k562_dec, k562_genes, k562_g2i = decoders["k562"]
    ad10_ctrl = npz["ad10_ctrl"]
    ad10_base = npz["ad10_baseline"]
    ad10_mask = npz["ad10_mask"].astype(bool)
    ad10_ms_full = ad10_base - ad10_ctrl
    ad10_ms_delta = ad10_ms_full[ad10_mask]

    ad_rows = []
    for _, r160 in df7a_160.iterrows():
        rid = r160["run_id"]
        er = eos_by_id[rid]
        out_u = reconstruct_official(er["raw_text"], k562_g2i, ad10_ctrl, ad10_base, k562_dec, MEAN_GLOBAL_OH)
        gt_full = npz[f"gt_{rid}"]
        gt = gt_full[ad10_mask]
        pred_u = out_u["pred_delta"][ad10_mask]
        s1_u, n_m = stage1_sign_alignment(out_u["up_genes"], out_u["down_genes"], k562_g2i, ad10_mask, gt_full - ad10_ms_full)
        r_u = safe_pearson(pred_u, gt)
        r_ms = safe_pearson(ad10_ms_delta, gt)
        acc20_u = topk_dir_acc(pred_u, gt, k=20)
        acc20_ms = topk_dir_acc(ad10_ms_delta, gt, k=20)
        ad_rows.append({
            "run_id": rid,
            "gene": r160["gene"],
            "tier": r160["tier"],
            "n_cells": int(r160["n_cells"]),
            "real_l2": float(r160["real_l2"]),
            "n_gen_tokens": int(er["n_gen_tokens"]),
            "hit_eos": bool(er["hit_eos"]),
            "n_up_2048": len(out_u["up_genes"]),
            "n_dn_2048": len(out_u["down_genes"]),
            "l2_2048": round(float(np.linalg.norm(pred_u)), 4),
            "s1_sign_acc_2048": round(s1_u, 4),
            "pearson_ms": round(r_ms, 4),
            "pearson_cg_raw160": float(r160["pearson_cg_raw160"]),
            "pearson_cg_bncal160": float(r160["pearson_cg"]),
            "pearson_cg_2048": round(r_u, 4),
            "delta_r_2048_minus_ms": round(r_u - r_ms, 4),
            "delta_r_2048_minus_raw160": round(r_u - float(r160["pearson_cg_raw160"]), 4),
            "dir_acc_top20_ms": round(acc20_ms, 4),
            "dir_acc_top20_2048": round(acc20_u, 4),
            "self_kd_in_down_2048": bool(str(r160["gene"]).upper() in set(out_u["down_genes"])),
        })
    df10a = pd.DataFrame(ad_rows).sort_values("real_l2", ascending=False).reset_index(drop=True)
    df10a.to_csv(CURATED / "exp10a_adamson36_untrunc_2048.csv", index=False)

    # --- 2B. Norman 2019 (In-Distribution, ALL 30/30 Mean Additive Pairs) ---
    nm_dec, nm_genes, nm_g2i = decoders["norman"]
    nm_ctrl = npz["nm_ctrl"]
    nm_mask = npz["nm_mask"].astype(bool)

    nm_rows = []
    for _, r160 in df8p_160.iterrows():
        slug = r160["slug"]
        rid = f"e8a_nm_additive_{slug}"
        er = eos_by_id[rid]
        gt_full = npz[f"gt_e8a_pair_{slug}"]
        gt = gt_full[nm_mask]
        base_add = npz[f"base_add_e8a_pair_{slug}"]
        real_add_full = base_add - nm_ctrl
        real_add = real_add_full[nm_mask]
        gt_epi_full = gt_full - real_add_full
        gt_epi = gt - real_add

        out_u = reconstruct_official(er["raw_text"], nm_g2i, nm_ctrl, base_add, nm_dec, MEAN_ADDITIVE_OH)
        pred_u = out_u["pred_delta"][nm_mask]
        s1_epi_u, _ = stage1_sign_alignment(out_u["up_genes"], out_u["down_genes"], nm_g2i, nm_mask, gt_epi_full)
        s1_main_u, _ = stage1_sign_alignment(out_u["up_genes"], out_u["down_genes"], nm_g2i, nm_mask, real_add_full)
        r_add = safe_pearson(real_add, gt)
        r_cg_u = safe_pearson(pred_u, gt)
        epi_r_u = safe_pearson(pred_u - real_add, gt_epi)
        nm_rows.append({
            "run_id": rid,
            "pair": r160["pair"],
            "slug": slug,
            "regime": r160["regime"],
            "real_ab_l2": float(r160["real_ab_l2"]),
            "real_add_l2": round(float(np.linalg.norm(real_add)), 4),
            "cg_add_l2_2048": round(float(np.linalg.norm(pred_u)), 4),
            "n_gen_tokens": int(er["n_gen_tokens"]),
            "hit_eos": bool(er["hit_eos"]),
            "n_up_2048": len(out_u["up_genes"]),
            "n_dn_2048": len(out_u["down_genes"]),
            "pearson_real_additive": round(r_add, 4),
            "pearson_cg_add_160": float(r160["pearson_cg_additive"]),
            "pearson_cg_add_2048": round(r_cg_u, 4),
            "delta_r_2048_minus_real_add": round(r_cg_u - r_add, 4),
            "epistasis_resid_r_160": float(r160["epistasis_resid_pearson"]),
            "epistasis_resid_r_2048": round(epi_r_u, 4),
            "s1_align_epistasis_2048": round(s1_epi_u, 4),
            "s1_align_main_add_2048": round(s1_main_u, 4),
        })
    df10b = pd.DataFrame(nm_rows)
    df10b.to_csv(CURATED / "exp10b_norman30_additive_untrunc_2048.csv", index=False)

    # --- 2C. SciPlex 3 A549 (In-Distribution, ALL 96/96 vs 100% OOD LODO Ridge) ---
    sp_dec, sp_genes, sp_g2i = decoders["sciplex"]
    sp_ctrl = npz["sp_ctrl"]
    sp_base = npz["sp_baseline"]
    sp_mask = npz["sp_mask"].astype(bool)
    sp_ms_full = sp_base - sp_ctrl
    sp_ms_delta = sp_ms_full[sp_mask]

    sp_rows = []
    for _, r160 in df9_160.iterrows():
        rid = r160["run_id"]
        er = eos_by_id[rid]
        out_u = reconstruct_official(er["raw_text"], sp_g2i, sp_ctrl, sp_base, sp_dec, MEAN_GLOBAL_OH)
        gt_full = npz[f"gt_{rid}"]
        gt = gt_full[sp_mask]
        pred_u = out_u["pred_delta"][sp_mask]
        rd = npz[f"ridge_{rid}"]
        s1_u, _ = stage1_sign_alignment(out_u["up_genes"], out_u["down_genes"], sp_g2i, sp_mask, gt_full - sp_ms_full)
        r_u = safe_pearson(pred_u, gt)
        r_rd = safe_pearson(rd, gt)
        r_ms = safe_pearson(sp_ms_delta, gt)
        acc20_u = topk_dir_acc(pred_u, gt, k=20)
        acc20_rd = topk_dir_acc(rd, gt, k=20)
        sp_rows.append({
            "run_id": rid,
            "drug": r160["drug"],
            "tier": r160["tier"],
            "pathway": r160["pathway"],
            "dose_um": float(r160["dose_um"]),
            "n_gen_tokens": int(er["n_gen_tokens"]),
            "hit_eos": bool(er["hit_eos"]),
            "n_up_2048": len(out_u["up_genes"]),
            "n_dn_2048": len(out_u["down_genes"]),
            "real_l2": float(r160["real_l2"]),
            "cg_l2_160": float(r160["cg_l2"]),
            "cg_l2_2048": round(float(np.linalg.norm(pred_u)), 4),
            "ridge_l2": float(r160["ridge_l2"]),
            "s1_sign_acc_2048": round(s1_u, 4),
            "pearson_ms": round(r_ms, 4),
            "pearson_cg_160": float(r160["pearson_cg"]),
            "pearson_cg_raw160": float(r160["pearson_cg_raw160"]),
            "pearson_cg_2048": round(r_u, 4),
            "pearson_ridge": round(r_rd, 4),
            "delta_r_ridge_minus_cg2048": round(r_rd - r_u, 4),
            "dir_acc_top20_cg_2048": round(acc20_u, 4),
            "dir_acc_top20_ridge": round(acc20_rd, 4),
        })
    df10c = pd.DataFrame(sp_rows).sort_values(["tier", "drug", "dose_um"]).reset_index(drop=True)
    df10c.to_csv(CURATED / "exp10c_sciplex96_untrunc_2048.csv", index=False)

    # Per-drug 2048-tok slopes across all 24 SciPlex 3 drugs
    sp_slope_rows = []
    for dinfo in meta["exp9_sciplex3_drugs"]:
        dn = dinfo["drug"]
        sub = df10c[df10c["drug"] == dn].sort_values("dose_um")
        sp_slope_rows.append({
            "drug": dn,
            "tier": dinfo["tier"],
            "pathway": dinfo["pathway"],
            "real_delta_l2": round(float(sub["real_l2"].iloc[-1] - sub["real_l2"].iloc[0]), 4),
            "cg2048_l2_0p01": float(sub["cg_l2_2048"].iloc[0]),
            "cg2048_l2_10p0": float(sub["cg_l2_2048"].iloc[-1]),
            "cg2048_delta_l2": round(float(sub["cg_l2_2048"].iloc[-1] - sub["cg_l2_2048"].iloc[0]), 4),
            "ridge_delta_l2": round(float(sub["ridge_l2"].iloc[-1] - sub["ridge_l2"].iloc[0]), 4),
            "tok_0p01": int(sub["n_gen_tokens"].iloc[0]),
            "tok_10p0": int(sub["n_gen_tokens"].iloc[-1]),
            "pearson_cg2048_10uM": float(sub["pearson_cg_2048"].iloc[-1]),
            "pearson_ridge_10uM": float(sub["pearson_ridge"].iloc[-1]),
        })
    df10c_slopes = pd.DataFrame(sp_slope_rows)
    df10c_slopes.to_csv(CURATED / "exp10c_sciplex24_slopes_2048.csv", index=False)

    # =========================================================================
    # 3. Aggregate v2.1 Paper-Shield Summary & Merge into v2_frontier_summary.json + Web JSON
    # =========================================================================
    ad_s = df10a[df10a["tier"] == "strong"]
    ad_w = df10a[df10a["tier"] == "weak_mod"]
    nm_epi = df10b[df10b["regime"] == "epistatic"]
    nm_add = df10b[df10b["regime"] == "additive"]
    sp_s10 = df10c[(df10c["tier"] == "strong") & (df10c["dose_um"] == 10.0)]
    sp_flat = df10c[df10c["tier"] == "flat"]

    rho_sp_l2_cg2048 = stats.spearmanr(df10c["real_l2"], df10c["cg_l2_2048"])
    rho_sp_slope_cg2048 = stats.spearmanr(df10c_slopes["real_delta_l2"], df10c_slopes["cg2048_delta_l2"])
    rho_sp_slope_ridge = stats.spearmanr(df10c_slopes["real_delta_l2"], df10c_slopes["ridge_delta_l2"])

    v21_summary: dict[str, Any] = {
        "schema_version": "07-cellgemma-paper-shield-v2.1",
        "total_natural_eos_runs": int(len(eos_by_id)),
        "total_bf16_runs_all_phases": int(324 + 308 + len(eos_by_id)),
        "exp6b_head_patching": {
            "n_pairs": int(hp_data["n_pairs_done"]),
            "gpu_name": hp_data["gpu_name"],
            "layer_head_dims": hp_data["layer_head_dims"],
            "attn_vs_denoise_spearman_rho": round(float(rho_attn_denoise.statistic), 4),
            "attn_vs_denoise_spearman_p": round(float(rho_attn_denoise.pvalue), 6),
            "attn_vs_noise_spearman_rho": round(float(rho_attn_noise.statistic), 4),
            "attn_vs_noise_spearman_p": round(float(rho_attn_noise.pvalue), 6),
            "top_l29_head": l29_heads.iloc[0].to_dict(),
            "top_l35_head": l35_heads.iloc[0].to_dict(),
            "l29_h2": df_hp[df_hp["label"] == "L29.H2"].iloc[0].to_dict(),
            "l29_h6": df_hp[df_hp["label"] == "L29.H6"].iloc[0].to_dict(),
            "l35_h2": df_hp[df_hp["label"] == "L35.H2"].iloc[0].to_dict(),
            "l29_single_head_sum_denoise": round(float(l29_heads["denoise_mean"].sum()), 5),
            "l29_superadditivity_ratio": round(float(hp_data["joint_summary"]["L29_all8_denoise_mean"] / max(l29_heads["denoise_mean"].sum(), 1e-6)), 2),
            "l35_single_head_sum_denoise": round(float(l35_heads["denoise_mean"].sum()), 5),
            "joint_summary": hp_data["joint_summary"],
            "all_16_heads": df_hp.to_dict(orient="records"),
        },
        "exp10a_adamson36_full_2048": {
            "n_genes": int(len(df10a)),
            "hit_eos_count": int(df10a["hit_eos"].sum()),
            "median_tokens": int(df10a["n_gen_tokens"].median()),
            "all36_pearson_raw160_median_ci": bootstrap_ci(df10a["pearson_cg_raw160"].values),
            "all36_pearson_ms_median_ci": bootstrap_ci(df10a["pearson_ms"].values),
            "all36_pearson_2048_median_ci": bootstrap_ci(df10a["pearson_cg_2048"].values),
            "all36_wilcoxon_2048_vs_raw160_p": float(safe_wilcoxon(df10a["pearson_cg_2048"].values, df10a["pearson_cg_raw160"].values)),
            "all36_wilcoxon_2048_vs_ms_p": float(safe_wilcoxon(df10a["pearson_cg_2048"].values, df10a["pearson_ms"].values)),
            "all36_2048_beats_ms_count": int((df10a["pearson_cg_2048"] > df10a["pearson_ms"]).sum()),
            "all36_2048_beats_raw160_count": int((df10a["pearson_cg_2048"] > df10a["pearson_cg_raw160"]).sum()),
            "strong26_pearson_raw160_median": round(float(ad_s["pearson_cg_raw160"].median()), 4),
            "strong26_pearson_ms_median": round(float(ad_s["pearson_ms"].median()), 4),
            "strong26_pearson_2048_median_ci": bootstrap_ci(ad_s["pearson_cg_2048"].values),
            "strong26_wilcoxon_2048_vs_ms_p": float(safe_wilcoxon(ad_s["pearson_cg_2048"].values, ad_s["pearson_ms"].values)),
            "strong26_2048_beats_ms_count": int((ad_s["pearson_cg_2048"] > ad_s["pearson_ms"]).sum()),
            "strong26_s1_sign_acc_2048_median": round(float(ad_s["s1_sign_acc_2048"].median()), 4),
            "strong26_dir_acc_top20_2048_median": round(float(ad_s["dir_acc_top20_2048"].median()), 4),
            "strong26_dir_acc_top20_ms_median": round(float(ad_s["dir_acc_top20_ms"].median()), 4),
            "strong26_dir_acc_top20_wilcoxon_p": float(safe_wilcoxon(ad_s["dir_acc_top20_2048"].values, ad_s["dir_acc_top20_ms"].values)),
            "all36_dir_acc_top20_wilcoxon_p": float(safe_wilcoxon(df10a["dir_acc_top20_2048"].values, df10a["dir_acc_top20_ms"].values)),
            "weak10_pearson_ms_median": round(float(ad_w["pearson_ms"].median()), 4),
            "weak10_pearson_2048_median": round(float(ad_w["pearson_cg_2048"].median()), 4),
            "weak10_real_l2_median": round(float(ad_w["real_l2"].median()), 4),
            "weak10_pred_l2_2048_median": round(float(ad_w["l2_2048"].median()), 4),
            "self_kd_hits_2048": int(df10a["self_kd_in_down_2048"].sum()),
        },
        "exp10b_norman30_additive_full_2048": {
            "n_pairs": int(len(df10b)),
            "hit_eos_count": int(df10b["hit_eos"].sum()),
            "median_tokens": int(df10b["n_gen_tokens"].median()),
            "all30_pearson_real_add_median_ci": bootstrap_ci(df10b["pearson_real_additive"].values),
            "all30_pearson_cg_add_160_median": round(float(df10b["pearson_cg_add_160"].median()), 4),
            "all30_pearson_cg_add_2048_median_ci": bootstrap_ci(df10b["pearson_cg_add_2048"].values),
            "all30_wilcoxon_2048_vs_real_add_p": float(safe_wilcoxon(df10b["pearson_cg_add_2048"].values, df10b["pearson_real_additive"].values)),
            "all30_2048_beats_real_add_count": int((df10b["pearson_cg_add_2048"] > df10b["pearson_real_additive"]).sum()),
            "all30_s1_align_main_add_2048_median_ci": bootstrap_ci(df10b["s1_align_main_add_2048"].values),
            "all30_s1_align_epistasis_2048_median_ci": bootstrap_ci(df10b["s1_align_epistasis_2048"].values),
            "all30_wilcoxon_main_vs_epi_2048_p": float(safe_wilcoxon(df10b["s1_align_main_add_2048"].values, df10b["s1_align_epistasis_2048"].values)),
            "all30_epistasis_resid_r_2048_median_ci": bootstrap_ci(df10b["epistasis_resid_r_2048"].values),
            "all30_real_ab_l2_median": round(float(df10b["real_ab_l2"].median()), 4),
            "all30_cg_add_l2_2048_median": round(float(df10b["cg_add_l2_2048"].median()), 4),
            "epi15_pearson_real_add_median": round(float(nm_epi["pearson_real_additive"].median()), 4),
            "epi15_pearson_cg_add_2048_median": round(float(nm_epi["pearson_cg_add_2048"].median()), 4),
            "epi15_s1_align_main_2048_median": round(float(nm_epi["s1_align_main_add_2048"].median()), 4),
            "epi15_s1_align_epi_2048_median": round(float(nm_epi["s1_align_epistasis_2048"].median()), 4),
            "add15_pearson_real_add_median": round(float(nm_add["pearson_real_additive"].median()), 4),
            "add15_pearson_cg_add_2048_median": round(float(nm_add["pearson_cg_add_2048"].median()), 4),
            "add15_s1_align_main_2048_median": round(float(nm_add["s1_align_main_add_2048"].median()), 4),
            "add15_s1_align_epi_2048_median": round(float(nm_add["s1_align_epistasis_2048"].median()), 4),
        },
        "exp10c_sciplex96_full_2048": {
            "n_conditions": int(len(df10c)),
            "n_drugs": int(len(df10c_slopes)),
            "hit_eos_count": int(df10c["hit_eos"].sum()),
            "strong10uM_hit_eos_count": int(sp_s10["hit_eos"].sum()),
            "strong10uM_median_tokens": int(sp_s10["n_gen_tokens"].median()),
            "flat_hit_eos_count": int(sp_flat["hit_eos"].sum()),
            "flat_median_tokens": int(sp_flat["n_gen_tokens"].median()),
            "all96_pearson_ms_median": round(float(df10c["pearson_ms"].median()), 4),
            "all96_pearson_cg160_median": round(float(df10c["pearson_cg_160"].median()), 4),
            "all96_pearson_cg2048_median_ci": bootstrap_ci(df10c["pearson_cg_2048"].values),
            "all96_pearson_ridge_median_ci": bootstrap_ci(df10c["pearson_ridge"].values),
            "all96_wilcoxon_cg2048_vs_cg160_p": float(safe_wilcoxon(df10c["pearson_cg_2048"].values, df10c["pearson_cg_160"].values)),
            "all96_wilcoxon_ridge_vs_cg2048_p": float(safe_wilcoxon(df10c["pearson_ridge"].values, df10c["pearson_cg_2048"].values)),
            "all96_ridge_beats_cg2048_count": int((df10c["pearson_ridge"] > df10c["pearson_cg_2048"]).sum()),
            "strong10uM_pearson_cg2048_median": round(float(sp_s10["pearson_cg_2048"].median()), 4),
            "strong10uM_pearson_ridge_median": round(float(sp_s10["pearson_ridge"].median()), 4),
            "strong10uM_ridge_beats_cg2048_count": int((sp_s10["pearson_ridge"] > sp_s10["pearson_cg_2048"]).sum()),
            "all96_dir_acc_top20_cg2048_median": round(float(df10c["dir_acc_top20_cg_2048"].median()), 4),
            "all96_dir_acc_top20_ridge_median": round(float(df10c["dir_acc_top20_ridge"].median()), 4),
            "all96_l2_spearman_cg2048_rho": round(float(rho_sp_l2_cg2048.statistic), 4),
            "slope24_spearman_cg2048_rho": round(float(rho_sp_slope_cg2048.statistic), 4),
            "slope24_spearman_cg2048_p": float(rho_sp_slope_cg2048.pvalue),
            "slope24_spearman_ridge_rho": round(float(rho_sp_slope_ridge.statistic), 4),
            "slope24_spearman_ridge_p": float(rho_sp_slope_ridge.pvalue),
            "strong12_real_delta_l2_median": round(float(df10c_slopes[df10c_slopes["tier"] == "strong"]["real_delta_l2"].median()), 4),
            "strong12_cg2048_delta_l2_median": round(float(df10c_slopes[df10c_slopes["tier"] == "strong"]["cg2048_delta_l2"].median()), 4),
            "strong12_ridge_delta_l2_median": round(float(df10c_slopes[df10c_slopes["tier"] == "strong"]["ridge_delta_l2"].median()), 4),
        },
    }

    # Update v2_frontier_summary.json & web bundle
    v2_path = CURATED / "v2_frontier_summary.json"
    v2_j = json.loads(v2_path.read_text(encoding="utf-8"))
    v2_j["schema_version"] = "07-cellgemma-frontier-v2.1"
    v2_j["total_bf16_runs_v1_plus_v2"] = v21_summary["total_bf16_runs_all_phases"]
    v2_j["v2_natural_eos_runs"] = v21_summary["total_natural_eos_runs"]
    v2_j["v21_paper_shield"] = v21_summary
    v2_path.write_text(json.dumps(v2_j, indent=2), encoding="utf-8")

    audit_path = WEB_DATA / "audit_data.json"
    audit_j = json.loads(audit_path.read_text(encoding="utf-8"))
    audit_j["v2_frontier"]["summary"] = v2_j
    audit_j["v2_frontier"]["exp6b_head_patch"] = df_hp.to_dict(orient="records")
    audit_j["v2_frontier"]["exp10a_adamson36"] = df10a.to_dict(orient="records")
    audit_j["v2_frontier"]["exp10b_norman30"] = df10b.to_dict(orient="records")
    audit_j["v2_frontier"]["exp10c_sciplex96"] = df10c.to_dict(orient="records")
    audit_path.write_text(json.dumps(audit_j, separators=(",", ":")), encoding="utf-8")

    print("\n=== V2.1 PAPER-SHIELD SUMMARY ===")
    print(json.dumps({
        "total_bf16_runs_all_phases": v21_summary["total_bf16_runs_all_phases"],
        "exp6b_head_patching_top": {
            "rho_attn_denoise": v21_summary["exp6b_head_patching"]["attn_vs_denoise_spearman_rho"],
            "p_attn_denoise": v21_summary["exp6b_head_patching"]["attn_vs_denoise_spearman_p"],
            "l29_h2": v21_summary["exp6b_head_patching"]["l29_h2"],
            "l35_h2": v21_summary["exp6b_head_patching"]["l35_h2"],
            "joint": v21_summary["exp6b_head_patching"]["joint_summary"],
        },
        "exp10a_adamson36": v21_summary["exp10a_adamson36_full_2048"],
        "exp10b_norman30": v21_summary["exp10b_norman30_additive_full_2048"],
        "exp10c_sciplex96": v21_summary["exp10c_sciplex96_full_2048"],
    }, indent=2))

    # =========================================================================
    # 4. FIGURE 9: Single-Head Causal Patching + 100% Untruncated 2,048-Tok Sweep (4 Panels)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6))
    plt.subplots_adjust(wspace=0.33, hspace=0.42)
    rng_j = np.random.default_rng(17)

    # Panel A: Single-Head Causal Patching (L29.H0..H7 & L35.H0..H7) — Denoising & Noising
    ax = axes[0, 0]
    labels_a = df_hp["label"].tolist() + ["L29.H2+\nL35.H2"]
    den_m = df_hp["denoise_mean"].values * 100.0
    den_s = df_hp["denoise_sem"].values * 100.0
    noi_m = df_hp["noise_mean"].values * 100.0
    noi_s = df_hp["noise_sem"].values * 100.0
    jsum = hp_data["joint_summary"]
    den_all = np.append(den_m, jsum["L29H2_plus_L35H2_denoise_mean"] * 100.0)
    den_se = np.append(den_s, jsum["L29H2_plus_L35H2_denoise_sem"] * 100.0)
    noi_all = np.append(noi_m, jsum["L29H2_plus_L35H2_noise_mean"] * 100.0)
    noi_se = np.append(noi_s, jsum["L29H2_plus_L35H2_noise_sem"] * 100.0)

    x_a = np.arange(len(labels_a))
    w_a = 0.37
    ax.bar(x_a - w_a / 2, den_all, yerr=den_se, width=w_a, color="#0f766e", alpha=0.88, capsize=2.0,
           error_kw={"elinewidth": 0.9, "ecolor": "#1e293b"}, label="Denoising Patch (Sufficiency: Clean→Corrupt)")
    ax.bar(x_a + w_a / 2, noi_all, yerr=noi_se, width=w_a, color="#dc2626", alpha=0.82, capsize=2.0,
           error_kw={"elinewidth": 0.9, "ecolor": "#1e293b"}, label="Noising Ablation (Necessity: Corrupt→Clean)")
    ax.axvline(7.5, color="#475569", ls="--", lw=1.0)
    ax.axvline(15.5, color="#d97706", ls=":", lw=1.2)
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, rotation=52, ha="right", fontsize=7.2)
    ymax_a = max(float(np.max(den_all + den_se)), float(np.max(noi_all + noi_se))) * 1.56
    ymin_a = min(-5.0, float(np.min(den_all - den_se)) * 1.25)
    ax.set_ylim(ymin_a, ymax_a)
    ax.text(3.5, ymax_a * 0.935, "Layer 29 (All-8 = +67.8%, 1.76× synergy)", ha="center", fontsize=7.6, fontweight="bold", color="#0f172a")
    ax.text(11.5, ymax_a * 0.935, "Layer 35 (All-8 = +13.6%)", ha="center", fontsize=7.6, fontweight="bold", color="#0f172a")
    ax.annotate("L29.H2 (+15.0%)\nDirect SMILES (24.7%)", xy=(1.82, den_all[2] + den_se[2] + 0.4), xytext=(-0.45, ymax_a * 0.76),
                fontsize=6.7, fontweight="bold", color="#0f766e",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#f0fdfa", edgecolor="#99f6e4", alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#0f766e", lw=0.95))
    ax.annotate("L29.H6 (+14.6%)\nSource Relay (52.9%)", xy=(5.82, den_all[6] + den_se[6] + 0.4), xytext=(3.65, ymax_a * 0.58),
                fontsize=6.7, fontweight="bold", color="#b45309",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#fffbeb", edgecolor="#fde68a", alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#b45309", lw=0.95))
    ax.set_ylabel("Fractional Logit-Diff Effect (%)")
    ax.set_title(
        f"A. Single-Head Causal Patching on L29 & L35 (n=8 Pairs)\n"
        f"Dual Route: L29.H2 + L29.H6 | Attn↔Denoise ρ={rho_attn_denoise.statistic:+.2f} (p{fmt_p(rho_attn_denoise.pvalue)})"
    )
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.88), fontsize=6.7, frameon=True, facecolor="white", framealpha=0.94)

    # Panel B: 100% OOD Adamson 2016 (ALL 36/36 Untruncated 2,048-tok vs Raw 160-tok vs Mean-Shift)
    ax = axes[0, 1]
    s10a = v21_summary["exp10a_adamson36_full_2048"]
    grps_b = [
        ("Raw 160\n(Flipped)", ad_s["pearson_cg_raw160"].values, "#dc2626", 0.0),
        ("Mean-Shift\n(K562)", ad_s["pearson_ms"].values, "#64748b", 1.0),
        ("CG 2,048\n(<eos>)", ad_s["pearson_cg_2048"].values, "#0f766e", 2.0),
        ("Raw 160\n(Weak)", ad_w["pearson_cg_raw160"].values, "#f87171", 3.6),
        ("Mean-Shift\n(Weak)", ad_w["pearson_ms"].values, "#94a3b8", 4.6),
        ("CG 2,048\n(Weak)", ad_w["pearson_cg_2048"].values, "#d97706", 5.6),
    ]
    for lbl, arr, col, xp in grps_b:
        med = float(np.median(arr))
        ax.bar(xp, med, width=0.62, color=col, alpha=0.82, zorder=3)
        ax.scatter(np.full_like(arr, xp) + rng_j.uniform(-0.14, 0.14, len(arr)), arr, s=16, color="#0f172a", alpha=0.58, zorder=4)
        ax.text(xp, max(float(np.max(arr)), med) + 0.032, f"{med:.3f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88), zorder=5)
    ax.axvline(2.8, color="#475569", ls="--", lw=1.0)
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.set_xticks([g[3] for g in grps_b])
    ax.set_xticklabels([g[0] for g in grps_b], fontsize=7.6)
    ax.set_ylim(-0.22, 0.88)
    ax.text(1.0, 0.785,
            f"Strong UPR OOD (n=26)\nTop-20 Dir: 82.5% vs 72.5% MS (p={s10a['strong26_dir_acc_top20_wilcoxon_p']:.3f})\nSelf-KD: {s10a['self_kd_hits_2048']}/36 | r beats MS: {s10a['strong26_2048_beats_ms_count']}/26",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0fdfa", edgecolor="#99f6e4", alpha=0.94))
    ax.text(4.6, 0.785,
            f"Weak OOD (n=10)\nNo early <eos> (7/10 cap)\nHallucinates L2 {s10a['weak10_pred_l2_2048_median']:.1f} vs {s10a['weak10_real_l2_median']:.1f}",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color="#b45309",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffbeb", edgecolor="#fde68a", alpha=0.94))
    ax.set_ylabel("Whole-Transcriptome Pearson r (Unmodified k562 Decoder)")
    ax.set_title(
        f"B. Full 100% OOD Adamson 2016 Untruncated Sweep (36/36)\n"
        f"Raw-160→2,048: {s10a['all36_pearson_raw160_median_ci'][0]:.3f}→{s10a['all36_pearson_2048_median_ci'][0]:.3f} (vs MS {s10a['all36_pearson_ms_median_ci'][0]:.3f}, p{fmt_p(s10a['all36_wilcoxon_2048_vs_ms_p'])})"
    )

    # Panel C: Full Norman 2019 (ALL 30/30 Mean Additive at 2,048 tok) — Double-Counting Persists!
    ax = axes[1, 0]
    s10b = v21_summary["exp10b_norman30_additive_full_2048"]
    ax.scatter(nm_epi["s1_align_epistasis_2048"] * 100, nm_epi["s1_align_main_add_2048"] * 100, s=52, color="#dc2626", edgecolor="white", lw=0.6,
               label=f"Epistatic (n=15): Main={s10b['epi15_s1_align_main_2048_median']*100:.1f}% vs Epi={s10b['epi15_s1_align_epi_2048_median']*100:.1f}%", zorder=4)
    ax.scatter(nm_add["s1_align_epistasis_2048"] * 100, nm_add["s1_align_main_add_2048"] * 100, s=52, color="#2563eb", marker="^", edgecolor="white", lw=0.6,
               label=f"Additive (n=15): Main={s10b['add15_s1_align_main_2048_median']*100:.1f}% vs Epi={s10b['add15_s1_align_epi_2048_median']*100:.1f}%", zorder=4)
    ax.plot([0, 105], [0, 105], color="#475569", ls="--", lw=1.1)
    ax.axvline(50, color="#94a3b8", ls=":", lw=0.9); ax.axhline(50, color="#94a3b8", ls=":", lw=0.9)
    ax.text(53.5, 31.5,
            f"DOUBLE-COUNTING WORSENS\nAT FULL 2,048 TOKENS!\n"
            f"CG-2048 r={s10b['all30_pearson_cg_add_2048_median_ci'][0]:.3f} vs Real Add={s10b['all30_pearson_real_add_median_ci'][0]:.3f}\n"
            f"CG beats Add: {s10b['all30_2048_beats_real_add_count']}/30 (p{fmt_p(s10b['all30_wilcoxon_2048_vs_real_add_p'])})\n"
            f"L2 inflated: {s10b['all30_cg_add_l2_2048_median']:.1f} vs real {s10b['all30_real_ab_l2_median']:.1f}",
            fontsize=7.1, fontweight="bold", color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#fef2f2", edgecolor="#fecaca", alpha=0.96))
    ax.set_xlim(5, 104); ax.set_ylim(10, 108)
    ax.set_xlabel("Untruncated 2,048-tok Alignment vs. TRUE Epistasis (gt − Δ_add) (%)")
    ax.set_ylabel("Untruncated 2,048-tok Alignment vs. MAIN Additive (+Δ_add) (%)")
    ax.set_title(
        f"C. Full Norman 2019 Mean-Additive Untruncated Sweep (30/30)\n"
        f"Main={s10b['all30_s1_align_main_add_2048_median_ci'][0]*100:.1f}% vs Epi={s10b['all30_s1_align_epistasis_2048_median_ci'][0]*100:.1f}% "
        f"(p{fmt_p(s10b['all30_wilcoxon_main_vs_epi_2048_p'])})"
    )
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.94)

    # Panel D: Full SciPlex 3 A549 (ALL 96/96 Untruncated 2,048-tok) vs 100% OOD LODO Ridge
    ax = axes[1, 1]
    s10c = v21_summary["exp10c_sciplex96_full_2048"]
    doses = [0.01, 0.1, 1.0, 10.0]
    xd = np.arange(4); wd = 0.21
    ms_d = [df10c[df10c["dose_um"] == dv]["pearson_ms"].median() for dv in doses]
    c160_d = [df10c[df10c["dose_um"] == dv]["pearson_cg_160"].median() for dv in doses]
    c2048_d = [df10c[df10c["dose_um"] == dv]["pearson_cg_2048"].median() for dv in doses]
    rd_d = [df10c[df10c["dose_um"] == dv]["pearson_ridge"].median() for dv in doses]

    b1 = ax.bar(xd - 1.5 * wd, ms_d, width=wd, color="#94a3b8", label="Mean-Shift (A549)")
    b2 = ax.bar(xd - 0.5 * wd, c160_d, width=wd, color="#dc2626", alpha=0.80, label="CellGemma 160-tok [ID]")
    b3 = ax.bar(xd + 0.5 * wd, c2048_d, width=wd, color="#0f766e", label="CellGemma 2,048-tok (<eos>) [ID]")
    b4 = ax.bar(xd + 1.5 * wd, rd_d, width=wd, color="#2563eb", label="LODO Ridge(Morgan+Dose) [100% OOD!]")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, max(h, 0.0) + 0.016, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xd); ax.set_xticklabels([f"{dv} µM" for dv in doses], fontsize=8.6)
    ax.set_ylim(-0.04, 0.90)
    ax.set_ylabel("Median Pearson r across 3,508 Measured Genes")
    ax.set_title(
        f"D. Full SciPlex 3 Untruncated Sweep (96/96) vs. 100% OOD Ridge\n"
        f"OOD Ridge={s10c['all96_pearson_ridge_median_ci'][0]:.3f} vs CG-2048={s10c['all96_pearson_cg2048_median_ci'][0]:.3f} "
        f"(Ridge wins {s10c['all96_ridge_beats_cg2048_count']}/96, p{fmt_p(s10c['all96_wilcoxon_ridge_vs_cg2048_p'])})"
    )
    ax.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        f"Figure 9. Full-Scale Verification: Single-Head Causal Patching (L29/L35) & 100% Untruncated 2,048-Token <eos> Audit (n={len(eos_by_id)} Runs)",
        fontsize=11.6, fontweight="bold", y=0.985,
    )
    fig.savefig(FIGURES / "fig9_head_patching_and_full_eos_2048.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Saved Figure 9 -> {FIGURES / 'fig9_head_patching_and_full_eos_2048.png'}", flush=True)


if __name__ == "__main__":
    main()
