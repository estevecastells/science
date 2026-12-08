#!/usr/bin/env python3
"""Step 07 (v2.0) — Complete Statistical Analysis, Official Stage-2 Reconstruction,
Stage-2 Truncation Sign-Inversion Audit, Untruncated Natural-<eos> Control Analysis,
Web-Bundle Upgrade, and Publication Figure Generation (Figures 5–8) for Investigation 07.

Analyzes ALL v2.0 frontier benchmarks alongside the Phase-1 audit (324 + 308 + 22 = 654
native unquantized bfloat16 GPU runs + 42-layer white-box mechanistic interpretability):
  - Exp 6 (White-Box 42-Layer Mechanistic Interpretability on L4 GPU, native BF16):
      6A: 42-layer single-layer attention denoising & cumulative residual patching + global
          attention-span knockouts (8 cross-class FDA pairs spanning all 8 classes)
      6B: Exact 56-head global attention attribution across all 40 FDA drugs
      6C: 42-layer stereochemistry (@ <-> @@ vs achiral C) autopsy across 9 FDA pairs
      6D: 42-layer strict Leave-One-Drug-Out CV Ridge concentration probe + Stage-1 shift
      6E: Causal Source-gene ambient-RNA ablation autopsy of CD3+ T-cell +IGKC hallucination
      6F: Stage-2 BatchNorm1d Truncation Sign-Inversion Audit across all 5 official decoders
  - Exp 7 (TRUE 100% ZERO-LEAKAGE OOD WET-LAB BENCHMARK — Adamson et al., Cell 2016):
      7A: n=36 unique K562 CRISPRi knockdowns (exact S=12,142, official k562 decoder)
          evaluating Pure Stage-1 Sign Accuracy, Raw-160 Stage-2, & BN-Calibrated Stage-2
      7B: 3-branch UPR 2^3=8-arm factorial (ATF6 x EIF2AK3 x ERN1) under Global & Additive
      7C: Causal 2x2 Gene-Symbol vs. STRING-KG Interactome Swap on 12 K562 CRISPRi genes
  - Exp 8 (EXPLICITLY LABELED IN-DISTRIBUTION AUDIT — Norman et al., Science 2019):
      8A: 33 constituent singles + 30 double-gene pairs (15 most epistatic + 15 additive;
          exact S=12,441, official norman decoder incl. trained Mean Additive slot 6),
          exposing Mean-Additive main-effect double-counting vs true epistasis buffering
      8B: Causal 2x2 Gene-Symbol vs. STRING-KG Interactome Swap on 12 Norman CRISPRa TFs
  - Exp 9 (EXPLICITLY LABELED IN-DISTRIBUTION AUDIT — SciPlex 3, Science 2020, A549):
      24 multi-pathway drugs x 4 real doses (0.01-10 uM = 96 runs; exact S=1,063, official
      sciplex decoder) vs Mean-Shift AND strict Leave-One-Drug-Out Ridge(Morgan-2048 + dose)
  - Exp 10 (Untruncated Natural-<eos> Calibration Control, max_new_tokens=2048, n=22 runs):
      Direct 160-tok vs 2048-tok untruncated evaluation across Tahoe dose, SciPlex 3 dose,
      Adamson 100% OOD, and Norman singles/doubles.

Strict computational research software only — never clinical advice.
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
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
REPO_ROOT = ROOT.parent
CURATED = ROOT / "data" / "curated"
FIGURES = ROOT / "figures"
WEB_DATA = REPO_ROOT / "docs" / "cellgemma-audit" / "data"
FIGURES.mkdir(parents=True, exist_ok=True)
WEB_DATA.mkdir(parents=True, exist_ok=True)

ENGINE_DIR = REPO_ROOT / "06-mrgprx2-virtual-screen" / "scripts"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
import cellgemma_engine as cg

CACHE_DIR = cg.DEFAULT_CACHE_DIR
GLOBAL_LAYERS = [5, 11, 17, 23, 29, 35, 41]
MEAN_GLOBAL_OH = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
MEAN_ADDITIVE_OH = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.1,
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


def safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def safe_wilcoxon(x: np.ndarray, y: np.ndarray, alternative: str = "two-sided") -> float:
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) < 3 or np.allclose(d, 0.0):
        return 1.0
    try:
        return float(stats.wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue)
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


def topk_metrics(pred_delta: np.ndarray, gt_delta: np.ndarray, k: int = 20) -> tuple[float, float]:
    gt = np.asarray(gt_delta, dtype=np.float64)
    pr = np.asarray(pred_delta, dtype=np.float64)
    k_eff = min(k, gt.size)
    top_idx = np.argsort(np.abs(gt))[::-1][:k_eff]
    r_top = safe_pearson(pr[top_idx], gt[top_idx])
    dir_acc = float(np.mean(np.sign(pr[top_idx]) == np.sign(gt[top_idx])))
    return r_top, dir_acc


def stage1_sign_alignment(
    up: list[str],
    down: list[str],
    g2i: dict[str, int],
    mask: np.ndarray,
    target_vec_full: np.ndarray,
) -> tuple[float, int]:
    """Fraction of Stage-1 emitted +GENE/-GENE tokens (within measured mask) matching sign(target_vec_full)."""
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


def reconstruct_with_task_oh(
    raw_text: str,
    genes: list[str],
    gene_to_idx: dict[str, int],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: cg.NumpyExpressionDecoder,
    task_oh: list[float],
    use_bn_len: bool = False,
) -> dict[str, Any]:
    up, down, _, _ = cg.parse_residual_tokens(raw_text, gene_to_idx)
    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up or down:
        n_up = float(decoder.bn_mean[2]) if use_bn_len else float(len(up))
        n_dn = float(decoder.bn_mean[3]) if use_bn_len else float(len(down))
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
        "pred_expr": pred_expr,
        "pred_delta": pred_delta,
    }


def fmt_p(p: float) -> str:
    if p < 1e-15:
        return "<1e-15"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def main() -> None:
    setup_mpl()

    mech = json.loads((CURATED / "mech_interp_42layers.json").read_text(encoding="utf-8"))
    meta = json.loads((CURATED / "wetlab_meta.json").read_text(encoding="utf-8"))
    npz = np.load(CURATED / "wetlab_ground_truth.npz", allow_pickle=True)
    with gzip.open(CURATED / "wetlab_manifest.json.gz", "rt", encoding="utf-8") as fh:
        w_manifest = json.load(fh)
    runs_by_id = {r["run_id"]: r for r in w_manifest["runs"]}

    raw_recs: dict[str, dict[str, Any]] = {}
    for line in (CURATED / "wetlab_bf16_results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            raw_recs[rec["run_id"]] = rec
    assert len(raw_recs) == len(runs_by_id) == 308, f"Expected 308 wet-lab runs, got {len(raw_recs)}"

    # Load all 5 official Stage-2 decoders
    decoders: dict[str, tuple[cg.NumpyExpressionDecoder, list[str], dict[str, int]]] = {}
    for dname in ("tahoe", "parse", "k562", "norman", "sciplex"):
        dec, md = cg.NumpyExpressionDecoder.from_dir(CACHE_DIR / "decoders" / dname)
        genes = list(md.keys())
        g2i = {g: i for i, g in enumerate(genes)}
        decoders[dname] = (dec, genes, g2i)

    # =========================================================================
    # EXP 6F: Stage-2 BatchNorm1d Truncation Sign-Inversion Audit (All 5 Official Decoders)
    # =========================================================================
    trunc_rows = []
    probe_ranks = [0, 5, 10, 15, 20, 30, 39]
    for dname in ("tahoe", "parse", "k562", "norman", "sciplex"):
        dec, _, _ = decoders[dname]
        for mode, nu, nd in [("trunc_40_40", 40.0, 40.0), ("natural_bn_mean", float(dec.bn_mean[2]), float(dec.bn_mean[3]))]:
            f_up = np.array([[1.0, float(rk), nu, nd] + MEAN_GLOBAL_OH for rk in probe_ranks], dtype=np.float32)
            f_dn = np.array([[0.0, float(rk), nu, nd] + MEAN_GLOBAL_OH for rk in probe_ranks], dtype=np.float32)
            o_up = dec.forward(f_up, np.ones(len(probe_ranks), dtype=np.float32))
            o_dn = dec.forward(f_dn, np.ones(len(probe_ranks), dtype=np.float32))
            trunc_rows.append({
                "decoder": dname,
                "mode": mode,
                "n_up_in": round(nu, 1),
                "n_dn_in": round(nd, 1),
                "bn_mean_n_up": round(float(dec.bn_mean[2]), 1),
                "bn_mean_n_dn": round(float(dec.bn_mean[3]), 1),
                "up_rank0": round(float(o_up[0]), 4),
                "up_rank10": round(float(o_up[2]), 4),
                "up_rank39": round(float(o_up[-1]), 4),
                "dn_rank0": round(float(o_dn[0]), 4),
                "dn_rank39": round(float(o_dn[-1]), 4),
                "up_sign_flips_of_7": int(np.sum(o_up < 0)),
                "dn_sign_flips_of_7": int(np.sum(o_dn > 0)),
            })
    df6f = pd.DataFrame(trunc_rows)
    df6f.to_csv(CURATED / "exp6f_stage2_truncation_audit.csv", index=False)

    # =========================================================================
    # EXP 6A–6E: White-Box 42-Layer Mechanistic Interpretability Exports
    # =========================================================================
    p6a = mech["exp6a_causal_patching"]
    df6a_layers = pd.DataFrame({
        "layer": np.arange(42),
        "layer_type": ["global" if i in GLOBAL_LAYERS else "local" for i in range(42)],
        "is_kv_shared": [i >= 24 for i in range(42)],
        "attn_patch_mean": p6a["attn_patch_mean_42"],
        "attn_patch_sem": p6a["attn_patch_sem_42"],
        "resid_patch_mean": p6a["resid_patch_mean_42"],
        "resid_patch_sem": p6a["resid_patch_sem_42"],
    })
    df6a_layers.to_csv(CURATED / "exp6a_layer_patching_42.csv", index=False)
    df6a_ko = pd.DataFrame(p6a["knockout_rows"])
    df6a_ko.to_csv(CURATED / "exp6a_span_knockouts.csv", index=False)
    df6b_heads = pd.DataFrame(mech["exp6b_global_attention"]["all_56_heads"])
    df6b_heads.to_csv(CURATED / "exp6b_global_56heads.csv", index=False)

    e6c_rows = []
    for r in mech["exp6c_chirality_layers"]:
        e6c_rows.append({
            "pair_id": r["pair_id"],
            "pair_label": r["pair_label"],
            "tok_rac": r["smiles_tok_len_rac"],
            "tok_enant": r["smiles_tok_len_enant"],
            "tok_antipode": r["smiles_tok_len_antipode"],
            "delta_tok_brackets": r["smiles_tok_len_enant"] - r["smiles_tok_len_rac"],
            "jsd_antipode": round(float(r["logit_jsd_antipode"]), 6),
            "jsd_rac_vs_enant": round(float(r["logit_jsd_rac"]), 6),
            "bracket_vs_chiral_ratio": round(float(r["logit_jsd_rac"]) / max(float(r["logit_jsd_antipode"]), 1e-8), 2),
            "l29_cos_dist_antipode": round(float(r["dist_target_antipode_42"][29]), 6),
            "l41_cos_dist_antipode": round(float(r["dist_target_antipode_42"][41]), 6),
        })
    df6c = pd.DataFrame(e6c_rows)
    df6c.to_csv(CURATED / "exp6c_chirality_42layer.csv", index=False)

    p6d = mech["exp6d_dose_probing"]
    conc_r2_pad = list(p6d["lodo_ridge_r2_conc_tok_42"]) + [np.nan] * (42 - len(p6d["lodo_ridge_r2_conc_tok_42"]))
    df6d_layers = pd.DataFrame({
        "layer": np.arange(42),
        "layer_type": ["global" if i in GLOBAL_LAYERS else "local" for i in range(42)],
        "lodo_r2_target": p6d["lodo_ridge_r2_target_42"],
        "lodo_r2_conc_tok": conc_r2_pad,
    })
    df6d_layers.to_csv(CURATED / "exp6d_dose_probe_42layer.csv", index=False)
    df6d_drugs = pd.DataFrame(p6d["stage1_dose_rows"])
    df6d_drugs.to_csv(CURATED / "exp6d_stage1_dose_shift.csv", index=False)
    df6e = pd.DataFrame(mech["exp6e_tcell_igkc_autopsy"]["rows"])
    df6e.to_csv(CURATED / "exp6e_pbmc_igkc_autopsy.csv", index=False)

    pot_jsd = df6d_drugs[df6d_drugs["tier"] == "potent"]["stage1_jsd_5uM_vs_0p005uM"].values
    ben_jsd = df6d_drugs[df6d_drugs["tier"] == "benign"]["stage1_jsd_5uM_vs_0p005uM"].values
    p_s1_dose_mw = float(stats.mannwhitneyu(pot_jsd, ben_jsd, alternative="two-sided").pvalue)
    p_ko_sm_vs_name = safe_wilcoxon(df6a_ko["retain_ko_smiles_all7"].values, df6a_ko["retain_ko_name_all7"].values)
    p_ko_shared_vs_early = safe_wilcoxon(df6a_ko["retain_ko_shared4"].values, df6a_ko["retain_ko_early3"].values)

    # =========================================================================
    # EXP 7A: 100% OOD Adamson 2016 K562 CRISPRi Single Knockdowns (n=36)
    # =========================================================================
    k562_dec, k562_genes, k562_g2i = decoders["k562"]
    ad10_ctrl = npz["ad10_ctrl"]
    ad10_base = npz["ad10_baseline"]
    ad10_mask = npz["ad10_mask"].astype(bool)
    ad10_ms_full = ad10_base - ad10_ctrl
    ad10_ms_delta = ad10_ms_full[ad10_mask]
    ad10_gal4 = npz["ad10_gal4_delta"][ad10_mask]

    e7a_recons_cal: dict[str, dict[str, Any]] = {}
    e7a_rows = []
    for item in meta["exp7a_adamson_single"]:
        rid = item["run_id"]
        gene = item["gene"].upper()
        rec = raw_recs[rid]
        out_raw = reconstruct_with_task_oh(rec["raw_text"], k562_genes, k562_g2i, ad10_ctrl, ad10_base, k562_dec, MEAN_GLOBAL_OH, use_bn_len=False)
        out_cal = reconstruct_with_task_oh(rec["raw_text"], k562_genes, k562_g2i, ad10_ctrl, ad10_base, k562_dec, MEAN_GLOBAL_OH, use_bn_len=True)
        e7a_recons_cal[gene] = out_cal

        gt_full = npz[f"gt_{rid}"]
        gt = gt_full[ad10_mask]
        gt_res_full = gt_full - ad10_ms_full
        gt_res = gt - ad10_ms_delta

        cg_d_cal = out_cal["pred_delta"][ad10_mask]
        cg_d_raw = out_raw["pred_delta"][ad10_mask]
        s1_acc, n_s1_m = stage1_sign_alignment(out_cal["up_genes"], out_cal["down_genes"], k562_g2i, ad10_mask, gt_res_full)

        r_cg_cal = safe_pearson(cg_d_cal, gt)
        r_cg_raw = safe_pearson(cg_d_raw, gt)
        r_ms = safe_pearson(ad10_ms_delta, gt)
        r_gal4 = safe_pearson(ad10_gal4, gt)
        r20_cg, acc20_cg = topk_metrics(cg_d_cal, gt, k=20)
        r20_ms, acc20_ms = topk_metrics(ad10_ms_delta, gt, k=20)
        _, acc20_gal4 = topk_metrics(ad10_gal4, gt, k=20)
        nz = ad10_mask & (out_cal["residual_vec"] != 0)
        r_on_emitted = safe_pearson(out_cal["residual_vec"][nz], gt_res_full[nz]) if nz.sum() >= 3 else 0.0
        cos_res = safe_cosine(out_cal["residual_vec"][ad10_mask], gt_res)
        self_kd_hit = gene in set(out_cal["down_genes"])

        e7a_rows.append({
            "run_id": rid,
            "gene": gene,
            "tier": item["tier"],
            "n_cells": int(item["n_cells"]),
            "n_valid_degs": int(out_cal["n_valid_degs"]),
            "real_l2": round(float(np.linalg.norm(gt)), 4),
            "pred_l2": round(float(np.linalg.norm(cg_d_cal)), 4),
            "ms_l2": round(float(np.linalg.norm(ad10_ms_delta)), 4),
            "pearson_cg": round(r_cg_cal, 4),
            "pearson_cg_raw160": round(r_cg_raw, 4),
            "pearson_ms": round(r_ms, 4),
            "delta_r_cg_minus_ms": round(r_cg_cal - r_ms, 4),
            "pearson_gal4": round(r_gal4, 4),
            "s1_sign_acc": round(s1_acc, 4),
            "s1_n_measured": int(n_s1_m),
            "r_on_emitted_degs": round(r_on_emitted, 4),
            "pearson_top20_cg": round(r20_cg, 4),
            "pearson_top20_ms": round(r20_ms, 4),
            "dir_acc_top20_cg": round(acc20_cg, 4),
            "dir_acc_top20_ms": round(acc20_ms, 4),
            "dir_acc_top20_gal4": round(acc20_gal4, 4),
            "cos_residual_to_gt_res": round(cos_res, 4),
            "l2_err_cg": round(float(np.linalg.norm(cg_d_cal - gt)), 4),
            "l2_err_ms": round(float(np.linalg.norm(ad10_ms_delta - gt)), 4),
            "self_kd_in_down_degs": bool(self_kd_hit),
            "top5_up": ",".join(out_cal["up_genes"][:5]),
            "top5_down": ",".join(out_cal["down_genes"][:5]),
        })
    df7a = pd.DataFrame(e7a_rows)
    df7a.to_csv(CURATED / "exp7a_adamson_ood_single.csv", index=False)

    # =========================================================================
    # EXP 7B: 100% OOD Adamson 10X005 3-Branch UPR Factorial (ATF6 x PERK x IRE1)
    # =========================================================================
    ad05_ctrl = npz["ad05_ctrl"]
    ad05_base = npz["ad05_baseline"]
    ad05_mask = npz["ad05_mask"].astype(bool)
    ad05_ms_full = ad05_base - ad05_ctrl
    ad05_ms_delta = ad05_ms_full[ad05_mask]

    e7b_rows = []
    for arm in meta["exp7b_adamson_upr_comb"]:
        aid = arm["arm_id"]
        genes_arm = arm["genes"]
        gt_full = npz[f"gt_e7b_{aid}"]
        gt = gt_full[ad05_mask]
        rid_g = f"e7b_upr_global_{aid}"
        out_g = reconstruct_with_task_oh(raw_recs[rid_g]["raw_text"], k562_genes, k562_g2i, ad05_ctrl, ad05_base, k562_dec, MEAN_GLOBAL_OH, use_bn_len=True)
        cg_g = out_g["pred_delta"][ad05_mask]
        s1_g, _ = stage1_sign_alignment(out_g["up_genes"], out_g["down_genes"], k562_g2i, ad05_mask, gt_full - ad05_ms_full)

        r_cg_g = safe_pearson(cg_g, gt)
        r_ms = safe_pearson(ad05_ms_delta, gt)
        _, acc20_cg_g = topk_metrics(cg_g, gt, k=20)
        _, acc20_ms = topk_metrics(ad05_ms_delta, gt, k=20)

        row: dict[str, Any] = {
            "arm_id": aid,
            "label": "+".join(genes_arm),
            "n_genes": len(genes_arm),
            "real_l2": round(float(np.linalg.norm(gt)), 4),
            "pearson_ms": round(r_ms, 4),
            "pearson_cg_global": round(r_cg_g, 4),
            "s1_sign_acc_global": round(s1_g, 4),
            "dir_acc_top20_ms": round(acc20_ms, 4),
            "dir_acc_top20_cg_global": round(acc20_cg_g, 4),
            "pearson_real_additive": np.nan,
            "pearson_cg_additive": np.nan,
            "s1_align_epistasis": np.nan,
            "s1_align_main_add": np.nan,
            "epistasis_resid_r": np.nan,
        }
        if len(genes_arm) >= 2:
            base_add = npz[f"base_add_e7b_{aid}"]
            real_add_full = base_add - ad05_ctrl
            real_add = real_add_full[ad05_mask]
            rid_a = f"e7b_upr_additive_{aid}"
            out_a = reconstruct_with_task_oh(raw_recs[rid_a]["raw_text"], k562_genes, k562_g2i, ad05_ctrl, base_add, k562_dec, MEAN_GLOBAL_OH, use_bn_len=True)
            cg_a = out_a["pred_delta"][ad05_mask]
            s1_epi, _ = stage1_sign_alignment(out_a["up_genes"], out_a["down_genes"], k562_g2i, ad05_mask, gt_full - real_add_full)
            s1_main, _ = stage1_sign_alignment(out_a["up_genes"], out_a["down_genes"], k562_g2i, ad05_mask, real_add_full)
            row.update({
                "pearson_real_additive": round(safe_pearson(real_add, gt), 4),
                "pearson_cg_additive": round(safe_pearson(cg_a, gt), 4),
                "s1_align_epistasis": round(s1_epi, 4),
                "s1_align_main_add": round(s1_main, 4),
                "epistasis_resid_r": round(safe_pearson(cg_a - real_add, gt - real_add), 4),
            })
        e7b_rows.append(row)
    df7b = pd.DataFrame(e7b_rows)
    df7b.to_csv(CURATED / "exp7b_adamson_ood_upr_factorial.csv", index=False)

    # =========================================================================
    # EXP 7C: Causal 2x2 Gene-Symbol vs. STRING-KG Swap (K562 CRISPRi, n=12)
    # =========================================================================
    e7c_rows = []
    for ga, gb in meta["exp7c_crispri_swap_pairs"]:
        ga_l, gb_l = ga.lower(), gb.lower()
        true_a = e7a_recons_cal[ga]["residual_vec"]
        true_b = e7a_recons_cal[gb]["residual_vec"]
        rep_a = reconstruct_with_task_oh(raw_recs[f"e7c_rep_{ga_l}"]["raw_text"], k562_genes, k562_g2i, ad10_ctrl, ad10_base, k562_dec, MEAN_GLOBAL_OH, use_bn_len=True)["residual_vec"]
        symonly_a = reconstruct_with_task_oh(raw_recs[f"e7c_symonly_{ga_l}"]["raw_text"], k562_genes, k562_g2i, ad10_ctrl, ad10_base, k562_dec, MEAN_GLOBAL_OH, use_bn_len=True)["residual_vec"]
        swap_v = reconstruct_with_task_oh(raw_recs[f"e7c_swap_kg_{ga_l}_sym_{gb_l}"]["raw_text"], k562_genes, k562_g2i, ad10_ctrl, ad10_base, k562_dec, MEAN_GLOBAL_OH, use_bn_len=True)["residual_vec"]

        cos_rep = safe_cosine(true_a, rep_a)
        cos_symonly = safe_cosine(true_a, symonly_a)
        cos_swap_to_kg = safe_cosine(swap_v, true_a)
        cos_swap_to_sym = safe_cosine(swap_v, true_b)
        cos_cross_floor = safe_cosine(true_a, true_b)
        kdi = cos_swap_to_kg - cos_swap_to_sym
        e7c_rows.append({
            "kg_gene_a": ga,
            "symbol_gene_b": gb,
            "cos_rep_floor": round(cos_rep, 4),
            "cos_symbol_only_no_kg": round(cos_symonly, 4),
            "cos_swap_to_kg": round(cos_swap_to_kg, 4),
            "cos_swap_to_symbol": round(cos_swap_to_sym, 4),
            "cos_cross_floor": round(cos_cross_floor, 4),
            "kdi_kg_minus_symbol": round(kdi, 4),
        })
    df7c = pd.DataFrame(e7c_rows)
    df7c.to_csv(CURATED / "exp7c_crispri_kg_vs_symbol_swap.csv", index=False)

    # =========================================================================
    # EXP 8A: Norman 2019 (IN-DISTRIBUTION) Singles (33) + Epistasis (30 pairs)
    # =========================================================================
    nm_dec, nm_genes, nm_g2i = decoders["norman"]
    nm_ctrl = npz["nm_ctrl"]
    nm_base = npz["nm_baseline"]
    nm_mask = npz["nm_mask"].astype(bool)
    nm_ms_full = nm_base - nm_ctrl
    nm_ms_delta = nm_ms_full[nm_mask]

    e8_single_recons_cal: dict[str, dict[str, Any]] = {}
    e8_single_rows = []
    for r in w_manifest["runs"]:
        if r["experiment"] != "exp8a_norman_single":
            continue
        rid = r["run_id"]
        g = r["meta"]["gene"].upper()
        out_raw = reconstruct_with_task_oh(raw_recs[rid]["raw_text"], nm_genes, nm_g2i, nm_ctrl, nm_base, nm_dec, MEAN_GLOBAL_OH, use_bn_len=False)
        out_cal = reconstruct_with_task_oh(raw_recs[rid]["raw_text"], nm_genes, nm_g2i, nm_ctrl, nm_base, nm_dec, MEAN_GLOBAL_OH, use_bn_len=True)
        e8_single_recons_cal[g] = out_cal
        gt_full = npz[f"gt_{rid}"]
        gt = gt_full[nm_mask]
        s1_acc, n_s1_m = stage1_sign_alignment(out_cal["up_genes"], out_cal["down_genes"], nm_g2i, nm_mask, gt_full - nm_ms_full)
        r_cg = safe_pearson(out_cal["pred_delta"][nm_mask], gt)
        r_cg_raw = safe_pearson(out_raw["pred_delta"][nm_mask], gt)
        r_ms = safe_pearson(nm_ms_delta, gt)
        _, acc20_cg = topk_metrics(out_cal["pred_delta"][nm_mask], gt, k=20)
        _, acc20_ms = topk_metrics(nm_ms_delta, gt, k=20)
        e8_single_rows.append({
            "run_id": rid,
            "gene": g,
            "n_cells": int(r["meta"]["n_cells"]),
            "n_valid_degs": int(out_cal["n_valid_degs"]),
            "real_l2": round(float(np.linalg.norm(gt)), 4),
            "pred_l2": round(float(np.linalg.norm(out_cal["pred_delta"][nm_mask])), 4),
            "pearson_cg": round(r_cg, 4),
            "pearson_cg_raw160": round(r_cg_raw, 4),
            "pearson_ms": round(r_ms, 4),
            "delta_r_cg_minus_ms": round(r_cg - r_ms, 4),
            "s1_sign_acc": round(s1_acc, 4),
            "s1_n_measured": int(n_s1_m),
            "dir_acc_top20_cg": round(acc20_cg, 4),
            "dir_acc_top20_ms": round(acc20_ms, 4),
            "self_crispra_in_up_degs": bool(g in set(out_cal["up_genes"])),
        })
    df8_singles = pd.DataFrame(e8_single_rows).sort_values("real_l2", ascending=False)
    df8_singles.to_csv(CURATED / "exp8a_norman_singles.csv", index=False)

    e8_pair_rows = []
    for pinfo in meta["exp8a_norman_pairs"]:
        slug = pinfo["slug"]
        gt_full = npz[f"gt_e8a_pair_{slug}"]
        gt = gt_full[nm_mask]
        base_add = npz[f"base_add_e8a_pair_{slug}"]
        real_add_full = base_add - nm_ctrl
        real_add = real_add_full[nm_mask]
        gt_epi_full = gt_full - real_add_full
        gt_epi = gt - real_add

        out_g = reconstruct_with_task_oh(raw_recs[f"e8a_nm_global_{slug}"]["raw_text"], nm_genes, nm_g2i, nm_ctrl, nm_base, nm_dec, MEAN_GLOBAL_OH, use_bn_len=True)
        out_a_raw = reconstruct_with_task_oh(raw_recs[f"e8a_nm_additive_{slug}"]["raw_text"], nm_genes, nm_g2i, nm_ctrl, base_add, nm_dec, MEAN_ADDITIVE_OH, use_bn_len=False)
        out_a_cal = reconstruct_with_task_oh(raw_recs[f"e8a_nm_additive_{slug}"]["raw_text"], nm_genes, nm_g2i, nm_ctrl, base_add, nm_dec, MEAN_ADDITIVE_OH, use_bn_len=True)

        # Stage-1 pure sign alignment vs TRUE EPISTASIS RESIDUAL (gt - Δ_add) vs MAIN ADDITIVE (+Δ_add)!
        s1_epi, _ = stage1_sign_alignment(out_a_cal["up_genes"], out_a_cal["down_genes"], nm_g2i, nm_mask, gt_epi_full)
        s1_main, _ = stage1_sign_alignment(out_a_cal["up_genes"], out_a_cal["down_genes"], nm_g2i, nm_mask, real_add_full)
        s1_glob, _ = stage1_sign_alignment(out_g["up_genes"], out_g["down_genes"], nm_g2i, nm_mask, gt_full - nm_ms_full)

        cg_g = out_g["pred_delta"][nm_mask]
        cg_a_raw = out_a_raw["pred_delta"][nm_mask]
        cg_a_cal = out_a_cal["pred_delta"][nm_mask]

        r_ms = safe_pearson(nm_ms_delta, gt)
        r_cg_g = safe_pearson(cg_g, gt)
        r_add = safe_pearson(real_add, gt)
        r_cg_a_raw = safe_pearson(cg_a_raw, gt)
        r_cg_a_cal = safe_pearson(cg_a_cal, gt)

        epi_pred_res = cg_a_cal - real_add
        epi_r_all = safe_pearson(epi_pred_res, gt_epi)
        epi_r_raw = safe_pearson(cg_a_raw - real_add, gt_epi)
        _, epi_dir_top20 = topk_metrics(epi_pred_res, gt_epi, k=20)

        e8_pair_rows.append({
            "pair": pinfo["pair"],
            "slug": slug,
            "gene_a": pinfo["gene_a"],
            "gene_b": pinfo["gene_b"],
            "regime": pinfo["regime"],
            "n_cells": int(pinfo["n_cells"]),
            "real_ab_l2": round(float(np.linalg.norm(gt)), 4),
            "real_epi_l2": round(float(np.linalg.norm(gt_epi)), 4),
            "pearson_ms": round(r_ms, 4),
            "pearson_cg_global": round(r_cg_g, 4),
            "pearson_real_additive": round(r_add, 4),
            "pearson_cg_additive": round(r_cg_a_raw, 4),
            "pearson_cg_additive_bncal": round(r_cg_a_cal, 4),
            "delta_r_cg_add_minus_real_add": round(r_cg_a_raw - r_add, 4),
            "epistasis_resid_pearson": round(epi_r_all, 4),
            "epistasis_resid_pearson_raw160": round(epi_r_raw, 4),
            "epistasis_top20_dir_acc": round(epi_dir_top20, 4),
            "s1_align_epistasis": round(s1_epi, 4),
            "s1_align_main_add": round(s1_main, 4),
            "s1_align_global": round(s1_glob, 4),
        })
    df8_pairs = pd.DataFrame(e8_pair_rows)
    df8_pairs.to_csv(CURATED / "exp8a_norman_epistasis.csv", index=False)

    # =========================================================================
    # EXP 8B: Norman CRISPRa Causal 2x2 Gene-Symbol vs STRING-KG Swap (n=12)
    # =========================================================================
    e8b_rows = []
    e8b_swap_runs = [r for r in w_manifest["runs"] if r["experiment"] == "exp8b_crispra_kg_swap" and r["meta"]["arm"] == "swap_kg_a_sym_b"]
    for sr in e8b_swap_runs:
        ga = sr["meta"]["gene_a"].upper()
        gb = sr["meta"]["gene_b"].upper()
        ga_l = ga.lower()
        true_a = e8_single_recons_cal[ga]["residual_vec"]
        true_b = e8_single_recons_cal[gb]["residual_vec"]
        rep_a = reconstruct_with_task_oh(raw_recs[f"e8b_rep_{ga_l}"]["raw_text"], nm_genes, nm_g2i, nm_ctrl, nm_base, nm_dec, MEAN_GLOBAL_OH, use_bn_len=True)["residual_vec"]
        symonly_a = reconstruct_with_task_oh(raw_recs[f"e8b_symonly_{ga_l}"]["raw_text"], nm_genes, nm_g2i, nm_ctrl, nm_base, nm_dec, MEAN_GLOBAL_OH, use_bn_len=True)["residual_vec"]
        swap_v = reconstruct_with_task_oh(raw_recs[sr["run_id"]]["raw_text"], nm_genes, nm_g2i, nm_ctrl, nm_base, nm_dec, MEAN_GLOBAL_OH, use_bn_len=True)["residual_vec"]

        cos_rep = safe_cosine(true_a, rep_a)
        cos_symonly = safe_cosine(true_a, symonly_a)
        cos_swap_to_kg = safe_cosine(swap_v, true_a)
        cos_swap_to_sym = safe_cosine(swap_v, true_b)
        cos_cross_floor = safe_cosine(true_a, true_b)
        kdi = cos_swap_to_kg - cos_swap_to_sym
        e8b_rows.append({
            "kg_gene_a": ga,
            "symbol_gene_b": gb,
            "cos_rep_floor": round(cos_rep, 4),
            "cos_symbol_only_no_kg": round(cos_symonly, 4),
            "cos_swap_to_kg": round(cos_swap_to_kg, 4),
            "cos_swap_to_symbol": round(cos_swap_to_sym, 4),
            "cos_cross_floor": round(cos_cross_floor, 4),
            "kdi_kg_minus_symbol": round(kdi, 4),
        })
    df8b = pd.DataFrame(e8b_rows)
    df8b.to_csv(CURATED / "exp8b_crispra_kg_vs_symbol_swap.csv", index=False)

    # =========================================================================
    # EXP 9: SciPlex 3 A549 Real Wet-Lab 4-Decade Dose-Response vs LODO Ridge (n=96)
    # =========================================================================
    sp_dec, sp_genes, sp_g2i = decoders["sciplex"]
    sp_ctrl = npz["sp_ctrl"]
    sp_base = npz["sp_baseline"]
    sp_mask = npz["sp_mask"].astype(bool)
    sp_ms_full = sp_base - sp_ctrl
    sp_ms_delta = sp_ms_full[sp_mask]

    e9_rows = []
    for r in w_manifest["runs"]:
        if r["experiment"] != "exp9_sciplex3_dose_gt":
            continue
        rid = r["run_id"]
        m_r = r["meta"]
        out_raw = reconstruct_with_task_oh(raw_recs[rid]["raw_text"], sp_genes, sp_g2i, sp_ctrl, sp_base, sp_dec, MEAN_GLOBAL_OH, use_bn_len=False)
        out_cal = reconstruct_with_task_oh(raw_recs[rid]["raw_text"], sp_genes, sp_g2i, sp_ctrl, sp_base, sp_dec, MEAN_GLOBAL_OH, use_bn_len=True)
        gt_full = npz[f"gt_{rid}"]
        gt = gt_full[sp_mask]
        cg_d_cal = out_cal["pred_delta"][sp_mask]
        cg_d_raw = out_raw["pred_delta"][sp_mask]
        ridge_d = npz[f"ridge_{rid}"]

        s1_acc, n_s1_m = stage1_sign_alignment(out_cal["up_genes"], out_cal["down_genes"], sp_g2i, sp_mask, gt_full - sp_ms_full)
        r_cg = safe_pearson(cg_d_cal, gt)
        r_cg_raw = safe_pearson(cg_d_raw, gt)
        r_ms = safe_pearson(sp_ms_delta, gt)
        r_rd = safe_pearson(ridge_d, gt)
        _, acc20_cg = topk_metrics(cg_d_cal, gt, k=20)
        _, acc20_ms = topk_metrics(sp_ms_delta, gt, k=20)
        _, acc20_rd = topk_metrics(ridge_d, gt, k=20)
        e9_rows.append({
            "run_id": rid,
            "drug": m_r["drug"],
            "tier": m_r["tier"],
            "pathway": m_r["pathway"],
            "dose_um": float(m_r["dose_um"]),
            "log10_um": round(float(np.log10(m_r["dose_um"])), 2),
            "n_valid_degs": int(out_cal["n_valid_degs"]),
            "s1_n_measured": int(n_s1_m),
            "s1_sign_acc": round(s1_acc, 4),
            "real_l2": round(float(np.linalg.norm(gt)), 4),
            "cg_l2": round(float(np.linalg.norm(cg_d_cal)), 4),
            "cg_l2_raw160": round(float(np.linalg.norm(cg_d_raw)), 4),
            "ridge_l2": round(float(np.linalg.norm(ridge_d)), 4),
            "pearson_cg": round(r_cg, 4),
            "pearson_cg_raw160": round(r_cg_raw, 4),
            "pearson_ms": round(r_ms, 4),
            "pearson_ridge": round(r_rd, 4),
            "dir_acc_top20_cg": round(acc20_cg, 4),
            "dir_acc_top20_ms": round(acc20_ms, 4),
            "dir_acc_top20_ridge": round(acc20_rd, 4),
        })
    df9 = pd.DataFrame(e9_rows).sort_values(["tier", "drug", "dose_um"])
    df9.to_csv(CURATED / "exp9_sciplex3_dose_gt.csv", index=False)

    e9_drug_rows = []
    for dinfo in meta["exp9_sciplex3_drugs"]:
        dn = dinfo["drug"]
        sub = df9[df9["drug"] == dn].sort_values("dose_um")
        l2_real = sub["real_l2"].values
        l2_cg = sub["cg_l2"].values
        l2_rd = sub["ridge_l2"].values
        sub10 = sub[sub["dose_um"] == 10.0].iloc[0]
        e9_drug_rows.append({
            "drug": dn,
            "tier": dinfo["tier"],
            "pathway": dinfo["pathway"],
            "real_l2_0p01": round(float(l2_real[0]), 4),
            "real_l2_10p0": round(float(l2_real[-1]), 4),
            "real_delta_l2": round(float(l2_real[-1] - l2_real[0]), 4),
            "cg_l2_0p01": round(float(l2_cg[0]), 4),
            "cg_l2_10p0": round(float(l2_cg[-1]), 4),
            "cg_delta_l2": round(float(l2_cg[-1] - l2_cg[0]), 4),
            "ridge_l2_0p01": round(float(l2_rd[0]), 4),
            "ridge_l2_10p0": round(float(l2_rd[-1]), 4),
            "ridge_delta_l2": round(float(l2_rd[-1] - l2_rd[0]), 4),
            "s1_sign_acc_10uM": round(float(sub10["s1_sign_acc"]), 4),
            "pearson_cg_10uM": round(float(sub10["pearson_cg"]), 4),
            "pearson_ridge_10uM": round(float(sub10["pearson_ridge"]), 4),
            "pearson_ms_10uM": round(float(sub10["pearson_ms"]), 4),
            "amp_ratio_cg_10uM": round(float(l2_cg[-1] / max(l2_real[-1], 1e-6)), 4),
            "amp_ratio_ridge_10uM": round(float(l2_rd[-1] / max(l2_real[-1], 1e-6)), 4),
        })
    df9_drugs = pd.DataFrame(e9_drug_rows)
    df9_drugs.to_csv(CURATED / "exp9_sciplex3_per_drug_slopes.csv", index=False)

    # =========================================================================
    # EXP 10: Untruncated Natural-<eos> (max_new_tokens=2048) Control Analysis
    # =========================================================================
    eos_path = CURATED / "natural_eos_bf16_results.jsonl"
    eos_rows = []
    if eos_path.exists():
        tahoe_dec, tahoe_genes, tahoe_g2i = decoders["tahoe"]
        # Load Tahoe canonical ctrl/baseline for L2 comparison
        with gzip.open(CURATED / "experiment_manifest.json.gz", "rt", encoding="utf-8") as fh:
            v1_m = json.load(fh)
        tahoe_ctrl = np.array(v1_m["tahoe_ctrl_vec"], dtype=np.float32) if "tahoe_ctrl_vec" in v1_m else np.ones(len(tahoe_genes), dtype=np.float32)
        tahoe_md = json.loads((CACHE_DIR / "decoders/tahoe/mean_delta_global.json").read_text(encoding="utf-8"))
        tahoe_base = np.maximum(tahoe_ctrl + np.array(list(tahoe_md.values()), dtype=np.float32), 0.0)

        for line in eos_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            er = json.loads(line)
            rid = er["run_id"]
            dec_n = er["decoder"]
            dec_obj, d_genes, d_g2i = decoders[dec_n]
            row_e: dict[str, Any] = {
                "run_id": rid,
                "suite": er["suite"],
                "decoder": dec_n,
                "n_gen_tokens": int(er["n_gen_tokens"]),
                "hit_eos": bool(er["hit_eos"]),
                "n_up_raw": int(er["n_up_raw"]),
                "n_dn_raw": int(er["n_dn_raw"]),
                "untrunc_l2": np.nan,
                "untrunc_pearson_r": np.nan,
                "trunc160_pearson_r": np.nan,
                "baseline_pearson_r": np.nan,
                "s1_sign_acc_2048": np.nan,
            }
            if dec_n == "tahoe":
                out_u = reconstruct_with_task_oh(er["raw_text"], d_genes, d_g2i, tahoe_ctrl, tahoe_base, dec_obj, MEAN_GLOBAL_OH, use_bn_len=False)
                row_e["untrunc_l2"] = round(float(np.linalg.norm(out_u["residual_vec"])), 4)
            elif dec_n == "k562":
                out_u = reconstruct_with_task_oh(er["raw_text"], d_genes, d_g2i, ad10_ctrl, ad10_base, dec_obj, MEAN_GLOBAL_OH, use_bn_len=False)
                gt_full = npz[f"gt_{rid}"]
                gt = gt_full[ad10_mask]
                s1_u, _ = stage1_sign_alignment(out_u["up_genes"], out_u["down_genes"], d_g2i, ad10_mask, gt_full - ad10_ms_full)
                row_e.update({
                    "untrunc_l2": round(float(np.linalg.norm(out_u["pred_delta"][ad10_mask])), 4),
                    "untrunc_pearson_r": round(safe_pearson(out_u["pred_delta"][ad10_mask], gt), 4),
                    "trunc160_pearson_r": float(df7a[df7a["run_id"] == rid]["pearson_cg_raw160"].iloc[0]),
                    "baseline_pearson_r": round(safe_pearson(ad10_ms_delta, gt), 4),
                    "s1_sign_acc_2048": round(s1_u, 4),
                })
            elif dec_n == "norman":
                is_add = "additive" in rid
                if "single" in rid:
                    gt_full = npz[f"gt_{rid}"]
                    base_v = nm_base
                    oh_u = MEAN_GLOBAL_OH
                    ref_v = nm_ms_delta
                    t160 = float(df8_singles[df8_singles["run_id"] == rid]["pearson_cg_raw160"].iloc[0])
                else:
                    slug = rid.split("_", 3)[-1]
                    gt_full = npz[f"gt_e8a_pair_{slug}"]
                    base_v = npz[f"base_add_e8a_pair_{slug}"] if is_add else nm_base
                    oh_u = MEAN_ADDITIVE_OH if is_add else MEAN_GLOBAL_OH
                    ref_v = (base_v - nm_ctrl)[nm_mask]
                    subp = df8_pairs[df8_pairs["slug"] == slug].iloc[0]
                    t160 = float(subp["pearson_cg_additive"] if is_add else subp["pearson_cg_global"])
                out_u = reconstruct_with_task_oh(er["raw_text"], d_genes, d_g2i, nm_ctrl, base_v, dec_obj, oh_u, use_bn_len=False)
                gt = gt_full[nm_mask]
                s1_u, _ = stage1_sign_alignment(out_u["up_genes"], out_u["down_genes"], d_g2i, nm_mask, gt_full - (base_v - nm_ctrl))
                row_e.update({
                    "untrunc_l2": round(float(np.linalg.norm(out_u["pred_delta"][nm_mask])), 4),
                    "untrunc_pearson_r": round(safe_pearson(out_u["pred_delta"][nm_mask], gt), 4),
                    "trunc160_pearson_r": round(t160, 4),
                    "baseline_pearson_r": round(safe_pearson(ref_v, gt), 4),
                    "s1_sign_acc_2048": round(s1_u, 4),
                })
            elif dec_n == "sciplex":
                out_u = reconstruct_with_task_oh(er["raw_text"], d_genes, d_g2i, sp_ctrl, sp_base, dec_obj, MEAN_GLOBAL_OH, use_bn_len=False)
                gt_full = npz[f"gt_{rid}"]
                gt = gt_full[sp_mask]
                rd = npz[f"ridge_{rid}"]
                s1_u, _ = stage1_sign_alignment(out_u["up_genes"], out_u["down_genes"], d_g2i, sp_mask, gt_full - sp_ms_full)
                row_e.update({
                    "untrunc_l2": round(float(np.linalg.norm(out_u["pred_delta"][sp_mask])), 4),
                    "untrunc_pearson_r": round(safe_pearson(out_u["pred_delta"][sp_mask], gt), 4),
                    "trunc160_pearson_r": float(df9[df9["run_id"] == rid]["pearson_cg_raw160"].iloc[0]),
                    "baseline_pearson_r": round(safe_pearson(rd, gt), 4),  # LODO Ridge!
                    "s1_sign_acc_2048": round(s1_u, 4),
                })
            eos_rows.append(row_e)
    df10 = pd.DataFrame(eos_rows)
    if len(df10):
        df10.to_csv(CURATED / "exp10_natural_eos_2048.csv", index=False)

    # =========================================================================
    # Aggregate v2.0 Summary JSON
    # =========================================================================
    df8_epi = df8_pairs[df8_pairs["regime"] == "epistatic"]
    df8_add = df8_pairs[df8_pairs["regime"] == "additive"]
    df9_10 = df9[df9["dose_um"] == 10.0]
    df9_strong_10 = df9[(df9["tier"] == "strong") & (df9["dose_um"] == 10.0)]
    rho_all96_cg = stats.spearmanr(df9["real_l2"], df9["cg_l2"])
    rho_all96_rd = stats.spearmanr(df9["real_l2"], df9["ridge_l2"])
    rho_slope24_cg = stats.spearmanr(df9_drugs["real_delta_l2"], df9_drugs["cg_delta_l2"])
    rho_slope24_rd = stats.spearmanr(df9_drugs["real_delta_l2"], df9_drugs["ridge_delta_l2"])

    v2_summary: dict[str, Any] = {
        "schema_version": "07-cellgemma-frontier-v2",
        "total_bf16_runs_v1_plus_v2": 324 + 308 + len(df10),
        "v2_wetlab_runs": 308,
        "v2_natural_eos_runs": int(len(df10)),
        "gpu_hardware_v2": mech["gpu_name"],
        "vram_allocated_gib": mech["vram_allocated_gib"],
        "exp6_summary": {
            "n_layers": mech["n_layers"],
            "sliding_window": mech["sliding_window"],
            "global_layers": GLOBAL_LAYERS,
            "kv_shared_layers_start": 24,
            "l29_attn_patch_mean": round(float(p6a["attn_patch_mean_42"][29]), 4),
            "l29_attn_patch_sem": round(float(p6a["attn_patch_sem_42"][29]), 4),
            "l35_attn_patch_mean": round(float(p6a["attn_patch_mean_42"][35]), 4),
            "l35_attn_patch_sem": round(float(p6a["attn_patch_sem_42"][35]), 4),
            "l23_attn_patch_mean": round(float(p6a["attn_patch_mean_42"][23]), 4),
            "l41_attn_patch_mean": round(float(p6a["attn_patch_mean_42"][41]), 4),
            "local35_mean_attn_patch": p6a["local_layers_mean_attn_recovery"],
            "local35_max_attn_patch": p6a["local_layers_max_attn_recovery"],
            "l29_vs_local_max_ratio": round(float(p6a["attn_patch_mean_42"][29]) / max(float(p6a["local_layers_max_attn_recovery"]), 1e-6), 1),
            "resid_l28": round(float(p6a["resid_patch_mean_42"][28]), 4),
            "resid_l29": round(float(p6a["resid_patch_mean_42"][29]), 4),
            "resid_l35": round(float(p6a["resid_patch_mean_42"][35]), 4),
            "knockout_summary": p6a["knockout_summary"],
            "wilcoxon_ko_smiles_vs_name_p": round(p_ko_sm_vs_name, 6),
            "wilcoxon_ko_shared4_vs_early3_p": round(p_ko_shared_vs_early, 6),
            "top_smiles_heads": mech["exp6b_global_attention"]["top_smiles_heads"][:8],
            "layer_span_summary": mech["exp6b_global_attention"]["layer_span_summary"],
            "chirality_max_bracket_ratio": float(df6c["bracket_vs_chiral_ratio"].max()),
            "chirality_pairs_bracket_gt_chiral": int((df6c["jsd_rac_vs_enant"] > df6c["jsd_antipode"]).sum()),
            "dose_probe_max_r2_target": float(p6d["max_r2_target"]),
            "dose_probe_max_r2_layer": int(p6d["max_r2_target_layer"]),
            "dose_probe_max_r2_conc_tok": float(p6d["max_r2_conc_tok"]),
            "dose_probe_l0_l4_mean_r2": round(float(np.mean(p6d["lodo_ridge_r2_target_42"][:5])), 4),
            "dose_probe_l05_r2": round(float(p6d["lodo_ridge_r2_target_42"][5]), 4),
            "stage1_dose_jsd_potent_median": round(float(np.median(pot_jsd)), 4),
            "stage1_dose_jsd_benign_median": round(float(np.median(ben_jsd)), 4),
            "stage1_dose_jsd_mw_p": round(p_s1_dose_mw, 5),
            "igkc_ambient_genes_stripped": [g["gene"] for g in mech["exp6e_tcell_igkc_autopsy"]["ambient_genes_in_tcell_source"]],
            "igkc_tcell_tnf_orig_rank": int(df6e[(df6e["cytokine"] == "TNF") & (df6e["condition"] == "cd3_t_orig")]["igkc_rank_of_19881"].iloc[0]),
            "igkc_tcell_tnf_stripped_rank": int(df6e[(df6e["cytokine"] == "TNF") & (df6e["condition"] == "cd3_t_ambient_stripped")]["igkc_rank_of_19881"].iloc[0]),
            "stage2_decoders_sign_flip_at_40_40": int(((df6f["mode"] == "trunc_40_40") & ((df6f["up_sign_flips_of_7"] > 0) | (df6f["dn_sign_flips_of_7"] > 0))).sum()),
            "stage2_decoders_sign_flip_at_bn_mean": int(((df6f["mode"] == "natural_bn_mean") & ((df6f["up_sign_flips_of_7"] > 0) | (df6f["dn_sign_flips_of_7"] > 0))).sum()),
        },
        "exp7_summary": {
            "leakage_status": "100% ZERO-LEAKAGE OUT-OF-DISTRIBUTION (Adamson et al. Cell 2016: 0 mentions in CellGemma training corpus)",
            "exp7a_n_genes": int(len(df7a)),
            "exp7a_s1_sign_acc_all36_median_ci": bootstrap_ci(df7a["s1_sign_acc"].values),
            "exp7a_s1_sign_acc_strong26_median": round(float(df7a[df7a["tier"] == "strong"]["s1_sign_acc"].median()), 4),
            "exp7a_s1_sign_acc_weak10_median": round(float(df7a[df7a["tier"] == "weak_mod"]["s1_sign_acc"].median()), 4),
            "exp7a_pearson_cg_median_ci": bootstrap_ci(df7a["pearson_cg"].values),
            "exp7a_pearson_cg_raw160_median": round(float(df7a["pearson_cg_raw160"].median()), 4),
            "exp7a_pearson_ms_median_ci": bootstrap_ci(df7a["pearson_ms"].values),
            "exp7a_delta_r_median_ci": bootstrap_ci(df7a["delta_r_cg_minus_ms"].values),
            "exp7a_wilcoxon_cg_vs_ms_p": round(safe_wilcoxon(df7a["pearson_cg"].values, df7a["pearson_ms"].values), 8),
            "exp7a_cg_beats_ms_count": int((df7a["pearson_cg"] > df7a["pearson_ms"]).sum()),
            "exp7a_dir_acc_top20_cg_median": round(float(df7a["dir_acc_top20_cg"].median()), 4),
            "exp7a_dir_acc_top20_ms_median": round(float(df7a["dir_acc_top20_ms"].median()), 4),
            "exp7a_dir_acc_top20_wilcoxon_p": round(safe_wilcoxon(df7a["dir_acc_top20_cg"].values, df7a["dir_acc_top20_ms"].values), 8),
            "exp7a_r_on_emitted_median": round(float(df7a["r_on_emitted_degs"].median()), 4),
            "exp7a_self_kd_hits": int(df7a["self_kd_in_down_degs"].sum()),
            "exp7b_n_arms": int(len(df7b)),
            "exp7b_comb_pearson_ms_median": round(float(df7b[df7b["n_genes"] >= 2]["pearson_ms"].median()), 4),
            "exp7b_comb_pearson_cg_global_median": round(float(df7b[df7b["n_genes"] >= 2]["pearson_cg_global"].median()), 4),
            "exp7b_comb_pearson_real_add_median": round(float(df7b[df7b["n_genes"] >= 2]["pearson_real_additive"].median()), 4),
            "exp7b_comb_pearson_cg_add_median": round(float(df7b[df7b["n_genes"] >= 2]["pearson_cg_additive"].median()), 4),
            "exp7b_comb_epistasis_resid_r_median": round(float(df7b[df7b["n_genes"] >= 2]["epistasis_resid_r"].median()), 4),
            "exp7c_n_pairs": int(len(df7c)),
            "exp7c_cos_rep_median": round(float(df7c["cos_rep_floor"].median()), 4),
            "exp7c_cos_symonly_median": round(float(df7c["cos_symbol_only_no_kg"].median()), 4),
            "exp7c_cos_swap_to_kg_median": round(float(df7c["cos_swap_to_kg"].median()), 4),
            "exp7c_cos_swap_to_symbol_median": round(float(df7c["cos_swap_to_symbol"].median()), 4),
            "exp7c_cos_cross_floor_median": round(float(df7c["cos_cross_floor"].median()), 4),
            "exp7c_kdi_median_ci": bootstrap_ci(df7c["kdi_kg_minus_symbol"].values),
            "exp7c_wilcoxon_kg_vs_symbol_p": round(safe_wilcoxon(df7c["cos_swap_to_kg"].values, df7c["cos_swap_to_symbol"].values), 8),
            "exp7c_kg_wins_count": int((df7c["cos_swap_to_kg"] > df7c["cos_swap_to_symbol"]).sum()),
        },
        "exp8_summary": {
            "leakage_status": "EXPLICITLY LABELED IN-DISTRIBUTION TRAINING-CORPUS AUDIT (Norman et al. Science 2019 included in CellGemma fine-tuning)",
            "singles_n": int(len(df8_singles)),
            "singles_s1_sign_acc_all33_median": round(float(df8_singles["s1_sign_acc"].median()), 4),
            "singles_s1_sign_acc_top15_median": round(float(df8_singles.head(15)["s1_sign_acc"].median()), 4),
            "singles_pearson_cg_median_ci": bootstrap_ci(df8_singles["pearson_cg_raw160"].values),
            "singles_pearson_ms_median_ci": bootstrap_ci(df8_singles["pearson_ms"].values),
            "singles_wilcoxon_cg_vs_ms_p": round(safe_wilcoxon(df8_singles["pearson_cg_raw160"].values, df8_singles["pearson_ms"].values), 8),
            "singles_self_crispra_hits": int(df8_singles["self_crispra_in_up_degs"].sum()),
            "pairs_n": int(len(df8_pairs)),
            "pairs_all_pearson_ms_median": round(float(df8_pairs["pearson_ms"].median()), 4),
            "pairs_all_pearson_cg_global_median": round(float(df8_pairs["pearson_cg_global"].median()), 4),
            "pairs_all_pearson_real_add_median": round(float(df8_pairs["pearson_real_additive"].median()), 4),
            "pairs_all_pearson_cg_add_median": round(float(df8_pairs["pearson_cg_additive"].median()), 4),
            "pairs_all_wilcoxon_cg_add_vs_real_add_p": round(safe_wilcoxon(df8_pairs["pearson_cg_additive"].values, df8_pairs["pearson_real_additive"].values), 8),
            "pairs_all_cg_add_beats_real_add_count": int((df8_pairs["pearson_cg_additive"] > df8_pairs["pearson_real_additive"]).sum()),
            "pairs_all_epistasis_resid_r_median_ci": bootstrap_ci(df8_pairs["epistasis_resid_pearson"].values),
            "pairs_all_s1_align_epistasis_median": round(float(df8_pairs["s1_align_epistasis"].median()), 4),
            "pairs_all_s1_align_main_add_median": round(float(df8_pairs["s1_align_main_add"].median()), 4),
            "pairs_all_wilcoxon_main_vs_epi_align_p": round(safe_wilcoxon(df8_pairs["s1_align_main_add"].values, df8_pairs["s1_align_epistasis"].values), 8),
            "epi15_pearson_real_add_median": round(float(df8_epi["pearson_real_additive"].median()), 4),
            "epi15_pearson_cg_add_median": round(float(df8_epi["pearson_cg_additive"].median()), 4),
            "epi15_wilcoxon_cg_add_vs_real_add_p": round(safe_wilcoxon(df8_epi["pearson_cg_additive"].values, df8_epi["pearson_real_additive"].values), 8),
            "epi15_epistasis_resid_r_median_ci": bootstrap_ci(df8_epi["epistasis_resid_pearson"].values),
            "epi15_s1_align_epistasis_median": round(float(df8_epi["s1_align_epistasis"].median()), 4),
            "epi15_s1_align_main_add_median": round(float(df8_epi["s1_align_main_add"].median()), 4),
            "add15_epistasis_resid_r_median_ci": bootstrap_ci(df8_add["epistasis_resid_pearson"].values),
            "add15_s1_align_epistasis_median": round(float(df8_add["s1_align_epistasis"].median()), 4),
            "add15_s1_align_main_add_median": round(float(df8_add["s1_align_main_add"].median()), 4),
            "exp8b_n_pairs": int(len(df8b)),
            "exp8b_cos_rep_median": round(float(df8b["cos_rep_floor"].median()), 4),
            "exp8b_cos_symonly_median": round(float(df8b["cos_symbol_only_no_kg"].median()), 4),
            "exp8b_cos_swap_to_kg_median": round(float(df8b["cos_swap_to_kg"].median()), 4),
            "exp8b_cos_swap_to_symbol_median": round(float(df8b["cos_swap_to_symbol"].median()), 4),
            "exp8b_cos_cross_floor_median": round(float(df8b["cos_cross_floor"].median()), 4),
            "exp8b_kdi_median_ci": bootstrap_ci(df8b["kdi_kg_minus_symbol"].values),
            "exp8b_wilcoxon_kg_vs_symbol_p": round(safe_wilcoxon(df8b["cos_swap_to_kg"].values, df8b["cos_swap_to_symbol"].values), 8),
            "exp8b_kg_wins_count": int((df8b["cos_swap_to_kg"] > df8b["cos_swap_to_symbol"]).sum()),
        },
        "exp9_summary": {
            "leakage_status": "EXPLICITLY LABELED IN-DISTRIBUTION TRAINING-CORPUS AUDIT (SciPlex 3 included in CellGemma fine-tuning; Ridge baseline is strictly Leave-One-Drug-Out OOD!)",
            "n_conditions": int(len(df9)),
            "n_drugs": int(len(df9_drugs)),
            "all96_s1_sign_acc_median": round(float(df9["s1_sign_acc"].median()), 4),
            "strong10uM_s1_sign_acc_median": round(float(df9_strong_10["s1_sign_acc"].median()), 4),
            "all96_pearson_ms_median": round(float(df9["pearson_ms"].median()), 4),
            "all96_pearson_cg_median_ci": bootstrap_ci(df9["pearson_cg"].values),
            "all96_pearson_ridge_median_ci": bootstrap_ci(df9["pearson_ridge"].values),
            "all96_wilcoxon_cg_vs_ms_p": float(safe_wilcoxon(df9["pearson_cg"].values, df9["pearson_ms"].values)),
            "all96_wilcoxon_cg_vs_ridge_p": float(safe_wilcoxon(df9["pearson_cg"].values, df9["pearson_ridge"].values)),
            "all96_dir_acc_top20_cg_median": round(float(df9["dir_acc_top20_cg"].median()), 4),
            "all96_dir_acc_top20_ridge_median": round(float(df9["dir_acc_top20_ridge"].median()), 4),
            "strong10uM_real_l2_median": round(float(df9_strong_10["real_l2"].median()), 4),
            "strong10uM_cg_l2_median": round(float(df9_strong_10["cg_l2"].median()), 4),
            "strong10uM_ridge_l2_median": round(float(df9_strong_10["ridge_l2"].median()), 4),
            "strong10uM_cg_amp_ratio_median": round(float((df9_strong_10["cg_l2"] / df9_strong_10["real_l2"]).median()), 4),
            "strong10uM_ridge_amp_ratio_median": round(float((df9_strong_10["ridge_l2"] / df9_strong_10["real_l2"]).median()), 4),
            "all96_l2_spearman_cg_rho": round(float(rho_all96_cg.statistic), 4),
            "all96_l2_spearman_ridge_rho": round(float(rho_all96_rd.statistic), 4),
            "slope24_spearman_cg_rho": round(float(rho_slope24_cg.statistic), 4),
            "slope24_spearman_cg_p": round(float(rho_slope24_cg.pvalue), 8),
            "slope24_spearman_ridge_rho": round(float(rho_slope24_rd.statistic), 4),
            "slope24_spearman_ridge_p": round(float(rho_slope24_rd.pvalue), 8),
            "strong12_real_delta_l2_median": round(float(df9_drugs[df9_drugs["tier"] == "strong"]["real_delta_l2"].median()), 4),
            "strong12_cg_delta_l2_median": round(float(df9_drugs[df9_drugs["tier"] == "strong"]["cg_delta_l2"].median()), 4),
            "strong12_ridge_delta_l2_median": round(float(df9_drugs[df9_drugs["tier"] == "strong"]["ridge_delta_l2"].median()), 4),
        },
        "exp10_natural_eos_summary": {
            "n_runs": int(len(df10)),
            "rows": df10.replace({np.nan: None}).to_dict(orient="records") if len(df10) else [],
        },
    }
    (CURATED / "v2_frontier_summary.json").write_text(json.dumps(v2_summary, indent=2), encoding="utf-8")
    print("\n=== V2.0 FRONTIER SUMMARY ===")
    print(json.dumps({k: v for k, v in v2_summary.items() if k != "exp10_natural_eos_summary"}, indent=2))
    if len(df10):
        print("\n=== EXP 10: NATURAL-<eos> (2048 TOKENS) SUMMARY ===")
        print(df10.to_string(index=False))

    # =========================================================================
    # MERGE v2.0 DATA INTO docs/cellgemma-audit/data/audit_data.json
    # =========================================================================
    audit_path = WEB_DATA / "audit_data.json"
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    audit_data["v2_frontier"] = {
        "summary": v2_summary,
        "exp6a_layers": df6a_layers.to_dict(orient="records"),
        "exp6a_knockouts": df6a_ko[[
            "pair", "ld_clean", "ld_corr",
            "retain_ko_smiles_all7", "retain_ko_smiles_down_all7",
            "retain_ko_name_all7", "retain_ko_early3", "retain_ko_shared4",
            "retain_swap_unmasked", "retain_swap_ko_smiles",
        ]].to_dict(orient="records"),
        "exp6b_heads": df6b_heads.to_dict(orient="records"),
        "exp6c_chirality": df6c.to_dict(orient="records"),
        "exp6d_layers": df6d_layers.replace({np.nan: None}).to_dict(orient="records"),
        "exp6e_igkc": df6e[["cytokine", "condition", "igkc_logit", "igkc_rank_of_19881", "cxcl10_rank_of_19881"]].to_dict(orient="records"),
        "exp6f_truncation": df6f.to_dict(orient="records"),
        "exp7a_rows": df7a.to_dict(orient="records"),
        "exp7b_rows": df7b.replace({np.nan: None}).to_dict(orient="records"),
        "exp7c_rows": df7c.to_dict(orient="records"),
        "exp8a_singles": df8_singles.to_dict(orient="records"),
        "exp8a_pairs": df8_pairs.to_dict(orient="records"),
        "exp8b_rows": df8b.to_dict(orient="records"),
        "exp9_rows": df9.to_dict(orient="records"),
        "exp9_drugs": df9_drugs.to_dict(orient="records"),
        "exp10_eos": df10.replace({np.nan: None}).to_dict(orient="records") if len(df10) else [],
    }
    audit_path.write_text(json.dumps(audit_data, separators=(",", ":")), encoding="utf-8")
    print(f"[web] Updated {audit_path} ({audit_path.stat().st_size / 1024:.1f} KB)")

    # =========================================================================
    # FIGURE 5: White-Box 42-Layer Mechanistic Interpretability (6 Panels, 2x3)
    # =========================================================================
    fig = plt.figure(figsize=(18.4, 10.6))
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.44, hspace=0.40)
    layers = np.arange(42)

    # Panel A: 42-Layer Causal Attention Patching & Cumulative Residual Staircase
    ax = fig.add_subplot(gs[0, 0])
    am = df6a_layers["attn_patch_mean"].values
    as_ = df6a_layers["attn_patch_sem"].values
    rm = df6a_layers["resid_patch_mean"].values
    rs_ = df6a_layers["resid_patch_sem"].values
    bar_cols = ["#c0392b" if l in (29, 35) else ("#0e7490" if l in GLOBAL_LAYERS else "#cbd5e1") for l in layers]
    ax.bar(layers, am, color=bar_cols, width=0.78, zorder=3, label="Single-layer Attn patch")
    ax.errorbar(layers, am, yerr=as_, fmt="none", ecolor="#334155", elinewidth=0.8, capsize=1.5, zorder=4)
    ax.plot(layers, rm, color="#0f172a", lw=2.0, marker=".", ms=3.5, zorder=5, label="Cumulative Resid stream")
    ax.fill_between(layers, rm - rs_, rm + rs_, color="#0f172a", alpha=0.12, zorder=2)
    ax.axvline(23.5, color="#d97706", ls="--", lw=1.4, zorder=2)
    ax.text(22.6, 0.34, "Layer 23 KV Freeze\n(L24–41 share L23 KV)", fontsize=7.5, color="#b45309",
            fontweight="bold", ha="right", bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#fde68a", alpha=0.92))
    ax.annotate(f"L29: {am[29]*100:+.1f}%\n(211x > max local!)", xy=(29, am[29]), xytext=(4.5, 0.72),
                fontsize=7.9, fontweight="bold", color="#991b1b",
                arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1))
    ax.annotate(f"L35: {am[35]*100:+.1f}%", xy=(35, am[35]), xytext=(31.0, 0.32),
                fontsize=7.6, fontweight="bold", color="#991b1b",
                arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0))
    ax.axhline(0, color="#64748b", lw=0.8)
    ax.set_xlim(-0.8, 41.8); ax.set_ylim(-0.18, 1.14)
    ax.set_xlabel("Transformer Layer (0–41; Global = teal/red, Local = grey)")
    ax.set_ylabel("Fractional Logit-Diff Recovery")
    ax.set_title("A. 42-Layer Causal Patching (n = 8 Cross-Class Pairs)")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: 56-Head Global Attention Attribution Heatmap (SMILES)
    ax = fig.add_subplot(gs[0, 1])
    mat = np.zeros((7, 8))
    for _, row in df6b_heads.iterrows():
        gi = GLOBAL_LAYERS.index(int(row["layer"]))
        mat[gi, int(row["head"])] = float(row["smiles_attn"]) * 100.0
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=32)
    for gi in range(7):
        for h in range(8):
            val = mat[gi, h]
            ax.text(h, gi, f"{val:.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if val > 15 else "#0f172a", fontweight="bold" if val >= 10 else "normal")
    ax.set_xticks(range(8)); ax.set_xticklabels([f"H{h}" for h in range(8)], fontsize=8.2)
    ax.set_yticks(range(7)); ax.set_yticklabels([f"L{l:02d}{'*' if l >= 24 else ''}" for l in GLOBAL_LAYERS], fontsize=8.3)
    ax.axhline(3.5, color="#f59e0b", ls="--", lw=1.5)
    cbar = plt.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.set_label("% Attn to SMILES", fontsize=7.8)
    ax.set_xlabel("Attention Head (8 Query / 2 KV Heads)")
    ax.set_ylabel("Global Layer (* = KV-shared L23)")
    ax.set_title("B. 56-Head SMILES Attention (40 Drugs; L29.H2 = 24.7%)")
    ax.grid(False)

    # Panel C: Global-Layer Attention-Span Knockouts (n = 8 Pairs)
    ax = fig.add_subplot(gs[0, 2])
    ko_specs = [
        ("KO Name (All-7)", "retain_ko_name_all7", "#0d9488"),
        ("KO SM Early-3", "retain_ko_early3", "#0284c7"),
        ("Swap (Unmasked)", "retain_swap_unmasked", "#64748b"),
        ("KO SM Shared-4", "retain_ko_shared4", "#d97706"),
        ("KO SM All-7", "retain_ko_smiles_all7", "#ea580c"),
        ("KO SM (+Relay)", "retain_ko_smiles_down_all7", "#dc2626"),
        ("Swap+KO (+Relay)", "retain_swap_ko_smiles_down", "#991b1b"),
    ]
    y_pos = np.arange(len(ko_specs))
    meds = [float(df6a_ko[col].median()) for _, col, _ in ko_specs]
    ax.barh(y_pos, meds, color=[c for _, _, c in ko_specs], alpha=0.82, height=0.60, zorder=3)
    rng_jit = np.random.default_rng(7)
    for idx_k, (_, col, _) in enumerate(ko_specs):
        pts = df6a_ko[col].values
        ax.scatter(pts, np.full_like(pts, idx_k) + rng_jit.uniform(-0.14, 0.14, len(pts)), color="#0f172a", s=15, alpha=0.65, zorder=4)
        ax.text(1.06, idx_k, f"{meds[idx_k]:.3f}", va="center", ha="left", fontsize=7.9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85), zorder=5)
    ax.axvline(1.0, color="#334155", ls=":", lw=1.0); ax.axvline(0.0, color="#334155", ls="-", lw=0.8)
    ax.set_yticks(y_pos); ax.set_yticklabels([lbl for lbl, _, _ in ko_specs], fontsize=8.0)
    ax.invert_yaxis(); ax.set_xlim(-0.35, 1.32)
    ax.set_xlabel("Clean Drug-Identity Retention (1.0 = Intact)")
    ax.set_title(f"C. Causal Global-Span Knockouts (SM vs Name p={fmt_p(p_ko_sm_vs_name)})")

    # Panel D: 42-Layer LODO Concentration Probe R^2
    ax = fig.add_subplot(gs[1, 0])
    r2_t = df6d_layers["lodo_r2_target"].values
    r2_c = df6d_layers["lodo_r2_conc_tok"].values
    ax.axvspan(-0.5, 4.5, color="#fee2e2", alpha=0.55, label="Local window blind zone (L0–4)")
    ax.plot(layers[:24], r2_c[:24], color="#0284c7", lw=2.0, ls="--", marker="o", ms=2.8, label="At Conc token (peak R²=0.983)")
    ax.plot(layers, r2_t, color="#0f766e", lw=2.2, marker="s", ms=3.0, label="At Target:+ (peak R²=0.722 @ L23)")
    ax.axhline(0.0, color="#64748b", lw=0.9, ls=":"); ax.axvline(23.5, color="#d97706", ls="--", lw=1.2)
    ax.annotate("L05.H6 jump\n(53% Conc attn)", xy=(5, r2_t[5]), xytext=(7.2, -0.35),
                fontsize=7.4, color="#0f766e", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0))
    ax.annotate("Peak L23: R²=0.722\n(Stage-2 flattens)", xy=(23, r2_t[23]), xytext=(25.0, 0.22),
                fontsize=7.4, color="#0f172a", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.0))
    ax.set_xlim(-0.8, 41.8); ax.set_ylim(-0.68, 1.08)
    ax.set_xlabel("Transformer Layer (0–41)")
    ax.set_ylabel("Strict LODO CV Ridge R² on log₁₀(Dose)")
    ax.set_title("D. Stage-1 Encodes Dose (R²=0.722) Before Stage-2")
    ax.legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92)

    # Panel E: Exp 6C Chirality vs BPE Bracket Tokenization Artifact
    ax = fig.add_subplot(gs[1, 1])
    df6c_s = df6c.sort_values("jsd_rac_vs_enant", ascending=True).reset_index(drop=True)
    y_e = np.arange(len(df6c_s))
    short_lbl = [s.split(" / ")[0] + f" (+{dt}t)" for s, dt in zip(df6c_s["pair_label"], df6c_s["delta_tok_brackets"])]
    ax.barh(y_e - 0.18, df6c_s["jsd_rac_vs_enant"].values, height=0.34, color="#d97706", label="Achiral C vs [C@H] (brackets)")
    ax.barh(y_e + 0.18, df6c_s["jsd_antipode"].values, height=0.34, color="#0e7490", label="True Chirality (@ vs @@)")
    for ii, rr in df6c_s.iterrows():
        if rr["pair_label"].startswith("Bupivacaine"):
            ax.text(rr["jsd_rac_vs_enant"] + 0.015, ii - 0.12, f"{rr['bracket_vs_chiral_ratio']:.0f}x!", fontsize=7.9, fontweight="bold", color="#b45309")
    ax.set_yticks(y_e); ax.set_yticklabels(short_lbl, fontsize=7.9)
    ax.set_xlim(0, 0.68)
    ax.set_xlabel("Stage-1 19,881-Gene Next-Token Logit JSD")
    ax.set_title("E. BPE Bracket Tokenization vs. 3D Chirality (@ ↔ @@)")
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)

    # Panel F: Exp 6E Causal Ambient-RNA Ablation on CD3+ T-Cell +IGKC
    ax = fig.add_subplot(gs[1, 2])
    cytos_6e = ["IFNG", "IL2", "IL4", "TNF"]
    x_f = np.arange(len(cytos_6e)); w_f = 0.25
    orig_ranks = [int(df6e[(df6e["cytokine"] == c) & (df6e["condition"] == "cd3_t_orig")]["igkc_rank_of_19881"].iloc[0]) for c in cytos_6e]
    strip_ranks = [int(df6e[(df6e["cytokine"] == c) & (df6e["condition"] == "cd3_t_ambient_stripped")]["igkc_rank_of_19881"].iloc[0]) for c in cytos_6e]
    mono_ranks = [int(df6e[(df6e["cytokine"] == c) & (df6e["condition"] == "cd14_mono_orig")]["igkc_rank_of_19881"].iloc[0]) for c in cytos_6e]
    b1 = ax.bar(x_f - w_f, orig_ranks, width=w_f, color="#dc2626", label="CD3+ T (Original pbmc3k)")
    b2 = ax.bar(x_f, strip_ranks, width=w_f, color="#f59e0b", label="CD3+ T (10 Ambient Stripped)")
    b3 = ax.bar(x_f + w_f, mono_ranks, width=w_f, color="#0284c7", label="CD14+ Monocyte (Control)")
    ax.set_yscale("log"); ax.set_ylim(0.7, 3600)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.18, f"#{int(h)}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x_f); ax.set_xticklabels(cytos_6e, fontsize=8.6, fontweight="bold")
    ax.set_ylabel("Stage-1 +IGKC Rank (of 19,881; Lower = Worse)")
    ax.set_title("F. CD3+ T +IGKC Survives Ambient Stripping (TNF: #2→#1)")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("Figure 5. White-Box 42-Layer Mechanistic Interpretability of CellGemma-E4B (Native Unquantized BF16, NVIDIA L4)",
                 fontsize=12.2, fontweight="bold", y=0.985)
    fig.savefig(FIGURES / "fig5_mech_interp_42layer_circuit.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 6: Adamson 2016 (100% OOD) + Stage-2 Truncation Sign-Flip Trap + CRISPRi KG-Swap
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.2))
    plt.subplots_adjust(wspace=0.28, hspace=0.38)
    e7s = v2_summary["exp7_summary"]
    rng_j = np.random.default_rng(11)

    # Panel A: 100% OOD Adamson 2016 Stage-1 Sign Accuracy vs Real Perturbation Strength (n=36)
    ax = axes[0, 0]
    s_mask = df7a["tier"] == "strong"
    ax.scatter(df7a.loc[s_mask, "real_l2"], df7a.loc[s_mask, "s1_sign_acc"] * 100, s=48, color="#0f766e", edgecolor="white", lw=0.6, label=f"Strong UPR (n={s_mask.sum()}, med={e7s['exp7a_s1_sign_acc_strong26_median']*100:.1f}%)")
    ax.scatter(df7a.loc[~s_mask, "real_l2"], df7a.loc[~s_mask, "s1_sign_acc"] * 100, s=48, color="#f59e0b", marker="D", edgecolor="white", lw=0.6, label=f"Mod/Weak (n={(~s_mask).sum()}, med={e7s['exp7a_s1_sign_acc_weak10_median']*100:.1f}%)")
    ax.axhline(50.0, color="#dc2626", ls=":", lw=1.1, label="Random sign (50%)")
    manual_6a = {
        "EIF2B4": (4.7, 97.5),
        "EIF2B2": (7.3, 98.5),
        "HSPA5": (9.2, 83.5),
        "EIF2S1": (10.3, 97.5),
        "DHDDS": (8.6, 72.5),
        "CHERP": (5.1, 78.5),
        "DNAJC19": (6.3, 68.5),
    }
    for gene_lbl, (xt, yt) in manual_6a.items():
        sub_g = df7a[df7a["gene"] == gene_lbl]
        if len(sub_g):
            rr = sub_g.iloc[0]
            ax.annotate(gene_lbl, xy=(rr["real_l2"], rr["s1_sign_acc"] * 100), xytext=(xt, yt),
                        fontsize=7.5, fontweight="bold", color="#0f172a",
                        arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8))
    ax.set_ylim(20, 106)
    ax.set_xlabel("Real Wet-Lab Perturbation Strength (Adamson 2016 L2 Norm)")
    ax.set_ylabel("Pure Stage-1 +GENE/-GENE Sign Accuracy (%)")
    ax.set_title(f"A. 100% OOD Adamson 2016 K562 CRISPRi (n=36)\nStage-1 Sign Acc = {e7s['exp7a_s1_sign_acc_all36_median_ci'][0]*100:.1f}% | Top-20 Dir Acc = {e7s['exp7a_dir_acc_top20_cg_median']*100:.1f}% (p={fmt_p(e7s['exp7a_dir_acc_top20_wilcoxon_p'])})")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Upstream Discovery — Stage-2 BatchNorm1d Sign-Inversion Defect at max_new_tokens=160
    ax = axes[0, 1]
    decs_order = ["tahoe", "sciplex", "parse", "norman", "k562"]
    x_b = np.arange(len(decs_order)); w_b = 0.26
    up_r0_trunc = [float(df6f[(df6f["decoder"] == d) & (df6f["mode"] == "trunc_40_40")]["up_rank0"].iloc[0]) for d in decs_order]
    up_r39_trunc = [float(df6f[(df6f["decoder"] == d) & (df6f["mode"] == "trunc_40_40")]["up_rank39"].iloc[0]) for d in decs_order]
    up_r0_nat = [float(df6f[(df6f["decoder"] == d) & (df6f["mode"] == "natural_bn_mean")]["up_rank0"].iloc[0]) for d in decs_order]
    ax.bar(x_b - w_b, up_r0_nat, width=w_b, color="#0f766e", label="+UP Rank #0 (Natural bn_mean len)")
    ax.bar(x_b, up_r0_trunc, width=w_b, color="#f59e0b", label="+UP Rank #0 (Trunc 40/40)")
    ax.bar(x_b + w_b, up_r39_trunc, width=w_b, color="#dc2626", label="+UP Rank #39 (Trunc 40/40)")
    ax.axhline(0.0, color="#0f172a", lw=1.1)
    ax.axhspan(-0.44, 0.0, color="#fee2e2", alpha=0.45, zorder=0)
    ax.text(2.0, -0.39, "SIGN-INVERSION ZONE (+GENE decoded NEGATIVE!)", ha="center", fontsize=7.7, fontweight="bold", color="#991b1b")
    for ii, d in enumerate(decs_order):
        fl = int(df6f[(df6f["decoder"] == d) & (df6f["mode"] == "trunc_40_40")]["up_sign_flips_of_7"].iloc[0])
        if fl > 0:
            ax.text(ii + w_b, min(up_r39_trunc[ii], 0) - 0.03, f"{fl}/7 flip", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#991b1b")
    ax.set_xticks(x_b); ax.set_xticklabels([d.upper() for d in decs_order], fontsize=8.4, fontweight="bold")
    ax.set_ylim(-0.44, 2.45)
    ax.set_ylabel("Stage-2 Decoded Δ for +UP Gene (ctrl = 1.0)")
    ax.set_title("B. Stage-2 BatchNorm1d Sign-Inversion Trap (4/5 Decoders)\nTruncating to 160 tok flips k562 7/7 +UP ranks negative (0/7 at bn_mean)")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)

    # Panel C: 100% OOD 3-Branch UPR 2^3 Factorial (Adamson 10X005)
    ax = axes[1, 0]
    x_c = np.arange(len(df7b)); w_c = 0.20
    ax.bar(x_c - 1.5 * w_c, df7b["pearson_ms"].values, width=w_c, color="#94a3b8", label="Mean-Shift (K562 Global)")
    ax.bar(x_c - 0.5 * w_c, df7b["pearson_cg_global"].values, width=w_c, color="#0f766e", label="CellGemma (Global)")
    add_r = np.nan_to_num(df7b["pearson_real_additive"].values, nan=0.0)
    cga_r = np.nan_to_num(df7b["pearson_cg_additive"].values, nan=0.0)
    ax.bar(x_c[3:] + 0.5 * w_c, add_r[3:], width=w_c, color="#2563eb", label="Real Linear Add (ΔA+ΔB)")
    ax.bar(x_c[3:] + 1.5 * w_c, cga_r[3:], width=w_c, color="#d97706", label="CellGemma (Additive)")
    ax.axvline(2.5, color="#475569", ls="--", lw=1.0); ax.axhline(0, color="#334155", lw=0.8)
    ax.text(1.0, 0.88, "Singles\n(Tunicamycin UPR)", ha="center", fontsize=7.8, fontweight="bold", color="#475569")
    ax.text(4.5, 1.01, "Multi-Branch Combos (Real Add r=0.91–0.96)", ha="center", fontsize=7.8, fontweight="bold", color="#1e40af")
    ax.set_xticks(x_c)
    ax.set_xticklabels(["ATF6", "PERK", "IRE1", "ATF6+\nPERK", "ATF6+\nIRE1", "PERK+\nIRE1", "Triple\nUPR"], fontsize=8.0)
    ax.set_ylim(-0.36, 1.14)
    ax.set_ylabel("Whole-Transcriptome Pearson r (vs. Real Δ)")
    ax.set_title("C. 100% OOD 3-Branch UPR Factorial (Adamson 10X005)\nContext Shift (Tunicamycin) Breaks Global Prior; Add Beats CG")
    ax.legend(loc="lower left", fontsize=7.1, ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    # Panel D: Exp 7C Causal 2x2 Gene-Symbol vs STRING-KG Swap (K562 CRISPRi, n=12)
    ax = axes[1, 1]
    arms_7c = [
        ("Replicate\nFloor", df7c["cos_rep_floor"].values, "#334155"),
        ("Symbol-Only\n(No KG!)", df7c["cos_symbol_only_no_kg"].values, "#dc2626"),
        ("Swap →\nSTRING-KG", df7c["cos_swap_to_kg"].values, "#0f766e"),
        ("Swap →\nSymbol", df7c["cos_swap_to_symbol"].values, "#d97706"),
        ("Cross-Gene\nFloor", df7c["cos_cross_floor"].values, "#94a3b8"),
    ]
    for ii, (_, arr, col) in enumerate(arms_7c):
        ax.bar(ii, np.median(arr), width=0.54, color=col, alpha=0.82, zorder=3)
        ax.scatter(np.full_like(arr, ii) + rng_j.uniform(-0.12, 0.12, len(arr)), arr, s=20, color="#0f172a", alpha=0.60, zorder=4)
        ax.text(ii, max(np.max(arr), np.median(arr)) + 0.035, f"med {np.median(arr):.3f}", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#e2e8f0", alpha=0.92), zorder=5)
    ax.set_xticks(range(len(arms_7c))); ax.set_xticklabels([a[0] for a in arms_7c], fontsize=8.1)
    ax.set_ylim(-0.04, 0.96)
    ax.set_ylabel("Stage-2 Residual Cosine Similarity")
    ax.set_title(f"D. CRISPRi Causal Gene-Symbol vs. STRING-KG Swap (n=12)\nStripping KG Collapses to Floor ({e7s['exp7c_cos_symonly_median']:.3f} vs {e7s['exp7c_cos_cross_floor_median']:.3f}); KDI={e7s['exp7c_kdi_median_ci'][0]:+.3f}")

    fig.suptitle("Figure 6. 100% Zero-Leakage OOD Wet-Lab Benchmark (Adamson 2016), Stage-2 Truncation Trap & CRISPRi KG Causality",
                 fontsize=11.8, fontweight="bold", y=0.985)
    fig.savefig(FIGURES / "fig6_adamson_ood_and_kg_causality.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 7: Norman 2019 (IN-DISTRIBUTION) Epistasis Double-Counting & Unified 3-Modality Causality
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.2))
    plt.subplots_adjust(wspace=0.28, hspace=0.38)
    e8s = v2_summary["exp8_summary"]

    # Panel A: Norman 30 Double-Gene Pairs (Mean Additive vs Real Additive)
    ax = axes[0, 0]
    methods = [
        ("Mean-Shift", "pearson_ms", "#94a3b8"),
        ("CG\n(Global)", "pearson_cg_global", "#0f766e"),
        ("Real Add\n(ΔA+ΔB)", "pearson_real_additive", "#2563eb"),
        ("CG\n(Additive)", "pearson_cg_additive", "#d97706"),
    ]
    x_epi = np.arange(4); x_add = np.arange(4) + 4.8
    for idx_m, (_, mcol, col) in enumerate(methods):
        for xp, df_sub in ((x_epi[idx_m], df8_epi), (x_add[idx_m], df8_add)):
            vals = df_sub[mcol].values
            ax.bar(xp, np.median(vals), width=0.60, color=col, alpha=0.80, zorder=3)
            ax.scatter(np.full_like(vals, xp) + rng_j.uniform(-0.14, 0.14, len(vals)), vals, s=15, color="#0f172a", alpha=0.52, zorder=4)
            ax.text(xp, max(np.max(vals), np.median(vals)) + 0.032, f"{np.median(vals):.2f}", ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold", bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88), zorder=5)
    ax.axvline(3.9, color="#475569", ls="--", lw=1.0)
    ax.text(1.5, 1.07, "15 Most Epistatic Pairs", ha="center", fontsize=8.3, fontweight="bold", color="#991b1b")
    ax.text(6.3, 1.07, "15 Strongly Additive Pairs", ha="center", fontsize=8.3, fontweight="bold", color="#1e40af")
    ax.set_xticks(list(x_epi) + list(x_add)); ax.set_xticklabels([m[0] for m in methods] * 2, fontsize=7.5)
    ax.set_ylim(-0.04, 1.17)
    ax.set_ylabel("Whole-Transcriptome Pearson r (vs. Real Double Δ)")
    ax.set_title(f"A. Norman 2019 [In-Dist.] Doubles (n=30)\nCG-Add Hugs Real ΔA+ΔB (Epi-15: {e8s['epi15_pearson_cg_add_median']:.3f} vs {e8s['epi15_pearson_real_add_median']:.3f})")

    # Panel B: SMOKING-GUN EPISTASIS DOUBLE-COUNTING TEST
    ax = axes[0, 1]
    ax.scatter(df8_epi["s1_align_epistasis"] * 100, df8_epi["s1_align_main_add"] * 100, s=54, color="#dc2626", edgecolor="white", lw=0.6, label=f"Epistatic (n=15): Epi={e8s['epi15_s1_align_epistasis_median']*100:.1f}% vs Main={e8s['epi15_s1_align_main_add_median']*100:.1f}%", zorder=4)
    ax.scatter(df8_add["s1_align_epistasis"] * 100, df8_add["s1_align_main_add"] * 100, s=54, color="#2563eb", marker="^", edgecolor="white", lw=0.6, label=f"Additive (n=15): Epi={e8s['add15_s1_align_epistasis_median']*100:.1f}% vs Main={e8s['add15_s1_align_main_add_median']*100:.1f}%", zorder=4)
    ax.plot([0, 105], [0, 105], color="#475569", ls="--", lw=1.1)
    ax.axvline(50, color="#94a3b8", ls=":", lw=0.9); ax.axhline(50, color="#94a3b8", ls=":", lw=0.9)
    ax.text(8, 60, "DOUBLE-COUNTS +Δ_add\n(Inverts buffering residual!)", fontsize=7.7, fontweight="bold", color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#fef2f2", edgecolor="#fecaca", alpha=0.94))
    ax.text(63, 36, "TRUE EPISTASIS\nPREDICTION", fontsize=7.7, fontweight="bold", color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#f0fdfa", edgecolor="#99f6e4", alpha=0.94))
    manual_7b = {
        "CEBPE+KLF1": (24, 90),
        "DUSP9+MAPK1": (36, 82),
        "BAK1+BCL2L11": (45, 42),
    }
    for pname, (xt, yt) in manual_7b.items():
        sub_p = df8_pairs[df8_pairs["pair"] == pname]
        if len(sub_p):
            rr = sub_p.iloc[0]
            ax.annotate(pname, xy=(rr["s1_align_epistasis"] * 100, rr["s1_align_main_add"] * 100), xytext=(xt, yt),
                        fontsize=7.3, fontweight="bold", color="#0f172a", arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8))
    ax.set_xlim(4, 105); ax.set_ylim(5, 108)
    ax.set_xlabel("Stage-1 Sign Alignment vs. TRUE Epistasis Residual (gt − Δ_add) (%)")
    ax.set_ylabel("Stage-1 Sign Alignment vs. MAIN Additive Effect (+Δ_add) (%)")
    ax.set_title(f"B. Mean-Additive Double-Counting Failure (Norman ID)\nMain={e8s['pairs_all_s1_align_main_add_median']*100:.1f}% vs True Epi={e8s['pairs_all_s1_align_epistasis_median']*100:.1f}% (p={fmt_p(e8s['pairs_all_wilcoxon_main_vs_epi_align_p'])})")
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.94)

    # Panel C: Norman Constituent Singles Stage-1 Sign Accuracy (n=33 TFs)
    ax = axes[1, 0]
    ax.scatter(df8_singles["real_l2"], df8_singles["s1_sign_acc"] * 100, s=48,
               c=["#0f766e" if h else "#d97706" for h in df8_singles["self_crispra_in_up_degs"]], edgecolor="white", lw=0.6, zorder=4)
    ax.axhline(50.0, color="#dc2626", ls=":", lw=1.0)
    manual_7c = {
        "CEBPA": (18.2, 92.5),
        "CEBPE": (14.4, 96.5),
        "IKZF3": (13.6, 86.5),
        "SPI1": (10.5, 81.5),
        "OSR2": (8.8, 90.0),
        "KLF1": (4.0, 88.0),
        "DUSP9": (10.2, 58.0),
    }
    for gname, (xt, yt) in manual_7c.items():
        sub_g = df8_singles[df8_singles["gene"] == gname]
        if len(sub_g):
            rr = sub_g.iloc[0]
            ax.annotate(gname, xy=(rr["real_l2"], rr["s1_sign_acc"] * 100), xytext=(xt, yt),
                        fontsize=7.4, fontweight="bold", color="#0f172a", arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8))
    handles_c = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#0f766e", ms=6.5, label=f"Self +GENE in DEGs ({e8s['singles_self_crispra_hits']}/33)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#d97706", ms=6.5, label=f"Self +GENE missed ({33-e8s['singles_self_crispra_hits']}/33)"),
    ]
    ax.set_ylim(20, 106)
    ax.set_xlabel("Real Wet-Lab Perturbation Strength (Norman 2019 L2 Norm)")
    ax.set_ylabel("Pure Stage-1 +GENE/-GENE Sign Accuracy (%)")
    ax.set_title(f"C. Norman 2019 [In-Dist.] Single CRISPRa TFs (n=33)\nTop-15 Strong TFs Stage-1 Sign Acc = {e8s['singles_s1_sign_acc_top15_median']*100:.1f}% (All 33: {e8s['singles_s1_sign_acc_all33_median']*100:.1f}%)")
    ax.legend(handles=handles_c, loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # Panel D: UNIFIED 3-MODALITY CAUSAL ATTRIBUTION
    ax = axes[1, 1]
    exp1_df = pd.read_csv(CURATED / "exp1_name_vs_smiles_swap.csv")
    mod_labels = [
        "Small Molecules\n(Exp 1, n=40)\nSMILES vs. Name",
        "CRISPRi OOD\n(Exp 7C, n=12)\nSTRING-KG vs. Sym",
        "CRISPRa ID\n(Exp 8B, n=12)\nSTRING-KG vs. Sym",
    ]
    struct_meds = [float(exp1_df["cos_swap_to_smiles"].median()), float(df7c["cos_swap_to_kg"].median()), float(df8b["cos_swap_to_kg"].median())]
    text_meds = [float(exp1_df["cos_swap_to_name"].median()), float(df7c["cos_swap_to_symbol"].median()), float(df8b["cos_swap_to_symbol"].median())]
    ablat_meds = [float(exp1_df["cos_blind"].median()), float(df7c["cos_symbol_only_no_kg"].median()), float(df8b["cos_symbol_only_no_kg"].median())]
    xm = np.arange(3); wm = 0.25
    b_s = ax.bar(xm - wm, struct_meds, width=wm, color="#0f766e", label="Swap → Structure / STRING-KG")
    b_t = ax.bar(xm, text_meds, width=wm, color="#dc2626", label="Swap → Name / Gene Symbol")
    b_o = ax.bar(xm + wm, ablat_meds, width=wm, color="#0284c7", label="Blind-Name (Drug) / No-KG (CRISPR)")
    for bars in (b_s, b_t, b_o):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, max(h, 0.0) + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_xticks(xm); ax.set_xticklabels(mod_labels, fontsize=8.0)
    ax.set_ylim(-0.04, 1.08)
    ax.set_ylabel("Median Stage-2 Residual Cosine Similarity")
    ax.set_title(f"D. Unified Causal Grounding Across All 3 Modalities\nExp 8B CRISPRa: STRING-KG wins {e8s['exp8b_kg_wins_count']}/12 (KDI={e8s['exp8b_kdi_median_ci'][0]:+.3f}, p={fmt_p(e8s['exp8b_wilcoxon_kg_vs_symbol_p'])})")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("Figure 7. Norman 2019 [In-Distribution Audit]: Epistasis Double-Counting Failure & Unified 3-Modality Causality",
                 fontsize=11.9, fontweight="bold", y=0.985)
    fig.savefig(FIGURES / "fig7_norman_epistasis_and_crispra_kg.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 8: SciPlex 3 A549 Real 4-Decade Dose vs LODO Ridge + Natural-<eos> 2048-Tok Control
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.2))
    plt.subplots_adjust(wspace=0.28, hspace=0.38)
    e9s = v2_summary["exp9_summary"]
    doses_9 = [0.01, 0.1, 1.0, 10.0]

    # Panel A: Pearson Delta across 4 Real Doses
    ax = axes[0, 0]
    xd = np.arange(4); wd = 0.25
    ms_by_d = [df9[df9["dose_um"] == dv]["pearson_ms"].median() for dv in doses_9]
    cg_by_d = [df9[df9["dose_um"] == dv]["pearson_cg"].median() for dv in doses_9]
    rd_by_d = [df9[df9["dose_um"] == dv]["pearson_ridge"].median() for dv in doses_9]
    b1 = ax.bar(xd - wd, ms_by_d, width=wd, color="#94a3b8", label="Mean-Shift (A549 Global)")
    b2 = ax.bar(xd, cg_by_d, width=wd, color="#0f766e", label="CellGemma 160-tok (~1.3% dense) [ID]")
    b3 = ax.bar(xd + wd, rd_by_d, width=wd, color="#2563eb", label="LODO Ridge(Morgan+Dose) [100% OOD!]")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, max(h, 0.0) + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xd); ax.set_xticklabels([f"{dv} µM" for dv in doses_9], fontsize=8.7)
    ax.set_ylim(-0.04, 0.85)
    ax.set_ylabel("Median Pearson r across 3,508 Measured Genes")
    ax.set_title(f"A. SciPlex 3 A549 Dense Accuracy (96 Conditions)\nAll-96: OOD Ridge={e9s['all96_pearson_ridge_median_ci'][0]:.3f} vs CG-160={e9s['all96_pearson_cg_median_ci'][0]:.3f} (p{fmt_p(e9s['all96_wilcoxon_cg_vs_ridge_p'])})")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Real vs Predicted 4-Decade L2 Trajectories (12 Strong Drugs)
    ax = axes[0, 1]
    lxs = np.log10(doses_9)
    strong_drugs = df9_drugs[df9_drugs["tier"] == "strong"]["drug"].tolist()
    for dn in strong_drugs:
        sub = df9[df9["drug"] == dn].sort_values("dose_um")
        ax.plot(lxs, sub["real_l2"].values, color="#dc2626", alpha=0.22, lw=1.0)
        ax.plot(lxs, sub["cg_l2"].values, color="#0f766e", alpha=0.25, lw=1.0)
        ax.plot(lxs, sub["ridge_l2"].values, color="#2563eb", alpha=0.22, lw=1.0)
    med_real = [df9[(df9["tier"] == "strong") & (df9["dose_um"] == dv)]["real_l2"].median() for dv in doses_9]
    med_cg = [df9[(df9["tier"] == "strong") & (df9["dose_um"] == dv)]["cg_l2"].median() for dv in doses_9]
    med_rd = [df9[(df9["tier"] == "strong") & (df9["dose_um"] == dv)]["ridge_l2"].median() for dv in doses_9]
    ax.plot(lxs, med_real, color="#b91c1c", lw=2.8, marker="o", ms=6, label=f"Real Wet-Lab (med ΔL2={e9s['strong12_real_delta_l2_median']:+.2f})")
    ax.plot(lxs, med_rd, color="#1d4ed8", lw=2.6, marker="^", ms=6, label=f"LODO Ridge [OOD] (med ΔL2={e9s['strong12_ridge_delta_l2_median']:+.2f})")
    ax.plot(lxs, med_cg, color="#0f766e", lw=2.6, marker="s", ms=6, label=f"CellGemma 160-tok (med ΔL2={e9s['strong12_cg_delta_l2_median']:+.2f})")
    ax.set_xticks(lxs); ax.set_xticklabels([f"{dv} µM" for dv in doses_9], fontsize=8.6)
    ax.set_ylabel("Transcriptional Shift Magnitude (L2 Norm)")
    ax.set_title("B. 4-Decade Dose-Response Trajectories (12 Potent Drugs)\nReal Wet-Lab Escalation vs. Truncated Sparsity & Ridge")
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)

    # Panel C: Stage-1 Sign Accuracy vs Real L2 at 10 uM
    ax = axes[1, 0]
    tier_col = {"strong": "#dc2626", "moderate": "#f59e0b", "flat": "#64748b"}
    for t_name in ("strong", "moderate", "flat"):
        sub = df9_10[df9_10["tier"] == t_name]
        ax.scatter(sub["real_l2"], sub["s1_sign_acc"] * 100, s=54, color=tier_col[t_name], edgecolor="white", lw=0.6, label=f"{t_name.title()} (n={len(sub)})", zorder=4)
    ax.axhline(50.0, color="#334155", ls=":", lw=1.0)
    manual_8c = {
        "Panobinostat": (13.3, 102.5),
        "Trichostatin": (12.2, 95.5),
        "Pracinostat": (11.6, 88.5),
        "Belinostat": (13.2, 79.0),
        "Rigosertib": (8.0, 102.0),
        "Quercetin": (4.6, 71.0),
    }
    for dname, (xt, yt) in manual_8c.items():
        sub_d = df9_10[df9_10["drug"] == dname]
        if len(sub_d):
            rr = sub_d.iloc[0]
            ax.annotate(dname, xy=(rr["real_l2"], rr["s1_sign_acc"] * 100), xytext=(xt, yt),
                        fontsize=7.4, fontweight="bold", color="#0f172a", arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8))
    ax.set_ylim(30, 108)
    ax.set_xlabel("Real Wet-Lab L2 Shift at 10 µM (SciPlex 3 A549)")
    ax.set_ylabel("Pure Stage-1 +GENE/-GENE Sign Accuracy (%)")
    ax.set_title(f"C. Stage-1 Knows Potent 10 µM DEGs Despite Sparse 160-Tok Cap\nStrong-12 @ 10 µM Sign Acc = {e9s['strong10uM_s1_sign_acc_median']*100:.1f}% (All-96: {e9s['all96_s1_sign_acc_median']*100:.1f}%)")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # Panel D: EXP 10 UNTRUNCATED NATURAL-<eos> (2,048 TOKENS) CONTROL!
    ax = axes[1, 1]
    if len(df10):
        wet10 = df10[df10["decoder"].isin(["k562", "norman", "sciplex"])].copy()
        wet10 = wet10[wet10["untrunc_pearson_r"].notna()].reset_index(drop=True)
        keep_ids = [
            "e7a_adamson_kd_hspa5", "e7a_adamson_kd_eif2s1", "e7a_adamson_kd_eif2b4",
            "e8a_nm_single_cebpa", "e8a_nm_single_klf1", "e8a_nm_additive_cebpa__klf1",
            "e9_sp_panobinostat_10p0um", "e9_sp_panobinostat_0p01um", "e9_sp_belinostat_10p0um", "e9_sp_quercetin_10p0um",
        ]
        sub10 = wet10[wet10["run_id"].isin(keep_ids)].copy()
        sub10["order"] = sub10["run_id"].apply(lambda x: keep_ids.index(x))
        sub10 = sub10.sort_values("order").reset_index(drop=True)
        lbl_map = {
            "e7a_adamson_kd_hspa5": "OOD HSPA5", "e7a_adamson_kd_eif2s1": "OOD EIF2S1", "e7a_adamson_kd_eif2b4": "OOD EIF2B4",
            "e8a_nm_single_cebpa": "NM CEBPA", "e8a_nm_single_klf1": "NM KLF1", "e8a_nm_additive_cebpa__klf1": "NM CEBPA+KLF1",
            "e9_sp_panobinostat_10p0um": "SP Pano 10µM", "e9_sp_panobinostat_0p01um": "SP Pano 0.01µM",
            "e9_sp_belinostat_10p0um": "SP Beli 10µM", "e9_sp_quercetin_10p0um": "SP Querc 10µM",
        }
        y_d = np.arange(len(sub10)); h_d = 0.26
        ax.barh(y_d - h_d, sub10["trunc160_pearson_r"].values, height=h_d, color="#dc2626", alpha=0.80, label="CellGemma 160-tok (Raw)")
        ax.barh(y_d, sub10["untrunc_pearson_r"].values, height=h_d, color="#0f766e", alpha=0.90, label="CellGemma 2048-tok (<eos>)")
        ax.barh(y_d + h_d, sub10["baseline_pearson_r"].values, height=h_d, color="#2563eb", alpha=0.80, label="Baseline (MS / Add / OOD Ridge)")
        ax.axvline(0, color="#334155", lw=0.8)
        ax.set_xlim(0.0, 1.08)
        ax.set_yticks(y_d); ax.set_yticklabels([lbl_map.get(r, r) for r in sub10["run_id"]], fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlabel("Whole-Transcriptome Pearson r vs. Real Wet-Lab Δ")
        ax.set_title("D. Untruncated Natural-<eos> (2,048 tok) Control (n=22)\nRescues OOD & Norman; Yet OOD Ridge Still Beats 6/6 SciPlex 3")
        ax.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.94)
    else:
        ax.text(0.5, 0.5, "Pending Exp 10", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle("Figure 8. SciPlex 3 A549 [In-Dist.] vs. OOD LODO Ridge & Untruncated Natural-<eos> (2,048-Token) Control",
                 fontsize=11.9, fontweight="bold", y=0.985)
    fig.savefig(FIGURES / "fig8_sciplex3_real_dose_vs_ridge.png", bbox_inches="tight")
    plt.close(fig)

    print("[DONE] Generated Figures 5, 6, 7, 8 + all v2.0 curated CSVs & updated audit_data.json!")


if __name__ == "__main__":
    main()
