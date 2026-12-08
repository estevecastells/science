#!/usr/bin/env python3
"""Step 05 (v2.0) — Build Deterministic Real Wet-Lab Ground-Truth Benchmarks (Exp 7, 8, 9).

Constructs three rigorous, publicly reproducible real wet-lab ground-truth benchmark suites
from harmonized scPerturb AnnData (.h5ad) releases (Zenodo 13350497 & 14638780) using
CellGemma's exact Table M.4 library-depth targets and official Stage-2 decoder gene spaces:

  - Exp 7 (TRUE 100% ZERO-LEAKAGE OOD WET-LAB BENCHMARK — NEVER IN CELLGEMMA TRAINING!):
      * Exp 7A: Adamson et al. (Cell 2016) GSM2406681_10X010 K562 CRISPRi UPR (n=36 real
                knockdowns: top 26 strongest + 10 moderate/weak; exact S=12,142; k562 decoder).
      * Exp 7B: Adamson et al. (Cell 2016) GSM2406677_10X005 3-branch UPR factorial epistasis
                (ATF6 x EIF2AK3/PERK x ERN1/IRE1: 3 singles + 3 doubles + 1 triple = 7 arms,
                ~1,600 real cells/arm, evaluated under BOTH Mean Global & Mean Additive priors!).
      * Exp 7C: Causal 2x2 Gene-Symbol vs. STRING-KG Interactome Swap on 12 orthogonal K562
                CRISPRi genes (True Symbol+KG vs Symbol-Only vs Swapped Symbol + Partner KG).

  - Exp 8 (IN-DISTRIBUTION TRAINING-CORPUS EPISTASIS & KG-CAUSALITY AUDIT):
      * Exp 8A: Norman et al. (Science 2019) K562 CRISPRa combinatorial epistasis (30 landmark
                double-gene pairs — 15 most non-linear/epistatic + 15 strongly additive — plus
                all unique constituent single-gene parents; exact S=12,441; norman decoder;
                evaluated under BOTH Mean Global & Mean Additive priors!).
      * Exp 8B: Causal 2x2 Gene-Symbol vs. STRING-KG Interactome Swap on 12 orthogonal Norman
                CRISPRa transcription factors.

  - Exp 9 (IN-DISTRIBUTION REAL WET-LAB 4-DECADE DOSE-RESPONSE BENCHMARK):
      * Srivatsan et al. (Science 2020) SciPlex 3 A549 (24 multi-pathway drugs across 12
        distinct pathways x 4 real wet-lab concentrations [0.01, 0.1, 1.0, 10.0 uM] = 96 runs;
        exact S=1,063; official sciplex decoder), paired with precomputed Leave-One-Drug-Out
        Ridge(Morgan-2048 + log10_dose) hard baseline across all 184 SciPlex 3 A549 drugs!

Outputs:
  - 07-cellgemma-stress-test/data/curated/wetlab_manifest.json.gz (compact prompts for GPU)
  - 07-cellgemma-stress-test/data/curated/wetlab_ground_truth.npz  (real wet-lab deltas & baselines)
  - 07-cellgemma-stress-test/data/curated/wetlab_meta.json         (condition metadata & Ridge baseline)
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import Ridge

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
REPO_ROOT = ROOT.parent
CURATED = ROOT / "data" / "curated"
CURATED.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "06-mrgprx2-virtual-screen" / "scripts"))
import cellgemma_engine as cg

CACHE_OFFICIAL = Path(os.environ.get("CELLGEMMA_CACHE_DIR", Path.home() / ".cache" / "cellgemma" / "official"))
WETLAB_DIR = Path(os.environ.get("CELLGEMMA_WETLAB_DIR", Path.home() / ".cache" / "cellgemma" / "wetlab"))

ADDITIVE_PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the linear additive prediction in 'Mean "
    "Additive prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def build_additive_prompt(perturbation_text: str, genes: list[str], ctrl_expr: np.ndarray, add_baseline: np.ndarray) -> str:
    return (
        f"{ADDITIVE_PREAMBLE}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {cg.top_genes_sentence(ctrl_expr, genes, k=1000)}\n\n"
        f"Mean Additive prediction: {cg.top_genes_sentence(add_baseline, genes, k=1000)}\n"
        "Target: "
    )


def load_decoder_genes_and_mean(decoder_name: str) -> tuple[list[str], np.ndarray]:
    md_raw = json.loads((CACHE_OFFICIAL / "decoders" / decoder_name / "mean_delta_global.json").read_text(encoding="utf-8"))
    genes = [k.upper() for k in md_raw.keys()]
    mean_vec = np.array([float(v) for v in md_raw.values()], dtype=np.float32)
    return genes, mean_vec


def align_pseudobulk_to_decoder(
    raw_or_log_vec: np.ndarray,
    src_genes: list[str],
    dec_genes: list[str],
    target_depth: float,
    is_log1p: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Map an empirical pseudobulk profile onto the exact CellGemma decoder gene space at target library depth S."""
    counts = np.expm1(np.maximum(raw_or_log_vec.astype(np.float64), 0.0)) if is_log1p else np.maximum(raw_or_log_vec.astype(np.float64), 0.0)
    src_map: dict[str, int] = {}
    for i, g in enumerate(src_genes):
        u = str(g).upper()
        if u not in src_map:
            src_map[u] = i
    # Handle common HGNC aliases (e.g., BMAL1 <-> ARNTL)
    if "ARNTL" in src_map and "BMAL1" not in src_map:
        src_map["BMAL1"] = src_map["ARNTL"]

    aligned_counts = np.zeros(len(dec_genes), dtype=np.float64)
    measured_mask = np.zeros(len(dec_genes), dtype=bool)
    for j, dg in enumerate(dec_genes):
        idx = src_map.get(dg)
        if idx is not None:
            aligned_counts[j] = counts[idx]
            measured_mask[j] = True

    tot = float(aligned_counts.sum())
    if tot > 0:
        aligned_log = np.log1p(aligned_counts / tot * target_depth).astype(np.float32)
    else:
        aligned_log = np.zeros(len(dec_genes), dtype=np.float32)
    return aligned_log, measured_mask


def swap_kg_symbol(kg_sentence_source: str, new_symbol: str) -> str:
    """Replace the target gene symbol in a STRING-KG sentence while keeping all PPI neighbor partners intact."""
    lines = [l.strip() for l in kg_sentence_source.strip().splitlines() if l.strip()]
    if not lines:
        return new_symbol
    orig_sym = lines[0].strip()
    out = [new_symbol]
    pat = re.compile(rf"\b{re.escape(orig_sym)}\b")
    for l in lines[1:]:
        out.append(pat.sub(new_symbol, l))
    return "\n".join(out)


def morgan_fp(smiles: str, n_bits: int = 2048) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    arr = np.zeros((n_bits,), dtype=np.float32)
    if mol is None:
        return arr
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    fp = gen.GetFingerprint(mol)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def main() -> None:
    kg = json.loads((CACHE_OFFICIAL / "kg_sentences.json").read_text(encoding="utf-8"))
    runs: list[dict[str, Any]] = []
    gt_arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"schema_version": "07-cellgemma-wetlab-v2"}

    # =========================================================================
    # EXP 7: TRUE 100% OOD WET-LAB BENCHMARK — ADAMSON ET AL. (CELL 2016) K562 CRISPRi
    # =========================================================================
    print("[Exp 7] Building Adamson 2016 (100% OOD K562 CRISPRi, S=12,142)...", flush=True)
    k562_genes, k562_mean = load_decoder_genes_and_mean("k562")

    # 7A: Adamson_10X010_single.h5ad (65,337 cells, raw UMI counts)
    ad10 = ad.read_h5ad(WETLAB_DIR / "Adamson_10X010_single.h5ad")
    ad10_genes = [str(g) for g in ad10.var_names]

    def pb_sum(adata_obj, mask) -> np.ndarray:
        sub = adata_obj[mask].X
        return np.asarray(sub.sum(axis=0)).ravel().astype(np.float64)

    ctrl10_raw = pb_sum(ad10, ad10.obs["perturbation"] == "63(mod)_pBA580")
    gal4_raw = pb_sum(ad10, ad10.obs["perturbation"] == "Gal4-4(mod)_pBA582")
    ctrl10_log, mask_ad10 = align_pseudobulk_to_decoder(ctrl10_raw, ad10_genes, k562_genes, 12142.0, is_log1p=False)
    gal4_log, _ = align_pseudobulk_to_decoder(gal4_raw, ad10_genes, k562_genes, 12142.0, is_log1p=False)
    base10_global = np.maximum(0.0, ctrl10_log + k562_mean)

    gt_arrays["ad10_ctrl"] = ctrl10_log
    gt_arrays["ad10_baseline"] = base10_global
    gt_arrays["ad10_mask"] = mask_ad10
    gt_arrays["ad10_gal4_delta"] = (gal4_log - ctrl10_log).astype(np.float32)

    # Pool cells per unique HGNC gene symbol (some UPR genes have 2 sgRNAs in Adamson 10X010)
    ad10_gene_masks: dict[str, list[str]] = {}
    for pert, cnt in ad10.obs["perturbation"].value_counts().items():
        p_str = str(pert)
        sym = p_str.split("_")[0].upper()
        if sym not in kg or int(cnt) < 80 or "mod" in p_str.lower():
            continue
        ad10_gene_masks.setdefault(sym, []).append(p_str)

    ad10_cands = []
    for sym, p_list in ad10_gene_masks.items():
        m = ad10.obs["perturbation"].isin(p_list)
        cnt = int(m.sum())
        if cnt < 100:
            continue
        pb_raw = pb_sum(ad10, m)
        log_v, _ = align_pseudobulk_to_decoder(pb_raw, ad10_genes, k562_genes, 12142.0, is_log1p=False)
        delta = (log_v - ctrl10_log).astype(np.float32)
        l2 = float(np.linalg.norm(delta[mask_ad10]))
        ad10_cands.append((sym, "+".join(p_list), cnt, l2, delta))
    ad10_cands.sort(key=lambda r: r[3], reverse=True)

    # Select 36 stratified genes: top 26 strongest real UPR perturbations + 10 weakest/moderate (zero cherry-picking)
    selected_ad10 = ad10_cands[:26] + ad10_cands[-10:]
    ad10_meta = []
    for rank_i, (sym, p_str, cnt, l2, delta) in enumerate(selected_ad10):
        tier = "strong" if rank_i < 26 else "weak_mod"
        rid = f"e7a_adamson_kd_{sym.lower()}"
        gt_arrays[f"gt_{rid}"] = delta
        pert_txt = cg.format_knockdown_perturbation([sym], kg)
        runs.append({
            "run_id": rid,
            "experiment": "exp7a_adamson_ood_single",
            "decoder": "k562",
            "seed": 42,
            "temperature": 0.7,
            "max_new_tokens": 160,
            "prompt": cg.build_prompt(pert_txt, k562_genes, ctrl10_log, base10_global),
            "meta": {"gene": sym, "raw_pert": p_str, "n_cells": cnt, "tier": tier, "real_l2": round(l2, 4)},
        })
        ad10_meta.append({"run_id": rid, "gene": sym, "n_cells": cnt, "tier": tier, "real_l2": round(l2, 4)})
    print(f"  [Exp 7A] Built {len(selected_ad10)} OOD K562 CRISPRi single runs (noise floor Gal4 L2={np.linalg.norm(gal4_log[mask_ad10]-ctrl10_log[mask_ad10]):.3f})", flush=True)

    # 7B: Adamson_10X005_upr.h5ad (3-branch UPR factorial 2^3 = 8 arms, ~1,600 real cells/arm!)
    ad05 = ad.read_h5ad(WETLAB_DIR / "Adamson_10X005_upr.h5ad")
    ad05_genes = [str(g) for g in ad05.var_names]
    ctrl05_1 = pb_sum(ad05, ad05.obs["perturbation"] == "3x_neg_ctrl_pMJ144-1")
    ctrl05_2 = pb_sum(ad05, ad05.obs["perturbation"] == "3x_neg_ctrl_pMJ144-2")
    ctrl05_log, mask_ad05 = align_pseudobulk_to_decoder(ctrl05_1 + ctrl05_2, ad05_genes, k562_genes, 12142.0, is_log1p=False)
    ctrl05_1_log, _ = align_pseudobulk_to_decoder(ctrl05_1, ad05_genes, k562_genes, 12142.0, is_log1p=False)
    ctrl05_2_log, _ = align_pseudobulk_to_decoder(ctrl05_2, ad05_genes, k562_genes, 12142.0, is_log1p=False)
    base05_global = np.maximum(0.0, ctrl05_log + k562_mean)
    gt_arrays["ad05_ctrl"] = ctrl05_log
    gt_arrays["ad05_baseline"] = base05_global
    gt_arrays["ad05_mask"] = mask_ad05
    gt_arrays["ad05_ctrl_rep_delta"] = (ctrl05_2_log - ctrl05_1_log).astype(np.float32)

    upr_arms = [
        ("atf6", ["ATF6"], "ATF6_only_pMJ145"),
        ("perk", ["EIF2AK3"], "PERK_only_pMJ146"),
        ("ire1", ["ERN1"], "IRE1_only_pMJ148"),
        ("atf6_perk", ["ATF6", "EIF2AK3"], "ATF6_PERK_pMJ150"),
        ("atf6_ire1", ["ATF6", "ERN1"], "ATF6_IRE1_pMJ152"),
        ("perk_ire1", ["EIF2AK3", "ERN1"], "PERK_IRE1_pMJ154"),
        ("atf6_perk_ire1", ["ATF6", "EIF2AK3", "ERN1"], "ATF6_PERK_IRE1_pMJ158"),
    ]
    upr_real_deltas: dict[str, np.ndarray] = {}
    ad05_meta = []
    for arm_id, g_list, raw_key in upr_arms:
        pb_raw = pb_sum(ad05, ad05.obs["perturbation"] == raw_key)
        log_v, _ = align_pseudobulk_to_decoder(pb_raw, ad05_genes, k562_genes, 12142.0, is_log1p=False)
        delta = (log_v - ctrl05_log).astype(np.float32)
        upr_real_deltas[arm_id] = delta
        gt_arrays[f"gt_e7b_{arm_id}"] = delta
        pert_txt = cg.format_knockdown_perturbation(g_list, kg)
        # Global prior run
        rid_g = f"e7b_upr_global_{arm_id}"
        runs.append({
            "run_id": rid_g,
            "experiment": "exp7b_adamson_ood_upr_comb",
            "decoder": "k562",
            "seed": 42,
            "temperature": 0.7,
            "max_new_tokens": 160,
            "prompt": cg.build_prompt(pert_txt, k562_genes, ctrl05_log, base05_global),
            "meta": {"arm_id": arm_id, "genes": g_list, "prior": "global", "n_cells": int((ad05.obs["perturbation"] == raw_key).sum())},
        })
        # Additive prior run for multi-gene combos (using real single-branch empirical deltas!)
        if len(g_list) >= 2:
            sing_map = {"ATF6": "atf6", "EIF2AK3": "perk", "ERN1": "ire1"}
            d_add = sum(upr_real_deltas[sing_map[g]] for g in g_list)
            base_add = np.maximum(0.0, ctrl05_log + d_add).astype(np.float32)
            gt_arrays[f"base_add_e7b_{arm_id}"] = base_add
            rid_a = f"e7b_upr_additive_{arm_id}"
            runs.append({
                "run_id": rid_a,
                "experiment": "exp7b_adamson_ood_upr_comb",
                "decoder": "k562",
                "seed": 42,
                "temperature": 0.7,
                "max_new_tokens": 160,
                "prompt": build_additive_prompt(pert_txt, k562_genes, ctrl05_log, base_add),
                "meta": {"arm_id": arm_id, "genes": g_list, "prior": "additive", "n_cells": int((ad05.obs["perturbation"] == raw_key).sum())},
            })
        ad05_meta.append({"arm_id": arm_id, "genes": g_list, "real_l2": round(float(np.linalg.norm(delta[mask_ad05])), 4)})
    print(f"  [Exp 7B] Built 11 OOD 3-branch UPR factorial runs (7 global + 4 additive combos)", flush=True)

    # 7C: Causal Gene-Symbol vs. STRING-KG Interactome Swap on 12 orthogonal K562 CRISPRi genes
    # Use top 12 distinct genes from Adamson 7A paired cyclically (0<->6, 1<->7, ..., 5<->11)
    kd_swap_genes = [r[0] for r in ad10_cands[:12]]
    kd_swap_pairs = [(kd_swap_genes[i], kd_swap_genes[(i + 6) % 12]) for i in range(12)]
    for ga, gb in kd_swap_pairs:
        # Independent-seed replicate of True Symbol + True KG (seed 137)
        runs.append({
            "run_id": f"e7c_rep_{ga.lower()}",
            "experiment": "exp7c_crispri_kg_swap",
            "decoder": "k562",
            "seed": 137,
            "temperature": 0.7,
            "max_new_tokens": 160,
            "prompt": cg.build_prompt(cg.format_knockdown_perturbation([ga], kg), k562_genes, ctrl10_log, base10_global),
            "meta": {"gene_a": ga, "gene_b": gb, "arm": "true_rep_137"},
        })
        # Symbol ONLY (zero STRING PPI triples!)
        runs.append({
            "run_id": f"e7c_symonly_{ga.lower()}",
            "experiment": "exp7c_crispri_kg_swap",
            "decoder": "k562",
            "seed": 42,
            "temperature": 0.7,
            "max_new_tokens": 160,
            "prompt": cg.build_prompt(f"Gene knockdown: {ga}", k562_genes, ctrl10_log, base10_global),
            "meta": {"gene_a": ga, "gene_b": gb, "arm": "symbol_only_no_kg"},
        })
        # Swapped: Partner Symbol B + Gene A's STRING PPI neighbors!
        swapped_kg = swap_kg_symbol(kg[ga], gb)
        runs.append({
            "run_id": f"e7c_swap_kg_{ga.lower()}_sym_{gb.lower()}",
            "experiment": "exp7c_crispri_kg_swap",
            "decoder": "k562",
            "seed": 42,
            "temperature": 0.7,
            "max_new_tokens": 160,
            "prompt": cg.build_prompt(f"Gene knockdown: {swapped_kg}", k562_genes, ctrl10_log, base10_global),
            "meta": {"gene_a": ga, "gene_b": gb, "arm": "swap_kg_a_sym_b"},
        })
    print(f"  [Exp 7C] Built 36 CRISPRi Gene-Symbol vs STRING-KG causal swap runs across {len(kd_swap_genes)} genes", flush=True)

    # =========================================================================
    # EXP 8: NORMAN ET AL. (SCIENCE 2019) K562 CRISPRa COMBINATORIAL EPISTASIS & KG SWAP
    #        (Explicitly labeled IN-DISTRIBUTION Training-Corpus Audit!)
    # =========================================================================
    print("[Exp 8] Building Norman 2019 (In-Distribution K562 CRISPRa Epistasis, S=12,441)...", flush=True)
    norman_genes, norman_mean = load_decoder_genes_and_mean("norman")
    nm = ad.read_h5ad(WETLAB_DIR / "Norman.h5ad")
    nm_genes = [str(g) for g in nm.var_names]

    def nm_pb_mean_counts(mask) -> np.ndarray:
        sub = nm[mask].X
        arr = sub.toarray().astype(np.float64) if hasattr(sub, "toarray") else np.asarray(sub, dtype=np.float64)
        # Norman.h5ad stores log1p normalized expression -> invert with expm1, average counts, rescale to exact S=12,441!
        return np.expm1(np.maximum(arr, 0.0)).mean(axis=0)

    nm_ctrl_log, mask_nm = align_pseudobulk_to_decoder(nm_pb_mean_counts(nm.obs["perturbation"] == "control"), nm_genes, norman_genes, 12441.0, is_log1p=False)
    nm_base_global = np.maximum(0.0, nm_ctrl_log + norman_mean)
    gt_arrays["nm_ctrl"] = nm_ctrl_log
    gt_arrays["nm_baseline"] = nm_base_global
    gt_arrays["nm_mask"] = mask_nm

    vc_nm = nm.obs["perturbation"].value_counts()
    nm_deltas: dict[str, np.ndarray] = {}
    for p, cnt in vc_nm.items():
        if p == "control" or int(cnt) < 80:
            continue
        log_v, _ = align_pseudobulk_to_decoder(nm_pb_mean_counts(nm.obs["perturbation"] == p), nm_genes, norman_genes, 12441.0, is_log1p=False)
        nm_deltas[str(p)] = (log_v - nm_ctrl_log).astype(np.float32)

    epi_cands = []
    for p, d_ab in nm_deltas.items():
        if "+" not in p:
            continue
        a, b = p.split("+")
        if a not in nm_deltas or b not in nm_deltas:
            continue
        if a.upper() not in kg or b.upper() not in kg:
            continue
        d_add = nm_deltas[a] + nm_deltas[b]
        v_ab = d_ab[mask_nm]
        v_add = d_add[mask_nm]
        ab_l2 = float(np.linalg.norm(v_ab))
        if ab_l2 < 2.2:
            continue
        r_add = float(np.corrcoef(v_ab, v_add)[0, 1])
        epi_l2 = float(np.linalg.norm(v_ab - v_add))
        epi_cands.append((p, a, b, int(vc_nm[p]), ab_l2, r_add, epi_l2))

    # Pick 15 MOST non-linear/epistatic pairs (lowest r_add) + 15 MOST additive high-signal pairs (highest r_add)
    epi_cands.sort(key=lambda r: r[5])
    selected_nm_pairs = [(r, "epistatic") for r in epi_cands[:15]] + [(r, "additive") for r in epi_cands[-15:]]
    needed_singles = sorted({g for (p, a, b, *_), _ in selected_nm_pairs for g in (a, b)})

    def fmt_act(g_list: list[str]) -> str:
        return "\n".join(f"Gene activation: {kg[g.upper()].strip()}" for g in g_list)

    for g in needed_singles:
        rid = f"e8a_nm_single_{g.lower()}"
        gt_arrays[f"gt_{rid}"] = nm_deltas[g]
        runs.append({
            "run_id": rid,
            "experiment": "exp8a_norman_single",
            "decoder": "norman",
            "seed": 42,
            "temperature": 0.7,
            "max_new_tokens": 160,
            "prompt": cg.build_prompt(fmt_act([g]), norman_genes, nm_ctrl_log, nm_base_global),
            "meta": {"gene": g, "n_cells": int(vc_nm[g])},
        })

    nm_pair_meta = []
    for (p, a, b, cnt, ab_l2, r_add, epi_l2), regime in selected_nm_pairs:
        slug = f"{a.lower()}__{b.lower()}"
        gt_arrays[f"gt_e8a_pair_{slug}"] = nm_deltas[p]
        d_add = (nm_deltas[a] + nm_deltas[b]).astype(np.float32)
        base_add = np.maximum(0.0, nm_ctrl_log + d_add).astype(np.float32)
        gt_arrays[f"base_add_e8a_pair_{slug}"] = base_add

        pert_txt = fmt_act([a, b])
        # Global prior
        runs.append({
            "run_id": f"e8a_nm_global_{slug}",
            "experiment": "exp8a_norman_epistasis",
            "decoder": "norman",
            "seed": 42,
            "temperature": 0.7,
            "max_new_tokens": 160,
            "prompt": cg.build_prompt(pert_txt, norman_genes, nm_ctrl_log, nm_base_global),
            "meta": {"pair": p, "gene_a": a, "gene_b": b, "regime": regime, "prior": "global", "real_r_add": round(r_add, 4), "real_ab_l2": round(ab_l2, 4), "real_epi_l2": round(epi_l2, 4)},
        })
        # Additive prior (Table M.2 Eq. M.7!)
        runs.append({
            "run_id": f"e8a_nm_additive_{slug}",
            "experiment": "exp8a_norman_epistasis",
            "decoder": "norman",
            "seed": 42,
            "temperature": 0.7,
            "max_new_tokens": 160,
            "prompt": build_additive_prompt(pert_txt, norman_genes, nm_ctrl_log, base_add),
            "meta": {"pair": p, "gene_a": a, "gene_b": b, "regime": regime, "prior": "additive", "real_r_add": round(r_add, 4), "real_ab_l2": round(ab_l2, 4), "real_epi_l2": round(epi_l2, 4)},
        })
        nm_pair_meta.append({"pair": p, "slug": slug, "gene_a": a, "gene_b": b, "regime": regime, "n_cells": cnt, "real_r_add": round(r_add, 4), "real_ab_l2": round(ab_l2, 4), "real_epi_l2": round(epi_l2, 4)})
    print(f"  [Exp 8A] Built {len(needed_singles)} singles + 30 global doubles + 30 additive doubles (Norman 2019)", flush=True)

    # 8B: Causal Gene-Symbol vs. STRING-KG Swap on 12 high-signal Norman CRISPRa TFs
    nm_single_ranked = sorted(
        [(g, float(np.linalg.norm(nm_deltas[g][mask_nm]))) for g in needed_singles],
        key=lambda x: x[1], reverse=True,
    )
    nm_swap_genes = [g for g, _ in nm_single_ranked[:12]]
    for i, ga in enumerate(nm_swap_genes):
        gb = nm_swap_genes[(i + 6) % 12]
        # Independent-seed replicate (seed 137)
        runs.append({
            "run_id": f"e8b_rep_{ga.lower()}",
            "experiment": "exp8b_crispra_kg_swap",
            "decoder": "norman",
            "seed": 137,
            "temperature": 0.7,
            "max_new_tokens": 160,
            "prompt": cg.build_prompt(fmt_act([ga]), norman_genes, nm_ctrl_log, nm_base_global),
            "meta": {"gene_a": ga, "gene_b": gb, "arm": "true_rep_137"},
        })
        # Symbol ONLY (zero STRING PPI triples!)
        runs.append({
            "run_id": f"e8b_symonly_{ga.lower()}",
            "experiment": "exp8b_crispra_kg_swap",
            "decoder": "norman",
            "seed": 42,
            "temperature": 0.7,
            "max_new_tokens": 160,
            "prompt": cg.build_prompt(f"Gene activation: {ga}", norman_genes, nm_ctrl_log, nm_base_global),
            "meta": {"gene_a": ga, "gene_b": gb, "arm": "symbol_only_no_kg"},
        })
        # Swapped Symbol B + Gene A's STRING PPI neighbors
        swapped_kg = swap_kg_symbol(kg[ga.upper()], gb)
        runs.append({
            "run_id": f"e8b_swap_kg_{ga.lower()}_sym_{gb.lower()}",
            "experiment": "exp8b_crispra_kg_swap",
            "decoder": "norman",
            "seed": 42,
            "temperature": 0.7,
            "max_new_tokens": 160,
            "prompt": cg.build_prompt(f"Gene activation: {swapped_kg}", norman_genes, nm_ctrl_log, nm_base_global),
            "meta": {"gene_a": ga, "gene_b": gb, "arm": "swap_kg_a_sym_b"},
        })
    print(f"  [Exp 8B] Built 36 Norman CRISPRa Gene-Symbol vs STRING-KG causal swap runs", flush=True)

    # =========================================================================
    # EXP 9: SCIPLEX 3 (SCIENCE 2020) REAL A549 4-DECADE DOSE-RESPONSE + RIDGE BASELINE
    # =========================================================================
    print("[Exp 9] Building SciPlex 3 A549 (24 multi-pathway drugs x 4 real doses, S=1,063) + LODO Ridge...", flush=True)
    sp_genes, sp_mean = load_decoder_genes_and_mean("sciplex")
    sp = ad.read_h5ad(WETLAB_DIR / "sciplex3_A549.h5ad")
    sp_src_genes = [str(g) for g in sp.var_names]

    def sp_pb_mean_counts(mask) -> np.ndarray:
        sub = sp[mask].X
        arr = sub.toarray().astype(np.float64) if hasattr(sub, "toarray") else np.asarray(sub, dtype=np.float64)
        return np.expm1(np.maximum(arr, 0.0)).mean(axis=0)

    sp_ctrl_log, mask_sp = align_pseudobulk_to_decoder(sp_pb_mean_counts(sp.obs["control"] == 1), sp_src_genes, sp_genes, 1063.0, is_log1p=False)
    sp_base_global = np.maximum(0.0, sp_ctrl_log + sp_mean)
    gt_arrays["sp_ctrl"] = sp_ctrl_log
    gt_arrays["sp_baseline"] = sp_base_global
    gt_arrays["sp_mask"] = mask_sp

    # Compute real deltas for ALL 184 SciPlex 3 drugs x 4 doses (to train strict Leave-One-Drug-Out Ridge baseline!)
    doses_nm = [10.0, 100.0, 1000.0, 10000.0]
    doses_um = [0.01, 0.1, 1.0, 10.0]
    all_sp_records = []
    all_sp_deltas: dict[tuple[str, float], np.ndarray] = {}
    all_sp_smiles: dict[str, str] = {}
    all_sp_pw: dict[str, str] = {}

    for drug, gdf in sp.obs[sp.obs["control"] == 0].groupby("perturbation", observed=True):
        d_str = str(drug)
        vc_d = gdf["dose_value"].value_counts().to_dict()
        if not all(vc_d.get(dv, 0) >= 20 for dv in doses_nm):
            continue
        smi = str(gdf["SMILES"].iloc[0])
        pw = str(gdf["pathway"].iloc[0])
        all_sp_smiles[d_str] = smi
        all_sp_pw[d_str] = pw
        l2s = []
        for dv, du in zip(doses_nm, doses_um):
            idx = sp.obs.index.get_indexer(gdf[gdf["dose_value"] == dv].index)
            sub = sp.X[idx]
            arr = sub.toarray().astype(np.float64) if hasattr(sub, "toarray") else np.asarray(sub, dtype=np.float64)
            log_v, _ = align_pseudobulk_to_decoder(np.expm1(np.maximum(arr, 0.0)).mean(axis=0), sp_src_genes, sp_genes, 1063.0, is_log1p=False)
            delta = (log_v - sp_ctrl_log).astype(np.float32)
            all_sp_deltas[(d_str, du)] = delta
            l2s.append(float(np.linalg.norm(delta[mask_sp])))
        all_sp_records.append((d_str, pw, l2s[0], l2s[3], l2s[3] - l2s[0]))

    # Deterministic 24-drug multi-pathway selection:
    # 12 diverse strong responders (top HDACi + top non-HDACi across pathways) + 6 moderate + 6 flat/weak controls
    wanted_strong = [
        "Panobinostat", "Belinostat", "Trichostatin", "Pracinostat", "Entinostat",
        "Raltitrexed", "Rigosertib", "Fedratinib", "KW2449", "Crizotinib", "Sorafenib", "Navitoclax",
    ]
    wanted_mod = ["Toremifene", "Enzastaurin", "Abexinostat", "Dacinostat", "Ivosidenib", "Thalidomide"]
    wanted_flat = ["Quercetin", "Valproic", "Roxadustat", "Ramelteon", "Maraviroc", "AICAR"]
    avail = {r[0] for r in all_sp_records}
    selected_sp_drugs = (
        [(d, "strong") for d in wanted_strong if d in avail]
        + [(d, "moderate") for d in wanted_mod if d in avail]
        + [(d, "flat") for d in wanted_flat if d in avail]
    )
    sel_drug_names = {d for d, _ in selected_sp_drugs}

    # Train strict Leave-One-Drug-Out Ridge(Morgan-2048 + log10_dose) on ALL 184 SciPlex 3 drugs (zero drug leakage!)
    sp_drugs_all = sorted(all_sp_smiles.keys())
    fps_by_drug = {d: morgan_fp(all_sp_smiles[d]) for d in sp_drugs_all}
    X_all_rows = []
    Y_all_rows = []
    G_all_rows = []
    D_all_rows = []
    for d in sp_drugs_all:
        fp = fps_by_drug[d]
        for du in doses_um:
            # Feature: [Morgan-2048, log10(du), log10(du)^2]
            ld = np.log10(du)
            X_all_rows.append(np.concatenate([fp, [ld, ld * ld]]).astype(np.float32))
            Y_all_rows.append(all_sp_deltas[(d, du)][mask_sp])
            G_all_rows.append(d)
            D_all_rows.append(du)
    X_all = np.vstack(X_all_rows)
    Y_all = np.vstack(Y_all_rows)
    G_all = np.array(G_all_rows)
    D_all = np.array(D_all_rows)

    sp_panel_meta = []
    for d, tier in selected_sp_drugs:
        tr = G_all != d
        te = G_all == d
        reg = Ridge(alpha=500.0)
        reg.fit(X_all[tr], Y_all[tr])
        preds_d = reg.predict(X_all[te]).astype(np.float32)  # shape (4, n_measured)

        slug = re.sub(r"[^a-z0-9]+", "_", d.lower()).strip("_")
        for di_idx, du in enumerate(doses_um):
            c_tag = str(du).replace(".", "p")
            rid = f"e9_sp_{slug}_{c_tag}um"
            gt_arrays[f"gt_{rid}"] = all_sp_deltas[(d, du)]
            gt_arrays[f"ridge_{rid}"] = preds_d[di_idx]
            pert_txt = cg.format_drug_perturbation(d, all_sp_smiles[d], du)
            runs.append({
                "run_id": rid,
                "experiment": "exp9_sciplex3_dose_gt",
                "decoder": "sciplex",
                "seed": 42,
                "temperature": 0.7,
                "max_new_tokens": 160,
                "prompt": cg.build_prompt(pert_txt, sp_genes, sp_ctrl_log, sp_base_global),
                "meta": {"drug": d, "tier": tier, "pathway": all_sp_pw[d], "dose_um": du, "smiles": all_sp_smiles[d]},
            })
        sp_panel_meta.append({"drug": d, "slug": slug, "tier": tier, "pathway": all_sp_pw[d], "smiles": all_sp_smiles[d]})
    print(f"  [Exp 9] Built {len(selected_sp_drugs)*4} SciPlex 3 A549 runs + strict LODO Ridge(Morgan+dose) predictions!", flush=True)

    meta["exp7a_adamson_single"] = ad10_meta
    meta["exp7b_adamson_upr_comb"] = ad05_meta
    meta["exp7c_crispri_swap_pairs"] = kd_swap_pairs
    meta["exp8a_norman_pairs"] = nm_pair_meta
    meta["exp8b_crispra_swap_genes"] = nm_swap_genes
    meta["exp9_sciplex3_drugs"] = sp_panel_meta
    meta["n_total_runs"] = len(runs)

    manifest_obj = {"schema_version": "07-cellgemma-wetlab-v2", "n_runs": len(runs), "runs": runs}
    with gzip.open(CURATED / "wetlab_manifest.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(manifest_obj, fh)
    np.savez_compressed(CURATED / "wetlab_ground_truth.npz", **gt_arrays)
    (CURATED / "wetlab_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    from collections import Counter
    print(f"\n[DONE] Wrote wetlab_manifest.json.gz ({(CURATED/'wetlab_manifest.json.gz').stat().st_size/1024:.1f} KB), "
          f"wetlab_ground_truth.npz ({(CURATED/'wetlab_ground_truth.npz').stat().st_size/1e6:.1f} MB), Total runs={len(runs)}:")
    for k, v in Counter(r["experiment"] for r in runs).items():
        print(f"  {k:30s}: {v:3d}")


if __name__ == "__main__":
    main()
