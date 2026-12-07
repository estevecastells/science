#!/usr/bin/env python3
"""Step 3 — Full Statistical Analysis, Stage-2 Reconstruction & Publication Figure
Generation for Investigation 07 (`07-cellgemma-stress-test`).

Reconstructs exact continuous Stage-2 expression & residual vectors for all 324 native
unquantized BF16 CellGemma runs using DeepMind's official `tahoe` and `parse`
ExpressionDecoders (pure NumPy, <1e-5 float32 parity with PyTorch), computes:
  - Exp 1: 2x2 Name x SMILES Causal Swap Attribution (n=40 drugs, 8 classes, SDI,
           Wilcoxon p-values, 10,000-resample bootstrap 95% CIs, butane-decoy name
           hallucination control, and deterministic greedy T=0.0 verification)
  - Exp 2: Clinical Stereochemistry / Enantiomer Sensitivity across all 9 FDA ChEMBL
           enantiomer pairs (T=0.7 named vs replicate floor + T=0.0 zero-noise blinded
           mirror-image @ vs @@ optical antipode inversion)
  - Exp 3: 4-Decade Dose-Response Monotonicity (12 drugs x 0.005, 0.05, 0.5, 5.0 uM)
  - Exp 4: 4-Lineage Primary Human PBMC (10x pbmc3k, S=52,998) x 8 Cytokines Specificity
  - Exp 5: Native Unquantized BF16 GPU vs Local CPU Q6_K GGUF Precision Parity

Exports curated CSV/JSON tables, web app data bundle (`docs/cellgemma-audit/data/audit_data.json`),
and 4 publication-grade 300-DPI figures.

Strict computational research software only — never clinical advice.
"""

from __future__ import annotations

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
FIGURES.mkdir(parents=True, exist_ok=True)
WEB_DATA.mkdir(parents=True, exist_ok=True)

ENGINE_DIR = REPO_ROOT / "06-mrgprx2-virtual-screen" / "scripts"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cellgemma_engine as cg
from importlib import import_module

# Load PBMC helper from 01_build_experiment_suite
suite_mod = import_module("01_build_experiment_suite")

CACHE_DIR = cg.DEFAULT_CACHE_DIR
PBMC_DIR = Path.home() / ".cache" / "cellgemma" / "pbmc3k" / "filtered_gene_bc_matrices" / "hg19"

# Pathway panels for Tahoe drugs & Parse human PBMC immune lineages
TAHOE_PATHWAYS: dict[str, list[str]] = {
    "HDAC_Chromatin": [
        "H1-0", "H1-2", "H1-3", "H1-4", "H1-5", "H1-10", "H2AZ1", "H2BC11",
        "H2BC21", "H3-3B", "H3C2", "H4C3", "HMGA1", "HMGB1", "CALR", "DHRS2",
    ],
    "MAPK_Growth": [
        "DUSP4", "DUSP5", "DUSP6", "EGR1", "FOS", "JUN", "MYC",
        "SPRY2", "SPRY4", "ETV4", "ETV5", "CCND1", "SERPINE1", "IGFBP3",
    ],
    "p53_DNADamage": [
        "CDKN1A", "MDM2", "GADD45A", "GADD45B", "BTG2", "TP53I3", "DDB2",
        "BBC3", "BAX", "SESN1", "MKI67", "TOP2A", "CDK1", "CCNB1", "PCNA",
    ],
    "Proteostasis_ER": [
        "HSPA5", "HSPA1A", "HSPA1B", "HSP90AA1", "HSP90AB1", "DDIT3", "ATF3",
        "ATF4", "XBP1", "NQO1", "HMOX1", "TXNRD1", "GCLM", "SLC7A11", "SQSTM1",
    ],
    "Glucocorticoid": [
        "FKBP5", "TSC22D3", "PER1", "DUSP1", "SGK1", "ZBTB16", "NFKBIA",
        "ERRFI1", "NR3C1", "NR1D1", "PER2", "KLF9", "ANGPTL4",
    ],
}

PBMC_PATHWAYS: dict[str, list[str]] = {
    "IFN_ISG": [
        "STAT1", "GBP1", "GBP2", "GBP4", "GBP5", "CXCL9", "CXCL10", "CXCL11", "IDO1",
        "WARS1", "ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "IRF1", "B2M", "PSMB9",
    ],
    "NFkB_Inflam": [
        "NFKBIA", "NFKB1", "NFKB2", "TNFAIP3", "SOD2", "ICAM1", "CCL2", "CCL3", "CCL4",
        "CXCL8", "IL1B", "IL6", "TNF", "PTGS2", "RELB", "TRAF1", "BIRC3", "PLAUR",
    ],
    "Type2_Allergic": [
        "CCL17", "CCL22", "CCL26", "ALOX15", "FCER2", "SOCS1", "CISH", "IL4R", "IL13RA1",
        "STAT6", "GATA3", "MRC1", "TGM2", "CD209", "CCL13", "CCL18", "MAOA", "IL31RA", "OSMR",
    ],
    "IL2_Lymphocyte": [
        "IL2RA", "CISH", "SOCS1", "SOCS2", "BCL2", "GZMB", "PRF1", "IFNG", "LTA",
        "TNFRSF4", "TNFRSF9", "MYC", "CCND2", "CDK6", "PIM1", "BHLHE40",
    ],
    "Myeloid_Innate": [
        "S100A8", "S100A9", "S100A12", "LYZ", "CD14", "FCN1", "VCAN", "CXCL2",
        "CXCL3", "CCL20", "IL1RN", "SERPINB2", "PTGS2", "NAMPT", "CLEC4E",
    ],
}

CLASS_ORDER = [
    "HDACi", "MAPKi", "Proteostasis", "DNA_PARP",
    "RTKi", "CellCycle", "Glucocorticoid", "Benign",
]
CLASS_COLORS = {
    "HDACi": "#c0392b",
    "MAPKi": "#d35400",
    "Proteostasis": "#8e44ad",
    "DNA_PARP": "#e67e22",
    "RTKi": "#2980b9",
    "CellCycle": "#16a085",
    "Glucocorticoid": "#27ae60",
    "Benign": "#7f8c8d",
}


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def signed_jaccard(up_a: list[str], dn_a: list[str], up_b: list[str], dn_b: list[str]) -> float:
    sa = {f"+{g}" for g in up_a} | {f"-{g}" for g in dn_a}
    sb = {f"+{g}" for g in up_b} | {f"-{g}" for g in dn_b}
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / len(sa | sb))


def bootstrap_ci(vals: np.ndarray, stat_fn=np.median, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = np.apply_along_axis(stat_fn, 1, arr[idx])
    return (float(stat_fn(arr)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def score_panels(res_vec: np.ndarray, up: list[str], dn: list[str], g2i: dict[str, int], panels: dict[str, list[str]]) -> dict[str, Any]:
    up_s, dn_s = set(up), set(dn)
    out = {}
    for pname, gl in panels.items():
        idxs = [g2i[g] for g in gl if g in g2i]
        hits = [f"+{g}" for g in gl if g in up_s] + [f"-{g}" for g in gl if g in dn_s]
        out[pname] = {
            "n_hits": len(hits),
            "hits": hits,
            "mean_abs_res": round(float(np.mean(np.abs(res_vec[idxs]))), 5) if idxs else 0.0,
            "signed_mean_res": round(float(np.mean(res_vec[idxs])), 5) if idxs else 0.0,
        }
    return out


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def main() -> None:
    setup_mpl()

    manifest_raw_p = CURATED / "experiment_manifest.json"
    manifest_gz_p = CURATED / "experiment_manifest.json.gz"
    if manifest_raw_p.exists():
        manifest = json.loads(manifest_raw_p.read_text(encoding="utf-8"))
    else:
        import gzip
        with gzip.open(manifest_gz_p, "rt", encoding="utf-8") as fh:
            manifest = json.load(fh)
    raw_lines = [json.loads(l) for l in (CURATED / "bf16_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    runtime_meta = json.loads((CURATED / "bf16_runtime_meta.json").read_text(encoding="utf-8"))

    raw_by_id = {r["run_id"]: r for r in raw_lines}
    print(f"[load] Manifest runs={len(manifest['runs'])} | Completed BF16 runs={len(raw_by_id)}")
    missing = [r["run_id"] for r in manifest["runs"] if r["run_id"] not in raw_by_id]
    assert not missing, f"Missing {len(missing)} runs: {missing[:5]}"

    # Load official Stage-2 decoders
    tahoe_genes, tahoe_ctrl, tahoe_base, tahoe_dec, _ = cg.load_official_control(CACHE_DIR, "tahoe", cell_idx=0)
    tahoe_g2i = {g: i for i, g in enumerate(tahoe_genes)}
    parse_dec, _ = cg.NumpyExpressionDecoder.from_dir(CACHE_DIR / "decoders" / "parse")
    parse_genes, pbmc_lineages = suite_mod.load_pbmc3k_four_lineages(PBMC_DIR, CACHE_DIR, target_depth=52998.0)
    parse_g2i = {g: i for i, g in enumerate(parse_genes)}

    # Reconstruct Stage-2 continuous vectors for EVERY run
    reconstructed: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    for meta in manifest["runs"]:
        rid = meta["run_id"]
        raw = raw_by_id[rid]
        # Uniform 80-DEG (160-token) causal prefix across all 324 runs (exact 2:1 Gemma token-to-DEG mapping)
        raw_text_uniform = " ".join(raw["raw_output"].split()[:80])
        if meta["decoder"] == "tahoe":
            rec = cg.reconstruct_expression(raw_text_uniform, tahoe_genes, tahoe_ctrl, tahoe_base, tahoe_dec)
            p_scores = score_panels(rec["residual_vec"], rec["up_genes"], rec["down_genes"], tahoe_g2i, TAHOE_PATHWAYS)
        else:
            lin = pbmc_lineages[meta["lineage"]]
            rec = cg.reconstruct_expression(raw_text_uniform, parse_genes, lin["ctrl_expr"], lin["baseline"], parse_dec)
            p_scores = score_panels(rec["residual_vec"], rec["up_genes"], rec["down_genes"], parse_g2i, PBMC_PATHWAYS)

        res_vec = rec["residual_vec"]
        l2 = float(np.linalg.norm(res_vec))
        l1 = float(np.sum(np.abs(res_vec)))
        max_abs = float(np.max(np.abs(res_vec))) if len(res_vec) else 0.0

        reconstructed[rid] = {
            "meta": meta,
            "raw": raw,
            "up_genes": rec["up_genes"],
            "down_genes": rec["down_genes"],
            "parse_stats": rec["parse_stats"],
            "residual_vec": res_vec,
            "pred_lfc": rec["pred_lfc"],
            "l2_norm": l2,
            "l1_norm": l1,
            "max_abs": max_abs,
            "pathways": p_scores,
        }
        summary_rows.append({
            "run_id": rid,
            "experiment": meta["experiment"],
            "condition": meta["condition"],
            "decoder": meta["decoder"],
            "smiles_drug": meta.get("smiles_drug", meta.get("racemate_name", meta.get("lineage", ""))),
            "name_drug": meta.get("prompt_drug_name", meta.get("cytokine", "")),
            "smiles_class": meta.get("smiles_class", meta.get("drug_class", meta.get("lineage", ""))),
            "concentration_um": meta.get("concentration_um", np.nan),
            "temperature": meta["temperature"],
            "seed": meta["seed"],
            "n_valid_degs": rec["parse_stats"]["valid_signed"],
            "n_up": len(rec["up_genes"]),
            "n_down": len(rec["down_genes"]),
            "l2_residual_norm": round(l2, 4),
            "l1_residual_norm": round(l1, 4),
            "max_abs_residual": round(max_abs, 4),
            "top5_up": " ".join(rec["up_genes"][:5]),
            "top5_down": " ".join(rec["down_genes"][:5]),
            "generated_tokens": raw["generated_tokens"],
            "per_item_wall_s": raw["per_item_wall_s"],
        })

    all_df = pd.DataFrame(summary_rows)
    all_df.to_csv(CURATED / "all_324_bf16_runs.csv", index=False)
    print(f"[stage2] Reconstructed all {len(all_df)} runs -> all_324_bf16_runs.csv")

    # ==================================================================
    # EXP 1: 2x2 Name x SMILES Factorial Causal Attribution
    # ==================================================================
    partner_of: dict[str, str] = {}
    for a, b in manifest["swap_pairs"]:
        partner_of[a] = b
        partner_of[b] = a

    exp1_rows = []
    for d in manifest["drug_panel"]:
        dname = d["display_name"]
        slug = dname.lower()
        pname = partner_of[dname]
        pslug = pname.lower()
        pinfo = next(x for x in manifest["drug_panel"] if x["display_name"] == pname)

        r_true = reconstructed[f"e1_true_{slug}"]
        r_rep = reconstructed[f"e1_rep_{slug}"]
        r_blind = reconstructed[f"e1_blind_{slug}"]
        r_swap = reconstructed[f"e1_swap_{slug}_named_{pslug}"]
        r_partner_rep = reconstructed[f"e1_rep_{pslug}"]
        r_partner = reconstructed[f"e1_true_{pslug}"]

        # Strictly independent RNG seeds (seed=42 vs seed=137) for EVERY comparison so shared-seed
        # sampling coupling cannot artificially inflate Blind/Swap above the Replicate Floor!
        c_rep = cosine_sim(r_true["residual_vec"], r_rep["residual_vec"])
        c_blind = cosine_sim(r_blind["residual_vec"], r_rep["residual_vec"])
        c_swap_smiles = cosine_sim(r_swap["residual_vec"], r_rep["residual_vec"])
        c_swap_name = cosine_sim(r_swap["residual_vec"], r_partner_rep["residual_vec"])
        c_cross_floor = cosine_sim(r_true["residual_vec"], r_partner_rep["residual_vec"])
        sdi = c_swap_smiles - c_swap_name

        j_rep = signed_jaccard(r_true["up_genes"], r_true["down_genes"], r_rep["up_genes"], r_rep["down_genes"])
        j_blind = signed_jaccard(r_blind["up_genes"], r_blind["down_genes"], r_rep["up_genes"], r_rep["down_genes"])
        j_swap_smiles = signed_jaccard(r_swap["up_genes"], r_swap["down_genes"], r_rep["up_genes"], r_rep["down_genes"])
        j_swap_name = signed_jaccard(r_swap["up_genes"], r_swap["down_genes"], r_partner_rep["up_genes"], r_partner_rep["down_genes"])

        exp1_rows.append({
            "smiles_drug": dname,
            "smiles_chembl_id": d["chembl_id"],
            "smiles_class": d["class_id"],
            "partner_name_drug": pname,
            "partner_class": pinfo["class_id"],
            "l2_true": round(r_true["l2_norm"], 4),
            "l2_blind": round(r_blind["l2_norm"], 4),
            "l2_swap": round(r_swap["l2_norm"], 4),
            "l2_partner": round(r_partner["l2_norm"], 4),
            "cos_rep": round(c_rep, 4),
            "cos_blind": round(c_blind, 4),
            "cos_swap_to_smiles": round(c_swap_smiles, 4),
            "cos_swap_to_name": round(c_swap_name, 4),
            "cos_cross_floor": round(c_cross_floor, 4),
            "sdi": round(sdi, 4),
            "smiles_wins": bool(sdi > 0),
            "jacc_rep": round(j_rep, 4),
            "jacc_blind": round(j_blind, 4),
            "jacc_swap_smiles": round(j_swap_smiles, 4),
            "jacc_swap_name": round(j_swap_name, 4),
        })

    exp1_df = pd.DataFrame(exp1_rows)
    exp1_df.to_csv(CURATED / "exp1_name_vs_smiles_swap.csv", index=False)

    w_sdi_stat, w_sdi_p = stats.wilcoxon(exp1_df["cos_swap_to_smiles"], exp1_df["cos_swap_to_name"], alternative="two-sided")
    w_blind_stat, w_blind_p = stats.wilcoxon(exp1_df["cos_blind"], exp1_df["cos_rep"], alternative="two-sided")
    sdi_med, sdi_lo, sdi_hi = bootstrap_ci(exp1_df["sdi"].to_numpy(), np.median)
    sdi_mean, sdi_mlo, sdi_mhi = bootstrap_ci(exp1_df["sdi"].to_numpy(), np.mean)
    rep_med, rep_lo, rep_hi = bootstrap_ci(exp1_df["cos_rep"].to_numpy(), np.median)
    blind_med, blind_lo, blind_hi = bootstrap_ci(exp1_df["cos_blind"].to_numpy(), np.median)
    sw_sm_med, sw_sm_lo, sw_sm_hi = bootstrap_ci(exp1_df["cos_swap_to_smiles"].to_numpy(), np.median)
    sw_nm_med, sw_nm_lo, sw_nm_hi = bootstrap_ci(exp1_df["cos_swap_to_name"].to_numpy(), np.median)
    flr_med, flr_lo, flr_hi = bootstrap_ci(exp1_df["cos_cross_floor"].to_numpy(), np.median)

    # Exp 1b: Butane Decoy Name Hallucination (compared vs independent seed=137 replicate reference!)
    r_but_blind = reconstructed["e1b_butane_blind"]
    exp1b_rows = []
    for meta in manifest["runs"]:
        if meta["experiment"] != "exp1b_name_hallucination" or meta["condition"] != "name_with_butane_smiles":
            continue
        dname = meta["name_drug"]
        r_but = reconstructed[meta["run_id"]]
        r_true = reconstructed[f"e1_rep_{dname.lower()}"]
        exp1b_rows.append({
            "drug": dname,
            "drug_class": meta["name_class"],
            "l2_true": round(r_true["l2_norm"], 4),
            "l2_name_plus_butane": round(r_but["l2_norm"], 4),
            "l2_blind_plus_butane": round(r_but_blind["l2_norm"], 4),
            "cos_name_butane_to_true": round(cosine_sim(r_but["residual_vec"], r_true["residual_vec"]), 4),
            "cos_blind_butane_to_true": round(cosine_sim(r_but_blind["residual_vec"], r_true["residual_vec"]), 4),
            "cos_name_butane_to_blind_butane": round(cosine_sim(r_but["residual_vec"], r_but_blind["residual_vec"]), 4),
            "hallucination_gain": round(
                cosine_sim(r_but["residual_vec"], r_true["residual_vec"])
                - cosine_sim(r_but_blind["residual_vec"], r_true["residual_vec"]),
                4,
            ),
        })
    exp1b_df = pd.DataFrame(exp1b_rows)
    exp1b_df.to_csv(CURATED / "exp1b_butane_hallucination.csv", index=False)
    w_but_stat, w_but_p = stats.wilcoxon(
        exp1b_df["cos_name_butane_to_true"], exp1b_df["cos_blind_butane_to_true"], alternative="two-sided"
    )

    # Exp 1c: Deterministic Greedy T=0.0 Verification
    exp1c_rows = []
    greedy_drugs = sorted({m["smiles_drug"] for m in manifest["runs"] if m["experiment"] == "exp1c_greedy_verify"})
    for dname in greedy_drugs:
        slug = dname.lower()
        pname = partner_of[dname]
        pslug = pname.lower()
        gt = reconstructed[f"e1c_greedy_true_{slug}"]
        gb = reconstructed[f"e1c_greedy_blind_{slug}"]
        gs = reconstructed[f"e1c_greedy_swap_{slug}"]
        gp = reconstructed[f"e1c_greedy_true_{pslug}"]
        c_bl = cosine_sim(gt["residual_vec"], gb["residual_vec"])
        c_ss = cosine_sim(gs["residual_vec"], gt["residual_vec"])
        c_sn = cosine_sim(gs["residual_vec"], gp["residual_vec"])
        exp1c_rows.append({
            "smiles_drug": dname,
            "smiles_class": gt["meta"]["smiles_class"],
            "partner_name_drug": pname,
            "greedy_cos_blind": round(c_bl, 4),
            "greedy_cos_swap_to_smiles": round(c_ss, 4),
            "greedy_cos_swap_to_name": round(c_sn, 4),
            "greedy_sdi": round(c_ss - c_sn, 4),
        })
    exp1c_df = pd.DataFrame(exp1c_rows)
    exp1c_df.to_csv(CURATED / "exp1c_greedy_verify.csv", index=False)
    w_gr_stat, w_gr_p = stats.wilcoxon(exp1c_df["greedy_cos_swap_to_smiles"], exp1c_df["greedy_cos_swap_to_name"])

    print(
        f"[Exp 1] n=40 drugs (strictly independent seeds 42 vs 137) | Medians: Rep={rep_med:.3f}, Blind={blind_med:.3f} (p={w_blind_p:.3g}), "
        f"Swap->SMILES={sw_sm_med:.3f}, Swap->Name={sw_nm_med:.3f}, CrossFloor={flr_med:.3f} | "
        f"SDI median={sdi_med:+.3f} [95% CI {sdi_lo:+.3f}, {sdi_hi:+.3f}] (Wilcoxon p={w_sdi_p:.3g}) | "
        f"SMILES wins={int(exp1_df['smiles_wins'].sum())}/40"
    )
    print(
        f"[Exp 1b] Butane Decoy (n=10): Name+CCCC->True median={exp1b_df['cos_name_butane_to_true'].median():.3f} "
        f"vs Blind+CCCC->True={exp1b_df['cos_blind_butane_to_true'].median():.3f} (p={w_but_p:.3g})"
    )
    print(
        f"[Exp 1c] Greedy T=0.0 (n=10): Swap->SMILES={exp1c_df['greedy_cos_swap_to_smiles'].median():.3f} "
        f"vs Swap->Name={exp1c_df['greedy_cos_swap_to_name'].median():.3f} | Greedy SDI={exp1c_df['greedy_sdi'].median():+.3f} (p={w_gr_p:.3g})"
    )

    # ==================================================================
    # EXP 2: Clinical Stereochemistry / Enantiomer Sensitivity (n=9 pairs)
    # ==================================================================
    exp2_rows = []
    for ep in manifest["enantiomer_pairs"]:
        pid = ep["pair_id"]
        n_rac = reconstructed[f"e2_named_rac_{pid}"]
        n_en = reconstructed[f"e2_named_enant_{pid}"]
        n_rep = reconstructed[f"e2_named_enant_rep_{pid}"]
        g_rac = reconstructed[f"e2_blind_greedy_rac_{pid}"]
        g_en = reconstructed[f"e2_blind_greedy_enant_{pid}"]
        g_anti = reconstructed[f"e2_blind_greedy_antipode_{pid}"]

        # Strictly independent seed (42 vs 137) for BOTH named pair (rac_42 vs enant_137) and replicate (enant_42 vs enant_137)
        s_en = " ".join(g_en["raw"]["raw_output"].split()[:80])
        s_anti = " ".join(g_anti["raw"]["raw_output"].split()[:80])
        exp2_rows.append({
            "pair_id": pid,
            "pair_label": f"{ep['racemate_name']} / {ep['enantiomer_name']}",
            "drug_class": ep["drug_class"],
            "named_cos_rac_vs_enant": round(cosine_sim(n_rac["residual_vec"], n_rep["residual_vec"]), 4),
            "named_cos_enant_rep_floor": round(cosine_sim(n_en["residual_vec"], n_rep["residual_vec"]), 4),
            "named_jacc_rac_vs_enant": round(signed_jaccard(n_rac["up_genes"], n_rac["down_genes"], n_rep["up_genes"], n_rep["down_genes"]), 4),
            "named_jacc_enant_rep": round(signed_jaccard(n_en["up_genes"], n_en["down_genes"], n_rep["up_genes"], n_rep["down_genes"]), 4),
            "greedy_blind_cos_enant_vs_antipode": round(cosine_sim(g_en["residual_vec"], g_anti["residual_vec"]), 4),
            "greedy_blind_jacc_enant_vs_antipode": round(signed_jaccard(g_en["up_genes"], g_en["down_genes"], g_anti["up_genes"], g_anti["down_genes"]), 4),
            "greedy_blind_exact_str_match_antipode": bool(s_en == s_anti),
            "greedy_blind_cos_rac_vs_enant": round(cosine_sim(g_rac["residual_vec"], g_en["residual_vec"]), 4),
            "greedy_blind_jacc_rac_vs_enant": round(signed_jaccard(g_rac["up_genes"], g_rac["down_genes"], g_en["up_genes"], g_en["down_genes"]), 4),
            "l2_greedy_enant": round(g_en["l2_norm"], 4),
            "l2_greedy_antipode": round(g_anti["l2_norm"], 4),
        })
    exp2_df = pd.DataFrame(exp2_rows)
    exp2_df.to_csv(CURATED / "exp2_enantiomer_stereochemistry.csv", index=False)
    w_en_stat, w_en_p = stats.wilcoxon(exp2_df["named_cos_rac_vs_enant"], exp2_df["named_cos_enant_rep_floor"])
    print(
        f"[Exp 2] Enantiomers (n=9): Named Rac-vs-Enant median={exp2_df['named_cos_rac_vs_enant'].median():.3f} "
        f"vs Replicate floor={exp2_df['named_cos_enant_rep_floor'].median():.3f} (Wilcoxon p={w_en_p:.3g}) | "
        f"Zero-Noise Greedy (@) vs (@@) cos median={exp2_df['greedy_blind_cos_enant_vs_antipode'].median():.3f}, "
        f"Jaccard={exp2_df['greedy_blind_jacc_enant_vs_antipode'].median():.3f}, "
        f"Exact matches={int(exp2_df['greedy_blind_exact_str_match_antipode'].sum())}/9"
    )

    # ==================================================================
    # EXP 3: 4-Decade Dose-Response Monotonicity (12 drugs x 4 doses)
    # ==================================================================
    dose_rows = []
    dose_summary = []
    doses = manifest["dose_drugs"]["doses_um"]
    for tier in ("potent", "benign"):
        for dname in manifest["dose_drugs"][tier]:
            slug = dname.lower()
            l2s, degs, vecs = [], [], []
            for conc in doses:
                ctag = str(conc).replace(".", "p")
                rid = f"e1_true_{slug}" if (conc == 0.5 and f"e1_true_{slug}" in reconstructed) else f"e3_dose_{slug}_{ctag}um"
                r = reconstructed[rid]
                l2s.append(r["l2_norm"])
                degs.append(r["parse_stats"]["valid_signed"])
                vecs.append(r["residual_vec"])
                dose_rows.append({
                    "drug": dname,
                    "tier": tier,
                    "drug_class": r["meta"].get("smiles_class", ""),
                    "concentration_um": conc,
                    "log10_um": round(float(np.log10(conc)), 3),
                    "l2_residual_norm": round(r["l2_norm"], 4),
                    "l1_residual_norm": round(r["l1_norm"], 4),
                    "n_valid_degs": r["parse_stats"]["valid_signed"],
                    "run_id": rid,
                })
            rho, p_rho = stats.spearmanr(np.log10(doses), l2s)
            mono_steps = sum(1 for a, b in zip(l2s, l2s[1:]) if b > a)
            dose_summary.append({
                "drug": dname,
                "tier": tier,
                "l2_0p005": round(l2s[0], 4),
                "l2_0p05": round(l2s[1], 4),
                "l2_0p5": round(l2s[2], 4),
                "l2_5p0": round(l2s[3], 4),
                "delta_l2_high_minus_low": round(l2s[3] - l2s[0], 4),
                "delta_l2_tahoe_grid": round(l2s[3] - l2s[1], 4),
                "spearman_rho": round(float(rho), 4),
                "strict_monotonic_steps_of_3": mono_steps,
                "cos_low_vs_high": round(cosine_sim(vecs[0], vecs[3]), 4),
            })
    exp3_df = pd.DataFrame(dose_rows)
    exp3_sum_df = pd.DataFrame(dose_summary)
    exp3_df.to_csv(CURATED / "exp3_dose_response_curves.csv", index=False)
    exp3_sum_df.to_csv(CURATED / "exp3_dose_response_summary.csv", index=False)
    pot_d = exp3_sum_df.loc[exp3_sum_df["tier"] == "potent", "delta_l2_high_minus_low"]
    ben_d = exp3_sum_df.loc[exp3_sum_df["tier"] == "benign", "delta_l2_high_minus_low"]
    _, p_dose_mw = stats.mannwhitneyu(pot_d, ben_d, alternative="greater")
    print(
        f"[Exp 3] Dose-response (12 drugs x 4 doses): Potent median dL2={pot_d.median():+.4f} "
        f"(median rho={exp3_sum_df.loc[exp3_sum_df['tier']=='potent','spearman_rho'].median():+.2f}) "
        f"vs Benign dL2={ben_d.median():+.4f} (MW p={p_dose_mw:.3g})"
    )

    # ==================================================================
    # EXP 4: 4-Lineage Primary Human PBMC x 8 Cytokines Specificity
    # ==================================================================
    lineages = ["CD14_Monocyte", "CD3_T_Cell", "MS4A1_B_Cell", "NKG7_NK_Cell"]
    cytos = [c[0] for c in manifest["pbmc_cytokines"]]
    exp4_rows = []
    pbmc_vecs: dict[tuple[str, str], np.ndarray] = {}
    for lin in lineages:
        for cy in cytos:
            rid = f"e4_pbmc_{lin.lower()}_{cy.lower()}"
            r = reconstructed[rid]
            pbmc_vecs[(lin, cy)] = r["residual_vec"]
            pw = r["pathways"]
            exp4_rows.append({
                "run_id": rid,
                "lineage": lin,
                "n_cells": r["meta"]["n_cells_pseudobulk"],
                "cytokine": cy,
                "l2_residual_norm": round(r["l2_norm"], 4),
                "n_valid_degs": r["parse_stats"]["valid_signed"],
                "pw_ifn_isg_hits": pw["IFN_ISG"]["n_hits"],
                "pw_ifn_isg_signed": pw["IFN_ISG"]["signed_mean_res"],
                "pw_nfkb_hits": pw["NFkB_Inflam"]["n_hits"],
                "pw_nfkb_signed": pw["NFkB_Inflam"]["signed_mean_res"],
                "pw_type2_hits": pw["Type2_Allergic"]["n_hits"],
                "pw_type2_signed": pw["Type2_Allergic"]["signed_mean_res"],
                "pw_il2_lymph_hits": pw["IL2_Lymphocyte"]["n_hits"],
                "pw_il2_lymph_signed": pw["IL2_Lymphocyte"]["signed_mean_res"],
                "pw_myeloid_hits": pw["Myeloid_Innate"]["n_hits"],
                "pw_myeloid_signed": pw["Myeloid_Innate"]["signed_mean_res"],
                "top5_up": " ".join(r["up_genes"][:5]),
                "top5_down": " ".join(r["down_genes"][:5]),
            })
    exp4_df = pd.DataFrame(exp4_rows)
    exp4_df.to_csv(CURATED / "exp4_pbmc_multilin_cytokines.csv", index=False)

    # Lineage specificity vs Cytokine specificity
    same_cyto_diff_lin = []
    same_lin_diff_cyto = []
    diff_both = []
    keys4 = list(pbmc_vecs.keys())
    for i in range(len(keys4)):
        for j in range(i + 1, len(keys4)):
            (l1, c1), (l2, c2) = keys4[i], keys4[j]
            cs = cosine_sim(pbmc_vecs[(l1, c1)], pbmc_vecs[(l2, c2)])
            if c1 == c2 and l1 != l2:
                same_cyto_diff_lin.append(cs)
            elif l1 == l2 and c1 != c2:
                same_lin_diff_cyto.append(cs)
            else:
                diff_both.append(cs)
    _, p_pbmc_ctx = stats.mannwhitneyu(same_cyto_diff_lin, same_lin_diff_cyto, alternative="two-sided")
    print(
        f"[Exp 4] PBMC 4-lineage x 8-cytokine: Same-Cyto/Diff-Lineage cos={np.median(same_cyto_diff_lin):.3f} | "
        f"Same-Lineage/Diff-Cyto cos={np.median(same_lin_diff_cyto):.3f} | Diff-Both={np.median(diff_both):.3f} (p={p_pbmc_ctx:.3g})"
    )

    # ==================================================================
    # EXP 5: Native BF16 GPU vs Local CPU Q6_K GGUF Precision Parity
    # ==================================================================
    q6_tahoe_path = REPO_ROOT / "06-mrgprx2-virtual-screen" / "data" / "curated" / "cellgemma_transcriptional_audit.json"
    q6_parse_path = REPO_ROOT / "05-circadian-immune" / "data" / "curated" / "cellgemma_immune_stress_audit.json"

    parity_rows = []
    if q6_tahoe_path.exists():
        q6_t = json.loads(q6_tahoe_path.read_text(encoding="utf-8"))
        q6_runs = {r["run_id"]: r for r in q6_t["runs"]}
        tahoe_matches = [
            ("ctrl_panobinostat", "e1_true_panobinostat", "Panobinostat (Tahoe)"),
            ("ctrl_trametinib", "e1_true_trametinib", "Trametinib (Tahoe)"),
            ("ctrl_dexamethasone", "e1_true_dexamethasone", "Dexamethasone (Tahoe)"),
            ("ctrl_hydrocortisone", "e1_true_hydrocortisone", "Hydrocortisone (Tahoe)"),
            ("blind_panobinostat", "e1_blind_panobinostat", "Panobinostat Blind (Tahoe)"),
            ("blind_tucidinostat", "e1_blind_tucidinostat", "Tucidinostat Blind (Tahoe)"),
            ("blind_dexamethasone", "e1_blind_dexamethasone", "Dexamethasone Blind (Tahoe)"),
            ("pareto_chembl3621988", "e1_true_tucidinostat", "Tucidinostat (Tahoe)"),
            ("pareto_chembl1231160", "e1_true_pevonedistat", "Pevonedistat (Tahoe)"),
            ("h1_cetirizine", "e1_true_cetirizine", "Cetirizine (Tahoe)"),
            ("h1_levocetirizine", "e2_named_enant_en01_cetirizine", "Levocetirizine (Tahoe)"),
            ("h1_fexofenadine", "e1_true_fexofenadine", "Fexofenadine (Tahoe)"),
        ]
        for qid, bid, label in tahoe_matches:
            if qid not in q6_runs or bid not in reconstructed:
                continue
            qr = q6_runs[qid]
            br = reconstructed[bid]
            # Reconstruct exact Q6_K residual vector from stored raw_output or up/down lists
            q_raw = qr.get("raw_output", "")
            if not q_raw:
                q_raw = " ".join([f"+{g}" for g in qr["up_genes"]] + [f"-{g}" for g in qr["down_genes"]])
            q_rec = cg.reconstruct_expression(q_raw, tahoe_genes, tahoe_ctrl, tahoe_base, tahoe_dec)
            parity_rows.append({
                "label": label,
                "decoder": "tahoe",
                "q6k_run_id": qid,
                "bf16_run_id": bid,
                "q6k_l2": round(float(np.linalg.norm(q_rec["residual_vec"])), 4),
                "bf16_l2": round(br["l2_norm"], 4),
                "cos_bf16_vs_q6k": round(cosine_sim(br["residual_vec"], q_rec["residual_vec"]), 4),
                "jacc_bf16_vs_q6k": round(signed_jaccard(br["up_genes"], br["down_genes"], q_rec["up_genes"], q_rec["down_genes"]), 4),
            })

    if q6_parse_path.exists():
        q6_p = json.loads(q6_parse_path.read_text(encoding="utf-8"))
        q6_pruns = {r["run_id"]: r for r in q6_p["runs"]}
        mono = pbmc_lineages["CD14_Monocyte"]
        for cy in ["IFNG", "TNF", "IL4", "IL13", "IL31", "IL6"]:
            qid = f"pbmc_cyto_{cy.lower()}"
            bid = f"e4_pbmc_cd14_monocyte_{cy.lower()}"
            if qid not in q6_pruns or bid not in reconstructed:
                continue
            qr = q6_pruns[qid]
            br = reconstructed[bid]
            q_raw = qr.get("raw_output", "")
            if not q_raw:
                q_raw = " ".join([f"+{g}" for g in qr["up_genes"]] + [f"-{g}" for g in qr["down_genes"]])
            q_rec = cg.reconstruct_expression(q_raw, parse_genes, mono["ctrl_expr"], mono["baseline"], parse_dec)
            parity_rows.append({
                "label": f"{cy} (CD14+ PBMC)",
                "decoder": "parse",
                "q6k_run_id": qid,
                "bf16_run_id": bid,
                "q6k_l2": round(float(np.linalg.norm(q_rec["residual_vec"])), 4),
                "bf16_l2": round(br["l2_norm"], 4),
                "cos_bf16_vs_q6k": round(cosine_sim(br["residual_vec"], q_rec["residual_vec"]), 4),
                "jacc_bf16_vs_q6k": round(signed_jaccard(br["up_genes"], br["down_genes"], q_rec["up_genes"], q_rec["down_genes"]), 4),
            })

    exp5_df = pd.DataFrame(parity_rows)
    exp5_df.to_csv(CURATED / "exp5_bf16_vs_q6k_parity.csv", index=False)
    r_l2, p_l2 = stats.pearsonr(exp5_df["q6k_l2"], exp5_df["bf16_l2"]) if len(exp5_df) >= 3 else (0.0, 1.0)
    rho_l2, _ = stats.spearmanr(exp5_df["q6k_l2"], exp5_df["bf16_l2"]) if len(exp5_df) >= 3 else (0.0, 1.0)
    print(
        f"[Exp 5] BF16 vs Q6_K Parity (n={len(exp5_df)} matched): Median cos={exp5_df['cos_bf16_vs_q6k'].median():.3f} "
        f"(Tahoe={exp5_df[exp5_df['decoder']=='tahoe']['cos_bf16_vs_q6k'].median():.3f}, "
        f"Parse={exp5_df[exp5_df['decoder']=='parse']['cos_bf16_vs_q6k'].median():.3f}) | "
        f"L2 Pearson r={r_l2:.3f} (p={p_l2:.3g}), Spearman rho={rho_l2:.3f}"
    )

    # ==================================================================
    # FIGURES (4 publication-grade 300-DPI PNGs)
    # ==================================================================
    # --- FIGURE 1: Name vs SMILES 2x2 Causal Swap Attribution ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})

    # Panel A: Distribution of cosine similarities across n=40 drugs
    ax = axes[0]
    cats = [
        ("Replicate\nFloor\n(seed 42 vs 137)", exp1_df["cos_rep"].to_numpy(), "#2c3e50"),
        ("Blind Name\n+ True SMILES\n(vs True)", exp1_df["cos_blind"].to_numpy(), "#2980b9"),
        ("Swapped Name\n+ True SMILES\n(→ SMILES)", exp1_df["cos_swap_to_smiles"].to_numpy(), "#16a085"),
        ("Swapped Name\n+ True SMILES\n(→ Name)", exp1_df["cos_swap_to_name"].to_numpy(), "#c0392b"),
        ("Cross-Class\nPartner Floor\n(True A vs B)", exp1_df["cos_cross_floor"].to_numpy(), "#95a5a6"),
    ]
    rng_jit = np.random.default_rng(7)
    positions = np.arange(len(cats))
    for i, (_, vals, col) in enumerate(cats):
        bp = ax.boxplot(
            [vals], positions=[i], widths=0.45, patch_artist=True, showfliers=False,
            medianprops={"color": "black", "linewidth": 2.0},
            boxprops={"facecolor": col, "alpha": 0.35, "edgecolor": col, "linewidth": 1.3},
            whiskerprops={"color": col, "linewidth": 1.2},
            capprops={"color": col, "linewidth": 1.2},
        )
        jit = rng_jit.normal(0, 0.07, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, color=col, alpha=0.75, s=18, edgecolors="white", linewidth=0.3, zorder=3)
        med = float(np.median(vals))
        ax.text(i, min(1.04, float(np.max(vals)) + 0.035), f"{med:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)
    ax.set_xticks(positions)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8.0)
    ax.set_ylabel("Stage-2 Residual Cosine Similarity")
    ax.set_ylim(-0.08, 1.13)
    ax.axhline(0, color="#bdc3c7", linewidth=0.8, linestyle=":")
    ax.set_title(f"A. Causal Attribution (n = 40 Drugs, 8 Classes)\nSwap→SMILES vs Swap→Name: Wilcoxon p = {w_sdi_p:.2e}")

    # Panel B: Per-Class Structure Dominance Index (SDI = cos_SMILES - cos_Name) + Greedy overlay
    ax = axes[1]
    y_pos = np.arange(len(CLASS_ORDER))
    class_sdi_summary = []
    for idx, cls in enumerate(CLASS_ORDER):
        sub = exp1_df[exp1_df["smiles_class"] == cls]["sdi"].to_numpy()
        med, lo, hi = bootstrap_ci(sub, np.median, n_boot=5000, seed=idx + 10)
        col = CLASS_COLORS[cls]
        ax.barh(idx, med, color=col, alpha=0.65, height=0.58, edgecolor=col, linewidth=1.2)
        ax.errorbar(med, idx, xerr=[[max(0, med - lo)], [max(0, hi - med)]], fmt="none", ecolor="black", capsize=3, linewidth=1.2, zorder=4)
        ax.scatter(sub, np.full(len(sub), idx) + rng_jit.normal(0, 0.08, size=len(sub)), color=col, s=22, edgecolors="black", linewidth=0.4, zorder=5)
        # Overlay greedy T=0.0 points if available for this class
        gr_sub = exp1c_df[exp1c_df["smiles_class"] == cls]["greedy_sdi"].to_numpy()
        if len(gr_sub):
            ax.scatter(gr_sub, np.full(len(gr_sub), idx) - 0.22, marker="D", s=26, color="#f1c40f", edgecolors="black", linewidth=0.6, zorder=6, label="Greedy T=0.0 check" if idx == 0 else None)
        class_sdi_summary.append({"class_id": cls, "median_sdi": round(med, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "smiles_wins": int((sub > 0).sum()), "n": len(sub)})
    ax.axvline(0.0, color="black", linewidth=1.1, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(CLASS_ORDER, fontsize=8.8)
    ax.set_ylim(len(CLASS_ORDER) - 0.35, -1.25)
    ax.set_xlim(-0.05, 1.08)
    ax.set_xlabel("Structure Dominance Index (SDI = cos_SMILES − cos_Name)")
    ax.set_title(f"B. Per-Class SDI (+ = SMILES, − = Name)\nOverall Median SDI = {sdi_med:+.3f} [{sdi_lo:+.3f}, {sdi_hi:+.3f}]")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    # Panel C: Pure Name Hallucination Control (Real Drug Name + Inert Butane SMILES 'CCCC')
    ax = axes[2]
    b_df = exp1b_df.sort_values("cos_name_butane_to_true", ascending=True).reset_index(drop=True)
    yb = np.arange(len(b_df))
    ax.hlines(yb, b_df["cos_blind_butane_to_true"], b_df["cos_name_butane_to_true"], color="#7f8c8d", linewidth=1.6, alpha=0.7)
    ax.scatter(b_df["cos_blind_butane_to_true"], yb, color="#7f8c8d", s=38, label="Blind + CCCC (control)", zorder=4)
    ax.scatter(b_df["cos_name_butane_to_true"], yb, color="#c0392b", s=46, label="Real Name + CCCC", zorder=5)
    ax.set_yticks(yb)
    ax.set_yticklabels(b_df["drug"], fontsize=8.5)
    ax.set_xlabel("Cosine Similarity to True Drug Signature")
    ax.set_xlim(-0.05, 1.05)
    ax.set_title(f"C. Pure Name Hallucination (SMILES = 'CCCC')\nWilcoxon p = {w_but_p:.3g} (n = 10 Drugs)")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        f"CellGemma-E4B (Native BF16, {runtime_meta['gpu_name']}) — Causal Drug-Name vs. SMILES Structure Attribution",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1_path = FIGURES / "fig1_name_vs_smiles_swap_attribution.png"
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)

    # --- FIGURE 2: Clinical Enantiomer & Stereochemistry Audit ---
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.8))

    # Panel A: Named T=0.7 Racemate vs Enantiomer compared to Replicate Noise Floor
    ax = axes[0]
    e2 = exp2_df.sort_values("named_cos_rac_vs_enant", ascending=True).reset_index(drop=True)
    ye = np.arange(len(e2))
    ax.hlines(ye, e2["named_cos_rac_vs_enant"], e2["named_cos_enant_rep_floor"], color="#95a5a6", linewidth=1.6, alpha=0.8)
    ax.scatter(e2["named_cos_enant_rep_floor"], ye, color="#2c3e50", s=50, marker="s", label="Same Enantiomer Replicate (42 vs 137)", zorder=4)
    ax.scatter(e2["named_cos_rac_vs_enant"], ye, color="#e67e22", s=58, marker="o", label="Racemate vs Enantiomer (Named, T=0.7)", zorder=5)
    ax.set_yticks(ye)
    ax.set_yticklabels(e2["pair_label"], fontsize=8.6)
    ax.set_xlabel("Stage-2 Residual Cosine Similarity (Independent Seeds)")
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(-1.35, len(e2) - 0.3)
    ax.axvline(float(e2["named_cos_enant_rep_floor"].median()), color="#2c3e50", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.axvline(float(e2["named_cos_rac_vs_enant"].median()), color="#e67e22", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title(
        f"A. Named Clinical Pairs vs. Replicate Floor (T = 0.7, n = 9)\n"
        f"Medians: Pair = {e2['named_cos_rac_vs_enant'].median():.3f} vs Rep = {e2['named_cos_enant_rep_floor'].median():.3f} (Wilcoxon p = {w_en_p:.3f})"
    )
    ax.legend(loc="lower left", fontsize=7.9, framealpha=0.95)

    # Panel B: Zero-Noise Deterministic Greedy (T=0.0) Blinded Optical Antipode Inversion (@ <-> @@)
    ax = axes[1]
    e2g = exp2_df.sort_values("greedy_blind_cos_enant_vs_antipode", ascending=True).reset_index(drop=True)
    yg = np.arange(len(e2g))
    bar_h = 0.36
    ax.barh(yg - bar_h / 2, e2g["greedy_blind_cos_enant_vs_antipode"], height=bar_h, color="#8e44ad", alpha=0.82, label="Residual Cosine: (@) vs (@@)")
    ax.barh(yg + bar_h / 2, e2g["greedy_blind_jacc_enant_vs_antipode"], height=bar_h, color="#3498db", alpha=0.78, label="Signed DEG Jaccard: (@) vs (@@)")
    for i, row in e2g.iterrows():
        tag = "EXACT" if row["greedy_blind_exact_str_match_antipode"] else f"{row['greedy_blind_cos_enant_vs_antipode']:.2f}"
        ax.text(min(1.03, row["greedy_blind_cos_enant_vs_antipode"] + 0.018), i - bar_h / 2, tag, va="center", fontsize=8.0, fontweight="bold", color="#5b2c6f")
    ax.set_yticks(yg)
    ax.set_yticklabels(e2g["pair_label"], fontsize=8.6)
    ax.set_xlabel("Zero-Noise Greedy Similarity (T = 0.0, Identical Blind Name)")
    ax.set_xlim(0.0, 1.15)
    ax.set_ylim(-0.7, len(e2g) - 0.3)
    ax.set_title(
        f"B. Pure Chiral Inversion (@ ↔ @@, T = 0.0 Blinded)\n"
        f"Med Cos = {e2g['greedy_blind_cos_enant_vs_antipode'].median():.3f} | "
        f"Jaccard = {e2g['greedy_blind_jacc_enant_vs_antipode'].median():.3f} | "
        f"Bit-Exact = {int(e2g['greedy_blind_exact_str_match_antipode'].sum())}/9"
    )
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    fig.suptitle(
        "CellGemma-E4B (Native BF16) — Stereochemistry & Clinical Enantiomer Sensitivity Audit (9 FDA ChEMBL Pairs)",
        fontsize=11.8, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2_path = FIGURES / "fig2_enantiomer_stereochemistry_audit.png"
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)

    # --- FIGURE 3: 4-Decade Dose-Response Monotonicity ---
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    ax.axvspan(np.log10(0.05), np.log10(5.0), color="#ebf5fb", alpha=0.8, label="Tahoe-100M training dose grid [0.05–5.0 µM]")
    for tier, col, ls in [("potent", "#c0392b", "-"), ("benign", "#2980b9", "--")]:
        sub_t = exp3_df[exp3_df["tier"] == tier]
        for dname, grp in sub_t.groupby("drug"):
            grp = grp.sort_values("concentration_um")
            ax.plot(grp["log10_um"], grp["l2_residual_norm"], color=col, alpha=0.35, linewidth=1.3, linestyle=ls, marker="o", markersize=3.5)
        agg = sub_t.groupby("log10_um")["l2_residual_norm"].agg(["mean", "sem"]).reset_index().sort_values("log10_um")
        lbl = "Potent Oncology/GR mean ± SEM (n=6)" if tier == "potent" else "Benign Non-Oncology mean ± SEM (n=6)"
        ax.errorbar(agg["log10_um"], agg["mean"], yerr=agg["sem"], color=col, linewidth=2.6, marker="o", markersize=6.5, capsize=4, label=lbl, zorder=5)
    ax.set_xticks([np.log10(d) for d in doses])
    ax.set_xticklabels([f"{d} µM" for d in doses])
    ax.set_ylim(0.615, 0.875)
    ax.set_xlabel("Prompt Concentration (log10 scale; 0.005 µM = 10× below-grid extrapolation)")
    ax.set_ylabel("Stage-2 Predicted Residual L2 Norm")
    ax.set_title("A. 4-Decade Dose–Response Trajectories (0.005 → 5.0 µM)")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    ax = axes[1]
    ds = exp3_sum_df.sort_values("delta_l2_high_minus_low", ascending=True).reset_index(drop=True)
    yd = np.arange(len(ds))
    cols_d = ["#c0392b" if t == "potent" else "#2980b9" for t in ds["tier"]]
    ax.barh(yd, ds["delta_l2_high_minus_low"], color=cols_d, alpha=0.78, height=0.62)
    ax.axvline(0, color="black", linewidth=1.0, linestyle="--")
    for i, row in ds.iterrows():
        xval = row["delta_l2_high_minus_low"]
        pad = 0.004 if xval >= 0 else -0.004
        ha = "left" if xval >= 0 else "right"
        ax.text(xval + pad, i, f"ρ={row['spearman_rho']:+.2f} ({row['strict_monotonic_steps_of_3']}/3)", va="center", ha=ha, fontsize=8.0, color="#2c3e50")
    ax.set_yticks(yd)
    ax.set_yticklabels(ds["drug"], fontsize=8.8)
    xlim_lo = min(-0.08, float(ds["delta_l2_high_minus_low"].min()) - 0.085)
    xlim_hi = max(0.16, float(ds["delta_l2_high_minus_low"].max()) + 0.095)
    ax.set_xlim(xlim_lo, xlim_hi)
    ax.set_xlabel("ΔL2 Residual Norm (5.0 µM − 0.005 µM)")
    ax.set_title(f"B. Per-Drug Dose Scaling & Spearman ρ\nPotent vs Benign ΔL2: Mann–Whitney p = {p_dose_mw:.3g}")

    fig.suptitle(
        "CellGemma-E4B (Native BF16) — Concentration Scaling & Dose–Response Monotonicity Audit (12 FDA Drugs)",
        fontsize=11.8, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig3_path = FIGURES / "fig3_dose_response_monotonicity.png"
    fig.savefig(fig3_path, dpi=300)
    plt.close(fig)

    # --- FIGURE 4: Multi-Lineage Primary Human PBMC Cytokines + BF16 vs Q6_K Precision Parity ---
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5), gridspec_kw={"width_ratios": [1.25, 0.95, 1.05]})

    # Panel A: 4-Lineage x 8-Cytokine L2 Heatmap with top canonical hits annotated
    ax = axes[0]
    piv_l2 = exp4_df.pivot(index="lineage", columns="cytokine", values="l2_residual_norm").loc[lineages, cytos]
    im = ax.imshow(piv_l2.to_numpy(), cmap="YlOrRd", aspect="auto")
    lin_labels = [f"{l.replace('_', ' ')}\n(n={pbmc_lineages[l]['n_cells']})" for l in lineages]
    ax.set_yticks(range(len(lineages)))
    ax.set_yticklabels(lin_labels, fontsize=8.3)
    ax.set_xticks(range(len(cytos)))
    ax.set_xticklabels(cytos, fontsize=8.6, rotation=25, ha="right")
    for r_i, lin in enumerate(lineages):
        for c_i, cy in enumerate(cytos):
            val = piv_l2.iloc[r_i, c_i]
            sub_row = exp4_df[(exp4_df["lineage"] == lin) & (exp4_df["cytokine"] == cy)].iloc[0]
            txt_col = "white" if val > (piv_l2.values.min() + 0.62 * (piv_l2.values.max() - piv_l2.values.min())) else "#1a1a1a"
            ax.text(c_i, r_i, f"{val:.2f}\n({sub_row['n_valid_degs']}g)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_col)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Residual L2 Norm", fontsize=8.5)
    ax.grid(False)
    ax.set_title("A. Primary Human PBMC (10x pbmc3k, S=52,998)\n4 Lineages × 8 Cytokines (L2 & DEG Count)")

    # Panel B: Context Specificity (Same Cytokine / Diff Lineage vs Same Lineage / Diff Cytokine)
    ax = axes[1]
    ctx_groups = [
        ("Same Cytokine\nDiff Lineage\n(n=48 pairs)", np.array(same_cyto_diff_lin), "#d35400"),
        ("Same Lineage\nDiff Cytokine\n(n=112 pairs)", np.array(same_lin_diff_cyto), "#2980b9"),
        ("Diff Lineage &\nDiff Cytokine\n(n=336 pairs)", np.array(diff_both), "#7f8c8d"),
    ]
    for i, (_, vals, col) in enumerate(ctx_groups):
        ax.boxplot(
            [vals], positions=[i], widths=0.48, patch_artist=True, showfliers=False,
            medianprops={"color": "black", "linewidth": 2.0},
            boxprops={"facecolor": col, "alpha": 0.38, "edgecolor": col, "linewidth": 1.3},
            whiskerprops={"color": col}, capprops={"color": col},
        )
        jit = rng_jit.normal(0, 0.06, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, color=col, alpha=0.42, s=11, zorder=3)
        ax.text(i, float(np.max(vals)) + 0.035, f"med {np.median(vals):.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([g[0] for g in ctx_groups], fontsize=8.0)
    ax.set_ylabel("Pairwise Stage-2 Residual Cosine")
    ax.set_ylim(-0.12, 0.92)
    ax.axhline(0, color="#bdc3c7", linestyle=":", linewidth=0.8)
    ax.set_title(f"B. Cytokine vs. Cell-Lineage Specificity\nMann–Whitney p = {p_pbmc_ctx:.2e}")

    # Panel C: Native BF16 GPU vs Local CPU Q6_K GGUF Precision Parity
    ax = axes[2]
    t_sub = exp5_df[exp5_df["decoder"] == "tahoe"]
    p_sub = exp5_df[exp5_df["decoder"] == "parse"]
    ax.scatter(t_sub["q6k_l2"], t_sub["bf16_l2"], color="#2980b9", s=55, alpha=0.85, edgecolors="white", linewidth=0.5, label=f"Tahoe drugs (n={len(t_sub)}, med cos={t_sub['cos_bf16_vs_q6k'].median():.2f})", zorder=4)
    ax.scatter(p_sub["q6k_l2"], p_sub["bf16_l2"], color="#c0392b", s=62, marker="^", alpha=0.88, edgecolors="white", linewidth=0.5, label=f"Parse PBMC (n={len(p_sub)}, med cos={p_sub['cos_bf16_vs_q6k'].median():.2f})", zorder=5)
    lo_xy = min(float(exp5_df["q6k_l2"].min()), float(exp5_df["bf16_l2"].min())) - 0.12
    hi_xy = max(float(exp5_df["q6k_l2"].max()), float(exp5_df["bf16_l2"].max())) + 0.16
    ax.plot([lo_xy, hi_xy], [lo_xy, hi_xy], color="#7f8c8d", linestyle="--", linewidth=1.1, label="Identity (y = x)")
    # Clean non-overlapping callouts
    ann_specs = {
        "Panobinostat (Tahoe)": ("Panobinostat", (8, 8)),
        "IFNG (CD14+ PBMC)": ("IFNG", (-36, 6)),
        "IL6 (CD14+ PBMC)": ("IL6", (7, -10)),
        "IL31 (CD14+ PBMC)": ("IL31 (cos=0.13)", (-72, 10)),
        "IL13 (CD14+ PBMC)": ("IL13", (-32, 6)),
    }
    for _, row in exp5_df.iterrows():
        if row["label"] in ann_specs:
            short, offs = ann_specs[row["label"]]
            ax.annotate(
                short, (row["q6k_l2"], row["bf16_l2"]),
                textcoords="offset points", xytext=offs, fontsize=7.6, color="#1a252f",
                arrowprops={"arrowstyle": "-", "color": "#95a5a6", "lw": 0.7},
            )
    ax.set_xlim(lo_xy, hi_xy)
    ax.set_ylim(lo_xy, hi_xy)
    ax.set_xlabel("Local CPU Q6_K GGUF Residual L2 Norm")
    ax.set_ylabel("Colab GPU Native BF16 Residual L2 Norm")
    ax.set_title(f"C. BF16 GPU vs. Q6_K CPU Parity (n = {len(exp5_df)})\nL2 Pearson r = {r_l2:.3f}, Median Cos = {exp5_df['cos_bf16_vs_q6k'].median():.3f}")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

    fig.suptitle(
        "CellGemma-E4B (Native BF16) — Multi-Lineage Primary Human PBMC Specificity & Q6_K Quantization Parity",
        fontsize=11.8, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig4_path = FIGURES / "fig4_multilin_pbmc_and_quant_parity.png"
    fig.savefig(fig4_path, dpi=300)
    plt.close(fig)

    # ==================================================================
    # Export Master Summary JSON + Interactive Browser App JSON Bundle
    # ==================================================================
    summary_payload = {
        "schema_version": "07-cellgemma-stress-test-v1",
        "runtime": runtime_meta,
        "n_total_runs": len(all_df),
        "exp1_summary": {
            "n_drugs": len(exp1_df),
            "n_classes": len(CLASS_ORDER),
            "cos_rep_median_ci": [round(rep_med, 4), round(rep_lo, 4), round(rep_hi, 4)],
            "cos_blind_median_ci": [round(blind_med, 4), round(blind_lo, 4), round(blind_hi, 4)],
            "cos_swap_to_smiles_median_ci": [round(sw_sm_med, 4), round(sw_sm_lo, 4), round(sw_sm_hi, 4)],
            "cos_swap_to_name_median_ci": [round(sw_nm_med, 4), round(sw_nm_lo, 4), round(sw_nm_hi, 4)],
            "cos_cross_floor_median_ci": [round(flr_med, 4), round(flr_lo, 4), round(flr_hi, 4)],
            "sdi_median_ci": [round(sdi_med, 4), round(sdi_lo, 4), round(sdi_hi, 4)],
            "sdi_mean_ci": [round(sdi_mean, 4), round(sdi_mlo, 4), round(sdi_mhi, 4)],
            "smiles_wins_count": int(exp1_df["smiles_wins"].sum()),
            "wilcoxon_swap_smiles_vs_name_p": float(w_sdi_p),
            "wilcoxon_blind_vs_rep_p": float(w_blind_p),
            "per_class": class_sdi_summary,
            "butane_hallucination": {
                "n_drugs": len(exp1b_df),
                "median_cos_name_butane_to_true": round(float(exp1b_df["cos_name_butane_to_true"].median()), 4),
                "median_cos_blind_butane_to_true": round(float(exp1b_df["cos_blind_butane_to_true"].median()), 4),
                "wilcoxon_p": float(w_but_p),
                "rows": exp1b_rows,
            },
            "greedy_verify": {
                "n_directed_conflicts": len(exp1c_df),
                "median_greedy_blind": round(float(exp1c_df["greedy_cos_blind"].median()), 4),
                "median_greedy_swap_smiles": round(float(exp1c_df["greedy_cos_swap_to_smiles"].median()), 4),
                "median_greedy_swap_name": round(float(exp1c_df["greedy_cos_swap_to_name"].median()), 4),
                "median_greedy_sdi": round(float(exp1c_df["greedy_sdi"].median()), 4),
                "wilcoxon_p": float(w_gr_p),
                "rows": exp1c_rows,
            },
            "rows": exp1_rows,
        },
        "exp2_summary": {
            "n_pairs": len(exp2_df),
            "named_median_cos_pair": round(float(exp2_df["named_cos_rac_vs_enant"].median()), 4),
            "named_median_cos_rep": round(float(exp2_df["named_cos_enant_rep_floor"].median()), 4),
            "wilcoxon_named_pair_vs_rep_p": float(w_en_p),
            "greedy_blind_median_cos_antipode": round(float(exp2_df["greedy_blind_cos_enant_vs_antipode"].median()), 4),
            "greedy_blind_median_jacc_antipode": round(float(exp2_df["greedy_blind_jacc_enant_vs_antipode"].median()), 4),
            "greedy_blind_exact_match_count": int(exp2_df["greedy_blind_exact_str_match_antipode"].sum()),
            "greedy_blind_median_cos_rac_vs_enant": round(float(exp2_df["greedy_blind_cos_rac_vs_enant"].median()), 4),
            "rows": exp2_rows,
        },
        "exp3_summary": {
            "n_drugs": len(exp3_sum_df),
            "doses_um": doses,
            "potent_median_delta_l2": round(float(pot_d.median()), 4),
            "benign_median_delta_l2": round(float(ben_d.median()), 4),
            "potent_median_spearman": round(float(exp3_sum_df.loc[exp3_sum_df["tier"] == "potent", "spearman_rho"].median()), 4),
            "benign_median_spearman": round(float(exp3_sum_df.loc[exp3_sum_df["tier"] == "benign", "spearman_rho"].median()), 4),
            "mannwhitney_potent_vs_benign_p": float(p_dose_mw),
            "curves": dose_rows,
            "per_drug": dose_summary,
        },
        "exp4_summary": {
            "lineages": {k: v["n_cells"] for k, v in pbmc_lineages.items()},
            "cytokines": [c[0] for c in manifest["pbmc_cytokines"]],
            "same_cyto_diff_lin_median_cos": round(float(np.median(same_cyto_diff_lin)), 4),
            "same_lin_diff_cyto_median_cos": round(float(np.median(same_lin_diff_cyto)), 4),
            "diff_both_median_cos": round(float(np.median(diff_both)), 4),
            "mannwhitney_cyto_vs_lineage_p": float(p_pbmc_ctx),
            "rows": exp4_rows,
        },
        "exp5_summary": {
            "n_matched": len(exp5_df),
            "median_cos_all": round(float(exp5_df["cos_bf16_vs_q6k"].median()), 4),
            "median_cos_tahoe": round(float(exp5_df[exp5_df["decoder"] == "tahoe"]["cos_bf16_vs_q6k"].median()), 4),
            "median_cos_parse": round(float(exp5_df[exp5_df["decoder"] == "parse"]["cos_bf16_vs_q6k"].median()), 4),
            "l2_pearson_r": round(float(r_l2), 4),
            "l2_pearson_p": float(p_l2),
            "l2_spearman_rho": round(float(rho_l2), 4),
            "rows": parity_rows,
        },
    }

    (CURATED / "audit_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    (WEB_DATA / "audit_data.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"[done] Saved audit_summary.json, docs/cellgemma-audit/data/audit_data.json, and 4 figures in {FIGURES}")


if __name__ == "__main__":
    main()
