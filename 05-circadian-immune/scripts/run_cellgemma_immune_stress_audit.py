#!/usr/bin/env python3
"""CellGemma v0.2 Immune Cytokine, Circadian Clock & Glucocorticoid-Stress Perturbation Audit
for Investigation 05 (Circadian Skin Immunity) & Investigation 10 (Neuro-Immune Stress Axis).

Runs DeepMind's `google/cellgemma-e4b` two-stage perturbation pipeline across TWO complementary
human cellular contexts + an explicit GTEx v2 domain-boundary comparison:

  Arm B1 — Official In-Distribution `k562` CRISPRi Knockdowns (Single & Dual Combinatorial):
    Official DeepMind `k562` control cell (S = 12,142) + official `k562` ExpressionDecoder.
    Tests: MYC (positive control), NR3C1 (cortisol receptor), FKBP5 (chronic-stress GR brake),
    NR3C1 + FKBP5 (dual combinatorial epistasis), NR1D1 (REV-ERBα clock, #1 in GTEx Skin),
    and PER2 (core oscillator, #1 in GTEx Skin).

  Arm B2 — Real Human PBMC Immune Cytokine Screen (Official `parse` 10M PBMC Decoder):
    Real public 10x Genomics `pbmc3k` human CD14+ Monocyte pseudobulk (n=354 primary human cells)
    normalized to DeepMind's exact Table M.4 Target Library Depth (S = 52,998, log1p).
    Tests: IFNG (Th1 ISG positive control), TNF (NF-κB acute inflammation), IL4 & IL13 (Type-2
    allergic itch), IL31 (pruritus cytokine), TSLP (epithelial alarmin), IL6 (stress cytokine &
    CellGemma zero-shot benchmark anchor), and IL1B (innate inflammasome/stress signal).

Strict research/educational scope only — never medical advice.
GTEx Portal Terms of Use: https://gtexportal.org/home/license
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import mmread

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
REPO_ROOT = ROOT.parent
CURATED = ROOT / "data" / "curated"

# Reuse our verified CellGemma Stage-1 client & Stage-2 pure-NumPy ExpressionDecoder
ENGINE_DIR = REPO_ROOT / "06-mrgprx2-virtual-screen" / "scripts"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import cellgemma_engine as cg

IMMUNE_STRESS_PATHWAYS: dict[str, list[str]] = {
    "interferon_isg": [
        "STAT1", "GBP1", "GBP2", "GBP4", "GBP5", "CXCL9", "CXCL10", "CXCL11", "IDO1",
        "WARS1", "ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "IRF1", "B2M", "HLA-DRA", "PSMB9",
    ],
    "nfkb_acute_stress": [
        "NFKBIA", "NFKB1", "NFKB2", "TNFAIP3", "SOD2", "ICAM1", "CCL2", "CCL3", "CCL4",
        "CXCL8", "IL1B", "IL6", "TNF", "PTGS2", "RELB", "TRAF1", "BIRC3", "PLAUR",
    ],
    "type2_allergic_itch": [
        "CCL17", "CCL22", "CCL26", "ALOX15", "FCER2", "SOCS1", "CISH", "IL4R", "IL13RA1",
        "STAT6", "GATA3", "MRC1", "TGM2", "CD209", "CCL13", "CCL18", "MAOA", "IL31RA", "OSMR",
    ],
    "glucocorticoid_axis": [
        "FKBP5", "NR3C1", "TSC22D3", "PER1", "DUSP1", "SGK1", "ZBTB16", "ERRFI1",
        "CD163", "VSIG4", "NFKBIA", "KLF9", "GLUL", "DDIT4",
    ],
    "circadian_clock": [
        "NR1D1", "NR1D2", "PER1", "PER2", "PER3", "CRY1", "CRY2", "BMAL1", "CLOCK",
        "BHLHE40", "BHLHE41", "DBP", "TEF", "HLF", "CIART",
    ],
    "erythroid_myc_control": [
        "GYPB", "GYPC", "HBZ", "HBG1", "HBG2", "ALAS2", "BLVRB", "SLC25A37",
        "MYC", "WDR43", "RRP1B", "C1QBP", "SRM", "TSR1", "NPM1", "NOLC1",
    ],
}


def load_pbmc3k_monocyte_control(
    pbmc_dir: Path,
    cache_dir: Path,
    target_depth: float = 52998.0,
) -> tuple[list[str], np.ndarray, np.ndarray, cg.NumpyExpressionDecoder, dict[str, Any]]:
    """Construct real 10x Genomics human CD14+ Monocyte pseudobulk aligned to official `parse` decoder."""
    decoder, mean_deltas = cg.NumpyExpressionDecoder.from_dir(cache_dir / "decoders" / "parse")
    parse_genes = list(mean_deltas.keys())

    genes_raw = [
        line.strip().split("\t")[1].upper()
        for line in (pbmc_dir / "genes.tsv").read_text(encoding="utf-8").splitlines()
    ]
    mat = mmread(pbmc_dir / "matrix.mtx").tocsc()
    g2rows: dict[str, list[int]] = {}
    for idx, g in enumerate(genes_raw):
        g2rows.setdefault(g, []).append(idx)

    cd14 = np.asarray(mat[g2rows["CD14"][0], :].todense()).ravel()
    lyz = np.asarray(mat[g2rows["LYZ"][0], :].todense()).ravel()
    mono_mask = (cd14 > 0) & (lyz >= 5)
    n_cells = int(mono_mask.sum())

    # Map modern HGNC symbols used by CellGemma back to hg19 symbols in 10x pbmc3k
    hg19_alias = {"BMAL1": "ARNTL"}

    counts = np.asarray(mat[:, mono_mask].sum(axis=1)).ravel().astype(np.float64)
    vec = np.zeros(len(parse_genes), dtype=np.float64)
    for i, g in enumerate(parse_genes):
        src_g = g if g in g2rows else hg19_alias.get(g)
        if src_g and src_g in g2rows:
            vec[i] = counts[g2rows[src_g]].sum()

    # Exact CellGemma Table M.4 Parse 10M PBMC normalization: scale total to S=52,998 then log1p
    ctrl_expr = np.log1p(vec / vec.sum() * target_depth).astype(np.float32)
    mean_vec = np.asarray([mean_deltas[g] for g in parse_genes], dtype=np.float32)
    baseline = np.maximum(np.float32(0.0), ctrl_expr + mean_vec)

    meta = {
        "source": "10x Genomics pbmc3k (primary human PBMCs, CD14+ LYZ>=5 monocyte cluster)",
        "n_cells_pseudobulk": n_cells,
        "target_library_depth": target_depth,
        "n_nonzero_genes": int((ctrl_expr > 0).sum()),
    }
    return parse_genes, ctrl_expr, baseline, decoder, meta


def score_pathways(
    res_vec: np.ndarray,
    up_genes: list[str],
    down_genes: list[str],
    gene_to_idx: dict[str, int],
) -> dict[str, Any]:
    up_s, dn_s = set(up_genes), set(down_genes)
    out = {}
    for pname, gl in IMMUNE_STRESS_PATHWAYS.items():
        idxs = [gene_to_idx[g] for g in gl if g in gene_to_idx]
        hits = []
        for g in gl:
            if g in up_s:
                hits.append(f"+{g}")
            elif g in dn_s:
                hits.append(f"-{g}")
        out[pname] = {
            "n_hits": len(hits),
            "hits": hits,
            "mean_abs_res": round(float(np.mean(np.abs(res_vec[idxs]))), 5) if idxs else 0.0,
            "signed_mean_res": round(float(np.mean(res_vec[idxs])), 5) if idxs else 0.0,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CellGemma v0.2 Immune & Stress Perturbation Audit.")
    ap.add_argument("--server-url", default="http://127.0.0.1:8080")
    ap.add_argument("--cache-dir", type=Path, default=cg.DEFAULT_CACHE_DIR)
    ap.add_argument(
        "--pbmc-dir",
        type=Path,
        default=Path.home() / ".cache" / "cellgemma" / "pbmc3k" / "filtered_gene_bc_matrices" / "hg19",
    )
    ap.add_argument("--n-predict", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--mode", choices=["focused", "full"], default="focused")
    ap.add_argument("--max-runs", type=int, default=0, help="If >0, stop cleanly after executing this many new uncached runs.")
    ap.add_argument("--checkpoint", type=Path, default=CURATED / "cellgemma_immune_stress_checkpoint.jsonl")
    args = ap.parse_args()

    kg = json.loads((args.cache_dir / "kg_sentences.json").read_text(encoding="utf-8"))
    k562_genes, k562_ctrl, k562_base, k562_dec, k562_cid = cg.load_official_control(args.cache_dir, "k562", 0)
    parse_genes, parse_ctrl, parse_base, parse_dec, parse_meta = load_pbmc3k_monocyte_control(
        args.pbmc_dir, args.cache_dir, target_depth=52998.0
    )

    k562_g2i = {g: i for i, g in enumerate(k562_genes)}
    parse_g2i = {g: i for i, g in enumerate(parse_genes)}

    # Explicit domain-boundary comparison vs. GTEx Human Skin (`gtex_skin_circadian_mast_cell.csv`)
    gtex_df = pd.read_csv(CURATED / "gtex_skin_circadian_mast_cell.csv")
    domain_rows = []
    for _, r in gtex_df.iterrows():
        g = str(r["gene"]).upper()
        g_lookup = "BMAL1" if g == "ARNTL" else g
        domain_rows.append({
            "gene": g,
            "pathway": str(r["pathway"]),
            "gtex_skin_max_tpm": round(float(r["skin_max_tpm"]), 3),
            "gtex_skin_rank_of_54": int(r["skin_rank_of_54"]),
            "gtex_whole_blood_tpm": round(float(r["whole_blood_tpm"]), 3),
            "pbmc_cd14_monocyte_log1p": round(float(parse_ctrl[parse_g2i[g_lookup]]), 3) if g_lookup in parse_g2i else None,
            "k562_ctrl_log1p": round(float(k562_ctrl[k562_g2i[g_lookup]]), 3) if g_lookup in k562_g2i else None,
        })

    # Queue both arms
    queue: list[dict[str, Any]] = [
        # Arm B1: Official k562 CRISPRi Knockdowns (Single + Dual Combinatorial)
        {"run_id": "k562_kd_myc", "arm": "k562_crispri", "label": "MYC KD (Positive Control)", "targets": ["MYC"], "role": "Master oncogene benchmark", "seed": 42},
        {"run_id": "k562_kd_nr3c1", "arm": "k562_crispri", "label": "NR3C1 KD (Cortisol Receptor)", "targets": ["NR3C1"], "role": "Glucocorticoid receptor loss", "seed": 42},
        {"run_id": "k562_kd_fkbp5", "arm": "k562_crispri", "label": "FKBP5 KD (Stress GR Brake)", "targets": ["FKBP5"], "role": "Chronic-stress GR co-chaperone", "seed": 42},
        {"run_id": "k562_kd_nr3c1_fkbp5", "arm": "k562_crispri", "label": "NR3C1 + FKBP5 Dual KD", "targets": ["NR3C1", "FKBP5"], "role": "Combinatorial GR-axis epistasis", "seed": 42},
        {"run_id": "k562_kd_nr1d1", "arm": "k562_crispri", "label": "NR1D1 KD (REV-ERBα Clock)", "targets": ["NR1D1"], "role": "Circadian repressor (#1 in Skin)", "seed": 42},
        {"run_id": "k562_kd_per2", "arm": "k562_crispri", "label": "PER2 KD (Circadian Oscillator)", "targets": ["PER2"], "role": "Core clock gene (#1 in Skin)", "seed": 42},

        # Arm B2: Real Human CD14+ PBMC Monocytes + Official `parse` 10M PBMC Decoder
        {"run_id": "pbmc_cyto_ifng", "arm": "parse_pbmc_cytokine", "label": "IFN-γ (IFNG — Th1 Pos Ctrl)", "targets": ["IFNG"], "role": "Canonical JAK-STAT1 / ISG trigger", "seed": 42},
        {"run_id": "pbmc_cyto_tnf", "arm": "parse_pbmc_cytokine", "label": "TNF-α (TNF — NF-κB Stress Ctrl)", "targets": ["TNF"], "role": "Acute NF-κB stress inflammation", "seed": 42},
        {"run_id": "pbmc_cyto_il4", "arm": "parse_pbmc_cytokine", "label": "IL-4 (Th2 Allergic Pruritus)", "targets": ["IL4"], "role": "Type-2 allergic / itch cytokine", "seed": 42},
        {"run_id": "pbmc_cyto_il13", "arm": "parse_pbmc_cytokine", "label": "IL-13 (Th2 Barrier & Itch)", "targets": ["IL13"], "role": "Type-2 allergic / skin barrier cytokine", "seed": 42},
        {"run_id": "pbmc_cyto_il31", "arm": "parse_pbmc_cytokine", "label": "IL-31 (Pruritus 'Itch' Cytokine)", "targets": ["IL31"], "role": "Neuro-immune itch cytokine (IL31RA/OSMR)", "seed": 42},
        {"run_id": "pbmc_cyto_il6", "arm": "parse_pbmc_cytokine", "label": "IL-6 (Stress Cytokine / Zero-Shot)", "targets": ["IL6"], "role": "Stress cytokine & Parse zero-shot anchor", "seed": 42},
    ]
    if args.mode == "full":
        queue.extend([
            {"run_id": "pbmc_cyto_tslp", "arm": "parse_pbmc_cytokine", "label": "TSLP (Cutaneous Type-2 Alarmin)", "targets": ["TSLP"], "role": "Epithelial barrier-stress alarmin", "seed": 42},
            {"run_id": "pbmc_cyto_il1b", "arm": "parse_pbmc_cytokine", "label": "IL-1β (Innate Stress / Inflammasome)", "targets": ["IL1B"], "role": "Acute innate stress cytokine", "seed": 42},
        ])

    done: dict[str, dict[str, Any]] = {}
    if args.checkpoint.exists():
        for line in args.checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done[obj["run_id"]] = obj
        print(f"Resumed {len(done)} completed runs from {args.checkpoint.name}")

    client = cg.LlamaServerClient(args.server_url)
    print("llama-server health:", client.health())

    records: list[dict[str, Any]] = []
    executed_new = 0
    for k, item in enumerate(queue, start=1):
        rid = item["run_id"]
        if rid in done:
            rec = done[rid]
            print(f"[{k:2d}/{len(queue)}] CACHED {rid:24s} | DEGs={rec['n_valid_degs']:3d} | L2={rec['l2_residual_norm']:.3f}")
            records.append(rec)
            continue

        if args.max_runs > 0 and executed_new >= args.max_runs:
            print(f"Reached --max-runs={args.max_runs}; {len(queue) - len(records)} runs remaining in queue.")
            return

        if item["arm"] == "k562_crispri":
            genes, ctrl, base, dec, g2i = k562_genes, k562_ctrl, k562_base, k562_dec, k562_g2i
            pert_text = cg.format_knockdown_perturbation(item["targets"], kg)
            cell_context = f"k562:{k562_cid}"
        else:
            genes, ctrl, base, dec, g2i = parse_genes, parse_ctrl, parse_base, parse_dec, parse_g2i
            # Per google/cellgemma-e4b model card: cytokine written as gene name followed by its KG sentence
            # (kg_sentences[sym] already begins with "<SYM>\n<SYM> functional ...")
            pert_text = "\n".join(kg[t].strip() for t in item["targets"])
            cell_context = "10x_pbmc3k:CD14_monocyte_pseudobulk_S52998"

        prompt = cg.build_prompt(pert_text, genes, ctrl, base)
        print(f"[{k:2d}/{len(queue)}] RUNNING {rid:24s} ({item['label']}) ...", flush=True)
        gen = client.generate(
            prompt,
            n_predict=args.n_predict,
            temperature=args.temperature,
            seed=item["seed"],
        )
        executed_new += 1
        decoded = cg.reconstruct_expression(gen.content, genes, ctrl, base, dec)
        res_vec = decoded["residual_vec"]
        lfc_vec = decoded["pred_lfc"]
        pw = score_pathways(res_vec, decoded["up_genes"], decoded["down_genes"], g2i)

        nz_idxs = np.nonzero(res_vec)[0]
        nonzero_residuals = {int(i): round(float(res_vec[i]), 5) for i in nz_idxs}

        top_up = [
            {"gene": g, "res": round(float(res_vec[g2i[g]]), 4), "lfc": round(float(lfc_vec[g2i[g]]), 4)}
            for g in decoded["up_genes"][:15]
        ]
        top_down = [
            {"gene": g, "res": round(float(res_vec[g2i[g]]), 4), "lfc": round(float(lfc_vec[g2i[g]]), 4)}
            for g in decoded["down_genes"][:15]
        ]

        rec = {
            **item,
            "cell_context": cell_context,
            "n_predict_budget": args.n_predict,
            "temperature": args.temperature,
            "prompt_tokens": gen.prompt_tokens,
            "predicted_tokens": gen.predicted_tokens,
            "wall_s": round(gen.wall_s, 1),
            "stopped_eos": gen.stopped_eos,
            "parse_stats": decoded["parse_stats"],
            "n_valid_degs": decoded["parse_stats"]["valid_signed"],
            "n_up": len(decoded["up_genes"]),
            "n_down": len(decoded["down_genes"]),
            "l2_residual_norm": round(float(np.linalg.norm(res_vec)), 4),
            "l1_residual_norm": round(float(np.sum(np.abs(res_vec))), 4),
            "max_abs_residual": round(float(np.max(np.abs(res_vec))) if len(nz_idxs) else 0.0, 4),
            "up_genes": decoded["up_genes"],
            "down_genes": decoded["down_genes"],
            "top_up": top_up,
            "top_down": top_down,
            "pathways": pw,
            "nonzero_residuals": nonzero_residuals,
            "raw_output": gen.content,
        }
        with args.checkpoint.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        records.append(rec)
        print(
            f"    DONE in {gen.wall_s:.1f}s | DEGs={rec['n_valid_degs']} (+{rec['n_up']}/-{rec['n_down']}) "
            f"| L2={rec['l2_residual_norm']:.3f} | top+={[x['gene'] for x in top_up[:5]]} | top-={[x['gene'] for x in top_down[:5]]}",
            flush=True,
        )

    # Compute within-arm pairwise cosine similarity matrices
    def arm_similarity(arm_name: str, n_genes: int) -> dict[str, Any]:
        sub = [r for r in records if r["arm"] == arm_name]
        ids = [r["run_id"] for r in sub]
        vecs = np.zeros((len(sub), n_genes), dtype=np.float32)
        for i, r in enumerate(sub):
            for idx, val in r["nonzero_residuals"].items():
                vecs[i, int(idx)] = float(val)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        cos = (vecs @ vecs.T) / (norms @ norms.T)
        return {"run_ids": ids, "cosine_matrix": np.round(cos, 4).tolist()}

    sim_k562 = arm_similarity("k562_crispri", len(k562_genes))
    sim_pbmc = arm_similarity("parse_pbmc_cytokine", len(parse_genes))

    # Combinatorial epistasis check: NR3C1 + FKBP5 dual KD vs linear sum of NR3C1 KD + FKBP5 KD
    by_id = {r["run_id"]: r for r in records}
    epistasis = None
    if all(k in by_id for k in ("k562_kd_nr3c1", "k562_kd_fkbp5", "k562_kd_nr3c1_fkbp5")):
        v1 = np.zeros(len(k562_genes), dtype=np.float32)
        v2 = np.zeros(len(k562_genes), dtype=np.float32)
        v12 = np.zeros(len(k562_genes), dtype=np.float32)
        for idx, val in by_id["k562_kd_nr3c1"]["nonzero_residuals"].items():
            v1[int(idx)] = float(val)
        for idx, val in by_id["k562_kd_fkbp5"]["nonzero_residuals"].items():
            v2[int(idx)] = float(val)
        for idx, val in by_id["k562_kd_nr3c1_fkbp5"]["nonzero_residuals"].items():
            v12[int(idx)] = float(val)
        v_add = v1 + v2
        cos_add = float(np.dot(v12, v_add) / (np.linalg.norm(v12) * np.linalg.norm(v_add) + 1e-12))
        cos_nr3c1 = float(np.dot(v12, v1) / (np.linalg.norm(v12) * np.linalg.norm(v1) + 1e-12))
        cos_fkbp5 = float(np.dot(v12, v2) / (np.linalg.norm(v12) * np.linalg.norm(v2) + 1e-12))
        epistasis = {
            "cosine_dual_vs_linear_sum": round(cos_add, 4),
            "cosine_dual_vs_nr3c1_only": round(cos_nr3c1, 4),
            "cosine_dual_vs_fkbp5_only": round(cos_fkbp5, 4),
            "dual_l2_norm": round(float(np.linalg.norm(v12)), 4),
            "linear_sum_l2_norm": round(float(np.linalg.norm(v_add)), 4),
        }

    # Export curated CSV & JSON
    csv_rows = []
    for r in records:
        p = r["pathways"]
        csv_rows.append({
            "run_id": r["run_id"],
            "arm": r["arm"],
            "label": r["label"],
            "targets": "+".join(r["targets"]),
            "role": r["role"],
            "n_valid_degs": r["n_valid_degs"],
            "n_up": r["n_up"],
            "n_down": r["n_down"],
            "l2_residual_norm": r["l2_residual_norm"],
            "pw_isg_hits": p["interferon_isg"]["n_hits"],
            "pw_nfkb_hits": p["nfkb_acute_stress"]["n_hits"],
            "pw_type2_hits": p["type2_allergic_itch"]["n_hits"],
            "pw_gr_hits": p["glucocorticoid_axis"]["n_hits"],
            "pw_clock_hits": p["circadian_clock"]["n_hits"],
            "pw_erythroid_myc_hits": p["erythroid_myc_control"]["n_hits"],
            "top5_up": " ".join(x["gene"] for x in r["top_up"][:5]),
            "top5_down": " ".join(x["gene"] for x in r["top_down"][:5]),
            "wall_s": r["wall_s"],
        })
    pd.DataFrame(csv_rows).to_csv(CURATED / "cellgemma_immune_stress_audit.csv", index=False)

    payload = {
        "model": "google/cellgemma-e4b",
        "quantization": "Q6_K (galinilin verified USER_DEFINED gene tokens + 15 BF16 overflow-protected layers)",
        "decoders": {"k562": "official k562 (S=12,142)", "parse": "official parse 10M PBMC (S=52,998)"},
        "pbmc_control_meta": parse_meta,
        "gtex_domain_boundary_comparison": domain_rows,
        "combinatorial_epistasis_nr3c1_fkbp5": epistasis,
        "similarity_k562": sim_k562,
        "similarity_pbmc": sim_pbmc,
        "runs": [{k: v for k, v in r.items() if k != "nonzero_residuals"} for r in records],
    }
    (CURATED / "cellgemma_immune_stress_audit.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print("\n=== COMBINATORIAL EPISTASIS (NR3C1 + FKBP5) ===", epistasis)
    print(f"Wrote {CURATED / 'cellgemma_immune_stress_audit.csv'} and .json")


if __name__ == "__main__":
    main()
