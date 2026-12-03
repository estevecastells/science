#!/usr/bin/env python3
"""Step 8 (v0.2) — CellGemma (google/cellgemma-e4b) Whole-Cell Transcriptional Safety,
Positive-Control & Name-vs-SMILES Ablation Audit for Investigation 06 (MRGPRX2 Virtual Screen).

Runs DeepMind's two-stage perturbation model (Stage 1 Gemma 4 E4B residual DEG generator +
Stage 2 official `tahoe` ExpressionDecoder) across:
  1. Positive Controls: Panobinostat (HDACi), Trametinib (MEKi), Dexamethasone & Hydrocortisone (GR agonists)
  2. Name-vs-SMILES Blind Ablations: Identical canonical SMILES with blinded names (testing structure vs. name reliance)
  3. Stochastic Replicate Controls: Independent random seed at T=0.7 to quantify CellGemma's sampling noise floor
  4. All 18 Strict MRGPRX2 Pareto Candidates from v0.1 (`top_repurposing_candidates.csv`)
  5. Clinical H1 Antihistamines & Enantiomer Pair (`Cetirizine` vs. `Levocetirizine`, `Hydroxyzine`, `Fexofenadine`, `Desloratadine`)

Honest domain boundary explicitly audited:
  Official `tahoe` control cells (A549 lung adenocarcinoma) have MRGPRX2 = 0.0 and FCER1A = 0.0.
  CellGemma therefore does NOT test MRGPRX2 receptor antagonism; instead, it provides an orthogonal
  whole-cell transcriptional off-target & cytotoxicity audit (e.g., HDAC chromatin remodeling, p53/DNA
  damage, proteostasis/ER stress, MAPK suppression) that 3D pocket docking cannot see.

Strict computational research only — never clinical advice.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
CURATED = ROOT / "data" / "curated"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cellgemma_engine as cg

# Curated textbook / MSigDB-aligned human transcriptional pathway panels
PATHWAY_PANELS: dict[str, list[str]] = {
    "chromatin_hdac": [
        "H1-0", "H1-2", "H1-3", "H1-4", "H1-5", "H1-10", "H2AZ1", "H2BC11",
        "H2BC21", "H3-3B", "H3C2", "H4C3", "HMGA1", "HMGB1", "CALR", "HDAC1", "HDAC2",
    ],
    "p53_dna_damage": [
        "CDKN1A", "MDM2", "GADD45A", "GADD45B", "BTG2", "TP53I3", "DDB2",
        "BBC3", "BAX", "SESN1", "PPM1D", "MKI67", "TOP2A", "CDK1", "CCNB1", "PCNA", "TYMS",
    ],
    "proteostasis_er_stress": [
        "HSPA5", "HSPA1A", "HSPA1B", "HSP90AA1", "HSP90AB1", "DDIT3", "ATF3", "ATF4",
        "XBP1", "NQO1", "HMOX1", "TXNRD1", "GCLM", "GCLC", "SLC7A11", "SQSTM1", "NFE2L1",
    ],
    "mapk_growth": [
        "DUSP4", "DUSP5", "DUSP6", "EGR1", "FOS", "JUN", "MYC",
        "SPRY2", "SPRY4", "ETV4", "ETV5", "CCND1", "LRP1", "SERPINE1", "IGFBP3",
    ],
    "glucocorticoid_clock": [
        "FKBP5", "TSC22D3", "PER1", "DUSP1", "SGK1", "ZBTB16", "NFKBIA",
        "ERRFI1", "NR3C1", "NR1D1", "PER2", "KLF9", "ANGPTL4",
    ],
    "vitamin_d_receptor": [
        "CYP24A1", "VDR", "CD14", "CAMP", "G0S2", "THBD", "DUSP10", "S100A8", "S100A9",
    ],
}

# Expected oncology / high-perturbation mechanism tags (from ChEMBL ATC / clinical class) for independent sanity checks
KNOWN_MECH_CLASS: dict[str, str] = {
    "PANOBINOSTAT": "HDACi (oncology pos-ctrl)",
    "TRAMETINIB": "MEK1/2i (oncology pos-ctrl)",
    "DEXAMETHASONE": "Glucocorticoid (GR pos-ctrl)",
    "HYDROCORTISONE": "Endogenous cortisol (GR)",
    "TUCIDINOSTAT": "HDACi (oncology — Pareto #4)",
    "TALAZOPARIB TOSYLATE": "PARPi (oncology — Pareto #8)",
    "PEVONEDISTAT": "NEDD8i (oncology — Pareto #17)",
    "DUVELISIB": "PI3Kδ/γi (oncology — Pareto #12)",
    "VADIMEZAN": "Vascular disrupting (oncology — Pareto #5)",
    "DICUMAROL": "Coumarin anticoagulant (Pareto #1)",
    "ZOLIFLODACIN": "Bacterial topo-IIi (Pareto #2)",
    "FLUORESCEIN SODIUM": "IV angiography dye (Pareto #3, FAERS flag)",
    "CALCIPOTRIENE": "Topical Vit-D3 analog (Pareto #6)",
    "TACALCITOL": "Topical Vit-D3 analog (Pareto #11)",
    "INDAPAMIDE": "Thiazide-like diuretic (Pareto #7)",
    "RETOSIBAN": "Oxytocin antagonist (Pareto #9)",
    "DOLUTEGRAVIR SODIUM": "HIV integrase-i (Pareto #10)",
    "CABOTEGRAVIR": "HIV integrase-i analog (Pareto #13)",
    "PICOTAMIDE": "Antiplatelet TXA2 (Pareto #14)",
    "ESTRADIOL": "Estrogen steroid (Pareto #15)",
    "METHYLTESTOSTERONE": "Androgen steroid (Pareto #16)",
    "TESTOSTERONE": "Endogenous androgen (Pareto #18)",
    "CETIRIZINE": "2nd-gen H1 piperazine (racemate)",
    "LEVOCETIRIZINE": "2nd-gen H1 piperazine (R-enantiomer)",
    "HYDROXYZINE": "1st-gen H1 piperazine parent",
    "FEXOFENADINE": "2nd-gen H1 piperidine (CHRM3-clean)",
    "DESLORATADINE": "2nd-gen H1 piperidine (CHRM3-active)",
}


def build_compound_queue(mode: str = "full") -> list[dict[str, Any]]:
    pareto_df = pd.read_csv(CURATED / "top_repurposing_candidates.csv")
    lib_df = pd.read_csv(CURATED / "clinical_drug_library.csv")
    lib_by_name = {
        str(r["pref_name"]).strip().upper(): (str(r["molecule_chembl_id"]), str(r["canonical_smiles"]))
        for _, r in lib_df.iterrows()
        if pd.notna(r["pref_name"]) and pd.notna(r["canonical_smiles"])
    }

    def lookup(name_key: str) -> tuple[str, str]:
        if name_key in lib_by_name:
            return lib_by_name[name_key]
        for k, v in lib_by_name.items():
            if k.startswith(name_key):
                return v
        raise KeyError(f"Could not locate {name_key} in clinical_drug_library.csv")

    queue: list[dict[str, Any]] = []

    # 1. Positive Controls
    for name, label in [
        ("PANOBINOSTAT", "Panobinostat"),
        ("TRAMETINIB", "Trametinib"),
        ("DEXAMETHASONE", "Dexamethasone"),
        ("HYDROCORTISONE", "Hydrocortisone"),
    ]:
        cid, smi = lookup(name)
        queue.append({
            "run_id": f"ctrl_{name.lower()}",
            "group": "positive_control",
            "chembl_id": cid,
            "canonical_name": name,
            "prompt_drug_name": label,
            "smiles": smi,
            "concentration_um": 0.5,
            "seed": 42,
            "mech_class": KNOWN_MECH_CLASS[name],
        })

    # 2. Stochastic sampling floor replicate (seed 137)
    cid_p, smi_p = lookup("PANOBINOSTAT")
    queue.append({
        "run_id": "replicate_panobinostat_seed137",
        "group": "stochastic_replicate",
        "chembl_id": cid_p,
        "canonical_name": "PANOBINOSTAT",
        "prompt_drug_name": "Panobinostat",
        "smiles": smi_p,
        "concentration_um": 0.5,
        "seed": 137,
        "mech_class": "Replicate seed=137 (Panobinostat noise floor)",
    })

    # 3. Name-vs-SMILES Blind Ablations (identical SMILES, anonymized neutral compound IDs)
    for name, blind_label in [
        ("PANOBINOSTAT", "Compound_Alpha_01"),
        ("TUCIDINOSTAT", "Compound_Beta_02"),
        ("DEXAMETHASONE", "Compound_Gamma_03"),
    ]:
        cid, smi = lookup(name)
        queue.append({
            "run_id": f"blind_{name.lower()}",
            "group": "blind_smiles_ablation",
            "chembl_id": cid,
            "canonical_name": name,
            "prompt_drug_name": blind_label,
            "smiles": smi,
            "concentration_um": 0.5,
            "seed": 42,
            "mech_class": f"Name-blinded SMILES ablation ({name})",
        })

    # 4. Strict MRGPRX2 Pareto Candidates from v0.1
    pareto_rows = list(pareto_df.iterrows())
    if mode == "focused":
        keep = {
            "DICUMAROL", "TUCIDINOSTAT", "CALCIPOTRIENE", "INDAPAMIDE",
            "TALAZOPARIB TOSYLATE", "DOLUTEGRAVIR SODIUM", "TACALCITOL",
            "DUVELISIB", "CABOTEGRAVIR", "PEVONEDISTAT",
        }
        pareto_rows = [(i, r) for i, r in pareto_rows if str(r["pref_name"]).upper() in keep]
    elif mode == "core":
        keep = {
            "DICUMAROL", "ZOLIFLODACIN", "TUCIDINOSTAT", "CALCIPOTRIENE", "INDAPAMIDE",
            "TALAZOPARIB TOSYLATE", "DOLUTEGRAVIR SODIUM", "TACALCITOL", "DUVELISIB",
            "CABOTEGRAVIR", "PEVONEDISTAT", "TESTOSTERONE",
        }
        pareto_rows = [(i, r) for i, r in pareto_rows if str(r["pref_name"]).upper() in keep]

    for _, r in pareto_rows:
        cname = str(r["pref_name"]).strip().upper()
        # Clean salt suffixes in display drug name while keeping canonical SMILES identical
        display_name = cname.title()
        queue.append({
            "run_id": f"pareto_{str(r['molecule_chembl_id']).lower()}",
            "group": "pareto_candidate",
            "chembl_id": str(r["molecule_chembl_id"]),
            "canonical_name": cname,
            "prompt_drug_name": display_name,
            "smiles": str(r["canonical_smiles"]),
            "concentration_um": 0.5,
            "seed": 42,
            "mech_class": KNOWN_MECH_CLASS.get(cname, "MRGPRX2 Pareto candidate"),
            "vina_mrgprx2_ens": round(float(r["vina_mrgprx2_ens_mean"]), 3),
            "pareto_score": round(float(r["antagonist_pareto_score"]), 3),
            "ml_peripheral_prob": round(float(r["ml_peripheral_prob"]), 3),
        })

    # 5. Clinical H1 Antihistamines (including enantiomer pair Cetirizine vs Levocetirizine)
    h1_list = [
        ("CETIRIZINE", "CETIRIZINE", "Cetirizine"),
        ("LEVOCETIRIZINE", "LEVOCETIRIZINE DIHYDROCHLORIDE", "Levocetirizine"),
        ("HYDROXYZINE", "HYDROXYZINE", "Hydroxyzine"),
        ("FEXOFENADINE", "FEXOFENADINE", "Fexofenadine"),
        ("DESLORATADINE", "DESLORATADINE", "Desloratadine"),
    ]
    if mode in ("focused", "core"):
        h1_list = h1_list[:4]
    for cname, lib_key, label in h1_list:
        cid, smi = lookup(lib_key)
        queue.append({
            "run_id": f"h1_{cname.lower()}",
            "group": "h1_antihistamine",
            "chembl_id": cid,
            "canonical_name": cname,
            "prompt_drug_name": label,
            "smiles": smi,
            "concentration_um": 0.5,
            "seed": 42,
            "mech_class": KNOWN_MECH_CLASS[cname],
        })

    return queue


def score_pathways(
    residual_vec: np.ndarray,
    lfc_vec: np.ndarray,
    up_genes: list[str],
    down_genes: list[str],
    gene_to_idx: dict[str, int],
) -> dict[str, Any]:
    up_set = set(up_genes)
    down_set = set(down_genes)
    out: dict[str, Any] = {}
    for pname, g_list in PATHWAY_PANELS.items():
        idxs = [gene_to_idx[g] for g in g_list if g in gene_to_idx]
        if not idxs:
            out[pname] = {"mean_abs_res": 0.0, "signed_mean_res": 0.0, "n_hits": 0, "hits": []}
            continue
        r_vals = residual_vec[idxs]
        hits = []
        for g in g_list:
            if g in up_set:
                hits.append(f"+{g}")
            elif g in down_set:
                hits.append(f"-{g}")
        out[pname] = {
            "mean_abs_res": round(float(np.mean(np.abs(r_vals))), 5),
            "signed_mean_res": round(float(np.mean(r_vals)), 5),
            "n_hits": len(hits),
            "hits": hits,
        }
    return out


def compute_pairwise_similarity(records: list[dict[str, Any]], n_genes: int) -> dict[str, Any]:
    """Compute cosine similarity of residual LFC vectors and top-50 signed-gene Jaccard overlap."""
    ids = [r["run_id"] for r in records]
    vecs = np.zeros((len(records), n_genes), dtype=np.float32)
    signed_sets = []
    for i, r in enumerate(records):
        for idx, val in r["nonzero_residuals"].items():
            vecs[i, int(idx)] = float(val)
        s = set(f"+{g}" for g in r["up_genes"][:50]) | set(f"-{g}" for g in r["down_genes"][:50])
        signed_sets.append(s)

    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    cos_mat = (vecs @ vecs.T) / (norms @ norms.T)

    jac_mat = np.zeros((len(records), len(records)), dtype=np.float32)
    for i in range(len(records)):
        for j in range(len(records)):
            u = len(signed_sets[i] | signed_sets[j])
            jac_mat[i, j] = len(signed_sets[i] & signed_sets[j]) / u if u else 0.0

    return {
        "run_ids": ids,
        "cosine_matrix": np.round(cos_mat, 4).tolist(),
        "jaccard_top50_matrix": np.round(jac_mat, 4).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CellGemma v0.2 transcriptional audit for Inv 06.")
    ap.add_argument("--server-url", default="http://127.0.0.1:8080")
    ap.add_argument("--cache-dir", type=Path, default=cg.DEFAULT_CACHE_DIR)
    ap.add_argument("--mode", choices=["focused", "core", "full"], default="focused")
    ap.add_argument("--n-predict", type=int, default=140)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--cell-idx", type=int, default=0)
    ap.add_argument("--max-runs", type=int, default=0, help="If >0, stop cleanly after executing this many new uncached runs.")
    ap.add_argument("--checkpoint", type=Path, default=CURATED / "cellgemma_v02_checkpoint.jsonl")
    args = ap.parse_args()

    genes, ctrl_expr, baseline, decoder, cell_id = cg.load_official_control(
        args.cache_dir, "tahoe", args.cell_idx
    )
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    # Explicit domain-boundary audit on target receptors in Tahoe control cell
    domain_audit = {
        g: (round(float(ctrl_expr[gene_to_idx[g]]), 4) if g in gene_to_idx else None)
        for g in ["MRGPRX2", "FCER1A", "HDC", "HRH1", "CHRM3", "NR3C1", "FKBP5", "PER1", "NR1D1", "VDR"]
    }
    print(f"Loaded official Tahoe control cell {cell_id} ({len(genes)} genes)")
    print(f"Target expression audit in Tahoe control: {domain_audit}")

    queue = build_compound_queue(args.mode)
    print(f"Queued {len(queue)} CellGemma runs (mode={args.mode}, n_predict={args.n_predict}, T={args.temperature})")

    # Load any prior completed checkpoint entries
    done: dict[str, dict[str, Any]] = {}
    if args.checkpoint.exists():
        for line in args.checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done[obj["run_id"]] = obj
        print(f"Resumed {len(done)} completed runs from {args.checkpoint.name}")

    client = cg.LlamaServerClient(args.server_url)
    health = client.health()
    print(f"llama-server health: {health}")

    records: list[dict[str, Any]] = []
    executed_new = 0
    for k, item in enumerate(queue, start=1):
        rid = item["run_id"]
        if rid in done:
            rec = done[rid]
            print(f"[{k:2d}/{len(queue)}] CACHED {rid:32s} | DEGs={rec['n_valid_degs']:3d} | L2={rec['l2_residual_norm']:.3f}")
            records.append(rec)
            continue

        if args.max_runs > 0 and executed_new >= args.max_runs:
            print(f"Reached --max-runs={args.max_runs}; {len(queue) - len(records)} runs remaining in queue.")
            return

        pert_text = cg.format_drug_perturbation(
            item["prompt_drug_name"], item["smiles"], item["concentration_um"]
        )
        prompt = cg.build_prompt(pert_text, genes, ctrl_expr, baseline)
        print(f"[{k:2d}/{len(queue)}] RUNNING {rid:32s} ({item['prompt_drug_name']}) ...", flush=True)
        gen = client.generate(
            prompt,
            n_predict=args.n_predict,
            temperature=args.temperature,
            seed=item["seed"],
        )
        executed_new += 1
        decoded = cg.reconstruct_expression(gen.content, genes, ctrl_expr, baseline, decoder)
        res_vec = decoded["residual_vec"]
        lfc_vec = decoded["pred_lfc"]
        pw = score_pathways(res_vec, lfc_vec, decoded["up_genes"], decoded["down_genes"], gene_to_idx)

        nz_idxs = np.nonzero(res_vec)[0]
        nonzero_residuals = {int(i): round(float(res_vec[i]), 5) for i in nz_idxs}

        # Top 20 by signed residual magnitude
        top_up = [
            {"gene": g, "res": round(float(res_vec[gene_to_idx[g]]), 4), "lfc": round(float(lfc_vec[gene_to_idx[g]]), 4)}
            for g in decoded["up_genes"][:15]
        ]
        top_down = [
            {"gene": g, "res": round(float(res_vec[gene_to_idx[g]]), 4), "lfc": round(float(lfc_vec[gene_to_idx[g]]), 4)}
            for g in decoded["down_genes"][:15]
        ]

        # Key probe genes LFC/residual
        probe_genes = [
            "H1-0", "H3-3B", "CALR", "CDKN1A", "MDM2", "GADD45A", "DUSP5", "DUSP6", "EGR1",
            "LRP1", "FKBP5", "TSC22D3", "PER1", "DUSP1", "SGK1", "CYP24A1", "NQO1", "HMOX1",
            "TXNRD1", "HSPA5", "DDIT3", "ATF3", "MYC", "MKI67", "HRH1",
        ]
        probes = {
            g: {
                "res": round(float(res_vec[gene_to_idx[g]]), 4),
                "lfc": round(float(lfc_vec[gene_to_idx[g]]), 4),
            }
            for g in probe_genes
            if g in gene_to_idx
        }

        rec = {
            **item,
            "cell_id": cell_id,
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
            "probes": probes,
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

    # Compute pairwise similarity & key benchmark comparisons
    sim = compute_pairwise_similarity(records, len(genes))
    id_to_i = {rid: i for i, rid in enumerate(sim["run_ids"])}

    def pair_metrics(a: str, b: str) -> dict[str, float] | None:
        if a not in id_to_i or b not in id_to_i:
            return None
        ia, ib = id_to_i[a], id_to_i[b]
        return {
            "cosine_residual": sim["cosine_matrix"][ia][ib],
            "jaccard_top50": sim["jaccard_top50_matrix"][ia][ib],
        }

    key_pairs = {
        "panobinostat_seed42_vs_seed137": pair_metrics("ctrl_panobinostat", "replicate_panobinostat_seed137"),
        "panobinostat_named_vs_blind_smiles": pair_metrics("ctrl_panobinostat", "blind_panobinostat"),
        "tucidinostat_named_vs_blind_smiles": pair_metrics("pareto_chembl3621988", "blind_tucidinostat"),
        "dexamethasone_named_vs_blind_smiles": pair_metrics("ctrl_dexamethasone", "blind_dexamethasone"),
        "panobinostat_vs_tucidinostat_hdac": pair_metrics("ctrl_panobinostat", "pareto_chembl3621988"),
        "dexamethasone_vs_hydrocortisone_gr": pair_metrics("ctrl_dexamethasone", "ctrl_hydrocortisone"),
        "cetirizine_vs_levocetirizine_enantiomers": pair_metrics("h1_cetirizine", "h1_levocetirizine"),
        "cetirizine_vs_hydroxyzine_parent": pair_metrics("h1_cetirizine", "h1_hydroxyzine"),
        "dolutegravir_vs_cabotegravir_analogs": pair_metrics("pareto_chembl1213165", "pareto_chembl2403238"),
        "calcipotriene_vs_tacalcitol_vitd3": pair_metrics("pareto_chembl1200666", "pareto_chembl2105611"),
        "testosterone_vs_methyltestosterone": pair_metrics("pareto_chembl386630", "pareto_chembl1395"),
        "panobinostat_vs_indapamide_negative_pair": pair_metrics("ctrl_panobinostat", "pareto_chembl406"),
    }

    # Build clean curated CSV table
    csv_rows = []
    for r in records:
        p = r["pathways"]
        csv_rows.append({
            "run_id": r["run_id"],
            "group": r["group"],
            "chembl_id": r["chembl_id"],
            "canonical_name": r["canonical_name"],
            "prompt_drug_name": r["prompt_drug_name"],
            "mech_class": r["mech_class"],
            "seed": r["seed"],
            "n_valid_degs": r["n_valid_degs"],
            "n_up": r["n_up"],
            "n_down": r["n_down"],
            "l2_residual_norm": r["l2_residual_norm"],
            "l1_residual_norm": r["l1_residual_norm"],
            "max_abs_residual": r["max_abs_residual"],
            "pw_chromatin_hdac_hits": p["chromatin_hdac"]["n_hits"],
            "pw_chromatin_hdac_mean_abs": p["chromatin_hdac"]["mean_abs_res"],
            "pw_p53_dna_hits": p["p53_dna_damage"]["n_hits"],
            "pw_p53_dna_mean_abs": p["p53_dna_damage"]["mean_abs_res"],
            "pw_proteostasis_hits": p["proteostasis_er_stress"]["n_hits"],
            "pw_proteostasis_mean_abs": p["proteostasis_er_stress"]["mean_abs_res"],
            "pw_mapk_hits": p["mapk_growth"]["n_hits"],
            "pw_mapk_mean_abs": p["mapk_growth"]["mean_abs_res"],
            "pw_glucocorticoid_hits": p["glucocorticoid_clock"]["n_hits"],
            "pw_glucocorticoid_mean_abs": p["glucocorticoid_clock"]["mean_abs_res"],
            "pw_vitd_hits": p["vitamin_d_receptor"]["n_hits"],
            "top5_up": " ".join(x["gene"] for x in r["top_up"][:5]),
            "top5_down": " ".join(x["gene"] for x in r["top_down"][:5]),
            "wall_s": r["wall_s"],
        })

    df_out = pd.DataFrame(csv_rows)
    df_out.to_csv(CURATED / "cellgemma_transcriptional_audit.csv", index=False)

    # Save rich JSON (excluding huge dense arrays, keeping compact nonzero residuals for auditability)
    summary_payload = {
        "model": "google/cellgemma-e4b",
        "quantization": "Q6_K (galinilin verified USER_DEFINED gene tokens + 15 BF16 overflow-protected layers)",
        "decoder": "tahoe (official google/cellgemma-e4b Stage-2 ExpressionDecoder)",
        "control_cell_id": cell_id,
        "target_library_depth": 1543,
        "temperature": args.temperature,
        "n_predict": args.n_predict,
        "domain_boundary_audit_tahoe_ctrl": domain_audit,
        "key_pair_comparisons": key_pairs,
        "similarity": sim,
        "runs": [
            {k: v for k, v in r.items() if k != "nonzero_residuals"}
            for r in records
        ],
    }
    (CURATED / "cellgemma_transcriptional_audit.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    print("\n=== KEY PAIRWISE CONCORDANCE SUMMARY ===")
    for k, v in key_pairs.items():
        print(f"  {k:44s}: {v}")
    print(f"\nWrote {CURATED / 'cellgemma_transcriptional_audit.csv'} and .json")


if __name__ == "__main__":
    main()
