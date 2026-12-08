#!/usr/bin/env python3
"""Step 04 (v2.0) — White-Box 42-Layer Mechanistic Interpretability of CellGemma-E4B
in Native Unquantized bfloat16 (PyTorch / Ada L4 GPU).

Performs 5 causal white-box circuit analyses directly on `google/cellgemma-e4b`:
  - Exp 6A: 42-Layer Causal Activation Patching (single-layer attention denoising,
            cumulative residual-stream patching, & global-layer SMILES/Name/KV23
            attention-span knockouts) across 10 cross-class FDA drug pairs (all 8 classes).
  - Exp 6B: Exact 56-Head Global Attention Attribution (7 global full-attention layers
            [5, 11, 17, 23, 29, 35, 41] x 8 heads) across all 40 FDA drugs.
  - Exp 6C: Layer-by-Layer Stereochemical Chirality Autopsy (@ <-> @@ vs achiral C)
            across all 9 FDA clinical enantiomer pairs (L = 0..42).
  - Exp 6D: Layer-by-Layer Concentration Linear Probing (Leave-One-Drug-Out CV R^2)
            & Stage-1 19,881-gene logit shift across 12 drugs x 4 decades (0.005-5.0 uM).
  - Exp 6E: Causal Source-Gene Ablation Autopsy of the CD3+ T-cell +IGKC hallucination
            on real 10x Genomics pbmc3k pseudobulks.

Runs directly inside an existing Colab GPU kernel (reusing `model` and `tok` if loaded)
or standalone on any >=20 GiB CUDA GPU.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import transformers.models.gemma4.modeling_gemma4 as gm4

MODEL_ID = "google/cellgemma-e4b"
MANIFEST_GZ = Path(os.environ.get("CG_MANIFEST_GZ", "/content/experiment_manifest.json.gz"))
BF16_RESULTS = Path(os.environ.get("CG_BF16_RESULTS", "/content/bf16_results.jsonl"))
OUT_JSON = Path(os.environ.get("CG_MECH_OUT", "/content/mech_interp_42layers.json"))

GLOBAL_LAYERS = [5, 11, 17, 23, 29, 35, 41]
EARLY_GLOBAL = [5, 11, 17]
SHARED_GLOBAL = [23, 29, 35, 41]

# 8 directed cross-class pairs spanning all 8 pharmacological classes (matching Exp 1c greedy pairs)
PATCH_PAIRS = [
    ("Panobinostat", "Dexamethasone"),
    ("Dexamethasone", "Panobinostat"),
    ("Bortezomib", "Doxorubicin"),
    ("Doxorubicin", "Bortezomib"),
    ("Trametinib", "Cetirizine"),
    ("Cetirizine", "Trametinib"),
    ("Erlotinib", "Methotrexate"),
    ("Methotrexate", "Erlotinib"),
]


def get_model_and_tok():
    """Reuse already-loaded global `model` and `tok` in Colab Jupyter kernel, else load native BF16."""
    g = globals()
    if "model" in g and "tok" in g and g["model"] is not None:
        return g["model"], g["tok"]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    _tok = AutoTokenizer.from_pretrained(MODEL_ID)
    _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": 0}).eval()
    print(f"[load] Loaded native BF16 {MODEL_ID} in {time.perf_counter()-t0:.1f}s", flush=True)
    return _model, _tok


def wrap_prompt_plus(prompt: str, sign: str = "+") -> str:
    """Wrap exact CellGemma user prompt and prefill the initial '+' (or '-') sign so logits[-1] predicts Gene #1."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n{sign}"


def locate_prompt_spans(prompt: str, tok) -> tuple[torch.Tensor, dict[str, tuple[int, int]]]:
    """Tokenize full wrapped prompt ('...<|turn>model\\n+') and map exact token index spans via character offsets."""
    full_text = wrap_prompt_plus(prompt, "+")
    enc = tok(full_text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"][0].tolist()

    def char_to_tok_span(start_c: int, end_c: int) -> tuple[int, int]:
        ts = [i for i, (a, b) in enumerate(offsets) if b > start_c and a < end_c]
        if not ts:
            return (0, 0)
        return (ts[0], ts[-1] + 1)

    spans: dict[str, tuple[int, int]] = {}
    # Find key field anchors inside full_text
    m_dn = re.search(r"Drug name: ([^\n]+)", full_text)
    m_sm = re.search(r"Drug SMILES: ([^\n]+)", full_text)
    m_co = re.search(r"Concentration: ([^\n]+)", full_text)
    m_src = re.search(r"Source: ([^\n]+)", full_text)
    m_mg = re.search(r"Mean Global prediction: ([^\n]+)", full_text)

    if m_dn:
        spans["preamble"] = char_to_tok_span(0, m_dn.start())
        spans["drug_name"] = char_to_tok_span(m_dn.start(), m_dn.end())
        spans["drug_name_val"] = char_to_tok_span(m_dn.start(1), m_dn.end(1))
    if m_sm:
        spans["drug_smiles"] = char_to_tok_span(m_sm.start(), m_sm.end())
        spans["drug_smiles_val"] = char_to_tok_span(m_sm.start(1), m_sm.end(1))
    if m_co:
        spans["concentration"] = char_to_tok_span(m_co.start(), m_co.end())
        spans["concentration_val"] = char_to_tok_span(m_co.start(1), m_co.end(1))
    if m_src:
        spans["source"] = char_to_tok_span(m_src.start(), m_src.end())
    if m_mg:
        spans["mean_global"] = char_to_tok_span(m_mg.start(), m_mg.end())

    return ids, spans


def get_gene_vocab_ids(tok) -> tuple[np.ndarray, dict[str, int]]:
    """Return all single-token human gene symbols added above base vocab (id >= 262144)."""
    vocab = tok.get_vocab()
    gene_ids = []
    sym_to_id: dict[str, int] = {}
    for sym, tid in vocab.items():
        if tid >= 262144 and not sym.startswith("<") and len(sym) >= 2:
            gene_ids.append(tid)
            sym_to_id[sym.upper()] = tid
    return np.array(sorted(gene_ids), dtype=np.int64), sym_to_id


def parse_top_up_genes(raw_text: str, sym_to_id: dict[str, int], k: int = 12) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for t in raw_text.split():
        if t.startswith("+") and len(t) > 1:
            g = t[1:].upper()
            if g in sym_to_id and g not in seen:
                seen.add(g)
                out.append(g)
                if len(out) >= k:
                    break
    return out


@torch.no_grad()
def forward_with_last_attn_and_states(
    model,
    input_ids: torch.Tensor,
    collect_global_attn: bool = False,
    collect_resid_layers: bool = False,
    collect_attn_out: bool = False,
    attn_pos_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Run one BF16 forward pass with optional exact last-token global attention weights & residual/attn-out caches."""
    input_ids = input_ids.to("cuda")
    T = input_ids.shape[1]
    global_attn_probs: dict[int, np.ndarray] = {}
    attn_out_last: dict[int, torch.Tensor] = {}
    resid_last: dict[int, torch.Tensor] = {}
    extra_pos_resid: dict[int, dict[int, np.ndarray]] = {p: {} for p in (attn_pos_indices or [])}

    hooks = []

    if collect_global_attn:
        for l_idx in GLOBAL_LAYERS:
            attn_mod = model.model.layers[l_idx].self_attn

            def _make_attn_pre(li: int, mod):
                def _pre(module, args, kwargs):
                    hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                    pos_emb = args[1] if len(args) > 1 else kwargs["position_embeddings"]
                    shared_kv = args[3] if len(args) > 3 else kwargs.get("shared_kv_states")
                    cos, sin = pos_emb
                    # Query for ONLY the last token (Target: +)
                    hs_last = hs[:, -1:, :]
                    q = mod.q_proj(hs_last).view(1, 1, -1, mod.head_dim)
                    q = mod.q_norm(q)
                    q_rot = gm4.apply_rotary_pos_emb(q, cos[:, -1:, :], sin[:, -1:, :], unsqueeze_dim=2)
                    q_rot = q_rot.transpose(1, 2)  # (1, H, 1, D)

                    if mod.is_kv_shared_layer:
                        k_rot = shared_kv[mod.layer_type][0]  # (1, H_kv, T, D)
                    else:
                        k = mod.k_proj(hs).view(1, T, -1, mod.head_dim)
                        k = mod.k_norm(k)
                        k_rot = gm4.apply_rotary_pos_emb(k, cos, sin, unsqueeze_dim=2)
                        k_rot = k_rot.transpose(1, 2)  # (1, H_kv, T, D)

                    k_rep = gm4.repeat_kv(k_rot, mod.num_key_value_groups)  # (1, H, T, D)
                    scores = torch.matmul(q_rot.float(), k_rep.float().transpose(-2, -1)) * float(mod.scaling)
                    probs = torch.softmax(scores.squeeze(2), dim=-1)[0]  # (H, T)
                    global_attn_probs[li] = probs.cpu().numpy()

                return _pre

            hooks.append(attn_mod.register_forward_pre_hook(_make_attn_pre(l_idx, attn_mod), with_kwargs=True))

    if collect_attn_out:
        for l_idx, layer in enumerate(model.model.layers):
            def _make_ao(li: int):
                def _hook(module, inp, out):
                    t_out = out[0] if isinstance(out, tuple) else out
                    attn_out_last[li] = t_out[:, -1, :].detach().clone()
                return _hook
            hooks.append(layer.self_attn.register_forward_hook(_make_ao(l_idx)))

    if collect_resid_layers or attn_pos_indices:
        for l_idx, layer in enumerate(model.model.layers):
            def _make_ro(li: int):
                def _hook(module, inp, out):
                    t_out = out[0] if isinstance(out, tuple) else out
                    if collect_resid_layers:
                        resid_last[li] = t_out[:, -1, :].detach().clone()
                    for p in (attn_pos_indices or []):
                        if 0 <= p < t_out.shape[1]:
                            extra_pos_resid[p][li] = t_out[0, p, :].float().cpu().numpy()
                return _hook
            hooks.append(layer.register_forward_hook(_make_ro(l_idx)))

    try:
        out = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
        last_logits = out.logits[0, -1, :].float().cpu()
    finally:
        for h in hooks:
            h.remove()

    return {
        "logits": last_logits,
        "global_attn_probs": global_attn_probs,
        "attn_out_last": attn_out_last,
        "resid_last": resid_last,
        "extra_pos_resid": extra_pos_resid,
    }


@torch.no_grad()
def forward_with_span_knockout(
    model,
    input_ids: torch.Tensor,
    ko_layers: list[int],
    ko_span: tuple[int, int],
    block_all_downstream: bool = False,
) -> torch.Tensor:
    """Zero-out attention to `ko_span` in `ko_layers` via exact 4D causal mask (handling q_len=1 KV-shared layers)."""
    input_ids = input_ids.to("cuda")
    s0, s1 = ko_span
    if s1 <= s0:
        out = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
        return out.logits[0, -1, :].float().cpu()

    T = input_ids.shape[1]
    causal = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.bfloat16, device="cuda"), diagonal=1)
    if block_all_downstream:
        causal[s1:, s0:s1] = float("-inf")
    else:
        causal[-1, s0:s1] = float("-inf")
    mask_full = causal.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)
    mask_last = mask_full[:, :, -1:, :].contiguous()  # (1, 1, 1, T) for KV-shared layers (q_len=1)

    hooks = []
    for l_idx in ko_layers:
        attn_mod = model.model.layers[l_idx].self_attn

        def _pre(module, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            q_len = hs.shape[1] if hs is not None else T
            use_m = mask_last if q_len == 1 else mask_full[:, :, -q_len:, :]
            if "attention_mask" in kwargs:
                new_kw = dict(kwargs)
                new_kw["attention_mask"] = use_m
                return args, new_kw
            elif len(args) >= 3:
                new_args = list(args)
                new_args[2] = use_m
                return tuple(new_args), kwargs
            return args, kwargs

        hooks.append(attn_mod.register_forward_pre_hook(_pre, with_kwargs=True))

    try:
        out = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
        return out.logits[0, -1, :].float().cpu()
    finally:
        for h in hooks:
            h.remove()


def js_divergence(logits_a: torch.Tensor, logits_b: torch.Tensor) -> float:
    pa = torch.softmax(logits_a.float(), dim=-1).clamp(min=1e-12)
    pb = torch.softmax(logits_b.float(), dim=-1).clamp(min=1e-12)
    m = 0.5 * (pa + pb)
    js = 0.5 * (pa * (pa.log() - m.log())).sum() + 0.5 * (pb * (pb.log() - m.log())).sum()
    return float(js.item())


def cos_np(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main() -> None:
    t_start = time.perf_counter()
    model, tok = get_model_and_tok()

    with gzip.open(MANIFEST_GZ, "rt", encoding="utf-8") as fh:
        manifest = json.load(fh)
    runs_by_id = {r["run_id"]: r for r in manifest["runs"]}

    bf16_by_id: dict[str, dict[str, Any]] = {}
    if BF16_RESULTS.exists():
        for line in BF16_RESULTS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                bf16_by_id[rec["run_id"]] = rec

    gene_vocab_ids, sym_to_id = get_gene_vocab_ids(tok)
    gene_vocab_t = torch.tensor(gene_vocab_ids, dtype=torch.long)
    print(f"[init] Loaded manifest ({len(runs_by_id)} runs) | Gene vocab tokens={len(gene_vocab_ids)} | Global layers={GLOBAL_LAYERS}", flush=True)

    stage = os.environ.get("CG_STAGE", "all")
    if OUT_JSON.exists() and stage != "all":
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        results = {
            "schema_version": "07-cellgemma-mech-interp-v2",
            "model_id": MODEL_ID,
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_allocated_gib": round(torch.cuda.memory_allocated() / (1024**3), 2),
            "n_layers": len(model.model.layers),
            "sliding_window": int(model.config.sliding_window),
            "global_layers": GLOBAL_LAYERS,
            "kv_shared_layers": [i for i, l in enumerate(model.model.layers) if l.self_attn.is_kv_shared_layer],
            "store_kv_layers": [i for i, l in enumerate(model.model.layers) if l.self_attn.store_full_length_kv],
            "n_heads": int(model.config.num_attention_heads),
            "n_kv_heads": int(model.config.num_key_value_heads),
        }

    def _slug(name: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

    disp_to_id = {d["display_name"]: _slug(d["display_name"]) for d in manifest["drug_panel"]}
    disp_to_smiles = {d["display_name"]: d["smiles"] for d in manifest["drug_panel"]}

    # =========================================================================
    # EXP 6B FIRST (fast: 40 forward passes = ~28s): Exact 56-Head Global Attention Map
    # =========================================================================
    if stage in ("all", "fast"):
        t0 = time.perf_counter()
        span_keys = ["preamble", "drug_name", "drug_smiles", "concentration", "source", "mean_global"]
        # Shape: (n_drugs, 7 global layers, 8 heads, 6 spans)
        attn_tensor = np.zeros((40, len(GLOBAL_LAYERS), 8, len(span_keys)), dtype=np.float64)
        drug_names_40 = [d["display_name"] for d in manifest["drug_panel"]]
        span_token_counts = {k: [] for k in span_keys}

        for di, d in enumerate(manifest["drug_panel"]):
            rid = f"e1_true_{disp_to_id[d['display_name']]}"
            prompt = runs_by_id[rid]["prompt"]
            ids, spans = locate_prompt_spans(prompt, tok)
            for k in span_keys:
                s0, s1 = spans.get(k, (0, 0))
                span_token_counts[k].append(s1 - s0)
            res = forward_with_last_attn_and_states(model, ids, collect_global_attn=True)
            for gi, gl in enumerate(GLOBAL_LAYERS):
                probs = res["global_attn_probs"][gl]  # (8, T)
                for si, sk in enumerate(span_keys):
                    s0, s1 = spans.get(sk, (0, 0))
                    if s1 > s0:
                        attn_tensor[di, gi, :, si] = probs[:, s0:s1].sum(axis=1)

        mean_head_span = attn_tensor.mean(axis=0)  # (7, 8, 6)
        # Build ranked table of top SMILES-reading global heads
        head_records = []
        for gi, gl in enumerate(GLOBAL_LAYERS):
            for h in range(8):
                m = mean_head_span[gi, h]
                smiles_m = float(m[span_keys.index("drug_smiles")])
                name_m = float(m[span_keys.index("drug_name")])
                conc_m = float(m[span_keys.index("concentration")])
                src_m = float(m[span_keys.index("source")])
                mg_m = float(m[span_keys.index("mean_global")])
                head_records.append({
                    "layer": gl,
                    "head": h,
                    "is_kv_shared": gl in SHARED_GLOBAL[1:],
                    "smiles_attn": round(smiles_m, 5),
                    "name_attn": round(name_m, 5),
                    "conc_attn": round(conc_m, 5),
                    "source_attn": round(src_m, 5),
                    "mean_global_attn": round(mg_m, 5),
                    "smiles_to_name_ratio": round(smiles_m / max(name_m, 1e-6), 2),
                })
        head_records_sorted = sorted(head_records, key=lambda r: r["smiles_attn"], reverse=True)
        # Per-layer sum across heads
        layer_span_summary = []
        for gi, gl in enumerate(GLOBAL_LAYERS):
            # Mean across 40 drugs and 8 heads
            m = mean_head_span[gi].mean(axis=0)
            layer_span_summary.append({
                "layer": gl,
                "is_kv_shared": gl >= 24,
                **{sk: round(float(m[si]), 5) for si, sk in enumerate(span_keys)},
                "smiles_per_tok": round(float(m[span_keys.index("drug_smiles")]) / max(np.mean(span_token_counts["drug_smiles"]), 1.0), 6),
                "name_per_tok": round(float(m[span_keys.index("drug_name")]) / max(np.mean(span_token_counts["drug_name"]), 1.0), 6),
                "conc_per_tok": round(float(m[span_keys.index("concentration")]) / max(np.mean(span_token_counts["concentration"]), 1.0), 6),
            })
        results["exp6b_global_attention"] = {
            "n_drugs": 40,
            "span_keys": span_keys,
            "mean_span_tokens": {k: round(float(np.mean(v)), 1) for k, v in span_token_counts.items()},
            "layer_span_summary": layer_span_summary,
            "top_smiles_heads": head_records_sorted[:15],
            "all_56_heads": head_records,
        }
        print(f"[Exp 6B] 56-Head Global Attention across 40 drugs done in {time.perf_counter()-t0:.1f}s!", flush=True)
        for r in head_records_sorted[:6]:
            print(f"   Top SMILES head L{r['layer']:02d}.H{r['head']} (shared={r['is_kv_shared']}): SMILES={r['smiles_attn']:.4f} | Name={r['name_attn']:.4f} | Conc={r['conc_attn']:.4f} | Src={r['source_attn']:.4f}", flush=True)

        # =========================================================================
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    # EXP 6A: 42-Layer Causal Activation Patching + Global Attention-Span Knockout
    # =========================================================================
    if stage in ("all", "patch"):
        t0 = time.perf_counter()
        # Grab canonical Tahoe prompt suffix from Panobinostat run
        sample_prompt = runs_by_id["e1_true_panobinostat"]["prompt"]
        idx_src = sample_prompt.index("\n\nSource:")
        preamble_prefix = sample_prompt[: sample_prompt.index("\n\nDrug name:")]
        tahoe_tail = sample_prompt[idx_src:]

        def make_tahoe_prompt(name_str: str, smiles_str: str, conc_um: float = 0.5) -> str:
            return f"{preamble_prefix}\n\nDrug name: {name_str}\nDrug SMILES: {smiles_str}\nConcentration: {conc_um} uM{tahoe_tail}"

        pair_start = int(os.environ.get("CG_PAIR_START", "0"))
        pair_end = int(os.environ.get("CG_PAIR_END", str(len(PATCH_PAIRS))))
        pair_cache: dict[str, Any] = results.setdefault("exp6a_pairs", {})

        for pi, (drug_a, drug_b) in enumerate(PATCH_PAIRS):
            if pi < pair_start or pi >= pair_end:
                continue
            pair_key = f"{drug_a} vs {drug_b}"
            if pair_key in pair_cache:
                print(f"  [6A {pi+1:2d}/{len(PATCH_PAIRS)}] {pair_key} (cached)", flush=True)
                continue

            id_a, id_b = disp_to_id[drug_a], disp_to_id[drug_b]
            ga_raw = bf16_by_id.get(f"e1c_greedy_true_{id_a}", bf16_by_id[f"e1_true_{id_a}"])["raw_output"]
            gb_raw = bf16_by_id.get(f"e1c_greedy_true_{id_b}", bf16_by_id[f"e1_true_{id_b}"])["raw_output"]
            ga_list = parse_top_up_genes(ga_raw, sym_to_id, k=15)
            gb_list = parse_top_up_genes(gb_raw, sym_to_id, k=15)
            set_b = set(gb_list[:10])
            set_a = set(ga_list[:10])
            top5_a = [g for g in ga_list if g not in set_b][:5]
            top5_b = [g for g in gb_list if g not in set_a][:5]
            ids_a = torch.tensor([sym_to_id[g] for g in top5_a], dtype=torch.long)
            ids_b = torch.tensor([sym_to_id[g] for g in top5_b], dtype=torch.long)

            def logit_diff(logits_1d: torch.Tensor) -> float:
                return float(logits_1d[ids_a].mean().item() - logits_1d[ids_b].mean().item())

            p_clean = make_tahoe_prompt(drug_a, disp_to_smiles[drug_a])
            p_corr = make_tahoe_prompt(drug_a, disp_to_smiles[drug_b])
            p_swap = make_tahoe_prompt(drug_b, disp_to_smiles[drug_a])

            ids_clean, spans_clean = locate_prompt_spans(p_clean, tok)
            ids_corr, spans_corr = locate_prompt_spans(p_corr, tok)
            ids_swap, spans_swap = locate_prompt_spans(p_swap, tok)

            clean_out = forward_with_last_attn_and_states(model, ids_clean, collect_resid_layers=True, collect_attn_out=True)
            corr_out = forward_with_last_attn_and_states(model, ids_corr)
            swap_out = forward_with_last_attn_and_states(model, ids_swap)

            ld_clean = logit_diff(clean_out["logits"])
            ld_corr = logit_diff(corr_out["logits"])
            ld_swap = logit_diff(swap_out["logits"])
            denom = max(abs(ld_clean - ld_corr), 1e-4)

            # Scan 1: Single-layer self_attn output denoising patch at Target:+ (all 42 layers)
            attn_vec = np.zeros(42, dtype=np.float64)
            ids_corr_gpu = ids_corr.to("cuda")
            for l_idx in range(42):
                c_ao = clean_out["attn_out_last"][l_idx]

                def _patch_ao(module, inp, out, vec=c_ao):
                    if isinstance(out, tuple):
                        t0_o = out[0].clone()
                        t0_o[:, -1, :] = vec
                        return (t0_o,) + out[1:]
                    t0_o = out.clone()
                    t0_o[:, -1, :] = vec
                    return t0_o

                h = model.model.layers[l_idx].self_attn.register_forward_hook(_patch_ao)
                try:
                    with torch.no_grad():
                        lg = model(input_ids=ids_corr_gpu, use_cache=False, logits_to_keep=1).logits[0, -1, :].float().cpu()
                finally:
                    h.remove()
                attn_vec[l_idx] = (logit_diff(lg) - ld_corr) / denom

            # Scan 2: Cumulative residual-stream denoising patch at Target:+ (all 42 layers)
            resid_vec = np.zeros(42, dtype=np.float64)
            for l_idx in range(42):
                c_rs = clean_out["resid_last"][l_idx]

                def _patch_rs(module, inp, out, vec=c_rs):
                    if isinstance(out, tuple):
                        t0_o = out[0].clone()
                        t0_o[:, -1, :] = vec
                        return (t0_o,) + out[1:]
                    t0_o = out.clone()
                    t0_o[:, -1, :] = vec
                    return t0_o

                h = model.model.layers[l_idx].register_forward_hook(_patch_rs)
                try:
                    with torch.no_grad():
                        lg = model(input_ids=ids_corr_gpu, use_cache=False, logits_to_keep=1).logits[0, -1, :].float().cpu()
                finally:
                    h.remove()
                resid_vec[l_idx] = (logit_diff(lg) - ld_corr) / denom

            # Scan 3: Causal Global-Layer Attention-Span Knockouts
            lg_ko_smiles = forward_with_span_knockout(model, ids_clean, GLOBAL_LAYERS, spans_clean["drug_smiles"])
            lg_ko_smiles_down = forward_with_span_knockout(model, ids_clean, GLOBAL_LAYERS, spans_clean["drug_smiles"], block_all_downstream=True)
            lg_ko_name = forward_with_span_knockout(model, ids_clean, GLOBAL_LAYERS, spans_clean["drug_name"])
            lg_ko_early = forward_with_span_knockout(model, ids_clean, EARLY_GLOBAL, spans_clean["drug_smiles"])
            lg_ko_shared = forward_with_span_knockout(model, ids_clean, SHARED_GLOBAL, spans_clean["drug_smiles"])
            lg_ko_swap_smiles = forward_with_span_knockout(model, ids_swap, GLOBAL_LAYERS, spans_swap["drug_smiles"])
            lg_ko_swap_smiles_down = forward_with_span_knockout(model, ids_swap, GLOBAL_LAYERS, spans_swap["drug_smiles"], block_all_downstream=True)

            ko_row = {
                "pair": pair_key,
                "drug_a": drug_a,
                "drug_b": drug_b,
                "top5_a": top5_a,
                "top5_b": top5_b,
                "ld_clean": round(ld_clean, 4),
                "ld_corr": round(ld_corr, 4),
                "ld_swap": round(ld_swap, 4),
                "ko_smiles_all7_ld": round(logit_diff(lg_ko_smiles), 4),
                "ko_smiles_down_all7_ld": round(logit_diff(lg_ko_smiles_down), 4),
                "ko_name_all7_ld": round(logit_diff(lg_ko_name), 4),
                "ko_smiles_early3_ld": round(logit_diff(lg_ko_early), 4),
                "ko_smiles_shared4_ld": round(logit_diff(lg_ko_shared), 4),
                "ko_swap_smiles_all7_ld": round(logit_diff(lg_ko_swap_smiles), 4),
                "ko_swap_smiles_down_ld": round(logit_diff(lg_ko_swap_smiles_down), 4),
                "retain_ko_smiles_all7": round((logit_diff(lg_ko_smiles) - ld_corr) / denom, 4),
                "retain_ko_smiles_down_all7": round((logit_diff(lg_ko_smiles_down) - ld_corr) / denom, 4),
                "retain_ko_name_all7": round((logit_diff(lg_ko_name) - ld_corr) / denom, 4),
                "retain_ko_early3": round((logit_diff(lg_ko_early) - ld_corr) / denom, 4),
                "retain_ko_shared4": round((logit_diff(lg_ko_shared) - ld_corr) / denom, 4),
                "retain_swap_unmasked": round((ld_swap - ld_corr) / denom, 4),
                "retain_swap_ko_smiles": round((logit_diff(lg_ko_swap_smiles) - ld_corr) / denom, 4),
                "retain_swap_ko_smiles_down": round((logit_diff(lg_ko_swap_smiles_down) - ld_corr) / denom, 4),
            }
            pair_cache[pair_key] = {
                "attn_patch_42": [round(float(x), 5) for x in attn_vec],
                "resid_patch_42": [round(float(x), 5) for x in resid_vec],
                "ko_row": ko_row,
                "pair_summary": {
                    "pair": pair_key,
                    "ld_clean": round(ld_clean, 3),
                    "ld_corr": round(ld_corr, 3),
                    "attn_patch_global": {str(g): round(float(attn_vec[g]), 4) for g in GLOBAL_LAYERS},
                },
            }
            OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(
                f"  [6A {pi+1:2d}/{len(PATCH_PAIRS)}] {drug_a:14s} vs {drug_b:14s} | LD clean={ld_clean:+.2f} corr={ld_corr:+.2f} "
                f"| KO_SM={ko_row['retain_ko_smiles_all7']:+.2f} (dn={ko_row['retain_ko_smiles_down_all7']:+.2f}) "
                f"KO_Name={ko_row['retain_ko_name_all7']:+.2f} | Early3={ko_row['retain_ko_early3']:+.2f} "
                f"Shared4={ko_row['retain_ko_shared4']:+.2f} | SwapKO={ko_row['retain_swap_ko_smiles']:+.2f}",
                flush=True,
            )

        ordered_keys = [f"{a} vs {b}" for a, b in PATCH_PAIRS if f"{a} vs {b}" in pair_cache]
        if ordered_keys:
            attn_patch_matrix = np.array([pair_cache[k]["attn_patch_42"] for k in ordered_keys], dtype=np.float64)
            resid_patch_matrix = np.array([pair_cache[k]["resid_patch_42"] for k in ordered_keys], dtype=np.float64)
            knockout_rows = [pair_cache[k]["ko_row"] for k in ordered_keys]
            pair_summaries = [pair_cache[k]["pair_summary"] for k in ordered_keys]
            global_mask = np.isin(np.arange(42), GLOBAL_LAYERS)
            local_mask = ~global_mask
            attn_mean_by_layer = attn_patch_matrix.mean(axis=0)
            resid_mean_by_layer = resid_patch_matrix.mean(axis=0)
            ddof = 1 if len(ordered_keys) > 1 else 0
            results["exp6a_causal_patching"] = {
                "n_pairs": len(ordered_keys),
                "attn_patch_mean_42": [round(float(x), 5) for x in attn_mean_by_layer],
                "attn_patch_sem_42": [round(float(x), 5) for x in attn_patch_matrix.std(axis=0, ddof=ddof) / np.sqrt(len(ordered_keys))],
                "resid_patch_mean_42": [round(float(x), 5) for x in resid_mean_by_layer],
                "resid_patch_sem_42": [round(float(x), 5) for x in resid_patch_matrix.std(axis=0, ddof=ddof) / np.sqrt(len(ordered_keys))],
                "global_layers_mean_attn_recovery": round(float(attn_mean_by_layer[global_mask].mean()), 5),
                "local_layers_mean_attn_recovery": round(float(attn_mean_by_layer[local_mask].mean()), 5),
                "global_layers_max_attn_recovery": round(float(attn_mean_by_layer[global_mask].max()), 5),
                "local_layers_max_attn_recovery": round(float(attn_mean_by_layer[local_mask].max()), 5),
                "knockout_summary": {
                    "median_retain_ko_smiles_all7": round(float(np.median([r["retain_ko_smiles_all7"] for r in knockout_rows])), 4),
                    "median_retain_ko_smiles_down_all7": round(float(np.median([r["retain_ko_smiles_down_all7"] for r in knockout_rows])), 4),
                    "median_retain_ko_name_all7": round(float(np.median([r["retain_ko_name_all7"] for r in knockout_rows])), 4),
                    "median_retain_ko_early3": round(float(np.median([r["retain_ko_early3"] for r in knockout_rows])), 4),
                    "median_retain_ko_shared4": round(float(np.median([r["retain_ko_shared4"] for r in knockout_rows])), 4),
                    "median_retain_swap_unmasked": round(float(np.median([r["retain_swap_unmasked"] for r in knockout_rows])), 4),
                    "median_retain_swap_ko_smiles": round(float(np.median([r["retain_swap_ko_smiles"] for r in knockout_rows])), 4),
                    "median_retain_swap_ko_smiles_down": round(float(np.median([r["retain_swap_ko_smiles_down"] for r in knockout_rows])), 4),
                },
                "knockout_rows": knockout_rows,
                "pair_summaries": pair_summaries,
            }
            OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"[Exp 6A] {len(ordered_keys)}/{len(PATCH_PAIRS)} pairs in {time.perf_counter()-t0:.1f}s! Summary: {results['exp6a_causal_patching']['knockout_summary']}", flush=True)
    # EXP 6C: Layer-by-Layer Stereochemistry Autopsy (@ <-> @@ vs Achiral C, 9 pairs)
    # =========================================================================
    if stage in ("all", "fast"):
        t0 = time.perf_counter()
        chiral_rows = []
        for ep in manifest["enantiomer_pairs"]:
            pid = ep["pair_id"]
            p_en = runs_by_id[f"e2_blind_greedy_enant_{pid}"]["prompt"]
            p_an = runs_by_id[f"e2_blind_greedy_antipode_{pid}"]["prompt"]
            p_ra = runs_by_id[f"e2_blind_greedy_rac_{pid}"]["prompt"]

            ids_en, sp_en = locate_prompt_spans(p_en, tok)
            ids_an, sp_an = locate_prompt_spans(p_an, tok)
            ids_ra, sp_ra = locate_prompt_spans(p_ra, tok)

            sm_end_en = sp_en["drug_smiles_val"][1] - 1
            sm_end_an = sp_an["drug_smiles_val"][1] - 1
            sm_end_ra = sp_ra["drug_smiles_val"][1] - 1

            out_en = forward_with_last_attn_and_states(model, ids_en, collect_resid_layers=True, attn_pos_indices=[sm_end_en])
            out_an = forward_with_last_attn_and_states(model, ids_an, collect_resid_layers=True, attn_pos_indices=[sm_end_an])
            out_ra = forward_with_last_attn_and_states(model, ids_ra, collect_resid_layers=True, attn_pos_indices=[sm_end_ra])

            dist_target_antipode = []
            dist_target_rac = []
            dist_smiles_antipode = []
            dist_smiles_rac = []
            for l_idx in range(42):
                he = out_en["resid_last"][l_idx][0].float().cpu().numpy()
                ha = out_an["resid_last"][l_idx][0].float().cpu().numpy()
                hr = out_ra["resid_last"][l_idx][0].float().cpu().numpy()
                dist_target_antipode.append(round(1.0 - cos_np(he, ha), 6))
                dist_target_rac.append(round(1.0 - cos_np(he, hr), 6))

                if l_idx in out_en["extra_pos_resid"][sm_end_en] and l_idx in out_an["extra_pos_resid"][sm_end_an] and l_idx in out_ra["extra_pos_resid"][sm_end_ra]:
                    se = out_en["extra_pos_resid"][sm_end_en][l_idx]
                    sa = out_an["extra_pos_resid"][sm_end_an][l_idx]
                    sr = out_ra["extra_pos_resid"][sm_end_ra][l_idx]
                    dist_smiles_antipode.append(round(1.0 - cos_np(se, sa), 6))
                    dist_smiles_rac.append(round(1.0 - cos_np(se, sr), 6))

            lg_en_g = out_en["logits"][gene_vocab_t]
            lg_an_g = out_an["logits"][gene_vocab_t]
            lg_ra_g = out_ra["logits"][gene_vocab_t]
            chiral_rows.append({
                "pair_id": pid,
                "pair_label": f"{ep['racemate_name']} / {ep['enantiomer_name']}",
                "smiles_tok_len_enant": sp_en["drug_smiles_val"][1] - sp_en["drug_smiles_val"][0],
                "smiles_tok_len_antipode": sp_an["drug_smiles_val"][1] - sp_an["drug_smiles_val"][0],
                "smiles_tok_len_rac": sp_ra["drug_smiles_val"][1] - sp_ra["drug_smiles_val"][0],
                "logit_jsd_antipode": round(js_divergence(lg_en_g, lg_an_g), 6),
                "logit_jsd_rac": round(js_divergence(lg_en_g, lg_ra_g), 6),
                "dist_target_antipode_42": dist_target_antipode,
                "dist_target_rac_42": dist_target_rac,
                "dist_smiles_antipode_pre_kv": dist_smiles_antipode,
                "dist_smiles_rac_pre_kv": dist_smiles_rac,
            })
            print(
                f"  [6C] {ep['racemate_name']:16s} | tok_len(rac/en/an)={chiral_rows[-1]['smiles_tok_len_rac']}/{chiral_rows[-1]['smiles_tok_len_enant']}/{chiral_rows[-1]['smiles_tok_len_antipode']} "
                f"| JSD(@ vs @@)={chiral_rows[-1]['logit_jsd_antipode']:.5f} | JSD(rac vs @)={chiral_rows[-1]['logit_jsd_rac']:.5f} "
                f"| L41 cos_dist(@ vs @@)={dist_target_antipode[-1]:.5f}",
                flush=True,
            )
        results["exp6c_chirality_layers"] = chiral_rows
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[Exp 6C] Chirality 42-layer autopsy done in {time.perf_counter()-t0:.1f}s!", flush=True)

        # =========================================================================
        # EXP 6D: Layer-by-Layer Concentration Linear Probe (LODO CV R^2) & Stage-1 Logit Shift
        # =========================================================================
        t0 = time.perf_counter()
        dose_drugs = [(d, "potent") for d in manifest["dose_drugs"]["potent"]] + [(d, "benign") for d in manifest["dose_drugs"]["benign"]]
        doses = manifest["dose_drugs"]["doses_um"]
        H_target = np.zeros((len(dose_drugs) * len(doses), 42, 2560), dtype=np.float32)
        H_conc = np.zeros((len(dose_drugs) * len(doses), 24, 2560), dtype=np.float32)
        y_log_dose = np.zeros(len(dose_drugs) * len(doses), dtype=np.float64)
        drug_groups = []
        dose_logits: dict[tuple[str, float], torch.Tensor] = {}

        row_i = 0
        for dname, tier in dose_drugs:
            did = _slug(dname)
            for conc in doses:
                c_tag = str(conc).replace(".", "p")
                cand_rids = [f"e3_dose_{did}_{c_tag}um", f"e1_true_{did}", f"e2_named_rac_en02_{did}"]
                rid = next((r for r in cand_rids if r in runs_by_id), None)
                assert rid is not None, f"Missing run_id for {dname} {conc}: tried {cand_rids}"
                p = runs_by_id[rid]["prompt"]
                ids, sp = locate_prompt_spans(p, tok)
                c_end = sp["concentration_val"][1] - 1
                out = forward_with_last_attn_and_states(model, ids, collect_resid_layers=True, attn_pos_indices=[c_end])
                for l_idx in range(42):
                    H_target[row_i, l_idx] = out["resid_last"][l_idx][0].float().cpu().numpy()
                for l_idx in range(24):
                    if l_idx in out["extra_pos_resid"][c_end]:
                        H_conc[row_i, l_idx] = out["extra_pos_resid"][c_end][l_idx]
                y_log_dose[row_i] = np.log10(conc)
                drug_groups.append(dname)
                dose_logits[(dname, conc)] = out["logits"][gene_vocab_t]
                row_i += 1

        # Strict Leave-One-Drug-Out CV Ridge probe across all 42 layers at Target:+ and 0..23 at Concentration token
        uniq_drugs = [d for d, _ in dose_drugs]
        groups_arr = np.array(drug_groups)
        lodo_r2_target = []
        lodo_r2_conc = []
        for l_idx in range(42):
            H_mat = H_target[:, l_idx, :]
            preds = np.zeros_like(y_log_dose)
            for held in uniq_drugs:
                tr = groups_arr != held
                te = groups_arr == held
                sc = StandardScaler()
                Xtr = sc.fit_transform(H_mat[tr])
                Xte = sc.transform(H_mat[te])
                reg = Ridge(alpha=100.0)
                reg.fit(Xtr, y_log_dose[tr])
                preds[te] = reg.predict(Xte)
            ss_res = float(np.sum((y_log_dose - preds) ** 2))
            ss_tot = float(np.sum((y_log_dose - y_log_dose.mean()) ** 2))
            lodo_r2_target.append(round(1.0 - ss_res / ss_tot, 4))
        for l_idx in range(24):
            H_mat = H_conc[:, l_idx, :]
            preds = np.zeros_like(y_log_dose)
            for held in uniq_drugs:
                tr = groups_arr != held
                te = groups_arr == held
                sc = StandardScaler()
                Xtr = sc.fit_transform(H_mat[tr])
                Xte = sc.transform(H_mat[te])
                reg = Ridge(alpha=100.0)
                reg.fit(Xtr, y_log_dose[tr])
                preds[te] = reg.predict(Xte)
            ss_res = float(np.sum((y_log_dose - preds) ** 2))
            ss_tot = float(np.sum((y_log_dose - y_log_dose.mean()) ** 2))
            lodo_r2_conc.append(round(1.0 - ss_res / ss_tot, 4))

        # Stage-1 19,881-gene logit shift between 0.005 uM and 5.0 uM (potent vs benign)
        stage1_dose_rows = []
        for dname, tier in dose_drugs:
            lg_lo = dose_logits[(dname, 0.005)]
            lg_hi = dose_logits[(dname, 5.0)]
            jsd = js_divergence(lg_lo, lg_hi)
            l2_shift = float(torch.norm(lg_hi - lg_lo).item())
            top20_lo = set(torch.topk(lg_lo, 20).indices.tolist())
            top20_hi = set(torch.topk(lg_hi, 20).indices.tolist())
            jacc20 = len(top20_lo & top20_hi) / max(len(top20_lo | top20_hi), 1)
            stage1_dose_rows.append({
                "drug": dname,
                "tier": tier,
                "stage1_jsd_5uM_vs_0p005uM": round(jsd, 5),
                "stage1_logit_l2_shift": round(l2_shift, 3),
                "stage1_top20_jaccard": round(jacc20, 4),
            })

        results["exp6d_dose_probing"] = {
            "n_drugs": len(dose_drugs),
            "n_samples": len(y_log_dose),
            "lodo_ridge_r2_target_42": lodo_r2_target,
            "lodo_ridge_r2_conc_tok_42": lodo_r2_conc,
            "max_r2_target": max(lodo_r2_target),
            "max_r2_target_layer": int(np.argmax(lodo_r2_target)),
            "max_r2_conc_tok": max(lodo_r2_conc),
            "stage1_dose_rows": stage1_dose_rows,
        }
        print(
            f"[Exp 6D] Dose LODO Probe done in {time.perf_counter()-t0:.1f}s! "
            f"Max Target:+ R^2={max(lodo_r2_target):.3f} (L{int(np.argmax(lodo_r2_target))}) | "
            f"L0..L4 Target R^2={lodo_r2_target[:5]} | Global layers R^2={[lodo_r2_target[g] for g in GLOBAL_LAYERS]}",
            flush=True,
        )

        # =========================================================================
        # EXP 6E: Causal Autopsy of CD3+ T-Cell +IGKC Hallucination (Source: Ablation)
        # =========================================================================
        t0 = time.perf_counter()
        bcell_ambient = {
            "IGKC", "IGHG1", "IGHG2", "IGHG3", "IGHG4", "IGHA1", "IGHA2", "IGHM",
            "IGLC1", "IGLC2", "IGLC3", "JCHAIN", "CD79A", "CD79B", "MS4A1",
            "HLA-DRA", "HLA-DRB1", "HLA-DPB1", "HLA-DPA1", "HLA-DQA1", "HLA-DQB1",
            "CD74", "LYZ", "S100A8", "S100A9", "CST3", "FCN1",
        }
        igkc_tid = sym_to_id["IGKC"]
        cxcl10_tid = sym_to_id["CXCL10"]
        rpl41_tid = sym_to_id["RPL41"]
        eot_id = tok.convert_tokens_to_ids("<turn|>")

        tcell_ifng_prompt = runs_by_id["e4_pbmc_cd3_t_cell_ifng"]["prompt"]
        m_src_t = re.search(r"Source: ([^\n]+)", tcell_ifng_prompt)
        src_genes_t = m_src_t.group(1).split() if m_src_t else []
        ambient_found_in_tcell = [
            {"gene": g, "source_rank": i + 1}
            for i, g in enumerate(src_genes_t)
            if g.upper() in bcell_ambient
        ]

        pbmc_autopsy_rows = []
        for cy in ["ifng", "il2", "il4", "tnf"]:
            p_t_orig = runs_by_id[f"e4_pbmc_cd3_t_cell_{cy}"]["prompt"]
            p_m_orig = runs_by_id[f"e4_pbmc_cd14_monocyte_{cy}"]["prompt"]

            # Create surgically cleaned CD3+ T-cell prompt removing all ambient B-cell/myeloid genes from Source: & Mean Global:
            def strip_ambient(prompt_str: str) -> str:
                def _clean_line(m):
                    prefix, body = m.group(1), m.group(2)
                    kept = [g for g in body.split() if g.upper() not in bcell_ambient]
                    return f"{prefix}{ ' '.join(kept) }"
                out_s = re.sub(r"(Source: )([^\n]+)", _clean_line, prompt_str)
                out_s = re.sub(r"(Mean Global prediction: )([^\n]+)", _clean_line, out_s)
                return out_s

            p_t_clean = strip_ambient(p_t_orig)

            for cond_name, p_use in [("cd3_t_orig", p_t_orig), ("cd3_t_ambient_stripped", p_t_clean), ("cd14_mono_orig", p_m_orig)]:
                ids_p, _ = locate_prompt_spans(p_use, tok)
                out_p = forward_with_last_attn_and_states(model, ids_p)
                lg_g = out_p["logits"]
                probs_g = torch.softmax(lg_g[gene_vocab_t], dim=-1)
                igkc_rank = int((lg_g[gene_vocab_t] > lg_g[igkc_tid]).sum().item()) + 1
                cxcl10_rank = int((lg_g[gene_vocab_t] > lg_g[cxcl10_tid]).sum().item()) + 1
                rpl41_rank = int((lg_g[gene_vocab_t] > lg_g[rpl41_tid]).sum().item()) + 1

                # Also generate top 30 greedy tokens (fast ~1.5s on L4!) to see exact top-5 DEGs
                inp_gen = tok(f"<bos><|turn>user\n{p_use}<turn|>\n<|turn>model\n", return_tensors="pt", add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    gen_ids = model.generate(
                        **inp_gen, max_new_tokens=40, do_sample=False,
                        pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, eot_id],
                    )
                gen_txt = tok.decode(gen_ids[0, inp_gen["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                pbmc_autopsy_rows.append({
                    "cytokine": cy.upper(),
                    "condition": cond_name,
                    "igkc_logit": round(float(lg_g[igkc_tid].item()), 3),
                    "igkc_rank_of_19881": igkc_rank,
                    "cxcl10_logit": round(float(lg_g[cxcl10_tid].item()), 3),
                    "cxcl10_rank_of_19881": cxcl10_rank,
                    "rpl41_rank_of_19881": rpl41_rank,
                    "greedy_top_degs": " ".join(gen_txt.split()[:12]),
                })
                print(f"  [6E] {cy.upper():4s} | {cond_name:22s} | IGKC rank={igkc_rank:5d} | CXCL10 rank={cxcl10_rank:5d} | {pbmc_autopsy_rows[-1]['greedy_top_degs'][:65]}", flush=True)

        results["exp6e_tcell_igkc_autopsy"] = {
            "ambient_genes_in_tcell_source": ambient_found_in_tcell,
            "rows": pbmc_autopsy_rows,
        }
    results["total_wall_s"] = round(time.perf_counter() - t_start, 1)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved ALL Exp 6A-6E white-box 42-layer mech-interp results -> {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB) in {results['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
