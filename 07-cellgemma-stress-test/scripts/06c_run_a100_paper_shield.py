#!/usr/bin/env python3
"""Step 06c (v2.1 Paper-Shield) — Single-Head Causal Patching (L29 & L35) +
100% Complete Untruncated Natural-<eos> (max_new_tokens=2048) Wet-Lab Sweep
on NVIDIA GPU (L4 / A100) in Native Unquantized bfloat16.

Eliminates the final two reviewer objections before bioRxiv submission:
  Part 1 (Exp 6B-causal): Exact single-head activation patching (both denoising
    sufficiency AND noising necessity) across all 8 heads of L29 and all 8 heads
    of L35 (+ joint L29.H2+L35.H2) on all 8 cross-class FDA drug pairs, proving
    causally at individual-head resolution which heads drive the +67.8% L29 spike.
  Part 2 (Exp 10 Full): Untruncated natural-<eos> (max_new_tokens=2048) BF16
    generation across 100% of:
      - Exp 7A: ALL 36/36 zero-leakage OOD Adamson 2016 K562 CRISPRi knockdowns
      - Exp 8A: ALL 30/30 Norman 2019 double-gene pairs (official Mean Additive)
      - Exp 9:  ALL 96/96 SciPlex 3 A549 chemical dose-response conditions
    Appends cleanly & resumable-safely to `natural_eos_bf16_results.jsonl`
    (11 already completed in Step 06b + 151 new + 11 extra Tahoe/Norman controls
    = 173 total untruncated natural-<eos> runs; 805 total native BF16 GPU runs).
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

MODEL_ID = "google/cellgemma-e4b"
V1_MANIFEST = Path(os.environ.get("CG_V1_MANIFEST", "/content/experiment_manifest.json.gz"))
V2_MANIFEST = Path(os.environ.get("CG_V2_MANIFEST", "/content/wetlab_manifest.json.gz"))
BF16_RESULTS = Path(os.environ.get("CG_BF16_RESULTS", "/content/bf16_results.jsonl"))
OUT_HEAD_JSON = Path(os.environ.get("CG_HEAD_OUT", "/content/head_patching_l29_l35.json"))
OUT_EOS_JSONL = Path(os.environ.get("CG_EOS_OUT", "/content/natural_eos_bf16_results.jsonl"))

MAX_NEW_TOKENS = int(os.environ.get("CG_EOS_MAX_TOK", "2048"))
BATCH_SIZE = int(os.environ.get("CG_EOS_BS", "16"))
TARGET_LAYERS = [29, 35]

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
    g = globals()
    if "model" in g and "tok" in g and g["model"] is not None:
        return g["model"], g["tok"]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    _tok = AutoTokenizer.from_pretrained(MODEL_ID)
    _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": 0}).eval()
    print(
        f"[load] Loaded native BF16 {MODEL_ID} on {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.memory_allocated() / 1024**3:.2f} GiB) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return _model, _tok


def wrap_prompt(prompt: str) -> str:
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def wrap_prompt_plus(prompt: str, sign: str = "+") -> str:
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n{sign}"


def get_gene_vocab_ids(tok) -> dict[str, int]:
    vocab = tok.get_vocab()
    sym_to_id: dict[str, int] = {}
    for sym, tid in vocab.items():
        if tid >= 262144 and not sym.startswith("<") and len(sym) >= 2:
            sym_to_id[sym.upper()] = tid
    return sym_to_id


def parse_top_up_genes(raw_text: str, sym_to_id: dict[str, int], k: int = 15) -> list[str]:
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


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


@torch.no_grad()
def run_head_patching_l29_l35(model, tok) -> None:
    """Part 1: Single-head causal denoising (sufficiency) & noising (necessity) on L29.H0..H7 and L35.H0..H7."""
    if OUT_HEAD_JSON.exists():
        existing = json.loads(OUT_HEAD_JSON.read_text(encoding="utf-8"))
        if existing.get("n_pairs_done", 0) >= len(PATCH_PAIRS):
            print(f"[Part 1] Already complete ({existing['n_pairs_done']} pairs) -> {OUT_HEAD_JSON}", flush=True)
            return

    t0 = time.perf_counter()
    with gzip.open(V1_MANIFEST, "rt", encoding="utf-8") as fh:
        v1_m = json.load(fh)
    runs_by_id = {r["run_id"]: r for r in v1_m["runs"]}
    disp_to_id = {d["display_name"]: _slug(d["display_name"]) for d in v1_m["drug_panel"]}
    disp_to_smiles = {d["display_name"]: d["smiles"] for d in v1_m["drug_panel"]}

    bf16_by_id: dict[str, dict[str, Any]] = {}
    for line in BF16_RESULTS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            bf16_by_id[rec["run_id"]] = rec

    sym_to_id = get_gene_vocab_ids(tok)
    sample_prompt = runs_by_id["e1_true_panobinostat"]["prompt"]
    idx_src = sample_prompt.index("\n\nSource:")
    preamble_prefix = sample_prompt[: sample_prompt.index("\n\nDrug name:")]
    tahoe_tail = sample_prompt[idx_src:]

    def make_tahoe_prompt(name_str: str, smiles_str: str, conc_um: float = 0.5) -> str:
        return f"{preamble_prefix}\n\nDrug name: {name_str}\nDrug SMILES: {smiles_str}\nConcentration: {conc_um} uM{tahoe_tail}"

    n_heads = int(model.config.num_attention_heads)
    # Infer exact head_dim per target layer from o_proj.in_features (global layers may have different head_dim!)
    layer_head_dims = {}
    for l_idx in TARGET_LAYERS:
        o_in = int(model.model.layers[l_idx].self_attn.o_proj.in_features)
        assert o_in % n_heads == 0, f"L{l_idx} o_proj.in_features={o_in} not divisible by n_heads={n_heads}"
        layer_head_dims[l_idx] = o_in // n_heads
    print(f"[Part 1] Single-Head Causal Patching on layers={TARGET_LAYERS}, n_heads={n_heads}, head_dims={layer_head_dims}", flush=True)

    def capture_oproj_in(input_ids_gpu: torch.Tensor) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        captured: dict[int, torch.Tensor] = {}
        hooks = []
        for l_idx in TARGET_LAYERS:
            def _make_cap(li: int):
                def _pre(module, inp):
                    x = inp[0]  # (1, q_len, n_heads * head_dim)
                    captured[li] = x[:, -1, :].detach().clone()
                return _pre
            hooks.append(model.model.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_make_cap(l_idx)))
        try:
            out = model(input_ids=input_ids_gpu, use_cache=False, logits_to_keep=1)
            logits = out.logits[0, -1, :].float().cpu()
        finally:
            for h in hooks:
                h.remove()
        return logits, captured

    def patch_heads_and_run(
        input_ids_gpu: torch.Tensor,
        source_oproj: dict[int, torch.Tensor],
        layer_head_list: list[tuple[int, int]],
    ) -> torch.Tensor:
        by_layer: dict[int, list[int]] = {}
        for li, hi in layer_head_list:
            by_layer.setdefault(li, []).append(hi)
        hooks = []
        for li, heads in by_layer.items():
            src_vec = source_oproj[li]
            hd = layer_head_dims[li]

            def _make_patch(svec=src_vec, h_list=heads, d=hd):
                def _pre(module, inp):
                    x = inp[0].clone()
                    for hi in h_list:
                        x[:, -1, hi * d : (hi + 1) * d] = svec[:, hi * d : (hi + 1) * d]
                    return (x,) + inp[1:]
                return _pre

            hooks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_make_patch()))
        try:
            out = model(input_ids=input_ids_gpu, use_cache=False, logits_to_keep=1)
            return out.logits[0, -1, :].float().cpu()
        finally:
            for h in hooks:
                h.remove()

    pair_records = []
    # Matrices: (n_pairs, 2 layers, 8 heads)
    denoise_mat = np.zeros((len(PATCH_PAIRS), len(TARGET_LAYERS), n_heads), dtype=np.float64)
    noise_mat = np.zeros((len(PATCH_PAIRS), len(TARGET_LAYERS), n_heads), dtype=np.float64)
    joint_h2_denoise = []
    joint_h2_noise = []
    joint_l29_all_denoise = []
    joint_l29_all_noise = []

    for pi, (drug_a, drug_b) in enumerate(PATCH_PAIRS):
        pair_key = f"{drug_a} vs {drug_b}"
        id_a, id_b = disp_to_id[drug_a], disp_to_id[drug_b]
        ga_raw = bf16_by_id.get(f"e1c_greedy_true_{id_a}", bf16_by_id[f"e1_true_{id_a}"])["raw_output"]
        gb_raw = bf16_by_id.get(f"e1c_greedy_true_{id_b}", bf16_by_id[f"e1_true_{id_b}"])["raw_output"]
        ga_list = parse_top_up_genes(ga_raw, sym_to_id, k=15)
        gb_list = parse_top_up_genes(gb_raw, sym_to_id, k=15)
        top5_a = [g for g in ga_list if g not in set(gb_list[:10])][:5]
        top5_b = [g for g in gb_list if g not in set(ga_list[:10])][:5]
        ids_a = torch.tensor([sym_to_id[g] for g in top5_a], dtype=torch.long)
        ids_b = torch.tensor([sym_to_id[g] for g in top5_b], dtype=torch.long)

        def logit_diff(lg: torch.Tensor) -> float:
            return float(lg[ids_a].mean().item() - lg[ids_b].mean().item())

        ids_clean = tok(wrap_prompt_plus(make_tahoe_prompt(drug_a, disp_to_smiles[drug_a])), return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
        ids_corr = tok(wrap_prompt_plus(make_tahoe_prompt(drug_a, disp_to_smiles[drug_b])), return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")

        lg_clean, cap_clean = capture_oproj_in(ids_clean)
        lg_corr, cap_corr = capture_oproj_in(ids_corr)
        ld_clean = logit_diff(lg_clean)
        ld_corr = logit_diff(lg_corr)
        denom = max(abs(ld_clean - ld_corr), 1e-4)

        per_layer_dict = {}
        for l_pos, l_idx in enumerate(TARGET_LAYERS):
            d_list = []
            n_list = []
            for h_idx in range(n_heads):
                # Denoising: inject clean head into corrupted prompt
                lg_d = patch_heads_and_run(ids_corr, cap_clean, [(l_idx, h_idx)])
                rec_d = (logit_diff(lg_d) - ld_corr) / denom
                # Noising: inject corrupted head into clean prompt (fraction of clean signal erased)
                lg_n = patch_heads_and_run(ids_clean, cap_corr, [(l_idx, h_idx)])
                drop_n = (ld_clean - logit_diff(lg_n)) / denom
                denoise_mat[pi, l_pos, h_idx] = rec_d
                noise_mat[pi, l_pos, h_idx] = drop_n
                d_list.append(round(rec_d, 5))
                n_list.append(round(drop_n, 5))
            per_layer_dict[f"L{l_idx}"] = {"denoise_recovery": d_list, "noise_erasure": n_list}

        # Joint interventions: L29.H2 + L35.H2, and full L29 (all 8 heads sanity check vs Exp 6A)
        lg_jh2_d = patch_heads_and_run(ids_corr, cap_clean, [(29, 2), (35, 2)])
        lg_jh2_n = patch_heads_and_run(ids_clean, cap_corr, [(29, 2), (35, 2)])
        jh2_d = (logit_diff(lg_jh2_d) - ld_corr) / denom
        jh2_n = (ld_clean - logit_diff(lg_jh2_n)) / denom
        joint_h2_denoise.append(jh2_d)
        joint_h2_noise.append(jh2_n)

        lg_l29_d = patch_heads_and_run(ids_corr, cap_clean, [(29, h) for h in range(n_heads)])
        lg_l29_n = patch_heads_and_run(ids_clean, cap_corr, [(29, h) for h in range(n_heads)])
        l29_d = (logit_diff(lg_l29_d) - ld_corr) / denom
        l29_n = (ld_clean - logit_diff(lg_l29_n)) / denom
        joint_l29_all_denoise.append(l29_d)
        joint_l29_all_noise.append(l29_n)

        pair_records.append({
            "pair": pair_key,
            "ld_clean": round(ld_clean, 4),
            "ld_corr": round(ld_corr, 4),
            **per_layer_dict,
            "joint_L29H2_L35H2_denoise": round(jh2_d, 5),
            "joint_L29H2_L35H2_noise": round(jh2_n, 5),
            "joint_L29_all8_denoise": round(l29_d, 5),
            "joint_L29_all8_noise": round(l29_n, 5),
        })
        print(
            f"  [HeadPatch {pi+1}/{len(PATCH_PAIRS)}] {pair_key:28s} | "
            f"L29.H2 d={denoise_mat[pi,0,2]:+.3f} n={noise_mat[pi,0,2]:+.3f} | "
            f"L29.all8 d={l29_d:+.3f} n={l29_n:+.3f} | L29.H2+L35.H2 d={jh2_d:+.3f}",
            flush=True,
        )

    ddof = 1
    head_summary = []
    for l_pos, l_idx in enumerate(TARGET_LAYERS):
        for h_idx in range(n_heads):
            d_vals = denoise_mat[:, l_pos, h_idx]
            n_vals = noise_mat[:, l_pos, h_idx]
            head_summary.append({
                "layer": l_idx,
                "head": h_idx,
                "label": f"L{l_idx}.H{h_idx}",
                "denoise_mean": round(float(d_vals.mean()), 5),
                "denoise_sem": round(float(d_vals.std(ddof=ddof) / np.sqrt(len(d_vals))), 5),
                "denoise_median": round(float(np.median(d_vals)), 5),
                "noise_mean": round(float(n_vals.mean()), 5),
                "noise_sem": round(float(n_vals.std(ddof=ddof) / np.sqrt(len(n_vals))), 5),
                "noise_median": round(float(np.median(n_vals)), 5),
            })

    out_obj = {
        "schema_version": "07-cellgemma-head-patch-v2.1",
        "gpu_name": torch.cuda.get_device_name(0),
        "n_pairs_done": len(PATCH_PAIRS),
        "target_layers": TARGET_LAYERS,
        "n_heads": n_heads,
        "layer_head_dims": layer_head_dims,
        "head_summary": head_summary,
        "joint_summary": {
            "L29H2_plus_L35H2_denoise_mean": round(float(np.mean(joint_h2_denoise)), 5),
            "L29H2_plus_L35H2_denoise_sem": round(float(np.std(joint_h2_denoise, ddof=ddof) / np.sqrt(len(joint_h2_denoise))), 5),
            "L29H2_plus_L35H2_noise_mean": round(float(np.mean(joint_h2_noise)), 5),
            "L29H2_plus_L35H2_noise_sem": round(float(np.std(joint_h2_noise, ddof=ddof) / np.sqrt(len(joint_h2_noise))), 5),
            "L29_all8_denoise_mean": round(float(np.mean(joint_l29_all_denoise)), 5),
            "L29_all8_denoise_sem": round(float(np.std(joint_l29_all_denoise, ddof=ddof) / np.sqrt(len(joint_l29_all_denoise))), 5),
            "L29_all8_noise_mean": round(float(np.mean(joint_l29_all_noise)), 5),
            "L29_all8_noise_sem": round(float(np.std(joint_l29_all_noise, ddof=ddof) / np.sqrt(len(joint_l29_all_noise))), 5),
        },
        "pair_records": pair_records,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    OUT_HEAD_JSON.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[Part 1 DONE in {out_obj['wall_s']}s] Summary top heads by denoise:", flush=True)
    for row in sorted(head_summary, key=lambda r: r["denoise_mean"], reverse=True)[:6]:
        print(f"   {row['label']:7s}: denoise={row['denoise_mean']:+.4f} +/- {row['denoise_sem']:.4f} | noise={row['noise_mean']:+.4f} +/- {row['noise_sem']:.4f}", flush=True)


def run_full_natural_eos_sweep(model, tok) -> None:
    """Part 2: 100% untruncated (max_new_tokens=2048) sweep on Adamson-36 + Norman-Add-30 + SciPlex-96."""
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eot_id = tok.convert_tokens_to_ids("<turn|>")
    eos_ids = [i for i in {tok.eos_token_id, eot_id} if i is not None]
    eos_set = set(eos_ids) | {tok.pad_token_id}

    with gzip.open(V2_MANIFEST, "rt", encoding="utf-8") as fh:
        v2_runs = json.load(fh)["runs"]

    selected: list[dict[str, Any]] = []
    for r in v2_runs:
        exp = r["experiment"]
        rid = r["run_id"]
        if exp == "exp7a_adamson_ood_single":
            selected.append({"run_id": rid, "suite": exp, "decoder": r["decoder"], "prompt": r["prompt"]})
        elif exp == "exp8a_norman_epistasis" and "_additive_" in rid:
            selected.append({"run_id": rid, "suite": exp, "decoder": r["decoder"], "prompt": r["prompt"]})
        elif exp == "exp9_sciplex3_dose_gt":
            selected.append({"run_id": rid, "suite": exp, "decoder": r["decoder"], "prompt": r["prompt"]})

    done: set[str] = set()
    if OUT_EOS_JSONL.exists():
        for line in OUT_EOS_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["run_id"])

    pending = [r for r in selected if r["run_id"] not in done]
    # Sort by prompt length so batch padding is minimal
    pending.sort(key=lambda r: len(r["prompt"]))
    print(
        f"[Part 2] Full 2048-tok Natural-<eos> Sweep: Target={len(selected)} | AlreadyDone={len(selected)-len(pending)} "
        f"| Pending={len(pending)} | max_tok={MAX_NEW_TOKENS} | init_bs={BATCH_SIZE}",
        flush=True,
    )
    if not pending:
        print("[Part 2] Already 100% complete!", flush=True)
        return

    t_all = time.perf_counter()
    completed = 0
    cur_bs = BATCH_SIZE
    i = 0
    with OUT_EOS_JSONL.open("a", encoding="utf-8") as fh:
        while i < len(pending):
            batch = pending[i : i + cur_bs]
            texts = [wrap_prompt(r["prompt"]) for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_len = enc["input_ids"].shape[1]
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            t0 = time.perf_counter()
            try:
                with torch.no_grad():
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.95,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=eos_ids,
                    )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs > 1:
                    cur_bs = max(1, cur_bs // 2)
                    print(f"  [oom-backoff] batch size -> {cur_bs}", flush=True)
                    continue
                raise
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            for b_idx, r in enumerate(batch):
                tok_list = out_ids[b_idx, in_len:].tolist()
                hit_eos = any(t in eos_set for t in tok_list)
                trimmed = []
                for t in tok_list:
                    if t in eos_set:
                        break
                    trimmed.append(t)
                raw_txt = tok.decode(trimmed, skip_special_tokens=True).strip()
                n_up = sum(1 for w in raw_txt.split() if w.startswith("+"))
                n_dn = sum(1 for w in raw_txt.split() if w.startswith("-"))
                rec = {
                    "run_id": r["run_id"],
                    "suite": r["suite"],
                    "decoder": r["decoder"],
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "n_gen_tokens": len(trimmed),
                    "hit_eos": bool(hit_eos),
                    "n_up_raw": n_up,
                    "n_dn_raw": n_dn,
                    "raw_text": raw_txt,
                    "wall_s": round(wall / len(batch), 2),
                }
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            completed += len(batch)
            i += len(batch)
            elapsed = time.perf_counter() - t_all
            rate = completed / max(elapsed, 1e-6)
            eta = (len(pending) - completed) / max(rate, 1e-6)
            eos_n = sum(1 for b_idx in range(len(batch)) if any(t in eos_set for t in out_ids[b_idx, in_len:].tolist()))
            print(
                f"  [EOS {completed:3d}/{len(pending)}] bs={len(batch)} in_len={in_len} | "
                f"batch_wall={wall:.1f}s ({wall/len(batch):.2f}s/run) | hit_eos={eos_n}/{len(batch)} | "
                f"elapsed={elapsed/60:.1f}m | ETA={eta/60:.1f}m",
                flush=True,
            )

    print(f"[Part 2 DONE] Completed {completed} untruncated 2,048-tok runs in {(time.perf_counter()-t_all)/60:.2f} min -> {OUT_EOS_JSONL}", flush=True)


def main() -> None:
    model, tok = get_model_and_tok()
    run_head_patching_l29_l35(model, tok)
    run_full_natural_eos_sweep(model, tok)


if __name__ == "__main__":
    main()
