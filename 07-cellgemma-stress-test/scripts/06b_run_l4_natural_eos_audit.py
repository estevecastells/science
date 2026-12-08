#!/usr/bin/env python3
"""Step 06b (v2.0) — Untruncated Natural-<eos> (max_new_tokens=2048) Stage-2 Calibration Audit
on NVIDIA L4 GPU in Native Unquantized BF16 (n=22 targeted controls).

Directly tests the two causal hypotheses uncovered during our Stage-2 BatchNorm1d audit:
  1. Does allowing CellGemma Stage-1 to generate to natural `<eos>` (up to 2,048 tokens =
     ~1,024 DEGs) eliminate the Stage-2 BatchNorm1d sign-inversion artifact on `k562` & `norman`?
  2. Does natural `<eos>` sequence length (N_up, N_down) encode true 4-decade dose-response
     amplitude scaling on Tahoe-100M (0.005 vs 5.0 uM) and SciPlex 3 (0.01 vs 10.0 uM), OR
     does Stage-1 emit flat/uncalibrated sequence lengths even without token truncation?
"""

from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

MODEL_ID = "google/cellgemma-e4b"
V1_MANIFEST = Path("/content/experiment_manifest.json.gz")
V2_MANIFEST = Path("/content/wetlab_manifest.json.gz")
OUT_JSONL = Path("/content/natural_eos_bf16_results.jsonl")
MAX_NEW_TOKENS = int(os.environ.get("CG_EOS_MAX_TOK", "2048"))
BATCH_SIZE = int(os.environ.get("CG_EOS_BS", "4"))

TARGET_V1_IDS = [
    "e3_dose_panobinostat_0p005um", "e3_dose_panobinostat_5p0um",
    "e3_dose_bortezomib_0p005um", "e3_dose_bortezomib_5p0um",
    "e3_dose_trametinib_0p005um", "e3_dose_trametinib_5p0um",
    "e3_dose_cetirizine_0p005um", "e3_dose_cetirizine_5p0um",
]
TARGET_V2_IDS = [
    "e9_sp_panobinostat_0p01um", "e9_sp_panobinostat_10p0um",
    "e9_sp_belinostat_0p01um", "e9_sp_belinostat_10p0um",
    "e9_sp_quercetin_0p01um", "e9_sp_quercetin_10p0um",
    "e7a_adamson_kd_hspa5", "e7a_adamson_kd_eif2s1",
    "e7a_adamson_kd_eif2b4", "e7a_adamson_kd_hyou1",
    "e8a_nm_single_cebpa", "e8a_nm_single_klf1",
    "e8a_nm_global_cebpa__klf1", "e8a_nm_additive_cebpa__klf1",
]


def get_model_and_tok():
    g = globals()
    if "model" in g and "tok" in g and g["model"] is not None:
        return g["model"], g["tok"]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _tok = AutoTokenizer.from_pretrained(MODEL_ID)
    _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": 0}).eval()
    return _model, _tok


def wrap_prompt(prompt: str) -> str:
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def main() -> None:
    model, tok = get_model_and_tok()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eot_id = tok.convert_tokens_to_ids("<turn|>")
    eos_ids = [i for i in {tok.eos_token_id, eot_id} if i is not None]

    with gzip.open(V1_MANIFEST, "rt", encoding="utf-8") as fh:
        v1_runs = {r["run_id"]: r for r in json.load(fh)["runs"]}
    with gzip.open(V2_MANIFEST, "rt", encoding="utf-8") as fh:
        v2_runs = {r["run_id"]: r for r in json.load(fh)["runs"]}

    selected: list[dict[str, Any]] = []
    for rid in TARGET_V1_IDS:
        r = v1_runs[rid]
        selected.append({"run_id": rid, "suite": "v1_tahoe_dose", "decoder": "tahoe", "prompt": r["prompt"]})
    for rid in TARGET_V2_IDS:
        r = v2_runs[rid]
        selected.append({"run_id": rid, "suite": r["experiment"], "decoder": r["decoder"], "prompt": r["prompt"]})

    done = set()
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["run_id"])
    pending = [r for r in selected if r["run_id"] not in done]
    pending.sort(key=lambda r: len(r["prompt"]))
    print(f"[natural-eos] Total={len(selected)} | Done={len(done)} | Running={len(pending)} | max_tok={MAX_NEW_TOKENS} | bs={BATCH_SIZE}", flush=True)
    if not pending:
        return

    t_all = time.perf_counter()
    with OUT_JSONL.open("a", encoding="utf-8") as fh:
        i = 0
        cur_bs = BATCH_SIZE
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
                    print(f"  [oom-backoff] bs -> {cur_bs}", flush=True)
                    continue
                raise
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            for b_idx, r in enumerate(batch):
                new_toks = out_ids[b_idx, in_len:]
                # Strip trailing pad/eos tokens to measure exact natural generation length
                tok_list = new_toks.tolist()
                eos_set = set(eos_ids) | {tok.pad_token_id}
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
                print(
                    f"  [eos] {r['run_id']:34s} | toks={len(trimmed):4d} (eos={str(hit_eos):5s}) | +up={n_up:4d} -dn={n_dn:4d}",
                    flush=True,
                )
            fh.flush()
            os.fsync(fh.fileno())
            i += len(batch)

    print(f"[DONE] Natural-EOS audit finished in {time.perf_counter()-t_all:.1f}s -> {OUT_JSONL}", flush=True)


if __name__ == "__main__":
    main()
