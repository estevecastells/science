#!/usr/bin/env python3
"""Step 06 (v2.0) — High-Speed Native Unquantized BF16 L4 GPU Runner for Exp 7, 8, 9
(308 Real Wet-Lab Ground-Truth & Causal CRISPR-KG Perturbation Runs).

Reuses the already-loaded `model` and `tok` in an active Colab L4/A100 kernel (0s startup)
or loads `google/cellgemma-e4b` directly in pure `torch.bfloat16` (14.4 GiB VRAM, zero
quantization, native Ada/Ampere FlashAttention SDPA, `bs=4`, `max_new_tokens=160`).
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
MANIFEST_GZ = Path(os.environ.get("CG_WETLAB_MANIFEST", "/content/wetlab_manifest.json.gz"))
RESULTS_JSONL = Path(os.environ.get("CG_WETLAB_RESULTS", "/content/wetlab_bf16_results.jsonl"))
BATCH_SIZE = int(os.environ.get("CG_BATCH_SIZE", "4"))
MAX_RUNS = int(os.environ.get("CG_MAX_RUNS", "400"))


def get_model_and_tok():
    g = globals()
    if "model" in g and "tok" in g and g["model"] is not None:
        return g["model"], g["tok"]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    _tok = AutoTokenizer.from_pretrained(MODEL_ID)
    _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": 0}).eval()
    print(f"[load] Loaded native BF16 {MODEL_ID} in {time.perf_counter()-t0:.1f}s", flush=True)
    return _model, _tok


def wrap_prompt(prompt: str) -> str:
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def load_done_ids() -> set[str]:
    done: set[str] = set()
    if RESULTS_JSONL.exists():
        for line in RESULTS_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["run_id"])
    return done


def main() -> None:
    model, tok = get_model_and_tok()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eot_id = tok.convert_tokens_to_ids("<turn|>")
    eos_ids = [i for i in {tok.eos_token_id, eot_id} if i is not None]

    with gzip.open(MANIFEST_GZ, "rt", encoding="utf-8") as fh:
        manifest = json.load(fh)
    all_runs = manifest["runs"]
    done = load_done_ids()
    pending = [r for r in all_runs if r["run_id"] not in done][:MAX_RUNS]
    print(f"[wetlab-l4] Total={len(all_runs)} | Done={len(done)} | Running={len(pending)} | bs={BATCH_SIZE}", flush=True)
    if not pending:
        print("[wetlab-l4] ALL RUNS COMPLETE!", flush=True)
        return

    # Group pending by (seed, temperature, max_new_tokens) for exact reproducibility in batches!
    groups: dict[tuple[int, float, int], list[dict[str, Any]]] = {}
    for r in pending:
        key = (int(r["seed"]), float(r["temperature"]), int(r.get("max_new_tokens", 160)))
        groups.setdefault(key, []).append(r)

    t_all = time.perf_counter()
    completed_now = 0
    with RESULTS_JSONL.open("a", encoding="utf-8") as fh:
        for (seed, temp, max_tok), grp in groups.items():
            # Sort by prompt length to minimize left-padding waste!
            grp.sort(key=lambda r: len(r["prompt"]))
            i = 0
            cur_bs = BATCH_SIZE
            while i < len(grp):
                batch = grp[i : i + cur_bs]
                texts = [wrap_prompt(r["prompt"]) for r in batch]
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                in_len = enc["input_ids"].shape[1]
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                t0 = time.perf_counter()
                try:
                    with torch.no_grad():
                        gen_kwargs: dict[str, Any] = {
                            "max_new_tokens": max_tok,
                            "pad_token_id": tok.pad_token_id,
                            "eos_token_id": eos_ids,
                        }
                        if temp <= 0.0:
                            gen_kwargs["do_sample"] = False
                        else:
                            gen_kwargs["do_sample"] = True
                            gen_kwargs["temperature"] = temp
                            gen_kwargs["top_p"] = 0.95
                        out_ids = model.generate(**enc, **gen_kwargs)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bs > 1:
                        cur_bs = max(1, cur_bs // 2)
                        print(f"  [oom-backoff] Reducing batch_size -> {cur_bs}", flush=True)
                        continue
                    raise
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                per_s = wall / len(batch)

                for b_idx, r in enumerate(batch):
                    new_toks = out_ids[b_idx, in_len:]
                    raw_txt = tok.decode(new_toks, skip_special_tokens=True).strip()
                    rec = {
                        "run_id": r["run_id"],
                        "experiment": r["experiment"],
                        "decoder": r["decoder"],
                        "seed": seed,
                        "temperature": temp,
                        "max_new_tokens": max_tok,
                        "n_gen_tokens": int((new_toks != tok.pad_token_id).sum().item()),
                        "raw_text": raw_txt,
                        "wall_s": round(per_s, 2),
                    }
                    fh.write(json.dumps(rec) + "\n")
                    completed_now += 1
                fh.flush()
                os.fsync(fh.fileno())
                i += len(batch)
                if completed_now % 20 == 0 or i >= len(grp):
                    print(
                        f"  [progress] {len(done) + completed_now}/{len(all_runs)} | "
                        f"last_batch={len(batch)} ({per_s:.2f}s/run) | elapsed={time.perf_counter()-t_all:.1f}s",
                        flush=True,
                    )

    print(f"[DONE] Added {completed_now} runs in {time.perf_counter()-t_all:.1f}s -> {RESULTS_JSONL}", flush=True)


if __name__ == "__main__":
    main()
