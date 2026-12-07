#!/usr/bin/env python3
"""Step 2 — Native Unquantized BF16 GPU Inference Engine for Investigation 07
(`07-cellgemma-stress-test`), designed for Google Colab GPUs (H100 / A100 / G4 / L4 / T4).

Loads Google DeepMind's `google/cellgemma-e4b` directly from Hugging Face in pure
`torch.bfloat16` (zero weight quantization).
- On >=22 GiB GPUs (L4 / A100 / H100 / G4): places 100% of weights on `cuda:0`.
- On 16 GiB GPUs (Tesla T4): places ONLY the 6.07 GB Per-Layer Embedding lookup table
  (`model.embed_tokens_per_layer`, pure integer indexing with zero GEMMs) on CPU RAM
  while keeping ALL 42 transformer layers + `embed_tokens` + `lm_head` (~9.4 GB) on
  `cuda:0` in pure `torch.bfloat16` (zero quantization!).

Supports persistent Colab kernel state across multiple `colab exec` chunks via global
cache `CELLGEMMA_RUNTIME`, plus atomic per-run JSONL checkpointing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MODEL_ID = "google/cellgemma-e4b"
MANIFEST_PATH = Path("/content/experiment_manifest.json")
RESULTS_JSONL = Path("/content/bf16_results.jsonl")
META_JSON = Path("/content/bf16_runtime_meta.json")


def ensure_dependencies() -> None:
    """Ensure transformers supports Gemma4ForCausalLM (gemma4_text) on this Colab VM."""
    need_upgrade = False
    try:
        import transformers
        from transformers import AutoConfig

        ver = getattr(transformers, "__version__", "0.0.0")
        has_gemma4 = hasattr(transformers, "Gemma4ForCausalLM")
        print(f"[env] Existing transformers={ver}, Gemma4ForCausalLM={has_gemma4}")
        if not has_gemma4:
            need_upgrade = True
    except Exception as exc:
        print(f"[env] transformers import check failed ({exc}); upgrading...")
        need_upgrade = True

    if need_upgrade:
        print("[env] Installing/upgrading transformers, accelerate, safetensors, huggingface_hub...")
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "transformers",
                "accelerate",
                "safetensors",
                "huggingface_hub",
            ]
        )
        # Check if PyPI stable includes Gemma4ForCausalLM; if not, install main from GitHub
        check = subprocess.run(
            [sys.executable, "-c", "import transformers; assert hasattr(transformers, 'Gemma4ForCausalLM')"],
            capture_output=True,
            text=True,
        )
        if check.returncode != 0:
            print("[env] PyPI transformers lacks Gemma4ForCausalLM; installing transformers from git main...")
            subprocess.check_call(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "-U",
                    "git+https://github.com/huggingface/transformers.git",
                ]
            )
        # Invalidate cached imports if running in a persistent kernel
        for mod in list(sys.modules):
            if mod == "transformers" or mod.startswith("transformers."):
                del sys.modules[mod]


def load_model_once() -> dict[str, Any]:
    """Load `google/cellgemma-e4b` once into persistent kernel global `CELLGEMMA_RUNTIME`."""
    g = globals()
    if "CELLGEMMA_RUNTIME" in g and g["CELLGEMMA_RUNTIME"] is not None:
        return g["CELLGEMMA_RUNTIME"]

    ensure_dependencies()

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "CUDA GPU is required for BF16 GPU audit!"
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cc = torch.cuda.get_device_capability(0)
    print(f"[gpu] {gpu_name} | VRAM={total_vram_gib:.2f} GiB | CC={cc} | PyTorch={torch.__version__} | transformers={transformers.__version__}")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    cfg = AutoConfig.from_pretrained(MODEL_ID)

    # Pure unquantized BF16 across all GPUs; on 16 GiB T4 place ONLY the 6.07 GB
    # integer-lookup table `model.embed_tokens_per_layer` on CPU so all 42 transformer
    # layers + embeddings + lm_head (~9.4 GB) stay 100% resident in GPU VRAM.
    if total_vram_gib >= 21.0:
        device_map: Any = {"": 0}
        placement_mode = "full_gpu_bf16"
    else:
        device_map = {
            "model.embed_tokens": 0,
            "model.embed_tokens_per_layer": "cpu",
            "model.per_layer_model_projection": 0,
            "model.per_layer_projection_norm": 0,
            "model.rotary_emb": 0,
            "model.norm": 0,
            "lm_head": 0,
        }
        for i in range(int(cfg.num_hidden_layers)):
            device_map[f"model.layers.{i}"] = 0
        placement_mode = "gpu_42layers_cpu_ple_lookup_bf16"

    print(f"[load] Loading {MODEL_ID} in torch.bfloat16 ({placement_mode})...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map=device_map,
            low_cpu_mem_usage=True,
        ).eval()
    except Exception as exc:
        print(f"[load] Explicit device_map failed ({exc}); falling back to device_map='auto'...")
        placement_mode = "accelerate_auto_bf16"
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: f"{max(11, int(total_vram_gib - 2))}GiB", "cpu": "12GiB"},
            low_cpu_mem_usage=True,
        ).eval()

    if total_vram_gib < 21.0 and hasattr(model, "model") and hasattr(model.model, "embed_tokens_per_layer"):
        import gc
        import torch.nn.functional as F
        from accelerate.hooks import remove_hook_from_module

        ple = model.model.embed_tokens_per_layer
        if hasattr(ple, "_hf_hook"):
            hook = ple._hf_hook
            w_src = (
                hook.weights_map["weight"]
                if (getattr(hook, "weights_map", None) and "weight" in hook.weights_map and ple.weight.device.type == "meta")
                else ple.weight.data
            )
            s_src = (
                hook.weights_map["embed_scale"]
                if (getattr(hook, "weights_map", None) and "embed_scale" in hook.weights_map and ple.embed_scale.device.type == "meta")
                else ple.embed_scale.data
            )
            remove_hook_from_module(ple)
        else:
            w_src, s_src = ple.weight.data, ple.embed_scale.data

        w_cpu = w_src.detach().to("cpu")
        s_cpu = s_src.detach().to("cpu", dtype=w_cpu.dtype)
        ple.weight = torch.nn.Parameter(w_cpu, requires_grad=False)
        ple.embed_scale = s_cpu
        del w_src, s_src
        gc.collect()
        torch.cuda.empty_cache()

        def _zero_copy_cpu_ple_forward(input_ids: torch.Tensor) -> torch.Tensor:
            dev = input_ids.device
            return (F.embedding(input_ids.to("cpu"), ple.weight) * ple.embed_scale).to(dev, non_blocking=True)

        ple.forward = _zero_copy_cpu_ple_forward
        placement_mode = "gpu_42layers_zero_copy_cpu_ple_lookup_bf16"

    load_s = time.perf_counter() - t0
    vram_alloc = torch.cuda.memory_allocated(0) / (1024**3)
    vram_res = torch.cuda.memory_reserved(0) / (1024**3)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [tid for tid in [tokenizer.eos_token_id, eot_id] if tid is not None and tid >= 0]

    meta = {
        "model_id": MODEL_ID,
        "dtype": "bfloat16",
        "quantization": "none_native_bf16",
        "gpu_name": gpu_name,
        "gpu_vram_gib": round(total_vram_gib, 2),
        "gpu_compute_capability": f"{cc[0]}.{cc[1]}",
        "placement_mode": placement_mode,
        "vram_allocated_gib": round(vram_alloc, 2),
        "vram_reserved_gib": round(vram_res, 2),
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "load_wall_s": round(load_s, 1),
        "eos_token_ids": eos_ids,
    }
    META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[load] Ready in {load_s:.1f}s | VRAM alloc={vram_alloc:.2f} GiB | eos_ids={eos_ids}")

    rt = {"model": model, "tokenizer": tokenizer, "eos_ids": eos_ids, "meta": meta}
    g["CELLGEMMA_RUNTIME"] = rt
    return rt


def format_turn_prompt(prompt: str) -> str:
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def generate_batch(
    rt: dict[str, Any],
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run native BF16 generation for a homogeneous batch (same temperature & seed)."""
    import torch

    model = rt["model"]
    tokenizer = rt["tokenizer"]
    eos_ids = rt["eos_ids"]

    temp = float(items[0]["temperature"])
    seed = int(items[0]["seed"])
    env_max = os.environ.get("CG_MAX_NEW_TOKENS", "").strip()
    max_new = int(env_max) if env_max else max(int(it.get("max_new_tokens", 160)) for it in items)

    texts = [format_turn_prompt(it["prompt"]) for it in items]
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    )
    input_ids = enc["input_ids"].to("cuda:0")
    attention_mask = enc["attention_mask"].to("cuda:0")
    in_len = input_ids.shape[1]

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_ids,
        "use_cache": True,
        "prefill_chunk_size": 256,
    }
    if temp > 0.0:
        gen_kwargs.update(
            {
                "do_sample": True,
                "temperature": temp,
                "top_k": 64,
                "top_p": 0.95,
            }
        )
    else:
        gen_kwargs.update({"do_sample": False})

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**gen_kwargs)
    wall_s = time.perf_counter() - t0

    results = []
    for i, it in enumerate(items):
        gen_tokens = out[i, in_len:]
        n_gen = int((gen_tokens != tokenizer.pad_token_id).sum().item())
        decoded = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        n_prompt = int(attention_mask[i].sum().item())
        results.append(
            {
                "run_id": it["run_id"],
                "experiment": it["experiment"],
                "condition": it["condition"],
                "decoder": it["decoder"],
                "temperature": temp,
                "seed": seed,
                "prompt_tokens": n_prompt,
                "generated_tokens": n_gen,
                "batch_size": len(items),
                "batch_wall_s": round(wall_s, 3),
                "per_item_wall_s": round(wall_s / len(items), 3),
                "raw_output": decoded,
            }
        )
    del input_ids, attention_mask, out
    return results


def run_chunk(max_runs: int = 80, batch_size: int | None = None) -> dict[str, Any]:
    """Execute up to `max_runs` uncached runs from MANIFEST_PATH, checkpointing to RESULTS_JSONL."""
    import gc
    import torch

    rt = load_model_once()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    runs = manifest["runs"]

    done_ids: set[str] = set()
    if RESULTS_JSONL.exists():
        for line in RESULTS_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["run_id"])

    pending = [r for r in runs if r["run_id"] not in done_ids]
    pending.sort(
        key=lambda r: (
            0 if float(r["temperature"]) > 0 else 1,
            float(r["temperature"]),
            int(r["seed"]),
            r["decoder"],
            r["run_id"],
        )
    )
    print(f"[status] Total={len(runs)} | Done={len(done_ids)} | Pending={len(pending)} | ChunkLimit={max_runs}")
    if not pending:
        print("[status] ALL RUNS COMPLETE!")
        return {"done": len(done_ids), "pending": 0}

    vram = rt["meta"]["gpu_vram_gib"]
    if batch_size is None:
        if vram >= 38:
            batch_size = 12
        elif vram >= 21:
            batch_size = 8
        else:
            batch_size = 6

    to_run = pending[:max_runs]
    t_chunk = time.perf_counter()
    completed_now = 0
    cur_bs = batch_size

    idx = 0
    with RESULTS_JSONL.open("a", encoding="utf-8") as fh:
        while idx < len(to_run):
            first = to_run[idx]
            if float(first["temperature"]) == 0.0:
                group = [first]
                step = 1
            else:
                group = [first]
                step = 1
                while (
                    len(group) < cur_bs
                    and idx + step < len(to_run)
                    and float(to_run[idx + step]["temperature"]) == float(first["temperature"])
                    and int(to_run[idx + step]["seed"]) == int(first["seed"])
                    and to_run[idx + step]["decoder"] == first["decoder"]
                ):
                    group.append(to_run[idx + step])
                    step += 1

            try:
                gc.collect()
                torch.cuda.empty_cache()
                batch_res = generate_batch(rt, group)
            except torch.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if len(group) > 1:
                    cur_bs = max(1, len(group) - 2)
                    print(f"  [OOM] Backing off batch size {len(group)} -> {cur_bs}", flush=True)
                    continue
                raise

            idx += step
            for rec in batch_res:
                fh.write(json.dumps(rec) + "\n")
                completed_now += 1
            fh.flush()
            os.fsync(fh.fileno())

            r0 = batch_res[0]
            n_signed = sum(1 for tok in r0["raw_output"].split() if len(tok) > 1 and tok[0] in ("+", "-"))
            total_done = len(done_ids) + completed_now
            elapsed = time.perf_counter() - t_chunk
            rate = completed_now / max(elapsed, 0.1)
            eta_m = (len(runs) - total_done) / max(rate, 1e-6) / 60.0
            print(
                f"  [{total_done:3d}/{len(runs)}] {r0['run_id']:36s} (bs={len(group)}) | "
                f"tok={r0['generated_tokens']:3d} signed={n_signed:3d} | "
                f"{r0['per_item_wall_s']:.2f}s/run | ETA_all={eta_m:.1f}m",
                flush=True,
            )

    total_done = len(done_ids) + completed_now
    print(f"[chunk] Finished {completed_now} runs in {time.perf_counter()-t_chunk:.1f}s | Total done={total_done}/{len(runs)}")
    return {"done": total_done, "pending": len(runs) - total_done}


if __name__ == "__main__":
    mode = os.environ.get("CG_MODE", "chunk")
    if mode == "setup":
        load_model_once()
    else:
        limit = int(os.environ.get("CG_MAX_RUNS", "80"))
        bs_env = os.environ.get("CG_BATCH_SIZE", "")
        bs = int(bs_env) if bs_env.strip() else None
        run_chunk(max_runs=limit, batch_size=bs)
