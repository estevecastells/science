"""Reproducible CellGemma (google/cellgemma-e4b) two-stage inference & Stage-2 NumPy decoder.

Implements DeepMind's exact two-stage perturbation prediction pipeline:
  Stage 1: Gemma 4 E4B residual DEG generator (+GENE / -GENE) via local llama-server (GGUF Q6_K/Q8_0/BF16)
           or optional Hugging Face Transformers BF16 backend (CUDA / Apple Silicon MPS).
  Stage 2: Pure-NumPy ExpressionDecoder matching DeepMind's official PyTorch MLP + BatchNorm1d
           and non-negative exponential soft-clamp from `google/cellgemma-e4b`.

Strict research/educational software only. All predictions are computational hypotheses requiring wet-lab validation.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from safetensors.numpy import load_file as load_safetensors_numpy

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

MEAN_GLOBAL_TASK_ONE_HOT = [0.0] * 7 + [1.0]

DEFAULT_CACHE_DIR = Path(
    os.environ.get("CELLGEMMA_CACHE_DIR", Path.home() / ".cache" / "cellgemma" / "official")
)


class NumpyExpressionDecoder:
    """Pure-NumPy implementation of CellGemma's Stage-2 ExpressionDecoder MLP.

    Matches `ExpressionDecoder` in `google/cellgemma-e4b` (BatchNorm1d eval mode +
    3x Linear/ReLU + final Linear + non-negative exponential clamp) to <1e-5 float32 precision.
    """

    def __init__(self, weights: dict[str, np.ndarray], hidden_dims: list[int], max_exp_arg: float = 88.0):
        self.weights = weights
        self.hidden_dims = hidden_dims
        self.max_exp_arg = max_exp_arg

        # BatchNorm1d parameters (bn0 / mlp.0 share identical weights in official checkpoints)
        prefix = "bn0" if "bn0.weight" in weights else "mlp.0"
        self.bn_mean = weights[f"{prefix}.running_mean"].astype(np.float32)
        self.bn_var = weights[f"{prefix}.running_var"].astype(np.float32)
        self.bn_weight = weights[f"{prefix}.weight"].astype(np.float32)
        self.bn_bias = weights[f"{prefix}.bias"].astype(np.float32)

        # Sequential Linear layers sit at indices 1, 3, 5, ..., 2*len(hidden_dims)+1
        self.linear_layers: list[tuple[np.ndarray, np.ndarray]] = []
        n_linear = len(hidden_dims) + 1
        for k in range(n_linear):
            idx = 2 * k + 1
            w = weights[f"mlp.{idx}.weight"].astype(np.float32)
            b = weights[f"mlp.{idx}.bias"].astype(np.float32)
            self.linear_layers.append((w, b))

    @classmethod
    def from_dir(cls, decoder_dir: Path) -> tuple["NumpyExpressionDecoder", dict[str, float]]:
        cfg = json.loads((decoder_dir / "config.json").read_text(encoding="utf-8"))
        weights = load_safetensors_numpy(str(decoder_dir / "model.safetensors"))
        mean_deltas_raw = json.loads((decoder_dir / "mean_delta_global.json").read_text(encoding="utf-8"))
        mean_deltas = {k.upper(): float(v) for k, v in mean_deltas_raw.items()}
        return cls(weights, cfg["hidden_dims"]), mean_deltas

    def forward(self, features: np.ndarray, control_expression: np.ndarray) -> np.ndarray:
        """Compute per-gene residual deltas for shape (N, 12) features and (N,) baseline expression."""
        eps = np.float32(1e-6)
        feats = np.asarray(features, dtype=np.float32)
        ctrl = np.asarray(control_expression, dtype=np.float32).reshape(-1, 1)
        x = np.concatenate([feats, ctrl], axis=1)

        # BatchNorm1d in eval mode (PyTorch default eps=1e-5)
        x = (x - self.bn_mean) / np.sqrt(self.bn_var + np.float32(1e-5)) * self.bn_weight + self.bn_bias

        for i, (w, b) in enumerate(self.linear_layers):
            x = x @ w.T + b
            if i < len(self.linear_layers) - 1:
                x = np.maximum(x, np.float32(0.0))

        ctrl_safe = ctrl - np.where(x >= 0.0, eps, -eps)
        exp_term = np.minimum(x / ctrl_safe, np.float32(self.max_exp_arg))
        neg_delta = ctrl_safe * (np.exp(exp_term) - np.float32(1.0))
        out = np.where(x > 0.0, x, neg_delta) + eps
        return out.reshape(-1)


def top_genes_sentence(vec: np.ndarray, genes: list[str], k: int = 1000) -> str:
    """Format top-k positively expressed genes (descending order) as a CellGemma cell sentence."""
    order = np.argsort(vec)[::-1]
    ranked = [genes[i] for i in order if vec[i] > 0.0][:k]
    return " ".join(ranked)


def build_prompt(
    perturbation_text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
) -> str:
    """Assemble the exact fixed CellGemma residual perturbation prompt."""
    return (
        f"{PREAMBLE}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {top_genes_sentence(ctrl_expr, genes, k=1000)}\n\n"
        f"Mean Global prediction: {top_genes_sentence(baseline, genes, k=1000)}\n"
        "Target: "
    )


def format_drug_perturbation(drug_name: str, smiles: str, concentration_um: float = 0.5) -> str:
    return (
        f"Drug name: {drug_name}\n"
        f"Drug SMILES: {smiles}\n"
        f"Concentration: {concentration_um} uM"
    )


def format_knockdown_perturbation(genes: list[str], kg_sentences: dict[str, str]) -> str:
    blocks = []
    for g in genes:
        sym = g.strip().upper()
        if sym not in kg_sentences:
            raise KeyError(f"Gene {sym} not found in kg_sentences.json")
        blocks.append(f"Gene knockdown: {kg_sentences[sym].strip()}")
    return "\n".join(blocks)


def format_cytokine_perturbation(
    cytokine_genes: list[str],
    kg_sentences: dict[str, str],
    prefix: str = "Cytokine: ",
) -> str:
    blocks = []
    for g in cytokine_genes:
        sym = g.strip().upper()
        if sym not in kg_sentences:
            raise KeyError(f"Cytokine {sym} not found in kg_sentences.json")
        blocks.append(f"{prefix}{kg_sentences[sym].strip()}")
    return "\n".join(blocks)


def parse_residual_tokens(
    raw_text: str,
    gene_to_idx: dict[str, int],
) -> tuple[list[str], list[str], list[tuple[str, str, int]], dict[str, int]]:
    """Parse ranked +GENE / -GENE residual tokens (deduplicating first occurrence per Google Space engine.py)."""
    up: list[str] = []
    down: list[str] = []
    interleaved: list[tuple[str, str, int]] = []
    seen: set[str] = set()
    stats = {"raw_tokens": 0, "valid_signed": 0, "duplicates": 0, "unknown_genes": 0, "malformed": 0}

    for tok in raw_text.split():
        stats["raw_tokens"] += 1
        if len(tok) < 2 or tok[0] not in ("+", "-"):
            stats["malformed"] += 1
            continue
        sym = tok[1:].upper()
        if sym not in gene_to_idx:
            stats["unknown_genes"] += 1
            continue
        if sym in seen:
            stats["duplicates"] += 1
            continue
        seen.add(sym)
        stats["valid_signed"] += 1
        if tok[0] == "+":
            up.append(sym)
            interleaved.append(("+" + sym, sym, len(up)))
        else:
            down.append(sym)
            interleaved.append(("-" + sym, sym, len(down)))

    return up, down, interleaved, stats


def reconstruct_expression(
    raw_text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: NumpyExpressionDecoder,
) -> dict[str, Any]:
    """Run Stage-2 reconstruction returning predicted expression, residual vector, LFC vector, and ranked gene stats."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down, interleaved, parse_stats = parse_residual_tokens(raw_text, gene_to_idx)

    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up or down:
        feats = []
        ctrl_vals = []
        idxs = []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + MEAN_GLOBAL_TASK_ONE_HOT)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        deltas = decoder.forward(np.asarray(feats, dtype=np.float32), np.asarray(ctrl_vals, dtype=np.float32))
        residual_vec[idxs] = deltas

    pred_expr = baseline + residual_vec
    pred_lfc = pred_expr - ctrl_expr
    return {
        "up_genes": up,
        "down_genes": down,
        "interleaved": interleaved,
        "parse_stats": parse_stats,
        "residual_vec": residual_vec,
        "pred_expr": pred_expr,
        "pred_lfc": pred_lfc,
    }


@dataclass
class GenerationResult:
    content: str
    prompt_tokens: int
    predicted_tokens: int
    prompt_ms: float
    predicted_ms: float
    wall_s: float
    stopped_eos: bool
    stopped_limit: bool


class LlamaServerClient:
    """HTTP client for local llama-server running CellGemma GGUF (exact Gemma 4 turn format, no double <bos>)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout_s: float = 1800.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def health(self) -> dict[str, Any]:
        r = httpx.get(f"{self.base_url}/health", timeout=10.0)
        r.raise_for_status()
        return r.json()

    def generate(
        self,
        prompt: str,
        n_predict: int = 512,
        temperature: float = 0.7,
        seed: int = 42,
        cache_prompt: bool = True,
    ) -> GenerationResult:
        # Leave out <bos>: llama.cpp automatically prepends <bos> on /completion.
        formatted = f"<|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        payload: dict[str, Any] = {
            "prompt": formatted,
            "n_predict": n_predict,
            "temperature": temperature,
            "seed": seed,
            "cache_prompt": cache_prompt,
            "stop": ["<turn|>", "<eos>"],
        }
        if temperature > 0.0:
            payload.update({
                "top_k": 64,
                "top_p": 0.95,
                "min_p": 0.0,
                "samplers": ["temperature", "top_k", "top_p"],
            })
        t0 = time.perf_counter()
        r = httpx.post(f"{self.base_url}/completion", json=payload, timeout=self.timeout_s)
        r.raise_for_status()
        wall_s = time.perf_counter() - t0
        data = r.json()
        timings = data.get("timings", {})
        return GenerationResult(
            content=data.get("content", "").strip(),
            prompt_tokens=int(timings.get("prompt_n", data.get("tokens_evaluated", 0))),
            predicted_tokens=int(timings.get("predicted_n", data.get("tokens_predicted", 0))),
            prompt_ms=float(timings.get("prompt_ms", 0.0)),
            predicted_ms=float(timings.get("predicted_ms", 0.0)),
            wall_s=wall_s,
            stopped_eos=bool(data.get("stopped_eos", False)),
            stopped_limit=bool(data.get("stopped_limit", False)),
        )


def load_official_control(
    cache_dir: Path,
    dataset: str,
    cell_idx: int = 0,
) -> tuple[list[str], np.ndarray, np.ndarray, NumpyExpressionDecoder, str]:
    """Load official DeepMind control cell (`tahoe` or `k562`) + matched Stage-2 decoder."""
    ctrl_all = json.loads((cache_dir / "controls_sample.json").read_text(encoding="utf-8"))
    ds_obj = ctrl_all[dataset]
    genes = [g.upper() for g in ds_obj["genes"]]
    cell = ds_obj["cells"][cell_idx]
    ctrl_expr = np.asarray(cell["expression"], dtype=np.float32)
    decoder, mean_deltas = NumpyExpressionDecoder.from_dir(cache_dir / "decoders" / dataset)
    mean_vec = np.asarray([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
    baseline = np.maximum(np.float32(0.0), ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline, decoder, str(cell.get("cell_id", f"{dataset}_{cell_idx}"))
