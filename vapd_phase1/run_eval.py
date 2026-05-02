#!/usr/bin/env python3
"""Run Phase 1 experiments: greedy, fixed prompt lookup, VAPD sequence."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .baselines import fixed_prompt_lookup_generate
from .datasets import load_dataset_split
from .generate import VapdSequenceConfig, vanilla_greedy_generate, vapd_sequence_generate


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _dtype_from_string(name: str) -> torch.dtype:
    name = name.lower()
    if name in ("bfloat16", "bf16"):
        return torch.bfloat16
    if name in ("float16", "fp16"):
        return torch.float16
    if name in ("float32", "fp32"):
        return torch.float32
    raise ValueError(f"Unknown torch_dtype: {name}")


def _expand_methods(methods: list[str], cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any] | None]]:
    """
    Returns list of (logical_method_name, extra_kwargs_or_none).

    extra_kwargs for VAPD: alpha, tau, output grouping key.
    """
    out: list[tuple[str, dict[str, Any] | None]] = []
    variants = cfg.get("vapd_variants") or [
        {"name": "vapd_default", **cfg.get("vapd_defaults", {})},
    ]
    for m in methods:
        if m == "greedy":
            out.append((m, None))
        elif m.startswith("prompt_k"):
            out.append((m, None))
        elif m == "vapd":
            for v in variants:
                name = v.get("name", "vapd")
                out.append(
                    (
                        name,
                        {
                            "alpha": float(v["alpha"]),
                            "tau": float(v["tau"]),
                        },
                    )
                )
        elif m.startswith("vapd_") or re.match(r"vapd_a[\d.]+_t[\d.]+", m):
            # explicit variant name: match yaml entry by name
            found = None
            for v in variants:
                if v.get("name") == m:
                    found = v
                    break
            if found is None:
                raise ValueError(f"Unknown VAPD variant {m} in config vapd_variants")
            out.append(
                (
                    m,
                    {"alpha": float(found["alpha"]), "tau": float(found["tau"])},
                )
            )
        else:
            raise ValueError(f"Unknown method token: {m}")
    return out


def _output_path(results_dir: Path, logical_method: str) -> Path:
    if logical_method == "greedy":
        return results_dir / "results_greedy.jsonl"
    if logical_method.startswith("prompt_k"):
        k = logical_method.replace("prompt_k", "")
        return results_dir / f"results_prompt_k{k}.jsonl"
    # All VAPD variants share one deliverable file for analysis convenience
    if logical_method.startswith("vapd"):
        return results_dir / "results_vapd.jsonl"
    return results_dir / f"results_{logical_method}.jsonl"


def _hist_from_rounds(rounds: list[int]) -> dict[str, int]:
    c = Counter(rounds)
    return {str(k): int(v) for k, v in sorted(c.items())}


def _run_one_method(
    model: torch.nn.Module,
    tokenizer: Any,
    method_entry: tuple[str, dict[str, Any] | None],
    sample: dict[str, Any],
    greedy_ref: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    logical, vapd_kw = method_entry
    max_new = int(cfg.get("max_new_tokens", 128))
    max_ngram = int(cfg.get("prompt_lookup", {}).get("max_ngram", 6))

    if logical == "greedy":
        out = greedy_ref
    elif logical.startswith("prompt_k"):
        k = int(logical.replace("prompt_k", ""))
        out = fixed_prompt_lookup_generate(
            model,
            tokenizer,
            sample["prompt"],
            k=k,
            max_ngram=max_ngram,
            max_new_tokens=max_new,
        )
    else:
        defaults = cfg.get("vapd_defaults", {})
        alpha = float((vapd_kw or {}).get("alpha", defaults.get("alpha", 0.9)))
        tau = float((vapd_kw or {}).get("tau", defaults.get("tau", 0.1)))
        max_spec = int(defaults.get("max_spec_tokens", 8))
        vngram = int(defaults.get("max_ngram", max_ngram))
        out = vapd_sequence_generate(
            model,
            tokenizer,
            sample["prompt"],
            config=VapdSequenceConfig(
                alpha=alpha,
                tau=tau,
                max_spec_tokens=max_spec,
                max_ngram=vngram,
                max_new_tokens=max_new,
            ),
        )

    ref_ids = greedy_ref["new_token_ids"]
    exact = out["new_token_ids"] == ref_ids
    rounds_list = out.get("chosen_k_per_round") or []
    chosen_mean = (
        sum(rounds_list) / max(1, len(rounds_list)) if rounds_list else 0.0
    )

    record = {
        "dataset": sample["dataset"],
        "sample_id": sample["id"],
        "method": logical,
        "model": cfg.get("model_name", ""),
        "prompt_tokens": len(
            tokenizer(sample["prompt"], return_tensors="pt")["input_ids"][0]
        ),
        "generated_tokens": out["generated_tokens"],
        "target_calls": out["target_calls"],
        "rounds": out["rounds"],
        "verified_tokens": out["verified_tokens"],
        "accepted_from_candidates": out["accepted_from_candidates"],
        "fallback_tokens": out["fallback_tokens"],
        "exact_match": bool(exact),
        "chosen_k_mean": chosen_mean,
        "chosen_k_hist": _hist_from_rounds(rounds_list),
        "elapsed_sec": out.get("elapsed_sec", 0.0),
    }
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="VAPD Phase 1 evaluation")
    parser.add_argument(
        "--config",
        type=str,
        default=str(_repo_root() / "vapd_phase1" / "configs" / "qwen_1_5b.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(_repo_root() / "vapd_phase1" / "results"),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cnn_dailymail", "humaneval", "gsm8k"],
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "greedy",
            "prompt_k2",
            "prompt_k4",
            "prompt_k8",
            "prompt_k16",
            "vapd",
        ],
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap per-dataset samples (smoke tests)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (e.g. cuda:0). Default: model default / device_map",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Override config model_name (e.g. gpt2 for smoke tests)",
    )
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default=None,
        help="Override config torch_dtype (e.g. float32 for CPU smoke)",
    )
    parser.add_argument(
        "--datasets-cache-dir",
        type=str,
        default=None,
        help=(
            "Hugging Face datasets cache directory (passed to load_dataset). "
            "Also settable via config key datasets_cache_dir or env "
            "VAPD_DATASETS_CACHE / HF_DATASETS_CACHE when default disk is full."
        ),
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = _load_yaml(cfg_path)
    if args.model_name:
        cfg["model_name"] = args.model_name
    if args.torch_dtype:
        cfg["torch_dtype"] = args.torch_dtype

    datasets_cache_dir = (
        args.datasets_cache_dir
        or cfg.get("datasets_cache_dir")
        or os.environ.get("VAPD_DATASETS_CACHE")
        or os.environ.get("HF_DATASETS_CACHE")
    )
    if datasets_cache_dir:
        # Expand ~ only; do not mkdir(parents=True) here — placeholder paths from
        # docs would try to create /path/... and fail; HuggingFace creates cache dirs
        # on first download when the path is writable.
        datasets_cache_dir = str(Path(datasets_cache_dir).expanduser())
        print(f"Using datasets cache_dir={datasets_cache_dir}", file=sys.stderr)

    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    dtype = _dtype_from_string(str(cfg.get("torch_dtype", "bfloat16")))
    model_name = cfg["model_name"]

    print(f"Loading model {model_name} ({dtype})...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    device_map = cfg.get("device_map", "auto")
    if args.device:
        device_map = None
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    if args.device:
        model.to(args.device)

    method_entries = _expand_methods(list(args.methods), cfg)

    # Truncate output files we will write to (fresh run)
    output_files: dict[str, Path] = {}
    for logical, _ in method_entries:
        p = _output_path(results_dir, logical)
        output_files.setdefault(p.as_posix(), p)
    handles: dict[str, TextIO] = {}
    for p in output_files.values():
        handles[p.as_posix()] = p.open("w", encoding="utf-8")

    try:
        for ds_name in args.datasets:
            ds_cfg = (cfg.get("datasets") or {}).get(ds_name, {})
            n_default = {"cnn_dailymail": 100, "humaneval": 164, "gsm8k": 100}.get(
                ds_name, 100
            )
            n = args.max_samples if args.max_samples is not None else int(
                ds_cfg.get("num_samples", n_default)
            )
            samples = load_dataset_split(
                ds_name,
                num_samples=n,
                cache_dir=datasets_cache_dir,
            )
            for sample in tqdm(samples, desc=f"{ds_name}"):
                greedy_ref = vanilla_greedy_generate(
                    model,
                    tokenizer,
                    sample["prompt"],
                    max_new_tokens=int(cfg.get("max_new_tokens", 128)),
                )
                for entry in method_entries:
                    logical, _ = entry
                    rec = _run_one_method(
                        model, tokenizer, entry, sample, greedy_ref, cfg
                    )
                    outp = _output_path(results_dir, logical)
                    handles[outp.as_posix()].write(json.dumps(rec) + "\n")
    finally:
        for h in handles.values():
            h.close()

    print(f"Wrote JSONL under {results_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
