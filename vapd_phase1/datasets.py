"""Phase 1 dataset loaders (CNN/DailyMail, HumanEval, GSM8K)."""

from __future__ import annotations

import os
from typing import Any

from datasets import load_dataset


def _resolve_cache_dir(cache_dir: str | None) -> str | None:
    """Use explicit path, then VAPD_DATASETS_CACHE / HF_DATASETS_CACHE."""
    if cache_dir:
        return cache_dir
    return os.environ.get("VAPD_DATASETS_CACHE") or os.environ.get("HF_DATASETS_CACHE")


def load_cnn_dailymail(
    num_samples: int = 100,
    *,
    cache_dir: str | None = None,
) -> list[dict[str, Any]]:
    """Summarization with copy-friendly prompt lookup.

    Uses ``streaming=True`` and stops after ``num_samples`` rows so Hugging Face
    does not need to materialize the full CNN/DM split on disk (avoids huge cache
    use and works better when the default hub cache volume is full).
    """
    cache = _resolve_cache_dir(cache_dir)
    kwargs: dict[str, Any] = dict(
        path="cnn_dailymail",
        name="3.0.0",
        split="test",
        streaming=True,
    )
    if cache:
        kwargs["cache_dir"] = cache
    ds = load_dataset(**kwargs)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= num_samples:
            break
        article = row["article"]
        prompt = (
            f"Article:\n{article}\n\nSummarize the article in 3 bullet points:\n"
        )
        out.append(
            {
                "id": f"cnn_dailymail_{i}",
                "dataset": "cnn_dailymail",
                "prompt": prompt,
                "reference": row.get("highlights", ""),
            }
        )
    return out


def load_humaneval(
    num_samples: int = 164,
    *,
    cache_dir: str | None = None,
) -> list[dict[str, Any]]:
    """Code completion (full 164 by default)."""
    cache = _resolve_cache_dir(cache_dir)
    kwargs: dict[str, Any] = dict(
        path="openai/openai_humaneval",
        split="test",
        streaming=True,
    )
    if cache:
        kwargs["cache_dir"] = cache
    ds = load_dataset(**kwargs)
    rows: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= num_samples:
            break
        rows.append(row)
    out: list[dict[str, Any]] = []
    for row in rows:
        tid = row["task_id"]
        out.append(
            {
                "id": f"humaneval_{tid}",
                "dataset": "humaneval",
                "prompt": row["prompt"],
                "reference": row.get("canonical_solution", ""),
            }
        )
    return out


def load_gsm8k(
    num_samples: int = 100,
    *,
    cache_dir: str | None = None,
) -> list[dict[str, Any]]:
    """Math reasoning control / high-entropy domain."""
    cache = _resolve_cache_dir(cache_dir)
    kwargs: dict[str, Any] = dict(
        path="gsm8k",
        name="main",
        split="test",
        streaming=True,
    )
    if cache:
        kwargs["cache_dir"] = cache
    ds = load_dataset(**kwargs)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= num_samples:
            break
        q = row["question"]
        prompt = f"Question: {q}\n\nLet's solve step by step.\n"
        out.append(
            {
                "id": f"gsm8k_{i}",
                "dataset": "gsm8k",
                "prompt": prompt,
                "reference": row.get("answer", ""),
            }
        )
    return out


LOADERS = {
    "cnn_dailymail": load_cnn_dailymail,
    "humaneval": load_humaneval,
    "gsm8k": load_gsm8k,
}


def load_dataset_split(
    name: str,
    num_samples: int | None = None,
    *,
    cache_dir: str | None = None,
) -> list[dict[str, Any]]:
    key = name.lower().replace("-", "_")
    if key in ("cnn", "cnn_dm", "cnn_dailymail"):
        n = num_samples if num_samples is not None else 100
        return load_cnn_dailymail(n, cache_dir=cache_dir)
    if key in ("humaneval", "he"):
        n = num_samples if num_samples is not None else 164
        return load_humaneval(n, cache_dir=cache_dir)
    if key == "gsm8k":
        n = num_samples if num_samples is not None else 100
        return load_gsm8k(n, cache_dir=cache_dir)
    raise ValueError(f"Unknown dataset: {name}")
