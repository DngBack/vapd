"""Aggregate metrics from per-sample logs (Phase 1)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


def compute_derived_metrics(log: dict[str, Any]) -> dict[str, float]:
    """Compute ratio metrics from a single JSONL record."""
    gen = max(1, int(log.get("generated_tokens", 0)))
    rounds = max(1, int(log.get("rounds", 0)))
    verified = int(log.get("verified_tokens", 0))

    target_calls_per_token = float(log.get("target_calls", 0)) / float(gen)
    accepted_per_round = float(log.get("accepted_from_candidates", 0)) / float(rounds)
    waste_ratio = float(verified - int(log.get("accepted_from_candidates", 0))) / max(
        1.0, float(verified)
    )
    fallback_rate = float(log.get("fallback_tokens", 0)) / float(rounds)
    return {
        "target_calls_per_token": target_calls_per_token,
        "accepted_per_round": accepted_per_round,
        "waste_ratio": waste_ratio,
        "fallback_rate": fallback_rate,
    }


def compute_metrics(log: dict[str, Any]) -> dict[str, float]:
    """Alias for :func:`compute_derived_metrics` (Phase 1 spec naming)."""
    return compute_derived_metrics(log)


def load_all_jsonl(results_dir: str | Path) -> list[dict[str, Any]]:
    """Load every *.jsonl under results_dir (non-recursive)."""
    root = Path(results_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
    return rows


def summary_table(results_dir: str | Path) -> pd.DataFrame:
    """Group by (dataset, method) and mean key metrics."""
    rows = load_all_jsonl(results_dir)
    if not rows:
        return pd.DataFrame()

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (r.get("dataset", ""), r.get("method", ""))
        groups[key].append(r)

    records: list[dict[str, Any]] = []
    for (dataset, method), grp in sorted(groups.items()):
        exact_rate = sum(1 for x in grp if x.get("exact_match")) / max(1, len(grp))
        ders = [compute_derived_metrics(x) for x in grp]
        chosen_means = [
            float(x.get("chosen_k_mean", 0.0))
            for x in grp
            if x.get("chosen_k_mean") is not None
        ]
        rec = {
            "dataset": dataset,
            "method": method,
            "n": len(grp),
            "exact_match_rate": exact_rate,
            "target_calls_per_token_mean": sum(
                d["target_calls_per_token"] for d in ders
            )
            / len(ders),
            "accepted_per_round_mean": sum(d["accepted_per_round"] for d in ders)
            / len(ders),
            "waste_ratio_mean": sum(d["waste_ratio"] for d in ders) / len(ders),
            "fallback_rate_mean": sum(d["fallback_rate"] for d in ders) / len(ders),
            "chosen_k_mean_avg": sum(chosen_means) / max(1, len(chosen_means)),
        }
        records.append(rec)
    return pd.DataFrame.from_records(records)
