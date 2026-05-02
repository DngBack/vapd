#!/usr/bin/env python3
"""Aggregate JSONL results and produce summary table + Phase 1 plots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import compute_derived_metrics, load_all_jsonl, summary_table


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    rows = df.to_dict("records")
    ders = [compute_derived_metrics(r) for r in rows]
    for k in (
        "target_calls_per_token",
        "accepted_per_round",
        "waste_ratio",
        "fallback_rate",
    ):
        df[k] = [d[k] for d in ders]
    return df


def plot_by_dataset(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    datasets = sorted(df["dataset"].unique())
    methods = sorted(df["method"].unique())
    x = np.arange(len(methods))
    width = 0.8 / max(1, len(datasets))

    fig, ax = plt.subplots(figsize=(max(8, len(methods) * 0.45), 4.5))
    for i, ds in enumerate(datasets):
        sub = df[df["dataset"] == ds].set_index("method").reindex(methods)
        heights = sub[value_col].astype(float).fillna(0.0).tolist()
        ax.bar(
            x + (i - (len(datasets) - 1) / 2) * width,
            heights,
            width,
            label=ds,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_vapd_chosen_k_hist(results_dir: Path, out_path: Path) -> None:
    rows = load_all_jsonl(results_dir)
    vapd = [r for r in rows if str(r.get("method", "")).startswith("vapd")]
    if not vapd:
        return
    datasets = sorted({r["dataset"] for r in vapd})
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5), squeeze=False)
    axes_flat = axes.ravel()
    for ax, ds in zip(axes_flat, datasets):
        hists: dict[str, int] = {}
        for r in vapd:
            if r["dataset"] != ds:
                continue
            hist = r.get("chosen_k_hist") or {}
            for k, v in hist.items():
                hists[k] = hists.get(k, 0) + int(v)
        keys = sorted(hists.keys(), key=lambda z: int(z))
        vals = [hists[k] for k in keys]
        ax.bar(keys, vals)
        ax.set_title(ds)
        ax.set_xlabel("chosen K (per round)")
        ax.set_ylabel("count")
    fig.suptitle("VAPD chosen-K distribution (aggregated)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(_repo_root() / "vapd_phase1" / "results"),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Where to save PNGs (default: results-dir)",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_all_jsonl(results_dir)
    if not raw:
        print("No JSONL found.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(raw)
    df = _add_derived_columns(df)

    table = summary_table(results_dir)
    print(table.to_string(index=False))

    # One row per (dataset, method) for bar charts
    num_cols = [
        "accepted_per_round",
        "waste_ratio",
        "target_calls_per_token",
        "fallback_rate",
        "chosen_k_mean",
        "exact_match",
    ]
    agg = df.groupby(["dataset", "method"], as_index=False)[num_cols].mean()

    # Plot 1: accepted per round
    plot_by_dataset(
        agg,
        "accepted_per_round",
        "Accepted tokens from candidates / round",
        "accepted / round",
        out_dir / "plot_accepted_per_round.png",
    )
    # Plot 2: waste ratio
    plot_by_dataset(
        agg,
        "waste_ratio",
        "Verified-token waste ratio",
        "waste ratio",
        out_dir / "plot_waste_ratio.png",
    )
    # Plot 3: VAPD chosen K histogram
    plot_vapd_chosen_k_hist(results_dir, out_dir / "plot_vapd_chosen_k.png")
    # Plot 4: target calls per token
    plot_by_dataset(
        agg,
        "target_calls_per_token",
        "Target calls per generated token",
        "calls / token",
        out_dir / "plot_target_calls_per_token.png",
    )

    print(f"\nSaved plots to {out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
