"""Generation entry points: vanilla greedy and VAPD sequence (Phase 1)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch

from .proposers import prompt_ngram_propose
from .scheduler import choose_length_by_survival
from .verify import verify_greedy


@dataclass
class VapdSequenceConfig:
    alpha: float = 0.90
    tau: float = 0.10
    max_spec_tokens: int = 8
    max_ngram: int = 6
    max_new_tokens: int = 128


def _eos_ids(tokenizer) -> set[int]:
    ids: set[int] = set()
    for attr in ("eos_token_id", "pad_token_id"):
        tid = getattr(tokenizer, attr, None)
        if tid is not None and tid >= 0:
            ids.add(int(tid))
    return ids


@torch.no_grad()
def vanilla_greedy_generate(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Baseline: one target forward per generated token."""
    model.eval()
    t0 = time.perf_counter()
    eos_ids = _eos_ids(tokenizer)
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)
    if getattr(model, "device", None) is None:
        input_ids = input_ids.to(next(model.parameters()).device)

    new_tokens: list[int] = []
    target_calls = 0

    for _ in range(max_new_tokens):
        out = model(input_ids)
        target_calls += 1
        logits = out.logits
        next_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        new_tokens.append(next_id)
        if next_id in eos_ids:
            break
        input_ids = torch.cat(
            [input_ids, torch.tensor([[next_id]], device=input_ids.device, dtype=input_ids.dtype)],
            dim=1,
        )

    full_ids = torch.cat(
        [
            inputs["input_ids"].to(input_ids.device),
            torch.tensor([new_tokens], device=input_ids.device, dtype=input_ids.dtype),
        ],
        dim=1,
    )
    text = tokenizer.decode(full_ids[0].tolist(), skip_special_tokens=True)

    gen = len(new_tokens)
    return {
        "text": text,
        "new_token_ids": new_tokens,
        "target_calls": target_calls,
        "generated_tokens": gen,
        "rounds": gen,
        "verified_tokens": 0,
        "accepted_from_candidates": 0,
        "fallback_tokens": gen,
        "chosen_k_per_round": [1] * gen if gen else [],
        "elapsed_sec": time.perf_counter() - t0,
    }


@torch.no_grad()
def vapd_sequence_generate(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    config: VapdSequenceConfig | None = None,
) -> dict[str, Any]:
    """
    VAPD Phase 1: adaptive-length prompt n-gram proposal + greedy verify.

    Each round: probe ctx, propose, survival-truncate, verify prefix, commit.
    """
    if config is None:
        config = VapdSequenceConfig()

    model.eval()
    t0 = time.perf_counter()
    eos_ids = _eos_ids(tokenizer)
    inputs = tokenizer(prompt, return_tensors="pt")
    ctx = inputs["input_ids"].to(next(model.parameters()).device)
    prompt_len = int(ctx.shape[1])

    new_tokens: list[int] = []
    target_calls = 0
    rounds = 0
    verified_tokens = 0
    accepted_from_candidates = 0
    fallback_tokens = 0
    chosen_k_per_round: list[int] = []

    while len(new_tokens) < config.max_new_tokens:
        rounds += 1
        ctx_ids_list = ctx[0].tolist()

        # 1) Probe current distribution
        probe = model(ctx)
        target_calls += 1
        probe_logits = probe.logits[:, -1, :]

        # 2) Propose (training-free)
        raw_cand = prompt_ngram_propose(
            ctx_ids_list,
            max_ngram=config.max_ngram,
            num_tokens=config.max_spec_tokens,
        )

        if not raw_cand:
            next_id = int(torch.argmax(probe_logits, dim=-1).item())
            new_tokens.append(next_id)
            fallback_tokens += 1
            chosen_k_per_round.append(0)
            if next_id in eos_ids:
                break
            ctx = torch.cat(
                [ctx, torch.tensor([[next_id]], device=ctx.device, dtype=ctx.dtype)],
                dim=1,
            )
            continue

        # q1 = target probability of first proposed token
        probs = torch.softmax(probe_logits, dim=-1)
        q1 = float(probs[0, raw_cand[0]].item())

        # 3) Adaptive length
        chosen = choose_length_by_survival(
            raw_cand,
            q1,
            alpha=config.alpha,
            tau=config.tau,
        )
        chosen_k_per_round.append(len(chosen))

        if not chosen:
            next_id = int(torch.argmax(probe_logits, dim=-1).item())
            new_tokens.append(next_id)
            fallback_tokens += 1
            if next_id in eos_ids:
                break
            ctx = torch.cat(
                [ctx, torch.tensor([[next_id]], device=ctx.device, dtype=ctx.dtype)],
                dim=1,
            )
            continue

        # 4) Verify chosen prefix (+ optional bonus token)
        accepted, fallback, vcount = verify_greedy(model, ctx, chosen)
        target_calls += 1
        verified_tokens += int(vcount)
        accepted_from_candidates += len(accepted)

        to_append = accepted + [fallback]
        if len(accepted) < len(chosen):
            fallback_tokens += 1
        else:
            # All proposed tokens matched; bonus token still counts as target-driven
            fallback_tokens += 1

        for tid in to_append:
            if len(new_tokens) >= config.max_new_tokens:
                break
            new_tokens.append(int(tid))
            ctx = torch.cat(
                [ctx, torch.tensor([[int(tid)]], device=ctx.device, dtype=ctx.dtype)],
                dim=1,
            )
            if int(tid) in eos_ids:
                break
        if new_tokens and new_tokens[-1] in eos_ids:
            break

    full_ids = torch.cat(
        [
            inputs["input_ids"].to(ctx.device),
            torch.tensor([new_tokens], device=ctx.device, dtype=ctx.dtype),
        ],
        dim=1,
    )
    text = tokenizer.decode(full_ids[0].tolist(), skip_special_tokens=True)
    elapsed = time.perf_counter() - t0

    return {
        "text": text,
        "new_token_ids": new_tokens,
        "target_calls": target_calls,
        "generated_tokens": len(new_tokens),
        "rounds": rounds,
        "verified_tokens": verified_tokens,
        "accepted_from_candidates": accepted_from_candidates,
        "fallback_tokens": fallback_tokens,
        "chosen_k_per_round": chosen_k_per_round,
        "elapsed_sec": elapsed,
    }
