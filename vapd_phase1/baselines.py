"""Fixed-K prompt lookup baseline (Phase 1)."""

from __future__ import annotations

import time
from typing import Any

import torch

from .proposers import prompt_ngram_propose
from .verify import verify_greedy


def _eos_ids(tokenizer) -> set[int]:
    ids: set[int] = set()
    for attr in ("eos_token_id", "pad_token_id"):
        tid = getattr(tokenizer, attr, None)
        if tid is not None and tid >= 0:
            ids.add(int(tid))
    return ids


@torch.no_grad()
def fixed_prompt_lookup_generate(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    k: int,
    max_ngram: int = 6,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """
    Non-adaptive prompt lookup: always propose up to K tokens, verify all K.

    Uses the same verify_greedy primitive as VAPD for exactness.
    """
    model.eval()
    t0 = time.perf_counter()
    eos_ids = _eos_ids(tokenizer)
    inputs = tokenizer(prompt, return_tensors="pt")
    ctx = inputs["input_ids"].to(next(model.parameters()).device)

    new_tokens: list[int] = []
    target_calls = 0
    rounds = 0
    verified_tokens = 0
    accepted_from_candidates = 0
    fallback_tokens = 0
    chosen_k_per_round: list[int] = []

    while len(new_tokens) < max_new_tokens:
        rounds += 1
        ctx_ids_list = ctx[0].tolist()

        raw_cand = prompt_ngram_propose(
            ctx_ids_list,
            max_ngram=max_ngram,
            num_tokens=k,
        )
        chosen = raw_cand[:k] if len(raw_cand) > k else raw_cand
        chosen_k_per_round.append(len(chosen))

        if not chosen:
            out = model(ctx)
            target_calls += 1
            next_id = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            new_tokens.append(next_id)
            fallback_tokens += 1
            if next_id in eos_ids:
                break
            ctx = torch.cat(
                [ctx, torch.tensor([[next_id]], device=ctx.device, dtype=ctx.dtype)],
                dim=1,
            )
            continue

        accepted, fallback, vcount = verify_greedy(model, ctx, chosen)
        target_calls += 1
        verified_tokens += int(vcount)
        accepted_from_candidates += len(accepted)

        to_append = accepted + [fallback]
        if len(accepted) < len(chosen):
            fallback_tokens += 1
        else:
            fallback_tokens += 1

        for tid in to_append:
            if len(new_tokens) >= max_new_tokens:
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
