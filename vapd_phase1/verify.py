"""Greedy verification against a causal LM (single forward on ctx + candidates)."""

from __future__ import annotations

import torch


@torch.no_grad()
def verify_greedy(
    model: torch.nn.Module,
    ctx_ids: torch.Tensor,
    cand_ids: list[int],
) -> tuple[list[int], int, int]:
    """
    Verify candidate continuation against greedy next-token predictions.

    Uses one forward on concat(ctx, cand). For position j, logits at index
    T-1+j predict token cand[j] given ctx + cand[:j].

    Args:
        model: HuggingFace causal LM with .forward returning logits [B, S, V].
        ctx_ids: Context token ids, shape [1, T].
        cand_ids: Candidate continuation (may be empty).

    Returns:
        accepted_ids: longest greedy-consistent prefix of cand_ids.
        fallback_token: on mismatch, greedy token at first mismatch; if all
            candidates accepted, greedy token *after* full candidate (bonus).
        verified_tokens: number of candidate positions checked (len(cand_ids)),
            or 1 when cand_ids is empty (single probe forward).
    """
    if len(cand_ids) == 0:
        out = model(ctx_ids)
        logits = out.logits
        next_tok = torch.argmax(logits[:, -1, :], dim=-1).item()
        return [], next_tok, 1

    device = ctx_ids.device
    cand = torch.tensor([cand_ids], device=device, dtype=ctx_ids.dtype)
    full = torch.cat([ctx_ids, cand], dim=1)

    out = model(full)
    logits = out.logits

    t_ctx = ctx_ids.shape[1]
    accepted: list[int] = []

    for j, y in enumerate(cand_ids):
        pred_pos = t_ctx - 1 + j
        greedy_tok = torch.argmax(logits[:, pred_pos, :], dim=-1).item()
        if greedy_tok == y:
            accepted.append(y)
        else:
            return accepted, greedy_tok, len(cand_ids)

    final_next_pos = t_ctx - 1 + len(cand_ids)
    final_next = torch.argmax(logits[:, final_next_pos, :], dim=-1).item()
    return accepted, final_next, len(cand_ids)
