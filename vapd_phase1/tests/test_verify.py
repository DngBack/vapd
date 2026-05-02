from __future__ import annotations

from dataclasses import dataclass

import torch

from vapd_phase1.verify import verify_greedy


@dataclass
class _Out:
    logits: torch.Tensor


class _MockModel(torch.nn.Module):
    """Returns fixed logits shaped [1, S, V] for arbitrary input length S."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self._logits = logits

    def forward(self, input_ids, **kwargs):
        _ = input_ids
        return _Out(self._logits)


def test_verify_greedy_indexing_and_bonus():
    # ctx length T=3, cand [5,7], vocab 16
    t_ctx = 3
    l_cand = 2
    s = t_ctx + l_cand
    v = 16
    logits = torch.full((1, s, v), -100.0)
    # predictions at positions T-1 + j
    logits[0, t_ctx - 1 + 0, 5] = 10.0  # first cand token
    logits[0, t_ctx - 1 + 1, 7] = 10.0  # second cand token
    bonus_pos = t_ctx - 1 + l_cand
    logits[0, bonus_pos, 9] = 10.0  # bonus token

    model = _MockModel(logits)
    ctx = torch.zeros((1, t_ctx), dtype=torch.long)

    acc, fb, vcount = verify_greedy(model, ctx, [5, 7])
    assert acc == [5, 7]
    assert fb == 9
    assert vcount == 2


def test_verify_mismatch_returns_fallback():
    t_ctx = 2
    v = 8
    logits = torch.full((1, t_ctx + 2, v), -100.0)
    logits[0, t_ctx - 1, 1] = 10.0  # greedy wants 1, cand proposes 0
    model = _MockModel(logits)
    ctx = torch.zeros((1, t_ctx), dtype=torch.long)
    acc, fb, vcount = verify_greedy(model, ctx, [0, 2])
    assert acc == []
    assert fb == 1
    assert vcount == 2


def test_verify_empty_candidate():
    t_ctx = 4
    v = 8
    logits = torch.full((1, t_ctx, v), -100.0)
    logits[0, t_ctx - 1, 3] = 10.0
    model = _MockModel(logits)
    ctx = torch.zeros((1, t_ctx), dtype=torch.long)
    acc, fb, vcount = verify_greedy(model, ctx, [])
    assert acc == []
    assert fb == 3
    assert vcount == 1
