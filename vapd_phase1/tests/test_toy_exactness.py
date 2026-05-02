"""
Toy prompts: greedy vs fixed prompt lookup must match on token ids.

Requires `transformers`, `torch`, and a small HF model (downloads on first run).
Skip with: pytest -m "not integration"
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.integration

transformers = pytest.importorskip("transformers")
torch = pytest.importorskip("torch")

from transformers import AutoModelForCausalLM, AutoTokenizer

from vapd_phase1.baselines import fixed_prompt_lookup_generate
from vapd_phase1.generate import vanilla_greedy_generate


MODEL = os.environ.get("VAPD_TOY_MODEL", "hf-internal-testing/tiny-random-LlamaForCausalLM")


@pytest.fixture(scope="module")
def tiny_lm():
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        torch_dtype=torch.float32,
        trust_remote_code=True,
    )
    model.eval()
    return model, tok


@pytest.mark.parametrize(
    "prompt",
    [
        "The capital of France is",
        "def add(a, b):",
        "Once upon a time",
    ],
)
def test_vanilla_matches_fixed_lookup_when_k_small(tiny_lm, prompt):
    model, tok = tiny_lm
    ref = vanilla_greedy_generate(model, tok, prompt, max_new_tokens=32)
    for k in (2, 4, 8):
        out = fixed_prompt_lookup_generate(
            model, tok, prompt, k=k, max_ngram=6, max_new_tokens=32
        )
        assert out["new_token_ids"] == ref["new_token_ids"], (prompt, k)
