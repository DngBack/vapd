"""Training-free candidate proposers for Phase 1."""


def prompt_ngram_propose(
    input_ids: list[int],
    max_ngram: int = 6,
    num_tokens: int = 8,
) -> list[int]:
    """
    Find the longest suffix of the current context that appears earlier in the
    prompt/context; copy subsequent tokens from that earlier occurrence.

    Args:
        input_ids: Full token sequence (prompt + generated so far).
        max_ngram: Maximum suffix length to try (down to 1).
        num_tokens: Maximum continuation length to return.

    Returns:
        Candidate token ids, or [] if no prior match.
    """
    n = len(input_ids)
    for gram in range(max_ngram, 0, -1):
        if n < gram:
            continue
        suffix = input_ids[-gram:]
        for i in range(n - gram - 1, -1, -1):
            if input_ids[i : i + gram] == suffix:
                start = i + gram
                end = min(start + num_tokens, n)
                cand = input_ids[start:end]
                if len(cand) > 0:
                    return list(cand)
    return []
