"""Adaptive length scheduling from survival estimates (Phase 1 sequence)."""


def choose_length_by_survival(
    candidate: list[int],
    q1: float,
    alpha: float = 0.90,
    tau: float = 0.10,
) -> list[int]:
    """
    Truncate candidate prefix using per-position survival q_i = clip(q1 * alpha^i).

    Stops when cumulative survival product falls below tau.
    """
    chosen: list[int] = []
    survival = 1.0
    for i, tok in enumerate(candidate):
        q = max(0.01, min(0.99, q1 * (alpha**i)))
        survival *= q
        if survival < tau:
            break
        chosen.append(tok)
    return chosen


def expected_accepted_length(qs: list[float]) -> float:
    """Sum_k prod_{j=1}^k q_j for a list of per-step survival probabilities."""
    survival = 1.0
    total = 0.0
    for q in qs:
        survival *= q
        total += survival
    return total
