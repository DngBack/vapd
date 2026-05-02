from vapd_phase1.scheduler import choose_length_by_survival, expected_accepted_length


def test_survival_stops_early():
    cand = list(range(20))
    out = choose_length_by_survival(cand, q1=0.5, alpha=0.9, tau=0.1)
    assert 1 <= len(out) < len(cand)


def test_expected_accepted_length():
    assert abs(expected_accepted_length([0.5, 0.5]) - (0.5 + 0.25)) < 1e-6
