from vapd_phase1.proposers import prompt_ngram_propose


def test_ngram_finds_repeat_suffix():
    # ... x y z | x y -> copy after first occurrence of suffix "x y"
    ids = [1, 2, 3, 10, 11, 10, 11]
    cand = prompt_ngram_propose(ids, max_ngram=6, num_tokens=8)
    assert cand == [10, 11]


def test_returns_empty_when_no_prior_match():
    ids = [1, 2, 3, 4, 5]
    assert prompt_ngram_propose(ids, max_ngram=6, num_tokens=8) == []


def test_continuation_after_repeated_trigram_prefix():
    ids = [1, 2, 1, 2, 1]
    cand = prompt_ngram_propose(ids, max_ngram=6, num_tokens=8)
    # Longest prior match is length-3 suffix [1,2,1] at i=0 → continuation [2,1]
    assert cand == [2, 1]
