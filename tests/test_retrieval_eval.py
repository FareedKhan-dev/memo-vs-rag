"""BM25 against a hand-checked toy corpus, the search oracle, and the scoring functions."""

import math

from memokit import evaluate
from memokit.executive import helpers
from memokit.retrieval import agentic, bm25

DOCS = [("d1", "Paris is the capital of France."), ("d2", "Berlin is the capital of Germany."),
        ("d3", "France borders Germany and Spain.")]


def test_bm25_ranks_and_scores_as_the_formula_says():
    ix = bm25.BM25(DOCS)
    hits = ix.search("capital of France", k=3)
    assert [h for h, _ in hits] == ["d1", "d2", "d3"]
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    avgdl = (3 + 3 + 4) / 3
    one = idf * 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * 3 / avgdl))
    assert abs(hits[0][1] - 2 * one) < 1e-9


def test_bm25_returns_only_positive_scores_and_keeps_duplicates_apart():
    ix = bm25.BM25(DOCS + [("d1-copy", "Paris is the capital of France.")])
    hits = ix.search("capital of France", k=9)
    assert [h for h, _ in hits][:2] == ["d1", "d1-copy"]
    assert not ix.search("zebra", k=3)


def test_search_oracle_says_nothing_relevant_below_the_threshold():
    text = dict(DOCS)
    oracle = agentic.search_oracle(lambda q, k: [("d1", 0.9), ("d2", 0.02)], text, k=3, threshold=0.05)
    out, _ = oracle("q", "ground")
    assert "Paris" in out and "Berlin" not in out
    empty = agentic.search_oracle(lambda q, k: [("d1", 0.01)], text, k=3, threshold=0.05)
    assert empty("q", "ground")[0] == agentic.NOTHING and helpers.is_unknown(agentic.NOTHING)


def test_exact_match_and_f1_follow_the_official_normalisation():
    assert evaluate.em("The Beatles", ["Beatles"]) == 1.0
    assert evaluate.em("Beatles!", ["the beatles"]) == 1.0
    assert evaluate.em("Paul", ["Beatles", "Paul McCartney"]) == 0.0
    assert abs(evaluate.f1("Miquette Giraudy, a French musician", ["Miquette Giraudy"]) - 2 / 3) < 1e-9
    assert evaluate.f1("", ["x"]) == 0.0


def test_mcnemar_and_bootstrap():
    a, b = [1, 1, 0, 0, 1], [0, 1, 1, 0, 0]
    assert evaluate.mcnemar_exact(a, b) == {"a_only": 2, "b_only": 1, "p": 1.0, "n": 5}
    one = evaluate.paired_bootstrap([1, 1, 1, 0] * 25, [0, 1, 0, 0] * 25, n=2000, seed=3)
    assert abs(one["diff"] - 0.5) < 1e-9 and one["low"] < 0.5 < one["high"]
    assert one == evaluate.paired_bootstrap([1, 1, 1, 0] * 25, [0, 1, 0, 0] * 25, n=2000, seed=3)
