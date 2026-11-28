"""The corpus: dedup by text, the authors' exact distractors, the sample, and halves that never share a passage."""

import pytest

from memokit import config, corpus


def rec(qid, paras, support):
    return {"id": qid, "question": f"q {qid}?", "answer": "a", "answer_aliases": [], "answerable": True,
            "paragraphs": [{"idx": i, "title": t, "paragraph_text": x, "is_supporting": i in support}
                           for i, (t, x) in enumerate(paras)],
            "question_decomposition": [{"paragraph_support_idx": i} for i in support]}


def test_same_paragraph_in_two_questions_is_one_passage():
    shared = ("Paris", "Paris is the capital of France.")
    r1 = rec("2hop__1_2", [shared, ("A", "a text"), ("B", "b text"), ("C", "c text")], [0, 1])
    r2 = rec("2hop__3_4", [("D", "d text"), shared, ("E", "e text"), ("F", "f text")], [0, 1])
    Q, P = corpus.build([r1, r2], {})
    assert Q["2hop__1_2"].evidence[0] == Q["2hop__3_4"].evidence[1]
    assert len(P) == 7
    dup = corpus.duplicated_index([Q["2hop__1_2"], Q["2hop__3_4"]], 0)
    assert len(dup) == 4 and len({p for _, p in dup}) == 3
    # the two questions share a passage, so they are one component and land in the same half
    assert corpus.components(list(Q.values())) == [["2hop__1_2", "2hop__3_4"]]
    a, b = corpus.halves(list(Q.values()))
    assert sorted(a + b) == sorted(Q) and (not a or not b)


def test_whitespace_does_not_split_a_passage():
    assert corpus.passage_id("T", "one  two\nthree") == corpus.passage_id("T ", "one two three")


@pytest.fixture(scope="module")
def real():
    if not config.MUSIQUE_DEV.exists():
        pytest.skip("MuSiQue dev is not downloaded")
    ids = corpus.load_author_ids()
    Q, P = corpus.build(corpus.load_dev(), ids)
    return Q, P, ids


def test_one_n_uses_exactly_the_authors_distractors(real):
    Q, P, ids = real
    for qid, docs in ids.items():
        q = Q[qid]
        assert q.distractors == [q.local[d] for d in docs]
        assert not set(q.distractors) & set(q.evidence)  # within one question a distractor is never evidence
        assert len(q.distractors) == len(set(q.local[d] for d in docs))


def test_the_test_sample_is_stratified_and_fixed(real):
    Q, P, ids = real
    test = corpus.stratified(list(ids), 200, config.SAMPLE_SEED)
    s = corpus.stats([Q[q] for q in test], P)
    assert s["hops"] == {2: 104, 3: 63, 4: 33}
    assert (s["evidence_unique"], s["corpus_1N"], s["components"]) == (418, 922, 133)
    assert set(corpus.pilot_sample(Q, ids)).isdisjoint(ids)


def test_halves_share_no_passage(real):
    Q, P, ids = real
    test = [Q[q] for q in corpus.stratified(list(ids), 200, config.SAMPLE_SEED)]
    a, b = corpus.halves(test)
    assert len(a) + len(b) == 200 and abs(len(a) - len(b)) <= 8
    pa = set(corpus.corpus([Q[q] for q in a], 1))
    pb = set(corpus.corpus([Q[q] for q in b], 1))
    assert not pa & pb
