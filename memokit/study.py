"""The main study's fixed parts: its question sets, corpora, and how each system is built.

Everything here is decided before any scored run. Subsets are stratified by hop count and seeded, because
the 200 test questions are stored grouped by hop count, so "the first 60" would be all two-hop questions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property

from . import clients, config, corpus
from .executive import protocol
from .retrieval import agentic, bm25

SWAP_32B_N = 100      # questions for the Qwen3-32B Executive swap
SWAP_SONNET_N = 100   # questions for the Claude Sonnet 5.5 Executive swap (the plan's 100, decision D21)


@dataclass
class Study:
    seed: int = config.SAMPLE_SEED

    @cached_property
    def data(self):
        ids = corpus.load_author_ids()
        Q, P = corpus.build(corpus.load_dev(), ids)
        return ids, Q, P

    @cached_property
    def test(self) -> list[corpus.Question]:
        ids, Q, _ = self.data
        return [Q[q] for q in corpus.stratified(list(ids), 200, self.seed)]

    @property
    def passages(self):
        return self.data[2]

    def subset(self, n: int, seed: int = 1) -> list[corpus.Question]:
        by = {q.qid: q for q in self.test}
        return [by[q] for q in corpus.stratified([q.qid for q in self.test], n, seed)]

    @cached_property
    def halves(self) -> tuple[list[str], list[str]]:
        return corpus.halves(self.test)

    def e6_questions(self) -> list[corpus.Question]:
        """The merging experiment scores every test question, so each Memory is measured on its own half
        and on the half it never saw (the plan's E6; decision D21)."""
        return list(self.test)

    def entries(self, variant: str) -> list[tuple[str, str]]:
        """(entry id, text) for a corpus variant: 0N, 1N, 2N, or dup1N (the authors' duplicated index)."""
        P = self.passages
        if variant == "dup1N":
            return [(e, P[p].render()) for e, p in corpus.duplicated_index(self.test, 1)]
        level = {"0N": 0, "1N": 1, "2N": 2}[variant]
        return [(p, P[p].render()) for p in corpus.corpus(self.test, level)]

    def texts(self, variant: str) -> dict[str, str]:
        return dict(self.entries(variant))

    def hits(self, variant: str) -> dict[str, list]:
        return json.loads((config.RUNS / "index" / f"hits_{variant}.json").read_text(encoding="utf-8"))


def no_gpu_systems(st: Study, ex: dict[str, protocol.Executive]) -> dict[str, tuple]:
    """Systems that need nothing on the GPU: (answer function, questions). `ex` maps haiku, 32b and sonnet."""
    P = st.passages
    out = {"direct-haiku": (lambda q: protocol.run_direct(q.question, ex["haiku"]), st.test),
           "perfect-haiku": (lambda q: protocol.run_read(q.question, ex["haiku"], [P[p].render() for p in q.evidence]), st.test),
           "group-haiku": (lambda q: protocol.run_read(q.question, ex["haiku"],
                                                        [P[p].render() for p in corpus.groups([q], 1)[q.qid]]), st.test),
           "direct-32b": (lambda q: protocol.run_direct(q.question, ex["32b"]), st.subset(SWAP_32B_N)),
           "direct-sonnet": (lambda q: protocol.run_direct(q.question, ex["sonnet"]), st.subset(SWAP_SONNET_N)),
           # each swap Executive's ceiling, so its MeMo score can be read between its own floor and ceiling
           "perfect-32b": (lambda q: protocol.run_read(q.question, ex["32b"], [P[p].render() for p in q.evidence]),
                           st.subset(SWAP_32B_N)),
           "perfect-sonnet": (lambda q: protocol.run_read(q.question, ex["sonnet"], [P[p].render() for p in q.evidence]),
                              st.subset(SWAP_SONNET_N))}
    for v in ("0N", "1N", "2N", "dup1N"):
        ix = bm25.BM25(st.entries(v))
        text = st.texts(v)
        out[f"bm25-haiku-{v}"] = (lambda q, ix=ix, text=text: protocol.run_read(
            q.question, ex["haiku"], [text[e] for e, _ in ix.search(q.question, config.RAG_TOP_K)]), st.test)
        hits_path = config.RUNS / "index" / f"hits_{v}.json"
        if hits_path.exists():
            hits = st.hits(v)
            out[f"dense-haiku-{v}"] = (lambda q, hits=hits, text=text: protocol.run_read(
                q.question, ex["haiku"], [text[e] for e, _ in hits[q.qid][:config.RAG_TOP_K]]), st.test)
            if v == "1N":
                for exn, n in (("sonnet", SWAP_SONNET_N), ("32b", SWAP_32B_N)):
                    out[f"dense-{exn}-1N"] = (lambda q, hits=hits, text=text, exn=exn: protocol.run_read(
                        q.question, ex[exn], [text[e] for e, _ in hits[q.qid][:config.RAG_TOP_K]]), st.subset(n))
    return out


def memory_systems(st: Study, ex: dict, name: str, oracle, full: bool = True) -> dict[str, tuple]:
    """The systems one served Memory takes part in. `full` adds the Executive swaps and single-turn,
    which run on the main Memory only."""
    out = {f"memo-{name}-haiku": (lambda q: protocol.run_structured(q.question, ex["haiku"], oracle), st.test)}
    if full:
        out[f"single-{name}-haiku"] = (lambda q: protocol.run_single(q.question, ex["haiku"], oracle), st.test)
        out[f"memo-{name}-32b"] = (lambda q: protocol.run_structured(q.question, ex["32b"], oracle), st.subset(SWAP_32B_N))
        out[f"memo-{name}-sonnet"] = (lambda q: protocol.run_structured(q.question, ex["sonnet"], oracle),
                                      st.subset(SWAP_SONNET_N))
    return out


def e6_system(st: Study, ex: dict, name: str, oracle) -> dict[str, tuple]:
    return {f"e6-{name}-haiku": (lambda q: protocol.run_structured(q.question, ex["haiku"], oracle), st.e6_questions())}


def agentic_system(st: Study, ex: dict, search, threshold: float, variant: str = "1N",
                   pool: int = config.AGENTIC_POOL) -> dict[str, tuple]:
    """Agentic RAG: the three-stage protocol with the dense retriever in the Memory's place. Each
    sub-question takes the embedder's top `pool` passages, reranked, and keeps the best 3 above `threshold`."""
    oracle = agentic.search_oracle(lambda q, k: search(q, k, pool=pool), st.texts(variant),
                                   k=config.AGENTIC_TOP_K, threshold=threshold)
    return {f"agentic-haiku-{variant}": (lambda q: protocol.run_structured(q.question, ex["haiku"], oracle,
                                                                           source="search"), st.test)}


def executives(store: clients.Store, run: str) -> dict[str, protocol.Executive]:
    claude = clients.ClaudeClient(store, max_inflight=64)
    hs = clients.qwen_api(store, max_inflight=8)
    return {"haiku": protocol.Executive(claude, config.HAIKU, run),
            "32b": protocol.Executive(hs, config.Q32B, run),
            "sonnet": protocol.Executive(claude, config.SONNET, run)}
