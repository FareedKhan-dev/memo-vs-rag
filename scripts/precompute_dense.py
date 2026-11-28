"""Dense retrieval for the 200 test questions, computed once while the retrieval server is up.

  precompute_dense.py --port 8201 [--pool 30]

Embeds every unique passage of the 2N corpus (which holds the 0N and 1N passages too), then saves the
reranked top 9 of each question in each corpus to runs/index/hits_<corpus>.json:
  0N, 1N, 2N (deduplicated by text) and dup1N (the authors' index, where a passage used by k questions
  appears k times). Single-shot dense RAG then runs with the GPU off. Nothing here produces an answer,
  so nothing is scored.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import clients, config, corpus  # noqa: E402
from memokit.retrieval import dense  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8201)
    ap.add_argument("--pool", type=int, default=30)
    a = ap.parse_args()
    ids = corpus.load_author_ids()
    Q, P = corpus.build(corpus.load_dev(), ids)
    test = [Q[q] for q in corpus.stratified(list(ids), 200, config.SAMPLE_SEED)]
    store = clients.Store()
    servers = dense.DenseServers(store, a.port, a.port, "embed", "rerank")
    out = config.RUNS / "index"
    variants = {"0N": [(p, P[p].render()) for p in corpus.corpus(test, 0)],
                "1N": [(p, P[p].render()) for p in corpus.corpus(test, 1)],
                "2N": [(p, P[p].render()) for p in corpus.corpus(test, 2)],
                "dup1N": [(e, P[p].render()) for e, p in corpus.duplicated_index(test, 1)]}
    t0 = time.time()
    servers.embed([t for _, t in variants["2N"]])  # one pass over every unique passage; the rest hit the cache
    print(f"  embedded {len(variants['2N'])} unique passages in {time.time() - t0:.0f} s", flush=True)
    pid_of = dict(corpus.duplicated_index(test, 1))  # dup1N entry id -> passage id
    for name, entries in variants.items():
        ix = dense.DenseIndex(entries, servers, cache=out / f"test_{name}.npy")
        t1 = time.time()
        hits = {q.qid: ix.search(q.question, k=config.RAG_TOP_K, pool=a.pool) for q in test}
        dense.save_hits(out / f"hits_{name}.json", hits)
        recall = sum(len({pid_of.get(e, e) for e, _ in hits[q.qid]} & set(q.evidence)) / len(q.evidence)
                     for q in test) / len(test)
        print(f"  {name:<6} {len(entries):>5} entries, evidence recall at 9: {recall:.3f}, "
              f"{time.time() - t1:.0f} s", flush=True)
    print("  dense precompute done", flush=True)


if __name__ == "__main__":
    main()
