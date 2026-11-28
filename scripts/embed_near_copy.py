"""Near copies of the test questions in the main Memory's training data, by meaning (H8).

  embed_near_copy.py --port 8201

Embeds the 200 test questions and every main training question with Qwen3-Embedding-8B (the retrieval
server on the GPU, through the tunnel), both without an instruction, and keeps each test question's 10
nearest training questions by cosine similarity. Writes runs/index/near_copy.json; the vectors themselves
are not stored.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import config, corpus  # noqa: E402

OUT = config.RUNS / "index" / "near_copy.json"


def embed(http: httpx.Client, url: str, texts: list[str], batch: int = 64) -> np.ndarray:
    out = []
    for s in range(0, len(texts), batch):
        r = http.post(url, json={"input": texts[s:s + batch]})
        r.raise_for_status()
        rows = sorted(r.json()["data"], key=lambda x: x["index"])
        out.append(np.asarray([row["embedding"] for row in rows], dtype=np.float32))
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8201)
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    ids = corpus.load_author_ids()
    Q, _ = corpus.build(corpus.load_dev(), ids)
    test = [Q[q] for q in corpus.stratified(list(ids), 200, config.SAMPLE_SEED)]
    train = [json.loads(x) for x in (config.RUNS / "train" / "main.jsonl").read_text(encoding="utf-8").splitlines()]
    url = f"http://127.0.0.1:{a.port}/v1/embeddings"
    with httpx.Client(timeout=600) as http:
        tv = embed(http, url, [q.question for q in test])
        rv = embed(http, url, [t["q"] for t in train])
    sims = tv @ rv.T   # the server returns unit vectors
    out = {}
    for i, q in enumerate(test):
        top = np.argsort(-sims[i])[:a.top]
        out[q.qid] = [{"i": int(j), "sim": round(float(sims[i, j]), 4), "q": train[j]["q"], "a": train[j]["a"]} for j in top]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"model": config.EMBEDDER, "train_pairs": len(train), "near": out}, indent=1,
                              ensure_ascii=False), encoding="utf-8")
    best = [v[0]["sim"] for v in out.values()]
    print(f"  near copies: {len(test)} test questions against {len(train)} training questions; "
          f"best similarity median {np.median(best):.3f}, at least 0.9 for {sum(b >= 0.9 for b in best)}", flush=True)


if __name__ == "__main__":
    main()
