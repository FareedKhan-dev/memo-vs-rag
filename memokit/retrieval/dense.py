"""Dense retrieval with Qwen3-Embedding-8B, reranked by Qwen3-Reranker-4B, both served by vLLM on the GPU.

Passages are embedded once and kept on disk. Questions get the instruction prefix the embedding
model was trained with; passages get none. The top 50 by cosine similarity go to the reranker, which
reads each (question, passage) pair whole and returns the probability that the passage answers it.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np

from .. import clients

QUERY_INSTRUCT = "Given a question, retrieve passages that help answer the question"
RERANK_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and '
                 'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def query_text(q: str) -> str:
    return f"Instruct: {QUERY_INSTRUCT}\nQuery:{q}"


class DenseServers:
    """The two vLLM servers on the GPU machine, reached through the SSH tunnel, with every result cached."""

    def __init__(self, store: clients.Store, embed_port: int, rerank_port: int, embed_model: str, rerank_model: str):
        self.store = store
        self.embed_url = f"http://127.0.0.1:{embed_port}"
        self.rerank_url = f"http://127.0.0.1:{rerank_port}"
        self.embed_model, self.rerank_model = embed_model, rerank_model
        self._http = httpx.Client(timeout=httpx.Timeout(connect=30, read=600, write=60, pool=600))

    def embed(self, texts: list[str], batch: int = 64) -> np.ndarray:
        out = [None] * len(texts)
        todo = []
        for i, t in enumerate(texts):
            hit = self.store.get(clients.digest("embed", self.embed_model, t))
            if hit is None:
                todo.append(i)
            else:
                out[i] = hit[0]["v"]
        for s in range(0, len(todo), batch):
            idx = todo[s:s + batch]
            r = self._http.post(f"{self.embed_url}/v1/embeddings",
                                json={"model": self.embed_model, "input": [texts[i] for i in idx]})
            r.raise_for_status()
            for i, row in zip(idx, r.json()["data"]):
                out[i] = row["embedding"]
                self.store.put(clients.digest("embed", self.embed_model, texts[i]), "embed", self.embed_model,
                               {"v": row["embedding"]}, 0.0)
        m = np.asarray(out, dtype=np.float32)
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    def rerank(self, query: str, docs: list[str]) -> list[float]:
        key = clients.digest("rerank", self.rerank_model, query, docs)
        hit = self.store.get(key)
        if hit is not None:
            return hit[0]["scores"]
        text_1 = RERANK_PREFIX + f"<Instruct>: {QUERY_INSTRUCT}\n<Query>: {query}\n"
        text_2 = [f"<Document>: {d}{RERANK_SUFFIX}" for d in docs]
        r = self._http.post(f"{self.rerank_url}/score", json={"model": self.rerank_model, "text_1": text_1,
                                                               "text_2": text_2})
        r.raise_for_status()
        scores = [row["score"] for row in sorted(r.json()["data"], key=lambda x: x["index"])]
        self.store.put(key, "rerank", self.rerank_model, {"scores": scores}, 0.0)
        return scores


class DenseIndex:
    """Passage embeddings in memory, searched by cosine similarity, then reranked."""

    def __init__(self, entries: list[tuple[str, str]], servers: DenseServers, cache: Path | None = None):
        self.ids = [e for e, _ in entries]
        self.texts = [t for _, t in entries]
        self.servers = servers
        if cache is not None and cache.exists():
            data = np.load(cache)
            assert data.shape[0] == len(entries), "the cached index does not match these entries"
            self.vecs = data
        else:
            self.vecs = servers.embed(self.texts)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, self.vecs)

    def search(self, query: str, k: int = 9, pool: int = 50) -> list[tuple[str, float]]:
        qv = self.servers.embed([query_text(query)])[0]
        sims = self.vecs @ qv
        top = np.argsort(-sims, kind="stable")[:pool]
        scores = self.servers.rerank(query, [self.texts[i] for i in top])
        order = sorted(range(len(top)), key=lambda j: (-scores[j], j))[:k]
        return [(self.ids[top[j]], float(scores[j])) for j in order]


def save_hits(path: Path, hits: dict[str, list[tuple[str, float]]]) -> None:
    """Retrieval results for fixed questions, so single-shot RAG later runs with the GPU off."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hits, indent=1), encoding="utf-8")
