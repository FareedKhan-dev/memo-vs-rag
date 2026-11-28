"""Dense retrieval models on the GPU machine, served on 127.0.0.1 only (reached through the SSH tunnel).

Qwen3-Embedding-8B embeds with last-token pooling and L2 normalisation; Qwen3-Reranker-4B scores a
(question, passage) pair as the probability of the token "yes" against "no" at its last position. Both
follow their model cards. The two endpoints take the same request shapes as vLLM's, so the laptop
client works with either:
  POST /v1/embeddings  {"input": [text, ...]}                -> {"data": [{"index", "embedding"}]}
  POST /score          {"text_1": prefix, "text_2": [doc, ...]} -> {"data": [{"index", "score"}]}

Usage: python vm/retrieval_server.py --port 8201
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

EMBEDDER = "Qwen/Qwen3-Embedding-8B"
RERANKER = "Qwen/Qwen3-Reranker-4B"
LOCK = threading.Lock()


class Models:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.etok = AutoTokenizer.from_pretrained(EMBEDDER, padding_side="left")
        self.emb = AutoModel.from_pretrained(EMBEDDER, dtype=torch.bfloat16).to(device).eval()
        self.rtok = AutoTokenizer.from_pretrained(RERANKER, padding_side="left")
        self.rer = AutoModelForCausalLM.from_pretrained(RERANKER, dtype=torch.bfloat16).to(device).eval()
        self.yes = self.rtok.convert_tokens_to_ids("yes")
        self.no = self.rtok.convert_tokens_to_ids("no")

    @torch.no_grad()
    def embed(self, texts: list[str], batch: int = 16) -> list[list[float]]:
        out = []
        for s in range(0, len(texts), batch):
            enc = self.etok(texts[s:s + batch], padding=True, truncation=True, max_length=2048,
                            return_tensors="pt").to(self.device)
            hidden = self.emb(**enc).last_hidden_state
            vec = F.normalize(hidden[:, -1].float(), p=2, dim=1)   # left padding: the last token is real
            out += vec.cpu().tolist()
        return out

    @torch.no_grad()
    def score(self, prefix: str, docs: list[str], batch: int = 32) -> list[float]:
        """P("yes") against "no" at the last position, as the model card computes it. Only those two rows
        of the output head are applied (the full head over 151K tokens at every position cost about a
        tenth of the time), and documents are batched by length so little of each batch is padding."""
        texts = [prefix + d for d in docs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        head = self.rer.lm_head.weight[[self.no, self.yes]]
        out = [0.0] * len(texts)
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = self.rtok([texts[i] for i in idx], padding=True, truncation=True, max_length=4096,
                            return_tensors="pt").to(self.device)
            last = self.rer.model(**enc).last_hidden_state[:, -1]   # left padding: the last token is real
            pair = (last @ head.T).float()                           # the [no, yes] logits
            for i, p in zip(idx, torch.softmax(pair, dim=1)[:, 1].cpu().tolist()):
                out[i] = p
        return out

    @torch.no_grad()
    def score_full_head(self, prefix: str, docs: list[str], batch: int = 16) -> list[float]:
        """The first version (full output head, input order), kept so a test can show `score` equals it."""
        out = []
        for s in range(0, len(docs), batch):
            enc = self.rtok([prefix + d for d in docs[s:s + batch]], padding=True, truncation=True,
                            max_length=4096, return_tensors="pt").to(self.device)
            last = self.rer(**enc).logits[:, -1, :].float()
            pair = torch.stack([last[:, self.no], last[:, self.yes]], dim=1)
            out += torch.softmax(pair, dim=1)[:, 1].cpu().tolist()
        return out


MODELS: Models | None = None


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"ok": MODELS is not None})

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            with LOCK:
                if self.path.startswith("/v1/embeddings"):
                    vecs = MODELS.embed([str(t) for t in req["input"]])
                    self._send(200, {"data": [{"index": i, "embedding": v} for i, v in enumerate(vecs)]})
                elif self.path.startswith("/score"):
                    scores = MODELS.score(str(req["text_1"]), [str(t) for t in req["text_2"]])
                    self._send(200, {"data": [{"index": i, "score": s} for i, s in enumerate(scores)]})
                else:
                    self._send(404, {"error": "unknown path"})
        except Exception as e:  # the client sees the error instead of a dropped connection
            self._send(500, {"error": f"{type(e).__name__}: {e}"[:300]})

    def log_message(self, *args):
        return


def main() -> None:
    global MODELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8201)
    a = ap.parse_args()
    MODELS = Models()
    print(f"retrieval server ready on 127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
