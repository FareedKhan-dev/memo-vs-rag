"""The retrieval server's faster scoring (two rows of the output head, documents batched by length) gives
the same probabilities as the first version (the full head, documents in input order), on a tiny random
Qwen3 reranker run on the CPU."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_server():
    spec = importlib.util.spec_from_file_location("retrieval_server", ROOT / "vm" / "retrieval_server.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["retrieval_server"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_score_matches_full_head():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    os.environ.setdefault("HF_HOME", str(ROOT / ".hf-home"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", padding_side="left")
    except OSError:
        pytest.skip("the Qwen tokenizer is not in the local cache")
    server = load_server()
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
    m = server.Models.__new__(server.Models)
    m.device = "cpu"
    m.rtok = tok
    m.rer = transformers.Qwen3ForCausalLM(cfg).eval()
    m.yes = tok.convert_tokens_to_ids("yes")
    m.no = tok.convert_tokens_to_ids("no")
    prefix = "<Instruct>: find the passage\n<Query>: Who founded the city?\n"
    docs = [f"<Document>: {'word ' * n}end" for n in (3, 40, 7, 1, 25, 60, 12, 5, 33)]
    fast = m.score(prefix, docs, batch=4)
    slow = m.score_full_head(prefix, docs, batch=3)
    assert len(fast) == len(docs)
    assert max(abs(a - b) for a, b in zip(fast, slow)) < 1e-5
