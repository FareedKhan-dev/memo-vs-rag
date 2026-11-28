"""The questions that probe the main Memory directly, written before the GPU stage (no GPU needed).

  make_probe_items.py

Four sets, saved to runs/probe/items.json:
  known       100 of the main Memory's own training questions, 20 from each step that wrote them
  paraphrase  the same 100 questions in new words (Qwen3-32B), each asking for the same fact
  reverse     40 Step 1a facts turned around (ask for the subject, given the answer), each flagged by
              whether the training set already holds that reverse direction
  unseen      40 MuSiQue dev questions about passages no test corpus contains (the Memory should abstain)
The paraphrases and reversals cost a few cents of the Qwen API.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import clients, config, corpus, evaluate  # noqa: E402
from memokit.synth import steps  # noqa: E402

OUT = config.RUNS / "probe" / "items.json"

PARAPHRASE = """You rewrite questions. For each numbered question, write one new question that asks for exactly the
same fact in different words: change the wording and the sentence structure, keep every name, number and
date exactly as written, and add or drop no detail.
Reply with JSON only: {"items": [{"i": <number>, "q": "<the rewritten question>"}]}"""

REVERSE = """You turn questions around. Each numbered item is a question and its answer. The answer is one named
entity, and the question names another entity that the answer is about. Write the reverse question: it names the
answer's entity and asks for the question's entity, so that the question's entity becomes the new answer. Give that
entity as "a", copied exactly as the original question writes it. Skip an item whose question names no other entity.
Example: "1. Who directed the film Alien? (answer: Ridley Scott)" gives {"i": 1, "q": "Which film was directed by
Ridley Scott?", "a": "Alien"}.
Reply with JSON only: {"items": [{"i": <number>, "q": "<the reversed question>", "a": "<the question's entity>"}]}"""


def batched(gen: steps.Gen, system: str, rows: list[str], role: str, size: int = 10) -> dict[int, dict]:
    out = {}
    for s in range(0, len(rows), size):
        user = "\n".join(f"{s + j + 1}. {r}" for j, r in enumerate(rows[s:s + size]))
        obj = gen.ask(system, user, role=role, schema={}, temperature=0.0, max_tokens=2048) or {}
        for it in obj.get("items") or []:
            try:
                out[int(it["i"]) - 1] = it
            except (KeyError, TypeError, ValueError):
                continue
    return out


def main() -> None:
    rng = random.Random(config.SEED)
    pairs = [json.loads(x) for x in (config.RUNS / "synth" / "main" / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    usable = [p for p in pairs if p["a"] != config.UNKNOWN and len(p["a"].split()) <= 30]
    by_step = defaultdict(list)
    for p in usable:
        by_step[p["step"]].append(p)
    known = []
    for step in ("1a", "1b", "2", "4", "5"):
        known += rng.sample(by_step[step], min(20, len(by_step[step])))
    hs = clients.qwen_api(clients.Store(), max_inflight=8)
    gen = steps.Gen(hs, config.Q32B, "probe:items")
    para = batched(gen, PARAPHRASE, [p["q"] for p in known], "probe_paraphrase")
    paraphrase = [{"i": i, "q": para[i]["q"].strip()} for i in range(len(known))
                  if i in para and para[i].get("q") and para[i]["q"].strip().lower() != known[i]["q"].strip().lower()]

    ids = corpus.load_author_ids()
    Q, _ = corpus.build(corpus.load_dev(), ids)
    test = [Q[q] for q in corpus.stratified(list(ids), 200, config.SAMPLE_SEED)]
    seen = set(corpus.corpus(test, 2))
    test_ids = {q.qid for q in test}
    pool = [q for q in Q.values() if q.qid not in test_ids and not set(q.evidence) & seen]
    unseen = [{"q": q.question, "qid": q.qid} for q in rng.sample(pool, 40)]

    def entity_answer(p: dict) -> bool:
        """A forward fact worth reversing: a short named answer (no digits, so no dates or counts), and a
        question that names something else in capitals after its first word."""
        a, q = p["a"].strip(), p["q"].strip()
        return (1 <= len(a.split()) <= 6 and a[:1].isupper() and not re.search(r"\d", a)
                and re.search(r"\s[A-Z][a-z]", q) is not None)

    forward = random.Random(config.SEED + 1).sample([p for p in by_step["1a"] if entity_answer(p)], 400)
    rev = batched(gen, REVERSE, [f"{p['q']} (answer: {p['a']})" for p in forward], "probe_reverse")
    reverse = []
    for i, p in enumerate(forward):
        it = rev.get(i) or {}
        q, a = (it.get("q") or "").strip(), (it.get("a") or "").strip()
        if (not q.endswith("?") or not a or "?" in a or len(a.split()) > 8 or p["a"].lower() not in q.lower()
                or a.lower() in q.lower() or a.lower() not in p["q"].lower() or evaluate.f1(a, [p["a"]]) > 0.5):
            continue
        ans = p["a"].lower()
        covered = any(ans in t["q"].lower() and evaluate.f1(t["a"], [a]) >= 0.8 for t in pairs)
        reverse.append({"q": q, "a": a, "from": p["q"], "from_a": p["a"], "covered": covered})
        if len(reverse) == 40:
            break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"known": known, "paraphrase": paraphrase, "reverse": reverse, "unseen": unseen},
                              indent=1, ensure_ascii=False), encoding="utf-8")
    spent = sum(r["cost"] or 0 for r in clients.Store().rows("probe:items"))
    print(f"  known {len(known)}, paraphrased {len(paraphrase)}, reversed {len(reverse)} "
          f"({sum(r['covered'] for r in reverse)} with the reverse already in training), unseen {len(unseen)}; "
          f"{spent:.4f} USD")


if __name__ == "__main__":
    main()
