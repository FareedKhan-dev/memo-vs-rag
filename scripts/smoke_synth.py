"""A first real look at the Generator: one pilot question's group through all five steps, per model.

Usage: smoke_synth.py [model ...]   (default: both Qwen API candidates)
Writes runs/smoke/<model>/ and prints the step counts, a sample from each step and the cost.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import clients, config, corpus  # noqa: E402
from memokit.synth import pipeline, steps  # noqa: E402


def main(models: list[str]) -> None:
    ids = corpus.load_author_ids()
    Q, P = corpus.build(corpus.load_dev(), ids)
    qid = corpus.pilot_sample(Q, ids)[0]
    q = Q[qid]
    group = corpus.groups([q])[qid]
    print(f"  pilot question {qid}: {q.question!r} -> {q.answer!r}")
    for pid in group:
        tag = "evidence" if pid in q.evidence else "distractor"
        print(f"    {tag:<10} {P[pid].title!r}: {P[pid].text[:90]!r}")
    store = clients.Store()
    hs = clients.qwen_api(store, max_inflight=8)
    for model in models:
        run = f"smoke:{model.split('/')[-1]}"
        out = config.RUNS / "smoke" / model.split("/")[-1]
        gen = steps.Gen(hs, model, run)
        print(f"\n  ==== {model}")
        stats = pipeline.generate(gen, P, group, {qid: group}, out, workers=8)
        rows = [json.loads(x) for x in (out / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
        for step in ("1a", "1b", "2", "4", "5", "unknown"):
            sample = [r for r in rows if r["step"] == step][:3]
            for r in sample:
                print(f"    [{step:>7}] Q: {r['q']}\n              A: {r['a'][:160]}")
        spent = store.spent("qwen-api", run)
        reasoning = sum((r.get("reasoning_tokens") or 0) for r in store.rows(run))
        out_tok = sum((r.get("completion_tokens") or 0) for r in store.rows(run))
        print(f"  calls {sum(stats['calls'].values())}, json on first try {stats['json_first_try']}")
        print(f"  cost {spent:.4f} USD, output tokens {out_tok} (reasoning {reasoning})")


if __name__ == "__main__":
    main(sys.argv[1:] or [config.QFLASH, config.Q32B])
