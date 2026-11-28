"""Pilot, part 3: every system once on the 20 pilot questions, through the tunnel to the GPU machine.

  pilot_eval.py --memories NAME:PORT:FINGERPRINT [...] [--embed-port P --rerank-port P]
                [--systems a,b,...] [--sonnet-n 5] [--threshold 0.1] [--probe] [--no-judge]

Systems (the main Executive is Claude Haiku 5.5): direct-haiku direct-32b direct-sonnet perfect-haiku
         group-haiku bm25-haiku dense-haiku agentic-haiku memo-<name>-haiku single-<name>-haiku
         memo-<first>-32b memo-<first>-sonnet
Results go to runs/pilot/eval/<system>.jsonl; the judge's verdicts to runs/pilot/eval/judge.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import clients, config, corpus, evaluate, experiments  # noqa: E402
from memokit.executive import helpers, protocol  # noqa: E402
from memokit.retrieval import agentic, bm25, dense  # noqa: E402

OUT = config.RUNS / "pilot" / "eval"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memories", nargs="*", default=[])
    ap.add_argument("--embed-port", type=int, default=0)
    ap.add_argument("--rerank-port", type=int, default=0)
    ap.add_argument("--systems", default="")
    ap.add_argument("--sonnet-n", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--probe-train", default="", help="training set the probe's known questions come from (default: the Memory's own name)")
    ap.add_argument("--no-judge", action="store_true")
    a = ap.parse_args()

    ids = corpus.load_author_ids()
    Q, P = corpus.build(corpus.load_dev(), ids)
    pilot = [Q[q] for q in corpus.pilot_sample(Q, ids)]
    pids = corpus.corpus(pilot, 1)
    texts = {p: P[p].render() for p in pids}
    store = clients.Store()
    hs = clients.qwen_api(store, max_inflight=12)
    claude = clients.ClaudeClient(store, max_inflight=32)   # his account allows 13,000 requests a minute
    # the main Executive is Claude Haiku 5.5 (decision D13); Qwen3-32B is the cross-family swap, Sonnet 5.5 the
    # stronger one
    ex = {"haiku": protocol.Executive(claude, config.HAIKU, "pilot:eval"),
          "32b": protocol.Executive(hs, config.Q32B, "pilot:eval"),
          "sonnet": protocol.Executive(claude, config.SONNET, "pilot:eval")}
    main_ex = ex["haiku"]

    systems: dict[str, tuple] = {}
    systems["direct-haiku"] = (lambda q: protocol.run_direct(q.question, main_ex), pilot)
    systems["direct-32b"] = (lambda q: protocol.run_direct(q.question, ex["32b"]), pilot)
    systems["direct-sonnet"] = (lambda q: protocol.run_direct(q.question, ex["sonnet"]), pilot[: a.sonnet_n])
    systems["perfect-haiku"] = (lambda q: protocol.run_read(q.question, main_ex, [texts[p] for p in q.evidence]), pilot)
    systems["group-haiku"] = (lambda q: protocol.run_read(q.question, main_ex,
                                                          [texts[p] for p in corpus.groups([q])[q.qid]]), pilot)
    ix = bm25.BM25([(p, texts[p]) for p in pids])
    systems["bm25-haiku"] = (lambda q: protocol.run_read(q.question, main_ex,
                                                         [texts[e] for e, _ in ix.search(q.question, config.RAG_TOP_K)]), pilot)
    if a.embed_port:
        servers = dense.DenseServers(store, a.embed_port, a.rerank_port, "embed", "rerank")
        dix = dense.DenseIndex([(p, texts[p]) for p in pids], servers, cache=config.RUNS / "index" / "pilot_1N.npy")
        systems["dense-haiku"] = (lambda q: protocol.run_read(q.question, main_ex,
                                                              [texts[e] for e, _ in dix.search(q.question, config.RAG_TOP_K)]), pilot)
        oracle = agentic.search_oracle(dix.search, texts, k=config.AGENTIC_TOP_K, threshold=a.threshold)
        systems["agentic-haiku"] = (lambda q: protocol.run_structured(q.question, main_ex, oracle, source="search"), pilot)
    mems = {}
    for spec in a.memories:
        name, port, fp = spec.split(":")
        mems[name] = protocol.memory_oracle(clients.local_vllm(store, int(port)), name, fp, "pilot:eval")
    for i, (name, oracle) in enumerate(mems.items()):
        systems[f"memo-{name}-haiku"] = (lambda q, o=oracle: protocol.run_structured(q.question, main_ex, o), pilot)
        systems[f"single-{name}-haiku"] = (lambda q, o=oracle: protocol.run_single(q.question, main_ex, o), pilot)
        if i == 0:
            systems[f"memo-{name}-32b"] = (lambda q, o=oracle: protocol.run_structured(q.question, ex["32b"], o), pilot)
            systems[f"memo-{name}-sonnet"] = (lambda q, o=oracle: protocol.run_structured(q.question, ex["sonnet"], o),
                                              pilot[: a.sonnet_n])

    chosen = [s for s in (a.systems.split(",") if a.systems else systems) if s]
    rows_all = {}
    for tag in chosen:
        fn, qs = systems[tag]
        rows_all[tag] = experiments.run(tag, qs, fn, OUT, workers=8 if "32b" in tag else 20)

    if a.probe and mems:
        probe(mems, Q, P, ids, pilot, store, a.probe_train)

    if not a.no_judge:
        items = [{"id": f"{tag}|{r['qid']}", "question": r["question"], "golds": r["golds"], "pred": r["answer"]}
                 for tag, rows in rows_all.items() for r in rows]
        verdicts = evaluate.judge(claude, items, "pilot:judge")
        old = json.loads((OUT / "judge.json").read_text(encoding="utf-8")) if (OUT / "judge.json").exists() else {}
        old.update(verdicts)
        (OUT / "judge.json").write_text(json.dumps(old, indent=1), encoding="utf-8")
        print(f"\n  {'system':<28} {'n':>3} {'EM':>6} {'F1':>6} {'judge':>6} {'agree':>6} {'usd/ans':>9} {'calls':>6}")
        for tag, rows in rows_all.items():
            s = experiments.summary(rows)
            v = [verdicts.get(f"{tag}|{r['qid']}") for r in rows]
            known = [x for x in v if x is not None]
            agree = sum(1 for r, x in zip(rows, v) if x is not None and x == bool(r["em"])) / max(1, len(known))
            print(f"  {tag:<28} {s['n']:>3} {s['em']:>6.3f} {s['f1']:>6.3f} {sum(known) / max(1, len(known)):>6.3f} "
                  f"{agree:>6.2f} {s['usd_mean']:>9.5f} {s['calls_mean']:>6.1f}")


def probe(mems, Q, P, ids, pilot, store, train_name: str = "") -> None:
    """What each Memory knows and what it invents: 40 questions taken from its own training pairs (it
    should answer them) and 40 dev questions about passages it never saw (it should say it does not know)."""
    pilot_pids = set(corpus.corpus(pilot, 1))
    rng = random.Random(config.SEED)
    unseen = [q for q in Q.values() if q.qid not in ids and not set(q.evidence) & pilot_pids
              and q.qid not in {p.qid for p in pilot}]
    unseen = rng.sample(unseen, 40)
    out = {}
    for name, oracle in mems.items():
        train = config.RUNS / "pilot" / "train" / f"{train_name or name}.jsonl"
        pairs = [json.loads(x) for x in train.read_text(encoding="utf-8").splitlines()]
        known = rng.sample([p for p in pairs if p["a"] != config.UNKNOWN], 40)
        k_ans = [oracle(p["q"], "ground")[0] for p in known]
        u_ans = [oracle(q.question, "ground")[0] for q in unseen]
        out[name] = {
            "known_f1": round(sum(evaluate.f1(x, [p["a"]]) for x, p in zip(k_ans, known)) / 40, 3),
            "known_said_unknown": sum(helpers.is_unknown(x) for x in k_ans),
            "unseen_said_unknown": sum(helpers.is_unknown(x) for x in u_ans),
            "unseen_examples": [(q.question, x) for q, x in zip(unseen[:5], u_ans[:5])]}
        print(f"  probe {name}: known F1 {out[name]['known_f1']}, known answered 'unknown' "
              f"{out[name]['known_said_unknown']}/40, unseen answered 'unknown' {out[name]['unseen_said_unknown']}/40")
    old = json.loads((OUT / "probe.json").read_text(encoding="utf-8")) if (OUT / "probe.json").exists() else {}
    old.update(out)
    (OUT / "probe.json").write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
