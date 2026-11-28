"""Run main-study systems on the test questions, and judge their answers.

  evaluate_main.py [--systems a,b,...] [--memory NAME:PORT:FINGERPRINT[:full|:e6] ...]
                   [--retrieval-port P --agentic 0N,1N,2N --threshold T] [--parallel K] [--no-judge]
  evaluate_main.py --judge-only

With no --systems, every system that can run with what is given (no-GPU systems always; Memory systems
for each --memory; agentic RAG for each --agentic corpus when --retrieval-port is given). K systems run at
once (default 4). Results go to runs/eval/<system>.jsonl. A system whose results file exists is skipped,
so a rerun only fills the gaps. The GPU stage passes --no-judge, and --judge-only later judges every
answer in runs/eval that has no verdict yet (runs/eval/judge.json), so the VM never waits on a batch.
Refuses to run before the hypotheses are sealed (notes/hypotheses.sha256).
"""

from __future__ import annotations

import argparse
import json
import sys

import httpx
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import clients, config, evaluate, experiments, study  # noqa: E402
from memokit.executive import protocol  # noqa: E402
from memokit.retrieval import dense  # noqa: E402

OUT = config.RUNS / "eval"
JUDGED = OUT / "judge.json"


def judge_missing(store: clients.Store) -> int:
    """Judge every saved answer that has no verdict yet, in one batch. Returns how many were judged."""
    old = json.loads(JUDGED.read_text(encoding="utf-8")) if JUDGED.exists() else {}
    items = []
    for f in sorted(OUT.glob("*.jsonl")):
        for r in experiments.load(f.stem, OUT):
            key = f"{f.stem}|{r['qid']}"
            if key not in old or old[key] is None:
                items.append({"id": key, "question": r["question"], "golds": r["golds"], "pred": r["answer"]})
    if not items:
        return 0
    verdicts = evaluate.judge(clients.ClaudeClient(store), items, "eval:judge")
    old.update(verdicts)
    JUDGED.write_text(json.dumps(old, indent=1), encoding="utf-8")
    return len(verdicts)


def served_here(port: int) -> list[str]:
    """The model ids the server behind local port PORT answers with (through the tunnel), or []."""
    try:
        return [m["id"] for m in httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=15).json()["data"]]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="")
    ap.add_argument("--memory", nargs="*", default=[])
    ap.add_argument("--retrieval-port", type=int, default=0)
    ap.add_argument("--agentic", default="1N", help="corpora for agentic RAG, comma separated")
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge-only", action="store_true")
    a = ap.parse_args()
    if not (config.NOTES / "hypotheses.sha256").exists():
        sys.exit("the hypotheses are not sealed yet (notes/hypotheses.sha256): no scored run before that")
    store = clients.Store()
    if a.judge_only:
        print(f"  judged {judge_missing(store)} answers", flush=True)
        return
    st = study.Study()
    ex = study.executives(store, "eval")
    systems = study.no_gpu_systems(st, ex)
    for spec in a.memory:
        parts = spec.split(":")
        name, port, fp = parts[:3]
        kind = parts[3] if len(parts) > 3 else "base"
        got = served_here(int(port))
        if name not in got:   # a server left from an earlier wave answered on this port once
            sys.exit(f"port {port} serves {got or 'nothing'}, not {name}: nothing was evaluated")
        oracle = protocol.memory_oracle(clients.local_vllm(store, int(port)), name, fp, "eval")
        if kind == "e6":
            systems.update(study.e6_system(st, ex, name, oracle))
        else:
            systems.update(study.memory_systems(st, ex, name, oracle, full=(kind == "full")))
    if a.retrieval_port:
        servers = dense.DenseServers(store, a.retrieval_port, a.retrieval_port, "embed", "rerank")
        for v in [x for x in a.agentic.split(",") if x]:
            dix = dense.DenseIndex(st.entries(v), servers, cache=config.RUNS / "index" / f"test_{v}.npy")
            systems.update(study.agentic_system(st, ex, dix.search, a.threshold, v))
    chosen = [s for s in (a.systems.split(",") if a.systems else systems) if s]
    unknown = [s for s in chosen if s not in systems]
    if unknown:
        sys.exit(f"unknown systems {unknown}; available: {sorted(systems)}")
    todo = []
    for tag in chosen:
        if (OUT / f"{tag}.jsonl").exists():
            print(f"  {tag}: already done, skipped", flush=True)
        else:
            todo.append(tag)

    def one(tag: str) -> str:
        fn, qs = systems[tag]
        # the Qwen3-32B Executive shares the Qwen API's rate limit of about 1.2 calls a second
        experiments.run(tag, qs, fn, OUT, workers=8 if "32b" in tag else 24,
                        log=lambda m: print(m, flush=True))
        return tag

    # the slow systems first, so they do not hold the end of the run
    todo.sort(key=lambda t: (0 if "32b" in t else 1 if "sonnet" in t else 2 if t.startswith(("memo", "e6", "agentic")) else 3))
    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as pool:
        done = list(pool.map(one, todo))
    print(f"  finished {len(done)} systems: {', '.join(done)}", flush=True)
    if done and not a.no_judge:
        print(f"  judged {judge_missing(store)} answers", flush=True)


if __name__ == "__main__":
    main()
