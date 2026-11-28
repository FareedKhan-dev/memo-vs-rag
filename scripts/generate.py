"""The Generator over the 200 test questions' corpora: the data every main Memory learns from.

  generate.py base                            Steps 1-4 over the 1N corpus (the same for every Step 5 mode)
  generate.py main  --mode anchored|passes    Step 5 over the paper's per-question groups, from base
  generate.py zero  --mode ...                0N corpus (evidence only), Step 5 over evidence-only groups
  generate.py corpus --mode ...               Step 5 over the label-free groups (E5)
Writes runs/synth/<name>/; resumable, since every model call is cached. The GPU and the Qwen API
together are capped at config.CLOUD_TOTAL_USD by the client itself.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import clients, config, corpus  # noqa: E402
from memokit.synth import pipeline, steps  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["base", "main", "zero", "corpus"])
    ap.add_argument("--mode", choices=["anchored", "passes"], default="passes")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    ids = corpus.load_author_ids()
    Q, P = corpus.build(corpus.load_dev(), ids)
    test = [Q[q] for q in corpus.stratified(list(ids), 200, config.SAMPLE_SEED)]
    store = clients.Store()
    hs = clients.qwen_api(store, max_inflight=a.workers)
    run = f"gen:{a.which}"
    gen = steps.Gen(hs, config.Q32B, run)
    out = config.RUNS / "synth" / a.which
    t0 = time.time()
    log = lambda m: print(m, flush=True)
    base = config.RUNS / "synth" / "base"
    if a.which == "base":
        stats = pipeline.generate(gen, P, corpus.corpus(test, 1), {}, out, workers=a.workers, stop_after_4=True, log=log)
    elif a.which == "main":
        stats = pipeline.step5_only(gen, P, base, corpus.corpus(test, 1), corpus.groups(test, 1), out,
                                    workers=a.workers, cross_mode=a.mode, cross_passes=6, log=log)
    elif a.which == "zero":
        stats = pipeline.step5_only(gen, P, base, corpus.corpus(test, 0), corpus.groups(test, 0), out,
                                    workers=a.workers, cross_mode=a.mode, cross_passes=6, log=log)
    else:
        sel = json.loads((config.RUNS / "groups" / "test_corpus_groups_selected.json").read_text(encoding="utf-8"))
        stats = pipeline.step5_only(gen, P, base, corpus.corpus(test, 1), sel, out,
                                    workers=a.workers, cross_mode=a.mode, cross_passes=6, log=log)
    rows = store.rows(run)
    stats.update(usd=round(sum(r["cost"] or 0 for r in rows), 4), minutes=round((time.time() - t0) / 60, 1),
                 live_calls=sum(1 for r in rows if not r["cached"]))
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"  {a.which}: {stats.get('pairs', stats.get('verified'))} pairs, {stats['usd']} USD, {stats['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
