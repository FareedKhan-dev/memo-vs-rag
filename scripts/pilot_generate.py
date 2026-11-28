"""Pilot, part 1: the Generator over the pilot corpus (20 dev questions outside the authors' 1,000).

Runs each (model, Step 5 mode) setting into runs/pilot/synth/<model>-<mode>/ and prints what the pilot
must measure: pairs per document and per group, JSON validity, answer support and cost.
Usage: pilot_generate.py [setting ...]   settings: 32b-passes 32b-anchored flash-passes
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import clients, config, corpus  # noqa: E402
from memokit.synth import pipeline, steps  # noqa: E402

SETTINGS = {"32b-passes": (config.Q32B, "passes"), "32b-anchored": (config.Q32B, "anchored"),
            "flash-passes": (config.QFLASH, "passes")}


def main(names: list[str]) -> None:
    ids = corpus.load_author_ids()
    Q, P = corpus.build(corpus.load_dev(), ids)
    pilot = [Q[q] for q in corpus.pilot_sample(Q, ids)]
    pids = corpus.corpus(pilot, 1)
    groups = corpus.groups(pilot, 1)
    print(f"  pilot: {len(pilot)} questions, {len(pids)} passages, {len(groups)} groups", flush=True)
    store = clients.Store()
    hs = clients.qwen_api(store, max_inflight=8)
    summary = {}
    for name in names:
        model, mode = SETTINGS[name]
        run = f"pilot:gen:{name}"
        out = config.RUNS / "pilot" / "synth" / name
        gen = steps.Gen(hs, model, run)
        t0 = time.time()
        print(f"\n  ==== {name} ({model}, Step 5 {mode})", flush=True)
        stats = pipeline.generate(gen, P, pids, groups, out, workers=8, cross_mode=mode,
                                  log=lambda m: print(m, flush=True))
        rows = store.rows(run)
        stats["usd"] = round(sum(r["cost"] or 0 for r in rows), 4)
        stats["live_calls"] = sum(1 for r in rows if not r["cached"])
        stats["minutes"] = round((time.time() - t0) / 60, 1)
        stats["reasoning_tokens"] = sum(r.get("reasoning_tokens") or 0 for r in rows)
        stats["output_tokens"] = sum(r.get("completion_tokens") or 0 for r in rows)
        (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        summary[name] = stats
        print(f"  {name}: {stats['pairs']} pairs, by step {stats['by_step']}, {stats['usd']} USD, "
              f"{stats['minutes']} min, json first try {stats['json_first_try']}", flush=True)
    (config.RUNS / "pilot" / "synth" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or list(SETTINGS))
