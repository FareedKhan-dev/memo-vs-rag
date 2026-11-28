"""The training sets of the main Memories, all cut from the Generator's output (no new model calls).

  main     every pair of runs/synth/main (1N corpus, per-question groups)
  zero     runs/synth/zero (0N corpus)
  corpus   runs/synth/corpus (label-free groups, E5)
  nostep5  main without its Step 5 pairs (E7)
  halfA    main restricted to half A: its passages' Steps 1-4 pairs, its groups' Step 5 pairs, its unknowns
  halfB    the same for half B. The halves share no passage, so halfA + halfB is exactly main (the union).
Writes runs/train/<name>.jsonl with q and a, and runs/train/sets.json with each set's make-up. It can run
after each Generator stage: a set whose Generator run has not finished (no stats.json yet) is skipped, and
every file is written under a temporary name and then renamed, so a reader never sees half a file.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import config, corpus  # noqa: E402

SYNTH = config.RUNS / "synth"
OUT = config.RUNS / "train"


def read(name: str) -> list[dict]:
    """A Generator output, once its run has finished (stats.json is written last)."""
    p = SYNTH / name / "pairs.jsonl"
    if not (SYNTH / name / "stats.json").exists() or not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    ids = corpus.load_author_ids()
    Q, P = corpus.build(corpus.load_dev(), ids)
    test = [Q[q] for q in corpus.stratified(list(ids), 200, config.SAMPLE_SEED)]
    half_a, half_b = corpus.halves(test)
    main_rows = read("main")
    sets = {"main": main_rows, "zero": read("zero"), "corpus": read("corpus"),
            "nostep5": [r for r in main_rows if r["step"] != "5"]}
    for name, qids in (("halfA", half_a), ("halfB", half_b)):
        pids = set(corpus.corpus([Q[q] for q in qids], 1))
        keep = set(qids)
        sets[name] = [r for r in main_rows if (r["step"] in ("1a", "1b", "2", "4") and r["origin"] in pids)
                      or (r["step"] == "5" and r["origin"] in keep)
                      or (r["step"] == "unknown" and r["origin"].split(":", 1)[1] in keep)]
    if main_rows:
        assert len(sets["halfA"]) + len(sets["halfB"]) == len(main_rows), "the halves must add up to main"
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, rows in sets.items():
        if not rows:
            continue
        tmp = OUT / f"{name}.jsonl.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"q": r["q"], "a": r["a"]}, ensure_ascii=False) + "\n")
        os.replace(tmp, OUT / f"{name}.jsonl")
        info[name] = {"pairs": len(rows), "by_step": dict(sorted(Counter(r["step"] for r in rows).items()))}
        print(f"  {name:<8} {len(rows):>7} pairs  {info[name]['by_step']}")
    info["halves"] = {"A": half_a, "B": half_b}
    tmp = OUT / "sets.json.tmp"
    tmp.write_text(json.dumps(info, indent=1), encoding="utf-8")
    os.replace(tmp, OUT / "sets.json")


if __name__ == "__main__":
    main()
