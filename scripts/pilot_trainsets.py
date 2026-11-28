"""Pilot, part 2: the training sets for the pilot Memories, from the Generator's output.

  pass        Qwen3-32B pairs, Step 5 in passes, with the "I don't know" pairs
  passnoabst  the same set without its "I don't know" pairs (the abstention probe's control)
(Anchored Step 5 was dropped after its generation: fewer pairs at a higher cost, decision D19.)
Writes runs/pilot/train/<name>.jsonl (q and a only) and prints each set's make-up.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import config  # noqa: E402

SYNTH = config.RUNS / "pilot" / "synth"
OUT = config.RUNS / "pilot" / "train"


def read(name: str) -> list[dict]:
    return [json.loads(x) for x in (SYNTH / name / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"q": r["q"], "a": r["a"]}, ensure_ascii=False) + "\n")
    by = Counter(r["step"] for r in rows)
    words = sum(len(r["q"].split()) + len(r["a"].split()) for r in rows)
    print(f"  {name:<11} {len(rows):>6} pairs  {dict(sorted(by.items()))}  {words / len(rows):.1f} words per pair")


def main() -> None:
    rows = read("32b-passes")
    write("pass", rows)
    write("passnoabst", [r for r in rows if r["step"] != "unknown"])


if __name__ == "__main__":
    main()
