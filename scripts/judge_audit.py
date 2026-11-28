"""A sample of the judge's verdicts to read by hand (the plan: 150 verdicts, spread over the systems).

  judge_audit.py sample     writes runs/analysis/judge_audit_sample.json: 10 verdicts from each of 15 systems,
                            drawn with a fixed seed, half of them where EM and the judge disagree when a
                            system has that many, since those are the verdicts that decide anything
  judge_audit.py score      reads runs/analysis/judge_audit_reading.json (our reading of each item: "agree" or
                            "disagree", with a note) and prints the agreement, overall and by verdict

The reading is done by us, item by item, against the gold answer and its aliases, before this script scores it.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import config, experiments  # noqa: E402

EVAL = config.RUNS / "eval"
OUT = config.RUNS / "analysis"
SYSTEMS = ["direct-haiku", "perfect-haiku", "group-haiku", "bm25-haiku-1N", "dense-haiku-1N", "agentic-haiku-1N",
           "memo-main-haiku", "single-main-haiku", "memo-zero-haiku", "e6-ties-haiku", "memo-main-sonnet",
           "memo-main-32b", "perfect-sonnet", "calib-authors-q25awq", "calib-authors-haiku"]


def sample() -> None:
    judge = json.loads((EVAL / "judge.json").read_text(encoding="utf-8"))
    rng = random.Random(config.SEED)
    items = []
    for tag in SYSTEMS:
        if not (EVAL / f"{tag}.jsonl").exists():
            print(f"  {tag}: no results, skipped")
            continue
        rows = [r for r in experiments.load(tag, EVAL) if judge.get(f"{tag}|{r['qid']}") is not None]
        split = [r for r in rows if bool(r["em"]) != judge[f"{tag}|{r['qid']}"]]
        agree = [r for r in rows if bool(r["em"]) == judge[f"{tag}|{r['qid']}"]]
        pick = rng.sample(split, min(5, len(split)))
        pick += rng.sample(agree, min(10 - len(pick), len(agree)))
        for r in pick:
            items.append({"system": tag, "qid": r["qid"], "question": r["question"], "golds": r["golds"],
                          "pred": r["answer"], "judge": judge[f"{tag}|{r['qid']}"], "em": bool(r["em"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "judge_audit_sample.json").write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  {len(items)} verdicts sampled from {len({i['system'] for i in items})} systems; "
          f"{sum(i['judge'] != i['em'] for i in items)} of them where EM and the judge disagree")


def score() -> None:
    items = json.loads((OUT / "judge_audit_sample.json").read_text(encoding="utf-8"))
    reading = json.loads((OUT / "judge_audit_reading.json").read_text(encoding="utf-8"))
    assert len(reading) == len(items), "one reading per sampled verdict"
    agree = sum(r["verdict"] == "agree" for r in reading)
    print(f"  we agree with the judge on {agree} of {len(items)} verdicts ({agree / len(items):.1%})")
    for v in (True, False):
        sub = [(i, r) for i, r in zip(items, reading) if i["judge"] == v]
        if sub:
            print(f"    judge said {'right' if v else 'wrong'}: we agree on {sum(r['verdict'] == 'agree' for _, r in sub)} of {len(sub)}")


if __name__ == "__main__":
    {"sample": sample, "score": score}[sys.argv[1]]()
