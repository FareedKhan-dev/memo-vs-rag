"""Running a system over a question set, scoring it, and summarising what it cost.

A system is any function from a Question to a protocol result (see executive.protocol). Results are
saved one JSON line per question under runs/, with the question id, the gold answers, exact match and
F1, so every later table and figure reads from those files.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from typing import Callable

from . import evaluate
from .clients import AccessDenied, BudgetExceeded, Stopped
from .corpus import Question

# a cap, the STOP file or a refused key ends the whole run with nothing saved: the cache keeps every call
# already made, and a results file full of unsent questions would be mistaken for a finished run
HALT = (BudgetExceeded, Stopped, AccessDenied)


def run(tag: str, questions: list[Question], answer: Callable[[Question], dict], out_dir: Path,
        workers: int = 16, log=print) -> list[dict]:
    def one(q: Question) -> dict:
        try:
            r = answer(q)
        except HALT:
            raise
        except Exception as e:  # a crash counts as a failed answer, scored wrong, and is reported
            r = {"question": q.question, "answer": "", "failed": True, "error": f"{type(e).__name__}: {e}"[:300],
                 "trace": [], "meter": {"calls": {}, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0, "usd": 0}}
        golds = q.answers
        return {"qid": q.qid, "hops": q.hops, "golds": golds, **r,
                "em": evaluate.em(r["answer"], golds), "f1": round(evaluate.f1(r["answer"], golds), 4)}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, questions))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = summary(rows)
    log(f"  {tag:<28} EM {s['em']:.3f}  F1 {s['f1']:.3f}  failed {s['failed']}  "
        f"calls/answer {s['calls_mean']:.1f}  usd/answer {s['usd_mean']:.5f}  s/answer {s['seconds_median']:.1f}")
    return rows


def load(tag: str, out_dir: Path) -> list[dict]:
    with open(out_dir / f"{tag}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def summary(rows: list[dict]) -> dict:
    calls = [sum(r["meter"]["calls"].values()) for r in rows]
    return {"n": len(rows), "em": mean(r["em"] for r in rows), "f1": mean(r["f1"] for r in rows),
            "failed": sum(1 for r in rows if r.get("failed")),
            "calls_mean": mean(calls), "usd_mean": mean(r["meter"]["usd"] for r in rows),
            "usd_total": sum(r["meter"]["usd"] for r in rows),
            "prompt_tokens_mean": mean(r["meter"]["prompt_tokens"] for r in rows),
            "completion_tokens_mean": mean(r["meter"]["completion_tokens"] for r in rows),
            "seconds_median": median(r["meter"]["seconds"] for r in rows)}
