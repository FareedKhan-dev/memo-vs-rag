"""Scoring: MuSiQue's exact match and F1, an LLM judge as a second opinion, and paired statistics.

Exact match and F1 use the normalisation of MuSiQue's official scorer (the SQuAD one): lower case,
punctuation and the articles a, an, the removed, whitespace collapsed. Each prediction is scored against
the gold answer and every alias, and the best score counts. The same rule scores every system, and a
system that failed to answer scores zero.
"""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter

from . import clients, config


def normalize(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(pred: str, golds: list[str]) -> float:
    p = normalize(pred)
    return float(any(p == normalize(g) for g in golds))


def f1(pred: str, golds: list[str]) -> float:
    best = 0.0
    pt = normalize(pred).split()
    for g in golds:
        gt = normalize(g).split()
        common = Counter(pt) & Counter(gt)
        same = sum(common.values())
        if not pt or not gt:
            best = max(best, float(pt == gt))
            continue
        if same == 0:
            continue
        prec, rec = same / len(pt), same / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


JUDGE = """You grade answers to questions against the correct answers.

A prediction is correct when it names the same entity, date, number, place or fact as one of the correct answers, even if the wording differs (an alias, a fuller or shorter form of the same name, a different date format). Extra harmless detail is fine. A prediction that names something else, hedges between several options, or is empty is incorrect.

Answer with JSON only: {"correct": true or false}"""
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["correct"],
                "properties": {"correct": {"type": "boolean"}}}


def judge_items(rows: list[dict]) -> list[tuple[str, str, list[dict]]]:
    """Batch items for the judge: (custom id, system, messages). Each row holds id, question, golds, pred."""
    items = []
    for r in rows:
        user = (f"Question: {r['question']}\nCorrect answers: {' | '.join(r['golds'])}\n"
                f"Prediction: {r['pred'] or '(empty)'}")
        items.append((r["id"], JUDGE, [{"role": "user", "content": user}]))
    return items


def judge(claude: clients.ClaudeClient, rows: list[dict], run: str) -> dict[str, bool | None]:
    """The judge's verdicts through the Batch API (half price). An empty prediction is wrong without asking.
    A failed judgement is None, never silently counted as wrong."""
    out = {r["id"]: False for r in rows if not (r["pred"] or "").strip()}
    todo = [r for r in rows if (r["pred"] or "").strip()]
    replies = claude.batch(config.HAIKU, judge_items(todo), role="judge", run=run, max_tokens=64,
                           schema=JUDGE_SCHEMA) if todo else {}
    for r in todo:
        rep = replies.get(r["id"])
        verdict = None
        if rep is not None and rep.ok:
            try:
                verdict = bool(clients.extract_json(rep.text)["correct"])
            except (ValueError, KeyError, TypeError):
                verdict = None
        out[r["id"]] = verdict
    return out


def paired_bootstrap(a: list[float], b: list[float], n: int = 10000, seed: int = config.SEED) -> dict:
    """Mean of a - b over the same questions, with a 95% interval from resampling questions."""
    assert len(a) == len(b) and a
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    m = len(d)
    means = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return {"diff": sum(d) / m, "low": means[int(0.025 * n)], "high": means[int(0.975 * n) - 1], "n": m}


def mcnemar_exact(a: list[float], b: list[float]) -> dict:
    """Exact two-sided McNemar test on paired pass/fail outcomes (a pass is a score of 1)."""
    fixed = sum(1 for x, y in zip(a, b) if x >= 1 and y < 1)
    broken = sum(1 for x, y in zip(a, b) if y >= 1 and x < 1)
    m = fixed + broken
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, i) for i in range(min(fixed, broken) + 1)) / 2 ** m)
    return {"a_only": fixed, "b_only": broken, "p": p, "n": len(a)}
