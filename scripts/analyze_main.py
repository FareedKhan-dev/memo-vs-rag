"""The main study's results: every system's scores, and a verdict for each sealed hypothesis.

  analyze_main.py

Reads runs/eval/*.jsonl, runs/eval/judge.json and runs/index/near_copy.json, applies the rules sealed in
notes/hypotheses.md (with notes/hypotheses_erratum.md for H5b), and writes runs/analysis/main.json. A
hypothesis whose systems have not run yet is reported as "not run yet". EM decides every contrast; F1
and judge accuracy are printed beside it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import config, evaluate, experiments, study  # noqa: E402

EVAL = config.RUNS / "eval"
OUT = config.RUNS / "analysis" / "main.json"


def load_all() -> tuple[dict[str, dict[str, dict]], dict]:
    judge = json.loads((EVAL / "judge.json").read_text(encoding="utf-8")) if (EVAL / "judge.json").exists() else {}
    runs = {}
    for f in sorted(EVAL.glob("*.jsonl")):
        runs[f.stem] = {r["qid"]: r for r in experiments.load(f.stem, EVAL)}
    return runs, judge


def table(runs: dict, judge: dict) -> list[dict]:
    rows = []
    for tag, by in runs.items():
        rs = list(by.values())
        s = experiments.summary(rs)
        v = [judge.get(f"{tag}|{q}") for q in by]
        known = [x for x in v if x is not None]
        rows.append({"system": tag, "n": s["n"], "em": round(s["em"], 4), "f1": round(s["f1"], 4),
                     "judge": round(sum(known) / len(known), 4) if known else None, "judged": len(known),
                     "failed": s["failed"], "calls": round(s["calls_mean"], 1), "usd": round(s["usd_mean"], 6),
                     "seconds": round(s["seconds_median"], 1)})
    return rows


def paired(runs: dict, a: str, b: str, qids: list[str], metric: str = "em") -> dict | None:
    if a not in runs or b not in runs:
        return None
    x = [float(runs[a][q][metric]) for q in qids]
    y = [float(runs[b][q][metric]) for q in qids]
    return {"a": a, "b": b, **evaluate.paired_bootstrap(x, y), "mcnemar": evaluate.mcnemar_exact(x, y)}


def did(runs: dict, a1: str, a2: str, b1: str, b2: str, qids: list[str]) -> dict | None:
    """Difference in differences per question: (a1 - a2) - (b1 - b2), bootstrapped over questions."""
    if not all(t in runs for t in (a1, a2, b1, b2)):
        return None
    x = [float(runs[a1][q]["em"]) - float(runs[a2][q]["em"]) for q in qids]
    y = [float(runs[b1][q]["em"]) - float(runs[b2][q]["em"]) for q in qids]
    return {"terms": [a1, a2, b1, b2], **evaluate.paired_bootstrap(x, y)}


def verdict_above(c: dict | None, threshold: float = 0.0) -> str:
    """met: difference at least `threshold` and interval above 0; unresolved: interval spans 0."""
    if c is None:
        return "not run yet"
    if c["low"] > 0 and c["diff"] >= threshold:
        return "met"
    if c["low"] > 0:
        return "not met (positive, but below the threshold)"
    if c["high"] < 0:
        return "not met (the opposite holds)"
    return "unresolved"


def main() -> None:
    st = study.Study()
    runs, judge = load_all()
    all200 = [q.qid for q in st.test]
    swap = [q.qid for q in st.subset(study.SWAP_SONNET_N)]
    res = {"systems": table(runs, judge), "hypotheses": {}}
    H = res["hypotheses"]
    c = paired(runs, "memo-main-haiku", "direct-haiku", all200)
    H["H1"] = {"contrast": c, "verdict": verdict_above(c, 0.15)}
    c = paired(runs, "memo-main-haiku", "agentic-haiku-1N", all200)
    H["H2"] = {"contrast": c, "verdict": verdict_above(c)}
    c = paired(runs, "memo-main-haiku", "dense-haiku-1N", all200)
    H["H3"] = {"contrast": c, "verdict": verdict_above(c, 0.05)}
    c = did(runs, "dense-haiku-0N", "dense-haiku-1N", "memo-zero-haiku", "memo-main-haiku", all200)
    H["H4"] = {"contrast": c, "verdict": verdict_above(c)}
    c = paired(runs, "memo-main-sonnet", "memo-main-haiku", swap)
    H["H5a"] = {"contrast": c, "verdict": verdict_above(c, 0.05)}
    c = did(runs, "memo-main-sonnet", "direct-sonnet", "memo-main-haiku", "direct-haiku", swap)
    # sealed measure: Sonnet's gain minus Haiku's gain; the claim (less for Sonnet) holds below 0 (erratum)
    H["H5b"] = {"contrast": c, "verdict": ("not run yet" if c is None else "met" if c["high"] < 0 else
                                          "not met (the Memory adds more to Sonnet)" if c["low"] > 0 else "unresolved")}
    c1 = paired(runs, "e6-ties-haiku", "e6-ascoded-haiku", all200)
    c2 = paired(runs, "memo-main-haiku", "e6-ties-haiku", all200)
    c3 = paired(runs, "memo-main-haiku", "e6-ascoded-haiku", all200)
    if None in (c1, c2, c3):
        v6 = "not run yet"
    else:
        v6 = "met" if (c1["low"] > 0 and c2["low"] > 0 and c3["low"] > 0) else (
            "unresolved" if c1["low"] <= 0 <= c1["high"] else "not met")
    H["H6"] = {"described_vs_coded": c1, "union_vs_ties": c2, "union_vs_coded": c3, "verdict": v6}
    if "calib-authors-q25awq" in runs:
        v = [judge.get(f"calib-authors-q25awq|{q}") for q in all200]
        known = [x for x in v if x is not None]
        acc = sum(known) / len(known) if known else None
        H["H7"] = {"judge_accuracy": acc, "judged": len(known), "paper": 0.429,
                   "verdict": "not judged yet" if acc is None else "met" if abs(acc - 0.429) <= 0.07 else "not met"}
    else:
        H["H7"] = {"verdict": "not run yet"}
    near = config.RUNS / "index" / "near_copy.json"
    if near.exists() and "memo-main-haiku" in runs:
        nc = json.loads(near.read_text(encoding="utf-8"))["near"]
        gold = {q.qid: q.answers for q in st.test}
        copy = {q: any(n["sim"] >= 0.9 and any(evaluate.normalize(g) and evaluate.normalize(g) in evaluate.normalize(n["a"])
                                               for g in gold[q]) for n in nc[q])
                for q in all200}
        with_c = [runs["memo-main-haiku"][q]["em"] for q in all200 if copy[q]]
        without = [runs["memo-main-haiku"][q]["em"] for q in all200 if not copy[q]]
        a = sum(with_c) / len(with_c) if with_c else None
        b = sum(without) / len(without) if without else None
        H["H8"] = {"with_copy": {"n": len(with_c), "em": a}, "without_copy": {"n": len(without), "em": b},
                   "verdict": "unresolved (no question has a near copy)" if a is None else
                   "met" if abs(a - b) <= 0.10 else "not met"}
    else:
        H["H8"] = {"verdict": "not run yet"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"  {'system':<26}{'n':>5}{'EM':>8}{'F1':>8}{'judge':>8}{'failed':>8}{'calls':>7}{'USD/ans':>10}")
    print("  " + "-" * 78)
    for r in sorted(res["systems"], key=lambda r: -r["em"]):
        j = f"{r['judge']:.3f}" if r["judge"] is not None else "   -"
        print(f"  {r['system']:<26}{r['n']:>5}{r['em']:>8.3f}{r['f1']:>8.3f}{j:>8}{r['failed']:>8}{r['calls']:>7.1f}{r['usd']:>10.5f}")
    print()
    for h, d in H.items():
        c = d.get("contrast") or d.get("described_vs_coded")
        extra = f"  diff {c['diff']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}]" if c else ""
        print(f"  {h:<4} {d['verdict']}{extra}")


if __name__ == "__main__":
    main()
