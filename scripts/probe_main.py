"""Question the served main Memory directly, with no Executive: what it knows, how it handles the same fact
asked in new words or turned around, and what it says about passages it never saw.

  probe_main.py --port 8101 --fingerprint <sha256 prefix of the served checkpoint>

Reads runs/probe/items.json (scripts/make_probe_items.py) and writes runs/probe/main_probe.json with every
answer and the summary. The Memory runs at its grounding temperature (0.1), as the protocol asks it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import clients, config, evaluate  # noqa: E402
from memokit.executive import helpers, protocol  # noqa: E402

ITEMS = config.RUNS / "probe" / "items.json"
OUT = config.RUNS / "probe" / "main_probe.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--fingerprint", required=True)
    ap.add_argument("--name", default="main")
    a = ap.parse_args()
    items = json.loads(ITEMS.read_text(encoding="utf-8"))
    ask = protocol.memory_oracle(clients.local_vllm(clients.Store(), a.port), a.name, a.fingerprint, "probe")
    known, para, rev, unseen = items["known"], items["paraphrase"], items["reverse"], items["unseen"]
    questions = [k["q"] for k in known] + [p["q"] for p in para] + [r["q"] for r in rev] + [u["q"] for u in unseen]
    with ThreadPoolExecutor(max_workers=16) as pool:
        answers = list(pool.map(lambda q: ask(q, "ground")[0], questions))
    k_ans = answers[:len(known)]
    p_ans = answers[len(known):len(known) + len(para)]
    r_ans = answers[len(known) + len(para):len(known) + len(para) + len(rev)]
    u_ans = answers[len(known) + len(para) + len(rev):]
    k_f1 = [evaluate.f1(x, [k["a"]]) for x, k in zip(k_ans, known)]
    p_f1 = [evaluate.f1(x, [known[p["i"]]["a"]]) for x, p in zip(p_ans, para)]
    r_f1 = [evaluate.f1(x, [r["a"]]) for x, r in zip(r_ans, rev)]
    by_step = defaultdict(lambda: {"known": [], "paraphrase": []})
    for f, k in zip(k_f1, known):
        by_step[k["step"]]["known"].append(f)
    for f, p in zip(p_f1, para):
        by_step[known[p["i"]]["step"]]["paraphrase"].append(f)

    def avg(x):
        return round(sum(x) / len(x), 3) if x else None

    covered = [f for f, r in zip(r_f1, rev) if r["covered"]]
    uncovered = [f for f, r in zip(r_f1, rev) if not r["covered"]]
    summary = {
        "known_f1": avg(k_f1), "known_n": len(known),
        "paraphrase_f1": avg(p_f1), "paraphrase_n": len(para),
        "paraphrase_f1_same_items_known": avg([k_f1[p["i"]] for p in para]),
        "by_step": {s: {"known_f1": avg(v["known"]), "paraphrase_f1": avg(v["paraphrase"])} for s, v in sorted(by_step.items())},
        "reverse_f1": avg(r_f1), "reverse_n": len(rev),
        "reverse_f1_covered": avg(covered), "reverse_covered_n": len(covered),
        "reverse_f1_uncovered": avg(uncovered), "reverse_uncovered_n": len(uncovered),
        "known_said_unknown": sum(helpers.is_unknown(x) for x in k_ans),
        "paraphrase_said_unknown": sum(helpers.is_unknown(x) for x in p_ans),
        "unseen_said_unknown": sum(helpers.is_unknown(x) for x in u_ans), "unseen_n": len(unseen),
    }
    detail = {"known": [dict(k, answer=x, f1=round(f, 3)) for k, x, f in zip(known, k_ans, k_f1)],
              "paraphrase": [dict(p, answer=x, f1=round(f, 3)) for p, x, f in zip(para, p_ans, p_f1)],
              "reverse": [dict(r, answer=x, f1=round(f, 3)) for r, x, f in zip(rev, r_ans, r_f1)],
              "unseen": [dict(u, answer=x) for u, x in zip(unseen, u_ans)]}
    OUT.write_text(json.dumps({"summary": summary, "detail": detail}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
