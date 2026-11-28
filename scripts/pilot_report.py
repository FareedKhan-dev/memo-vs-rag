"""The pilot's measurements in one place, for the decisions that follow it: runs/pilot/report.md.

Reads the Generator's stats, the training logs pulled from the VM (if any), every system's results and
the judge's verdicts, the abstention probe, and the ledgers.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import config, experiments, gpu  # noqa: E402

PILOT = config.RUNS / "pilot"


def table(rows: list[list], head: list[str]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    parts = ["# Pilot report (20 MuSiQue dev questions outside the authors' 1,000)\n"]
    gen_rows = []
    for name in ("32b-passes", "32b-anchored"):
        p = PILOT / "synth" / name / "stats.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        rows = [json.loads(x) for x in (PILOT / "synth" / name / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
        sup = [r["support"] for r in rows if r.get("support") is not None]
        gen_rows.append([name, s["pairs"], s["by_step"].get("5", 0), round(s["by_step"].get("5", 0) / max(1, s["groups"]), 1),
                         s["by_step"].get("unknown", 0), round(mean(sup), 3) if sup else "",
                         round(sum(1 for x in sup if x < 0.5) / max(1, len(sup)), 3),
                         min(s["json_first_try"].values()) if s.get("json_first_try") else "", s.get("usd", "")])
    parts.append("## Generator (Qwen3-32B, no thinking)\n\n" + table(
        gen_rows, ["setting", "pairs", "Step 5 pairs", "per group", "unknown", "mean support", "support < 0.5",
                   "worst JSON first try", "USD"]))

    ev = PILOT / "eval"
    judge = json.loads((ev / "judge.json").read_text(encoding="utf-8")) if (ev / "judge.json").exists() else {}
    sys_rows = []
    for f in sorted(ev.glob("*.jsonl")):
        tag = f.stem
        rows = experiments.load(tag, ev)
        s = experiments.summary(rows)
        v = [judge.get(f"{tag}|{r['qid']}") for r in rows]
        known = [x for x in v if x is not None]
        sys_rows.append([tag, s["n"], round(s["em"], 3), round(s["f1"], 3),
                         round(sum(known) / len(known), 3) if known else "", s["failed"],
                         round(s["calls_mean"], 1), round(s["usd_mean"], 5), round(s["seconds_median"], 1)])
    if sys_rows:
        parts.append("## Systems on the 20 pilot questions\n\n" + table(
            sys_rows, ["system", "n", "EM", "F1", "judge", "failed", "calls/answer", "USD/answer", "s/answer"]))
    if (ev / "probe.json").exists():
        pr = json.loads((ev / "probe.json").read_text(encoding="utf-8"))
        parts.append("## Abstention probe\n\n" + table(
            [[k, v["known_f1"], v["known_said_unknown"], v["unseen_said_unknown"]] for k, v in pr.items()],
            ["Memory", "known F1 (40)", "known said unknown", "unseen said unknown (40)"]))
    st = PILOT / "gpu_phase.json"
    if st.exists():
        g = json.loads(st.read_text(encoding="utf-8"))
        parts.append("## GPU\n\n```\n" + json.dumps({k: g[k] for k in g if k != "done"}, indent=1)[:3000] + "\n```")
    con = sqlite3.connect(str(config.RUNS / "models.sqlite"))
    spend = dict(con.execute("SELECT provider, ROUND(SUM(cost), 4) FROM ledger GROUP BY provider").fetchall())
    parts.append(f"## Spend so far\n\n- GPU and Qwen API: GPU {gpu.spent():.3f} USD + per-token API {spend.get('qwen-api', 0)} USD "
                 f"(cap {config.CLOUD_TOTAL_USD} together)\n- Claude: {spend.get('claude', 0)} USD (cap {config.CLAUDE_BUDGET_USD})")
    (PILOT / "report.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print("\n\n".join(parts))


if __name__ == "__main__":
    main()
