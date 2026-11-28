"""The study scripts' own rules: training sets wait for finished Generator runs and are written whole, and the
sealed verdict rules read intervals the way notes/hypotheses.md and its erratum say."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_trainsets_reads_only_finished_generator_runs(tmp_path):
    ts = load("trainsets")
    ts.SYNTH = tmp_path
    (tmp_path / "main").mkdir()
    (tmp_path / "main" / "pairs.jsonl").write_text(json.dumps({"q": "Who?", "a": "A", "step": "1a"}) + "\n", encoding="utf-8")
    assert ts.read("main") == []                       # pairs written, but the run has not finished
    (tmp_path / "main" / "stats.json").write_text("{}", encoding="utf-8")
    assert [r["q"] for r in ts.read("main")] == ["Who?"]
    assert ts.read("zero") == []                       # never started


def test_verdicts_follow_the_sealed_rules():
    am = load("analyze_main")
    c = lambda d, lo, hi: {"diff": d, "low": lo, "high": hi}
    assert am.verdict_above(None) == "not run yet"
    assert am.verdict_above(c(0.20, 0.12, 0.28), 0.15) == "met"
    assert am.verdict_above(c(0.10, 0.04, 0.16), 0.15).startswith("not met (positive")
    assert am.verdict_above(c(-0.10, -0.16, -0.04)) == "not met (the opposite holds)"
    assert am.verdict_above(c(0.03, -0.02, 0.08)) == "unresolved"
