"""The Generator end to end: Steps 1 to 5 over a corpus, then the checks that decide what the Memory learns.

Each step's output is saved as JSON lines under the run folder, and every model call is cached, so a
second run of the same corpus costs nothing and reproduces the same pairs.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import config
from ..corpus import Passage
from . import schemas, steps

BATCH = 10  # pairs per self-containment check, each from a different source


def _pmap(fn, items, workers):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


def _save(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def mixed_batches(items: list[dict], size: int = BATCH, seed: int = config.SEED) -> list[list[dict]]:
    """Batches in which no two items share a source, so no item can borrow context from another."""
    by_src = defaultdict(list)
    for it in items:
        by_src[it["origin"]].append(it)
    rng = random.Random(seed)
    queues = list(by_src.values())
    for q in queues:
        rng.shuffle(q)
    rng.shuffle(queues)
    batches, current, used = [], [], set()
    while any(queues):
        for q in queues:
            if not q:
                continue
            if q[0]["origin"] in used:
                continue
            current.append(q.pop(0))
            used.add(current[-1]["origin"])
            if len(current) == size:
                batches.append(current)
                current, used = [], set()
        if current and all(not q or q[0]["origin"] in used for q in queues):
            batches.append(current)
            current, used = [], set()
    if current:
        batches.append(current)
    return batches


def screen(gen: steps.Gen, pairs: list[dict], workers: int) -> tuple[list[dict], list[dict]]:
    """Self-containment verdicts for many pairs: (passed, failed with the reason in `missing`)."""
    items = [{**p, "id": i} for i, p in enumerate(pairs)]
    verdicts = {}
    for part in _pmap(lambda b: steps.check(gen, [{"id": it["id"], "q": it["q"], "a": it["a"]} for it in b]),
                      mixed_batches(items), workers):
        verdicts.update(part)
    ok, bad = [], []
    for it in items:
        good, missing = verdicts.get(it["id"], (False, "no verdict"))
        row = {k: v for k, v in it.items() if k != "id"}
        (ok if good else bad).append(row if good else {**row, "missing": missing})
    return ok, bad


def proper_names(texts: list[str]) -> set[str]:
    """Words the corpus only ever writes with a capital: a simple, language-free sign of a name."""
    caps, lows = set(), set()
    for t in texts:
        for w in re.findall(r"[A-Za-z][\w'-]{3,}", t):
            (caps if w[0].isupper() else lows).add(w)
    return {w for w in caps if w.lower() not in {x.lower() for x in lows}}


REWRITE_ROUNDS = 3


def rewrite_rounds(gen: steps.Gen, passages: dict[str, Passage], failing: list[dict], workers: int,
                   rounds: int = REWRITE_ROUNDS) -> list[dict]:
    """Step 3's rewrites, in rounds: each round rewrites all of one document's failing pairs in one call,
    then checks the rewrites in mixed batches like every other pair. Pairs that still fail go to the next
    round with what the check now says is missing; after `rounds` they are dropped."""
    fixed = []
    for rnd in range(rounds):
        if not failing:
            break
        by_doc = defaultdict(list)
        for i, p in enumerate(failing):
            by_doc[p["origin"]].append((i, p))
        docs = sorted(by_doc)
        outs = _pmap(lambda d: steps.rewrite_many(gen, passages[d], [{"id": i, **p} for i, p in by_doc[d]], rnd),
                     docs, workers)
        candidates, carried = [], []
        for d, out in zip(docs, outs):
            for i, p in by_doc[d]:
                if i in out:
                    candidates.append({**{k: v for k, v in p.items() if k != "missing"}, **out[i], "rewritten": rnd + 1})
                else:
                    carried.append(p)
        ok, bad = screen(gen, candidates, workers)
        fixed += ok
        failing = bad + carried
    return fixed


def invented_names_clear(q: str, corpus_text: str, names: set[str]) -> bool:
    """True when an "I don't know" question names nothing the corpus knows: no capitalised run of the
    question occurs in the corpus, and no word of it is one of the corpus's own names."""
    words = [re.sub(r"[^\w'-]", "", w) for w in q.rstrip("?").split()[1:]]
    if any(w in names for w in words):
        return False
    runs, cur = [], []
    for w in words:
        if w[:1].isupper():
            cur.append(w)
        elif cur:
            runs.append(" ".join(cur))
            cur = []
    if cur:
        runs.append(" ".join(cur))
    return not any(len(r) > 3 and r.lower() in corpus_text for r in runs)


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def step5_only(gen: steps.Gen, passages: dict[str, Passage], base_dir: Path, pids: list[str],
               groups: dict[str, list[str]], out_dir: Path, *, workers: int = 16, unknown_share: float = 0.05,
               cross_mode: str = "passes", cross_passes: int = 3, log=print) -> dict:
    """Steps 1 to 4 reused from an earlier run over a superset of passages (`base_dir`), then Step 5,
    the unknowns and the final checks for a new set of passages and groups. The 0N corpus and the
    corpus-built groups use this, so no document is paid for twice."""
    keep = set(pids)
    verified, surfaced = defaultdict(list), defaultdict(list)
    for p in _read(base_dir / "step3.jsonl"):
        if p["origin"] in keep:
            verified[p["origin"]].append(p)
    for p in _read(base_dir / "step4.jsonl"):
        if p["origin"] in keep:
            surfaced[p["origin"]].append(p)
    log(f"  reused   {sum(map(len, verified.values()))} verified and {sum(map(len, surfaced.values()))} "
        f"surfaced pairs for {len(keep)} documents from {base_dir.name}")
    return _finish(gen, passages, pids, groups, out_dir, verified, surfaced, workers, unknown_share,
                   cross_mode, cross_passes, log, extra={})


def generate(gen: steps.Gen, passages: dict[str, Passage], pids: list[str], groups: dict[str, list[str]],
             out_dir: Path, *, workers: int = 16, unknown_share: float = 0.05, cross_passes: int = 3,
             cross_mode: str = "passes", stop_after_4: bool = False, log=print) -> dict:
    """Write the training pairs for the passages `pids`, with Step 5 over `groups` (group id -> pids).
    `cross_mode` is "passes" (Algorithm 1 as written) or "anchored" (closer to the authors' density).
    With `stop_after_4` only Steps 1 to 4 run, for `step5_only` to build on later."""
    docs = [passages[p] for p in pids]

    s1 = _pmap(lambda d: steps.direct(gen, d) + steps.indirect(gen, d), docs, workers)
    s1 = dict(zip(pids, s1))
    _save(out_dir / "step1.jsonl", [p for v in s1.values() for p in v])
    log(f"  step 1   {sum(map(len, s1.values())):>6} pairs from {len(docs)} documents")

    s2 = dict(zip(pids, _pmap(lambda d: steps.consolidate(gen, d, s1[d.pid]), docs, workers)))
    _save(out_dir / "step2.jsonl", [p for v in s2.values() for p in v])
    log(f"  step 2   {sum(map(len, s2.values())):>6} combined pairs")

    ok12, bad12 = screen(gen, [p for pid in pids for p in s1[pid] + s2[pid]], workers)
    fixed = rewrite_rounds(gen, passages, bad12, workers)
    verified = defaultdict(list)
    for p in ok12 + fixed:
        verified[p["origin"]].append({k: v for k, v in p.items() if k != "missing"})
    _save(out_dir / "step3.jsonl", [p for v in verified.values() for p in v])
    log(f"  step 3   {len(ok12)} passed, {len(bad12)} failed, {len(fixed)} rewritten, "
        f"{len(bad12) - len(fixed)} dropped")

    s4 = _pmap(lambda d: steps.surface(gen, d, verified[d.pid]), docs, workers)
    ok4, bad4 = screen(gen, [p for v in s4 for p in v], workers)
    surfaced = defaultdict(list)
    for p in ok4:
        surfaced[p["origin"]].append(p)
    _save(out_dir / "step4.jsonl", ok4)
    log(f"  step 4   {len(ok4)} kept, {len(bad4)} dropped by the check")
    if stop_after_4:
        stats = {"documents": len(pids), "check": {"steps_1_2": [len(ok12), len(bad12), len(fixed)],
                                                   "step_4": [len(ok4), len(bad4)]},
                 "verified": sum(map(len, verified.values())), "surfaced": len(ok4)}
        (out_dir / "stats_base.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        return stats
    return _finish(gen, passages, pids, groups, out_dir, verified, surfaced, workers, unknown_share, cross_mode,
                   cross_passes, log, extra={"steps_1_2": [len(ok12), len(bad12), len(fixed)],
                                             "step_4": [len(ok4), len(bad4)]})


def _finish(gen, passages, pids, groups, out_dir, verified, surfaced, workers, unknown_share, cross_mode,
            cross_passes, log, extra) -> dict:
    """Step 5 over the groups, the "I don't know" pairs, then the leak scan, dedup and support scores."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ok4 = [p for v in surfaced.values() for p in v]
    gids = sorted(groups)
    if cross_mode == "anchored":
        step5 = lambda g: steps.cross_anchored(gen, g, groups[g], [verified[p] + surfaced[p] for p in groups[g]])
    else:
        step5 = lambda g: steps.cross(gen, g, groups[g], [verified[p] + surfaced[p] for p in groups[g]],
                                      passes=cross_passes)
    s5 = _pmap(step5, gids, workers)
    ok5, bad5 = screen(gen, [p for v in s5 for p in v], workers)
    _save(out_dir / "step5.jsonl", ok5)
    log(f"  step 5   {len(ok5)} kept, {len(bad5)} dropped by the check, over {len(gids)} groups")

    learned = [p for v in verified.values() for p in v] + ok4 + ok5
    n_unknown = round(unknown_share / (1 - unknown_share) * len(learned))
    per = max(1, -(-n_unknown // max(1, len(gids))))
    rng = random.Random(config.SEED)
    samples = [rng.sample(learned, min(12, len(learned))) for _ in gids]
    unk = _pmap(lambda i: steps.unknowns(gen, samples[i], per, f"unknown:{gids[i]}"), range(len(gids)), workers)
    corpus_text = " ".join(passages[p].render().lower() for p in pids)
    names = proper_names([passages[p].render() for p in pids])
    unk = [p for v in unk for p in v if invented_names_clear(p["q"], corpus_text, names)][:n_unknown]
    log(f"  unknown  {len(unk)} questions about invented entities (target {n_unknown})")

    final, seen, dropped = [], set(), Counter()
    texts = {pid: passages[pid].render() for pid in pids}
    for p in learned + unk:
        if schemas.leaks(p):
            dropped["names its source or an id"] += 1
            continue
        key = schemas.norm(p["q"])
        if key in seen:
            dropped["duplicate question"] += 1
            continue
        seen.add(key)
        src = " ".join(texts[s] for s in p["sources"] if s in texts)
        final.append({**p, "support": round(schemas.support(p["a"], src), 3) if p["sources"] else None})
    _save(out_dir / "pairs.jsonl", final)

    by_step = Counter(p["step"] for p in final)
    calls = Counter(r["role"] for r in gen.log)
    json_first = {role: round(sum(r["json_first"] for r in gen.log if r["role"] == role) / n, 3)
                  for role, n in calls.items()}
    stats = {"documents": len(pids), "groups": len(gids), "cross_mode": cross_mode, "pairs": len(final),
             "by_step": dict(by_step),
             "dropped": dict(dropped), "check": {**extra, "step_5": [len(ok5), len(bad5)]},
             "calls": dict(calls), "json_first_try": json_first,
             "low_support": sum(1 for p in final if p["support"] is not None and p["support"] < 0.5)}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log(f"  final    {len(final)} pairs; dropped {dict(dropped)}")
    return stats
