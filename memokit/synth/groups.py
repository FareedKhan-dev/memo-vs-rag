"""Step 5 groups built from the corpus alone, with no test question in sight.

The paper's MuSiQue groups are each test question's own evidence plus its distractors, so the Generator
is told which documents belong together for every question it will later be asked. A real corpus arrives
without questions. Here a group starts from one passage and adds the passages it is most tied to:
those that name its title, or whose title it names (the link structure of Wikipedia, which is exactly
how MuSiQue's chains connect), then its closest neighbours by BM25. Every passage starts one group, and
groups that repeat another's passages are dropped.
"""

from __future__ import annotations

import re

from ..corpus import Passage
from ..retrieval.bm25 import BM25


def _mentions(text: str, title: str) -> bool:
    t = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()  # "Green (album)" is mentioned as "Green"
    return len(t) >= 4 and re.search(r"\b" + re.escape(t) + r"\b", text) is not None


def links(passages: list[Passage]) -> dict[str, set[str]]:
    """pid -> pids it is linked to by a title mention in either direction."""
    out = {p.pid: set() for p in passages}
    for a in passages:
        for b in passages:
            if a.pid != b.pid and (_mentions(a.text, b.title) or _mentions(b.text, a.title)):
                out[a.pid].add(b.pid)
                out[b.pid].add(a.pid)
    return out


def corpus_groups(passages: list[Passage], size: int = 6, neighbours: int = 3, overlap: float = 0.8) -> dict[str, list[str]]:
    """Groups of up to `size` passages: each passage with its linked passages first (most linked first),
    then its `neighbours` closest passages by BM25. A group sharing more than `overlap` of its passages with
    an earlier group is dropped."""
    link = links(passages)
    ix = BM25([(p.pid, p.render()) for p in passages])
    by_id = {p.pid: p for p in passages}
    groups, kept = {}, []
    order = sorted(passages, key=lambda p: (-len(link[p.pid]), p.pid))
    for p in order:
        members = [p.pid]
        for q in sorted(link[p.pid], key=lambda q: (-len(link[q] & link[p.pid]), q)):
            if len(members) >= size:
                break
            members.append(q)
        for q, _ in ix.search(by_id[p.pid].render(), k=neighbours + 1):
            if len(members) >= size:
                break
            if q not in members:
                members.append(q)
        s = set(members)
        if any(len(s & k) / len(s) > overlap for k in kept):
            continue
        kept.append(s)
        groups[f"c{len(groups):04d}"] = members
    return groups


def chain_coverage(question_evidence: dict[str, list[str]], groups: dict[str, list[str]]) -> dict:
    """How far corpus-built groups rebuild each question's chain: the share of consecutive evidence pairs
    that sit together in at least one group, and the share of questions whose whole chain sits in one group."""
    sets = [set(g) for g in groups.values()]
    pairs_ok = pairs_all = whole = 0
    for ev in question_evidence.values():
        for a, b in zip(ev, ev[1:]):
            pairs_all += 1
            pairs_ok += any(a in s and b in s for s in sets)
        whole += any(set(ev) <= s for s in sets)
    return {"consecutive_pairs_together": pairs_ok / max(1, pairs_all), "whole_chain_in_one_group":
            whole / max(1, len(question_evidence)), "groups": len(groups),
            "mean_size": sum(map(len, groups.values())) / max(1, len(groups))}


def select_cover(groups: dict[str, list[str]], slots: int) -> dict[str, list[str]]:
    """A label-free subset of groups within a budget of passage slots: repeatedly take the group that
    covers the most passages not yet covered (ties: the larger group, then its name), until every passage
    is covered or the slots run out. This gives corpus-built groups the same Step 5 cost as the paper's."""
    left = dict(groups)
    covered, chosen, used = set(), {}, 0
    while left and used < slots:
        name = max(left, key=lambda g: (len(set(left[g]) - covered), len(left[g]), g))
        gain = len(set(left[name]) - covered)
        if gain == 0:
            break
        members = left.pop(name)
        if used + len(members) > slots:
            break
        chosen[name] = members
        covered |= set(members)
        used += len(members)
    return chosen
