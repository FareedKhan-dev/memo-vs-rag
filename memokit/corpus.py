"""MuSiQue as this build uses it: questions, passages deduplicated by text, the 0N, 1N and 2N corpora,
the per-question groups the paper's Step 5 reads, and the two halves used for merging.

A MuSiQue question comes with 20 Wikipedia paragraphs, 2 to 4 of them supporting (the evidence) and
the rest distractors. The paper's corpus for a question is its evidence plus as many of its own
distractors (1N). The authors published which distractors they sampled, so the 1N corpus here uses
exactly theirs. Each question keeps its own copy of every paragraph, and many paragraphs repeat across
questions, so we give a passage one id from its title and text and store it once.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import config


@dataclass(frozen=True)
class Passage:
    pid: str
    title: str
    text: str

    @property
    def words(self) -> int:
        return len(self.text.split())

    def render(self) -> str:
        """How every system sees a passage: its title on the first line, then its text."""
        return f"{self.title}\n{self.text}"


@dataclass
class Question:
    qid: str
    question: str
    answer: str
    aliases: list[str]
    hops: int
    evidence: list[str]                 # passage ids, in the order of the reasoning chain
    distractors: list[str]              # the 1N distractors
    spare: list[str]                    # the question's other distractors, in a seeded order
    decomposition: list[dict] = field(default_factory=list)
    local: dict[str, str] = field(default_factory=dict)  # the authors' per-question doc id -> passage id

    @property
    def answers(self) -> list[str]:
        return [self.answer] + [a for a in self.aliases if a != self.answer]


def passage_id(title: str, text: str) -> str:
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    return "p" + hashlib.sha1(f"{norm(title)}\n{norm(text)}".encode()).hexdigest()[:10]


def hop_count(qid: str) -> int:
    return int(qid.split("hop")[0])


def load_dev(path: Path = config.MUSIQUE_DEV) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_author_ids(path: Path = config.AUTHOR_IDS) -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build(records: list[dict], author_ids: dict[str, list[str]], seed: int = config.SEED
          ) -> tuple[dict[str, Question], dict[str, Passage]]:
    """Every dev question with its passages. Questions in the authors' list get their exact 1N
    distractors; any other question gets as many of its own distractors, drawn with `seed`, the same
    rule the authors used."""
    passages: dict[str, Passage] = {}
    questions: dict[str, Question] = {}
    for rec in records:
        qid = rec["id"]
        idx_to_pid, local = {}, {}
        for p in rec["paragraphs"]:
            pid = passage_id(p["title"], p["paragraph_text"])
            passages.setdefault(pid, Passage(pid, p["title"].strip(), re.sub(r"\s+", " ", p["paragraph_text"]).strip()))
            idx_to_pid[p["idx"]] = pid
            local[f"{qid}_para{p['idx']}_chunk0"] = pid
        support = [d["paragraph_support_idx"] for d in rec["question_decomposition"]]
        evidence = list(dict.fromkeys(idx_to_pid[i] for i in support))
        sup_idx = {p["idx"] for p in rec["paragraphs"] if p["is_supporting"]}
        others = [p["idx"] for p in rec["paragraphs"] if p["idx"] not in sup_idx]
        if qid in author_ids:
            chosen = [int(d[len(qid) + 5:].split("_")[0]) for d in author_ids[qid]]
        else:
            chosen = random.Random(f"{seed}:{qid}").sample(others, len(sup_idx))
        rest = [i for i in others if i not in chosen]
        random.Random(f"{seed}:{qid}:spare").shuffle(rest)
        dis = [idx_to_pid[i] for i in chosen]
        spare = [idx_to_pid[i] for i in rest]
        questions[qid] = Question(qid, rec["question"], rec["answer"], list(rec.get("answer_aliases") or []),
                                  hop_count(qid), evidence, dis, spare, rec["question_decomposition"], local)
    return questions, passages


def stratified(ids: list[str], n: int, seed: int) -> list[str]:
    """`n` question ids drawn without replacement, in proportion to each hop count, largest remainder first."""
    by_hop = defaultdict(list)
    for q in sorted(ids):
        by_hop[hop_count(q)].append(q)
    share = {h: n * len(v) / len(ids) for h, v in by_hop.items()}
    alloc = {h: int(s) for h, s in share.items()}
    for h in sorted(share, key=lambda h: share[h] - alloc[h], reverse=True)[: n - sum(alloc.values())]:
        alloc[h] += 1
    rng = random.Random(seed)
    picked = []
    for h in sorted(by_hop):
        picked += rng.sample(by_hop[h], alloc[h])
    return picked


def pilot_sample(questions: dict[str, Question], author_ids: dict, seed: int = config.SAMPLE_SEED) -> list[str]:
    """20 dev questions from outside the authors' 1,000: 8 two-hop, 8 three-hop, 4 four-hop."""
    pool = defaultdict(list)
    for q in sorted(questions):
        if q not in author_ids:
            pool[questions[q].hops].append(q)
    rng = random.Random(seed)
    return rng.sample(pool[2], 8) + rng.sample(pool[3], 8) + rng.sample(pool[4], 4)


def corpus(questions: list[Question], level: int) -> list[str]:
    """The unique passage ids a system indexes or learns at a noise level: 0N evidence only, 1N plus the
    question's distractors, 2N plus as many again of its spare distractors."""
    out = {}
    for q in questions:
        ids = list(q.evidence)
        if level >= 1:
            ids += q.distractors
        if level >= 2:
            ids += q.spare[: len(q.distractors)]
        for pid in ids:
            out.setdefault(pid, None)
    return list(out)


def duplicated_index(questions: list[Question], level: int = 1) -> list[tuple[str, str]]:
    """The corpus as the authors' RAG baselines index it: one entry per question and paragraph, so a
    paragraph used by k questions appears k times. Returns (entry id, passage id)."""
    rows = []
    for q in questions:
        ids = list(q.evidence) + (list(q.distractors) if level >= 1 else [])
        for j, pid in enumerate(ids):
            rows.append((f"{q.qid}#{j}", pid))
    return rows


def groups(questions: list[Question], level: int = 1) -> dict[str, list[str]]:
    """The paper's Step 5 groups for MuSiQue: one per question, its evidence plus its 1N distractors."""
    return {q.qid: list(dict.fromkeys(q.evidence + (q.distractors if level >= 1 else []))) for q in questions}


def components(questions: list[Question], level: int = 1) -> list[list[str]]:
    """Questions linked when they share any passage, as connected components (largest first)."""
    parent = {q.qid: q.qid for q in questions}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner = {}
    for q in questions:
        for pid in groups([q], level)[q.qid]:
            if pid in owner:
                parent[find(q.qid)] = find(owner[pid])
            else:
                owner[pid] = q.qid
    comps = defaultdict(list)
    for q in questions:
        comps[find(q.qid)].append(q.qid)
    return sorted((sorted(c) for c in comps.values()), key=lambda c: (-len(c), c[0]))


def halves(questions: list[Question], seed: int = config.SEED) -> tuple[list[str], list[str]]:
    """Two halves for merging. Questions that share a passage stay in the same half, so the halves'
    training documents never overlap; within that rule each half gets about half of every hop count."""
    hop = {q.qid: q.hops for q in questions}
    comps = components(questions)
    rng = random.Random(seed)
    rng.shuffle(comps)
    comps.sort(key=len, reverse=True)
    target = Counter(q.hops for q in questions)
    a, b, ca, cb = [], [], Counter(), Counter()
    for c in comps:
        need = Counter(hop[x] for x in c)
        gap = lambda cur: sum(abs(cur[h] + need[h] - target[h] / 2) - abs(cur[h] - target[h] / 2) for h in need)
        if (gap(ca), len(a)) <= (gap(cb), len(b)):
            a += c
            ca += need
        else:
            b += c
            cb += need
    return sorted(a), sorted(b)


def stats(questions: list[Question], passages: dict[str, Passage]) -> dict:
    """The numbers the notebook prints about a question set and its corpora."""
    ev_slots = sum(len(q.evidence) for q in questions)
    dup = duplicated_index(questions, 1)
    c0, c1, c2 = (corpus(questions, k) for k in (0, 1, 2))
    ev_set = set(c0)
    dis_set = {p for q in questions for p in q.distractors}
    lengths = sorted(passages[p].words for p in c1)
    comps = components(questions)
    return {
        "questions": len(questions),
        "hops": dict(sorted(Counter(q.hops for q in questions).items())),
        "evidence_slots": ev_slots,
        "evidence_unique": len(ev_set),
        "distractors_unique": len(dis_set),
        "evidence_and_distractor": len(ev_set & dis_set),
        "corpus_0N": len(c0), "corpus_1N": len(c1), "corpus_2N": len(c2),
        "duplicated_index_entries": len(dup),
        "duplicate_entries": len(dup) - len({p for _, p in dup}),
        "words_median": lengths[len(lengths) // 2], "words_mean": round(sum(lengths) / len(lengths), 1),
        "words_max": lengths[-1],
        "components": len(comps), "largest_component": len(comps[0]),
        "group_sizes": dict(sorted(Counter(len(g) for g in groups(questions).values()).items())),
    }
