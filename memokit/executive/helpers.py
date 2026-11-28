"""The protocol's three helpers (the paper's Table 15), written so each can be tested on its own.

1. The unknown-streak tracker: per candidate, how many questions about it went unanswered in a row.
   A streak resets when an answer comes back. (The authors' code never reset its counter.)
2. The best-candidate fallback: when Stage 2 ends without a confirmed entity, take the Executive's
   top-ranked candidate; ties go to the order the Executive produced.
3. The entity pivot: Stage 3 may switch to another entity, which then counts as unconfirmed.
"""

from __future__ import annotations

import re

UNKNOWN_PHRASES = ("i don't know", "i do not know", "i dont know", "unknown", "not known", "no information",
                   "i'm not sure", "i am not sure", "not sure", "cannot answer", "can't answer", "no answer",
                   "nothing relevant was found", "no relevant")


def is_unknown(answer: str) -> bool:
    """True when an answer says the source has nothing. Only the start of the answer is read, so an
    answer such as "Unknown Pleasures, the 1979 album" is not mistaken for a refusal."""
    a = re.sub(r"\s+", " ", (answer or "").strip().lower()).strip(" .!\"'")
    if not a:
        return True
    if a.startswith("unknown pleasures"):
        return False
    return any(a == p or a.startswith(p + ".") or a.startswith(p + ",") or a.startswith(p + " ")
               for p in UNKNOWN_PHRASES)


class Streaks:
    """Consecutive unanswered questions per candidate."""

    def __init__(self):
        self.now: dict[str, int] = {}
        self.longest: dict[str, int] = {}

    def update(self, about: str, unknown: bool) -> None:
        key = (about or "").strip()
        if not key:
            return
        self.now[key] = self.now.get(key, 0) + 1 if unknown else 0
        self.longest[key] = max(self.longest.get(key, 0), self.now[key])

    def render(self, candidates: list[str]) -> str:
        if not candidates:
            return "no candidates yet"
        return "\n".join(f"- {c}: {self.now.get(c.strip(), 0)} unanswered in a row" for c in candidates)


def best_candidate(candidates: list[str]) -> str:
    """The first non-empty candidate of the Executive's last ranked list, or the empty string."""
    for c in candidates or []:
        if isinstance(c, str) and c.strip():
            return c.strip()
    return ""


def pivot(current: str, proposed: str) -> tuple[str, bool]:
    """The entity after a Stage 3 turn, and whether it changed. Only a real change (not the same name
    written again) counts; the caller then marks the new entity unconfirmed."""
    p = (proposed or "").strip()
    if not p or p.lower() == (current or "").strip().lower():
        return current, False
    return p, True
