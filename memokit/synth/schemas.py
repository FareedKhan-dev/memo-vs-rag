"""Checks on every pair the Generator writes: shape, leaked source labels, and answer support."""

from __future__ import annotations

import re

# words that name where a fact came from; a Memory trained on them would answer "according to the text"
# The source word itself must be lower case, so titles such as "A Passage to India" or "The Text of the
# Constitution" are not mistaken for a pair talking about its own source.
SOURCE_WORDS = re.compile(
    r"\b(?i:the|this|that|these|those|above|following|given|provided)\s+"
    r"(text|document|documents|passage|passages|paragraph|paragraphs|article|excerpt|source|sources)\b"
    r"|\b(?i:source) [A-Z]\b|\b(?i:document|passage|paragraph) \d+\b|\b(?i:mentioned above)\b")
# internal ids of the corpus; these must never reach a training pair
INTERNAL_IDS = re.compile(r"\b\dhop\w*__\d|_para\d+|_chunk\d+|\bp[0-9a-f]{10}\b")
STOP = set("""a an and are as at be been but by did do does for from had has have he her his how i in is it
its of on or she that the their them they this to was were what when where which who whom whose why will
with you your""".split())


def norm(text: str) -> str:
    """Lower case, letters and digits only, single spaces: the form used to compare questions."""
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def content_words(text: str) -> list[str]:
    return [w for w in norm(text).split() if w not in STOP]


def valid_pair(p) -> str:
    """Why a pair is malformed, or the empty string when it is fine."""
    if not isinstance(p, dict):
        return "not an object"
    q, a = p.get("q"), p.get("a")
    if not isinstance(q, str) or not isinstance(a, str):
        return "q and a must be strings"
    q, a = q.strip(), a.strip()
    if len(q) < 8 or not q.endswith("?"):
        return "the question is too short or does not end with a question mark"
    if not a:
        return "the answer is empty"
    if len(q.split()) > 80:
        return "the question is longer than 80 words"
    if len(a.split()) > 200:
        return "the answer is longer than 200 words"
    return ""


def leaks(p: dict) -> list[str]:
    """Source labels or corpus ids found in a pair."""
    found = []
    for field in ("q", "a"):
        text = p.get(field) or ""
        if SOURCE_WORDS.search(text):
            found.append(f"{field}: names its source")
        if INTERNAL_IDS.search(text):
            found.append(f"{field}: contains a corpus id")
    return found


def support(answer: str, source_text: str) -> float:
    """Share of the answer's content words that appear in the source. Derived facts (an age, a
    difference of years) can score low while being right, so a low score flags a pair for reading,
    it does not prove it wrong."""
    words = content_words(answer)
    if not words:
        return 1.0
    have = set(content_words(source_text))
    return sum(w in have for w in words) / len(words)


def pairs_from(obj) -> tuple[list[dict], list[str]]:
    """The well-formed pairs in a parsed reply, and the reasons the others were dropped."""
    if not isinstance(obj, dict) or not isinstance(obj.get("pairs"), list):
        return [], ["the reply has no pairs list"]
    good, bad = [], []
    for p in obj["pairs"]:
        why = valid_pair(p)
        if why:
            bad.append(why)
        else:
            good.append({"q": p["q"].strip(), "a": p["a"].strip()})
    return good, bad
