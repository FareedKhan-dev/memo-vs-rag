"""Retrieval as the oracle of the three-stage protocol: agentic RAG.

Each sub-question gets the top passages of a fixed retriever, or the reply "Nothing relevant was found."
when even the best passage scores below a threshold. That reply is what lets the unknown-streak helper
work for RAG exactly as it works for the Memory.
"""

from __future__ import annotations

from typing import Callable

NOTHING = "Nothing relevant was found."


def search_oracle(search: Callable[[str, int], list[tuple[str, float]]], text_of: dict[str, str],
                  k: int, threshold: float) -> Callable:
    """An oracle for `protocol.run_structured`: (question, stage) -> (passages as text, None)."""

    def ask(question: str, stage: str):
        hits = search(question, k)
        hits = [(e, s) for e, s in hits if s >= threshold]
        if not hits:
            return NOTHING, None
        return "\n\n".join(f"[{i + 1}] {text_of[e]}" for i, (e, _) in enumerate(hits)), None

    return ask
