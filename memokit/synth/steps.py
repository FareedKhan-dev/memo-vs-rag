"""The five steps of the Generator, each a plain function over one document, one batch or one group.

Every step returns pairs as dicts with the pair itself (`q`, `a`) and where it came from: the step,
the passage or group, and the source passages it may draw on (used later to measure answer support).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .. import clients, config
from ..corpus import Passage
from . import prompts, schemas

PAIRS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["pairs"], "properties": {
    "pairs": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["q", "a"],
                                         "properties": {"q": {"type": "string"}, "a": {"type": "string"}}}}}}
CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {
    "items": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                         "required": ["id", "self_contained", "missing"],
                                         "properties": {"id": {"type": "integer"},
                                                        "self_contained": {"type": "boolean"},
                                                        "missing": {"type": "string"}}}}}}
PAIR_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["q", "a"],
               "properties": {"q": {"type": "string"}, "a": {"type": "string"}}}

GEN_TEMP = 0.7     # Qwen3's recommended setting without thinking; the authors' code used 1.1
CHECK_TEMP = 0.0   # the self-containment check is a judgement, so it runs greedy, as in the paper


@dataclass
class Gen:
    """A Generator model reached through one of our clients, asked for JSON and checked on arrival."""
    client: object
    model: str
    run: str
    max_tokens: int = 16384
    log: list = field(default_factory=list)   # one row per ask: step, json ok on first try, attempts

    def ask(self, system: str, user: str, *, role: str, schema: dict, temperature: float = GEN_TEMP,
            max_tokens: int | None = None, tries: int = 3, first_draw: int = 0):
        """The parsed JSON object, or None after `tries` draws. Each retry is a new draw, so it is cached
        apart; `first_draw` lets a caller that repeats the same prompt ask for fresh samples."""
        first_ok = None
        for draw in range(first_draw, first_draw + tries):
            if isinstance(self.client, clients.ClaudeClient):
                r = self.client.chat(self.model, system, [{"role": "user", "content": user}], role=role,
                                     run=self.run, max_tokens=max_tokens or self.max_tokens, schema=schema, draw=draw)
            else:
                r = self.client.chat(self.model, [{"role": "system", "content": system},
                                                  {"role": "user", "content": user}],
                                     role=role, run=self.run, temperature=temperature,
                                     max_tokens=max_tokens or self.max_tokens, json_mode=True, draw=draw)
            obj = None
            if r.ok:
                try:
                    obj = clients.extract_json(r.text)
                except ValueError:
                    obj = None
            if first_ok is None:
                first_ok = obj is not None
            if obj is not None:
                self.log.append({"role": role, "json_first": first_ok, "draws": draw - first_draw + 1,
                                 "stop": r.stop_reason})
                return obj
        self.log.append({"role": role, "json_first": False, "draws": tries, "stop": r.stop_reason})
        return None


def _tag(pairs, step, origin, sources):
    return [{**p, "step": step, "origin": origin, "sources": list(sources)} for p in pairs]


def direct(gen: Gen, doc: Passage) -> list[dict]:
    obj = gen.ask(prompts.DIRECT, doc.render(), role="step1a", schema=PAIRS_SCHEMA)
    return _tag(schemas.pairs_from(obj)[0], "1a", doc.pid, [doc.pid])


def indirect(gen: Gen, doc: Passage) -> list[dict]:
    obj = gen.ask(prompts.INDIRECT, doc.render(), role="step1b", schema=PAIRS_SCHEMA)
    return _tag(schemas.pairs_from(obj)[0], "1b", doc.pid, [doc.pid])


def consolidate(gen: Gen, doc: Passage, pairs: list[dict]) -> list[dict]:
    """Combined pairs over one document's pairs. The passage itself is not shown, as in the paper:
    the step can only join facts that the pairs already hold."""
    if len(pairs) < 2:
        return []
    obj = gen.ask(prompts.CONSOLIDATE, prompts.numbered(pairs), role="step2", schema=PAIRS_SCHEMA)
    return _tag(schemas.pairs_from(obj)[0], "2", doc.pid, [doc.pid])


def check(gen: Gen, items: list[dict]) -> dict[int, tuple[bool, str]]:
    """Self-containment verdicts for a batch whose items come from different sources.
    `items` hold `id`, `q`, `a`. An item the reply leaves out counts as failed."""
    text = "\n".join(json.dumps({"id": it["id"], "q": it["q"], "a": it["a"]}, ensure_ascii=False) for it in items)
    obj = gen.ask(prompts.CHECK, text, role="step3check", schema=CHECK_SCHEMA, temperature=CHECK_TEMP,
                  max_tokens=8192)
    verdicts = {it["id"]: (False, "no verdict returned") for it in items}
    for v in (obj or {}).get("items") or []:
        try:
            verdicts[int(v["id"])] = (bool(v["self_contained"]), str(v.get("missing") or ""))
        except (KeyError, TypeError, ValueError):
            continue
    return {k: v for k, v in verdicts.items() if k in {it["id"] for it in items}}


REWRITES_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {
    "items": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["id", "q", "a"],
                                         "properties": {"id": {"type": "integer"}, "q": {"type": "string"},
                                                        "a": {"type": "string"}}}}}}


def rewrite_many(gen: Gen, doc: Passage, items: list[dict], round_no: int = 0) -> dict[int, dict]:
    """Rewrites of all of one document's failing pairs in one call. `items` hold id, q, a and missing.
    Returns id -> {"q", "a"} for every well-formed rewrite; the caller checks them again."""
    body = "\n".join(f"{it['id']}. Q: {it['q']}\n   A: {it['a']}\n   (missing: {it.get('missing') or 'unclear references'})"
                     for it in items)
    obj = gen.ask(prompts.REWRITE_MANY, f"Document:\n{doc.render()}\n\nPairs:\n{body}", role="step3rewrite",
                  schema=REWRITES_SCHEMA, max_tokens=8192, tries=2, first_draw=2 * round_no)
    out = {}
    for v in (obj or {}).get("items") or []:
        try:
            pair = {"q": str(v["q"]).strip(), "a": str(v["a"]).strip()}
            if not schemas.valid_pair(pair):
                out[int(v["id"])] = pair
        except (KeyError, TypeError, ValueError):
            continue
    return out


def surface(gen: Gen, doc: Passage, pairs: list[dict]) -> list[dict]:
    if not pairs:
        return []
    obj = gen.ask(prompts.SURFACE, prompts.numbered(pairs), role="step4", schema=PAIRS_SCHEMA)
    return _tag(schemas.pairs_from(obj)[0], "4", doc.pid, [doc.pid])


def cross(gen: Gen, gid: str, sources: list[str], source_pairs: list[list[dict]], passes: int = 3,
          min_new: int = 3) -> list[dict]:
    """Step 5 over one group, following the paper's Algorithm 1: a few passes over all of the group's
    pairs, each told what earlier passes wrote, stopping when a pass adds fewer than `min_new`."""
    out, seen = [], set()
    body = prompts.by_source(source_pairs)
    for k in range(passes):
        user = body if not out else body + "\n\n" + prompts.CROSS_MORE.format(
            done="\n".join(f"- {p['q']}" for p in out))
        obj = gen.ask(prompts.CROSS, user, role="step5", schema=PAIRS_SCHEMA)
        new = [p for p in schemas.pairs_from(obj)[0] if schemas.norm(p["q"]) not in seen]
        for p in new:
            seen.add(schemas.norm(p["q"]))
        out += _tag(new, "5", gid, sources)
        if len(new) < min_new:
            break
    return out


def cross_anchored(gen: Gen, gid: str, sources: list[str], source_pairs: list[list[dict]],
                   anchors: int = 30, others: int = 60, passes: int = 1) -> list[dict]:
    """Step 5 at closer to the authors' density, for a fraction of their calls. Their code sends every
    pair, one at a time, against batches of 20 pairs from the group's other documents. Here each
    document's pairs go in chunks of `anchors` against chunks of `others`, then `passes` passes over
    the whole group look for longer chains. Chunks of 10 against 20 came to about 146 calls per pilot
    group (decision D18); 30 against 60 is about 17."""
    out, seen = [], set()

    def keep(obj):
        new = [p for p in schemas.pairs_from(obj)[0] if schemas.norm(p["q"]) not in seen]
        for p in new:
            seen.add(schemas.norm(p["q"]))
        return new

    for i, own in enumerate(source_pairs):
        rest = [p for j, ps in enumerate(source_pairs) if j != i for p in ps]
        for a in range(0, len(own), anchors):
            for b in range(0, len(rest), others):
                user = ("LIST A:\n" + "\n".join(f"- Q: {p['q']} A: {p['a']}" for p in own[a:a + anchors])
                        + "\n\nLIST B:\n" + "\n".join(f"- Q: {p['q']} A: {p['a']}" for p in rest[b:b + others]))
                out += _tag(keep(gen.ask(prompts.CROSS_ANCHOR, user, role="step5anchor", schema=PAIRS_SCHEMA)),
                            "5", gid, sources)
    if passes:
        for p in cross(gen, gid, sources, source_pairs, passes=passes):
            if schemas.norm(p["q"]) not in seen:
                seen.add(schemas.norm(p["q"]))
                out.append(p)
    return out


def unknowns(gen: Gen, examples: list[dict], n: int, origin: str) -> list[dict]:
    """`n` questions about invented entities, all answered "I don't know."."""
    if n <= 0:
        return []
    obj = gen.ask(prompts.UNKNOWN.format(n=n), prompts.numbered(examples), role="unknown", schema=PAIRS_SCHEMA)
    pairs = [p for p in schemas.pairs_from(obj)[0]][:n]
    return _tag([{"q": p["q"], "a": config.UNKNOWN} for p in pairs], "unknown", origin, [])
