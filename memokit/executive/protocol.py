"""The Executive's protocol: three stages and a final synthesis, plus the one-call baselines.

An oracle answers each sub-question: the Memory for MeMo, a retriever for agentic RAG. The Executive
never sees how the oracle works, only its text, which is why any model can play the Executive.
Every call is metered, so each answer carries its own calls, tokens, seconds and dollars.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from .. import clients, config
from . import helpers, prompts

MAX_SUBQ = 5  # sub-questions per turn; the authors' code had no cap

GROUND_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["sub_questions"],
                 "properties": {"sub_questions": {"type": "array", "items": {"type": "string"}}}}
ENTITY_SCHEMA = {"type": "object", "additionalProperties": False,
                 "required": ["candidates", "confirmed", "sub_questions"],
                 "properties": {"candidates": {"type": "array", "items": {"type": "string"}},
                                "confirmed": {"type": "string"},
                                "sub_questions": {"type": "array", "items": {
                                    "type": "object", "additionalProperties": False, "required": ["q", "about"],
                                    "properties": {"q": {"type": "string"}, "about": {"type": "string"}}}}}}
SEEK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["sub_questions", "enough", "pivot"],
               "properties": {"sub_questions": {"type": "array", "items": {"type": "string"}},
                              "enough": {"type": "boolean"}, "pivot": {"type": "string"}}}
FINAL_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer", "source"],
                "properties": {"answer": {"type": "string"}, "source": {"type": "string"}}}
ANSWER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer"],
                 "properties": {"answer": {"type": "string"}}}


@dataclass
class Meter:
    """Calls, tokens, seconds and dollars for one answer, priced from each reply's own usage, so a replay
    from the cache reports what the live call cost."""
    calls: dict = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    usd: float = 0.0

    def add(self, kind: str, reply: clients.Reply, price) -> None:
        self.calls[kind] = self.calls.get(kind, 0) + 1
        u = reply.usage or {}
        p_in = u.get("prompt_tokens", u.get("input_tokens", 0)) or 0
        p_out = u.get("completion_tokens", u.get("output_tokens", 0)) or 0
        self.prompt_tokens += p_in
        self.completion_tokens += p_out
        self.seconds += reply.latency_s or 0.0
        self.usd += price(reply.model, u) if price else 0.0

    def as_dict(self) -> dict:
        return {"calls": dict(self.calls), "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "seconds": round(self.seconds, 2),
                "usd": round(self.usd, 6)}


def price_of(client) -> Callable | None:
    if isinstance(client, clients.ClaudeClient):
        return lambda model, usage: clients.ClaudeClient.usd(model, usage)
    if isinstance(client, clients.ChatClient) and client.provider == "qwen-api":
        return client.cost_of
    return None


@dataclass
class Executive:
    """The frozen model that runs the protocol."""
    client: object
    model: str
    run: str
    max_tokens: int = 2048

    def ask(self, system: str, user: str, *, role: str, temperature: float, schema: dict, meter: Meter,
            tries: int = 3):
        """Parsed JSON, or None after `tries` draws. Claude takes no temperature (its API rejects one),
        so the Claude Executive runs at the model's default sampling."""
        for draw in range(tries):
            if isinstance(self.client, clients.ClaudeClient):
                r = self.client.chat(self.model, system, [{"role": "user", "content": user}], role=role,
                                     run=self.run, max_tokens=self.max_tokens, schema=schema, draw=draw)
            else:
                r = self.client.chat(self.model, [{"role": "system", "content": system},
                                                  {"role": "user", "content": user}], role=role, run=self.run,
                                     temperature=temperature, max_tokens=self.max_tokens, json_mode=True, draw=draw)
            meter.add("executive", r, price_of(self.client))
            if r.ok:
                try:
                    obj = clients.extract_json(r.text)
                    if isinstance(obj, dict):
                        return obj
                except ValueError:
                    pass
        return None


Oracle = Callable[[str, str], tuple[str, "clients.Reply | None"]]  # (question, stage) -> (text, reply)


def memory_oracle(client: clients.ChatClient, served: str, fingerprint: str, run: str,
                  bare: bool = False) -> Oracle:
    """The Memory, asked exactly as it was trained: our system line and chat template. `bare` sends the
    question alone (the chat template then adds Qwen's default system line), which is how the authors'
    released Memory was trained."""
    from ..memory.data import messages

    def ask(question: str, stage: str):
        msgs = [{"role": "user", "content": question}] if bare else messages(question)
        r = client.chat(served, msgs, role="memory", run=run, temperature=config.MEMORY_TEMP[stage],
                        max_tokens=config.MEMORY_MAX_TOKENS, fingerprint=fingerprint)
        return (r.text.strip() if r.ok else config.UNKNOWN), r

    return ask


def _qa(rows: list[dict]) -> str:
    return "\n".join(f"- Q: {r['q']}" + (f" [about {r['about']}]" if r.get("about") else "") + f"\n  A: {r['a']}"
                     for r in rows) or "- (nothing yet)"


def _state(question: str, ground: list[dict], entity_rows: list[dict] | None = None, extra: str = "") -> str:
    out = f"Original question: {question}\n\nStage 1 answers:\n{_qa(ground)}"
    if entity_rows is not None:
        out += f"\n\nStage 2 answers:\n{_qa(entity_rows)}"
    return out + (f"\n\n{extra}" if extra else "")


def run_structured(question: str, ex: Executive, oracle: Oracle, source: str = "memory") -> dict:
    """The three-stage protocol for one question. Returns the answer, the full trace and the meter."""
    meter, trace = Meter(), []
    src = prompts.SOURCES[source]
    t0 = time.perf_counter()

    def consult(subs, stage, about=None):
        rows = []
        for s in subs[:MAX_SUBQ]:
            q = (s.get("q") if isinstance(s, dict) else s) or ""
            if not q.strip():
                continue
            text, reply = oracle(q.strip(), stage)
            if reply is not None:
                meter.add("oracle", reply, None)
            else:
                meter.calls["oracle"] = meter.calls.get("oracle", 0) + 1
            rows.append({"q": q.strip(), "a": text, "about": (s.get("about") if isinstance(s, dict) else about) or "",
                         "unknown": helpers.is_unknown(text)})
        return rows

    obj = ex.ask(prompts.GROUND.format(source=src), f"Original question: {question}", role="exec_ground",
                 temperature=config.EXEC_TEMP["ground"], schema=GROUND_SCHEMA, meter=meter)
    if obj is None:
        return _result(question, "", "", "failed: grounding", trace, meter, t0, "", False)
    ground = consult(obj.get("sub_questions") or [], "ground")
    trace.append({"stage": 1, "rows": ground})

    streaks, entity_rows, candidates, entity, confirmed = helpers.Streaks(), [], [], "", False
    for turn in range(config.ENTITY_TURNS):
        extra = "Candidates and their unanswered streaks:\n" + streaks.render(candidates)
        obj = ex.ask(prompts.ENTITY.format(source=src), _state(question, ground, entity_rows, extra),
                     role="exec_entity", temperature=config.EXEC_TEMP["entity"], schema=ENTITY_SCHEMA, meter=meter)
        if obj is None:
            break
        candidates = [c for c in (obj.get("candidates") or []) if isinstance(c, str) and c.strip()]
        if (obj.get("confirmed") or "").strip():
            entity, confirmed = obj["confirmed"].strip(), True
            trace.append({"stage": 2, "turn": turn, "candidates": candidates, "confirmed": entity})
            break
        rows = consult(obj.get("sub_questions") or [], "entity")
        for r in rows:
            streaks.update(r["about"], r["unknown"])
        entity_rows += rows
        trace.append({"stage": 2, "turn": turn, "candidates": candidates, "rows": rows})
        if not rows:
            break
    if not entity:
        entity = helpers.best_candidate(candidates)
    trace.append({"stage": "2-end", "entity": entity, "confirmed": confirmed, "streaks": dict(streaks.longest)})

    seek = []
    if entity:
        for turn in range(config.ANSWER_TURNS):
            status = "confirmed" if confirmed else "a best guess, not confirmed"
            obj = ex.ask(prompts.SEEK.format(source=src, entity=entity, status=status),
                         _state(question, ground, None, "Stage 3 answers so far:\n" + _qa(seek)),
                         role="exec_seek", temperature=config.EXEC_TEMP["answer"], schema=SEEK_SCHEMA, meter=meter)
            if obj is None:
                break
            entity2, changed = helpers.pivot(entity, obj.get("pivot") or "")
            if changed:
                trace.append({"stage": 3, "turn": turn, "pivot": [entity, entity2]})
                entity, confirmed = entity2, False
            if obj.get("enough"):
                trace.append({"stage": 3, "turn": turn, "enough": True})
                break
            rows = consult(obj.get("sub_questions") or [], "answer", about=entity)
            seek += rows
            trace.append({"stage": 3, "turn": turn, "rows": rows})
            if not rows:
                break

    facts = _state(question, ground, None,
                   (f"Key entity: {entity} ({'confirmed' if confirmed else 'not confirmed'})\n\nStage 3 answers:\n{_qa(seek)}"
                    if entity else "No key entity was found."))
    obj = ex.ask(prompts.FINAL, facts, role="exec_final", temperature=config.EXEC_TEMP["final"],
                 schema=FINAL_SCHEMA, meter=meter)
    if obj is None:
        return _result(question, "", "", "failed: final", trace, meter, t0, entity, confirmed)
    return _result(question, str(obj.get("answer") or ""), str(obj.get("source") or ""), "", trace, meter, t0,
                   entity, confirmed)


def run_single(question: str, ex: Executive, oracle: Oracle, source: str = "memory") -> dict:
    """Single-turn querying, the paper's ablation: all sub-questions at once, uncertain answers dropped."""
    meter, t0 = Meter(), time.perf_counter()
    obj = ex.ask(prompts.SINGLE.format(source=prompts.SOURCES[source]), f"Original question: {question}",
                 role="exec_single", temperature=config.EXEC_TEMP["ground"], schema=GROUND_SCHEMA, meter=meter)
    if obj is None:
        return _result(question, "", "", "failed: single", [], meter, t0, "", False)
    rows = []
    for q in (obj.get("sub_questions") or [])[:MAX_SUBQ]:
        text, reply = oracle(q, "ground")
        if reply is not None:
            meter.add("oracle", reply, None)
        rows.append({"q": q, "a": text, "unknown": helpers.is_unknown(text)})
    kept = [r for r in rows if not r["unknown"]]
    obj = ex.ask(prompts.FINAL, _state(question, kept), role="exec_final", temperature=config.EXEC_TEMP["final"],
                 schema=FINAL_SCHEMA, meter=meter)
    if obj is None:
        return _result(question, "", "", "failed: final", [{"stage": "single", "rows": rows}], meter, t0, "", False)
    return _result(question, str(obj.get("answer") or ""), str(obj.get("source") or ""), "",
                   [{"stage": "single", "rows": rows}], meter, t0, "", False)


def run_direct(question: str, ex: Executive) -> dict:
    """No context at all: the Executive's own knowledge, the floor every other system must beat."""
    meter, t0 = Meter(), time.perf_counter()
    obj = ex.ask(prompts.DIRECT, f"Question: {question}", role="exec_direct", temperature=0.0,
                 schema=ANSWER_SCHEMA, meter=meter)
    if obj is None:
        return _result(question, "", "", "failed: direct", [], meter, t0, "", False)
    return _result(question, str(obj.get("answer") or ""), "own knowledge", "", [], meter, t0, "", False)


def run_read(question: str, ex: Executive, passages: list[str]) -> dict:
    """One call that reads given passages: perfect retrieval, single-shot RAG and the group in context."""
    meter, t0 = Meter(), time.perf_counter()
    body = "\n\n".join(f"Passage {i + 1}:\n{p}" for i, p in enumerate(passages)) or "(no passages)"
    obj = ex.ask(prompts.READ, f"{body}\n\nQuestion: {question}", role="exec_read", temperature=0.0,
                 schema=FINAL_SCHEMA, meter=meter)
    if obj is None:
        return _result(question, "", "", "failed: read", [], meter, t0, "", False)
    return _result(question, str(obj.get("answer") or ""), str(obj.get("source") or ""), "", [], meter, t0, "", False)


def _result(question, answer, source, error, trace, meter, t0, entity, confirmed) -> dict:
    return {"question": question, "answer": answer, "source": source, "error": error, "failed": bool(error),
            "entity": entity, "confirmed": confirmed, "trace": trace, "meter": meter.as_dict(),
            "wall_s": round(time.perf_counter() - t0, 2)}
