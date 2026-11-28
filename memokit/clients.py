"""Model clients that share one disk cache and one cost ledger.

Two kinds of endpoint speak the OpenAI chat format here: the per-token Qwen models, and our own Memory
served by vLLM on the GPU machine. Claude
goes through the official SDK. Every answer is cached by a digest of the exact request, so a rerun of
any experiment replays for free, and every paid call is written to the ledger before the next one is
allowed, which is how the budget guards see what all processes have spent.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import httpx

from . import config


class BudgetExceeded(RuntimeError):
    """A paid call would cross its budget, so it was not sent."""


class Stopped(RuntimeError):
    """The STOP file exists, so the call was not sent."""


class AccessDenied(RuntimeError):
    """The key was refused, or it may not use this model."""


class ModelMissing(AccessDenied):
    """The server answered, but it does not serve the model asked for (HTTP 404). That is a setup error, never
    one question's failure: the Memory oracle would read every such reply as "I don't know" and the run would
    finish with answers built on nothing, so the whole run stops instead, as it does for a refused key."""


@dataclass
class Reply:
    ok: bool
    text: str
    model: str
    role: str
    latency_s: float          # the live call's latency, kept when the answer is replayed
    cached: bool
    cost: float               # USD for the Qwen API and Claude, 0 for vLLM
    status: int | None
    stop_reason: str = ""
    error: str = ""
    usage: dict = field(default_factory=dict)
    reasoning: str = ""
    attempts: int = 0


def digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def extract_json(text: str):
    """The first JSON object in a model's text, tolerating a code fence or words around it."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = s.find("{", start + 1)
    raise ValueError("no JSON object in the reply")


class Store:
    """The answer cache and the cost ledger, in one sqlite file shared by every thread and process."""

    def __init__(self, path: Path = config.RUNS / "models.sqlite"):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=120)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, provider TEXT, model TEXT,
                response TEXT, latency_s REAL, created TEXT);
            CREATE TABLE IF NOT EXISTS ledger (id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL,
                provider TEXT, model TEXT, role TEXT, run TEXT, status INTEGER, cached INTEGER,
                cost REAL, latency_s REAL, prompt_tokens INTEGER, completion_tokens INTEGER,
                cache_read_tokens INTEGER, attempts INTEGER, note TEXT);
            CREATE TABLE IF NOT EXISTS budget_start (t REAL, spent TEXT);
            """
        )
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(ledger)")}
        if "reasoning_tokens" not in cols:  # added after the first probe; older rows keep NULL
            self._db.execute("ALTER TABLE ledger ADD COLUMN reasoning_tokens INTEGER")
        # every paid call checks its budget against the ledger's sum; without this index that sum read the
        # whole ledger each time (40 ms at 177,000 rows), under the store's lock, and throttled evaluation
        self._db.execute("CREATE INDEX IF NOT EXISTS ledger_provider_cost ON ledger (provider, cost)")
        self._db.commit()
        self._spent: dict[str, tuple[float, float]] = {}   # provider -> (read at, total)
        row = self._db.execute("SELECT spent FROM budget_start ORDER BY t DESC LIMIT 1").fetchone()
        self._start: dict[str, float] = json.loads(row[0]) if row else {}   # each provider's spend at the mark

    def get(self, key: str):
        with self._lock:
            row = self._db.execute("SELECT response, latency_s FROM cache WHERE key = ?", (key,)).fetchone()
        return (json.loads(row[0]), row[1]) if row else None

    def put(self, key: str, provider: str, model: str, response: dict, latency_s: float) -> dict:
        """Store an answer unless one is stored already, and return the one the cache now holds.

        Two processes can send the same request at once and get different answers. The first stored wins
        and both use it, so a later replay reproduces exactly what the run saw.
        """
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO cache VALUES (?, ?, ?, ?, ?, ?)",
                             (key, provider, model, json.dumps(response), latency_s, datetime.now().isoformat()))
            self._db.commit()
            row = self._db.execute("SELECT response FROM cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0])

    def record(self, **row) -> None:
        cols = ("t", "provider", "model", "role", "run", "status", "cached", "cost", "latency_s",
                "prompt_tokens", "completion_tokens", "cache_read_tokens", "attempts", "note", "reasoning_tokens")
        vals = [time.time() if c == "t" else row.get(c) for c in cols]
        with self._lock:
            self._db.execute(f"INSERT INTO ledger ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)
            self._db.commit()
            prov, cost = row.get("provider"), row.get("cost") or 0.0
            if cost and prov in self._spent:   # this process's own spend is counted at once
                t, total = self._spent[prov]
                self._spent[prov] = (t, total + cost)

    SPENT_TTL = 5.0   # seconds a provider's total is reused before the ledger is read again

    def spent(self, provider: str, run: str | None = None) -> float:
        """A provider's spend from the ledger. The total is read again at most every SPENT_TTL seconds; in
        between it grows by this process's own calls, so only other processes' spend can lag, by seconds."""
        if run is None:
            with self._lock:
                hit = self._spent.get(provider)
            if hit is not None and time.time() - hit[0] < self.SPENT_TTL:
                return hit[1]
        q, args = "SELECT COALESCE(SUM(cost), 0) FROM ledger WHERE provider = ?", [provider]
        if run is not None:
            q += " AND run = ?"
            args.append(run)
        with self._lock:
            total = float(self._db.execute(q, args).fetchone()[0])
            if run is None:
                self._spent[provider] = (time.time(), total)
        return total

    def mark_budget_start(self, gpu_spent: float = 0.0) -> dict:
        """Mark the start of a new study (scripts/budget_start.py). From then on every budget counts only what
        is spent after the mark, so the records of an earlier study never block a rerun."""
        with self._lock:
            rows = self._db.execute("SELECT provider, COALESCE(SUM(cost), 0) FROM ledger GROUP BY provider").fetchall()
            spent = {p: float(c) for p, c in rows if p is not None}
            spent["gpu"] = float(gpu_spent)
            self._db.execute("INSERT INTO budget_start VALUES (?, ?)", (time.time(), json.dumps(spent)))
            self._db.commit()
            self._start = spent
        return spent

    def budget_spent(self, provider: str) -> float:
        """What a budget counts: the provider's spend since the start mark, or all of it when there is none."""
        return self.spent(provider) - self._start.get(provider, 0.0)

    def rows(self, run: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM ledger", []
        if run is not None:
            q += " WHERE run = ?"
            args.append(run)
        with self._lock:
            cur = self._db.execute(q + " ORDER BY id", args)
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]


def no_think(messages: list[dict]) -> list[dict]:
    """Qwen3's own switch for answering without a thinking phase: "/no_think" at the end of the latest
    user message. It is the only control Qwen3-32B obeyed on the endpoint we used (probed Nov 27)."""
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            if not m["content"].rstrip().endswith("/no_think"):
                m["content"] = m["content"].rstrip() + " /no_think"
            break
    return out


class CacheMiss(Stopped):
    """Cache-only mode is on and this request is not in the cache, so nothing was sent."""


# The notebook replays the study from the cache: with this on, a request the cache cannot answer stops with
# CacheMiss instead of being sent, so reading the notebook again can never spend anything
CACHE_ONLY = os.environ.get("MEMO_CACHE_ONLY") == "1"


def set_cache_only(on: bool) -> None:
    global CACHE_ONLY
    CACHE_ONLY = bool(on)


def check_stop() -> None:
    if CACHE_ONLY:
        raise CacheMiss("cache-only mode is on and this request is not in the cache, so it was not sent")
    if config.STOP_FILE.exists():
        raise Stopped(f"{config.portable(config.STOP_FILE)} exists; move it aside to let calls through")


def _classify(status: int, body: str) -> str:
    low = body.lower()
    if status == 429 and any(w in low for w in ("insufficient", "balance", "quota exceeded", "quota exhausted")):
        return "quota"
    if status == 429:
        return "busy"
    if status in (401, 403):
        return "denied"
    if status == 404 and "does not exist" in low:
        return "missing"
    if status in (400, 404, 413, 422):
        return "rejected"
    return "retry"


class ChatClient:
    """Streams OpenAI-format chat completions, with a cap on calls in flight and a budget per provider."""

    def __init__(self, store: Store, *, provider: str, base_url: str, key_file: Path | None,
                 prices: dict, per_request: bool = False, budget: float = float("inf"),
                 max_inflight: int = 16, extra_body: dict | None = None, read_timeout: float = 300,
                 transport: httpx.BaseTransport | None = None, other_spend=None):
        self.store = store
        self.provider = provider
        self.prices = prices
        self.per_request = per_request
        self.budget = budget
        self.other_spend = other_spend  # spend outside this ledger that shares the budget (the GPU's, for the Qwen API)
        self.extra_body = extra_body or {}
        self._gate = threading.BoundedSemaphore(max_inflight)
        self._cool_lock = threading.Lock()
        self._cool_until = 0.0   # after a 429 every caller of this client waits, so retries do not pile up
        # the endpoint and the key are read at the first call that has to be sent, so a replay needs neither
        self._base_url, self._key, self._transport = base_url, key_file, transport
        self._timeout = httpx.Timeout(connect=30, read=read_timeout, write=60, pool=900)
        self._connections = max_inflight + 4
        self._opening = threading.Lock()
        self._client: httpx.Client | None = None

    @property
    def _http(self) -> httpx.Client:
        """The HTTP client, opened at the first call that is not in the cache."""
        with self._opening:
            if self._client is None:
                headers = {"User-Agent": config.BROWSER_UA, "Accept": "text/event-stream"}
                if self._key is not None:
                    key = self._key() if callable(self._key) else Path(self._key).read_text(encoding="utf-8").strip()
                    headers["Authorization"] = f"Bearer {key}"   # read once, never printed
                    headers["api_key"] = key                     # some endpoints read the key from this header
                url = self._base_url() if callable(self._base_url) else self._base_url
                self._client = httpx.Client(base_url=url, headers=headers, transport=self._transport,
                                            timeout=self._timeout, limits=httpx.Limits(max_connections=self._connections))
            return self._client

    def cost_of(self, model: str, usage: dict) -> float:
        if self.per_request:
            return float(self.prices.get(model, 0.0))
        p_in, p_out = self.prices.get(model, (0.0, 0.0))
        return (usage.get("prompt_tokens", 0) * p_in + usage.get("completion_tokens", 0) * p_out) / 1e6

    def _estimate(self, model: str, body: dict) -> float:
        """An upper bound on one call's cost, checked against the budget before sending."""
        if self.per_request:
            return float(self.prices.get(model, 0.0))
        p_in, p_out = self.prices.get(model, (0.0, 0.0))
        prompt_tokens = len(json.dumps(body["messages"])) / 3.0
        return (prompt_tokens * p_in + body.get("max_tokens", 4096) * p_out) / 1e6

    @staticmethod
    def _fold(line: str, acc: dict) -> None:
        line = line.strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            return
        chunk = json.loads(line[5:])
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            acc["reasoning"] += delta.get("reasoning_content") or delta.get("reasoning") or ""
            acc["text"] += delta.get("content") or ""
            acc["stop"] = choice.get("finish_reason") or acc["stop"]
        if chunk.get("usage"):
            acc["usage"] = chunk["usage"]

    def _once(self, body: dict) -> dict:
        acc = {"text": "", "reasoning": "", "stop": "", "usage": {}}
        started = time.perf_counter()
        with self._http.stream("POST", "/chat/completions", json=body) as r:
            if r.status_code != 200:
                raise httpx.HTTPStatusError(r.read().decode("utf-8", "replace")[:600], request=r.request, response=r)
            for line in r.iter_lines():
                if time.perf_counter() - started > 900:
                    raise TimeoutError("the call ran past its 900 s deadline")
                self._fold(line, acc)
        if not acc["stop"]:
            raise ConnectionError("the stream ended without a finish_reason")
        return acc

    def _reply(self, acc: dict, model: str, role: str, latency: float, cached: bool, cost: float,
               attempts: int) -> Reply:
        ok = bool(acc["text"].strip())
        return Reply(ok, acc["text"], model, role, latency, cached, cost, 200, stop_reason=acc["stop"],
                     error="" if ok else "empty reply", usage=acc.get("usage") or {},
                     reasoning=acc.get("reasoning", ""), attempts=attempts)

    def chat(self, model: str, messages: list[dict], *, role: str, run: str = "", temperature: float = 0.0,
             max_tokens: int = 4096, json_mode: bool = False, draw: int = 0, use_cache: bool = True,
             fingerprint: str = "", max_attempts: int = 6, extra: dict | None = None) -> Reply:
        """One completion. `draw` separates independent samples of the same request in the cache;
        `fingerprint` names the exact weights behind a served model (our Memories), so a retrained
        Memory never replays an older one's answers."""
        if model in config.NO_THINK_SWITCH:
            messages = no_think(messages)
        body = {"model": model, "messages": messages, "stream": True, "max_tokens": max_tokens,
                "temperature": temperature, "stream_options": {"include_usage": True}, **self.extra_body}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if extra:
            body.update(extra)
        key = digest(self.provider, fingerprint, body, draw)
        if use_cache:
            hit = self.store.get(key)
            if hit is not None:
                acc, lat = hit
                self.store.record(provider=self.provider, model=model, role=role, run=run, status=200,
                                  cached=1, cost=0.0, latency_s=lat, attempts=0)
                return self._reply(acc, model, role, lat, True, 0.0, 0)
        check_stop()
        other = self.other_spend() if self.other_spend else 0.0
        free = not self.prices and not self.per_request   # our own Memory servers: nothing to budget
        if not free and self.store.budget_spent(self.provider) + other + self._estimate(model, body) > self.budget:
            raise BudgetExceeded(f"the {self.provider} budget of {self.budget} would be crossed "
                                 f"(spent {self.store.budget_spent(self.provider):.3f} here, {other:.3f} elsewhere)")
        attempt, last, status = 0, "", None
        with self._gate:
            while attempt < max_attempts:
                attempt += 1
                wait = self._cool_until - time.time()
                if wait > 0:
                    time.sleep(wait + random.random())
                t0 = time.perf_counter()
                try:
                    acc = self._once(body)
                except httpx.HTTPStatusError as e:
                    status = e.response.status_code
                    action = _classify(status, str(e))
                    if action in ("quota", "denied"):
                        raise AccessDenied(f"HTTP {status}: {str(e)[:200]}") from None
                    if action == "missing":
                        raise ModelMissing(f"HTTP {status} from {self.provider}: {str(e)[:300]}") from None
                    last = f"HTTP {status}: {str(e)[:300]}"
                    if action == "rejected":
                        break
                    delay = min(90, 5 * 2 ** (attempt - 1)) * (0.5 + random.random())
                    if status == 429:
                        with self._cool_lock:
                            self._cool_until = max(self._cool_until, time.time() + delay)
                    time.sleep(delay)
                    continue
                except (httpx.HTTPError, ConnectionError, TimeoutError, json.JSONDecodeError) as e:
                    last = f"{type(e).__name__}: {e}"
                    time.sleep(min(60, 3 * 2 ** (attempt - 1)) * (0.5 + random.random()))
                    continue
                latency = time.perf_counter() - t0
                usage = acc.get("usage") or {}
                cost = self.cost_of(model, usage)
                self.store.record(provider=self.provider, model=model, role=role, run=run, status=200, cached=0,
                                  cost=cost, latency_s=latency, attempts=attempt,
                                  prompt_tokens=usage.get("prompt_tokens"),
                                  completion_tokens=usage.get("completion_tokens"),
                                  reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                                  note="" if usage else "no usage reported")
                reply = self._reply(acc, model, role, latency, False, cost, attempt)
                if reply.ok:
                    stored = self.store.put(key, self.provider, model, acc, latency)
                    if stored != acc:  # another process stored this request first: use its answer
                        reply = self._reply(stored, model, role, latency, False, cost, attempt)
                return reply
        self.store.record(provider=self.provider, model=model, role=role, run=run, status=status, cached=0,
                          cost=0.0, latency_s=0.0, attempts=attempt, note=last[:200])
        return Reply(False, "", model, role, 0.0, False, 0.0, status, error=last or "no attempt", attempts=attempt)


def qwen_api(store: Store, **kw) -> ChatClient:
    """The per-token Qwen models (QWEN_API_BASE_URL), billed in USD by the tokens each answer reports. The rented
    GPU was paid from the same account, so the budget check counts both."""
    from . import gpu

    return ChatClient(store, provider="qwen-api", base_url=config.qwen_api_base_url, key_file=config.qwen_api_key,
                      prices=config.QWEN_API_PRICE, budget=config.CLOUD_TOTAL_USD, other_spend=gpu.budget_spent, **kw)


def local_vllm(store: Store, port: int, **kw) -> ChatClient:
    """A model we serve ourselves on the GPU machine, reached through the SSH tunnel; it costs nothing here
    because the GPU's hours are metered by the VM ledger instead."""
    return ChatClient(store, provider="vllm", base_url=f"http://127.0.0.1:{port}/v1", key_file=None,
                      prices={}, max_inflight=kw.pop("max_inflight", 64), **kw)


class ClaudeClient:
    """Claude through the official SDK. The settings follow the API rules for these models: no sampling
    parameters, no prefill, structured outputs for JSON, and no server-side fallbacks, so the model under
    test is always the model that answered."""

    def __init__(self, store: Store, *, budget: float = config.CLAUDE_BUDGET_USD, max_inflight: int = 8,
                 client=None):
        self.store = store
        self.budget = budget
        self._gate = threading.BoundedSemaphore(max_inflight)
        self._sdk = client                 # a test passes its own; otherwise it opens at the first paid call
        self._opening = threading.Lock()

    @property
    def _client(self):
        """The SDK client, opened at the first call that is not in the cache, so a replay needs no key."""
        with self._opening:
            if self._sdk is None:
                import anthropic

                # several systems run at once in the main evaluation, so a rate-limited call is retried longer
                self._sdk = anthropic.Anthropic(api_key=config.claude_api_key(), max_retries=6)
            return self._sdk

    @staticmethod
    def usd(model: str, usage: dict, batch: bool = False) -> float:
        p_in, p_out = config.CLAUDE_PRICE[model]
        cost = (usage.get("input_tokens", 0) * p_in
                + usage.get("cache_creation_input_tokens", 0) * p_in * config.CLAUDE_CACHE_WRITE
                + usage.get("cache_read_input_tokens", 0) * p_in * config.CLAUDE_CACHE_READ[model]
                + usage.get("output_tokens", 0) * p_out) / 1e6
        return cost * (config.BATCH_DISCOUNT if batch else 1.0)

    @staticmethod
    def params(model: str, system: str, messages: list[dict], *, max_tokens: int, schema: dict | None,
               cache: bool) -> dict:
        """The request body. Thinking is off: Sonnet 5.5 takes `between_tools` for that (it rejects
        `disabled`), Haiku 5.5 takes `disabled`. Effort stays the model's default level, `high`."""
        thinking = {"type": "between_tools"} if model == config.SONNET else {"type": "disabled"}
        msgs = json.loads(json.dumps(messages))
        if cache and msgs:
            last = msgs[-1]
            if isinstance(last.get("content"), str):
                last["content"] = [{"type": "text", "text": last["content"]}]
            last["content"][-1]["cache_control"] = {"type": "ephemeral"}
        out = {"effort": "high"}
        if schema is not None:
            out["format"] = {"type": "json_schema", "schema": schema}
        return {"model": model, "system": system, "messages": msgs, "max_tokens": max_tokens,
                "thinking": thinking, "output_config": out}

    def chat(self, model: str, system: str, messages: list[dict], *, role: str, run: str = "",
             max_tokens: int = 2048, schema: dict | None = None, cache: bool = False, draw: int = 0,
             use_cache: bool = True) -> Reply:
        params = self.params(model, system, messages, max_tokens=max_tokens, schema=schema, cache=cache)
        key = digest("claude", params, draw)
        if use_cache:
            hit = self.store.get(key)
            if hit is not None:
                data, lat = hit
                self.store.record(provider="claude", model=model, role=role, run=run, status=200, cached=1,
                                  cost=0.0, latency_s=lat, attempts=0)
                return self.reply(data, model, role, lat, True, 0.0)
        check_stop()
        p_in, p_out = config.CLAUDE_PRICE[model]
        est = ((len(json.dumps(messages)) + len(system)) / 3.0 * p_in + max_tokens * p_out) / 1e6
        if self.store.budget_spent("claude") + est > self.budget:
            raise BudgetExceeded(f"the Claude budget of {self.budget} USD would be crossed (estimate {est:.4f})")
        import anthropic

        with self._gate:
            t0 = time.perf_counter()
            try:
                with self._client.messages.stream(**params) as stream:
                    msg = stream.get_final_message()
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
                raise AccessDenied(f"the Claude key was refused (HTTP {e.status_code}); nothing was charged") from None
            latency = time.perf_counter() - t0
        data = msg.model_dump(mode="json")
        usage = data.get("usage") or {}
        cost = self.usd(model, usage)
        self.store.record(provider="claude", model=model, role=role, run=run, status=200, cached=0, cost=cost,
                          latency_s=latency, attempts=1, prompt_tokens=usage.get("input_tokens"),
                          completion_tokens=usage.get("output_tokens"),
                          cache_read_tokens=usage.get("cache_read_input_tokens"),
                          note="refusal" if data.get("stop_reason") == "refusal" else "")
        reply = self.reply(data, model, role, latency, False, cost)
        if reply.ok:
            stored = self.store.put(key, "claude", model, data, latency)
            if stored != data:
                reply = self.reply(stored, model, role, latency, False, cost)
        return reply

    @staticmethod
    def reply(data: dict, model: str, role: str, latency: float, cached: bool, cost: float) -> Reply:
        stop = data.get("stop_reason") or ""
        text = "".join(b.get("text") or "" for b in data.get("content") or [] if b.get("type") == "text")
        if stop == "refusal":  # a refusal is scored as a failed turn, never replaced by another model's answer
            return Reply(False, text, model, role, latency, cached, cost, 200, stop_reason=stop,
                         error="refusal", usage=data.get("usage") or {}, attempts=0 if cached else 1)
        ok = bool(text.strip())
        return Reply(ok, text, model, role, latency, cached, cost, 200, stop_reason=stop,
                     error="" if ok else "empty reply", usage=data.get("usage") or {}, attempts=0 if cached else 1)

    def batch(self, model: str, items: list[tuple[str, str, list[dict]]], *, role: str, run: str = "",
              max_tokens: int = 512, schema: dict | None = None, poll_s: float = 30.0,
              deadline_s: float = 6 * 3600) -> dict[str, Reply]:
        """Many independent requests through the Batch API at half price. `items` holds
        (custom_id, system, messages). Cached items are answered from the cache and never sent."""
        out, todo = {}, []
        for cid, system, messages in items:
            params = self.params(model, system, messages, max_tokens=max_tokens, schema=schema, cache=False)
            key = digest("claude", params, 0)
            hit = self.store.get(key)
            if hit is not None:
                data, lat = hit
                self.store.record(provider="claude", model=model, role=role, run=run, status=200, cached=1,
                                  cost=0.0, latency_s=lat, attempts=0, note="batch")
                out[cid] = self.reply(data, model, role, lat, True, 0.0)
            else:
                todo.append((cid, key, params))
        if not todo:
            return out
        check_stop()
        p_in, p_out = config.CLAUDE_PRICE[model]
        est = sum((len(json.dumps(p["messages"])) + len(p["system"])) / 3.0 * p_in + max_tokens * p_out
                  for _, _, p in todo) / 1e6 * config.BATCH_DISCOUNT
        if self.store.budget_spent("claude") + est > self.budget:
            raise BudgetExceeded(f"the Claude budget of {self.budget} USD would be crossed by this batch ({est:.2f})")
        by_id = {f"r{i}": (cid, key) for i, (cid, key, _) in enumerate(todo)}
        batch = self._client.messages.batches.create(
            requests=[{"custom_id": f"r{i}", "params": p} for i, (_, _, p) in enumerate(todo)])
        started = time.time()
        while True:
            batch = self._client.messages.batches.retrieve(batch.id)
            if batch.processing_status == "ended":
                break
            if time.time() - started > deadline_s:
                raise TimeoutError(f"batch {batch.id} did not end within {deadline_s} s")
            time.sleep(poll_s)
        for res in self._client.messages.batches.results(batch.id):
            cid, key = by_id[res.custom_id]
            if res.result.type != "succeeded":
                self.store.record(provider="claude", model=model, role=role, run=run, status=None, cached=0,
                                  cost=0.0, latency_s=0.0, attempts=1, note=f"batch {res.result.type}")
                out[cid] = Reply(False, "", model, role, 0.0, False, 0.0, None, error=f"batch {res.result.type}")
                continue
            data = res.result.message.model_dump(mode="json")
            usage = data.get("usage") or {}
            cost = self.usd(model, usage, batch=True)
            self.store.record(provider="claude", model=model, role=role, run=run, status=200, cached=0,
                              cost=cost, latency_s=0.0, attempts=1, prompt_tokens=usage.get("input_tokens"),
                              completion_tokens=usage.get("output_tokens"), note="batch")
            reply = self.reply(data, model, role, 0.0, False, cost)
            if reply.ok:
                self.store.put(key, "claude", model, data, 0.0)
            out[cid] = reply
        return out
