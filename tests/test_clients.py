"""The clients: cache and ledger, budgets, the STOP file, refusals, and the Claude request rules."""

import json
from types import SimpleNamespace

import httpx
import pytest

from memokit import clients, config


def sse(text: str, usage=None, stop="stop") -> bytes:
    lines = [{"choices": [{"delta": {"content": text}, "finish_reason": None}]},
             {"choices": [{"delta": {}, "finish_reason": stop}]}]
    if usage:
        lines.append({"choices": [], "usage": usage})
    return ("".join(f"data: {json.dumps(x)}\n\n" for x in lines) + "data: [DONE]\n\n").encode()


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STOP_FILE", tmp_path / "STOP")
    return clients.Store(tmp_path / "m.sqlite")


def make_client(store, handler, **kw):
    return clients.ChatClient(store, provider="qwen-api", base_url="http://test/v1", key_file=None,
                              prices={"m": (1.0, 2.0)}, transport=httpx.MockTransport(handler), **kw)


def test_cache_miss_then_hit_and_cost(store):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, content=sse("Paris", {"prompt_tokens": 1000, "completion_tokens": 500}))

    c = make_client(store, handler)
    msgs = [{"role": "user", "content": "Capital of France?"}]
    a = c.chat("m", msgs, role="test", run="t")
    b = c.chat("m", msgs, role="test", run="t")
    assert a.text == "Paris" and not a.cached
    assert abs(a.cost - (1000 * 1.0 + 500 * 2.0) / 1e6) < 1e-12
    assert b.cached and b.cost == 0.0 and b.text == "Paris"
    assert len(calls) == 1
    rows = store.rows("t")
    assert [r["cached"] for r in rows] == [0, 1]
    assert abs(store.spent("qwen-api") - a.cost) < 1e-12


def test_draws_and_fingerprints_are_separate_cache_entries(store):
    n = []

    def handler(request):
        n.append(1)
        return httpx.Response(200, content=sse(f"answer {len(n)}"))

    c = make_client(store, handler)
    msgs = [{"role": "user", "content": "q"}]
    c.chat("m", msgs, role="t", draw=0)
    c.chat("m", msgs, role="t", draw=1)
    c.chat("m", msgs, role="t", fingerprint="weights-a")
    c.chat("m", msgs, role="t", fingerprint="weights-a")
    assert len(n) == 3


def test_budget_is_checked_before_sending(store):
    def handler(request):
        raise AssertionError("nothing may be sent")

    c = make_client(store, handler, budget=1e-9)
    with pytest.raises(clients.BudgetExceeded):
        c.chat("m", [{"role": "user", "content": "hi"}], role="t")


def test_a_start_mark_leaves_earlier_spending_out_of_the_budget(store):
    def handler(request):
        return httpx.Response(200, content=sse("ok", {"prompt_tokens": 10, "completion_tokens": 10}))

    # an earlier study's spending, in the same ledger, already passes this client's budget
    store.record(provider="qwen-api", model="m", role="t", run="old", status=200, cached=0, cost=5.0)
    c = make_client(store, handler, budget=1.0)
    with pytest.raises(clients.BudgetExceeded):
        c.chat("m", [{"role": "user", "content": "hi"}], role="t")
    # after the mark only new spending counts, here and in any store opened on this ledger later
    assert store.mark_budget_start(gpu_spent=2.5) == {"qwen-api": 5.0, "gpu": 2.5}
    assert c.chat("m", [{"role": "user", "content": "hi"}], role="t").text == "ok"
    later = clients.Store(store.path)
    assert later.budget_spent("qwen-api") < 0.001 and later.spent("qwen-api") > 5.0


def test_stop_file_blocks_paid_calls(store, tmp_path):
    (tmp_path / "STOP").write_text("stop")
    c = make_client(store, lambda r: httpx.Response(200, content=sse("x")))
    with pytest.raises(clients.Stopped):
        c.chat("m", [{"role": "user", "content": "hi"}], role="t")


def test_refused_key_raises_access_denied(store):
    c = make_client(store, lambda r: httpx.Response(401, text="invalid key"))
    with pytest.raises(clients.AccessDenied):
        c.chat("m", [{"role": "user", "content": "hi"}], role="t")


def test_rejected_request_is_not_retried_and_not_cached(store):
    n = []

    def handler(request):
        n.append(1)
        return httpx.Response(400, text="bad parameter")

    c = make_client(store, handler)
    r = c.chat("m", [{"role": "user", "content": "hi"}], role="t")
    assert not r.ok and r.status == 400 and len(n) == 1
    assert store.get(clients.digest("qwen-api", "", {}, 0)) is None


def test_extract_json_tolerates_fences_and_words():
    assert clients.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert clients.extract_json('Sure. {"pairs": [{"q": "x", "a": "y"}]} Done.') == {"pairs": [{"q": "x", "a": "y"}]}
    assert clients.extract_json('{"s": "a } brace"}') == {"s": "a } brace"}
    with pytest.raises(ValueError):
        clients.extract_json("no json here")


class FakeAnthropic:
    """Stands in for the SDK: records every request and answers with a canned message."""

    def __init__(self, stop_reason="end_turn", text='{"answer": "Paris"}'):
        self.sent = []
        self.stop_reason, self.text = stop_reason, text
        self.messages = SimpleNamespace(stream=self._stream)

    def _stream(self, **params):
        self.sent.append(params)
        data = {"content": [{"type": "text", "text": self.text}], "stop_reason": self.stop_reason,
                "usage": {"input_tokens": 100, "output_tokens": 20}}

        class Ctx:
            def __enter__(self_inner):
                return SimpleNamespace(get_final_message=lambda: SimpleNamespace(model_dump=lambda mode: data))

            def __exit__(self_inner, *a):
                return False

        return Ctx()


def test_claude_requests_follow_the_model_rules(store):
    fake = FakeAnthropic()
    c = clients.ClaudeClient(store, client=fake)
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
    c.chat(config.SONNET, "sys", [{"role": "user", "content": "q"}], role="exec", schema=schema, cache=True)
    c.chat(config.HAIKU, "sys", [{"role": "user", "content": "q2"}], role="judge")
    sonnet, haiku = fake.sent
    for p in fake.sent:
        assert not {"temperature", "top_p", "top_k", "fallbacks"} & set(p)
        assert p["messages"][-1]["role"] == "user"  # never an assistant prefill
    assert sonnet["thinking"] == {"type": "between_tools"}
    assert haiku["thinking"] == {"type": "disabled"}
    assert sonnet["output_config"]["format"]["type"] == "json_schema"
    assert sonnet["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_claude_refusal_is_a_failed_turn(store):
    c = clients.ClaudeClient(store, client=FakeAnthropic(stop_reason="refusal", text=""))
    r = c.chat(config.SONNET, "sys", [{"role": "user", "content": "q"}], role="exec", run="r")
    assert not r.ok and r.error == "refusal"
    assert store.rows("r")[0]["note"] == "refusal"
    # a refusal is never cached, so a replay asks again instead of inventing an answer
    r2 = c.chat(config.SONNET, "sys", [{"role": "user", "content": "q"}], role="exec", run="r")
    assert not r2.cached


def test_claude_cost_uses_the_published_prices(store):
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000}
    assert abs(clients.ClaudeClient.usd(config.SONNET, usage) - (2 + 10 + 0.10)) < 1e-9
    assert abs(clients.ClaudeClient.usd(config.HAIKU, {"input_tokens": 1_000_000}, batch=True) - 0.05) < 1e-9


def test_no_think_switch_only_on_the_last_user_message_and_only_once():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    out = clients.no_think(msgs)
    assert out[1]["content"] == "a" and out[3]["content"] == "c /no_think"
    assert clients.no_think(out)[3]["content"] == "c /no_think"
    assert msgs[3]["content"] == "c"  # the caller's list is not changed


def test_cache_only_mode_replays_hits_and_refuses_misses(store, monkeypatch):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, content=sse("Paris"))

    c = make_client(store, handler)
    seen = [{"role": "user", "content": "Capital of France?"}]
    c.chat("m", seen, role="test", run="t")
    monkeypatch.setattr(clients, "CACHE_ONLY", True)
    assert c.chat("m", seen, role="test", run="t").cached
    with pytest.raises(clients.CacheMiss):
        c.chat("m", [{"role": "user", "content": "Capital of Spain?"}], role="test", run="t")
    assert len(calls) == 1


def test_a_port_serving_another_model_stops_the_run(store, tmp_path):
    """Wave 2 once met wave 1's servers on its ports: 404 "does not exist" on every Memory call, which the
    oracle read as "I don't know". That reply now stops the run, and the run saves nothing."""
    from memokit import experiments
    body = {"error": {"message": "The model `ties` does not exist. Valid aliases: zero.", "code": 404}}
    c = make_client(store, lambda r: httpx.Response(404, json=body))
    with pytest.raises(clients.ModelMissing):
        c.chat("m", [{"role": "user", "content": "hi"}], role="t")
    qs = [SimpleNamespace(qid=f"q{i}", hops=2, answers=["x"], question="?") for i in range(3)]

    def answer(q):
        return {"answer": c.chat("m", [{"role": "user", "content": q.question}], role="t").text}

    with pytest.raises(clients.ModelMissing):
        experiments.run("t", qs, answer, tmp_path, workers=2, log=lambda m: None)
    assert not (tmp_path / "t.jsonl").exists()
