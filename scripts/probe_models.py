"""Probe every paid endpoint once before building on it: does it answer, does it report tokens, can
thinking be turned off, and does JSON mode hold? Costs well under a cent. Results go to
runs/probes/probe_models.json; keys are read at runtime and never printed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import clients, config  # noqa: E402

OUT = config.RUNS / "probes" / "probe_models.json"
ASK = [{"role": "user", "content": "In one word, what is the capital of France?"}]
ASK_JSON = [{"role": "user", "content": 'Return a JSON object {"capital": <the capital of France>} and nothing else.'}]


def row(name, r: clients.Reply) -> dict:
    u = r.usage or {}
    return {"probe": name, "ok": r.ok, "status": r.status, "text": r.text[:80], "error": r.error[:160],
            "prompt_tokens": u.get("prompt_tokens") or u.get("input_tokens"),
            "completion_tokens": u.get("completion_tokens") or u.get("output_tokens"),
            "reasoning_chars": len(r.reasoning or ""), "latency_s": round(r.latency_s, 2),
            "cost_usd": round(r.cost, 7), "stop": r.stop_reason}


def main() -> None:
    store = clients.Store()
    hs = clients.qwen_api(store, max_inflight=2)
    out = []
    for model in (config.QFLASH, config.Q32B):
        variants = [
            ("plain", {}),
            ("chat_template_kwargs.enable_thinking=false", {"chat_template_kwargs": {"enable_thinking": False}}),
            ("enable_thinking=false", {"enable_thinking": False}),
        ]
        for name, extra in variants:
            r = hs.chat(model, ASK, role="probe", run="probe", max_tokens=600, extra=extra, use_cache=False)
            out.append({"model": model, **row(name, r)})
        r = hs.chat(model, ASK_JSON, role="probe", run="probe", max_tokens=600, json_mode=True,
                    extra={"chat_template_kwargs": {"enable_thinking": False}}, use_cache=False)
        parsed = None
        try:
            parsed = clients.extract_json(r.text)
        except ValueError:
            pass
        out.append({"model": model, **row("json_mode", r), "parsed": parsed})

    claude = clients.ClaudeClient(store)
    schema = {"type": "object", "properties": {"capital": {"type": "string"}}, "required": ["capital"],
              "additionalProperties": False}
    for model in (config.SONNET, config.HAIKU):
        r = claude.chat(model, "Answer briefly.", ASK_JSON, role="probe", run="probe", max_tokens=200,
                        schema=schema, use_cache=False)
        parsed = None
        try:
            parsed = json.loads(r.text)
        except ValueError:
            pass
        out.append({"model": model, **row("structured_output", r), "parsed": parsed})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  {'model':<20} {'probe':<44} {'ok':<5} {'in':>5} {'out':>5} {'think':>6} {'secs':>6} {'usd':>10}  text")
    for o in out:
        print(f"  {o['model'].split('/')[-1]:<20} {o['probe']:<44} {str(o['ok']):<5} {str(o['prompt_tokens']):>5} "
              f"{str(o['completion_tokens']):>5} {o['reasoning_chars']:>6} {o['latency_s']:>6} {o['cost_usd']:>10.7f}  "
              f"{(o['text'] or o['error'])[:60]!r}")
    print(f"\n  spent on probes: qwen-api {store.spent('qwen-api', 'probe'):.6f} USD, claude {store.spent('claude', 'probe'):.6f} USD")


if __name__ == "__main__":
    main()
