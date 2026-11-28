"""The GPU ledger, the hard stop, attaching a machine, and the shell lines that serve and stop vLLM."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from memokit import gpu


def write(ledger, events):
    ledger.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")


@pytest.fixture(autouse=True)
def no_start_mark(monkeypatch):
    """These tests use their own ledgers, never a start mark from the project's runs/."""
    monkeypatch.setattr(gpu, "start_mark", lambda: {})


def test_spent_counts_running_intervals_at_price_plus_address(tmp_path):
    led = tmp_path / "l.jsonl"
    write(led, [{"t": 0, "event": "create", "vm": 1, "usd_per_hour": 0.5},
                {"t": 3600, "event": "hibernate", "vm": 1},
                {"t": 7200, "event": "restore", "vm": 1, "usd_per_hour": 0.5},
                {"t": 9000, "event": "delete", "vm": 1}])
    # 1 hour, then hibernated for an hour (free), then half an hour
    assert abs(gpu.spent(now=99999, ledger=led) - 1.5 * (0.5 + gpu.ADDRESS_USD_PER_HOUR)) < 1e-9


def test_a_machine_still_running_is_charged_up_to_now(tmp_path):
    led = tmp_path / "l.jsonl"
    write(led, [{"t": 0, "event": "create", "vm": 7, "usd_per_hour": 0.4}])
    assert abs(gpu.spent(now=1800, ledger=led) - 0.5 * (0.4 + gpu.ADDRESS_USD_PER_HOUR)) < 1e-9


def test_the_budget_stop(tmp_path, monkeypatch):
    led = tmp_path / "l.jsonl"
    write(led, [{"t": 0, "event": "create", "vm": 1, "usd_per_hour": 0.5}, {"t": 36000, "event": "delete", "vm": 1}])
    monkeypatch.setattr(gpu, "LEDGER", led)
    monkeypatch.setattr(gpu, "api_spent", lambda: 0.0)
    # 10 hours at 0.50 plus the address is already about 5.07 USD; 10 more hours would cross the 10 USD stop
    gpu.check_budget(9.0, 0.5)
    with pytest.raises(gpu.GpuBudgetExceeded):
        gpu.check_budget(10.0, 0.5)


def test_the_budget_stop_counts_only_spending_after_the_start_mark(tmp_path, monkeypatch):
    led = tmp_path / "l.jsonl"
    write(led, [{"t": 0, "event": "create", "vm": 1, "usd_per_hour": 0.5}, {"t": 36000, "event": "delete", "vm": 1}])
    monkeypatch.setattr(gpu, "LEDGER", led)
    monkeypatch.setattr(gpu, "api_spent", lambda: 4.0)
    # an earlier study's 5.07 USD of GPU and 4 USD of API leave room for under 2 more hours
    with pytest.raises(gpu.GpuBudgetExceeded):
        gpu.check_budget(2.0, 0.5)
    # a mark set after that study makes the whole cap available again
    monkeypatch.setattr(gpu, "start_mark", lambda: {"gpu": gpu.spent(), "qwen-api": 4.0})
    gpu.check_budget(18.0, 0.5)


def test_the_api_and_the_gpu_share_one_cap(tmp_path, monkeypatch):
    led = tmp_path / "l.jsonl"
    write(led, [{"t": 0, "event": "create", "vm": 1, "usd_per_hour": 0.5}, {"t": 7200, "event": "delete", "vm": 1}])
    monkeypatch.setattr(gpu, "LEDGER", led)
    monkeypatch.setattr(gpu, "api_spent", lambda: 7.0)
    # 2 GPU hours (about 1.01 USD) plus 7 USD of API leaves under 2 USD: 4 more hours would cross 10 USD
    gpu.check_budget(1.5, 0.5)
    with pytest.raises(gpu.GpuBudgetExceeded):
        gpu.check_budget(4.0, 0.5)


def test_attach_and_release_bracket_the_billed_time(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "LEDGER", tmp_path / "l.jsonl")
    monkeypatch.setattr(gpu, "STATE", tmp_path / "vm.json")
    monkeypatch.setattr(gpu, "api_spent", lambda: 0.0)
    v = gpu.attach("10.0.0.1", 0.4, "RTX A6000", hours=2)
    assert v["id"] == 1 and json.loads((tmp_path / "vm.json").read_text(encoding="utf-8"))["ip"] == "10.0.0.1"
    gpu.release()
    events = [json.loads(x)["event"] for x in (tmp_path / "l.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events == ["create", "delete"]
    assert gpu.attach("10.0.0.2", 0.4, "RTX A6000", hours=1)["id"] == 2   # a second machine gets its own id


def test_serve_line_records_the_servers_own_pid_inside_memo():
    """Braces keep `&` to the server, so the pid file is written in ~/memo/logs after the cd and holds the
    server's own pid. Without them no pid file was ever written and every stop killed nothing."""
    line = gpu.serve_line("halfB", "vllm serve ckpt/halfB --port 8101 --served-model-name halfB")
    assert line.startswith("cd ~/memo && ")
    assert "{ setsid nohup vllm serve" in line and "& echo $! > logs/serve_halfB.pid; }" in line
    assert "| tee" not in line


def test_stop_patterns_match_their_server_and_never_the_shell_running_them():
    main = "/home/ubuntu/venv/bin/python vllm serve ckpt/main/epoch12 --port 8101 --served-model-name main --seed 0"
    ep4 = "/home/ubuntu/venv/bin/python vllm serve ckpt/main/epoch4 --port 8102 --served-model-name mainep4 --seed 0"
    one = re.compile("[-]-served-model-name main ")
    assert one.search(main) and not one.search(ep4)
    assert not one.search(gpu.stop_line("main"))
    every = re.compile("[v]llm serve|[V]LLM::EngineCore")
    assert every.search(main) and every.search("VLLM::EngineCore")
    assert not every.search(gpu.stop_line())


def bash() -> str | None:
    if os.name == "nt":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        return str(git_bash) if git_bash.exists() else None
    return shutil.which("bash")


def test_serve_stop_and_prune_lines_are_valid_shell():
    sh = bash()
    if sh is None:
        pytest.skip("no bash on this machine")
    for line in (gpu.serve_line("x", "vllm serve m --port 1"), gpu.stop_line("x"), gpu.stop_line(), gpu.PRUNE_HF):
        assert subprocess.run([sh, "-n", "-c", line], capture_output=True).returncode == 0, line
