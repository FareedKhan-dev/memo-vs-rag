"""The GPU machine: a Linux box with one 48 GB card that trains and serves the Memory, reached over SSH.

Any machine works. `scripts/gpu_ctl.py attach IP --usd-per-hour P` records it, and `release` records that it
was stopped; the study itself ran on a rented RTX A6000. Every attach and release goes into
runs/gpu/ledger.jsonl with its time and hourly price, so what the GPU has cost is known at any moment, and the
hard stop of config.GPU_BUDGET_USD is checked before a machine is attached. SSH is the only way in: every
server on the machine binds to 127.0.0.1 and is reached through a tunnel.

    MEMO_SSH        the ssh program (default: ssh on the PATH)
    MEMO_SCP        the scp program (default: scp on the PATH)
    MEMO_SSH_KEY    the private key for the machine (default: .ssh/memo_key in the project)
    MEMO_SSH_USER   the user on the machine (default: ubuntu)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from . import config

SSH = os.environ.get("MEMO_SSH") or shutil.which("ssh") or "ssh"
SCP = os.environ.get("MEMO_SCP") or shutil.which("scp") or "scp"
KEY = Path(os.environ.get("MEMO_SSH_KEY") or config.ROOT / ".ssh" / "memo_key")
USER = os.environ.get("MEMO_SSH_USER", "ubuntu")
ADDRESS_USD_PER_HOUR = 0.00672   # the public address, billed by the hour beside the card in the study
LEDGER = config.RUNS / "gpu" / "ledger.jsonl"
STATE = config.RUNS / "gpu" / "vm.json"


class GpuBudgetExceeded(RuntimeError):
    """Starting or keeping this machine would cross the GPU budget."""


def _log(event: str, **kw) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "event": event, **kw}) + "\n")


def spent(now: float | None = None, ledger: Path | None = None) -> float:
    """USD the GPU has cost so far: every interval a machine was running (create or restore until hibernate
    or delete), at its hourly price plus the public address. Billing is counted from the start, the cautious end."""
    ledger = ledger or LEDGER
    if not ledger.exists():
        return 0.0
    now = time.time() if now is None else now
    running, total = {}, 0.0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        vid = e.get("vm")
        if e["event"] in ("create", "restore"):
            running[vid] = (e["t"], e["usd_per_hour"])
        elif e["event"] in ("hibernate", "delete") and vid in running:
            t0, price = running.pop(vid)
            total += (e["t"] - t0) / 3600 * (price + ADDRESS_USD_PER_HOUR)
    for t0, price in running.values():
        total += (now - t0) / 3600 * (price + ADDRESS_USD_PER_HOUR)
    return total


def api_spent() -> float:
    """What the per-token Qwen API has cost, from the shared ledger; it was paid from the same account."""
    import sqlite3

    db = config.RUNS / "models.sqlite"
    if not db.exists():
        return 0.0
    con = sqlite3.connect(str(db))
    try:
        return float(con.execute("SELECT COALESCE(SUM(cost), 0) FROM ledger WHERE provider = 'qwen-api'").fetchone()[0])
    finally:
        con.close()


def start_mark() -> dict:
    """The latest start mark in the shared ledger (scripts/budget_start.py): each provider's spend, and the
    GPU's, when a new study began. Empty when no mark was set."""
    import sqlite3

    db = config.RUNS / "models.sqlite"
    if not db.exists():
        return {}
    con = sqlite3.connect(str(db))
    try:
        has = con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'budget_start'").fetchone()
        row = con.execute("SELECT spent FROM budget_start ORDER BY t DESC LIMIT 1").fetchone() if has else None
    finally:
        con.close()
    return json.loads(row[0]) if row else {}


def budget_spent() -> float:
    """What the GPU has cost since the start mark: the part its budget counts."""
    return spent() - start_mark().get("gpu", 0.0)


def api_budget_spent() -> float:
    """What the per-token Qwen API has cost since the start mark."""
    return api_spent() - start_mark().get("qwen-api", 0.0)


def check_budget(hours: float, usd_per_hour: float) -> None:
    """Refuse a machine that would take the GPU and the per-token API together past the cap."""
    need = budget_spent() + api_budget_spent() + hours * (usd_per_hour + ADDRESS_USD_PER_HOUR)
    if need > config.CLOUD_TOTAL_USD:
        raise GpuBudgetExceeded(f"{hours:.2f} h more at {usd_per_hour}/h would bring the GPU and the API to "
                                f"{need:.2f} USD together, past the {config.CLOUD_TOTAL_USD} USD stop")


def attach(ip: str, usd_per_hour: float, card: str, hours: float) -> dict:
    """Record a machine that is running now, after checking the budget for the hours it is expected to run."""
    check_budget(hours, usd_per_hour)
    prev = [json.loads(x) for x in LEDGER.read_text(encoding="utf-8").splitlines()] if LEDGER.exists() else []
    vm = {"id": 1 + max((e.get("vm", 0) for e in prev), default=0), "card": card, "usd_per_hour": usd_per_hour, "ip": ip}
    _log("create", vm=vm["id"], card=card, usd_per_hour=usd_per_hour)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(vm, indent=2), encoding="utf-8")
    return vm


def release() -> None:
    """Record that the machine was stopped, which ends its billing in the ledger. Stop it yourself as well."""
    vm = json.loads(STATE.read_text(encoding="utf-8"))
    _log("delete", vm=vm["id"])


def _ssh_base(ip: str) -> list[str]:
    return [SSH, "-i", str(KEY), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=30", "-o", "LogLevel=ERROR", f"{USER}@{ip}"]


def ssh(ip: str, command: str, timeout: int = 3600, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(_ssh_base(ip) + [command], capture_output=True, text=True, timeout=timeout,
                          check=check, encoding="utf-8", errors="replace")


def scp_to(ip: str, local: Path, remote: str) -> None:
    subprocess.run([SCP, "-r", "-i", str(KEY), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "LogLevel=ERROR", str(local), f"{USER}@{ip}:{remote}"], check=True, timeout=3600)


def scp_from(ip: str, remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([SCP, "-r", "-i", str(KEY), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "LogLevel=ERROR", f"{USER}@{ip}:{remote}", str(local)], check=True, timeout=3600)


def tunnel(ip: str, ports: list[int]) -> subprocess.Popen:
    """Forward each local port to the same port on the machine's 127.0.0.1. The caller ends it with terminate():
    this is the ssh process itself, not a launcher whose child could outlive it and keep the ports."""
    args = []
    for p in ports:
        args += ["-L", f"{p}:127.0.0.1:{p}"]
    return subprocess.Popen(_ssh_base(ip)[:-1] + ["-N", "-o", "ExitOnForwardFailure=yes"] + args + [_ssh_base(ip)[-1]])


def serve_line(name: str, command: str) -> str:
    """The shell line that starts a vLLM server in its own session and records the server's own pid.

    The braces keep `&` to the server alone. Without them `&` sends the whole `cd && ... &&` chain to the
    background, so the pid is written relative to the home folder (where there is no logs/ folder, so it is
    lost) and names the wrapping shell instead of the server: every later stop then killed nothing."""
    return (f"cd ~/memo && mkdir -p logs && export HF_HOME=~/memo/.hf-home && source ~/venv/bin/activate && "
            f"{{ setsid nohup {command} > logs/serve_{name}.log 2>&1 < /dev/null & echo $! > logs/serve_{name}.pid; }} "
            f"&& cat logs/serve_{name}.pid")


def stop_line(name: str | None = None) -> str:
    """The shell line that stops the vLLM server serving NAME, or every vLLM server when NAME is None.

    Servers are found by their command line, so a lost pid file cannot hide one, and each matching process
    group gets TERM and then KILL, which also ends vLLM's engine process. The first character of each pattern
    sits in brackets, so the pattern never matches the command line of the shell running it."""
    pat = f"[-]-served-model-name {name} " if name else "[v]llm serve|[V]LLM::EngineCore"
    groups = f"$(ps -eo pgid=,args= | grep -E -- '{pat}' | awk '{{print $1}}' | sort -u)"
    return (f"for g in {groups}; do kill -TERM -- -$g 2>/dev/null; done; sleep 10; "
            f"for g in {groups}; do kill -KILL -- -$g 2>/dev/null; done; sleep 2; "
            f"rm -f ~/memo/logs/serve_{name or '*'}.pid; "
            "nvidia-smi --query-gpu=memory.used --format=csv,noheader")


# Deletes the Hugging Face cache files that no model folder links to any more. This cache keeps the weights
# in one shared blobs/ folder, so removing a model's folder alone frees nothing: in the study the retrievers'
# 21.6 GB stayed after their folders were removed, and the next model's download ran out of disk.
PRUNE_HF = r"""cd ~/memo/.hf-home/hub 2>/dev/null || exit 0
find . -path ./blobs -prune -o -type l -print | while read -r l; do readlink -f "$l"; done | sort -u > /tmp/keep_blobs.txt
find blobs -type f 2>/dev/null | while read -r f; do
  grep -qxF "$(readlink -f "$f")" /tmp/keep_blobs.txt || rm -f "$f"
done
df -h / | tail -1"""


def served_models(ip: str, port: int) -> list[str]:
    """The model ids a server on the machine's 127.0.0.1:PORT answers with, or [] when nothing answers. A server
    is ready only when its own name is in this list: an earlier server left on the same port also answers."""
    out = ssh(ip, f"curl -s -m 5 127.0.0.1:{port}/v1/models", timeout=60, check=False).stdout
    try:
        return [m["id"] for m in json.loads(out)["data"]]
    except (ValueError, KeyError, TypeError):
        return []
