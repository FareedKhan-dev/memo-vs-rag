"""Drive the GPU machine from the laptop, one subcommand at a time.

  gpu_ctl.py attach IP --usd-per-hour P [--card NAME] [--hours H]   record your GPU machine, wait for SSH
  gpu_ctl.py push PATH [PATH ...]            copy files or folders into ~/memo on the machine
  gpu_ctl.py code                            copy memokit/ and vm/ into ~/memo
  gpu_ctl.py run NAME "COMMAND"              start COMMAND in ~/memo under nohup, log in ~/memo/logs/NAME.log
  gpu_ctl.py tail NAME [N]                   the last N lines of that log
  gpu_ctl.py wait REMOTE_FILE [--timeout S]  wait until a file exists on the machine
  gpu_ctl.py serve NAME MODEL PORT FRAC [--extra "ARGS"]   vLLM on 127.0.0.1:PORT using FRAC of GPU memory
  gpu_ctl.py tunnel PORT [PORT ...]          forward local ports to the machine (stays in the foreground)
  gpu_ctl.py stop NAME                       stop the vLLM server NAME (frees its GPU memory)
  gpu_ctl.py stop-all                        stop every vLLM server on the machine
  gpu_ctl.py pull REMOTE LOCAL               copy a file or folder back
  gpu_ctl.py release                         record that the machine was stopped (stop it yourself as well)
  gpu_ctl.py status                          the machine, the GPU and API spend so far, and the cap

The machine is any Linux box with one 48 GB card and SSH access as MEMO_SSH_USER (default ubuntu) with the
key in MEMO_SSH_KEY. Every attach and release is written to runs/gpu/ledger.jsonl; `attach` refuses a machine
when the hours asked for would cross the budget.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import config, gpu  # noqa: E402


def vm() -> dict:
    if not gpu.STATE.exists():
        sys.exit("no machine yet: run `gpu_ctl.py attach IP --usd-per-hour P` first")
    return json.loads(gpu.STATE.read_text(encoding="utf-8"))


def wait_ssh(ip: str, timeout: int = 600) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if gpu.ssh(ip, "echo ready", timeout=30, check=False).stdout.strip() == "ready":
                return
        except subprocess.TimeoutExpired:
            pass
        time.sleep(10)
    raise TimeoutError("SSH did not come up")


def push(paths: list[Path], base: Path = config.ROOT) -> None:
    ip = vm()["ip"]
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "push.tar.gz"
        with tarfile.open(tar, "w:gz") as tf:
            for p in paths:
                p = p.resolve()
                tf.add(p, arcname=p.relative_to(base.resolve()).as_posix(),
                       filter=lambda ti: None if "__pycache__" in ti.name else ti)
        gpu.ssh(ip, "mkdir -p ~/memo/logs")
        gpu.scp_to(ip, tar, "~/memo/push.tar.gz")
    gpu.ssh(ip, "cd ~/memo && tar xzf push.tar.gz && rm push.tar.gz")
    print(f"  pushed {len(paths)} path(s) to ~/memo")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--usd-per-hour", type=float, default=0.0)
    ap.add_argument("--card", default="one 48 GB GPU")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--extra", default="")
    a = ap.parse_args()

    if a.cmd == "attach":
        v = gpu.attach(a.args[0], a.usd_per_hour, a.card, a.hours)
        print(f"  machine {v['id']}: {v['card']} at {v['usd_per_hour']} USD/h; waiting for SSH", flush=True)
        wait_ssh(v["ip"])
        print(f"  ready at {v['ip']}; GPU spend so far {gpu.spent():.3f} USD", flush=True)
    elif a.cmd == "code":
        push([config.ROOT / "memokit", config.ROOT / "vm"])
    elif a.cmd == "push":
        push([Path(p) for p in a.args])
    elif a.cmd == "run":
        name, command = a.args[0], a.args[1]
        line = (f"cd ~/memo && mkdir -p logs && export HF_HOME=~/memo/.hf-home && source ~/venv/bin/activate 2>/dev/null; "
                f"setsid nohup bash -c {shlex.quote(command)} > logs/{name}.log 2>&1 < /dev/null & echo $!")
        print(f"  started {name}, pid {gpu.ssh(vm()['ip'], line).stdout.strip()}")
    elif a.cmd == "tail":
        n = a.args[1] if len(a.args) > 1 else "30"
        print(gpu.ssh(vm()["ip"], f"tail -n {n} ~/memo/logs/{a.args[0]}.log", check=False).stdout)
    elif a.cmd == "wait":
        target, deadline = a.args[0], time.time() + a.timeout
        while time.time() < deadline:
            r = gpu.ssh(vm()["ip"], f"test -e ~/memo/{target} && echo yes", check=False)
            if r.stdout.strip() == "yes":
                print(f"  {target} is there")
                return
            time.sleep(30)
        sys.exit(f"timed out waiting for {target}")
    elif a.cmd == "serve":
        name, model, port, frac = a.args[:4]
        command = (f"vllm serve {model} --host 127.0.0.1 --port {port} --served-model-name {name} "
                   f"--gpu-memory-utilization {frac} --seed 0 {a.extra}")
        # the SSH session can stay open behind the detached server, so the call is not waited on for long;
        # callers check the server through its port, by the model name it answers with
        try:
            pid = gpu.ssh(vm()["ip"], gpu.serve_line(name, command), timeout=30, check=False).stdout.strip()
        except subprocess.TimeoutExpired:
            pid = "(started; the SSH session stayed open)"
        print(f"  vLLM {name} on 127.0.0.1:{port}, pid {pid}")
    elif a.cmd in ("stop", "stop-all"):
        name = a.args[0] if a.cmd == "stop" else None
        out = gpu.ssh(vm()["ip"], gpu.stop_line(name), check=False, timeout=90).stdout
        print(f"  stopped {name or 'every vLLM server'}; GPU memory in use now: {out.strip()}")
    elif a.cmd == "tunnel":
        proc = gpu.tunnel(vm()["ip"], [int(p) for p in a.args])
        print(f"  tunnel up for ports {a.args} (Ctrl+C or kill pid {proc.pid} to close)", flush=True)
        proc.wait()
    elif a.cmd == "pull":
        gpu.scp_from(vm()["ip"], f"~/memo/{a.args[0]}", Path(a.args[1]))
        print(f"  pulled {a.args[0]} to {a.args[1]}")
    elif a.cmd == "release":
        gpu.release()
        print("  recorded as stopped: stop or delete the machine where you rented it as well")
    elif a.cmd == "status":
        v = json.loads(gpu.STATE.read_text(encoding="utf-8")) if gpu.STATE.exists() else {}
        if v:
            print(f"  machine {v['id']}: {v.get('card')} at {v.get('ip')}")
        print(f"  spend: GPU {gpu.spent():.3f} + Qwen API {gpu.api_spent():.3f} USD of {config.CLOUD_TOTAL_USD} USD")
    else:
        sys.exit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
