"""E8, calibration: the authors' released 1.5B MuSiQue Memory under our protocol.

Run during the main GPU stage (called by main_gpu.py). On the VM it serves the authors' Memory and the
paper's own Executive (Qwen2.5-32B-Instruct, the official 4-bit AWQ build), then runs our three-stage
protocol on the 200 test questions twice: with that Executive at the paper's temperatures, and with our
main Executive (Claude Haiku 5.5). The authors' Memory is asked the bare question, as it was trained.
Results: runs/eval/calib-authors-q25awq.jsonl and runs/eval/calib-authors-haiku.jsonl. They are judged
after the VM is deleted (main_gpu.py's judge phase), so the GPU never waits on a batch.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import clients, config, experiments, gpu, study  # noqa: E402
from memokit.executive import protocol  # noqa: E402

PY = sys.executable   # the interpreter running this script, so every step uses the same packages
CTL = [PY, "-X", "utf8", str(config.ROOT / "scripts" / "gpu_ctl.py")]
MEM_PORT, EXEC_PORT = 8111, 8112
OUT = config.RUNS / "eval"


def ctl(*args) -> str:
    return subprocess.run(CTL + list(args), capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def remote(cmd: str, timeout: int = 900) -> str:
    return gpu.ssh(json.loads(gpu.STATE.read_text(encoding="utf-8"))["ip"], cmd, timeout=timeout, check=False).stdout


def vm_ip() -> str:
    return json.loads(gpu.STATE.read_text(encoding="utf-8"))["ip"]


def wait_up(port: int, name: str, timeout: int = 1800) -> None:
    """Ready when the port answers with this server's own name, not just any model."""
    deadline = time.time() + timeout
    while name not in gpu.served_models(vm_ip(), port):
        if time.time() > deadline:
            raise RuntimeError(f"{name} did not come up: {remote(f'tail -5 ~/memo/logs/serve_{name}.log')}")
        time.sleep(20)


def main() -> None:
    # the 4-bit 32B Executive is about 19 GB on disk: free what earlier phases left first
    print("  disk after pruning unreferenced weights: " + remote(gpu.PRUNE_HF, timeout=600).strip(), flush=True)
    print(ctl("serve", "authors", config.AUTHORS_MEMORY, str(MEM_PORT), "0.12", "--extra",
              "--max-model-len 2048 --dtype bfloat16 --max-num-seqs 96"), flush=True)
    wait_up(MEM_PORT, "authors")
    # no --quantization flag: vLLM then picks its Marlin kernels for this AWQ checkpoint on Ampere, which
    # are several times faster than the plain AWQ kernel the flag forces
    print(ctl("serve", "exec", config.CALIB_EXECUTIVE, str(EXEC_PORT), "0.78", "--extra",
              "--max-model-len 8192 --max-num-seqs 48"), flush=True)
    wait_up(EXEC_PORT, "exec")
    tun = gpu.tunnel(vm_ip(), [MEM_PORT, EXEC_PORT])   # the ssh process itself, so terminate() closes the ports
    time.sleep(8)
    if tun.poll() is not None:
        raise RuntimeError(f"the tunnel for ports {MEM_PORT} and {EXEC_PORT} exited at once: a local port is taken")
    try:
        st = study.Study()
        store = clients.Store()
        mem = protocol.memory_oracle(clients.local_vllm(store, MEM_PORT), "authors", config.AUTHORS_MEMORY, "calib",
                                     bare=True)
        local = protocol.Executive(clients.local_vllm(store, EXEC_PORT), "exec", "calib")
        haiku = study.executives(store, "calib")["haiku"]
        todo = [(t, ex) for t, ex in (("calib-authors-q25awq", local), ("calib-authors-haiku", haiku))
                if not (OUT / f"{t}.jsonl").exists()]

        def one(item):
            tag, ex = item
            return experiments.run(tag, st.test, lambda q: protocol.run_structured(q.question, ex, mem), OUT,
                                   workers=24, log=lambda m: print(m, flush=True))

        with ThreadPoolExecutor(max_workers=2) as pool:   # the local Executive and Haiku at once
            list(pool.map(one, todo))
    finally:
        tun.terminate()
        ctl("stop", "exec")
        ctl("stop", "authors")


if __name__ == "__main__":
    main()
