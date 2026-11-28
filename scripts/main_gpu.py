"""The main GPU stage, end to end without pauses (the VM is billed by the minute).

  main_gpu.py [--from PHASE] [--until PHASE] [--keep] [--threshold 0.1]

Phases:
  up         the machine recorded with `gpu_ctl.py attach` answers over SSH (the study used one RTX A6000)
  setup      environment, code and the training sets (runs/train/*.jsonl)
  train      the Memories one after another, 12 epochs each (D20): main (epochs 4 and 12 kept), nostep5,
             halfA, halfB, seq (half B on top of A), zero, corpus. Each starts once its training set exists,
             so the zero and corpus sets can still be generating while the first Memories train
  merge      TIES and task arithmetic as the paper describes, and the released code's TIES
  evaluate   two waves of served Memories, each evaluated by scripts/evaluate_main.py through the tunnel
             (no judge: the judge runs after the VM is gone), plus the main Memory's probe
  retrieval  the retrieval server for agentic RAG at 1N, then 0N and 2N while the budget allows
  calibrate  the authors' released Memory with our Executive, and with the paper's own (Qwen2.5-32B, 4-bit)
  down       copy the main Memory to the laptop, then record the machine as released (stop it yourself)
  judge      the Haiku judge over every answer still without a verdict (Batch API, no GPU)
State: runs/gpu/main_phase.json. Hypotheses must be sealed before `evaluate`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import config, gpu  # noqa: E402

PY = sys.executable   # the interpreter running this script, so every step uses the same packages
CTL = [PY, "-X", "utf8", str(config.ROOT / "scripts" / "gpu_ctl.py")]
EVAL = [PY, "-X", "utf8", str(config.ROOT / "scripts" / "evaluate_main.py")]
PROBE = [PY, "-X", "utf8", str(config.ROOT / "scripts" / "probe_main.py")]
STATE = config.RUNS / "gpu" / "main_phase.json"
PHASES = ["up", "setup", "train", "merge", "evaluate", "retrieval", "calibrate", "down", "judge"]
LAST = f"epoch{config.EPOCHS}"
# (name, pairs file, init, epochs kept); seq is sequential fine-tuning: half B on top of the half-A Memory
TRAIN = [("main", "main", "", f"4,{config.EPOCHS}"), ("nostep5", "nostep5", "", ""), ("halfA", "halfA", "", ""),
         ("halfB", "halfB", "", ""), ("seq", "halfB", f"ckpt/halfA/{LAST}", ""), ("zero", "zero", "", ""),
         ("corpus", "corpus", "", "")]
# the Generator run each training set is cut from: a set is trained once that run has finished, so the GPU
# can start on the main sets while the zero and corpus sets are still being written
SOURCE = {"main": "main", "nostep5": "main", "halfA": "main", "halfB": "main", "zero": "zero", "corpus": "corpus"}
RETRIEVAL_PORT = 8201
MEMORY_FRAC = "0.12"   # each served 1.5B Memory: weights, CUDA graphs and a small KV cache (as the pilot)
# (served name, checkpoint, kind): "full" adds the Executive swaps and single-turn, "e6" the merging set.
# The union Memory of E6 is the main Memory itself, so its E6 score is memo-main-haiku on the same 200.
WAVES = [
    [("main", f"ckpt/main/{LAST}", "full"), ("mainep4", "ckpt/main/epoch4", "base"),
     ("zero", f"ckpt/zero/{LAST}", "base"), ("nostep5", f"ckpt/nostep5/{LAST}", "base"),
     ("corpus", f"ckpt/corpus/{LAST}", "base"), ("halfA", f"ckpt/halfA/{LAST}", "e6")],
    [("halfB", f"ckpt/halfB/{LAST}", "e6"), ("seq", f"ckpt/seq/{LAST}", "e6"), ("ties", "ckpt/ties/merged", "e6"),
     ("linear", "ckpt/linear/merged", "e6"), ("ascoded", "ckpt/ascoded/merged", "e6")],
]
# agentic RAG at 0N and 2N is secondary (E3): each runs only if the projected GPU and API total stays under
# this, counting about 0.6 USD of GPU for the calibration still to come and 0.5 USD of slack
SOFT_CAP = config.CLOUD_TOTAL_USD - 1.1


def ctl(*args, check=True) -> str:
    r = subprocess.run(CTL + list(args), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        raise RuntimeError(f"gpu_ctl {' '.join(args)} failed: {r.stdout[-400:]} {r.stderr[-400:]}")
    return r.stdout


def remote(command: str, timeout: int = 900) -> str:
    ip = json.loads(gpu.STATE.read_text(encoding="utf-8"))["ip"]
    return gpu.ssh(ip, command, timeout=timeout, check=False).stdout


def wait_log(name: str, done: str, fail: str = "Traceback", timeout: int = 3600, every: int = 30) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        out = remote(f"cat ~/memo/logs/{name}.log 2>/dev/null")
        if done in out:
            return out
        if fail and fail in out:
            raise RuntimeError(f"{name} failed:\n{out[-1500:]}")
        time.sleep(every)
    raise TimeoutError(f"{name} did not finish within {timeout} s")


def total() -> float:
    """What the budget counts so far: the GPU and the Qwen API since the start mark, if one was set."""
    return gpu.budget_spent() + gpu.api_budget_spent()


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}  (spend: GPU {gpu.spent():.3f} + API {gpu.api_spent():.3f} USD)",
          flush=True)


def vm_ip() -> str:
    return json.loads(gpu.STATE.read_text(encoding="utf-8"))["ip"]


def free_port(port: int) -> None:
    """Stop whatever server still answers on the VM's port. Wave 2 once started while wave 1's servers held
    its ports, and an `"id"` check took the old servers for the new ones (every Memory call then got 404)."""
    old = gpu.served_models(vm_ip(), port)
    for m in old:
        ctl("stop", m, check=False)
    if gpu.served_models(vm_ip(), port):
        raise RuntimeError(f"port {port} still answers after stopping {old}")


def serve_wave(wave, st) -> tuple[list[str], list[int], dict]:
    specs, ports, by_name = [], [], {}
    for i, (name, ckpt, kind) in enumerate(wave):
        if not remote(f"test -e ~/memo/{ckpt}/model.safetensors && echo y").strip():
            say(f"skip {name}: {ckpt} is missing")
            continue
        port = 8101 + i
        free_port(port)
        ctl("serve", name, ckpt, str(port), MEMORY_FRAC, "--extra", "--max-model-len 2048 --dtype bfloat16 --max-num-seqs 96")
        deadline = time.time() + 900
        while name not in gpu.served_models(vm_ip(), port):   # its own name: an older server could answer too
            if time.time() > deadline:
                raise RuntimeError(f"vLLM {name} did not come up: {remote(f'tail -5 ~/memo/logs/serve_{name}.log')}")
            time.sleep(15)
        fp = st["fingerprints"].get(ckpt) or remote(f"sha256sum ~/memo/{ckpt}/model.safetensors | cut -c1-16").strip()
        st["fingerprints"][ckpt] = fp
        specs.append(f"{name}:{port}:{fp}:{kind}")
        ports.append(port)
        by_name[name] = (port, fp)
        say(f"serving {name} on {port}")
    return specs, ports, by_name


def run_logged(cmd: list[str], log_name: str) -> None:
    with open(config.RUNS / "logs" / f"{log_name}.log", "a", encoding="utf-8") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="")
    ap.add_argument("--until", default="")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--waves", default="1,2", help="which evaluation waves to serve, for a rerun of one wave")
    a = ap.parse_args()
    st = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"done": [], "fingerprints": {}}
    todo = PHASES[PHASES.index(a.start):] if a.start else [p for p in PHASES if p not in st["done"]]
    pull = None

    def mark(phase):
        st["done"] = sorted(set(st["done"]) | {phase}, key=PHASES.index)
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(st, indent=2), encoding="utf-8")

    for phase in todo:
        if phase == "up":
            if not gpu.STATE.exists():
                sys.exit("record the GPU machine first: scripts/gpu_ctl.py attach IP --usd-per-hour P --hours H")
            say("checking the GPU machine")
            print(remote("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"), flush=True)
        elif phase == "setup":
            ctl("code")
            ctl("push", str(config.RUNS / "train"))
            ctl("run", "setup", "bash vm/setup.sh")
            say("setup: " + wait_log("setup", "disk free", fail="RuntimeError", timeout=2400).strip().splitlines()[-1])
        elif phase == "train":
            st.setdefault("trained", [])

            def ready(t) -> bool:
                n, f, init, _ = t
                src = config.RUNS / "train" / f"{f}.jsonl"
                after = not init or init.split("/")[1] in st["trained"]   # seq starts from the half-A Memory
                return src.exists() and (config.RUNS / "synth" / SOURCE[f] / "stats.json").exists() and after

            pending, idle = [t for t in TRAIN if t[0] not in st["trained"]], 0
            while pending:
                now = [t for t in pending if ready(t)]
                if not now:   # the GPU waits only for a set still being generated, and never more than an hour
                    if idle == 0:
                        say(f"waiting for {[t[0] for t in pending]}: their Generator runs are not finished")
                    if idle >= 3600:
                        say(f"skipped {[t[0] for t in pending]}: not ready after an hour of waiting")
                        st["skipped"] = [t[0] for t in pending]
                        break
                    time.sleep(60)
                    idle += 60
                    continue
                n, f, init, keep = now[0]
                src = config.RUNS / "train" / f"{f}.jsonl"
                ctl("push", str(src))
                ctl("run", f"drv_{n}", f"bash vm/train_many.sh kernels:{config.PACK_LEN} {n}=runs/train/{f}.jsonl={init}={keep}")
                out = wait_log(f"drv_{n}", "all trainings finished", fail="FAILED", timeout=4 * 3600, every=60)
                say(f"trained {n}: " + " ".join(out.strip().splitlines()[-2:])[:600])
                st.setdefault("done_json", {})[n] = json.loads(remote(f"cat ~/memo/ckpt/{n}/done.json") or "{}")
                for name in ("log.jsonl", "done.json"):   # the loss curves and summaries, for the notebook
                    ctl("pull", f"ckpt/{n}/{name}", str(config.RUNS / "gpu" / "train" / n / name), check=False)
                ctl("pull", f"logs/train_{n}.log", str(config.RUNS / "gpu" / "train" / n / "train.log"), check=False)
                st["trained"].append(n)
                pending.remove(now[0])
                STATE.write_text(json.dumps(st, indent=2), encoding="utf-8")
        elif phase == "merge":
            ctl("run", "merge", "python vm/merge_memories.py --base Qwen/Qwen2.5-1.5B-Instruct "
                                f"--a ckpt/halfA/{LAST} --b ckpt/halfB/{LAST}")
            say("merges: " + wait_log("merge", "merges done", timeout=3600).strip().splitlines()[-1])
            print(remote("df -h / | tail -1"), flush=True)
        elif phase == "evaluate":
            if not (config.NOTES / "hypotheses.sha256").exists():
                sys.exit("seal the hypotheses before any scored run")
            for i, wave in enumerate(WAVES):
                if str(i + 1) not in a.waves.split(","):
                    say(f"wave {i + 1} skipped (--waves {a.waves})")
                    continue
                specs, ports, by_name = serve_wave(wave, st)
                STATE.write_text(json.dumps(st, indent=2), encoding="utf-8")
                # the ssh process itself, so terminate() closes the ports (a launcher's child outlived it once)
                tun = gpu.tunnel(vm_ip(), ports)
                time.sleep(8)
                if tun.poll() is not None:
                    raise RuntimeError(f"the tunnel for ports {ports} exited at once: a local port is still taken")
                probe = None
                try:
                    if "main" in by_name and (config.RUNS / "probe" / "items.json").exists():
                        port, fp = by_name["main"]
                        probe = subprocess.Popen(PROBE + ["--port", str(port), "--fingerprint", fp],
                                                 stdout=open(config.RUNS / "logs" / "probe_main.log", "a", encoding="utf-8"),
                                                 stderr=subprocess.STDOUT)
                    say(f"wave {i + 1}: evaluating {specs}")
                    run_logged(EVAL + ["--memory", *specs, "--no-judge", "--parallel", "6"], f"eval_wave{i + 1}")
                    if probe is not None:
                        try:
                            if probe.wait(timeout=1800) != 0:
                                say("the probe failed: see runs/logs/probe_main.log")
                        except subprocess.TimeoutExpired:
                            probe.kill()
                            say("the probe did not finish in 30 min and was stopped")
                finally:
                    tun.terminate()
                    tun.wait(timeout=30)
                for name, _, _ in wave:
                    ctl("stop", name, check=False)
                still = {p: gpu.served_models(vm_ip(), p) for p in ports}
                if any(still.values()):
                    raise RuntimeError(f"servers still answer after wave {i + 1}: {still}")
                say(f"wave {i + 1} done")
            # the laptop keeps a copy of the main Memory for the notebook's probe; the VM keeps nothing else
            pull = subprocess.Popen(CTL + ["pull", f"ckpt/main/{LAST}", str(config.RUNS / "memories" / "main")],
                                    stdout=open(config.RUNS / "logs" / "pull_main.log", "a", encoding="utf-8"),
                                    stderr=subprocess.STDOUT)
        elif phase == "retrieval":
            ctl("run", "retrieval", f"python vm/retrieval_server.py --port {RETRIEVAL_PORT}")
            wait_log("retrieval", "retrieval server ready", fail="Error", timeout=1800)
            tun = gpu.tunnel(vm_ip(), [RETRIEVAL_PORT])
            time.sleep(8)
            if tun.poll() is not None:
                raise RuntimeError(f"the tunnel for port {RETRIEVAL_PORT} exited at once: the local port is taken")
            try:
                if not (config.RUNS / "index" / "near_copy.json").exists():   # H8's near copies, a few minutes
                    run_logged([PY, "-X", "utf8", str(config.ROOT / "scripts" / "embed_near_copy.py"),
                                "--port", str(RETRIEVAL_PORT)], "near_copy")
                for v in ("1N", "0N", "2N"):
                    if v != "1N" and total() > SOFT_CAP - 0.35:
                        say(f"agentic RAG at {v} skipped: the projected GPU and API total would pass {SOFT_CAP:.2f} USD")
                        continue
                    t0 = time.time()
                    run_logged(EVAL + ["--retrieval-port", str(RETRIEVAL_PORT), "--threshold", str(a.threshold),
                                       "--agentic", v, "--systems", f"agentic-haiku-{v}", "--no-judge"], "eval_retrieval")
                    say(f"agentic RAG at {v} done in {(time.time() - t0) / 60:.1f} min")
            finally:
                tun.terminate()
                tun.wait(timeout=30)
            # the bracket keeps the pattern from matching the remote shell that runs this very line
            remote("pkill -f '[r]etrieval_server.py'; sleep 5; rm -rf ~/memo/.hf-home/hub/models--Qwen--Qwen3-Embedding-8B "
                   "~/memo/.hf-home/hub/models--Qwen--Qwen3-Reranker-4B")
            say("disk after pruning the retrievers' weights: " + remote(gpu.PRUNE_HF, timeout=600).strip())
            say("agentic RAG done; retrieval models removed from the VM's disk")
        elif phase == "calibrate":
            say("calibration: see scripts/calibrate.py")
            run_logged([PY, "-X", "utf8", str(config.ROOT / "scripts" / "calibrate.py")], "calibrate")
        elif phase == "down":
            local = config.RUNS / "memories" / "main"
            if pull is not None:
                pull.wait(timeout=3600)
            if not (local / "model.safetensors").exists():
                say("copying the main Memory to the laptop")
                ctl("pull", f"ckpt/main/{LAST}", str(local), check=False)
            if not a.keep:
                say("recording the machine as released: stop it where you rented it")
                print(ctl("release"), flush=True)
        elif phase == "judge":
            run_logged(EVAL + ["--judge-only"], "judge")
            say("judge done")
        mark(phase)
        if a.until and phase == a.until:
            say(f"stopped after {phase}, as asked")
            return
    say("main GPU stage complete")


if __name__ == "__main__":
    main()
