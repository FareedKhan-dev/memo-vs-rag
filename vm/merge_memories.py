"""Merge the half-A and half-B Memories on the GPU machine (experiment E6), three ways.

  python vm/merge_memories.py --base Qwen/Qwen2.5-1.5B-Instruct --a ckpt/halfA/epoch12 --b ckpt/halfB/epoch12

Writes ckpt/ties/merged, ckpt/linear/merged (both as the paper describes, against the base model) and
ckpt/ascoded/merged (as the released code computes: A plus the largest 30% of B - A). Each folder gets
the tokenizer and config of the A Memory, so vLLM can serve it like any other checkpoint.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memokit.memory import merge  # noqa: E402


def load(folder: str) -> dict:
    p = Path(folder)
    if not (p / "model.safetensors").exists():
        from huggingface_hub import snapshot_download

        p = Path(snapshot_download(folder, allow_patterns=["*.safetensors", "*.json"]))
    out = {}
    for f in sorted(p.glob("*.safetensors")):
        out.update(load_file(str(f)))
    return out


def save(state: dict, like: str, dest: str) -> None:
    d = Path(dest)
    d.mkdir(parents=True, exist_ok=True)
    for f in Path(like).iterdir():  # tokenizer and config files of the A Memory
        if f.suffix in (".json", ".txt", ".jinja") and not f.name.startswith("model"):
            shutil.copy(f, d / f.name)
    # Qwen2.5-1.5B ties its output head to its embeddings: store the embeddings only, as the base does
    tied = json.loads((Path(like) / "config.json").read_text()).get("tie_word_embeddings", False)
    clean = {k: v.contiguous() for k, v in state.items() if not (tied and k == "lm_head.weight")}
    save_file(clean, str(d / "model.safetensors"), metadata={"format": "pt"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--density", type=float, default=0.3)
    a = ap.parse_args()
    t0 = time.time()
    base, ma, mb = load(a.base), load(a.a), load(a.b)
    keys = [k for k in ma if k in base and k in mb]
    base = {k: base[k].to(torch.bfloat16) for k in keys}
    ma = {k: ma[k] for k in keys}
    mb = {k: mb[k] for k in keys}
    print(f"loaded {len(keys)} tensors in {time.time() - t0:.0f} s", flush=True)
    for name, fn in (("ties", lambda: merge.ties(base, [ma, mb], density=a.density, lam=1.0)),
                     ("linear", lambda: merge.linear(base, [ma, mb], lam=1.0)),
                     ("ascoded", lambda: merge.as_coded_ties(ma, mb, density=a.density))):
        t1 = time.time()
        out = fn()
        save(out, a.a, f"ckpt/{name}/merged")
        delta = sum(float((out[k].float() - ma[k].float()).abs().mean()) for k in keys[:20]) / 20
        print(f"{name}: saved ckpt/{name}/merged in {time.time() - t1:.0f} s; mean |merged - A| over 20 tensors {delta:.2e}",
              flush=True)
    Path("ckpt/merges_done.json").write_text(json.dumps({"density": a.density, "keys": len(keys)}))
    print("merges done", flush=True)


if __name__ == "__main__":
    main()
