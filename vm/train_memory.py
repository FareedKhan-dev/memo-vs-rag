"""Train a Memory on the GPU machine: full fine-tuning, answer-only loss, packed rows, fixed epochs.

The settings are the paper's Table 10 except one: the number of epochs is fixed before any test question
is scored (12, chosen on the pilot questions, decision D20) instead of picking the best epoch on the test
questions. Only the epochs named in --save-epochs are written (default: the last one). A kept early epoch
serves the per-epoch curve and is never used to choose.

Usage (on the VM):
  python vm/train_memory.py --pairs a.jsonl [b.jsonl ...] --init Qwen/Qwen2.5-1.5B-Instruct --out ckpt/main
                            [--attn fa2|kernels|sdpa] [--max-steps N] [--epochs 12] [--save-epochs 4,12|all]
Each line of a pairs file is a JSON object with "q" and "a". Writes <out>/epoch<k>/ (bf16 safetensors),
<out>/log.jsonl (one row per optimizer step) and <out>/done.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memokit import config  # noqa: E402
from memokit.memory import data  # noqa: E402

# fa2 needs the flash-attn wheel; kernels loads a prebuilt FlashAttention-2 from the Hugging Face Hub;
# sdpa needs neither but must be given the block mask, and computes attention over each whole row
ATTN = {"fa2": "flash_attention_2", "kernels": "kernels-community/flash-attn2", "sdpa": "sdpa"}


def read_pairs(paths: list[str]) -> list[tuple[str, str]]:
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out.append((r["q"], r["a"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--init", default=config.BASE_MEMORY)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--lr", type=float, default=config.LR)
    ap.add_argument("--warmup", type=float, default=config.WARMUP)
    ap.add_argument("--wd", type=float, default=config.WEIGHT_DECAY)
    ap.add_argument("--clip", type=float, default=config.GRAD_CLIP)
    ap.add_argument("--pack-len", type=int, default=config.PACK_LEN)
    ap.add_argument("--tokens-per-step", type=int, default=config.TOKENS_PER_STEP)
    ap.add_argument("--attn", choices=list(ATTN), default="fa2")
    ap.add_argument("--checkpointing", action="store_true", help="gradient checkpointing (saves memory, ~30%% slower)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (dry runs)")
    ap.add_argument("--save-epochs", default="", help="comma list of epochs to keep, or 'all' (default: the last epoch)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.init)
    pairs = read_pairs(args.pairs)
    samples = [data.encode(tok, q, a) for q, a in pairs]
    answer_tokens = sum(sum(1 for t in lab if t != data.IGNORE) for _, lab in samples)
    total_tokens = sum(len(ids) for ids, _ in samples)

    model = AutoModelForCausalLM.from_pretrained(args.init, dtype=torch.float32,
                                                 attn_implementation=ATTN[args.attn]).cuda()
    if args.checkpointing:
        model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, fused=True)
    steps_per_epoch = math.ceil(total_tokens / args.tokens_per_step)
    total_steps = steps_per_epoch * args.epochs
    warm = max(1, int(args.warmup * total_steps))
    print(f"pairs {len(pairs)}  tokens {total_tokens}  answer tokens {answer_tokens}  "
          f"steps/epoch {steps_per_epoch}  warmup {warm}  attention {ATTN[args.attn]}", flush=True)

    log = open(out / "log.jsonl", "a", encoding="utf-8")
    step, t_start = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        rows = data.pack(samples, max_len=args.pack_len, seed=args.seed + epoch)
        acc_tokens, acc_answer, acc_loss, t_step = 0, 0, 0.0, time.time()
        for i, row in enumerate(rows):
            x = torch.tensor([row["input_ids"]], device="cuda")
            pos = torch.tensor([row["position_ids"]], device="cuda")
            y = torch.tensor([row["labels"]], device="cuda")
            mask = data.block_mask(row["lengths"]).to("cuda", torch.bfloat16) if args.attn == "sdpa" else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, n = data.answer_loss(model, x, pos, y, attention_mask=mask)
            loss.backward()
            acc_tokens += len(row["input_ids"])
            acc_answer += n
            acc_loss += loss.item()
            last = i == len(rows) - 1
            if acc_tokens >= args.tokens_per_step or last:
                for p in model.parameters():   # the step's loss is the mean over all its answer tokens
                    if p.grad is not None:
                        p.grad.div_(max(1, acc_answer))
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).item()
                lr = args.lr * min(1.0, (step + 1) / warm)
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                dt = time.time() - t_step
                rec = {"step": step, "epoch": epoch, "loss": acc_loss / max(1, acc_answer), "lr": lr,
                       "grad_norm": round(gnorm, 4), "tokens": acc_tokens, "tok_per_s": round(acc_tokens / dt, 1),
                       "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "t": round(time.time() - t_start, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if step % 10 == 0 or step == 1:
                    print(json.dumps(rec), flush=True)
                acc_tokens, acc_answer, acc_loss, t_step = 0, 0, 0.0, time.time()
                if args.max_steps and step >= args.max_steps:
                    break
        if args.max_steps and step >= args.max_steps:
            break
        if args.save_epochs.strip() == "all":
            keep = set(range(1, args.epochs + 1))
        else:
            keep = {int(e) for e in args.save_epochs.split(",") if e.strip()} or {args.epochs}
        if epoch not in keep:
            continue
        dest = out / f"epoch{epoch}"
        model.save_pretrained(dest, state_dict={k: v.to(torch.bfloat16) for k, v in model.state_dict().items()},
                              safe_serialization=True)
        tok.save_pretrained(dest)
        cfg = json.loads((dest / "config.json").read_text())
        cfg["torch_dtype"] = cfg["dtype"] = "bfloat16"
        (dest / "config.json").write_text(json.dumps(cfg, indent=2))
        print(f"saved {dest}", flush=True)
    done = {"pairs": len(pairs), "tokens": total_tokens, "answer_tokens": answer_tokens, "steps": step,
            "seconds": round(time.time() - t_start, 1), "attn": ATTN[args.attn], "epochs": args.epochs,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (out / "done.json").write_text(json.dumps(done, indent=2))
    print("done", json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
