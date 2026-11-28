"""Turning question and answer pairs into training rows for the Memory.

Three decisions live here:
- One chat template for training and for every later question, so the Memory is asked in exactly the
  form it learned. (The authors trained on the bare question and later asked inside a longer prompt.)
- The loss covers the answer and its end-of-turn token only. The Memory never learns to write questions,
  and it never sees the source document.
- Pairs are packed into long rows without padding. Each pair's position ids restart at 0, which tells
  FlashAttention-2 where one pair ends, so no pair can attend to its neighbour.
"""

from __future__ import annotations

import random

from .. import config

MEMORY_SYSTEM = "Answer the question from memory."
IGNORE = -100


def messages(question: str) -> list[dict]:
    """What the Memory is asked, in training and at every later query."""
    return [{"role": "system", "content": MEMORY_SYSTEM}, {"role": "user", "content": question}]


def encode(tok, question: str, answer: str) -> tuple[list[int], list[int]]:
    """Token ids and labels for one pair; labels are IGNORE everywhere except the answer and the
    end-of-turn token that closes it."""
    prompt = tok.apply_chat_template(messages(question), add_generation_prompt=True, tokenize=False)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tok(answer, add_special_tokens=False)["input_ids"]
    end = tok.convert_tokens_to_ids("<|im_end|>")
    ids = prompt_ids + answer_ids + [end]
    labels = [IGNORE] * len(prompt_ids) + answer_ids + [end]
    return ids, labels


def pack(samples: list[tuple[list[int], list[int]]], max_len: int = config.PACK_LEN,
         seed: int = config.SEED) -> list[dict]:
    """Rows of at most `max_len` tokens, filled in a seeded random order. Each row keeps the position
    ids that restart at every pair, and the lengths of the pairs it holds."""
    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)
    rows, cur = [], {"input_ids": [], "labels": [], "position_ids": [], "lengths": []}
    for i in order:
        ids, labels = samples[i]
        ids, labels = ids[:max_len], labels[:max_len]
        if cur["input_ids"] and len(cur["input_ids"]) + len(ids) > max_len:
            rows.append(cur)
            cur = {"input_ids": [], "labels": [], "position_ids": [], "lengths": []}
        cur["input_ids"] += ids
        cur["labels"] += labels
        cur["position_ids"] += list(range(len(ids)))
        cur["lengths"].append(len(ids))
    if cur["input_ids"]:
        rows.append(cur)
    return rows


def block_mask(lengths: list[int]):
    """A 4D attention mask that lets each token see only earlier tokens of its own pair. FlashAttention-2
    gets the same effect from the position ids; this mask is for the CPU tests and the eager kernel."""
    import torch

    n = sum(lengths)
    allowed = torch.zeros(n, n, dtype=torch.bool)
    start = 0
    for ln in lengths:
        allowed[start:start + ln, start:start + ln] = torch.tril(torch.ones(ln, ln, dtype=torch.bool))
        start += ln
    mask = torch.zeros(n, n)
    mask.masked_fill_(~allowed, torch.finfo(torch.float32).min)
    return mask[None, None]


def answer_loss(model, input_ids, position_ids, labels, attention_mask=None):
    """Summed cross-entropy over the answer tokens, and how many there were.

    The language-model head runs only at the positions that predict an answer token. The result is the
    same as computing every position's logits and masking, but the head (a 1536 x 151,936 matrix for the
    1.5B Memory) runs on roughly half the tokens, and the full logits never sit in memory.
    """
    import torch.nn.functional as F

    hidden = model.model(input_ids=input_ids, position_ids=position_ids,
                         attention_mask=attention_mask).last_hidden_state
    target = labels[:, 1:]
    keep = target != IGNORE
    logits = model.lm_head(hidden[:, :-1][keep])
    loss = F.cross_entropy(logits.float(), target[keep], reduction="sum")
    return loss, int(keep.sum())
