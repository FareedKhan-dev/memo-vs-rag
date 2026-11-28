"""Merging Memories trained on different halves of a corpus.

The paper describes task vectors against the shared base model: tau_i = phi_i - phi_0, then
phi_merged = phi_0 + Merge(tau_1, ..., tau_n). Its released code does something else. It passes only
the fine-tuned models to the merger, which treats the first of them as the base, so the one "task
vector" is Memory 2 minus Memory 1. With two Memories that makes linear and task arithmetic both the
plain average, and TIES becomes Memory 1 plus the largest entries of (Memory 2 - Memory 1).

This module builds both: the merges as the paper describes them, and the merge as its code computes it,
so the experiment can show what the difference costs. Every function maps parameter names to tensors.
"""

from __future__ import annotations

import torch


def _f32(t):
    return t.detach().to(torch.float32)


def task_vectors(base: dict, models: list[dict]) -> list[dict]:
    """tau_i = phi_i - phi_0 for every parameter."""
    return [{k: _f32(m[k]) - _f32(base[k]) for k in base} for m in models]


def _top_fraction(t: torch.Tensor, density: float) -> torch.Tensor:
    """`t` with all but its `density` share of largest-magnitude entries set to zero."""
    k = int(density * t.numel())
    if k >= t.numel():
        return t.clone()
    out = torch.zeros_like(t)
    if k > 0:
        idx = torch.topk(t.abs().reshape(-1), k).indices
        out.view(-1)[idx] = t.reshape(-1)[idx]
    return out


def linear(base: dict, models: list[dict], lam: float = 1.0) -> dict:
    """Task arithmetic as described: phi_0 + lam * sum(tau_i). The paper states lam = 1."""
    taus = task_vectors(base, models)
    return {k: (_f32(base[k]) + lam * sum(t[k] for t in taus)).to(base[k].dtype) for k in base}


def ties(base: dict, models: list[dict], density: float = 0.3, lam: float = 1.0) -> dict:
    """TIES as described: trim each task vector to its largest `density` share, elect each parameter's
    sign by the sum of the trimmed values, then average only the entries that agree with that sign."""
    out = {}
    for k in base:
        trimmed = torch.stack([_top_fraction(_f32(m[k]) - _f32(base[k]), density) for m in models])
        sign = torch.sign(trimmed.sum(dim=0))
        agree = (torch.sign(trimmed) == sign) & (trimmed != 0)
        count = agree.sum(dim=0).clamp(min=1)
        merged = (trimmed * agree).sum(dim=0) / count
        out[k] = (_f32(base[k]) + lam * merged).to(base[k].dtype)
    return out


def dare(base: dict, models: list[dict], density: float = 0.3, lam: float = 1.0, seed: int = 0) -> dict:
    """DARE as described, with a seeded mask: keep each task-vector entry with probability `density`,
    rescale the kept ones by 1/density, and add the sum."""
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for k in base:
        acc = torch.zeros_like(_f32(base[k]))
        for m in models:
            tau = _f32(m[k]) - _f32(base[k])
            keep = torch.rand(tau.shape, generator=gen) < density
            acc += tau * keep / density
        out[k] = (_f32(base[k]) + lam * acc).to(base[k].dtype)
    return out


def average(models: list[dict]) -> dict:
    """The plain average, which is what the released code's linear and task arithmetic compute."""
    first = models[0]
    return {k: (sum(_f32(m[k]) for m in models) / len(models)).to(first[k].dtype) for k in first}


def as_coded_ties(first: dict, second: dict, density: float = 0.3) -> dict:
    """The released code's TIES with two Memories: the first Memory plus the largest `density` share of
    (second - first), at full size (the code's 0.5 weight cancels in its normalisation step)."""
    return {k: (_f32(first[k]) + _top_fraction(_f32(second[k]) - _f32(first[k]), density)).to(first[k].dtype)
            for k in first}
