"""Merging on toy tensors, against results worked out by hand."""

import torch

from memokit.memory import merge

BASE = {"w": torch.tensor([0.0, 0.0, 0.0, 0.0])}
A = {"w": torch.tensor([1.0, -2.0, 0.5, 0.0])}
B = {"w": torch.tensor([3.0, 1.0, -0.1, 0.0])}


def close(x, values):
    return torch.allclose(x["w"], torch.tensor(values), atol=1e-6)


def test_linear_as_described_adds_both_task_vectors():
    assert close(merge.linear(BASE, [A, B]), [4.0, -1.0, 0.4, 0.0])


def test_ties_trims_elects_and_averages_agreeing_entries():
    # tau_A trimmed to its 2 largest: [1, -2, 0, 0]; tau_B: [3, 1, 0, 0]; elected signs [+, -, 0, 0]
    # entry 0: both agree, mean (1 + 3) / 2 = 2; entry 1: only A agrees, -2
    assert close(merge.ties(BASE, [A, B], density=0.5), [2.0, -2.0, 0.0, 0.0])


def test_the_released_code_ties_is_first_plus_largest_difference():
    # B - A = [2, 3, -0.6, 0]; its 2 largest entries are kept at full size
    assert close(merge.as_coded_ties(A, B, density=0.5), [3.0, 1.0, 0.5, 0.0])


def test_half_weight_task_arithmetic_is_the_plain_average():
    # why the plan's "linear at 0.5 each" was dropped: against the base it equals the released code's average
    assert torch.allclose(merge.linear(BASE, [A, B], lam=0.5)["w"], merge.average([A, B])["w"])
    nonzero_base = {"w": torch.tensor([0.3, 0.1, -0.2, 0.7])}
    assert torch.allclose(merge.linear(nonzero_base, [A, B], lam=0.5)["w"], merge.average([A, B])["w"])


def test_dare_is_seeded():
    one = merge.dare(BASE, [A, B], density=0.5, seed=1)["w"]
    assert torch.equal(one, merge.dare(BASE, [A, B], density=0.5, seed=1)["w"])
    assert not torch.equal(one, merge.dare(BASE, [A, B], density=0.5, seed=2)["w"])


def test_merges_keep_the_storage_dtype():
    bf = {k: v.to(torch.bfloat16) for k, v in A.items()}
    out = merge.ties({k: v.to(torch.bfloat16) for k, v in BASE.items()}, [bf, bf], density=0.5)
    assert out["w"].dtype == torch.bfloat16
