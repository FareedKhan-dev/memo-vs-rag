"""The Memory's rows: answer-only labels, packing that keeps pairs apart, and the head-on-answers loss."""

import pytest
import torch
import torch.nn.functional as F

from memokit import config
from memokit.memory import data


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(config.BASE_MEMORY, local_files_only=True)
    except OSError:
        pass
    try:   # a fresh machine, such as the CI runner, downloads it once (about 11 MB, into the project's .hf-home)
        return AutoTokenizer.from_pretrained(config.BASE_MEMORY)
    except OSError:
        pytest.skip("the Qwen2.5 tokenizer is not downloaded and could not be fetched")


def test_labels_cover_the_answer_and_its_end_token_only(tok):
    ids, labels = data.encode(tok, "Who founded Alpha?", "Jane Doe")
    kept = [t for t in labels if t != data.IGNORE]
    assert tok.decode(kept) == "Jane Doe<|im_end|>"
    assert len(ids) == len(labels)
    # the prompt part is exactly what the chat template gives for a later question
    prompt = tok.apply_chat_template(data.messages("Who founded Alpha?"), add_generation_prompt=True, tokenize=False)
    assert tok.decode(ids[: labels.index(kept[0])]) == prompt


def tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      attn_implementation="eager")
    return Qwen2ForCausalLM(cfg).eval()


def sample(n_prompt, n_answer, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 97, (n_prompt + n_answer,), generator=g).tolist()
    return ids, [data.IGNORE] * n_prompt + ids[n_prompt:]


def test_a_packed_row_gives_each_pair_the_loss_it_has_alone():
    model = tiny_model()
    pairs = [sample(7, 4, 1), sample(5, 6, 2), sample(9, 3, 3)]
    alone = 0.0
    for ids, labels in pairs:
        x = torch.tensor([ids])
        loss, _ = data.answer_loss(model, x, torch.arange(len(ids))[None], torch.tensor([labels]))
        alone += loss.item()
    row = data.pack(pairs, max_len=64, seed=0)
    assert len(row) == 1 and sorted(row[0]["lengths"]) == sorted(len(p[0]) for p in pairs)
    r = row[0]
    packed, n = data.answer_loss(model, torch.tensor([r["input_ids"]]), torch.tensor([r["position_ids"]]),
                                 torch.tensor([r["labels"]]), attention_mask=data.block_mask(r["lengths"]))
    assert n == 4 + 6 + 3
    assert abs(packed.item() - alone) < 1e-4


def test_head_on_answer_positions_equals_full_logits():
    model = tiny_model()
    ids, labels = sample(6, 5, 7)
    x, y = torch.tensor([ids]), torch.tensor([labels])
    ours, n = data.answer_loss(model, x, torch.arange(len(ids))[None], y)
    logits = model(input_ids=x).logits[:, :-1]
    full = F.cross_entropy(logits.reshape(-1, 97).float(), y[:, 1:].reshape(-1), ignore_index=data.IGNORE,
                           reduction="sum")
    assert n == 5 and abs(ours.item() - full.item()) < 1e-4


def test_packing_respects_the_row_length_and_keeps_every_pair():
    pairs = [sample(3, 2, s) for s in range(40)]
    rows = data.pack(pairs, max_len=16, seed=1)
    assert all(len(r["input_ids"]) <= 16 for r in rows)
    assert sum(len(r["lengths"]) for r in rows) == 40
    for r in rows:
        starts = [i for i, p in enumerate(r["position_ids"]) if p == 0]
        assert len(starts) == len(r["lengths"])
