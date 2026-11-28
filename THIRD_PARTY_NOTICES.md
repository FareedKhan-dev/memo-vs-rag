# Third-party notices

The code in this repository is our own and is released under the MIT license (see `LICENSE`). It reimplements
the method of a published paper from the paper's text, without copying its authors' code or prompts. The
repository also carries data and model outputs from the sources below, each under its own terms.

## The method

**MeMo: Memory as a Model.** Ryan Wei Heng Quek, Sanghyuk Lee, Alfred Wei Lun Leong, Arun Verma, Alok Prakash,
Nancy F. Chen, Bryan Kian Hsiang Low, Daniela Rus and Armando Solar-Lezama. arXiv:2605.15156, 2026.
<https://arxiv.org/abs/2605.15156>. We read the authors' released code (<https://github.com/arunv3rma/MeMo>, MIT
license) to understand and verify the method; none of it is included here.

## Data

- **MuSiQue** (`data/raw/musique/musique_ans_v1.0_dev.jsonl`): Harsh Trivedi, Niranjan Balasubramanian, Tushar
  Khot and Ashish Sabharwal, "MuSiQue: Multihop Questions via Single-hop Question Composition", TACL 2022.
  <https://github.com/StonyBrookNLP/musique>. Distributed under the Creative Commons Attribution 4.0
  International license (CC BY 4.0). The file is the official v1.0 answerable development split, unchanged.
- **The paper's question and distractor ids** (`data/raw/memo_repo/musique_negative_N_doc_ids_per_query.json`):
  from the authors' repository, MIT license, Copyright (c) 2026 Arun Verma. The license text is kept beside the
  file as `data/raw/memo_repo/LICENSE`.

## Models

The study used these models. None of their weights are in this repository.

| Model | Role | License |
|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | the base of every Memory we trained | Apache 2.0 |
| `Qwen/Qwen3-32B` | the Generator, and one swapped Executive | Apache 2.0 |
| `Qwen/Qwen3-Embedding-8B`, `Qwen/Qwen3-Reranker-4B` | dense retrieval and reranking | Apache 2.0 |
| `Qwen/Qwen2.5-32B-Instruct-AWQ` | the paper's own Executive, in the calibration | Apache 2.0 |
| `Glow-AI/QWEN2.5-1.5b_instruct-MSQ1000_step1-5_with_N_neg_batchsize256_best_epoch` | the authors' released Memory, in the calibration | not stated on its model card; used, not redistributed |
| Claude Haiku 5.5, Claude Sonnet 5.5 | the main Executive, the judge, and one swapped Executive | used through the Anthropic API under its terms |

The answers these models gave are stored in `runs/` as the record of each experiment.
