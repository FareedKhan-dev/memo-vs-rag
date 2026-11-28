# MeMo vs RAG

**A trained memory model for a frozen LLM, built from its paper and tested against retrieval on MuSiQue.**

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Paper: arXiv 2605.15156](https://img.shields.io/badge/paper-arXiv%202605.15156-b31b1b)
![Benchmark: MuSiQue](https://img.shields.io/badge/benchmark-MuSiQue-orange)
![Tests](https://github.com/FareedKhan-dev/memo-vs-rag/actions/workflows/tests.yml/badge.svg)

[MeMo: Memory as a Model](https://arxiv.org/abs/2605.15156) keeps a large model frozen and puts a corpus's
knowledge into the weights of a second, small model. A Generator turns the corpus into question and answer
pairs in five steps, a small Memory is fine-tuned on those pairs until it can answer them from its weights, and
the large model, the Executive, answers a user by questioning the Memory in plain language through a fixed
three-stage protocol. The Executive is never trained, so it can be swapped for a stronger one without touching
the Memory.

We built the whole method from the paper's text, ran it on 200 MuSiQue test questions, and tested every claim
against predictions we wrote down and sealed by hash before the first test answer existed. The question we
cared about most: does a trained Memory beat retrieval when retrieval gets the very same protocol?

This repository holds three things:

- **`memokit`**, the package that does it: about 3,000 lines of Python, with 60 offline tests that run on fake
  models.
- **A course notebook**, [`notebook/memory_as_a_model.ipynb`](notebook/memory_as_a_model.ipynb), 32 sections and
  37 figures that build the package one function at a time, run each piece on real data and measure what it
  is worth.
- **Every record behind the notebook's numbers**: the Generator's pairs, the training sets, all 36 evaluated
  systems with each answer and its full conversation, the judge's verdicts and the cost ledger. The notebook
  replays every model call from disk, so running it again needs no key and costs nothing.

## The result

**MeMo works, and it does not beat retrieval.** All systems below answer the same 200 test questions with the
same Executive, Claude Haiku 5.5. Exact match decides every comparison. The judge's accuracy is shown beside
it, for comparison with the paper, whose numbers are judged.

| System | Exact match | Judge accuracy | Calls per answer | USD per answer |
|---|---|---|---|---|
| No context (the Executive alone) | 0.055 | 0.195 | 1 | 0.00005 |
| BM25 retrieval, top 9 | 0.275 | 0.480 | 1 | 0.00023 |
| **MeMo**, our 1.5B Memory | **0.315** | **0.470** | 42.4 | 0.00248 |
| Dense retrieval with a reranker, top 9 | 0.365 | 0.590 | 1 | 0.00026 |
| The authors' released 1.5B Memory, under our protocol | 0.365 | 0.535 | 40.6 | 0.00275 |
| **Agentic RAG**: the same three stages, a search engine in place of the Memory | **0.410** | **0.640** | 37.2 | 0.00549 |
| The question's own passages, read directly | 0.440 | 0.700 | 1 | 0.00016 |
| Perfect retrieval: the gold passages | 0.470 | 0.755 | 1 | 0.00011 |

![MeMo against every system, with 95% intervals](notebook/figures/24_systems.png)

**The sealed predictions** (`notes/hypotheses.md`, SHA-256 `a109f832…`), each judged by the rule written
before any test answer:

| | Prediction | Verdict |
|---|---|---|
| H1 | MeMo beats no context by at least 15 points | **met**: +26.0 points, interval +19.5 to +32.5 |
| H2 | MeMo beats agentic RAG at 1N (the primary contrast) | **not met, the opposite holds**: -9.5 points, interval -15.5 to -3.5, McNemar p = 0.004 |
| H3 | MeMo beats single-shot dense RAG by at least 5 points | unresolved: -5.0 points |
| H4 | Dense RAG loses more from 0N to 1N than MeMo does | unresolved: +7.0 points, interval 0.0 to +14.0 |
| H5a | Claude Sonnet 5.5 as the Executive lifts MeMo | unresolved: 0.0 points on the 100 swap questions |
| H5b | The Memory adds less to Sonnet than to Haiku | unresolved |
| H6 | Merging as described keeps more than the released code's merge | unresolved: +4.0 points |
| H7 | The authors' Memory under our protocol, with the paper's Executive, lands within 7 points of their 42.90 | **met**: 49.0 judged |
| H8 | MeMo does about as well on questions with no near copy in its training data | not met, on a split of 1 question against 199 |

What the runs show:

- **The Memory adds a lot to an Executive that knows little.** Haiku alone answers 5.5% of the questions, and
  with the Memory 31.5%.
- **Retrieval through the same protocol answers more.** Agentic RAG beats MeMo at every hop count, by 10.6,
  11.1 and 3.0 points on two-, three- and four-hop questions, and costs 2.2 times as much per answer.
- **The protocol carries much of MeMo.** Asking the Memory in a single turn instead of three stages costs 9.0
  points.
- **The paper's grouping matters, and a deployment cannot use it.** The paper builds its cross-document step
  around each test question. Groups built from the corpus alone cost 7.0 points.
- **A stronger Executive did not get more out of the Memory.** Sonnet 5.5 matched Haiku exactly, at 21 times
  the price per answer.
- **Merging two Memories loses 10.5 to 17.5 points** against one Memory trained on everything. Each half's
  Memory answers almost nothing about the other half (6.1% and 6.9%).
- **Our protocol is a fair copy of the paper's.** Run with the paper's own Executive, the authors' Memory scores
  49.0% judged, against the paper's 42.90%.

The whole study cost 26.98 USD: 18.46 of Claude calls, 4.06 of the per-token Qwen API and 4.45 of a rented RTX
A6000 GPU.

## Replay everything, for free

No key, no GPU, no spend. Every model answer the notebook uses is in `runs/models.sqlite`.

```bash
git clone https://github.com/FareedKhan-dev/memo-vs-rag.git
cd memo-vs-rag
uv venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # the CPU build is all a replay needs
uv pip install -e ".[notebook,dev]"
python -m pytest -q                # the offline tests
python notebook/build.py --execute # rebuild the notebook, replaying every model call from the cache
python scripts/analyze_main.py     # every system's scores and each sealed verdict
```

The first run downloads the Memory's tokenizer (about 11 MB) from Hugging Face. With `SPEND_OK = False`, the
setting in the notebook's first code cell, a call missing from the cache stops the run instead of paying for
it.

## Reproduce the study

A full rerun needs an OpenAI-compatible endpoint that serves `Qwen/Qwen3-32B` with per-token billing, a Claude
API key, and a Linux machine with one 48 GB GPU reached over SSH. Endpoints and keys come from the environment
and are read only when a call is not in the cache:

```bash
export QWEN_API_BASE_URL=https://...       # serves Qwen/Qwen3-32B in the OpenAI chat format
export QWEN_API_KEY=...                    # or QWEN_API_KEY_FILE=/path/to/file
export ANTHROPIC_API_KEY=...               # or CLAUDE_API_KEY_FILE=/path/to/file
export MEMO_SSH_KEY=~/.ssh/gpu_key         # the GPU machine's key; MEMO_SSH_USER defaults to ubuntu
```

Every paid call is cached, priced and written to the ledger before the next one is allowed, and each budget is
a hard stop (`memokit/config.py`): 10 USD for the GPU and the Qwen API together, 20 USD for Claude. Create
`runs/STOP` and every run stops before its next paid call. The shipped ledgers already hold the study's own
spending, so step 1 marks where yours starts, and every cap then counts only what your run spends.

| Step | Command | What it does |
|---|---|---|
| 1 | `python scripts/budget_start.py` | mark the start of your run in the ledger, so the caps count only your spending |
| 2 | `bash scripts/chain_generation.sh` | the Generator: Steps 1 to 4 over every passage with Qwen3-32B, then Step 5 for the main, 0N and corpus-groups sets, each followed by the training sets |
| 3 | `python scripts/gpu_ctl.py attach IP --usd-per-hour 0.40 --card "RTX A6000" --hours 9` | record the GPU machine |
| 4 | `python scripts/main_gpu.py --from up` | set up the machine, train the 7 Memories, merge, evaluate every system that needs a Memory, agentic RAG and the calibration, then run the judge |
| 5 | `python scripts/analyze_main.py` | scores and sealed verdicts |
| 6 | `python scripts/judge_audit.py sample` | draw the 150 verdicts to read by hand |

Each stage skips work whose results are already in `runs/`, and the shipped records count as finished work. To
redo a stage, move its folder in `runs/` aside first (`runs/synth/` for the Generator). `--from up` runs every
phase of the GPU stage, because `runs/gpu/main_phase.json` records the study's own phases as done.

In the study, the Generator cost 3.51 USD of the Qwen API (Steps 1 to 4 for 1.01, Step 5 and the rest for
2.50), the GPU 4.45 USD (0.90 for the pilot, 3.56 for the main stage on a spot RTX A6000), and Claude 18.46 USD
for every Executive call and the judge.

The systems that need no Memory (no context, perfect retrieval, BM25, dense RAG and the group in context) run
with `python scripts/evaluate_main.py`. The predictions are sealed in `notes/hypotheses.md` with its hash in
`notes/hypotheses.sha256`, and the evaluation refuses to run without that file.

## How it was built

The notebook is the guide. It builds the system in seven parts:

| Part | Sections |
|---|---|
| A. Ground work | 0 Setup, 1 The problem, 2 The data, 3 One client, one cache, one ledger |
| B. Baselines first | 4 The floor and the ceiling, 5 BM25, 6 Dense retrieval, 7 Single-shot RAG |
| C. Writing the reflections | 8 Steps 1a and 1b, 9 Step 2, 10 Step 3, 11 Step 4, 12 Step 5, 13 The whole Generator, 14 Groups from the corpus |
| D. Training the Memory | 15 The training example, 16 Packing, 17 Training on the GPU, 18 What the Memory knows |
| E. Questioning the Memory | 19 Grounding, 20 Entity identification, 21 Answer seeking, 22 One question end to end, 23 Calibration |
| F. Experiments | 24 MeMo against retrieval, 25 Noise, 26 Swapping the Executive, 27 Where the gain comes from, 28 Merging, 29 Checks on the result |
| G. Closing | 30 What is claimed, and what is not, 31 Reproducing this |

Every choice the paper left open, and every change made along the way, is recorded with its reason in
[`notes/decisions.md`](notes/decisions.md) (D1 to D31). Outside facts, prices and measurements are in
[`notes/facts_log.md`](notes/facts_log.md).

Where we depart from the paper, on purpose:

- **Step 5 runs as the paper's Algorithm 1 describes it**, a few passes per group, not as the released code
  runs it, with every pair as an anchor against every other document's pairs. It cost 0.82 USD instead of
  thousands of calls per group.
- **The number of epochs was fixed on 20 pilot questions** outside the test set, never picked on test.
- **Merging is done as the paper describes it**, with task vectors taken against the base model. The released
  code's merge runs beside it, as its own system.
- **One scoring rule for every system**: exact match decides, a failed answer counts as wrong, and the judge
  is read by hand (we agree with 146 of 150 of its verdicts).
- **What the paper left open, measured here**: groups built from the corpus alone, agentic RAG, a cost meter on
  every answer, forgetting after merging, the calibration with the authors' own Memory, a direct probe of what
  the Memory knows and what it makes up, a Memory that can say "I don't know", near-copy and leakage checks, and
  a corpus with its duplicated passages removed.

## Repository layout

```
memokit/                the package
  clients.py            one cache, one ledger, hard budgets and a STOP file, for Qwen, Claude and vLLM
  corpus.py             MuSiQue, the paper's 1,000 questions and our 200, the 0N, 1N and 2N corpora
  synth/                the Generator: Steps 1 to 5, the check and its rewrites, groups, validators
  memory/               training rows with a loss on the answer only, packing, and merging
  executive/            the three-stage protocol, its helpers and prompts
  retrieval/            BM25, dense retrieval with a reranker, agentic RAG
  evaluate.py           exact match, F1, the judge, the paired bootstrap and McNemar's test
  experiments.py        run a system over the questions and save every answer
  gpu.py                the GPU machine over SSH, its cost ledger and the budget check
  figures.py            the notebook's palette and figure helpers
scripts/                one resumable script per paid stage, plus the analysis
vm/                     what runs on the GPU machine: setup, training, merging, the retrieval server
notebook/               the course notebook, its section files and its figures
notes/                  the sealed hypotheses, the decisions and the facts log
runs/                   every record behind the results (see runs/README.md)
data/raw/               MuSiQue's development set and the paper's question ids
tests/                  offline tests with fake models
```

## What is not claimed

- **That MeMo cannot beat retrieval.** Our Memory is a 1.5B model trained on 24,486 pairs. The authors' Memory of
  the same size learned 27 times as many, and the paper's best results use a 14B Memory.
- **That the results transfer beyond MuSiQue.** One benchmark, one sample of 200 questions, Wikipedia passages
  that the Executives partly know already.
- **That small differences are real.** With 200 questions, a difference under about 10 points cannot be told
  apart from noise, and the verdicts above say "unresolved" wherever that happens.
- **That Claude's runs repeat exactly.** Claude's API does not let us fix its sampling, so a rerun of a Claude
  system differs a little from these records. Replaying the records is exact.

## Citation

```bibtex
@misc{khan2026memovsrag,
  author = {Khan, Fareed},
  title  = {MeMo vs RAG: a trained memory model for a frozen LLM, built from its paper and tested against retrieval},
  year   = {2026},
  url    = {https://github.com/FareedKhan-dev/memo-vs-rag}
}

@article{quek2026memo,
  author  = {Quek, Ryan Wei Heng and Lee, Sanghyuk and Leong, Alfred Wei Lun and Verma, Arun and Prakash, Alok and
             Chen, Nancy F. and Low, Bryan Kian Hsiang and Rus, Daniela and Solar-Lezama, Armando},
  title   = {MeMo: Memory as a Model},
  journal = {arXiv preprint arXiv:2605.15156},
  year    = {2026}
}
```

## License

Our code is released under the MIT license (`LICENSE`). MuSiQue is distributed under CC BY 4.0, and the paper's
question ids come from the authors' MIT-licensed repository. `THIRD_PARTY_NOTICES.md` covers these and the
models the study used.
