# Hypotheses (sealed by sha256 on Nov 27 2026, after the pilot and before any scored run on the 200 test questions)

The seal is `notes/hypotheses.sha256`. Every scored run checks that it exists, and the notebook prints both
the file and its hash.

## Fixed before any scored run

- **Test questions:** 200 MuSiQue dev questions drawn with `corpus.stratified(author_ids, 200, seed 0)`: 104 two-hop, 63 three-hop, 33 four-hop.
- **Swap questions:** 100 of the 200, drawn with `study.subset(100, seed 1)`: 52 two-hop, 32 three-hop, 16 four-hop. The same 100 serve every Executive swap (Sonnet 5.5 and Qwen3-32B).
- **Merging halves:** the 200 split by connected component of shared passages, 101 and 99 questions (`corpus.halves`).
- **Corpora:** deduplicated by passage text.
  - 1N: 922 passages.
  - 0N: 418 passages.
  - 2N: 1,391 passages.
  - The authors' duplicated 1N index: 1,058 entries.
- **Metrics:**
  - **EM and F1** against the gold answer and its aliases, with MuSiQue's official normalisation, decide every contrast below. A failed answer scores 0.
  - **Judge accuracy** (Claude Haiku 5.5, batch, thinking off) is printed beside them. It is the only metric compared with the paper's judge-scored numbers (H7).
- **Statistics:**
  - a paired bootstrap over questions (10,000 resamples, seed 42) for every contrast, with McNemar's exact test on EM;
  - "met" means the 95% interval sits beyond the threshold given;
  - an effect smaller than about 10 points at 200 questions is reported as unresolved, never as a win.
- **Protocol:** 1 + 7 + 8 turns, the paper's Table 14 temperatures for every model that takes one (Claude takes none, D11), at most 5 sub-questions per turn (D8).
- **Memory training** (D20): Qwen2.5-1.5B-Instruct, full fine-tuning, answer-only loss, packed rows of 4,096 tokens, 8,192 tokens per optimizer step, 12 epochs, learning rate 2e-5 constant after a 5% warmup, weight decay 0.01, gradient clip 1.0, seed 42. Every Memory is scored at its last epoch. The main Memory's epoch 4 is also scored, for the per-epoch curve only, and is never chosen.
- **Merging:** notes/decisions.md D2 (TIES with rho 0.3 and lambda 1, and task arithmetic with lambda 1, both against the base model; the released code's TIES beside them).
- **Chosen by the pilot** (20 dev questions outside the authors' 1,000):
  - the Generator: Qwen3-32B without thinking (D6), temperature 0.7 (D5);
  - the Step 5 mode: passes, up to 6 per group, stopping once a pass adds fewer than 3 new pairs (D19);
  - the main Executive: Claude Haiku 5.5, thinking off (D13);
  - agentic RAG: the embedder's top 10 passages per sub-question, reranked, the best 3 kept above reranker probability 0.1 (D23).

## The hypotheses

System names are the result files in `runs/eval/`.

| # | Hypothesis | Measure | Met when |
|---|---|---|---|
| H1 | MeMo beats no context | EM, `memo-main-haiku` minus `direct-haiku`, all 200 | difference at least 15 points, interval above 0 |
| **H2 (primary)** | MeMo beats agentic RAG at 1N | EM, `memo-main-haiku` minus `agentic-haiku-1N` (same protocol, same Executive), all 200 | 95% interval above 0 |
| H3 | MeMo beats single-shot dense RAG | EM, `memo-main-haiku` minus `dense-haiku-1N` (top 9), all 200 | difference at least 5 points, interval above 0 (likely unresolved) |
| H4 | Dense RAG loses more from 0N to 1N than MeMo does | EM, (`dense-haiku-0N` minus `dense-haiku-1N`) minus (`memo-zero-haiku` minus `memo-main-haiku`), all 200 | interval above 0 |
| H5a | Swapping in Claude Sonnet 5.5 as Executive lifts MeMo, with the same Memory and no retraining | EM on the 100 swap questions, `memo-main-sonnet` minus `memo-main-haiku` | difference at least 5 points, interval reported |
| H5b | The Memory adds less to Sonnet than to the main Executive | EM on the 100 swap questions, (`memo-main-sonnet` minus `direct-sonnet`) minus (`memo-main-haiku` minus `direct-haiku`) | interval above 0, else unresolved |
| H6 | Merging as described keeps more than the released code's merge, and both trail the union Memory | EM over all 200: `e6-ties-haiku` minus `e6-ascoded-haiku`; `memo-main-haiku` (the union) minus each merge | first interval above 0; both union differences above 0 |
| H7 | The authors' 1.5B Memory under our protocol, with the paper's Executive (Qwen2.5-32B-Instruct-AWQ), lands near their 42.90 | judge accuracy of `calib-authors-q25awq` over the 200 | within 7 points of 42.90 |
| H8 | MeMo is about as good on questions without a near copy in its training data as on questions with one | EM of `memo-main-haiku`, split by near copy: a main training question with cosine similarity of at least 0.9 to the test question (Qwen3-Embedding-8B, both sides embedded without an instruction), whose answer contains a gold answer | the two shares within 10 points; otherwise leakage drives the result |
