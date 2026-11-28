# Facts log

Every outside fact this build relies on, with where it came from and when it was read.

## Data and licences (read Nov 27 2026)

| Fact | Source | Read |
|---|---|---|
| MuSiQue is distributed under CC BY 4.0 ("MuSiQue is distributed under a CC BY 4.0 License") | https://raw.githubusercontent.com/StonyBrookNLP/musique/main/README.md and its LICENSE file (Creative Commons Attribution 4.0 International) | Nov 27 |
| The Hugging Face mirror `dgslibisey/MuSiQue` states no licence on its card; we rely on the official repo's licence | https://huggingface.co/datasets/dgslibisey/MuSiQue (revision c8f4f8c9465fb69d31a8eae894c3fd509c4ca321) | Nov 27 |
| `musique_ans_v1.0_dev.jsonl`: 2,417 lines, 30,439,728 bytes, sha256 15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b | downloaded from the mirror at that revision into `data/raw/musique/` | Nov 27 |
| The MeMo code is MIT licensed ("MIT License, Copyright (c) 2026 Arun Verma") | https://github.com/arunv3rma/MeMo LICENSE at commit a679d322cf7723185f14603a67595bf0bdf98c69 | Nov 27 |
| `musique_negative_N_doc_ids_per_query.json`: 1,000 question ids, each mapped to its sampled distractor paragraphs, named `<question_id>_para<k>_chunk0`; 138,535 bytes, sha256 0508c3dac842757eb7cd3249b3c1e64b214f6f6a93441945dc4c9e95037c9dfa | `data_synthesis_pipeline/data_subsets/` at the same commit, saved to `data/raw/memo_repo/` | Nov 27 |

## Prices (read Nov 27 2026)

| Fact | Source |
|---|---|
| Per-token Qwen API: `qwen/qwen3.7-flash` $0.03225 in, $0.13975 out per million tokens; `Qwen/Qwen3-32B` $0.0816 in, $0.2856 out | the endpoint's model list (`input_token_cost_per_m`, `output_token_cost_per_m`), read Nov 27 17:33 |
| GPU prices per hour: RTX-A6000 0.50, RTX-A6000-spot 0.40, RTX-A6000-ada 0.50, L40 1.00, L40-spot 0.80, RTX-A5000 0.25, RTX-A4000 0.15; public address 0.00672; Cloud-SSD 0.000096774 per GB; local storage on GPU flavors 0 | the GPU cloud's price list, same day |
| Claude Sonnet 5.5: $2 / $10 per million tokens, cache reads $0.10; thinking off is `{"type": "between_tools"}` at effort `high` or below; `disabled` returns 400; forced `tool_choice` returns 400; non-default temperature, top_p, top_k rejected | the Claude API documentation (the models, migration and error-code pages) |
| Claude Haiku 5.5: $0.10 / $0.50 per million tokens (prompt of 100K tokens or fewer); `{"type": "disabled"}` thinking accepted at effort `high` or below; sampling parameters and assistant prefill return 400; no server-side fallback | same reference |
| Structured outputs: `output_config={"format": {"type": "json_schema", "schema": ...}}` | the same documentation (the migration and Python tool-use pages) |

## Probes (Nov 27 2026, `scripts/probe_models.py`, results in `runs/probes/probe_models.json`)

- The per-token endpoint answers OpenAI-format streaming requests with our headers, and every answer reports usage, including `completion_tokens_details.reasoning_tokens` and the router's own `cost` (its upstream price; the listed price is 7.5% higher, which is what our ledger charges).
- **qwen3.7-flash always thinks.** `enable_thinking`, `chat_template_kwargs`, `reasoning.enabled=false`, `reasoning.effort=none`, `reasoning.max_tokens=0` and `/no_think` were all ignored (about 150 output tokens, 147 of them reasoning, for a one-word answer); `reasoning_effort` returns HTTP 400 `reasoning.not_supported`.
- **Qwen3-32B stops thinking only with `/no_think`** in the user message (5 output tokens for "Paris"); the `chat_template_kwargs.enable_thinking` flag alone was ignored (111 output tokens with full reasoning).
- JSON mode (`response_format: json_object`) returned valid JSON on both models.
- Claude Sonnet 5.5 and Haiku 5.5 returned valid structured JSON with thinking off; 227 input tokens for a 20-token question (the schema and system overhead).
- Total probe spend: about $0.0008.

## Measured in the main generation (Nov 27 to 28 2026, `runs/synth/base/stats_base.json`, `runs/models.sqlite`)

- **Steps 1 and 2** over the 922 1N passages wrote 13,996 and 3,000 pairs.
- **Step 3**: 12,718 passed, 4,278 failed (25.2%), 3,823 rewritten and passed (rounds 1, 2 and 3: 2,689, 791 and 343), 455 dropped. In a seeded sample of 15 failures outside the named kinds (pronouns, bare nouns, vague times, source words), we read 13 as false alarms: fully named entities judged "not named well enough" (notebook section 10).
- **Step 4** wrote 7,046 questions over 920 documents. 2,061 (29.3%) copy a question it was given, and 4,985 are new. The pilot's first instruction gave 235 new of 1,335 (17.6%). After the check, 5,603 were kept and 1,443 dropped.
- **Base cost:** $1.0124 over both nights, with the restart on Nov 28 replaying Steps 1 to 3 and most of Step 4 from the cache.
- **Step 5 throughput** on the per-token API: each call reads about 4,000 tokens, writes about 1,080, and costs about $0.00064. It took about 80 to 100 s at 16 in flight (about 12 calls a minute) and reached about 20 a minute at 20 in flight, with no 429 errors.
- **The corpus-built groups** rebuild exactly from code: 831 candidates, 221 selected under the paper's 1,058 slots. They hold 28.9% of consecutive evidence links and 19.0% of whole chains (57.1% and 43.5% over all candidates).
