# Pilot report (20 MuSiQue dev questions outside the authors' 1,000)


## Generator (Qwen3-32B, no thinking)

| setting | pairs | Step 5 pairs | per group | unknown | mean support | support < 0.5 | worst JSON first try | USD |
|---|---|---|---|---|---|---|---|---|
| 32b-passes | 2297 | 300 | 15.0 | 131 | 0.936 | 0.023 | 1.0 | 0.2697 |
| 32b-anchored | 2162 | 174 | 8.7 | 122 | 0.938 | 0.024 | 1.0 | 0.1765 |

## Systems on the 20 pilot questions

| system | n | EM | F1 | judge | failed | calls/answer | USD/answer | s/answer |
|---|---|---|---|---|---|---|---|---|
| agentic-haiku | 20 | 0.45 | 0.683 | 0.8 | 0 | 41.4 | 0.0025 | 32.7 |
| bm25-haiku | 20 | 0.3 | 0.507 | 0.6 | 0 | 1 | 0.00022 | 1.2 |
| dense-haiku | 20 | 0.5 | 0.657 | 0.8 | 0 | 1 | 0.00022 | 1.2 |
| direct-32b | 20 | 0.1 | 0.235 | 0.2 | 0 | 1 | 1e-05 | 1.5 |
| direct-haiku | 20 | 0.1 | 0.242 | 0.3 | 0 | 1 | 5e-05 | 2.6 |
| direct-sonnet | 5 | 0.0 | 0.236 | 0.2 | 0 | 1 | 0.00107 | 2.0 |
| group-haiku | 20 | 0.45 | 0.666 | 0.85 | 0 | 1 | 0.00016 | 1.1 |
| memo-noabst12-haiku | 20 | 0.35 | 0.553 | 0.65 | 0 | 48.4 | 0.00278 | 41.9 |
| memo-pass12-32b | 20 | 0.1 | 0.213 | 0.25 | 0 | 13.2 | 0.00029 | 14.3 |
| memo-pass12-haiku | 20 | 0.3 | 0.541 | 0.6 | 0 | 45.1 | 0.00272 | 33.0 |
| memo-pass12-sonnet | 5 | 0.2 | 0.567 | 0.6 | 0 | 41.8 | 0.0477 | 44.1 |
| memo-sweep12-haiku | 20 | 0.4 | 0.561 | 0.7 | 0 | 43.9 | 0.00269 | 30.2 |
| memo-sweep2-haiku | 20 | 0.3 | 0.453 | 0.45 | 0 | 40.5 | 0.00235 | 29.4 |
| memo-sweep4-haiku | 20 | 0.35 | 0.542 | 0.55 | 0 | 44.2 | 0.00266 | 33.4 |
| memo-sweep8-haiku | 20 | 0.15 | 0.358 | 0.35 | 0 | 44.3 | 0.0026 | 32.1 |
| perfect-haiku | 20 | 0.65 | 0.805 | 0.95 | 0 | 1 | 0.0001 | 1.4 |
| single-noabst12-haiku | 20 | 0.25 | 0.407 | 0.4 | 0 | 5 | 0.00015 | 4.7 |
| single-pass12-haiku | 20 | 0.25 | 0.387 | 0.35 | 0 | 5 | 0.00015 | 5.9 |

## Abstention probe

| Memory | known F1 (40) | known said unknown | unseen said unknown (40) |
|---|---|---|---|
| sweep2 | 0.577 | 1 | 10 |
| sweep4 | 0.866 | 0 | 2 |
| sweep8 | 0.973 | 0 | 1 |
| sweep12 | 0.994 | 0 | 2 |
| pass12 | 1.0 | 0 | 2 |
| noabst12 | 0.988 | 0 | 0 |

## GPU

```
{
 "attn": "kernels:4096",
 "bench": {
  "sdpa4096": 2907.8999999999996,
  "sdpa2048": 3637.2
 },
 "bench_kernels": {
  "4096": 6450,
  "2048": 5290,
  "8192+checkpointing": 5660
 }
}
```

## Spend so far

- GPU and Qwen API: GPU 0.897 USD + per-token API 1.0956 USD (cap 10.0 together)
- Claude: 1.6735 USD (cap 20.0)
