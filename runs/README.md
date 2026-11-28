# runs/

Every record behind the notebook's numbers. The notebook and `scripts/analyze_main.py` read these files and
replay every model answer from `models.sqlite`, so neither needs a key, a GPU or any spend.

| Path | What it holds |
|---|---|
| `models.sqlite` | the cost ledger of every paid call in the study (table `ledger`), and the cached answers the notebook replays (table `cache`, keyed by a SHA-256 of the exact request) |
| `synth/base/` | the Generator's Steps 1 to 4 over every passage: `step1.jsonl` (stated and derived facts), `step2.jsonl` (consolidated pairs), `step3.jsonl` (the self-containment check and its rewrites), `step4.jsonl` (reversed questions) |
| `synth/main/`, `synth/zero/`, `synth/corpus/` | Step 5 and the final training pairs (`pairs.jsonl`, `stats.json`) for the main Memory (1N corpus, per-question groups), the 0N Memory (evidence only) and the corpus-groups Memory |
| `groups/` | the Step 5 groups built from the corpus alone, before and after the slot budget |
| `train/` | the training sets cut from the Generator's pairs (`sets.json` lists them with their sizes) |
| `gpu/` | the GPU's cost ledger (`ledger.jsonl`), the GPU stage's state and fingerprints (`main_phase.json`), and each Memory's training log (`train/<memory>/`) |
| `eval/` | one file per system with every answer, its trace, its meter (calls, tokens, seconds, dollars) and its exact-match and F1 scores; `judge.json` holds the judge's verdicts |
| `index/` | the dense retriever's stored rankings (`hits_*.json`) and the near-copy search of section 29 (`near_copy.json`) |
| `probe/` | the direct probe of the main Memory (section 18): its items, the answers, and our reading of the reversed questions |
| `analysis/` | `main.json` (every system's scores and each sealed hypothesis's verdict) and the judge audit (the 150 sampled verdicts and our reading of each) |
| `pilot/` | the 20-question pilot that chose the settings (decisions D19 to D25), with its own training and evaluation records |
| `probes/`, `smoke/`, `bench/` | the first probes of the model endpoints, the Generator's smoke runs, and the synthetic rows of the training-speed benchmark |
| `manifest.json` | the data, models, seeds and code hashes of the last notebook build |

Left out of the repository: the run logs, the trained Memory weights (about 3 GB each), and the embedding
matrices of the dense index, which `scripts/precompute_dense.py` rebuilds on a GPU.
