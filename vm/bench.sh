#!/usr/bin/env bash
# Training throughput of the attention paths on synthetic pairs (12 optimizer steps each, nothing saved),
# so the long runs use the fastest path that works on this card. SDPA is tried at two row lengths,
# because its block mask makes attention cost grow with the square of the row.
set -u
cd ~/memo
source ~/venv/bin/activate
export HF_HOME=~/memo/.hf-home
run() {
  local tag=$1 attn=$2 len=$3
  if python vm/train_memory.py --pairs runs/bench/pairs.jsonl --out ckpt/bench_$tag --attn $attn --pack-len $len \
      --max-steps 12 --epochs 1 > logs/bench_$tag.log 2>&1; then
    echo "bench $tag ok: $(grep -o '"tok_per_s": [0-9.]*' logs/bench_$tag.log | tail -3 | tr '\n' ' ') $(grep -o '"mem_gb": [0-9.]*' logs/bench_$tag.log | tail -1)"
  else
    echo "bench $tag FAILED: $(tail -2 logs/bench_$tag.log | tr '\n' ' ' | cut -c1-300)"
  fi
}
run fa2 fa2 4096
run kernels kernels 4096
run sdpa4096 sdpa 4096
run sdpa2048 sdpa 2048
echo "bench done"
