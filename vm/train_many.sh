#!/usr/bin/env bash
# Train several Memories one after another. Each argument is NAME=PAIRS_FILE[=INIT[=SAVE_EPOCHS]]. INIT
# defaults to the base model and may be a checkpoint folder (sequential training starts from an earlier
# Memory). SAVE_EPOCHS is a comma list of epochs to keep (default: the last epoch only). The number of
# epochs and the tokens per step come from memokit/config.py (12 and 8,192, decision D20).
# Usage: bash vm/train_many.sh ATTN[:PACKLEN] NAME=pairs.jsonl[=init[=4,12]] ...
set -u
cd ~/memo
source ~/venv/bin/activate
export HF_HOME=~/memo/.hf-home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=':' read -r attn packlen <<< "$1"; shift
packlen=${packlen:-4096}
for spec in "$@"; do
  IFS='=' read -r name pairs init save <<< "$spec"
  init=${init:-Qwen/Qwen2.5-1.5B-Instruct}
  save=${save:-}
  if [ -f ckpt/$name/done.json ]; then echo "$name already trained"; continue; fi
  echo "training $name from $init on $pairs (saving epochs: ${save:-last})"
  python vm/train_memory.py --pairs "$pairs" --init "$init" --out ckpt/$name --attn "$attn" --pack-len "$packlen" \
    --save-epochs "$save" > logs/train_$name.log 2>&1 \
    && echo "$name done: $(cat ckpt/$name/done.json | tr -d '\n ')" || echo "$name FAILED: $(tail -3 logs/train_$name.log | tr '\n' ' ')"
done
echo "all trainings finished"
