#!/usr/bin/env bash
# The Generator's whole run: Steps 1 to 4 over every passage (`generate.py base`), then Step 5 for the main
# set, its training sets and the probe items (the GPU stage can start from these), then Step 5 for the zero and
# corpus sets, each followed by the training sets again. Each step logs to runs/logs/, a step whose results are
# already in runs/ is skipped, and the chain stops at the first failure.
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p runs/logs
if [ -f runs/synth/base/stats.json ]; then
  echo "base already done"
else
  $PY -X utf8 scripts/generate.py base --workers ${GEN_WORKERS:-16} > runs/logs/gen_base.log 2>&1
  rc=$?
  echo "exit $rc" >> runs/logs/gen_base.log
  if [ $rc -ne 0 ]; then echo "base failed"; exit 1; fi
  echo "base done $(date +%H:%M)"
fi
for w in main zero corpus; do
  if [ -f runs/synth/$w/stats.json ]; then
    echo "$w already done"
  else
    $PY -X utf8 scripts/generate.py $w --mode passes --workers ${GEN_WORKERS:-16} > runs/logs/gen_$w.log 2>&1
    rc=$?
    echo "exit $rc" >> runs/logs/gen_$w.log
    if [ $rc -ne 0 ]; then echo "$w failed"; exit 1; fi
    echo "$w done $(date +%H:%M)"
  fi
  $PY -X utf8 scripts/trainsets.py >> runs/logs/trainsets.log 2>&1 || { echo "trainsets failed after $w"; exit 1; }
  echo "training sets written after $w $(date +%H:%M)"
  if [ "$w" = "main" ] && [ ! -f runs/probe/items.json ]; then
    $PY -X utf8 scripts/make_probe_items.py > runs/logs/probe_items.log 2>&1 || { echo "probe items failed"; exit 1; }
    echo "probe items written $(date +%H:%M)"
  fi
done
echo "chain done $(date +%H:%M)"
