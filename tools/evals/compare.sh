#!/bin/bash
# Phase 2 scoring: rescore saved replies with the current parsers, execute HumanEval in the sandbox, then pair
# source against pack.
#   compare.sh [OUT]      default OUT: results/evals (must sit under $HOME, which colima mounts)
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${1:-$REPO/results/evals}
ITEMS=${ITEMS:-$REPO/results/evals/items}
PY=$REPO/.venv/bin/python
T=$REPO/tools/evals
mkdir -p $OUT/pairs $OUT/scores $OUT/outcomes
for ARM in src pack; do
  for K in gsm8k mmlu_pro humaneval chartqa docvqa; do
    $PY $T/run_evals.py score --task $K --items $ITEMS --out $OUT --tag $ARM | tail -1
  done
  bash $T/humaneval_docker.sh $OUT $ARM | tail -1
  $PY $T/capability_suite.py score --suite $ITEMS/capability_suite.json --replies $OUT/replies/$ARM-cap.jsonl \
    --out $OUT/scores/$ARM-cap.json --outcomes-dir $OUT/outcomes --tag $ARM-cap > $OUT/scores/$ARM-cap.txt
  tail -1 $OUT/scores/$ARM-cap.txt
done
for K in gsm8k mmlu_pro chartqa docvqa; do
  $PY $T/pair_compare.py tasks --names src pack --pair $OUT/outcomes/src-$K.jsonl $OUT/outcomes/pack-$K.jsonl \
    > $OUT/pairs/$K.jsonl
done
$PY $T/pair_compare.py tasks --names src pack --field passed \
  --pair $OUT/humaneval-exec/src-humaneval.exec.jsonl $OUT/humaneval-exec/pack-humaneval.exec.jsonl \
  > $OUT/pairs/humaneval.jsonl
$PY $T/run_evals.py paired-mean --names src pack --field anls \
  --pair $OUT/outcomes/src-docvqa.jsonl $OUT/outcomes/pack-docvqa.jsonl > $OUT/pairs/docvqa_anls.json
TRACKS="tool_call strict_json state_machine code_trace context_cliff"
ARGS=""
for R in $TRACKS; do ARGS="$ARGS --pair $OUT/outcomes/src-cap-$R.jsonl $OUT/outcomes/pack-cap-$R.jsonl"; done
$PY $T/pair_compare.py tasks --names src pack $ARGS > $OUT/pairs/cap_tracks.jsonl
$PY $T/capability_suite.py compare $OUT/scores/src-cap.json $OUT/scores/pack-cap.json --names src pack \
  > $OUT/pairs/cap_compare.txt
tail -1 $OUT/pairs/cap_compare.txt
for K in gsm8k mmlu_pro humaneval chartqa docvqa; do echo "$K: $(cut -c1-400 $OUT/pairs/$K.jsonl)"; done
echo "docvqa anls: $(cat $OUT/pairs/docvqa_anls.json)"
