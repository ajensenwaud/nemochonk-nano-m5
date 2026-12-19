#!/bin/bash
# Phase 2, one arm: serve it, ask every frozen item, stop the server.
#   run_arm.sh src|pack [tasks...]     default tasks: gsm8k mmlu_pro humaneval cap chartqa docvqa
# One server at a time; both arms take the same items, flags and sampling. Resumable: rerun to fill gaps.
# Every arm serves with --vision (text replies are unchanged by it: results/g6/serve/summary.md).
set -u
ARM=$1; shift
TASKS=${*:-gsm8k mmlu_pro humaneval cap chartqa docvqa}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
source "$REPO/scripts/config.sh"
TF=$ENGINE_DIR/zig-out/native/bin/tensorfold-native
case $ARM in
  src) DIR=$HOME/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2 ;;
  pack) DIR=$MODEL_DIR ;;
  *) echo "arm is src or pack"; exit 2 ;;
esac
OUT=$REPO/results/evals
ITEMS=$OUT/items
PY=$REPO/.venv/bin/python
URL=http://127.0.0.1:8890
# The card's sampling, explicit in every request; effort high (the card's default) sent explicitly.
SAMPLING="--temperature 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --seed 1234"
CAP_MAX_TOKENS=14336   # 65536 context minus the longest suite prompt (~50.4K Tekken tokens) and a margin
VISION_MAX_TOKENS=61440   # 65536 minus 4096: an image is at most 3080 tokens, the question under 200
mkdir -p $OUT/logs $OUT/replies
STAMP=$(date +%Y%m%dT%H%M%S)
{ date; pgrep -fl 'tensorfold|tf-mistral5|tfq6'; git -C $ENGINE_DIR rev-parse HEAD; echo "TF_M5_PROMPT_CHUNK=${TF_M5_PROMPT_CHUNK:-unset}"; shasum -a 256 $TF; } > $OUT/logs/$ARM-others-$STAMP.txt

$TF serve "$DIR" --name nemochonk-nano --port 8890 --context 65536 --parallel 4 --vision > $OUT/logs/$ARM-server-$STAMP.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
for i in $(seq 1 600); do
  curl -sf $URL/v1/models > $OUT/logs/$ARM-models.json && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 $OUT/logs/$ARM-server-$STAMP.log; exit 1; }
  sleep 2
done
echo "serving $ARM: $(cat $OUT/logs/$ARM-models.json)"

for T in $TASKS; do
  case $T in
    cap)
      $PY $REPO/tools/evals/capability_suite.py run --suite $ITEMS/capability_suite.json --out $OUT/replies/$ARM-cap.jsonl \
        --base-url $URL $SAMPLING --max-tokens $CAP_MAX_TOKENS --extra-body '{"reasoning_effort": "high"}' \
        --streams 4 --timeout 7200 ;;
    chartqa|docvqa)
      $PY $REPO/tools/evals/run_evals.py run --task $T --items $ITEMS --out $OUT --tag $ARM --base-url $URL $SAMPLING \
        --max-tokens $VISION_MAX_TOKENS --effort high --streams 4 ;;
    *)
      $PY $REPO/tools/evals/run_evals.py run --task $T --items $ITEMS --out $OUT --tag $ARM --base-url $URL $SAMPLING \
        --max-tokens 63488 --effort high --streams 4 ;;
  esac
done
