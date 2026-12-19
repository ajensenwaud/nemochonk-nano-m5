#!/bin/bash
# Phase 2, agent-serving gate on the release pack: template lint, tool probes, prompt cache, reasoning ladder.
#   agent_gate.sh            (serves the pack itself; nothing else may use port 8890 meanwhile)
# Settings: the card's sampling (temperature 1.0, top_p 1.0, min_p 0.005, top_k off), seed 1234, an agent's
# 32768-token reply cap. Effort "none" is refused by this serve, so every arm thinks.
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
source "$REPO/scripts/config.sh"
TF=$ENGINE_DIR/zig-out/native/bin/tensorfold-native
DIR=$MODEL_DIR
OUT=$REPO/results/evals/agent
PY=$REPO/.venv/bin/python
T=$REPO/tools/evals
URL=http://127.0.0.1:8890
MAX=32768
S='"top_p": 1.0, "top_k": 0, "min_p": 0.005, "seed": 1234'
# The ladder repeats each item twice; think_ladder.py sends one body per repeat, so it leaves the seed to the server
# (a fixed seed would make the repeats identical on this deterministic engine).
SL='"top_p": 1.0, "top_k": 0, "min_p": 0.005'
mkdir -p $OUT
STAMP=$(date +%Y%m%dT%H%M%S)
{ date; pgrep -fl 'tensorfold|tf-mistral5|tfq6'; git -C $ENGINE_DIR rev-parse HEAD; echo "TF_M5_PROMPT_CHUNK=${TF_M5_PROMPT_CHUNK:-unset}"; shasum -a 256 $TF; } > $OUT/others-$STAMP.txt

# 2. Template lint: the pack ships no Jinja template; the engine renders mistral-common v15 itself. Exit 2 expected.
$PY $T/template_lint.py $DIR --json $OUT/lint.json > $OUT/lint.txt 2>&1; echo "exit $?" >> $OUT/lint.txt

$TF serve $DIR --name nemochonk-nano --port 8890 --context 65536 --parallel 4 --vision \
  > $OUT/server-$STAMP.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
for i in $(seq 1 600); do
  curl -sf $URL/v1/models > $OUT/models.json && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }
  sleep 2
done

# 1. What is served, and is effort "none" refused (the "off" arm)?
curl -s $URL/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Say hi."}],"reasoning_effort":"none","max_tokens":64}' \
  > $OUT/effort_none.json
# Does the serve take a thinking budget on this family?
curl -s $URL/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"What is 17 + 25?"}],"reasoning_effort":"high","thinking_budget":32,"max_tokens":512,"temperature":0}' \
  > $OUT/budget_probe.json

# 3. Tool probes, whole and streamed, at effort high and low.
for E in high low; do
  $PY $T/agent_probe.py tools --base-url $URL --temperature 1.0 --max-tokens $MAX --timeout 3600 \
    --extra-body "{\"reasoning_effort\": \"$E\", $S}" --out $OUT/tools-$E.json > $OUT/tools-$E.txt 2>&1
  echo "exit $?" >> $OUT/tools-$E.txt
done

# 4. Prompt cache at the agent's settings.
$PY $T/agent_probe.py cache --base-url $URL --temperature 1.0 --prefix-tokens 8000 --seed 7 --timeout 3600 \
  --extra-body "{\"reasoning_effort\": \"high\", $S}" --out $OUT/cache.json > $OUT/cache.txt 2>&1
echo "exit $?" >> $OUT/cache.txt

# 6-8. Reasoning ladder: effort low, high, max, and a 2K budget when the serve takes one.
L=$OUT/ladder.jsonl
[ -f $L ] || $PY $T/think_ladder.py generate --seed 7 --per-tier 12 --out $L > $OUT/ladder-generate.txt 2>&1
for E in low high max; do
  $PY $T/think_ladder.py run --ladder $L --arm $E --out $OUT/runs.jsonl --base-url $URL --max-tokens $MAX \
    --temperature 1.0 --repeat 2 --concurrency 4 --timeout 3600 \
    --extra-body "{\"reasoning_effort\": \"$E\", $SL}" >> $OUT/ladder-run.txt 2>&1
done
if grep -q '"choices"' $OUT/budget_probe.json; then
  $PY $T/think_ladder.py run --ladder $L --arm budget2k --out $OUT/runs.jsonl --base-url $URL --max-tokens $MAX \
    --temperature 1.0 --repeat 2 --concurrency 4 --timeout 3600 \
    --extra-body "{\"reasoning_effort\": \"high\", \"thinking_budget\": 2048, $SL}" >> $OUT/ladder-run.txt 2>&1
fi
$PY $T/think_ladder.py tune $OUT/runs.jsonl --ladder $L --floor trivial=1,medium=0.9,hard=0.8,trap=0.8 \
  --out $OUT/policy.json > $OUT/ladder-tune.txt 2>&1
echo "exit $?" >> $OUT/ladder-tune.txt
tail -n 2 $OUT/tools-high.txt $OUT/tools-low.txt $OUT/cache.txt $OUT/ladder-tune.txt
