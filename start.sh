#!/usr/bin/env bash
# Start NemoChonk-Nano on this Mac; the OpenAI-compatible API serves on :$PORT.
# SHAPE=long (the default) gives one stream of 1M tokens; SHAPE=agents gives four streams of 256K.
# ./start.sh restart bounces the server. DRY_RUN=1 prints the serve command and starts nothing
# (save it as results/<gate>/serve-config.txt beside every measured run).
set -euo pipefail
cd "$(dirname "$0")"
source scripts/config.sh
[[ -n "${PARALLEL:-}" && -n "${CONTEXT:-}" ]] || die "SHAPE=$SHAPE: use long or agents"
TF="$ENGINE_DIR/zig-out/native/bin/tensorfold-native"

serve_cmd() {
  local serve="$TF serve $MODEL_DIR --name $SERVED_NAME --host $HOST --port $PORT --context $CONTEXT --parallel $PARALLEL"
  serve+=" --prompt-cache-gib $PROMPT_CACHE_GIB"
  [[ "$DRAFTER" == 1 ]] || serve+=" --no-drafts"
  [[ "$VISION" == 1 ]] && serve+=" --vision"
  local env="TENSORFOLD_MEMORY_RESERVE_GIB=$RESERVE_GIB"
  [[ "$PROMPT_CHUNK" == 0 ]] || env+=" TF_M5_PROMPT_CHUNK=$PROMPT_CHUNK"
  echo "$env $serve $SERVE_EXTRA"
}

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  serve_cmd
  exit 0
fi

avail_gib() {   # all memory less wired, app and compressor pages; cached file pages (the pack's too) are reclaimable
  vm_stat | awk -v ps="$(pagesize)" -v total="$(sysctl -n hw.memsize)" '
    /Pages wired down|Anonymous pages|Pages occupied by compressor/ {gsub("\\.", "", $NF); n += $NF}
    END {print int((total - n * ps) / 1073741824)}'
}

take_lock() {   # refuse a busy machine, else write the serve's lock
  local avail
  mkdir -p "$STATE_DIR"
  [[ -e "$GPU_LOCK" ]] && { echo "locked by $GPU_LOCK: $(cat "$GPU_LOCK")"; return 1; }
  pgrep -qf 'tensorfold-native serve' && { echo "another TensorFold server is running"; return 1; }
  lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 && { echo "port $PORT is taken"; return 1; }
  avail=$(avail_gib)
  (( avail >= MIN_FREE_GIB )) || { echo "only $avail GiB of memory available, $MIN_FREE_GIB needed"; return 1; }
  ( set -o noclobber; echo "serve $SERVED_NAME $(date +%FT%T)" > "$GPU_LOCK" ) 2>/dev/null || { echo "lost the lock race"; return 1; }
}

[[ "${1:-}" == restart ]] && ./stop.sh
[[ -x "$TF" ]] || die "no build in $ENGINE_DIR: run scripts/prepare.sh"
[[ -f "$MODEL_DIR/config.json" ]] || die "no pack in $MODEL_DIR: run scripts/fetch_pack.sh"
msg=$(take_lock) || die "$msg"

mkdir -p logs
LOG="logs/serve-$(date +%Y%m%d-%H%M%S).log"
log "starting ($SHAPE: $PARALLEL x $CONTEXT tokens, drafter $DRAFTER)"
# shellcheck disable=SC2046
env $(serve_cmd) > "$LOG" 2>&1 &
echo $! > "$STATE_DIR/serve.pid"
caffeinate -is -w "$!" >/dev/null 2>&1 &   # no sleep while the server lives (a sleep once stalled the GPU 10 min)
echo "$LOG" > "$STATE_DIR/serve.log"
log "loading: tail -f $LOG"
for _ in $(seq 1 360); do
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    log "warming up"
    curl -fsS -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":16,\"temperature\":0}" \
      -o /dev/null || die "warm-up request failed: see $LOG"
    log "serving $SERVED_NAME at http://$HOST:$PORT/v1 ($PARALLEL x $CONTEXT tokens)"
    exit 0
  fi
  kill -0 "$(cat "$STATE_DIR/serve.pid")" 2>/dev/null || { tail -30 "$LOG"; rm -f "$GPU_LOCK"; die "the server exited"; }
  sleep 5
done
die "not up after 30 min: see $LOG, then ./stop.sh"
