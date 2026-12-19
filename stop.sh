#!/usr/bin/env bash
# Stop the server: wait for clients to drain, stop it with a timeout and drop the serve's lock. The log stays in logs/.
# DRAIN_S (default 120) is how long to wait for open client connections; FORCE=1 cuts them at once.
set -euo pipefail
cd "$(dirname "$0")"
source scripts/config.sh

clients() {   # established connections to the API from other machines; loopback pollers do not count
  { lsof -nP -iTCP:"$PORT" -sTCP:ESTABLISHED 2>/dev/null || true; } | awk 'NR > 1 && $9 !~ /->(127\.|\[::1\])/'
}

if [[ "${FORCE:-0}" != 1 ]]; then
  drain=${DRAIN_S:-120}
  for _ in $(seq 1 $((drain / 5))); do
    [[ -z "$(clients)" ]] && break
    sleep 5
  done
  open=$(clients)
  [[ -z "$open" ]] || { printf '%s\n' "$open" >&2; die "clients still connected after $drain s: FORCE=1 ./stop.sh cuts them"; }
fi

pid=$(cat "$STATE_DIR/serve.pid" 2>/dev/null || true)
if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
  kill -TERM "$pid"   # SIGTERM first, SIGKILL after STOP_TIMEOUT
  for _ in $(seq 1 "${STOP_TIMEOUT:-30}"); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && kill -KILL "$pid"
  log "stopped"
fi
rm -f "$STATE_DIR/serve.pid"
if grep -qs "^serve $SERVED_NAME " "$GPU_LOCK"; then rm -f "$GPU_LOCK"; fi   # only our own lock
log "log in $(cat "$STATE_DIR/serve.log" 2>/dev/null || echo logs/)"
