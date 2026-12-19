#!/usr/bin/env bash
# nemochonk-nano-m5: NemoChonk-Nano-95B-A7B on one M5 Max via TensorFold (Metal, native). Shared settings for every script.
# Override any of them in scripts/local.sh (gitignored), which is sourced first, so the defaults below take its values.
# Every pin is a full commit sha or Hub revision: never a branch, a bare tag or "latest".
# shellcheck disable=SC2034
_here="$(dirname "${BASH_SOURCE[0]}")"
[[ -f "$_here/local.sh" ]] && source "$_here/local.sh"

# --- checkpoints ---------------------------------------------------------------------------------------------------
SRC_REPO="mistralai/NemoChonk-Nano-95B-A7B-Preview"   # the source checkpoint the pack was made from
SRC_REV="734979ee6f2e51b194a223139ce58b00f7a6dde2"
PACK_REPO="${PACK_REPO:-ajensenwaud/NemoChonk-Nano-95B-A7B-TFQ}"
PACK_REV="${PACK_REV:-b53354418496e3b5db1e0eea3d7fa970f0a0b2ed}"   # the pack revision the README numbers were measured on
MODELS_ROOT="${MODELS_ROOT:-$HOME/models}"
MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/NemoChonk-Nano-95B-A7B-TFQ}"
SERVED_NAME="${SERVED_NAME:-nemochonk-nano}"          # the model id clients send

# --- engine --------------------------------------------------------------------------------------------------------
ENGINE_REPO="${ENGINE_REPO:-https://github.com/ashhart/TensorFold.git}"
ENGINE_COMMIT="${ENGINE_COMMIT:-e4a07fee345f1472b1efd416290a6100526ccfc5}"   # TensorFold main the patches sit on
ENGINE_TREE="${ENGINE_TREE:-eb1969a8c54cfd4bfe14995f33a61e5fe47bb745}"   # ENGINE_COMMIT + patches-zig/ as a git TREE hash
ENGINE_DIR="${ENGINE_DIR:-$HOME/.nemochonk-nano/engine}"   # the patched tree and its build (zig-out/)
ZIG_VERSION="0.17.0"                                  # prepare.sh refuses any other zig
BUILD_FLAGS="${BUILD_FLAGS:--Dcpu=apple_m1}"

# --- serving -------------------------------------------------------------------------------------------------------
PORT="${PORT:-8888}"
HOST="${HOST:-127.0.0.1}"                        # the API's listen address; 0.0.0.0 opens it to the network
SHAPE="${SHAPE:-long}"                           # long: one stream at 1M tokens; agents: four streams at 256K
case "$SHAPE" in
  long)   PARALLEL="${PARALLEL:-1}"; CONTEXT="${CONTEXT:-1048576}" ;;
  agents) PARALLEL="${PARALLEL:-4}"; CONTEXT="${CONTEXT:-262144}" ;;
esac
DRAFTER="${DRAFTER:-1}"                          # 1: the checkpoint's own MTP head drafts; 0: plain decode
VISION="${VISION:-1}"                            # PNG input via the Pixtral tower on Metal; 0 for text only
SERVE_EXTRA="${SERVE_EXTRA:-}"                   # extra serve arguments
PROMPT_CHUNK="${PROMPT_CHUNK:-4096}"             # rows a prompt chunk; 0 feeds prompts through the 16-row decode path
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-0.25}"     # extra space for one text prefix per stream; 0 disables reuse
RESERVE_GIB="${RESERVE_GIB:-8}"                  # memory left free for macOS
MIN_FREE_GIB="${MIN_FREE_GIB:-72}"               # start.sh refuses a machine with less memory available than this
STATE_DIR="${STATE_DIR:-$HOME/.nemochonk-nano}"  # lock, pid and nothing else
GPU_LOCK="$STATE_DIR/gpu.lock"

log() { printf '[%s] %s\n' "$(basename "$0")" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }
