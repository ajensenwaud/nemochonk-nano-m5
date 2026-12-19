#!/usr/bin/env bash
# Rebuild the tiny synthetic TFQ pack for loader tests: a toy checkpoint (tiny_ckpt.py), then build_pack.sh.
#
#   build_tiny_pack.sh [ROOT]     default ROOT ~/Models/nemochonk-nano; writes ROOT/tiny-work and ROOT/pack-tiny
#
# Same layout and settings as the real pack; no tekken.json (the toy vocabulary is 512).
set -euo pipefail

ROOT=${1:-$HOME/Models/nemochonk-nano}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HERE/../.venv/bin/python}
rm -rf "$ROOT/tiny-work" "$ROOT/pack-tiny"
"$PY" "$HERE/make_tfq_src.py" --synthetic "$ROOT/tiny-work/ckpt"
"$HERE/build_pack.sh" "$ROOT/tiny-work/ckpt" "$ROOT/tiny-work/src" "$ROOT/pack-tiny"
