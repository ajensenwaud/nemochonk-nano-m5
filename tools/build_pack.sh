#!/usr/bin/env bash
# Build a NemoChonk TFQ pack (TFP6 v6): split the checkpoint, convert experts and dense linears, add the raw tensors.
#
#   build_pack.sh SRC WORK PACK
#
# SRC   consolidated checkpoint (params.json, consolidated-*.safetensors, tekken.json)
# WORK  make_tfq_src.py output (moe/, dense/, raw/); reused when complete
# PACK  the pack; finished expert shards and the dense pass are kept on a rerun
#
# Settings (environment): EXPERT_BITS 3.5, DENSE_BITS 4, HEAD_BITS 6, EXPERT_QUALITY fast, DENSE_QUALITY exact,
# EXPERT_EQ sinkhorn, DENSE_EQ sinkhorn, HEAD_CENTRE 0 (1: drop the head's column mean, see centre_head.py).
# Exact experts gain 0.3 dB for 9x the time (results/g2/pack/expert-trial.txt).
# Layout: results/g2/pack/LAYOUT.md.
set -euo pipefail

[ $# -eq 3 ] || { sed -n 2,11p "$0"; exit 2; }
SRC=$1 WORK=$2 PACK=$3
EXPERT_BITS=${EXPERT_BITS:-3.5} DENSE_BITS=${DENSE_BITS:-4} HEAD_BITS=${HEAD_BITS:-6}
EXPERT_QUALITY=${EXPERT_QUALITY:-fast} DENSE_QUALITY=${DENSE_QUALITY:-exact}
EXPERT_EQ=${EXPERT_EQ:-sinkhorn} DENSE_EQ=${DENSE_EQ:-sinkhorn} HEAD_CENTRE=${HEAD_CENTRE:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HERE/../.venv/bin/python}
TFQ_LIB=${TFQ_LIB:-$HOME/.local/lib/tfq3}
TFQ=${TFQ:-$HOME/.local/bin/tfq}
stamp() { echo "== $(date '+%F %T') $*"; }

stamp "split $SRC -> $WORK"
[ -f "$WORK/raw/config.json" ] || "$PY" "$HERE/make_tfq_src.py" "$SRC" "$WORK"
mkdir -p "$PACK"

stamp "experts: $EXPERT_BITS bpw, quality $EXPERT_QUALITY, eq $EXPERT_EQ"
"$TFQ_LIB/tfq6-moe-convert" --model "$WORK/moe" --out "$PACK" --bits "$EXPERT_BITS" --mode uniform \
  --quality "$EXPERT_QUALITY" --eq "$EXPERT_EQ" --skip-existing

stamp "dense: $DENSE_BITS bpw, head $HEAD_BITS bpw (centred: $HEAD_CENTRE), quality $DENSE_QUALITY, eq $DENSE_EQ"
if [ ! -f "$PACK/tfq6_manifest.json" ]; then
  DENSE_IN=$WORK/dense
  if [ "$HEAD_CENTRE" = 1 ]; then
    DENSE_IN=$WORK/dense-hc
    [ -f "$DENSE_IN/config.json" ] || "$PY" "$HERE/centre_head.py" "$WORK/dense" "$DENSE_IN"
  fi
  # tfq6-convert only sets --head-bits on names with lm_head; a rate plan sets it on output.weight.
  rate_x2=$("$PY" -c "print(int(float('$HEAD_BITS') * 2))")
  echo "{\"tensors\": {\"output\": {\"rate_x2\": $rate_x2}}}" > "$WORK/head_rate_plan.json"
  rm -rf "$WORK/dense-tfq"
  "$TFQ_LIB/tfq6-convert" --input "$DENSE_IN" --output "$WORK/dense-tfq" --bits "$DENSE_BITS" \
    --head-bits "$HEAD_BITS" --rate-plan "$WORK/head_rate_plan.json" --quality "$DENSE_QUALITY" --eq "$DENSE_EQ"
  if ls "$WORK/dense-tfq"/residual*.safetensors >/dev/null 2>&1; then
    echo "dense pass left residual tensors; make_tfq_src.py should have kept them raw" >&2
    exit 1
  fi
  mv "$WORK/dense-tfq"/tfq6-*.tffp6 "$PACK/"
  mv "$WORK/dense-tfq/tfq6_manifest.json" "$PACK/"
fi

stamp "raw tensors, params.json, tekken.json, config.json"
for f in "$WORK"/raw/model-*.safetensors "$WORK/raw/model.safetensors.index.json"; do
  [ -f "$PACK/$(basename "$f")" ] || cp -c "$f" "$PACK/"
done
cp "$SRC/params.json" "$PACK/"
[ ! -f "$SRC/tekken.json" ] || cp "$SRC/tekken.json" "$PACK/"
"$PY" - "$PACK" "$EXPERT_BITS" "$DENSE_BITS" "$HEAD_BITS" "$EXPERT_QUALITY" "$DENSE_QUALITY" "$EXPERT_EQ" "$DENSE_EQ" \
  "$HEAD_CENTRE" <<'EOF'
import glob, json, os, sys
pack, eb, db, hb, xq, dq, eeq, deq, hc = sys.argv[1:]
params = json.load(open(os.path.join(pack, "params.json")))
layers = sorted(int(os.path.basename(p)[5:-6]) for p in glob.glob(os.path.join(pack, "moe_L*.tffp6")))
config = {
    "model_type": "mistral5",
    "hidden_size": params["dim"],
    "vocab_size": params["vocab_size"],
    "num_hidden_layers": params["n_layers"],
    "tfq": {
        "format": "TFP6", "version": 6,
        "experts": {"files": "moe_L{NN}.tffp6", "layers": layers, "mtp_layer": 72, "bits": float(eb),
                    "quality": xq, "eq": eeq},
        "dense": {"manifest": "tfq6_manifest.json", "bits": float(db), "quality": dq, "eq": deq},
        "head": {"tensor": "output", "bits": float(hb), "centred": hc == "1"},
        "raw": {"index": "model.safetensors.index.json"},
    },
}
with open(os.path.join(pack, "config.json"), "w") as f:
    json.dump(config, f, indent=2)
EOF

stamp "inspect"
"$TFQ" inspect "$PACK"
stamp done
