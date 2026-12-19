#!/bin/sh
# pack-d40-emx: pack-d40-e35's dense TFP6 with the checkpoint's own MXFP4 experts, all hard links, no copies.
#
#   make_emx.sh SNAPSHOT PACK_E35 OUT
#
# The source shards and index come in whole (hard links to the Hub blobs). The loader reads the dense projections
# from the TFP6 shards and leaves their BF16 copies unread; with no moe_L<NN>.tffp6 it takes every layer's routed
# experts, MTP's too, as MXFP4 from the source shards.
set -eu
src=$1 e35=$2 out=$3
mkdir -p "$out"
link() { ln -f "$(realpath "$1")" "$out/$(basename "$1")"; }
for f in "$src"/consolidated-*.safetensors "$src"/consolidated.safetensors.index.json "$src"/params.json "$src"/tekken.json; do
    link "$f"
done
for f in "$e35"/tfq6-*.tffp6 "$e35"/tfq6_manifest.json; do
    link "$f"
done
python3 - "$e35/config.json" "$out/config.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.setdefault("tfq", {})["experts"] = {"format": "MXFP4", "from": "consolidated.safetensors.index.json"}
c["tfq"]["raw"] = {"index": "consolidated.safetensors.index.json"}
json.dump(c, open(sys.argv[2], "w"), indent=2)
EOF
ls -l "$out"
