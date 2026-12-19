#!/usr/bin/env python3
"""Check make_tfq_src.py output against the checkpoint: every tensor once, bytes equal.

  check_tfq_src.py SRC OUT
"""
import json
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tfq_src import EXPERT, MTP_LAYER  # noqa: E402


def opener(root):
    index = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
    files = {}

    def get(name):
        fn = index[name]
        if fn not in files:
            files[fn] = safe_open(os.path.join(root, fn), framework="pt")
        return files[fn].get_tensor(name)

    return index, get


def main(src, out):
    index = json.load(open(os.path.join(src, "consolidated.safetensors.index.json")))["weight_map"]
    parts = {d: opener(os.path.join(out, d)) for d in ("moe", "dense", "raw")}
    seen, bad, stacked = set(), [], {}
    by_shard = {}
    for name, shard in index.items():
        by_shard.setdefault(shard, []).append(name)
    for shard, names in sorted(by_shard.items()):
        with safe_open(os.path.join(src, shard), framework="pt") as f:
            for name in sorted(names):
                t = f.get_tensor(name)
                m = EXPERT.match(name)
                if m:
                    layer = MTP_LAYER if m.group(1) == "mtp_layers" else int(m.group(2))
                    proj = ("up_proj" if m.group(4) == "w1" else "down_proj") + ("_scale" if m.group(5) != "weight" else "")
                    key = f"layers.{layer}.feed_forward.{proj}"
                    if key not in stacked:
                        if not any(k.startswith(f"layers.{layer}.") for k in stacked):
                            stacked = {}  # one layer's stacked projections held at a time
                        stacked[key] = parts["moe"][1](key)
                    got, where = stacked[key][int(m.group(3))], key
                else:
                    where = next((d for d in ("dense", "raw") if name in parts[d][0]), None)
                    if where is None:
                        bad.append(f"missing {name}")
                        continue
                    if name in seen:
                        bad.append(f"twice {name}")
                    seen.add(name)
                    got = parts[where][1](name)
                if got.dtype != t.dtype or got.shape != t.shape or not torch.equal(got, t):
                    bad.append(f"differs {name} ({where})")
        print(f"{shard}: checked, {len(bad)} problems so far", flush=True)
    extra = (set(parts["dense"][0]) | set(parts["raw"][0])) - seen
    bad += [f"extra {n}" for n in sorted(extra)]
    print("\n".join(bad[:20]) if bad else f"OK: {len(index)} tensors byte-equal")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
