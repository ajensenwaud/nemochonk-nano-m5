#!/usr/bin/env python3
"""Centre the output head of a make_tfq_src.py dense/ folder: subtract its column mean from every row.

  centre_head.py DENSE OUT

Every logit then moves by the same m.x, so softmax and argmax are unchanged; the shared mean row no longer sets the
quantiser's block scales. The centred head is written in F32; every other shard is hard-linked.
"""
import json
import os
import shutil
import sys

from safetensors import safe_open
from safetensors.torch import save_file

HEAD = "output.weight"


def main(dense, out):
    os.makedirs(out, exist_ok=True)
    index = json.load(open(os.path.join(dense, "model.safetensors.index.json")))
    head_file = index["weight_map"][HEAD]
    for fn in sorted(set(index["weight_map"].values())):
        if fn != head_file and not os.path.exists(os.path.join(out, fn)):
            os.link(os.path.join(dense, fn), os.path.join(out, fn))
    with safe_open(os.path.join(dense, head_file), framework="pt") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    w = tensors[HEAD].float()
    tensors[HEAD] = w - w.mean(dim=0, keepdim=True)
    save_file(tensors, os.path.join(out, head_file))
    for fn in ("model.safetensors.index.json", "config.json"):
        shutil.copy(os.path.join(dense, fn), os.path.join(out, fn))
    print(f"centred {HEAD} in {head_file} -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
