#!/usr/bin/env python3
"""The engine's distance from the PyTorch reference on the three golden prompts: logit differences on shared ids.

  ref_floor.py OUT_JSON

Reads results/g1/ref/<p>_bf16.json (tools/ref, --precision bf16) and results/g1/metal/<p>.json (the Metal engine
on the source checkpoint). Both hold the top-20 fp32 logits at every position; ids in both lists are compared.
Used as the floor when the teacher scored against itself is exactly zero.
"""
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(out):
    res, diffs = {}, []
    for p in ("paris", "fib", "fibseq"):
        ref = json.load(open(os.path.join(ROOT, "results", "g1", "ref", f"{p}_bf16.json")))["positions"]
        run = json.load(open(os.path.join(ROOT, "results", "g1", "metal", f"{p}.json")))["positions"]
        d, top1 = [], 0
        for a, b in zip(ref, run):
            ra, rb = dict((i, v) for i, v in a["top"]), dict((i, v) for i, v in b["top"])
            d += [abs(ra[i] - rb[i]) for i in ra if i in rb]
            top1 += a["top"][0][0] == b["top"][0][0]
        res[p] = {"positions": len(ref), "shared_logits": len(d), "max_abs": max(d), "mean_abs": statistics.mean(d),
                  "top1_agree": top1}
        diffs += d
    res["all"] = {"shared_logits": len(diffs), "max_abs": max(diffs), "mean_abs": statistics.mean(diffs)}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res["all"]))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
