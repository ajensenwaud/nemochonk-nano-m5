#!/usr/bin/env python3
"""Run tf-mistral5-run on two model folders over the golden prompts and compare greedy ids and top-20 logits.

  same_greedy.py RUN A B OUT

RUN is the tf-mistral5-run binary; A and B the folders; OUT gets <prompt>_<a|b>.json and .log.
Prompts: results/g1/ref/{paris,fib,fibseq}_bf16.json, --new 16. Passes when both runs agree exactly.
"""
import json
import os
import subprocess
import sys

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "g1", "ref")
PROMPTS = ("paris", "fib", "fibseq")


def strip(d):
    """The run's output without timings."""
    return {k: v for k, v in d.items() if "ms" not in k and "second" not in k and "tok_s" not in k and "time" not in k}


def main(run, a, b, out):
    os.makedirs(out, exist_ok=True)
    ok = True
    for p in PROMPTS:
        got = {}
        for tag, model in (("a", a), ("b", b)):
            path = os.path.join(out, f"{p}_{tag}")
            with open(path + ".log", "w") as log:
                subprocess.run([run, model, "--ref", os.path.join(REF, f"{p}_bf16.json"), "--new", "16",
                                "--json", path + ".json"], stdout=log, stderr=subprocess.STDOUT, check=True)
            got[tag] = json.load(open(path + ".json"))
        same = strip(got["a"]) == strip(got["b"])
        ok &= same
        print(f"{p}: {'identical' if same else 'DIFFERENT'} (keys compared: {sorted(strip(got['a']))})", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
