#!/usr/bin/env python3
"""Greedy replies for the 28 chat_golden conversations, from the source checkpoint on TensorFold's Metal engine.

  gen_chat.py SNAPSHOT OUT_JSON [--new 384]

The golden file holds prompts only, so the chat rows need replies. Each prompt (results/g3/chat/chat_golden.json,
mistral-common's ids) is decoded greedily until </s> (id 2) or --new tokens. These are the teacher's own replies:
make_rows.py builds the chat rows from them, so chat perplexity reads low and the domain is context, not a gate.
"""
import argparse
import json
import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOLDEN = os.path.join(ROOT, "results", "g3", "chat", "chat_golden.json")
RUN = os.path.expanduser("~/Projects/tf-mistral5/zig-out/bin/tf-mistral5-run")
EOS = 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snapshot")
    p.add_argument("out")
    p.add_argument("--new", type=int, default=384)
    a = p.parse_args()
    cases = json.load(open(GOLDEN))["cases"]
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, c in enumerate(cases):
            path = os.path.join(tmp, f"{i}.json")
            ids = ",".join(map(str, c["ids"]))
            args = [RUN, a.snapshot, "--ids", ids, "--new", str(a.new), "--stop", str(EOS), "--context", "4096", "--json", path]
            subprocess.run(args, check=True, capture_output=True)
            reply = json.load(open(path))["new_ids"]
            out.append({"name": c["name"], "prompt_ids": c["ids"], "reply_ids": reply})
            print(f"{i:2d} {c['name']}: prompt {len(c['ids'])}, reply {len(reply)}", flush=True)
    meta = {"source": "results/g3/chat/chat_golden.json", "engine": "tf-mistral5-run greedy, source checkpoint",
            "max_new": a.new, "stop": EOS}
    json.dump({"meta": meta, "cases": out}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
