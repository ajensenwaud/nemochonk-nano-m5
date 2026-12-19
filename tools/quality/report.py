#!/usr/bin/env python3
"""The G2 quality table from results/g2/quality: one line an arm, teacher first.

  report.py SNAPSHOT ARM=DIR [ARM=DIR ...]

GiB is what the arm's forward reads from disk: every .tffp6 file plus the safetensors tensors the loader uses (all
of them, less the BF16 copies of projections the arm holds as TFP6). Decode is speed.json's median. Perplexity
change, mean KL and top-1 come from kl_score.py's per-arm files, per domain.
"""
import json
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "g2", "quality")
DOMAINS = ("wiki", "code", "chat")


def tensors(d):
    """name -> bytes for every tensor in the safetensors files the directory's index names."""
    for idx in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        p = os.path.join(d, idx)
        if os.path.exists(p):
            break
    out = {}
    for fn in sorted(set(json.load(open(p))["weight_map"].values())):
        with open(os.path.join(d, fn), "rb") as f:
            h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        out.update({k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in h.items() if k != "__metadata__"})
    return out


def gib(d):
    tf = [f for f in os.listdir(d) if f.endswith(".tffp6")]
    packed = set()
    if os.path.exists(os.path.join(d, "tfq6_manifest.json")):
        packed = {t["name"] + ".weight" for t in json.load(open(os.path.join(d, "tfq6_manifest.json")))["tensors"]}
    raw = sum(v for k, v in tensors(d).items() if k not in packed)
    return (raw + sum(os.path.getsize(os.path.join(d, f)) for f in tf)) / 2**30


def main(snapshot, arms):
    speed = json.load(open(os.path.join(OUT, "speed.json")))
    head = "| Arm | GiB | Decode ms/token | " + " | ".join(f"PPL {d} (change)" for d in DOMAINS) + \
           " | Mean KL " + "/".join(DOMAINS) + " | Top-1 " + "/".join(DOMAINS) + " |"
    print(head)
    print("|" + " --- |" * (3 + len(DOMAINS) + 2))
    t = json.load(open(os.path.join(OUT, f"{next(iter(arms))}.json")))
    ppl = " | ".join(f"{t[d]['teacher_ppl']:.3f}" for d in DOMAINS if d in t)
    print(f"| source (teacher) | {gib(snapshot):.1f} | {speed['source']['median_ms']:.1f} | {ppl} | 0 | 100 % |")
    for name, d in arms.items():
        r = json.load(open(os.path.join(OUT, f"{name}.json")))
        ppl = " | ".join(f"{r[x]['ppl']:.3f} ({r[x]['ppl_change_pct']:+.2f} %)" for x in DOMAINS if x in r)
        kl = " / ".join(f"{r[x]['kl']:.4f}" for x in DOMAINS if x in r)
        top1 = " / ".join(f"{100 * r[x]['top1']:.1f}" for x in DOMAINS if x in r)
        print(f"| {name} | {gib(d):.1f} | {speed[name]['median_ms']:.1f} | {ppl} | {kl} | {top1} % |")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:]))
