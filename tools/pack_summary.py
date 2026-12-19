#!/usr/bin/env python3
"""Sizes, bits a weight and SNR of a NemoChonk TFQ pack, read from the TFP6 headers and safetensors indexes.

  pack_summary.py PACK
"""
import glob
import json
import os
import re
import statistics
import struct
import sys

GIB = 1 << 30


def tfp6(path):
    """(name, rows, cols, rate_x2, snr_db) for each tensor of one TFP6 shard."""
    with open(path, "rb") as f:
        head = f.read(64)
        _, _, n, _, off_meta = struct.unpack_from("<IIIIQ", head)
        f.seek(off_meta)
        meta = f.read(128 * n)
    out = []
    for i in range(n):
        o = 128 * i
        name = meta[o:o + 56].split(b"\0")[0].decode()
        r, c, _, _, rate = struct.unpack_from("<5I", meta, o + 56)
        (snr,) = struct.unpack_from("<f", meta, o + 92)
        out.append((name, r, c, rate, snr))
    return out


def line(label, files, tensors):
    size = sum(os.path.getsize(f) for f in files)
    params = sum(r * c for _, r, c, _, _ in tensors)
    snr = [t[4] for t in tensors]
    print(f"{label:34s} {len(tensors):6d} {params / 1e9:8.3f} {size / GIB:8.3f} {8 * size / params:6.3f}  "
          f"{statistics.mean(snr):6.2f} {min(snr):6.2f} {max(snr):6.2f}")
    return size


def main(pack):
    print(f"{'group':34s} {'tensors':>6s} {'B params':>8s} {'GiB':>8s} {'bpw':>6s}  {'SNR dB mean / min / max':>20s}")
    total = 0
    moe = sorted(glob.glob(os.path.join(pack, "moe_L*.tffp6")))
    main_moe = [f for f in moe if not f.endswith("moe_L72.tffp6")]
    total += line("routed experts (28 layers)", main_moe, [t for f in main_moe for t in tfp6(f)])
    total += line("MTP experts (L72)", moe[-1:], tfp6(moe[-1]))
    dense_files = sorted(glob.glob(os.path.join(pack, "tfq6-*.tffp6")))
    dense = [t for f in dense_files for t in tfp6(f)]
    head = [t for t in dense if t[0] == "output"]
    body = [t for t in dense if t[0] != "output"]
    size = sum(os.path.getsize(f) for f in dense_files)
    # Shard bytes split between head and body by their weight words.
    head_words = sum(r * c * t / 2 for _, r, c, t, _ in head)
    body_words = sum(r * c * t / 2 for _, r, c, t, _ in body)
    for label, part, share in (("dense linears", body, body_words), ("output head", head, head_words)):
        params = sum(r * c for _, r, c, _, _ in part)
        snr = [t[4] for t in part]
        part_size = size * share / (head_words + body_words)
        print(f"{label + ' (shard share)':34s} {len(part):6d} {params / 1e9:8.3f} {part_size / GIB:8.3f} "
              f"{8 * part_size / params:6.3f}  {statistics.mean(snr):6.2f} {min(snr):6.2f} {max(snr):6.2f}")
    total += size
    print("dense by group (SNR mean / min / max)")
    groups = {}
    for name, _, _, _, snr in body:
        group = ("mtp " if name.startswith("mtp") else "") + re.sub(r"^(mtp_)?layers\.\d+\.", "", name)
        groups.setdefault(group, []).append(snr)
    for g, v in sorted(groups.items()):
        print(f"  {g:36s} {len(v):4d}  {statistics.mean(v):6.2f} {min(v):6.2f} {max(v):6.2f}")
    print("experts by layer (SNR mean / min)")
    for f in moe:
        v = [t[4] for t in tfp6(f)]
        print(f"  {os.path.basename(f):16s} {statistics.mean(v):6.2f} {min(v):6.2f}")
    raw = sorted(glob.glob(os.path.join(pack, "model-*.safetensors")))
    raw_size = sum(os.path.getsize(f) for f in raw)
    total += raw_size
    print(f"{'raw safetensors (BF16 / F32)':34s} {len(json.load(open(os.path.join(pack, 'model.safetensors.index.json')))['weight_map']):6d} "
          f"{'':8s} {raw_size / GIB:8.3f}")
    rest = sum(os.path.getsize(os.path.join(pack, f)) for f in os.listdir(pack)
               if not f.endswith((".tffp6", ".safetensors")))
    print(f"{'json and tokenizer':34s} {'':6s} {'':8s} {rest / GIB:8.3f}")
    print(f"{'total':34s} {'':6s} {'':8s} {(total + rest) / GIB:8.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
