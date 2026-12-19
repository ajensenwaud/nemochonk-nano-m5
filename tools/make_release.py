#!/usr/bin/env python3
"""Assemble the self-contained release pack: TFP6 dense from a pack, the rest from the checkpoint, bytes copied.

  make_release.py SRC PACK OUT [--check]

SRC   the consolidated checkpoint (params.json, tekken.json, LICENSE.md, consolidated-*.safetensors)
PACK  a built pack whose tfq6-*.tffp6 and tfq6_manifest.json hold the dense linears and the head
OUT   gets those TFP6 files, plus model-NNNNN-of-NNNNN.safetensors (about 4 GB each) and their index holding every
      other checkpoint tensor the mistral5 loader reads: MXFP4 experts (U8 codes, E8M0 scales) under their own names,
      norms, routers, conv taps, small gates, embeddings, the vision tower. Left out: the BF16 weights held as TFP6
      and every qscale_weight (FP8 training scales the forward never reads).
--check compares every byte in OUT with its source instead of writing.
"""
import filecmp
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys

SHARD_BYTES = 4_000_000_000
EXPERT = re.compile(r"^(mtp_layers|layers)\.(\d+)\.experts\.(\d+)\.")


def header(path):
    """(header dict without __metadata__, byte offset of the data section)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def source_tensors(src):
    """name -> (file, dtype, shape, absolute start, length) over the consolidated shards."""
    out = {}
    for path in sorted(glob.glob(os.path.join(src, "consolidated-*.safetensors"))):
        h, base = header(path)
        for name, t in h.items():
            a, b = t["data_offsets"]
            out[name] = (path, t["dtype"], t["shape"], base + a, b - a)
    return out


def tfp6_names(pack):
    return {t["name"] + ".weight" for t in json.load(open(os.path.join(pack, "tfq6_manifest.json")))["tensors"]}


def order(name):
    """Non-expert tensors first by name, then experts by layer and expert number."""
    m = EXPERT.match(name)
    if not m:
        return (0, 0, 0, name)
    return (1, 72 if m.group(1) == "mtp_layers" else int(m.group(2)), int(m.group(3)), name)


def plan(src, pack):
    tensors = source_tensors(src)
    held = tfp6_names(pack)
    missing = held - set(tensors)
    if missing:
        sys.exit(f"TFP6 tensors not in the checkpoint: {sorted(missing)[:4]}")
    keep = sorted((n for n in tensors if n not in held and not n.endswith(".qscale_weight")), key=order)
    shards, cur, size = [], [], 0
    for n in keep:
        if cur and size + tensors[n][4] > SHARD_BYTES:
            shards.append(cur)
            cur, size = [], 0
        cur.append(n)
        size += tensors[n][4]
    shards.append(cur)
    shards = [aligned(s, tensors) for s in shards]
    names = [f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors" for i in range(len(shards))]
    return tensors, list(zip(names, shards))


def aligned(names, tensors):
    """Largest power-of-two length first: every tensor then starts on a multiple of min(64, its own alignment)."""
    return sorted(names, key=lambda n: -min(64, tensors[n][4] & -tensors[n][4]))


def write_shard(path, names, tensors):
    meta, off = {"__metadata__": {"format": "pt"}}, 0
    for n in names:
        _, dtype, shape, _, length = tensors[n]
        meta[n] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + length]}
        off += length
    text = json.dumps(meta, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % 64)  # the data section starts 64-byte aligned
    with open(path + ".tmp", "wb") as out:
        out.write(struct.pack("<Q", len(text)) + text)
        files = {}
        for n in names:
            src, _, _, start, length = tensors[n]
            f = files.get(src) or files.setdefault(src, open(src, "rb"))
            f.seek(start)
            while length:
                chunk = f.read(min(length, 64 << 20))
                out.write(chunk)
                length -= len(chunk)
        for f in files.values():
            f.close()
    os.replace(path + ".tmp", path)


def config(src, pack):
    params = json.load(open(os.path.join(src, "params.json")))
    old = json.load(open(os.path.join(pack, "config.json")))["tfq"]
    layers = sorted({int(m.group(2)) for n in source_tensors(src) if (m := EXPERT.match(n)) and m.group(1) == "layers"})
    return {
        "model_type": "mistral5",
        "hidden_size": params["dim"],
        "vocab_size": params["vocab_size"],
        "num_hidden_layers": params["n_layers"],
        "tfq": {
            "format": "TFP6", "version": 6,
            "experts": {"format": "mxfp4 (as released)", "layers": layers, "mtp": "mtp_layers.0",
                        "index": "model.safetensors.index.json"},
            "dense": old["dense"],
            "head": old["head"],
            "raw": {"index": "model.safetensors.index.json"},
        },
    }


def build(src, pack, out):
    tensors, shards = plan(src, pack)
    os.makedirs(out, exist_ok=True)
    weight_map = {}
    for fn, names in shards:
        path = os.path.join(out, fn)
        if not os.path.exists(path):
            write_shard(path, names, tensors)
        weight_map.update({n: fn for n in names})
        print(f"{fn}: {len(names)} tensors", flush=True)
    total = sum(tensors[n][4] for n in weight_map)
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=1)
    for p in sorted(glob.glob(os.path.join(pack, "tfq6-*.tffp6"))) + [os.path.join(pack, "tfq6_manifest.json")]:
        dst = os.path.join(out, os.path.basename(p))
        if not os.path.exists(dst):
            subprocess.run(["cp", "-c", p, dst], check=True)
    for fn in ("params.json", "tekken.json", "LICENSE.md"):
        if os.path.exists(os.path.join(src, fn)):
            shutil.copyfile(os.path.join(src, fn), os.path.join(out, fn))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config(src, pack), f, indent=2)
    print(f"{len(weight_map)} raw tensors in {len(shards)} shards, {total / 2**30:.3f} GiB -> {out}")


def check(src, pack, out):
    tensors, _ = plan(src, pack)
    index = json.load(open(os.path.join(out, "model.safetensors.index.json")))["weight_map"]
    bad = []
    expected = {n for n in tensors if n not in tfp6_names(pack) and not n.endswith(".qscale_weight")}
    bad += [f"missing {n}" for n in sorted(expected - set(index))]
    bad += [f"extra {n}" for n in sorted(set(index) - expected)]
    checked = 0
    for path in sorted(glob.glob(os.path.join(out, "model-*.safetensors"))):
        h, base = header(path)
        with open(path, "rb") as f:
            for n, t in h.items():
                s = tensors[n]
                a, b = t["data_offsets"]
                if t["dtype"] != s[1] or t["shape"] != s[2] or index.get(n) != os.path.basename(path):
                    bad.append(f"header {n}")
                if (base + a) % min(64, (b - a) & -(b - a)):
                    bad.append(f"misaligned {n}")
                f.seek(base + a)
                with open(s[0], "rb") as g:
                    g.seek(s[3])
                    left = b - a
                    if left != s[4]:
                        bad.append(f"length {n}")
                    while left > 0:
                        k = min(left, 64 << 20)
                        if f.read(k) != g.read(k):
                            bad.append(f"bytes {n}")
                            break
                        left -= k
                checked += 1
        print(f"{os.path.basename(path)}: {len(h)} tensors checked, {len(bad)} problems so far", flush=True)
    for p in sorted(glob.glob(os.path.join(pack, "tfq6-*.tffp6"))) + [os.path.join(pack, "tfq6_manifest.json")]:
        if not filecmp.cmp(p, os.path.join(out, os.path.basename(p)), shallow=False):
            bad.append(f"differs from the pack: {os.path.basename(p)}")
    for fn in ("params.json", "tekken.json", "LICENSE.md"):
        if os.path.exists(os.path.join(src, fn)) and not filecmp.cmp(os.path.join(src, fn), os.path.join(out, fn), shallow=False):
            bad.append(f"differs from the checkpoint: {fn}")
    print("\n".join(bad[:20]) if bad else f"OK: {checked} raw tensors byte-equal to the checkpoint; TFP6 files and "
          "params/tekken/licence byte-equal to their sources")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--check"]
    if len(args) != 3:
        sys.exit(__doc__)
    (check if "--check" in sys.argv else build)(*args)
