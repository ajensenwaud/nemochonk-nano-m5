#!/usr/bin/env python3
"""Split NemoChonk's consolidated checkpoint into the three inputs the TFQ pack needs.

  make_tfq_src.py SRC OUT
  make_tfq_src.py --synthetic SRC     write a tiny consolidated checkpoint to SRC (see tiny_ckpt.py)

SRC is the Hugging Face snapshot (params.json + consolidated-*.safetensors). OUT gets:
  moe/    routed experts restacked as 2-projection MXFP4 (feed_forward.up_proj/down_proj + _scale), for tfq6-moe-convert
  dense/  every linear the pack quantises (attention, GDP, shared expert, dense FFN, latent projections, head)
  raw/    everything kept as released: routers, norms, conv taps, small gates, qscales, embeddings, vision tower
Bytes are copied, never re-quantised; names stay the checkpoint's. The MTP layer's experts go in as layer 72, past
the last checkpoint layer (71).
"""
import json
import os
import re
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MTP_LAYER = 72
SHARD_BYTES = 3 << 30
# Linears in these groups go to the dense converter; anything else (the vision tower too) stays raw.
DENSE = re.compile(
    r"(layers|mtp_layers)\.\d+\.(attention\.(wq|wk|wv|wo|wo_gate|indexer\.wq_b|indexer\.wk)|shared_experts\.w[12]"
    r"|ffn\.ffn\.w[12]|routed_expert_(up|down)_proj)\.weight|(mtp_linear|output)\.weight"
)
EXPERT = re.compile(r"^(mtp_layers|layers)\.(\d+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")


class Writer:
    """Numbered shards plus an index and config.json, in one directory."""

    def __init__(self, out):
        self.out, self.buf, self.size, self.n, self.map = out, {}, 0, 0, {}
        os.makedirs(out, exist_ok=True)

    def add(self, name, t):
        self.buf[name] = t.contiguous()
        self.size += t.numel() * t.element_size()
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        self.n += 1
        fn = f"model-{self.n:05d}.safetensors"
        save_file(self.buf, os.path.join(self.out, fn))
        self.map.update({k: fn for k in self.buf})
        self.buf, self.size = {}, 0

    def close(self, config):
        self.flush()
        with open(os.path.join(self.out, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": self.map}, f, indent=1)
        with open(os.path.join(self.out, "config.json"), "w") as f:
            json.dump(config, f, indent=1)


def main(src, out):
    params = json.load(open(os.path.join(src, "params.json")))
    index = json.load(open(os.path.join(src, "consolidated.safetensors.index.json")))["weight_map"]
    by_shard = {}
    for name, shard in index.items():
        by_shard.setdefault(shard, []).append(name)

    moe, dense, raw = (Writer(os.path.join(out, d)) for d in ("moe", "dense", "raw"))
    n_experts = params["moe"]["num_experts"]
    experts = {}  # (layer, proj) -> {expert: tensor}
    for shard, names in sorted(by_shard.items()):
        with safe_open(os.path.join(src, shard), framework="pt") as f:
            for name in sorted(names):
                t = f.get_tensor(name)
                m = EXPERT.match(name)
                if not m:
                    (dense if DENSE.fullmatch(name) and t.dim() == 2 else raw).add(name, t)
                    continue
                layer = MTP_LAYER if m.group(1) == "mtp_layers" else int(m.group(2))
                proj = ("up_proj" if m.group(4) == "w1" else "down_proj") + ("_scale" if m.group(5) != "weight" else "")
                got = experts.setdefault((layer, proj), {})
                got[int(m.group(3))] = t
                # Stack a projection as soon as all its experts are in, to keep memory low.
                if len(got) == n_experts:
                    moe.add(f"layers.{layer}.feed_forward.{proj}", torch.stack([got[e] for e in range(n_experts)]))
                    del experts[(layer, proj)]
        print(f"{shard}: moe {len(moe.map) + len(moe.buf)}, dense {len(dense.map) + len(dense.buf)}, "
              f"raw {len(raw.map) + len(raw.buf)}", flush=True)
    if experts:
        sys.exit(f"incomplete expert sets: {sorted(experts)[:4]}")

    base = {"model_type": "mistral5", "hidden_size": params["dim"], "vocab_size": params["vocab_size"],
            "num_hidden_layers": params["n_layers"], "mtp_layer_index": MTP_LAYER}
    moe.close({**base, "num_experts": n_experts, "num_experts_per_tok": params["moe"]["num_experts_per_tok"],
               "moe_intermediate_size": params["moe"]["expert_hidden_dim"],
               "expert_latent_dim": params["moe"]["expert_latent_dim"]})
    dense.close(base)
    raw.close(base)
    print(f"moe {len(moe.map)}, dense {len(dense.map)}, raw {len(raw.map)} tensors -> {out}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--synthetic":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import tiny_ckpt

        tiny_ckpt.write(sys.argv[2])
    elif len(sys.argv) == 3:
        main(sys.argv[1], sys.argv[2])
    else:
        sys.exit(__doc__)
