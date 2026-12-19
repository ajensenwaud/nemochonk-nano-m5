"""Lazy checkpoint access: one mmap'd safetensors handle per shard, tensors on demand."""
import json
from pathlib import Path

import torch
from safetensors import safe_open

from .quant import mxfp4_dequant, mxfp8_weight


class Weights:
    """Reads tensors by their consolidated names; converts and caches the dense ones."""

    def __init__(self, snapshot: Path, fp8_weights: bool):
        self.snapshot = Path(snapshot)
        index = json.loads((self.snapshot / "consolidated.safetensors.index.json").read_text())
        self.where: dict[str, str] = index["weight_map"]
        self.fp8_weights = fp8_weights
        self._files: dict[str, object] = {}
        self._cache: dict[str, torch.Tensor] = {}

    def missing_shards(self) -> list[str]:
        return sorted({f for f in self.where.values() if not (self.snapshot / f).exists()})

    def _file(self, name: str):
        shard = self.where[name]
        if shard not in self._files:
            self._files[shard] = safe_open(str(self.snapshot / shard), framework="pt")
        return self._files[shard]

    def has(self, name: str) -> bool:
        return name in self.where

    def raw(self, name: str) -> torch.Tensor:
        """The tensor as stored."""
        return self._file(name).get_tensor(name)

    def shape(self, name: str) -> list[int]:
        return list(self._file(name).get_slice(name).get_shape())

    def f32(self, name: str) -> torch.Tensor:
        """A small or dense tensor in float32, cached."""
        if name not in self._cache:
            self._cache[name] = self.raw(name).float()
        return self._cache[name]

    def linear(self, prefix: str) -> torch.Tensor:
        """`prefix.weight` in float32, as served.

        With FP8 weights on, a linear that ships `qscale_weight` is rounded to
        MXFP8 (E4M3 per 1x32 block, scale from the checkpoint), as vLLM does at load.
        """
        key = prefix + ".weight"
        if key not in self._cache:
            w = self.raw(key)
            qs = prefix + ".qscale_weight"
            if self.fp8_weights and self.has(qs):
                self._cache[key] = mxfp8_weight(w, self.raw(qs))
            else:
                self._cache[key] = w.float()
        return self._cache[key]

    def is_mxfp8(self, prefix: str) -> bool:
        """Whether vLLM serves this linear as MXFP8 (it has a weight scale)."""
        return self.has(prefix + ".qscale_weight")

    def embed_rows(self, ids: list[int]) -> torch.Tensor:
        """Embedding rows only, through a slice (no full-table read)."""
        sl = self._file("tok_embeddings.weight").get_slice("tok_embeddings.weight")
        return torch.stack([sl[i : i + 1][0] for i in ids]).float()

    def expert(self, layer: int, e: int, prefix: str = "layers") -> tuple[torch.Tensor, torch.Tensor]:
        """Routed expert (w1 [hidden, latent], w2 [latent, hidden]) dequantised from MXFP4."""
        base = f"{prefix}.{layer}.experts.{e}"
        w1 = mxfp4_dequant(self.raw(base + ".w1.weight"), self.raw(base + ".w1.weight_scale"))
        w2 = mxfp4_dequant(self.raw(base + ".w2.weight"), self.raw(base + ".w2.weight_scale"))
        return w1, w2


def check_mtp(w: Weights) -> dict[str, int]:
    """Load-check the MTP head: every tensor readable, expert shapes match the trunk's."""
    names = sorted(n for n in w.where if n.startswith("mtp_"))
    n_experts = 0
    for name in names:
        if ".experts." in name:
            n_experts += name.endswith(".w1.weight")
            continue
        t = w.raw(name)
        assert torch.isfinite(t.float()).all(), name
    w1, w2 = w.expert(0, 0, prefix="mtp_layers")
    trunk = min(int(n.split(".")[1]) for n in w.where if n.startswith("layers.") and ".experts." in n)
    t1, t2 = w.expert(trunk, 0)
    assert w1.shape == t1.shape and w2.shape == t2.shape
    return {"tensors": len(names), "experts": n_experts}
