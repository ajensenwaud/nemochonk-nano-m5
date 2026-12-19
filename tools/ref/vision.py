"""Pixtral vision tower, patch merger and adapter on CPU (vLLM pixtral.py semantics), and mistral-common's image input.

Tensors are float32; where vLLM stores BF16 the value is rounded through it, as in model.py.
OpenCV is not installed: `cv2_cubic` ports cv2.resize(INTER_CUBIC) on float32 and `install_cv2_shim` hands it to
mistral-common's ImageEncoder, which otherwise refuses to run.
"""
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .quant import bf16

IMG, IMG_BREAK, IMG_END = 10, 12, 13
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class VisionArgs:
    """params.json `vision_encoder`, plus the text width the adapter writes."""

    hidden: int = 2048
    layers: int = 30
    heads: int = 16
    intermediate: int = 6144
    patch: int = 14
    merge: int = 2
    max_image: int = 1540
    theta: float = 10000.0
    eps: float = 1e-5
    dim: int = 3072

    @classmethod
    def from_params(cls, p: dict) -> "VisionArgs":
        v = p["vision_encoder"]
        return cls(v["hidden_size"], v["num_hidden_layers"], v["num_attention_heads"], v["intermediate_size"],
                   v["patch_size"], v["spatial_merge_size"], v["max_image_size"], v["rope_theta"], p["norm_eps"], p["dim"])


# ---- mistral-common's image input ----


def _cubic(x: np.ndarray) -> np.ndarray:
    """OpenCV's interpolateCubic (A = -0.75) in float32: the four tap weights [n, 4]."""
    a = np.float32(-0.75)
    x = x.astype(np.float32)
    one = np.float32(1)
    c0 = ((a * (x + one) - 5 * a) * (x + one) + 8 * a) * (x + one) - 4 * a
    c1 = ((a + 2) * x - (a + 3)) * x * x + one
    c2 = ((a + 2) * (one - x) - (a + 3)) * (one - x) * (one - x) + one
    c3 = one - c0 - c1 - c2
    return np.stack([c0, c1, c2, c3], -1).astype(np.float32)


def _taps(src: int, dst: int) -> tuple[np.ndarray, np.ndarray]:
    """Source indices [dst, 4] (edges replicated) and weights [dst, 4] along one axis, as resizeGeneric sets them."""
    scale = 1.0 / (dst / src)
    f = ((np.arange(dst) + 0.5) * scale - 0.5).astype(np.float32)
    s = np.floor(f).astype(np.int64)
    w = _cubic((f - s.astype(np.float32)).astype(np.float32))
    return np.clip(s[:, None] + np.arange(-1, 3)[None, :], 0, src - 1), w


def cv2_cubic(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """cv2.resize(img, (width, height), interpolation=INTER_CUBIC) for float32 [H, W, C]: rows first, then columns."""
    xi, xw = _taps(img.shape[1], width)
    yi, yw = _taps(img.shape[0], height)
    rows = np.zeros((img.shape[0], width, img.shape[2]), np.float32)
    for k in range(4):
        rows += img[:, xi[:, k], :] * xw[None, :, k, None]
    out = np.zeros((height, width, img.shape[2]), np.float32)
    for k in range(4):
        out += rows[yi[:, k], :, :] * yw[:, k, None, None]
    return out


def install_cv2_shim() -> None:
    """Point mistral-common's transform_image at `cv2_cubic`; its token layout and sizes stay its own."""
    from mistral_common.tokens.tokenizers import image as mc

    def transform_image(image, new_size):
        np_image = cv2_cubic(np.array(mc._convert_to_rgb(image), dtype=np.float32), new_size[0], new_size[1])
        return mc.normalize(np_image, mc.DATASET_MEAN, mc.DATASET_STD)

    mc.transform_image = transform_image


def image_tokens(w: int, h: int) -> list[int]:
    """[IMG] x w then [IMG_BREAK], h rows; the last break is [IMG_END]."""
    out = ([IMG] * w + [IMG_BREAK]) * h
    out[-1] = IMG_END
    return out


# ---- the tower ----

Get = Callable[[str], torch.Tensor]


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """vLLM's RMSNorm on BF16: the normed value rounded, then times the weight, rounded again."""
    return bf16(bf16(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)) * w)


def lin(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return bf16(x @ w.T)


def rope_angles(head_dim: int, theta: float, gh: int, gw: int) -> torch.Tensor:
    """precompute_freqs_cis_2d's angles [gh * gw, head_dim / 2]: rows on the even bases, columns on the odd ones."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    fh = torch.outer(torch.arange(gh).float(), freqs[::2])
    fw = torch.outer(torch.arange(gw).float(), freqs[1::2])
    return torch.cat([fh[:, None, :].expand(gh, gw, -1), fw[None, :, :].expand(gh, gw, -1)], -1).reshape(gh * gw, -1)


def rope(x: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    """Adjacent pairs of x [T, H, Dh] turned by ang [T, Dh / 2], fp32 math, BF16 out."""
    xr = x.reshape(*x.shape[:-1], -1, 2)
    c, s = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
    out = torch.stack([xr[..., 0] * c - xr[..., 1] * s, xr[..., 0] * s + xr[..., 1] * c], -1)
    return bf16(out.flatten(-2))


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Bidirectional attention over one image: q, k, v [T, H, Dh] -> [T, H * Dh] BF16."""
    scores = torch.einsum("thd,shd->hts", q, k) / math.sqrt(q.shape[-1])
    return bf16(torch.einsum("hts,shd->thd", torch.softmax(scores, -1), v).flatten(1))


def patches(pixels: torch.Tensor, p: int) -> torch.Tensor:
    """[3, H, W] -> [gh * gw, 3 * p * p], patches row-major, each (channel, y, x) as patch_conv's weight reads them."""
    c, h, w = pixels.shape
    return pixels.reshape(c, h // p, p, w // p, p).permute(1, 3, 0, 2, 4).reshape((h // p) * (w // p), c * p * p)


def unfold(x: torch.Tensor, gh: int, gw: int, m: int) -> torch.Tensor:
    """PatchMerger.permute: each m x m block one row, channel-major like F.unfold: [gh * gw / m^2, D * m^2]."""
    d = x.shape[-1]
    grid = x.reshape(gh, gw, d).permute(2, 0, 1)[None]
    return F.unfold(grid, kernel_size=m, stride=m)[0].t()


def tower(get: Get, a: VisionArgs, pixels: torch.Tensor, taps: dict | None = None) -> torch.Tensor:
    """One image [3, H, W] (normalized) -> embeddings [rows, dim] after the adapter, one row per [IMG] token."""
    _, h, w = pixels.shape
    gh, gw = h // a.patch, w // a.patch
    dh = a.hidden // a.heads
    conv = get("vision_encoder.patch_conv.weight").reshape(a.hidden, -1)
    x = rms(lin(bf16(patches(pixels, a.patch)), conv), get("vision_encoder.ln_pre.weight"), a.eps)
    ang = rope_angles(dh, a.theta, gh, gw)
    for i in range(a.layers):
        p = f"vision_encoder.transformer.layers.{i}."
        n = rms(x, get(p + "attention_norm.weight"), a.eps)
        q = rope(lin(n, get(p + "attention.wq.weight")).view(-1, a.heads, dh), ang)
        k = rope(lin(n, get(p + "attention.wk.weight")).view(-1, a.heads, dh), ang)
        v = lin(n, get(p + "attention.wv.weight")).view(-1, a.heads, dh)
        x = bf16(x + lin(attention(q, k, v), get(p + "attention.wo.weight")))
        n = rms(x, get(p + "ffn_norm.weight"), a.eps)
        g, u = lin(n, get(p + "feed_forward.w1.weight")), lin(n, get(p + "feed_forward.w3.weight"))
        x = bf16(x + lin(bf16(bf16(F.silu(g)) * u), get(p + "feed_forward.w2.weight")))
        if taps is not None:
            taps[f"layer{i}"] = x
    x = rms(x, get("pre_mm_projector_norm.weight"), a.eps)
    x = lin(unfold(x, gh, gw, a.merge), get("patch_merger.merging_layer.weight"))
    if taps is not None:
        taps["merged"] = x
    x = bf16(F.gelu(lin(x, get("vision_language_adapter.w_in.weight")), approximate="tanh"))
    return lin(x, get("vision_language_adapter.w_out.weight"))


def checkpoint_getter(weights) -> Get:
    """Tensors from tools.ref.weights.Weights as float32, read on demand (the tower's 1.6B weights are not kept)."""
    return lambda name: weights.raw(name).float()
