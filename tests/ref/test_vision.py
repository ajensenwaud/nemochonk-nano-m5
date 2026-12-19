"""Vision reference on synthetic weights: resize port, token layout, and the tower's pieces against vLLM's forms."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from tools.ref.quant import bf16
from tools.ref.vision import (
    IMG,
    IMG_BREAK,
    IMG_END,
    VisionArgs,
    attention,
    cv2_cubic,
    image_tokens,
    install_cv2_shim,
    patches,
    rope,
    rope_angles,
    tower,
    unfold,
)


def _scalar_cubic(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """OpenCV resizeGeneric (INTER_CUBIC, 32F) written pixel by pixel: offsets, interpolateCubic, clamped taps."""
    def coeffs(x):
        a = np.float32(-0.75)
        x = np.float32(x)
        c0 = ((a * (x + 1) - 5 * a) * (x + 1) + 8 * a) * (x + 1) - 4 * a
        c1 = ((a + 2) * x - (a + 3)) * x * x + 1
        c2 = ((a + 2) * (1 - x) - (a + 3)) * (1 - x) * (1 - x) + 1
        return [c0, c1, c2, np.float32(1) - c0 - c1 - c2]

    def axis(src, dst):
        out = []
        for d in range(dst):
            f = np.float32((d + 0.5) * (1.0 / (dst / src)) - 0.5)
            s = int(np.floor(f))
            out.append(([min(max(s + k - 1, 0), src - 1) for k in range(4)], coeffs(np.float32(f - np.float32(s)))))
        return out

    h, w, c = img.shape
    xs, ys = axis(w, width), axis(h, height)
    rows = np.zeros((h, width, c), np.float32)
    for y in range(h):
        for dx, (idx, wt) in enumerate(xs):
            rows[y, dx] = sum(img[y, idx[k]] * wt[k] for k in range(4))
    out = np.zeros((height, width, c), np.float32)
    for dy, (idx, wt) in enumerate(ys):
        out[dy] = sum(rows[idx[k]] * wt[k] for k in range(4))
    return out


@pytest.mark.parametrize("size", [(7, 5), (28, 28), (31, 19), (56, 84)])
def test_cubic_port_matches_scalar_opencv(size):
    img = np.random.default_rng(0).integers(0, 256, (23, 37, 3)).astype(np.float32)
    np.testing.assert_allclose(cv2_cubic(img, *size), _scalar_cubic(img, *size), atol=2e-3)


def test_cubic_keeps_size_and_constants():
    img = np.random.default_rng(1).integers(0, 256, (9, 11, 3)).astype(np.float32)
    np.testing.assert_allclose(cv2_cubic(img, 11, 9), img, atol=1e-4)
    flat = np.full((10, 6, 3), 77.0, np.float32)
    np.testing.assert_allclose(cv2_cubic(flat, 28, 56), 77.0, atol=1e-3)


def test_mistral_common_layout_and_sizes():
    from mistral_common.protocol.instruct.chunk import ImageChunk
    from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs

    install_cv2_shim()
    enc = ImageEncoder(ImageConfig(14, 1540, 2), SpecialImageIDs(img=IMG, img_break=IMG_BREAK, img_end=IMG_END))
    for (w, h), grid in [((100, 30), (4, 2)), ((28, 28), (1, 1)), ((3080, 700), (55, 13))]:
        out = enc(ImageChunk(image=Image.new("RGB", (w, h), (10, 200, 30))))
        assert out.tokens == image_tokens(*grid)
        assert out.image.shape == (3, 28 * grid[1], 28 * grid[0])


def test_rope_is_vllms_complex_form():
    gh, gw, heads, dh = 3, 5, 2, 16
    x = bf16(torch.randn(gh * gw, heads, dh))
    ang = rope_angles(dh, 10000.0, gh, gw)
    freqs = 1.0 / (10000.0 ** (torch.arange(0, dh, 2).float() / dh))
    fh = torch.outer(torch.arange(gh).float(), freqs[::2])
    fw = torch.outer(torch.arange(gw).float(), freqs[1::2])
    cis = torch.polar(torch.ones(gh, gw, dh // 2), torch.cat([fh[:, None].repeat(1, gw, 1), fw[None].repeat(gh, 1, 1)], -1))
    want = torch.view_as_real(torch.view_as_complex(x.reshape(gh * gw, heads, -1, 2)) * cis.reshape(gh * gw, 1, -1)).flatten(2)
    torch.testing.assert_close(rope(x, ang), bf16(want), atol=1e-2, rtol=0)


def test_unfold_is_vllms_merge_order():
    gh, gw, m, d = 4, 6, 2, 3
    x = torch.randn(gh * gw, d)
    grid = np.arange(gh * gw).reshape(gh // m, m, gw // m, m).transpose(0, 2, 1, 3).reshape(-1, m * m)
    want = x[torch.from_numpy(grid)].transpose(1, 2).reshape(grid.shape[0], -1)
    torch.testing.assert_close(unfold(x, gh, gw, m), want)


def test_attention_and_patches_against_torch():
    q, k, v = (bf16(torch.randn(9, 2, 8)) for _ in range(3))
    want = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)).transpose(0, 1).flatten(1)
    torch.testing.assert_close(attention(q, k, v), bf16(want), atol=2e-2, rtol=0)
    px, w = torch.randn(3, 28, 42), torch.randn(5, 3, 14, 14)
    conv = F.conv2d(px[None], w, stride=14)[0].flatten(1).t()
    torch.testing.assert_close(patches(px, 14) @ w.reshape(5, -1).T, conv, atol=1e-4, rtol=1e-4)


def test_tower_shapes_and_row_order_on_synthetic_weights():
    a = VisionArgs(hidden=32, layers=2, heads=2, intermediate=48, patch=2, merge=2, theta=10000.0, dim=24)
    g = torch.Generator().manual_seed(0)
    shapes = {"vision_encoder.patch_conv.weight": (32, 3, 2, 2), "vision_encoder.ln_pre.weight": (32,),
              "pre_mm_projector_norm.weight": (32,), "patch_merger.merging_layer.weight": (32, 128),
              "vision_language_adapter.w_in.weight": (24, 32), "vision_language_adapter.w_out.weight": (24, 24)}
    for i in range(2):
        p = f"vision_encoder.transformer.layers.{i}."
        shapes |= {p + n: (32, 32) for n in ("attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight")}
        shapes |= {p + "attention_norm.weight": (32,), p + "ffn_norm.weight": (32,), p + "feed_forward.w1.weight": (48, 32),
                   p + "feed_forward.w3.weight": (48, 32), p + "feed_forward.w2.weight": (32, 48)}
    w = {n: bf16(torch.randn(s, generator=g) * (1.0 if len(s) == 1 else s[-1] ** -0.5)) for n, s in shapes.items()}
    px = torch.randn(3, 8, 12, generator=g)
    out = tower(w.__getitem__, a, px)
    assert out.shape == (2 * 3, 24) and torch.isfinite(out).all()
    assert torch.equal(out, bf16(out))
    # one image's rows do not depend on another image: the tower takes one image a call
    assert torch.equal(tower(w.__getitem__, a, px), out)
