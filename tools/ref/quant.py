"""Number formats: BF16 rounding, MXFP8, power-of-two FP8 groups, MXFP4.

Every helper takes and returns float32 tensors; rounding is a round trip
through the narrow type, so the values are exactly what the narrow format holds.
"""
import torch

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
# OCP E2M1 code -> value; bit 3 is the sign.
E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
)
# Byte -> (even, odd) element values: low nibble first.
BYTE_PAIRS = torch.stack((E2M1[torch.arange(256) & 0xF], E2M1[torch.arange(256) >> 4]), dim=-1)


def bf16(x: torch.Tensor) -> torch.Tensor:
    """Round to BF16 (nearest even) and back."""
    return x.to(torch.bfloat16).float()


def e8m0_value(e: torch.Tensor) -> torch.Tensor:
    """E8M0 byte -> 2^(e - 127) in float32."""
    return torch.exp2(e.float() - 127.0)


def mxfp8_act(x: torch.Tensor) -> torch.Tensor:
    """Dynamic MXFP8 round trip of activations: one E8M0 scale per 32 along the last dim.

    The scale is amax / 448 rounded up to a power of two, as vLLM's fused
    wide-residual quantiser and `_mxfp8_e4m3_quantize_torch` do.
    """
    shape = x.shape
    y = x.float().reshape(*shape[:-1], shape[-1] // 32, 32)
    s = y.abs().amax(-1) / FP8_MAX
    bits = s.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e = torch.clamp(exp + round_up.int(), max=254)
    scale = torch.where(e == 0, torch.zeros_like(s), e8m0_value(e))
    inv = torch.where(e == 0, torch.zeros_like(s), torch.exp2(127.0 - e.float()))
    q = (y * inv[..., None]).clamp(-FP8_MAX, FP8_MAX).to(FP8).float()
    return (q * scale[..., None]).reshape(shape)


def mxfp8_weight(w: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """BF16 weight + FP32 power-of-two block scale -> E4M3 values times scale.

    As `quantize_weight_to_mxfp8` at load: divide, clamp to +-448, round to E4M3.
    """
    m, n = qscale.shape
    bm, bn = w.shape[0] // m, w.shape[1] // n
    s = qscale.float().view(m, 1, n, 1)
    q = (w.float().view(m, bm, n, bn) / s).clamp(-FP8_MAX, FP8_MAX).to(FP8).float()
    return (q * s).reshape(w.shape)


def pow2_scale(amax: torch.Tensor) -> torch.Tensor:
    """amax / 448 rounded up to a power of two (bit trick of the FP8 KV and indexer writers)."""
    s = (amax.float() / FP8_MAX).view(torch.int32)
    return ((s + 0x7FFFFF) & 0x7F800000).view(torch.float32)


def fp8_groups(x: torch.Tensor, group: int, amax_floor: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 with one power-of-two scale per `group` values on the last dim.

    Returns (E4M3 values as float32, scales [..., n_groups]). Dequantised = values * scale.
    """
    shape = x.shape
    y = x.float().reshape(*shape[:-1], shape[-1] // group, group)
    amax = y.abs().amax(-1).clamp_min(amax_floor)
    scale = pow2_scale(amax)
    inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    q = (y * inv[..., None]).clamp(-FP8_MAX, FP8_MAX).to(FP8).float()
    return q.reshape(shape), scale


def fp8_groups_dequant(x: torch.Tensor, group: int, amax_floor: float = 0.0) -> torch.Tensor:
    """Round trip of `fp8_groups`."""
    q, scale = fp8_groups(x, group, amax_floor)
    shape = x.shape
    return (q.reshape(*shape[:-1], -1, group) * scale[..., None]).reshape(shape)


def mxfp4_dequant(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Packed MXFP4 -> float32.

    codes: uint8 [rows, cols/2]; the low nibble holds the even column, the high
    nibble the odd one. scales: uint8 E8M0 [rows, cols/32].
    """
    rows = codes.shape[0]
    vals = BYTE_PAIRS[codes.long()].view(rows, scales.shape[1], 32)
    return (vals * e8m0_value(scales)[..., None]).reshape(rows, -1)
