"""Number formats against hand-worked values."""
import torch

from tools.ref.quant import bf16, fp8_groups, fp8_groups_dequant, mxfp4_dequant, mxfp8_act, mxfp8_weight, pow2_scale


def test_mxfp4_hand_example():
    # Row 0, scale byte 128 = 2^1. Byte 0x21: low nibble 1 (0.5) is element 0, high nibble 2 (1.0) element 1.
    # Byte 0xF7: low 7 (6.0), high 0xF (-6.0). Byte 0x08: low 8 (-0.0), high 0 (0.0). Rest zero.
    # Row 1, scale byte 126 = 2^-1. Byte 0x9C: low 0xC (-2.0), high 9 (-0.5). Byte 0x35: low 5 (3.0), high 3 (1.5).
    codes = torch.zeros(2, 16, dtype=torch.uint8)
    codes[0, :3] = torch.tensor([0x21, 0xF7, 0x08], dtype=torch.uint8)
    codes[1, :2] = torch.tensor([0x9C, 0x35], dtype=torch.uint8)
    scales = torch.tensor([[128], [126]], dtype=torch.uint8)
    out = mxfp4_dequant(codes, scales)
    assert out.shape == (2, 32)
    assert out[0, :6].tolist() == [1.0, 2.0, 12.0, -12.0, -0.0, 0.0]
    assert out[1, :4].tolist() == [-1.0, -0.25, 1.5, 0.75]
    assert out[0, 6:].abs().sum() == 0 and out[1, 4:].abs().sum() == 0


def test_mxfp4_two_scale_blocks():
    # 64 columns = 2 blocks of 32; every code 0x22 (1.0, 1.0); scales 2^0 and 2^3.
    codes = torch.full((1, 32), 0x22, dtype=torch.uint8)
    scales = torch.tensor([[127, 130]], dtype=torch.uint8)
    out = mxfp4_dequant(codes, scales)
    assert out[0, :32].eq(1.0).all() and out[0, 32:].eq(8.0).all()


def test_mxfp8_act_hand_example():
    # Block amax 1.0: 1/448 rounds up to 2^-8, so values scale by 256.
    # 0.3 * 256 = 76.8 -> E4M3 step 8 in [64, 128) -> 80 -> 80 / 256 = 0.3125.
    x = torch.zeros(1, 32)
    x[0, 0], x[0, 1], x[0, 2] = 1.0, 0.3, -0.5
    y = mxfp8_act(x)
    assert y[0, :3].tolist() == [1.0, 0.3125, -0.5]
    # A zero block stays zero.
    assert mxfp8_act(torch.zeros(1, 32)).abs().sum() == 0


def test_mxfp8_weight_uses_checkpoint_scale():
    w = torch.full((2, 32), 0.7).bfloat16()
    qscale = torch.tensor([[2.0**-8], [2.0**-10]])
    out = mxfp8_weight(w, qscale)
    # 0.69921875 (bf16) * 256 = 179 -> E4M3 step 16 in [128, 256) -> 176 -> 0.6875.
    # * 1024 = 716 > 448: clamped to 448 -> 448 / 1024 = 0.4375.
    assert out[0].eq(0.6875).all() and out[1].eq(0.4375).all()


def test_pow2_scale_rounds_up():
    s = pow2_scale(torch.tensor([448.0, 449.0, 100.0, 0.0]))
    assert s.tolist() == [1.0, 2.0, 0.25, 0.0]


def test_fp8_groups_per_128():
    x = torch.zeros(1, 256)
    # Group 0: amax 100 -> 100/448 rounds up to scale 0.25.
    # 100 * 4 = 400 sits halfway between E4M3 384 and 416 (step 32): ties to even -> 384 -> 96.
    # 1.1 * 4 = 4.4 -> 4.5 (step 0.5) -> 1.125.
    x[0, 0], x[0, 1] = 100.0, 1.1
    x[0, 128] = 448.0  # group 1: scale 1
    q, scale = fp8_groups(x, 128)
    assert scale.tolist() == [[0.25, 1.0]]
    y = fp8_groups_dequant(x, 128)
    assert y[0, 0] == 96.0 and y[0, 1] == 1.125 and y[0, 128] == 448.0


def test_bf16_round_trip():
    assert bf16(torch.tensor([10.95, 21.9])).tolist() == [10.9375, 21.875]
