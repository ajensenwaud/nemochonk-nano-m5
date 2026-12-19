"""Wide-residual read and write against hand calculations."""
import math

import torch

from tools.ref.model import rms_norm, sigmoid_route, wide_read, wide_write

# 1 token, 3 streams of width 2.
STREAMS = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])


def test_read_hand_example():
    # sigmoid(0) = 0.5, sigmoid(ln 3) = 0.75, sigmoid(-ln 3) = 0.25 (all exact in BF16).
    logit = torch.tensor([0.0, math.log(3), -math.log(3)])
    # 0.5*1 + 0.75*3 + 0.25*5 = 4.0; 0.5*2 + 0.75*4 + 0.25*6 = 5.5
    for round_ in (False, True):
        torch.testing.assert_close(wide_read(STREAMS, logit, round_), torch.tensor([[4.0, 5.5]]))


def test_read_rounds_factor_and_mix_to_bf16():
    # sigmoid(1) = 0.731058...; BF16 0.73046875. 0.73046875 * 3 = 2.19140625 -> BF16 2.1875.
    logit = torch.tensor([-100.0, 1.0, -100.0])
    out = wide_read(STREAMS[:, :, :1], logit, round_=True)
    assert out.item() == 2.1875


def test_write_hand_example():
    # write = 2 * sigmoid(0) = 1; retention = 1 - 0.1 * sigmoid(-0) = 0.95.
    zeros = torch.zeros(3)
    update = torch.tensor([[10.0, 20.0]])
    out = wide_write(STREAMS, update, zeros, zeros, 0.1, round_streams=False)
    expected = torch.tensor([[[10.95, 21.9], [12.85, 23.8], [14.75, 25.7]]])
    torch.testing.assert_close(out, expected)
    # BF16 streams: 10.95 -> 10.9375 (step 1/16), 21.9 -> 21.875 (step 1/8).
    out = wide_write(STREAMS, update, zeros, zeros, 0.1, round_streams=True)
    assert out[0, 0].tolist() == [10.9375, 21.875]


def test_write_per_stream_gates():
    # write_logit +inf-ish -> write 2; retention_logit very negative -> sigmoid(-r) = 1 -> retention 0.9.
    write_logit = torch.tensor([30.0, -30.0, 0.0])
    retention_logit = torch.tensor([-30.0, 30.0, 0.0])
    out = wide_write(STREAMS, torch.tensor([[1.0, 1.0]]), write_logit, retention_logit, 0.1, False)
    expected = torch.tensor([[[0.9 * 1 + 2, 0.9 * 2 + 2], [3.0, 4.0], [0.95 * 5 + 1, 0.95 * 6 + 1]]])
    torch.testing.assert_close(out, expected)


def test_rms_norm():
    out = rms_norm(torch.tensor([[3.0, 4.0]]), torch.tensor([1.0, 2.0]), 0.0)
    # rms = sqrt(12.5)
    torch.testing.assert_close(out, torch.tensor([[3.0, 8.0]]) / math.sqrt(12.5))


def test_router_bias_picks_but_does_not_weigh():
    # Scores 0.5, 0.75, 0.25; a bias of +1 on expert 2 selects it, but its weight uses its score.
    logits = torch.tensor([[0.0, math.log(3), -math.log(3)]])
    w, ids = sigmoid_route(logits, torch.tensor([0.0, 0.0, 1.0]), topk=2, scale=3.16)
    assert ids.tolist() == [[2, 1]]
    torch.testing.assert_close(w, torch.tensor([[0.25, 0.75]]) * 3.16)
