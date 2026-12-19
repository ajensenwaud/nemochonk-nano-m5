"""The whole forward on a tiny random checkpoint with the real tensor names.

Checks that chunked prefill and token-by-token decoding agree, which exercises the
GDP conv/recurrent state, the MQA KV cache and the indexer's top-k past its limit.
"""
import json

import pytest
import torch
from safetensors.torch import save_file

from tools.ref.config import Config
from tools.ref.model import Model, Precision
from tools.ref.weights import Weights

PATTERN = "M-M*EME*-ME"
SHARING = ",".join("full" if c == "*" else "off" for c in PATTERN)
DIM, VOCAB, HEADS, HEAD_DIM = 64, 100, 2, 128
GDP_H, QK, V, N = 2, 32, 16, 3
IDX_H, IDX_D, IDX_TOPK = 2, 32, 4
HIDDEN, EXPERTS, TOPK, EXP_HIDDEN, LATENT = 96, 8, 2, 64, 32


def _params() -> dict:
    return {
        "dim": DIM, "n_layers": len(PATTERN), "head_dim": HEAD_DIM, "hidden_dim": HIDDEN,
        "n_heads": HEADS, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": VOCAB, "nope": "nope",
        "dsa": {"topk": IDX_TOPK, "n_heads": IDX_H, "head_dim": IDX_D, "norm_eps": 1e-6, "sharing": SHARING},
        "moe": {"num_experts": EXPERTS, "num_experts_per_tok": TOPK, "routed_scale": 3.16,
                "expert_hidden_dim": EXP_HIDDEN, "expert_latent_dim": LATENT,
                "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
        "hybrid_layer_pattern": PATTERN, "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {"n_qk_heads": GDP_H, "n_v_heads": GDP_H, "qk_head_dim": QK, "v_head_dim": V,
                "conv_kernel_size": 4, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": N},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    }


def _tensors() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)

    def rnd(*shape, scale=0.1, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g) * scale).to(dtype)

    def linear(t, name, out, inn, fp8=False):
        t[name + ".weight"] = rnd(out, inn, scale=inn**-0.5)
        if fp8:
            amax = t[name + ".weight"].float().view(out, inn // 32, 32).abs().amax(-1)
            t[name + ".qscale_weight"] = torch.exp2(torch.ceil(torch.log2(amax / 448)))

    def conn(t, p):
        for k in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            t[f"{p}.{k}"] = rnd(3, scale=1.0)

    t = {"tok_embeddings.weight": rnd(VOCAB, DIM, scale=1.0), "norm.weight": rnd(DIM, scale=0.1) + 1,
         "output.weight": rnd(VOCAB, DIM, scale=DIM**-0.5), "wide_residual_readout.read_logit": rnd(3, scale=1.0)}
    for i, ch in enumerate(PATTERN):
        p = f"layers.{i}"
        if ch in "M*":
            conn(t, p + ".attention_connection")
            t[p + ".attention_norm.weight"] = rnd(DIM) + 1
        if ch == "M":
            a = p + ".attention"
            linear(t, a + ".wq", GDP_H * QK, DIM)
            linear(t, a + ".wk", GDP_H * N * QK, DIM)
            linear(t, a + ".wv", GDP_H * N * V, DIM)
            linear(t, a + ".wo_gate", GDP_H * V, DIM)
            linear(t, a + ".w_decay", GDP_H, DIM)
            linear(t, a + ".w_beta", GDP_H * N, DIM)
            linear(t, a + ".wo", DIM, GDP_H * V)
            for m, d in (("q", GDP_H * QK), ("k", GDP_H * N * QK), ("v", GDP_H * N * V)):
                t[f"{a}.{m}_conv1d.weight"] = rnd(d, 4, scale=0.5)
            t[a + ".decay.A_log"] = rnd(GDP_H, scale=0.5)
            t[a + ".decay.dt_bias"] = rnd(GDP_H, scale=0.5)
            t[a + ".o_norm.weight"] = rnd(GDP_H * V) + 1
        elif ch == "*":
            a = p + ".attention"
            linear(t, a + ".wq", HEADS * HEAD_DIM, DIM, fp8=True)
            linear(t, a + ".wk", HEAD_DIM, DIM, fp8=True)
            linear(t, a + ".wv", HEAD_DIM, DIM, fp8=True)
            linear(t, a + ".wo", DIM, HEADS * HEAD_DIM, fp8=True)
            ix = a + ".indexer"
            linear(t, ix + ".wq_b", IDX_H * IDX_D, DIM, fp8=True)
            linear(t, ix + ".wk", IDX_D, DIM)
            linear(t, ix + ".weights_proj", IDX_H, DIM)
            for n, d in (("q_input_norm", DIM), ("k_norm", IDX_D)):
                t[f"{ix}.{n}.weight"] = rnd(d) + 1
                t[f"{ix}.{n}.bias"] = rnd(d)
        else:
            # As in the release: dense FFNs sit under their own index, MoE weights under the mixer's.
            p = p if ch == "-" else f"layers.{i - 1}"
            conn(t, p + ".ffn_connection")
            t[p + ".ffn_norm.weight"] = rnd(DIM) + 1
            if ch == "-":
                linear(t, p + ".ffn.ffn.w1", HIDDEN, DIM, fp8=True)
                linear(t, p + ".ffn.ffn.w2", DIM, HIDDEN, fp8=True)
            else:
                t[p + ".shortcut_moe_reader.read_logit"] = rnd(3, scale=1.0)
                t[p + ".shortcut_moe_pre_norm.weight"] = rnd(DIM) + 1
                t[p + ".routed_expert_norm.weight"] = rnd(LATENT) + 1
                t[p + ".router_biases"] = rnd(EXPERTS, scale=0.1, dtype=torch.float32)
                linear(t, p + ".gate", EXPERTS, DIM)
                linear(t, p + ".routed_expert_down_proj", LATENT, DIM)
                linear(t, p + ".routed_expert_up_proj", DIM, LATENT)
                linear(t, p + ".shared_experts.w1", EXP_HIDDEN, DIM, fp8=True)
                linear(t, p + ".shared_experts.w2", DIM, EXP_HIDDEN, fp8=True)
                for e in range(EXPERTS):
                    for w, (o, i_) in (("w1", (EXP_HIDDEN, LATENT)), ("w2", (LATENT, EXP_HIDDEN))):
                        t[f"{p}.experts.{e}.{w}.weight"] = torch.randint(0, 256, (o, i_ // 2), dtype=torch.uint8, generator=g)
                        t[f"{p}.experts.{e}.{w}.weight_scale"] = torch.randint(118, 122, (o, i_ // 32), dtype=torch.uint8, generator=g)
    return t


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    d = tmp_path_factory.mktemp("ckpt")
    (d / "params.json").write_text(json.dumps(_params()))
    tensors = {k: v.contiguous() for k, v in _tensors().items()}
    save_file(tensors, str(d / "consolidated-00001-of-00001.safetensors"))
    index = {"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}
    (d / "consolidated.safetensors.index.json").write_text(json.dumps(index))
    return d


def _model(snapshot, precision: str) -> Model:
    w = Weights(snapshot, fp8_weights=precision == "vllm")
    return Model(Config.load(snapshot / "params.json"), w, Precision(precision))


IDS = [3, 17, 42, 9, 77, 5, 61, 12, 30]  # 9 tokens > indexer top-k of 4


def test_config_blocks(snapshot):
    blocks = Config.load(snapshot / "params.json").blocks
    assert [(b.mixer, b.ffn) for b in blocks] == [
        ("gdp", "dense"), ("gdp", "none"), ("mqa", "moe"), ("gdp", "moe"), ("mqa", "dense"), ("gdp", "moe")
    ]
    assert [b.has_indexer for b in blocks] == [False, False, True, False, True, False]


@pytest.mark.parametrize("chunks", [[9], [4, 5], [2, 3, 4]])
def test_chunked_prefill_matches_token_by_token(snapshot, chunks):
    ref = _model(snapshot, "fp32")
    steps = torch.cat([ref.forward([t]) for t in IDS])
    m = _model(snapshot, "fp32")
    out, s = [], 0
    for n in chunks:
        out.append(m.forward(IDS[s : s + n]))
        s += n
    torch.testing.assert_close(torch.cat(out), steps, atol=2e-4, rtol=2e-4)


def test_indexer_limits_keys(snapshot):
    m = _model(snapshot, "fp32")
    seen = []
    orig = m.indexer

    def spy(*args):
        mask = orig(*args)
        seen.append(mask.sum(-1))
        return mask

    m.indexer = spy
    m.forward(IDS)
    for counts in seen:
        assert counts.max() == IDX_TOPK
        assert counts[:IDX_TOPK].tolist() == list(range(1, IDX_TOPK + 1))


# Relative logit error at the first token. A random, untrained net has no tolerance to
# rounding: FP8 alone is ~2.7% a tensor, and it compounds over the layers.
@pytest.mark.parametrize("precision,limit", [("bf16", 0.05), ("vllm", 0.3)])
def test_rounded_modes_run_and_stay_close(snapshot, precision, limit):
    exact = _model(snapshot, "fp32").forward(IDS[:1])
    out = _model(snapshot, precision).forward(IDS[:1])
    assert torch.isfinite(out).all()
    assert (out - exact).norm() < limit * exact.norm()


def test_taps_cover_fixture_keys(snapshot):
    from tools.ref.fixtures import fp8_grid

    m = _model(snapshot, "vllm")
    m.taps = {}
    m.forward(IDS)
    for key in ("L0.q", "L0.conv_state", "L0.state", "L0.u", "L3.idx.scores", "L3.idx.w_eff", "L3.attn_scores",
                "L4.router_logits", "L4.topk_ids", "L4.routed_out", "L4.shared.out", "L4.update",
                "L4.shortcut_read.normed", "L1.streams_out", "final.readout.normed", "final.logits"):
        assert key in m.taps, key
    assert any(k.startswith("L4.expert") and k.endswith(".tok0.y") for k in m.taps)
    torch.testing.assert_close(m.taps["L0.x"], m.taps["L0.read.normed"])
    grid = fp8_grid(Weights(snapshot, fp8_weights=False))
    assert grid["linears"] == 20 and grid["elements"] > 0
