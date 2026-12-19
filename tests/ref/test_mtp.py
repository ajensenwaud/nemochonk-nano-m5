"""The MTP head on a tiny random checkpoint: shapes, cache growth and rollback, determinism."""
import json

import pytest
import torch
from safetensors.torch import save_file

from tools.ref.config import Config
from tools.ref.model import Model, Precision
from tools.ref.mtp import CHAIN_NORMED, CHAIN_PRENORM, MtpHead
from tools.ref.weights import Weights

from test_model_smoke import DIM, EXPERTS, EXP_HIDDEN, HEAD_DIM, HEADS, IDS, IDX_D, IDX_H, IDX_TOPK, LATENT, VOCAB, _params, _tensors


def _mtp_tensors() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(1)

    def rnd(*shape, scale=0.1, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g) * scale).to(dtype)

    t: dict[str, torch.Tensor] = {}

    def linear(name, out, inn, fp8=False):
        t[name + ".weight"] = rnd(out, inn, scale=inn**-0.5)
        if fp8:
            amax = t[name + ".weight"].float().view(out, inn // 32, 32).abs().amax(-1)
            t[name + ".qscale_weight"] = torch.exp2(torch.ceil(torch.log2(amax / 448)))

    p = "mtp_layers.0"
    linear("mtp_linear", DIM, 2 * DIM, fp8=True)
    for n in ("mtp_norm", "mtp_norm_e", "mtp_norm_h", f"{p}.attention_norm", f"{p}.ffn_norm", f"{p}.shortcut_moe_pre_norm"):
        t[n + ".weight"] = rnd(DIM) + 1
    a = p + ".attention"
    linear(a + ".wq", HEADS * HEAD_DIM, DIM, fp8=True)
    linear(a + ".wk", HEAD_DIM, DIM, fp8=True)
    linear(a + ".wv", HEAD_DIM, DIM, fp8=True)
    linear(a + ".wo", DIM, HEADS * HEAD_DIM, fp8=True)
    ix = a + ".indexer"
    linear(ix + ".wq_b", IDX_H * IDX_D, DIM, fp8=True)
    linear(ix + ".wk", IDX_D, DIM)
    linear(ix + ".weights_proj", IDX_H, DIM)
    for n, d in (("q_input_norm", DIM), ("k_norm", IDX_D)):
        t[f"{ix}.{n}.weight"] = rnd(d) + 1
        t[f"{ix}.{n}.bias"] = rnd(d)
    t[p + ".routed_expert_norm.weight"] = rnd(LATENT) + 1
    t[p + ".router_biases"] = rnd(EXPERTS, scale=0.1, dtype=torch.float32)
    linear(p + ".gate", EXPERTS, DIM)
    linear(p + ".routed_expert_down_proj", LATENT, DIM)
    linear(p + ".routed_expert_up_proj", DIM, LATENT)
    linear(p + ".shared_experts.w1", EXP_HIDDEN, DIM, fp8=True)
    linear(p + ".shared_experts.w2", DIM, EXP_HIDDEN, fp8=True)
    for e in range(EXPERTS):
        for w, (o, i_) in (("w1", (EXP_HIDDEN, LATENT)), ("w2", (LATENT, EXP_HIDDEN))):
            t[f"{p}.experts.{e}.{w}.weight"] = torch.randint(0, 256, (o, i_ // 2), dtype=torch.uint8, generator=g)
            t[f"{p}.experts.{e}.{w}.weight_scale"] = torch.randint(118, 122, (o, i_ // 32), dtype=torch.uint8, generator=g)
    return t


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    d = tmp_path_factory.mktemp("ckpt_mtp")
    params = _params()
    dsa = {k: params["dsa"][k] for k in ("topk", "n_heads", "head_dim", "norm_eps")}
    params["mtp"] = {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "dspark": None, "is_moe": True,
                     "shortcut_moe": True, "dsa": {**dsa, "sharing": None, "fp8_indexer": True, "fp8_kv_cache": False}}
    (d / "params.json").write_text(json.dumps(params))
    tensors = {k: v.contiguous() for k, v in {**_tensors(), **_mtp_tensors()}.items()}
    save_file(tensors, str(d / "consolidated-00001-of-00001.safetensors"))
    index = {"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}
    (d / "consolidated.safetensors.index.json").write_text(json.dumps(index))
    return d


def _setup(snapshot, precision="fp32"):
    w = Weights(snapshot, fp8_weights=precision == "vllm")
    m = Model(Config.load(snapshot / "params.json"), w, Precision(precision))
    logits = m.forward(IDS)
    return m, MtpHead(m), m.hidden.clone(), int(logits[-1].argmax())


def test_shapes_and_cache_growth(snapshot):
    m, head, hidden, nxt = _setup(snapshot)
    P = len(IDS)
    assert head.depth == 3 and not head.fp8_kv
    out = head.absorb(hidden[:-1], IDS[1:])  # rows (y_t, x_t+1) for t < P-1
    for t in (out.x0, out.attn, out.moe, out.s, out.h):
        assert t.shape == (P - 1, DIM)
    assert out.logits.shape == (P - 1, VOCAB)
    assert head.rows == P - 1 and len(head.cache.idx_k[-1]) == P - 1
    drafts, steps = head.draft(hidden[-1], nxt)
    assert len(drafts) == 3 and len(steps) == 3 and all(0 <= d < VOCAB for d in drafts)
    assert all(s.logits.shape == (1, VOCAB) for s in steps)
    assert head.rows == P  # chain rows rolled back
    assert sum(k.shape[0] for k in head.cache.v) == P


def test_draft_equals_absorb_then_manual_chain(snapshot):
    """Rollback leaves exactly the absorbed rows; draft() equals absorb + steps on a fresh head."""
    for chain in (CHAIN_NORMED, CHAIN_PRENORM):
        m, head, hidden, nxt = _setup(snapshot)
        head.absorb(hidden[:-1], IDS[1:])
        drafts, steps = head.draft(hidden[-1], nxt, chain=chain)
        after = [torch.cat(getattr(head.cache, n)).clone() for n in ("k", "v", "idx_k")]

        ref = MtpHead(m)
        ref.absorb(hidden[:-1], IDS[1:])
        o = ref.absorb(hidden[-1:], [nxt])
        kept = [torch.cat(getattr(ref.cache, n)).clone() for n in ("k", "v", "idx_k")]
        manual = [int(o.logits[-1].argmax())]
        for _ in range(2):
            o = ref.step(o.next_hidden(chain), [manual[-1]])
            manual.append(int(o.logits[-1].argmax()))
        assert drafts == manual
        torch.testing.assert_close(steps[-1].logits, o.logits, atol=0, rtol=0)
        for x, y in zip(after, kept):
            torch.testing.assert_close(x, y, atol=0, rtol=0)


def test_chunked_absorb_matches_row_by_row(snapshot):
    m, head, hidden, nxt = _setup(snapshot)
    toks = IDS[1:] + [nxt]
    whole = head.absorb(hidden, toks).logits  # 9 rows > indexer top-k of 4
    rows = MtpHead(m)
    single = torch.cat([rows.absorb(hidden[t : t + 1], toks[t : t + 1]).logits for t in range(len(toks))])
    torch.testing.assert_close(whole, single, atol=2e-4, rtol=2e-4)


def test_chain_modes_share_step1_and_split_after(snapshot):
    m, head, hidden, nxt = _setup(snapshot)
    head.absorb(hidden[:-1], IDS[1:])
    _, a = head.draft(hidden[-1], nxt, chain=CHAIN_NORMED)
    head2 = MtpHead(m)
    head2.absorb(hidden[:-1], IDS[1:])
    _, b = head2.draft(hidden[-1], nxt, chain=CHAIN_PRENORM)
    torch.testing.assert_close(a[0].logits, b[0].logits, atol=0, rtol=0)
    torch.testing.assert_close(a[1].h_in, a[0].h, atol=0, rtol=0)
    torch.testing.assert_close(b[1].h_in, b[0].s, atol=0, rtol=0)
    assert not torch.equal(a[1].x0, b[1].x0)


@pytest.mark.parametrize("precision", ["fp32", "bf16", "vllm"])
def test_deterministic(snapshot, precision):
    runs = []
    for _ in range(2):
        m, head, hidden, nxt = _setup(snapshot, precision)
        head.absorb(hidden[:-1], IDS[1:])
        drafts, steps = head.draft(hidden[-1], nxt)
        assert all(torch.isfinite(s.logits).all() for s in steps)
        runs.append((drafts, torch.cat([s.logits for s in steps])))
    assert runs[0][0] == runs[1][0]
    torch.testing.assert_close(runs[0][1], runs[1][1], atol=0, rtol=0)


def test_vllm_mode_keeps_bf16_kv(snapshot):
    """mtp.dsa.fp8_kv_cache is false: the head's K/V go to the cache unrounded, the indexer stays FP8."""
    m, head, hidden, nxt = _setup(snapshot, "vllm")
    m.taps = {}
    head.absorb(hidden[:-1], IDS[1:])
    torch.testing.assert_close(m.taps["mtp.k_cache"], m.taps["mtp.k"], atol=0, rtol=0)
    assert "mtp.idx.ki_fp8_dequant" in m.taps
    assert IDX_TOPK < len(IDS) - 1
