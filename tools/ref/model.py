"""Plain PyTorch forward of NemoChonk-Nano text decoding (vLLM `mistral_large5` semantics).

Tensors are float32 throughout. Where vLLM stores BF16 or FP8, values are rounded
through that type (see quant.py), so the arithmetic is fp32 on the served numbers.
docs/MODEL_SPEC.md lists every op with its source line.
"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .config import Block, Config
from .quant import bf16, fp8_groups, fp8_groups_dequant, mxfp8_act
from .weights import Weights

INDEXER_AMAX_FLOOR = 1e-10


@dataclass(frozen=True)
class Precision:
    """vllm: serve-time BF16 + FP8 emulation. bf16: no FP8. fp32: no rounding at all."""

    name: str = "vllm"
    fp32_residual: bool = False

    @property
    def round(self) -> bool:
        return self.name != "fp32"

    @property
    def fp8(self) -> bool:
        return self.name == "vllm"


# ---- Pure pieces (unit-tested on synthetic data) ----


def wide_read(streams: torch.Tensor, read_logit: torch.Tensor, round_: bool, bf16_streams: bool | None = None) -> torch.Tensor:
    """Mix the streams [T, S, D] with sigmoid(read_logit) [S] into [T, D].

    vLLM rounds each factor to the stream dtype, sums in fp32, then rounds the mix
    to BF16 before its RMSNorm.
    """
    factor = torch.sigmoid(read_logit.float())
    if round_ if bf16_streams is None else bf16_streams:
        factor = bf16(factor)
    mix = torch.einsum("s,tsd->td", factor, streams)
    return bf16(mix) if round_ else mix


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    round_streams: bool,
) -> torch.Tensor:
    """streams * retention + update * write, per stream.

    write = 2 sigmoid(write_logit); retention = 1 - max_forget * sigmoid(-retention_logit).
    """
    write = 2.0 * torch.sigmoid(write_logit.float())
    retention = 1.0 - max_forget * torch.sigmoid(-retention_logit.float())
    out = streams * retention[None, :, None] + update[:, None, :] * write[None, :, None]
    return bf16(out) if round_streams else out


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


def layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def gated_rms_norm(x: torch.Tensor, gate: torch.Tensor, w: torch.Tensor, group: int, eps: float) -> torch.Tensor:
    """RMSNormGated, norm_before_gate=False: rms-normalise x * silu(gate) per group of `group`."""
    y = (x * F.silu(gate)).unflatten(-1, (-1, group))
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    return y.flatten(-2) * w


def clamped_relu2(x: torch.Tensor, scale: float) -> torch.Tensor:
    """relu(scale * tanh(x / scale))^2."""
    return torch.relu(scale * torch.tanh(x / scale)).square()


def l2norm(x: torch.Tensor) -> torch.Tensor:
    """As FLA's in-kernel q/k norm: x / sqrt(sum(x^2) + 1e-6)."""
    return x / torch.sqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def gdp_step(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """One token of Gated DeltaProduct, updating `state` [H, V, K] in place.

    q [H, K]; k [H, n, K]; v [H, n, V]; g [H] log decay; beta [H, n] in (0, 1).
    Decay once, then n delta-rule (Householder) updates, then read with q / sqrt(K).
    """
    state.mul_(torch.exp(g)[:, None, None])
    for j in range(k.shape[1]):
        kj = l2norm(k[:, j])
        residual = v[:, j] - torch.einsum("hvk,hk->hv", state, kj)
        state.add_((beta[:, j, None] * residual)[:, :, None] * kj[:, None, :])
    qn = l2norm(q) * q.shape[-1] ** -0.5
    return torch.einsum("hvk,hk->hv", state, qn)


def causal_conv_silu(x: torch.Tensor, conv_state: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv + SiLU over x [T, C]; conv_state [K-1, C] holds the previous inputs.

    w [C, K]: w[:, -1] weights the current token. Returns (out [T, C], new state).
    """
    width = w.shape[1]
    seq = torch.cat([conv_state, x], dim=0)
    windows = seq.unfold(0, width, 1)  # [T, C, K]
    out = F.silu((windows * w[None]).sum(-1))
    return out, seq[-(width - 1) :]


def sigmoid_route(logits: torch.Tensor, bias: torch.Tensor, topk: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick top-k by sigmoid score + bias; weights are the picked scores, renormalised, times scale."""
    scores = torch.sigmoid(logits)
    ids = torch.topk(scores + bias, topk, dim=-1).indices
    w = scores.gather(1, ids)
    return w / w.sum(-1, keepdim=True) * scale, ids


# ---- Model ----


@dataclass
class BlockCache:
    conv: torch.Tensor | None = None  # GDP: last K-1 conv inputs [K-1, C]
    ssm: torch.Tensor | None = None  # GDP: recurrent state [H, V, K]
    k: list[torch.Tensor] = field(default_factory=list)  # MQA: keys [1, 256] per chunk
    v: list[torch.Tensor] = field(default_factory=list)
    idx_k: list[torch.Tensor] = field(default_factory=list)  # indexer keys [1, 128]


class Model:
    def __init__(self, cfg: Config, weights: Weights, prec: Precision):
        self.cfg, self.w, self.prec = cfg, weights, prec
        self.cache: list[BlockCache] = []
        self.pos = 0
        # Set to a dict to record intermediates by name (tools/ref/fixtures.py).
        self.taps: dict[str, torch.Tensor] | None = None
        # Final normed hidden [T, dim] of the last forward: what feeds `output` and the MTP head.
        self.hidden: torch.Tensor | None = None
        self.reset()

    def tap(self, key: str, x: torch.Tensor) -> None:
        if self.taps is not None and key:
            self.taps[key] = x.detach().clone().contiguous()

    def reset(self) -> None:
        c = self.cfg
        conv_dim = c.gdp_heads * (c.gdp_qk_dim * (1 + c.householder) + c.gdp_v_dim * c.householder)
        self.cache = []
        for b in c.blocks:
            bc = BlockCache()
            if b.mixer == "gdp":
                bc.conv = torch.zeros(c.gdp_conv - 1, conv_dim)
                bc.ssm = torch.zeros(c.gdp_heads, c.gdp_v_dim, c.gdp_qk_dim)
            self.cache.append(bc)
        self.pos = 0

    # -- helpers --

    def act(self, x: torch.Tensor) -> torch.Tensor:
        """Round an activation to BF16 where vLLM stores one."""
        return bf16(x) if self.prec.round else x

    def lin(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        """y = x W^T with BF16 output. MXFP8 linears also round x to MXFP8 first."""
        w = self.w.linear(prefix)
        if self.prec.fp8 and self.w.is_mxfp8(prefix):
            x = mxfp8_act(x)
        return self.act(x @ w.T)

    def norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return self.act(rms_norm(x, self.w.f32(name), self.cfg.eps))

    @property
    def bf16_streams(self) -> bool:
        return self.prec.round and not self.prec.fp32_residual

    def read(self, streams: torch.Tensor, logit: str, norm: str, key: str = "") -> torch.Tensor:
        mix = wide_read(streams, self.w.f32(logit), self.prec.round, self.bf16_streams)
        out = self.norm(mix, norm)
        if key:
            self.tap(key + ".mix", mix)
            self.tap(key + ".normed", out)
        return out

    def write(self, streams: torch.Tensor, update: torch.Tensor, conn: str) -> torch.Tensor:
        return wide_write(
            streams,
            update,
            self.w.f32(conn + ".writer.write_logit"),
            self.w.f32(conn + ".writer.discount.retention_logit"),
            self.cfg.max_forget,
            self.bf16_streams,
        )

    def ffn_layer(self, b: Block) -> int | None:
        """Checkpoint index of a block's FFN weights.

        Dense FFNs live under their own sublayer (`layers.1.ffn.ffn.*`); the MoE
        weights live under the mixer's sublayer (`layers.5.experts.*` for pattern `*E`
        at 5-6), and the `E` sublayer index has no tensors.
        """
        if b.ffn_idx is None:
            return None
        return b.ffn_idx if self.w.has(f"layers.{b.ffn_idx}.ffn_norm.weight") else b.mixer_idx

    # -- forward --

    @torch.inference_mode()
    def forward(self, ids: list[int], rows: torch.Tensor | None = None) -> torch.Tensor:
        """Run a chunk of tokens after the cached ones. Returns fp32 logits [T, vocab].

        rows [T, dim]: the input rows in place of the token embeddings (image rows at [IMG] tokens).
        """
        c = self.cfg
        h = self.act(self.w.embed_rows(ids) if rows is None else rows)
        streams = h[:, None, :].repeat(1, c.streams, 1)
        for b, bc in zip(c.blocks, self.cache):
            streams = self.block(b, bc, streams)
        self.tap("final.streams", streams)
        x = self.read(streams, "wide_residual_readout.read_logit", "norm.weight", "final.readout")
        self.hidden = x
        self.pos += len(ids)
        # vLLM's fp32 head: BF16 hidden x BF16 weight, fp32 accumulate and output.
        logits = x @ self.w.linear("output").T
        self.tap("final.logits", logits)
        return logits

    def block(self, b: Block, bc: BlockCache, streams: torch.Tensor) -> torch.Tensor:
        i, j = b.mixer_idx, b.ffn_idx
        f = self.ffn_layer(b)
        self.tap(f"L{i}.streams_in", streams)
        x = self.read(streams, f"layers.{i}.attention_connection.reader.read_logit", f"layers.{i}.attention_norm.weight", f"L{i}.read")
        if b.ffn == "moe":
            # The routed path reads the streams before the mixer writes (shortcut MoE).
            xs = self.read(streams, f"layers.{f}.shortcut_moe_reader.read_logit", f"layers.{f}.shortcut_moe_pre_norm.weight", f"L{j}.shortcut_read")
        mixed = self.gdp(i, bc, x) if b.mixer == "gdp" else self.mqa(f"layers.{i}", f"L{i}", bc, x, b.has_indexer)
        streams = self.write(streams, mixed, f"layers.{i}.attention_connection")
        self.tap(f"L{i}.streams_out", streams)
        if b.ffn == "none":
            return streams
        xf = self.read(streams, f"layers.{f}.ffn_connection.reader.read_logit", f"layers.{f}.ffn_norm.weight", f"L{j}.read")
        if b.ffn == "dense":
            update = self.ffn(xf, f"layers.{f}.ffn.ffn", f"L{j}")
        else:
            # Routed and shared outputs are BF16; vLLM adds them in fp32 inside the write.
            update = self.routed(f"layers.{f}", xs, f"L{j}") + self.ffn(xf, f"layers.{f}.shared_experts", f"L{j}.shared")
        self.tap(f"L{j}.update", update)
        streams = self.write(streams, update, f"layers.{f}.ffn_connection")
        self.tap(f"L{j}.streams_out", streams)
        return streams

    def ffn(self, x: torch.Tensor, p: str, key: str) -> torch.Tensor:
        """Non-gated clamped squared-ReLU MLP (dense FFN and shared expert)."""
        h = self.lin(x, p + ".w1")
        a = self.act(clamped_relu2(h, self.cfg.clamp))
        out = self.lin(a, p + ".w2")
        for name, t in (("h", h), ("a", a), ("out", out)):
            self.tap(f"{key}.{name}", t)
        return out

    def routed(self, p: str, xs: torch.Tensor, key: str) -> torch.Tensor:
        """Latent routed experts: down 3072->768, top-10 of 512 MXFP4 experts, RMSNorm, up 768->3072.

        p is the weight prefix: `layers.5` in the trunk, `mtp_layers.0` in the MTP head.
        """
        c = self.cfg
        group, layer = p.rsplit(".", 1)
        logits = xs @ self.w.f32(p + ".gate.weight").T  # fp32 router
        weights, ids = sigmoid_route(logits, self.w.f32(p + ".router_biases"), c.topk, c.routed_scale)
        r = self.lin(xs, p + ".routed_expert_down_proj")
        r_in = mxfp8_act(r) if self.prec.fp8 else r  # w4a8: MXFP8 activations into GEMM1
        acc = torch.zeros_like(r)
        for e in ids.unique().tolist():
            rows, slot = (ids == e).nonzero(as_tuple=True)
            w1, w2 = self.w.expert(int(layer), e, group)
            h = r_in[rows] @ w1.T
            a = clamped_relu2(h, c.clamp)
            a = mxfp8_act(a) if self.prec.fp8 else self.act(a)  # GEMM2 input
            y = a @ w2.T
            acc.index_add_(0, rows, weights[rows, slot, None] * y)
            if 0 in rows.tolist():
                row = rows.tolist().index(0)
                for name, t in (("h", h), ("a", a), ("y", y)):
                    self.tap(f"{key}.expert{e}.tok0.{name}", t[row])
        routed = self.act(acc)
        normed = self.norm(routed, p + ".routed_expert_norm.weight")
        out = self.lin(normed, p + ".routed_expert_up_proj")
        for name, t in (("router_logits", logits), ("topk_ids", ids), ("topk_weights", weights), ("r", r), ("r_in", r_in),
                        ("routed_sum_f32", acc), ("routed_sum", routed), ("routed_normed", normed), ("routed_out", out)):
            self.tap(f"{key}.{name}", t)
        return out

    def gdp(self, i: int, bc: BlockCache, x: torch.Tensor) -> torch.Tensor:
        """Gated DeltaProduct mixer, token by token over the chunk."""
        c, p, key = self.cfg, f"layers.{i}.attention", f"L{i}"
        T, H, n = x.shape[0], c.gdp_heads, c.householder
        q, k, v = self.lin(x, p + ".wq"), self.lin(x, p + ".wk"), self.lin(x, p + ".wv")
        gate = self.lin(x, p + ".wo_gate")
        decay, beta = self.lin(x, p + ".w_decay"), self.lin(x, p + ".w_beta")
        for name, t in (("x", x), ("q", q), ("k", k), ("v", v), ("gate", gate), ("decay", decay), ("beta", beta)):
            self.tap(f"{key}.{name}", t)
        conv_w = torch.cat([self.w.f32(f"{p}.{m}_conv1d.weight") for m in "qkv"])
        mixed, bc.conv = causal_conv_silu(torch.cat([q, k, v], -1), bc.conv, conv_w)
        mixed = self.act(mixed)
        self.tap(f"{key}.conv_out", mixed)
        self.tap(f"{key}.conv_state", bc.conv)
        q, k, v = mixed.split([q.shape[1], k.shape[1], v.shape[1]], -1)
        q = q.view(T, H, c.gdp_qk_dim)
        k = k.view(T, H, n, c.gdp_qk_dim)
        v = v.view(T, H, n, c.gdp_v_dim)
        a_log, dt_bias = self.w.f32(p + ".decay.A_log"), self.w.f32(p + ".decay.dt_bias")
        g = -torch.exp(a_log) * F.softplus(decay + dt_bias)
        if c.decay_lower_bound is not None:
            g = g.clamp_min(c.decay_lower_bound)
        b = torch.sigmoid(beta).view(T, H, n)
        o_f32 = torch.stack([gdp_step(bc.ssm, q[t], k[t], v[t], g[t], b[t]) for t in range(T)])
        o = self.act(o_f32.flatten(1))
        y = self.act(gated_rms_norm(o, gate, self.w.f32(p + ".o_norm.weight"), c.gdp_v_dim, c.eps))
        u = self.lin(y, p + ".wo")
        for name, t in (("g", g), ("b", b), ("o_f32", o_f32), ("o", o), ("y", y), ("u", u), ("state", bc.ssm)):
            self.tap(f"{key}.{name}", t)
        return u

    def mqa(self, base: str, key: str, bc: BlockCache, x: torch.Tensor, has_indexer: bool, fp8_kv: bool = True) -> torch.Tensor:
        """NoPE MQA (16 q heads, 1 kv head, dim 256) over the indexer's top-k keys.

        base is the weight prefix (`layers.5`, `mtp_layers.0`); key prefixes the taps.
        fp8_kv: FP8 KV cache under --precision vllm (the trunk); the MTP head's cache is BF16.
        """
        c, p = self.cfg, base + ".attention"
        T = x.shape[0]
        q = self.lin(x, p + ".wq").view(T, c.heads, c.head_dim)
        k, v = self.lin(x, p + ".wk"), self.lin(x, p + ".wv")
        for name, t in (("x", x), ("q", q), ("k", k), ("v", v)):
            self.tap(f"{key}.{name}", t)
        if self.prec.fp8 and fp8_kv:
            # fp8_ds_mla cache: E4M3 with one power-of-two scale per 128 values.
            k, v = fp8_groups_dequant(k, 128), fp8_groups_dequant(v, 128)
        bc.k.append(k)
        bc.v.append(v)
        keys, vals = torch.cat(bc.k), torch.cat(bc.v)
        n = keys.shape[0]
        qpos = torch.arange(n - T, n)
        allowed = torch.arange(n)[None, :] <= qpos[:, None]  # [T, N]
        if has_indexer:
            allowed &= self.indexer(p + ".indexer", key + ".idx", bc, x, allowed)
        scores = torch.einsum("thd,nd->thn", q, keys) * c.head_dim**-0.5
        scores = scores.masked_fill(~allowed[:, None, :], float("-inf"))
        o = self.act(torch.einsum("thn,nd->thd", torch.softmax(scores, -1), vals).flatten(1))
        u = self.lin(o, p + ".wo")
        for name, t in (("k_cache", keys), ("v_cache", vals), ("attn_mask", allowed), ("attn_scores", scores), ("o", o), ("u", u)):
            self.tap(f"{key}.{name}", t)
        return u

    def indexer(self, p: str, key: str, bc: BlockCache, x: torch.Tensor, causal: torch.Tensor) -> torch.Tensor:
        """Lightning indexer: mask [T, N] of the top-k keys by sum_h w_h relu(q_h . k)."""
        c = self.cfg
        T = x.shape[0]
        q_in = self.act(layer_norm(x, self.w.f32(p + ".q_input_norm.weight"), self.w.f32(p + ".q_input_norm.bias"), c.idx_eps))
        q = self.lin(q_in, p + ".wq_b").view(T, c.idx_heads, c.idx_dim)
        k = self.lin(x, p + ".wk")
        w = self.lin(x, p + ".weights_proj") * (c.idx_dim**-0.5 * c.idx_heads**-0.5)
        k = self.act(layer_norm(k, self.w.f32(p + ".k_norm.weight"), self.w.f32(p + ".k_norm.bias"), c.idx_eps))
        for name, t in (("q_in", q_in), ("qi", q), ("ki", k), ("w", w)):
            self.tap(f"{key}.{name}", t)
        if self.prec.fp8:
            k = fp8_groups_dequant(k, c.idx_dim, INDEXER_AMAX_FLOOR)
            q, q_scale = fp8_groups(q, c.idx_dim, INDEXER_AMAX_FLOOR)
            w = w * q_scale[..., 0]
            for name, t in (("qi_fp8", q), ("qi_scale", q_scale[..., 0]), ("ki_fp8_dequant", k), ("w_eff", w)):
                self.tap(f"{key}.{name}", t)
        bc.idx_k.append(k)
        keys = torch.cat(bc.idx_k)
        logits = torch.einsum("th,thn->tn", w, torch.relu(torch.einsum("thd,nd->thn", q, keys)))
        logits = logits.masked_fill(~causal, float("-inf"))
        self.tap(f"{key}.scores", logits)
        if keys.shape[0] <= c.idx_topk:
            return causal
        # Stable sort: ties (relu gives exact zeros) go to the earlier key, the same in any chunking.
        top = torch.sort(logits, dim=-1, descending=True, stable=True).indices[:, : c.idx_topk]
        mask = torch.zeros_like(causal).scatter_(1, top, True)
        return mask & causal
