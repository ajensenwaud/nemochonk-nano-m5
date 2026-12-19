"""MTP draft head of NemoChonk-Nano (vLLM `MistralLarge5MTP`), on top of the reference forward.

One sparse-MQA + shortcut latent-MoE layer, one residual stream, its own KV and indexer
caches; the target's embedding and `output` head. docs/MODEL_SPEC.md section 10 has the
maths with source lines.

Use:
  head = MtpHead(model)                  # model: tools.ref.model.Model
  head.absorb(model.hidden, next_ids)    # row t: (target hidden y_t, token t+1)
  drafts, steps = head.draft(y_last, tok, depth=3)
"""
import json
from dataclasses import dataclass

import torch

from .model import BlockCache, Model

# How step j > 1 of the chain gets its hidden input.
CHAIN_NORMED = "normed"  # (a) h' = mtp_norm(f + r): what vLLM feeds back
CHAIN_PRENORM = "prenorm"  # (b) s = f + r, before mtp_norm
CHAINS = (CHAIN_NORMED, CHAIN_PRENORM)
BASE = "mtp_layers.0"


@dataclass
class Step:
    """One pass of the head over T rows. All tensors [T, ...] fp32."""

    h_in: torch.Tensor  # hidden input, before mtp_norm_h
    tok: list[int]  # token input
    x0: torch.Tensor  # mtp_linear output
    attn: torch.Tensor  # sparse MQA output (after wo)
    moe: torch.Tensor  # routed + shared
    s: torch.Tensor  # f + r, the pre-norm residual
    h: torch.Tensor  # mtp_norm(s): feeds the head
    logits: torch.Tensor  # [T, vocab]

    def next_hidden(self, chain: str) -> torch.Tensor:
        return {CHAIN_NORMED: self.h, CHAIN_PRENORM: self.s}[chain]


def check_config(params: dict) -> dict:
    """The MTP block of params.json, checked against what this file implements."""
    m = params["mtp"]
    assert m["n_layers"] == 1 and m["is_moe"] and m["shortcut_moe"], m
    assert m["norm_strategy"] == "megatron", m["norm_strategy"]
    assert m.get("dspark") is None
    for k in ("topk", "n_heads", "head_dim", "norm_eps"):  # the trunk's indexer code is reused as is
        assert m["dsa"][k] == params["dsa"][k], k
    return m


class MtpHead:
    def __init__(self, model: Model):
        self.m = model
        cfg = check_config(json.loads((model.w.snapshot / "params.json").read_text()))
        self.depth = cfg["depth"]
        self.fp8_kv = bool(cfg["dsa"].get("fp8_kv_cache", False))  # False here: BF16 KV
        self.fp8_indexer = bool(cfg["dsa"].get("fp8_indexer", True))
        assert self.fp8_indexer, "the reused indexer always takes the FP8 path under --precision vllm"
        self.cache = BlockCache()

    def reset(self) -> None:
        self.cache = BlockCache()

    @property
    def rows(self) -> int:
        """Rows in the head's KV cache."""
        return sum(k.shape[0] for k in self.cache.k)

    def truncate(self, n: int) -> None:
        """Drop cache rows past n (a draft chain's speculative rows)."""
        c = self.cache
        for name in ("k", "v", "idx_k"):
            rows = torch.cat(getattr(c, name))[:n]
            setattr(c, name, [rows] if n else [])

    @torch.inference_mode()
    def step(self, h: torch.Tensor, toks: list[int]) -> Step:
        """One pass over T rows appended to the head's cache (N/mtp.py:273-297, 167-192)."""
        m, b = self.m, BASE
        e = m.act(m.w.embed_rows(toks))
        en = m.norm(e, "mtp_norm_e.weight")
        hn = m.norm(h, "mtp_norm_h.weight")
        x0 = m.lin(torch.cat([en, hn], -1), "mtp_linear")  # embedding first (mtp.py:115)
        xa = m.norm(x0, f"{b}.attention_norm.weight")  # first layer: residual = x0
        a = m.mqa(b, "mtp", self.cache, xa, True, fp8_kv=self.fp8_kv)
        r = m.act(x0 + a)  # fused add: residual stored bf16
        xf = m.norm(r, f"{b}.ffn_norm.weight")
        xs = m.norm(x0, f"{b}.shortcut_moe_pre_norm.weight")  # shortcut reads the pre-attention residual
        f = m.act(m.routed(b, xs, "mtp") + m.ffn(xf, f"{b}.shared_experts", "mtp.shared"))
        s = m.act(f + r)
        hp = m.norm(s, "mtp_norm.weight")
        logits = hp @ m.w.linear("output").T
        return Step(h.clone(), list(toks), x0, a, f, s, hp, logits)

    def absorb(self, h: torch.Tensor, toks: list[int]) -> Step:
        """Commit rows: h[t] is the target's final normed hidden at t, toks[t] the token at t+1."""
        return self.step(h, toks)

    def draft(self, h: torch.Tensor, toks: int | list[int], depth: int | None = None, chain: str = CHAIN_NORMED) -> tuple[list[int], list[Step]]:
        """Absorb the newest rows (last: h = y_n-1, tok = x_n), then chain to `depth` greedy drafts.

        Draft 1 comes from the last absorbed row. Draft j > 1 feeds draft j-1 and that
        step's hidden (`chain`). Chain rows are speculative: the cache is cut back to the
        absorbed rows afterwards.
        """
        assert chain in CHAINS, chain
        depth = depth or self.depth
        toks = [toks] if isinstance(toks, int) else list(toks)
        out = self.absorb(h.reshape(len(toks), -1), toks)
        kept = self.rows
        steps, drafts = [out], [int(out.logits[-1].argmax())]
        for _ in range(depth - 1):
            out = self.step(out.next_hidden(chain)[-1:], [drafts[-1]])
            steps.append(out)
            drafts.append(int(out.logits[-1].argmax()))
        self.truncate(kept)
        return drafts, steps
