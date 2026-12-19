"""Model shape from params.json, and the block layout from the hybrid layer pattern."""
import json
from dataclasses import dataclass
from pathlib import Path

SNAPSHOT = Path.home() / (
    ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/"
    "snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2"
)
REVISION = "734979ee6f2e51b194a223139ce58b00f7a6dde2"


@dataclass(frozen=True)
class Block:
    """One decoder block: a mixer sublayer and at most one FFN sublayer."""

    mixer: str  # "gdp" or "mqa"
    mixer_idx: int  # sublayer index of the mixer in `layers.N.*`
    ffn: str  # "none", "dense" or "moe"
    ffn_idx: int | None  # sublayer index of the FFN
    has_indexer: bool


@dataclass(frozen=True)
class Config:
    dim: int
    vocab: int
    eps: float
    blocks: tuple[Block, ...]
    # Wide residual
    streams: int
    max_forget: float
    # GDP
    gdp_heads: int
    gdp_qk_dim: int
    gdp_v_dim: int
    gdp_conv: int
    householder: int
    decay_lower_bound: float | None
    # Sparse MQA
    heads: int
    head_dim: int
    idx_heads: int
    idx_dim: int
    idx_topk: int
    idx_eps: float
    # FFN and MoE
    hidden: int
    experts: int
    topk: int
    expert_hidden: int
    latent: int
    routed_scale: float
    clamp: float

    @classmethod
    def load(cls, path: Path = SNAPSHOT / "params.json") -> "Config":
        p = json.loads(Path(path).read_text())
        assert p["moe"]["renorm_strategy"] == "NORMALIZED_SIGMOID"
        assert p["moe"]["router_bias_space"] == "score"
        assert p["gdp"]["output_gate"] == "mamba2" and p["nope"] == "nope"
        return cls(
            dim=p["dim"],
            vocab=p["vocab_size"],
            eps=p["norm_eps"],
            blocks=parse_blocks(p["hybrid_layer_pattern"], p["dsa"]["sharing"]),
            streams=p["residual"]["wide_residual"]["num_residuals"],
            max_forget=p["residual"]["wide_residual"]["retention"]["max_forget"],
            gdp_heads=p["gdp"]["n_qk_heads"],
            gdp_qk_dim=p["gdp"]["qk_head_dim"],
            gdp_v_dim=p["gdp"]["v_head_dim"],
            gdp_conv=p["gdp"]["conv_kernel_size"],
            householder=p["gdp"]["num_householder"],
            decay_lower_bound=p["gdp"]["decay"]["lower_bound"],
            heads=p["n_heads"],
            head_dim=p["head_dim"],
            idx_heads=p["dsa"]["n_heads"],
            idx_dim=p["dsa"]["head_dim"],
            idx_topk=p["dsa"]["topk"],
            idx_eps=p["dsa"]["norm_eps"],
            hidden=p["hidden_dim"],
            experts=p["moe"]["num_experts"],
            topk=p["moe"]["num_experts_per_tok"],
            expert_hidden=p["moe"]["expert_hidden_dim"],
            latent=p["moe"]["expert_latent_dim"],
            routed_scale=p["moe"]["routed_scale"],
            clamp=p["squared_relu_tanh_clamp_scale"],
        )


def parse_blocks(pattern: str, sharing: str | None) -> tuple[Block, ...]:
    """`M` GDP, `*` MQA; a following `-` (dense) or `E` (MoE) joins the mixer's block."""
    modes = sharing.split(",") if sharing else ["full"] * len(pattern)
    assert len(modes) == len(pattern)
    blocks: list[Block] = []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            mixer = "gdp" if ch == "M" else "mqa"
            # "full": own indexer; "shared": reuse the previous one (not used here).
            assert ch == "M" or modes[i] == "full", f"sharing {modes[i]!r} at {i}"
            blocks.append(Block(mixer, i, "none", None, ch == "*"))
        elif ch in "-E":
            last = blocks[-1]
            assert last.ffn == "none", f"two FFNs in a row at {i}"
            ffn = "dense" if ch == "-" else "moe"
            blocks[-1] = Block(last.mixer, last.mixer_idx, ffn, i, last.has_indexer)
        else:
            raise ValueError(f"bad pattern symbol {ch!r} at {i}")
    return tuple(blocks)
