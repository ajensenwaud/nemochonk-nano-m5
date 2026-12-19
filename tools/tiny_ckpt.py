"""A tiny synthetic NemoChonk consolidated checkpoint: the real names and dtypes at toy sizes.

Pattern M*E- (GDP 0, MQA 1 with its MoE, dense FFN 3), one MTP layer and a one-layer vision tower, in two shards with
an index and a params.json. Every linear TFQ quantises is a multiple of 128 on both sides. Values are seeded random.
params.json keeps the real keys; dim and friends are toy, so TensorFold's mistral5 config pins refuse it on purpose.
"""
import json
import os

import torch
from safetensors.torch import save_file

DIM, VOCAB, HIDDEN = 256, 512, 512  # model width, vocabulary, dense FFN width
HEADS, HEAD_DIM = 2, 128  # MQA query heads, one kv head
QK, QK_DIM, V_DIM, HOUSEHOLDER = 2, 128, 64, 3  # GDP heads (qk = v), their widths
IDX_HEADS, IDX_DIM = 2, 128  # sparse indexer
EXPERTS, TOPK, EXPERT_HIDDEN, LATENT = 4, 2, 256, 128
VISION = 32


class Sink:
    def __init__(self):
        self.t, self.g = {}, torch.Generator().manual_seed(0)

    def bf16(self, name, *shape, scale=0.02):
        self.t[name] = (torch.randn(*shape, generator=self.g) * scale).to(torch.bfloat16)

    def ones(self, name, n):
        self.t[name] = torch.ones(n, dtype=torch.bfloat16)

    def linear(self, name, out, inp, qscale=False):
        self.bf16(f"{name}.weight", out, inp, scale=inp**-0.5)
        if qscale:
            self.t[f"{name}.qscale_weight"] = torch.ones(out, inp // 32, dtype=torch.float32)

    def link(self, at, side):
        for k in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            self.bf16(f"layers.{at}.{side}_connection.{k}", 3, scale=1.0)

    def attention(self, p):
        self.linear(f"{p}attention.wq", HEADS * HEAD_DIM, DIM, True)
        self.linear(f"{p}attention.wk", HEAD_DIM, DIM, True)
        self.linear(f"{p}attention.wv", HEAD_DIM, DIM, True)
        self.linear(f"{p}attention.wo", DIM, HEADS * HEAD_DIM, True)
        self.linear(f"{p}attention.indexer.wq_b", IDX_HEADS * IDX_DIM, DIM, True)
        self.linear(f"{p}attention.indexer.wk", IDX_DIM, DIM)
        self.linear(f"{p}attention.indexer.weights_proj", IDX_HEADS, DIM)
        for n, w in (("q_input_norm", DIM), ("k_norm", IDX_DIM)):
            self.ones(f"{p}attention.indexer.{n}.weight", w)
            self.bf16(f"{p}attention.indexer.{n}.bias", w)

    def moe(self, p, shortcut):
        for e in range(EXPERTS):
            for w, rows, cols in (("w1", EXPERT_HIDDEN, LATENT), ("w2", LATENT, EXPERT_HIDDEN)):
                self.t[f"{p}experts.{e}.{w}.weight"] = torch.randint(0, 256, (rows, cols // 2), generator=self.g, dtype=torch.uint8)
                self.t[f"{p}experts.{e}.{w}.weight_scale"] = torch.randint(118, 124, (rows, cols // 32), generator=self.g, dtype=torch.uint8)
        self.ones(f"{p}shortcut_moe_pre_norm.weight", DIM)
        if shortcut:
            self.bf16(f"{p}shortcut_moe_reader.read_logit", 3, scale=1.0)
        self.linear(f"{p}gate", EXPERTS, DIM)
        self.t[f"{p}router_biases"] = torch.zeros(EXPERTS, dtype=torch.float32)
        self.linear(f"{p}routed_expert_down_proj", LATENT, DIM)
        self.ones(f"{p}routed_expert_norm.weight", LATENT)
        self.linear(f"{p}routed_expert_up_proj", DIM, LATENT)
        self.linear(f"{p}shared_experts.w1", EXPERT_HIDDEN, DIM, True)
        self.linear(f"{p}shared_experts.w2", DIM, EXPERT_HIDDEN, True)

    def build(self):
        self.bf16("tok_embeddings.weight", VOCAB, DIM, scale=1.0)
        self.ones("norm.weight", DIM)
        self.linear("output", VOCAB, DIM)
        self.bf16("wide_residual_readout.read_logit", 3, scale=1.0)
        # layer 0: M
        self.ones("layers.0.attention_norm.weight", DIM)
        self.link(0, "attention")
        a = "layers.0.attention."
        for n, out, inp in (("wq", QK * QK_DIM, DIM), ("wk", QK * QK_DIM * HOUSEHOLDER, DIM),
                            ("wv", QK * V_DIM * HOUSEHOLDER, DIM), ("wo", DIM, QK * V_DIM),
                            ("wo_gate", QK * V_DIM, DIM), ("w_beta", QK * HOUSEHOLDER, DIM), ("w_decay", QK, DIM)):
            self.linear(a + n, out, inp)
        for n, w in (("q", QK * QK_DIM), ("k", QK * QK_DIM * HOUSEHOLDER), ("v", QK * V_DIM * HOUSEHOLDER)):
            self.bf16(f"{a}{n}_conv1d.weight", w, 4, scale=0.5)
        self.ones(a + "o_norm.weight", QK * V_DIM)
        self.bf16(a + "decay.A_log", QK, scale=1.0)
        self.bf16(a + "decay.dt_bias", QK, scale=1.0)
        # layer 1: * and its E
        self.ones("layers.1.attention_norm.weight", DIM)
        self.link(1, "attention")
        self.attention("layers.1.")
        self.ones("layers.1.ffn_norm.weight", DIM)
        self.link(1, "ffn")
        self.moe("layers.1.", True)
        # layer 3: -
        self.ones("layers.3.ffn_norm.weight", DIM)
        self.link(3, "ffn")
        self.linear("layers.3.ffn.ffn.w1", HIDDEN, DIM, True)
        self.linear("layers.3.ffn.ffn.w2", DIM, HIDDEN, True)
        # the MTP head
        self.ones("mtp_layers.0.attention_norm.weight", DIM)
        self.attention("mtp_layers.0.")
        self.ones("mtp_layers.0.ffn_norm.weight", DIM)
        self.moe("mtp_layers.0.", False)
        self.linear("mtp_linear", DIM, 2 * DIM, True)
        for n in ("mtp_norm", "mtp_norm_e", "mtp_norm_h"):
            self.ones(f"{n}.weight", DIM)
        # the vision tower
        self.bf16("vision_encoder.patch_conv.weight", VISION, 3, 2, 2)
        self.ones("vision_encoder.ln_pre.weight", VISION)
        v = "vision_encoder.transformer.layers.0."
        for n in ("wq", "wk", "wv", "wo"):
            self.linear(f"{v}attention.{n}", VISION, VISION)
        self.ones(f"{v}attention_norm.weight", VISION)
        self.ones(f"{v}ffn_norm.weight", VISION)
        self.linear(f"{v}feed_forward.w1", 2 * VISION, VISION)
        self.linear(f"{v}feed_forward.w2", VISION, 2 * VISION)
        self.linear(f"{v}feed_forward.w3", 2 * VISION, VISION)
        self.ones("pre_mm_projector_norm.weight", VISION)
        self.linear("patch_merger.merging_layer", VISION, 4 * VISION)
        self.linear("vision_language_adapter.w_in", DIM, VISION)
        self.linear("vision_language_adapter.w_out", DIM, DIM)
        return self.t


def params():
    """The real params.json's keys and fixed choices, at the toy sizes above."""
    pattern = "M*E-"
    dsa = {"topk": 4, "n_heads": IDX_HEADS, "head_dim": IDX_DIM, "rope_head_dim": 0, "match_nope": True,
           "ssmax_scaling": False, "norm_eps": 1e-06, "fp8_indexer": True}
    nulls = ("ragged_attention", "softmax_tanh_gating", "llama_4_scaling", "q_lora_rank", "qk_rope_head_dim",
             "qk_nope_head_dim", "kv_lora_rank", "v_head_dim", "yarn", "kv_sharing")
    return {
        "dim": DIM, "n_layers": len(pattern), "head_dim": HEAD_DIM, "hidden_dim": HIDDEN, "n_heads": HEADS,
        "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-05, "vocab_size": VOCAB, "tied_embeddings": False,
        "max_position_embeddings": 64, "nope": "nope", "ssmax_scaling": False, "lerope": False,
        **{k: None for k in nulls},
        "dsa": {**dsa, "sharing": ",".join("full" if c == "*" else "off" for c in pattern), "fp8_kv_cache": True},
        "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 0,
                "num_experts": EXPERTS, "num_experts_per_tok": TOPK, "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": EXPERT_HIDDEN,
                "num_shared_experts": 1, "expert_latent_dim": LATENT, "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True, "router_bias_space": "score"},
        "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
                           "intermediate_size": 2 * VISION, "num_hidden_layers": 1, "num_attention_heads": 2,
                           "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": VISION,
                           "num_channels": 3, "image_size": 4, "max_image_size": 4, "patch_size": 2,
                           "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": True, "adapter_bias": False,
                           "projector_gelu_tanh_approximate": True},
        "mtp": {"n_layers": 1, "depth": 1, "ragged_attention": None, "target_activation_layers": "-1",
                "norm_strategy": "megatron", "dspark": None, "is_moe": True, "nope": "nope", "shortcut_moe": True,
                "dsa": {**dsa, "sharing": None, "fp8_kv_cache": False}},
        "hybrid_layer_pattern": pattern, "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": QK, "n_v_heads": QK, "qk_head_dim": QK_DIM, "v_head_dim": V_DIM, "conv_kernel_size": 4,
                "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": HOUSEHOLDER},
        "residual": {"residual_discount": None, "wide_residual": {"num_residuals": 3, "wide_embedding": False,
                     "write_init_scale": 0.01, "retention": {"init": 0.999, "max_forget": 0.1}}},
        "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": True,
                         "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": True, "block_size_out": 1,
                         "block_size_in": 32, "quantize_kv_a": False, "qformat_act": "fp8_e4m3",
                         "quantize_attn_projections": True, "quantize_indexer_q_projection": True},
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def write(out):
    """Two consolidated shards, their index and params.json in `out`."""
    os.makedirs(out, exist_ok=True)
    t = Sink().build()
    names = list(t)
    half = len(names) // 2
    shards = ("consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors")
    weight_map = {}
    for fn, part in zip(shards, (names[:half], names[half:])):
        save_file({n: t[n] for n in part}, os.path.join(out, fn))
        weight_map.update({n: fn for n in part})
    with open(os.path.join(out, "consolidated.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=1)
    with open(os.path.join(out, "params.json"), "w") as f:
        json.dump(params(), f, indent=2)
    print(f"{len(names)} tensors -> {out}")
