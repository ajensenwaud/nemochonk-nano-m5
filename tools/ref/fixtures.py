"""Per-op fixtures for Metal kernel tests: BOS + "The capital of France is" (6 tokens) through the forward.

  python -m tools.ref.fixtures            # both precisions, plus the FP8 grid check

Writes results/g1/fixtures/{gdp_b0,mqa_b5,moe_b6,wide_b0}_{bf16,vllm}.safetensors and fp8_grid.json.
Tensors are float32 (rounded values are exact BF16/FP8 numbers), ids int64, masks bool.
Keys are `L<sublayer>.<name>`; see KEYS below and docs/MODEL_SPEC.md for the op numbers.
"""
import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import save_file

from .config import REVISION
from .quant import mxfp8_weight
from .run import encode_text, load_model
from .weights import Weights

OUT = Path("results/g1/fixtures")
PROMPT = "The capital of France is"

KEYS = {
    "gdp": "x (after attention_norm), q k v gate (G1), decay beta (G2), conv_out conv_state (G3), "
    "g b (G5-G6), o_f32 o (G7, per token), y (G8), u (G9), state (S after the last token, [H,V,K])",
    "mqa": "x, q k v (A1, before the FP8 cache), k_cache v_cache (as attended), idx.q_in idx.qi idx.ki idx.w "
    "(I1-I4), idx.qi_fp8 idx.qi_scale idx.ki_fp8_dequant idx.w_eff (I5, vllm only), idx.scores (I6), "
    "attn_mask attn_scores (pre-softmax, masked) o u (A4-A5)",
    "moe": "shortcut_read.normed = xs, read.normed = xf, router_logits topk_ids topk_weights (E1-E3), r r_in (E4), "
    "expert<e>.tok0.h a y (E5, token 0 only), routed_sum_f32 routed_sum (E6), routed_normed (E7), routed_out (E8), "
    "shared.h a out (E9), update (E10)",
    "wide": "L0.streams_in, L0.read.mix/normed, L0.streams_out (after the mixer write), L1.read.mix/normed, "
    "L1.h a out (dense FFN), L1.update, L1.streams_out, final.streams, final.readout.mix/normed, final.logits_last",
}


def pick(taps: dict[str, torch.Tensor], prefixes: tuple[str, ...]) -> dict[str, torch.Tensor]:
    return {k: v for k, v in taps.items() if k.startswith(prefixes)}


def dump(precision: str) -> list[str]:
    model = load_model(precision, fp32_residual=False)
    ids = encode_text(PROMPT)
    blocks = model.cfg.blocks
    gdp = next(b for b in blocks if b.mixer == "gdp")
    mqa = next(b for b in blocks if b.mixer == "mqa")
    moe = next(b for b in blocks if b.ffn == "moe")
    model.taps = {}
    model.forward(ids)
    taps = model.taps
    taps["final.logits_last"] = taps.pop("final.logits")[-1].contiguous()
    files = {
        f"gdp_b{gdp.mixer_idx}": pick(taps, (f"L{gdp.mixer_idx}.",)),
        f"mqa_b{mqa.mixer_idx}": pick(taps, (f"L{mqa.mixer_idx}.",)),
        f"moe_b{moe.ffn_idx}": pick(taps, (f"L{moe.ffn_idx}.",)),
        f"wide_b{gdp.mixer_idx}": pick(taps, (f"L{gdp.mixer_idx}.streams", f"L{gdp.mixer_idx}.read", f"L{gdp.ffn_idx}.", "final.")),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    written = []
    for stem, tensors in files.items():
        kind = stem.split("_")[0]
        meta = {
            "revision": REVISION,
            "precision": precision,
            "prompt": PROMPT,
            "prompt_ids": json.dumps(ids),
            "keys": KEYS[kind],
        }
        path = OUT / f"{stem}_{precision}.safetensors"
        save_file(tensors, str(path), metadata=meta)
        written.append(f"{path} ({len(tensors)} tensors)")
    return written


def fp8_grid(weights: Weights) -> dict:
    """Is every BF16 weight with a qscale_weight already on its FP8 grid: w == E4M3(w / s) * s?"""
    report = {}
    for scale_name in sorted(n for n in weights.where if n.endswith(".qscale_weight")):
        prefix = scale_name.removesuffix(".qscale_weight")
        w = weights.raw(prefix + ".weight").float()
        q = mxfp8_weight(w, weights.raw(scale_name))
        off = int((q != w).sum())
        report[prefix] = {"elements": w.numel(), "off_grid": off, "max_abs_diff": float((q - w).abs().max())}
    total = sum(r["elements"] for r in report.values())
    off = sum(r["off_grid"] for r in report.values())
    return {"linears": len(report), "elements": total, "off_grid": off, "all_on_grid": off == 0, "per_linear": report}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--precision", choices=["bf16", "vllm", "both"], default="both")
    ap.add_argument("--skip-grid", action="store_true")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for p in ("bf16", "vllm") if a.precision == "both" else (a.precision,):
        for line in dump(p):
            print(line)
    if not a.skip_grid:
        from .config import SNAPSHOT

        grid = fp8_grid(Weights(SNAPSHOT, fp8_weights=False))
        (OUT / "fp8_grid.json").write_text(json.dumps(grid, indent=1))
        print(f"fp8 grid: {grid['off_grid']} of {grid['elements']} elements off grid in {grid['linears']} linears")


if __name__ == "__main__":
    main()
