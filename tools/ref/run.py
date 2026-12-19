"""Greedy generation with the reference forward; dumps ids and top-20 logits per position.

  python -m tools.ref.run --text 'The capital of France is' --max-new 16 --dump results/g1/ref/paris.json
  python -m tools.ref.run --prompt-ids 1,2599,9056 --max-new 16 --dump results/g1/ref/x.json
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from .config import REVISION, SNAPSHOT, Config
from .model import Model, Precision
from .weights import Weights, check_mtp

TOPK_DUMP = 20


def tokenizer(snapshot: Path = SNAPSHOT):
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    return MistralTokenizer.from_file(str(snapshot / "tekken.json"))


def encode_text(text: str, snapshot: Path = SNAPSHOT) -> list[int]:
    """Raw completion ids: BOS + text, as vLLM's Mistral tokenizer encodes a prompt."""
    return tokenizer(snapshot).instruct_tokenizer.tokenizer.encode(text, bos=True, eos=False)


def encode_chat(text: str, snapshot: Path = SNAPSHOT) -> list[int]:
    """One user turn through mistral-common's chat template for this tokenizer."""
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    req = ChatCompletionRequest(messages=[UserMessage(content=text)])
    return tokenizer(snapshot).encode_chat_completion(req).tokens


def decode(ids: list[int], snapshot: Path = SNAPSHOT) -> str:
    return tokenizer(snapshot).instruct_tokenizer.tokenizer.decode(ids)


def load_model(precision: str, fp32_residual: bool, snapshot: Path = SNAPSHOT) -> Model:
    w = Weights(snapshot, fp8_weights=precision == "vllm")
    missing = w.missing_shards()
    if missing:
        raise SystemExit(f"shards not downloaded yet: {missing}")
    return Model(Config.load(snapshot / "params.json"), w, Precision(precision, fp32_residual))


def top(logits: torch.Tensor, k: int = TOPK_DUMP) -> list[list]:
    vals, ids = torch.topk(logits, k)
    return [[int(i), round(float(v), 4)] for i, v in zip(ids, vals)]


def prefill(model: Model, ids: list[int], chunk: int) -> torch.Tensor:
    """Run the prompt in chunks; returns logits for every prompt position."""
    return torch.cat([model.forward(ids[s : s + chunk]) for s in range(0, len(ids), chunk)])


def generate(model: Model, ids: list[int], max_new: int, chunk: int) -> tuple[list[int], list[dict]]:
    """Greedy decode. Returns new ids and, per position, the fed token and the top-k logits."""
    model.reset()
    logits = prefill(model, ids, chunk)
    positions = [{"pos": p, "token": t, "top": top(l)} for p, (t, l) in enumerate(zip(ids, logits))]
    new: list[int] = []
    last = logits[-1]
    for _ in range(max_new):
        nxt = int(torch.argmax(last))
        new.append(nxt)
        last = model.forward([nxt])[0]
        positions.append({"pos": len(ids) + len(new) - 1, "token": nxt, "top": top(last)})
    return new, positions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt-ids", help="comma-separated token ids")
    src.add_argument("--text", help="raw text; BOS is prepended")
    src.add_argument("--chat", help="one user message through mistral-common's chat template")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--precision", choices=["vllm", "bf16", "fp32"], default="vllm")
    ap.add_argument("--fp32-residual", action="store_true", help="keep the residual streams in fp32")
    ap.add_argument("--chunk", type=int, default=256, help="prefill chunk length")
    ap.add_argument("--check-mtp", action="store_true", help="load-check the MTP head weights too")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    if a.prompt_ids:
        ids = [int(t) for t in a.prompt_ids.split(",")]
    elif a.text is not None:
        ids = encode_text(a.text)
    else:
        ids = encode_chat(a.chat)
    model = load_model(a.precision, a.fp32_residual)
    mtp = check_mtp(model.w) if a.check_mtp else None

    t0 = time.time()
    new, positions = generate(model, ids, a.max_new, a.chunk)
    secs = time.time() - t0
    out = {
        "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "revision": REVISION,
        "flags": {"precision": a.precision, "fp32_residual": a.fp32_residual, "chunk": a.chunk, "device": "cpu"},
        "prompt_ids": ids,
        "prompt_text": decode(ids),
        "new_ids": new,
        "new_text": decode(new),
        "seconds": round(secs, 1),
        "mtp_check": mtp,
        "positions_note": "token = id fed at pos; top = top-20 [id, fp32 logit] for the next token",
        "positions": positions,
    }
    a.dump.parent.mkdir(parents=True, exist_ok=True)
    a.dump.write_text(json.dumps(out, indent=1))
    print(f"{out['prompt_text']!r} -> {out['new_text']!r}  ({secs:.0f}s)")


if __name__ == "__main__":
    main()
