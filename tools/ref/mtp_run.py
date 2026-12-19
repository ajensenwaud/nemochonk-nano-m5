"""MTP draft acceptance against the target's greedy tokens, and fixtures for the Metal head.

  python -m tools.ref.mtp_run --precision bf16             # six prompts, 64 steps, both chain modes
  python -m tools.ref.mtp_run --only paris --steps 8       # quick look

Per prompt: the target decodes greedily; at each step n (newest token x_n) the head absorbs
(y_n-1, x_n) and drafts 3 tokens, scored against x_n+1..x_n+3. The first step absorbs all
prompt rows in one chunk, as vLLM's draft prefill does.

Writes results/g5/ref/:
- drafts_<prompt>.json: target ids, drafts per step and acceptance, both chain modes
- acceptance.json: the per-depth table
- paris_mtp.safetensors + paris_mtp.json: head inputs and outputs per step for the chosen mode
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from .config import REVISION
from .mtp import CHAINS, MtpHead
from .run import decode, encode_text, load_model, top

OUT = Path("results/g5/ref")
GOLDEN = Path("results/g1/ref")
GOLDEN_PROMPTS = ("paris", "fib", "fibseq")
FIXTURE_PROMPT = "paris"
TENSORS = ("h_in", "x0", "attn", "moe", "s", "h")

LONG = {
    "prose": (
        "The lighthouse keeper had not spoken to another person in eleven weeks. Each morning he climbed the"
        " hundred and twelve steps to the lamp room, wiped the salt from the glass, and wrote the weather in a"
        " ledger that nobody would ever read. The supply boat was late again, and the tins of beans were"
        " running low. On the twelfth Monday, as the fog lifted from the bay, he saw a small red dinghy"
        " drifting towards the rocks, and in it"
    ),
    "python": (
        "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        '    """Merge overlapping closed intervals and return them sorted by start."""\n'
        "    if not intervals:\n"
        "        return []\n"
        "    intervals = sorted(intervals, key=lambda iv: iv[0])\n"
        "    merged = [intervals[0]]\n"
        "    for start, end in intervals[1:]:\n"
        "        last_start, last_end = merged[-1]\n"
        "        if start <= last_end:\n"
    ),
    "json_tool": (
        'User: What is the weather in Copenhagen tomorrow, in Celsius?\n'
        'Assistant: [TOOL_CALL] {"name": "get_weather_forecast", "arguments": {"location": "Copenhagen, Denmark",'
        ' "date": "2026-12-20", "unit": "celsius"}}\n'
        'Tool: {"location": "Copenhagen, Denmark", "date": "2026-12-20", "high": 3, "low": -1, "condition":'
        ' "light snow", "wind_kph": 18}\n'
        'Assistant: [TOOL_CALL] {"name": "get_weather_forecast", "arguments": {"location": "'
    ),
}


def prompts() -> dict[str, list[int]]:
    out = {n: json.loads((GOLDEN / f"{n}_bf16.json").read_text())["prompt_ids"] for n in GOLDEN_PROMPTS}
    out.update({n: encode_text(t) for n, t in LONG.items()})
    return out


def target(model, ids: list[int], new: int) -> tuple[list[int], list[torch.Tensor]]:
    """Greedy ids and the final normed hidden of every position (prompt rows first)."""
    model.reset()
    logits = model.forward(ids)
    hidden = list(model.hidden)
    out = [int(logits[-1].argmax())]
    for _ in range(new - 1):
        logits = model.forward(out[-1:])
        hidden.append(model.hidden[0])
        out.append(int(logits[-1].argmax()))
    return out, hidden


def run_head(head: MtpHead, ids: list[int], gen: list[int], hidden: list[torch.Tensor], steps: int, chain: str):
    """Drafts per step and the head's Steps. Step k absorbs (y, x) up to x = gen[k]."""
    head.reset()
    P, drafts, trace = len(ids), [], []
    for k in range(steps):
        if k == 0:  # prompt rows (y_t, x_t+1) plus (y_P-1, gen[0])
            h, toks = torch.stack(hidden[:P]), ids[1:] + [gen[0]]
        else:
            h, toks = hidden[P + k - 1][None], [gen[k]]
        d, st = head.draft(h, toks, chain=chain)
        drafts.append(d)
        trace.append(st)
    return drafts, trace


def score(drafts: list[list[int]], gen: list[int]) -> dict:
    """match_j: draft j equals the target's token; accept_j: drafts 1..j all do."""
    n, depth = len(drafts), len(drafts[0])
    match, accept = [0] * depth, [0] * depth
    for k, d in enumerate(drafts):
        ok = True
        for j in range(depth):
            hit = d[j] == gen[k + 1 + j]
            match[j] += hit
            ok = ok and hit
            accept[j] += ok
    return {
        "steps": n,
        "match": [round(m / n, 4) for m in match],
        "accept": [round(a / n, 4) for a in accept],
        "mean_accepted": round(sum(accept) / n, 4),
    }


def fixtures(ids: list[int], trace, chain: str, precision: str) -> None:
    tensors, rows = {}, []
    for k, st in enumerate(trace):
        for j, s in enumerate(st, 1):
            key = f"s{k}.d{j}"
            for name in TENSORS:
                t = getattr(s, name).contiguous()
                exact = torch.equal(t.to(torch.bfloat16).float(), t)
                tensors[f"{key}.{name}"] = t.to(torch.bfloat16) if exact else t
            rows.append({"key": key, "tok": s.tok, "top": [top(l) for l in s.logits]})
    save_file(tensors, str(OUT / f"{FIXTURE_PROMPT}_mtp.safetensors"))
    meta = {
        "revision": REVISION,
        "precision": precision,
        "chain": chain,
        "prompt_ids": ids,
        "note": "s<k>.d<j>: decode step k, draft depth j. d1 absorbs (rows h_in, tok); s0.d1 holds all prompt rows. "
        "d2, d3 chain on the previous depth's draft and hidden (chain mode) and are rolled back. "
        "h_in before mtp_norm_h; x0 = mtp_linear; attn = MQA out; moe = routed + shared; s = moe + (x0 + attn); "
        "h = mtp_norm(s). Tensors are BF16 where the value is exact BF16, else fp32. top = top-20 [id, fp32 logit] a row.",
        "rows": rows,
    }
    (OUT / f"{FIXTURE_PROMPT}_mtp.json").write_text(json.dumps(meta, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--precision", choices=["vllm", "bf16", "fp32"], default="bf16")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--only", nargs="*", help="prompt names")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)

    model = load_model(a.precision, fp32_residual=False)
    head = MtpHead(model)
    table, fixture_traces = {}, {}
    for name, ids in prompts().items():
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        gen, hidden = target(model, ids, a.steps + head.depth)
        rec = {"revision": REVISION, "precision": a.precision, "prompt_ids": ids, "prompt_text": decode(ids),
               "target_ids": gen, "target_text": decode(gen), "chains": {}}
        for chain in CHAINS:
            drafts, trace = run_head(head, ids, gen, hidden, a.steps, chain)
            rec["chains"][chain] = {"score": score(drafts, gen), "drafts": drafts}
            table.setdefault(chain, {})[name] = rec["chains"][chain]["score"]
            if name == FIXTURE_PROMPT:
                fixture_traces[chain] = trace
        rec["seconds"] = round(time.time() - t0, 1)
        (OUT / f"drafts_{name}.json").write_text(json.dumps(rec, indent=1))
        print(name, {c: rec["chains"][c]["score"]["accept"] for c in CHAINS}, f"{rec['seconds']}s", flush=True)

    summary = {}
    for chain, per in table.items():
        n = sum(s["steps"] for s in per.values())
        summary[chain] = {
            "match": [round(sum(s["match"][j] * s["steps"] for s in per.values()) / n, 4) for j in range(head.depth)],
            "accept": [round(sum(s["accept"][j] * s["steps"] for s in per.values()) / n, 4) for j in range(head.depth)],
            "mean_accepted": round(sum(s["mean_accepted"] * s["steps"] for s in per.values()) / n, 4),
        }
    best = max(summary, key=lambda c: summary[c]["mean_accepted"])
    out = {"revision": REVISION, "precision": a.precision, "steps": a.steps, "chosen": best,
           "note": "match_j: draft j == target greedy token; accept_j: drafts 1..j all match",
           "all": summary, "per_prompt": table}
    (OUT / "acceptance.json").write_text(json.dumps(out, indent=1))
    if fixture_traces:
        fixtures(prompts()[FIXTURE_PROMPT], fixture_traces[best], best, a.precision)
    print(json.dumps(summary), "chosen:", best)


if __name__ == "__main__":
    main()
