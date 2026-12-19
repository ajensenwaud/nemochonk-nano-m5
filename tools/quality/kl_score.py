#!/usr/bin/env python3
# Copyright (c) 2026, Anders Jensen-Waud. BSD 3-Clause License (see LICENSE.inference-skills).
# Copied unchanged from inference-skills, skills/pack-quality-gate/scripts/kl_score.py.
"""Per-position fidelity of a pack against a teacher: KL, top-1 agreement, true-token NLL (stdlib only).

  kl_score.py score --teacher teacher.jsonl --arm pack.jsonl --out pack.json [--top-k 32]
  kl_score.py fetch --url http://127.0.0.1:8000 --model NAME --rows rows.jsonl --out pack.jsonl [--top 20]

Position file (JSONL, one line per scored position, produced by the reference forward or by `fetch`):

  {"row": 0, "domain": "wiki", "pos": 1, "true": -2.31, "top": [[1234, -0.41], [88, -1.9], ...]}

"pos" is the index in the row of the token being predicted, "true" is the log-probability of that token, and
"top" lists the k most likely token ids with their log-probabilities, highest first. Positions are joined on
(row, pos); positions present in only one file are counted and skipped.

score: per position, KL(teacher || arm) summed over the teacher's top --top-k tokens. A teacher token missing
from the arm's list takes the arm's lowest listed log-probability, which biases that term low, and the teacher's
tail beyond top-k is left out; so the KL is a ranking number for packs scored the same way, not an exact KL. The
count of such misses is reported. Top-1 agreement (arm argmax == teacher argmax) and true-token NLL are exact
whenever "true" is present. Writes per-row and per-domain results; the "rows" list feeds `pair_compare.py nll`.
Scoring a teacher file against a second teacher file (BF16 vs FP32) gives the noise floor.

fetch: sends each row of rows.jsonl ({"row", "domain", "ids": [...]}) to /v1/completions as token ids with
prompt_logprobs and max_tokens 1, and writes the position file. Check that the server lists prompt_logprobs
among its capabilities first; not every engine or family has it.
"""

import argparse
import json
import math
import statistics
import sys
import urllib.request
from pathlib import Path


def load_positions(path: str) -> dict:
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["row"], r["pos"])] = r
    return out


def score_position(t: dict, e: dict, top_k: int) -> dict:
    """KL(teacher || arm) over the teacher's top_k, top-1 agreement, NLLs, and how many teacher tokens the arm lacked."""
    have = {int(i): float(v) for i, v in e.get("top", [])}
    tt = [(int(i), float(v)) for i, v in t["top"][:top_k]]
    kl, missed = 0.0, 0
    if have:
        floor = min(have.values())
        for i, v in tt:
            if i not in have:
                missed += 1
            kl += math.exp(v) * (v - have.get(i, floor))
    top1 = bool(have) and max(have.items(), key=lambda kv: kv[1])[0] == tt[0][0]
    return {"kl": kl if have else None, "top1": top1, "missed": missed,
            "nll": -e["true"] if e.get("true") is not None else None,
            "teacher_nll": -t["true"] if t.get("true") is not None else None}


def score(teacher: dict, arm: dict, top_k: int = 32) -> dict:
    rows: dict = {}
    for key in sorted(k for k in teacher if k in arm):
        t, e = teacher[key], arm[key]
        s = score_position(t, e, top_k)
        rows.setdefault(key[0], {"domain": t.get("domain", "all"), "pos": []})["pos"].append(s)
    per_row = []
    for r, x in sorted(rows.items()):
        ps = x["pos"]
        kls = [p["kl"] for p in ps if p["kl"] is not None]
        nll = [p["nll"] for p in ps if p["nll"] is not None]
        tnll = [p["teacher_nll"] for p in ps if p["teacher_nll"] is not None]
        per_row.append({"row": r, "domain": x["domain"], "positions": len(ps),
                        "nll": statistics.mean(nll) if nll else None,
                        "teacher_nll": statistics.mean(tnll) if tnll else None,
                        "top1": sum(p["top1"] for p in ps) / len(ps),
                        "kl": statistics.mean(kls) if kls else None,
                        "kl_median": statistics.median(kls) if kls else None,
                        "missed": sum(p["missed"] for p in ps)})
    out: dict = {"top_k": top_k, "unmatched_teacher": sum(k not in arm for k in teacher),
                 "unmatched_arm": sum(k not in teacher for k in arm), "rows": per_row}
    for d in sorted({x["domain"] for x in per_row}):
        xs = [x for x in per_row if x["domain"] == d]
        have_nll = all(x["nll"] is not None for x in xs)
        have_t = all(x["teacher_nll"] is not None for x in xs)
        out[d] = {"n": len(xs),
                  "ppl": math.exp(statistics.mean(x["nll"] for x in xs)) if have_nll else None,
                  "teacher_ppl": math.exp(statistics.mean(x["teacher_nll"] for x in xs)) if have_t else None,
                  "top1": statistics.mean(x["top1"] for x in xs),
                  "kl": statistics.mean(x["kl"] for x in xs if x["kl"] is not None),
                  "kl_median": statistics.median(x["kl_median"] for x in xs if x["kl_median"] is not None),
                  "rows_better_than_teacher": sum(have_nll and have_t and x["nll"] < x["teacher_nll"] for x in xs),
                  "teacher_tokens_missing": sum(x["missed"] for x in xs)}
        if have_nll and have_t:
            out[d]["ppl_change_pct"] = 100 * (out[d]["ppl"] / out[d]["teacher_ppl"] - 1)
    return out


def positions_from_prompt_logprobs(row: dict, plp: list) -> list:
    """Turn a /v1/completions prompt_logprobs list (None, then {token_id: {"logprob": x}} per position) into lines."""
    ids = row["ids"]
    if len(plp) != len(ids):
        raise ValueError(f"row {row['row']}: {len(plp)} prompt_logprobs for {len(ids)} ids")
    out = []
    for pos in range(1, len(ids)):
        e = {int(k): (v["logprob"] if isinstance(v, dict) else float(v)) for k, v in (plp[pos] or {}).items()}
        top = sorted(e.items(), key=lambda kv: -kv[1])
        out.append({"row": row["row"], "domain": row.get("domain", "all"), "pos": pos,
                    "true": e.get(int(ids[pos])), "top": [[i, v] for i, v in top]})
    return out


def fetch_row(url: str, model: str, ids: list, top: int) -> list:
    body = json.dumps({"model": model, "prompt": [int(x) for x in ids], "max_tokens": 1, "temperature": 0,
                       "prompt_logprobs": top}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["choices"][0]["prompt_logprobs"]


def cmd_fetch(a) -> None:
    rows = [json.loads(line) for line in Path(a.rows).read_text().splitlines() if line.strip()]
    if a.limit:
        rows = rows[:a.limit]
    with open(a.out, "w") as f:
        for row in rows:
            lines = positions_from_prompt_logprobs(row, fetch_row(a.url, a.model, row["ids"], a.top))
            f.write("".join(json.dumps(x) + "\n" for x in lines))
            miss = sum(x["true"] is None for x in lines)
            print(f"row {row['row']} {row.get('domain', 'all')}: {len(lines)} positions, true token absent {miss}",
                  flush=True)


def cmd_score(a) -> None:
    out = score(load_positions(a.teacher), load_positions(a.arm), a.top_k)
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, json.dumps({x: (round(y, 5) if isinstance(y, float) else y) for x, y in v.items()}))
    print(json.dumps({"unmatched_teacher": out["unmatched_teacher"], "unmatched_arm": out["unmatched_arm"]}))
    Path(a.out).write_text(json.dumps(out, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="KL / top-1 / NLL of an arm against a teacher")
    s.add_argument("--teacher", required=True)
    s.add_argument("--arm", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--top-k", type=int, default=32)
    f = sub.add_parser("fetch", help="position file from a server's prompt_logprobs")
    f.add_argument("--url", required=True)
    f.add_argument("--model", required=True)
    f.add_argument("--rows", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--top", type=int, default=20)
    f.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    cmd_score(a) if a.cmd == "score" else cmd_fetch(a)


if __name__ == "__main__":
    sys.exit(main())
