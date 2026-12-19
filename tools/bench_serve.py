#!/usr/bin/env python3
"""Served decode speed: a few fixed prompts, greedy, one at a time, against a running server.

  bench_serve.py URL OUT_JSON [--reps 3] [--max-tokens 512]

Prints and saves completion tok/s per prompt (client side: completion tokens over the time after the first token).
"""
import argparse
import json
import statistics
import time
import urllib.request

PROMPTS = {
    "prose": "Write a short essay, about 400 words, on why lighthouses were built where they were.",
    "code": "Write a Python function that parses an ISO 8601 date string without using datetime, with tests.",
    "tool": "Call the tool to book a table for 4 at 'Chez Nous' on 2027-01-15 at 19:30, then confirm in one line.",
}
TOOLS = [{"type": "function", "function": {"name": "book_table", "description": "Book a restaurant table.",
          "parameters": {"type": "object", "properties": {"restaurant": {"type": "string"}, "date": {"type": "string"},
                         "time": {"type": "string"}, "people": {"type": "integer"}},
                         "required": ["restaurant", "date", "time", "people"]}}}]


def one(url, name, max_tokens):
    """One streamed greedy request; returns (completion tokens, seconds after the first token)."""
    body = {"model": "nemochonk-nano", "messages": [{"role": "user", "content": PROMPTS[name]}], "stream": True,
            "max_tokens": max_tokens, "temperature": 0, "stream_options": {"include_usage": True}}
    if name == "tool":
        body["tools"] = TOOLS
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0, first, tokens = time.time(), None, 0
    with urllib.request.urlopen(req) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if first is None and ev.get("choices"):
                first = time.time()
            if ev.get("usage"):
                tokens = ev["usage"]["completion_tokens"]
    return tokens, time.time() - (first or t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    a = ap.parse_args()
    one(a.url, "prose", 32)  # warm-up
    res = {}
    for name in PROMPTS:
        runs = [one(a.url, name, a.max_tokens) for _ in range(a.reps)]
        rates = [n / s for n, s in runs if s > 0]
        res[name] = {"tokens": [n for n, _ in runs], "tok_s": rates, "median_tok_s": statistics.median(rates)}
        print(f"{name:6s} {statistics.median(rates):6.1f} tok/s  tokens {[n for n, _ in runs]}")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
