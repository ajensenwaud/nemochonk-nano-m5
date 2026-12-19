#!/usr/bin/env python3
"""Exercise text reuse on a fresh server. Use --off when PROMPT_CACHE_GIB=0."""
import argparse
import json
import time
import urllib.request


def complete(url, prompt, **settings):
    body = dict(model="nemochonk-nano", prompt=prompt, max_tokens=32, temperature=0,
                return_token_ids=True, **settings)
    req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as response:
        result = json.load(response)
    elapsed = time.monotonic() - start
    choice = result["choices"][0]
    tf = result.get("tensorfold") or choice.get("tensorfold") or {}
    ids = tf.get("token_ids") or tf.get("completion_token_ids") or choice.get("token_ids")
    usage = result["usage"]
    if not ids or len(ids) != usage["completion_tokens"] or usage["prompt_tokens"] != len(prompt):
        raise RuntimeError("Missing or incomplete token counts")
    return ids, usage["prompt_tokens_details"]["cached_tokens"], elapsed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:8888")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--off", action="store_true")
    ap.add_argument("--plain", action="store_true", help="server started with DRAFTER=0")
    args = ap.parse_args()
    if args.chunk < 32 or args.chunks < 1:
        ap.error("need a wide prompt chunk and at least one complete chunk")
    n = args.chunk * args.chunks
    code = [2884, 17973, 4444, 4441, 1784, 1309, 2576, 1032, 1048, 1058, 1919, 1032, 1048]
    prefix = [1] + (code * (n // len(code) + 1))[:n - 1]
    extended = prefix + code * 2

    def check(name, prompt, expected, **settings):
        ids, cached, elapsed = complete(args.url, prompt, **settings)
        print(f"{name}: {cached}/{len(prompt)} cached, {len(ids)} generated, {elapsed:.3f}s", flush=True)
        if cached != (0 if args.off else expected):
            raise RuntimeError(f"Unexpected cache count for {name}")
        return ids

    check("cold", prefix + code, 0)
    warm = check("extension", extended, n)
    if check("replay", extended, n, draft=False) != warm:
        raise RuntimeError("Drafted replay differs from plain")
    if not args.off:
        if check("new salt", extended, 0, cache_salt="prefix-test") != warm:
            raise RuntimeError("Warm extension differs from fresh execution")
        check("same salt", extended, n, cache_salt="prefix-test")
    # Stay in the current tenant: other idle slots may still retain their own matching text.
    tenant = {} if args.off else {"cache_salt": "prefix-test"}
    check("edited lookahead", prefix + [1048] + code, n if args.plain else 0, **tenant)
    check("edited prefix", [1, 1048] + extended[2:], 0, **tenant)


if __name__ == "__main__":
    main()
