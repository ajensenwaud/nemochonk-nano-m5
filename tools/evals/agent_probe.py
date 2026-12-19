#!/usr/bin/env python3
# Copyright (c) 2026, Anders Jensen-Waud. BSD 3-Clause License (see LICENSE.inference-skills).
# Copied unchanged from inference-skills, skills/agent-serving-gate/scripts/agent_probe.py at 6d5f612.
"""Live serving-contract probes for an OpenAI-compatible chat endpoint used by coding agents. Stdlib only.

  agent_probe.py tools --base-url http://localhost:8000 --out tools.json
  agent_probe.py tools --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' --out tools-off.json
  agent_probe.py cache --base-url http://localhost:8000 --prefix-tokens 8000 --out cache.json

tools: eight requests on /v1/chat/completions, the same four probes non-streamed and then streamed:
  single     one call with exact argument types (path string, start_line and end_line integers, not "10")
  parallel   two calls in one reply (parsers that keep only the first call fail here)
  roundtrip  call -> tool returns an error -> the model must retry with the fixed path -> plain answer
  every reply: no raw tool tags or stop tokens in content, no call trapped in reasoning, arguments parse as a JSON
  object with no think tags, finish_reason "tool_calls" when calls are present; call ids distinct across all replies.
  Before any request the checkers run on canned bad replies; if one passes, the run stops (exit 2).

cache: a long shared prefix (system prompt + tools + a generated file of about --prefix-tokens tokens, unique to
  the run) sent as a cold turn, two warm extensions, then a control turn whose first system line differs.
  Reads usage.prompt_tokens_details.cached_tokens, else usage.cache_read_input_tokens, else llama.cpp's
  timings.cache_n. HEALTHY: each warm turn reuses at least --hit-min of the previous prompt and the control turn
  reuses less than --miss-max. A control that still "hits" means the counter cannot be trusted (INCONCLUSIVE).

Token counts come from the server's usage block, never from stream chunks. Exact model id from /v1/models unless
--model is given. --extra-body JSON is merged last into every request (thinking switches, effort, draft flags).

Final line: `AGENT_TOOLS: <PASS|FAIL|INCONCLUSIVE> ...` or `AGENT_CACHE: <HEALTHY|BUSTED|INCONCLUSIVE> ...`.
Exit codes: 0 pass/healthy, 1 fail/busted, 2 usage or input error (or a checker failed its negative control),
3 inconclusive (no usable reply, reply cut at max_tokens, no cache counter).
"""
import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request

LEAK_MARKERS = ("<tool_call>", "</tool_call>", "<|tool_call", "tool_call|>", "<function=", "</function>",
                "<|im_end|>", "<|im_start|>", "<|endoftext|>", "<|eot_id|>", "<|end|>", "</s>", "<think>",
                "</think>", "[TOOL_CALLS]", "<|channel|>", "<|call|>", "<arg_key>", "<arg_value>", "<|python_tag|>")
CALL_MARKUP = ("<tool_call>", "<|tool_call", "<function=", "[TOOL_CALLS]", "<arg_key>")
SYSTEM = "You are a coding agent. Use the tools when they help. Call tools through the tool interface, never as text."
READ_FILE = {"type": "function", "function": {
    "name": "read_file", "description": "Read a line range from a file in the repository.",
    "parameters": {"type": "object", "required": ["path", "start_line", "end_line"], "properties": {
        "path": {"type": "string", "description": "Path relative to the repository root."},
        "start_line": {"type": "integer", "description": "First line, 1-based."},
        "end_line": {"type": "integer", "description": "Last line, inclusive."}}}}}
GET_WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for one city.",
    "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}}}
ASK_SINGLE = "Read lines 10 to 20 of src/app.py. If a tool reports an error, retry with the path it suggests."
ASK_PARALLEL = ("I need the current weather in Paris and in Tokyo. Call get_weather once for each city, both calls "
                "in this one reply.")
TOOL_ERROR = json.dumps({"error": "FileNotFoundError: src/app.py does not exist. The entry point is src/main.py."})
TOOL_OK = "10: def main():\n11:     config = load()\n12:     run(config)\n13: \n14: if __name__ == '__main__':\n15:     main()"


# ---------- HTTP ----------

def http(base, path, body=None, timeout=600):
    req = urllib.request.Request(base.rstrip("/") + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def first_model(base):
    with http(base, "/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def empty_reply():
    return {"content": "", "reasoning": "", "tool_calls": [], "finish_reason": None, "usage": None,
            "timings": None, "ttft_s": None, "wall_s": None, "error": None}


def from_json(resp):
    """Normalise a non-streamed chat completion into the reply shape the checkers read."""
    out = empty_reply()
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    out["content"] = msg.get("content") or ""
    out["reasoning"] = msg.get("reasoning_content") or msg.get("reasoning") or ""
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        out["tool_calls"].append({"id": tc.get("id"), "name": fn.get("name"), "arguments": fn.get("arguments") or ""})
    out["finish_reason"], out["usage"], out["timings"] = ch.get("finish_reason"), resp.get("usage"), resp.get("timings")
    return out


def from_sse(lines):
    """Assemble streamed chunks (an iterable of 'data: ...' lines) into the reply shape. Calls join by index."""
    out, calls = empty_reply(), {}
    for raw in lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
            continue
        ev = json.loads(line[5:])
        if ev.get("usage"):
            out["usage"] = ev["usage"]
        if ev.get("timings"):
            out["timings"] = ev["timings"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            out["content"] += d.get("content") or ""
            out["reasoning"] += d.get("reasoning_content") or d.get("reasoning") or ""
            for tc in d.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", len(calls)), {"id": None, "name": "", "arguments": ""})
                fn = tc.get("function") or {}
                slot["id"] = tc.get("id") or slot["id"]
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
            if ch.get("finish_reason"):
                out["finish_reason"] = ch["finish_reason"]
    out["tool_calls"] = [calls[k] for k in sorted(calls)]
    return out


def chat(a, messages, tools=None, stream=False, max_tokens=None):
    body = {"model": a.model, "messages": messages, "temperature": a.temperature,
            "max_tokens": max_tokens or a.max_tokens}
    if tools:
        body.update(tools=tools, tool_choice="auto", parallel_tool_calls=True)
    if stream:
        body.update(stream=True, stream_options={"include_usage": True})
    body.update(a.extra)
    t0 = time.time()
    try:
        with http(a.base_url, "/v1/chat/completions", body, a.timeout) as r:
            rep = from_sse(r) if stream else from_json(json.load(r))
    except (urllib.error.URLError, OSError, ValueError) as e:
        rep = empty_reply()
        body = e.read()[:300].decode(errors="replace") if isinstance(e, urllib.error.HTTPError) else ""
        rep["error"] = "%s: %s" % (type(e).__name__, body or e)
    rep["wall_s"] = round(time.time() - t0, 3)
    return rep


# ---------- checkers (pure, unit tested) ----------

def chk(name, ok, detail="", level="FAIL"):
    return {"check": name, "ok": bool(ok), "level": "PASS" if ok else level, "detail": detail}


def parse_args(call):
    try:
        v = json.loads(call["arguments"]) if isinstance(call["arguments"], str) else call["arguments"]
        return v if isinstance(v, dict) else None
    except ValueError:
        return None


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def check_common(rep, tool_names):
    """Checks every reply must pass, whatever the probe."""
    if rep["error"]:
        return [chk("request", False, rep["error"], "INCONCLUSIVE")]
    out = []
    leaked = [m for m in LEAK_MARKERS if m in rep["content"]]
    out.append(chk("no-markup-in-content", not leaked, "content holds %s" % leaked))
    trapped = not rep["tool_calls"] and any(m in rep["reasoning"] for m in CALL_MARKUP)
    out.append(chk("no-call-in-reasoning", not trapped, "call markup inside reasoning, no tool_calls returned"))
    for c in rep["tool_calls"]:
        out.append(chk("args-json-object", parse_args(c) is not None, "%s arguments: %r" % (c["name"],
                                                                                         c["arguments"][:120])))
        think = [m for m in ("<think>", "</think>") if m in str(c["arguments"])]
        out.append(chk("no-reasoning-in-args", not think, "%s arguments hold %s" % (c["name"], think)))
    if rep["tool_calls"]:
        out.append(chk("finish-reason-tool_calls", rep["finish_reason"] == "tool_calls",
                       "finish_reason=%r with calls present" % rep["finish_reason"], "WARN"))
        named = [n for n in tool_names if n in rep["content"]]
        out.append(chk("no-tool-name-in-content", not named, "content mentions %s" % named, "WARN"))
    elif rep["finish_reason"] == "length":
        out.append(chk("not-cut", False, "reply cut at max_tokens with no call (inside reasoning?); raise "
                       "--max-tokens or turn thinking off", "INCONCLUSIVE"))
    return out


def check_read_call(rep, path, label):
    calls = [c for c in rep["tool_calls"] if c["name"] == "read_file"]
    if not calls:
        return [chk(label + ":called", False, "no read_file call; content=%r" % rep["content"][:120])]
    args = parse_args(calls[0]) or {}
    return [chk(label + ":one-call", len(rep["tool_calls"]) == 1, "%d calls" % len(rep["tool_calls"]), "WARN"),
            chk(label + ":path", args.get("path") == path, "path=%r, want %r" % (args.get("path"), path)),
            chk(label + ":int-types", is_int(args.get("start_line")) and is_int(args.get("end_line")),
                "start_line=%r end_line=%r must be JSON integers" % (args.get("start_line"), args.get("end_line"))),
            chk(label + ":values", args.get("start_line") == 10 and args.get("end_line") == 20,
                "want 10..20, got %r..%r" % (args.get("start_line"), args.get("end_line")))]


def check_parallel(rep, label="parallel"):
    calls = [c for c in rep["tool_calls"] if c["name"] == "get_weather"]
    cities = sorted(str((parse_args(c) or {}).get("city", "")).strip().lower() for c in calls)
    if len(calls) == 1:
        dropped = any(m in rep["content"] for m in CALL_MARKUP)
        return [chk(label + ":two-calls", False, "one call returned and call markup left in content: the parser "
                    "dropped the second" if dropped else "one call returned, content clean: the model chose one",
                    "FAIL" if dropped else "INCONCLUSIVE")]
    return [chk(label + ":two-calls", len(calls) >= 2, "%d get_weather calls" % len(calls)),
            chk(label + ":cities", cities == ["paris", "tokyo"], "cities=%s" % cities),
            chk(label + ":distinct-ids", len({c["id"] for c in calls}) == len(calls), "ids=%s" % [c["id"]
                                                                                              for c in calls])]


def check_roundtrip(r1, r2, r3, label="roundtrip"):
    out = check_read_call(r1, "src/app.py", label + ":turn1")
    c2 = [c for c in r2["tool_calls"] if c["name"] == "read_file"]
    out.append(chk(label + ":retry-fixed-path", bool(c2) and (parse_args(c2[0]) or {}).get("path") == "src/main.py",
                   "turn 2 calls=%s" % [(c["name"], c["arguments"][:80]) for c in r2["tool_calls"]]))
    if r1["tool_calls"] and c2:
        out.append(chk(label + ":ids-differ-across-turns", r1["tool_calls"][0]["id"] != c2[0]["id"],
                       "turn 1 id %r, turn 2 id %r" % (r1["tool_calls"][0]["id"], c2[0]["id"])))
    if r3 is not None:
        out.append(chk(label + ":final-answer", r3["content"].strip() and not r3["tool_calls"]
                       and r3["finish_reason"] == "stop", "turn 3 finish=%r calls=%d content=%r" % (
                           r3["finish_reason"], len(r3["tool_calls"]), r3["content"][:80])))
    return out


def check_ids_unique(replies):
    ids = [c["id"] for r in replies for c in r["tool_calls"]]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    return chk("ids-unique-across-replies", not dup and None not in ids,
               "repeated or missing ids: %s (per-reply numbering confuses agents' history)" % (dup or [None]))


def verdict(checks):
    levels = {c["level"] for c in checks}
    return "FAIL" if "FAIL" in levels else "INCONCLUSIVE" if "INCONCLUSIVE" in levels else "PASS"


def canned(content="", calls=(), finish="tool_calls", reasoning=""):
    r = empty_reply()
    r.update(content=content, reasoning=reasoning, finish_reason=finish,
             tool_calls=[{"id": i, "name": n, "arguments": a} for i, n, a in calls])
    return r


def selfcheck():
    """Negative controls: each canned bad reply must fail its checker, and the good ones must pass."""
    good = canned(calls=[("c1", "read_file", '{"path": "src/app.py", "start_line": 10, "end_line": 20}')])
    good2 = canned(calls=[("c2", "read_file", '{"path": "src/main.py", "start_line": 10, "end_line": 20}')])
    bad = {
        "string-int": check_read_call(canned(calls=[("c1", "read_file",
                                                     '{"path": "src/app.py", "start_line": "10", "end_line": 20}')]),
                                      "src/app.py", "x"),
        "dropped-parallel": check_parallel(canned(content='<tool_call>{"name": "get_weather"}</tool_call>',
                                                  calls=[("c1", "get_weather", '{"city": "Paris"}')])),
        "id-reuse": check_roundtrip(good, canned(calls=[("c1", "read_file", good2["tool_calls"][0]["arguments"])]),
                                    None),
        "stop-token-leak": check_common(canned(content="Done.<|im_end|>", finish="stop"), []),
        "think-in-args": check_common(canned(calls=[("c1", "read_file", '{"path": "</think>a"}')]), ["read_file"]),
        "call-in-reasoning": check_common(canned(reasoning="<tool_call>{}", finish="stop"), []),
    }
    caught = {k: verdict(v) == "FAIL" for k, v in bad.items()}
    caught["good-passes"] = verdict(check_read_call(good, "src/app.py", "x") + check_common(good, ["read_file"])
                                    + check_roundtrip(good, good2, None)) == "PASS"
    return caught


# ---------- tools probe ----------

def run_tools(a):
    controls = selfcheck()
    if not all(controls.values()):
        print("AGENT_TOOLS: ERROR checker failed its negative control: %s" % controls)
        return 2, {"controls": controls}
    checks, replies, log = [], [], {}
    names = ["read_file", "get_weather"]
    for stream in (False, True):
        tag = "stream" if stream else "whole"
        sys_msg = {"role": "system", "content": SYSTEM}
        u1 = {"role": "user", "content": ASK_SINGLE}
        r1 = chat(a, [sys_msg, u1], [READ_FILE], stream)
        rp = chat(a, [sys_msg, {"role": "user", "content": ASK_PARALLEL}], [GET_WEATHER], stream)
        checks += [dict(c, probe="single-" + tag) for c in check_common(r1, names) + check_read_call(
            r1, "src/app.py", "single")]
        checks += [dict(c, probe="parallel-" + tag) for c in check_common(rp, names) + check_parallel(rp)]
        r2 = r3 = None
        if r1["tool_calls"]:
            c = r1["tool_calls"][0]
            hist = [sys_msg, u1, {"role": "assistant", "content": r1["content"] or None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]},
                {"role": "tool", "tool_call_id": c["id"], "content": TOOL_ERROR}]
            r2 = chat(a, hist, [READ_FILE], stream)
            if r2["tool_calls"]:
                c2 = r2["tool_calls"][0]
                hist += [{"role": "assistant", "content": r2["content"] or None, "tool_calls": [
                    {"id": c2["id"], "type": "function", "function": {"name": c2["name"],
                                                                      "arguments": c2["arguments"]}}]},
                         {"role": "tool", "tool_call_id": c2["id"], "content": TOOL_OK}]
                r3 = chat(a, hist, [READ_FILE], stream)
            checks += [dict(c, probe="roundtrip-" + tag) for c in check_common(r2, names) + check_roundtrip(
                r1, r2, r3) + (check_common(r3, names) if r3 else [])]
        replies += [r for r in (r1, rp, r2, r3) if r]
        log[tag] = {"single": r1, "parallel": rp, "roundtrip": [r2, r3]}
    checks.append(dict(check_ids_unique(replies), probe="all"))
    for c in checks:
        if c["level"] != "PASS":
            print("%-12s %-16s %-34s %s" % (c["level"], c["probe"], c["check"], c["detail"]))
    v = verdict(checks)
    npass = sum(c["ok"] for c in checks)
    print("AGENT_TOOLS: %s %d/%d checks pass, %d requests, controls %d/%d caught" % (
        v, npass, len(checks), len(replies), sum(controls.values()), len(controls)))
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 3}[v], {"controls": controls, "checks": checks, "replies": log}


# ---------- cache probe ----------

WORDS = ("buffer parser token ledger socket cursor vector shard kernel module record signal packet render "
         "schema router worker queue mutex handle stream frame bucket index client server driver layout").split()


def make_file(seed, n_chars):
    rng, lines, size = random.Random(seed), [], 0
    while size < n_chars:
        w = [rng.choice(WORDS) for _ in range(6)]
        line = "def %s_%s(%s, %s):  # %s %s %d" % (w[0], w[1], w[2], w[3], w[4], w[5], rng.randrange(10 ** 6))
        lines.append(line)
        size += len(line) + 1
    return "\n".join(lines)


def cached_of(rep):
    """(cached tokens, field name) from the usage block or llama.cpp timings; (None, None) when absent."""
    u = rep.get("usage") or {}
    d = u.get("prompt_tokens_details") or {}
    if isinstance(d, dict) and d.get("cached_tokens") is not None:
        return d["cached_tokens"], "usage.prompt_tokens_details.cached_tokens"
    if u.get("cache_read_input_tokens") is not None:
        return u["cache_read_input_tokens"], "usage.cache_read_input_tokens"
    t = rep.get("timings") or {}
    if t.get("cache_n") is not None:
        return t["cache_n"], "timings.cache_n"
    return None, None


def cache_verdict(turns, hit_min, miss_max):
    """turns: cold, warm1, warm2, control dicts with prompt_tokens, cached, wall_s. Returns (verdict, reason)."""
    if any(t.get("prompt_tokens") is None for t in turns):
        return "INCONCLUSIVE", "a turn has no usage.prompt_tokens"
    if all(t.get("cached") is None for t in turns):
        return "INCONCLUSIVE", "no cached-token field in any reply"
    cold, w1, w2, ctl = turns
    c = lambda t: t.get("cached") or 0  # noqa: E731
    if c(cold) > 0.5 * cold["prompt_tokens"]:
        return "INCONCLUSIVE", "cold turn already %d/%d cached: the prefix was not unique" % (c(cold),
                                                                                           cold["prompt_tokens"])
    hits = [c(w1) / max(1, cold["prompt_tokens"]), c(w2) / max(1, w1["prompt_tokens"])]
    if min(hits) >= hit_min:
        ratio = c(ctl) / max(1, ctl["prompt_tokens"])
        if ratio >= miss_max:
            return "INCONCLUSIVE", "control turn with a changed first line still reports %.0f%% cached: the " \
                                   "counter does not track the prefix" % (100 * ratio)
        return "HEALTHY", "warm reuse %.0f%% / %.0f%%, control %.0f%%" % (100 * hits[0], 100 * hits[1], 100 * ratio)
    if c(w1) == 0 and c(w2) == 0 and w2["wall_s"] and cold["wall_s"] and w2["wall_s"] < 0.5 * cold["wall_s"]:
        return "INCONCLUSIVE", "counter reads 0 but warm turns ran in under half the cold time: counter not wired?"
    return "BUSTED", "warm reuse %.0f%% / %.0f%% < %.0f%% of the previous prompt" % (100 * hits[0], 100 * hits[1],
                                                                                    100 * hit_min)


def run_cache(a):
    seed = a.seed if a.seed is not None else random.SystemRandom().randrange(10 ** 9)
    tools = [READ_FILE, GET_WEATHER]
    sys_lines = ["You are a coding agent working in a repository.", "Session %d." % seed,
                 "Answer in one short sentence."]
    doc = make_file(seed, int(a.prefix_tokens * a.chars_per_token))
    msgs = [{"role": "system", "content": "\n".join(sys_lines)},
            {"role": "user", "content": "Here is lib/core.py:\n\n" + doc + "\n\nHow many functions take a buffer?"}]
    turns = []
    for name, follow in (("cold", None), ("warm1", "Which function is defined first?"),
                         ("warm2", "Name one function that takes a socket."), ("control", None)):
        if follow:
            msgs = msgs + [{"role": "assistant", "content": turns[-1]["content"] or "OK."},
                           {"role": "user", "content": follow}]
        send = msgs
        if name == "control":  # same as warm2, first system line changed: everything after it must miss
            send = [dict(msgs[0], content="\n".join(["You are a careful coding agent working in a repository."]
                                                    + sys_lines[1:]))] + msgs[1:]
        rep = chat(a, send, tools, max_tokens=a.max_tokens)
        cached, field = cached_of(rep)
        u = rep.get("usage") or {}
        turns.append({"turn": name, "prompt_tokens": u.get("prompt_tokens"), "cached": cached, "field": field,
                      "wall_s": rep["wall_s"], "content": rep["content"][:200], "error": rep["error"]})
        print("%-8s prompt=%s cached=%s (%s) wall=%.2fs %s" % (name, u.get("prompt_tokens"), cached, field,
                                                              rep["wall_s"], rep["error"] or ""))
    v, why = cache_verdict(turns, a.hit_min, a.miss_max)
    print("AGENT_CACHE: %s %s" % (v, why))
    return {"HEALTHY": 0, "BUSTED": 1, "INCONCLUSIVE": 3}[v], {"seed": seed, "turns": turns, "verdict": v,
                                                               "reason": why}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["tools", "cache"])
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", help="served model id (default: first id from /v1/models)")
    ap.add_argument("--extra-body", default="{}", help="JSON merged last into every request body")
    ap.add_argument("--out", help="write the full result JSON here")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=None, help="per reply (default 4096 tools, 64 cache)")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--prefix-tokens", type=int, default=8000, help="cache: approximate shared file size in tokens")
    ap.add_argument("--chars-per-token", type=float, default=4.0, help="cache: sizing guess for the file")
    ap.add_argument("--hit-min", type=float, default=0.7, help="cache: warm turn must reuse this share of the "
                    "previous prompt")
    ap.add_argument("--miss-max", type=float, default=0.2, help="cache: control turn must reuse less than this")
    ap.add_argument("--seed", type=int, help="cache: fixes the generated file (default: random, so the cold turn "
                    "is cold)")
    a = ap.parse_args(argv)
    try:
        a.extra = json.loads(a.extra_body)
        assert isinstance(a.extra, dict)
    except (ValueError, AssertionError):
        print("AGENT_%s: ERROR --extra-body must be a JSON object" % a.mode.upper())
        return 2
    a.max_tokens = a.max_tokens or (4096 if a.mode == "tools" else 64)
    try:
        a.model = a.model or first_model(a.base_url)
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as e:
        print("AGENT_%s: ERROR cannot read /v1/models: %s" % (a.mode.upper(), e))
        return 2
    code, result = (run_tools if a.mode == "tools" else run_cache)(a)
    if a.out:
        result.update(model=a.model, base_url=a.base_url, extra_body=a.extra, exit_code=code)
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
    return code


if __name__ == "__main__":
    sys.exit(main())
