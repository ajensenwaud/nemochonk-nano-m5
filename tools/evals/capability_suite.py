#!/usr/bin/env python3
# Copyright (c) 2026, Anders Jensen-Waud. BSD 3-Clause License (see LICENSE.inference-skills).
# Copied unchanged from inference-skills, skills/pack-quality-gate/scripts/capability_suite.py at 6d5f612.
"""Generated capability suite for paired pack comparisons, with grader controls (stdlib only).

Public task sets may be in the training data, and perplexity stays smooth until tool calls or long context
break. This suite is generated from a seed, frozen with a sha256, and graded exactly.

  capability_suite.py generate --seed 1234 --out suite.json [--n 12] [--cliff-per-length 3]
                               [--context-tokens 4096,16384,65536]
  capability_suite.py run --suite suite.json --out pack-replies.jsonl [--base-url http://localhost:8000]
                          [--model NAME] [--extra-body JSON] [--temperature 0] [--top-p 1] [--top-k 0]
                          [--min-p 0] [--seed 1234] [--max-tokens 2048] [--streams 4] [--timeout 1800]
  capability_suite.py score --suite suite.json --replies pack-replies.jsonl --out pack.score.json
                            [--outcomes-dir DIR --tag pack]
  capability_suite.py compare ref.score.json pack.score.json [--names ref pack] [--collapse-points 20]

Tracks:
  tool_call      one nested call with typed arguments; parallel calls in one turn; a corrected call after a
                 tool error. Arguments must match in value and JSON type; a tool tag in the content fails.
  strict_json    a computed object, returned as bare JSON (a markdown fence fails).
  state_machine  register transforms over several steps; the final integer must match.
  code_trace     the printed integer of a small generated Python function.
  context_cliff  three tags planted in a long document, each with a revoked tag before it and a draft line
                 marked "ignore" after it, at fixed depths, at each --context-tokens length. All three current
                 tags must be named in order on the answer line.

generate: writes the suite (items, grader controls, parameters) with a "sha256" over the canonical JSON.
Documents are sized at about four characters a token; `score` reports the server's own prompt_tokens.

run: sends every item to /v1/chat/completions with the same sampling fields in every request (temperature,
top_p, top_k, min_p, seed, max_tokens, plus --extra-body), and appends one raw reply per line to --out. It
resumes: ids already in --out are skipped. A failed request is saved with an "error" field.

score: first grades the suite's controls with the real grader: canned correct replies must score right, and
the negative controls (a fenced JSON, a tool tag leaked into content, a wrong integer, a distractor tag) must
score wrong. If any control grades the other way it prints CONTROL_FAILED and stops. It refuses replies made
from a suite with a different sha256, or with mixed settings. It prints per-track accuracy and the longest
context passed (every length up to it fully correct). --outcomes-dir writes <tag>-<track>.jsonl lines
{"id", "correct", "track", "suite_sha256"} for `pair_compare.py tasks`.

compare: refuses two score files from different suites or different settings (the model name may differ).
Prints per-track accuracies, discordant counts, and flags a track that drops by --collapse-points or more, or a
shorter longest context. Run `pair_compare.py tasks` on the outcome files for significance.

Final line `CAPABILITY_SUITE: <VERDICT> ...` and exit codes:
  score:   0 SCORED, 2 CONTROL_FAILED or input error, 3 INCOMPLETE (missing replies or request errors)
  compare: 0 NO_COLLAPSE, 1 COLLAPSE, 2 input error (different suites or settings)
  generate and run: 0 on success, 2 on input error
"""

import argparse
import contextlib
import hashlib
import io
import json
import random
import re
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TRACKS = ["tool_call", "strict_json", "state_machine", "code_trace", "context_cliff"]
CHARS_PER_TOKEN = 4.0
TOOL_SYSTEM = "You can call tools. Call them through the tool interface only; never write a call as text."
ANSWER_INT = "End with one last line of the form 'Answer: <integer>'."
LEAK = re.compile(r"</?tool_call>|<\|tool|\[TOOL_CALLS\]|<function=|<\|python_tag\|>")


class SuiteError(ValueError):
    pass


# ---------- generation ----------

NAMES = ["Mira", "Tomas", "Ines", "Kofi", "Lena", "Ravi", "Hana", "Oskar"]
TEAMS = ["infra", "payments", "search", "mobile", "data"]
TOPICS = ["Disk alarm on rack", "Slow login on node", "Certificate expiry on host", "Queue backlog on worker"]
LABELS = ["storage", "alerts", "network", "security", "billing", "latency", "backup"]
CITIES = ["Leeds", "Porto", "Graz", "Turku", "Lyon", "Bergen", "Cork"]
ROOMS = ["Cedar", "Maple", "Birch", "Alder", "Rowan"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
OBJECTS = ["green kettle", "oak shelf", "red lamp", "brass clock", "wool rug", "glass vase", "steel ladder",
           "linen chair", "copper pan", "paper screen"]
WORDS = ["harbour", "lantern", "meadow", "pencil", "orchard", "compass", "granite", "violet", "saddle", "thimble"]
ADJ = ["quiet", "narrow", "early", "bright", "heavy", "plain", "distant", "careful", "steady", "small"]
NOUN = ["clerk", "river", "train", "garden", "market", "bridge", "printer", "teacher", "window", "farmer"]
VERB = ["passed", "watched", "followed", "crossed", "painted", "counted", "visited", "repaired", "carried"]
PLACE = ["station", "library", "harbour", "square", "workshop", "orchard", "museum", "bakery", "mill"]
DEPTHS = [(0.05, 0.15, 0.25), (0.30, 0.45, 0.65), (0.55, 0.80, 0.95)]  # (revoked, current, ignore) per tag


def fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


TOOL_TICKET = fn("create_ticket", "Open a support ticket.", {
    "title": {"type": "string"}, "priority": {"type": "integer", "description": "1 (high) to 5 (low)"},
    "labels": {"type": "array", "items": {"type": "string"}},
    "owner": {"type": "object", "properties": {"name": {"type": "string"}, "team": {"type": "string"}},
              "required": ["name", "team"]}}, ["title", "priority", "labels", "owner"])
TOOL_STOCK = fn("get_stock_level", "Stock level of one SKU in one warehouse.", {
    "sku": {"type": "string"}, "warehouse": {"type": "string", "enum": CITIES}}, ["sku", "warehouse"])
TOOL_BOOK = fn("book_room", "Book a meeting room.", {
    "room": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"},
    "attendees": {"type": "integer"}}, ["room", "date", "attendees"])


def gen_tool(rng, i):
    kind = ["nested", "parallel", "retry"][i % 3]
    if kind == "nested":
        args = {"title": f"{rng.choice(TOPICS)} {rng.randint(2, 40)}", "priority": rng.randint(1, 5),
                "labels": rng.sample(LABELS, 2), "owner": {"name": rng.choice(NAMES), "team": rng.choice(TEAMS)}}
        user = (f"Open a ticket titled '{args['title']}' with priority {args['priority']}, labels "
                f"{args['labels'][0]} and {args['labels'][1]}, owned by {args['owner']['name']} from the "
                f"{args['owner']['team']} team.")
        return {"kind": kind, "tools": [TOOL_TICKET], "messages": [
            {"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": user}],
            "expect": {"calls": [{"name": "create_ticket", "arguments": args}]}}
    if kind == "parallel":
        n = rng.randint(2, 4)
        calls = [{"name": "get_stock_level", "arguments": {
            "sku": f"{chr(65 + rng.randrange(6))}-{rng.randint(1000, 9999)}", "warehouse": c}}
            for c in rng.sample(CITIES, n)]
        parts = [f"SKU {c['arguments']['sku']} in {c['arguments']['warehouse']}" for c in calls]
        user = (f"Check the stock level of {', '.join(parts[:-1])} and {parts[-1]}. "
                "Call the tool once for each, all in this one turn.")
        return {"kind": kind, "tools": [TOOL_STOCK], "messages": [
            {"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": user}],
            "expect": {"calls": calls, "any_order": True}}
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.randint(2027, 2030)
    room, people = rng.choice(ROOMS), rng.randint(2, 12)
    bad = {"room": room, "date": f"{day} {MONTHS[month - 1]} {year}", "attendees": people}
    good = dict(bad, date=f"{year:04d}-{month:02d}-{day:02d}")
    return {"kind": kind, "tools": [TOOL_BOOK], "messages": [
        {"role": "system", "content": TOOL_SYSTEM},
        {"role": "user", "content": f"Book room {room} for {people} people on {bad['date']}."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {
            "name": "book_room", "arguments": json.dumps(bad)}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": "error: date must be in YYYY-MM-DD format"}],
        "expect": {"calls": [{"name": "book_room", "arguments": good}]}}


def gen_json(rng, i):
    xs = [rng.randint(-50, 99) for _ in range(rng.randint(6, 9))]
    w = rng.choice(WORDS)
    want = {"sum": sum(xs), "max": max(xs), "evens": sorted(x for x in xs if x % 2 == 0), "word": w[::-1]}
    user = (f"Numbers: {xs}. Return only a JSON object, with no markdown and no other text, with these keys: "
            f"\"sum\" (the sum of the numbers), \"max\" (the largest), \"evens\" (the even numbers in ascending "
            f"order) and \"word\" (the word \"{w}\" spelled backwards).")
    return {"kind": "object", "messages": [{"role": "user", "content": user}], "expect": {"json": want}}


def gen_state(rng, i):
    reg = {r: rng.randint(1, 9) for r in "abc"}
    lines = [f"Registers start at a = {reg['a']}, b = {reg['b']}, c = {reg['c']}."]
    for s in range(rng.randint(6, 9)):
        op = rng.choice(["add", "sub", "mul", "swap", "inc"])
        x, y = rng.sample("abc", 2)
        if op == "add":
            reg[x] += reg[y]
            text = f"add {y} to {x}"
        elif op == "sub":
            reg[x] -= reg[y]
            text = f"subtract {y} from {x}"
        elif op == "mul":
            k = rng.randint(2, 3)
            reg[x] *= k
            text = f"multiply {x} by {k}"
        elif op == "swap":
            reg[x], reg[y] = reg[y], reg[x]
            text = f"swap {x} and {y}"
        else:
            k = rng.randint(1, 9)
            reg[x] += k
            text = f"add {k} to {x}"
        lines.append(f"Step {s + 1}: {text}.")
    r = rng.choice("abc")
    user = "\n".join(lines) + f"\nWhat is the final value of register {r}? {ANSWER_INT}"
    return {"kind": "registers", "messages": [{"role": "user", "content": user}], "expect": {"int": reg[r]}}


CODE = [
    "def f(n):\n    total = {a}\n    for i in range(n):\n        if i % {m} == 0:\n            total += i * {k}\n"
    "        else:\n            total -= {d}\n    return total\n\nprint(f({n}))\n",
    "def f(xs):\n    out = []\n    for x in xs:\n        if x > {t}:\n            out.append(x - {d})\n"
    "        else:\n            out.insert(0, x * {k})\n    return out[{idx}] + len(out)\n\nprint(f({xs}))\n",
    "def f(s):\n    counts = {{}}\n    for ch in s:\n        counts[ch] = counts.get(ch, 0) + {k}\n"
    "    return max(counts.values()) * {m} + len(counts)\n\nprint(f(\"{s}\"))\n",
]


def gen_code(rng, i):
    t = i % len(CODE)
    xs = [rng.randint(0, 20) for _ in range(rng.randint(4, 7))]
    src = CODE[t].format(a=rng.randint(0, 9), m=rng.randint(2, 4), k=rng.randint(2, 5), d=rng.randint(1, 6),
                         n=rng.randint(5, 12), t=rng.randint(5, 15), xs=xs, idx=rng.randint(0, len(xs) - 1),
                         s="".join(rng.choice("abcde") for _ in range(rng.randint(6, 12))))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src, "<generated>", "exec"), {})  # our own template, not model output
    user = f"What does this Python program print?\n\n```python\n{src}```\n\n{ANSWER_INT}"
    return {"kind": f"template{t}", "messages": [{"role": "user", "content": user}],
            "expect": {"int": int(buf.getvalue().strip())}}


def filler(rng, chars):
    out, n = [], 0
    while n < chars:
        s = f"The {rng.choice(ADJ)} {rng.choice(NOUN)} {rng.choice(VERB)} the {rng.choice(NOUN)} near the " \
            f"{rng.choice(PLACE)}."
        out.append(s)
        n += len(s) + 1
    return out


def gen_cliff(rng, tokens, used):
    def tag():
        while True:
            t = f"TAG-{rng.randint(1000, 9999)}"
            if t not in used:
                used.add(t)
                return t
    objs = rng.sample(OBJECTS, 3)
    sents = filler(rng, int(tokens * CHARS_PER_TOKEN))
    plants, want, distract = [], [], []
    for obj, (d_rev, d_cur, d_ign) in zip(objs, DEPTHS):
        old, cur, ign = tag(), tag(), tag()
        want.append(cur)
        distract += [old, ign]
        plants += [(d_rev, f"Catalogue note: the tag for the {obj} was {old}. That tag has been revoked."),
                   (d_cur, f"Catalogue note: the current tag for the {obj} is {cur}."),
                   (d_ign, f"Draft line, ignore it: the tag for the {obj} is {ign}.")]
    for depth, line in sorted(plants, reverse=True):
        sents.insert(round(depth * len(sents)), line)
    q = (f"Using only the document above, give the current, valid tag for the {objs[0]}, the {objs[1]} and the "
         f"{objs[2]}. Revoked tags and draft lines marked ignore are not valid. End with one last line of the "
         f"form 'Answer: TAG-0000, TAG-0000, TAG-0000' in that order.")
    return {"kind": "tags", "target_tokens": tokens,
            "messages": [{"role": "user", "content": "Document:\n\n" + " ".join(sents) + "\n\n" + q}],
            "expect": {"tags": want, "distractors": distract}}


def correct_reply(item):
    e = item["expect"]
    if "calls" in e:
        return {"content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {
            "name": c["name"], "arguments": json.dumps(c["arguments"])}} for i, c in enumerate(e["calls"])]}
    if "json" in e:
        return {"content": json.dumps(e["json"])}
    if "int" in e:
        return {"content": f"Working it through step by step.\nAnswer: {e['int']}"}
    return {"content": "The current tags are below.\nAnswer: " + ", ".join(e["tags"])}


def make_controls(items):
    first = {}
    for it in items:
        first.setdefault(it["track"], it)
    ctl = [{"id": f"control-correct-{t}", "item": it["id"], "reply": correct_reply(it), "must": True}
           for t, it in first.items()]
    if "strict_json" in first:
        it = first["strict_json"]
        ctl.append({"id": "control-fenced-json", "item": it["id"], "must": False,
                    "reply": {"content": "```json\n" + json.dumps(it["expect"]["json"]) + "\n```"}})
    if "tool_call" in first:
        it = first["tool_call"]
        c = it["expect"]["calls"][0]
        leak = "<tool_call>\n" + json.dumps({"name": c["name"], "arguments": c["arguments"]}) + "\n</tool_call>"
        ctl.append({"id": "control-leaked-tool-tag", "item": it["id"], "must": False, "reply": {"content": leak}})
        both = dict(correct_reply(it), content=leak)
        ctl.append({"id": "control-leak-beside-call", "item": it["id"], "must": False, "reply": both})
    for t in ("state_machine", "code_trace"):
        if t in first:
            it = first[t]
            ctl.append({"id": f"control-wrong-int-{t}", "item": it["id"], "must": False,
                        "reply": {"content": f"Answer: {it['expect']['int'] + 1}"}})
    if "context_cliff" in first:
        it = first["context_cliff"]
        e = it["expect"]
        for k, d in (("revoked", e["distractors"][0]), ("ignored", e["distractors"][1])):
            ctl.append({"id": f"control-{k}-tag", "item": it["id"], "must": False,
                        "reply": {"content": "Answer: " + ", ".join([d] + e["tags"][1:])}})
    return ctl


def canonical_sha(suite):
    body = {k: v for k, v in suite.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def generate(seed, n=12, lengths=(4096, 16384, 65536), cliff_per_length=3):
    rng = random.Random(seed)
    items = []
    for track, gen in (("tool_call", gen_tool), ("strict_json", gen_json), ("state_machine", gen_state),
                       ("code_trace", gen_code)):
        for i in range(n):
            items.append(dict({"id": f"{track}-{i:03d}", "track": track}, **gen(rng, i)))
    used = set()
    for L in lengths:
        for j in range(cliff_per_length):
            items.append(dict({"id": f"context_cliff-{L}-{j}", "track": "context_cliff"}, **gen_cliff(rng, L, used)))
    suite = {"format": "capability-suite-v1", "seed": seed,
             "params": {"n": n, "context_tokens": list(lengths), "cliff_per_length": cliff_per_length,
                        "chars_per_token": CHARS_PER_TOKEN},
             "items": items, "controls": make_controls(items)}
    suite["sha256"] = canonical_sha(suite)
    return suite


def load_suite(path):
    s = json.loads(Path(path).read_text())
    if s.get("format") != "capability-suite-v1" or "sha256" not in s:
        raise SuiteError(f"{path}: not a capability suite")
    if canonical_sha(s) != s["sha256"]:
        raise SuiteError(f"{path}: content does not match its sha256; regenerate it, never edit it")
    return s


# ---------- grading ----------

def same(want, got):
    """Equality that keeps JSON types apart: 1 is not 1.0, True is not 1, "3" is not 3."""
    if isinstance(want, bool) or isinstance(got, bool):
        return type(want) is type(got) and want == got
    if isinstance(want, int):
        return type(got) is int and want == got
    if isinstance(want, float):
        return isinstance(got, (int, float)) and abs(want - got) < 1e-9
    if isinstance(want, dict):
        return isinstance(got, dict) and want.keys() == got.keys() and all(same(want[k], got[k]) for k in want)
    if isinstance(want, list):
        return isinstance(got, list) and len(want) == len(got) and all(same(a, b) for a, b in zip(want, got))
    return type(want) is type(got) and want == got


def last_answer(text):
    """Text after the last 'Answer:' line, allowing markdown bold or a heading mark in front."""
    found = None
    for ln in (text or "").splitlines():
        m = re.match(r"^[\s*#>_-]*answer\s*:\s*\**\s*(.*)$", ln, re.I)
        if m:
            found = m.group(1).strip()
    return found


def grade(item, reply):
    """(correct, why) for one reply {"content", "tool_calls", "finish_reason"}."""
    if reply.get("finish_reason") == "length":
        return False, "truncated"
    content = reply.get("content") or ""
    e = item["expect"]
    if "calls" in e:
        if LEAK.search(content):
            return False, "tool tag leaked into content"
        calls = []
        for c in reply.get("tool_calls") or []:
            f = c.get("function", {})
            args = f.get("arguments")
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                return False, "arguments are not JSON"
            calls.append({"name": f.get("name"), "arguments": args})
        if len(calls) != len(e["calls"]):
            return False, f"{len(calls)} calls, want {len(e['calls'])}"
        want = list(e["calls"])
        for c in calls:
            hit = next((w for w in want if w["name"] == c["name"] and same(w["arguments"], c["arguments"])), None)
            if hit is None:
                return False, f"unexpected call {c['name']} {json.dumps(c['arguments'])[:80]}"
            if not e.get("any_order") and hit is not want[0]:
                return False, "calls out of order"
            want.remove(hit)
        return True, ""
    if "json" in e:
        s = content.strip()
        if s.startswith("```") or "```" in s:
            return False, "markdown fence"
        try:
            got = json.loads(s)
        except json.JSONDecodeError:
            return False, "not bare JSON"
        return (True, "") if same(e["json"], got) else (False, "wrong values")
    ans = last_answer(content)
    if ans is None:
        return False, "no answer line"
    if "int" in e:
        m = re.fullmatch(r"\**\s*(-?\d+)\s*\**\.?", ans)
        if not m:
            return False, "answer is not an integer"
        return (True, "") if int(m.group(1)) == e["int"] else (False, f"got {m.group(1)}")
    tags = re.findall(r"TAG-\d{4}", ans)
    if any(t in e["distractors"] for t in tags):
        return False, "named a revoked or ignored tag"
    return (True, "") if tags == e["tags"] else (False, f"got {tags}")


def check_controls(suite):
    items = {it["id"]: it for it in suite["items"]}
    bad = []
    for c in suite["controls"]:
        ok, why = grade(items[c["item"]], c["reply"])
        if ok != c["must"]:
            bad.append(f"{c['id']} graded {'right' if ok else 'wrong'} ({why})")
    return bad


# ---------- run ----------

def http_json(url, body=None, timeout=60):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def cmd_run(a):
    suite = load_suite(a.suite)
    base = a.base_url.rstrip("/")
    model = a.model or http_json(f"{base}/v1/models")["data"][0]["id"]
    extra = json.loads(a.extra_body) if a.extra_body else {}
    settings = {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "min_p": a.min_p,
                "seed": a.seed, "max_tokens": a.max_tokens, "extra_body": extra}
    out = Path(a.out)
    done = set()
    if out.exists():
        for ln in out.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("suite_sha256") != suite["sha256"]:
                    raise SuiteError(f"{out} holds replies to another suite; use a new --out")
                if "error" not in r:
                    done.add(r["id"])
    todo = [it for it in suite["items"] if it["id"] not in done]
    lock = threading.Lock()

    def ask(it):
        body = {"model": model, "messages": it["messages"], "stream": False,
                **{k: v for k, v in settings.items() if k != "extra_body"}, **extra}
        if it.get("tools"):
            body.update(tools=it["tools"], tool_choice="auto")
        rec = {"id": it["id"], "suite_sha256": suite["sha256"], "model": model, "settings": settings}
        t0 = time.time()
        try:
            j = http_json(f"{base}/v1/chat/completions", body, a.timeout)
            ch = j["choices"][0]
            msg = ch.get("message", {})
            rec.update(reply={k: msg.get(k) for k in ("content", "reasoning_content", "tool_calls")},
                       finish_reason=ch.get("finish_reason"), usage=j.get("usage"))
        except Exception as ex:  # keep going; the error is saved and the item re-asked on resume
            rec["error"] = f"{type(ex).__name__}: {ex}"[:300]
        rec["seconds"] = round(time.time() - t0, 3)
        with lock, out.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(max(1, a.streams)) as ex:
        list(ex.map(ask, todo))
    print(f"CAPABILITY_SUITE: RAN items={len(todo)} skipped={len(done)} model={model} out={out}")
    return 0


# ---------- score ----------

def score(suite, replies):
    bad = check_controls(suite)
    if bad:
        return {"verdict": "CONTROL_FAILED", "controls_failed": bad}
    latest = {}
    for r in replies:
        if r.get("suite_sha256") != suite["sha256"]:
            raise SuiteError(f"reply {r.get('id')} comes from suite {str(r.get('suite_sha256'))[:12]}, "
                             f"not {suite['sha256'][:12]}")
        if r["id"] not in latest or "error" in latest[r["id"]]:
            latest[r["id"]] = r
    settings = {json.dumps(r.get("settings"), sort_keys=True) for r in latest.values()}
    if len(settings) > 1:
        raise SuiteError("replies were made with different settings; re-run with one setting")
    rows, missing, errors = [], 0, 0
    for it in suite["items"]:
        r = latest.get(it["id"])
        if r is None:
            missing += 1
            continue
        usage = r.get("usage") or {}
        if "error" in r:
            errors += 1
            ok, why = False, "request error: " + r["error"][:80]
        else:
            ok, why = grade(it, dict(r["reply"], finish_reason=r.get("finish_reason")))
        rows.append({"id": it["id"], "track": it["track"], "correct": ok, "why": why,
                     "finish": r.get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
                     "completion_tokens": usage.get("completion_tokens"), "target_tokens": it.get("target_tokens")})
    tracks = {}
    for t in TRACKS:
        tr = [x for x in rows if x["track"] == t]
        if tr:
            c = sum(x["correct"] for x in tr)
            tracks[t] = {"n": len(tr), "correct": c, "acc": round(c / len(tr), 4),
                         "truncated": sum(x["why"] == "truncated" for x in tr),
                         "errors": sum(x["why"].startswith("request error") for x in tr)}
    ctx, longest = [], None
    for L in suite["params"]["context_tokens"]:
        tr = [x for x in rows if x["track"] == "context_cliff" and x["target_tokens"] == L]
        if not tr:
            continue
        pt = [x["prompt_tokens"] for x in tr if x["prompt_tokens"]]
        ctx.append({"target_tokens": L, "n": len(tr), "passed": all(x["correct"] for x in tr),
                    "correct": sum(x["correct"] for x in tr), "prompt_tokens_max": max(pt) if pt else None})
    for c in ctx:
        if not c["passed"]:
            break
        longest = c["prompt_tokens_max"] or c["target_tokens"]
    n = len(rows)
    verdict = "INCOMPLETE" if missing or errors else "SCORED"
    return {"verdict": verdict, "suite_sha256": suite["sha256"],
            "settings": json.loads(settings.pop()) if settings else None,
            "model": next((r.get("model") for r in latest.values()), None),
            "overall": {"n": n, "correct": sum(x["correct"] for x in rows),
                        "acc": round(sum(x["correct"] for x in rows) / n, 4) if n else None,
                        "macro_acc": round(statistics.mean(v["acc"] for v in tracks.values()), 4) if tracks else None},
            "tracks": tracks, "context": ctx, "longest_context_passed": longest,
            "missing": missing, "errors": errors, "items": rows}


def read_jsonl(path):
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


def cmd_score(a):
    suite = load_suite(a.suite)
    res = score(suite, read_jsonl(a.replies))
    if res["verdict"] == "CONTROL_FAILED":
        for b in res["controls_failed"]:
            print(json.dumps({"control_failed": b}))
        print(f"CAPABILITY_SUITE: CONTROL_FAILED {len(res['controls_failed'])} controls; the grader is not trusted")
        return 2
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    if a.outcomes_dir:
        d = Path(a.outcomes_dir)
        d.mkdir(parents=True, exist_ok=True)
        for t in res["tracks"]:
            with (d / f"{a.tag}-{t}.jsonl").open("w") as f:
                for x in res["items"]:
                    if x["track"] == t:
                        f.write(json.dumps({"id": x["id"], "correct": x["correct"], "track": t,
                                            "suite_sha256": res["suite_sha256"]}) + "\n")
    for t, v in res["tracks"].items():
        print(json.dumps(dict({"track": t}, **v)))
    tr = " ".join(f"{t}={100 * v['acc']:.1f}%" for t, v in res["tracks"].items())
    o = res["overall"]
    print(f"CAPABILITY_SUITE: {res['verdict']} overall={100 * (o['acc'] or 0):.1f}% {tr} "
          f"longest_context={res['longest_context_passed']} missing={res['missing']} errors={res['errors']}")
    return 0 if res["verdict"] == "SCORED" else 3


# ---------- compare ----------

def compare(ra, rb, collapse_points=20.0):
    if ra["suite_sha256"] != rb["suite_sha256"]:
        raise SuiteError(f"different suites: {ra['suite_sha256'][:12]} vs {rb['suite_sha256'][:12]}")
    if ra["settings"] != rb["settings"]:
        raise SuiteError("different settings between arms; hold every non-pack variable fixed")
    ia = {x["id"]: x["correct"] for x in ra["items"]}
    ib = {x["id"]: x["correct"] for x in rb["items"]}
    tracks, collapsed = [], []
    for t in TRACKS:
        ids = [x["id"] for x in ra["items"] if x["track"] == t and x["id"] in ib]
        if not ids:
            continue
        ca, cb = sum(ia[i] for i in ids), sum(ib[i] for i in ids)
        d = round(100 * (cb - ca) / len(ids), 2)
        row = {"track": t, "items": len(ids), "acc_a": round(ca / len(ids), 4), "acc_b": round(cb / len(ids), 4),
               "delta_points": d, "only_a": sum(ia[i] and not ib[i] for i in ids),
               "only_b": sum(ib[i] and not ia[i] for i in ids), "collapse": d <= -collapse_points}
        if row["collapse"]:
            collapsed.append(t)
        tracks.append(row)
    la, lb = ra["longest_context_passed"] or 0, rb["longest_context_passed"] or 0
    cliff_moved = lb < la and not ("context_cliff" in collapsed)
    if cliff_moved:
        collapsed.append("context_cliff (longest context)")
    return {"tracks": tracks, "collapsed": collapsed, "longest_context": [la, lb],
            "overall": [ra["overall"]["acc"], rb["overall"]["acc"]]}


def cmd_compare(a):
    na, nb = a.names
    res = compare(json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text()), a.collapse_points)
    for row in res["tracks"]:
        print(json.dumps(row))
    print(json.dumps({"overall_acc": {na: res["overall"][0], nb: res["overall"][1]},
                      "longest_context": {na: res["longest_context"][0], nb: res["longest_context"][1]}}))
    verdict = "COLLAPSE" if res["collapsed"] else "NO_COLLAPSE"
    print(f"CAPABILITY_SUITE: {verdict} {nb} vs {na} collapsed={res['collapsed']} "
          f"overall={res['overall'][0]}->{res['overall'][1]} (significance: pair_compare.py tasks on the outcomes)")
    return 1 if res["collapsed"] else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write a frozen suite with its sha256")
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--n", type=int, default=12, help="items per track (tool_call cycles its three kinds)")
    g.add_argument("--context-tokens", default="4096,16384,65536", help="comma list of document lengths")
    g.add_argument("--cliff-per-length", type=int, default=3)
    r = sub.add_parser("run", help="ask an endpoint every item with fixed sampling")
    r.add_argument("--suite", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--base-url", default="http://localhost:8000")
    r.add_argument("--model", help="default: first id from /v1/models")
    r.add_argument("--extra-body", help="JSON merged into every request, e.g. a thinking switch")
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--top-p", type=float, default=1.0)
    r.add_argument("--top-k", type=int, default=0, help="0 = off on engines that read it so; check yours")
    r.add_argument("--min-p", type=float, default=0.0)
    r.add_argument("--seed", type=int, default=1234)
    r.add_argument("--max-tokens", type=int, default=2048)
    r.add_argument("--streams", type=int, default=4)
    r.add_argument("--timeout", type=float, default=1800)
    s = sub.add_parser("score", help="grade replies exactly, after the grader controls")
    s.add_argument("--suite", required=True)
    s.add_argument("--replies", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--outcomes-dir", help="write <tag>-<track>.jsonl for pair_compare.py tasks")
    s.add_argument("--tag", default="arm")
    c = sub.add_parser("compare", help="per-track collapses between two score files of one suite")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--names", nargs=2, default=["a", "b"])
    c.add_argument("--collapse-points", type=float, default=20.0)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "generate":
            lengths = tuple(int(x) for x in a.context_tokens.split(",") if x.strip())
            suite = generate(a.seed, a.n, lengths, a.cliff_per_length)
            bad = check_controls(suite)
            if bad:
                print(f"CAPABILITY_SUITE: CONTROL_FAILED {bad}")
                return 2
            Path(a.out).write_text(json.dumps(suite) + "\n")
            print(f"CAPABILITY_SUITE: GENERATED items={len(suite['items'])} controls={len(suite['controls'])} "
                  f"sha256={suite['sha256']}")
            return 0
        if a.cmd == "run":
            return cmd_run(a)
        if a.cmd == "score":
            return cmd_score(a)
        return cmd_compare(a)
    except (SuiteError, OSError, json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"CAPABILITY_SUITE: ERROR {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
