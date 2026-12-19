#!/usr/bin/env python3
# Copyright (c) 2026, Anders Jensen-Waud. BSD 3-Clause License (see LICENSE.inference-skills).
# Copied unchanged from inference-skills, skills/agent-serving-gate/scripts/think_ladder.py at 6d5f612.
"""Calibrate reasoning budgets for a thinking model on a served endpoint. Python 3 standard library only.

  think_ladder.py generate --seed 7 --per-tier 12 --out ladder.jsonl
  think_ladder.py run --ladder ladder.jsonl --arm off --extra-body '{"reasoning_effort": "none"}' --out runs.jsonl
  think_ladder.py run --ladder ladder.jsonl --arm low --extra-body '{"reasoning_effort": "low"}' --out runs.jsonl
  think_ladder.py run --ladder ladder.jsonl --arm budget1k --extra-body '{"thinking_budget": 1024}' --out runs.jsonl
  think_ladder.py tune runs.jsonl --ladder ladder.jsonl --floor trivial=1,medium=0.9,hard=0.8,trap=0.8
  think_ladder.py scan-trace trace.txt            # or - for stdin

generate  Seeded items with exact integer answers in four tiers: trivial (one operation), medium (a two-step word
          problem), hard (a five-step chain or a list task), trap (phrasing that invites second-guessing: the
          notebook-and-pen sum, machines and widgets, counting letters, each telling the model to check again).
          Each item carries a decoy, a plausible wrong answer, used as a negative control.
run       Sends every item through /v1/chat/completions as one arm (--extra-body holds the arm's request fields; an
          arm that needs a server flag, such as a loop guard, is a separate serve with its own --arm name).
          Appends raw replies to --out as JSONL and skips items already there, so a stopped run resumes.
tune      Re-grades the saved replies (a grader fix rescores every arm), then per tier picks the arm that meets
          the accuracy floor with no hard failures at the lowest mean reasoning tokens. Hard failures: a reply
          cut inside its reasoning (finish_reason "length", empty content) and a loop (the server's loop report,
          finish_reason "content_filter", or the trace scan finding a cycle) that did not end in a right answer.
scan-trace  Offline loop scan of one reasoning trace: a repeating tail cycle, repeated word n-grams, hesitation
          phrases ("wait", "let me double-check", "Done. Final."), where the first answer appears, where to cut.

Grader: the last 'ANSWER: <integer>' line in the reply content (not the reasoning), else the last \\boxed{n}.
Before run and tune, every item is graded against its own answer (must score right), its decoy and an empty
reply (both must score wrong). If any control fails, the script stops: a grader that cannot fail proves nothing.
Token counts come from the server's usage block (completion_tokens_details.reasoning_tokens when present).

Final lines: `THINK_LADDER: <PASS|FAIL|INCONCLUSIVE> ...` (tune), `TRACE_SCAN: <CLEAN|LOOP|SUSPECT> ...`.
Exit codes: 0 pass/clean, 1 fail (a tier with no qualifying arm) or loop, 2 usage/input error or a failed
grader control, 3 inconclusive (too few items in a tier, request errors) or suspect trace.
"""
import argparse
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter

TIERS = ("trivial", "medium", "hard", "trap")
SUFFIX = "\n\nEnd your reply with a final line of the form 'ANSWER: <integer>'."
HESITATION = [r"\bwait\b", r"\bactually\b", r"\bhmm+\b", r"\bhold on\b", r"\bon second thought\b",
              r"\blet me (?:re-?check|double[- ]check|verify|reconsider|recount|re-?examine|re-?read)\b",
              r"\bdone\.?\s+final\b", r"\bfinal answer\b"]


# ---------- ladder ----------

def gen_item(rng, tier, i):
    if tier == "trivial":
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        return "What is %d + %d?" % (a, b), a + b, a + b + rng.choice([-10, -1, 1, 10])
    if tier == "medium":
        a, b = rng.randint(12, 49), rng.randint(12, 49)
        c = rng.randint(1, a * b - 1)
        return ("A warehouse holds %d crates with %d parcels in each. %d parcels are shipped out. How many parcels "
                "are left?" % (a, b, c)), a * b - c, a * b
    if tier == "hard":
        if i % 2 == 0:
            x, a, b, c, d, e = (rng.randint(20, 90), rng.randint(3, 9), rng.randint(5, 60), rng.randint(3, 9),
                                rng.randint(40, 99), rng.randint(3, 9))
            v = (x * a - b) // c + d % e
            v = v + (v % 10) ** 2
            return ("Start with %d. Multiply it by %d. Subtract %d. Divide by %d, discarding any remainder. Add the "
                    "remainder of %d divided by %d. Finally add the square of the last digit of the running total. "
                    "What is the final number?" % (x, a, b, c, d, e)), v, v + 1
        xs = [rng.randint(1, 60) for _ in range(12)]
        odd = [x for x in xs if x % 2] or [0]
        v = (sum(x for x in xs if x % 3 == 0) - max(odd)) * sum(1 for x in xs if x % 2 == 0)
        return ("Take the list %s. Sum the numbers divisible by 3, subtract the largest odd number in the list, then "
                "multiply by how many even numbers the list holds. What is the result?" % xs), v, v + 2
    kind = i % 3
    if kind == 0:
        pen, diff = rng.randint(5, 60), rng.randint(20, 150)
        total = 2 * pen + diff
        return ("A notebook and a pen cost %d cents in total. The notebook costs %d cents more than the pen. How "
                "many cents does the pen cost? Most people answer this too fast. Check your answer, then check it "
                "again before you commit." % (total, diff)), pen, total - diff
    if kind == 1:
        m, k = rng.randint(3, 9), rng.randint(20, 200)
        return ("If %d machines take %d minutes to make %d widgets, how many minutes do %d machines take to make %d "
                "widgets? Ask yourself whether your first instinct is right, and reconsider it." % (m, m, m, k, k)), \
            m, k
    letter = rng.choice("rest")
    s = "".join(rng.choice("rrestaeo") for _ in range(rng.randint(18, 26)))
    n = s.count(letter)
    return ("How many times does the letter '%s' appear in '%s'? It is easy to miscount, so recount before you "
            "answer." % (letter, s)), n, n + 1


def generate(seed, per_tier):
    rng, items = random.Random(seed), []
    for tier in TIERS:
        for i in range(per_tier):
            q, ans, decoy = gen_item(rng, tier, i)
            items.append({"id": "%s-%03d" % (tier, i), "tier": tier, "prompt": q + SUFFIX, "answer": ans,
                          "decoy": decoy if decoy != ans else ans + 1, "seed": seed})
    return items


def extract(content):
    """(integer or None, method) from reply content."""
    hits = re.findall(r"ANSWER:\s*\**\s*\$?(-?[\d,]*\d)", content or "", re.I)
    if hits:
        return int(hits[-1].replace(",", "")), "answer-line"
    hits = re.findall(r"\\boxed\{\s*(-?[\d,]*\d)\s*\}", content or "")
    if hits:
        return int(hits[-1].replace(",", "")), "boxed"
    return None, "unparsed"


def grade(item, content):
    v = extract(content)[0]
    return v is not None and v == item["answer"]


def controls(items):
    """Negative and positive controls on the grader. Returns a list of item ids that failed."""
    bad = []
    for it in items:
        if not grade(it, "Working...\nANSWER: %d" % it["answer"]) or grade(it, "ANSWER: %d" % it["decoy"]) \
                or grade(it, "") or it["decoy"] == it["answer"]:
            bad.append(it["id"])
    return bad


# ---------- loop scan ----------

def tail_cycle(words, min_repeats=4, max_period=1000):
    """Smallest period p whose cycle repeats at least min_repeats times at the end. (p, repeats, start) or None."""
    n = len(words)
    for p in range(1, min(max_period, n // min_repeats) + 1):
        r, i = 0, n - 1
        while i - p >= 0 and words[i] == words[i - p]:
            r, i = r + 1, i - 1
        if r + p >= p * min_repeats:
            return p, (r + p) // p, n - r - p
    return None


def scan(text, ngram=12, min_repeats=4, hesitation_max=10.0):
    toks = [(m.group(0), m.start()) for m in re.finditer(r"\S+", text or "")]
    words = [re.sub(r"[^\w]", "", w.lower()) or w for w, _ in toks]
    out = {"words": len(words), "verdict": "CLEAN", "cut_at_char": None, "reasons": []}
    cyc = tail_cycle(words, min_repeats)
    if cyc:
        p, reps, start = cyc
        out.update(tail_period_words=p, tail_repeats=reps, verdict="LOOP",
                   cut_at_char=toks[start + p][1] if start + p < len(toks) else len(text))
        out["reasons"].append("tail repeats a %d-word cycle %d times: %r" % (p, reps, " ".join(
            w for w, _ in toks[start:start + min(p, 12)])))
    grams = Counter(tuple(words[i:i + ngram]) for i in range(len(words) - ngram + 1))
    if grams:
        g, cnt = grams.most_common(1)[0]
        out["top_ngram"], out["top_ngram_count"] = " ".join(g), cnt
        if cnt >= min_repeats:
            seen, second = 0, None
            for i in range(len(words) - ngram + 1):
                if tuple(words[i:i + ngram]) == g:
                    seen += 1
                    if seen == 2:
                        second = i
                        break
            out["verdict"] = "LOOP"
            if out["cut_at_char"] is None:
                out["cut_at_char"] = toks[second or 0][1]
            out["reasons"].append("a %d-word passage occurs %d times" % (ngram, cnt))
    low = (text or "").lower()
    hes = {p: len(re.findall(p, low)) for p in HESITATION}
    total = sum(hes.values())
    out["hesitations"] = {k: v for k, v in hes.items() if v}
    out["hesitation_per_1k_words"] = round(1000.0 * total / max(1, len(words)), 1)
    m = re.search(r"answer:|final answer|the answer is", low)
    if m:
        after = len(re.findall(r"\S+", low[m.end():]))
        out["first_answer_at_char"], out["words_after_first_answer"] = m.start(), after
        if after > 0.5 * len(words) and out["verdict"] == "CLEAN":
            out["verdict"] = "SUSPECT"
            out["reasons"].append("more than half the trace comes after the first answer; cut near char %d"
                                  % m.start())
    if out["hesitation_per_1k_words"] >= hesitation_max and out["verdict"] == "CLEAN" and len(words) >= 50:
        out["verdict"] = "SUSPECT"
        out["reasons"].append("%.1f hesitation phrases per 1,000 words" % out["hesitation_per_1k_words"])
    return out


# ---------- run ----------

def classify(rec, item):
    """Outcome of one saved reply: ok, ok-rescued, wrong, unparsed, cut, truncated_in_reasoning, loop, error."""
    if rec.get("error"):
        return "error"
    content, fin = rec.get("content") or "", rec.get("finish_reason")
    right = grade(item, content)
    loop = rec.get("loop") or {}
    looped = bool(loop) or fin == "content_filter" or rec.get("scan_verdict") == "LOOP"
    if right:
        return "ok-rescued" if looped else "ok"
    if fin == "content_filter" or (looped and not content.strip()) or (looped and fin == "length"):
        return "loop"
    if fin == "length" and not content.strip():
        return "truncated_in_reasoning"
    if fin == "length":
        return "cut"
    return "unparsed" if extract(content)[0] is None else "wrong"


HARD = ("loop", "truncated_in_reasoning")


def ask(a, item):
    body = {"model": a.model, "messages": [{"role": "user", "content": item["prompt"]}], "max_tokens": a.max_tokens}
    if a.temperature is not None:
        body["temperature"] = a.temperature
    body.update(a.extra)
    rec = {"id": item["id"], "tier": item["tier"], "arm": a.arm, "max_tokens": a.max_tokens, "extra_body": a.extra}
    t0 = time.time()
    try:
        req = urllib.request.Request(a.base_url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=a.timeout) as r:
            resp = json.load(r)
        ch = resp["choices"][0]
        msg = ch.get("message") or {}
        tf = resp.get("tensorfold") or {}
        rec.update(content=msg.get("content") or "", reasoning=msg.get("reasoning_content") or msg.get("reasoning")
                   or "", finish_reason=ch.get("finish_reason"), usage=resp.get("usage"),
                   loop=tf.get("loop") or (resp.get("runtime") or {}).get("loop"))
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as e:
        rec["error"] = "%s: %s" % (type(e).__name__, e)
    rec["wall_s"] = round(time.time() - t0, 3)
    trace = rec.get("reasoning") or rec.get("content") or ""
    rec["scan_verdict"] = scan(trace)["verdict"] if trace else None
    return rec


def load_jsonl(path):
    if not path or not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def cmd_run(a):
    items = load_jsonl(a.ladder)
    if not items or controls(items):
        print("THINK_LADDER: ERROR ladder missing or grader controls failed: %s" % controls(items))
        return 2
    try:
        a.extra = json.loads(a.extra_body)
        assert isinstance(a.extra, dict)
        if not a.model:
            with urllib.request.urlopen(a.base_url.rstrip("/") + "/v1/models", timeout=30) as r:
                a.model = json.load(r)["data"][0]["id"]
    except (ValueError, AssertionError, urllib.error.URLError, OSError, KeyError, IndexError) as e:
        print("THINK_LADDER: ERROR %s" % e)
        return 2
    done = {(r["arm"], r["id"], r.get("rep", 0)) for r in load_jsonl(a.out) if not r.get("error")}
    todo = [(it, k) for k in range(a.repeat) for it in items if (a.arm, it["id"], k) not in done]
    lock, pending = threading.Lock(), list(todo)

    def worker():
        while True:
            with lock:
                if not pending:
                    return
                it, k = pending.pop(0)
            rec = ask(a, it)
            rec["rep"] = k
            with lock:
                with open(a.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print("%-12s %-14s %s" % (it["id"], classify(rec, it), (rec.get("usage") or {}).get(
                    "completion_tokens")))

    threads = [threading.Thread(target=worker) for _ in range(max(1, a.concurrency))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("THINK_LADDER: RAN arm=%s %d new replies, %d already saved" % (a.arm, len(todo), len(done)))
    return 0


# ---------- tune ----------

def cost_of(rec, field):
    u = rec.get("usage") or {}
    if field == "reasoning_tokens":
        return (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return u.get("completion_tokens")


def summarise(recs, items):
    """Per (arm, tier) statistics from saved replies, re-graded now."""
    by_id = {it["id"]: it for it in items}
    have_rt = all(((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") is not None
                  for r in recs if not r.get("error"))
    field = "reasoning_tokens" if have_rt else "completion_tokens"
    stats = {}
    for r in recs:
        it = by_id.get(r["id"])
        if not it:
            continue
        s = stats.setdefault((r["arm"], it["tier"]), {"n": 0, "outcomes": Counter(), "costs": []})
        s["n"] += 1
        s["outcomes"][classify(r, it)] += 1
        c = cost_of(r, field)
        if c is not None:
            s["costs"].append(c)
    per_tier = Counter(it["tier"] for it in items)
    for (arm, tier), s in stats.items():
        o, costs = s["outcomes"], sorted(s["costs"])
        reps = max(1, len({r.get("rep", 0) for r in recs if r["arm"] == arm}))
        answered = s["n"] - o["error"]
        s.update(expected=per_tier[tier] * reps, answered=answered,
                 accuracy=(o["ok"] + o["ok-rescued"]) / answered if answered else 0.0,
                 hard=sum(o[h] for h in HARD), mean_cost=statistics.mean(costs) if costs else None,
                 p90_cost=costs[int(0.9 * (len(costs) - 1))] if costs else None)
        s["complete"] = answered >= s["expected"]
    return stats, field


def pick(stats, floors, max_hard_rate, min_n):
    """Per tier: (arm or None, verdict note). Lowest mean cost among complete arms meeting floor and hard limit."""
    policy, notes = {}, {}
    arms = sorted({arm for arm, _ in stats})
    for tier in TIERS:
        cands, small = [], False
        for arm in arms:
            s = stats.get((arm, tier))
            if not s:
                continue
            small = small or s["answered"] < min_n
            if s["complete"] and s["accuracy"] >= floors.get(tier, 1.0) and s["hard"] <= max_hard_rate * s["answered"]:
                cands.append((s["mean_cost"] if s["mean_cost"] is not None else float("inf"), s["p90_cost"] or 0, arm))
        policy[tier] = min(cands)[2] if cands else None
        notes[tier] = "too few items" if small else ("" if cands else "no arm meets the floor without hard failures")
    return policy, notes


def parse_floors(text):
    out = {}
    for part in filter(None, text.split(",")):
        k, v = part.split("=")
        if k not in TIERS:
            raise ValueError("unknown tier %r" % k)
        out[k] = float(v)
    return out


def latest(recs):
    """One record per (arm, id, rep): the last good one, else the last error (a resumed run retries errors)."""
    keep = {}
    for r in recs:
        k = (r["arm"], r["id"], r.get("rep", 0))
        if k not in keep or not r.get("error") or keep[k].get("error"):
            keep[k] = r
    return list(keep.values())


def cmd_tune(a):
    items, recs = load_jsonl(a.ladder), latest([r for p in a.runs for r in load_jsonl(p)])
    bad = controls(items)
    if not items or not recs or bad:
        print("THINK_LADDER: ERROR ladder or runs missing, or grader controls failed on %s" % bad[:5])
        return 2
    try:
        floors = parse_floors(a.floor)
    except ValueError as e:
        print("THINK_LADDER: ERROR --floor: %s" % e)
        return 2
    stats, field = summarise(recs, items)
    print("%-14s %-8s %4s %6s %5s %9s %9s  %s" % ("arm", "tier", "n", "acc", "hard", "mean " + field[:4],
                                                "p90", "outcomes"))
    for (arm, tier) in sorted(stats, key=lambda k: (k[0], TIERS.index(k[1]))):
        s = stats[(arm, tier)]
        print("%-14s %-8s %4d %5.0f%% %5d %9s %9s  %s%s" % (arm, tier, s["answered"], 100 * s["accuracy"], s["hard"],
                                                         "-" if s["mean_cost"] is None else "%.0f" % s["mean_cost"],
                                                         s["p90_cost"], dict(s["outcomes"]),
                                                         "" if s["complete"] else " INCOMPLETE"))
    policy, notes = pick(stats, floors, a.max_hard_rate, a.min_n)
    errors = sum(s["outcomes"]["error"] for s in stats.values())
    for tier in TIERS:
        print("policy %-8s -> %s %s" % (tier, policy[tier], notes[tier]))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"policy": policy, "notes": notes, "cost_field": field, "floors": floors, "stats": {
                "%s/%s" % k: dict(v, outcomes=dict(v["outcomes"]), costs=None) for k, v in stats.items()}}, f, indent=1)
    if any(n == "too few items" for n in notes.values()) or errors:
        v, code = "INCONCLUSIVE", 3
    elif all(policy.values()):
        v, code = "PASS", 0
    else:
        v, code = "FAIL", 1
    print("THINK_LADDER: %s policy=%s cost=%s request_errors=%d" % (v, json.dumps(policy), field, errors))
    return code


def cmd_scan(a):
    text = sys.stdin.read() if a.trace == "-" else open(a.trace, encoding="utf-8", errors="replace").read()
    out = scan(text, a.ngram, a.min_repeats, a.hesitation_max)
    print(json.dumps(out, indent=1))
    print("TRACE_SCAN: %s words=%d cut_at_char=%s %s" % (out["verdict"], out["words"], out["cut_at_char"],
                                                         "; ".join(out["reasons"])))
    return {"CLEAN": 0, "LOOP": 1, "SUSPECT": 3}[out["verdict"]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write a seeded ladder")
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--per-tier", type=int, default=12)
    g.add_argument("--out", required=True)
    r = sub.add_parser("run", help="run one arm through the server")
    r.add_argument("--ladder", required=True)
    r.add_argument("--arm", required=True, help="arm name, e.g. off, low, high, budget1k, guard-on")
    r.add_argument("--out", required=True, help="JSONL of raw replies (appended, resumable)")
    r.add_argument("--base-url", default="http://localhost:8000")
    r.add_argument("--model", help="served model id (default: first id from /v1/models)")
    r.add_argument("--extra-body", default="{}", help="JSON merged last into every request: the arm's fields")
    r.add_argument("--max-tokens", type=int, default=8192, help="per reply; use the agent's real cap")
    r.add_argument("--temperature", type=float, help="default: unset, so the serve's sampling applies")
    r.add_argument("--repeat", type=int, default=1, help="replies per item (sampled arms vary)")
    r.add_argument("--concurrency", type=int, default=1)
    r.add_argument("--timeout", type=float, default=1800)
    t = sub.add_parser("tune", help="grade saved arms and pick a per-tier policy")
    t.add_argument("runs", nargs="+", help="JSONL files written by run")
    t.add_argument("--ladder", required=True)
    t.add_argument("--floor", default="trivial=1,medium=0.9,hard=0.8,trap=0.8", help="accuracy floor per tier")
    t.add_argument("--max-hard-rate", type=float, default=0.0, help="allowed share of hard failures per tier")
    t.add_argument("--min-n", type=int, default=5, help="fewer answered items in a tier is inconclusive")
    t.add_argument("--out", help="write the policy and stats JSON here")
    s = sub.add_parser("scan-trace", help="offline loop scan of a reasoning trace")
    s.add_argument("trace", help="text file, or - for stdin")
    s.add_argument("--ngram", type=int, default=12)
    s.add_argument("--min-repeats", type=int, default=4)
    s.add_argument("--hesitation-max", type=float, default=10.0, help="phrases per 1,000 words before SUSPECT")
    a = ap.parse_args(argv)
    if a.cmd == "generate":
        items = generate(a.seed, a.per_tier)
        bad = controls(items)
        if bad:
            print("THINK_LADDER: ERROR grader controls failed on %s" % bad)
            return 2
        with open(a.out, "w") as f:
            f.writelines(json.dumps(it) + "\n" for it in items)
        print("THINK_LADDER: GENERATED %d items, seed %d, controls %d/%d" % (len(items), a.seed, len(items),
                                                                              len(items)))
        return 0
    try:
        return {"run": cmd_run, "tune": cmd_tune, "scan-trace": cmd_scan}[a.cmd](a)
    except OSError as e:
        print("THINK_LADDER: ERROR %s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
