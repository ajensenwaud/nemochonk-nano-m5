#!/usr/bin/env python3
"""Paired served task evals through an OpenAI-compatible chat endpoint: GSM8K, MMLU-Pro, HumanEval replies, and
the image tasks ChartQA and DocVQA.

  run_evals.py run    --task gsm8k --items results/evals/items --out results/evals --tag pack [--limit N]
  run_evals.py score  --task gsm8k --items results/evals/items --out results/evals --tag pack
  run_evals.py status --out results/evals
  run_evals.py paired-mean --pair A.jsonl B.jsonl --field anls --names src pack

run: asks every frozen item (items-<task>.json) with every sampling field set in every request, and appends the
  request and the server's whole response, one line an item, to OUT/replies/<tag>-<task>.jsonl as it arrives. It
  resumes: ids already answered are skipped, failed requests (an "error" field) are re-asked. It refuses to resume
  a file made with other settings. A progress line every --every replies counts truncations (finish "length").
score: re-parses the saved replies with the current parser (so a parser fix changes both arms at once), after
  checking the parser on controls (the gold answer line must score right; a wrong answer, a missing answer line
  and a truncated reply must score wrong). Writes OUT/outcomes/<tag>-<task>.jsonl ({"id", "correct", ...}, the
  format `pair_compare.py tasks` reads) and OUT/scores/<tag>-<task>.json (correct, truncated, unparsed, errors,
  tokens, settings). HumanEval is not executed here: score writes OUT/humaneval/<tag>-humaneval.jsonl
  ({"id", "got", "finish"}, the last fenced block) and a copy of items-humaneval.json for humaneval_exec.py, which
  runs in a network-less container (humaneval_docker.sh).
  ChartQA: relaxed accuracy (a number within 5 % of a label, else an exact match after lower-casing).
  DocVQA: ANLS per item (1 - normalised Levenshtein to the closest answer, 0 below 0.5); "correct" is an exact
  match after lower-casing and collapsing spaces (ANLS 1), so McNemar has a binary outcome; "anls" is kept for
  paired-mean.
status: one line per replies file: answered, errors, truncated, mean completion tokens.
paired-mean: the paired mean difference B - A of a per-item number (e.g. anls) on the ids both files share, with
  its standard error, a 95 % interval and the items where B is higher or lower.

Grading reads the reply content only, never the reasoning. A reply cut at max_tokens scores wrong.
Defaults are the NemoChonk card's sampling (temperature 1.0, top_p 1.0, min_p 0.005; top_k 0 = off, the card
names none), reasoning_effort "high" (the card's default, sent explicitly), seed 1234, and max_tokens 63488
(the serve's 65536 context minus 2048). Image tasks send the PNG as a data URL before the question; the logged
request holds the image's path and sha256 in place of the data.
"""
import argparse
import base64
import hashlib
import math
import json
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TASKS = ("gsm8k", "mmlu_pro", "humaneval", "chartqa", "docvqa")
VISION = ("chartqa", "docvqa")
LETTERS = "ABCDEFGHIJ"


# ---------- prompts ----------

def prompt(task: str, it: dict) -> str:
    if task == "gsm8k":
        return (f"Solve this problem.\n\n{it['question']}\n\n"
                "On the last line, write the final answer as 'Answer: <number>'.")
    if task == "mmlu_pro":
        opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(it["options"]))
        return (f"Answer this multiple-choice question about {it['category']}.\n\n{it['question']}\n\n{opts}\n\n"
                "On the last line, write the final answer as 'Answer: <letter>'.")
    if task == "chartqa":
        return (f"Look at the chart and answer the question.\n\nQuestion: {it['question']}\n\n"
                "On the last line, write the final answer as 'Answer: <answer>', where <answer> is a single number "
                "or a short phrase, without units.")
    if task == "docvqa":
        return (f"Read the document and answer the question.\n\nQuestion: {it['question']}\n\n"
                "On the last line, write the final answer as 'Answer: <answer>', copying the answer text as it "
                "appears in the document, as a short word or phrase.")
    return ("Complete the following Python function. Reply with the whole function, including any imports it needs, "
            f"in one ```python fenced block.\n\n```python\n{it['prompt']}```")


def messages(task: str, it: dict, items_dir: str) -> tuple:
    """(messages sent, messages logged): image tasks put the PNG first, as a data URL; the log keeps its path."""
    text = prompt(task, it)
    if task not in VISION:
        m = [{"role": "user", "content": text}]
        return m, m
    png = (Path(items_dir) / it["image"]).read_bytes()
    digest = hashlib.sha256(png).hexdigest()
    if digest != it["image_meta"]["png_sha256"]:
        raise SystemExit(f"{it['image']}: sha256 differs from the frozen item")
    url = "data:image/png;base64," + base64.b64encode(png).decode()

    def msg(u):
        return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}},
                                             {"type": "text", "text": text}]}]
    return msg(url), msg(f"{it['image']} sha256:{digest}")


# ---------- parsing ----------

ANSWER_LINE = re.compile(r"^[\s>#*_`]*(?:final\s+)?answer\s*(?:\*\*|__)?\s*[:：]\s*(.+?)\s*$", re.I | re.M)
ANSWER_IS = re.compile(r"answer is\s*[:：]?\s*(.+?)\s*(?:$|\n)", re.I)
OPTION_BOLD = re.compile(r"option\s+\*\*\(?([A-J])\)?\*\*", re.I)
BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
LETTER = re.compile(r"^\(?([A-J])(?:\)|\.|:|\s|$)")
FENCE = re.compile(r"```[ \t]*(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)


def answer_text(content: str):
    """The last 'Answer: X' line, then the last 'answer is X', then 'option **X**', then the last \\boxed{X}."""
    for rx in (ANSWER_LINE, ANSWER_IS, OPTION_BOLD, BOXED):
        found = rx.findall(content)
        if found:
            return found[-1]
    return None


def clean(s: str) -> str:
    return re.sub(r"\\boxed\{([^{}]*)\}", r"\1", s).replace("**", "").replace("__", "").replace("`", "").strip()


def parse_number(content: str):
    a = answer_text(content)
    if a is None:
        return None
    m = NUMBER.search(clean(a).replace("$", "").replace(",", "").replace("\\", ""))
    return m.group(0) if m else None


def parse_letter(content: str):
    a = answer_text(content)
    if a is None:
        return None
    s = clean(a)
    s = re.sub(r"^(?:option|choice)\s+", "", s, flags=re.I)
    m = LETTER.match(s)
    return m.group(1).upper() if m else None


def parse_short(content: str):
    """The answer line of a short-answer reply, without markdown, quotes or a closing full stop."""
    a = answer_text(content)
    if a is None:
        return None
    return clean(a).strip().strip('"\u201c\u201d\'').strip() or None


def to_float(s: str):
    """pix2struct's relaxed-accuracy float: a trailing % divides by 100; thousands commas and $ are dropped."""
    s = s.strip().replace(",", "").replace("$", "")
    try:
        return float(s[:-1]) / 100 if s.endswith("%") else float(s)
    except ValueError:
        return None


def relaxed_correct(pred: str, target: str, tol: float = 0.05) -> bool:
    p, t = to_float(pred), to_float(target)
    if p is not None and t is not None and t != 0:
        return abs(p - t) / abs(t) <= tol
    if p is not None and t is not None:
        return p == t
    return norm_ws(pred) == norm_ws(target)


def norm_ws(s: str) -> str:
    """Lower case, single spaces, no closing full stop (on both sides, so 'Inc.' still matches 'Inc')."""
    return " ".join(s.strip().lower().split()).rstrip(".").rstrip()


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred: str, answers: list, tau: float = 0.5) -> float:
    best = 0.0
    p = norm_ws(pred)
    for ans in answers:
        g = norm_ws(ans)
        nl = levenshtein(p, g) / max(len(p), len(g), 1)
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best


def parse_code(content: str):
    blocks = FENCE.findall(content)
    return blocks[-1] if blocks else None


def same_number(got: str, gold: str) -> bool:
    try:
        return abs(float(got) - float(gold)) < 1e-6
    except ValueError:
        return False


def grade(task: str, it: dict, reply: dict) -> dict:
    """{correct, truncated, parsed}: content only; a reply cut at max_tokens is wrong."""
    content = reply.get("content") or ""
    truncated = reply.get("finish_reason") == "length"
    if task == "gsm8k":
        got = parse_number(content)
        ok = got is not None and same_number(got, it["gold"])
    elif task == "mmlu_pro":
        got = parse_letter(content)
        ok = got == it["gold"]
    elif task == "chartqa":
        got = parse_short(content)
        ok = got is not None and any(relaxed_correct(got, t) for t in it["answers"])
    elif task == "docvqa":
        got = parse_short(content)
        score = 0.0 if got is None or truncated else anls(got, it["answers"])
        ok = got is not None and any(norm_ws(got) == norm_ws(t) for t in it["answers"])
        return {"correct": ok and not truncated, "anls": score, "truncated": truncated, "parsed": got is not None,
                "got": got}
    else:
        got = parse_code(content)
        ok = None  # executed only by humaneval_exec.py in a container
    return {"correct": bool(ok) and not truncated if ok is not None else None, "truncated": truncated,
            "parsed": got is not None, "got": got}


def check_controls(task: str, items: list) -> list:
    """Canned replies the parser must grade a known way; returns the ones it got wrong."""
    bad = []
    for it in items[:20]:
        if task == "gsm8k":
            wrong = str(int(float(it["gold"])) + 1)
            right = [f"Work.\nAnswer: {it['gold']}", f"**Answer:** ${int(float(it['gold'])):,}",
                     f"So the answer is \\boxed{{{it['gold']}}}."]
            wrongs = [f"Answer: {wrong}", f"The total is {it['gold']} but I am not sure.", ""]
        elif task == "mmlu_pro":
            wrong = LETTERS[(LETTERS.index(it["gold"]) + 1) % len(it["options"])]
            right = [f"Reasoning.\nAnswer: {it['gold']}", f"**Answer: ({it['gold']})**", f"The answer is {it['gold']}."]
            wrongs = [f"Answer: {wrong}", f"Option {it['gold']} looks plausible.", ""]
        elif task in VISION:
            g = it["answers"][0]
            right = [f"Looking at it.\nAnswer: {g}", f"**Answer:** {g.upper()}.", f'Answer: "{g}"']
            f = to_float(g)
            if task == "chartqa" and f is not None and f != 0:
                right.append(f"Answer: {f * 1.04:g}")  # inside the 5 % tolerance
                wrongs = [f"Answer: {f * 1.2 + 1:g}", f"It is {g}.", ""]
            else:
                wrongs = [f"Answer: {g} zzzz qqqq xxxx {g}", f"It is {g}.", ""]
        else:
            right = [f"```python\n{it['prompt']}{it['canonical_solution']}```"]
            wrongs = ["def f(): pass"]
            for r in right:
                if grade(task, it, {"content": r, "finish_reason": "stop"})["got"] is None:
                    bad.append((it["id"], "code block not found"))
            for r in wrongs:
                if grade(task, it, {"content": r, "finish_reason": "stop"})["got"] is not None:
                    bad.append((it["id"], "unfenced text read as code"))
            continue
        for r in right:
            g_ = grade(task, it, {"content": r, "finish_reason": "stop"})
            if not g_["correct"] or g_.get("anls", 1.0) != 1.0:
                bad.append((it["id"], "right", r))
            if grade(task, it, {"content": r, "finish_reason": "length"})["correct"]:
                bad.append((it["id"], "truncated scored right", r))
        for r in wrongs:
            if grade(task, it, {"content": r, "finish_reason": "stop"})["correct"]:
                bad.append((it["id"], "wrong scored right", r))
    return bad


# ---------- run ----------

def http_json(url: str, body=None, timeout: float = 60):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}") from None


def load_items(items_dir: str, task: str) -> list:
    return json.loads((Path(items_dir) / f"items-{task}.json").read_text())


def read_jsonl(path: Path) -> list:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()] if path.exists() else []


def settings_of(a) -> dict:
    return {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "min_p": a.min_p, "seed": a.seed,
            "max_tokens": a.max_tokens, "reasoning_effort": a.effort, **(json.loads(a.extra_body) if a.extra_body else {})}


def cmd_run(a) -> int:
    items = load_items(a.items, a.task)
    items_sha = hashlib.sha256((Path(a.items) / f"items-{a.task}.json").read_bytes()).hexdigest()
    if a.limit:
        items = items[: a.limit]
    base = a.base_url.rstrip("/")
    model = a.model or http_json(f"{base}/v1/models")["data"][0]["id"]
    settings = settings_of(a)
    out = Path(a.out) / "replies" / f"{a.tag}-{a.task}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for r in read_jsonl(out):
        if r["settings"] != settings or r["items_sha256"] != items_sha:
            raise SystemExit(f"{out} holds replies made with other settings or items; use another --tag or --out")
        if "error" not in r:
            done.add(r["id"])
    todo = [it for it in items if it["id"] not in done]
    lock = threading.Lock()
    stats = {"n": 0, "trunc": 0, "err": 0, "tokens": []}
    t_start = time.time()

    def ask(it):
        sent, logged = messages(a.task, it, a.items)
        body = {"model": model, "messages": sent, "stream": False, **settings}
        rec = {"id": it["id"], "task": a.task, "tag": a.tag, "items_sha256": items_sha, "settings": settings,
               "request": dict(body, messages=logged)}
        t0 = time.time()
        try:
            j = http_json(f"{base}/v1/chat/completions", body, a.timeout)
            ch = j["choices"][0]
            msg = ch.get("message") or {}
            rec.update(content=msg.get("content"), reasoning_content=msg.get("reasoning_content"),
                       finish_reason=ch.get("finish_reason"), usage=j.get("usage"), response=j)
        except Exception as ex:  # saved; re-asked on resume
            rec["error"] = f"{type(ex).__name__}: {ex}"[:400]
        rec["seconds"] = round(time.time() - t0, 3)
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["n"] += 1
            stats["err"] += "error" in rec
            stats["trunc"] += rec.get("finish_reason") == "length"
            if rec.get("usage"):
                stats["tokens"].append(rec["usage"].get("completion_tokens") or 0)
            if stats["n"] % a.every == 0 or stats["n"] == len(todo) or stats["n"] == 50:
                mean = statistics.mean(stats["tokens"]) if stats["tokens"] else 0
                el = time.time() - t_start
                print(f"[{a.tag}/{a.task}] {stats['n']}/{len(todo)} truncated={stats['trunc']} errors={stats['err']} "
                      f"mean_completion_tokens={mean:.0f} elapsed={el:.0f}s "
                      f"tok/s={sum(stats['tokens']) / max(el, 1e-9):.1f}", flush=True)

    with ThreadPoolExecutor(max(1, a.streams)) as ex:
        list(ex.map(ask, todo))
    print(f"RUN_EVALS: RAN task={a.task} tag={a.tag} asked={len(todo)} skipped={len(done)} "
          f"errors={stats['err']} truncated={stats['trunc']} model={model} out={out}")
    return 0 if stats["err"] == 0 else 3


# ---------- score ----------

def cmd_score(a) -> int:
    items = load_items(a.items, a.task)
    bad = check_controls(a.task, items)
    if bad:
        print(f"RUN_EVALS: CONTROL_FAILED {bad[:5]}")
        return 2
    latest = {}
    for r in read_jsonl(Path(a.out) / "replies" / f"{a.tag}-{a.task}.jsonl"):
        if r["id"] not in latest or "error" in latest[r["id"]]:
            latest[r["id"]] = r
    settings = {json.dumps(r["settings"], sort_keys=True) for r in latest.values()}
    if len(settings) > 1:
        raise SystemExit("replies made with different settings")
    rows, toks, rtoks, secs = [], [], [], []
    errors = missing = 0
    for it in items:
        r = latest.get(it["id"])
        if r is None:
            missing += 1
            continue
        if "error" in r:
            errors += 1
            rows.append({"id": it["id"], "error": r["error"]})
            continue
        g = grade(a.task, it, r)
        u = r.get("usage") or {}
        toks.append(u.get("completion_tokens") or 0)
        rtoks.append((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        secs.append(r.get("seconds") or 0)
        row = {"id": it["id"], **g, "finish": r.get("finish_reason"), "completion_tokens": toks[-1]}
        if a.task in ("mmlu_pro", "chartqa"):
            row["category"] = it["category"] if a.task == "mmlu_pro" else it["source"]
        rows.append(row)
    answered = [x for x in rows if "error" not in x]
    score = {"tag": a.tag, "task": a.task, "items": len(items), "answered": len(answered), "errors": errors,
             "missing": missing, "truncated": sum(x["truncated"] for x in answered),
             "unparsed": sum(not x["parsed"] for x in answered),
             "unparsed_not_truncated": sum(not x["parsed"] and not x["truncated"] for x in answered),
             "completion_tokens": {"total": sum(toks), "mean": round(statistics.mean(toks), 1) if toks else None,
                                   "median": statistics.median(toks) if toks else None, "max": max(toks, default=None)},
             "reasoning_tokens_mean": round(statistics.mean(rtoks), 1) if rtoks else None,
             "seconds_mean": round(statistics.mean(secs), 1) if secs else None,
             "settings": json.loads(settings.pop()) if settings else None}
    if a.task == "humaneval":
        hdir = Path(a.out) / "humaneval"
        hdir.mkdir(parents=True, exist_ok=True)
        (hdir / f"{a.tag}-humaneval.jsonl").write_text("".join(
            json.dumps({"id": x["id"], "got": x["got"], "finish": x["finish"]}) + "\n" for x in answered))
        (hdir / "items-humaneval.json").write_bytes((Path(a.items) / "items-humaneval.json").read_bytes())
        score.update(scored=False, correct=None, acc=None, code_blocks=sum(x["parsed"] for x in answered),
                     executed_by="humaneval_docker.sh (network-less container); pass@1 in "
                                 f"humaneval-exec/{a.tag}-humaneval.score.json")
    else:
        c = sum(x["correct"] for x in answered)
        score.update(scored=True, correct=c, acc=round(c / len(answered), 4) if answered else None)
        if a.task == "docvqa":
            score["anls_mean"] = round(statistics.mean(x["anls"] for x in answered), 4) if answered else None
        if a.task in ("mmlu_pro", "chartqa"):
            cats = {}
            for x in answered:
                k = cats.setdefault(x["category"], [0, 0])
                k[0] += x["correct"]
                k[1] += 1
            score["per_category"] = {k: {"correct": v[0], "n": v[1]} for k, v in sorted(cats.items())}
        odir = Path(a.out) / "outcomes"
        odir.mkdir(parents=True, exist_ok=True)
        (odir / f"{a.tag}-{a.task}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    sdir = Path(a.out) / "scores"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / f"{a.tag}-{a.task}.json").write_text(json.dumps(score, indent=1) + "\n")
    print(json.dumps({k: v for k, v in score.items() if k not in ("settings", "per_category")}))
    verdict = "SCORED" if not (errors or missing) else "INCOMPLETE"
    print(f"RUN_EVALS: {verdict} task={a.task} tag={a.tag} correct={score.get('correct')} "
          f"answered={len(answered)} truncated={score['truncated']} unparsed={score['unparsed']}")
    return 0 if verdict == "SCORED" else 3


def cmd_paired_mean(a) -> int:
    na, nb = a.names
    load = lambda f: {r["id"]: float(r[a.field]) for r in read_jsonl(Path(f)) if "error" not in r}  # noqa: E731
    xa, xb = load(a.pair[0]), load(a.pair[1])
    ids = [i for i in xa if i in xb]
    if len(ids) < 2:
        raise SystemExit("fewer than two paired items")
    d = [xb[i] - xa[i] for i in ids]
    m, se = statistics.mean(d), statistics.stdev(d) / math.sqrt(len(d))
    out = {"field": a.field, "items": len(ids), f"mean_{na}": round(statistics.mean(xa[i] for i in ids), 4),
           f"mean_{nb}": round(statistics.mean(xb[i] for i in ids), 4), "delta": round(m, 4), "se": round(se, 4),
           "delta_ci95": [round(m - 1.96 * se, 4), round(m + 1.96 * se, 4)],
           f"{nb}_higher": sum(x > 0 for x in d), f"{nb}_lower": sum(x < 0 for x in d), "equal": sum(x == 0 for x in d),
           "unpaired_dropped": len(set(xa) ^ set(xb))}
    print(json.dumps(out))
    return 0


def cmd_status(a) -> int:
    for f in sorted((Path(a.out) / "replies").glob("*.jsonl")):
        rs = read_jsonl(f)
        ok = [r for r in rs if "error" not in r]
        t = [(r.get("usage") or {}).get("completion_tokens") or 0 for r in ok]
        print(f"{f.name}: answered={len({r['id'] for r in ok})} errors={len(rs) - len(ok)} "
              f"truncated={sum(r.get('finish_reason') == 'length' for r in ok)} "
              f"mean_completion_tokens={statistics.mean(t) if t else 0:.0f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    s = sub.add_parser("score")
    for p in (r, s):
        p.add_argument("--task", required=True, choices=TASKS)
        p.add_argument("--items", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--tag", required=True)
    r.add_argument("--base-url", default="http://127.0.0.1:8890")
    r.add_argument("--model", help="default: first id from /v1/models")
    r.add_argument("--limit", type=int, help="first N items only (items are in id order)")
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--top-p", type=float, default=1.0)
    r.add_argument("--top-k", type=int, default=0, help="0 = off on TensorFold")
    r.add_argument("--min-p", type=float, default=0.005)
    r.add_argument("--seed", type=int, default=1234)
    r.add_argument("--max-tokens", type=int, default=63488)
    r.add_argument("--effort", default="high", help="reasoning_effort sent in every request")
    r.add_argument("--extra-body", help="JSON merged into every request")
    r.add_argument("--streams", type=int, default=4)
    r.add_argument("--timeout", type=float, default=7200)
    r.add_argument("--every", type=int, default=25, help="progress line every N replies")
    st = sub.add_parser("status")
    st.add_argument("--out", required=True)
    pm = sub.add_parser("paired-mean")
    pm.add_argument("--pair", nargs=2, required=True)
    pm.add_argument("--field", default="anls")
    pm.add_argument("--names", nargs=2, default=["a", "b"])
    a = ap.parse_args(argv)
    return {"run": cmd_run, "score": cmd_score, "status": cmd_status, "paired-mean": cmd_paired_mean}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
