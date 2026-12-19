#!/usr/bin/env python3
# Copyright (c) 2026, Anders Jensen-Waud. BSD 3-Clause License (see LICENSE.inference-skills).
# Copied unchanged from inference-skills, skills/pack-quality-gate/scripts/humaneval_exec.py at 6d5f612.
"""Run collected HumanEval replies against each problem's tests and write per-item pass/fail (stdlib only).

This executes model-written code. Run it only inside a throwaway container with no network, as a normal user,
with the replies mounted read-only, for example:

  docker run --rm --network none --user $(id -u):$(id -g) --memory 4g --pids-limit 256 \\
    -v $EVALS:/evals:ro -v $OUT:/out -v $SCRIPTS:/tools:ro python:3.12-slim \\
    python /tools/humaneval_exec.py /evals /out --tag <pack> [--timeout 15]

Needs /evals/items-humaneval.json (a list of {id, task_id, prompt, test, entry_point}) and
/evals/<tag>-humaneval.jsonl (one reply a line: {id, got, finish}, "got" = the extracted code, null when the reply
had no code block). Writes /out/<tag>-humaneval.exec.jsonl ({id, passed, why}) and <tag>-humaneval.score.json.
The .exec.jsonl files of two packs go straight into `pair_compare.py tasks --pair A.exec.jsonl B.exec.jsonl`.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def program(item: dict, code: str) -> str:
    """The test program: the prompt's imports, the prompt itself if the reply dropped the signature, the reply, the tests."""
    head = item["prompt"] if f"def {item['entry_point']}" not in code else ""
    imports = "\n".join(line for line in item["prompt"].splitlines() if line.startswith(("import ", "from ")))
    return f"{imports}\n{head}{code}\n\n{item['test']}\n\ncheck({item['entry_point']})\n"


def run_one(item: dict, code: str, timeout: float) -> tuple:
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.py")
        Path(f).write_text(program(item, code))
        try:
            run = subprocess.run([sys.executable, f], cwd=d, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if run.returncode == 0:
        return True, ""
    return False, (run.stderr.strip().splitlines() or [""])[-1][:200]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evals")
    ap.add_argument("out")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--timeout", type=float, default=15)
    a = ap.parse_args(argv)
    items = {it["id"]: it for it in json.loads((Path(a.evals) / "items-humaneval.json").read_text())}
    replies = {}
    for line in (Path(a.evals) / f"{a.tag}-humaneval.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "error" not in r:
            replies[r["id"]] = r
    rows = []
    for i, it in sorted(items.items()):
        r = replies.get(i)
        if r is None or r.get("got") is None:
            rows.append({"id": i, "passed": False, "why": "no reply" if r is None else "no code block"})
            continue
        ok, why = run_one(it, r["got"], a.timeout)
        rows.append({"id": i, "passed": ok, "why": why})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}-humaneval.exec.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    n, c = len(rows), sum(r["passed"] for r in rows)
    score = {"tag": a.tag, "task": "humaneval", "n": n, "correct": c, "acc": round(c / n, 4) if n else None,
             "no_code": sum(r["why"] == "no code block" for r in rows),
             "timeouts": sum(r["why"] == "timeout" for r in rows),
             "truncated": sum(r.get("finish") == "length" for r in replies.values()),
             "settings": {"timeout_s": a.timeout}}
    (out / f"{a.tag}-humaneval.score.json").write_text(json.dumps(score, indent=1))
    print(json.dumps(score))


if __name__ == "__main__":
    main()
