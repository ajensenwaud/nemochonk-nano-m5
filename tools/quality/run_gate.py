#!/usr/bin/env python3
"""The G2 quality gate: teacher and arm positions, scores, paired NLL, decode speed. Run on an idle GPU.

  run_gate.py SNAPSHOT WORK_DIR ARM=DIR [ARM=DIR ...] [--steps teacher,floor,arms,score,speed]

Teacher: the source checkpoint (BF16 dense, MXFP4 experts) on the same Metal engine, rows in 16-row chunks.
Floor: the teacher again on 4 rows (2 wiki, 2 code) in 1-row chunks, scored against the 16-row teacher.
Arms: each pack teacher-forced the same way. Position files go to WORK_DIR (about 50 MB an arm, not committed);
scores, paired NLL and speed go to results/g2/quality/.
Speed: plain decode, "The capital of France is" then 128 new tokens, 3 runs an arm, median ms/token. Each run first
waits out any PyTorch reference job (pgrep tools/ref, mtp_run) and records what else runs (pgrep -l python|tfq|tensorfold).
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "g2", "quality")
TOOLS = os.path.join(ROOT, "tools", "quality")
RUN = os.path.expanduser("~/Projects/tf-mistral5/zig-out/bin/tf-mistral5-run")
PY = sys.executable
PROMPT = "1,2599,9056,1398,10188,1460"
FLOOR_ROWS = (0, 1, 12, 13)


def sh(args, log=None):
    print("+", " ".join(args), flush=True)
    r = subprocess.run(args, check=True, capture_output=True, text=True)
    if log:
        open(log, "w").write(r.stdout + r.stderr)
    return r.stdout + r.stderr


def quiet():
    """Wait for reference jobs to end; what else is running, for the record."""
    pids = subprocess.run(["pgrep", "-f", r"tools/ref|tools\.ref|mtp_run"], capture_output=True, text=True).stdout.split()
    for pid in pids:
        print("waiting for", pid, flush=True)
        while subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0:
            time.sleep(10)
    return subprocess.run(["pgrep", "-l", "python|Python|tfq|tensorfold"], capture_output=True, text=True).stdout.splitlines()


def positions(model, rows, out, chunk, log):
    sh([RUN, model, "--rows", rows, "--positions", out, "--top", "32", "--chunk", str(chunk), "--context", "4096"], log)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snapshot")
    p.add_argument("work")
    p.add_argument("arms", nargs="+", help="NAME=DIR")
    p.add_argument("--steps", default="teacher,floor,arms,score,speed")
    a = p.parse_args()
    steps = a.steps.split(",")
    arms = dict(x.split("=", 1) for x in a.arms)
    os.makedirs(a.work, exist_ok=True)
    rows = os.path.join(OUT, "rows.jsonl")
    w = lambda n: os.path.join(a.work, n)
    logs = lambda n: os.path.join(OUT, "logs", n)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    if "teacher" in steps:
        positions(a.snapshot, rows, w("teacher.jsonl"), 16, logs("teacher.log"))
    if "floor" in steps:
        sub = w("rows_floor.jsonl")
        with open(rows) as f, open(sub, "w") as g:
            g.writelines(line for line in f if json.loads(line)["row"] in FLOOR_ROWS)
        positions(a.snapshot, sub, w("teacher_c1.jsonl"), 1, logs("teacher_c1.log"))
    for name, d in arms.items():
        if "arms" in steps:
            positions(d, rows, w(f"{name}.jsonl"), 16, logs(f"{name}.log"))
    if "score" in steps:
        score = lambda arm, out: sh([PY, os.path.join(TOOLS, "kl_score.py"), "score", "--teacher", w("teacher.jsonl"),
                                     "--arm", arm, "--out", out, "--top-k", "32"])
        score(w("teacher_c1.jsonl"), os.path.join(OUT, "floor_c1.json"))
        for name in arms:
            score(w(f"{name}.jsonl"), os.path.join(OUT, f"{name}.json"))
        names = list(arms)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                x, y = names[i], names[j]
                out = sh([PY, os.path.join(TOOLS, "pair_compare.py"), "nll", os.path.join(OUT, f"{x}.json"),
                          os.path.join(OUT, f"{y}.json")])
                open(os.path.join(OUT, f"pair_{x}_{y}.jsonl"), "w").write(out)
    if "speed" in steps:
        speed = {}
        for name, d in [("source", a.snapshot)] + list(arms.items()):
            ms, others = [], []
            for k in range(3):
                others.append(quiet())
                out = sh([RUN, d, "--ids", PROMPT, "--new", "128"], logs(f"speed_{name}_{k}.log"))
                ms.append(float(re.search(r"decode ([0-9.]+) ms a token", out).group(1)))
            speed[name] = {"runs_ms": ms, "median_ms": statistics.median(ms), "running_beside": others}
            print(name, speed[name], flush=True)
        json.dump(speed, open(os.path.join(OUT, "speed.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
