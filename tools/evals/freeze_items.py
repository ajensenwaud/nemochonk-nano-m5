#!/usr/bin/env python3
"""Freeze the served-eval items: GSM8K, MMLU-Pro and HumanEval test rows, sampled once with a fixed seed.

  freeze_items.py OUT_DIR [--seed 1234] [--gsm8k 250] [--mmlu-pro 300]

- Rows come from the Hub's datasets-server rows API through curl (the venv has no pyarrow for the parquet).
  The repo's main revision, the refs/convert/parquet revision the rows API serves, the parquet's sha256 and a
  sha256 over all fetched rows are recorded in OUT_DIR/manifest.json.
- GSM8K: random.Random(seed).sample over row indices, sorted.
- MMLU-Pro: stratified by category. Each category gets its proportional share of the total (largest remainder,
  ties by name); one random.Random(seed) samples each category in name order. Items sorted by row index.
- HumanEval: all 164 problems.
Writes OUT_DIR/items-<task>.json (a list with an "id" per item); the harness reads only these files.
"""
import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

ROWS = "https://datasets-server.huggingface.co/rows?dataset={d}&config={c}&split={s}&offset={o}&length=100"
PARQUET = "https://datasets-server.huggingface.co/parquet?dataset={d}"
REV = "https://huggingface.co/api/datasets/{d}/revision/{r}"
SOURCES = {
    "gsm8k": ("openai/gsm8k", "main", "test"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "default", "test"),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval", "test"),
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def curl(url: str) -> bytes:
    for attempt in range(10):
        r = subprocess.run(["curl", "-sfL", "--max-time", "120", url], capture_output=True)
        if r.returncode == 0:
            return r.stdout
        time.sleep(min(60, 5 * 2 ** attempt))  # the rows API rate-limits bursts
    raise SystemExit(f"curl failed: {url}")


def fetch(name: str) -> tuple:
    d, c, s = SOURCES[name]
    rows, off, total = [], 0, None
    while total is None or off < total:
        page = json.loads(curl(ROWS.format(d=d, c=c, s=s, o=off)))
        total = page["num_rows_total"]
        for r in page["rows"]:
            if r["truncated_cells"]:
                raise SystemExit(f"{name}: row {r['row_idx']} has truncated cells {r['truncated_cells']}")
            rows.append(r["row"])
        off += 100
    if len(rows) != total:
        raise SystemExit(f"{name}: {len(rows)} rows fetched, {total} expected")
    q = urllib.parse.quote
    files = [f for f in json.loads(curl(PARQUET.format(d=d)))["parquet_files"] if f["config"] == c and f["split"] == s]
    meta = {"dataset": d, "config": c, "split": s, "rows": total, "via": "datasets-server rows API (curl)",
            "revision_main": json.loads(curl(REV.format(d=d, r="main")))["sha"],
            "revision_parquet": json.loads(curl(REV.format(d=d, r=q("refs/convert/parquet", safe=""))))["sha"],
            "parquet": [{"url": f["url"], "bytes": f["size"], "sha256": sha(curl(f["url"]))} for f in files],
            "rows_sha256": sha(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode())}
    return rows, meta


def stratified(rows: list, n: int, rng: random.Random) -> list:
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["category"], []).append(i)
    cats = sorted(by)
    exact = {c: n * len(by[c]) / len(rows) for c in cats}
    take = {c: int(exact[c]) for c in cats}
    for c in sorted(cats, key=lambda c: (-(exact[c] - take[c]), c))[: n - sum(take.values())]:
        take[c] += 1
    picked = []
    for c in cats:
        picked += rng.sample(by[c], take[c])
    return sorted(picked), take


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--gsm8k", type=int, default=250)
    ap.add_argument("--mmlu-pro", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": a.seed, "sampler": "random.Random(seed) over row indices, sorted", "tasks": {}}

    rows, meta = fetch("gsm8k")
    idx = sorted(random.Random(a.seed).sample(range(len(rows)), a.gsm8k))
    items = [{"id": f"gsm8k-{i:04d}", "row": i, "question": rows[i]["question"],
              "gold": rows[i]["answer"].split("####")[-1].strip().replace(",", "")} for i in idx]
    manifest["tasks"]["gsm8k"] = dict(meta, n=len(items))
    (out / "items-gsm8k.json").write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")

    rows, meta = fetch("mmlu_pro")
    idx, take = stratified(rows, a.mmlu_pro, random.Random(a.seed))
    items = [{"id": f"mmlu_pro-{i:05d}", "row": i, "question_id": rows[i]["question_id"],
              "category": rows[i]["category"], "question": rows[i]["question"], "options": rows[i]["options"],
              "gold": rows[i]["answer"]} for i in idx]
    for it in items:
        if "ABCDEFGHIJ"[rows[it["row"]]["answer_index"]] != it["gold"]:
            raise SystemExit(f"{it['id']}: answer letter and answer_index disagree")
    manifest["tasks"]["mmlu_pro"] = dict(meta, n=len(items), per_category=take,
                                         strata="category, largest-remainder proportional allocation")
    (out / "items-mmlu_pro.json").write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")

    rows, meta = fetch("humaneval")
    items = [{"id": f"humaneval-{i:03d}", "row": i, "task_id": r["task_id"], "prompt": r["prompt"], "test": r["test"],
              "entry_point": r["entry_point"], "canonical_solution": r["canonical_solution"]}
             for i, r in enumerate(rows)]
    manifest["tasks"]["humaneval"] = dict(meta, n=len(items))
    (out / "items-humaneval.json").write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")

    for t in manifest["tasks"]:
        manifest["tasks"][t]["items_file"] = f"items-{t}.json"
        manifest["tasks"][t]["items_sha256"] = sha((out / f"items-{t}.json").read_bytes())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for t, m in manifest["tasks"].items():
        print(f"{t}: n={m['n']} of {m['rows']} rev={m['revision_main'][:12]} sha256={m['items_sha256'][:16]}")


if __name__ == "__main__":
    sys.exit(main())
