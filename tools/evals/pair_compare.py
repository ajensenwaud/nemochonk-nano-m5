#!/usr/bin/env python3
# Copyright (c) 2026, Anders Jensen-Waud. BSD 3-Clause License (see LICENSE.inference-skills).
# Copied unchanged from inference-skills, skills/pack-quality-gate/scripts/pair_compare.py at 6d5f612.
"""Paired comparison of two packs on identical items or identical text rows (stdlib only).

  pair_compare.py tasks --pair A.jsonl B.jsonl [--pair C.jsonl D.jsonl ...] [--names A B] [--field correct]
  pair_compare.py nll A.json B.json

tasks: each JSONL line is one answered item with an "id" and a boolean outcome ("correct", or "passed" for
executed code; lines with "error" are skipped). Only ids both arms answered are compared. Outcome files from
capability_suite.py carry a "suite_sha256"; a pair whose files name different suites is refused. Prints, per pair and
pooled over all pairs (a stratified McNemar: discordant counts summed, one stratum per --pair), the accuracy of
each arm with a Wilson 95% interval, the discordant counts (only A right / only B right), the McNemar z-test p,
the exact binomial McNemar p, and a 95% interval for the paired difference B - A in points. The headline "p" is
the exact one when there are fewer than 25 discordant items, the z-test otherwise.

nll: per-row true-token NLLs of the same rows scored by two packs. Accepts {"rows": [{"row", "nll", "domain"}]}
(kl_score.py output), {"nll_rows": [...]}, or JSONL lines with "nll". Prints, overall and per domain, the rows
where B is lower, the mean NLL delta A - B (positive = B better) with its standard error, a sign-test p on the
rows, and both perplexities.

Output is one JSON object per line on stdout.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

EXACT_BELOW = 25  # discordant pairs; under this the normal approximation is too loose to quote alone


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided sign test: P(X <= min(k, n-k)) * 2 for X ~ Binomial(n, 1/2)."""
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(lo + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mcnemar(only_a: int, only_b: int) -> dict:
    """McNemar test on the discordant counts: z-test, exact binomial, and which one to quote."""
    n = only_a + only_b
    z = (only_b - only_a) / math.sqrt(n) if n else 0.0
    p_z = math.erfc(abs(z) / math.sqrt(2))
    p_exact = binom_two_sided(only_b, n)
    exact = n < EXACT_BELOW
    return {"z": z, "p_normal": p_z, "p_exact": p_exact, "p": p_exact if exact else p_z,
            "method": "exact" if exact else "normal"}


def paired_diff_ci(only_a: int, only_b: int, n: int, z: float = 1.96) -> tuple:
    """Wald interval for the paired difference in accuracy (B - A) on n items."""
    if n == 0:
        return (None, None)
    d = (only_b - only_a) / n
    var = ((only_a + only_b) - (only_b - only_a) ** 2 / n) / (n * n)
    h = z * math.sqrt(max(var, 0.0))
    return (d - h, d + h)


def load_outcomes(path: str, field: str = "correct") -> dict:
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "error" in r:
            continue
        v = r.get(field, r.get("passed"))
        if v is None:
            raise SystemExit(f"{path}: line without '{field}' or 'passed': {line[:80]}")
        out[r["id"]] = bool(v)
    return out


def compare_outcomes(ra: dict, rb: dict) -> dict:
    ids = [i for i in ra if i in rb]
    n = len(ids)
    ca = sum(ra[i] for i in ids)
    cb = sum(rb[i] for i in ids)
    only_a = sum(ra[i] and not rb[i] for i in ids)
    only_b = sum(rb[i] and not ra[i] for i in ids)
    return {"items": n, "correct_a": ca, "correct_b": cb, "only_a": only_a, "only_b": only_b,
            "missing_a": sum(i not in ra for i in rb), "missing_b": sum(i not in rb for i in ra)}


def summarise(c: dict, na: str, nb: str) -> dict:
    n = c["items"]
    t = mcnemar(c["only_a"], c["only_b"])
    wa, wb = wilson(c["correct_a"], n), wilson(c["correct_b"], n)
    lo, hi = paired_diff_ci(c["only_a"], c["only_b"], n)
    r = lambda x, k=4: None if x is None else round(x, k)  # noqa: E731
    return {"items": n,
            na: {"correct": c["correct_a"], "acc": r(c["correct_a"] / n), "wilson95": [r(wa[0]), r(wa[1])]},
            nb: {"correct": c["correct_b"], "acc": r(c["correct_b"] / n), "wilson95": [r(wb[0]), r(wb[1])]},
            "delta_points": round(100 * (c["correct_b"] - c["correct_a"]) / n, 2),
            "delta_ci95_points": [round(100 * lo, 2), round(100 * hi, 2)],
            f"only_{na}": c["only_a"], f"only_{nb}": c["only_b"],
            "mcnemar_z": round(t["z"], 3), "p_normal": r(t["p_normal"]), "p_exact": r(t["p_exact"]),
            "p": r(t["p"]), "p_method": t["method"]}


def suite_hashes(path: str) -> set:
    """suite_sha256 values in an outcome file (capability_suite.py writes one per line); empty for other files."""
    return {json.loads(ln).get("suite_sha256") for ln in Path(path).read_text().splitlines() if ln.strip()} - {None}


def cmd_tasks(a) -> None:
    na, nb = a.names
    pooled = {"items": 0, "correct_a": 0, "correct_b": 0, "only_a": 0, "only_b": 0}
    for fa, fb in a.pair:
        sa, sb = suite_hashes(fa), suite_hashes(fb)
        if (sa or sb) and (sa != sb or len(sa) > 1):
            raise SystemExit(f"{fa} and {fb} come from different generated suites; compare only one suite's runs")
        c = compare_outcomes(load_outcomes(fa, a.field), load_outcomes(fb, a.field))
        if not c["items"]:
            raise SystemExit(f"no items answered by both {fa} and {fb}")
        s = summarise(c, na, nb)
        s.update({"stratum": f"{fa} vs {fb}", "unpaired_dropped": c["missing_a"] + c["missing_b"]})
        print(json.dumps(s))
        for k in pooled:
            pooled[k] += c[k]
    if len(a.pair) > 1:
        s = summarise(pooled, na, nb)
        s["stratum"] = f"pooled over {len(a.pair)}"
        print(json.dumps(s))


def load_nll(path: str) -> list:
    text = Path(path).read_text()
    try:
        j = json.loads(text)
    except json.JSONDecodeError:
        j = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(j, dict) and "nll_rows" in j:
        return [{"row": i, "nll": float(x), "domain": "all"} for i, x in enumerate(j["nll_rows"])]
    rows = j["rows"] if isinstance(j, dict) else j
    return [{"row": x.get("row", i), "nll": float(x["nll"]), "domain": x.get("domain", "all")}
            for i, x in enumerate(rows)]


def compare_nll(ra: list, rb: list) -> dict:
    if [x["row"] for x in ra] != [x["row"] for x in rb]:
        raise SystemExit(f"row ids differ: {len(ra)} vs {len(rb)} rows; score both packs on the same frozen rows")
    d = [x["nll"] - y["nll"] for x, y in zip(ra, rb)]
    n = len(d)
    se = statistics.stdev(d) / math.sqrt(n) if n > 1 else 0.0
    better = sum(x > 0 for x in d)
    worse = sum(x < 0 for x in d)
    pa = math.exp(statistics.mean(x["nll"] for x in ra))
    pb = math.exp(statistics.mean(x["nll"] for x in rb))
    return {"rows": n, "b_better_rows": better, "b_worse_rows": worse,
            "sign_test_p": round(binom_two_sided(better, better + worse), 4),
            "mean_nll_delta": round(statistics.mean(d), 5), "se": round(se, 5),
            "ppl_a": round(pa, 4), "ppl_b": round(pb, 4), "ppl_change_pct": round(100 * (pb / pa - 1), 2)}


def cmd_nll(a) -> None:
    ra, rb = load_nll(a.a), load_nll(a.b)
    out = compare_nll(ra, rb)
    out["domain"] = "all"
    print(json.dumps(out))
    domains = sorted({x["domain"] for x in ra})
    if len(domains) > 1:
        for dom in domains:
            xa = [x for x in ra if x["domain"] == dom]
            xb = [y for x, y in zip(ra, rb) if x["domain"] == dom]
            o = compare_nll(xa, xb)
            o["domain"] = dom
            print(json.dumps(o))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks", help="paired item outcomes: McNemar, Wilson")
    t.add_argument("--pair", nargs=2, action="append", required=True, metavar=("A.jsonl", "B.jsonl"))
    t.add_argument("--names", nargs=2, default=["a", "b"])
    t.add_argument("--field", default="correct")
    p = sub.add_parser("nll", help="paired per-row NLL: delta, s.e., rows better")
    p.add_argument("a")
    p.add_argument("b")
    a = ap.parse_args(argv)
    cmd_tasks(a) if a.cmd == "tasks" else cmd_nll(a)


if __name__ == "__main__":
    sys.exit(main())
