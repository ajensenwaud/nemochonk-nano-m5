#!/usr/bin/env python3
"""Markdown tables for results/evals/README.md from compare.sh's outputs (stdlib only).

  report.py [OUT]      default OUT: results/evals
Prints the paired table (benchmark, source, pack, discordant counts, exact McNemar p, difference interval), the
DocVQA ANLS paired mean, the per-arm truncation/unparsed/token table and the capability tracks.
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/evals")
NAMES = {"gsm8k": "GSM8K", "mmlu_pro": "MMLU-Pro", "humaneval": "HumanEval (pass@1)", "chartqa": "ChartQA (relaxed)",
         "docvqa": "DocVQA (exact match)"}


def first(path: Path) -> dict:
    return json.loads(path.read_text().splitlines()[0])


def pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def row(label: str, s: dict) -> str:
    n = s["items"]
    return (f"| {label} | {n} | {s['src']['correct']} ({pct(s['src']['acc'])}) | {s['pack']['correct']} "
            f"({pct(s['pack']['acc'])}) | {s['only_src']} / {s['only_pack']} | {s['p_exact']:.3f} | "
            f"{s['delta_points']:+.1f} ({s['delta_ci95_points'][0]:+.1f} to {s['delta_ci95_points'][1]:+.1f}) |")


def main() -> None:
    print("| Benchmark | n | Source | Pack | Only source / only pack | McNemar exact p | Pack - source, points (95 %) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for k, label in NAMES.items():
        f = OUT / "pairs" / f"{k}.jsonl"
        if f.exists():
            print(row(label, first(f)))
    tracks = OUT / "pairs" / "cap_tracks.jsonl"
    if tracks.exists():
        lines = [json.loads(x) for x in tracks.read_text().splitlines()]
        print(row("Capability suite (pooled)", lines[-1]))
    f = OUT / "pairs" / "docvqa_anls.json"
    if f.exists():
        a = json.loads(f.read_text())
        print(f"\nDocVQA ANLS: source {a['mean_src']:.4f}, pack {a['mean_pack']:.4f}, paired difference "
              f"{a['delta']:+.4f} (95 % {a['delta_ci95'][0]:+.4f} to {a['delta_ci95'][1]:+.4f}, s.e. {a['se']:.4f}); "
              f"pack higher on {a['pack_higher']}, lower on {a['pack_lower']}, equal on {a['equal']} of {a['items']}.")
    print("\n| Benchmark | Arm | Truncated | Unparsed (not truncated) | Errors | Mean reply tokens | Total tokens |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for k in NAMES:
        for arm in ("src", "pack"):
            f = OUT / "scores" / f"{arm}-{k}.json"
            if not f.exists():
                continue
            s = json.loads(f.read_text())
            extra = ""
            if k == "humaneval":
                e = OUT / "humaneval-exec" / f"{arm}-humaneval.score.json"
                if e.exists():
                    x = json.loads(e.read_text())
                    extra = f" (no code {x['no_code']}, timeouts {x['timeouts']})"
            print(f"| {NAMES[k]} | {arm} | {s['truncated']} | {s['unparsed_not_truncated']}{extra} | {s['errors']} | "
                  f"{s['completion_tokens']['mean']} | {s['completion_tokens']['total']} |")
    if tracks.exists():
        print("\n| Capability track | n | Source | Pack | Only source / only pack | McNemar exact p |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for s in lines[:-1]:
            t = s["stratum"].split("src-cap-")[1].split(".jsonl")[0]
            print(f"| {t} | {s['items']} | {s['src']['correct']} | {s['pack']['correct']} | {s['only_src']} / "
                  f"{s['only_pack']} | {s['p_exact']:.3f} |")
        for arm in ("src", "pack"):
            f = OUT / "scores" / f"{arm}-cap.json"
            if f.exists():
                s = json.loads(f.read_text())
                tr = sum(v["truncated"] for v in s["tracks"].values())
                print(f"\n{arm}: overall {s['overall']['correct']}/{s['overall']['n']}, longest context passed "
                      f"{s['longest_context_passed']} prompt tokens, truncated {tr}, suite {s['suite_sha256'][:16]}, "
                      f"context {[(c['target_tokens'], c['correct'], c['prompt_tokens_max']) for c in s['context']]}")


if __name__ == "__main__":
    main()
