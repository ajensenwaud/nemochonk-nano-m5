#!/bin/bash
# Plumbing proof without a model: two mock arms (mock_openai.py, the second salted so outcomes differ), every
# task through run_evals.py and capability_suite.py, scoring, HumanEval in the sandbox, pairing, a resume and a
# refused resume, then a check that scores equal what the mock planned and that every request carried every
# sampling field.
#   dry_run.sh [OUT]      default OUT: results/evals/dryrun (summary.txt kept; work under ~/tmp, which colima mounts)
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${1:-$REPO/results/evals/dryrun}
PY=$REPO/.venv/bin/python
T=$REPO/tools/evals
I=$REPO/results/evals/items
mkdir -p $HOME/tmp
D=$(mktemp -d $HOME/tmp/evals-dry.XXXX)
S="--temperature 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --seed 1234"
mkdir -p $OUT $D/replies
$PY $T/mock_openai.py --port 8899 --items $I --log $D/req-src.jsonl > $D/mock-src.log 2>&1 & M1=$!
$PY $T/mock_openai.py --port 8898 --items $I --log $D/req-pack.jsonl --salt pack > $D/mock-pack.log 2>&1 & M2=$!
trap 'kill $M1 $M2 2>/dev/null' EXIT
sleep 2
{
for ARM in src:8899 pack:8898; do
  TAG=${ARM%:*}; U=http://127.0.0.1:${ARM#*:}
  for K in gsm8k mmlu_pro humaneval; do
    $PY $T/run_evals.py run --task $K --items $I --out $D --tag $TAG --base-url $U $S --max-tokens 63488 \
      --effort high --streams 4 --every 1000 | tail -1
  done
  $PY $T/capability_suite.py run --suite $I/capability_suite.json --out $D/replies/$TAG-cap.jsonl --base-url $U $S \
    --max-tokens 14336 --extra-body '{"reasoning_effort": "high"}' --streams 4
  for K in chartqa docvqa; do
    $PY $T/run_evals.py run --task $K --items $I --out $D --tag $TAG --base-url $U $S --max-tokens 61440 \
      --effort high --streams 4 --every 1000 | tail -1
  done
done
echo "--- resume (must skip all), then resume with other settings (must refuse)"
$PY $T/run_evals.py run --task gsm8k --items $I --out $D --tag src --base-url http://127.0.0.1:8899 $S --max-tokens 63488 --effort high | tail -1
$PY $T/run_evals.py run --task gsm8k --items $I --out $D --tag src --base-url http://127.0.0.1:8899 $S --max-tokens 1024 --effort high; echo "exit $?"
echo "--- peak in-flight requests: $(curl -s http://127.0.0.1:8899/stats)"
echo "--- compare.sh"
ITEMS=$I bash $T/compare.sh $D
echo "--- scores equal the mock's plan; every request carries every sampling field"
EVALS_DIR=$T $PY - $D $I <<'E'
import hashlib, json, os, sys
sys.path.insert(0, os.environ["EVALS_DIR"])
from run_evals import prompt
D, I = sys.argv[1], sys.argv[2]
plan = lambda salt, t: int(hashlib.sha256((salt + t).encode()).hexdigest()[:8], 16) % 10
ok = True
for salt, tag in (("", "src"), ("pack", "pack")):
    for task in ("gsm8k", "mmlu_pro", "chartqa", "docvqa"):
        its = json.load(open(f"{I}/items-{task}.json"))
        ps = [plan(salt, prompt(task, it)) for it in its]
        exp = {"correct": sum(p >= 3 for p in ps), "truncated": ps.count(0), "no_answer_line": ps.count(2)}
        sc = json.load(open(f"{D}/scores/{tag}-{task}.json"))
        got = {"correct": sc["correct"], "truncated": sc["truncated"], "no_answer_line": sc["unparsed_not_truncated"]}
        if task == "docvqa":  # right replies score ANLS 1, the wrong one ("zzzz qqqq xxxx") 0 unless an answer is near it
            exp["anls_sum"], got["anls_sum"] = sum(p >= 3 for p in ps), round(sc["anls_mean"] * len(its))
        ok &= exp == got
        print(tag, task, "planned", exp, "scored", got, "OK" if exp == got else "MISMATCH")
    he = json.load(open(f"{D}/humaneval-exec/{tag}-humaneval.score.json"))
    ok &= he["correct"] == 164
    print(tag, "humaneval in the sandbox (mock replies are the canonical solutions):", he["correct"], "of", he["n"])
need = {"temperature", "top_p", "top_k", "min_p", "seed", "max_tokens", "reasoning_effort"}
for arm in ("src", "pack"):
    rs = [json.loads(l) for l in open(f"{D}/req-{arm}.jsonl")]
    miss = sum(not need <= r.keys() for r in rs)
    ok &= miss == 0
    print(arm, len(rs), "requests, missing a sampling field:", miss, "settings:",
          sorted({json.dumps({k: r[k] for k in sorted(need)}) for r in rs}))
print("DRY_RUN:", "PASS" if ok else "FAIL")
E
} 2>&1 | tee $OUT/summary.txt
