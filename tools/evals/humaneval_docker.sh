#!/bin/bash
# Run collected HumanEval replies in a throwaway container: no network, a normal user, memory/CPU/process caps,
# replies and scripts mounted read-only, results to a separate directory.
#   humaneval_docker.sh OUT TAG      reads OUT/humaneval/{items-humaneval.json,TAG-humaneval.jsonl}
#                                    writes OUT/humaneval-exec/TAG-humaneval.{exec.jsonl,score.json}
set -eu
OUT=$1; TAG=$2
IMAGE=python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016   # python:3.12-slim
T=$(cd "$(dirname "$0")" && pwd)
mkdir -p $OUT/humaneval-exec
docker --context colima run --rm --network none --user $(id -u):$(id -g) --memory 2g --memory-swap 2g --cpus 2 \
  --pids-limit 256 --read-only --tmpfs /tmp:rw,size=256m --security-opt no-new-privileges --cap-drop ALL \
  -v $OUT/humaneval:/evals:ro -v $OUT/humaneval-exec:/out -v $T:/tools:ro $IMAGE \
  python /tools/humaneval_exec.py /evals /out --tag $TAG --timeout 15
