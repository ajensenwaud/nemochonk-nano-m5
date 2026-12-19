#!/usr/bin/env bash
# Download the published pack, pinned to its revision, with curl only. scripts/fetch_hf_pinned.sh checks every file's
# size and every large file's sha256 against the Hub before keeping it. Resumable: run it again after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
[[ "$PACK_REV" =~ ^[0-9a-f]{40}$ ]] || die "PACK_REV is not a pinned revision in scripts/config.sh"

log "$PACK_REPO @ ${PACK_REV:0:12} -> $MODEL_DIR (about 57 GB)"
for pass in 1 2 3; do   # a file that fails its check is fetched again on the next pass
  scripts/fetch_hf_pinned.sh "$PACK_REPO" "$PACK_REV" "$MODEL_DIR" && break
  [[ $pass == 3 ]] && die "the download did not complete: run scripts/fetch_pack.sh again"
done
log "pack ready in $MODEL_DIR: then ./start.sh"
