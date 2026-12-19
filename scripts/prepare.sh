#!/usr/bin/env bash
# One-time. Checks out TensorFold at the pinned commit with patches-zig/ on a fresh branch, checks the patched tree
# against ENGINE_TREE and builds the server natively for Metal. Installs nothing: it refuses if zig $ZIG_VERSION or
# Xcode's Metal toolchain is missing and says how to get them. The pack is separate: scripts/fetch_pack.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
RECIPE=$PWD

# 1. the toolchain (Docker on macOS cannot reach Metal, so the build and the server run on the host)
[[ "$(zig version 2>/dev/null)" == "$ZIG_VERSION" ]] || die "zig $ZIG_VERSION not on PATH: https://ziglang.org/download/"
xcrun -sdk macosx metal --version >/dev/null 2>&1 || die "no Metal toolchain: xcodebuild -downloadComponent MetalToolchain"

# 2. the source: the engine at the pinned commit, the patches on a fresh branch
[[ -d "$ENGINE_DIR/.git" ]] || git clone -q "$ENGINE_REPO" "$ENGINE_DIR"
cd "$ENGINE_DIR"
git cat-file -e "$ENGINE_COMMIT^{commit}" 2>/dev/null || git fetch -q origin "$ENGINE_COMMIT"
git checkout -q -f -B recipe "$ENGINE_COMMIT"
shopt -s nullglob
patches=("$RECIPE"/patches-zig/*.patch)
if (( ${#patches[@]} )); then
  log "applying ${#patches[@]} patches to ${ENGINE_COMMIT:0:12}"
  git -c user.name=recipe -c user.email=recipe@localhost am -q "${patches[@]}" \
    || { git am --abort; die "patches-zig/ did not apply"; }
fi
tree=$(git rev-parse 'HEAD^{tree}')   # the tree, not the commit: git am stamps its own dates and identity
[[ "$tree" == "$ENGINE_TREE" ]] || die "patched tree $tree is not the pinned $ENGINE_TREE"
log "patched tree $tree"

# 3. compile the server (zig-out/native/bin/tensorfold-native)
log "compiling (a first build takes several minutes)"
rm -rf zig-out
# shellcheck disable=SC2086
zig build native $BUILD_FLAGS -Dversion=1.0.0 -Doptimize=ReleaseFast
[[ -x zig-out/native/bin/tensorfold-native ]] || die "build incomplete: no zig-out/native/bin/tensorfold-native"
log "built tree $tree in $ENGINE_DIR/zig-out: then scripts/fetch_pack.sh and ./start.sh"
