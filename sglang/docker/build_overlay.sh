#!/bin/bash
# Build the Ergo overlay for the SGLang ROCm image: PR #54467 (Ergo) + patches/,
# as a tar of the python/sglang files that differ from the image's SGLang commit.
# Extract it over /sgl-workspace/sglang (an editable install) in the container.
# usage: OUT=/path/ergo-overlay.tar [SGLANG_SRC=/local/sglang/repo] docker/build_overlay.sh
# A local SGLANG_SRC must already have both commits (git fetch origin pull/54467/head).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
IMAGE_SHA=5d521f0d2a2be2b89e813776b07d1a826e1f5014  # lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
PR_SHA=f27c133cb24dbfc9c139628b81582212ff533d83     # head of sgl-project/sglang#54467
OUT=$(realpath -m "${OUT:-$HERE/ergo-overlay.tar}")
WORK=$(mktemp -d)

if [ -n "${SGLANG_SRC:-}" ]; then
  git -C "$SGLANG_SRC" worktree add -q --detach "$WORK/sglang" "$PR_SHA"
  trap 'git -C "$SGLANG_SRC" worktree remove --force "$WORK/sglang"; rm -rf "$WORK"' EXIT
else
  trap 'rm -rf "$WORK"' EXIT
  git clone -q --filter=blob:none --no-checkout https://github.com/sgl-project/sglang.git "$WORK/sglang"
  git -C "$WORK/sglang" fetch -q origin pull/54467/head "$IMAGE_SHA"
  git -C "$WORK/sglang" checkout -q "$PR_SHA"
fi
cd "$WORK/sglang"
git apply "$HERE"/patches/*.patch
git add -A python/sglang

if [ -n "$(git diff --cached --name-only --diff-filter=D "$IMAGE_SHA" -- python/sglang)" ]; then
  echo "files deleted since the image's commit; the overlay cannot remove them" >&2
  exit 1
fi
git diff --cached --name-only --diff-filter=AMR "$IMAGE_SHA" -- python/sglang | tar -cf "$OUT" -T -
echo "overlay: $OUT ($(tar -tf "$OUT" | wc -l) files)"
