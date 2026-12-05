#!/bin/bash
# Build the Ergo ROCm image: vLLM ROCm nightly + PR #71117 (Ergo) + patches/.
# usage: TAG=vllm-rocm-ergo:aiter docker/build.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
BASE_SHA=217c2e30eac02c272966b9606c5f3368fd4d08a2   # vllm/vllm-openai-rocm:nightly-<sha>
PR_SHA=e21ff01bf2d822c6a9d176f733b168febc5549f3     # head of vllm-project/vllm#71117
TAG=${TAG:-vllm-rocm-ergo:aiter}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

git clone -q --filter=blob:none --no-checkout https://github.com/vllm-project/vllm.git "$WORK/vllm"
cd "$WORK/vllm"
git fetch -q origin pull/71117/head "$BASE_SHA"
git checkout -q "$PR_SHA"
# One at a time: given several patches, `git apply` checks each against the
# original tree, so a later patch to the same file would not apply.
for p in "$HERE"/patches/*.patch; do
  git apply "$p"
done
git add -A vllm  # files a patch creates are untracked: stage them so the diff below lists them

mkdir -p "$WORK/ctx"
# Working tree vs the nightly's commit: the PR's and the patch's Python files.
git diff --cached --name-only --diff-filter=AMR "$BASE_SHA" -- vllm | tar -cf - -T - | tar -xf - -C "$WORK/ctx"
if [ -n "$(git diff --cached --name-only --diff-filter=D "$BASE_SHA" -- vllm)" ]; then
  echo "files deleted since the nightly; extend the Dockerfile to remove them" >&2
  exit 1
fi
# The Rust frontend (vllm-rs) sources of the PR: its Ergo renderer, tokenizer and parsers are not in the nightly's
# prebuilt binary.
cp -r rust rust-toolchain.toml "$WORK/ctx/"
cp "$HERE/configs/ergo_bf16_tuned_gemm_mi350x.csv" "$HERE/docker/add_tuned_gemm.py" "$WORK/ctx/"
mkdir -p "$WORK/ctx/ak-patches" && cp "$HERE"/patches/amd-kernels/*.patch "$WORK/ctx/ak-patches/"
cp "$HERE/docker/Dockerfile" "$WORK/ctx/"
docker build --build-arg BASE="vllm/vllm-openai-rocm:nightly-$BASE_SHA" -t "$TAG" "$WORK/ctx"
echo "built $TAG"
