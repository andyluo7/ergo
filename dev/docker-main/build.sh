#!/bin/bash
# Build an Ergo ROCm image from vLLM main + the split branches (andyluo7/vllm `ergo/rocm-all`): the ROCm nightly
# of a main commit, the Python files changed since it, vllm-rs built from the branch's sources, amd-kernels
# (andyluo7/amd-kernels ergo-ne64) and the tuned decode GEMM rows.
# usage: TAG=vllm-rocm-ergo:main1 [BRANCH=ergo/rocm-all] dev/docker-main/build.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
NIGHTLY=899943466f2da961fc8b31da38a951547966b749   # vllm/vllm-openai-rocm:nightly-<sha>, an ancestor of the branch
TAG=${TAG:-vllm-rocm-ergo:main1}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
git clone -q --filter=blob:none --no-checkout https://github.com/andyluo7/vllm.git "$WORK/vllm"
cd "$WORK/vllm"
git fetch -q https://github.com/vllm-project/vllm.git "$NIGHTLY"
git checkout -q "origin/${BRANCH:-ergo/rocm-all}"
mkdir -p "$WORK/ctx"
git diff --name-only --diff-filter=AMR "$NIGHTLY" HEAD -- vllm | tar -cf - -T - | tar -xf - -C "$WORK/ctx"
cp -r rust rust-toolchain.toml "$WORK/ctx/"
cp "$HERE/configs/ergo_bf16_tuned_gemm_mi350x.csv" "$HERE/docker/add_tuned_gemm.py" "$HERE/dev/docker-main/Dockerfile" "$WORK/ctx/"
# vllm-rs: the default open-files limit stops cargo's parallel build
docker build --ulimit nofile=1048576:1048576 --build-arg BASE="vllm/vllm-openai-rocm:nightly-$NIGHTLY" -t "$TAG" "$WORK/ctx"
echo "built $TAG"
