#!/bin/bash
# Run a command in the Ergo image with the synced package mounted over the image's.
# GPUS=none: no GPU (compile only). usage: run.sh <cmd...>
IMG=${IMG:-ergo-mono-dev:fly050}
SP=/usr/local/lib/python3.12/dist-packages
DEV="--device /dev/kfd --device /dev/dri --group-add video"
[ "${GPUS:-all}" = none ] && DEV="-e FLYDSL_GPU_ARCH=gfx950 -e VLLM_ERGO_MONO_ARCH=gfx950"
docker run --rm -e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 --network host --ipc host --shm-size 16g $DEV \
  -v /scratch/work/ergo-mono/src/vllm/models/ergo:$SP/vllm/models/ergo \
  -v /scratch/work/ergo-mono/src/tests:/tests -v /scratch/work/ergo-mono/scripts:/scripts \
  -v /scratch/work/ergo-mono/flydsl-cache:/root/.flydsl \
  -e FLYDSL_RUNTIME_CACHE_DIR=/root/.flydsl -w /tests/models/ergo/amd_mono \
  --entrypoint "" $IMG "$@"
