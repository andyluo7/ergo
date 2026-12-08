#!/bin/bash
# The 8-GPU layer check: check.sh [check_layer.py args]
/data/work/ergo-mono/scripts/run.sh timeout ${TIMEOUT:-900} torchrun --nproc-per-node 8 check_layer.py "$@" 2>&1 \
  | grep -v "^\[aiter\]" | grep -v "Warning\|warn(" 
