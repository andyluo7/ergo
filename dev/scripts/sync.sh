#!/bin/bash
# Copy the worktree's Ergo package and tests to the node (/data/work/ergo-mono/src).
set -e
W=${WORKTREE:-$HOME/code/_pr_work/vllm-ergo-rocm}
cd $W
COPYFILE_DISABLE=1 tar --no-xattrs --exclude __pycache__ -czf /tmp/ergo-mono-src.tgz vllm/models/ergo tests/models/ergo
scp -q -o ControlPath=/tmp/ssh-%r@%h:%p /tmp/ergo-mono-src.tgz ${NODE1:?set NODE1=user@host}:/data/work/ergo-mono/
/tmp/n.sh "cd /data/work/ergo-mono && rm -rf src && mkdir src && tar -xzf ergo-mono-src.tgz -C src 2>/dev/null && echo synced"
