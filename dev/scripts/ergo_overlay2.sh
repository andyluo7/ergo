#!/bin/bash
# Build vllm-rocm-ergo:$TAG on the MI350X node: FROM $BASE plus the worktree's uncommitted vllm/ changes
# (every file changed since BASE_COMMIT, the commit the base images were built from, and untracked files).
set -e
TAG=${TAG:?}; BASE=${BASE:?}
cd ${WORKTREE:-$HOME/code/_pr_work/vllm-ergo-rocm}
W=/tmp/ergo-ovl-ctx; rm -rf $W; mkdir -p $W
{ git diff --name-only ${BASE_COMMIT:-b78a080e0}; git ls-files --others --exclude-standard; } | grep '^vllm/' | grep -v '__pycache__' | tar --no-xattrs -cf - -T - | tar -xf - -C $W
cat > $W/Dockerfile <<DOCK
FROM $BASE
COPY vllm /tmp/ergo_overlay/vllm
RUN SP=\$(python3 -c "import vllm,os;print(os.path.dirname(os.path.dirname(vllm.__file__)))") && \
    cp -r /tmp/ergo_overlay/vllm/. \$SP/vllm/ && rm -rf /tmp/ergo_overlay && find \$SP/vllm -name '__pycache__' -prune -exec rm -rf {} +
DOCK
find $W -type f | sed "s|$W/||"
COPYFILE_DISABLE=1 tar --no-xattrs -C $W -czf /tmp/ergo-ovl-ctx.tgz .
scp -q -o ControlPath=/tmp/ssh-%r@%h:%p /tmp/ergo-ovl-ctx.tgz ${NODE2:?set NODE2=user@host}:/scratch/work/
/tmp/n2.sh "cd /scratch/work && rm -rf ergo-ovl-ctx && mkdir ergo-ovl-ctx && tar -xzf ergo-ovl-ctx.tgz -C ergo-ovl-ctx 2>/dev/null; docker build -q -t vllm-rocm-ergo:$TAG ergo-ovl-ctx && echo built vllm-rocm-ergo:$TAG"
