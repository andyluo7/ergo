#!/bin/bash
# Rebuild ergo/rocm-all (= rocm-moe + the four independent branches) and ergo/monokernel-wip (= rocm-all + the
# monokernel commits listed in MONO_COMMITS) in the split worktree.
set -e
cd ~/code/_pr_work/vllm-ergo-split
MONO=${MONO_REF:-ergo/monokernel-wip}
mono_commits=$(git rev-list --reverse ergo/rocm-all..$MONO)
git checkout -q --detach
git branch -f ergo/rocm-all ergo/rocm-moe
git checkout -q ergo/rocm-all
for c in $(git rev-list --reverse origin/main..ergo/prefill-throttle-options) $(git rev-list --reverse origin/main..ergo/triton-draft-splitk) $(git rev-list --reverse origin/main..ergo/aiter-unified-attn) $(git rev-list --reverse origin/main..ergo/dbo-tp-ep); do git cherry-pick $c >/dev/null; done
git checkout -q --detach
git branch -f ergo/monokernel-wip ergo/rocm-all
git checkout -q ergo/monokernel-wip
for c in $mono_commits; do git cherry-pick $c >/dev/null; done
git log --oneline origin/main..HEAD | head -5
