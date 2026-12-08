# Upstream plan (2026-12-09)

Duplicate check (vLLM AGENTS.md: no duplicate PRs) changed the plan:

| Item | Branch | Upstream overlap | Action |
|---|---|---|---|
| amd-kernels all-reduce + Ergo boundary (4/8 ranks) + op entry | `andyluo7/amd-kernels:pr-ergo-allreduce-boundary` | none | new PR, body `ak_allreduce_boundary.md` |
| amd-kernels #30 / #31 | pushed (op entries, entry tests, README) | - | add the section in `ak30_31_op_entry_addendum.md` to both bodies |
| PR-A Triton split-K for draft blocks | `ergo/triton-draft-splitk` | vllm#61760 (same change) | no PR; comment `comment_61760_prA.md` |
| PR-B AITER unified attention JIT warmup + FP8 long prefill | `ergo/aiter-unified-attn` | vllm#49170 (warmup) | comment `comment_49170_warmup.md`; FP8 long prefill (+1.3 % c64) held |
| PR-C prefill throttle knobs | `ergo/prefill-throttle-options` | - | held: core scheduler fields, mixed results (TTFT down, P90 interactivity down) |
| PR-D Ergo ROCm MoE stack + amd_kernels routes | `ergo/rocm-moe` | haic0 #71245 / #71955 / #71956 / #71957 | no competing PR; offer the deltas on top of #71245 (routes in place of `VLLM_ROCM_ERGO_FUSED_EP`, TP4/TP8 fused boundary + shared-expert stream, torch.compile on ROCm, MXFP8 mid-size calls, prefill-size experts) |
| PR-E DBO all-reduce-overlap with EP on one DP rank | `ergo/dbo-tp-ep` | vllm#72854 (new tp-ep-overlap schedule, 23 files) | PR body `prE_dbo_tp_ep.md` explains the difference; or post it as a comment on #72854 |

## Commands (run as andyluo7)

```bash
cd ~/code/_pr_work/ergo-mono/prs
export GH_TOKEN=$(gh auth token -u andyluo7)

# amd-kernels: new PR
gh pr create -R Inferact/amd-kernels --head andyluo7:pr-ergo-allreduce-boundary --base main \
  --title "[Norm] Ergo: all-reduce + sublayer boundary on 4 or 8 ranks, hidden 8192" --body-file ak_allreduce_boundary.md

# amd-kernels #30 / #31: append the op-entry section before "## Tests"
for n in 30 31; do
  gh pr view $n -R Inferact/amd-kernels --json body -q .body > /tmp/b$n.md
  python3 - "$n" <<'PY'
import sys; n = sys.argv[1]
body = open(f"/tmp/b{n}.md").read(); add = open("ak30_31_op_entry_addendum.md").read().split("-->", 1)[1].strip()
open(f"/tmp/b{n}.md", "w").write(body.replace("## Tests", add + "\n\n## Tests", 1))
PY
  gh pr edit $n -R Inferact/amd-kernels --body-file /tmp/b$n.md
done

# vLLM comments
gh pr comment 61760 -R vllm-project/vllm --body-file comment_61760_prA.md
gh pr comment 49170 -R vllm-project/vllm --body-file comment_49170_warmup.md

# vLLM PR-E (after reviewing the diff and rerunning the test yourself)
gh pr create -R vllm-project/vllm --head andyluo7:ergo/dbo-tp-ep --base main \
  --title "[DBO] All-reduce overlap with expert parallelism on one DP rank" --body-file prE_dbo_tp_ep.md
```

Branches on andyluo7/vllm: `ergo/rocm-all-v2` and `ergo/monokernel-wip-v2` are the rebuilt aggregates (the old
`ergo/rocm-all` / `ergo/monokernel-wip` need a force-push to match).
