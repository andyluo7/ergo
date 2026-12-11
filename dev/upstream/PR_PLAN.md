# PR plan: upstreaming the Ergo MI350X optimizations (2026-12-09)

> **Updated MI355X AgentX submission tracker (Round 11 / Wave 3):** see [`MI355X_AGENTX_PRS.md`](MI355X_AGENTX_PRS.md).

Ordered by when they can go. "Ours" = we open it; "haic0" = goes through haic0's Ergo ROCm stack.

| # | PR | Repo | Owner | Gain | Status | Next step / trigger |
|---|---|---|---|---|---|---|
| 1 | ReLU² MXFP4 experts + per-expert norm, op entry | amd-kernels #30 | ours | the experts kernel everything else uses | open, review required | ping reviewers |
| 2 | Fused expert-parallel MoE, op entry | amd-kernels #31 | ours | DP8 c512 9,456 -> 17,459 tok/s | open | ping reviewers |
| 3 | Fused all-reduce + Ergo boundary, 4 / 8 ranks | amd-kernels #42 | ours | kernel 1.06-1.48x; TP4 AgentX +0.6-2.4 % tput, +5 % intvty | opened 12-09 | review |
| 4 | Ergo on gfx950 (AITER ReLU² experts) + finalize warm-up fix | vllm #71245 | haic0 | MoE off emulation: c1 31 -> 358 tok/s (with the rest of our stack) | changes requested | haic0 |
| 5 | amd_kernels routes for #1 / #2 (no env switch) | vllm #71955 / #71956 | haic0 (agreed 12-09) | parity, cleaner config | haic0 takes it | none for us |
| 6 | DBO all-reduce-overlap with EP on one DP rank | vllm, `ergo/dbo-tp-ep` | ours | 64K TTFT -15-17 %, mixed c8 +13 % (TP8 and TP4) | opened: [vllm#73156](https://github.com/vllm-project/vllm/pull/73156) (12-10) | waiting for review |
| 7 | Fused boundary route + shared-expert stream at TP4 / TP8 | vllm, follow-up on #71245 | ours | TP8 decode step -3 % at c1; TP4 AgentX as #3 | ready on `ergo/rocm-moe` | after #71245 and #3 merge (needs the amd-kernels pin bump) |
| 8 | torch.compile the Ergo backbone on ROCm | vllm, follow-up on #71245 | ours | piecewise graphs for mixed steps; half of the main-branch TP4 AgentX gap | `ergo/rocm-torch-compile` | after #71245 merges (moves to `vllm/models/ergo/amd/model.py`) |
| 9 | Prefill-size experts (<= 32,767 tokens) and MXFP8 mid-size calls | vllm, follow-up on #71955 | ours | 16K-token MoE 2.97 -> 2.14 ms; TTFT 16K 472 ms | on `ergo/rocm-moe` | after #71955 merges; diff against it first (part may already be there) |
| 10 | gfx950: 64 split-K segments up to CUs / (32 x KV heads) requests | vllm, follow-up on #61760 | ours | DSpark draft attention 190 -> 128 us at 8 x 128K | #61760's author agreed (12-09) | rebase on #61760 once merged, re-measure, open (~10 lines in `triton_attn.py`) |
| 11 | AITER unified attention warm-up gaps (layer-type split-KV variants, slot-mapping alignment) | vllm #49170 | a-sidorova | 24 -> 0 mid-serving compilations | posted on #49170 | if no reply by 12-23, open our own PR citing #49170 |
| 12 | Routed scale inside AITER's biased top-k | vllm | ours | one launch less per MoE layer | on `ergo/rocm-moe` | small; bundle into #7 |

Not proposed: prefill-throttle knobs (core scheduler fields, mixed AgentX result), long-prefill AITER FP8 flash
attention (+1.3 % at c64; revisit if long-context TTFT matters), the monokernel (c1 +4 %, c2 -4.5 % vs stock).

## #6 DBO: decision rule

Our change is one condition in `ParallelConfig` (+ tests, docs); #72854 adds a new 23-file schedule for the same
deployments plus sequence-parallel MoE and hybrid models. Our comment asks whether the non-sequence-parallel case can
stay on `all-reduce-overlap`.
- They agree, or no answer by 12-16: open `prE_dbo_tp_ep.md` (add the TP4 rows, your review statement; rerun
  `tests/v1/worker/test_dbo_pure_tp.py`).
- They fold the condition into #72854: no PR.
- They want everything in `tp-ep-overlap`: no PR; review #72854 on Ergo instead.

## #10 after #61760

#61760 already does non-causal split-K and window segments for multi-query rows (our patch 0008). What it lacks is the
gfx950 segment rule: today gfx950 takes the CDNA3 rule (64 segments up to about two programs per CU). Follow-up:
rebase `ergo/triton-draft-splitk`'s `triton_attn.py` hunk on #61760, re-run `dev/scripts/bench_draft_attn.py` on
MI350X (16 vs 64 segments, 1-15 requests), open "[ROCm][Attention] gfx950: 64 split-K segments for small batches".
