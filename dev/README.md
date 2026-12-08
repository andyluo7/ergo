# Development scripts and notes

Helpers used while building round 6 (the monokernel and the B200 comparison); not needed to reproduce the results
(see the top-level README and `agentx/`). Paths assume a work directory `/data/work` (or `/scratch/work`) on the node;
`n.sh` / `n2.sh` take the node from `NODE1` / `NODE2`.

| path | what |
|---|---|
| `monokernel/NOTES.md` | the MoE-layer monokernel: design, status, measured numbers, lessons |
| `scripts/sync*.sh`, `run*.sh`, `check.sh`, `compile_check.py` | kernel dev loop: copy the package to a node, run the 8-GPU check |
| `scripts/ergo_overlay*.sh` | build an image FROM a base image plus the worktree's changed `vllm/` files |
| `scripts/serve_mono*.sh`, `speed_arm.sh`, `prof_arm.sh`, `prefill_prof.sh` | serve with / without `--monokernel` (+GSM8K), TPOT A/B, profiles |
| `scripts/agentx1.sh`, `agentx2.sh`, `collect_results.sh`, `agentx_pareto.py` | AgentX sweeps on two nodes, result collection (scrubbed), Pareto chart |
| `scripts/agentx/` | DP behind a sticky-session proxy, trace analysis |
| `scripts/tp4_pair.sh` | two TP4 + EP4 AgentX servers a node (GPUs 0-3 and 4-7), each its own client |
| `scripts/validate_main.sh`, `docker-main/` | an image from vLLM main + the split branches; smoke, GSM8K and AgentX on it |
| `marlowe_review.md` | MarloweAI's SGLang Ergo stack on MI355X: what we borrowed (TP4 + EP4) and what is left |

## Split branches on vLLM main

`andyluo7/vllm`, each on vLLM main `f656ef94f` (Ergo merged as #71117). Upstream status and the drafted PR bodies:
[`upstream/README.md`](upstream/README.md).

| branch | content |
|---|---|
| `ergo/triton-draft-splitk` | Triton attention: split-K for non-causal (DSpark draft) blocks, window segments with a query margin (patch 0008); same change as vllm#61760 |
| `ergo/aiter-unified-attn` | AITER unified attention warm-up (no mid-serving JIT) and long prefill chunks through AITER FP8 flash attention (0007, 0010) |
| `ergo/prefill-throttle-options` | `--prefill-schedule-min-decodes`, `--prefill-schedule-free-tokens`, with a scheduler test (0014) |
| `ergo/dbo-tp-ep` | DBO `all-reduce-overlap` with expert parallelism on one DP rank |
| `ergo/rocm-torch-compile` | the backbone compiled on ROCm (also in `rocm-moe`) |
| `ergo/rocm-moe` | Ergo on ROCm: AITER / amd-kernels ReLU² MXFP4 experts, fused EP, fused all-reduce boundary (TP4 / TP8), shared-expert stream, router scale, torch.compile on ROCm; the amd-kernels calls are `kernel_config.amd_kernels` routes (`relu2_norm_experts`, `fused_ep`, `allreduce_boundary`) |
| `ergo/rocm-all-v2` | all of the above, the tested combination (`scripts/rebuild_branches.sh`; `ergo/rocm-all` is the round-7 build) |
| `ergo/monokernel-wip-v2` | `rocm-all-v2` + the MoE-layer monokernel with sentinel all-reduce words and the next layer's attention front, not for upstream yet |

amd-kernels: `andyluo7/amd-kernels` branches `pr-ergo-relu2-norm-experts` (#30), `pr-ergo-fused-ep` (#31) and
`pr-ergo-allreduce-boundary` (the 4/8-rank fused all-reduce boundary; no PR yet), each with its op-entry family and
entry tests.
