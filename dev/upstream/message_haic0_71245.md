Hi haic0,

Thanks for taking the amd_kernels routes into your Ergo stack. Here is what I think #71245 needs to merge, plus the concrete changes for the routes in #71955 / #71956. Everything below is on `andyluo7/vllm` branch `ergo/rocm-moe` (on main `f656ef94f`) if you want to copy code.

## 1. #71245: open review items

1. **jeejeelee's "changes requested"** only said "merge #71117 first". #71117 merged on 12-04, so please rebase #71245 on current main and ask jeejeelee to re-review (or dismiss the review).
2. **simondanielsson, docs:** move the deployment section out of `docs/models/supported_models.md` into the Ergo recipe (#71232); keep at most one line in the supported-models table.
3. **simondanielsson, overlap with #58731** (shantipriya-amd, "Wire relu2 (non-gated) activation into AITER fused MoE backend"): both PRs add the ReLU² activation mapping in `_aiter_ops.py`, the gate-only weight shuffle in `oracle/mxfp4.py` and ReLU² support in `rocm_aiter_moe.py`. Please agree with shantipriya-amd on one split: e.g. #58731 carries the activation mapping + weight shuffle, #71245 keeps the Ergo-specific parts (per-route stages, `post_gemm2_hook`, finalize). I can validate either PR on 8x MI350X (GSM8K + serving) to speed up the merge.
4. **simondanielsson, layout** (no `common/`, NVIDIA files untouched): looks done in the current head (only `amd/` files change). Worth replying on his inline comments so they get resolved.

## 2. #71245: one fix to fold in (mid-serving Triton JIT in the finalize)

`fused_post_expert_finalize` (the per-expert-norm finalize your `_finalize_routes` calls) gets a separate Triton variant for GEMM2 outputs under vs over 2 GiB (ROCm buffer ops specialize on it). With `--max-num-batched-tokens` >= 16K (16K tokens x 8 routes x 8192 x bf16 = 2 GiB) the profile run only compiles the large variant, so the first mid-size prefill chunk compiles the small one while serving. That rank stalls while it compiles, and every other rank waits on it at the next all-reduce. Fix: compile it once at load with every route remote, so nothing is read:

```python
    def process_weights_after_loading(self) -> None:
        ...
        experts.post_gemm2_hook = self._finalize_routes
        if not self.tp_experts:
            self._warm_up_finalize()

    def _warm_up_finalize(self) -> None:
        """Compile the finalize for GEMM2 rows under 2 GiB, a variant ROCm's
        buffer ops specialize on: at max_num_batched_tokens >= 16K the profile
        run only reaches the larger one, and mid-size prefill chunks would
        compile it while serving. Every route is remote, so nothing is read."""
        device = self.router_bias.device
        hidden_size = self.shared_expert_output_norm.scale.shape[-1]
        rows = torch.zeros(self.top_k, hidden_size, dtype=torch.bfloat16, device=device)
        ids = torch.zeros(1, self.top_k, dtype=torch.int32, device=device)
        self._finalize_routes(
            UnfinalizedMoEOutput(
                gemm2_permuted=rows,
                expert_weights=torch.zeros(1, self.top_k, device=device),
                expanded_idx_to_permuted_idx=ids - 1,
                topk_ids=ids,
            ),
            torch.empty(1, hidden_size, dtype=torch.bfloat16, device=device),
        )
```

`--jit-monitor-verbose` shows whether any Triton kernel still compiles "during inference" after startup.

## 3. #71955 / #71956: amd_kernels routes instead of `VLLM_ROCM_ERGO_FUSED_EP`

amd-kernels #30 / #31 now have op entries (heads `b5a6543` / `421e4c6`), in the convention the DeepSeek-V4.1 routes use (`vllm/models/deepseek_v41/amd/akr_*.py`). Suggested changes:

- **Declare the routes** in `vllm/models/ergo/amd/akr_routes.py`:
  ```python
  ROUTES = AmdKernelsRoutes("ergo", ("relu2_norm_experts", "fused_ep"))
  MAX_ROWS = 1024  # rows per rank of the largest step fused_ep serves
  ```
  (add `"allreduce_boundary"` later with the boundary follow-up). Users switch them with `--kernel-config '{"amd_kernels": {"disabled_routes": ["fused_ep"]}}'`; on by default where amd-kernels is installed on gfx950 and the layout fits.
- **#71955, rank-local experts:** at load, `prepare_relu2_norm_expert_weights(w13, w13_scale, w2, w2_scale, top_k, shuffled=True)` on the AITER-shuffled tensors (no copy; returns a reason string where it does not serve). Per call, `relu2_norm_experts_blocker(...)` then `relu2_norm_experts(...)`, wrapped in `covered()` so declined calls log once and take the staged path. To keep `rocm_aiter_moe.py` free of amd-kernels imports, the experts class only calls a hook the model sets:
  ```python
  # modular_kernel.FusedMoEExperts
  # Set beside a post_gemm2_hook: runs the experts and the hook's finalize in
  # one call where it serves `(hidden_states, topk_weights, topk_ids, output)`
  # and returns True; False (nothing launched) leaves the experts to run.
  post_gemm2_fused: Callable[[Tensor, Tensor, Tensor, Tensor], bool] | None = None
  ```
  and in `AiterMxfp4Experts.apply`, before the split stages:
  `if fused is not None and fused(hidden_states, topk_weights, topk_ids, output): return`.
  The amd-kernels entry also serves prefill-size calls (up to 32,767 tokens a call; 16K tokens: 2.14 ms vs 2.97 ms for the CK stages), so no 1,024-row cap is needed on this route.
- **#71956, fused EP:** replace the env check with `ROUTES.on("fused_ep")` plus `relu2_norm_expert_parallel_blocker(rank, world, cpu_group, None, hidden=..., inter=..., top_k=..., experts_per_rank=..., max_tokens=MAX_ROWS)` at construction (DP = EP, TP 1, no EPLB / sequence-parallel MoE checked on the vLLM side); at load, `relu2_norm_expert_parallel(...)` once per process + `warm_up(weights)` (collectives, same order on every rank, before graph capture); per step, the stock path when `dp_max_tokens(m) > MAX_ROWS`. Drop `VLLM_ROCM_ERGO_FUSED_EP` from `envs.py`.
- **Docs:** add an "Ergo routes" table to `docs/features/amd_kernels.md` (route, what it replaces, rows served).
- **Pin:** bump `AMD_KERNELS_TAG` in `docker/Dockerfile.rocm` once #30 / #31 merge.

Reference implementation: `vllm/models/ergo/amd/akr_routes.py`, `akr_experts.py` and the `post_gemm2_fused` hook on `ergo/rocm-moe` (commit `5d49c17bc0`). Measured there on 8x MI350X: GSM8K 98.50 % (TP4 + EP4), 97.75 % (TP8 + EP8), 98.00 % (DP8 + EP8); throughput equal to the env-switch version with acceptance fixed at 3.96 (TP4 c1 / c8 / c16 282 / 1,163 / 1,639 vs 282 / 1,159 / 1,647; DP8 c8 / c32 918 / 2,300 vs 918 / 2,335).

## 4. What I will send as follow-ups on top of your stack (not for these PRs)

Once #71245 lands, rebased onto your `amd/` layout, one PR each:
1. Fused all-reduce + Ergo boundary at TP4 / TP8 (route `allreduce_boundary`, amd-kernels #42) with the shared expert on a second stream: TP8 decode step 3 % faster at c1; TP4 AgentX c8 9,947 -> 10,008 tok/s/GPU at higher P90 interactivity. Also routed scaling inside AITER's biased top-k (one launch less a layer).
2. torch.compile of the Ergo backbone on ROCm (piecewise graphs for mixed prefill-decode steps, which run eager today): about half of the AgentX interactivity gap we measured on main at TP4.
3. MXFP8 activations for mid-size ReLU² calls (512-16K routes) and per-route bookkeeping in one launch, if #71245 / #71955 do not already cover them.

Let me know if you want a different split, or if you would rather take any of these into your PRs.
