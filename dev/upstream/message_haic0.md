Hi — thanks for upstreaming the Ergo ROCm stack (#71245, #71955, #71956, #71957) on top of amd-kernels #30 / #31. Two things on our side that could fit it:

1. amd-kernels #30 / #31 now have op entries (`amd_kernels.moe.relu2_norm_experts*`, `relu2_norm_expert_parallel*`, with blockers and `prepare_*`), like the DeepSeek-V4.1 kernels. On vLLM those plug into `kernel_config.amd_kernels` routes instead of `VLLM_ROCM_ERGO_FUSED_EP`: on by default where the package is installed and the layout fits, `disabled_routes` to switch off, and the AITER experts reach the fused call through a `post_gemm2_fused` hook without importing amd-kernels. Our version on main: https://github.com/andyluo7/vllm/tree/ergo/rocm-moe (`vllm/models/ergo/amd/akr_*.py`). Throughput matches the env-switch version at TP4 / TP8 / DP8; GSM8K 97.75-98.5 %.
2. Follow-ups we measured, which could go on top of #71245 once it lands:
   - fused all-reduce + Ergo boundary on 4 or 8 ranks (amd-kernels #42), with the shared expert on a second stream: TP4 AgentX c8 9,947 -> 10,008 tok/s/GPU at higher P90 interactivity, TP8 decode step 3 % faster at c1;
   - torch.compile of the backbone on ROCm (piecewise graphs for mixed prefill-decode steps);
   - MXFP8 activations for mid-size ReLU² calls and amd-kernels' prefill-size calls (up to 32,767 tokens).

Would you rather take (1) into #71956, or should I send it as a follow-up? Happy to rebase (2) onto your `common/` layout.
