Thanks for taking the routes. On #71245 itself, to get it to merge:

Reviewers' open items
1. jeejeelee's "changes requested" was "merge #71117 first". #71117 merged on 12-04, so rebase on main and ask jeejeelee to re-review / dismiss.
2. simondanielsson: move the deployment section from `docs/models/supported_models.md` to the recipe (#71232).
3. simondanielsson: #58731 (shantipriya-amd) wires relu2 into the AITER fused MoE too. Agree with shantipriya-amd which PR carries the activation mapping and the gate-only weight shuffle, so the two do not conflict in `rocm_aiter_moe.py` / `oracle/mxfp4.py`. I can validate either on 8x MI350X.

One fix worth folding into #71245
4. Mid-serving Triton JIT in the finalize. `fused_post_expert_finalize` specializes on GEMM2 rows under vs over 2 GiB (ROCm buffer ops). With `--max-num-batched-tokens` >= 16K the profile run only reaches the large variant, so the first mid-size prefill chunk compiles the other one while serving, and every rank waits on it in the next all-reduce. We warm it once at load with all routes remote (nothing read): `_warm_up_finalize` in https://github.com/andyluo7/vllm/blob/ergo/rocm-moe/vllm/models/ergo/nvidia/moe.py (about 20 lines, `ErgoMoE.process_weights_after_loading`).

Follow-ups we will send on top once #71245 lands (not for #71245)
- MXFP8 activations for mid-size ReLU² calls (512-16K routes), per-route bookkeeping in one launch, routed scale inside AITER's biased top-k.
- TP4 / TP8 fused all-reduce boundary + shared-expert stream (amd-kernels #42), torch.compile of the backbone on ROCm, prefill-size amd-kernels experts.
