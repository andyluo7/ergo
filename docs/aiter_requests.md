# AITER requests from the Ergo bring-up

Ergo's routed experts are gate-only ReLU² (`relu2_no_mul`) with MXFP4 weights, and each
expert's output gets an RMSNorm with a per-expert scale *before* the weighted top-k sum
(`moe_expert_output_rms_norm`). Per rank under EP8: 32 of 256 experts, hidden 8192,
intermediate 4096, top-8. What AITER 0.1.29.post1 offers for this today, and what would
close the gap to the B300 stacks (DeepGEMM MegaMoE in vLLM and SGLang).

## Status: covered by FlyDSL kernels in amd-kernels

Two FlyDSL packages in [andyluo7/amd-kernels](https://github.com/andyluo7/amd-kernels/tree/pr-ergo-fused-ep)
(upstream PRs Inferact/amd-kernels#30 and #31) cover these requests without AITER changes. `patches/0005` wires both into vLLM.

| Request | Status |
|---|---|
| 1. Per-route stage-2 output | Not needed: `moe/mxfp4_relu2_norm_h8192_i4096_e32_top8` keeps the unweighted route rows on chip and normalizes them in the same launch. |
| 2. Per-expert norm in the finalize | Done in that package: GEMM1, GEMM2 and the normalizing combine run in one launch after the sort. 13-55% faster than the split AITER path plus the Triton finalize, uniform routing, 1 to 1,024 tokens. |
| 3. Comm-fused EP MoE | Done: `moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8`. Dispatch, ReLU² experts, per-expert norm and combine in one launch per layer over xGMI IPC. 1.16-2.76x over all-gather + experts + reduce-scatter. Opt in with `VLLM_ROCM_ERGO_FUSED_EP=1` (DP = EP), used on decode steps. DP8+EP8 end to end: 17.5K tok/s at 512 concurrent requests vs 9.5K without it, GSM8K unchanged. |
| 4. Tunability | FlyDSL tile tables (`host.DISPATCH`) with a sweep script each (`sweep_dispatch.py`); both tuned on MI350X for Ergo's shapes. |
| 5. a8w4 `block_m=64` bug | Bypassed (the FlyDSL kernels do not use CK-Tile). Filed as [ROCm/aiter#9099](https://github.com/ROCm/aiter/issues/9099): still on AITER main, both stages, SiLU as well as ReLU² (`scripts/aiter_a8w4_bm64_repro.py`); the CK F8xMXF4 pipeline breaks at 4 M iterations per wave. Stopgap guard: [ROCm/aiter#9100](https://github.com/ROCm/aiter/pull/9100). |
| 6. MXFP8 activations for ReLU² | Done: both packages take bf16 rows and quantize them to MXFP8 in the routing launch, as the reference does. |

The sections below are the original asks, still useful for AITER itself.

## 1. Per-route stage-2 output (no top-k reduction)

**Today:** CK-Tile stage 2 always reduces the top-k routes into `[T, H]`. To get one
unweighted row per route, vLLM runs stage 1 with the top-k sort and stage 2 on a second,
top-1 sort of the `[T*K, I]` activations (`patches/0002`). It works and is bitwise
identical, but costs an extra sort and a zero-fill of `[T*K, H]`.

**Ask:** a stage-2 epilogue that stores each route's row to `out[token * topk + slot]`
(no atomics, no weights), selectable from `fused_moe` (for example
`stage2_scatter`-style, which today excludes Relu2).

## 2. Per-expert output RMSNorm fused into the finalize

**Today:** a separate Triton kernel (`expert_rmsnorm_weighted_sum`) reads the `[T*K, H]`
rows, normalizes each with its expert's scale, and does the weighted sum.

**Ask:** fuse it into stage 2, or into a dedicated finalize that reads each route row
once. The norm needs the whole 8192-wide row, so a stage-2 tile can't do it alone. Two
options: stage 2 also emits per-row sum-of-squares partials, or the finalize kernel is
tuned for this shape. SGLang reports that a gather-free route finalize halved finalize
time on B300.

## 3. Communication-fused MoE for ReLU² + per-expert norm

**Today:** FlyDSL comm-fused MoE and `MegaMoeTP` accept only SiLU, SwiGLU and SiTUv2.
`MegaMoeTP` also shards each expert's intermediate dimension across ranks, which Ergo
can't use: the per-expert norm needs the full expert output on one rank.

**Ask:** an EP variant (MoRI dispatch, ReLU² MXFP4 GEMMs, per-expert norm, combine) in
the spirit of DeepGEMM MegaMoE. SGLang measured +70% (1,243 to 2,116 tok/s) at batch
32, 135K context on 8x GB300 from MegaMoE.

## 4. Tunability of the ReLU² path

- `tuned_fmoe.csv` rows can't select the CK-Tile ReLU² stage 1 (tuned rows route
  stage 1 to CK, FlyDSL or OPUS kernels only), so `block_m` from the untuned
  heuristic is the only knob.
- `block_m=128` is rejected by the CK-Tile dispatcher ("Unsupported block_m value for
  moe_geem1 heuristic dispatch").
- FlyDSL has no ReLU² MoE kernel.

## 5. Bug: FP8-activation (a8w4) CK-Tile ReLU² is wrong at `block_m=64`

Filed as [ROCm/aiter#9099](https://github.com/ROCm/aiter/issues/9099), with a standalone repro (`scripts/aiter_a8w4_bm64_repro.py`, torch + aiter only). It also fails with SiLU, in stage 1 and in stage 2, on AITER main `2f019ba`.

Calling `cktile_moe_stage1`/`cktile_moe_stage2` with MXFP8 activations (from
`fused_dynamic_mxfp8_quant_moe_sort`) and `ActivationType.Relu2` on gfx950 gives
correct results at `block_m=32` for every size tested (relative error 0.17% vs an
MXFP8-activation reference, 1 to 4,096 tokens). At `block_m=64` the output is wrong:
100% relative error at 448 and 1,024 tokens, NaN from 2,048. Repro:
`W4A8_BM=64 scripts/test_moe_w4a8.py` (shapes: 32 local of 256 experts, hidden 8192,
intermediate 4096, top-8). The a8w4 instances only cover `block_m` 32 and 64, so large
batches can't use the faster tile.

## 6. MXFP8 activations for ReLU² through `fused_moe`

The gfx950 CK-Tile instances include FP8 activations with ReLU², and AITER's a8w4 path
quantizes both stages to MXFP8. That matches the reference model's numerics: it runs
its MXFP4 experts on MXFP8 activations. But `fused_moe` only selects bf16 activations
for `ActivationType.Relu2`. See the README's "MXFP8 activations (`patches/0003`)" section for what calling the
stages directly gives.
