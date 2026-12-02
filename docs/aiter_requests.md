# AITER requests from the Ergo bring-up

Ergo's routed experts are gate-only ReLU² (`relu2_no_mul`) with MXFP4 weights, and each
expert's output gets an RMSNorm with a per-expert scale *before* the weighted top-k sum
(`moe_expert_output_rms_norm`). Per rank under EP8: 32 of 256 experts, hidden 8192,
intermediate 4096, top-8. What AITER 0.1.29.post1 offers for this today, and what would
close the gap to the B300 stacks (DeepGEMM MegaMoE in vLLM and SGLang).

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
