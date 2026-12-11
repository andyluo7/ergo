# Upstream PR List for MI355X Precision-Compliant AgentX Submission

Target Pareto: [`agentx/pareto_mi355x_vs_b200_compliant.png`](../../agentx/pareto_mi355x_vs_b200_compliant.png)
(see [`dev/round11/README.md`](../round11/README.md) for full benchmark tables, profiling analysis, and GSM8K verification).

Goal: land all required changes upstream across `Inferact/amd-kernels`, `vllm-project/vllm`, and `ROCm/aiter` so the
official vLLM ROCm Docker image and SemiAnalysis AgentX submission recipes reproduce the full precision-compliant
MI355X frontier (`c1` through `c64`, dominating SGLang B200 on both axes without INT4 QuickReduce).

---

## 1. `Inferact/amd-kernels` (merge first, then bump pin in vLLM Dockerfile)

| # | PR | Status | Owner | Role in MI355X Pareto |
|---|---|---|---|---|
| **AK-1** | [Inferact/amd-kernels#30](https://github.com/Inferact/amd-kernels/pull/30) — ReLU² MXFP4 experts + per-expert output RMSNorm (`e32`/`e64`, op entry) | **OPEN** | `andyluo7` | Core routed-expert kernel for all TP4 (`E=64`) and TP8 (`E=32`) points |
| **AK-2** | [Inferact/amd-kernels#42](https://github.com/Inferact/amd-kernels/pull/42) — Fused all-reduce + Ergo sublayer boundary (4 & 8 ranks, op entry) | **OPEN** | `andyluo7` | Fused `allreduce_boundary` route for TP4 & TP8 (`18..144` rows at TP4, decode/verify at TP8) |
| *(opt)* | [Inferact/amd-kernels#31](https://github.com/Inferact/amd-kernels/pull/31) — Fused EP8 MoE (DP8+EP8) | **OPEN** | `andyluo7` | Not required for the TP4/TP8 AgentX Pareto (only for DP8+EP8) |

---

## 2. `vllm-project/vllm` — Already OPEN PRs (Foundation, Attention, DBO)

| # | PR | Status | Owner | Role in MI355X Pareto |
|---|---|---|---|---|
| **V-1** | [vllm#71245](https://github.com/vllm-project/vllm/pull/71245) — Enable Ergo MXFP4 on ROCm (`AITER ReLU²` + finalize warm-up) | **OPEN** | `haic0` | Base Ergo ROCm enablement (required foundation) |
| **V-2** | [vllm#71955](https://github.com/vllm-project/vllm/pull/71955) — Fuse Ergo rank-local MXFP4 MoE + expert RMSNorm | **OPEN** | `haic0` | Wires `amd-kernels#30` into Ergo's MoE path |
| **V-3** | [vllm#73156](https://github.com/vllm-project/vllm/pull/73156) — `[DBO] All-reduce overlap with expert parallelism on one DP rank` | **OPEN** | `andyluo7` | Enables DBO on TP4+EP4 and TP8+EP8 (`DP=1`); critical for TP4 `c6–c16` and TP8 `c32/c64` (`+21.5% / +45%` at `c64`). *(Coordinate with [vllm#72854](https://github.com/vllm-project/vllm/pull/72854).)* |
| **V-4** | [vllm#61760](https://github.com/vllm-project/vllm/pull/61760) — Split-K for non-causal speculative rows + window segments for multi-query rows | **OPEN** | `zhentaocc` | Core DSpark draft attention speedup on Triton |
| **V-5** | [vllm#49170](https://github.com/vllm-project/vllm/pull/49170) — Warmup for AITER unified attention | **OPEN** | `a-sidorova` | Eliminates mid-serving Triton JIT stalls *(ensure layer-type split-KV & slot-mapping alignment gaps commented on `#49170` are included, or open a small follow-up)* |

*(Note: [vllm#71956](https://github.com/vllm-project/vllm/pull/71956) and [vllm#71957](https://github.com/vllm-project/vllm/pull/71957) are DP8+EP8-only and not required for the AgentX TP4/TP8 frontier.)*

---

## 3. `vllm-project/vllm` — New PRs to Open (ready on `andyluo7/vllm`)

All code is implemented, verified (`check_layer.py` + GSM8K `98.0–98.5%`), and pushed on [`andyluo7/vllm`](https://github.com/andyluo7/vllm):

| # | Proposed PR | Source branch & commits (`andyluo7/vllm`) | Depends on | Role & Measured Impact |
|---|---|---|---|---|
| **V-6** | **Fused boundary route, shared-expert stream, non-yielding DBO `AR(shared)` overlap, and routed scale in top-k** | `ergo/rocm-moe` (`32d1cf79d7`, `13b251a8db`, `c13508350e`, `481ba7c6e9`, `5d49c17bc0`) + `ergo/tp4-opt` (`2cdb77f587`, `4a3f230d9b`) | AK-2, V-1, V-3 | Wires `amd-kernels#42`; overlaps `AR(shared)` on DBO's `comm_stream` without yielding — eliminates `162.6 ms` exposed RCCL bubble (`-30.5%` 64K TTFT, `-11.5%` 110K TTFT) |
| **V-7** | **`torch.compile` Ergo backbone on ROCm** | `ergo/rocm-torch-compile` (`ad79a23a95`) | V-1 | Piecewise CUDA graphs for mixed prefill/decode steps |
| **V-8** | **Prefill-size experts (`<= 32,767` tokens) + MXFP8 mid-size calls + no MoE Triton JIT** | `ergo/rocm-moe` (`93cbf55709`, `16a5466fee`, `c94aa08dc4`) | AK-1, V-2 | `16K` MoE `2.97 -> 2.14 ms`; diff against `#71955` once merged to avoid duplication |
| **V-9** | **AITER unified attention FP8 Flash Attention long-prefill path + `6,144` threshold for multi-KV-head (TP4)** | `ergo/rocm-all` (`418f7051ea`) + `ergo/tp4-opt` (`26af7611b3`) | none (**can open now**) | `1.34–1.38x` faster global attention on 8K TP4 DBO microbatches (`-4.0%` 110K TTFT); keeps `12,288` default for `KVH=1` (TP8) |
| **V-10** | **`gfx950` 64-segment split-K rule for small batches (DSpark draft)** | `ergo/triton-draft-splitk` (`d43118fb29`, ~10 lines in `triton_attn.py`) | V-4 (`#61760`) | DSpark draft attention `190 -> 128 us` at `8 x 128K` |
| **V-11** | **Ergo FlyDSL MoE-layer monokernel (TP4+EP4 & TP8+EP8, `s <= 16`, `--monokernel`)** | `ergo/monokernel-wip` (`ff3423dce0..62b4feeb6c`) + `ergo/tp4-opt` (`a7808891dc`, `2573ec592e`) | V-1, V-2 | Drives high-interactivity & mid-curve frontier: TP8 `c1` (`2,918 @ 334.0`), `c4` (`3,759 @ 278.3`), `c8` (`6,110 @ 255.2`), and TP4 `c6–c14` (`+23.3%` `c=1` decode; TP4 `87.6–180.7 us`, TP8 `60.9–123.1 us`) |

---

## 4. `ROCm/aiter` — Tuned BF16 GEMM Configs

| # | PR | Status | Owner | Role & Measured Impact |
|---|---|---|---|---|
| **A-1** | [ROCm/aiter#9621](https://github.com/ROCm/aiter/pull/9621) — Add Ergo TP4/TP8 BF16 GEMM configs for gfx950 (87 rows in `ergo_bf16_tuned_gemm.csv` + 6 MI355X updates in `llama70B_bf16_tuned_gemm.csv`) | **OPEN** | `andyluo7` | Adds FlyDSL rows for `shared_up (2048, 8192)` (`1.21–1.51x`), `router (256, 8192)` (`1.18–1.71x`), `wqkv (2560, 8192)` (`1.28–1.38x`), `wo/sh_dn (8192, 2048)` small-`M` (`1.25–1.62x`), and overrides slow `llama70B` `wo/sh_dn` `M=512..4096` rows to `torch` (`6–19%` faster) |

---

## 5. Docker Image & AgentX Submission Recipes

Prebuilt image (ready to retag for SemiAnalysis AgentX submission while upstream PRs finish merging):
- **Image:** `docker.io/aigmkt/ergo-vllm-261211:latest`
- **Digest:** `sha256:b0aa564310a9810fb13da4e9adbd4028be7e45713d93dcf0e98d0d9b926efd9d`
- **Contents:** vLLM ROCm nightly `899943466f2da961fc8b31da38a951547966b749` + `andyluo7/vllm` `ergo/tp4-opt` Wave 3 (`2573ec592e`, `MAX_ROWS=16` default) + `amd-kernels` (`#30/#31/#42`) + `vllm-rs 0.1.0` + `ROCm/aiter#9621` Ergo BF16 GEMMs (`Entrypoint: ["vllm", "serve"]`).

Once the PRs above merge and the upstream vLLM ROCm Docker image pins the merged `amd-kernels` & `aiter` commits (and
includes the `vllm-rs` Rust frontend binary):

### Precision Compliance Rules (all points)
- Native BF16 inputs / FP32 accumulation for all-reduces (**do not set** `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION`).
- FP8 KV cache on the 16 global layers only (`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window`); 48 SWA
  layers and 5 DSpark draft layers remain BF16.
- DSpark `K = 6` at InferenceX golden thinking-on `AL = 3.96` (`ADAPTIVE = 0`).

### Shared Flags & Environment
```bash
export VLLM_ROCM_USE_AITER=1
export VLLM_USE_RUST_FRONTEND=1
export VLLM_ROCM_ERGO_FUSED_AR_NORM=1
export VLLM_ROCM_ERGO_OVERLAP_SHARED_AR=1

COMMON_FLAGS="\
  --attention-backend ROCM_AITER_UNIFIED_ATTN \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
  --moe-backend aiter --enable-expert-parallel \
  --enable-prefix-caching --async-scheduling --max-model-len 1048576 \
  --speculative-config '{\"method\":\"dspark\",\"model\":\"Ergo-dspark\",\"num_speculative_tokens\":6,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.96,\"attention_backend\":\"TRITON_ATTN\"}'"
```

### Three Operating Regimes on the MI355X Frontier
1. **High interactivity (`c1–c8`, TP8 + EP8):**
   - Env: `VLLM_ERGO_MONO_MAX_ROWS=16 VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1`
   - Flags: `--tensor-parallel-size 8 --max-num-batched-tokens 16384 --prefill-schedule-interval 128 --monokernel`
   - Measured: `c1` `2,918 @ 334.0`, `c4` `3,759 @ 278.3`, `c8` `6,110 @ 255.2`.
2. **Mid-interactivity (`c6–c14`, TP4 + EP4, 2× 4-GPU servers/node):**
   - Env: `VLLM_ERGO_MONO_MAX_ROWS=16 VLLM_ROCM_AITER_LONG_PREFILL_Q_LEN=6144`
   - Flags: `--tensor-parallel-size 4 --max-num-batched-tokens 32768 --prefill-schedule-interval 128 --monokernel --enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536`
   - Measured: `c6` `7,502 @ 192.7`, `c8` `10,568 @ 156.7` (`10,237 @ 162.6` at `psi 96`), `c10` `13,528 @ 135.5`, `c12` `13,627 @ 120.1`, `c14` `15,437 @ 116.3` (`15,169 @ 119.3`).
3. **Peak throughput (`c32–c64`, TP8 + EP8):**
   - Env: `VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1`
   - Flags: `--tensor-parallel-size 8 --max-num-batched-tokens 32768 --prefill-schedule-interval 96 --enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536`
   - Measured: `c32` `17,788 @ 96.4`, `c64` `25,326 @ 42.1`.

---

## 6. Recommended Execution Order
1. **Unblock open PRs:** drive review/merge on `Inferact/amd-kernels#30, #42`, `ROCm/aiter#9621`, and `vllm#71245, #71955, #73156, #61760, #49170`.
2. **Open remaining unblocked PR immediately:** **V-9** (`vllm` FP8 FA long-prefill + 6,144 TP4 threshold).
3. **Follow-ups once `vllm#71245` + `amd-kernels#42` land:** open **V-6**, **V-7**, and **V-11** (monokernel).
4. **Follow-ups once `vllm#71955` and `#61760` land:** open **V-8** and **V-10**.
