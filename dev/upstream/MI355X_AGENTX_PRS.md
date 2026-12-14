# Upstream PR List for MI355X Precision-Compliant AgentX Submission

Target Paretos: [`agentx/pareto_mi355x_vs_b300_compliant.png`](../../agentx/pareto_mi355x_vs_b300_compliant.png) and
[`agentx/pareto_mi355x_vs_b200_compliant.png`](../../agentx/pareto_mi355x_vs_b200_compliant.png)
(see [`dev/round12/README.md`](../round12/README.md) for Wave 4b 100% BF16-Q compliant `c32–c80` & B300-parity `3600s` results,
and [`dev/round11/README.md`](../round11/README.md) for `c1–c14` TP8/TP4 monokernel results).

Goal: land all required changes upstream across `Inferact/amd-kernels`, `vllm-project/vllm`, and `ROCm/aiter` so the
official vLLM ROCm Docker image and SemiAnalysis AgentX submission recipes reproduce the full **100% Amazon-policy-compliant
(strict BF16-Q)** MI355X frontier (`c1` through `c80`, dominating SGLang B200 on both axes and closing the `c32`/`c64` gap vs B300).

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
| **V-9** | **AITER unified attention long-prefill FlashAttention (`BF16 Q` + `FP8 Q`), `disable_flashinfer_q_quantization` compliance flag, and `6,144` / `8,192` thresholds** | `ergo/rocm-all` (`418f7051ea`) + `ergo/tp4-opt` (`26af7611b3`, `dc25463431`) | V-5 (warmup part) / none (attn part) | Honors `--attention-config '{"disable_flashinfer_q_quantization":true}'` (Amazon strict BF16-Q policy), dispatches BF16 `flash_attn_varlen_func` over dequantized FP8 KV (`1.28×` at `16K/128K`), lowers `_LONG_PREFILL_QUERY_LEN` to `8,192` (`6,144` on TP4), and updates unified-attn warmup for BF16 Q |
| **V-10** | **`gfx950` 64-segment split-K rule for small batches (DSpark draft)** | `ergo/triton-draft-splitk` (`d43118fb29`, ~10 lines in `triton_attn.py`) | V-4 (`#61760`) | DSpark draft attention `190 -> 128 us` at `8 x 128K` |
| **V-11** | **Ergo FlyDSL MoE-layer monokernel (TP4+EP4 & TP8+EP8, `s <= 16`, `--monokernel`)** | `ergo/monokernel-wip` (`ff3423dce0..62b4feeb6c`) + `ergo/tp4-opt` (`a7808891dc`, `2573ec592e`) | V-1, V-2 | Drives high-interactivity & mid-curve frontier: TP8 `c1` (`2,918 @ 334.0`), `c4` (`3,759 @ 278.3`), `c8` (`6,110 @ 255.2`), and TP4 `c6–c14` (`+23.3%` `c=1` decode; TP4 `87.6–180.7 us`, TP8 `60.9–123.1 us`) |
| **V-12** | **Ergo fused `ergo_relu2_inplace`, maskless `EVEN_HIDDEN` `_residual_norm_kernel`, and zero-alloc `OVERLAP_SHARED_AR` in prefill & `145..640` decode CUDA graphs** | `ergo/tp4-opt` (`dc25463431`, `16c070af8a` — `norm.py`, `moe.py`, `akr_boundary.py`) | V-1, V-6 | Cuts `up.relu_().square_()` launches in half, removes 16 GiB `record_stream()` pinning via persistent prefill AR buffer, and overlaps `AR(shared)` on `aux_stream` for `B=17..64` decode graphs (`-1.35 ms/step` at `B=48`) |
| **V-13** | **FlyDSL length-balanced `gqa_verify_hd128` (Global FP8-KV verify) & causal/non-causal `gqa_dspark_hd128` (DSpark SW BF16-KV) for gfx950** | `ergo/tp4-opt` (`16c070af8a` — `flydsl_kernels/gqa_verify_hd128.py`, `gqa_dspark_hd128.py`, `rocm_aiter_unified_attn.py`, `triton_attn.py`) | V-9 | 100% BF16-Q compliant; cuts 16L global verify `-3.0` to `-4.3 ms/step` (`2.0 ms` at `B=32`, `3.0 ms` at `B=48`) and 5L DSpark draft `-0.9` to `-1.3 ms/step` (`0.65 ms` at `B=36`, `0.85 ms` at `B=48`); pushes official `3600s` `c16/c32/c64` to **`91.3%–107.2%`** of Official B300 (`#48714534532`) |

---

## 4. `ROCm/aiter` — Tuned BF16 GEMM Configs & `gfx950` Unified Attention

| # | PR | Status | Owner | Role & Measured Impact |
|---|---|---|---|---|
| **A-1** | [ROCm/aiter#9621](https://github.com/ROCm/aiter/pull/9621) — Add Ergo TP4/TP8 BF16 GEMM configs for gfx950 (87 rows in `ergo_bf16_tuned_gemm.csv` + 6 MI355X updates in `llama70B_bf16_tuned_gemm.csv`) | **OPEN** | `andyluo7` | Adds FlyDSL rows for `shared_up (2048, 8192)` (`1.21–1.51x`), `router (256, 8192)` (`1.18–1.71x`), `wqkv (2560, 8192)` (`1.28–1.38x`), `wo/sh_dn (8192, 2048)` small-`M` (`1.25–1.62x`), and overrides slow `llama70B` `wo/sh_dn` `M=512..4096` rows to `torch` (`6–19%` faster) |
| **A-2** | **New PR (`dev/round12/aiter_w4_bf16q.patch`)** — Enable `gfx950` Gluon `split_rebalance` (`AITER_GFX950_UA_SPLIT_REBALANCE=1`), allow `BF16 Q + FP8 KV` in `gfx950_gluon_supported()`, and fix SWA BF16 `SW_GEQ_256.Q_GEQ_2` occupancy in `DEFAULT.json` | **READY TO OPEN** | `andyluo7` | Eliminates 3–5× mixed-context global decode imbalance (`2.08×` at `c32`, `2.56×` at `c64` with BF16 Q vs stock FP8 Q), doubles SWA CU occupancy (`1.50×` at `c32`, `1.75×` at `c64`, `4.69 TB/s`), CUDA-graph safe up to 1M context |

---

## 5. Docker Image & AgentX Submission Recipes

Prebuilt image (ready to retag for SemiAnalysis AgentX submission while upstream PRs finish merging; verified `vllm#73556` Enroot/Pyxis clean with `0/77` layer mediaType mismatches):
- **Image:** `docker.io/aigmkt/ergo-vllm-261211:latest` (Wave 5, `w11-bf16q`)
- **Digest:** `sha256:212fb4e1876591e71a781b52df78d57b1337f59fd14de58445cc38cb1361fb91`
- **Contents:** vLLM ROCm nightly `899943466f2da961fc8b31da38a951547966b749` + `andyluo7/vllm` `ergo/tp4-opt` Wave 5 (`16c070af8a`: FlyDSL `gqa_verify_hd128` + causal/non-causal `gqa_dspark_hd128` + zero-alloc `OVERLAP_SHARED_AR`) + `amd-kernels` (`#30/#31/#42`) + `vllm-rs 0.1.0` + `ROCm/aiter#9621` Ergo BF16 GEMMs + `dev/round12/aiter_w4_bf16q.patch` (`Entrypoint: ["vllm"]`).

Once the PRs above merge and the upstream vLLM ROCm Docker image pins the merged `amd-kernels` & `aiter` commits (and
includes the `vllm-rs` Rust frontend binary):

### Precision Compliance Rules (all points — `SemiAnalysisAI/InferenceX#5547#discussion_r4896123562`)
- **Strict BF16 attention queries (`Q`) on all 64 layers:** `--attention-config '{"disable_flashinfer_q_quantization":true}'` (or `VLLM_ROCM_DISABLE_Q_QUANTIZATION=1`).
- Native BF16 inputs / FP32 accumulation for all-reduces (**do not set** `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION`).
- FP8 KV cache on the 16 global layers only (`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window`); 48 SWA
  layers and 5 DSpark draft layers remain BF16.
- No static EPLB.
- DSpark `K = 6` at InferenceX golden thinking-on `AL = 3.96` (`ADAPTIVE = 0`), or `K = 8` live block rejection for full 3600s parity.

### Shared Flags & Environment
```bash
export VLLM_ROCM_USE_AITER=1
export VLLM_USE_RUST_FRONTEND=1
export VLLM_ROCM_ERGO_FUSED_AR_NORM=1
export VLLM_ROCM_ERGO_OVERLAP_SHARED_AR=1
export AITER_GFX950_UA_SPLIT_REBALANCE=1

COMMON_FLAGS="\
  --attention-backend ROCM_AITER_UNIFIED_ATTN \
  --attention-config '{\"disable_flashinfer_q_quantization\":true}' \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
  --moe-backend aiter --enable-expert-parallel \
  --enable-batch-sharded-sampling \
  --enable-prefix-caching --async-scheduling --max-model-len 1048576 \
  --speculative-config '{\"method\":\"dspark\",\"model\":\"Ergo-dspark\",\"num_speculative_tokens\":6,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.96,\"attention_backend\":\"TRITON_ATTN\"}'"
```

### Three Operating Regimes on the 100% BF16-Q Compliant MI355X Frontier
1. **High interactivity (`c1–c8`, TP8 + EP8, Wave 4b BF16-Q):**
   - Env: `VLLM_ERGO_MONO_MAX_ROWS=16 VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 AITER_GFX950_UA_SPLIT_REBALANCE=1`
   - Flags: `--tensor-parallel-size 8 --max-num-batched-tokens 16384 --prefill-schedule-interval 128 --monokernel`
   - Measured (BF16-Q): `c1` **`2,920 @ 325.7`**, `c4` **`3,635 @ 283.9`**, `c8` **`6,075 @ 257.5`**.
2. **Mid-interactivity (`c6–c14`, TP4 + EP4, 2× 4-GPU servers/node, Wave 4b BF16-Q):**
   - Env: `VLLM_ERGO_MONO_MAX_ROWS=16 VLLM_ROCM_AITER_LONG_PREFILL_Q_LEN=6144 AITER_GFX950_UA_SPLIT_REBALANCE=1`
   - Flags: `--tensor-parallel-size 4 --max-num-batched-tokens 32768 --prefill-schedule-interval 128 --monokernel --enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536`
   - Measured (BF16-Q): `c6` **`7,294 @ 187.5`**, `c8` **`10,208 @ 175.7`** (`10,235 @ 171.7` at `psi 96`), `c10` **`13,204 @ 145.2`**, `c12` **`14,047 @ 136.1`**, `c14` **`15,358 @ 134.9`**.
3. **Peak throughput (`c32–c80`, TP8 + EP8, Wave 4b BF16-Q):**
   - Env: `VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 AITER_GFX950_UA_SPLIT_REBALANCE=1`
   - Flags: `--tensor-parallel-size 8 --max-num-batched-tokens 32768 --prefill-schedule-interval 96 --enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536`
   - Measured (Round 12 FAST 1200s, BF16-Q): `c32` **`18,497 @ 114.5`**, `c48` **`24,442 @ 85.7`**, `c64` **`27,525 @ 51.1`**, `c80` **`27,899 @ 28.4`**.
   - Measured (Round 12 B300-parity 3600s, `K=8` live, BF16-Q): `c32` **`23,013 @ 70.9`** (`AL=4.16`), `c64` **`26,115 @ 22.6`** (`AL=4.06`).

---

## 6. Recommended Execution Order
1. **Unblock open PRs:** drive review/merge on `Inferact/amd-kernels#30, #42`, `ROCm/aiter#9621`, and `vllm#71245, #71955, #73156, #61760, #49170`.
2. **Open unblocked PRs immediately:** **A-2** (`ROCm/aiter` `gfx950` `split_rebalance` + BF16-Q + SWA occupancy) and **V-9** (`vllm` BF16-Q compliance + long-prefill FA + `6,144`/`8,192` thresholds).
3. **Follow-ups once `vllm#71245` + `amd-kernels#42` land:** open **V-6**, **V-7**, **V-11** (monokernel), and **V-12** (`ergo_relu2_inplace` + maskless `_residual_norm_kernel`).
4. **Follow-ups once `vllm#71955` and `#61760` land:** open **V-8** and **V-10**.
