# Upstream PR Roadmap: MI355X Wave 5 Precision-Compliant AgentX Perf

Target charts (100% Amazon Ergo BF16-Q compliant, official `3600s`, `w=10`, `K=8 AL=4.28`):
- **Throughput Pareto:** [`agentx/pareto_mi355x_vs_b300_compliant.png`](../../agentx/pareto_mi355x_vs_b300_compliant.png) (`91.3%–98.3%` `tot/GPU`, `92.4%–106.1%` `fr_p90` vs Official B300 `#48714534532` at `c16/c32/c64`)
- **TCO Pareto:** [`agentx/pareto_mi355x_vs_b300_tco_compliant.png`](../../agentx/pareto_mi355x_vs_b300_tco_compliant.png) (`1.38×–1.69×` Total Tokens per `$1` TCO vs Official B300 across `c1–c64`)
- **Wave 5 Benchmark & Accuracy Summary:** [`dev/round13/README.md`](../round13/README.md) (400q GSM8K greedy live `K=8`: `392/400 = 98.00%`)
- **Source Branch:** [`andyluo7/vllm` `ergo/tp4-opt` @ `16c070af8a`](https://github.com/andyluo7/vllm/tree/ergo/tp4-opt)

> **Live audit note (`2026-12-14`):** `Inferact/amd-kernels#30, #31, #42`, `ROCm/aiter#9621`, and `vllm-project/vllm#71245` (which created `vllm/models/ergo/amd/`) are all **MERGED**. All new vLLM Ergo PRs below target `vllm/models/ergo/amd/`, and all new FlyDSL kernels live in `Inferact/amd-kernels` (`amd_kernels/attention/` and `amd_kernels/decoder/`) with thin op-entry dispatchers in `vllm-project/vllm`.

---

## 1. `Inferact/amd-kernels`

### Already Merged (Foundation)

| ID | PR | Status | Owner | Role in Wave 5 MI355X Perf |
|---|---|---|---|---|
| **AK-1** | [Inferact/amd-kernels#30](https://github.com/Inferact/amd-kernels/pull/30) — Gate-only ReLU² MXFP4 experts + per-expert output RMSNorm (`H8192 I4096 E32/E64 top8`) | **MERGED** | `andyluo7` | Core routed-expert kernel for all TP8 (`E=32`) and TP4 (`E=64`) points (`c1–c64`) |
| **AK-2** | [Inferact/amd-kernels#42](https://github.com/Inferact/amd-kernels/pull/42) — Fused all-reduce + Ergo sublayer boundary (4 & 8 ranks, `H8192`) | **MERGED** | `andyluo7` | Fused `allreduce_boundary` route (`<= 144` rows — covers 100% of `c1–c32` decode/verify steps!) |
| **AK-3** | [Inferact/amd-kernels#31](https://github.com/Inferact/amd-kernels/pull/31) — Fused EP8 ReLU² MoE with per-expert output RMSNorm | **MERGED** | `andyluo7` | Optional DP8+EP8 path (not required for TP8/TP4 AgentX Pareto) |

### Proposed New PRs to Open

| ID | Proposed PR | Target Path (`Inferact/amd-kernels`) | Source (`andyluo7/vllm` `ergo/tp4-opt`) | Priority & Measured Impact |
|---|---|---|---|---|
| **AK-4** | **`[Attention]` Length-balanced BF16-Q GQA verify (`FP8 KV`) & DSpark SW (`BF16 KV`, causal/non-causal) FlyDSL kernels (`hd=128`, gfx950)** | `amd_kernels/attention/gqa_verify_fp8kv_d128/` & `amd_kernels/attention/gqa_dspark_bf16kv_d128/` + op entries | `16c070af8a` (`gqa_verify_hd128.py` 879L, `gqa_dspark_hd128.py` 821L) | **P0 (Critical for `c16/c32/c64`)** — 100% BF16-Q compliant. Cuts 16L global verify `-3.0` to `-4.3 ms/step` (`1.23 ms` @ `B=16`, `2.00 ms` @ `B=32`, `3.03 ms` @ `B=48`) and 5L DSpark draft `-0.9` to `-1.3 ms/step` (`0.65 ms` @ `B=36`, `0.85 ms` @ `B=48`). Biggest single driver lifting `c16/c32/c64` to `91.3%–107.2%` of B300. |
| **AK-5** | **`[Decoder]` Ergo FlyDSL MoE-layer monokernel for TP8+EP8 and TP4+EP4 (`s <= 16`)** | `amd_kernels/decoder/ergo_moe_monokernel_h8192_i4096_ranks{4,8}/` + op entry | `ff3423dce0..62b4feeb6c`, `a7808891dc`, `2573ec592e` | **P1 (High-interactivity `c1–c8` & TP4 `c6–c14`)** — Drives low-concurrency frontier (`c1`: `2,937 @ 355.9`, `c4`: `4,279 @ 275.6`, `c8`: `7,214 @ 222.8`; `+23.3%` `c1` decode). Can be split after P0 `c16–c64` PRs if desired. |

*(Tag a new `amd-kernels` release after **AK-4** — or immediately after `#30/#42` for the first wave — so `vllm-project/vllm` can bump `AMD_KERNELS_TAG` in `docker/Dockerfile.rocm` from `v20261207.03+84f1871`.)*

---

## 2. `vllm-project/vllm`

### Already Merged / Already Open PRs

| ID | PR | Status | Owner | Role & Notes |
|---|---|---|---|---|
| **V-0** | [vllm#71245](https://github.com/vllm-project/vllm/pull/71245) — `[ROCm][Model] Add Amazon-FMR Ergo for TP8+EP8 and DP8+EP8` | **MERGED (`2026-12-14`)** | `haic0` | Foundation (`vllm/models/ergo/amd/`). All proposed Ergo model PRs below rebase cleanly on this. |
| **V-1** | [vllm#73156](https://github.com/vllm-project/vllm/pull/73156) — `[DBO] All-reduce overlap with expert parallelism on one DP rank` | **OPEN** | `andyluo7` | **P0** — Enables `--enable-dbo` on TP8+EP8 / TP4+EP4 (`DP=1`), essential for `c32`/`c64` (`+21.5% / +45%` at `c64`). Coordinate with [vllm#72854](https://github.com/vllm-project/vllm/pull/72854). |
| **V-2** | [vllm#71955](https://github.com/vllm-project/vllm/pull/71955) — `[ROCm][Perf] Fuse Ergo rank-local MXFP4 MoE and expert RMSNorm` | **OPEN** | `haic0` | **P0** — Wires merged `amd-kernels#30` into `vllm/models/ergo/amd/moe.py` (needs `Dockerfile.rocm` `AMD_KERNELS_TAG` bump). |
| **V-3** | [vllm#49170](https://github.com/vllm-project/vllm/pull/49170) — `[ROCm] Added warmup for AITER unified attention` | **OPEN** | `a-sidorova` | **P0** — Eliminates mid-serving Triton JIT stalls in `ROCM_AITER_UNIFIED_ATTN`. |
| **V-4** | [vllm#61760](https://github.com/vllm-project/vllm/pull/61760) — `[Kernel][Attention] Split-K for non-causal speculative rows; window segments for multi-query rows` | **OPEN** | `zhentaocc` | **P1** — Fallback Triton DSpark draft attention speedup when `gqa_dspark_hd128` is not selected. |
| **V-5** | [vllm#74334](https://github.com/vllm-project/vllm/pull/74334) — `[ROCm][Perf] Ergo: fuse QK norm, RoPE and KV cache insert in AMD attention` | **OPEN** | `ndegirme` | Complementary teammate PR (`vllm/models/ergo/amd/attention.py`); check for minor merge coordination only. |

*(Teammate PRs [vllm#73493](https://github.com/vllm-project/vllm/pull/73493) / [vllm#73594](https://github.com/vllm-project/vllm/pull/73594) improve the non-`amd-kernels` AITER MoE fallback path; [vllm#71956](https://github.com/vllm-project/vllm/pull/71956) / [vllm#71957](https://github.com/vllm-project/vllm/pull/71957) are DP8+EP8-only and not needed for TP8/TP4 AgentX.)*

### Proposed New PRs to Open

| ID | Proposed PR | Target Files (`vllm-project/vllm`) | Source Commits (`andyluo7/vllm` `ergo/tp4-opt`) | Depends On | Priority & Measured Impact |
|---|---|---|---|---|---|
| **V-6** | **`[ROCm][Build]` Bump `AMD_KERNELS_TAG` in `docker/Dockerfile.rocm` to pick up merged Ergo kernels (`#30/#31/#42` and later **AK-4**)** | `docker/Dockerfile.rocm` | Line 610 (`v20261207.03+84f1871` → new tag) | New `amd-kernels` tag | **P0** — Unblocks CI and runtime dispatch for **V-2**, **V-8**, and **V-11**. |
| **V-7** | **`[ROCm][Attention]` Honor `disable_flashinfer_q_quantization` (BF16-Q compliance) + long-prefill FlashAttention (`BF16 Q` over dequantized `FP8 KV`) + `6144`/`8192` thresholds in `ROCM_AITER_UNIFIED_ATTN`** | `vllm/v1/attention/backends/rocm_aiter_unified_attn.py`, `vllm/model_executor/warmup/rocm_aiter_unified_attn_warmup.py` | `418f7051ea`, `26af7611b3`, `dc25463431` | None (warmup part coordinates with **V-3**) | **P0 (Unblocked today!)** — Mandatory for Amazon Ergo BF16-Q precision policy (`SemiAnalysisAI/InferenceX#5547`). Gives `1.28×` long-prefill attention (`16K/128K`) with strict BF16 Q and prevents mid-serving JIT on BF16 Q. |
| **V-8** | **`[ROCm][Ergo]` Wire `amd-kernels` fused all-reduce boundary (`#42`) + zero-alloc `OVERLAP_SHARED_AR` (prefill DBO `comm_stream` + `145..640` decode `aux_stream`)** | `vllm/models/ergo/amd/moe.py`, `vllm/models/ergo/amd/model.py`, `vllm/models/ergo/amd/ops/norm.py` | `32d1cf79d7`, `13b251a8db`, `c13508350e`, `5d49c17bc0`, `2cdb77f587`, `4a3f230d9b`, `dc25463431`, `16c070af8a` | **V-1** (`#73156`), **V-6** (`#42`) | **P0** — Fused boundary `AR+norm` (`<= 144` rows), persistent per-`(device, ubatch)` in-place prefill `AR(shared)` overlap on DBO `comm_stream` (`+13%–22.4%` prefill, eliminates `162.6 ms` RCCL bubble & 16 GiB `record_stream` pinning), and `aux_stream` decode `AR(shared)` overlap (`-1.35 ms/step` at `B=48`). |
| **V-9** | **`[ROCm][Ergo]` Enable `torch.compile` on Ergo AMD backbone + fused `ergo_relu2_inplace` + maskless `EVEN_HIDDEN` `_residual_norm_kernel`** | `vllm/models/ergo/amd/model.py`, `vllm/models/ergo/amd/ops/norm.py`, `vllm/models/ergo/amd/moe.py` | `ad79a23a95`, `dc25463431` | **V-0** (merged!) | **P0 (Unblocked today!)** — Piecewise CUDA graphs for mixed prefill/decode steps, halves `up.relu_().square_()` launches, and eliminates hidden-dim masking in `_residual_norm_kernel`. |
| **V-10** | **`[ROCm][Ergo]` Extend `amd-kernels` single-rank ReLU² MXFP4 experts to prefill sizes (`<= 32,767` tokens), MXFP8 mid-size calls, routed scale in AITER top-k, and zero MoE Triton JIT** | `vllm/models/ergo/amd/moe.py`, `vllm/models/ergo/amd/ops/moe.py` | `93cbf55709`, `16a5466fee`, `481ba7c6e9`, `c94aa08dc4` | **V-2** (`#71955`) | **P0** — Cuts `16K` prefill MoE from `2.97 -> 2.14 ms`, removes mid-serving MoE Triton JIT stalls. (Diff against `#71955` before opening to avoid overlap.) |
| **V-11** | **`[ROCm][Attention]` Wire `amd-kernels` FlyDSL `gqa_verify_hd128` (16L Global FP8-KV) and `gqa_dspark_hd128` (5L DSpark SW BF16-KV) into `ROCM_AITER_UNIFIED_ATTN` & `TRITON_ATTN`** | `vllm/v1/attention/backends/rocm_aiter_unified_attn.py`, `vllm/v1/attention/backends/triton_attn.py`, `vllm/v1/attention/ops/triton_unified_attention.py` | `16c070af8a` (~280 lines across the 3 backend files) | **AK-4**, **V-6**, **V-7** | **P0** — Thin vLLM bridge dispatching the Wave 5 FlyDSL kernels with CUDA-graph-safe `(is_capturing, balance_map)` caching once per step across all 16 global layers and causal/non-causal DSpark draft dispatch. |
| **V-12** | **`[ROCm][Ergo]` Wire `amd-kernels` FlyDSL MoE-layer monokernel (`--monokernel`, TP8+EP8 & TP4+EP4, `s <= 16`)** | `vllm/models/ergo/amd/model.py`, `vllm/models/ergo/amd/moe.py` | `ff3423dce0..62b4feeb6c`, `a7808891dc`, `2573ec592e` | **AK-5**, **V-2** | **P1** — Drives `c1–c8` TP8 and `c6–c14` TP4 high-interactivity Pareto points. |

*(Optional small follow-up if **V-4** `#61760` merges before **AK-4/V-11**: ~10-line `gfx950` 64-segment split-K rule in `triton_attn.py` from `d43118fb29` for the Triton DSpark fallback.)*

---

## 3. Supporting PRs (`ROCm/aiter` & `SemiAnalysisAI/InferenceX`)

| ID | Repo & PR | Status | Owner | Role & Measured Impact |
|---|---|---|---|---|
| **A-1** | [ROCm/aiter#9621](https://github.com/ROCm/aiter/pull/9621) — Ergo TP4/TP8 BF16 GEMM configs for `gfx950` | **MERGED** | `andyluo7` | `1.18–1.71×` on Ergo BF16 projections (`shared_up`, `router`, `wqkv`, `wo/sh_dn`) |
| **A-2** | **New PR (`ROCm/aiter`)** — `gfx950` Gluon `split_rebalance`, `BF16 Q + FP8 KV` in `gfx950_gluon_supported()`, and SWA BF16 `SW_GEQ_256.Q_GEQ_2` occupancy fix (`dev/round12/aiter_w4_bf16q.patch`) | **PROPOSED (Ready today)** | `andyluo7` | **P0** — Required for all 48 SWA BF16 layers (`1.50×` at `c32`, `1.75×` at `c64`, `4.69 TB/s`) and BF16-Q Gluon fallback on 16 global layers (`2.08–2.56×` over stock). |
| **IX-1** | **InferenceX AgentX Submission PR** (staged as proxy PR [andyluo7/ergo#2](https://github.com/andyluo7/ergo/pull/2)) | **STAGED** | `andyluo7` | Wave 5 MI355X recipes (`c1–c64`, split decode CUDA graph capture `{"max_decode_cudagraph_capture_requests":72,"max_decode_cudagraph_capture_tokens":1024,"max_prefill_cudagraph_capture_tokens":512}`, graph-aligned `MAX_SEQS`/`MBT`/`psi`/`DBO`) + Docker image tag. |

---

## 4. Fastest Critical Path to Merge (Parallelized)

1. **Open immediately (0 blockers today):**
   - **`Inferact/amd-kernels` AK-4** (`gqa_verify_hd128` + `gqa_dspark_hd128` FlyDSL kernels + unit tests)
   - **`ROCm/aiter` A-2** (`dev/round12/aiter_w4_bf16q.patch` — tiny, high-impact SWA BF16 + Gluon BF16-Q fix)
   - **`vllm-project/vllm` V-7** (BF16-Q `disable_flashinfer_q_quantization` + long-prefill FA) and **V-9** (`torch.compile` + `ergo_relu2_inplace` + maskless `_residual_norm_kernel`, now unblocked since `#71245` merged!)
2. **Drive review/merge on already-open P0 PRs in parallel:**
   - `vllm#73156` (**V-1**, DBO `DP=1`), `vllm#71955` (**V-2**, `amd-kernels#30` MoE), `vllm#49170` (**V-3**, unified-attn warmup)
3. **Tag `amd-kernels` (once AK-4 lands) → open V-6 (Dockerfile pin bump), V-8 (`#42` boundary + zero-alloc `OVERLAP_SHARED_AR`), V-10 (prefill MoE), and V-11 (FlyDSL attention bridge).**
4. **Follow-up for `c1–c8` / TP4 monokernel:** open **AK-5** + **V-12**.
5. **Submit IX-1 (`SemiAnalysisAI/InferenceX`)** pointing to the upstream vLLM ROCm nightly once steps 1–3 land (or temporarily to retagged `aigmkt/ergo-vllm-261211:latest` `sha256:212fb4e1...` if submitting early).
