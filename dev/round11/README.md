# Round 11: MI355X precision-compliant TP4 + TP8 optimizations (2026-12-11)

Summary:
- **Precision-compliant MI355X strictly dominates every measured SGLang B200 point on both axes** (from `c1` through
  `c64`, with zero INT4 QuickReduce, native BF16/FP32 reductions, FP8 KV on the 16 global layers only, BF16 SWA & draft
  KV, DSpark `K = 6` at golden AL `3.96`).
- **Wave 1 (`2cdb77f587` on `andyluo7/vllm` branch `ergo/tp4-opt`):** Fixed Round 10's TP4 DBO stall. `akr_boundary`
  only runs its fused kernel for `18 <= rows <= 144` at TP4; above 144 rows it called `AR(branch)` then `AR(shared)`
  back-to-back with zero compute between them. Computing `_shared_expert(x)` before `_routed_experts(x)` and
  overlapping `AR(shared)` cuts TP4 16K TTFT by **-29%** (`931.8 -> 658.8 ms`) and 64K TTFT by **-25.8%**.
- **Wave 2 (`26af7611b3`, `a7808891dc`):** Lowered FP8 Flash Attention long-prefill threshold to `6,144` for
  multi-KV-head (`KVH >= 2`, TP4), and extended the FlyDSL monokernel to TP4 + EP4 with packed BF16 `y_lds`, fused
  2-part `run_down` (dual `red` buffer), and per-slot `wait_ug_slot`.
- **Wave 3 (`4a3f230d9b`, `2573ec592e`, + `configs/ergo_bf16_tuned_gemm_mi355x_tp4.csv`):** Driven by a 3-second Torch
  profiler trace under live TP4 `c14` AgentX replay (`GPU busy 99.4%`, `162.6 ms` exposed RCCL bubble):
  - **Non-yielding DBO `comm_stream` `AR(shared)` (`4a3f230d9b`):** Enqueues `AR(shared)` on DBO's `comm_stream` via
    `dbo_switch_to_comm_sync()` / `dbo_switch_to_compute()` without yielding to the other microbatch, so `SHARED + ROUTED`
    (`3.64 ms`) hides both `AR1/AR3` and `AR2` (`1.84 + 1.84 ms`) in strictly FIFO rank-identical order. Cuts 64K TTFT
    a further **-6.4%** (`2,735 -> 2,560 ms`) and 110K TTFT **-7.9%** (`4,906 -> 4,520 ms`).
  - **Monokernel Wave 3 (`2573ec592e`):** Moved fused `shared_down_pair` after `run_down + stage_enorm` so CTAs
    `0..127` overlap `run_ug` (starting from slot 0) with CTAs `128..255`'s `shared_up` (zero `wait_hs` stall), fused
    dual-`red` `run_oproj` and `front.stage_gemv`, and parallelized `stage_combine` across both row groups with
    `if loc:` skipping 75% (TP4) / 87.5% (TP8) of non-local `enorm` loads. Cuts TP4 monokernel to
    `87.6 / 158.4 / 176.3 / 180.7 us` (`s = 1/8/14/16`) and TP8 to `60.9 / 102.5 / 123.1 us` (`-16%` vs Round 9).
  - **MI355X TP4 BF16 GEMM table (`configs/ergo_bf16_tuned_gemm_mi355x_tp4.csv`, 24 verified BF16 rows):** Adds FlyDSL
    kernels for previously untuned `shared_up (2048, 8192)` (`1.21-1.40x`), `router (256, 8192)` (`1.18-1.71x`),
    `wqkv (2560, 8192)` (`M = 7, 8, 14`, `1.28-1.38x`), and `wo/sh_dn (8192, 2048)` (`M = 7..48`, `1.10-1.71x`,
    replacing Triton), and overrides slow `wo/sh_dn` `M = 512..4096` FlyDSL rows to `torch` (`6-19%` faster).
- **Accuracy:** GSM8K 400q greedy (real block acceptance) on TP4: `tp4-opt2` **394 / 400 = 98.50%**, `tp4-opt3`
  **392 / 400 = 98.00%** (`truncated = 0`).

## Hardware & Compliant Recipe

- **Node:** 8x AMD Instinct MI355X (`gfx950`, 288 GB HBM3E, 256 CUs, 1400 W), 2x EPYC 9575F, 3 TiB RAM.
- **Software:** vLLM ROCm nightly `899943466f2da961fc8b31da38a951547966b749` + `andyluo7/vllm` branch `ergo/tp4-opt`
  (`2cdb77f587`, `26af7611b3`, `a7808891dc`, `4a3f230d9b`, `2573ec592e`) + `andyluo7/amd-kernels` (`pr-ergo-fused-ep`
  `421e4c6` + `pr-ergo-allreduce-boundary` `28943c4`) + `vllm-rs` Rust frontend + MI350X & MI355X TP4 tuned BF16 GEMMs
  (`tp4-opt3` image).
- **Precision compliance:** no `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` (native BF16 inputs / FP32 accumulation), FP8 KV
  cache only on the 16 global layers (`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window`), BF16 on all
  48 SWA layers and 5 DSpark draft layers.
- **Benchmark:** `agentx-harness==1.0.14`, `semianalysis_cc_traces_weka_062126`, FAST mode (`1200 s`, 1 warm-up per
  lane), DSpark `K = 6`, golden `SYNTH_AL = 3.96`, `ADAPTIVE = 0`, `MAX_LEN = 1048576`.
- **Environment:** `VLLM_ROCM_ERGO_FUSED_AR_NORM=1`, `VLLM_ROCM_ERGO_OVERLAP_SHARED_AR=1`, `VLLM_ERGO_MONO_MAX_ROWS=16`,
  `VLLM_ROCM_AITER_LONG_PREFILL_Q_LEN=6144` (TP4 default for `KVH >= 2`; TP8 stays `12288`),
  `VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1` (TP8).

## TP4 `c14` Live Torch Profiler Analysis (`tp4-opt2`)

A 3-second Torch profiler capture 8 minutes into a 900s TP4 `c14` AgentX replay (`tp4-opt2`, `PSI = 128`, `MBT = 32K`)
captured a full 32K DBO prefill step (2 microbatches x 64 layers) and a decode step (`1.479 s` wall, **99.4% GPU busy**,
`2.100 s` total kernel time):
- **RCCL all-reduce (`384` calls, `791.8 ms` merged, `1.84 ms` median):** DBO overlapped `629.2 ms` (`80%`), leaving
  **`162.6 ms` (`11.0%` wall) exposed** specifically because `SHARED` (`1.14 ms`) was too short to hide `AR(wo)` /
  `AR(shared)` (`1.84 ms`), creating a `~0.70 ms` stall twice per layer. Fixed in Wave 3 (`4a3f230d9b`).
- **Global FP8 FMHA (`32` calls, `534.8 ms`, `16.7 ms` avg):** pure HBM/compute bound attending 16K queries against
  long cached contexts.
- **Stock MoE prefill (`293.7 ms`, `14.0%` GPU):** `moe_gemm1` (`138.2 ms`), `moe_gemm2` (`119.3 ms`), `combine` (`34.6 ms`).
- **BF16 GEMMs (`258.4 ms`, `12.3%` GPU):** `wo/sh_dn` (`102.0 ms`), `wqkv` (`70.1 ms`), `sh_up` (`54.5 ms`).
- **Residual RMSNorm (`258` calls, `92.4 ms`, `358 us` avg):** reads/writes FP32 residual (`1.61 GB/call` = `4.5 TB/s`
  while concurrent with RCCL).
- **Decode step (`s = 7`, `10.43 ms` total):** `63x ergo_mono_layer_tp4_s7` (`8.92 ms`, `141.6 us` avg),
  `64x _unified_attention_gluon_kernel` (`1.17 ms`, `18.3 us` avg), LM head (`0.75 ms`), draft attention (`0.48 ms`).

## Kernel & Serving Microbenchmarks (`ergo/tp4-opt`)

4-GPU TP4 and 8-GPU TP8 monokernel contract + CUDA-graphed launch benchmark
(`check_layer.py --front --rope --kv 2 --hot 64 --bench 32`): all tested widths `PASS` (`res_out` / `out` cos >=
`0.999996`, `q/k/v` cos `1.000000`, 2-head FP8 KV exact `1.0000`, `other 0`).

| Layout | Width `s` | Round 9 / v1 (us) | Wave 2 (`tp4-opt2`, us) | Wave 3 (`tp4-opt3`, us) | Total delta |
|---|---:|---:|---:|---:|---:|
| TP4 + EP4 | 1 | 100.1 | 94.5 | **87.6** | **-12.5%** |
| TP4 + EP4 | 8 | 181.0 | 164.8 | **158.4** | **-12.5%** |
| TP4 + EP4 | 14 | - | 186.9 | **176.3** | -5.7% vs W2 |
| TP4 + EP4 | 16 | 209.4 | 191.3 | **180.7** | **-13.7%** |
| TP8 + EP8 | 1 | 66.2 (MI350X) | 61.8 | **60.9** | **-8.0%** |
| TP8 + EP8 | 8 | 122.8 (MI350X) | 106.3 | **102.5** | **-16.5%** |
| TP8 + EP8 | 16 | 146.6 (MI350X) | 128.4 | **123.1** | **-16.0%** |

Head-to-head MI355X TP4 serving decode & prefill TTFT A/B (`K = 6`):

| Metric | Stock (`main4`) | `+ OVERLAP_SHARED_AR` | `tp4-opt1` (`+ DBO + mono`) | `tp4-opt2` (`+ W2 + FA>=6K`) | `tp4-opt3` (`+ W3 + 2-yield DBO + GEMMs`) | Total delta |
|---|---:|---:|---:|---:|---:|---:|
| Decode `c = 1` (tok/s) | 291.9 | - | 304.3 | 319.8 | **360.0** | **+23.3%** |
| 16K TTFT (ms) | 931.8 | 819.0 | 662.5 | 658.8 | **655.0** | **-29.7%** |
| 64K TTFT (ms) | 3,685.3 | 3,243.1 | 2,799.5 | 2,735.5 | **2,560.1** | **-30.5%** |
| 110K TTFT (ms) | - | - | 5,109.3 | 4,906.0 | **4,519.5** | **-11.5%** vs opt1 |

## Compliant MI355X AgentX Results

All runs `0.0%` error rate, `0` preemptions, exact `AL = 3.96` (`agentx/results/agentx-mi355x-*`). Per-GPU throughput
is `(input + output) / n_gpus` (`4` for TP4, `8` for TP8); P90 interactivity is `1000 / ITL_p90`.

| Server | Config | c | tok/s/GPU @ P90 tok/s/user | ITL p50 / p90 / p99 (ms) | TTFT p50 / p90 (ms) |
|---|---|---:|---|---|---|
| TP8 + EP8 | `tp4-opt2`, mono16, psi 128, 16K | 1 | **2,918 @ 334.0** | 2.40 / 2.99 / 3.5 | 174 / 1,541 |
| TP8 + EP8 | `tp4-opt2`, mono16, psi 128, 16K | 4 | **3,759 @ 278.3** | 2.39 / 3.59 / 4.4 | 261 / 1,292 |
| TP8 + EP8 | `tp4-opt2`, mono16, psi 128, 16K | 8 | **6,110 @ 255.2** | 2.93 / 3.92 / 11.5 | 575 / 2,018 |
| TP4 + EP4 | `tp4-opt2`, mono16, DBO, psi 128, 32K | 6 | **7,502 @ 192.7** | 3.41 / 5.19 / 13.6 | 624 / 2,268 |
| TP4 + EP4 | `main4` baseline, psi 96, 16K | 8 | 9,992 @ 157.7 | 4.22 / 6.34 / 27.2 | 812 / 2,122 |
| TP4 + EP4 | `tp4-opt1`, mono8, DBO, psi 96, 16K | 8 | **10,237 @ 162.6** | 4.25 / 6.15 / 20.6 | 865 / 1,934 |
| TP4 + EP4 | `tp4-opt3`, W3, DBO, psi 128, 32K | 8 | **10,568 @ 156.7** | 4.01 / 6.38 / 20.6 | 1,024 / 2,602 |
| TP4 + EP4 | `tp4-opt2`, mono16, DBO, psi 128, 32K | 10 | 13,311 @ 132.7 | 5.30 / 7.54 / 20.5 | 1,731 / 4,113 |
| TP4 + EP4 | `tp4-opt3`, W3, DBO, psi 128, 32K | 10 | **13,528 @ 135.5** | 5.17 / 7.38 / 22.3 | 1,620 / 3,486 |
| TP4 + EP4 | `main4` baseline, psi 96, 16K | 12 | 13,512 @ 111.0 | 5.19 / 9.01 / 29.3 | 1,503 / 4,107 |
| TP4 + EP4 | `tp4-opt1`, mono8, DBO, psi 96, 16K | 12 | **13,627 @ 120.1** | 5.16 / 8.32 / 22.3 | 1,458 / 3,775 |
| TP4 + EP4 | `tp4-opt2`, mono16, DBO, psi 96, 16K | 12 | 13,357 @ 107.5 | 5.28 / 9.30 / 21.7 | 1,498 / 4,725 |
| TP4 + EP4 | `tp4-opt2`, mono16, DBO, psi 128, 32K | 14 | **15,169 @ 119.3** | 5.37 / 8.38 / 20.4 | 1,936 / 3,936 |
| TP4 + EP4 | `tp4-opt3`, W3, DBO, psi 128, 32K | 14 | **15,437 @ 116.3** | 5.39 / 8.60 / 28.6 | 1,832 / 4,085 |
| TP4 + EP4 | `tp4-opt2`, mono16, DBO, psi 96, 16K | 14 | 15,327 @ 109.0 | 5.52 / 9.17 / 19.8 | 1,507 / 3,306 |
| TP4 + EP4 | `tp4-opt2`, mono16, DBO, psi 128, 32K | 16 | 15,547 @ 91.1 | 6.40 / 10.97 / 160.8 | 2,386 / 5,595 |
| TP4 + EP4 | `tp4-opt3`, W3, DBO, psi 128, 32K | 16 | 15,459 @ 90.2 | 6.83 / 11.08 / 152.9 | 2,208 / 5,193 |
| TP8 + EP8 | `tp4-opt2`, DBO, psi 96, 32K | 32 | **17,788 @ 96.4** | 6.85 / 10.37 / 62.7 | 1,943 / 4,082 |
| TP8 + EP8 | `tp4-opt2`, DBO, psi 96, 32K | 64 | **25,326 @ 42.1** | 15.15 / 23.74 / 138.9 | 3,640 / 7,292 |

## Against SGLang on 8x B200 (Precision-Compliant)

Every measured B200 point is strictly beaten on both throughput per GPU and P90 interactivity by a precision-compliant
MI355X point (`agentx/pareto_mi355x_vs_b200_compliant.png`):

| B200 SGLang point | B200 tok/s/GPU @ P90 | MI355X compliant point | MI355X tok/s/GPU @ P90 | Margin (tput / P90) |
|---|---:|---|---:|---:|
| c1 | 2,879 @ 270.2 | TP8 mono c1 | **2,918 @ 334.0** | **+1.4% / +23.6%** |
| c8, pdi 96 | 6,092 @ 207.8 | TP8 mono c8 | **6,110 @ 255.2** | **+0.3% / +22.8%** |
| c16, pdi 96 | 9,068 @ 152.8 | TP4 c8 (opt3) | **10,568 @ 156.7** | **+16.5% / +2.6%** |
| c24, pdi 96 | 11,950 @ 129.0 | TP4 c10 (opt3) | **13,528 @ 135.5** | **+13.2% / +5.0%** |
| c32, pdi 96 | 13,340 @ 113.2 | TP4 c12 (opt1) | **13,627 @ 120.1** | **+2.2% / +6.1%** |
| c32, mrr 40, pdi 48 | 14,751 @ 111.0 | TP4 c14 (opt3) | **15,437 @ 116.3** | **+4.7% / +4.8%** |
| c32 (default) | 15,191 @ 54.2 | TP8 c32 | **17,788 @ 96.4** | **+17.1% / +77.9%** |
| c64, mrr 72, pdi 16 | 10,946 @ 51.7 | TP8 c32 / c64 | **17,788 @ 96.4 / 25,326 @ 42.1** | **+62.5% / +86.5%** (at c32) |

At the crossover around 100 tok/s/user, TP8 + EP8 (`c32`: `17,788 @ 96.4`) overtakes TP4 + EP4 (`c16`: `15,547 @ 91.1`),
and TP8 `c64` (`25,326 @ 42.1`) exceeds even Round 6-7's non-compliant INT4 QuickReduce MI350X `c64` (`25,033 @ 41.7`)
while staying 100% precision-compliant.
