# Round 11: MI355X precision-compliant TP4 + TP8 optimizations (2026-12-11)

Summary:
- **Precision-compliant MI355X dominates every measured SGLang B200 point on both axes** (from `c1` through `c64`, with
  zero INT4 QuickReduce, native BF16/FP32 reductions, FP8 KV on the 16 global layers only, BF16 SWA & draft KV, DSpark
  `K = 6` at golden AL `3.96`).
- **Root cause of TP4's DBO stall in Round 10 fixed** (`2cdb77f587` on `andyluo7/vllm` branch `ergo/tp4-opt`):
  `akr_boundary` only runs its fused kernel for `18 <= rows <= 144` at TP4; above 144 rows it called `AR(branch)` then
  `AR(shared)` back-to-back with zero compute between them, causing two consecutive DBO yields. Computing
  `_shared_expert(x)` before `_routed_experts(x)` and launching/yielding `AR(shared)` before `_routed_experts` cuts TP4
  16K TTFT by **-29%** (`931.8 -> 658.8 ms`) and 64K TTFT by **-25.8%** (`3,685 -> 2,736 ms`).
- **FP8 Flash Attention long-prefill threshold lowered to 6,144 for multi-KV-head (TP4)** (`26af7611b3`):
  `gather + flash_attn_varlen_fp8_pertensor_func` is `1.34-1.38x` faster than `unified_attention` at `ql = 8192` on TP4
  (`KVH = 2`), which previously missed the `12288` threshold on every 8K DBO microbatch (`-4.0%` 110K TTFT).
- **Monokernel TP4 + EP4, BF16 `y_lds`, fused 2-part `run_down`, per-slot `ug -> down`** (`a7808891dc`):
  parameterized `tp in (4, 8)`, packed BF16 `y_lds` so `LOCAL = 64, s = 16` fits in 160 KB LDS (`159.1 KB` with dual
  `red`), fused both `w2` row groups per slot (1 `INTER` read, 8 MFMAs, 1 barrier via dual `red`), and replaced the
  global `wait_ug` barrier with per-slot `wait_ug_slot`. Cuts monokernel latency by **-9% to -13%** on both TP4 and
  TP8 (`s = 1/8/16`: TP4 `94.5 / 164.8 / 191.3 us`, TP8 `61.8 / 106.3 / 128.4 us`).
- **Accuracy:** GSM8K 400q greedy (real block acceptance) on TP4 `tp4-opt2` (`--monokernel + OVERLAP_SHARED_AR=1 + DBO + FA>=6K`): **394 / 400 = 98.50%** (`truncated = 0`).

## Hardware & Compliant Recipe

- **Node:** 8x AMD Instinct MI355X (`gfx950`, 288 GB HBM3E, 256 CUs, 1400 W), 2x EPYC 9575F, 3 TiB RAM.
- **Software:** vLLM ROCm nightly `899943466f2da961fc8b31da38a951547966b749` + `andyluo7/vllm` branch `ergo/tp4-opt`
  (`2cdb77f587`, `26af7611b3`, `a7808891dc`) + `andyluo7/amd-kernels` (`pr-ergo-fused-ep` `421e4c6` +
  `pr-ergo-allreduce-boundary` `28943c4`) + `vllm-rs` Rust frontend + MI350X tuned BF16 GEMMs (`tp4-opt2` image).
- **Precision compliance:** no `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` (native BF16 inputs / FP32 accumulation), FP8 KV
  cache only on the 16 global layers (`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window`), BF16 on all
  48 SWA layers and 5 DSpark draft layers.
- **Benchmark:** `agentx-harness==1.0.14`, `semianalysis_cc_traces_weka_062126`, FAST mode (`1200 s`, 1 warm-up per
  lane), DSpark `K = 6`, golden `SYNTH_AL = 3.96`, `ADAPTIVE = 0`, `MAX_LEN = 1048576`.
- **Environment:** `VLLM_ROCM_ERGO_FUSED_AR_NORM=1`, `VLLM_ROCM_ERGO_OVERLAP_SHARED_AR=1`, `VLLM_ERGO_MONO_MAX_ROWS=16`,
  `VLLM_ROCM_AITER_LONG_PREFILL_Q_LEN=6144` (TP4 default for `KVH >= 2`; TP8 stays `12288`),
  `VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1` (TP8).

## Kernel & Microbenchmark Verification (`ergo/tp4-opt`)

4-GPU TP4 and 8-GPU TP8 monokernel contract + CUDA-graphed launch benchmark (`check_layer.py --front --rope --kv 2 --hot 64 --bench 32`):
all tested widths `PASS` (`res_out` / `out` cos >= `0.999996`, `q/k/v` cos `1.000000`, 2-head FP8 KV exact `1.0000`,
`other 0`).

| Layout | Width `s` | Round 9 / v1 (us/layer) | `tp4-opt2` (us/layer) | Delta |
|---|---:|---:|---:|---:|
| TP4 + EP4 | 1 | 100.1 | **94.5** | -5.6% |
| TP4 + EP4 | 8 | 181.0 | **164.8** | -9.0% |
| TP4 + EP4 | 14 | - | **186.9** | - |
| TP4 + EP4 | 16 | 209.4 | **191.3** | -8.6% |
| TP8 + EP8 | 1 | 66.2 (MI350X) | **61.8** | -6.6% |
| TP8 + EP8 | 8 | 122.8 (MI350X) | **106.3** | -13.4% |
| TP8 + EP8 | 16 | 146.6 (MI350X) | **128.4** | -12.4% |

Head-to-head MI355X TP4 serving decode & prefill TTFT A/B (`K = 6`, `AL = 3.96`):

| Metric | Stock (`main4`) | `+ OVERLAP_SHARED_AR` | `+ DBO + mono (tp4-opt1)` | `tp4-opt2` (`+ fused down + FA>=6K`) | Total delta |
|---|---:|---:|---:|---:|---:|
| Decode `c = 1` (tok/s) | 291.9 | - | 304.3 | **319.8** | **+9.6%** |
| Decode `c = 2` (tok/s/user) | 259.2 | - | 241.7 | **261.4** | **+0.8%** |
| 16K TTFT (ms) | 931.8 | 819.0 | 662.5 | **658.8** | **-29.3%** |
| 64K TTFT (ms) | 3,685.3 | 3,243.1 | 2,799.5 | **2,735.5** | **-25.8%** |
| 110K TTFT (ms) | - | - | 5,109.3 | **4,906.0** | **-4.0%** |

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
| TP4 + EP4 | `tp4-opt2`, mono16, DBO, psi 128, 32K | 10 | **13,311 @ 132.7** | 5.30 / 7.54 / 20.5 | 1,731 / 4,113 |
| TP4 + EP4 | `main4` baseline, psi 96, 16K | 12 | 13,512 @ 111.0 | 5.19 / 9.01 / 29.3 | 1,503 / 4,107 |
| TP4 + EP4 | `tp4-opt1`, mono8, DBO, psi 96, 16K | 12 | **13,627 @ 120.1** | 5.16 / 8.32 / 22.3 | 1,458 / 3,775 |
| TP4 + EP4 | `tp4-opt2`, mono16, DBO, psi 96, 16K | 12 | 13,357 @ 107.5 | 5.28 / 9.30 / 21.7 | 1,498 / 4,725 |
| TP4 + EP4 | `tp4-opt2`, mono16, DBO, psi 128, 32K | 14 | **15,169 @ 119.3** | 5.37 / 8.38 / 20.4 | 1,936 / 3,936 |
| TP4 + EP4 | `tp4-opt2`, mono16, DBO, psi 96, 16K | 14 | **15,327 @ 109.0** | 5.52 / 9.17 / 19.8 | 1,507 / 3,306 |
| TP4 + EP4 | `tp4-opt2`, mono16, DBO, psi 128, 32K | 16 | 15,547 @ 91.1 | 6.40 / 10.97 / 160.8 | 2,386 / 5,595 |
| TP8 + EP8 | `tp4-opt2`, DBO, psi 96, 32K | 32 | **17,788 @ 96.4** | 6.85 / 10.37 / 62.7 | 1,943 / 4,082 |
| TP8 + EP8 | `tp4-opt2`, DBO, psi 96, 32K | 64 | **25,326 @ 42.1** | 15.15 / 23.74 / 138.9 | 3,640 / 7,292 |

## Against SGLang on 8x B200 (Precision-Compliant)

Every measured B200 point is strictly beaten on both throughput per GPU and P90 interactivity by a precision-compliant
MI355X point (`agentx/pareto_mi355x_vs_b200_compliant.png`):

| B200 SGLang point | B200 tok/s/GPU @ P90 | MI355X compliant point | MI355X tok/s/GPU @ P90 | Margin (tput / P90) |
|---|---:|---|---:|---:|
| c1 | 2,879 @ 270.2 | TP8 mono c1 | **2,918 @ 334.0** | **+1.4% / +23.6%** |
| c8, pdi 96 | 6,092 @ 207.8 | TP8 mono c8 | **6,110 @ 255.2** | **+0.3% / +22.8%** |
| c16, pdi 96 | 9,068 @ 152.8 | TP4 c8 | **10,237 @ 162.6** | **+12.9% / +6.4%** |
| c24, pdi 96 | 11,950 @ 129.0 | TP4 c10 | **13,311 @ 132.7** | **+11.4% / +2.9%** |
| c32, pdi 96 | 13,340 @ 113.2 | TP4 c12 | **13,627 @ 120.1** | **+2.2% / +6.1%** |
| c32, mrr 40, pdi 48 | 14,751 @ 111.0 | TP4 c14 (psi 128) | **15,169 @ 119.3** | **+2.8% / +7.5%** |
| c32 (default) | 15,191 @ 54.2 | TP8 c32 | **17,788 @ 96.4** | **+17.1% / +77.9%** |
| c64, mrr 72, pdi 16 | 10,946 @ 51.7 | TP8 c32 / c64 | **17,788 @ 96.4 / 25,326 @ 42.1** | **+62.5% / +86.5%** (at c32) |

At the crossover around 100 tok/s/user, TP8 + EP8 (`c32`: `17,788 @ 96.4`) overtakes TP4 + EP4 (`c16`: `15,547 @ 91.1`),
and TP8 `c64` (`25,326 @ 42.1`) exceeds even Round 6-7's non-compliant INT4 QuickReduce MI350X `c64` (`25,033 @ 41.7`)
while staying 100% precision-compliant.
