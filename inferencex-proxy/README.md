# SemiAnalysis InferenceX / AgentX Proxy Submission Package — MI355X Round 16 (Phase 1 + Phase 2)

![MI355X Round 16 vs Best InferenceX MI355X, B300 & GB300 — Total Throughput per Chip](pareto_mi355x_r16_vs_best.png)

![MI355X Round 16 vs Best InferenceX MI355X, B300 & GB300 — Total Tokens per $1 TCO](pareto_mi355x_r16_vs_best_tco.png)

![MI355X Optimization Progression — Initial CI -> #5737 CI -> Round 15 -> Round 16](pareto_mi355x_new_vs_50185133846.png)

Drop-in proxy submission package updating merged **`SemiAnalysisAI/InferenceX#5737`** (CI `#50185133846`) with **MI355X Round 16 (Phase 1 + Phase 2)**:
- **Base image:** `vllm/vllm-openai-rocm:amazon-fmr-ergo-92248b2d@sha256:34f36389e563d228eba6ac325eab1d61bb826b55cdd83f60f8e55cd407d0eb3d` (preserves `vllm#75381` FP32 sequence-parallel reduce-scatter and 100% Amazon Ergo Precision Policy compliance).
- **`Inferact/amd-kernels@20e909d6f1`:** `#49` (`DISPATCH_W2R` row-major `w2` fused-EP prefill), `#50`, `#51`, `#54`, `#56`, `#57`, `#60`, `#61`, `#62`, `#64`, `#65`.
- **10 pure-Python vLLM patches (`patches/`):** `#72024` (`--draft-kv-pool`), `#75261`, `#75274`, `#75135`, `#75670` (FP32 `ergo_lm_head`), `#75359` (DSpark fused QK-norm+RoPE), `#74703` (`pdraft`), `#74921`, `#75278` (`ergo_relu2_row_skip`), **plus our new 4-line `vllm_relu2_fep_w2rows.patch`** wiring `w2_rows=True` into `AkrFusedEp.prepare()` so `ergo_relu2_row_skip` composes cleanly with `ergo_fused_ep_prefill`!

## Official `3600s` AgentX Results (`vultr-mi355x-6`, 63,703 requests, `0` errors, `0` preemptions)

| Conc | Total tok/s/GPU | Output tok/s/GPU | P90 Interactivity (`FR90`) | `ITL90` | Total Tok / `$1` TCO (`$1.50/hr`) | KV Hit | vs CI `#50185133846` `FR90` | vs B300 `#48714534532` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`c1`** | **3,866.8** | 23.2 | **599.95** | 602.46 | **9.28M** | 98.25% | **+19.5%** | **+104.4% FR90** (beats GB300 vLLM `577.27`) |
| **`c4`** | **5,054.1** | 34.0 | **441.21** | 448.22 | **12.13M** | 97.40% | **+11.5%** | **+65.0% FR90** |
| **`c8`** | **8,191.6** | 57.2 | **342.28** | 350.88 | **19.66M** | 97.49% | **+10.9%** | **+54.5% FR90** |
| **`c16`** | **14,477.2** | 92.4 | **272.58** | 284.51 | **34.75M** | 97.21% | **+11.1%** | **+56.8% FR90** |
| **`c32`** | **29,807.3** | 171.7 | **159.37** | 169.98 | **71.54M** | 97.39% | **+11.9%** | **+44.2% FR90** |
| **`c40`** | **34,419.7** | 220.3 | **154.83** | 162.03 | **82.61M** | 97.35% | *NEW* (+13.3% R15) | `+28.2%` TCO vs GB300 `c160` |
| **`c48`** | **40,062.3** | 262.0 | **117.77** | 123.31 | **96.15M** | 97.14% | *NEW* (+9.5% R15) | Beats GB300 peak TCO (`95.7M`) |
| **`c56`** | **43,174.5** | 306.3 | **99.27** | 105.14 | **103.62M** | 96.81% | *NEW* (+6.7% R15) | `1.93×` B300 `c64` FR90 |
| **`c64`** | **47,229.7** | 341.7 | **72.59** | 76.47 | **113.35M** | 96.44% | **+20.2%** (+7.0% tput) | **+12.6% tput / +41.1% FR90** |
| **`c72`** | **47,826.0** | 372.9 | **61.54** | 64.76 | **114.78M** | 96.04% | *NEW* (+3.6% R15) | **+14.0% tput / +19.6% FR90** |
| **`c80`** | **48,969.7** | **397.2** | **51.99** | 55.23 | **117.53M** | 95.68% | **+10.9% peak tput** | **+16.8% tput / +1.1% FR90** (`+22.8%` vs GB300 peak TCO) |

## Real DSpark Block-Rejection GSM8K Accuracy Gates (3/3 PASS)
- **Full `1,319q`** (`rskip + fep w2_rows=True + FP32 lm_head + draft-kv-pool + BSS`): **`1,278 / 1,319 = 96.89%`** (`0` truncated, `AL = 4.62–4.73`)
- **`400q`** (`c1 pdraft + monokernel TPX + FP32 lm_head`): **`388 / 400 = 97.00%`** (`0` truncated, `AL = 4.66–4.72`)
- **`400q`** (Phase 2 `SimpleCPUOffloadConnector lazy_offload=true 1,200 GiB + rskip + fep w2_rows=True`): **`391 / 400 = 97.75%`** (`0` truncated, `AL = 4.69–4.71`)

## Phase 2 Host DDR5 KV Offload Findings (MI355X `3.0 TiB` DDR5)
- `amdgpu` TTM GTT hard limit on `3.0 TiB` hosts is `50%` RAM (`1,511.68 GiB`); safe pinned offload cap is `<= 1,200 GiB`.
- Inclusive `OffloadingConnector` (`1,024 GiB` < `1,281.5 GiB` GPU HBM L1) yields `0.00–0.15%` HostDDR5 hits.
- Exclusive `SimpleCPUOffloadConnector (lazy_offload=true, 1,200 GiB)` yields `2.48 TiB` non-overlapping KV and beats inclusive offload by `+7.7–16.7%` tput / `+25.7–33.9%` FR90 in `900s` screening (`3.38–6.39M` tokens restored), but currently (1) cannot compose with `--draft-kv-pool` (`~8M` fewer HBM L1 tokens) and (2) hits an upstream EngineCore freeze (`300s` watchdog abort) in `3600s` runs when a `510`-block H2D load overlaps an active D2H store (`used - pend = 511.0`). Pure-HBM `--draft-kv-pool` already captures **`95.68%` / `96.4%` (`99.3%` of theoretical infinite-KV hit rate)** at `c80` with `0` errors and `0` preemptions.
