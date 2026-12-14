# SemiAnalysis InferenceX / AgentX Proxy Submission Package (MI355X vLLM Ergo)

This directory mirrors the exact file structure of [`SemiAnalysisAI/InferenceX`](https://github.com/SemiAnalysisAI/InferenceX)
(building on top of [#5547](https://github.com/SemiAnalysisAI/InferenceX/pull/5547)) so a team member can retag the
Docker image and drop these recipes straight into an InferenceX PR for the MI355X Ergo AgentX submission.

## 1. Prebuilt Docker Image (Retag for Submission)

- **Source image:** `docker.io/aigmkt/ergo-vllm-261211:latest` (Wave 5, `w11-bf16q`)
- **Digest:** `sha256:212fb4e1876591e71a781b52df78d57b1337f59fd14de58445cc38cb1361fb91`
- **Entrypoint / WorkDir:** `["vllm"]` / `/app` (pass `serve ...`, identical to `vllm/vllm-openai-rocm`)
- **Enroot / Pyxis compatibility (`vllm#73556`):** verified `0/77` layer `mediaType` vs payload magic mismatches
  (`34× zstd → zstd`, `43× gzip → gzip`).
- **What's inside:**
  - Base: `vllm/vllm-openai-rocm:nightly-899943466f2da961fc8b31da38a951547966b749`
  - vLLM: `andyluo7/vllm` branch `ergo/tp4-opt` @ `16c070af8a` (Wave 5: strict BF16-Q compliance honoring
    `--attention-config '{"disable_flashinfer_q_quantization":true}'`, FlyDSL length-balanced `gqa_verify_hd128`
    global FP8-KV verify attention + causal/non-causal `gqa_dspark_hd128` DSpark SW BF16-KV attention, zero-alloc
    persistent-buffer `OVERLAP_SHARED_AR=1` in prefill and `145..640` decode CUDA graphs, split decode CUDA graph
    capture, native BF16 `flash_attn_varlen_func` long-prefill, fused `ergo_relu2_inplace`, maskless `_residual_norm_kernel`,
    Wave 3 FlyDSL monokernel, `torch.compile`)
  - AITER: `ROCm/aiter#9621` (87 Ergo MI350X/MI355X BF16 GEMM rows + 6 MI355X `(8192, 2048)` updates) +
    `dev/round12/aiter_w4_bf16q.patch` (`gfx950` Gluon `split_rebalance`, BF16 Q + FP8 KV Gluon enablement, SWA BF16
    `DEFAULT.json` full-CU occupancy fix)
  - Kernels: `Inferact/amd-kernels` (`#30` ReLU² MXFP4 experts + `#31` fused EP + `#42` 4/8-rank fused AR boundary)
  - Rust frontend: `vllm-rs 0.1.0` (with Ergo renderer/parsers compiled in)

To retag under `vllm/vllm-openai-rocm` (or your target registry) without modifying layers:
```bash
docker pull aigmkt/ergo-vllm-261211@sha256:212fb4e1876591e71a781b52df78d57b1337f59fd14de58445cc38cb1361fb91
docker tag aigmkt/ergo-vllm-261211@sha256:212fb4e1876591e71a781b52df78d57b1337f59fd14de58445cc38cb1361fb91 \
  vllm/vllm-openai-rocm:<your-tag>
docker push vllm/vllm-openai-rocm:<your-tag>
```
Then replace the `image:` field in `amd-master-ergo-snippet.yaml` with the pushed digest.

## 2. Files to Copy into `SemiAnalysisAI/InferenceX`

| File here | Target in `SemiAnalysisAI/InferenceX` | Action |
|---|---|---|
| `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/ergo/vllm/mi355x-fp4-mtp/agentic.yaml` | Same path | Replace `#5547`'s `agentic.yaml` |
| `inferencex-e2e/configs/amd-master-ergo-snippet.yaml` | `inferencex-e2e/configs/amd-master.yaml` | Replace the `ergo-fp4-mi355x-vllm-agentic-dspark:` block |
| `inferencex-e2e/perf-changelog-snippet.yaml` | `inferencex-e2e/perf-changelog.yaml` | Append to the end (update `pr-link`) |

## 3. Precision Policy Compliance (100% Compliant with Amazon's Updated Policy)

Per [`inferencex-e2e/docs/MODELS.md`](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/MODELS.md#amazon-ergo-precision-policy)
(including `#5467`, `#5555`, `#5558`, and `#5547#discussion_r4896123562`):
- **Attention queries (`Q`) — STRICT BF16 ON ALL 64 LAYERS:** `agentic.yaml` sets
  `--attention-config '{"disable_flashinfer_q_quantization":true}'`. In Wave 4b (`dc25463431` + `aiter_w4_bf16q.patch`),
  `ROCM_AITER_UNIFIED_ATTN` honors this flag natively: `layer.query_quant` is disabled, `gfx950` Gluon decode runs native
  **BF16 Q + FP8 KV** with `split_rebalance`, and long prefill (`>= 8,192` tokens) dispatches native **BF16**
  `aiter.flash_attn_varlen_func`. Zero FP8 query quantization anywhere.
- **Weights:** native `Amazon-FMR/Ergo` MXFP4 routed experts, BF16/FP32 elsewhere.
- **MoE activations:** `amd-kernels#30` runs **MXFP8 activations up to 32,767 tokens/call**, lifting `#5547`'s
  `max-num-batched-tokens: 2032` cap to `16384` / `32768` while staying 100% MXFP8 compliant.
- **KV cache:** FP8 on the 16 global layers only (`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window`);
  48 sliding-window layers and 5 DSpark draft layers stay BF16.
- **Reductions:** `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION: NONE` (native BF16 inputs, FP32 accumulation).
- **EPLB:** off (no static EPLB).

## 4. Measured MI355X Frontier (`aigmkt/ergo-vllm-261211:latest`, Wave 5)

### Official InferenceX `3600s` Protocol (`w=10, seed=42, K=8 AL=4.28`, 100% BF16-Q Compliant)
GSM8K 400q greedy (`K=8` live block rejection, BF16-Q): **`392/400 = 98.00%`** (`truncated = 0`, live `AL = 5.36`).

| Override | c | Total tok/s/GPU (`% Official B300`) | Out tok/s/GPU (`% B300`) | P90 Interactivity (`% B300`) | Full-Resp P90 (`% B300`) | ITL p50 (ms) | OK / Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| `override_tp8_c16` | 16 | **13,377** (`98.3%`) | **85.2** (`99.0%`) | **189.06** (**`107.2%`**) | **184.35** (**`106.1%`**) | 3.98 | 2,519 / 0 |
| `override_tp8_c32` | 32 | **25,530** (`92.4%`) | **152.2** (`94.5%`) | **111.70** (`99.0%`) | **104.78** (`94.8%`) | 5.50 | 4,286 / 0 |
| `override_tp8_c64` | 64 | **38,287** (`91.3%`) | **286.1** (`93.6%`) | **49.96** (`95.1%`) | **47.52** (`92.4%`) | 10.98 | 8,451 / 0 |

*(Official B300 reference: InferenceX run `#48714534532`; Official MI355X baseline: `#48932976657` — Wave 5 delivers `+26.4% / +49.2%` at `c32` and `2.40× / 4.55×` at `c64`.)*

### Earlier FAST `1200s` (`K=6, AL=3.96`) Wave 4b Reference Points (`c1–c14`)

| Override | Layout | c | tok/s/GPU @ P90 tok/s/user | TTFT p50 / p90 (ms) | Notes |
|---|---|---:|---:|---:|---|
| `override_tp8_c1` | TP8+EP8, mono, psi 128, 16K | 1 | **2,920 @ 325.7** | 175 / 1,550 | **Wave 4b BF16-Q** (`0.0%` err) |
| `override_tp8_c4` | TP8+EP8, mono, psi 128, 16K | 4 | **3,635 @ 283.9** | 221 / 1,425 | **Wave 4b BF16-Q** (`+2.0%` P90 vs W3) |
| `override_tp8_c8` | TP8+EP8, mono, psi 128, 16K | 8 | **6,075 @ 257.5** | 588 / 1,952 | **Wave 4b BF16-Q** (`+0.9%` P90 vs W3) |
| `override_tp4_c6` | TP4+EP4, mono, DBO, psi 128, 32K | 6 | **7,294 @ 187.5** | 633 / 1,972 | **Wave 4b BF16-Q** (`0.0%` err) |
| `override_tp4_c8` | TP4+EP4, mono, DBO, psi 128, 32K | 8 | **10,208 @ 175.7** | 846 / 2,572 | **Wave 4b BF16-Q** (`+12.1%` P90 vs W3) |
| `override_tp4_c10` | TP4+EP4, mono, DBO, psi 128, 32K | 10 | **13,204 @ 145.2** | 1,867 / 4,164 | **Wave 4b BF16-Q** (`+7.2%` P90 vs W3) |
| `override_tp4_c12` | TP4+EP4, mono, DBO, psi 96, 16K | 12 | **14,047 @ 136.1** | 1,474 / 3,428 | **Wave 4b BF16-Q** (`+3.1%` / `+13.3%` vs W3) |
| `override_tp4_c14` | TP4+EP4, mono, DBO, psi 128, 32K | 14 | **15,358 @ 134.9** | 1,909 / 4,119 | **Wave 4b BF16-Q** (`+16.0%` P90 vs W3) |
| `override_tp8_c32` | TP8+EP8, DBO, psi 96, 32K | 32 | **18,497 @ 114.5** | 2,157 / 4,255 | **Wave 4b BF16-Q** (`+4.0%` / `+18.8%` vs W3) |
| `override_tp8_c48` | TP8+EP8, DBO, psi 96, 32K | 48 | **24,442 @ 85.7** | 2,520 / 5,204 | **Wave 4b BF16-Q** |
| `override_tp8_c64` | TP8+EP8, DBO, psi 96, 32K | 64 | **27,525 @ 51.1** | 3,319 / 6,938 | **Wave 4b BF16-Q** (`+8.7%` / `+21.4%` vs W3) |
| `override_tp8_c80` | TP8+EP8, DBO, psi 96, 32K | 80 | **27,899 @ 28.4** | 4,619 / 9,742 | **Wave 4b BF16-Q** |

### Exact B300-parity `3600s` (`seed=42, warmup=10, thinking=true, K=8` live block rejection, BF16-Q)

| Override | c | tok/s/GPU @ Full-resp P90 | Output tok/s | Live AL | TTFT p50 / p90 (ms) | Prefix Hit |
|---|---:|---:|---:|---:|---:|---:|
| `override_tp8_c32` | 32 | **23,013 @ 70.9** | 1,142.8 | 4.16 *(B300: 4.14)* | 2,607 / 6,421 | 95.86% |
| `override_tp8_c64` | 64 | **26,115 @ 22.6** | 1,653.3 | 4.06 *(B300: 4.05)* | 6,372 / 13,455 | 93.75% |

See [`dev/round13/README.md`](../dev/round13/README.md), [`dev/round12/README.md`](../dev/round12/README.md), and [`dev/upstream/MI355X_AGENTX_PRS.md`](../dev/upstream/MI355X_AGENTX_PRS.md)
for full details and the upstream PR list.
