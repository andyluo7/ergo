# SemiAnalysis InferenceX / AgentX Proxy Submission Package (MI355X vLLM Ergo)

This directory mirrors the exact file structure of [`SemiAnalysisAI/InferenceX`](https://github.com/SemiAnalysisAI/InferenceX)
(building on top of [#5547](https://github.com/SemiAnalysisAI/InferenceX/pull/5547)) so a team member can retag the
Docker image and drop these recipes straight into an InferenceX PR for the MI355X Ergo AgentX submission.

## 1. Prebuilt Docker Image (Retag for Submission)

- **Source image:** `docker.io/aigmkt/ergo-vllm-261211:latest`
- **Digest:** `sha256:b0aa564310a9810fb13da4e9adbd4028be7e45713d93dcf0e98d0d9b926efd9d`
- **Entrypoint / WorkDir:** `["vllm", "serve"]` / `/app` (identical to `vllm/vllm-openai-rocm`)
- **What's inside:**
  - Base: `vllm/vllm-openai-rocm:nightly-899943466f2da961fc8b31da38a951547966b749`
  - vLLM: `andyluo7/vllm` branch `ergo/tp4-opt` @ `2573ec592e` (Wave 3 FlyDSL monokernel with `MAX_ROWS=16` default,
    non-yielding DBO `comm_stream` `AR(shared)` overlap, FP8 FA long-prefill threshold `6144` for TP4, `torch.compile`,
    AITER unified attention warmup, `gfx950` DSpark split-K)
  - Kernels: `Inferact/amd-kernels` (`#30` ReLU² MXFP4 experts + `#31` fused EP + `#42` 4/8-rank fused AR boundary)
  - Rust frontend: `vllm-rs 0.1.0` (with Ergo renderer/parsers compiled in)
  - GEMM configs: `ROCm/aiter#9621` (87 Ergo MI350X/MI355X BF16 GEMM rows + 6 MI355X `(8192, 2048)` updates)

To retag under `vllm/vllm-openai-rocm` (or your target registry) without modifying layers:
```bash
docker pull aigmkt/ergo-vllm-261211@sha256:b0aa564310a9810fb13da4e9adbd4028be7e45713d93dcf0e98d0d9b926efd9d
docker tag aigmkt/ergo-vllm-261211@sha256:b0aa564310a9810fb13da4e9adbd4028be7e45713d93dcf0e98d0d9b926efd9d \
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

## 3. Precision Policy Notes (Check Before Submitting)

Per [`inferencex-e2e/docs/MODELS.md`](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/MODELS.md#amazon-ergo-precision-policy)
(including `#5467`, `#5555`, `#5558`):
- **Weights:** native `Amazon-FMR/Ergo` MXFP4 routed experts, BF16/FP32 elsewhere.
- **MoE activations:** `amd-kernels#30` runs **MXFP8 activations up to 32,767 tokens/call**, lifting `#5547`'s
  `max-num-batched-tokens: 2032` cap to `16384` / `32768` while staying 100% MXFP8 compliant.
- **KV cache:** FP8 on the 16 global layers only (`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window`);
  48 sliding-window layers and 5 DSpark draft layers stay BF16.
- **Reductions:** `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION: NONE` (native BF16 inputs, FP32 accumulation).
- **Important caveat on `#5555` / `#5558` (BF16 attention queries):**
  - `#5555` & `#5558` (merged 2026-12-11) disallow FP8 attention query quantization pending Amazon confirmation.
  - On `gfx950`, `ROCM_AITER_UNIFIED_ATTN` quantizes queries to FP8 on the 16 FP8-KV layers by default
    (`Attention.query_quant`) and uses AITER's FP8 Flash Attention above `VLLM_ROCM_AITER_LONG_PREFILL_Q_LEN`.
  - If the submission must strictly enforce BF16 queries (before Amazon confirms FP8 Q), disable the FP8 FA prefill path
    (`VLLM_ROCM_AITER_LONG_PREFILL_Q_LEN=99999999`) and apply the 2-line BF16-query patch in
    [`dev/round10/mk_bf16q.sh`](../dev/round10/mk_bf16q.sh) (~4.5% cost on TP8 `c16`, GSM8K unchanged).

## 4. Measured MI355X Frontier (`aigmkt/ergo-vllm-261211`, FAST 1200s, K=6, AL=3.96)

All points: `0.0%` errors, `0` preemptions, GSM8K 400q greedy (real block acceptance) **98.00–98.50%**:

| Override | Layout | c | tok/s/GPU @ P90 tok/s/user | TTFT p50 / p90 (ms) |
|---|---|---:|---:|---:|
| `override_tp8_c1` | TP8+EP8, mono, psi 128, 16K | 1 | **2,918 @ 334.0** | 174 / 1,541 |
| `override_tp8_c4` | TP8+EP8, mono, psi 128, 16K | 4 | **3,759 @ 278.3** | 261 / 1,292 |
| `override_tp8_c8` | TP8+EP8, mono, psi 128, 16K | 8 | **6,110 @ 255.2** | 575 / 2,018 |
| `override_tp4_c6` | TP4+EP4, mono, DBO, psi 128, 32K | 6 | **7,502 @ 192.7** | 624 / 2,268 |
| `override_tp4_c8` | TP4+EP4, mono, DBO, psi 128, 32K | 8 | **10,568 @ 156.7** | 1,024 / 2,602 |
| `override_tp4_c10` | TP4+EP4, mono, DBO, psi 128, 32K | 10 | **13,528 @ 135.5** | 1,620 / 3,486 |
| `override_tp4_c12` | TP4+EP4, mono, DBO, psi 96, 16K | 12 | **13,627 @ 120.1** | 1,458 / 3,775 |
| `override_tp4_c14` | TP4+EP4, mono, DBO, psi 128, 32K | 14 | **15,437 @ 116.3** | 1,832 / 4,085 |
| `override_tp8_c32` | TP8+EP8, DBO, psi 96, 32K | 32 | **17,788 @ 96.4** | 1,943 / 4,082 |
| `override_tp8_c64` | TP8+EP8, DBO, psi 96, 32K | 64 | **25,326 @ 42.1** | 3,640 / 7,292 |

See [`dev/upstream/MI355X_AGENTX_PRS.md`](../dev/upstream/MI355X_AGENTX_PRS.md) for the full upstream PR list.
