# SemiAnalysis InferenceX / AgentX Proxy Submission Package (MI355X vLLM Ergo — `vllm#75090` + `vllm#74677`)

![Official 3600s AgentX Pareto: MI355X PR #75090 + #74677 vs MI355X CI & B300 CI](pareto_mi355x_pr75090_vs_b300_3600s.png)

This directory mirrors the exact file structure of [`SemiAnalysisAI/InferenceX`](https://github.com/SemiAnalysisAI/InferenceX)
(building directly on top of merged [`#5655`](https://github.com/SemiAnalysisAI/InferenceX/pull/5655), `ergo-fp4-mi355x-vllm-agentic-dspark-amd-kernels`)
so an AMD / InferenceX maintainer can publish the OCI image digest and drop these exact recipes straight into an upstream
`SemiAnalysisAI/InferenceX` PR.

**Headline result (Official `3600s` AgentX, 8× MI355X TP8/EP8):**
Strictly beats Official B300 ([`#48714534532`](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/48714534532/attempts/1)) across **all 6 concurrencies (`c1`–`c64`)** on every primary dashboard metric (`+4.1%` to `+35.9%` total tok/s/chip, `+3.5%` to `+17.6%` output tok/s/chip, `+19.5%` to `+72.1%` P90 full-response interactivity `FR90`, `-34%` to `-61%` P90 E2EL), setting a new MI355X `c64` record of **`44,671.5 tot/g` @ `61.45 FR90`** (`+13.7%` tput / `+25.6%` `FR90` over MI355X CI [`#49660526613`](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/49660526613)).

---

## 1. Upstream Code & Reproducible Overlay Image

- **Base image (already published & Enroot/Pyxis OCI-verified in `#5655`):**
  `vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105@sha256:2e8a615934d4f7bcdab8f24de7ca0e28c955b56fcc7db1c2ef4e411fc6018895`
  (vLLM nightly `44d15cc` + `#71245`, `#74450`, `#74493` + `Inferact/amd-kernels` `v20261215.01+4e5d7fd` — **no `amd-kernels` PR required**).
- **Upstream vLLM PRs overlaid (Python-only, zero CUDA impact):**
  1. **[`vllm-project/vllm#75090`](https://github.com/vllm-project/vllm/pull/75090)** (`21c4e60733`, aligned with [`#74613`](https://github.com/vllm-project/vllm/pull/74613) and [`#74744`](https://github.com/vllm-project/vllm/pull/74744)):
     - Token-sharded prefill residual stream (`VLLM_RESIDUAL_SP_MIN_TOKENS=2048`) + Ulysses prefill attention (`additional_config={"ulysses_prefill":"full"}`, `1.99×–2.15×` faster prefill attention).
     - `amd_kernels` `moe_fused_ep` prefill MoE (`kernel_config.amd_kernels.ergo_fused_ep_prefill=true`, generic `prepare_relu2_norm_expert_parallel`, strict BF16 combine `fp8_return=False`).
     - Replicated shared expert quantized to preshuffled FlyDSL MXFP8 on CDNA4+ (`ergo_fused_ep_shared_mxfp8=true`, freeing `+7.63 GiB` HBM/GPU vs BF16).
     - Configurable `fp8kv_prefill` max query length (`ergo_prefill_fp8kv_max_query_len=8192`) covering full `MBT=8192` chunks without gather/dequant fallback.
  2. **[`vllm-project/vllm#74677`](https://github.com/vllm-project/vllm/pull/74677)**:
     - Column-parallel DFlash/DSpark `model.fc` (`dflash_context_fc`) on ROCm at `TP > 1` (`2.1×–4.1×` faster).

To build and publish the overlay OCI image (takes ~5 seconds on top of the cached `#5655` base):
```bash
docker build -f inferencex-proxy/Dockerfile.overlay \
  -t vllm/vllm-openai-rocm:amazon-fmr-ergo-pr75090 \
  inferencex-proxy
docker push vllm/vllm-openai-rocm:amazon-fmr-ergo-pr75090
```
*(Once `#75090` and `#74677` merge into `vllm-project/vllm` `main`, use the standard nightly/release `vllm/vllm-openai-rocm` digest directly without the overlay.)*

---

## 2. Files to Copy into `SemiAnalysisAI/InferenceX`

| File here | Target in `SemiAnalysisAI/InferenceX` | Action |
|---|---|---|
| `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/ergo/vllm/mi355x-fp4-mtp/agentic.yaml` | Same path | Drop-in replacement (preserves `base`, `override_tp8_c*`, `override_tp4_c*`; updates `override_tp8_amdk_c{1,4,8,16,32,64}`) |
| `inferencex-e2e/configs/amd-master-ergo-snippet.yaml` | `inferencex-e2e/configs/amd-master.yaml` | Update `image:` on `ergo-fp4-mi355x-vllm-agentic-dspark-amd-kernels:` once OCI digest is published |
| `inferencex-e2e/perf-changelog-snippet.yaml` | `inferencex-e2e/perf-changelog.yaml` | Append entry (fill in `pr-link`) |

---

## 3. Official `3600s` AgentX Results (8× MI355X `vultr-mi355x-6`, `19,274` reqs, `0` server errors, `0` preemptions)

Full CSV: [`pareto_mi355x_pr75090_vs_b300_3600s.csv`](pareto_mi355x_pr75090_vs_b300_3600s.csv)

| Conc | Recipe (`MBT=8192`, `SP>=2048`, `Ulysses`, `fused_ep+MXFP8`, `q=8192`) | `tot/g` (vs B300 / vs MI355X CI) | `out/g` | `FR50` | `FR90` (vs B300 / vs MI355X CI) | `Norm90` (vs MI355X CI) | `TTFT 50/90` | `E2EL 50/90` | KV Hit |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`c1`** | `K=6, mono, s16, psi=96, dual+repvocab` | **`3,567.7`** (`+35.9%` / `+1.0%`) | **`22.0`** | **`519.3`** | **`505.17`** (`+72.1%` / `+4.5%`) | **`266.79`** (`+6.5%`, `+53.1%` B300) | `0.16 / 0.57s` | `1.36 / 7.5s` | `98.3%` |
| **`c4`** | `K=6, mono, s16, psi=24, dual+repvocab` | **`4,612.1`** (`+12.2%` / `-6.9%`) | **`31.9`** | **`517.0`** | **`389.94`** (`+45.8%` / `+2.7%`) | **`227.93`** (`+69.7%`, `+14.8%` B300) | `0.13 / 0.35s` | `0.76 / 5.0s` | `97.5%` |
| **`c8`** | `K=6, mono, s16, psi=32, dual+repvocab` | **`7,882.3`** (`+8.2%` / `0.0%`) | **`56.1`** | **`402.8`** | **`310.65`** (`+40.2%` / `-1.4%`) | **`190.42`** (`+43.2%`, `+1.8%` B300) | `0.21 / 0.54s` | `1.10 / 4.0s` | `97.4%` |
| **`c16`** | `K=8, mono, s24, psi=64, dual+repvocab` | **`14,310.7`** (`+5.1%` / `+2.0%`) | **`90.7`** | **`335.9`** | **`246.45`** (`+41.8%` / `+7.6%`) | **`96.77`** (`+38.2%`) | `0.54 / 1.35s` | `1.48 / 5.4s` | `97.2%` |
| **`c32`** | `K=8, mono, BSS, s24, psi=24, dual+repvocab` | **`28,744.7`** (`+4.1%` / `+1.2%`) | **`166.7`** | **`232.8`** | **`143.63`** (`+30.0%` / `+19.9%`) | **`84.78`** (`+23.7%`) | `0.41 / 1.20s` | `1.99 / 8.3s` | `97.3%` |
| **`c64`** | `K=8, BSS, s64, cg576, psi=8, high-KV (35.36M)` | **`44,671.5`** (`+6.5%` / `+13.7%`) | **`324.2`** | **`93.2`** | **`61.45`** (`+19.5%` / `+25.6%`) | **`45.10`** (`+49.2%`) | `0.44 / 1.76s` | `4.75 / 18.7s` | `96.3%` |

---

## 4. Precision Policy Compliance & Accuracy

100% compliant with the [Amazon Ergo Precision Policy](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/MODELS.md#amazon-ergo-precision-policy) (`#5547`, `#5555`, `#5558`):
- **Attention queries (`Q`):** Strict BF16 on all 64 target + 5 draft layers (`ROCM_AITER_FA`, no FP8 Q quantization).
- **KV cache:** FP8 on the 16 global layers only; 48 SWA + 5 DSpark draft layers stay BF16 (`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window`).
- **MoE & shared experts:** Native MXFP4 routed experts with MXFP8/BF16 activations (no W4A4); `moe_fused_ep` strictly enforces `fp8_return=False` (native BF16 combine); replicated prefill shared expert uses FlyDSL MXFP8 (`cos = 0.9983` vs BF16; decode shared expert stays BF16).
- **Reductions & EPLB:** `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE` (BF16 inputs, FP32 accumulation); no static EPLB.
- **Accuracy (full 1,319-question GSM8K, greedy, real DSpark `K=8` `"block"` rejection, `VLLM_RESIDUAL_SP_MIN_TOKENS=256`):**
  **`1,283 / 1,319 = 97.27%`** (`mean AL = 5.21–5.28`, matching baseline CI `96.9–97.0%`).
