# Amazon-FMR/Ergo on AMD Instinct with vLLM (ROCm)

Day-0 bring-up of [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) (1.1T-total / 55B-active MoE, MXFP4 experts) on 8x AMD Instinct MI350X with vLLM, using the [B300 vLLM recipe](https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=b300&frontend=rust) as the reference.

**Status:** Ergo serves correctly on a single 8x MI350X node with both TP8+EP8 and DP8+EP8. The MoE runs on FlyDSL kernels from [amd-kernels](https://github.com/andyluo7/amd-kernels/tree/ergo-round4) (patches 0005–0006; upstream PRs Inferact/amd-kernels#30, #31): the ReLU² experts with the per-expert output norm in one launch, and for DP8+EP8 a comm-fused expert-parallel layer, the ROCm counterpart of DeepGEMM MegaMoE. The image builds the Rust frontend (`vllm-rs`) from the PR's sources. With AITER unified attention, FP8 KV and DSpark with adaptive verification:
- **TP8+EP8** (best at low concurrency and long context): **321 tok/s for a single user**, 5.4K tok/s at 64 concurrent requests, 9.0K at 256; 8K-prompt TTFT 409 ms.
- **DP8+EP8 with the fused EP layer** (best from 64 concurrent requests): **12.9K tok/s at 256** and **17.8K at 512**.
- GSM8K 97.2–97.5% on both.

## What's here

| Path | Contents |
|---|---|
| `patches/0001`–`0006` | vLLM patches on top of [vllm-project/vllm#71117](https://github.com/vllm-project/vllm/pull/71117): run Ergo's experts on AITER; without expanding the input; MXFP8 activations for mid-size calls; per-route bookkeeping in one launch; amd-kernels MoE (fused per-expert norm, opt-in fused EP); expert offset, opt-in FP8 return and TP8 fused all-reduce boundary |
| `docker/build.sh`, `docker/Dockerfile` | Builds the image from public sources: ROCm nightly + PR #71117 + the patches + amd-kernels (pinned commit) + `vllm-rs` from the PR's Rust sources + the tuned GEMM rows |
| `configs/ergo_bf16_tuned_gemm_mi350x.csv`, `docker/add_tuned_gemm.py` | AITER bf16 GEMM rows tuned for the TP8 decode projections on MI350X, added at build time (shapes AITER already tunes are skipped) |
| `scripts/serve_recommended.sh` | Launch the recommended config (TP8+EP8 or DP8+EP8, `ROCM_AITER_UNIFIED_ATTN`, FP8 KV, DSpark k=8 with adaptive verification) |
| `scripts/serve_tep8.sh`, `scripts/serve_dep8.sh` | Launch plain TP8+EP8 or DP8+EP8 |
| `scripts/wait_ready.sh`, `scripts/smoke.sh` | Wait for the server; chat/reasoning, tool-call, code, and decode-timing checks |
| `scripts/bench.sh`, `scripts/summarize.py` | `vllm bench serve` sweep (random tokens, or InstructCoder for speculative decoding) and a one-line-per-point summary |
| `scripts/run_config.sh`, `scripts/attn_sweep.sh`, `scripts/k_sweep.sh` | The experiment drivers behind the results: launch + smoke + InstructCoder + GSM8K; attention backend comparison; DSpark draft-length sweep |
| `scripts/gsm8k_eval.py`, `scripts/score_gsm8k.py` | GSM8K (1319, 0-shot, greedy) eval and scorer |
| `scripts/flag_sweep.sh`, `scripts/flag_sweep2.sh`, `scripts/final_sweep.sh` | Third-round drivers: spec-decode and sampling flags, unified attention and adaptive verification, sequence-parallel MoE, long context |
| `scripts/prof_run.sh`, `scripts/analyze_trace.py` | Torch-profiler window of steady decode and a per-bucket kernel-time / GPU-idle summary |
| `scripts/test_aiter_relu2.py`, `scripts/test_moe_split.py`, `scripts/test_moe_w4a8.py`, `scripts/test_route_map.py`, `scripts/bench_moe_blockm.py`, `scripts/aiter_a8w4_bm64_repro.py` | Standalone checks: AITER kernel vs a dequantized bf16 reference; split vs expanding path; MXFP8 activations vs an MXFP8 reference; the one-launch route map; per-route overhead and `block_m`; the a8w4 `block_m=64` bug (ROCm/aiter#9099) |
| `scripts/ab_images.sh` | Same config on several images: InstructCoder sweep, 8K-input prefill probe, GSM8K |
| `docs/aiter_requests.md` | What AITER would need to close the gap, how the amd-kernels FlyDSL kernels cover it, and the a8w4 `block_m=64` bug |
| `results/` | Raw `vllm bench serve` JSON, per-question GSM8K results, profile summaries |

## Quick start

```bash
# 1. Image: vllm/vllm-openai-rocm:nightly-217c2e30e... + PR #71117 + patches/ (Python-only overlay)
TAG=vllm-rocm-ergo:aiter docker/build.sh

# 2. Weights (626 GB + 6 GB draft, not gated)
hf download Amazon-FMR/Ergo --local-dir /data/Ergo
hf download Amazon-FMR/Ergo-dspark --local-dir /data/Ergo-dspark

# 3. Serve the recommended config, wait, check
RUST_FRONTEND=1 DOCKER_ENV="-e VLLM_ROCM_ERGO_FUSED_AR_NORM=1" MAX_SEQS=256 scripts/serve_recommended.sh   # TP8+EP8 (latency)
# or, for throughput from ~64 concurrent requests: DP8+EP8 with the fused EP layer
# RUST_FRONTEND=1 LAYOUT=dep8 FUSED_EP=1 MAX_SEQS=64 scripts/serve_recommended.sh
scripts/wait_ready.sh ergo-best
scripts/smoke.sh

# 4. Throughput (InstructCoder, real prompts) and GSM8K
NAME=ergo-best DATASET=instructcoder scripts/bench.sh rec-ic 1 8 32 64
python3 scripts/summarize.py /data/ergo-results/rec-ic
docker run --rm --network host -v $PWD:/w --entrypoint python3 vllm-rocm-ergo:aiter \
    /w/scripts/gsm8k_eval.py --out /w/gsm8k.jsonl
```

`scripts/run_config.sh` does steps 3–4 in one go (it first stops any running `ergo-*` container). The serve scripts take `DATA`, `MODEL`, `IMG`, `PORT`, `MAX_LEN`, `MAX_SEQS` and `MOE_BACKEND` from the environment, `RUST_FRONTEND` (needs a Rust frontend with Ergo support, see below), `DOCKER_ENV` (extra `-e NAME=value` flags), `serve_dep8.sh` also `FUSED_EP`, `serve_recommended.sh` also `LAYOUT`, `K`, `ATTN`, `ADAPTIVE`, `DRAFT`, `DRAFT_ATTN` and `SPEC_EXTRA`; extra arguments go to `vllm serve`.

The recommended config, spelled out:

```bash
vllm serve /data/Ergo --served-model-name Amazon-FMR/Ergo \
  --tensor-parallel-size 8 --enable-expert-parallel --moe-backend aiter \
  --attention-backend ROCM_AITER_UNIFIED_ATTN \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
  --speculative-config '{"method":"dspark","model":"/data/Ergo-dspark","num_speculative_tokens":8,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"TRITON_ATTN","enable_adaptive_verification":true}' \
  --max-model-len 65536 --max-num-seqs 256 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --async-scheduling \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo
# env: VLLM_ROCM_USE_AITER=1 VLLM_USE_RUST_FRONTEND=1 VLLM_ROCM_ERGO_FUSED_AR_NORM=1
```

Variants:
- For throughput, DP8+EP8 (`--data-parallel-size 8`, `--max-num-seqs 64` per rank) with `VLLM_ROCM_ERGO_FUSED_EP=1`: the routed experts run as one fused expert-parallel kernel per layer on decode steps. 17.8K tok/s at 512 concurrent requests, against 9.5K without it. Keep k=8 with adaptive verification: with the fused layer it beats fixed k=4 at every concurrency.
- Long prompts at low concurrency favor TP8+EP8: at 32K tokens, 142 vs 87 tok/s for one request and 413 vs 198 at 8 (DP8 runs a request's attention on one GPU).
- `--attention-backend ROCM_AITER_FA` is within a few percent at low concurrency but can't run adaptive verification.

Keep the attention backends explicit. Without `--attention-backend`, vLLM picks `ROCM_ATTN` for Ergo, which decodes about 4.5x slower at 16K context. The B300 recipe's FlashInfer / `FLASH_ATTN` choices are CUDA-only. To check, the startup log's `Backends selected` table should list the target's 64 attention layers as `ROCM_AITER_UNIFIED_ATTN` and the draft's 5 as `TRITON_ATTN`.

## Findings

### Ergo is not in the ROCm nightly yet

Ergo support is only in the open PR [#71117](https://github.com/vllm-project/vllm/pull/71117), whose model lives under `vllm/models/ergo/nvidia/` with DeepGEMM / Marlin / Triton experts. The PR's diff from the ROCm nightly (`217c2e30e`, 31 commits behind the PR base) touches no GPU code, so the image copies its Python files onto the nightly instead of rebuilding.

### Pure TP8 is not possible: use TP8 + EP8

Ergo applies an RMSNorm with a per-expert scale to each expert's output *before* the weighted top-k sum. That needs each route's full output row on one rank, so `ErgoMoE` raises if the experts are tensor-parallel. "TP8" for this model means TP8 attention + EP8 experts (`--tensor-parallel-size 8 --enable-expert-parallel`), which is also what the B300 recipe's `single_node_tep` runs.

### The default ROCm MXFP4 path is emulation (~9 tok/s)

On ROCm the MXFP4 MoE oracle picks AITER first, but AITER's experts didn't accept Ergo's non-gated ReLU² activation, so selection falls through to `OCP_MXQuantizationEmulationTritonExperts`. That backend dequantizes the routed experts on every forward. It produces correct output but decodes at **8.7 tok/s single-stream** with the GPUs at 100%.

### The AITER path (`patches/`)

The image's AITER (`amd-aiter 0.1.29.post1`) has a CK-Tile **gate-only ReLU²** stage 1 for MXFP4 weights with bf16 activations on gfx950 (`ActivationType.Relu2`). AITER's stage 2 always does the weighted top-k sum, which Ergo can't use. The patch therefore runs **each (token, k) route as its own top-1 row with weight 1**: the GEMM work is unchanged, and GEMM2 leaves one unweighted row per route, in route-major order, for Ergo's `post_gemm2_hook` to normalize and reduce.

Standalone at Ergo's per-rank shapes (EP8: 32 of 256 experts, H=8192, I=4096, top-8), `scripts/test_aiter_relu2.py`:

| Check | Result |
|---|---|
| Per-route rows vs bf16 reference (dequantized weights) | 0.16–0.17% relative error |
| Normal top-k-sum mode vs reference | 0.17–0.25% relative error |
| Routes to other EP ranks | exactly 0 |
| Time per MoE layer, per-route mode | 0.12 ms at T=1, 0.24 ms at T=64, 1.7 ms at T=8192 (untuned default configs) |

The patch:

- `AiterMxfp4Experts` accepts `relu2_no_mul` (bf16 activations only, since that's the only CK-Tile variant AITER generates), forces the separated gate layout, and implements the top-1 expansion when a `post_gemm2_hook` is set.
- MXFP4 oracle: gate-only W1 gets AITER's non-gate/up A16W4 shuffle, like W2. The experts-config check validates the activation scheme the selected backend runs, not the first scheme the class supports.
- **EP correctness bug:** `FusedMoE` built AITER's 0/1 expert mask only for gated activations. For ReLU² under EP, AITER then indexed the rank's 32 local experts with global ids 0–255 and returned garbage. The mask is now built for `relu2_no_mul` too.
- **Ergo norm-scale bug:** under AITER, `RoutedExperts.expert_map` returns the 0/1 mask, not the −1/local-slot map. Ergo used it to place and select the per-expert norm scales, so it now uses `_expert_map`.

### The default attention backend is slow at long context

vLLM picks `ROCM_ATTN` for Ergo. Its fast ROCm paged-attention kernel isn't used here, so decode falls back to a Triton kernel launched on a `(num_seqs, num_kv_heads)` grid. With one KV head per GPU after TP8, a single-user decode is **one program per layer**, scanning the whole context. At 16K context, decode takes 55 ms per token.

TP8+EP8, no speculative decoding, random tokens, 256 output tokens (`scripts/attn_sweep.sh`):

| Backend | 1K in, c=1 TPOT | 1K in, c=8 tok/s | 16K in, c=1 TPOT | 16K in, c=8 tok/s |
|---|---|---|---|---|
| `ROCM_ATTN` (default) | 14.9 ms | 388 | 55.4 ms | 90 |
| `TRITON_ATTN` | 11.7 ms | 469 | 13.3 ms | 193 |
| `ROCM_AITER_UNIFIED_ATTN` | 11.9 ms | 440 | 11.8 ms | 207 |
| `ROCM_AITER_FA` | 11.9 ms | 454 | 12.2 ms | 205 |

All four gave correct smoke-test answers. `ROCM_AITER_FA` (logged as `FLASH_ATTN`) is about 25% faster than the default at 1K context and 4.5x at 16K.

### FP8 KV cache adds capacity, not speed

`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window` stores FP8 KV only for the 16 global-attention layers. The 48 sliding-window layers (512-token window) stay bf16. The checkpoint has no KV scales, so the scale is 1.0.

| Backend + FP8 KV | KV capacity | 1K in, c=1 TPOT | 1K in, c=8 tok/s | 16K in, c=1 TPOT | 16K in, c=8 tok/s |
|---|---|---|---|---|---|
| `ROCM_AITER_UNIFIED_ATTN` | 19.8M tokens | 12.1 ms | 440 | 12.1 ms | 204 |
| `ROCM_AITER_FA` | 19.8M tokens | 11.9 ms | 457 | 12.1 ms | 207 |
| `TRITON_ATTN` | 19.8M tokens | 11.6 ms | 470 | 12.2 ms | 200 |

- Speed is within noise of the bf16 runs. Only 16 of 64 layers hold full-context KV, so decode isn't KV-bandwidth-bound even at 16K.
- Capacity goes from about 14.2M to 19.8M tokens (+40%).
- GSM8K with FP8 KV is 97.1% (`TRITON_ATTN`, no speculative decoding).

### DSpark speculative decoding works on ROCm

The recipe's DSpark settings work with two changes:
- **Drop `--draft-kv-pool`:** it isn't in this build.
- **Don't pin the draft to `FLASH_ATTN`:** left unset, the draft gets `ROCM_ATTN`. `TRITON_ATTN` is about 3% faster for a single user.

Random tokens make acceptance meaningless, so these runs use InstructCoder prompts (`DATASET=instructcoder`): generation stops at EOS, capped at 1024 tokens (about 800–900 generated on average), with the model's default sampling (temperature 1.0, top_p 0.99). TP8+EP8, total output tok/s:

| Concurrency | No spec, `ROCM_ATTN`, bf16 KV | DSpark k=8, `ROCM_ATTN`, bf16 KV | DSpark k=8, `ROCM_AITER_FA`, FP8 KV, draft `TRITON_ATTN` |
|---|---|---|---|
| 1 | 73 | 212 | 258 |
| 8 | 368 | 932 | 968 |
| 32 | 1,156 | 2,400 | 2,568 |
| 64 | 1,873 | 2,846 | 2,741 |
| Acceptance length | — | 4.2–4.3 | 4.1–4.3 |

The DSpark k=8 column with `ROCM_ATTN` is DSpark's own gain on the old backend: 2.9x for a single user, 1.5x at 64 concurrent requests.

### Draft length with a fixed k (before adaptive verification)

Recommended config (`ROCM_AITER_FA`, FP8 KV, draft on `TRITON_ATTN`), `scripts/k_sweep.sh`, total output tok/s:

| Concurrency | k=4 | k=6 | k=8 |
|---|---|---|---|
| 1 | 230 | 246 | **258** |
| 8 | 962 | **1,011** | 968 |
| 32 | 2,636 | **2,736** | 2,568 |
| 64 | **3,689** | 3,537 | 2,741 |
| Acceptance length | 3.4 | 4.0 | 4.2–4.3 |

- k=6 is within 5% of the best at every concurrency and the best at 8 and 32.
- k=8 is best for a single user (268 tok/s per user) but drops to 2.7K tok/s at 64: 64 requests × 9 verified tokens per step makes the batch compute-bound.
- k=4 is best at 64 concurrent requests.

### Above 64 concurrent requests

Same config with `MAX_SEQS=256` (`--max-num-seqs 256`), total output tok/s (per user):

| Concurrency | k=4 | k=6 | Mean TTFT |
|---|---|---|---|
| 64 | 3,556 (64) | 3,451 (62) | 0.6 s |
| 128 | 4,387 (39) | **4,550** (41) | 0.9–1.0 s |
| 256 | **7,033** (32) | 6,492 (30) | 1.5–1.6 s |

- At 64 these match the `--max-num-seqs 64` runs within a few percent, so the higher limit costs nothing at lower load.
- TP8+EP8 reaches 7.0K tok/s (880 per GPU) at 256 concurrent requests with k=4, still 32 tok/s per user.
- KV capacity is 12.1M tokens with the draft model loaded, so these points are far from KV-bound.

### DP8 + EP8 with the same flags

`LAYOUT=dep8 K=4 MAX_SEQS=64` (64 requests per rank, 512 total), total output tok/s (per user), vs TP8+EP8 at k=4:

| Concurrency | DP8+EP8 | TP8+EP8 |
|---|---|---|
| 1 | 111 (115) | 230 (236) |
| 8 | 480 (71) | 962 (142) |
| 64 | 2,683 (50) | 3,556 (64) |
| 256 | 6,311 (28) | **7,033** (32) |
| 512 | **10,087** (22.5) | — |

- Up to 256 concurrent requests TP8+EP8 is better: about 2x per user at low load and 11% more throughput at 256.
- DP8+EP8 holds 512 requests and still scales: 10.1K tok/s, 1,261 per GPU.
- KV capacity is 865K tokens per rank (6.9M total) vs 12.1M on TP8+EP8, because DP8 replicates the attention weights.
- GSM8K 97.6% (`results/gsm8k_dep8-rec-k4.jsonl`).

### Split-stage MoE: no input expansion (`patches/0002`)

The first patch got per-route rows by copying the input once per route (up to 1 GB per layer at 8K tokens) and running AITER's `fused_moe` at top-1. `patches/0002` runs the two CK-Tile stages itself instead:
- **Stage 1** runs on the original `[T, H]` input with the usual top-8 sort and writes the `[T, 8, I]` activations.
- **Stage 2** runs on those activations re-sorted as T×8 top-1 rows, so it writes each route's row instead of summing them.
- **`block_m`** is 16 below 2K routes, 32 below 8K and 64 above, from the microbenchmark below.

The old expanding path remains as the fallback for padding, bias, pre-quantized inputs and DP-dispatched token counts.

Standalone, one GPU, Ergo's per-rank shapes (`scripts/test_moe_split.py`): the split path's output is **bitwise identical** to the expanding path on every local route, and routes to other ranks stay zero.

| Tokens (routes) | Expanding path ms | Split path ms | Speedup |
|---|---|---|---|
| 1 (8) | 0.134 | 0.095 | 1.41x |
| 64 (512) | 0.239 | 0.230 | 1.04x |
| 448 (3,584) | 0.375 | 0.288 | 1.30x |
| 1,024 (8,192) | 0.549 | 0.385 | 1.43x |
| 4,096 (32,768) | 1.382 | 0.899 | 1.54x |
| 8,192 (65,536) | 2.548 | 1.591 | 1.60x |

End to end, recommended config (k=6, `MAX_SEQS=256`), same session, `scripts/ab_images.sh`:

| Workload | Expanding path (patch 0001) | Split path (0001 + 0002) | Change |
|---|---|---|---|
| 8K-token prompts, c=1: TTFT / input tok/s | 521 ms / 13.4K | 451 ms / 15.4K | −13% / +14% |
| 8K-token prompts, c=4 | 805 ms / 28.7K | 719 ms / 31.8K | −11% / +11% |
| 8K-token prompts, c=16 | 3.74 s / 22.7K | 3.05 s / 26.1K | −19% / +15% |
| InstructCoder c=1 tok/s | 241 | 243 | same |
| InstructCoder c=8 | 976 | 974 | same |
| InstructCoder c=64 | 3,576 | 3,722 | +4% |
| InstructCoder c=256: tok/s / TTFT | 6,343 / 1.87 s | **7,066** / 1.60 s | +11% / −15% |
| GSM8K | 97.1% | 97.2% | same |

Prefill gets 11–19% faster and high-concurrency decode up to 11%. Single-user decode is unchanged because the MoE is a small part of that step. The other tables in Findings were measured with patch 0001 only.

### MoE kernel microbenchmark

Measured before patch 0002. `scripts/bench_moe_blockm.py`, one GPU, Ergo's per-rank shapes, ms per MoE layer. "Per-route" is patch 0001's path, including the copy that expands the input to one row per route. "bmN" is per-route with CK-Tile `block_m` forced to N, excluding the copy.

| Tokens (routes) | Native top-k=8 | Per-route | Overhead | bm16 | bm32 | bm64 |
|---|---|---|---|---|---|---|
| 1 (8) | 0.110 | 0.122 | 1.11x | 0.116 | 0.116 | 0.118 |
| 64 (512) | 0.213 | 0.228 | 1.07x | 0.210 | 0.229 | 0.287 |
| 448 (3,584) | 0.326 | 0.355 | 1.09x | 0.300 | 0.273 | 0.335 |
| 1,024 (8,192) | 0.577 | 0.530 | 0.92x | 0.497 | 0.392 | 0.368 |
| 4,096 (32,768) | 1.105 | 1.402 | 1.27x | 1.560 | 1.090 | 0.956 |
| 8,192 (65,536) | 1.861 | 2.608 | 1.40x | 2.951 | 1.984 | 1.657 |

- During decode (448 tokens is c=64 with k=6), the per-route overhead is within ~10% and AITER's `block_m` heuristic is at or near the best, so tuning has little left to give.
- At prefill sizes, the expanded input copy made the MoE 1.3–1.4x slower than AITER's native call. Patch 0002 removes it.
- `block_m=128` isn't supported by the CK-Tile dispatcher. AITER's tuned-config CSV can't select the CK-Tile ReLU² stage 1, and FlyDSL has no ReLU² MoE kernel, so `block_m` is the only tuning knob.

### Third round: ideas from the vLLM and SGLang Ergo blogs

The [vLLM](https://vllm.ai/blog/2026-12-01-amazon-ergo) and [SGLang](https://www.lmsys.org/blog/2026-12-01-amazon-ergo) launch posts list the optimizations behind their B300/GB300 numbers. Neither mentions AMD. Each one tested here, TP8+EP8, InstructCoder, `MAX_SEQS=256`, total output tok/s at 1 / 8 / 64 / 256 concurrent requests:

| Change | Result | Verdict |
|---|---|---|
| Baseline: `ROCM_AITER_FA`, DSpark k=6 (patches 0001+0002) | 243 / 974 / 3,722 / 7,066 | — |
| DSpark adaptive verification (`"enable_adaptive_verification": true`) | Fails on `ROCM_AITER_FA`: its decode graphs can't replay varying per-request query lengths | needs another backend |
| `ROCM_AITER_UNIFIED_ATTN`, k=6 | 241 / 992 / **4,061** / 7,091 | +9% at 64 |
| `ROCM_AITER_UNIFIED_ATTN`, k=8 + adaptive verification | 225 / 1,026 / 4,173 / **7,835** | **+10.5% at 256**, −7% single-user |
| k by batch size (`num_speculative_tokens_per_batch_size` 8/6/4) | 245 / 1,018 / 3,739 / 7,088 | matches the best fixed k |
| Adaptive verification + k by batch size | 231 / 1,002 / 3,950 / 7,249 | worse: both trim verification |
| `--enable-batch-sharded-sampling` | 235 / 978 / 3,736 / 7,012 | no change |
| FP8 KV for the DSpark draft (spec-config override for its skip list) | acceptance length 1.09, 67 tok/s single-user | broken: the draft's KV doesn't survive FP8 at scale 1.0 |
| Sequence-parallel MoE on TP8 (`--all2all-backend allgather_reducescatter` or `mori`) | same as baseline | no-op: vLLM enables it only with TP > 1 **and** DP > 1 |
| Sequence-parallel MoE on TP4 × DP2 × EP8, all-gather/reduce-scatter | 170 / 932 / — / 3,707 at 64 | 12–24% slower than TP8+EP8 |
| Same with MoRI | engines hang at warmup | — |
| **MXFP8 activations for mid-size MoE calls (`patches/0003`)** | on top of unified + adaptive: 227 / 1,094 / **4,493** / 7,934 | **+6.5% at 64**, 8K TTFT −3..−14% |

Long context with DSpark (16K-token random prompts, 256 output tokens): `ROCM_AITER_UNIFIED_ATTN` + adaptive gives 6.5 ms TPOT at c=1 and 21.6 ms at c=8, vs 7.0 and 24.2 ms on `ROCM_AITER_FA`. So the unified backend is the better default at long context too.


### MXFP8 activations (`patches/0003`)

Ergo's experts were trained on MXFP8 activations (`qat_activation_key=kMxfp8Dynamic`); the earlier patches ran them on bf16. AITER's a8w4 path quantizes both stages' inputs to MXFP8 with a fused quant + sort, and the CK-Tile ReLU² kernels exist for FP8 activations on gfx950, so the split path can call them directly. `scripts/test_moe_w4a8.py`, one GPU:

| Tokens | vs MXFP8-activation reference | bf16-activation path ms | MXFP8 path ms | Speedup |
|---|---|---|---|---|
| 1 | 0.20% | 0.097 | 0.136 | 0.72x |
| 64 | 0.17% | 0.218 | 0.209 | 1.04x |
| 448 | 0.18% | 0.331 | 0.288 | 1.15x |
| 1,024 | 0.17% | 0.419 | 0.362 | 1.16x |
| 4,096 | 0.17% | 0.948 | 0.933 | 1.02x |

- The MXFP8 path reproduces the MXFP8-activation reference as closely as the bf16 path reproduces its own (0.17%); the two differ from each other by ~4%, the MXFP8 rounding.
- **AITER bug:** the FP8-activation kernels return garbage at `block_m=64` (100% error at 448–1,024 tokens, NaN from 2,048). An end-to-end run with it went degenerate. The patch uses `block_m=32` only, and `W4A8_BM=64 scripts/test_moe_w4a8.py` reproduces the bug. See `docs/aiter_requests.md`.
- The patch uses MXFP8 only for calls of 512 to 16K routes, and only when the model declares MXFP8 activations: below that the quantization costs more than it saves, above it bf16 at `block_m=64` catches up.
- End to end it's +6.5% at 64 concurrent and up to −14% 8K-input TTFT, with GSM8K 96.9% (97.0% on bf16 activations).

### Per-route bookkeeping in one launch (`patches/0004`)

Profile at c=1 (`scripts/prof_run.sh`, rank 0, 2 s of steady decode, summaries in `results/profiles/`). The GPU is idle under 2.1% of the time, so unlike SGLang's strict-thinking grammar mask (20% idle), there's no host-side gap. But about 11 points of kernel time were tiny PyTorch ops around the per-route rows, eight launches per MoE layer: building the route-major index map, marking routes outside the EP mask, unit route weights. Patch 0004 builds the map in one Triton kernel (identical output, `scripts/test_route_map.py`) and keeps the unit weights in a grow-only buffer.

| Kernel time at c=1 | Patches 0001–0003 | + 0004 |
|---|---|---|
| MoE | 38.5% | 44.4% |
| GEMM | 18.8% | 21.4% |
| Norm / elementwise | **24.3%** | **11.8%** |
| Communication | 8.8% | 9.9% |
| Attention | 4.3% | 4.9% |
| Sampling | 0.6% | 0.7% |
| GPU idle | 1.6% | 2.1% |
| Kernels per 2 s window | 203K | 171K |

End to end, same session (recommended config, InstructCoder tok/s, `scripts/ab_images.sh`):

| Concurrency | 0001–0003 | 0001–0004 | Change |
|---|---|---|---|
| 1 | 224 | **240** | +7% |
| 8 | 1,114 | **1,208** | +8% |
| 64 | 4,381 | **4,680** | +7% |
| 256 | 7,900 | **8,133** | +3% |
| GSM8K | 97.2% | 97.0% | same |
| 8K-input TTFT c=1 / 4 / 16 | 443 / 718 / 3,068 ms | 450 / 532 / 3,135 ms | about the same |

### DP8 + EP8 with the final config

`LAYOUT=dep8 MAX_SEQS=64` with the recommended flags, vs the second round's DP8 run (`ROCM_AITER_FA`, fixed k=4), total output tok/s:

| Concurrency | Final flags (k=8, adaptive) | `ROCM_AITER_FA`, k=4 |
|---|---|---|
| 1 | **127** | 111 |
| 64 | **3,286** | 2,683 |
| 256 | 6,299 | 6,311 |
| 512 | 8,884 | **10,087** |

At 512, adaptive verification trims the acceptance length to 2.3, against 3.5 for fixed k=4, so peak-throughput DP8 serving should keep fixed k=4. TP8+EP8 with the final config (8,133 tok/s at 256) stays ahead of DP8 up to 256 concurrent requests.

### FlyDSL MoE kernels from amd-kernels (`patches/0005`)

AITER can't fuse Ergo's per-expert output norm or run a comm-fused ReLU² MoE (`docs/aiter_requests.md`), so these are FlyDSL kernels in a branch of [Inferact/amd-kernels](https://github.com/Inferact/amd-kernels), [andyluo7/amd-kernels@pr-ergo-fused-ep](https://github.com/andyluo7/amd-kernels/tree/pr-ergo-fused-ep) (upstream PRs [#30](https://github.com/Inferact/amd-kernels/pull/30) and [#31](https://github.com/Inferact/amd-kernels/pull/31)), installed by the Dockerfile at a pinned commit:

- `moe/mxfp4_relu2_norm_h8192_i4096_e32_top8`: one rank's ReLU² MXFP4 experts with each expert's output RMSNorm and the route weights in the combine. GEMM1, GEMM2 and the combine run in one launch after the sort, on vLLM's AITER-shuffled weights with MXFP8 activations. It replaces the split AITER stages, the route map and the Triton finalize for calls up to 1,024 tokens, 13–55% faster from 1 to 1,024 tokens (uniform routing). Used automatically when amd-kernels is installed.
- `moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8`: DP + EP in one launch per layer. Each rank dispatches its tokens to the expert owners over xGMI, computes the experts, and returns unreduced route rows with square-sum partials per column tile. The token's own rank then applies the per-expert norm and the route weights. That's 1.16–2.76x over all-gather + experts + reduce-scatter at 1 to 1,024 tokens per rank, with the tile table swept for these shapes at DP8 decode token counts. Opt in with `VLLM_ROCM_ERGO_FUSED_EP=1` on DP = EP (2, 4 or 8 ranks). It runs on steps where every rank has at most 1,024 tokens, which covers decode. Larger prefill steps keep the all-gather path, where AITER's large-batch kernels are faster than 1,024-token fused chunks.

Both match a torch reference (cosine >= 0.99999) and are bitwise repeatable.

**TP8+EP8**, recommended flags, same node and session (`results/final-v6-*` vs `final-v4b-*`), total output tok/s:

| Concurrency | patches 0001–0005 | 0001–0004 | Gain |
|---|---|---|---|
| 1 | **280** | 248 | +13% |
| 8 | **1,274** | 1,175 | +8% |
| 64 | **5,270** | 4,744 | +11% |
| 256 | **8,665** | 8,111 | +7% |
| GSM8K | 97.5% | 97.2% | same |
| 8K-input TTFT c=1 / 4 / 16 | 444 / 617 / 3,140 ms | 446 / 596 / 3,096 ms | same |

**DP8+EP8**, `LAYOUT=dep8 MAX_SEQS=64`, with and without the fused EP layer, total output tok/s (acceptance length). `FUSED_EP=1` is the final kernels (`results/dep8-v9-fused-ic` at 1 / 8 / 64, `dep8-v8-fused-*` at 256 / 512, GSM8K and TTFT: the two builds differ only in the 9–48-token tile tier); `FUSED_EP=0` is `results/dep8-v6-staged-*`:

| Concurrency | `FUSED_EP=1` | `FUSED_EP=0` | Gain | TP8+EP8 (above) |
|---|---|---|---|---|
| 1 | 186 (4.05) | 141 (3.79) | +32% | **280** |
| 64 | **5,627** (4.20) | 4,064 (4.20) | +38% | 5,270 |
| 256 | **12,432** (3.88) | 7,266 (2.93) | +71% | 8,665 |
| 512 | **17,459** (3.55) | 9,456 (2.27) | +85% | — |
| GSM8K | 97.6% | 97.3% | same | 97.5% |
| 8K-input TTFT c=1 / 4 / 16 | 756 / 1,686 / 3,860 ms | 806 / 1,740 / 4,139 ms | same or better | 444 / 617 / 3,140 ms |

- With the cheaper MoE step, adaptive verification keeps more draft tokens at high concurrency (acceptance length 3.5 vs 2.3 at 512), which adds to the gain.
- Retuning the fused layer's tile table for Ergo's shapes (it started from DeepSeek-V4's) added 5–7% at 64–512 concurrent requests (`results/dep8-v7-fused-*` before: 5,391 / 11,849 / 16,320).
- A first version ran prefill steps through the fused kernel in 1,024-token chunks too. TTFT got worse (1,176 / 3,040 / 6,565 ms, `results/dep8-v6-fused-*`), so prefill now stays on the all-gather path.
- DP8+EP8 with the fused layer is now the throughput config from 64 concurrent requests. TP8+EP8 keeps the lower single-user latency (3.5 ms vs 5.2 ms per output token) and TTFT.

### Fourth round: frontend, profiles, kernels and GEMM tuning (`patches/0006`)

Fresh profiles of the patch-0005 configs set the targets. TP8+EP8 decode at 1 and 64 concurrent requests: the
single-rank MoE kernel 31–36 % of GPU time, the skinny attention / shared-expert GEMMs 23–25 %, three custom
all-reduces per layer 10 %, the Triton sublayer boundary 6 %, GPU idle 2.5 %. DP8+EP8 at 256: dense bf16 GEMMs 47 %
(each rank runs the full projections at about 300 rows) and the fused EP layer 37 %. AITER reported 6 dense GEMM shapes
untuned at startup. What came of each:

| Change | Result |
|---|---|
| **Rust frontend** (`RUST_FRONTEND=1`; `vllm-rs` built from PR #71117, which the nightly's binary lacks) | TP8+EP8 +0–5 % throughput, TTFT 4x lower at 256 concurrent (365 vs 1,466 ms); DP8+EP8 +3–5 % from 256, TTFT 2.4x lower at 256. GSM8K 96.8–97.0 % (greedy outputs differ slightly from the Python frontend's) |
| **Tuned AITER GEMM rows** for the TP8 projections (79 rows, `configs/`) | TP8+EP8 decode step at 1 concurrent 4 % faster; other concurrencies unchanged |
| **Fused all-reduce + boundary** (amd-kernels `norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8`, `VLLM_ROCM_ERGO_FUSED_AR_NORM=1`) on the post-FFN boundary, up to 144 rows | Kernel 1.06–1.48x over the two custom all-reduces + Triton boundary; TP8+EP8 decode step 3 % faster at 1 concurrent, ~1 % elsewhere. The post-attention boundary (one input) only matches the stock pair, so it keeps the stock path |
| Expert offset (the single-rank kernel takes the router's global ids) | One launch less per layer; within noise end to end |
| FP8 return in the fused EP layer (`FUSED_EP_FP8=1`) | Kernel 2–6 % faster from 128 tokens per rank, slower below 64; left opt-in |
| Fixed k=4 on DP8+EP8 with the fused layer | Slower than adaptive k=8 at 64 / 256 / 512 (5,010 / 11,849 / 17,203 vs 5,627 / 12,432 / 17,459) |
| Single-rank tile table at the DP8 decode token counts | Already the fastest at 9–1,024 tokens |

Final configs (Rust frontend, tuned rows, fused post-FFN boundary on TP8+EP8; `results/tep8-v13-*`, `dep8-v13-*`),
total output tok/s, vs the end of the previous round (`final-v6-*`, `dep8-v9-fused-ic` / `dep8-v8-fused-ic`):

| Concurrency | TP8+EP8 | before | DP8+EP8 (fused EP) | before |
|---|---|---|---|---|
| 1 | **321** | 280 | 186 | 186 |
| 8 | **1,353** | 1,274 | — | — |
| 64 | **5,372** | 5,270 | 5,464 | 5,627 |
| 256 | 9,007 | 8,665 | **12,867** | 12,432 |
| 512 | — | — | **17,784** | 17,459 |
| GSM8K | 97.5 % | 97.5 % | 97.2 % | 97.6 % |
| 8K-input TTFT c=1 / 4 / 16 | 409 / 592 / 3,041 ms | 444 / 617 / 3,140 ms | 658 / 1,480 / 3,609 ms | 756 / 1,686 / 3,860 ms |

Long context (random prompts, 512 output tokens, `results/long-*`): TP8+EP8 142 tok/s for one 32K-token request
(5.5 ms TPOT, 810 ms TTFT) and 413 at 8; DP8+EP8 87 and 198.

Not done: tuning the DP8 projections (10240 x 8192, 8192 x 8192): AITER's tuner spends about 5 min per shape and GPU
on FlyDSL candidates, and without them (asm, skinny, hipBLASLt only) its picks are slower than the default Triton
kernel the DP8 profile shows. The single-rank MoE kernel above 1,024 tokens (prefill) needs a multi-workgroup sort;
fused EP for prefill awaits the prefill-size fused EP of Inferact/amd-kernels#29.

### Fifth round: SemiAnalysis AgentX (`patches/0007`–`0011`, `patches/amd-kernels/`)

See [`agentx/`](agentx/README.md).
- `0007`: removes the Triton compiles that hit while serving.
- `0008`: runs the DSpark draft's non-causal attention split-K (540 → 40 µs per layer at 128K context).
- `0009`: speeds up the router.
- `0010`: sends long prefill chunks through AITER's FP8 flash attention.
- `0011` with `amd-kernels/0002`: runs prefill-size MoE calls through the single-rank FlyDSL kernel.
- `amd-kernels/0001`: 64 local experts, for TP4 + EP4. That layout was measured and loses on KV capacity.
- Flags: INT4 QuickReduce for prefill-size all-reduces, optional EPLB.

AgentX output tok/s at 1 / 8 / 16 / 32 / 64 concurrent sessions: 153 / 367 / 545 / 1,040 / 1,411. At c=8 that is up from 289 in round 4, and per-user interactivity from 221 to 291 tok/s.

### Sixth round: against SGLang on B200 (`patches/0012`–`0014`)

See [`agentx/`](agentx/README.md#against-sglang-on-8x-b200-december-2026): every measured SGLang B200 AgentX point is beaten on both axes (throughput per GPU and P90 interactivity) by a measured MI350X point.
- `0012`–`0013`: an MoE-layer FlyDSL monokernel (`--monokernel`, 1–16 rows); correct, not yet faster than the stock path. `0012` also runs the shared expert on a second stream.
- `0014`: in-place relu2 on that stream; `--prefill-schedule-min-decodes` and `--prefill-schedule-free-tokens` for the prefill throttle.
- `configs/`: bf16 GEMM rows for the decode projections at M 16–32.

### Seventh round: TP4 + EP4 servers (`patches/0015`, `amd-kernels/0003`)

See [`agentx/`](agentx/README.md#tp4--ep4-servers-december-2026-round-7): one TP4 + EP4 server on 4 GPUs (the layout of MarloweAI's SGLang Ergo setup on MI355X, reviewed in [`dev/marlowe_review.md`](dev/marlowe_review.md)) beats SGLang B200's c16-c32 points by 3-13 % in throughput per GPU at higher interactivity.
- `amd-kernels/0003`: the fused all-reduce + sublayer boundary on four ranks as well as eight.
- `0015`: Ergo takes that boundary at TP4 (and with it the shared-expert stream).
- The whole series is also rebased on vLLM main as split branches (`dev/README.md`); no upstream PRs opened yet.

### Seam-B: O projection + all-reduce + post-attention norms in one launch (`patches/0016`, `amd-kernels/0004`)

- `amd-kernels/0004`: `norm.oproj_allreduce_ergo_residual_rmsnorm_h8192_k1024_ranks8`, one persistent FlyDSL launch
  per MoE layer (TP8, 1..256 rows) from the attention core to the post-attention boundary's outputs: the O projection,
  the all-reduce by posted writes, the post-attention RMSNorm, residual mix and ffn_norm. Real layer, MI350X: 33.5 vs
  38.4 µs at 216 rows, faster from 27 rows. Test: `tests/norm/<name>/test_seam.py` on 8 GPUs.
- `0016`: `--kernel-config '{"amd_kernels":{"ergo_seam_b":true}}'` runs it on FULL-graph decode steps of 27..256
  rows the monokernel does not serve. c32 recipe: 36.4 vs 42.8 µs a layer in serving; AgentX c32 3600 s 28,972 vs
  28,740 tok/s/GPU (+0.8 %), full-response p90 137.6 vs 131.4 tok/s (+4.7 %); GSM8K 400q 97.5-98.25 % over three
  runs (baseline 98.0-98.25 %). Development code, benches and the hook used before the patch: [`seam/`](seam/README.md).

### Eighth round: main-branch gap, upstream preparation, prefix cache, monokernel v2 and DBO (December 2026)

- **Main-branch AgentX gap.** On vLLM main the stack decodes at the same kernel speed but AgentX P90 interactivity
  was 6-12 % lower. Compiling the backbone on ROCm (`support_torch_compile(enable_if=is_rocm)`: piecewise graphs
  for mixed prefill-decode steps, which ran eager) recovers about half of the TP4 gap. A TP8 gap of about 7 %
  remains: decode kernels are equal, server steps run about 5 % longer; AITER 0.1.30 vs 0.1.29 and main's own
  changes are the suspects (an old-AITER swap into the main image fails on an undefined symbol).
- **Prefix cache.** The server hits 0.904 of the 0.911 its block hashes allow; the 0.967 "theory" counted
  aiperf trace hash ids, which do not map to vLLM's blocks (`dev/scripts/hit_analysis.py`).
- **amd_kernels routes.** amd-kernels' Ergo kernels now have op entries (`moe/relu2_norm_experts_common`,
  `norm/ergo_boundary_common`, with entry tests), and vLLM's Ergo calls them through `kernel_config.amd_kernels`
  routes (`relu2_norm_experts`, `fused_ep`, `allreduce_boundary`) instead of `VLLM_ROCM_ERGO_*` switches; the
  shared-expert stream follows the fused boundary. GSM8K: TP4 98.50 %, TP8 97.75 %, DP8 98.00 %; throughput equal
  to the switch version with acceptance fixed at 3.96 (routes vs switches, output tok/s: TP4 c1 / c8 / c16
- `amd-kernels/0005` + `0017` (`ergo_seam_b_routing`, on by default with `ergo_seam_b`): the same launch also routes
  the MoE (sigmoid + bias top-8, MXFP8 rows of x) in place of the separate `moe_router` launch. The gate GEMM does
  not wait for x: `x @ G.T = r2 * (r1 * sum_r a_r @ M_r.T + sum_r residual_r @ Gp_r.T)` with precomputed
  `M_r = (G * (wa * ffn_norm)) @ wo_r`, `Gp_r = G * (rc * ffn_norm)` (1 MiB a layer), so each rank's partials are
  computed at the launch's start and only the two norms' rsqrt join at the end. Kernel, 216 rows: 39.5 vs 44.1 µs for
  seam + router launch. c32 decode trace: 46.9 -> 42.6 µs a layer, 0.27 ms a decode step. Top-8 ids differ from the
  separate router only on near-tie rows (2-4 % of rows, as many as it differs from fp32 on). c32 1k/1k throughput
  is inside the run-to-run noise (3,940 / 4,034 vs 3,956 / 4,042 tok/s); AgentX and GSM8K are not run yet.
  282 / 1,163 / 1,639 vs 282 / 1,159 / 1,647, two rounds each; TP8 350 / 1,662 / 2,482 vs 351 / 1,661 / 2,467;
  DP8 c8 / c32 918 / 2,300 vs 918 / 2,335, two rounds each: 1.5 % at c32, inside the 2,286-2,349 spread of the runs).
- **DBO all-reduce overlap with EP on one DP rank** (`ergo/dbo-tp-ep`, one condition in `ParallelConfig`): with one
  DP rank, EP shards the experts over the TP group without all-to-all, so `all-reduce-overlap` applies. TP8,
  prefill split at 2,048 tokens: TTFT 16K 523 -> 501 ms, 64K 1,790 -> 1,494 ms; 24K-prompt c8 487 -> 549 tok/s
  (acceptance fixed); GSM8K 97.75 -> 98.00 %. TP4 + EP4: 16K 710 -> 722 ms (no gain), 64K 2,576 -> 2,195 ms,
  c8 338 -> 383 tok/s; GSM8K 98.25 -> 97.75 % (within noise). Posted on vllm#72854, which adds a broader schedule.
- **Monokernel v2.** Sentinel all-reduce words (no tags) are neutral. Splitting the experts' gate GEMM by output
  columns was slower (+9 us a layer at 16 rows) and is dropped (`dev/monokernel/rejected_column_owned_ug.patch`).
  The launch now also runs the next layer's attention front (wqkv GEMV, q / k RMSNorm, RoPE) on the CTAs the FFN
  boundary leaves idle: +7-10 us a launch, minus the stock qkv GEMM and norm-RoPE kernels. Served with the front:
  c1 369 vs 355 tok/s stock (+4 %), c2 601 vs 630, c4 / c8 equal; GSM8K 98.25 %. First point where the monokernel
  beats the stock path.
- **Upstream.** Checked against open PRs first: split-K for draft blocks duplicates vllm#61760, the AITER warm-up
  overlaps vllm#49170, the ROCm MoE stack is being upstreamed by vllm#71245 / #71955 / #71956 / #71957 (from
  amd-kernels #30 / #31), and DBO overlaps vllm#72854. Plan, bodies and commands: `dev/upstream/`.

### Tenth round: precision-compliant points (`dev/round10/`)

- Compliant recipe (no INT4 QuickReduce, BF16 draft KV, golden AL 3.96 at K = 6) and its AgentX points: TP8 c1
  2,832 @ 308.8, c8 6,027 @ 227.4, c16 8,514 @ 139.9, c32 16,918 @ 80.5, c64 23,579 @ 33.3; TP4 c8 9,870 @ 149.6,
  c10 13,207 @ 125.4, c14 14,060 @ 98.5 (tok/s/GPU @ P90 tok/s/user).
- Main's interactivity gap is the prefill throttle: psi 128 recovers most of it. Monokernel v2 up to 16 rows:
  +14.4 % P90 interactivity at c4. DP8 + EP8 with session-affine routing: not viable (prefill).

### Ninth round: AgentX follow-ups (`dev/round9/`)

- DBO (all-reduce overlap with EP on one DP rank, vllm#73156): TP8 AgentX +4-6 % P90 interactivity, TTFT p90 -13-15 %;
  no gain at TP4.
- Monokernel v2 (steps <= 8 rows, next layer's attention front, k / v written into the paged cache): AgentX c4
  +3.0 % / +0.8 %, c8 +1.1 % / +2.1 % (throughput / P90 interactivity); random-prompt c1 +7.4 %.
- Main-branch gap: not AITER (0.1.29 on main is as slow), not the decode step, not step sizes (identical per-step
  token distributions). The engine runs 2 % fewer steps a second on main (a different INT4 QuickReduce kernel; main
  also ignores our renamed QuickReduce size threshold); the remaining ~3 points of P90 interactivity are in per-request
  token delivery (scheduler share, streaming), not GPU work.
- DP8 + EP8 with fused EP: not viable for AgentX (prefix hit 0.06 across 8 DP ranks without session-affine routing).
- EPLB (dynamic, 32 redundant experts): no gain at TP8.
- The recipe no longer uses INT4 QuickReduce (official results need native BF16 reductions): -1.6 to -2.9 % throughput
  at TP8, -2.4 % / -10.7 % P90 interactivity at TP4 c12, no change at TP4 c8.

## Results

8x MI350X (288 GB each), `vllm 0.34.1rc1.dev438+g217c2e30e.rocm101`, `amd-aiter 0.1.29.post1`, `torch 2.13.0+rocm10.1.0`. All runs use `--max-model-len 65536 --max-num-batched-tokens 8192 --enable-prefix-caching --async-scheduling` and 4x concurrency prompts (min 8, or 16 for InstructCoder). The tables in Findings above are the second and third rounds.

### First round: TP8 + EP8 vs DP8 + EP8 (AITER experts)

Default attention backend (`ROCM_ATTN`), bf16 KV cache, no speculative decoding. Random dataset, 1024 in / 1024 out, `--ignore-eos`.

| Concurrency | TP8+EP8 tok/s (per GPU) | TP8+EP8 TTFT / TPOT | DP8+EP8 tok/s (per GPU) | DP8+EP8 TTFT / TPOT |
|---|---|---|---|---|
| 1 | 63 (8) | 119 ms / 13.1 ms | 38 (5) | 420 ms / 17.8 ms |
| 8 | 393 (49) | 325 ms / 17.4 ms | 242 (30) | 554 ms / 26.8 ms |
| 32 | 1,241 (155) | 488 ms / 19.6 ms | 795 (99) | 1.5 s / 30.6 ms |
| 64 | 2,019 (252) | 628 ms / 23.4 ms | 1,500 (187) | 2.2 s / 31.8 ms |
| 128 | — | — | 2,572 (322) | 3.6 s / 38.8 ms |
| 256 | — | — | 4,076 (510) | 5.5 s / 48.0 ms |

- TP8+EP8 ran with `--max-num-seqs 64`, so it has no points above 64 concurrent requests. DP8+EP8's 64 is per rank (512 total).
- DP8+EP8 uses the naive all-gather / reduce-scatter dispatch (`MoEPrepareAndFinalizeNaiveDPEPModular`). Its decode attention falls back from ROCm's custom paged-attention kernel to Triton.
- KV cache capacity: 14.2M tokens on TP8+EP8; 1.11M per rank (8.9M total) on DP8+EP8, which replicates the attention weights.
- MoE emulation baseline (TP8+EP8, `MOE_BACKEND=emulation`): 400 tokens in 46.1 s, about 110 ms per token. The AITER path decodes 400 tokens in 4.8 s including prefill.

### Accuracy

| Eval | Config | Result |
|---|---|---|
| GSM8K, 1319, 0-shot chat, greedy | TP8+EP8, AITER MoE, `ROCM_ATTN`, bf16 KV | **1277/1319 = 96.8%**, 0 truncated, 374 completion tokens on average |
| GSM8K | + `TRITON_ATTN`, FP8 KV | **1281/1319 = 97.1%**, 0 truncated |
| GSM8K | `ROCM_AITER_FA`, FP8 KV, DSpark k=8 (draft `ROCM_ATTN`) | **1279/1319 = 97.0%**, 0 truncated |
| GSM8K | Second-round recommendation: `ROCM_AITER_FA`, FP8 KV, DSpark k=6 (draft `TRITON_ATTN`) | **1281/1319 = 97.1%**, 0 truncated |
| GSM8K | Same flags on DP8+EP8, DSpark k=4 | **1287/1319 = 97.6%**, 0 truncated |
| GSM8K | `ROCM_AITER_UNIFIED_ATTN`, DSpark k=8 adaptive, patches 0001–0002 | **1280/1319 = 97.0%**, 0 truncated |
| GSM8K | + MXFP8 activations (0003) | **1278/1319 = 96.9%**, 1282/1319 = 97.2% in a rerun |
| GSM8K | + one-launch bookkeeping (0004) | **1280/1319 = 97.0%**, 0 truncated |
| GSM8K | **Recommended: + amd-kernels MoE (0005), TP8+EP8** | **1286/1319 = 97.5%**, 0 truncated |
| GSM8K | **0005 on DP8+EP8 with the fused EP layer** | **1287/1319 = 97.6%**, 0 truncated |
| GSM8K | **Round 4: TP8+EP8, Rust frontend, tuned GEMMs, fused post-FFN boundary** | **1286/1319 = 97.5%**, 0 truncated |
| GSM8K | **Round 4: DP8+EP8 fused EP, Rust frontend** | **1282/1319 = 97.2%**, 0 truncated |
| Chat + reasoning parser, tool call (`ergo` parsers), code generation | Every config above, all attention backends, and DP8+EP8 | correct |

Per-question GSM8K output is in `results/gsm8k_*.jsonl`. The misses checked are ordinary arithmetic or reasoning slips, not malformed output.

## Differences from the B300 recipe, and what's not done

- **MoE activations:** MXFP8, as in the reference, in the amd-kernels kernels (up to 1,024 tokens per call, patch 0005) and for the AITER path's calls of 512 to 16K routes (patch 0003); the AITER path stays bf16 below and above that range. The startup log still lists the experts as `[w=mxfp4, a=none]` because the switch happens inside the experts kernel.
- **Fused communication MoE from amd-kernels, not AITER.** The B300 stacks run DeepGEMM MegaMoE (dispatch, ReLU² experts, per-expert norm and combine in one kernel). AITER has no ReLU² variant of its comm-fused MoE, so DP8+EP8 uses the FlyDSL fused EP layer from amd-kernels (patch 0005, opt-in) on decode steps; prefill steps keep the all-gather path.
- **Attention backend is `ROCM_AITER_UNIFIED_ATTN`** for the target and `TRITON_ATTN` for the DSpark draft. The recipe uses FlashInfer/TRT-LLM attention and `FLASH_ATTN` for the draft.
- **Draft KV stays bf16.** The draft's five layers use a sliding window, so `--kv-cache-dtype-skip-layers sliding_window` keeps them bf16. Quantizing them too (`docs/experiment_fp8_draft_kv.diff`) collapsed acceptance to 1.09.
- **No `--draft-kv-pool` or balanced decode.** These aren't in this build. `--enable-batch-sharded-sampling` is, but measured no gain here.
- **Rust frontend built from the PR.** The ROCm nightly ships `vllm/vllm-rs` without PR #71117's Rust parts (no Ergo renderer, tokenizer or `ergo` parsers: `VLLM_USE_RUST_FRONTEND=1` stops at startup with `invalid OpenAI frontend configuration`), so the image builds it from the PR's sources. Greedy GSM8K outputs differ slightly from the Python frontend's (96.8–97.5 % across runs).
- **Not tested yet:** `Ergo-mxfp8` / `Ergo-bf16` checkpoints, MI355X (the tile tables and GEMM rows are tuned on MI350X), multi-node, agentic multi-turn benchmarks (SemiAnalysis AgentX) with prefix caching.

## Versions

| Component | Version |
|---|---|
| Base image | `vllm/vllm-openai-rocm:nightly-217c2e30eac02c272966b9606c5f3368fd4d08a2` |
| vLLM PR | [#71117](https://github.com/vllm-project/vllm/pull/71117) at `e21ff01bf2d822c6a9d176f733b168febc5549f3` |
| AITER | `amd-aiter 0.1.29.post1` (in the base image) |
| amd-kernels | [andyluo7/amd-kernels](https://github.com/andyluo7/amd-kernels/tree/ergo-round4) at `a42ab35d6e09a23a851aed097d21d982e81b7380` (Inferact/amd-kernels#30, #31 plus the round-4 kernels) |
| Rust frontend | `vllm-rs` built from the PR's `rust/` at the PR commit above (toolchain from its `rust-toolchain.toml`) |
| Model | `Amazon-FMR/Ergo` at `5700ec7df58ec686f71aff5705e640c03aa530f9` |
