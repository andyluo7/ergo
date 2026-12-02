# Amazon-FMR/Ergo on AMD Instinct with vLLM (ROCm)

Day-0 bring-up of [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) (1.1T-total / 55B-active MoE, MXFP4 experts) on 8x AMD Instinct MI350X with vLLM, using the [B300 vLLM recipe](https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=b300&frontend=rust) as the reference.

**Status:** Ergo serves correctly on a single 8x MI350X node with both TP8+EP8 and DP8+EP8, with the MoE on AITER's native MXFP4 kernels. The recommended config (TP8+EP8, AITER attention, FP8 KV, DSpark) reaches **~245 tok/s for a single user**, **3.7K tok/s at 64 concurrent requests** and **7.1K tok/s at 256** on InstructCoder, with **97.2% on GSM8K**. At 1 and 64 concurrent requests that's 3.3x and 2.0x the first working config.

## What's here

| Path | Contents |
|---|---|
| `patches/0001-...patch`, `patches/0002-...patch` | vLLM patches on top of [vllm-project/vllm#71117](https://github.com/vllm-project/vllm/pull/71117): run Ergo's experts on AITER; then do it without expanding the input |
| `docker/build.sh`, `docker/Dockerfile` | Builds the image from public sources: ROCm nightly + PR #71117 + the patch |
| `scripts/serve_recommended.sh` | Launch the recommended config (TP8+EP8, `ROCM_AITER_FA`, FP8 KV, DSpark) |
| `scripts/serve_tep8.sh`, `scripts/serve_dep8.sh` | Launch plain TP8+EP8 or DP8+EP8 |
| `scripts/wait_ready.sh`, `scripts/smoke.sh` | Wait for the server; chat/reasoning, tool-call, code, and decode-timing checks |
| `scripts/bench.sh`, `scripts/summarize.py` | `vllm bench serve` sweep (random tokens, or InstructCoder for speculative decoding) and a one-line-per-point summary |
| `scripts/run_config.sh`, `scripts/attn_sweep.sh`, `scripts/k_sweep.sh` | The experiment drivers behind the results: launch + smoke + InstructCoder + GSM8K; attention backend comparison; DSpark draft-length sweep |
| `scripts/gsm8k_eval.py`, `scripts/score_gsm8k.py` | GSM8K (1319, 0-shot, greedy) eval and scorer |
| `scripts/test_aiter_relu2.py`, `scripts/test_moe_split.py`, `scripts/bench_moe_blockm.py` | Standalone AITER kernel checks: against a dequantized bf16 reference; split vs expanding path; per-route overhead and `block_m` |
| `scripts/ab_images.sh` | Same config on several images: InstructCoder sweep, 8K-input prefill probe, GSM8K |
| `results/` | Raw `vllm bench serve` JSON and per-question GSM8K results |

## Quick start

```bash
# 1. Image: vllm/vllm-openai-rocm:nightly-217c2e30e... + PR #71117 + patches/ (Python-only overlay)
TAG=vllm-rocm-ergo:aiter docker/build.sh

# 2. Weights (626 GB + 6 GB draft, not gated)
hf download Amazon-FMR/Ergo --local-dir /data/Ergo
hf download Amazon-FMR/Ergo-dspark --local-dir /data/Ergo-dspark

# 3. Serve the recommended config, wait, check
MAX_SEQS=256 scripts/serve_recommended.sh   # K=6 draft tokens; K=8 for single users, K=4 above 64 concurrent
scripts/wait_ready.sh ergo-best
scripts/smoke.sh

# 4. Throughput (InstructCoder, real prompts) and GSM8K
NAME=ergo-best DATASET=instructcoder scripts/bench.sh rec-ic 1 8 32 64
python3 scripts/summarize.py /data/ergo-results/rec-ic
docker run --rm --network host -v $PWD:/w --entrypoint python3 vllm-rocm-ergo:aiter \
    /w/scripts/gsm8k_eval.py --out /w/gsm8k.jsonl
```

`scripts/run_config.sh` does steps 3–4 in one go (it first stops any running `ergo-*` container). The serve scripts take `DATA`, `MODEL`, `IMG`, `PORT`, `MAX_LEN`, `MAX_SEQS` and `MOE_BACKEND` from the environment, `serve_recommended.sh` also `K`, `ATTN`, `DRAFT` and `DRAFT_ATTN`; extra arguments go to `vllm serve`.

The recommended config, spelled out:

```bash
vllm serve /data/Ergo --served-model-name Amazon-FMR/Ergo \
  --tensor-parallel-size 8 --enable-expert-parallel --moe-backend aiter \
  --attention-backend ROCM_AITER_FA \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
  --speculative-config '{"method":"dspark","model":"/data/Ergo-dspark","num_speculative_tokens":6,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"TRITON_ATTN"}' \
  --max-model-len 65536 --max-num-seqs 256 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --async-scheduling \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo
# env: VLLM_ROCM_USE_AITER=1
```

Keep `--attention-backend ROCM_AITER_FA` and the draft's `"attention_backend":"TRITON_ATTN"`. Without them vLLM picks `ROCM_ATTN` for Ergo, which decodes about 4.5x slower at 16K context. The B300 recipe's FlashInfer / `FLASH_ATTN` choices are CUDA-only. To check, the startup log's `Backends selected` table should list the target's 64 attention layers as `FLASH_ATTN`, which is how `ROCM_AITER_FA` reports itself.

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

### The default attention backend is slow at long context: use `ROCM_AITER_FA`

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

### Draft length: 6 by default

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

## Results

8x MI350X (288 GB each), `vllm 0.34.1rc1.dev438+g217c2e30e.rocm101`, `amd-aiter 0.1.29.post1`, `torch 2.13.0+rocm10.1.0`. All runs use `--max-model-len 65536 --max-num-batched-tokens 8192 --enable-prefix-caching --async-scheduling` and 4x concurrency prompts (min 8, or 16 for InstructCoder). The tables in Findings above are the second round.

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
| GSM8K | Recommended: `ROCM_AITER_FA`, FP8 KV, DSpark k=6 (draft `TRITON_ATTN`) | **1281/1319 = 97.1%**, 0 truncated |
| GSM8K | Same flags on DP8+EP8, DSpark k=4 | **1287/1319 = 97.6%**, 0 truncated |
| Chat + reasoning parser, tool call (`ergo` parsers), code generation | Every config above, all attention backends, and DP8+EP8 | correct |

Per-question GSM8K output is in `results/gsm8k_*.jsonl`. The misses checked are ordinary arithmetic or reasoning slips, not malformed output.

## Differences from the B300 recipe, and what's not done

- **MoE activations are bf16.** The B300 reference rounds the MXFP4/MXFP8 experts' activations to MXFP8 (`qat_activation_key=kMxfp8Dynamic`). AITER's gate-only ReLU² kernel is only generated for bf16 activations, so the experts run `[w=mxfp4, a=none]`.
- **Attention backend is `ROCM_AITER_FA`** for the target and `TRITON_ATTN` for the DSpark draft. The recipe uses FlashInfer/TRT-LLM attention and `FLASH_ATTN` for the draft.
- **No `--draft-kv-pool`, batch-sharded sampling or balanced decode.** These aren't in this build.
- **Python frontend.** The recipe uses `VLLM_USE_RUST_FRONTEND=1`; the Rust parts of PR #71117 are not in this image.
- **Not tested yet:** `Ergo-mxfp8` / `Ergo-bf16` checkpoints, MI355X, multi-node.

## Versions

| Component | Version |
|---|---|
| Base image | `vllm/vllm-openai-rocm:nightly-217c2e30eac02c272966b9606c5f3368fd4d08a2` |
| vLLM PR | [#71117](https://github.com/vllm-project/vllm/pull/71117) at `e21ff01bf2d822c6a9d176f733b168febc5549f3` |
| AITER | `amd-aiter 0.1.29.post1` (in the base image) |
| Model | `Amazon-FMR/Ergo` at `5700ec7df58ec686f71aff5705e640c03aa530f9` |
