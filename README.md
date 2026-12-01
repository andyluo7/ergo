# Amazon-FMR/Ergo on AMD Instinct with vLLM (ROCm)

Day-0 bring-up of [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) (1.1T-total / 55B-active MoE, MXFP4 experts) on 8x AMD Instinct MI350X with vLLM, using the [B300 vLLM recipe](https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=b300&frontend=rust) as the reference.

**Status:** Ergo serves correctly on a single 8x MI350X node with both TP8+EP8 and DP8+EP8, with the MoE on AITER's native MXFP4 kernels. GSM8K accuracy is 96.8% on TP8+EP8. DSpark speculative decoding and FP8 KV cache are not yet tested.

## What's here

| Path | Contents |
|---|---|
| `patches/0001-...patch` | vLLM patch on top of [vllm-project/vllm#71117](https://github.com/vllm-project/vllm/pull/71117) that runs Ergo's experts on AITER |
| `docker/build.sh`, `docker/Dockerfile` | Builds the image from public sources: ROCm nightly + PR #71117 + the patch |
| `scripts/serve_tep8.sh`, `scripts/serve_dep8.sh` | Launch TP8+EP8 or DP8+EP8 |
| `scripts/wait_ready.sh`, `scripts/smoke.sh` | Wait for the server; chat/reasoning, tool-call, code, and decode-timing checks |
| `scripts/bench.sh` | `vllm bench serve` random-dataset sweep |
| `scripts/gsm8k_eval.py`, `scripts/score_gsm8k.py` | GSM8K (1319, 0-shot, greedy) eval and scorer |
| `scripts/test_aiter_relu2.py` | Standalone AITER kernel check against a dequantized bf16 reference |
| `results/` | Raw `vllm bench serve` JSON and per-question GSM8K results |

## Quick start

```bash
# 1. Image: vllm/vllm-openai-rocm:nightly-217c2e30e... + PR #71117 + patches/ (Python-only overlay)
TAG=vllm-rocm-ergo:aiter docker/build.sh

# 2. Weights (626 GB, not gated)
hf download Amazon-FMR/Ergo --local-dir /data/Ergo

# 3. Serve (TP8 attention + EP8 experts), wait, check
scripts/serve_tep8.sh            # or scripts/serve_dep8.sh
scripts/wait_ready.sh ergo-tep8
scripts/smoke.sh

# 4. Throughput sweep and GSM8K
NAME=ergo-tep8 scripts/bench.sh tep8-1k1k 1 8 32 64
docker run --rm --network host -v $PWD:/w --entrypoint python3 vllm-rocm-ergo:aiter \
    /w/scripts/gsm8k_eval.py --out /w/gsm8k.jsonl
```

Both serve scripts take `DATA`, `MODEL`, `IMG`, `PORT`, `MAX_LEN`, `MAX_SEQS` and `MOE_BACKEND` from the environment; extra arguments go to `vllm serve`.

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

## Results

8x MI350X (288 GB each), `vllm 0.34.1rc1.dev438+g217c2e30e.rocm101`, `amd-aiter 0.1.29.post1`, `torch 2.13.0+rocm10.1.0`. `--max-model-len 65536 --max-num-batched-tokens 8192 --enable-prefix-caching --async-scheduling`, bf16 KV cache, no speculative decoding. Random dataset, 1024 in / 1024 out, `--ignore-eos`, 4x concurrency prompts (min 8).

### TP8 + EP8 vs DP8 + EP8 (AITER experts)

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
| GSM8K, 1319, 0-shot chat, greedy | TP8+EP8, AITER | **1277/1319 = 96.8%**, 0 truncated, 374 completion tokens on average |
| Chat + reasoning parser, tool call (`ergo` parsers), code generation | TP8+EP8 and DP8+EP8, AITER | correct |

Per-question GSM8K output is in `results/gsm8k_tep8_aiter.jsonl`. The misses checked are ordinary arithmetic or reasoning slips, not malformed output.

## Differences from the B300 recipe, and what's not done

- **MoE activations are bf16.** The B300 reference rounds the MXFP4/MXFP8 experts' activations to MXFP8 (`qat_activation_key=kMxfp8Dynamic`). AITER's gate-only ReLU² kernel is only generated for bf16 activations, so the experts run `[w=mxfp4, a=none]`.
- **Attention backend is `ROCM_ATTN`** (the recipe uses FlashInfer/TRT-LLM attention).
- **Python frontend.** The recipe uses `VLLM_USE_RUST_FRONTEND=1`; the Rust parts of PR #71117 are not in this image.
- **Not tested yet:** DSpark speculative decoding (`Amazon-FMR/Ergo-dspark`; the recipe sets the draft's `attention_backend` to `FLASH_ATTN`), FP8 KV cache (`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window`), batch-sharded sampling, `Ergo-mxfp8` / `Ergo-bf16` checkpoints, MI355X, multi-node.
- **Not tuned:** AITER ran its default MoE configs for these shapes, and TP8+EP8 hasn't been swept past 64 concurrent requests.

## Versions

| Component | Version |
|---|---|
| Base image | `vllm/vllm-openai-rocm:nightly-217c2e30eac02c272966b9606c5f3368fd4d08a2` |
| vLLM PR | [#71117](https://github.com/vllm-project/vllm/pull/71117) at `e21ff01bf2d822c6a9d176f733b168febc5549f3` |
| AITER | `amd-aiter 0.1.29.post1` (in the base image) |
| Model | `Amazon-FMR/Ergo` at `5700ec7df58ec686f71aff5705e640c03aa530f9` |
