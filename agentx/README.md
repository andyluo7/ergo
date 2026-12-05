# Ergo MXFP4 on 8x MI350X: SemiAnalysis AgentX

Work in progress. These are intermediate results from tuning Ergo for the InferenceX AgentX (agentic coding) benchmark on one 8x MI350X node, TP8 + EP8.

## Setup

- **Client:** `agentx profile` from `agentx-harness==1.0.14`, public corpus `semianalysis_cc_traces_weka_062126` (uncapped, up to ~520K-token inputs). FAST mode as in InferenceX: 1200 s, one warm-up request per lane. One fresh server per point. Script: `scripts/agentx_point.sh`; one-line summaries: `scripts/agentx_summary.py`.
- **Server:** `scripts/serve_recommended.sh` with
  - `--max-model-len 1048576`, `--max-num-batched-tokens 16384`, `--max-num-seqs` = 2 x concurrency (min 8);
  - prefix caching, FP8 KV on the global-attention layers;
  - the Rust frontend, `VLLM_ROCM_ERGO_FUSED_AR_NORM=1`.
- **Speculative decoding:** DSpark k=8 at InferenceX's golden acceptance length (`ergo-mxfp8` thinking_on, k=8: 4.28), through `rejection_sample_method=synthetic`. This is what InferenceX substitutes when adaptive verification is off.
- **Images:** vLLM image as in the top-level README plus `patches/0001`–`0006`; the rows below add `0007`–`0009` in turn.

## Results

Output tok/s for the whole node. Interactivity is aiperf's per-user output tok/s (p50).

| Concurrency | Image | Output tok/s | Interactivity p50 | TTFT p50 / p90 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---|---|---|---|---|
| 8 | round 4 (`0001`–`0006`) | 289 | 221 | 142 / 758 / 3,711 | 4.53 / 37.3 |
| 8 | + `0007` (no mid-serving JIT) | 302 | 219 | 146 / 726 / 2,856 | 4.55 / 28.4 |
| 8 | + `0008` (draft split-K attention) | 365 | 277 | 135 / 624 / 2,882 | 3.61 / 19.0 |
| 8 | + `0009` (router) | 365 | **284** | 129 / 547 / 2,910 | **3.52 / 15.0** |
| 16 | + `0008` | 501 | 207 | 181 / 1,525 / 40,756 | 4.83 / 160.5 |
| 32 | + `0008` | 996 | 100 | 246 / 1,713 / 8,833 | 10.00 / 73.4 |
| 64 | + `0008` | 1,214 | 46 | 418 / 3,487 / 58,342 | 21.55 / 195.7 |
| 64 | + `0008`, 32K batched tokens | 1,238 | 46 | 398 / 2,748 / 51,362 | 21.60 / 188.8 |
| 64 | + `0008`, 8K batched tokens | 1,187 | 46 | 415 / 5,118 / 72,882 | 21.85 / 124.2 |

No errors in any run. Per-point aiperf exports and vLLM counters are in `results/`.

### Notes on the workload

- **Low effective concurrency:** the traces pause between turns for tool calls. At 8 concurrent sessions about 1.5 requests are active on average, so c=8 measures single-stream decode, not batching.
- **Prefix caching works:** during the measured window the server hits 94–97 % against a theoretical 96–98 %. The counters in `summary.txt` also include each lane's cold warm-up request, so they read a few points lower.
- **KV capacity is ample:** at most 24 % of the KV pool is in use at 64 concurrent requests (37M tokens), so CPU offload isn't needed at these concurrencies.
- **ITL is flat with context length:** at c=8 it barely changes from 32K to 500K-token inputs.

## Changes

### `patches/0007`: no Triton compiles while serving

Profiles had shown "AITER two-stage reduce" at 91 % of decode time. That was the custom all-reduce spinning while one rank compiled a Triton kernel mid-run.

vLLM's JIT monitor caught compiles during the first 12 minutes of every run:
- AITER unified attention: about 14 split-KV variants;
- its reduce kernel;
- the Ergo MoE finalize: a variant for GEMM2 rows under 2 GiB;
- the route map: odd token counts;
- the KV-cache write: the DSpark drafter's mid-buffer slot-mapping slices.

The patch fixes them as follows:
- **Attention:** a startup warmup runs AITER's unified attention over about 1,250 batch shapes per layer type (about 30 s). It runs on a scratch cache laid out like the real one.
- **Route map and KV-cache write:** `do_not_specialize` on the two kernels.
- **MoE finalize:** a load-time compile of its smaller variant.

With the compile cache pre-warmed instead, c=8 throughput was within 1 % of a cold run, so the effect is on tail latency (TTFT p99 3.7 → 2.9 s) and on profiles, not on throughput.

### `patches/0008`: split-K for the DSpark draft's attention

The draft (5 Qwen3 layers on `TRITON_ATTN`) attends non-causally with an 8-token query block over a 32K sliding window. vLLM's Triton launcher sent non-causal batches to the 2D kernel: one program per KV head streaming the whole window. That was 540 µs per draft layer at 128K context, 17 % of a decode step.

The patch:
- lets non-causal batches of up to 8 query tokens use split-K (masks are per element, so the split is exact);
- splits only the window's tiles, widened by 7 keys for multi-token queries;
- uses 64 segments on gfx950 for batches of up to 8 requests (CUs / (32 × KV heads)). In a microbenchmark that was 2.4–3.6x faster at 1–8 requests and within 10 % at 15.

Draft attention dropped to 40 µs per layer. The Triton unified attention tests pass (1,676), including a new split-K vs 2D equivalence test for causal and non-causal short queries. Real acceptance on InstructCoder is unchanged (4.28 at c=1).

### `patches/0009`: router

- **Router GEMM:** Ergo's router GEMM (fp32 logits, 256 experts) now goes through vLLM's ROCm low-token kernel: 11 → 5.3 µs per layer at a 9-token verify step.
- **Routed scale:** the scaling factor is applied inside AITER's biased top-k instead of a separate multiply.

Together that is +6.6 % decode steps per second at 128K context and one request. The same experts are selected, and weights match within 1e-7.

### Tried, no gain

| Change | Result |
|---|---|
| QuickReduce FP (bf16, or the fp16 cast) for the prefill all-reduces | TTFT 2–5 % worse at 16K and 64K inputs |
| DSpark k=4 / 6 at their golden acceptance lengths (3.44 / 3.96) | Same throughput as k=8 at 8 and 32 concurrent; lower at 1 |
| Batched tokens 32K vs 16K at c=64 | +2 % (8K: −2 %) |

## Open

- **c=1:** the server failed during startup at `--max-num-seqs 8`. Being reproduced.
- **Prefill:** prefill and mixed steps bound the 32–64 concurrency points. Two leads: the single-rank MoE kernel above 1,024 tokens, and the TP8 all-reduce of prefill-chunk activations, about half of prefill kernel time in a 128K-prompt profile.
- **Not started:** EPLB and a TP4 layout. Both help less at AgentX's batch sizes than prefill work does.
