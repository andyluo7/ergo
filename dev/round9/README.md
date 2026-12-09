# Round 9: AgentX follow-ups (2026-12-09 / 10)

8x MI350X, AgentX FAST (1,200 s, cc-traces-weka), K = 6, acceptance fixed at 3.96, psi 96, MBT 32K unless noted.
tok/s/GPU = total tokens / GPUs of the server; P90 interactivity = 1000 / p90 inter-token latency (tok/s/user).
Raw results: `agentx/results/agentx-r9-*` (summary, aiperf export, vLLM counters before / after). Queue scripts in
this directory (`n2_r9.sh`, `n1_r9.sh`, then `*_r9b.sh`).

## 1. DBO (all-reduce overlap with EP on one DP rank)

Image `main4` (main + `ergo/rocm-all` + `ergo/dbo-tp-ep`), `--enable-dbo --dbo-prefill-token-threshold 2048
--dbo-decode-token-threshold 65536`.

| Server | c | DBO off: tok/s/GPU @ P90 | DBO on | TTFT p90 off -> on |
|---|---:|---|---|---|
| TP8 + EP8 | 16 | 8,802 @ 140.2 | 8,830 @ 145.2 | 3,047 -> 2,659 ms |
| TP8 + EP8 | 24 | 12,165 @ 118.8 | 12,255 @ 125.8 | 3,929 -> 3,344 ms |
| TP4 + EP4 (one 4-GPU server) | 8 | 9,872 @ 149.7 | 9,826 @ 153.6 | 1,999 -> 2,214 ms |
| TP4 + EP4 | 12 | 13,720 @ 115.8 | 13,445 @ 107.6 | 3,694 -> 3,815 ms |

TP8: same throughput, P90 interactivity +3.6-5.9 %, TTFT p90 -13-15 %. TP4: no gain (c12 -2 % / -7 %). AgentX
prefills are mostly short appends to a cached prefix; only the long ones split. Use DBO at TP8, not at TP4.

## 2. Monokernel only for steps of up to 8 rows (with the attention front)

Image `mono-r9` (round-7 base `tp4ar` + the monokernel), TP8 + EP8, same image with and without `--monokernel`.

| c | stock | monokernel <= 8 rows | monokernel <= 16 rows |
|---:|---|---|---|
| 4 | 3,523 @ 282.2 | 3,603 @ 272.9 | |
| 8 | 6,066 @ 245.6 | 6,045 @ 241.6 | 5,965 @ 241.0 |

Random-prompt decode (c1) gains 4 %, but under AgentX the launch is not a win: throughput +2 % / -0.3 %, P90
interactivity -3 % / -2 %. AgentX steps mix one request's 7-row verify steps with prefill chunks and larger batches,
and the monokernel only replaces the 7-row ones. Not enabled for AgentX.

## 3. The main-branch gap (AITER 0.1.29 vs 0.1.30)

TP8 + EP8 c16, identical flags:

| Image | tok/s/GPU @ P90 | ITL p50 |
|---|---|---|
| round-7 base (`tp4ar`: vLLM 0.34.1rc1, torch 2.13, AITER 0.1.29.post1, FlyDSL 0.5.0) | 8,901 @ 150.7 | 3.55 ms |
| main (`main3`: vLLM 0.35.0rc1, torch 2.14, AITER 0.1.30.post2, FlyDSL 0.5.3) | 8,727 @ 142.9 | 4.01 ms |
| main with AITER 0.1.29.post1 (JIT modules rebuilt for torch 2.14) | 8,783 @ 138.3 | 4.10 ms |

AITER is not the cause: main with 0.1.29 is as slow as main.

Profile of steady decode outside AgentX (torch profiler, rank 0, 3 s window, c8, random 32K prompts, acceptance 3.96;
`dev/scripts/step_overlap.py`, `gap_analysis.py`): the two images take the same time a forward pass (main 18.5 ms,
round-7 base 18.9 ms), with the same kernel sums on the main and routed-expert streams and no host gaps over 100 us
on either. So the decode step itself is not slower on main; the AgentX gap (ITL p50 4.01 vs 3.55 ms) comes from
what AgentX adds: mixed prefill + decode steps on long cached prefixes and the scheduler around them. A profile under
the AgentX replay itself (TP8 c16, both images, a 3 s window 10 min into the replay; `n2_r9f.sh`,
`dev/scripts/small_gaps.py`, `kdiff.py`) shows where it goes:

| | main (`main3`) | round-7 base (`tp4ar`) |
|---|---:|---:|
| GPU time a forward pass | 21.5 ms | 17.7 ms |
| GPU idle (gaps between kernels, all streams) | 19 % | 23 % |
| kernels a forward pass | 1,395 | 1,402 |

A 3 s window catches different steps on the two servers, so per-forward kernel sums mix in batch composition (main's
window had more rows a step: `moe_sort ... ppt2` 30 vs 1.7 calls a forward, and hipBLASLt GEMMs where the base ran
`wvSplitKrc`, which serves only 10-128 rows; the dispatch code is identical in both trees). The per-run step
statistics settle it (`dev/scripts/itok.py` on aiperf's `vllm:iteration_tokens_total`, whole 1,200 s runs):

| Image | steps / s | tokens a step avg / p50 / p90 | steps <= 8 tokens | output tok/s | P90 tok/s/user |
|---|---:|---|---:|---:|---:|
| main | 54.0 | 78.8 / 6.8 / 21.7 | 0.66 | 521 | 142.9 |
| main + AITER 0.1.29 | 53.3 | 79.8 / 6.9 / 22.5 | 0.67 | 528 | 138.3 |
| round-7 base | 55.1 | 78.1 / 6.8 / 22.0 | 0.68 | 537 | 150.7 |

Same step sizes; the engine runs 2 % fewer steps a second on main, while P90 interactivity is 5 % lower and ITL
p50 13 % higher. So about 2 points of the gap are engine speed (main's FlyDSL INT4 QuickReduce, `quick_allreduce_mesh_0`,
in place of the HIP INT4 kernel; main also renamed the size threshold to
`VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB`, so our `..._MIN_SIZE_BYTES_MB=16` is ignored there), and the rest is
in how a request's tokens reach the client (per-request step share under the scheduler, output streaming), not in
the GPU work. INT4 QuickReduce is not used for official results anyway (reruns without it in progress, `n2_r9e2.sh`). The gap (-5 % P90 interactivity, +13 % ITL p50) is in
vLLM 0.35 / torch 2.14 / FlyDSL 0.5.3. The decode kernels match (below), so the bisection
continues in the scheduler and mixed steps rather than in FlyDSL or AITER.

## 4. DP8 + EP8 with the fused EP route at c64 / c128

Not viable for AgentX. At 32K batched tokens a rank the server had no KV memory left (DP replicates the attention and
shared-expert weights); at 8K it served, but the c64 replay ran at ~15-19 output tok/s with 9 requests waiting, against
1,322 tok/s for TP8 + EP8 at the same concurrency, and was stopped after 25 minutes. The cause is prefix caching: the
8 DP ranks keep separate prefix caches and requests land on any rank, so a session's next turn rarely finds its cached
prefix. Server prefix hit 0.062 over 32.5M queried tokens (`agentx/results/agentx-r9-dep8-fusedep-c64-partial/`),
against 0.89-0.90 at TP8 and a trace theory of 0.96. DP8 needs session-affine routing (e.g. a router that keys on the
conversation) before the fused EP kernel matters; c128 and the fused-EP-off control were skipped.

## 5. EPLB (32 redundant experts) at TP8

| c | no EPLB (routes image) | EPLB |
|---:|---|---|
| 32 | 17,221 @ 81.9 | 17,145 @ 82.9 |
| 64 | 23,681 @ 34.0 | 23,308 @ 34.9 |

No gain (within noise at c32, -1.6 % throughput at c64): the routed-expert load on AgentX traffic is already even
enough that the extra experts' memory and rebalancing cost what they save.

## 7. Monokernel v2

Changes (vLLM `vllm/models/ergo/amd/mono/`, dev worktree commits `d2ed312134`, `65f7e7cca2`):
- the next layer's attention front: 32-row GEMV tasks on a quarter of K each (the token rows read once for both row
  groups, half the L2 traffic of 16-row tasks), the K parts summed by the head tasks (one cross-CTA hand-off less);
- the head tasks also write k / v into the next layer's paged KV cache (bf16 sliding-window layers, fp8 per-tensor
  scale global layers; `[blocks, 1, block_size, 2 D]`), and that layer's attention skips its own cache update
  (`reshape_and_cache`, ~4.5 us a layer in the stock profile). `VLLM_ERGO_MONO_KV=0` keeps the stock update.

8-GPU layer check (random weights at Ergo shapes, vs torch): q / k / v cos 1.000000, cache rows exact for bf16 and fp8
(and no other cache bytes written), at 1, 5 and 16 rows.

Launch time (CUDA graph of 32 launches, hot routing):

| rows | no front | front v1 | front v2 | front v2 + KV insert |
|---:|---:|---:|---:|---:|
| 1 | 59.3 us | 66.4 | 64.7 | 66.2 |
| 8 | 113.4 | 125.8 | 121.5 | 122.8 |
| 16 | 134.9 | 144.8 | 145.1 | 146.6 |

Measured against the no-front launch of the same run, front v1 cost 7.2 / 9.7 / 9.0 us and front v2 5.4 / 8.1 / 10.2 us
at 1 / 8 / 16 rows: 1.6-1.8 us less at 1-8 rows (the hand-off it drops), 1.2 us more at 16. The KV insert costs
1.3-1.5 us in the launch in place of the ~4.5 us cache-update kernel.

Serving (TP8 + EP8, node -2, image `mono-r9b`: the monokernel for steps of up to 8 rows with front v2 and the KV
insert). GSM8K 97.75 % (400 questions, real acceptance). Random 4K / 1K prompts, acceptance fixed at 3.96, output tok/s:

| c | stock | monokernel, no KV insert | monokernel v2 |
|---:|---:|---:|---:|
| 1 | 353.2 | 369.1 | 379.3 (+7.4 %) |
| 2 | 630.6 | 628.0 | 631.2 |
| 4 | 1,059.8 | 1,055.6 | 1,054.5 |

At c2 / c4 the steps are wider than 8 rows and take the stock path (the 8-row cap removed the c2 loss of round 8).

AgentX (TP8 + EP8, node -2, same image `mono-r9b`, with vs without `--monokernel`), tok/s/GPU @ P90 interactivity:

| c | stock | monokernel v2 (<= 8 rows, front v2, KV insert) |
|---:|---|---|
| 4 | 3,456 @ 276.1 (TTFT p90 1,157 ms) | 3,558 @ 278.4 (+3.0 % / +0.8 %, TTFT p90 977 ms) |
| 8 | 6,001 @ 240.9 (TTFT p90 1,455 ms) | 6,070 @ 246.0 (+1.1 % / +2.1 %, TTFT p90 1,397 ms) |

With the front v2 and the KV insert the monokernel now gains under AgentX too (round 9's first version: +2 % / -3 %
at c4, -0.3 % / -2 % at c8): small, +1-3 % throughput and +1-2 % P90 interactivity at c4-c8. Still capped at 8 rows,
so it helps only the high-interactivity end of the curve.

## Without INT4 QuickReduce

All AgentX numbers through round 9 ran `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4` (prefill-size all-reduces in INT4).
Official results need native reductions (BF16 inputs, FP32 accumulation), so the recipe drops it. Reruns
(`n2_r9e2.sh`, image `main4`, otherwise the same flags), tok/s/GPU @ P90 interactivity:

| Server | c | INT4 QuickReduce | without | TTFT p90 |
|---|---:|---|---|---|
| TP8 + EP8, DBO | 16 | 8,830 @ 145.2 | 8,690 @ 141.4 (-1.6 % / -2.6 %) | 2,659 -> 3,134 ms |
| TP8 + EP8, DBO | 24 | 12,255 @ 125.8 | 11,897 @ 121.6 (-2.9 % / -3.3 %) | 3,344 -> 3,849 ms |
| TP4 + EP4 (two servers, mean) | 8 | 9,872 @ 149.7 | 9,870 @ 149.6 (equal) | 1,999 -> 2,497 ms |
| TP4 + EP4 (two servers, mean) | 12 | 13,720 @ 115.8 | 13,384 @ 103.4 (-2.4 % / -10.7 %) | 3,694 -> 4,705 ms |

INT4 QuickReduce was worth 2-3 % at TP8 and up to 11 % P90 interactivity at TP4 c12 (prefill all-reduces at TP4 move
twice the bytes a rank); the compliant recipe drops it, so these rows replace the round 6-9 points for official use.
