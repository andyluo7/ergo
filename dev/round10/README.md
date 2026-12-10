# Round 10: precision-compliant follow-ups (2026-12-10)

Summary (details below):
- Compliant recipe: no INT4 QuickReduce (QuickReduce FP mode is not a substitute either); draft KV is BF16; the
  golden AL 3.96 at K = 6 matches the SemiAnalysis curve. Compliant AgentX points: TP8 c1-c64 and TP4 c6-c16 below.
- FP8 attention math on the FP8-KV layers is the one open rules question: BF16 queries cost ~4.5 % (same accuracy).
- TP4 without INT4: no compliant knob tried (DBO, 8K batched tokens, AITER all-reduce up to 512 MiB) recovers the
  ~11 % c12 interactivity INT4 gave; DBO matters at TP8 (+21.5 % / +45 % at c64).
- Main-branch gap: the prefill throttle; psi 128 on main recovers most of it (145 vs 150.7 P90 at c16).
- Monokernel v2 up to 16 rows: +3.7 % / +14.4 % at c4, +1.7 % / +2.7 % at c16 (throughput / P90 interactivity).
- DP8 + EP8: session-affine routing fixes cache placement but DP8 cannot keep up with the long uncached prefills.
- Against SGLang on B200: ahead at c1-c8 (interactivity) and at the throughput end; 2-11 % lower interactivity at
  B200's 110-150 tok/s/user points.

All points without INT4 QuickReduce (native BF16 reductions). AgentX FAST, K = 6, acceptance fixed at 3.96 (the
SemiAnalysis golden curve, InferenceX#5344, K = 6 thinking-on), psi 96; tok/s/GPU @ P90 tok/s/user. Results:
`agentx/results/agentx-r1[0-3]-*`; queue scripts in this directory.

## Settled checks

- Draft KV cache: BF16. Ergo-dspark's 5 layers are all `sliding_attention` (window 32,768), so
  `--kv-cache-dtype-skip-layers sliding_window` keeps them at `auto`; only the main model's 16 global layers are FP8.
- Golden acceptance length: 3.96 at K = 6 is the curve's thinking-on value (thinking-off 4.10).
- QuickReduce FP mode is not a drop-in for INT4: its bf16 path adds packed bf16 (`__hadd2`), rounding partial sums
  at every step, so the compliant recipe leaves QuickReduce off.

## Recovering TP4 without INT4 QuickReduce

TP4 + EP4, two 4-GPU servers a run (`tp4_pair2.sh`), image `main4`:

| setting | c8 | c12 |
|---|---|---|
| baseline (round 9, no INT4) | 9,870 @ 149.6 | 13,384 @ 103.4 |
| DBO, split prefill >= 2,048 tokens | 9,697 @ 150.2 | 13,242 @ 103.6 |
| 8K batched tokens a step | 9,852 @ 148.2 | 13,173 @ 97.9 |
| DBO + 8K batched tokens | | 13,154 @ 97.0 |
| DBO, split >= 1,024 tokens | | 13,312 @ 99.6 |
| AITER custom all-reduce up to 512 MiB (FP32 accumulation, in place of RCCL) | 9,937 @ 144.7 | 13,435 @ 101.9 |
| the same + DBO | 9,865 @ 143.8 | 13,197 @ 105.9 |

None recovers the INT4 gain (c12 was 13,720 @ 115.8 with INT4). Prefill-size all-reduces through AITER's custom
all-reduce instead of RCCL (`mk_car.sh`; the kernel upcasts to FP32 to add, so it stays compliant) change nothing
beyond noise, and DBO's overlap does not hide them on these short agentic prefills. At TP4 the compliant recipe keeps
the round-9 settings and its c12 point loses ~11 % P90 interactivity to INT4; TP8 (-2-3 %) is where the official
high-throughput points should come from.

## FP8 vs BF16 attention math on the FP8-KV layers

The AgentX rules allow an FP8 KV cache on the global-attention layers but do not say whether the attention math may
run on FP8 queries, which vLLM does by default on gfx950 (`Attention.query_quant`) and our long-prefill path does
through AITER's FP8 flash attention. Image `main4-bf16q` (`mk_bf16q.sh`) keeps the queries in BF16 and turns the FP8
flash-attention long prefill off:

| TP8 + EP8, DBO, c16 | GSM8K (400) | tok/s/GPU @ P90 | TTFT p90 |
|---|---:|---|---:|
| FP8 queries (default) | 97.75-98.00 % | 8,690 @ 141.4 | 3,134 ms |
| BF16 queries | 97.25 % | 8,291 @ 135.2 (-4.6 % / -4.4 %) | 3,758 ms |

Accuracy is the same within the 400-question noise; BF16 attention math costs ~4.5 % if the rules require it.

## The main-branch gap and the prefill throttle

TP8 + EP8 c16, prefill throttle (`--prefill-schedule-interval`) at 96 (the recipe) vs off (1):

| image | psi 96 (round 9, INT4 QR) | psi 1 (no INT4 QR) |
|---|---|---|
| main (`main3`) | 8,727 @ 142.9 | 8,553 @ 86.2, TTFT p50 211 ms |
| round-7 base (`tp4ar`) | 8,901 @ 150.7 | 8,686 @ 87.1, TTFT p50 193 ms |
| main vs base | -2.0 % / -5.2 % | -1.5 % / -1.0 % |

With the throttle off the two branches are within 1-1.5 %, the engine-speed part (main's QuickReduce path is not in
play here). So most of main's interactivity gap comes from how the throttle plays out on main, not from GPU work:
psi 96 buys +65 % P90 interactivity on both (TTFT p50 0.2 -> 1.0 s), but less on main. The throttle code is the same
in both trees (`_should_throttle_prefills` on executed steps); main schedules differently around it (prefill hold,
adaptive long-prefill threshold, DP state sync hooks). Next: retune psi for main (64 / 128) in the compliant sweep.

## Monokernel v2 beyond 8 rows

TP8 + EP8 c8, image `mono-r9b`, tok/s/GPU @ P90 (round 9 runs with INT4 QuickReduce; the 16-row run without it):

| stock | monokernel <= 8 rows | monokernel <= 16 rows |
|---|---|---|
| 6,001 @ 240.9 | 6,070 @ 246.0 (+1.1 % / +2.1 %) | 6,156 @ 259.9 (+2.6 % / +7.9 %) |

With the front v2 and the KV insert, the 9-16-row widths win too (the first front lost at 14 rows), so the default
cap is back at 16 rows (`MAX_ROWS`, dev worktree `6d777c2b67`, `ergo/monokernel-wip-v2` `62b4feeb6c`). c4 / c16 at
16 rows against stock without INT4 QuickReduce, same image (`n2_r15.sh`):

| c | stock | monokernel <= 16 rows | TTFT p90 stock -> mono |
|---:|---|---|---|
| 4 | 3,557 @ 277.7 | 3,690 @ 317.7 (+3.7 % / +14.4 %) | 1,622 -> 1,204 ms |
| 16 | 8,492 @ 130.8 | 8,633 @ 134.3 (+1.7 % / +2.7 %) | 3,836 -> 4,339 ms |

The launch now gains at every concurrency we run it at: most at c4 (one or two requests' verify steps fill its
widths), still +2-3 % at c16 where larger mixed steps take the stock path.

## DP8 + EP8 with session-affine routing

`dev/scripts/dp_affinity_proxy.py` pins every turn of a conversation to one DP rank (`X-data-parallel-rank` from a
hash of its first two messages), so the per-rank prefix caches see whole sessions. DP8 + EP8 with the fused EP
route, 8K batched tokens a rank, AgentX c64 (`n2_r12.sh`):

- The prefill throttle must be off for DP: at psi 96 each lightly loaded rank held new prefills for up to 96 steps
  (1 request running and 3-9 waiting a rank) and the warm-up did not finish in 15 minutes.
- With psi 1 the router spread the sessions over all ranks (6-24 requests a rank), but the 131 warm-up requests took
  27 minutes (TP8 + EP8 runs the whole 20-minute replay, ~1,800 requests, at c64). Each session's first, uncached
  prompt (tens of thousands of tokens) is prefilled by one GPU's attention instead of eight.
- Stopped after the warm-up (`agentx/results/agentx-r12-dep8-affinity-c64-partial/`).

Conclusion: affinity routing fixes the cache placement, but DP8 cannot keep up with AgentX's long uncached prefills;
TP8 / TP4 + EP stay the layouts for this workload.

## Compliant AgentX points (no INT4 QuickReduce)

Image `main4` (vLLM main + `ergo/rocm-all` + DBO), FP8 KV on the global layers, BF16 elsewhere, DSpark K = 6 at the
golden AL, psi 96; TP8: DBO from c16, 16K batched tokens below c32 and 32K from c32; TP4: one 4-GPU server a point,
16K batched tokens (`n2_r13.sh`).

| Server | c | tok/s/GPU @ P90 tok/s/user | TTFT p50 / p90 |
|---|---:|---|---|
| TP8 + EP8 | 1 | 2,832 @ 308.8 | 201 / 1,396 ms |
| TP8 + EP8 | 2 | 2,335 @ 305.2 | 230 / 1,460 ms |
| TP8 + EP8 | 4 | 3,493 @ 270.6 | 314 / 1,172 ms |
| TP8 + EP8 | 8 | 6,027 @ 227.4 | 605 / 1,644 ms |
| TP8 + EP8 | 16 | 8,514 @ 139.9 | 1,214 / 3,415 ms |
| TP8 + EP8 | 24 | 11,351 @ 100.1 | 1,849 / 4,049 ms |
| TP8 + EP8 | 32 | 16,918 @ 80.5 | 2,356 / 4,806 ms |
| TP8 + EP8 | 64 | 23,579 @ 33.3 | 4,148 / 8,339 ms |
| TP4 + EP4 | 6 | 7,168 @ 164.8 | 687 / 2,150 ms |
| TP4 + EP4 | 8 | 9,870 @ 149.6 (round 9) | |
| TP4 + EP4 | 10 | 13,207 @ 125.4 | 1,696 / 3,899 ms |
| TP4 + EP4 | 12 | 13,384 @ 103.4 (round 9) | |
| TP4 + EP4 | 14 | 14,060 @ 98.5 | 1,845 / 4,711 ms |
| TP4 + EP4 | 16 | 15,200 @ 76.1 | 2,263 / 5,768 ms |

TP8 c64 (`n2_r16.sh`; the sweep's first c64 run lost its server to a broken pipe during warm-up, the rerun with
the same flags completed cleanly): with DBO 23,579 @ 33.3 (TTFT p50 / p90 4,148 / 8,339 ms); without DBO
19,404 @ 23.0 (6,787 / 11,544 ms). Without INT4 QuickReduce, DBO is worth +21.5 % throughput and +45 % P90
interactivity at c64 and brings the point back to the round-9 INT4 level (23,681 @ 34.0).

Against the SGLang B200 points of `agentx/README.md` (same client and
corpus; their precision settings were not audited), the compliant MI350X points: B200 c1 2,879 @ 270.2 vs TP8 c1 2,832 @ 308.8; B200 c8 6,092 @ 207.8 vs TP8 c8
6,027 @ 227.4; B200 c16 9,068 @ 152.8 vs TP4 c8 9,870 @ 149.6; B200 c24 11,950 @ 129.0 vs TP4 c10 13,207 @ 125.4;
B200 c32 14,751 @ 111.0 vs TP4 c14 14,060 @ 98.5; B200 c32 (default) 15,191 @ 54.2 vs TP8 c32 16,918 @ 80.5. Without
INT4 QuickReduce MI350X still leads on throughput at matched interactivity up to ~125 tok/s/user and at the
high-throughput end, but no longer dominates B200's 110-150 tok/s/user points (2-11 % lower interactivity there).

## Prefill throttle retuned for main

TP8 + EP8 c16 with DBO, compliant, image `main4` (`n2_r14.sh`; psi 96 from the sweep):

| psi | tok/s/GPU @ P90 | TTFT p50 / p90 |
|---:|---|---|
| 64 | 8,641 @ 120.6 | 945 / 2,775 ms |
| 96 | 8,514 @ 139.9 | 1,214 / 3,415 ms |
| 128 | 8,405 @ 145.4 | 1,625 / 3,960 ms |
| 192 | 8,409 @ 146.4 | 1,859 / 4,812 ms |

On main the throttle needs a longer interval for the same effect: psi 128 brings P90 interactivity to 145 (the round-7
base reached 150.7 at psi 96) for 1.3 % throughput and +0.4 s TTFT p50; past 128 only TTFT grows. For the
high-interactivity points on main, psi 128 replaces 96; the main-branch gap that remains after it is ~3 %.
