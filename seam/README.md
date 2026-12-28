# Ergo seam kernels (FlyDSL, gfx950, TP8, 17–256 decode rows)

Persistent single-launch kernels that replace the chains of small kernels between attention and the
experts in each Ergo MoE layer at the c32 decode width (216 rows = 24 seqs × (k=8 + 1)), where the
monokernel (≤16 rows) does not apply. Nothing in site-packages is modified; the code imports the
monokernel's device helpers (`vllm.models.ergo.amd.mono.{ops,common}`) read-only.

## Status (2026-12-28)

| increment | file | what | state |
|---|---|---|---|
| 1 | `push_ar.py` | two-shot push all-reduce of a [T, 8192] bf16 partial | bit-exact vs vLLM AR; faster ≤72 rows, ~5% slower at 216 |
| 2 | `seam_b.py` (`oproj=False`) | push AR + Ergo post-attention residual norm (→ residual_out fp32, x bf16) | passes; beats production AR + `residual_norm` at every width |
| 3 | `seam_b.py` | + O projection (wo) inside the launch | **in vLLM**; passes; beats the production chain from 27 rows |
| 4 | – | + router GEMM, sigmoid/bias top-8, MXFP8 quant of x (= `akr.route`) | next |
| 5 | `vllm_hook.py`, `site/` | runtime hook of `ErgoDecoderLayer.forward` (no site-packages edits) | done, `ERGO_SEAM_B=1` |

O proj + AR + post-attention norm, µs per layer, real layer 1, HIP-graph replay (`tests/test_seam_b.py --real-layer 1 --bench`):

| rows | production (bf16_skinny + AR + residual_norm) | seam (one launch) |
|---|---|---|
| 1 | 10.8 | 13.1 |
| 18 | 14.5 | 14.7 |
| 27 | 15.6 | 15.1 |
| 36 | 17.5 | 15.7 |
| 54 | 19.6 | 17.0 |
| 72 | 23.0 | 18.8 |
| 144 | 30.2 | 25.6 |
| 216 | 38.4 | 33.5 |
| 256 | 42.9 | 37.8 |

Numerics: the same bits on every rank; error vs an fp32 reference equals production's (≤ 0.04% of x elements
differ from production, by ≤ 7 bf16 ulp at decode widths).

In serving (torch trace of a c32 decode run, rank 0, 216 rows): seam 36.4 µs a layer vs 42.8 µs for the three
kernels it replaces (bf16_skinny 9.6 + cross_device_reduce 25.3 + residual_norm 7.9), 63 layers → ~0.4 ms a step.

End to end (c32 recipe, `run_c32/serve_c32.sh`, MI350X × 8):

| test | baseline | with Seam-B |
|---|---|---|
| GSM8K 400q, real DSpark K=6 block (Gate A) | 98.00–98.25% | 98.25% (393/400, 0 truncated) |
| c32 1k/1k random, 64 prompts, first (cold-cache) run | 3,760 tok/s, TPOT 2.91 ms | 3,790 tok/s, TPOT 2.96 ms |
| c32 1k/1k random, 64 prompts, warm server, new seed | – | 3,865 tok/s, TPOT 2.88 ms |
| AgentX c32 3600 s | 28,740 tot/GPU, FR90 131.4 | 28,972 tot/GPU (+0.8%), FR90 137.6 (+4.7%), ITL p90 6.71 ms (−2.8%), 0 errors |

Older AR-only numbers (input = the O-projection partial; `--no-oproj`):

| rows | vLLM AR | seam push AR | prod AR + norm | seam AR + norm |
|---|---|---|---|---|
| 1 | 4.4 | 5.4 | 8.2 | 7.9 |
| 18 | 6.9 | 6.2 | 11.2 | 8.9 |
| 72 | 11.6 | 10.4 | 16.4 | 12.6 |
| 144 | 17.2 | 18.0 | 22.7 | 20.6 |
| 216 | 23.0 | 24.2 | 29.5 | 27.0 |
| 256 | 26.0 | 28.9 | 33.1 | 31.6 |

Baseline chain for one MoE layer at 216 rows (`bench/bench_seam_b.py --real-layer 1`): O proj 7.9 + AR 22.9 +
norm 5.7 + route 8.3 = 44.8 µs of kernels, 52.1 µs as one chain. Prior art measured at Ergo's shape: aiter's Gluon
`fused_all_reduce_rmsnorm_moe_route` (AR + RMSNorm + MXFP8 + router + top-k + moe_sorting) = 35.2 µs at 216
(`bench/bench_aiter_fused.py`); vLLM's MiniMax-M3 FlyDSL glue (`vllm/models/minimax_m3/amd/glue/kernel.py`) is the
same design at TP4.

## Design (seam_b.py)

One launch, 256 CTAs × 512 threads (one CTA a CU, all resident). Waves have roles (default 2 / 2 / 4):

0. **O projection** (waves 2..7): CTA b computes output columns [32b, 32b + 32) of `a @ wo.T` (one owner's) for all
   rows. The CTA's 64 KB wo strip is staged in LDS once; A is read memory-friendly (lane l: token l//4, K group l%4)
   and permuted into the MFMA layout with `ds_bpermute`; one 16-row tile at a time (small L1 working set), K order
   rotated by CTA. Finished tiles go to LDS with a ready count.
1. **pushers** (waves 0..1): per finished row tile, store each 16 B quad to its column owner's RS inbox
   (rank `col // 1024`, slot [src rank]).
2. **owners**: poll their units' 8 quads (one wait), sum in fp32 in rank order (same bits as vLLM's AR), re-arm, push
   the bf16 sum to every rank's AG inbox.
3. **gather waves** (4 a CTA, CTA `t` = row `t`): stage `rc*residual`, `bc*post_norm` and `ffn_norm` in LDS while the
   AR is in flight, poll the row, one pass of sums (Σh², Σa², Σac, Σc² with a = wa·h, c = rc·residual), one LDS
   reduction across the 4 waves (partials + `ds_add` counter, summed in wave order), then
   `res = a·r1 + c` → residual_out and `x = bf16(res·r2·ffn_norm)`.

Transport: Lamport-style sentinel words (all-ones = not arrived; `mono.common.sync.SENT`), two parities chosen by a
per-CTA launch counter (every rank runs the same launches, so counters agree), so a slot is reused only two launches
later and the reader's re-arm needs no drain.

## Lessons (gfx950)

- **Never load after a remote store in the same wave.** Loads and stores share the in-order `vmcnt`, so a load issued
  after a store waits for the store's xGMI ack (~1–2 µs). The first versions serialized every round trip this way
  (35 µs AR at 216 → 24 µs after splitting roles and issuing all loads first). The same applies to local stores and
  to scratch (spill) reloads.
- Keep the kernel spill-free (check `.private_segment_fixed_size` in the `FLYDSL_DUMP_IR` ISA). LLVM hoists unrolled
  loads and keeps loop offsets live across waits; `sched_barrier()` and `fresh()` (opaque move) control that.
- Row ownership beats column ownership for fused norms: a row's statistics stay on one CTA.
- MFMA-layout operand loads straight from global memory (adjacent lanes 2 KB apart) touch ~4× the cache lines: load
  in a friendly layout and permute with `ds_bpermute` (216 rows: 37.7 → 33.2 µs).
- A wide poll (8 quads a lane) hogs the CU's memory path while compute waves need it: wait on one word first
  (`_probe`, with `s_sleep`).
- Each launch costs ~2 µs of dispatch + teardown in graph replay, plus the drain of its last stores.

## vLLM

Shipped as patches: `patches/amd-kernels/0004` (the kernel as an amd-kernels package) and `patches/0016`
(`ergo_seam_b` kernel-config flag, `vllm/models/ergo/amd/seam_b.py`). The hook below is the development path.

`vllm_hook.py` patches `ErgoDecoderLayer.forward` at import time (`site/sitecustomize.py`, chained by PYTHONPATH),
so site-packages stays untouched. On a FULL CUDA-graph step of `ERGO_SEAM_MIN_ROWS` (27)..256 rows, a MoE layer
runs `attention.core` (no wo), the seam, then the stock MoE and FFN boundary; other steps keep the stock path. The
peer buffer and every layer's derived weights (`bc·post_norm`, packed wo) are made on the first (eager) model
forward, before any capture.

```
cd /var/home/ergo/run_c32
ERGO_SEAM_B=1 PYTHONPATH=/var/home/ergo/ergo/seam/site:/var/home/ergo/ergo ./serve_c32.sh
```

## Running

```
cd /var/home/ergo/ergo
VLLM_ROCM_USE_AITER=1 torchrun --nproc-per-node 8 seam/tests/test_push_ar.py --bench
VLLM_ROCM_USE_AITER=1 torchrun --nproc-per-node 8 seam/tests/test_seam_b.py [--real-layer 1] --bench
VLLM_ROCM_USE_AITER=1 torchrun --nproc-per-node 8 seam/bench/bench_seam_b.py --real-layer 1      # today's chain
KIND=seam ROWS="1 216" VLLM_ROCM_USE_AITER=1 torchrun --nproc-per-node 8 seam/bench/trace_push_ar.py  # phase stamps
```
