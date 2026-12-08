# MarloweAI's SGLang Ergo stack on MI355X: what we can borrow

Reviewed (December 2026): [MarloweAI/sglang-upstream#12](https://github.com/MarloweAI/sglang-upstream/pull/12)
(Ergo on MI355X, TP4 EP4, MXFP4, DSpark, AgentX recipe; +21.8k lines) and
[MarloweAI/sgl-amd-mono-upstream#48](https://github.com/MarloweAI/sgl-amd-mono-upstream/pull/48) (the persistent
verify, draft and accept launches; +10.6k lines).

Their AgentX numbers (3600 s preset, 10 warm-ups a lane, seed 42, one 4-GPU MI355X server a point, tok/s/GPU over
4 GPUs): C1 310.1 / 5,769, C2 282.9 / 5,909, C4 248.9 / 8,352, C8 174.6 / 13,974, C16 119.3 / 21,148,
C32 71.1 / 32,289, C64 48.1 / 30,355 (interactivity / tok/s/GPU).

## What they run

| Area | Their implementation | Ours (vLLM, TP8 + EP8) |
|---|---|---|
| Layout | TP4 + EP4 on 4 GPUs (64 experts a rank), FP8 KV on every layer, `--swa-full-tokens-ratio 0.04` | TP8 + EP8 on 8 GPUs, FP8 KV on the 16 global layers |
| Verify, 1-8 requests | One persistent launch a layer: previous layer's MoE tail, this layer's attention (QKV, q/k norm, RoPE, FP8 KV store, window or global attention, O), both all-reduces, block norm, MoE front | Stock kernels in a FULL graph; our WIP monokernel covers wo .. next input, not the attention |
| Verify, 9+ requests | Fused MoE launch for 65-448 rows (experts, route norm and sum, cross-GPU exchange); routing front; vocab-split sampling | AITER / amd-kernels experts + custom all-reduce + fused AR boundary |
| All-reduce | In-launch two-shot, sentinel cells (untagged words), routed partials as bf16, norm sum-of-squares exchanged in the gather | Quick/custom all-reduce; fused AR + boundary (amd-kernels) for the post-FFN one |
| Experts at 1-16 rows | Each CU owns fixed output columns of every live expert: equal bytes a CU whatever the routing; x loaded once a tile | Tasks per (slot, column block) |
| Verify attention | Two-stage combine, q as two E4M3 operands (FP8 query correction), FP8 K/V store fused with q/k norm + RoPE | AITER unified attention, FP8 KV |
| DSpark | Draft layer as one launch (O and down all-reduces inside), Markov chain on the rank's vocab shard, accept + sample in one launch on vocab shards (no logits gather) | vLLM DSpark (Triton draft attention with our split-K), gathered logits |
| Prefill | Sequence-parallel extend (reduce-scatter / all-gather on SDMA copy engines) as two micro-batches that overlap each other's collectives; MXFP8 large-M MoE; flash attention over the gathered prefix | TP all-reduces (INT4 quick-reduce), amd-kernels prefill MoE (MXFP8), AITER FP8 FA for long chunks |
| Scheduler | `--prefill-decode-interval 96 --prefill-decode-interval-min-bs 1`, 8K/16K chunks, `--max-prefill-tokens 16384` | `--prefill-schedule-interval 96` (min decodes 1), MBT 32K |

## Borrow, in order of expected value

1. **TP4 + EP4 serving (per-GPU metric).** AgentX reports tok/s per GPU; a 4-GPU server halves the denominator.
   Our TP4 KV capacity is now 11.3M tokens a 4-GPU instance (the 3.7M of round 5 no longer limits prefix hits).
   Measured (one TP4 + EP4 server on 4 MI350X, two servers a node, otherwise the round-6 recipe; tok/s/GPU @
   P90 tok/s/user): c6 7,168 @ 165.0, c8 9,947 @ 152.2, c10 13,339 @ 133.2, c12 13,720 @ 124.2, c14 15,044 @ 106.1,
   c16 15,679 @ 90.4. With the fused all-reduce boundary on 4 ranks (amd-kernels `ergo-ranks4`, which also turns on
   the shared-expert stream): c8 10,008 @ 159.7, c10 13,458 @ 138.9, c12 13,695 @ 125.5 (psi 128 + 32K batched
   tokens: 13,799 @ 132.1), c14 15,410 @ 113.0, c16 15,690 @ 89.1. Against the B200 points, c8 beats B200 c16
   (9,068 @ 152.8) by 10 % in throughput at higher interactivity, c10 beats B200 c24 (11,950 @ 129.0) by 13 %, and
   c14 beats B200's best c32 (14,751 @ 111.0) on both axes.
2. **Attention inside the layer launch, and the cross-layer split** (MoE tail of L-1 + attention of L + MoE front of
   L in one launch). Our monokernel's hand-off chain costs what stock's kernel boundaries cost because the attention
   is still a separate launch with its own QKV GEMM and its own all-reduce boundary. Their split removes every
   kernel boundary of a decode step and lets the MoE front's waits overlap the next layer's attention.
3. **Sentinel all-reduce cells and bf16 routed partials**: half the XGMI bytes of our tagged (value, tag) pairs.
4. **Column-owned expert work** (each CU a fixed column slice of every live expert): removes the per-slot imbalance
   we saw (ug waiting ~9 us for the slowest CTA at 8 rows).
5. **Accept + sample on vocabulary shards** (no logits all-gather at verify; bitwise the same as the gathered accept).
6. **Sequence-parallel prefill with two micro-batches** (our agentic prefill spends 25% in the INT4 all-reduce).
7. Their tuned BF16 GEMM rows (`aiter_tuned_configs/bf16/ergo_tp4.csv`, gfx950 / 256 CUs) are the TP4 prefill
   shapes (M 512-2048, N 8192, K 2048 / 8192): reusable as-is for a TP4 vLLM server on MI350X.

Not needed: their KV / scheduler knobs map onto what we already run (`prefill_schedule_interval` with min decodes 1;
the FP8 KV pool is not a constraint at our concurrency).
