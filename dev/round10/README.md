# Round 10: precision-compliant follow-ups (2026-12-10)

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

None recovers the INT4 gain (c12 was 13,720 @ 115.8 with INT4): at TP4 the prefill all-reduces go to RCCL (above the
64 MiB AITER custom all-reduce cap) and DBO's overlap does not hide them on these short agentic prefills. Next:
AITER custom all-reduce up to 512 MiB (`mk_car.sh`, round 11b).
