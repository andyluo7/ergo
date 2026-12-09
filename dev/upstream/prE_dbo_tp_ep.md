### Motivation

`--enable-dbo` picks `all-reduce-overlap` only for pure TP: TP > 1, one DP rank and no expert parallelism. With one DP rank, though, expert parallelism shards the experts over the TP group and uses no all-to-all kernels (`use_all2all_kernels` needs DP > 1, PCP or sequence-parallel MoE, and sequence-parallel MoE itself needs DP > 1). So the MoE output is a TP all-reduce like the rest of the forward pass, and `all-reduce-overlap` applies as it is. Today the same deployment falls back to `dispatch-combine-overlap`, which has no all-to-all to overlap.

Relation to #72854: that PR adds an opt-in `tp-ep-overlap` schedule for the sequence-parallel `allgather_reducescatter` path and hybrid models. This PR covers only the TP+EP case without all-to-all, by accepting it in the existing schedule (one condition). As agreed with its author on #72854, the non-sequence-parallel case stays on `all-reduce-overlap` and the two do not conflict.

### Modifications

- `ParallelConfig`: `all-reduce-overlap` needs TP > 1 on one DP rank, with or without EP; it is the default there.
- `tests/v1/worker/test_dbo_pure_tp.py`: default and rejection cases for TP+EP on one and two DP ranks, plus the multimodal case.
- `docs/design/dbo.md`: the schedule's condition.

### Result

Amazon Ergo (MXFP4, TP8 + EP8, DSpark), 8x MI350X, `--enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536`, `--max-num-batched-tokens 32768`:

| | DBO off | DBO on |
|---|---:|---:|
| TTFT, one 16K-token prompt (ms) | 523 | 501 |
| TTFT, one 64K-token prompt (ms) | 1790 | 1494 |
| 24K in / 512 out, c8: output tok/s | 328 | 464 |
| 24K in / 512 out, c8: mean TTFT (ms) | 1417 | 1454 |
| 24K in / 512 out, c8: mean TPOT (ms) | 20.8 | 12.5 |
| GSM8K (400 questions) | 97.75 % | 98.00 % |

Decode steps stay whole (the decode threshold is above any decode batch), so only prefill chunks split. The mixed-load row uses real DSpark acceptance on random prompts, which varies run to run; with acceptance fixed at 3.96 (`rejection_sample_method: synthetic`) the same load gives 487 -> 549 output tok/s (+13 %), TPOT 10.1 -> 9.8 ms.

TP4 + EP4 (one 4-GPU server), same flags, acceptance fixed at 3.96 for the throughput row:

| | DBO off | DBO on |
|---|---:|---:|
| TTFT, one 16K-token prompt (ms) | 710 | 722 |
| TTFT, one 64K-token prompt (ms) | 2576 | 2195 |
| 24K in / 512 out, c8: output tok/s | 338 | 383 |
| GSM8K (400 questions) | 98.25 % | 97.75 % |

SemiAnalysis AgentX replay (agentic coding traces, 1,200 s, acceptance fixed at 3.96), tok/s/GPU @ P90 tok/s/user:

| Server | concurrency | DBO off | DBO on |
|---|---:|---|---|
| TP8 + EP8 | 16 | 8,802 @ 140.2 | 8,830 @ 145.2 |
| TP8 + EP8 | 24 | 12,165 @ 118.8 | 12,255 @ 125.8 |
| TP4 + EP4 | 8 | 9,872 @ 149.7 | 9,826 @ 153.6 |
| TP4 + EP4 | 12 | 13,720 @ 115.8 | 13,445 @ 107.6 |

On these agentic traces most prefills are short appends to a cached prefix, so DBO pays off at TP8 (P90 TTFT -13-15 %) and not at TP4; DBO stays opt-in.

```
python3 -m pytest -q tests/v1/worker/test_dbo_pure_tp.py
29 passed, 3 warnings in 5.81s
```

AI assistance was used (Claude Code). I reviewed every changed line and ran the tests and benchmarks above.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
