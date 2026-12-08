One data point on the TP+EP, DP=1 case. When the MoE does not run sequence-parallel, expert parallelism at DP=1 uses no all-to-all kernels (`use_all2all_kernels` needs DP > 1, PCP or sequence-parallel MoE). The MoE output is then a TP all-reduce like the rest of the forward pass, so the existing `all-reduce-overlap` schedule already covers it with one condition in `ParallelConfig` (`pure_tp = tp > 1 and dp == 1`, without the `not enable_expert_parallel` term): https://github.com/andyluo7/vllm/commit/7492f6c324

Amazon Ergo (MXFP4, DSpark), 8x MI350X, `--enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536`, MBT 32K:

| | TP8 + EP8 off | TP8 + EP8 on | TP4 + EP4 off | TP4 + EP4 on |
|---|---:|---:|---:|---:|
| TTFT, 16K-token prompt (ms) | 523 | 501 | 710 | 722 |
| TTFT, 64K-token prompt (ms) | 1790 | 1494 | 2576 | 2195 |
| 24K in / 512 out, c8, output tok/s (acceptance fixed at 3.96) | 487 | 549 | 338 | 383 |
| GSM8K, 400 questions | 97.75 % | 98.00 % | 98.25 % | 97.75 % |

TP4 is one 4-GPU server. A 16K prompt does not gain at TP4; 64K prompts gain 15-17 % TTFT and mixed load 13 % throughput at both sizes. GSM8K moves within its noise (one question is 0.25 %).

This does not cover the `allgather_reducescatter` dispatch or hybrid models, which your schedule handles. If it fits, the non-sequence-parallel case could stay on `all-reduce-overlap` and `tp-ep-overlap` take the sequence-parallel one; I can send the one-condition change as a separate small PR if you prefer.
