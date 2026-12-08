### Motivation

DSpark / DFlash drafters attend non-causally: each request's block of draft queries (8 rows for DSpark at block 8)
sees every key of its window. `unified_attention` sends non-causal multi-token batches to the 2D kernel, which runs
one program per (query block, KV head) and streams the whole window serially. With a 32K draft window that is
1.2-1.6 ms a call on MI350X whatever the batch, about 17 % of an Ergo decode step at 128K context.

A second, smaller cost: for multi-token causal batches (spec-decode verification), split-K segments cover the whole
sequence instead of only the sliding window, so at long context most segments do nothing.

### Modifications

`vllm/v1/attention/ops/triton_unified_attention.py`:
- Admit non-causal batches up to `MAX_3D_QUERY_LEN` rows a sequence to split-K. Each segment masks per element, so the
  split is exact.
- Split only the sliding window's tiles (the existing `WINDOW_SEGMENTS` path) for multi-token and non-causal queries
  too. The queries are the sequence's last tokens, so the window is widened by `MAX_3D_QUERY_LEN - 1` keys
  (`WINDOW_MARGIN`, one value for every multi-token batch so it adds one compiled variant).

`vllm/v1/attention/backends/triton_attn.py`:
- gfx950: 64 segments for batches up to CUs / (32 x KV heads) requests (the CDNA3 rule stays as it is).

### Result

- Draft attention (DSpark shape: 8 query heads / 1 KV head, head 128, bf16 KV, 16-token pages, 8-row non-causal
  blocks, 32K window), one MI350X, `triton.testing.do_bench`, us per call:

  | requests | context | segments | main | PR |
  |---:|---:|---:|---:|---:|
  | 1 | 32K | 64 | 1192 | 53 |
  | 1 | 128K | 64 | 1170 | 55 |
  | 4 | 128K | 64 | 1173 | 66 |
  | 8 | 128K | 64 | 1555 | 128 |
  | 8 | 128K | 16 | 1513 | 190 |

  Causal 8-row verification at 128K: 351 -> 100 us (16 segments), 100 -> 55 us (64 segments), 8 requests
  502 -> 164 us (16 segments).
- End to end, Amazon Ergo (MXFP4, TP8 + EP8, DSpark draft on `TRITON_ATTN`, acceptance simulated at 3.96) on
  8x MI350X, `vllm bench serve` random 64K-token prompts, 1K output tokens (prefill-heavy): output throughput c1
  199.3 -> 211.7 tok/s (+6 %), c4 500.7 -> 516.0, c8 615.7 -> 629.5. [decode-heavy 4K-output numbers below]
- `tests/kernels/attention/test_triton_unified_attention.py`: new `test_splitk_matches_2d_short_queries` (split-K vs
  the 2D kernel for causal and non-causal 1-, 5- and 8-row queries, no window / 64 / 1000-key windows, contexts up to
  4100), updated admission and window-segment gate tests.

<details>
<summary>Commands and raw output</summary>

[filled in below]

</details>
