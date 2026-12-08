Data point from Ergo + DSpark on MI350X, where the draft blocks (8 query heads / 1 KV head, head 128, bf16 KV, 8-row non-causal blocks, 32K window) are the same case as the non-causal rows here.

I wrote an equivalent change before I found this PR: it admits non-causal rows up to `MAX_3D_QUERY_LEN` to split-K and splits only the window's tiles for multi-query rows. Draft attention per call (`triton.testing.do_bench`, µs):

| requests | context | segments | main | split-K |
|---:|---:|---:|---:|---:|
| 1 | 32K | 64 | 1192 | 53 |
| 1 | 128K | 64 | 1170 | 55 |
| 8 | 128K | 64 | 1555 | 128 |
| 8 | 128K | 16 | 1513 | 190 |

Causal 8-row verification at 128K: 351 -> 100 µs (16 segments).

End to end, Ergo TP8 + EP8 with the draft on `TRITON_ATTN`, random 64K-token prompts, 1K output tokens: output throughput c1 199.3 -> 211.7 tok/s, c4 500.7 -> 516.0, c8 615.7 -> 629.5.

One addition that helped on gfx950: 64 segments instead of 16 for small batches (up to CUs / (32 x KV heads) requests). At 8 x 128K it takes the draft call from 190 to 128 µs. I can send it as a follow-up once this lands.
