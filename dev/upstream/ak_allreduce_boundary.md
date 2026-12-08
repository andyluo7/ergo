## Summary

A new FlyDSL kernel package, `norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8`, and its op entry, `norm/ergo_boundary_common`. It fuses what an [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) TP8 or TP4 decode layer runs after its row-parallel outputs: the all-reduce of the bf16 branch partial (and, after an MoE layer, of the shared expert's partial) and the sublayer boundary that follows, in one launch.

Per row, in fp32:
- with the shared expert: `branch = bf16(branch + bf16(shared * rsqrt(mean(shared^2) + eps) * shared_scale))`;
- `residual_out = branch_coef * branch * rsqrt(mean(branch^2) + eps) * post_weight + residual_coef * residual` (fp32, stored);
- `next_input = bf16(residual_out * rsqrt(mean(residual_out^2) + eps) * next_weight)`.

Partials are bf16 `[M, 8192]`, M 1..1024, one workgroup per row. The partials are added in rank order in fp32 and rounded once. Runs are deterministic, with no atomic adds into outputs. The exchange is the one of `norm/allreduce_attnres_rmsnorm_h7168_ranks8`: nothing is registered per graph, no flags, no host work. The rank count (4 or 8) is a build parameter.

**Op entry.** `amd_kernels.norm` exports `ergo_boundary_comm` / `prepare_ergo_boundary_comm` (the communicator, keyed by (hidden, world)) and `allreduce_residual_norm_blocker`. Besides shapes and dtypes, the blocker declines the row counts where AITER's custom all-reduce of each partial plus the separate boundary kernel is faster (the tables below), so a caller can take the fused call wherever the blocker returns None.

## Performance

MI350X, graphs of 8-100 distinct input sets, max over ranks, median of 5 alternated rounds, µs per call. The baseline is AITER's custom all-reduce of each partial, then vLLM's Triton `ergo_residual_norm`.

8 ranks:

| M | 1 | 9 | 36 | 72 | 144 | 288 |
|---:|---:|---:|---:|---:|---:|---:|
| with the shared expert: stock | 13.5 | 18.7 | 23.1 | 31.6 | 43.8 | 70.6 |
| with the shared expert: fused | 12.8 | 14.0 | 16.0 | 21.4 | 37.2 | 76.0 |
| branch only: stock | 7.9 | 10.8 | 12.9 | 17.9 | 24.2 | 39.3 |
| branch only: fused | 9.6 | 10.9 | 12.5 | 16.1 | 25.1 | 48.6 |

4 ranks:

| M | 1 | 9 | 36 | 72 | 144 | 288 |
|---:|---:|---:|---:|---:|---:|---:|
| with the shared expert: stock | 13.0 | 18.0 | 25.0 | 37.8 | 58.8 | 104.5 |
| with the shared expert: fused | 16.6 | 18.6 | 23.4 | 32.9 | 59.8 | 120.8 |
| branch only: stock | 7.7 | 10.4 | 14.0 | 20.8 | 31.8 | 56.4 |
| branch only: fused | 8.9 | 10.5 | 13.5 | 19.8 | 34.2 | 65.1 |

On 8 ranks, the two-input call saves one all-reduce: 1.06-1.48x up to 144 rows. On 4 ranks the custom all-reduce is cheaper, so the fused call pays off only from about 18 to 144 rows with the shared expert. A single input only matches the stock pair. From 288 rows, one workgroup per row loses to both. The entry's blocker serves 1-144 rows on 8 ranks and 18-144 on 4, with the shared expert, and 36-72 rows without it.

**End to end.** In vLLM, Ergo with DSpark on MI350X, the post-FFN boundary of every MoE layer:
- TP8 + EP8: the decode step is 3 % faster at 1 concurrent request and about 1 % faster elsewhere.
- TP4 + EP4 (one server on 4 GPUs), AgentX (tok/s/GPU @ P90 tok/s/user): c8 9,947 @ 152.2 -> 10,008 @ 159.7; c14 15,044 @ 106.1 -> 15,410 @ 113.0; c16 within noise. With the boundary reducing, the shared expert also runs on a second stream.
- GSM8K: 98.5 % (TP4, 400 questions).

## Tests

```bash
python3 -m pytest tests/norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8 -q   # 8 GPUs, 4- and 8-rank cases
python3 -m pytest tests/norm/ergo_boundary_common -q                           # 8 GPUs, 8 and 4 ranks
HIP_VISIBLE_DEVICES= python3 -m pytest tests/test_entry_convention.py tests/test_op_entries.py -q
PYTHONPATH=. python3 benchmarks/norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8/benchmark_allreduce.py [--shared] [--ranks 4]
```

On 8 x MI350X (`vllm-rocm` image with FlyDSL 0.5.5):
- `tests/norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8`: 3 passed in 38.96s
- `tests/norm/ergo_boundary_common`: 2 passed in 10.18s
- `tests/test_entry_convention.py`: 38 passed in 5.11s; `tests/test_op_entries.py`: 89 passed in 3.10s

The contract test covers the served row counts with and without the shared expert. It runs eager calls, graph capture and replay with changed inputs, repeated calls (bitwise identical), rank skew and alternating variants. Outputs are checked against `reference.py` (fp64) within one bf16 ulp. The entry test checks the communicator type, the reasons on unserved calls and the result at the smallest and largest served row counts.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
