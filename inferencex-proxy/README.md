# Proxy Submission Package for `SemiAnalysisAI/InferenceX` — MI355X Ergo AgentX Round 15 (`akstack + v3.1 draft-KV + TPX`)

Drop-in follow-up to merged **`SemiAnalysisAI/InferenceX#5737`** (run `50185133846`), improving **all 6/6 shared concurrency points (`c1–c64`)** simultaneously on both throughput per chip and P90 interactivity **and adding 4 new high-envelope points (`c40, c48, c56, c72`)** via `vLLM #72024` separate drafter KV pool (`--draft-kv-pool`) + `K=6` tuning, while remaining 100% compliant with the Amazon Ergo Precision Policy (including `vLLM #75381` FP32 sequence-parallel reduce-scatters).

![MI355X Round 15 vs Current InferenceX #50185133846](pareto_mi355x_new_vs_50185133846.png)

## Published Image (OCI Audited: `43/43` zstd layers, `0` mismatches)
```
docker.io/aigmkt/ergo-vllm-261211:akstack-v31-20261219@sha256:7449c30bac18a1db1c0b4408f89dcf2a8abc3fb5f141726ee10270961ecb04c8
```
- **Base:** `vllm/vllm-openai-rocm:amazon-fmr-ergo-92248b2d@sha256:34f36389e563d228eba6ac325eab1d61bb826b55cdd83f60f8e55cd407d0eb3d` (InferenceX `#5737` production base)
- **`inferact/amd-kernels` overlay (pure Python):** `#50` (merged `f52494c`), `#51` (merged), `#54` (merged, 32K boundary norm), `#56` (`b6a8305`, open/ready), `#57` (`9472132`, open/ready), `#59` (`006bb00`, draft)
- **`vllm-project/vllm` overlay (pure Python, 4 clean patches, 0 file overlap):** `#75261` (`4b7c4f1e`), `#75274` (`ee8bb665`), `#75135` (`18b04f3b`), `#72024` (separate drafter KV pool, `patches/vllm_72024_draft_kv_pool.patch`)

## Official `3600s` AgentX Results (`vultr-mi355x-6`, 8× MI355X, `$1.50/chip/hr` TCO)
| Conc | InferenceX `#5737` (`#50185133846`) | **Round 15 (`akstack + v3.1 + TPX`)** | Δ Tput / Δ FR90 vs `#5737` | TCO (`tok/$`) | Official B300 (`#48714534532`) | vs B300 |
|---:|---:|---:|---:|---:|---:|---:|
| **`c72`** | *(new)* | **`46,661.0 @ 59.43`** | **NEW (+5.7% peak)** | **111.99M** (`1.19×` GB300) | *(peak `c64` 41,939 @ 51.44)* | **+11.3% / +15.5%** |
| **`c64`** | `44,140.4 @ 60.41` | **`46,059.5 @ 69.62`** | **+4.3% / +15.2%** | **110.54M** (`1.17×` GB300) | `41,939.3 @ 51.44` | **+9.8% / +35.3%** |
| **`c56`** | *(new)* | **`42,056.5 @ 93.01`** | **NEW** | **100.94M** (`> GB300 peak`) | *(exceeds B300 `c64`)* | **+0.3% / +80.8%** |
| **`c48`** | *(new)* | **`38,657.8 @ 107.54`** | **NEW** | **92.78M** | — | — |
| **`c40`** | *(new)* | **`33,200.3 @ 136.60`** | **NEW** | **79.68M** | — | — |
| **`c32`** | `28,880.8 @ 142.38` | **`28,970.1 @ 145.65`** | **+0.3% / +2.3%** | **69.53M** | `27,618.3 @ 110.51` | **+4.9% / +31.8%** |
| **`c16`** | `14,231.8 @ 245.25` | **`14,374.0 @ 248.68`** | **+1.0% / +1.4%** | **34.50M** | `13,613.0 @ 173.81` | **+5.6% / +43.1%** |
| **`c8`**  | `7,831.7 @ 308.50`  | **`8,067.0 @ 329.98`**  | **+3.0% / +7.0%** | **19.36M** | `7,284.9 @ 221.61`  | **+10.7% / +48.9%** |
| **`c4`**  | `4,607.2 @ 395.72`  | **`4,828.5 @ 407.18`**  | **+4.8% / +2.9%** | **11.59M** | `4,110.0 @ 267.40`  | **+17.5% / +52.3%** |
| **`c1`**  | `3,557.4 @ 502.23`  | **`3,748.0 @ 564.62`**  | **+5.4% / +12.4%**| **9.00M**  | `2,625.7 @ 293.52`  | **+42.7% / +92.4%** |

- **GSM8K (1,319q, real `K=6` block rejection, `c64` + `--draft-kv-pool --draft-kv-pool-cache-fraction 5.3` + `--enable-batch-sharded-sampling`):** **`1,287 / 1,319 = 97.57%`** (`truncated=0`, `wall=70s`, `29.11M` target KV tokens).
- **Preemptions:** `0` across all 10 points (`51,405` completed requests).

## Files to Copy into `SemiAnalysisAI/InferenceX`
1. `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/ergo/vllm/mi355x-fp4-mtp/agentic.yaml`
2. Update `ergo-fp4-mi355x-vllm-agentic-dspark-amd-kernels` in `inferencex-e2e/configs/amd-master.yaml` from `amd-master-ergo-snippet.yaml` (or re-tag under `vllm/vllm-openai-rocm` once Inferact approves)
3. Append `perf-changelog-snippet.yaml` to `inferencex-e2e/perf-changelog.yaml` (replacing `TBD` with the InferenceX PR number)

## Upstream / InferenceX `J4` Checklist
- [x] `inferact/amd-kernels#50` (merged `f52494c`)
- [x] `inferact/amd-kernels#51` (merged)
- [x] `inferact/amd-kernels#54` (merged)
- [ ] `inferact/amd-kernels#56` (open, ready for review)
- [ ] `inferact/amd-kernels#57` (open, ready for review)
- [ ] `inferact/amd-kernels#59` (open draft)
- [ ] `vllm-project/vllm#74744` (open, ready for review — carries Ergo FP32 reduce-scatter fix)
- [ ] `vllm-project/vllm#75261`, `#75274`, `#75135` (open drafts)
- [ ] `vllm-project/vllm#72024` (separate drafter KV pool `--draft-kv-pool`, backported in `patches/vllm_72024_draft_kv_pool.patch`)
- [ ] Inferact maintainer approval for pinned overlay image + matching `recipes/models/Amazon-FMR/Ergo.yaml` update (if submitting before all PRs land in nightly)
