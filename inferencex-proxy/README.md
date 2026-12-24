# SemiAnalysis InferenceX / AgentX Proxy Submission Package — MI355X Round 17 (Stage A HBM + Stage B Phase 2 Mooncake DDR5)

![MI355X Round 17 + Phase 2 Mooncake vs Best InferenceX MI355X, B300 & GB300 — Total Throughput per Chip](pareto_mi355x_r17_vs_best.png)

![MI355X Round 17 + Phase 2 Mooncake vs Best InferenceX MI355X, B300 & GB300 — Total Tokens per $1 TCO](pareto_mi355x_r17_vs_best_tco.png)

![MI355X Optimization Progression — Initial CI -> #5737 CI -> Round 16+MC -> Round 17 + Phase 2 Mooncake](pareto_mi355x_r17_progression.png)

Drop-in proxy submission package updating merged **`SemiAnalysisAI/InferenceX#5737`** (CI `#50185133846`) with **MI355X Round 17**, unifying **`mawong-amd`'s Dec 23 PR stack** ([`andyluo7/ergo#5#issuecomment-7974691551`](https://github.com/andyluo7/ergo/pull/5#issuecomment-7974691551)) and our **Phase 2 Staged Unpinned Mooncake DDR5 stack** (`2.64 TiB` DDR5, `0.02–0.04 GiB` GTT/GPU).

## Pre-Built, Audited Docker Image (Ready for Immediate Option 2 Submission)

- **Image (pinned immutable digest):**
  ```
  docker.io/aigmkt/ergo-vllm-261211:round17-20261224@sha256:c3eb60a8f82a66b6c776fce981358453e4ad4237e0ccb0ff3d394fbc9e657390
  ```
  *(also tagged `:latest`)*
- **OCI / Enroot-Pyxis (`vllm#73556`) audit:** `application/vnd.oci.image.manifest.v1+json`, **`37/37` layers verified `zstd -> zstd`, `0` mediaType/magic mismatches**.
- **Base image:** `docker.io/vllm/vllm-openai-rocm:nightly-c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247` (`sp_reduce_scatter_fp32` already upstream, 100% Amazon Ergo Precision Policy compliant).

## Official `3600s` AgentX Results (`vultr-mi355x-6`, 100% Precision Policy Compliant)

| Stage | Conc | Total tok/s/GPU (vs `#5737` / B300) | TCO (`M tok/$` @ `$1.50/hr`) | Out tok/s/GPU | `FR90` (vs `#5737` / B300) | `ITL90` (`ms`) | TTFT p50/p90 (`ms`) | KV Hit (`HBM + DDR5`) | OK / Err / Pre |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage A (HBM)** | **`c1`** | **3,924.7** (`+10.3%` / `+49.5%`) | **9.42M** | 23.5 | **624.44** (`+24.3%` / `+112.7%`, `> GB300 vLLM`) | 1.59 | 152 / 355 | 98.19% | 342 / 0 / 0 |
| **Stage A (HBM)** | **`c4`** | **4,906.2** (`+6.5%` / `+19.4%`) | **11.77M** | 33.8 | **514.98** (`+30.1%` / `+92.6%`) | 1.90 | 108 / 306 | 97.31% | 747 / 0 / 0 |
| **Stage A (HBM)** | **`c8`** | **8,434.2** (`+7.7%` / `+15.8%`) | **20.24M** | 58.3 | **419.99** (`+36.1%` / `+89.5%`) | 2.30 | 155 / 357 | 97.54% | 1,445 / 0 / 0 |
| **Stage A (HBM)** | **`c16`** | **14,671.4** (`+3.1%` / `+7.8%`) | **35.21M** | 94.3 | **343.12** (`+39.9%` / `+97.4%`, `> GB300 c14`) | 2.82 | 347 / 869 | 97.20% | 2,713 / 0 / 0 |
| **Stage A (HBM)** | **`c32`** | **30,938.4** (`+7.1%` / `+12.0%`) | **74.25M** | 182.0 | **199.62** (`+40.2%` / `+80.6%`, `> GB300 c96/c36`) | 4.75 | 295 / 787 | 97.37% | 4,865 / 0 / 0 |
| **Stage A (HBM)** | **`c48`** | **40,663.0** (`+1.5%` R16) | **97.59M** (`> GB300 peak`) | 265.4 | **132.26** (`+12.3%` R16) | 7.28 | 290 / 774 | 97.15% | 7,409 / 0 / 0 |
| **Stage A (HBM)** | **`c64`** | **50,043.7** (`+13.4%` / **`+19.3%`**) | **120.10M** (`1.80×` B300) | 362.8 | **88.31** (**`+46.2%`** / **`+71.7%`**) | 10.90 | 324 / 989 | 96.45% | 10,524 / 0 / 0 |
| **Stage A (HBM)** | **`c80`** | **54,045.4** (`+22.4%` / `+28.9%`) | **129.71M** (`1.36×` GB300) | 431.6 | **69.50** (`+33.7%` vs R16 c80) | 13.62 | 549 / 1,705 | 95.80% | 12,117 / 0 / 0 |
| **Stage B (Mooncake)** | **`c80 MC`** | **53,802.1** (`+21.9%` / `+28.3%`) | **129.13M** (`1.35×` GB300) | 429.5 | **70.49** (`+1.0` vs HBM c80) | 13.54 | 1,030 / 2,367 | **96.21%** (`94.31+1.90`) | 12,052 / 0 / 0 |
| **Stage B (Mooncake)** | **`c96 MC`** | **57,139.0** (`+29.4%` / `+36.2%`) | **137.13M** (`1.43×` GB300) | 456.6 | **57.32** (`> GB300 SGL c56 53.2`) | 16.73 | 1,206 / 3,763 | **96.03%** (`91.51+4.52`) | 13,024 / 0 / 0 |
| **Stage B (Mooncake)** | **`c112 MC`** | **59,911.2** (**PEAK**; `+42.9%` B300) | **143.79M** (**`1.50×` GB300, `2.15×` B300**) | **484.4** | **49.47** (`99%` GB300 vLLM peak on 8 GPUs!) | 19.41 | 1,823 / 7,350 | **95.78%** (`87.33+8.46`) | 13,933 / 0 / 0 |
| *Stage B (optional)* | *`c128 MC`* | *59,335.4* | *142.41M* (`1.20M out/$`) | ***500.0*** | *46.70* | 20.54 | 2,495 / 14,161 | **95.41%** (`80.87+14.54`) | 14,279 / 0 / 0 |

*`103,450` completed requests across all 12 official `3600s` runs with **`0` errors** and **`0` preemptions**.*

## Real-DSpark (`K=6` Block Rejection) 400q GSM8K Accuracy Gates (`0` truncated)

- **Gate A (`c1–c32` Stage A config:** `--monokernel` + `ring_expert_copies: 8` + `ergo_relu2_row_skip` + `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + peer-pull Ulysses): **`393 / 400 = 98.25%`** (`38s` wall)
- **Gate B Pass 1 (`c64–c128` Stage A+B config:** live EPLB `lpt_2d` [`0` redundant experts] + `--draft-kv-pool 4.5` + `2.64 TiB` Mooncake DDR5, fresh): **`391 / 400 = 97.75%`** (`54s` wall)
- **Gate B Pass 2 (100% forced DDR5 reload** after `POST /reset_prefix_cache?reset_external_cache=false`): **`394 / 400 = 98.50%`** (`31s` wall, `lookup_exists = 0.133 ms` avg)

## Drop-In Files for `SemiAnalysisAI/InferenceX`

- [`inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/ergo/vllm/mi355x-fp4-mtp/agentic.yaml`](inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/ergo/vllm/mi355x-fp4-mtp/agentic.yaml) — Contains both **Stage A (`override_tp8_amdk_c1..c80`)** and **Stage B (`override_tp8_amdk_mc_c80..c128`)** with native `srt-slurm` schema 2 `services: [mooncake-master]` + embedded `330GB × 8` DDR5 preamble.
- [`inferencex-e2e/configs/amd-master-ergo-snippet.yaml`](inferencex-e2e/configs/amd-master-ergo-snippet.yaml) — Matrix entries for both Stage A and Stage B pinned to `docker.io/aigmkt/ergo-vllm-261211:round17-20261224@sha256:c3eb60a8f82a66b6c776fce981358453e4ad4237e0ccb0ff3d394fbc9e657390`.
- [`inferencex-e2e/perf-changelog-snippet.yaml`](inferencex-e2e/perf-changelog-snippet.yaml) — Changelog entry.
- [`patches/`](patches/) & [`Dockerfile.overlay`](Dockerfile.overlay) — Complete build manifest (`MANIFEST.md`) and Phase 2 Mooncake scripts.

## Upstreaming Paths (Option 1 vs Option 2)

- **Option 2 (Immediate drop-in PR to `SemiAnalysisAI/InferenceX`):** Copy the 3 files under `inferencex-e2e/` into a branch of `SemiAnalysisAI/InferenceX` and open the PR pointing directly at our audited image `docker.io/aigmkt/ergo-vllm-261211:round17-20261224@sha256:c3eb60a8f82a66b6c776fce981358453e4ad4237e0ccb0ff3d394fbc9e657390`. You can submit Stage A (`c1–c80` HBM) alone or Stage A + Stage B (`c80–c112` Mooncake DDR5) together.
- **Option 1 (Pure upstream nightly image):**
  - **Stage A (`c1–c80` HBM):** All 28 upstream PRs already exist (`18` open in `vllm-project/vllm` — `#75913` was folded into `#76943` — `9` open in `Inferact/amd-kernels`, `ROCm/aiter#9624`). Once merged into a vLLM ROCm nightly, swap only `image:` in `amd-master.yaml`.
  - **Stage B (`c80–c112` Mooncake DDR5):** Requires **3 new `vllm-project/vllm` PRs** built from [`patches/`](patches/):
    1. ROCm staged `hipMemcpyBatchAsync` SDMA host staging in `mooncake_store/store_service.py` (`write_store_service_v3.py`; complements NVIDIA CUDA `#74280`).
    2. 2-stage hybrid lookup + `lookup_one_namespace` + `lookup_from_local_hit` + local `preferred_segment` + `--draft-kv-pool` composition (`patch_vllm_mooncake_r17.py`).
    3. Scheduler `async_kv_waiting` non-blocking prefetch & HoL graduation under `prefill_schedule_interval > 1` (`patch_vllm_scheduler_p2_r17.py`).
