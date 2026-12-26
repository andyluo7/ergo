# SemiAnalysis InferenceX / AgentX Proxy Submission Package — MI355X Round 18 (Stage A HBM + Stage B `2 TiB` Phase 2 Mooncake DDR5)

![MI355X Round 18 + Phase 2 Mooncake vs Best InferenceX MI355X, B300 & GB300 — Total Throughput per Chip](pareto_mi355x_r18_vs_best.png)

![MI355X Round 18 + Phase 2 Mooncake vs Best InferenceX MI355X, B300 & GB300 — Total Tokens per $1 TCO](pareto_mi355x_r18_vs_best_tco.png)

![MI355X Optimization Progression — Initial CI -> #5737 CI -> Round 17+MC -> Round 18 + Phase 2 Mooncake](pareto_mi355x_r18_progression.png)

Drop-in proxy submission package updating merged **`SemiAnalysisAI/InferenceX#5737`** (CI `#50185133846`) with **MI355X Round 18**, incorporating all feedback from `@mawong-amd`'s Dec 25 notes ([`andyluo7/ergo#6#issuecomment-8058134802`](https://github.com/andyluo7/ergo/pull/6#issuecomment-8058134802)) on top of our **Phase 2 Staged Unpinned Mooncake DDR5 stack** (`2.0 TiB` DDR5, `0.02–0.04 GiB` GTT/GPU, `max_num_inflight_kv_loads=12`).

## Pre-Built, Audited Docker Image (Ready for Immediate Option 2 Submission)

- **Image (pinned immutable digest):**
  ```
  docker.io/aigmkt/ergo-vllm-261211:round18-20261226@sha256:186d1c5fa6a8408bba89b2cd1918ad53fdea88046d11f2af59ff62eb5f3dd351
  ```
  *(also tagged `:latest`)*
- **OCI / Enroot-Pyxis (`vllm#73556`) audit:** `application/vnd.oci.image.manifest.v1+json`, **`37/37` layers verified `zstd -> zstd`, `0` mediaType/magic mismatches**.
- **Base image:** `docker.io/vllm/vllm-openai-rocm:nightly-c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247` (`sp_reduce_scatter_fp32` already upstream, 100% Amazon Ergo Precision Policy compliant).

## Official `3600s` AgentX Results (`vultr-mi355x-6`, 100% Precision Policy Compliant)

| Stage | Conc | Total tok/s/GPU (vs `#5737` / B300) | TCO (`M tok/$` @ `$1.50/hr`) | Out tok/s/GPU | `FR90` (vs `#5737` / B300) | `ITL90` (`ms`) | TTFT p50/p90 (`ms`) | KV Hit (`HBM + DDR5`) | OK / Err / Pre |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage A (HBM)** | **`c1`** | **3,928.4** (`+10.4%` / `+49.6%`) | **9.43M** | 23.6 | **636.00** (`+26.6%` / `+116.7%`, **`> GB300 SGL 634.1`**) | 1.57 | 142 / 329 | 98.17% | 346 / 0 / 0 |
| **Stage A (HBM)** | **`c4`** | **5,204.3** (`+13.0%` / `+26.6%`) | **12.49M** | 35.1 | **515.35** (`+30.2%` / `+92.7%`) | 1.87 | 101 / 258 | 97.44% | 767 / 0 / 0 |
| **Stage A (HBM)** | **`c8`** | **8,491.3** (`+8.4%` / `+16.6%`) | **20.38M** | 58.5 | **433.70** (`+40.6%` / `+95.7%`) | 2.25 | 147 / 332 | 97.56% | 1,448 / 0 / 0 |
| **Stage A (HBM)** | **`c16`** | **14,680.4** (`+3.2%` / `+7.8%`) | **35.23M** | 94.4 | **354.71** (`+44.6%` / `+104.1%`, `> GB300 c14`) | 2.73 | 329 / 810 | 97.19% | 2,716 / 0 / 0 |
| **Stage A (HBM)** | **`c32`** | **31,147.8** (`+7.8%` / `+12.8%`) | **74.75M** | 183.5 | **214.38** (`+50.6%` / `+94.0%`, `> GB300 c96/c36`) | 4.45 | 279 / 759 | 97.38% | 4,880 / 0 / 0 |
| **Stage A (HBM)** | **`c48`** | **42,310.8** (`+4.1%` R17, `> GB300 c160`) | **101.55M** (`> GB300 peak`) | 276.5 | **158.89** (`+20.1%` R17) | 6.06 | 247 / 676 | 97.18% | 7,709 / 0 / 0 |
| **Stage A (HBM)** | **`c64`** | **53,849.7** (`+22.0%` / `+28.4%`) | **129.24M** (`1.93×` B300) | 382.2 | **106.15** (`+75.7%` / `+106.4%`) | 9.09 | 273 / 837 | 96.56% | 10,969 / 0 / 0 |
| **Stage A (HBM)** | **`c80`** | **57,405.5** (`+30.1%` / `+36.9%`) | **137.77M** (`1.44×` GB300) | 455.2 | **77.35** (`+11.3%` R17) | 12.22 | 468 / 1,631 | 95.78% | 12,702 / 0 / 0 |
| **Stage B (2 TiB MC)** | **`c96`** | **61,646.0** (`+39.7%` / `+47.0%`) | **147.95M** (`1.55×` GB300) | 491.5 | **69.63** (`+21.5%` R17, `+30.9%` GB300 SGL) | 13.77 | 986 / 2,485 | **95.98%** (`91.79 + 4.19`, `2.74 TB`) | 13,887 / 0 / 0 |
| **Stage B (2 TiB MC)** | **`c112`** | **65,251.9** (`+47.8%` / `+55.6%`) | **156.60M** (`1.64×` GB300) | 518.2 | **57.82** (`+16.9%` R17, `> GB300 SGL c56`) | 16.74 | 1,119 / 4,392 | **95.88%** (`88.65 + 7.23`, `4.99 TB`) | 14,890 / 0 / 0 |
| **Stage B (2 TiB MC)** | **`c128`** | **65,683.7** (**`+8.5%` GB300 vLLM**) | **157.64M** (**`1.65×` GB300 / `2.36×` B300**) | **544.2** | **50.95** (`+9.1%` R17) | 18.92 | 1,312 / 7,504 | **95.38%** (`81.83 + 13.55`, `9.40 TB`) | 15,287 / 0 / 0 |

*`85,601` requests across all 11 official `3600s` runs with **`0` errors** and **`0` preemptions** (all 11 points strictly Pareto-optimal).*

## Real DSpark (`K=6` Block Rejection) 400q GSM8K Accuracy Gates (PASS, `0` truncated)

- **Gate A (`c1–c32` config):** **`392 / 400 = 98.00%`** (`truncated=0`, `33s` wall)
- **Gate B Pass 1 (`c48–c128` config: `ergo_relu2_row_skip=true` + live EPLB `lpt_2d` + `--draft-kv-pool 4.5` + `2 TiB` Mooncake DDR5 `inflight=12`):** **`393 / 400 = 98.25%`** (`truncated=0`, `49s` wall)
- **Gate B Pass 2 (forced 100% DDR5 reload after `POST /reset_prefix_cache?reset_external_cache=false`):** **`392 / 400 = 98.00%`** (`truncated=0`, `17s` wall, `lookup_exists = 0.127 ms` avg)

## Upstream Mooncake / Scheduler PR Status

1. **ROCm staged `hipMemcpyBatchAsync` SDMA host-staging:** [`vllm-project/vllm#77455`](https://github.com/vllm-project/vllm/pull/77455) (open, zero CUDA impact)
2. **Opt-in fast 2-stage hybrid lookup + `lookup_one_namespace` + local `preferred_segment` + `--draft-kv-pool` `pool_id` resolution:** [`vllm-project/vllm#77462`](https://github.com/vllm-project/vllm/pull/77462) (open, zero CUDA impact)
3. **Scheduler `async_kv_waiting` non-blocking prefetch & HoL graduation under `prefill_schedule_interval > 1`:** signed & tested on [`andyluo7/vllm@perf/scheduler-async-kv-waiting-hol`](https://github.com/andyluo7/vllm/tree/perf/scheduler-async-kv-waiting-hol) (`412/412` unit tests + 4/5 exact reproducer; ready to open once `vllm-project/vllm` lifts its temporary collaborator-only PR restriction)

## Contents of This Package

- `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/ergo/vllm/mi355x-fp4-mtp/agentic.yaml` — drop-in Stage A (`override_tp8_amdk_c1..c80`) + Stage B (`override_tp8_amdk_mc_c96..c128`) recipes
- `inferencex-e2e/configs/amd-master-ergo-snippet.yaml` — drop-in `configs/amd-master.yaml` entries pinned to `@sha256:186d1c5fa6a8408bba89b2cd1918ad53fdea88046d11f2af59ff62eb5f3dd351`
- `inferencex-e2e/perf-changelog-snippet.yaml` — ready-to-paste `perf-changelog.yaml` entry
- `Dockerfile.overlay` & `patches/` — complete build manifest (`MANIFEST.md`), `#75278/#77062` bridge (`vllm_relu2_eplb_bridge.patch`), `#70/#82` `a_ring` fix (`amd_kernels_70_82_aring_fix.patch`), `mooncake_config_256g.json`, and Phase 2 Mooncake scripts
