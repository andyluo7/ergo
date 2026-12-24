# Round 17 Build Manifest (`localhost/ergo-r17:latest`)

Unifies `mawong-amd`'s Dec 23 PR stack (`andyluo7/ergo#5#issuecomment-7974691551`) with our Phase 2 Staged Unpinned Mooncake DDR5 stack (`2.64 TiB` DDR5, `0.02–0.04 GiB` GTT/GPU) on top of the official ROCm nightly base.

## 1. Base Image
- `docker.io/vllm/vllm-openai-rocm:nightly-c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247` (`vllm 0.36.0rc1.dev666+gc389fd6fa`, Python 3.14.10, `mooncake_master` pre-installed, `sp_reduce_scatter_fp32` already merged in `vllm/models/ergo/amd/ops/sequence_parallel.py`)

## 2. `Inferact/amd-kernels` (9 PRs merged cleanly onto `main` `3b70bbe` → `9d194d2`, 0 conflicts)
- `#66`, `#67`, `#70`, `#72`, `#80`, `#81`, `#82`, `#86`, `#87`

## 3. `ROCm/aiter#9624` (`568df6198e`, 8 pure CSV/JSON tuning configs — zero C++ rebuild)
- `aiter/configs/model_configs/ergo_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv`
- `aiter/configs/model_configs/ergo_a8w8_blockscale_mxscale_bpreshuffle_untuned_gemm.csv`
- `aiter/configs/model_configs/ergo_bf16_tuned_gemm.csv`
- `aiter/configs/model_configs/ergo_bf16_untuned_gemm.csv`
- `aiter/configs/model_configs/llama70B_bf16_tuned_gemm.csv`
- `aiter/configs/model_configs/muse_spark_open_bf16_tuned_gemm.csv`
- `aiter/configs/model_configs/muse_spark_open_bf16_untuned_gemm.csv`
- `aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8w8_per_token_scale/GEMM-A8W8_PER_TOKEN_SCALE-N=4096-K=8192.json`

## 4. `vllm-project/vllm` (19 pure-Python PRs merged onto `c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247`)
- **All points (14 PRs):** `#75261` (`32d2018f00..462cb46136`), `#75274` (`56a9fa07ea`), `#75359` (`800689cd4d`), `#75670` (`9946ae81e5`), `#75766` (`581a132f4f`), `#75375` (`fbae252b32`), `#75710` (`89a915c81f..2f3a24565f`), `#76270` (`adf46b0e1f`), `#76533` (`b23ded1ea2..f8590a4dd5`), `#76943` (`106d8043e4`), `#74703` (`97346b6e82`), `#74752` (`023bfc8161`), `#75334` (`ba7283c6c5`), `#75913` (`b61449696d`)
- **`c1–c32` (3 PRs):** `#74921` (`8f4365004b`), `#75278` (`65da559bc7`), `#75669` (`dc982ee9a2`)
- **`c64–c128` (2 PRs):** `#77062` (`8bfba0b8bc`, live traffic-following EPLB `lpt_2d`, `0` redundant experts), `#72024` (`cda28da91d`, `--draft-kv-pool`)

## 5. Phase 2 Staged Unpinned Mooncake DDR5 Stack (5 files)
- `../phase2_mooncake/write_store_service_v3.py` (staged `256 MiB` `hipMemcpyBatchAsync` SDMA PUT/GET, `0.02–0.04 GiB` GTT/GPU)
- `patch_vllm_mooncake_r17.py` (`--draft-kv-pool` + `MooncakeStoreConnector` composition, `lookup_one_namespace`, `lookup_from_local_hit`, self-local `preferred_segment`, 2-stage hybrid lookup)
- `patch_vllm_scheduler_p2_r17.py` (`async_kv_waiting` non-blocking prefetch & HoL graduation; gated on `self.connector is not None` so HBM-only runs are untouched)
- `../phase2_mooncake/patch_vllm_scheduler_v5.py` (env-gated `VLLM_STRICT_PREFILL_INTERVAL`, default `0`)

## 6. Reproducible Scripts in This Directory
- `Dockerfile` — overlays `amd_kernels/`, `aiter/`, and the 68 modified `vllm/` files onto `nightly-c389fd6f`
- `run_r17_gsm8k_gates.sh` — 400q real-DSpark (`K=6` block rejection) Gate A (`c1–c32` mono+ring8+rskip: `98.25%`) and Gate B (`c64–c128` live EPLB + dkv + 2-pass forced Mooncake DDR5 reload: `97.75%` → `98.50%`)
- `run_r17_probe.sh` — single-point AgentX harness
- `run_pareto_r17_hbm_3600s.sh` — 8-point official `3600s` Round 17 HBM-only sweep (`c1–c80`)
- `run_pareto_r17_mc_3600s.sh` — 4-point official `3600s` Round 17 + Phase 2 Mooncake DDR5 sweep (`c80–c128`)
