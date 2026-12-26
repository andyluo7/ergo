# Round 18 Build Manifest (`docker.io/aigmkt/ergo-vllm-261211:round18-20261226`)

Incorporates all feedback from `@mawong-amd`'s Dec 25 comment (`andyluo7/ergo#6#issuecomment-8058134802`), pulling the newer upstream PR heads, composing `ergo_relu2_row_skip` (`vllm#75278`) with live traffic-following EPLB (`vllm#77062`) from `c48` through `c128`, resolving the `Inferact/amd-kernels#70/#82` `a_ring` conflict (verified 0.0 bit-exact across `T=16..576`), and tuning Stage B to a `2 TiB` (`256GB × 8`) unpinned Phase 2 Mooncake DDR5 tier with `max_num_inflight_kv_loads=12` and `K=4` (`AL=3.44`) at `c112`/`c128`.

## 0. Pre-Built, Audited Docker Image
- **Pinned immutable digest:** `docker.io/aigmkt/ergo-vllm-261211:round18-20261226@sha256:186d1c5fa6a8408bba89b2cd1918ad53fdea88046d11f2af59ff62eb5f3dd351` (also tagged `:latest`)
- **OCI / Enroot-Pyxis (`vllm#73556`) audit:** `application/vnd.oci.image.manifest.v1+json`, **`37/37` layers verified `zstd -> zstd`, `0` mismatches**.

## 1. Base Image
- `docker.io/vllm/vllm-openai-rocm:nightly-c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247` (`vllm 0.36.0rc1.dev666+gc389fd6fa`, Python 3.14.10, `mooncake_master` pre-installed, `sp_reduce_scatter_fp32` already merged upstream)

## 2. `Inferact/amd-kernels` (9 PRs merged onto `main` `3b70bbe` → `64b53bf`)
- `#66`, `#67`, **`#70` (`3ae7a6e`, sorted decode `257–448` row skip)**, `#72`, **`#80` (`b94180d`, fused-EP shared up projection)**, `#81`, **`#82` (`5d1ed9e`, GEMM2 activations once per workgroup)**, **`#86` (`cbabe3a`, `push_shared` up to 512 rows)**, `#87`
- **Conflict resolution (`amd_kernels_70_82_aring_fix.patch`):** `#82` (`5d1ed9e`) gated its 3-stage `A_STAGES` LDS activation ring on `skip` assuming `nbuf == 0`, whereas `#70` enables `skip` for `nbuf > 0` sorted decode (`257–448` rows). Fixed cleanly via `a_ring = bool(skip and nbuf == 0)` and verified `max_abs_diff = 0.0` (100% bit-exact) on MI355X GPU across `T=16, 56, 72, 128, 216, 256, 320, 448, 576`.

## 3. `ROCm/aiter#9624` (`568df6198e`, 8 pure CSV/JSON tuning configs — zero C++ rebuild)
- `aiter/configs/model_configs/ergo_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv`
- `aiter/configs/model_configs/ergo_a8w8_blockscale_mxscale_bpreshuffle_untuned_gemm.csv`
- `aiter/configs/model_configs/ergo_bf16_tuned_gemm.csv`
- `aiter/configs/model_configs/ergo_bf16_untuned_gemm.csv`
- `aiter/configs/model_configs/llama70B_bf16_tuned_gemm.csv`
- `aiter/configs/model_configs/muse_spark_open_bf16_tuned_gemm.csv`
- `aiter/configs/model_configs/muse_spark_open_bf16_untuned_gemm.csv`
- `aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8w8_per_token_scale/GEMM-A8W8_PER_TOKEN_SCALE-N=4096-K=8192.json`

## 4. `vllm-project/vllm` (all 19 R17 PRs + newer PR heads & 3 additional PRs → `ee9d1d38c8`)
- **Carried from R17:** `#75261`, `#75274`, `#75359`, `#75670`, `#75766`, `#75375`, `#75710`, `#74703`, `#75334`, `#75913`, `#75278`, `#75669`, `#77062`, `#72024`
- **Updated / Added PR heads in R18 (15 commits):**
  - `#76270` (`93f86b3ac1` — prefill chunks last layer sampled rows only; Ulysses + fused-EP on smaller prefill steps)
  - `#76533` (`15623cb607` — warm FP8-KV verify kernel for every request count; decode batches of any row counts on startup-compiled kernels; preserving `#75274` strided-`q` check)
  - `#76943` (`2dfecc86ea` / `8c71da4bdf` — `shared_push` up to 512 rows + fused-EP shared expert up projection inside launch, adapted cleanly to `#77062`'s `(codes, scales)` tuple API)
  - `#74752` (`9cdbc4da7d` — ROCm top-p sampler route up to 128 rows & heavy-bin splitting)
  - `#74921` (`79477b5b31` — `ring_expert_copies` step's table half in one launch)
  - `#77315` (`afecd678c0` — TP8 token embedding without all-reduce)
  - `#75807` (`f8ee2388fb` — DSpark FP32 Markov steps in one launch up to 4 reqs w/ EP + host health word)
  - `#74674` (`f82e94c392` — MRV2 spec decode single-kernel drafted/verified counts, no FP32 logits copy in-place)
- **`#75278` + `#77062` Composition Bridge (`vllm_relu2_eplb_bridge.patch`, commit `ee9d1d38c8`):**
  - `w2_shuffled_to_rows_` transforms each expert `w2[e]` strictly in-place within its contiguous slice without altering shape/scales, so `#77062`'s `slot_labels` live EPLB `expert_rows()` transfers preserve `w2_rows` across ranks identically while permuting router weights so no static slot map is consulted.
  - Updates `relu2_row_skip_refusals()` to allow `enable_eplb=True` whenever `ErgoShardingPlan(vllm_config).fused_ep_min is not None` (and guards `release_slot_labels()` against accidental fallback while `relu2_row_skip` is active). Verified live across **478 EPLB rearrangements** in `c96`/`c112`/`c128` 1-hour runs + **98.25% / 98.00% 400q GSM8K accuracy**.

## 5. Phase 2 Staged Unpinned Mooncake DDR5 Stack (`2 TiB`, `inflight=12`)
- `../phase2_mooncake/write_store_service_v3.py` (staged `256 MiB` `hipMemcpyBatchAsync` SDMA PUT/GET, `0.02–0.04 GiB` GTT/GPU — upstreamed as **`vllm-project/vllm#77455`**)
- `patch_vllm_mooncake_r17.py` (`--draft-kv-pool` + `MooncakeStoreConnector` composition, 2-stage hybrid lookup, `lookup_one_namespace`, local `preferred_segment` — upstreamed as **`vllm-project/vllm#77462`**)
- `patch_vllm_scheduler_p2_r17.py` (`async_kv_waiting` non-blocking prefetch & HoL graduation — branch `andyluo7:perf/scheduler-async-kv-waiting-hol`)
- `../phase2_mooncake/patch_vllm_scheduler_v5.py` (env-gated `VLLM_STRICT_PREFILL_INTERVAL`, default `0`)
- `mooncake_config_256g.json` (`256GB × 8 = 2.0 TiB` unpinned embedded host DDR5)

## 6. Reproducible Scripts in This Directory
- `Dockerfile` — overlays `amd_kernels/`, `aiter/`, and modified `vllm/` onto `nightly-c389fd6f`
- `run_r18_gsm8k_gates.sh` — 400q real-DSpark (`K=6` block rejection) Gate A (`392/400 = 98.00%`) and Gate B (`ergo_relu2_row_skip=true` + live EPLB + `--draft-kv-pool` + 2-pass forced Mooncake DDR5 reload: `393/400 = 98.25%` → `392/400 = 98.00%`, `0` truncated)
- `run_r18_probe.sh` — single-point AgentX harness
- `run_pareto_r18_all_3600s.sh` — full 11-point official `3600s` Round 18 sweep (`c1–c80` HBM + `c96–c128` `2 TiB` Mooncake DDR5)
