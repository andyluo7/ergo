# Round 13 (Wave 5): 100% BF16-Q Compliant MI355X Reaches >= 91%–107% of Official InferenceX B300 at c16, c32, and c64 (Official 3600s)

## Headline Results vs Official InferenceX B300 (`#48714534532`) & Official MI355X Baseline (`#48932976657`)

All runs use the exact official InferenceX AgentX CI protocol: **`3600s`**, `w=10` warmup/lane, `seed=42`, `semianalysis_cc_traces_weka_062126`, Golden Synthetic Acceptance `K=8, AL=4.28`, **100% Amazon Ergo BF16-Q precision-policy compliant** (`--attention-config '{"disable_flashinfer_q_quantization":true}'`, FP8 KV on 16 global layers only, BF16 SWA & draft KV, MXFP4 routed + MXFP8 activations, native BF16->FP32 all-reduces, no static EPLB).

| Concurrency | Metric | Official B300 (`#48714534532`) | Official MI355X Baseline (`#48932976657`) | **MI355X Wave 5 (100% BF16-Q)** | **`% of B300`** | **vs Old MI355X** |
|---:|---|---:|---:|---:|---:|---:|
| **`c16`** | `tot/GPU` (`tok/s/GPU`) | `13,613.0` | *(TP4 c8: `12,021.7`)* | **`13,377.3`** | **`98.3%`** | `+11.3%` |
| **`c16`** | `out/GPU` (`tok/s/GPU`) | `86.0` | *(TP4 c8: `90.6`)* | **`85.2`** | **`99.0%`** | — |
| **`c16`** | `intv_p90` (`tok/s/user`) | `176.29` | *(TP4 c8: `151.78`)* | **`189.06`** | **`107.2%` (beats B300)** | `+24.6%` |
| **`c16`** | `fr_p90` (`tok/s/user`) | `173.81` | *(TP4 c8: `147.70`)* | **`184.35`** | **`106.1%` (beats B300)** | `+24.8%` |
| **`c32`** | `tot/GPU` (`tok/s/GPU`) | `27,618.3` | `20,201.3` | **`25,529.8`** | **`92.4%`** | **`+26.4%`** |
| **`c32`** | `out/GPU` (`tok/s/GPU`) | `161.1` | `128.4` | **`152.2`** | **`94.5%`** | **`+18.5%`** |
| **`c32`** | `intv_p90` (`tok/s/user`) | `112.86` | `74.87` | **`111.70`** | **`99.0%`** | **`+49.2%`** |
| **`c32`** | `fr_p90` (`tok/s/user`) | `110.51` | `65.45` | **`104.78`** | **`94.8%`** | **`+60.1%`** |
| **`c64`** | `tot/GPU` (`tok/s/GPU`) | `41,939.3` | `15,939.8` | **`38,287.5`** | **`91.3%`** | **`2.40×`** |
| **`c64`** | `out/GPU` (`tok/s/GPU`) | `305.7` | `125.6` | **`286.1`** | **`93.6%`** | **`2.28×`** |
| **`c64`** | `intv_p90` (`tok/s/user`) | `52.51` | `10.97` | **`49.96`** | **`95.1%`** | **`4.55×`** |
| **`c64`** | `fr_p90` (`tok/s/user`) | `51.44` | `10.25` | **`47.52`** | **`92.4%`** | **`4.64×`** |

All three official `3600s` runs completed with **`0` errors** (`c16`: `2,519` reqs, `itl_p50=3.98ms`; `c32`: `4,286` reqs, `itl_p50=5.50ms`; `c64`: `8,451` reqs, `itl_p50=10.98ms`) and **`0` preemptions**.

## Accuracy Verification (400q GSM8K Greedy, `K=8` Live Block Rejection, BF16-Q)

- **`392 / 400 = 98.00%`** (`truncated = 0`, `mean_completion_toks = 361`, live `Mean acceptance length = 5.36`, `wall = 31s`; [`gsm8k_tp8_w11_bf16q_400.summary.txt`](gsm8k_tp8_w11_bf16q_400.summary.txt)).

## Wave 5 Kernel & Runtime Optimizations (`andyluo7/vllm` `ergo/tp4-opt` @ `16c070af8a`)

1. **FlyDSL Length-Balanced Global Verify Attention (`gqa_verify_hd128.py`, `VLLM_ROCM_GQA_VERIFY_HD128=1`):**
   - 100% BF16-Q + FP8-KV compliant FlyDSL kernel length-balanced across `4 * num_cus = 1024` workgroups via a device-side Triton balance map cached once per step across all 16 global layers (with `(is_capturing, map)` guard for FULL CUDA graph capture).
   - Cuts 16-layer 64K-context verify attention from `~5.0 ms` (Gluon) to `1.23 ms` (`B=16`), `2.00 ms` (`B=32`), `3.03 ms` (`B=48`), saving `-3.0 ms` to `-4.3 ms/step`.
2. **FlyDSL Length-Balanced DSpark Sliding-Window Attention (`gqa_dspark_hd128.py`, `VLLM_ROCM_GQA_DSPARK_HD128=1`):**
   - Supports both `causal=True` (Ergo-DSpark draft) and `causal=False` BF16-KV sliding-window (`SW=32768`, `page=16/32/64/128`) attention using 1 wave per KV head, wave-private XOR-swizzled LDS + `ds_read_tr16_b64`, and `mfma_f32_16x16x16bf16_1k`.
   - Verified `max_diff = 0.000488`, `nan = False`; cuts 5-layer DSpark draft attention from `1.57–2.1 ms` (Triton) to `0.65 ms` (`B=36`) / `0.85 ms` (`B=48`), saving `-0.9 ms` to `-1.3 ms/step` (`+1,043 tot/GPU` on `c64` `3600s`!).
3. **Zero-Alloc `OVERLAP_SHARED_AR=1` for Prefill & Decode (`moe.py`, `akr_boundary.py`):**
   - **Prefill (`n > 640`):** Single persistent per-`(device, ubatch_slot)` buffer with in-place `pynccl.all_reduce(dst, out_tensor=dst)` (eliminating `record_stream()` 16 GiB allocator pinning); combined with `--enable-dbo --dbo-prefill-token-threshold 6144`, boosts prefill `+13%` to `+22.4%` (`8K: 33.1K tok/s`, `16K: 35.5K tok/s`, and beats B300 by `1.26×–2.60×` on `200K–400K` cached extends).
   - **Decode (`144 < n <= 640`, FULL CUDA graphs):** Lowered `OVERLAP_SHARED_AR_MIN_ROWS = 144` so `aux_stream` runs `shared_expert` + `AR(shared)` concurrently with `routed_experts` on `main`, saving `-1.35 ms/step` at `B=48`.
4. **Split Decode CUDA Graph Capture + Graph-Aligned Scheduling:**
   - Replaced legacy `max_cudagraph_capture_size: 640` (which capped decode graphs at 512 tokens and caused a `+19.4 ms` eager cliff at `B=57..64`) with `{"max_decode_cudagraph_capture_requests":72,"max_decode_cudagraph_capture_tokens":1024,"max_prefill_cudagraph_capture_tokens":512}` (also freeing `+4.1M` KV cache tokens → `33.1M` total).
   - Graph-aligned `MAX_SEQS` + tuned `(MBT, psi, DBO)` per concurrency:
     - **`c16`:** `MAX_SEQS=6`, `MBT=4096`, `psi=64`, no DBO (no `--enable-batch-sharded-sampling` since `MAX_SEQS < TP=8`).
     - **`c32`:** `MAX_SEQS=16` (`144` rows — 100% inside fused `ergo_boundary_comm`), `MBT=8192`, `psi=32`, `--enable-dbo --dbo-prefill-token-threshold 6144`.
     - **`c64`:** `MAX_SEQS=48`, `MBT=8192`, `psi=22`, `--enable-dbo --dbo-prefill-token-threshold 6144`.

## Docker Image (OCI Format, Enroot/Pyxis `vllm#73556` Verified)

- **Image:** `docker.io/aigmkt/ergo-vllm-261211:latest`
- **Digest:** `sha256:212fb4e1876591e71a781b52df78d57b1337f59fd14de58445cc38cb1361fb91`
- **Manifest:** `application/vnd.oci.image.manifest.v1+json` (`34` zstd + `43` gzip = `77` layers; `0` mediaType/magic-byte mismatches).
