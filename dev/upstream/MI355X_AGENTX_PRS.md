# Upstream PR Roadmap: MI355X Wave 5 Precision-Compliant AgentX Perf

Target charts (**100% compliant** with `Amazon Ergo Precision Policy` + `#5547` strict BF16-Q rule, official `3600s`, `w=10`, `K=8 AL=4.28`):
- **Throughput Pareto:** [`agentx/pareto_mi355x_vs_b300_compliant.png`](../../agentx/pareto_mi355x_vs_b300_compliant.png) (`91.3%–98.3%` `tot/GPU`, `92.4%–106.1%` `fr_p90` vs Official B300 `#48714534532` at `c16/c32/c64`)
- **TCO Pareto:** [`agentx/pareto_mi355x_vs_b300_tco_compliant.png`](../../agentx/pareto_mi355x_vs_b300_tco_compliant.png) (`1.38×–1.69×` Total Tokens per `$1` TCO vs Official B300 across `c1–c64`)
- **Wave 5 Benchmark & Accuracy Summary:** [`dev/round13/README.md`](../round13/README.md) (400q GSM8K greedy live `K=8`: `392/400 = 98.00%`, `truncated=0`)

---

## Priority Flag: Dependencies on Haichen's (`haic0`) Open PRs

| Priority | PR | Status | Why Wave 5 Depends On It |
|---|---|---|---|
| **P0 — MUST MERGE** | [vllm#74374](https://github.com/vllm-project/vllm/pull/74374) — `[ROCm][Attention] Use AITER FlashAttention for gfx950 long prefills` | **OPEN** | **Required for strict BF16-Q policy compliance & prefill speed:** honors `--attention-config '{"disable_flashinfer_q_quantization":true}'` in `ROCM_AITER_UNIFIED_ATTN` and adds long-prefill FlashAttention (`8,192` / `6,144` thresholds, BF16 Q over dequantized FP8 KV). Coordinates directly with our [vllm#74420](https://github.com/vllm-project/vllm/pull/74420) (`RocmAiterUnifiedAttentionMetadata`). |
| **P0 — MUST MERGE** | [vllm#71955](https://github.com/vllm-project/vllm/pull/71955) — `[ROCm][Perf] Fuse Ergo rank-local MXFP4 MoE and expert RMSNorm` | **OPEN** | **Required for routed-expert speed:** wires merged `Inferact/amd-kernels#30` (`ergo_rank_local_moe`) into `vllm/models/ergo/amd/moe.py` for `1–1,024` rows/rank. *(Once merged, our follow-up **V-10** will extend it to prefill sizes `<= 32,767` + MXFP8 mid-size calls.)* |
| *(Not needed)* | [vllm#71956](https://github.com/vllm-project/vllm/pull/71956) & [vllm#71957](https://github.com/vllm-project/vllm/pull/71957) | **OPEN** | DP8+EP8-only — **NOT required** for the TP8+EP8 / TP4+EP4 Wave 5 AgentX frontier. |

*(Foundation [vllm#71245](https://github.com/vllm-project/vllm/pull/71245) from `haic0` is already **MERGED** on `2026-12-14`.)*

---

## 1. Already Merged Foundations (Zero Action Needed)

| Repo | PR | Status | Role |
|---|---|---|---|
| `Inferact/amd-kernels` | [#30](https://github.com/Inferact/amd-kernels/pull/30) — Gate-only ReLU² MXFP4 experts + per-expert output RMSNorm (`E32/E64`) | **MERGED** | Core routed-expert kernel (`c1–c64`); included in tag `v20261214.02+a275fea` |
| `Inferact/amd-kernels` | [#42](https://github.com/Inferact/amd-kernels/pull/42) — Fused all-reduce + Ergo sublayer boundary (4 & 8 ranks) | **MERGED** | Fused `AR+norm` (`<= 144` rows; 100% of `c1–c32`); included in tag `v20261214.02+a275fea` |
| `Inferact/amd-kernels` | [#31](https://github.com/Inferact/amd-kernels/pull/31) — Fused EP8 ReLU² MoE | **MERGED** | Optional DP8+EP8 path; included in tag `v20261214.02+a275fea` |
| `ROCm/aiter` | [#9621](https://github.com/ROCm/aiter/pull/9621) — Ergo TP4/TP8 BF16 GEMM configs for `gfx950` | **MERGED** | `1.18–1.71×` on Ergo BF16 projections (`shared_up`, `router`, `wqkv`, `wo/sh_dn`) |
| `vllm-project/vllm` | [#71245](https://github.com/vllm-project/vllm/pull/71245) — Add Amazon-FMR Ergo on ROCm (`vllm/models/ergo/amd/`) | **MERGED** | AMD Ergo model foundation |

---

## 2. Our Wave 5 PRs — Rebased on Latest `main` (`57701430bf`)

> Because `vllm-project/vllm` `main` already hosts FlyDSL attention kernels in `vllm/v1/attention/ops/flydsl_kernels/` (alongside `gqa_verify.py` and `buffer_utils.py`), both Wave 5 FlyDSL attention kernels (`gqa_verify_hd128.py` and `gqa_dspark_hd128.py`) were rebased **directly onto `vllm-project/vllm` `main`** with **zero `amd-kernels` dependency**.

### Opened Today (`2026-12-14`) & Previously Opened

| ID | Repo & PR | Status | Haichen Dep? | Role & Measured Impact |
|---|---|---|---|---|
| **A-2** | [ROCm/aiter#9729](https://github.com/ROCm/aiter/pull/9729) — `gfx950` unified attention: `BF16-Q + FP8-KV` in Gluon, `split_rebalance`, and SWA BF16 occupancy (`SW_GEQ_256.Q_GEQ_2`) | **OPEN** | None | **P0** — 48 SWA BF16 layers `1.50×` at `c32`, `1.75×` at `c64` (`4.69 TB/s`); Gluon BF16-Q fallback `2.08–2.56×` |
| **V-11a** | [vllm#74420](https://github.com/vllm-project/vllm/pull/74420) — FlyDSL length-balanced BF16-Q `gqa_verify_hd128` (FP8 KV) + mixed decode/prefill split (`rocm_aiter_unified_attn.py`) | **OPEN** | Coordinates with `#74374` | **P0** — 16L Global FP8-KV verify `~5.0 ms -> 1.23/2.00/3.03 ms` (`B=16/32/48`, saves `-3.0` to `-4.3 ms/step`); `2.2–2.7×` mixed decode+prefill |
| **V-11b** | [vllm#74421](https://github.com/vllm-project/vllm/pull/74421) — FlyDSL length-balanced BF16-KV `gqa_dspark_hd128` (SW causal & non-causal) + `gfx950` Triton `BLOCK_M=64` fallback | **OPEN** | None | **P0** — 5L DSpark draft `1.57–2.1 ms -> 0.65/0.85 ms` (`B=36/48`, saves `-0.9` to `-1.3 ms/step`, `+1,043 tot/GPU` at `c64`) |
| **V-1** | [vllm#73156](https://github.com/vllm-project/vllm/pull/73156) — `[DBO] All-reduce overlap with expert parallelism on one DP rank` | **OPEN** | None *(coord. `#72854`)* | **P0** — Enables `--enable-dbo` on TP8+EP8 / TP4+EP4 (`+21.5% / +45%` at `c64`) |

### Rebased on `vllm` `main` (`57701430bf`), `ruff`-Clean & Pushed — Ready to Click Open

*(Hit GitHub's rapid PR-creation rate limit on `vllm-project/vllm` immediately after creating `#74420` and `#74421`; both branches are pushed and 1-click ready below.)*

| ID | Pushed Branch (`andyluo7/vllm`) | 1-Click Open URL | Haichen Dep? | Role & Measured Impact |
|---|---|---|---|---|
| **V-9** | `perf/rocm-ergo-compile-relu2-norm` (`3f41db6100`) | https://github.com/vllm-project/vllm/compare/main...andyluo7:vllm:perf/rocm-ergo-compile-relu2-norm | **None** | **P0** — `@support_torch_compile` on `vllm/models/ergo/amd/model.py`, maskless `EVEN_HIDDEN` `_residual_norm_kernel` (`num_warps=8`, `1.14–1.18×` prefill), fused `ergo_amd_relu2_inplace` |
| **V-8** | `perf/rocm-ergo-fused-boundary-shared-ar` (`8548b6d970`) | https://github.com/vllm-project/vllm/compare/main...andyluo7:vllm:perf/rocm-ergo-fused-boundary-shared-ar | **None** *(complementary to `#71955`; needs `AMD_KERNELS_TAG` bump & `#73156` for full runtime)* | **P0** — Wires merged `amd-kernels#42` fused boundary (`<= 144` rows) + zero-alloc persistent-buffer `OVERLAP_SHARED_AR=1` (prefill DBO `comm_stream`: `+13–22.4%`, eliminates `162.6 ms` RCCL bubble & 16 GiB `record_stream` pinning; decode `aux_stream`: `-1.35 ms/step` at `B=48`) |

### Remaining Follow-Up PRs (After Dependencies Above Merge)

| ID | Target Repo & Proposed PR | Depends On | Priority & Role |
|---|---|---|---|
| **V-6** | `vllm-project/vllm`: Bump `AMD_KERNELS_TAG` in `docker/Dockerfile.rocm` from `v20261207.03+84f1871` → `v20261214.02+a275fea` | None (1-line infra PR) | **P0** — Pulls merged `amd-kernels#30/#31/#42` into upstream vLLM ROCm CI & Docker images |
| **V-10** | `vllm-project/vllm`: Extend `ergo_rank_local_moe` (`amd-kernels#30`) in `vllm/models/ergo/amd/moe.py` from `1,024` rows up to prefill sizes (`<= 32,767` tokens) + MXFP8 mid-size calls + zero MoE Triton JIT | **`vllm#71955`** (`haic0`) | **P0** — Cuts `16K` prefill MoE `2.97 -> 2.14 ms` |
| **V-3** | [vllm#49170](https://github.com/vllm-project/vllm/pull/49170) (`a-sidorova`, **OPEN**) — Warmup for `ROCM_AITER_UNIFIED_ATTN` | Already OPEN | **P0** — Eliminates mid-serving Triton JIT stalls (add BF16-Q warmup coverage once `#74374` + `#49170` merge) |
| **AK-5 + V-12** | `Inferact/amd-kernels` (`amd_kernels/decoder/`) + `vllm` bridge: Ergo FlyDSL MoE-layer monokernel (`--monokernel`, TP8+EP8 & TP4+EP4, `s <= 16`) | `vllm#71955` | **P1** — High-interactivity `c1–c8` TP8 & `c6–c14` TP4 (`+23.3%` `c1` decode) |
| **IX-1** | `SemiAnalysisAI/InferenceX` AgentX recipes (staged in proxy PR [andyluo7/ergo#2](https://github.com/andyluo7/ergo/pull/2)) | Upstream image (or temporary `aigmkt/ergo-vllm-261211:latest` `sha256:212fb4e1...`) | Wave 5 `c1–c64` recipes (split decode CUDA graph capture `72 reqs / 1024 toks`, graph-aligned `MAX_SEQS`/`MBT`/`psi`/`DBO`) |

---

## 3. Amazon Ergo Precision Policy Compliance Verification

Audited line-by-line against `Amazon Ergo Precision Policy` (`[final draft]` PDF) **and** the stricter `#5547` BF16-Q attention-query rule:

| Policy Component | Rule | Wave 5 MI355X Status |
|---|---|---|
| Attention QKV/O & dense L0 FFN weights | Native BF16 | **BF16** (`ROCm/aiter#9621`) ✅ |
| Shared expert weights & activations | MXFP8 or BF16 | **BF16** ✅ |
| MoE weights | Native MXFP4 | **Native MXFP4** (`Amazon-FMR/Ergo`) ✅ |
| MoE activations | MXFP8 or W4A8 (no W4A4) | **MXFP8** (`amd-kernels#30` + AITER) ✅ |
| MoE EP combine & all chip-to-chip reductions | Native BF16 input, FP32 accum | **BF16 -> FP32** (`amd-kernels#42` & native RCCL; no quick-reduce quant) ✅ |
| Main KV cache — 16 global layers | BF16 or FP8 | **FP8 e4m3** ✅ |
| Main KV cache — 48 sliding-window layers | BF16 only (no FP4/FP8) | **BF16** (`--kv-cache-dtype-skip-layers sliding_window`) ✅ |
| Attention Query (`Q`) (`#5547` rule) | BF16 only (no FP8 Q quant) | **Strict BF16 Q** across all 64+5 layers (`gqa_verify_hd128` uses `mfma_f32_16x16x32_bf16` + exact `cvt_scalef32_pk_bf16_fp8`, `gqa_dspark_hd128` BF16 Q/KV, Gluon BF16 Q, FA BF16 Q) ✅ |
| Embedding / LM head / Router / Norms | Native FP32 / BF16 | **Native** ✅ |
| Draft model (`Ergo-dspark`) & Draft KV | Native BF16 | **Native BF16** (`gqa_dspark_hd128` BF16 Q & BF16 KV) ✅ |
| EPLB | None or dynamic (no static) | **None** ✅ |
| Speculative decoding & Golden AL | Native DSpark, Golden AL | **Native DSpark**, `K=8 AL=4.28` (`3600s` AgentX) + live `K=8` GSM8K `392/400 = 98.00%` ✅ |
