# Ergo MXFP4 on 8x MI350X / MI355X: SemiAnalysis AgentX

Results from tuning Ergo for the InferenceX AgentX (agentic coding) benchmark on 8x MI350X and 8x MI355X nodes (TP8 + EP8 and TP4 + EP4).

## Official `3600s` AgentX vs Best InferenceX MI355X (`#50185133846`), B300 (`#48714534532`) & GB300 NVL72 (`#49339952378` + `#49421931868`) — MI355X Round 18 (ReLU² Row Skip + Live EPLB + Newer PR Heads + `2 TiB` Phase 2 Mooncake DDR5, 2026-12-26)

![Pareto, Total Throughput per Chip — MI355X Round 18 + Phase 2 Mooncake vs Best InferenceX MI355X, B300 & GB300](pareto_mi355x_vs_b300_compliant.png)

![Pareto, Total Tokens per $1 TCO — MI355X Round 18 + Phase 2 Mooncake vs Best InferenceX MI355X, B300 & GB300](pareto_mi355x_vs_b300_tco_compliant.png)

![Progression — MI355X Initial CI -> PR #5737 CI -> Round 17+MC -> Round 18 + Phase 2 Mooncake DDR5](pareto_mi355x_progression_r18.png)

**Round 18 (`docker.io/aigmkt/ergo-vllm-261211:round18-20261226@sha256:186d1c5fa6a8408bba89b2cd1918ad53fdea88046d11f2af59ff62eb5f3dd351`, OCI-audited `37/37` `zstd -> zstd` layers, `0` mismatches)** incorporates every recommendation from `@mawong-amd`'s Dec 25 comment ([`andyluo7/ergo#6#issuecomment-8058134802`](https://github.com/andyluo7/ergo/pull/6#issuecomment-8058134802)) on top of our Phase 2 Staged Unpinned Mooncake DDR5 stack (full manifest, patches, and scripts in [`agentx/patches/round18/`](patches/round18/)):

- **What's new in Round 18 over Round 17:**
  1. **`ergo_relu2_row_skip=true` composed with live traffic-following EPLB (`lpt_2d`, `0` redundant experts) from `c48` through `c128` (`vllm_relu2_eplb_bridge.patch`):** `w2_shuffled_to_rows_` transforms each expert `w2[e]` strictly in-place within its contiguous slice, so `vllm#77062`'s `slot_labels` `expert_rows()` transfers preserve `w2_rows` identically across ranks while permuting router rows (`478` live Async EPLB rearrangements verified across `c96–c128` 1-hr runs).
  2. **Unified `Inferact/amd-kernels#70` (`3ae7a6e`, sorted decode `257–448` row skip) + `#82` (`5d1ed9e`, GEMM2 activations once per workgroup at `<= 256` rows) + `#80`/`#86` (`amd_kernels_70_82_aring_fix.patch`):** Cleanly resolved the `#70`/`#82` `A_STAGES` LDS activation ring conflict via `a_ring = bool(skip and nbuf == 0)`, verified **100% bit-exact (`max_abs_diff = 0.0`)** on MI355X GPU across `T=16..576`.
  3. **Newer upstream `vllm` PR heads (`15` commits):** `#76270` (`93f86b3ac1`), `#76533` (`15623cb607`), `#76943` (`8c71da4bdf`, `moe_fused_ep_shared_up` + `shared_push` up to 512 rows), `#74752` (`9cdbc4da7d`, top-p up to 128 rows), `#74921` (`79477b5b31`), **`#77315`** (`afecd678c0`, TP8 vocab embed without AR), **`#75807`** (`f8ee2388fb`, DSpark Markov up to 4 reqs w/ EP + host health word), and **`#74674`** (`f82e94c392`).
  4. **Stage B (`c96–c128`) tuned `2 TiB` (`256GB × 8`) unpinned Phase 2 Mooncake DDR5 tier** (`0.02–0.04 GiB` GTT/GPU, `max_num_inflight_kv_loads=12`, `K=4` [`AL=3.44`] at `c112`/`c128`, `s88` at `c128` fitting cleanly inside `576` CG capture since `88 × 5 = 440 <= 576`).
- **8× MI355X Now Surpasses 32-GPU GB300 NVL72 on BOTH Ends of the Raw Per-Chip Pareto Frontier (and Dominates TCO by `1.65×`!):**
  - **NEW ALL-TIME SINGLE-NODE MI355X PEAK — `c128 MC` (`s88, K=4, 2 TiB` DDR5):** **`65,683.7 tok/s/chip`** (**`157.64M tok/$` TCO**, **`out/g = 544.2 tok/s/chip`**, **`FR90 = 50.95`**, `ITL90 = 18.92 ms`, `KV = 95.38%` [`81.83% HBM + 13.55% MC`, `9.40 TB` reloaded @ `121.2 ms` avg], `15,287` reqs, `0` err / `0` pre) —
    - **`+8.5%` raw per-chip above 32-GPU GB300 NVL72 vLLM `c384` (`60.53K`)** and **`+6.9%` above GB300 NVL72 SGLang `4G c56` (`61.42K`)** on a single 8-GPU node!
    - **`+18.2%` higher output throughput/chip** than GB300 NVL72 SGLang (`544.2` vs `460.3 out/g`; `1.31M out tok/$`)!
    - **`1.65×` (`+64.7%`) GB300 NVL72 peak TCO (`95.72M tok/$`)** and **`2.36×` (`+136.0%`) B300 peak TCO (`66.81M tok/$`)**!
    - **`+56.6%` vs B300 `c64` (`41.94K`)**, **`+48.8%` vs InferenceX MI355X CI `#5737` (`44.14K`)**, and **`+9.6%` vs Round 17 peak (`59.91K`)**!
  - **`c112 MC` (`s80, K=4, 2 TiB` DDR5):** **`65,251.9 tok/s/chip` @ `57.82 FR90`** (**`156.60M tok/$`**, `out/g = 518.2`, `4.99 TB` reloaded @ `107.7 ms`) — **strictly dominates GB300 NVL72 SGLang `4G c56` (`61.42K @ 53.18`) on BOTH throughput (`+6.2%`) AND interactivity (`+8.7%`) AND TCO (`1.64×`)**!
  - **`c96 MC` (`s73, K=6, 2 TiB` DDR5):** **`61,646.0 tok/s/chip` @ `69.63 FR90`** (**`147.95M tok/$`**, `TTFT90 = 2,485 ms`) — also exceeds GB300 NVL72 SGLang peak throughput at **`+30.9%` higher P90 interactivity**!
  - **Stage A HBM-only (`c1–c80`):** **`c1` hits `FR90 = 636.00` (`ITL90 = 1.57 ms`, `TTFT90 = 329 ms`)** — **surpassing even GB300 NVL72 SGLang `TP8 c1` (`634.12`)!** **`c48` (`42.31K @ 158.89 FR90`, `101.55M tok/$`)** beats 24-GPU GB300 NVL72 vLLM `c160` (`41.35K @ 159.29`); **`c64` (`53.85K @ 106.15 FR90`, `129.24M tok/$`)** adds `+20.2% FR90` over Round 17 (`+75.7% FR90` vs CI `#5737`); **`c80 HBM` (`57.41K @ 77.35 FR90`, `137.77M tok/$`)** delivers `1.44×` GB300 peak TCO purely in HBM!

### Full 11-Point Official `3600s` Round 18 + Phase 2 Mooncake Super-Pareto (`vultr-mi355x-6`, 100% Amazon Ergo Precision Policy Compliant)

| Conc | Mode & Recipe (`TP8+EP8`, `MBT=8192`, `rskip=true` everywhere, `ulysses_prefill="full"`, peer-pull) | Total tok/s/GPU (vs `#5737` / B300) | Total Tok / `$1` TCO (`$1.50/hr`) | Output tok/s/GPU | Full-Resp P90 `FR90` (vs `#5737` / B300) | `ITL90` (`ms`) | TTFT p50 / p90 (ms) | KV Hit (`HBM + DDR5`) | OK / Err / Pre |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`c1`** | HBM: `K=6, s16, psi=96, mono+ring8+rskip, breakable_cg=1` | **3,928.4** (`+10.4%` / `+49.6%`) | **9.43M** (`2.25×` B300, `1.56×` GB300) | 23.6 | **636.00** (`+26.6%` / `+116.7%`, **`> GB300 SGL 634.1`**) | 1.57 | 142 / 329 | 98.17% | 346 / 0 / 0 |
| **`c4`** | HBM: `K=6, s16, psi=24, mono+ring8+rskip, breakable_cg=1` | **5,204.3** (`+13.0%` / `+26.6%`) | **12.49M** (`1.91×` B300) | 35.1 | **515.35** (`+30.2%` / `+92.7%`) | 1.87 | 101 / 258 | 97.44% | 767 / 0 / 0 |
| **`c8`** | HBM: `K=6, s16, psi=32, mono+ring8+rskip, breakable_cg=1` | **8,491.3** (`+8.4%` / `+16.6%`) | **20.38M** (`1.76×` B300) | 58.5 | **433.70** (`+40.6%` / `+95.7%`) | 2.25 | 147 / 332 | 97.56% | 1,448 / 0 / 0 |
| **`c16`** | HBM: `K=8, s24, psi=64, BSS, mono+ring8+rskip, breakable_cg=1` | **14,680.4** (`+3.2%` / `+7.8%`) | **35.23M** (`1.62×` B300, `> GB300 c14`) | 94.4 | **354.71** (`+44.6%` / `+104.1%`, `> GB300 c14`) | 2.73 | 329 / 810 | 97.19% | 2,716 / 0 / 0 |
| **`c32`** | HBM: `K=8, s24, psi=24, BSS, mono+ring8+rskip, breakable_cg=1` | **31,147.8** (`+7.8%` / `+12.8%`) | **74.75M** (`1.70×` B300, `> GB300 c96/c36`) | 183.5 | **214.38** (`+50.6%` / `+94.0%`, `> GB300 c96/c36`) | 4.45 | 279 / 759 | 97.38% | 4,880 / 0 / 0 |
| **`c48`** | HBM: `K=8, s48, psi=12, BSS, cg576, dkv=4.6, rskip + live EPLB` | **42,310.8** (`+4.1%` R17, **`> GB300 c160`**) | **101.55M** (**`> GB300 peak 95.7M`**) | 276.5 | **158.89** (`+20.1%` R17) | 6.06 | 247 / 676 | 97.18% | 7,709 / 0 / 0 |
| **`c64`** | HBM: `K=8, s64, psi=8, BSS, cg576, dkv=4.6, rskip + live EPLB` | **53,849.7** (`+22.0%` / **`+28.4%`**) | **129.24M** (`1.93×` B300, **`+37.0%` GB300 c384**) | 382.2 | **106.15** (**`+75.7%`** / **`+106.4%`**) | 9.09 | 273 / 837 | 96.56% | 10,969 / 0 / 0 |
| **`c80 HBM`** | HBM: `K=6, s64, psi=14, BSS, cg576, dkv=4.5, rskip + live EPLB` | **57,405.5** (`+30.1%` / `+36.9%`) | **137.77M** (`2.06×` B300, **`1.44×` GB300**) | 455.2 | **77.35** (`+11.3%` vs R17 HBM `c80`) | 12.22 | 468 / 1,631 | 95.78% | 12,702 / 0 / 0 |
| **`c96 MC`** | Mooncake: `K=6, s73, psi=14, dkv=3.5, rskip+EPLB, 2TiB, infl=12` | **61,646.0** (`+39.7%` / `+47.0%`) | **147.95M** (`2.21×` B300, **`1.55×` GB300**) | 491.5 | **69.63** (`+21.5%` R17, `+30.9%` GB300 SGL c56) | 13.77 | 986 / 2,485 | **95.98%** (`91.79 + 4.19`, `2.74 TB`) | 13,887 / 0 / 0 |
| **`c112 MC`** | Mooncake: `K=4, s80, psi=14, dkv=3.4, rskip+EPLB, 2TiB, infl=12` | **65,251.9** (`+47.8%` / `+55.6%`) | **156.60M** (`2.34×` B300, **`1.64×` GB300**) | 518.2 | **57.82** (`+16.9%` R17, **`> GB300 SGL c56 53.2`**) | 16.74 | 1,119 / 4,392 | **95.88%** (`88.65 + 7.23`, `4.99 TB`) | 14,890 / 0 / 0 |
| **`c128 MC`** | Mooncake: `K=4, s88, psi=14, dkv=3.4, rskip+EPLB, 2TiB, infl=12` | **65,683.7** (*ALL-TIME PEAK*; **`+8.5%`** GB300 vLLM) | **157.64M** (**`2.36×` B300**, **`1.65×` GB300**) | **544.2** | **50.95** (`+9.1%` vs R17 `c128`) | 18.92 | 1,312 / 7,504 | **95.38%** (`81.83 + 13.55`, `9.40 TB`) | 15,287 / 0 / 0 |

*`85,601` completed requests across all 11 official `3600s` Round 18 runs with **`0` errors** and **`0` preemptions** (all 11 points strictly Pareto-optimal).*

- **Real DSpark (`K=6` Block Rejection) 400q GSM8K Accuracy Gates (PASS, `0` truncated):**
  - **Gate A (`c1–c32` config:** `--monokernel` + `ring_expert_copies: 8` + `ergo_relu2_row_skip` + `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + R18 PRs): **`392 / 400 = 98.00%`** (`truncated=0`, `33s` wall)
  - **Gate B Pass 1 (`c48–c128` config:** `ergo_relu2_row_skip=true` + live EPLB `lpt_2d` [`0` redundant experts] + `--draft-kv-pool 4.5` + `2 TiB` Mooncake DDR5 `inflight=12`, fresh): **`393 / 400 = 98.25%`** (`truncated=0`, `49s` wall)
  - **Gate B Pass 2 (forced 100% DDR5 reload** after `POST /reset_prefix_cache?reset_external_cache=false`): **`392 / 400 = 98.00%`** (`truncated=0`, `17s` wall, `lookup_exists = 0.127 ms` avg)
- **Round 18 build manifest, Dockerfile, patches & scripts:** [`agentx/patches/round18/`](patches/round18/).
- **Raw sanitized summary & CSV:** [`agentx/results/round18-official-3600s/summary.json`](results/round18-official-3600s/summary.json), [`agentx/pareto_mi355x_vs_b300_official_3600s.csv`](pareto_mi355x_vs_b300_official_3600s.csv).

## Official `3600s` AgentX vs Best InferenceX MI355X (`#50185133846`), B300 (`#48714534532`) & GB300 NVL72 (`#49339952378` + `#49421931868`) — MI355X Round 17 (Live EPLB + Peer-Pull Ulysses + Ring8 Monokernel + Phase 2 Mooncake DDR5, 2026-12-24)

![Progression — MI355X Initial CI -> PR #5737 CI -> Round 16+MC -> Round 17 + Phase 2 Mooncake DDR5](pareto_mi355x_progression_r17.png)

**Round 17 (HBM + Phase 2 Staged Unpinned Mooncake DDR5)** unifies **`mawong-amd`'s Dec 23 PR stack** ([PR #5 comment](https://github.com/andyluo7/ergo/pull/5#issuecomment-7974691551)) with our **Phase 2 Staged Unpinned Mooncake DDR5 offload stack** on top of `vllm/vllm-openai-rocm:nightly-c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247` (`sp_reduce_scatter_fp32` already upstream, `9` `Inferact/amd-kernels` PRs `#66/#67/#70/#72/#80/#81/#82/#86/#87`, `8` pure CSV/JSON tuning configs from `ROCm/aiter#9624`, `19` pure-Python `vllm-project/vllm` PRs, plus our staged `256 MiB` `hipMemcpyBatchAsync` Mooncake DDR5 stack — full manifest & scripts in [`agentx/patches/round17/`](patches/round17/)):

- **8-for-8 Round 17 HBM-Only Sweep (`c1–c80`, official `3600s`, `0` errors / `0` preemptions):** Reproduces and beats `mawong-amd`'s Dec 23 curve at every single concurrency point:
  - **`c1–c32`** (`--monokernel` `#75669` + `ring_expert_copies: 8` `#74921`/`#75710` + `ergo_relu2_row_skip` `#75278` + `VLLM_USE_BREAKABLE_CUDAGRAPH=1` `#75334` + peer-pull Ulysses `#76270` + `pdraft` `#74703`): pushes **`c1` to `FR90 = 624.44`** (`ITL90 = 1.59 ms`, `TTFT90 = 355 ms`, `+24.3%` vs MI355X CI `#5737`, `+8.2%` vs GB300 NVL72 vLLM `577.3`), **`c16` to `14,671 @ 343.12 FR90`** (`+25.9% FR90` vs R16, beating GB300 `c14 SGL` on both axes!), and **`c32` to `30,938 @ 199.62 FR90`** (`+25.2% FR90` vs R16, beating GB300 NVL72 `c96` `27.0K @ 198.5` and `c36 SGL` `31.0K @ 181.6`!).
  - **`c48–c80`** (live traffic-following EPLB `lpt_2d` `#77062` [`0` redundant experts, 100% precision-policy compliant!] + `--draft-kv-pool` `#72024` + peer-pull Ulysses `#76270` + `MBT=8192` + `ROCm/aiter#9624` MXFP8/BF16 GEMMs): pushes **`c48` to `40,663 @ 132.26 FR90` (`97.59M tok/$` — already above GB300 peak TCO `95.72M`!)**, **`c64` to `50,044 @ 88.31 FR90` (`120.10M tok/$`, `+46.2% FR90` vs MI355X CI `#5737`)**, and **`c80 HBM` to `54,045 @ 69.50 FR90` (`129.71M tok/$`, `+10.4% tput / +33.7% FR90` vs R16 HBM `c80`, `+1.2% tput / +4.5% FR90` vs `mawong-amd`'s `53,408 @ 66.53`)**.
- **Round 17 × Phase 2 Staged Unpinned Mooncake DDR5 (`2.64 TiB`, `0.02–0.04 GiB` GTT/GPU — zero `#76999` pinned-memory page-table bloat!) Shatters the Single-Node MI355X Ceiling (`c96–c128`, official `3600s`, `0` errors / `0` preemptions):**
  - **`c96 MC` (`s72`, `MBT=8192`, `psi=14`, `2.64 TiB` DDR5):** **`57,139.0 tok/s/chip`** (**`137.13M tok/$`**, `out/g = 456.6`, **`FR90 = 57.32`**, `KV = 96.03%` [`91.51% HBM + 4.52% MC`]) — beats GB300 SGLang `4G c56` on BOTH interactivity (`57.3 vs 53.2 FR90`) AND TCO (**`+43.3%`**)!
  - **NEW ALL-TIME SINGLE-NODE MI355X PEAK — `c112 MC` (`s80`, `MBT=8192`, `psi=16`, `2.64 TiB` DDR5):** **`59,911.2 tok/s/chip`** (**`143.79M tok/$` TCO**, **`out/g = 484.4`**, **`FR90 = 49.47`**, `ITL90 = 19.41 ms`, `KV = 95.78%` [`87.33% HBM + 8.46% MC`], `13,933` reqs, `0` errors, `0` preemptions) —
    - **`99.0%` of 32-GPU GB300 NVL72 vLLM `c384` raw per-chip peak (`60.53K`) on a single 8-GPU MI355X node** (`97.5%` of GB300 SGLang `4G c56` `61.42K`),
    - **`1.50×` (`+50.2%`) GB300 NVL72 ALL-TIME BEST TCO (`95.72M tok/$`)** and **`2.15×` (`+115.2%`) B300 peak TCO (`66.81M tok/$`)**,
    - **`+42.9%` vs B300 `c64` (`41.94K`)**, **`+35.7%` vs InferenceX MI355X CI `#5737` (`44.14K`)**, **`+15.2%` vs Round 16 + P2 Mooncake (`52.02K`)**, and **`+12.2%` vs `mawong-amd`'s HBM `c80` (`53.41K`)**!
  - **NEW ALL-TIME OUTPUT THROUGHPUT PEAK — `c128 MC` (`s80`, `2.64 TiB` DDR5):** **`500.0 tok/s/chip` output (`4,000 tok/s` node output, `1.20M out tok/$`)** at `59,335.4 tok/s/chip` total (`46.70 FR90`, `KV = 95.41%` [`80.87% HBM + 14.54% MC`], `14,279` reqs, `0` errors / `0` preemptions) — surpassing even GB300 NVL72 SGLang's `460.3 out/g` by **`+8.6%`** and B300's `305.7` by **`+63.6%`**!

### Full 12-Point Official `3600s` Round 17 + Phase 2 Mooncake Super-Pareto (`vultr-mi355x-6`, 100% Amazon Ergo Precision Policy Compliant)

| Conc | Mode & Recipe (`TP8+EP8`, `MBT=8192`, `ulysses_prefill="full"`, peer-pull) | Total tok/s/GPU (vs `#5737` / B300) | Total Tok / `$1` TCO (`$1.50/hr`) | Output tok/s/GPU | Full-Resp P90 `FR90` (vs `#5737` / B300) | `ITL90` (`ms`) | TTFT p50 / p90 (ms) | KV Hit (`HBM + DDR5`) | OK / Err / Pre |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`c1`** | HBM: `K=6, s16, psi=96, mono+ring8+rskip, breakable_cg=1` | **3,924.7** (`+10.3%` / `+49.5%`) | **9.42M** (`2.25×` B300, `1.57×` GB300) | 23.5 | **624.44** (`+24.3%` / `+112.7%`, `> GB300 vLLM`) | 1.59 | 152 / 355 | 98.19% | 342 / 0 / 0 |
| **`c4`** | HBM: `K=6, s16, psi=24, mono+ring8+rskip, breakable_cg=1` | **4,906.2** (`+6.5%` / `+19.4%`) | **11.77M** (`1.80×` B300) | 33.8 | **514.98** (`+30.1%` / `+92.6%`) | 1.90 | 108 / 306 | 97.31% | 747 / 0 / 0 |
| **`c8`** | HBM: `K=6, s16, psi=32, mono+ring8+rskip, breakable_cg=1` | **8,434.2** (`+7.7%` / `+15.8%`) | **20.24M** (`1.74×` B300) | 58.3 | **419.99** (`+36.1%` / `+89.5%`) | 2.30 | 155 / 357 | 97.54% | 1,445 / 0 / 0 |
| **`c16`** | HBM: `K=8, s24, psi=64, BSS, mono+ring8+rskip, breakable_cg=1` | **14,671.4** (`+3.1%` / `+7.8%`) | **35.21M** (`1.62×` B300, `> GB300 c14`) | 94.3 | **343.12** (`+39.9%` / `+97.4%`, `> GB300 c14`) | 2.82 | 347 / 869 | 97.20% | 2,713 / 0 / 0 |
| **`c32`** | HBM: `K=8, s24, psi=24, BSS, mono+ring8+rskip, breakable_cg=1` | **30,938.4** (`+7.1%` / `+12.0%`) | **74.25M** (`1.69×` B300, `> GB300 c96/c36`) | 182.0 | **199.62** (`+40.2%` / `+80.6%`, `> GB300 c96/c36`) | 4.75 | 295 / 787 | 97.37% | 4,865 / 0 / 0 |
| **`c48`** | HBM: `K=8, s48, psi=12, BSS, cg576, dkv=4.6, live EPLB` | **40,663.0** (`+1.5%` R16) | **97.59M** (**`> GB300 peak 95.7M`**) | 265.4 | **132.26** (`+12.3%` R16) | 7.28 | 290 / 774 | 97.15% | 7,409 / 0 / 0 |
| **`c64`** | HBM: `K=8, s64, psi=8, BSS, cg576, dkv=4.6, live EPLB` | **50,043.7** (`+13.4%` / **`+19.3%`**) | **120.10M** (`1.80×` B300, **`+27.3%` GB300 c384**) | 362.8 | **88.31** (**`+46.2%`** / **`+71.7%`**) | 10.90 | 324 / 989 | 96.45% | 10,524 / 0 / 0 |
| **`c80 MC`** | Mooncake: `K=6, s64, psi=14, gmu=0.91, dkv=4.0, EPLB, 2.64TiB` | **53,802.1** (`+21.9%` / `+28.3%`) | **129.13M** (`1.93×` B300, `1.35×` GB300) | 429.5 | **70.49** (`+1.0` vs HBM `c80`, `+37%` B300) | 13.54 | 1,030 / 2,367 | **96.21%** (`94.31 + 1.90`) | 12,052 / 0 / 0 |
| **`c80 HBM`** | HBM: `K=6, s64, psi=14, BSS, cg576, dkv=4.5, live EPLB` | **54,045.4** (`+22.4%` / `+28.9%`) | **129.71M** (`1.94×` B300, **`1.36×` GB300**) | 431.6 | **69.50** (`+33.7%` vs R16 HBM `c80`) | 13.62 | 549 / 1,705 | 95.80% | 12,117 / 0 / 0 |
| **`c96 MC`** | Mooncake: `K=6, s72, psi=14, gmu=0.91, dkv=3.5, EPLB, 2.64TiB` | **57,139.0** (`+29.4%` / `+36.2%`) | **137.13M** (`2.05×` B300, **`+43.3%` GB300**) | 456.6 | **57.32** (`> GB300 SGL c56 53.2`, `+23%` R16) | 16.73 | 1,206 / 3,763 | **96.03%** (`91.51 + 4.52`) | 13,024 / 0 / 0 |
| **`c112 MC`** | Mooncake: `K=6, s80, psi=16, gmu=0.91, dkv=3.5, EPLB, 2.64TiB` | **59,911.2** (*ALL-TIME PEAK*; **`+42.9%`** B300) | **143.79M** (**`2.15×` B300**, **`1.50×` GB300**) | **484.4** | **49.47** (`+17.0%` vs R16+MC `c112` 42.3) | 19.41 | 1,823 / 7,350 | **95.78%** (`87.33 + 8.46`) | 13,933 / 0 / 0 |
| *`c128 MC`* | Mooncake: `K=6, s80, psi=16, gmu=0.91, dkv=3.5, EPLB, 2.64TiB` | *59,335.4* (non-Pareto tot; *output peak!*) | *142.41M* (`1.20M out tok/$`) | ***500.0*** | *46.70* (`+38.7%` vs R16 `c128-s96`) | 20.54 | 2,495 / 14,161 | **95.41%** (`80.87 + 14.54`) | 14,279 / 0 / 0 |

*`103,450` completed requests across all 12 official `3600s` Round 17 runs with **`0` errors** and **`0` preemptions**.*

- **Real DSpark (`K=6` Block Rejection) 400q GSM8K Accuracy Gates (PASS, `0` truncated):**
  - **Gate A (`c1–c32` config:** `--monokernel` + `ring_expert_copies: 8` + `ergo_relu2_row_skip` + `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + peer-pull Ulysses + fused-EP prefill): **`393 / 400 = 98.25%`** (`truncated=0`, `38s` wall)
  - **Gate B Pass 1 (`c64–c128` config:** live EPLB `lpt_2d` [`0` redundant experts] + `--draft-kv-pool 4.5` + peer-pull Ulysses + `2.64 TiB` Mooncake DDR5, fresh): **`391 / 400 = 97.75%`** (`truncated=0`, `54s` wall)
  - **Gate B Pass 2 (forced 100% DDR5 reload** after `POST /reset_prefix_cache?reset_external_cache=false`): **`394 / 400 = 98.50%`** (`truncated=0`, `31s` wall, `lookup_exists = 0.133 ms` avg)
- **Round 17 build manifest, Dockerfile, Mooncake patches & scripts:** [`agentx/patches/round17/`](patches/round17/).
- **Raw sanitized summary & CSV:** [`agentx/results/round17-official-3600s/summary.json`](results/round17-official-3600s/summary.json), [`agentx/pareto_mi355x_vs_b300_official_3600s.csv`](pareto_mi355x_vs_b300_official_3600s.csv).

## Official `3600s` AgentX vs Best InferenceX MI355X (`#50185133846`), B300 (`#48714534532`) & GB300 NVL72 (`#49339952378` + `#49421931868`) — MI355X Round 16 (Phase 1 + Phase 2 Mooncake DDR5, 2026-12-22)

![Progression — MI355X Initial CI -> PR #5737 CI -> Round 16 HBM -> Round 16 + Phase 2 Mooncake DDR5](pareto_mi355x_progression_r16.png)

**Round 16 (Phase 1 HBM + Phase 2 Mooncake DDR5)** upgrades the merged InferenceX `#5737` base (`vllm/vllm-openai-rocm:amazon-fmr-ergo-92248b2d@sha256:34f36389e563d228eba6ac325eab1d61bb826b55cdd83f60f8e55cd407d0eb3d`, including `vLLM #75381` FP32 sequence-parallel reduce-scatter) with **`inferact/amd-kernels@20e909d6f1`** (`#49, #50, #51, #54, #56, #57, #60, #61, #62, #64, #65`), 10 Phase 1 pure-Python vLLM patches (`#72024`, `#75261`, `#75274`, `#75135`, `#75670` FP32 `ergo_lm_head`, `#75359` DSpark fused QK-norm+RoPE, `#74703` `pdraft`, `#74921`, `#75278` `ergo_relu2_row_skip`, plus our 4-line **`vllm_relu2_fep_w2rows.patch`**), **and our Phase 2 unpinned host-DDR5 Mooncake offload stack** ([`agentx/patches/phase2_mooncake/`](patches/phase2_mooncake/)):

- **Phase 1 Breakthrough — `vllm_relu2_fep_w2rows.patch` (composing `ergo_relu2_row_skip` with `ergo_fused_ep_prefill`):** Upstream `vLLM #75278` disabled `ergo_fused_ep_prefill` whenever `ergo_relu2_row_skip` was enabled because `w2` uses row-major layout (`w2_rows=True`), even though `amd-kernels #49` (`DISPATCH_W2R`) already compiled bit-identical `w2_rows=True` support into `fused_ep_prefill`. Wiring `w2_rows=True` into `AkrFusedEp.prepare()` unlocks **`+9.4%` to `+13.3%` FR90** at `c16–c48` and **`+4.3%` FR90 / `+2.5%` tput** at `c64` simultaneously!
- **Low-conc `pdraft` (`#74703`) + `ak#61` + FP32 `ergo_lm_head` (`#75670`):** pushes official `3600s` **`c1` to `FR90 = 599.95` (`ITL90 = 602.46`, `tot/g = 3,866.8`)** — **surpassing GB300 NVL72 vLLM (`#49339952378`: `577.27`, `3,847.1`) on every metric**, `+19.5%` over InferenceX CI MI355X (`#50185133846`: `502.23`), and `+104.4%` (>2×) over B300 (`293.52`).
- **Phase 2 Breakthrough — Staged `hipMemcpyBatchAsync` Unpinned Mooncake DDR5 (`2.40–2.64 TiB`, `0.02–0.04 GiB` GTT/GPU) + `--draft-kv-pool` + `v5` Strict Prefill Coalescing ([`agentx/patches/phase2_mooncake/`](patches/phase2_mooncake/)):**
  - **197× faster ROCm Mooncake PUT (`write_store_service_v3.py`):** Per-thread `256 MiB` pinned host staging buffers registered with Mooncake + `array('Q')`/`np.cumsum` zero-GIL descriptor flattening (`6.28 ms → 0.93 ms`) + chunked `hipMemcpyBatchAsync` (`flags=0x100` SDMA) speeds up ROCm `PUT` from **`0.05 GB/s` → `9.83 GB/s/GPU`** (and `19.3 GB/s` staged `GET`), mounts **`2.40–2.64 TiB` unpinned DDR5** with only **`0.02–0.04 GiB` TTM GTT/GPU** (completely bypassing MI355X's `1,511.68 GiB` `amdgpu` TTM GTT ceiling!), and transfers up to **`9.23 TB/hr`** cleanly with `0` errors and `0` preemptions.
  - **`--draft-kv-pool` + `MooncakeStoreConnector` composition + 879× faster 2-stage hybrid lookup (`patch_vllm_mooncake_v2.py`):** Allows `"MooncakeStoreConnector"` in `_pop_draft_kv_pool_layers` and fixes `pool_id` for host-resident groups — preserving **`~26.4M`-token GPU HBM L1** alongside `2.40–2.64 TiB` DDR5 L2; backports `lookup_one_namespace` (`8×` fewer keys), `lookup_from_local_hit`, self-local `preferred_segment`, and a 1-key probe + FA-first/SWA-tail-first scan — slashing `lookup_exists` **`879×` (`131.8 ms → 0.6–1.4 ms`)**.
  - **Non-blocking Mooncake prefetch + `VLLM_STRICT_PREFILL_INTERVAL=1` (`patch_vllm_scheduler_p2.py`, `patch_vllm_scheduler_v5.py`):** Graduates confirmed-local-prefill requests out of `async_kv_waiting` so Mooncake lookups & H2D loads overlap CUDAGraph decode steps (`load_get` drops **`2.6×`: `195.5 ms → 76.2 ms`**, **`87.6 GB/s`** effective node H2D across `4.44 TB`!), while `VLLM_STRICT_PREFILL_INTERVAL=1` (`psi=8`) coalesces prefills into full `16K` steps (`-36%` prefill steps, **`+5.8 FR90`** at `c112`).
- **New All-Time Single-Node MI355X Peak (`c112 MC`, `v3`, `s72`, `2.40 TiB` DDR5, official `3600s`):** **`52,015.4 tok/s/GPU`** (`out/g = 429.1`, **`FR90 = 42.30`**, `ITL90 = 44.17`, `KV = 95.47%` [`88.17%` HBM + `7.30%` DDR5, `4.05 TB` reloaded], `0` errors, `0` preemptions) — **`+24.0%` vs B300 `c64` (`41.94K`)**, **`+17.8%` vs InferenceX MI355X CI (`44.14K`)**, **`+6.2%` vs R16 HBM-only `c80` (`48.97K`)**, **`+8.4%` vs HBM-only `c96` (`47.99K`)**, delivering **`124.84M tok/$` TCO** (**`+30.4%` above GB300 NVL72's all-time best SGLang+vLLM peak `95.72M tok/$`**, **`+86.9%` above B300 `66.81M tok/$`**)!
- **Empirical Single-Node Ceiling Analysis (`c80–c128` across 6 official `3600s` Mooncake runs):**
  - Pure-HBM `--draft-kv-pool` saturated at `c80` (`48,969.7 @ 51.99`) and bent over at `c96-hbm` (`47,990.3 @ 37.91`, `KV = 94.91%`).
  - Phase 2 Mooncake DDR5 strictly dominates HBM-only at **`c80 MC` (`49,142.7 @ 58.01`, `+11.6%` FR90)**, adds **`c112* MC` (`v5 strict psi=8`: `51,026.3 @ 48.12`, strictly beating `c96 MC` `50,902.6 @ 46.49`)**, and peaks at **`c112 MC` (`52,015.4 @ 42.30`, `124.84M tok/$`, `KV = 95.47%` — within `1.21%` of the `96.68%` theoretical infinite-memory AgentX corpus floor)**.
  - Pushing further to **`c128 MC (s96)`** lifts output throughput to an all-time high **`438.4 out/g`** (`+43.4%` vs B300) and **`12,737` completed reqs/hr** (`9.23 TB` reloaded cleanly from DDR5, `0` errors/preemptions, `KV = 95.17%`), but spreading `12,737` turns across `128` lanes vs `112` lanes shortens average conversation depth (`99.5` vs `112.2` turns/lane, `ISL/OSL = 116.6` vs `121.2`), so single-node total throughput empirically peaks cleanly at **`52.0K` (`124.8M tok/$`)** — proving KV offloading captured **98.7% of the infinite-KV-cache ceiling**, and further single-node gains toward `55K–60K` require faster `M > 512` decode/prefill GPU kernels or multi-node EP16/EP32.
  - *(Historical forensics preserved in [`summary.json`](results/round16-p1p2-official-3600s/summary.json): inclusive `OffloadingConnector` had `0.00–0.15%` hits due to `1,024 GiB < 1,281.5 GiB` HBM L1; exclusive `SimpleCPUOffloadConnector` froze at `t=17–22m` due to `worker.py:305` reused `torch.Event()` and lacked `--draft-kv-pool` support; `0` ROCm GEMM+RS kernels exist for `vLLM #75381`.)*

### Full 13-Point Official `3600s` Round 16 + Phase 2 Mooncake Super-Pareto (`vultr-mi355x-6`, 100% Amazon Ergo Precision Policy Compliant)

| Conc | Recipe (`TP8+EP8`, `VLLM_RESIDUAL_SP_MIN_TOKENS=2048`, `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=300`) | Total tok/s/GPU (vs `#5737` / B300) | Total Tok / `$1` TCO (`$1.50/hr`) | Output tok/s/GPU | Full-Resp P90 `FR90` (vs `#5737` / B300) | `ITL90` | TTFT p50 / p90 (s) | KV Hit (`HBM + DDR5`) | OK / Err / Pre |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`c1`** | `K=6, s16, MBT=8K, psi=96, mono, TPX, pdraft, FP32 lm_head` | **3,866.8** (`+8.7%` / `+47.3%`) | **9.28M** (`2.22×` B300, `1.54×` GB300) | 23.2 | **599.95** (`+19.5%` / `+104.4%`, `> GB300 vLLM`) | 602.46 | 0.17 / 0.48 | 98.25% | 335 / 0 / 0 |
| **`c4`** | `K=6, s16, MBT=8K, psi=24, mono, TPX, pdraft, FP32 lm_head` | **5,054.1** (`+9.7%` / `+23.0%`) | **12.13M** (`1.85×` B300, `> GB300 4G c1`) | 34.0 | **441.21** (`+11.5%` / `+65.0%`) | 448.22 | 0.13 / 0.34 | 97.40% | 745 / 0 / 0 |
| **`c8`** | `K=6, s16, MBT=8K, psi=32, mono, TPX, pdraft, FP32 lm_head` | **8,191.6** (`+4.6%` / `+12.4%`) | **19.66M** (`1.69×` B300, `> GB300 c14`) | 57.2 | **342.28** (`+10.9%` / `+54.5%`) | 350.88 | 0.19 / 0.44 | 97.49% | 1,431 / 0 / 0 |
| **`c16`** | `K=8, s16, MBT=8K, psi=32, rskip + fep w2_rows, packed` | **14,477.2** (`+1.7%` / `+6.3%`) | **34.75M** (`1.60×` B300) | 92.4 | **272.58** (`+11.1%` / `+56.8%`) | 284.51 | 0.29 / 0.78 | 97.21% | 2,683 / 0 / 0 |
| **`c32`** | `K=8, s24, MBT=8K, psi=24, BSS, rskip + fep w2_rows, packed` | **29,807.3** (`+3.2%` / `+7.9%`) | **71.54M** (`1.63×` B300, `> GB300 c160`) | 171.7 | **159.37** (`+11.9%` / `+44.2%`) | 169.98 | 0.36 / 1.09 | 97.39% | 4,765 / 0 / 0 |
| **`c40`** | `K=6, s32, MBT=8K, psi=24, BSS, draft_kv(9.0), rskip+fep w2r` | **34,419.7** (`+3.7%` R15) | **82.61M** (`+28.2%` vs GB300 c160) | 220.3 | **154.83** (`+13.3%` R15) | 162.03 | 0.40 / 1.10 | 97.35% | 5,792 / 0 / 0 |
| **`c48`** | `K=6, s40, MBT=16K, psi=22, BSS, draft_kv(7.8), rskip+fep packed` | **40,062.3** (`+3.6%` R15) | **96.15M** (`> GB300 peak 95.7M`) | 262.0 | **117.77** (`+9.5%` R15) | 123.31 | 0.45 / 1.22 | 97.14% | 7,346 / 0 / 0 |
| **`c56`** | `K=6, s48, MBT=16K, psi=22, BSS, draft_kv(6.0), rskip+fep w2r` | **43,174.5** (`> B300 peak`) | **103.62M** (`+21.3%` vs GB300 c320) | 306.3 | **99.27** (`+6.7%` R15, `1.93×` B300 c64) | 105.14 | 0.56 / 1.36 | 96.81% | 8,646 / 0 / 0 |
| **`c64`** | `K=6, s56, MBT=16K, psi=22, BSS, draft_kv(5.3), rskip+fep w2r` | **47,229.7** (`+7.0%` / **`+12.6%`**) | **113.35M** (`1.70×` B300, **`+20.2%` GB300 c384**) | 341.7 | **72.59** (**`+20.2%`** / **`+41.1%`**) | 76.47 | 0.73 / 1.81 | 96.44% | 10,039 / 0 / 0 |
| **`c72`** | `K=6, s64, MBT=16K, psi=28, BSS, draft_kv(4.5), rskip+fep w2r` | **47,826.0** (`+2.5%` R15 / `+14.0%` B300) | **114.78M** (`1.72×` B300, **`1.20×` GB300**) | 372.9 | **61.54** (`+3.6%` R15, `+19.6%` B300 c64) | 64.76 | 1.05 / 2.77 | 96.04% | 10,666 / 0 / 0 |
| **`c80 MC`** | `K=6, s64, MBT=16K, psi=28, gmu=0.91, dkv(4.0), Mooncake v3 2.4TiB` | **49,142.7** (`+11.3%` / `+17.2%`) | **117.94M** (`1.77×` B300, **`+23.2%` GB300**) | 398.1 | **58.01** (**`+11.6%` vs HBM c80**, `> GB300 c56`) | 60.54 | 2.39 / 4.58 | **96.01%** (`94.4 + 1.6`, `842 GB`) | 11,281 / 0 / 0 |
| **`c112* MC`** | `K=6, s80, MBT=16K, strict psi=8, gmu=0.91, dkv(3.0), Mooncake v5 2.64TiB` | **51,026.3** (`+15.6%` / `+21.7%`) | **122.46M** (`1.83×` B300, **`+27.9%` GB300**) | 420.5 | **48.12** (`+1.6` vs `c96 MC`, `ITL95 21.6ms`) | 49.13 | 6.32 / 18.04 | **95.50%** (`87.3 + 8.2`, **`4.44 TB` @ `76ms`**) | 12,366 / 0 / 0 |
| **`c112 MC`** | `K=6, s72, MBT=16K, psi=24, gmu=0.91, dkv(3.0), Mooncake v3 2.4TiB` | **52,015.4** (*ALL-TIME PEAK*; **`+24.0%`** B300) | **124.84M** (**`1.87×` B300**, **`+30.4%` GB300**) | **429.1** | **42.30** (`+11.6%` vs HBM `c96` 37.91) | 44.17 | 6.15 / 13.76 | **95.47%** (`88.2 + 7.3`, `4.05 TB`) | 12,562 / 0 / 0 |

*88,657 completed requests across all 13 official `3600s` Pareto points (and 136,992 including non-Pareto Phase 2 controls `c96 MC`: `50,902.6 @ 46.49`, `c128-s72 MC`: `49,580.7 @ 40.97` [`6.56 TB`], and `c128-s96 MC`: `51,101.4 @ 33.68` [`438.4 out/g`, `9.23 TB`]) with **`0` errors** and **`0` preemptions**.*

- **Real DSpark Block-Rejection GSM8K Accuracy Gates (PASS, `0` truncated):**
  - Full `1,319q` (`rskip + fep w2_rows=True + FP32 lm_head + draft-kv-pool + BSS`): **`1,278 / 1,319 = 96.89%`** (`truncated=0`, `AL = 4.62–4.73`)
  - `400q` (`c1 pdraft + monokernel TPX + FP32 lm_head`): **`388 / 400 = 97.00%`** (`truncated=0`, `AL = 4.66–4.72`)
  - `400q` **Phase 2 Mooncake `v3` 2-pass forced DDR5 reload gate** (`POST /reset_prefix_cache?reset_external_cache=false` between passes): Pass 1 fresh **`392 / 400 = 98.00%`** → Pass 2 reloaded straight from Mooncake DDR5 **`391 / 400 = 97.75%`** (`truncated=0`, `3,200/3,200` `save_put` @ `0.80 ms`, `3,200/3,200` `load_get` @ `1.20 ms`, `0.02–0.04 GiB` GTT/GPU)
  - `400q` **Phase 2 Mooncake `v5` (`VLLM_STRICT_PREFILL_INTERVAL=1`, `psi=8`, `s80`, `2.64 TiB`) 2-pass forced DDR5 reload gate**: Pass 1 fresh **`394 / 400 = 98.50%`** (`33s`) → `/reset_prefix_cache?reset_external_cache=false` → Pass 2 reloaded straight from Mooncake DDR5 **`392 / 400 = 98.00%`** (`28s`, `truncated=0`, `lookup_exists = 0.096 ms` avg)
- **Release image (R16 Phase 1 HBM):** `docker.io/aigmkt/ergo-vllm-261211:round16-p1p2-20261221@sha256:6aea61d4395dd04839cc32b04db7122a1d51721a9a6673b414f68e32c0e1c1f3` (also `:latest`; OCI manifest audited **`40/40` `tar+zstd` layers, `0` mismatches**, Enroot/Pyxis `vllm#73556` clean).
- **Phase 2 Mooncake Dockerfiles & patches:** [`agentx/patches/phase2_mooncake/`](patches/phase2_mooncake/) (builds cleanly on top of `:round16-p1p2-20261221` in `<10s`).
- **Raw sanitized summary & CSV:** [`agentx/results/round16-p1p2-official-3600s/summary.json`](results/round16-p1p2-official-3600s/summary.json), [`agentx/pareto_mi355x_vs_b300_official_3600s.csv`](pareto_mi355x_vs_b300_official_3600s.csv).

## Official `3600s` AgentX vs Official B300 (`#48714534532`) & GB300 NVL72 (`#49339952378`) — MI355X Round 15 (`akstack + v3.1 draft-KV + TPX`, 2026-12-19)

**Round 15 (`akstack + v3.1 + TPX`)** combines Round 14's `akstack + TPX` overlay on top of the merged InferenceX `#5737` production base (`vllm/vllm-openai-rocm:amazon-fmr-ergo-92248b2d@sha256:34f36389e563d228eba6ac325eab1d61bb826b55cdd83f60f8e55cd407d0eb3d`, including `vLLM #75381` FP32 sequence-parallel reduce-scatter) with the **`vLLM #72024` separate drafter KV pool (`--draft-kv-pool`)** + **`K=6` high-concurrency tuning (`c40–c72`)** (`docker.io/aigmkt/ergo-vllm-261211:akstack-v31-20261219@sha256:7449c30bac18a1db1c0b4408f89dcf2a8abc3fb5f141726ee10270961ecb04c8`, OCI audited `43/43` zstd layers, `0` mismatches):
- **Why `akstack` + `v3.1` (`K=6` + `--draft-kv-pool`) multiply gains:**
  - `K=6` keeps the verify batch at `M <= 448` tokens all the way up to `max-num-seqs = 64` (`64 × 7 = 448`), hitting 100% of `akstack`'s fast tiers (`amd-kernels#50` sorted MoE `257–448` rows, `#56` FlyDSL router + `qkv`/`wo` `257–512` tiles, `#59` 1-WG sort) without crossing the 512-token CUDA graph ceiling.
  - `--draft-kv-pool` (`vLLM #72024`) isolates the 5-layer DSpark drafter's BF16 sliding-window KV from the target's 64-token paged KV pool (`29.11M` dedicated target KV tokens at `c64` alongside `ergo_replicated_vocab_table: false`), eliminating drafter page padding waste and unlocking `c40`, `c48`, `c56`, and `c72` with `0` preemptions.
  - `c72` (`MBT=32768`) directly exercises merged `amd-kernels#54` (32K-row 8-rank boundary norm), pushing peak throughput to **`46,661 tok/s/GPU`** (**`111.99M tok/$` TCO** — **`1.19×` 32-GPU GB300 NVL72** and **`1.68×` 8-GPU B300**).
- **5-for-5 sweep advantage over standalone `v3.1` (`c40–c72`) and 6-for-6 over InferenceX `#5737` (`#50185133846`):** beats both on throughput AND P90 interactivity simultaneously at every single point (`c64`: `+4.3% tput / +15.2% FR90` vs `#5737`, `+2.0% / +7.9%` vs standalone `v3.1`, and **`+9.8% tput / +35.3% FR90`** vs official B300 `c64`).

### Full 10-Point Official `3600s` Super-Pareto (`vultr-mi355x-6`, 100% Amazon Ergo Precision Policy Compliant)

| Conc | Recipe (`TP8+EP8`, `VLLM_RESIDUAL_SP_MIN_TOKENS=2048`) | Total tok/s/GPU (vs `#5737` / B300) | Total Tok / `$1` TCO (`$1.50/hr`) | Output tok/s/GPU | Full-Resp P90 `FR90` (vs `#5737` / B300) | `FR50` | E2EL Med / P90 (s) | KV Hit | OK / Err / Pre |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`c1`** | `K=6, s16, MBT=8K, psi=96, mono, TPX, packed_ffn` | **3,748.0** (`+5.4%` / `+42.7%`) | **9.00M** (`2.15×` B300, `1.50×` GB300) | 22.7 | **564.62** (`+12.4%` / `+92.4%`) | 581.4 | 1.24 / 5.87 | 98.2% | 329 / 0 / 0 |
| **`c4`** | `K=6, s16, MBT=8K, psi=24, mono, TPX, packed_ffn` | **4,828.5** (`+4.8%` / `+17.5%`) | **11.59M** (`1.77×` B300) | 33.7 | **407.18** (`+2.9%` / `+52.3%`) | 580.6 | 0.76 / 4.22 | 97.3% | 739 / 0 / 0 |
| **`c8`** | `K=6, s16, MBT=8K, psi=32, mono, TPX, packed_ffn` | **8,067.0** (`+3.0%` / `+10.7%`) | **19.36M** (`1.67×` B300) | 56.9 | **329.98** (`+7.0%` / `+48.9%`) | 455.5 | 0.99 / 3.73 | 97.5% | 1,424 / 0 / 0 |
| **`c16`** | `K=8, s24, MBT=8K, psi=64, mono, TPX, packed_ffn` | **14,374.0** (`+1.0%` / `+5.6%`) | **34.50M** (`1.59×` B300) | 91.3 | **248.68** (`+1.4%` / `+43.1%`) | 343.3 | 1.48 / 4.99 | 97.2% | 2,659 / 0 / 0 |
| **`c32`** | `K=8, s24, MBT=8K, psi=24, mono, BSS, packed_ffn` | **28,970.1** (`+0.3%` / `+4.9%`) | **69.53M** (`1.58×` B300) | 167.4 | **145.65** (`+2.3%` / `+31.8%`) | 235.3 | 2.00 / 8.58 | 97.3% | 4,687 / 0 / 0 |
| **`c40`** | `K=6, s32, MBT=8K, psi=24, mono, BSS, draft_kv(9.0), packed` | **33,200.3** (*NEW*; `+1.0%` v3.1) | **79.68M** (`> GB300 c256 74.7M`) | 213.3 | **136.60** (`+6.0%` v3.1) | 199.7 | 2.26 / 9.00 | 97.3% | 5,641 / 1 / 0 |
| **`c48`** | `K=6, s40, MBT=16K, psi=22, mono, BSS, draft_kv(7.8), high-KV+packed` | **38,657.8** (*NEW*; `+0.7%` v3.1) | **92.78M** (`> GB300 c320 85.4M`) | 254.2 | **107.54** (`+5.0%` v3.1) | 162.0 | 2.81 / 11.10 | 97.1% | 7,165 / 1 / 0 |
| **`c56`** | `K=6, s48, MBT=16K, psi=22, BSS, draft_kv(6.0), high-KV` | **42,056.5** (*NEW*; `> B300 peak`) | **100.94M** (`> GB300 peak 94.3M`) | 301.4 | **93.01** (`1.81×` B300 c64) | 132.8 | 3.48 / 12.78 | 96.9% | 8,487 / 0 / 0 |
| **`c64`** | `K=6, s56, MBT=16K, psi=22, BSS, draft_kv(5.3), high-KV` | **46,059.5** (`+4.3%` / **`+9.8%`**) | **110.54M** (`1.65×` B300, **`1.17×` GB300**) | 334.4 | **69.62** (`+15.2%` / **`+35.3%`**) | 104.0 | 4.63 / 17.10 | 96.4% | 9,816 / 0 / 0 |
| **`c72`** | `K=6, s64, MBT=32K, psi=32, BSS, draft_kv(4.5), high-KV` | **46,661.0** (*NEW*; **`+11.3%`** vs B300 peak) | **111.99M** (`1.68×` B300, **`1.19×` GB300**) | **363.7** | **59.43** (`+8.3%` v3.1, `+15.5%` B300 c64) | 92.8 | 5.79 / 20.84 | 96.0% | 10,458 / 3 / 0 |

*51,405 completed requests across all 10 points with `0` preemptions (`0.01%` transient client-side transport errors on `c40`/`c48`/`c72`, `0` server errors).*

- **Accuracy (full 1,319q GSM8K, `c64` + `--draft-kv-pool --draft-kv-pool-cache-fraction 5.3` + `--enable-batch-sharded-sampling`, real `K=6` block rejection):** **`1,287 / 1,319 = 97.57%`** (`truncated=0`, `wall=70s`).
- **Raw sanitized summary & CSV:** [`agentx/results/akstack-v31-official-3600s/summary.json`](results/akstack-v31-official-3600s/summary.json), [`agentx/pareto_mi355x_vs_b300_official_3600s.csv`](pareto_mi355x_vs_b300_official_3600s.csv).

## Official `3600s` AgentX vs Official B300 (`#48714534532`) & GB300 NVL72 (`#49339952378`) — MI355X Round 14 (`akstack + TPX`, 2026-12-18)

Built directly on top of the merged InferenceX production `#5737` image (`vllm/vllm-openai-rocm:amazon-fmr-ergo-92248b2d@sha256:34f36389e563d228eba6ac325eab1d61bb826b55cdd83f60f8e55cd407d0eb3d`, which includes vLLM nightly `124544149` + `#74613`, `#74677`, `#75090`, `#74744`, and the `#75381` RCCL FP32 sequence-parallel reduce-scatter fix that passed InferenceX precision audit A3), **Round 14 (`akstack + TPX`)** stacks:
- **`inferact/amd-kernels`:** **`#50`** (merged `f52494c`, sorted GEMMs with decode-order RMSNorm for `257–448` rows on 32 local experts), **`#51`** (merged, 3-stage LDS `verify_fp8kv` up to 16 reqs), **`#54`** (merged, 8-rank boundary norm up to 32K rows), **`#56`** (`moe_router` `sort=False` + 448-row decode launch + `qkv`/`wo` 257–512 tiles), **`#57`** (zero-copy strided `q` + 1-req kernel up to 16 CUs/req), and **`#59`** (1-workgroup sort for 257–512 rows).
- **`vllm-project/vllm`:** **`#75261`** (`sort=False` + `ROUTER_MAX_ROWS=1024`), **`#75274`** (strided `q` to `verify_fp8kv`), and **`#75135`** (keeps FP32 sharded DSpark Markov route active under `--enable-batch-sharded-sampling` at `c32`/`c64`).
- **Already-merged runtime tuning:** **`monokernel_tp_experts: true`** (`c1–c16`, `18.0M` KV pool vs `1.8M–11.5M` 1-hr computed tokens, zero evictions) and **`ergo_ffn_packed_weights: true`** (`c1–c32`).

*(Team PR audit note: `vLLM #71955`’s TP8+EP8 benefit is its `amd-kernels#50` bump — TP8+EP8 already runs rank-local MXFP8 on `main`, while `#71955`'s DP8 path carries an open −7.07 pp GPQA regression; `vLLM #71956` and `#71957` target `TP1/DP8/EP8` only, which is unsuitable for 1M-context AgentX due to 8× KV head & BF16 weight replication per GPU. On TP8+EP8 `c64`, `amd-kernels#56` + `vLLM#75261` natively solves the `ROUTER_MAX_ROWS=288` fallback instead.)*

### Full 6-Point Official `3600s` Pareto (`vultr-mi355x-6`, 100% Amazon Ergo Precision Policy Compliant)

| Conc | Recipe (`TP8+EP8`, `MBT=8192`, `VLLM_RESIDUAL_SP_MIN_TOKENS=2048`) | Total tok/s/GPU (vs `#5737` / B300) | Total Tok / `$1` TCO (`$1.50/hr`) | Output tok/s/GPU | Full-Resp P90 `FR90` (vs `#5737` / B300) | `FR50` | E2EL Med / P90 (s) | KV Hit | OK / Err / Pre |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`c1`** | `K=6, s16, psi=96, mono, TPX, packed_ffn` | **3,748.0** (`+5.4%` / `+42.7%`) | **9.00M** (`2.15×` B300, `1.50×` GB300) | 22.7 | **564.62** (`+12.4%` / `+92.4%`) | 581.4 | 1.23 / 5.87 | 98.2% | 329 / 0 / 0 |
| **`c4`** | `K=6, s16, psi=24, mono, TPX, packed_ffn` | **4,828.5** (`+4.8%` / `+17.5%`) | **11.59M** (`1.77×` B300) | 33.7 | **407.18** (`+2.9%` / `+52.3%`) | 580.6 | 0.76 / 4.22 | 97.3% | 739 / 0 / 0 |
| **`c8`** | `K=6, s16, psi=32, mono, TPX, packed_ffn` | **8,067.0** (`+3.0%` / `+10.7%`) | **19.36M** (`1.67×` B300) | 56.9 | **329.98** (`+7.0%` / `+48.9%`) | 455.5 | 0.99 / 3.73 | 97.5% | 1,424 / 0 / 0 |
| **`c16`** | `K=8, s24, psi=64, mono, TPX, packed_ffn` | **14,374.0** (`+1.0%` / `+5.6%`) | **34.50M** (`1.59×` B300) | 91.3 | **248.68** (`+1.4%` / `+43.1%`) | 343.3 | 1.48 / 4.99 | 97.2% | 2,659 / 0 / 0 |
| **`c32`** | `K=8, s24, psi=24, mono, BSS, packed_ffn` | **28,970.1** (`+0.3%` / `+4.9%`) | **69.53M** (`1.58×` B300) | 167.4 | **145.65** (`+2.3%` / `+31.8%`) | 235.3 | 2.00 / 8.58 | 97.3% | 4,687 / 0 / 0 |
| **`c64`** | `K=8, s64, psi=8, cg576, BSS, high-KV` | **45,357.3** (`+2.8%` / **`+8.1%`**) | **108.86M** (`1.63×` B300, **`1.15×` GB300**) | **327.8** | **62.15** (`+2.9%` / **`+20.8%`**) | **100.3** | **4.51 / 18.29** | 96.3% | 9,687 / 1* / 0 |

*\*Single `ClientOSError(32, 'Broken pipe')` (`0.01%` rate) out of 9,688 requests; 0 server errors and 0 preemptions across 19,525 completed requests.*

- **3-Arm `c64` A/B Attribution (`300s` on `vultr-mi355x-6`, identical `#5737` recipe):**
  - `base` (`#5737` `amazon-fmr-ergo-92248b2d`, `amd-kernels 4e5d7fd`): `FR90 = 167.16`, `ITL p50/p95 = 4.02 / 7.36 ms`, `ICL p50 = 15.9 ms`
  - `+ak50` (`+ merged amd-kernels#50 f52494c`): `FR90 = 172.36` (**`+3.1%`**), `ITL p95 = 6.96 ms` (**`−5.4%`**), `TTFT p90 = 647 ms` (**`−8.6%`**)
  - `+akstack` (`+ #50/#51/#54/#56/#57/#59` + `vLLM #75135/#75261/#75274`): **`FR90 = 176.73` (`+5.7%`)**, `ITL p50/p90 = 3.83 / 5.54 ms` (**`−4.7% / −4.8%`**), `ICL p50 = 15.2 ms`
- **Accuracy (full 1,319q GSM8K, `c64` + `--enable-batch-sharded-sampling`, real `K=8` block rejection):** **`1,284 / 1,319 = 97.35%`** (`truncated=0`, `wall=66s` [−13.2% faster than previous `76s`], live `AL = 5.312`).
- **Raw sanitized summary & CSV:** [`agentx/results/akstack-official-3600s/summary.json`](results/akstack-official-3600s/summary.json), [`agentx/pareto_mi355x_vs_b300_official_3600s.csv`](pareto_mi355x_vs_b300_official_3600s.csv).

## Official `3600s` AgentX vs Official B300 (`#48714534532`) — 100% BF16-Q Compliant MI355X Wave 5 (round 13, 2026-12-14)

![Pareto, compliant MI355X Wave 5 vs Official B300](pareto_mi355x_vs_b300_compliant.png)

MI355X Wave 5 ([`dev/round13/README.md`](../dev/round13/README.md), `andyluo7/vllm` branch `ergo/tp4-opt` @ `16c070af8a`,
Docker Hub `docker.io/aigmkt/ergo-vllm-261211:latest` @ `sha256:212fb4e1876591e71a781b52df78d57b1337f59fd14de58445cc38cb1361fb91`,
OCI manifest verified `vllm#73556` Enroot/Pyxis clean) clears **`>= 91.3%` to `107.2%` of official InferenceX B300 (`#48714534532`)
across all 12 metrics at `c16`, `c32`, and `c64`** under the exact official `3600s` CI protocol (`w=10`, `seed=42`, `K=8, AL=4.28`,
**100% Amazon Ergo BF16-Q compliant**, `0` errors, `0` preemptions):

| Conc | Recipe (TP8+EP8, BF16-Q) | Total tok/s/GPU (`% B300`) | Out tok/s/GPU (`% B300`) | P90 Interactivity (`% B300`) | Full-Resp P90 (`% B300`) | ITL p50 (ms) | OK / Err |
|---:|---|---:|---:|---:|---:|---:|---:|
| **`c16`** | `ms=6, mbt=4096, psi=64` | **13,377** (`98.3%`) | **85.2** (`99.0%`) | **189.06** (**`107.2%`**) | **184.35** (**`106.1%`**) | 3.98 | 2,519 / 0 |
| **`c32`** | `ms=16, mbt=8192, psi=32, DBO=6144` | **25,530** (`92.4%`) | **152.2** (`94.5%`) | **111.70** (`99.0%`) | **104.78** (`94.8%`) | 5.50 | 4,286 / 0 |
| **`c64`** | `ms=48, mbt=8192, psi=22, DBO=6144` | **38,287** (`91.3%`) | **286.1** (`93.6%`) | **49.96** (`95.1%`) | **47.52** (`92.4%`) | 10.98 | 8,451 / 0 |

- **vs Official MI355X Baseline (`#48932976657`):** `+26.4%` tput / `+49.2%` P90 at `c32` (`20,201 @ 74.9 -> 25,530 @ 111.7`); **`2.40×` tput / `4.55×` P90** at `c64` (`15,940 @ 11.0 -> 38,287 @ 50.0`).
- **Wave 5 additions over Wave 4b:** FlyDSL length-balanced `gqa_verify_hd128` (16L global verify `-3.0` to `-4.3 ms/step`), FlyDSL causal/non-causal `gqa_dspark_hd128` (5L DSpark draft `-0.9` to `-1.3 ms/step`), zero-alloc `OVERLAP_SHARED_AR=1` in both prefill and `145..640` decode CUDA graphs (`-1.35 ms/step` at `B=48`), and split decode CUDA graph capture (`max_decode_cudagraph_capture_requests: 72, max_decode_cudagraph_capture_tokens: 1024`).
- **Accuracy (400q GSM8K greedy, `K=8` live block rejection, BF16-Q):** **`392 / 400 = 98.00%`** (`truncated=0`, live `AL=5.36`; [`dev/round13/gsm8k_tp8_w11_bf16q_400.summary.txt`](../dev/round13/gsm8k_tp8_w11_bf16q_400.summary.txt)).
- **Raw sanitized summary:** [`agentx/results/wave5-official-3600s/summary.json`](results/wave5-official-3600s/summary.json), [`agentx/pareto_mi355x_vs_b300_official_3600s.csv`](pareto_mi355x_vs_b300_official_3600s.csv).

## Against vLLM on 8x B300 & SGLang on 8x B200, 100% BF16-Q precision-compliant MI355X (round 12, Wave 4b, 2026-12-12)

![Pareto, compliant MI355X vs B200](pareto_mi355x_vs_b200_compliant.png)

MI355X Wave 4b (`dev/round12/README.md`, `andyluo7/vllm` branch `ergo/tp4-opt` @ `dc25463431` + `dev/round12/aiter_w4_bf16q.patch`,
Docker Hub `aigmkt/ergo-vllm-261211:latest` @ `sha256:8e703c7f166dd3f929671fb9e511181d2217e563c15ff2f5a70d622e35835f9c`)
is **100% compliant with Amazon's updated Ergo precision policy** (`SemiAnalysisAI/InferenceX#5547#discussion_r4896123562`):
strict **BF16 attention queries (`Q`) on all 64 layers** via `--attention-config '{"disable_flashinfer_q_quantization":true}'`
(no FP8 Q quantization), FP8 KV cache on the 16 global layers only, BF16 SWA & draft KV, MXFP4 routed weights + MXFP8
activations, native BF16→FP32 all-reduces (no INT4 QuickReduce), and no static EPLB.

Key Wave 4b optimizations (`AITER_GFX950_UA_SPLIT_REBALANCE=1` + `VLLM_ROCM_ERGO_OVERLAP_SHARED_AR=1`):
- **`gfx950` Gluon `split_rebalance` + BF16-Q + FP8-KV support (`dev/round12/aiter_w4_bf16q.patch`):** eliminates 3–5× mixed-context
  decode load imbalance across `8K–690K` sequences and runs BF16 Q natively in Gluon (`16L` Global decode `2.08×` faster at `c32`,
  `2.56×` faster at `c64` vs stock FP8-Q).
- **SWA BF16 occupancy fix (`DEFAULT.json`):** raises `SW_GEQ_256.Q_GEQ_2` from half-GPU (`128` programs) to full `256`-CU saturation
  (`48L` SWA decode `1.50×` at `c32`, `1.75×` at `c64`, reaching `4.69 TB/s`).
- **Native BF16 long-prefill FlashAttention (`_LONG_PREFILL_QUERY_LEN=8192`):** dispatches `aiter.flash_attn_varlen_func` over
  dequantized BF16 K/V (`1.28×` at `16K/128K`).
- **Fused `ergo_relu2_inplace` + maskless `_residual_norm_kernel` + `_SHARED_STREAM_MAX_TOKENS=512`** (`vllm/models/ergo/nvidia/`).
- **Accuracy (400q GSM8K greedy, `K=8` live block rejection, BF16-Q):** **`390/400 = 97.50%`** (`98.24%` non-truncated;
  `dev/round12/gsm8k_tp8_w4_bf16q_400.summary.txt`).

### Full 100% BF16-Q Compliant Frontier — FAST `1200s` (`K=6, AL=3.96`, all points measured on `aigmkt/ergo-vllm-261211:latest`)

Every single point on the green curve (`c1` through `c80`) runs with `--attention-config '{"disable_flashinfer_q_quantization":true}'`
(strict BF16 queries on all 64 layers), native BF16→FP32 reductions, and `AITER_GFX950_UA_SPLIT_REBALANCE=1` (`0.0%` errors
and `0` preemptions on `c1`–`c14`; `<= 0.1%` err on `c32`–`c80`):

| Point | Layout | Total tok/s/GPU | P90 Interactivity (`tok/s/user`) | Full-resp P90 | Output tok/s | TTFT p50 / p90 (ms) | vs Round 11 (FP8-Q) |
|---|---|---:|---:|---:|---:|---:|---|
| **`TP8 mono c1`** | TP8+EP8, mono, psi 128, 16K | **2,920** | **325.7** | 325.7 | 159 | 175 / 1,550 | `2,918 @ 334.0` |
| **`TP8 mono c4`** | TP8+EP8, mono, psi 128, 16K | **3,635** | **283.9** | 282.2 | 217 | 221 / 1,425 | `+2.0%` P90 (`3,759 @ 278.3`) |
| **`TP8 mono c8`** | TP8+EP8, mono, psi 128, 16K | **6,075** | **257.5** | 253.0 | 376 | 588 / 1,952 | `+0.9%` P90 (`6,110 @ 255.2`) |
| **`TP4 c6`** | TP4+EP4, mono, DBO, psi 128, 32K | **7,294** | **187.5** | 181.0 | 262 | 633 / 1,972 | `7,502 @ 192.7` |
| **`TP4 c8`** | TP4+EP4, mono, DBO, psi 128, 32K | **10,208** | **175.7** | 174.0 | 303 | 846 / 2,572 | **`+12.1%` P90** (`10,568 @ 156.7`) |
| **`TP4 c8 psi96`** | TP4+EP4, mono, DBO, psi 96, 16K | **10,235** | **171.7** | 168.1 | 303 | 802 / 2,032 | **`+5.6%` P90** (`10,237 @ 162.6`) |
| **`TP4 c10`** | TP4+EP4, mono, DBO, psi 128, 32K | **13,204** | **145.2** | 142.8 | 400 | 1,867 / 4,164 | **`+7.2%` P90** (`13,528 @ 135.5`) |
| **`TP4 c12`** | TP4+EP4, mono, DBO, psi 96, 16K | **14,047** | **136.1** | 132.9 | 355 | 1,474 / 3,428 | **`+3.1%` tput / `+13.3%` P90** (`13,627 @ 120.1`) |
| **`TP4 c14`** | TP4+EP4, mono, DBO, psi 128, 32K | **15,358** | **134.9** | 128.9 | 458 | 1,909 / 4,119 | **`+16.0%` P90** (`15,437 @ 116.3`) |
| **`TP8 c32`** | TP8+EP8, DBO, psi 96, 32K | **18,497** | **114.5** | 108.7 | 1,077 | 2,157 / 4,255 | **`+4.0%` tput / `+18.8%` P90** (`17,788 @ 96.4`) |
| **`TP8 c48`** | TP8+EP8, DBO, psi 96, 32K | **24,442** | **85.7** | 82.5 | 1,308 | 2,520 / 5,204 | New frontier point |
| **`TP8 c64`** | TP8+EP8, DBO, psi 96, 32K | **27,525** | **51.1** | 48.3 | 1,538 | 3,319 / 6,938 | **`+8.7%` tput / `+21.4%` P90** (`25,326 @ 42.1`) |
| **`TP8 c80`** | TP8+EP8, DBO, psi 96, 32K | **27,899** | **28.4** | 26.6 | 1,715 | 4,619 / 9,742 | New high-throughput point |

### Exact B300-parity `3600s` (`seed=42, warmup=10, thinking=true, K=8` live block rejection, BF16-Q, `MBT=32K, psi=96`)

| Point | Total tok/s/GPU | Full-resp P90 (`tok/s/user`) | Output tok/s | Live `AL` | TTFT p50 / p90 (ms) | TPOT p50 / p90 (ms) | Prefix Hit | OK / Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TP8 `c32`** | **23,013** | **70.9** | 1,142.8 | 4.16 *(B300: 4.14)* | 2,607 / 6,421 | 7.60 / 17.88 | 95.86% | 4,010 / 6 (`valid=True`) |
| **TP8 `c64`** | **26,115** | **22.6** | 1,653.3 | 4.06 *(B300: 4.05)* | 6,372 / 13,455 | 22.81 / 56.52 | 93.75% | 5,995 / 9 (`valid=True`) |

*(Note: Round 12's `3600s` runs kept `psi=96, MBT=32K`, which introduced `2.6–6.4 s` artificial TTFT wait on `94–96%` warm-cache
turns compared to B300's `psi=1, MBT=8192`; tuning `psi=1..16`, `MBT=8K/16K`, `MAX_SEQS=64`, and MXFP8 shared experts are the
primary Round 13 targets.)*

## Against SGLang on 8x B200, precision-compliant MI355X (round 11, 2026-12-11, superseded by BF16-Q policy)

![Pareto, compliant MI355X](pareto_mi355x_vs_b200_compliant.png)

MI355X precision-compliant points (`dev/round11/README.md`, `pareto_mi355x_vs_b200_compliant.csv`, `andyluo7/vllm`
branch `ergo/tp4-opt`): no INT4 QuickReduce (native BF16 inputs / FP32 accumulation), FP8 KV on the 16 global layers
only, BF16 SWA & draft KV, DSpark `K = 6` at golden AL `3.96`. Combines TP8 + EP8 (`c1/c4/c8` with `--monokernel`,
`c32/c64` with `DBO + OVERLAP_SHARED_AR=1`) and TP4 + EP4 (`c6-c16` with TP4 monokernel, `OVERLAP_SHARED_AR=1`, `DBO`,
and FP8 FA long-prefill threshold `6144`).

Every measured B200 SGLang point is strictly beaten on both throughput per GPU and P90 interactivity by a compliant
MI355X point:
- `c1`: **2,918 @ 334.0** vs B200 `2,879 @ 270.2` (`+1.4%` tput / `+23.6%` P90)
- `c8`: **6,110 @ 255.2** vs B200 `6,092 @ 207.8` (`+0.3%` / `+22.8%`)
- `TP4 c8`: **10,568 @ 156.7** (and `10,237 @ 162.6`) vs B200 `c16` `9,068 @ 152.8` (`+16.5%` / `+2.6%`)
- `TP4 c10`: **13,528 @ 135.5** vs B200 `c24` `11,950 @ 129.0` (`+13.2%` / `+5.0%`)
- `TP4 c12`: **13,627 @ 120.1** vs B200 `c32 pdi96` `13,340 @ 113.2` (`+2.2%` / `+6.1%`)
- `TP4 c14`: **15,437 @ 116.3** (and `15,169 @ 119.3`) vs B200 `c32 mrr40 pdi48` `14,751 @ 111.0` (`+4.7%` / `+4.8%`)
- `TP8 c32`: **17,788 @ 96.4** vs B200 `c32` `15,191 @ 54.2` (`+17.1%` / `+77.9%`)
- `TP8 c64`: **25,326 @ 42.1** (vs compliant MI350X `23,579 @ 33.3`, `+7.4%` / `+26.4%`)

## Against SGLang on 8x B200, precision-compliant MI350X (round 10, 2026-12-11)

![Pareto, compliant](pareto_mi350x_vs_b200_compliant.png)

MI350X points without INT4 QuickReduce (all-reduces with BF16 inputs and FP32 accumulation), from
`dev/round10/README.md` and `dev/round9/README.md` (`pareto_mi350x_vs_b200_compliant.csv`): TP8 + EP8 c1-c64 and
one TP4 + EP4 server on 4 GPUs at c6-c16; faded dots are off-frontier runs (psi 64/128/192, earlier reruns). Hollow
circles: the MoE-layer monokernel (up to 16 rows), not in the recipe. B200 points as below.

MI350X leads at c1-c8 (interactivity at equal or higher throughput) and at the throughput end (TP8 c32 16,918 @ 80.5
and c64 23,579 @ 33.3 vs B200's best 15,191 @ 54.2). Between 110 and 155 tok/s/user the two frontiers cross: TP4 c8
9,870 @ 149.6 vs B200 c16 9,068 @ 152.8, TP4 c10 13,207 @ 125.4 vs B200 c24 11,950 @ 129.0, TP4 c14 14,060 @ 98.5 vs
B200 c32 14,751 @ 111.0 (2-11 % lower interactivity at those B200 points).

## Against SGLang on 8x B200 (December 2026, rounds 6-7, superseded: INT4 QuickReduce)

The chart and table below used `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4` for prefill-size all-reduces; the
compliant recipe drops it (see above).

![Pareto](pareto_mi350x_vs_b200.png)

Both systems measured by us with the same client, corpus and settings: `agentx-harness` 1.0.14, `semianalysis_cc_traces_weka_062126`, FAST mode (1200 s, one warm-up request per lane), DSpark k=6 at InferenceX's golden acceptance length 3.96. Total throughput per GPU counts input (cached included) and output tokens; interactivity is 1 / P90 of the per-request inter-token latency. B200: `lmsysorg/sglang:ergo` with the SGLang cookbook's Balanced MegaMoE + DSpark + FP8 KV flags (`scripts/b200_sglang_point.sh`, raw artifacts not included). MI350X: the points below (`agentx_pareto.py` on `pareto_mi350x_vs_b200.csv`).

Every measured B200 point is beaten on both axes by a measured MI350X point (TP8 + EP8 on 8 GPUs, or, from round 7,
one TP4 + EP4 server on 4 GPUs, see the TP4 section below):

| B200 point | B200 tok/s/GPU @ tok/s/user | MI350X point | MI350X tok/s/GPU @ tok/s/user |
|---|---|---|---|
| c1 | 2,879 @ 270.2 | c1 | 2,896 @ 296.1 |
| c8, `--prefill-decode-interval 96` | 6,092 @ 207.8 | c10 | 7,390 @ 214.2 |
| c16, pdi 96 | 9,068 @ 152.8 | TP4 c8 | 10,008 @ 159.7 |
| c24, pdi 96 | 11,950 @ 129.0 | TP4 c10 | 13,458 @ 138.9 |
| c32, pdi 96 | 13,340 @ 113.2 | TP4 c12 | 13,695 @ 125.5 |
| c32, max running 40, pdi 48 | 14,751 @ 111.0 | TP4 c14 | 15,410 @ 113.0 |
| c32 (default) | 15,191 @ 54.2 | c32 | 17,830 @ 91.4 |
| c64, max running 72, pdi 16 | 10,946 @ 51.7 | c64, 32 active, psi 16 | 25,033 @ 41.7 |

With the TP4 points the margins are 3-13 % in throughput (10-13 % at B200 c16 and c24) at higher interactivity across B200's c16-c32
range (round 6, TP8 only: within noise at B200's 111 tok/s/user point and about 2 % behind at c16). Run-to-run noise
is about 2 % in throughput and up to 5-8 % in interactivity near the knee. The c1, c8 and c64 MI350X points are from
the `0011` image (sections below).

> **Precision note (December 2026).** The results in this file (rounds 5-8) used INT4 QuickReduce for
> prefill-size all-reduces (`VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4`). The official AgentX rules require native
> reductions (BF16 inputs, FP32 accumulation), so the current recipe drops it: points without it cost 0-3 % at TP8 and
> TP4 c8 and up to 11 % P90 interactivity at TP4 c12 (`dev/round9/README.md`, "Without INT4 QuickReduce").

MI350X recipe for this round: `0001`-`0014` (the monokernel in `0012`-`0013` is off without `--monokernel`), the tuned GEMM rows, `scripts/serve_recommended.sh` with `K=6`, golden AL 3.96, `--max-num-batched-tokens 32768` (16384 where noted), `--prefill-schedule-interval 96` (psi; 128 where noted), and the environment `VLLM_ROCM_ERGO_FUSED_AR_NORM=1 VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16`, Rust frontend. Results: `results/agentx-n1-*`, `results/agentx-n2-*` (two 8x MI350X nodes, 1000 W).

What this round changed and what each did:

- `0012`: the shared expert on a second stream (`VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1`), which also removes Inductor's copy of the MoE input; `0014` runs its relu2 in place (two launches instead of four). c16: 8,708 @ 148.4 -> 8,892 @ 153.2.
- Tuned bf16 GEMM rows for M 16-32 (5 rows; the tuner found no valid candidate for the other M 16-64 shapes). Within noise at c16, c24 129.3 -> 132.4.
- `0014`: `--prefill-schedule-min-decodes N` (the throttle only with at least N decoding requests, SGLang's `--prefill-decode-interval-min-bs`) and `--prefill-schedule-free-tokens N` (never throttle a prefill of at most N new tokens). Both cut TTFT (c16 p50 1,030 -> 165-650 ms) but cost P90 interactivity; none is on the frontier.
- `0012`-`0013`: an MoE-layer monokernel (`vllm/models/ergo/amd/mono`, one FlyDSL launch from the attention output to the next layer's input, 1-16 rows, `--monokernel`). Correct (outputs within 1e-6 cosine of a torch reference on 8 GPUs, coherent serving output), but not faster than the stock path yet: 63 / 114 / 138 us per layer at 1 / 8 / 16 rows against ~120 us for the same part of the stock layer at 8 rows; serving TPOT c1 2.42 vs 2.48 ms, c2 3.07 vs 2.54 ms.

## TP4 + EP4 servers (December 2026, round 7)

AgentX divides throughput by the GPUs a server uses. Following MarloweAI's SGLang setup on MI355X (one TP4 + EP4 server
on 4 GPUs; review of their stack in `dev/marlowe_review.md`), we measured one TP4 + EP4 server on 4 MI350X GPUs per
point, two servers per node on GPUs 0-3 and 4-7 (`dev/scripts/tp4_pair.sh`), otherwise this round's recipe (`K=6`,
golden AL 3.96, psi 96, 16K batched tokens). The TP4 KV pool is 11.3M tokens per server.

| Concurrency (one 4-GPU server) | TP4 + EP4 | + fused all-reduce boundary on 4 ranks |
|---|---|---|
| c6 | 7,168 @ 165.0 | |
| c8 | 9,947 @ 152.2 | 10,008 @ 159.7 |
| c10 | 13,339 @ 133.2 | 13,458 @ 138.9 |
| c12 | 13,720 @ 124.2 | 13,695 @ 125.5; psi 128 + 32K batched tokens: 13,799 @ 132.1 |
| c14 | 15,044 @ 106.1 | 15,410 @ 113.0 |
| c16 | 15,679 @ 90.4 | 15,690 @ 89.1 |

(tok/s/GPU @ P90 tok/s/user; results `results/agentx-n*-tp4*`, each a 4-GPU server, so per-GPU = total / 4.) A
repeat of the fused-boundary c8 / c12 points gave 10,008 @ 166.6 and 13,866 @ 124.8. psi 128 with 32K batched tokens
was within noise at c8, c10, c14 and c16. GSM8K on a TP4 server with the fused boundary: 97.04 %. The fused all-reduce
boundary now builds for four ranks (`andyluo7/amd-kernels`
branch `ergo-ranks4`, contract test passing on 4 and 8 ranks), which also turns on the shared-expert stream at TP4.

Against the B200 points: TP4 c8 beats B200 c16 (9,068 @ 152.8) by 10 % in throughput at higher interactivity, c10
beats B200 c24 (11,950 @ 129.0) by 13 %, c12 beats B200 c32 pdi 96 (13,340 @ 113.2), and c14 beats B200's best c32
(14,751 @ 111.0) on both axes. TP8 + EP8 stays better below about c8 (higher interactivity) and above c16 (higher
throughput). TTFT is higher at TP4 (p50 0.8-1.8 s).

The same stack rebased on vLLM main (`andyluo7/vllm` `ergo/rocm-all`, image from `dev/docker-main/`) decodes at the
same speed (identical decode-kernel time in a c8 / 32K profile, equal random-prompt throughput at c1-c16, 64K TTFT
3 % slower) and scores GSM8K 97.12 % (TP8) / 97.04 % (TP4), but its AgentX P90 interactivity is 6-12 % lower (TP8 c16
141.8 vs 150-153; TP4 c8 147.0 vs 160-167; TP4 c12 110.5 vs 125) with the median per-request ITL unchanged: the tail,
not the decode step, got slower. Not yet explained (candidates: the newer Rust frontend's streaming, scheduler
changes on main).

## Current recipe and numbers

- **Patches:** `patches/0001`–`0011`, and `patches/amd-kernels/0001`–`0002` on top of the pinned amd-kernels commit.
- **Server:** `scripts/serve_recommended.sh` (TP8+EP8, `ROCM_AITER_UNIFIED_ATTN`, FP8 KV on the global layers, DSpark k=8) with:
  - environment: `RUST_FRONTEND=1`, `VLLM_ROCM_ERGO_FUSED_AR_NORM=1`, `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4`, `VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16`;
  - `--max-model-len 1048576`, `--max-num-seqs` 2 x concurrency;
  - `--max-num-batched-tokens` 16384 below c=32, 32768 from c=32;
  - optional at c=64: `--enable-eplb` with 32 redundant experts. Measured on `0010` only (+1 %, better TTFT tail; GSM8K 97.2 %).

All rows below are one image (`0011` + amd-kernels `0002`) with these flags, in one sweep (`results/agentx-tep8-v22-final-*`):

| Concurrency | Output tok/s | Per GPU | Interactivity p50 (tok/s/user) | TTFT p50 / p90 (ms) | ITL p50 (ms) |
|---|---|---|---|---|---|
| 1 | 153 | 19 | 358 | 153 / 717 | 2.80 |
| 8 | 367 | 46 | 291 | 123 / 369 | 3.44 |
| 16 | 545 | 68 | 210 | 156 / 822 | 4.76 |
| 32 | 1,040 | 130 | 123 | 198 / 1,058 | 8.15 |
| 64 | 1,411 | 176 | 57 | 309 / 1,635 | 17.55 |

Round 4 at c=8 gave 289 tok/s and 221 tok/s/user.

GSM8K on this image: 97.35 % (97.1–97.5 % on earlier images).

Errors: none, except one at c=64 (1 of 1,905 requests). The client got "cannot write to closing transport" while sending a request body. The server log was gone by the time I looked, so I couldn't confirm the server's side.

Above 64 concurrent sessions the node is past saturation; see the c=128 rows below.

## Setup

- **Client:** `agentx profile` from `agentx-harness==1.0.14`, public corpus `semianalysis_cc_traces_weka_062126` (uncapped, up to ~520K-token inputs). FAST mode as in InferenceX: 1200 s, one warm-up request per lane. One fresh server per point. Script: `scripts/agentx_point.sh`; one-line summaries: `scripts/agentx_summary.py`.
- **Server:** `scripts/serve_recommended.sh` with
  - `--max-model-len 1048576`, `--max-num-batched-tokens 16384`, `--max-num-seqs` = 2 x concurrency (min 8);
  - prefix caching, FP8 KV on the global-attention layers;
  - the Rust frontend, `VLLM_ROCM_ERGO_FUSED_AR_NORM=1`.
- **Speculative decoding:** DSpark k=8 at InferenceX's golden acceptance length (`ergo-mxfp8` thinking_on, k=8: 4.28), through `rejection_sample_method=synthetic`. This is what InferenceX substitutes when adaptive verification is off.
- **Images:** vLLM image as in the top-level README plus `patches/0001`–`0006`; the rows below add `0007`–`0009` in turn.

## Results

Output tok/s for the whole node. Interactivity is aiperf's per-user output tok/s (p50).

| Concurrency | Image | Output tok/s | Interactivity p50 | TTFT p50 / p90 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---|---|---|---|---|
| 1 | + `0009` | 152 | 358 | 176 / 1,084 / 3,297 | 2.79 / 5.3 |
| 8 | round 4 (`0001`–`0006`) | 289 | 221 | 142 / 758 / 3,711 | 4.53 / 37.3 |
| 8 | + `0007` (no mid-serving JIT) | 302 | 219 | 146 / 726 / 2,856 | 4.55 / 28.4 |
| 8 | + `0008` (draft split-K attention) | 365 | 277 | 135 / 624 / 2,882 | 3.61 / 19.0 |
| 8 | + `0009` (router) | 365 | **284** | 129 / 547 / 2,910 | **3.52 / 15.0** |
| 16 | + `0008` | 501 | 207 | 181 / 1,525 / 40,756 | 4.83 / 160.5 |
| 32 | + `0008` | 996 | 100 | 246 / 1,713 / 8,833 | 10.00 / 73.4 |
| 64 | + `0008` | 1,214 | 46 | 418 / 3,487 / 58,342 | 21.55 / 195.7 |
| 64 | + `0008`, 32K batched tokens | 1,238 | 46 | 398 / 2,748 / 51,362 | 21.60 / 188.8 |
| 64 | + `0008`, 8K batched tokens | 1,187 | 46 | 415 / 5,118 / 72,882 | 21.85 / 124.2 |
| 32 | + `0009`, INT4 prefill all-reduce | 1,014 | 108 | 211 / 1,115 / 7,357 | 9.29 / 71.1 |
| 64 | + `0009`, INT4 prefill all-reduce | 1,350 | 52 | 362 / 2,310 / 45,117 | 19.29 / 147.7 |
| 16 | + `0009`, INT4 | 515 | 215 | 156 / 1,125 / 19,137 | 4.66 / 114.9 |
| 64 | + `0009`, INT4, 32K batched tokens | **1,368** | **52** | 343 / 2,195 / 35,592 | 19.28 / 132.2 |
| 128 | + `0009`, INT4 (256 seqs) | 768 | 13 | 1,310 / 88,801 / 181,218 | 75.21 / 202.5 |
| 128 | + `0009`, INT4, 64 seqs | 909 | 27 | 68,957 / 113,395 / 178,420 | 36.77 / 161.0 |
| 128 | + `0009`, INT4, 96 seqs | 807 | 19 | 28,532 / 104,471 / 179,301 | 52.87 / 202.9 |
| 32 | + `0010`, INT4, 32K batched tokens | 1,034 | 110 | 207 / 1,217 / 6,864 | 9.07 / 58.0 |
| 64 | + `0010`, INT4, 32K batched tokens | 1,386 | 54 | 326 / 1,756 / 27,479 | 18.66 / 142.9 |
| 64 | + `0010`, INT4, 32K, EPLB (32 redundant) | 1,398 | 53 | 329 / 1,464 / 22,388 | 19.03 / 138.9 |
| 1 | + `0011`, final flags | 153 | 358 | 153 / 717 / 2,079 | 2.80 / 5.7 |
| 8 | + `0011`, final flags | 367 | 291 | 123 / 369 / 1,552 | 3.44 / 16.7 |
| 16 | + `0011`, final flags | 545 | 210 | 156 / 822 / 26,449 | 4.76 / 79.8 |
| 32 | + `0011`, final flags | 1,040 | 123 | 198 / 1,058 / 18,069 | 8.15 / 58.4 |
| 64 | + `0011`, final flags | **1,411** | **57** | 309 / 1,635 / 30,387 | 17.55 / 117.4 |

No errors in any run. Per-point aiperf exports and vLLM counters are in `results/`.

### Notes on the workload

- **Low effective concurrency:** the traces pause between turns for tool calls. At 8 concurrent sessions about 1.5 requests are active on average, so c=8 measures single-stream decode, not batching.
- **Prefix caching works:** during the measured window the server hits 94–97 % against a theoretical 96–98 %. The counters in `summary.txt` also include each lane's cold warm-up request, so they read a few points lower.
- **KV capacity is ample:** at most 24 % of the KV pool is in use at 64 concurrent requests (37M tokens), so CPU offload isn't needed at these concurrencies.
- **ITL is flat with context length:** at c=8 it barely changes from 32K to 500K-token inputs.
- **c=128 is past saturation:** with 2 x concurrency sequences, up to 158 requests run at once (about 1,400 tokens per decode step plus prefill) and up to 120 queue. The server's prefix-hit rate falls to 87–89 % against a theoretical 95 %. Output drops below c=64 whether the running batch is capped at 64, 96 or 256 sequences.

## Changes

### `patches/0007`: no Triton compiles while serving

Profiles had shown "AITER two-stage reduce" at 91 % of decode time. That was the custom all-reduce spinning while one rank compiled a Triton kernel mid-run.

vLLM's JIT monitor caught compiles during the first 12 minutes of every run:
- AITER unified attention: about 14 split-KV variants;
- its reduce kernel;
- the Ergo MoE finalize: a variant for GEMM2 rows under 2 GiB;
- the route map: odd token counts;
- the KV-cache write: the DSpark drafter's mid-buffer slot-mapping slices.

The patch fixes them as follows:
- **Attention:** a startup warmup runs AITER's unified attention over about 1,250 batch shapes per layer type (about 30 s). It runs on a scratch cache laid out like the real one.
- **Route map and KV-cache write:** `do_not_specialize` on the two kernels.
- **MoE finalize:** a load-time compile of its smaller variant.

With the compile cache pre-warmed instead, c=8 throughput was within 1 % of a cold run, so the effect is on tail latency (TTFT p99 3.7 → 2.9 s) and on profiles, not on throughput.

### `patches/0008`: split-K for the DSpark draft's attention

The draft (5 Qwen3 layers on `TRITON_ATTN`) attends non-causally with an 8-token query block over a 32K sliding window. vLLM's Triton launcher sent non-causal batches to the 2D kernel: one program per KV head streaming the whole window. That was 540 µs per draft layer at 128K context, 17 % of a decode step.

The patch:
- lets non-causal batches of up to 8 query tokens use split-K (masks are per element, so the split is exact);
- splits only the window's tiles, widened by 7 keys for multi-token queries;
- uses 64 segments on gfx950 for batches of up to 8 requests (CUs / (32 × KV heads)). In a microbenchmark that was 2.4–3.6x faster at 1–8 requests and within 10 % at 15.

Draft attention dropped to 40 µs per layer. The Triton unified attention tests pass (1,676), including a new split-K vs 2D equivalence test for causal and non-causal short queries. Real acceptance on InstructCoder is unchanged (4.28 at c=1).

### `patches/0009`: router

- **Router GEMM:** Ergo's router GEMM (fp32 logits, 256 experts) now goes through vLLM's ROCm low-token kernel: 11 → 5.3 µs per layer at a 9-token verify step.
- **Routed scale:** the scaling factor is applied inside AITER's biased top-k instead of a separate multiply.

Together that is +6.6 % decode steps per second at 128K context and one request. The same experts are selected, and weights match within 1e-7.

### INT4 QuickReduce for prefill-size all-reduces (flags only; dropped from the recipe in round 9, not allowed for official results)

`VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16`.

At c=64 in steady state (2 s profile, 8 min into the run), GPU time splits:

| Kernels | Share |
|---|---|
| TP8 all-reduces of prefill-chunk activations (RCCL) | 34 % |
| Global-layer prefill attention over long prefixes (11–25 ms per call) | 32 % |
| MoE | 19 % |

RCCL already runs at about 345 GB/s bus bandwidth, near the link limit, so only fewer bytes help. These flags send messages of 16 MB and up (prefill chunks of 1,024 rows or more) through QuickReduce with INT4 codes. Decode-size all-reduces stay on the custom bf16 path.

| | RCCL (bf16) | INT8 | INT4 |
|---|---|---|---|
| TTFT, 16K / 64K-token prompt (c=1) | 763 / 2,344 ms | 727 / 2,237 ms | 610 / 1,879 ms |
| GSM8K (two runs each) | 97.1 / 97.5 % | 95.5 % (one run) | 97.5 / 96.7 % |

GSM8K is within run-to-run noise. AgentX: c=64 +11 % output and +13 % interactivity (1,214 → 1,350 tok/s; 46 → 52); c=32 +2 % (996 → 1,014). The c=64 row also includes `0009`, whose share at that concurrency is small.

### `patches/0010`: long prefill chunks through FP8 flash attention

At c=64, prefill attention on the 16 global layers is 32 % of GPU time.

- **Benchmark (one GPU):** AITER's unified attention reaches 1.2–1.4 PFLOPS (fp8) for a chunk over a long cached prefix. AITER's FP8 flash attention on a gathered contiguous copy of the sequence's K/V, gather included:

  | Chunk | Flash attention vs unified |
  |---|---|
  | 16K–32K tokens | 1.23–1.26x |
  | 8K tokens | 0.87x |

  The paged prefill kernel (`mha_batch_prefill`) has no FP8 instance for vLLM's 64-token interleaved K/V pages.
- **The patch:** sequences with chunks of 12K tokens or more at the end of the batch (where new prefills go) take the flash-attention path, one call each. The rest of the batch keeps unified attention.
- **Accuracy:** on mixed test batches with one or two long chunks, the outputs match unified attention to FP8 rounding (max abs difference 0.003–0.01).
- **AgentX c=64 (32K batched tokens):** output 1,368 → 1,386 tok/s; TTFT p90 2.2 → 1.8 s, p99 36 → 27 s. This was measured with the one-chunk version; the several-chunk version passes the test batches but wasn't re-run on AgentX.

### EPLB (flags only)

`--enable-eplb --eplb-config '{"num_redundant_experts":32}'` gives 36 experts per rank, inside the single-rank kernel's limit of 63. Ergo's model already supports redundant experts.

- **Balance:** at c=64, balancedness went from 0.52–0.73 in the first steps to 0.80–0.90 after rearrangement.
- **AgentX:** output +1 % (1,386 → 1,398 tok/s); TTFT p90 1.8 → 1.5 s, p99 27 → 22 s.
- **Accuracy:** GSM8K 97.2 %.

The gain is small because, at AgentX batch sizes, decode reads most local experts once per step either way.

### Prefill MoE (`patches/amd-kernels/0002`, `patches/0011`)

Ergo's per-expert output norm needs each route's GEMM2 row on its own before the weighted sum. AITER's CK-Tile path does this with a per-route stage 2 and a Triton finalize. Its block_m choice is already the best one: bf16 activations at block_m 64 from 16K routes, MXFP8 at block_m 32 below that, because FP8 activations at block_m 64 return wrong results (ROCm/aiter#9099).

The single-rank FlyDSL kernel was faster but stopped at 1,024 tokens. Running prefill through it in 1,024-token pieces would re-read all 32 local experts' weights per piece: about 292 µs per piece, so about 4.7 ms for 16K tokens.

`patches/amd-kernels/0002` takes calls of up to 32,767 tokens:
- **How:** separate launches for the row quant, a device-side sort (torch, no host sync), GEMM1 and GEMM2 at block_m 64, and the normalizing combine.
- **Why it's faster:** each expert's weights stream once per call.
- **Correctness:** bit-identical to the fused launch at 1,024 tokens. New tests at 1,025–4,096 tokens check it against the reference: the overall-match threshold is unchanged; the per-row floor is 0.9998 instead of 0.9999, because thousands of rows reach further into the tail. All 76 kernel tests pass.
- **The 32,767-token cap:** 32-bit slot offsets. A full 32,768-token batch falls back to the AITER path.

`patches/0011` sends vLLM's prefill chunks to it whenever the installed amd-kernels takes calls above 1,024 tokens.

One rank, bf16 rows, all steps included:

| Tokens | 4K | 8K | 16K | 32K |
|---|---|---|---|---|
| FlyDSL, prefill-size calls | 0.97 ms | 1.34 ms | 2.14 ms | 4.54 ms |
| AITER's two CK-Tile stages alone (no sort, quant or finalize) | 0.90 ms | | 2.97 ms | 5.82 ms |

Results with `0010` + `0011`:
- **TTFT at c=1:** 472 ms for a 16K-token prompt (610 before), 1,424 ms for 64K (1,879 before).
- **AgentX:** c=64 1,386 → 1,411 tok/s and interactivity 54 → 57; c=32 1,034 → 1,040, interactivity 110 → 123.
- **GSM8K:** 97.35 %.

### TP4 + EP4 (`patches/amd-kernels/0001`)

TP4 + EP4 needs 64 local experts per rank. The single-rank MoE kernel's sort held at most 63 experts, because one counter slot is kept for other ranks' routes. `patches/amd-kernels/0001` gives that slot its own place, so all 64 lanes of the scan can hold experts. Its new 64-expert tests pass along with the existing ones (69 in total). The image build applies it on top of the pinned amd-kernels commit.

One TP4 + EP4 instance on four GPUs (`TP=4 GPUS=0,1,2,3` in `serve_tep8.sh`; the fused all-reduce boundary is 8-rank only, so it's off):

- **Accuracy:** GSM8K 97.4 %.
- **InstructCoder:** 274 tok/s at c=1 and 1,046 at c=8. Per GPU at c=8 that is 1.5x TP8 + EP8 (1,392 on eight GPUs).

For AgentX, two such instances (`scripts/agentx_dp2tp4.sh`) each replayed half the sessions. That is DP2 × TP4 with perfect session affinity, which vLLM's least-loaded data-parallel routing would not give:

| Sessions (total) | Output tok/s (sum) | Interactivity p50 | Prefix hit (vs theory) | TP8 + EP8 |
|---|---|---|---|---|
| 32 | 916 | 117 / 129 | 88–90 % (96–97 %) | 1,034 tok/s, 110 |
| 64 | 819 | 41 / 44 | 79 % (95–96 %) | 1,386 tok/s, 54 |

Each instance holds 3.7M KV tokens against about 37M for TP8 + EP8. At 32 sessions per instance the working set no longer fits, prefix hits drop, and the extra prefill outweighs the cheaper decode. Per-user speed at c=32 is a little higher, but TP8 + EP8 stays the better layout for AgentX on one node.

### Tried, no gain

| Change | Result |
|---|---|
| QuickReduce FP (bf16, or the fp16 cast) for the prefill all-reduces | TTFT 2–5 % worse at 16K and 64K inputs |
| DSpark k=4 / 6 at their golden acceptance lengths (3.44 / 3.96) | Same throughput as k=8 at 8 and 32 concurrent; lower at 1 |
| Batched tokens 32K vs 16K at c=64 | +2 % (8K: −2 %) |

## Upstream

Everything is in this repo; nothing is posted upstream yet.
- **`patches/0007`–`0011`:** vLLM changes. `0008` (Triton split-K for non-causal short queries) and `0009`'s routed-scale change are model-independent.
- **`patches/amd-kernels/0001`–`0002`:** single-rank kernel changes. They sit on Inferact/amd-kernels#30, so they would follow that PR.
