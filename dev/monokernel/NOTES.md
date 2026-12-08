# Ergo MoE-layer monokernel (`patches/0012`–`0013`): design, status, lessons

Code: `vllm/models/ergo/amd/mono/` (from the patches), turned on with `--monokernel`. Test:
`tests/models/ergo/amd_mono/check_layer.py` (torchrun, 8 GPUs, random weights at Ergo's TP8 + EP8 shapes).

## Design

One persistent FlyDSL launch per MoE decoder layer and rank (256 CTAs x 512 threads, every CTA resident), from the
attention core (wo's input) to the next projection's input, for decode / DSpark-verify steps of 1–16 rows captured in
FULL CUDA graphs. Prefill, mixed and wider steps run the stock (compiled) model. Built on the sgl-amd-mono device
runtime (`common/`: tagged mailboxes, guard with deadlines and fail-stop, peer memory, epochs) and the Qwen3.8
`layer_block` pieces (bf16 GEMV, ops).

| stage | CTAs | work |
|---|---|---|
| oproj | all | wo GEMV (K 1024), bf16 partial -> AR1 |
| attention boundary | 0–63 | AR1, then one hand-off of row sums for both norms (post_attention_norm, ffn_norm), the residual mix -> RES1, x (bf16 XBUF + MXFP8 XQ/XQS) |
| router | 64–127 | 256 fp32 logits, K split 4 |
| shared up | 128–255 | 1024 rows, K split 2, relu2 -> HS |
| route | every CTA | sigmoid + bias top-8, renormalized x 2.828, this rank's union of experts |
| shared down | all | 8192 rows, K 1024 -> AR2 |
| ug | all | per (slot, 32 columns): MXFP8 x . MXFP4 w1 (scaled MFMA), relu2, MXFP8 -> INTER |
| down | all | 2 row groups x every slot, K split over 8 waves, bf16 y -> LDS, per-pick SSQ partials |
| enorm / combine | all | per-pick rstd (one CTA a pick), bf16(y rstd scale_e) x weight summed in top-k order -> AR3 |
| FFN boundary | 0–63 | AR2, AR3, one hand-off of row sums for all three norms (shared output norm, post_ffn_norm, next norm) |

All-reduces: one-shot (tagged pairs to every rank) up to 4 rows, two-shot above (push to the column owner, which
sums in rank order and broadcasts). The three norms of a boundary need one hand-off: the later norms' sums of squares
expand into sums known before the earlier rstd (e.g. sum (r1 P b + Q)^2 = r1^2 sum (Pb)^2 + 2 r1 sum PbQ + sum Q^2).

## Status (8x MI350X)

- Correct: res_out / out cosine 0.999999 against a torch reference at 1–16 rows; routed partials and router logits
  match; coherent serving output; captures widths 1, 2, 4, 8, 10, 12, 14, 16.
- Launch time (graph replay, routing concentrated on 64 experts): 63 / 114 / 138 us at 1 / 8 / 16 rows. Stock for the
  same part of a layer: ~120 us at 8 rows (a whole stock layer ~150 us incl. ~28 us attention).
- Serving A/B (random 4K prompts, golden AL 3.96, k6): TPOT c1 2.42 vs 2.48 ms stock, c2 (14 rows) 3.07 vs 2.54 ms.
  Not a win yet: the in-launch hand-off chain (~70 us of non-MoE time at 8 rows) costs about what stock's kernel
  boundaries cost, and every layer waits for the rank with the most experts (EP).
- AgentX c16–c32 steps are mostly 14–70 rows, past the launch's widths.

Timeline at 8 rows (us from launch start): x ready 17, route 31, shared down 35, ug 46 (+9 waiting for the slowest
CTA), down 77, combine 81, AR3 ~97 (rank skew), end 107.

## What would make it win

- Overlap instead of sequence: router / top-k / shared expert under the AR1 tail; down slots as their ug tasks finish
  (not after every ug task); the final row-sum hand-off (~10 us at 8–16 rows) under the combine.
- Fewer bytes on XGMI: sentinel (untagged) words for the all-reduces.
- The next layer's attention front (qkv GEMV, q/k norm, RoPE, KV insert) inside the launch.
- Widths 24–64 (token tiles of 16, x and INTER through L2) to cover AgentX c16–c32.

## Lessons

- A masked buffer load reads zeros only through a descriptor bounded with `num_records`; an unbounded one reads
  base + 2 GiB and faults. Bound every descriptor that a stray index could reach.
- GPU faults inside a persistent launch can leave a GPU unable to rejoin the XGMI hive (`psp LOAD_TA failed 0x54`);
  a reboot, driver reload or VF reset from the guest did not fix it, a host power cycle did. Test new stages one at a
  time with `--upto` and short deadlines.
- A FlyDSL jit launcher's own call costs ~0.5 s of host time per launch; launch through the compiled callable
  (`common.precompile.run_compiled`).
- gfx950 returns a wave's vector loads in issue order: issue the loads a stage needs first, prefetches after them.
- `put_words` / `poll` move at most two (value, tag) pairs per access (a buffer op carries 4 dwords).
- The embedding's masked-input helper is torch.compiled and autotunes on first call; inside a graph capture run it
  with `torch.compiler.set_stance("force_eager")`.

## Dev loop

`dev/scripts/`: `sync.sh` copies the package and tests to a node, `run.sh` mounts them over the image's package,
`check.sh` runs the 8-GPU check (`--upto x|route|ug|down|experts|all`, `--widths`, `--bench N` graph timing,
`--timeline` per-CTA stage stamps, `--hot N` concentrated routing, `--nostop` to read the guard words),
`compile_check.py` traces without a GPU. `serve_mono*.sh` serves with `--monokernel` and runs GSM8K,
`speed_arm.sh` the TPOT A/B, `prof_arm.sh` a stock / mono profile. `n.sh` / `n2.sh` need `NODE1` / `NODE2`.
