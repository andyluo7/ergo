Two gaps I hit with the AITER unified attention warmup on Amazon Ergo + DSpark (MI350X, TP8, sliding-window + global layers, FP8 KV on the global layers only), in case they help this PR:

1. Split-KV variants by layer type. Long-context steps compiled `_unified_attention_gluon_kernel` and `reduce_segments` variants while serving, once per layer type (bf16 sliding-window and FP8 global caches differ in constexprs). Warming a grid of sequences x query lengths x key lengths on a scratch cache laid out like each layer type's cache removed them.
2. `reshape_and_cache_kernel_flash` specializes on the alignment of `slot_mapping_ptr`. The DFlash/DSpark drafter passes mid-buffer slot-mapping slices, so an unaligned variant compiles mid-serving. `@triton.jit(do_not_specialize_on_alignment=["slot_mapping_ptr"])` avoids it; one scalar load per token gains nothing from the alignment.

With `--jit-monitor-verbose`, a 16K / 64K / mixed 24K-prompt run logged 24 mid-serving compilations (3 kernels x 8 ranks) on main and none with both changes. The change is on `andyluo7/vllm` branch `ergo/aiter-unified-attn` (commit "no mid-serving Triton JIT") if you want to fold it in.
