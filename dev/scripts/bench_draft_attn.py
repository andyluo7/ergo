"""Time vLLM's Triton unified attention on DSpark draft blocks (non-causal 8-token query blocks, 32K sliding
window, 1 KV head of 8 query heads per rank, bf16 paged KV, 16-token pages) at long contexts, with the launch
parameters the Triton backend uses (split-K scratch, 16 or 64 segments).
usage: python bench_draft_attn.py   (run once per vLLM tree; prints us per call)
"""

import torch
from triton.testing import do_bench

from vllm.v1.attention.ops.triton_unified_attention import unified_attention

torch.manual_seed(0)
dev = "cuda"
heads, kv_heads, hd, bs, q_len, window = 8, 1, 128, 16, 8, 32768
print(f"{'seqs':>4} {'ctx':>7} {'causal':>6} {'segments':>8} {'us':>8}")
for causal in (False, True):
    for num_seqs in (1, 4, 8):
        for ctx in (32768, 131072):
            for segs in (16, 64):
                nblk = num_seqs * (ctx // bs) + 8
                q = torch.randn(num_seqs * q_len, heads, hd, device=dev, dtype=torch.bfloat16)
                k = torch.randn(nblk, bs, kv_heads, hd, device=dev, dtype=torch.bfloat16)
                v = torch.randn_like(k)
                out = torch.empty_like(q)
                table = torch.arange(num_seqs * (ctx // bs), device=dev, dtype=torch.int32).view(num_seqs, -1)
                cu = torch.arange(num_seqs + 1, device=dev, dtype=torch.int32) * q_len
                used = torch.full((num_seqs,), ctx, device=dev, dtype=torch.int32)
                rows = num_seqs * q_len

                def run():
                    unified_attention(
                        q, k, v, out, cu, q_len, used, ctx, hd**-0.5, causal, (window - 1, 0), table,
                        0.0, None, None, None,
                        seq_threshold_3D=64,
                        num_par_softmax_segments=segs,
                        softmax_segm_output=torch.empty(rows, heads, segs, hd, device=dev),
                        softmax_segm_max=torch.empty(rows, heads, segs, device=dev),
                        softmax_segm_expsum=torch.empty(rows, heads, segs, device=dev),
                    )

                run()
                t = do_bench(run, warmup=20, rep=100) * 1e3
                print(f"{num_seqs:4d} {ctx:7d} {str(causal):>6} {segs:8d} {t:8.1f}")
