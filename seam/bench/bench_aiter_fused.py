"""Time aiter's fused_all_reduce_rmsnorm_moe_route (Gluon, gfx950) at Ergo's shape
(prior art for Seam-B: AR + residual add + RMSNorm + MXFP8 + router + top-8 + moe_sorting),
next to vLLM's all-reduce, HIP-graph replay.

cd /var/home/ergo/ergo; VLLM_ROCM_USE_AITER=1 torchrun --nproc-per-node 8 seam/bench/bench_aiter_fused.py
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "seam", "bench"))

from bench_seam_b import init_dist, time_graph  # noqa: E402


def main():
    rank, world = init_dist()
    from aiter.ops.triton.comms.fused.all_reduce_rmsnorm_moe_route import (
        AllReduceRmsnormMoeRoute,
        fused_all_reduce_rmsnorm_moe_route,
    )
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce

    dev = torch.device("cuda")
    H, E, K = 8192, 256, 8
    rows_list = [int(r) for r in os.environ.get("ROWS", "18 72 144 216 256").split()]
    comm = AllReduceRmsnormMoeRoute(get_tp_group().cpu_group, max(rows_list), H, E, K, router_fp32=False)
    for t in comm.warmup_tokens():
        pass
    g = torch.Generator(device=dev).manual_seed(0)
    norm_w = (1 + 0.1 * torch.randn(H, device=dev, generator=g)).to(torch.bfloat16)
    router_w = (0.02 * torch.randn(E, H, device=dev, generator=g)).to(torch.bfloat16)
    bias = (0.1 * torch.randn(E, device=dev, generator=g)).float()
    if rank == 0:
        print(f"{'rows':>5} {'vllm_ar':>8} {'fused':>8} {'fused_noq':>9}", flush=True)
    for rows in rows_list:
        x = torch.randn(rows, H, device=dev, dtype=torch.bfloat16)
        res = torch.randn(rows, H, device=dev, dtype=torch.bfloat16)
        outs = {}

        def call(quant=True):
            return fused_all_reduce_rmsnorm_moe_route(
                x, res, norm_w, 1e-6, router_w, comm, correction_bias=bias, scoring="sigmoid",
                renormalize=True, routed_scaling_factor=2.8284271247461903, quant=quant,
                out=outs.setdefault(quant, {}))

        o = call()
        o2 = call(False)
        for k, v in o.items():
            outs[True].setdefault(k, v)
        for k, v in o2.items():
            outs[False].setdefault(k, v)
        tv = time_graph(lambda: tensor_model_parallel_all_reduce(x), 50, 20)
        tf = time_graph(lambda: call(True), 50, 20)
        tn = time_graph(lambda: call(False), 50, 20)
        if rank == 0:
            print(f"{rows:5d} {tv:8.2f} {tf:8.2f} {tn:9.2f}", flush=True)
    torch.distributed.barrier()
    comm.close()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
