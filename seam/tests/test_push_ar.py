"""Correctness + timing of seam.push_ar vs vLLM's all-reduce.

cd /var/home/ergo/ergo; VLLM_ROCM_USE_AITER=1 torchrun --nproc-per-node 8 seam/tests/test_push_ar.py [--rows ...] [--bench]
"""

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "seam", "bench"))

from bench_seam_b import init_dist, time_graph  # noqa: E402

from seam.push_ar import PushAllReduce  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 18, 72, 144, 216, 256])
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--roles", nargs="+", default=["3,1,4"], help="pusher,owner,gatherer waves; several to sweep")
    a = ap.parse_args()
    rank, world = init_dist()
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce

    dev = torch.device("cuda")
    roles = [tuple(int(v) for v in r.split(",")) for r in a.roles]
    ar = PushAllReduce(get_tp_group().cpu_group, rank, dev, roles[0])
    ok = True
    for rows in a.rows:
        for rep in range(a.repeat):
            g = torch.Generator(device=dev).manual_seed(1000 * rows + 17 * rank + rep)
            x = torch.randn(rows, 8192, device=dev, dtype=torch.bfloat16, generator=g)
            out = ar(x)
            torch.cuda.synchronize()
            parts = [torch.empty_like(x) for _ in range(world)]
            torch.distributed.all_gather(parts, x)
            ref = torch.zeros(rows, 8192, device=dev, dtype=torch.float32)
            for p in parts:  # rank order, fp32, then bf16
                ref += p.float()
            ref = ref.to(torch.bfloat16)
            exact = torch.equal(out, ref)
            # every rank must hold the same bits
            outs = [torch.empty_like(out) for _ in range(world)]
            torch.distributed.all_gather(outs, out)
            same = all(torch.equal(outs[0], o) for o in outs)
            prod = tensor_model_parallel_all_reduce(x.clone())
            d = (out.float() - prod.float()).abs().max().item()
            good = exact and same
            ok &= good
            if rank == 0 and rep == 0:
                print(f"rows {rows:4d}: exact-vs-fp32-rank-order {exact} same-on-ranks {same} "
                      f"max|seam-vllm| {d:.3g}", flush=True)
            if not good and rank == 0:
                print(f"  FAIL rows {rows} rep {rep}", flush=True)
    flag = torch.tensor([int(ok)], device=dev)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    if rank == 0:
        print("PASS" if flag.item() else "FAIL", flush=True)
    if a.bench:
        if rank == 0:
            print(f"{'rows':>5} {'vllm_ar':>8} {'seam_ar':>8}")
        for rows in a.rows:
            x = torch.randn(rows, 8192, device=dev, dtype=torch.bfloat16)
            out = torch.empty_like(x)
            tv = time_graph(lambda: tensor_model_parallel_all_reduce(x), 50, 20)
            ts = []
            for r in roles:
                ar.roles = r
                ts.append(time_graph(lambda: ar(x, out), 50, 20))
            if rank == 0:
                print(f"{rows:5d} {tv:8.2f} " + " ".join(f"{r}:{t:6.2f}" for r, t in zip(a.roles, ts)), flush=True)
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
