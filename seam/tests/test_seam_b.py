"""Seam-B vs today's chain (production ops), numerics + timing.

cd /var/home/ergo/ergo; VLLM_ROCM_USE_AITER=1 torchrun --nproc-per-node 8 seam/tests/test_seam_b.py [--real-layer 1] [--bench]

Input: the attention core [T, 1024] (or with --no-oproj the O-projection partial); outputs: residual_out fp32, x bf16.
"""

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "seam", "bench"))

from bench_seam_b import init_dist, time_graph  # noqa: E402

from seam.reference import ProductionChain, load_layer, make_inputs, random_layer  # noqa: E402
from seam.seam_b import SeamB  # noqa: E402


def bf16_ulps(a, b):
    """|a - b| in bf16 ulps of b (elementwise)."""
    ai = a.view(torch.int16).int()
    bi = b.view(torch.int16).int()
    # sign-magnitude -> monotonic
    ai = torch.where(ai < 0, -32768 - ai, ai)
    bi = torch.where(bi < 0, -32768 - bi, bi)
    return (ai - bi).abs()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 18, 72, 144, 216, 256])
    ap.add_argument("--real-layer", type=int, default=None)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--roles", default="2,2,4")
    ap.add_argument("--no-chain-bench", action="store_true")
    ap.add_argument("--no-oproj", action="store_true", help="seam input = the O-projection partial")
    a = ap.parse_args()
    rank, world = init_dist()
    from vllm.distributed import get_tp_group

    dev = torch.device("cuda")
    w = load_layer(a.real_layer, rank, dev) if a.real_layer is not None else random_layer(rank, dev)
    chain = ProductionChain(w)
    seam = SeamB(get_tp_group().cpu_group, rank, dev, tuple(int(v) for v in a.roles.split(",")))
    ok = True
    for rows in a.rows:
        for rep in range(a.repeat):
            inp, residual = make_inputs(rows, rank, dev, seed=1 + rep)
            part = chain.oproj(inp)
            res_ref, x_ref = chain.norm(chain.allreduce(part.clone()), residual)
            oproj = not a.no_oproj
            res, x = seam(inp if oproj else part, residual, w, oproj=oproj)
            torch.cuda.synchronize()
            # fp32 reference: fp32 O projection, fp32 all-reduce, fp32 norm
            p32 = inp.float() @ w.wo.float().t()
            torch.distributed.all_reduce(p32)
            r1 = torch.rsqrt(p32.pow(2).mean(-1, keepdim=True) + 1e-12)
            res32 = w.branch_coef * (p32 * r1 * w.post_attention_norm) + w.residual_coef * residual
            x32 = res32 * torch.rsqrt(res32.pow(2).mean(-1, keepdim=True) + 1e-12) * w.ffn_norm
            rms_r = res32.pow(2).mean(-1, keepdim=True).sqrt()
            rms_x = x32.pow(2).mean(-1, keepdim=True).sqrt()

            def errs(r_, x_):
                return (((r_ - res32).abs() / rms_r).max().item(), ((x_.float() - x32).abs() / rms_x).max().item())

            e_seam, e_prod = errs(res, x), errs(res_ref, x_ref)
            ul = bf16_ulps(x, x_ref)
            frac = (ul > 0).float().mean().item()
            xs = [torch.empty_like(x) for _ in range(world)]
            torch.distributed.all_gather(xs, x)
            same = all(torch.equal(xs[0], o) for o in xs)
            # as accurate as production (vs fp32), with a floor for the bf16 rounding of x
            good = same and e_seam[0] <= max(2 * e_prod[0], 1e-5) and e_seam[1] <= max(2 * e_prod[1], 2 ** -7)
            ok &= good
            dres, mx = e_seam
            if rank == 0 and (rep == 0 or not good):
                print(f"rows {rows:4d} rep {rep}: vs fp32 (err/rms) seam res {dres:.1e} x {mx:.1e} | prod res {e_prod[0]:.1e} x {e_prod[1]:.1e}; "
                      f"(bits differ {100 * frac:.3f}%, max {ul.max().item()} ulp); same on ranks {same}{'' if good else '  <-- FAIL'}", flush=True)
    flag = torch.tensor([int(ok)], device=dev)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    if rank == 0:
        print("PASS" if flag.item() else "FAIL", flush=True)
    if a.bench:
        if rank == 0:
            print(f"{'rows':>5} {'chain':>8} {'seam':>8}  (us per layer, graph replay; chain = {'AR+norm' if a.no_oproj else 'oproj+AR+norm'})")
        for rows in a.rows:
            inp, residual = make_inputs(rows, rank, dev)
            part = chain.oproj(inp)
            res_o, x_o = torch.empty_like(residual), torch.empty_like(part)
            oproj = not a.no_oproj
            if oproj:
                tc = 0.0 if a.no_chain_bench else time_graph(
                    lambda: chain.norm(chain.allreduce(chain.oproj(inp)), residual), 50, 20)
                ts = time_graph(lambda: seam(inp, residual, w, res_o, x_o), 50, 20)
            else:
                tc = 0.0 if a.no_chain_bench else time_graph(lambda: chain.norm(chain.allreduce(part), residual), 50, 20)
                ts = time_graph(lambda: seam(part, residual, w, res_o, x_o, oproj=False), 50, 20)
            if rank == 0:
                print(f"{rows:5d} {tc:8.2f} {ts:8.2f}", flush=True)
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
