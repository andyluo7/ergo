"""Time today's post-attention chain (and later the seam) per Ergo MoE layer, HIP-graph replay, no profiler.

torchrun --nproc-per-node 8 seam/bench/bench_seam_b.py [--rows 18 72 144 216 256] [--real-layer 1] [--reps 50]

Each op and the whole chain are captured in their own graph of `--reps` back-to-back calls; the replay time / reps is
the per-layer cost. Rank 0 prints the median over `--iters` replays.
"""

import argparse
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from seam.reference import ProductionChain, load_layer, make_inputs, random_layer  # noqa: E402


def init_dist():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    cfg = VllmConfig()
    ctx = set_current_vllm_config(cfg)
    ctx.__enter__()
    init_distributed_environment(world, rank, "env://", int(os.environ["LOCAL_RANK"]), "nccl")
    initialize_model_parallel(tensor_model_parallel_size=world)
    return rank, world


def time_graph(fn, reps, iters):
    from vllm.distributed.parallel_state import graph_capture

    torch.cuda.synchronize()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with graph_capture(torch.device("cuda")) as gc:
        with torch.cuda.graph(g, stream=gc.stream):
            for _ in range(reps):
                fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    out = []
    for _ in range(iters):
        torch.distributed.barrier()
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        out.append(s.elapsed_time(e) * 1000 / reps)
    return statistics.median(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[18, 72, 144, 216, 256])
    ap.add_argument("--real-layer", type=int, default=None)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    rank, _ = init_dist()
    dev = torch.device("cuda")
    w = load_layer(a.real_layer, rank, dev) if a.real_layer is not None else random_layer(rank, dev)
    chain = ProductionChain(w)
    if rank == 0:
        print(f"weights: {'layer %d' % a.real_layer if a.real_layer is not None else 'random'}; "
              f"us per layer (graph replay of {a.reps} calls, median of {a.iters})")
        print(f"{'rows':>5} {'oproj':>8} {'allred':>8} {'norm':>8} {'route':>8} {'sum':>8} {'chain':>8}")
    for rows in a.rows:
        inp, residual = make_inputs(rows, rank, dev)
        branch = chain.allreduce(chain.oproj(inp))
        _, x = chain.norm(branch, residual)
        t = {
            "oproj": time_graph(lambda: chain.oproj(inp), a.reps, a.iters),
            "allred": time_graph(lambda: chain.allreduce(branch), a.reps, a.iters),
            "norm": time_graph(lambda: chain.norm(branch, residual), a.reps, a.iters),
            "route": time_graph(lambda: chain.route(x), a.reps, a.iters),
            "chain": time_graph(lambda: chain(inp, residual), a.reps, a.iters),
        }
        if rank == 0:
            s = t["oproj"] + t["allred"] + t["norm"] + t["route"]
            print(f"{rows:>5} {t['oproj']:8.2f} {t['allred']:8.2f} {t['norm']:8.2f} {t['route']:8.2f} "
                  f"{s:8.2f} {t['chain']:8.2f}", flush=True)
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
