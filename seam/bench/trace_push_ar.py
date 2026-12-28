"""Per-phase clock stamps of seam.push_ar in steady state (HIP graph of 20 launches; the
last launch's stamps). torchrun 8 ranks; ROWS env."""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "seam", "bench"))
from bench_seam_b import init_dist  # noqa
from seam.push_ar import PushAllReduce, BLOCKS  # noqa
from seam.seam_b import SeamB  # noqa
from seam.reference import random_layer  # noqa
KIND = os.environ.get("KIND", "ar")

rank, world = init_dist()
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import graph_capture
dev = torch.device("cuda")
if KIND == "ar":
    ar = PushAllReduce(get_tp_group().cpu_group, rank, dev)
else:
    sb = SeamB(get_tp_group().cpu_group, rank, dev)
    w = random_layer(rank, dev)
    resid = None

    def ar(x, out, tr):
        global resid
        if resid is None or resid.shape[0] != x.shape[0]:
            resid = torch.randn(x.shape[0], 8192, device=dev)
            ar.ro, ar.xo = torch.empty_like(resid), torch.empty_like(x)
            ar.a = torch.randn(x.shape[0], 1024, device=dev, dtype=torch.bfloat16)
        sb(ar.a, resid, w, ar.ro, ar.xo, tr)
NAMES = ["start", "pushed", "own_poll", "own_done", "ag_poll", "end", "gemm"]
for rows in [int(r) for r in os.environ.get("ROWS", "1 216").split()]:
    x = torch.randn(rows, 8192, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    tr = torch.zeros(BLOCKS, 8, 8, dtype=torch.int64, device=dev)
    tr2 = torch.zeros_like(tr)
    for _ in range(3):
        ar(x, out, tr)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with graph_capture(dev) as gc:
        with torch.cuda.graph(g, stream=gc.stream):
            for i in range(20):
                ar(x, out, tr if i % 2 == 0 else tr2)
    for it in range(5):
        torch.distributed.barrier(); torch.cuda.synchronize()
        tr.zero_(); torch.cuda.synchronize()
        g.replay(); torch.cuda.synchronize()
    a_end = tr.view(-1, 8)[:, 5].max()  # launch 18
    b_start = tr2.view(-1, 8)[:, 0].min()  # launch 19
    b_end = tr2.view(-1, 8)[:, 5].max()
    gap = f"gap launch end->next start {(b_start - a_end).item() * 0.01:.2f} us, body {(b_end - b_start).item() * 0.01:.2f} us; "
    t = tr2.view(-1, 8)
    t0 = t[:, 0].min()
    rel = (t - t0).float() * 0.01  # us
    own = t[:, 2] != 0
    parts = []
    for k, n in enumerate(NAMES):
        sel = rel[own, k] if k in (2, 3) else rel[:, k]
        if k in (1, 4, 6):
            sel = rel[t[:, k] != 0, k]
        if sel.numel():
            parts.append(f"{n} {sel.median().item():.2f}/{sel.max().item():.2f}")
    from bench_seam_b import time_graph
    t_tr = time_graph(lambda: ar(x, out, tr), 50, 20)
    t_no = time_graph(lambda: ar(x, out, None), 50, 20)
    gap = gap + f"graph us/launch traced {t_tr:.2f} untraced {t_no:.2f}; "
    line = f"rows {rows} rank {rank} " + gap + "(med/max us): " + "; ".join(parts)
    outs = [None] * world
    torch.distributed.all_gather_object(outs, line)
    if rank == 0:
        print("\n".join(outs[:4]), flush=True)
torch.distributed.destroy_process_group()
