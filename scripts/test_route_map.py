"""Check `route_major_permute_map` (one Triton launch) against the PyTorch ops it
replaces: route_major_moe_output plus marking routes outside AITER's 0/1 mask.

  docker run --rm --device /dev/kfd --device /dev/dri --group-add video -e HIP_VISIBLE_DEVICES=0 \
      -v $PWD:/w --entrypoint python3 vllm-rocm-ergo:aiter /w/scripts/test_route_map.py
"""

import torch

from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    route_major_permute_map,
)
from vllm.model_executor.layers.fused_moe.moe_output import route_major_moe_output

dev = "cuda"
torch.manual_seed(0)
E_GLOB, K = 256, 8
for rank in (0, 3, 7):
    # vLLM's AITER expert mask: one entry per global expert plus a 0 sentinel.
    mask = torch.zeros(E_GLOB + 1, dtype=torch.int32, device=dev)
    mask[rank * 32 : (rank + 1) * 32] = 1
    for T in (1, 7, 64, 448, 4096):
        ids = torch.randint(0, E_GLOB, (T, K), device=dev, dtype=torch.int32)
        ids[torch.rand(T, K, device=dev) < 0.05] = -1  # padding routes
        for m in (mask, None):
            ref = route_major_moe_output(
                torch.zeros(T, K, 1, device=dev), torch.ones(T, K, device=dev), ids, None
            ).expanded_idx_to_permuted_idx
            if m is not None:
                ref = ref.masked_fill(m[ids.clamp(min=0)] == 0, -1)
            got = route_major_permute_map(ids, m)
            assert got.dtype == ref.dtype and torch.equal(got, ref), (rank, T, m is None)
print("route_major_permute_map matches for all cases")
