<!-- Section to add to the bodies of Inferact/amd-kernels #30 and #31 (before "## Tests"). -->

## Op entry

`moe/relu2_norm_experts_common`, exported from `amd_kernels.moe`, is the entry of the gate-only ReLU² experts, keyed by (hidden, per-rank intermediate, top_k):
- `relu2_norm_expert_weights` / `prepare_relu2_norm_expert_weights`: one layer's experts in the kernel layouts, from the checkpoint layouts or, with `shuffled=True`, AITER's shuffled tensors as they are (no copy).
- `relu2_norm_experts` and `relu2_norm_experts_blocker`: the call and the reason it is not served (shapes, dtypes, local experts, up to 32,767 tokens a call).
- (#31) `relu2_norm_expert_parallel` / `prepare_relu2_norm_expert_parallel` / `relu2_norm_expert_parallel_blocker`: the fused EP MoE of one rank, keyed by (ranks, hidden, intermediate, top_k), for 2, 4 or 8 ranks.

Tests: `tests/moe/relu2_norm_experts_common` (6 passed in 8.69s on MI350X) checks that the entry's weights and call are bit for bit the package's at 1 and 1,024 rows, and the reasons on unserved weights, calls and EP layers. `tests/test_entry_convention.py` (38 passed in 5.14s), `tests/test_op_entries.py` (89 passed in 3.17s) and `tests/test_op_entries_prepare.py` (8 passed in 0.88s) pass. So do the package tests: `tests/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8` (76 passed in 70.14s) and `tests/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8` (3 passed in 190.18s).
