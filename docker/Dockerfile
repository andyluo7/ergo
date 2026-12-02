ARG BASE=vllm/vllm-openai-rocm:nightly-217c2e30eac02c272966b9606c5f3368fd4d08a2
FROM ${BASE}

# FlyDSL MoE kernels used by patch 0005 (Ergo's ReLU² experts with the per-expert
# norm fused, and the opt-in fused expert-parallel layer): amd-kernels with the
# Ergo packages (andyluo7/amd-kernels, branch pr-ergo-fused-ep; Inferact/amd-kernels#30, #31). FlyDSL, AITER
# and torch come from the base image.
ARG AMD_KERNELS_SHA=1a3889b2bf399c34fd5e34a23ebc8c1c9c6ce0c1
RUN PIP_CONSTRAINT= pip install -q --no-deps \
      "amd-kernels @ git+https://github.com/andyluo7/amd-kernels@${AMD_KERNELS_SHA}" && \
    python3 -c "import amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8, \
amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8"

# Python files that changed between the nightly's commit and PR #71117 + the
# patches. Neither touches GPU code (C++ diffs are CPU-only), so the
# nightly's compiled extensions are used as is.
COPY vllm /tmp/ergo_overlay/vllm
RUN SP=$(python3 -c "import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))") && \
    cp -r /tmp/ergo_overlay/vllm/. "$SP/vllm/" && \
    rm -rf /tmp/ergo_overlay && \
    find "$SP/vllm" -name __pycache__ -prune -exec rm -rf {} + && \
    python3 -c "from vllm.model_executor.models.registry import ModelRegistry as R; \
assert 'ErgoForCausalLM' in R.get_supported_archs(), 'Ergo not registered'"
