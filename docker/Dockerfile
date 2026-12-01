ARG BASE=vllm/vllm-openai-rocm:nightly-217c2e30eac02c272966b9606c5f3368fd4d08a2
FROM ${BASE}

# Python files that changed between the nightly's commit and PR #71117 + the
# AITER patch. Neither touches GPU code (C++ diffs are CPU-only), so the
# nightly's compiled extensions are used as is.
COPY vllm /tmp/ergo_overlay/vllm
RUN SP=$(python3 -c "import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))") && \
    cp -r /tmp/ergo_overlay/vllm/. "$SP/vllm/" && \
    rm -rf /tmp/ergo_overlay && \
    find "$SP/vllm" -name __pycache__ -prune -exec rm -rf {} + && \
    python3 -c "from vllm.model_executor.models.registry import ModelRegistry as R; \
assert 'ErgoForCausalLM' in R.get_supported_archs(), 'Ergo not registered'"
