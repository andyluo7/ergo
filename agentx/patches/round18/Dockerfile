FROM docker.io/vllm/vllm-openai-rocm:nightly-c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247

ARG VLLM_SITE=/usr/local/lib/python3.14/dist-packages

COPY amd_kernels /tmp/amd_kernels_new
COPY aiter_overlay /tmp/aiter_overlay
COPY vllm_overlay /tmp/vllm_overlay

RUN rm -rf "${VLLM_SITE}/amd_kernels" && \
    cp -a /tmp/amd_kernels_new "${VLLM_SITE}/amd_kernels" && \
    cp -a /tmp/aiter_overlay/. "${VLLM_SITE}/aiter/" && \
    cp -a /tmp/vllm_overlay/vllm/. "${VLLM_SITE}/vllm/" && \
    rm -rf /tmp/amd_kernels_new /tmp/aiter_overlay /tmp/vllm_overlay && \
    python3 -m compileall -q -f \
      "${VLLM_SITE}/amd_kernels" \
      "${VLLM_SITE}/vllm/models/ergo/amd" \
      "${VLLM_SITE}/vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store" \
      "${VLLM_SITE}/vllm/v1/core" \
      "${VLLM_SITE}/vllm/v1/attention/backends/rocm_aiter_fa.py" \
      "${VLLM_SITE}/vllm/distributed/eplb" \
      "${VLLM_SITE}/vllm/config" \
      "${VLLM_SITE}/vllm/v1/worker/gpu/sample" \
      "${VLLM_SITE}/vllm/v1/worker/gpu/spec_decode" \
      "${VLLM_SITE}/vllm/v1/worker/gpu/model_runner.py" \
      "${VLLM_SITE}/vllm/v1/worker/gpu/eplb_utils.py" \
      "${VLLM_SITE}/vllm/v1/worker/gpu/cudagraph_utils.py"
