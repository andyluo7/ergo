ARG BASE=vllm/vllm-openai-rocm:nightly-899943466f2da961fc8b31da38a951547966b749

FROM ${BASE} AS vllm_rs
COPY rust /src/rust
COPY rust-toolchain.toml /src/
RUN curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none >/dev/null && \
    . /root/.cargo/env && cd /src/rust && \
    rustup toolchain install "$(sed -n 's/^channel *= *"\(.*\)"/\1/p' /src/rust-toolchain.toml)" --profile minimal && \
    cargo build --release --bin vllm-rs --features native-tls-vendored && \
    cp target/release/vllm-rs /vllm-rs

FROM ${BASE}
ARG AMD_KERNELS_SHA=a4ba72b
RUN git clone -q https://github.com/andyluo7/amd-kernels /tmp/amd-kernels && cd /tmp/amd-kernels && \
    git checkout -q "${AMD_KERNELS_SHA}" && \
    PIP_CONSTRAINT= pip install -q --no-deps /tmp/amd-kernels && cd / && rm -rf /tmp/amd-kernels && \
    python3 -c "import amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8, \
amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8, \
amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8"
COPY vllm /tmp/ergo_overlay/vllm
RUN SP=$(python3 -c "import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))") && \
    cp -r /tmp/ergo_overlay/vllm/. "$SP/vllm/" && rm -rf /tmp/ergo_overlay && \
    find "$SP/vllm" -name __pycache__ -prune -exec rm -rf {} + && \
    python3 -c "from vllm.model_executor.models.registry import ModelRegistry as R; \
assert 'ErgoForCausalLM' in R.get_supported_archs(), 'Ergo not registered'"
COPY ergo_bf16_tuned_gemm_mi350x.csv add_tuned_gemm.py /tmp/
RUN python3 /tmp/add_tuned_gemm.py /tmp/ergo_bf16_tuned_gemm_mi350x.csv && rm /tmp/ergo_bf16_tuned_gemm_mi350x.csv /tmp/add_tuned_gemm.py
COPY --from=vllm_rs /vllm-rs /tmp/vllm-rs
RUN SP=$(python3 -c "import vllm, os; print(os.path.dirname(vllm.__file__))") && mv /tmp/vllm-rs "$SP/vllm-rs" && \
    "$SP/vllm-rs" --version
