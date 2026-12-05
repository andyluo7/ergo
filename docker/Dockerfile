ARG BASE=vllm/vllm-openai-rocm:nightly-217c2e30eac02c272966b9606c5f3368fd4d08a2

# vllm-rs (the Rust frontend, VLLM_USE_RUST_FRONTEND=1) built from the PR's sources on the base image, so it links
# against the same glibc.
FROM ${BASE} AS vllm_rs
COPY rust /src/rust
COPY rust-toolchain.toml /src/
RUN curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none >/dev/null && \
    . /root/.cargo/env && cd /src/rust && \
    rustup toolchain install "$(sed -n 's/^channel *= *"\(.*\)"/\1/p' /src/rust-toolchain.toml)" --profile minimal && \
    cargo build --release --bin vllm-rs --features native-tls-vendored && \
    cp target/release/vllm-rs /vllm-rs

FROM ${BASE}

# FlyDSL MoE kernels used by patch 0005 (Ergo's ReLU² experts with the per-expert
# norm fused, and the opt-in fused expert-parallel layer): amd-kernels with the
# Ergo packages (andyluo7/amd-kernels, branch ergo-round4: Inferact/amd-kernels#30, #31 plus the round-4 kernels),
# with patches/amd-kernels on top (64 local experts for TP4 + EP4). FlyDSL, AITER and torch come from the base image.
ARG AMD_KERNELS_SHA=a42ab35d6e09a23a851aed097d21d982e81b7380
COPY ak-patches /tmp/ak-patches
RUN git clone -q https://github.com/andyluo7/amd-kernels /tmp/amd-kernels && cd /tmp/amd-kernels && \
    git checkout -q "${AMD_KERNELS_SHA}" && for p in /tmp/ak-patches/*.patch; do git apply "$p"; done && \
    PIP_CONSTRAINT= pip install -q --no-deps /tmp/amd-kernels && cd / && rm -rf /tmp/amd-kernels /tmp/ak-patches && \
    python3 -c "import amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8, \
amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8, \
amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8"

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
# AITER bf16 GEMM rows tuned for Ergo's TP8 decode projections on MI350X (gfx950, 256 CUs); a shape already in one
# of AITER's tables is left out (AITER raises on duplicate rows across its tables).
COPY ergo_bf16_tuned_gemm_mi350x.csv add_tuned_gemm.py /tmp/
RUN python3 /tmp/add_tuned_gemm.py /tmp/ergo_bf16_tuned_gemm_mi350x.csv && rm /tmp/ergo_bf16_tuned_gemm_mi350x.csv /tmp/add_tuned_gemm.py
COPY --from=vllm_rs /vllm-rs /tmp/vllm-rs
RUN SP=$(python3 -c "import vllm, os; print(os.path.dirname(vllm.__file__))") && mv /tmp/vllm-rs "$SP/vllm-rs" && \
    "$SP/vllm-rs" --version
