#!/bin/bash
# image main4-bf16q: BF16 queries on the FP8-KV layers (no query quantization, no FP8 flash-attention long prefill)
set -e
SP=/usr/local/lib/python3.14/dist-packages
rm -rf /tmp/bf16q && mkdir -p /tmp/bf16q && cd /tmp/bf16q
id=$(docker create vllm-rocm-ergo:main4); docker cp $id:$SP/vllm/v1/attention/backends/rocm_aiter_unified_attn.py .; docker rm $id >/dev/null
grep -n "self.supports_quant_query_input = not on_gfx11()\|^_LONG_PREFILL_QUERY_LEN = 12288" rocm_aiter_unified_attn.py
sed -i 's/self.supports_quant_query_input = not on_gfx11()/self.supports_quant_query_input = False  # BF16 queries (precision A\/B)/' rocm_aiter_unified_attn.py
sed -i 's/^_LONG_PREFILL_QUERY_LEN = 12288/_LONG_PREFILL_QUERY_LEN = 1 << 30  # no FP8 flash attention (precision A\/B)/' rocm_aiter_unified_attn.py
grep -n "precision A/B" rocm_aiter_unified_attn.py
printf 'FROM vllm-rocm-ergo:main4\nCOPY rocm_aiter_unified_attn.py %s/vllm/v1/attention/backends/rocm_aiter_unified_attn.py\n' $SP > Dockerfile
docker build -q -t vllm-rocm-ergo:main4-bf16q . | tail -1
