#!/bin/bash
# Original node: profile one agentic-turn prefill (NEW tokens on a CACHED-token prefix) on the stock path.
cd /data/work/ergo-934
export DATA=/data IMG=${IMG:-vllm-rocm-ergo:mono4} NAME=ergo-best RUST_FRONTEND=1 \
  DOCKER_ENV="-e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
OUT=/data/work/ergo/prof/prefill-${TAG:-agentic}; rm -rf $OUT; mkdir -p $OUT
docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
export ADAPTIVE=0 SPEC_EXTRA="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.96"
K=6 MAX_LEN=131072 MBT=32768 scripts/serve_recommended.sh \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$OUT/raw\",\"torch_profiler_with_stack\":false}" >/dev/null
scripts/wait_ready.sh ergo-best || exit 1
python3 - "$OUT" <<'PY'
import json, random, sys, time, urllib.request
CACHED, NEW = 64000, 7000
random.seed(0)
words = ["alpha","beta","gamma","delta","omega","sigma","theta","kappa","lambda","zeta"]
def text(n): return " ".join(random.choice(words) for _ in range(n))
base = text(CACHED)
def req(prompt, max_tokens=8):
    body = json.dumps({"model": "Amazon-FMR/Ergo", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}).encode()
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request("http://localhost:8000/v1/completions", body, {"Content-Type": "application/json"}))
    d = json.load(r); return time.time() - t0, d["usage"]
def post(path): urllib.request.urlopen(urllib.request.Request("http://localhost:8000" + path, b"", method="POST"))
print("cold", req(base))
print("warm new", req(base + " " + text(NEW)))
post("/start_profile")
print("profiled new", req(base + " " + text(NEW)))
post("/stop_profile")
PY
docker rm -f ergo-best >/dev/null
