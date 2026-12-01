#!/bin/bash
# wait_ready.sh <container> [port]: block until <container> is up and the port answers /health,
# or the engine dies. The container check comes first so that another server on the same
# port is not mistaken for this one.
C=${1:-ergo-tep8}; P=${2:-8000}
for i in $(seq 180); do
  docker ps --filter "name=^$C$" --format x | grep -q x || { echo CONTAINER EXITED; docker logs "$C" 2>&1 | grep -E "Error|error" | tail -5; exit 1; }
  docker logs "$C" 2>&1 | grep -q -E "Engine core initialization failed|EngineCore failed|RuntimeError: Engine" && { echo ENGINE FAILED; docker logs "$C" 2>&1 | grep -E "ERROR" | tail -8 | cut -c1-400; exit 1; }
  docker logs "$C" 2>&1 | grep -q "Application startup complete" && curl -sf "localhost:$P/health" >/dev/null && { echo "READY after $((i*10))s"; exit 0; }
  sleep 10
done; echo TIMEOUT; exit 1
