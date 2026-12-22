#!/usr/bin/env python3
"""Add VLLM_STRICT_PREFILL_INTERVAL=1 support on top of v4 scheduler.py.
When enabled, throttle_prefills is strictly enforced (prefill_capacity_bound
does not bypass prefill_schedule_interval for tiny 1-request prefill chunks),
coalescing waiting prefills into full MBT=16384 steps while async_kv_waiting
continues overlapping Mooncake lookups/H2D loads during pure CUDAGraph decode steps.
"""
from pathlib import Path

SCHED_PATH = Path(
    "/usr/local/lib/python3.14/dist-packages/vllm/v1/core/sched/scheduler.py"
)
src = SCHED_PATH.read_text()

old_init = "        self.prefill_capacity_bound = False"
new_init = """        self.prefill_capacity_bound = False
        import os as _os
        self._strict_prefill_interval = _os.environ.get(
            "VLLM_STRICT_PREFILL_INTERVAL", "0"
        ) in ("1", "true", "True")"""
assert old_init in src, "init target not found"
src = src.replace(old_init, new_init, 1)

old_defer = """        defer_prefills = (
            hold.hold
            if hold is not None
            else throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)"""

new_defer = """        defer_prefills = (
            hold.hold
            if hold is not None
            else throttle_prefills
            and (self._strict_prefill_interval or not self.prefill_capacity_bound)
        ) and any(not r.is_prefill_chunk for r in self.running)"""
assert old_defer in src, "defer_prefills target not found"
src = src.replace(old_defer, new_defer, 1)

SCHED_PATH.write_text(src)
print("Successfully patched v5 VLLM_STRICT_PREFILL_INTERVAL into", SCHED_PATH)
