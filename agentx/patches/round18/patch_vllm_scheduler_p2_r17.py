#!/usr/bin/env python3
"""Patch vLLM v1 scheduler.py to fix deferred_waiting poisoning and
async_kv_waiting head-of-line blocking under prefill_schedule_interval > 1
with async KV connectors (MooncakeStoreConnector).
"""
from pathlib import Path

SCHED_PATH = Path(
    "/usr/local/lib/python3.14/dist-packages/vllm/v1/core/sched/scheduler.py"
)
src = SCHED_PATH.read_text()

# Patch 1: Add defer_prefill_hit flag and include it in loads_only
old_1 = """            # Cleared once self.async_kv_waiting's head can't start a load.
            take_async_kv = True
            while True:
                # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
                # in `running` but still hold a model-runner request slot.
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                loads_only = (
                    num_running >= self.max_num_active_reqs or token_budget <= 0
                )"""

new_1 = """            # Cleared once self.async_kv_waiting's head can't start a load.
            take_async_kv = True
            defer_prefill_hit = False
            while True:
                # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
                # in `running` but still hold a model-runner request slot.
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                loads_only = (
                    num_running >= self.max_num_active_reqs
                    or token_budget <= 0
                    or defer_prefill_hit
                )"""

assert old_1 in src, "Patch 1 target not found in scheduler.py"
src = src.replace(old_1, new_1, 1)

# Patch 2: Clear stale deferred_waiting once readiness checks pass, graduate
# confirmed-no-async-load requests out of async_kv_waiting into self.waiting,
# and allow async KV lookups/loads to overlap decode steps under defer_prefills.
old_2 = """                num_replay_tokens = 0

                if (
                    load_kv_async
                    and (
                        num_async_kv_loads >= max_async_kv_loads
                        or not self._admits_inflight_kv_load()
                    )
                ) or (loads_only and not load_kv_async):
                    # Past an async KV load limit, or needs a running slot while none
                    # is free. It waits at the head of its queue; others may admit.
                    if request_queue is not self.async_kv_waiting:
                        break
                    take_async_kv = False
                    continue

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                elif (
                    defer_prefills
                    and effective_computed_tokens < request.num_tokens - 1
                ):
                    # DP prefill balancing: defer this step's local prefill
                    # compute to a cadence-aligned step.
                    break"""

new_2 = """                num_replay_tokens = 0

                # All readiness checks passed (lookup ready, not waiting for
                # remote KV, encoder, or deferred hit). Clear stale deferral
                # before capacity/cadence gates so prefill_capacity_bound is exact.
                if self.connector is not None:
                    self.deferred_waiting.discard(request)

                if (
                    load_kv_async
                    and (
                        num_async_kv_loads >= max_async_kv_loads
                        or not self._admits_inflight_kv_load()
                    )
                ) or (loads_only and not load_kv_async):
                    # Past an async KV load limit, or needs a running slot while none
                    # is free. It waits at the head of its queue; others may admit.
                    if request_queue is not self.async_kv_waiting:
                        break
                    if (
                        loads_only
                        and not load_kv_async
                        and did_prefix_cache_lookup
                        and self._admits_inflight_kv_load()
                        and num_async_kv_loads < max_async_kv_loads
                    ):
                        # Confirmed no external async load needed: move out of
                        # async_kv_waiting so it does not HoL-block prefetching
                        # for later requests during decode/saturated steps.
                        self.waiting.add_request(request_queue.pop_request())
                        continue
                    take_async_kv = False
                    continue

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                elif (
                    defer_prefills
                    and effective_computed_tokens < request.num_tokens - 1
                ):
                    # DP prefill balancing: defer this step's local prefill
                    # compute to a cadence-aligned step, while still draining
                    # async_kv_waiting for zero-GPU-compute Mooncake lookups/loads.
                    if (
                        request_queue is self.async_kv_waiting
                        and did_prefix_cache_lookup
                    ):
                        self.waiting.add_request(request_queue.pop_request())
                    if (
                        self.async_kv_waiting
                        and self.scheduler_config.max_num_inflight_kv_loads
                        and self._admits_inflight_kv_load()
                        and num_async_kv_loads < max_async_kv_loads
                    ):
                        defer_prefill_hit = True
                        continue
                    break"""

assert old_2 in src, "Patch 2 target not found in scheduler.py"
src = src.replace(old_2, new_2, 1)

SCHED_PATH.write_text(src)
print("Successfully patched", SCHED_PATH)
