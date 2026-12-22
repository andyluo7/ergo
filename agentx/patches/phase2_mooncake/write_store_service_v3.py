import pathlib

p3 = pathlib.Path("/usr/local/lib/python3.14/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/store_service.py")
p3.write_text('''# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import array
import ctypes
import itertools
import os
import queue
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import ReqMeta
from vllm.logger import init_logger

logger = init_logger(__name__)

_CU_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1
_CU_MEMCPY_SRC_ACCESS_ORDER_ANY = 3
_HIP_MEMCPY_FLAG_EXT_PREFER_CE = 0x100


class _HipMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint), ("id", ctypes.c_int)]


class _HipMemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_uint),
        ("srcLocHint", _HipMemLocation),
        ("dstLocHint", _HipMemLocation),
        ("flags", ctypes.c_uint),
    ]


_hip_batch_fn: Any = None
_hip_num_attrs: int = 1
_hip_flags: int = 0
_hip_max_desc: int = 4096
_hip_init_lock = threading.Lock()


def _resolve_hip_batch_memcpy() -> tuple[Any, int, int, int]:
    global _hip_batch_fn, _hip_num_attrs, _hip_flags, _hip_max_desc
    if _hip_batch_fn is not None:
        return _hip_batch_fn, _hip_num_attrs, _hip_flags, _hip_max_desc
    with _hip_init_lock:
        if _hip_batch_fn is not None:
            return _hip_batch_fn, _hip_num_attrs, _hip_flags, _hip_max_desc
        lib = None
        for soname in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
            try:
                lib = ctypes.CDLL(soname)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("Could not load libamdhip64 for staged Mooncake copies")
        fn = lib.hipMemcpyBatchAsync
        fn.restype = ctypes.c_uint
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        ver = ctypes.c_int(0)
        num_attrs = 1
        flags = 0
        try:
            if lib.hipRuntimeGetVersion(ctypes.byref(ver)) == 0:
                major = ver.value // 10_000_000
                minor = (ver.value // 100_000) % 100
                num_attrs = 1 if (major, minor) >= (7, 13) else 0
                prefer_ce = os.getenv("VLLM_ROCM_MOONCAKE_PREFER_CE", "1") == "1"
                if prefer_ce and (major, minor) >= (7, 16):
                    flags = _HIP_MEMCPY_FLAG_EXT_PREFER_CE
        except Exception:
            pass
        _hip_max_desc = max(
            256, int(os.getenv("VLLM_ROCM_MOONCAKE_MAX_BATCH_DESCRIPTORS", "4096"))
        )
        _hip_num_attrs = num_attrs
        _hip_flags = flags
        _hip_batch_fn = fn
        logger.info(
            "ROCm staged Mooncake hipMemcpyBatchAsync v3 initialized "
            "(num_attrs=%d, flags=%#x, max_desc=%d)",
            num_attrs,
            flags,
            _hip_max_desc,
        )
        return _hip_batch_fn, _hip_num_attrs, _hip_flags, _hip_max_desc


def _run_hip_batch_copy(
    dst_addrs: np.ndarray,
    src_addrs: np.ndarray,
    sizes: np.ndarray,
    stream_handle: int,
    src_access_order: int,
) -> None:
    total = len(dst_addrs)
    if total == 0:
        return
    fn, num_attrs, flags, max_desc = _resolve_hip_batch_memcpy()
    attrs = _HipMemcpyAttributes(srcAccessOrder=src_access_order, flags=flags)
    attrs_idx = ctypes.c_size_t(0)
    fail_idx = ctypes.c_size_t(0)
    for off in range(0, total, max_desc):
        cnt = min(max_desc, total - off)
        err = fn(
            dst_addrs[off : off + cnt].ctypes.data,
            src_addrs[off : off + cnt].ctypes.data,
            sizes[off : off + cnt].ctypes.data,
            cnt,
            ctypes.addressof(attrs),
            ctypes.byref(attrs_idx),
            num_attrs,
            ctypes.byref(fail_idx),
            stream_handle,
        )
        if err != 0:
            raise RuntimeError(
                f"hipMemcpyBatchAsync failed: err={err} failIdx={fail_idx.value} "
                f"cnt={cnt} off={off} total={total}"
            )


def _clone_replicate_config_with_group_ids(rep: Any, group_ids: list[str]) -> Any:
    new_rep = type(rep)()
    for attr in (
        "replica_num",
        "preferred_segment",
        "prefer_alloc_in_same_node",
        "with_hard_pin",
        "soft_pin_ttl_ms",
        "soft_pin_action",
        "dfs_replica_num",
        "nof_replica_num",
    ):
        if hasattr(rep, attr):
            try:
                setattr(new_rep, attr, getattr(rep, attr))
            except Exception:
                pass
    new_rep.group_ids = group_ids
    return new_rep


def _flatten_contiguous_stage_addrs(
    addr_groups: list[list[int]],
    size_groups: list[list[int]],
    stage_base: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten GPU slices and compute contiguous host staging offsets at C speed."""
    gpu_q = array.array("Q", itertools.chain.from_iterable(addr_groups))
    sz_q = array.array("Q", itertools.chain.from_iterable(size_groups))
    gpu_np = np.frombuffer(gpu_q, dtype=np.uint64)
    sz_np = np.frombuffer(sz_q, dtype=np.uint64)
    n = len(sz_np)
    stage_np = np.empty(n, dtype=np.uint64)
    if n > 0:
        stage_np[0] = stage_base
        if n > 1:
            np.cumsum(sz_np[:-1], out=stage_np[1:])
            stage_np[1:] += np.uint64(stage_base)
    return gpu_np, stage_np, sz_np


class MooncakeStoreService:
    """Own cache I/O queues; transfer threads retain CUDA buffer ownership."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.save_queue: queue.Queue[ReqMeta | None] = queue.Queue()
        self.load_queue: queue.Queue[ReqMeta] = queue.Queue()
        self._rocm_staged = os.getenv("VLLM_ROCM_MOONCAKE_STAGED", "0") == "1"
        self._device_index = (
            torch.cuda.current_device() if self._rocm_staged else 0
        )
        self._put_stage_bytes = (
            int(os.getenv("VLLM_ROCM_MOONCAKE_PUT_STAGE_MB", "256")) * 1024 * 1024
        )
        self._get_stage_bytes = (
            int(os.getenv("VLLM_ROCM_MOONCAKE_GET_STAGE_MB", "256")) * 1024 * 1024
        )
        self._tls = threading.local()
        self._buf_lock = threading.Lock()
        self._registered_buffers: list[torch.Tensor] = []
        if self._rocm_staged:
            _resolve_hip_batch_memcpy()
            logger.info(
                "MooncakeStoreService ROCm staged v3 ENABLED "
                "(device=%d, put_stage=%d MiB, get_stage=%d MiB)",
                self._device_index,
                self._put_stage_bytes // (1024 * 1024),
                self._get_stage_bytes // (1024 * 1024),
            )

    def _get_thread_stage(self, kind: str) -> tuple[torch.Tensor, int, torch.cuda.Stream]:
        state = getattr(self._tls, kind, None)
        if state is not None:
            return state
        torch.cuda.set_device(self._device_index)
        nbytes = self._put_stage_bytes if kind == "put" else self._get_stage_bytes
        buf = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
        ptr = buf.data_ptr()
        ret = self.store.register_buffer(ptr, nbytes)
        if ret != 0:
            raise RuntimeError(
                f"Mooncake register_buffer failed for {kind} staging buffer "
                f"({nbytes} bytes): ret={ret}"
            )
        stream = torch.cuda.Stream(device=self._device_index)
        with self._buf_lock:
            self._registered_buffers.append(buf)
        state = (buf, ptr, stream)
        setattr(self._tls, kind, state)
        return state

    @staticmethod
    def _validate_results(results: list[int], count: int) -> bool:
        if len(results) == count:
            return True
        logger.warning("Mooncake returned %d results for %d keys", len(results), count)
        return False

    def check_save_exists(self, keys: list[str]) -> list[int]:
        results = self.store.batch_is_exist(keys)
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def _staged_put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config: Any,
    ) -> list[int]:
        n = len(keys)
        if n == 0:
            return []
        buf, base_ptr, stream = self._get_thread_stage("put")
        cap = buf.numel()
        out = [-1] * n
        all_group_ids = getattr(replicate_config, "group_ids", None)
        has_group_ids = bool(all_group_ids) and len(all_group_ids) == n

        i = 0
        while i < n:
            chunk_indices: list[int] = []
            chunk_keys: list[str] = []
            chunk_addr_groups: list[list[int]] = []
            chunk_size_groups: list[list[int]] = []
            stage_addrs: list[list[int]] = []
            stage_sizes: list[list[int]] = []
            off = 0

            while i < n:
                k_sizes = sizes[i]
                k_bytes = sum(k_sizes)
                if k_bytes > cap:
                    if not chunk_indices:
                        logger.error(
                            "Mooncake staged PUT key %s (%d B) exceeds stage (%d B)",
                            keys[i],
                            k_bytes,
                            cap,
                        )
                        i += 1
                    break
                if off + k_bytes > cap and chunk_indices:
                    break
                chunk_indices.append(i)
                chunk_keys.append(keys[i])
                chunk_addr_groups.append(addrs[i])
                chunk_size_groups.append(k_sizes)
                stage_addrs.append([base_ptr + off])
                stage_sizes.append([k_bytes])
                off += k_bytes
                i += 1

            if not chunk_indices:
                continue

            gpu_np, stage_np, sz_np = _flatten_contiguous_stage_addrs(
                chunk_addr_groups, chunk_size_groups, base_ptr
            )
            _run_hip_batch_copy(
                stage_np,
                gpu_np,
                sz_np,
                stream.cuda_stream,
                _CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            )
            stream.synchronize()

            if has_group_ids and len(chunk_indices) != n:
                sub_gids = [all_group_ids[idx] for idx in chunk_indices]
                rep = _clone_replicate_config_with_group_ids(replicate_config, sub_gids)
            else:
                rep = replicate_config

            sub_res = self.store.batch_put_from_multi_buffers(
                chunk_keys, stage_addrs, stage_sizes, rep
            )
            if self._validate_results(sub_res, len(chunk_keys)):
                for idx, val in zip(chunk_indices, sub_res, strict=True):
                    out[idx] = val
        return out

    def _staged_get(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        n = len(keys)
        if n == 0:
            return []
        buf, base_ptr, stream = self._get_thread_stage("get")
        cap = buf.numel()
        out = [-1] * n

        i = 0
        while i < n:
            chunk_indices: list[int] = []
            chunk_keys: list[str] = []
            stage_addrs: list[list[int]] = []
            stage_sizes: list[list[int]] = []
            key_stage_bases: list[int] = []
            off = 0

            while i < n:
                k_sizes = sizes[i]
                k_bytes = sum(k_sizes)
                if k_bytes > cap:
                    if not chunk_indices:
                        logger.error(
                            "Mooncake staged GET key %s (%d B) exceeds stage (%d B)",
                            keys[i],
                            k_bytes,
                            cap,
                        )
                        i += 1
                    break
                if off + k_bytes > cap and chunk_indices:
                    break
                k_base = base_ptr + off
                chunk_indices.append(i)
                chunk_keys.append(keys[i])
                stage_addrs.append([k_base])
                stage_sizes.append([k_bytes])
                key_stage_bases.append(k_base)
                off += k_bytes
                i += 1

            if not chunk_indices:
                continue

            sub_res = self.store.batch_get_into_multi_buffers(
                chunk_keys, stage_addrs, stage_sizes
            )
            if not self._validate_results(sub_res, len(chunk_keys)):
                continue

            all_ok = True
            for idx, val in zip(chunk_indices, sub_res, strict=True):
                out[idx] = val
                if val < 0:
                    all_ok = False

            if all_ok:
                gpu_np, stage_np, sz_np = _flatten_contiguous_stage_addrs(
                    [addrs[idx] for idx in chunk_indices],
                    [sizes[idx] for idx in chunk_indices],
                    base_ptr,
                )
                _run_hip_batch_copy(
                    gpu_np,
                    stage_np,
                    sz_np,
                    stream.cuda_stream,
                    _CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
                )
                stream.synchronize()
            else:
                src_list: list[int] = []
                dst_list: list[int] = []
                sz_list: list[int] = []
                for idx, val, k_base in zip(
                    chunk_indices, sub_res, key_stage_bases, strict=True
                ):
                    if val < 0:
                        continue
                    cur = k_base
                    for a, s in zip(addrs[idx], sizes[idx], strict=True):
                        src_list.append(cur)
                        dst_list.append(a)
                        sz_list.append(s)
                        cur += s
                if src_list:
                    _run_hip_batch_copy(
                        np.asarray(dst_list, dtype=np.uint64),
                        np.asarray(src_list, dtype=np.uint64),
                        np.asarray(sz_list, dtype=np.uint64),
                        stream.cuda_stream,
                        _CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
                    )
                    stream.synchronize()
        return out

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config: Any,
    ) -> list[int]:
        if self._rocm_staged:
            return self._staged_put(keys, addrs, sizes, replicate_config)
        results = self.store.batch_put_from_multi_buffers(
            keys, addrs, sizes, replicate_config
        )
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def get(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        if self._rocm_staged:
            return self._staged_get(keys, addrs, sizes)
        results = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def lookup_exists(
        self, keys: list[str], exists_fn: Callable[[list[str]], list[int]]
    ) -> list[int]:
        results = exists_fn(keys)
        if not self._validate_results(results, len(keys)):
            results = [-1] * len(keys)
        return results
''')
print("Wrote v3 store_service.py")
