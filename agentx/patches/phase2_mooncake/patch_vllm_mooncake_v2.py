import pathlib

VLLM_ROOT = pathlib.Path("/usr/local/lib/python3.14/dist-packages/vllm")

# 1. kv_cache_planning.py: allow MooncakeStoreConnector under --draft-kv-pool
p1 = VLLM_ROOT / "v1/core/kv_cache_planning.py"
txt1 = p1.read_text()
old1 = '''    if (
        kv_transfer_config is not None
        and kv_transfer_config.kv_connector != "NixlConnector"
    ):
        raise NotImplementedError(
            "--draft-kv-pool supports NixlConnector as its only KV connector."
        )'''
new1 = '''    if (
        kv_transfer_config is not None
        and kv_transfer_config.kv_connector
        not in ("NixlConnector", "MooncakeStoreConnector")
    ):
        raise NotImplementedError(
            "--draft-kv-pool supports NixlConnector and MooncakeStoreConnector."
        )'''
assert old1 in txt1, "kv_cache_planning.py target not found"
p1.write_text(txt1.replace(old1, new1, 1))
print("Patched", p1)

# 2. mooncake_store/scheduler.py:
#   (a) implement lookup_from_local_hit (skip blind prefetch, skip lookup on full HBM hit, pass min_hit_tokens)
p_sched = VLLM_ROOT / "distributed/kv_transfer/kv_connector/v1/mooncake_store/scheduler.py"
txts = p_sched.read_text()

old_s1 = '''        self.load_async = kvc_extra_config.get("load_async", True)
        self.lookup_async = kvc_extra_config.get("lookup_async", False)'''
new_s1 = '''        self.load_async = kvc_extra_config.get("load_async", True)
        self.lookup_async = kvc_extra_config.get("lookup_async", False)
        self.lookup_from_local_hit = bool(
            kvc_extra_config.get("lookup_from_local_hit", False)
        )'''
assert old_s1 in txts, "scheduler.py init target not found"
txts = txts.replace(old_s1, new_s1, 1)

old_s2 = '''    def start_lookup_prefetch(self, request: Request) -> None:
        """Start an async lookup as soon as the request is added, so it can
        complete while the request waits to be scheduled."""
        if (
            not self.enable_lookup
            or not self.lookup_async
            or request.skip_reading_external_kv
            or request.num_tokens < self._lookup_align()
            or not request.block_hashes
        ):
            return'''
new_s2 = '''    def start_lookup_prefetch(self, request: Request) -> None:
        """Start an async lookup as soon as the request is added, so it can
        complete while the request waits to be scheduled."""
        if (
            not self.enable_lookup
            or not self.lookup_async
            or self.lookup_from_local_hit
            or request.skip_reading_external_kv
            or request.num_tokens < self._lookup_align()
            or not request.block_hashes
        ):
            return'''
assert old_s2 in txts, "scheduler.py prefetch target not found"
txts = txts.replace(old_s2, new_s2, 1)

old_s3 = '''        if request.num_tokens < self._lookup_align():
            return 0, False

        lookup_result = self.client.lookup(
            request.request_id,
            request.num_tokens,
            request.block_hashes,
            non_block=self.lookup_async,
        )'''
new_s3 = '''        align = self._lookup_align()
        if request.num_tokens < align:
            return 0, False

        min_hit_tokens = 0
        if self.lookup_from_local_hit:
            max_usable = ((request.num_tokens - 1) // align) * align
            if num_computed_tokens >= max_usable:
                return 0, False
            min_hit_tokens = num_computed_tokens

        lookup_result = self.client.lookup(
            request.request_id,
            request.num_tokens,
            request.block_hashes,
            non_block=self.lookup_async,
            min_hit_tokens=min_hit_tokens,
        )'''
assert old_s3 in txts, "scheduler.py get_num_new_matched_tokens target not found"
txts = txts.replace(old_s3, new_s3, 1)
p_sched.write_text(txts)
print("Patched", p_sched)

# 3. mooncake_store/worker.py:
#   (a) self preferred_segment via VLLM_MOONCAKE_LOCAL_PREFERRED_SEGMENT=1
#   (b) lookup_one_namespace support in _init_lookup_key_prefixes
#   (c) pool_id fix for --draft-kv-pool + skip GPU VRAM register_buffer in ROCm staged mode
#   (d) 2-stage fast lookup (1-key miss short-circuit + FA-first + SWA/Draft tail-first) with min_hit_tokens
p2 = VLLM_ROOT / "distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py"
txt2 = p2.read_text()

old2a = '''        if preferred_segment is not None:
            self.store_replicate_config.preferred_segment = preferred_segment'''
new2a = '''        if (
            preferred_segment is None
            and os.getenv("VLLM_MOONCAKE_LOCAL_PREFERRED_SEGMENT", "0") == "1"
        ):
            preferred_segment = self.store.get_hostname()
        self._lookup_one_namespace = bool(
            extra_config.get("lookup_one_namespace", False)
        )
        if preferred_segment is not None:
            self.store_replicate_config.preferred_segment = preferred_segment'''
assert old2a in txt2, "worker.py preferred_segment target not found"
txt2 = txt2.replace(old2a, new2a, 1)

old2_ns = '''        def rank_namespaces(factor: int) -> tuple[tuple[int, int, int], ...]:
            if self.dcp_size > 1:
                # DCP is a TP subdivision: dcp_rank == tp_rank % dcp_size.
                return tuple(
                    (tp_rank, pcp_rank, tp_rank % self.dcp_size)
                    for pcp_rank in range(self.pcp_size)
                    for tp_rank in range(self.tp_size)
                )
            return tuple(
                (shard_rank, pcp_rank, 0)
                for pcp_rank in range(self.pcp_size)
                for shard_rank in range(self.tp_size // factor)
            )'''
new2_ns = '''        def rank_namespaces(factor: int) -> tuple[tuple[int, int, int], ...]:
            if self._lookup_one_namespace and self.dcp_size == 1 and self.pcp_size == 1:
                return ((0, 0, 0),)
            if self.dcp_size > 1:
                # DCP is a TP subdivision: dcp_rank == tp_rank % dcp_size.
                return tuple(
                    (tp_rank, pcp_rank, tp_rank % self.dcp_size)
                    for pcp_rank in range(self.pcp_size)
                    for tp_rank in range(self.tp_size)
                )
            return tuple(
                (shard_rank, pcp_rank, 0)
                for pcp_rank in range(self.pcp_size)
                for shard_rank in range(self.tp_size // factor)
            )'''
assert old2_ns in txt2, "worker.py rank_namespaces target not found"
txt2 = txt2.replace(old2_ns, new2_ns, 1)

old2b = '''                if not register_kv:
                    continue
                if (ret := self.store.register_buffer(addr, length)) != 0:
                    raise RuntimeError(
                        f"Mooncake register_buffer failed for {addr:#x} "
                        f"len {length}: {ret}"
                    )
                if not group.host_resident:
                    self._device_regions[addr] = length
            num_blocks = self._kv_cache_config.pool_num_blocks(int(group.host_resident))'''
new2b = '''                if not register_kv:
                    continue
                if (
                    os.getenv("VLLM_ROCM_MOONCAKE_STAGED", "0") == "1"
                    and not group.host_resident
                ):
                    continue
                if (ret := self.store.register_buffer(addr, length)) != 0:
                    raise RuntimeError(
                        f"Mooncake register_buffer failed for {addr:#x} "
                        f"len {length}: {ret}"
                    )
                if not group.host_resident:
                    self._device_regions[addr] = length
            pool_id = 1 if group.host_resident else group.pool_id
            num_blocks = self._kv_cache_config.pool_num_blocks(pool_id)'''
assert old2b in txt2, "worker.py register_kv_caches target not found"
txt2 = txt2.replace(old2b, new2b, 1)

# Fast 2-stage lookup in MooncakeStoreWorker.lookup()
old2_lkp = '''    def lookup(
        self, num_tokens: int, block_hashes: Sequence[BlockHash]
    ) -> MooncakeLookupResult | None:'''
new2_lkp = '''    def _fast_hybrid_lookup(
        self,
        num_tokens: int,
        token_len: int,
        block_hashes: Sequence[BlockHash],
        min_hit_tokens: int,
        exists_fn: Callable[[list[str]], list[int]],
    ) -> MooncakeLookupResult | None:
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            SlidingWindowManager,
        )

        usable_len = self.coord.align_lookup_length(num_tokens - 1)
        if usable_len <= 0 or min_hit_tokens >= usable_len:
            return MooncakeLookupResult(0)

        fa_groups = [
            g_idx
            for g_idx, g in enumerate(self._kv_cache_groups)
            if g.prefix_cacheable and issubclass(g.manager_cls, FullAttentionManager)
        ]
        if not fa_groups:
            return None  # sentinel: fall back to generic path

        fa_g = fa_groups[0]
        fa_bs = self._kv_cache_groups[fa_g].block_size
        fa_prefixes = self._lookup_key_prefixes[fa_g]
        max_blocks = min(usable_len, len(block_hashes) * self.hash_block_size) // fa_bs
        first_block = min_hit_tokens // fa_bs
        if first_block >= max_blocks:
            return MooncakeLookupResult(0)

        # Stage 1: 1-block probe immediately after HBM local hit.
        # If this FullAttention block is absent, no hit > min_hit_tokens exists.
        h0_hex = block_hashes[(first_block + 1) * fa_bs // self.hash_block_size - 1].hex()
        probe_keys = [PoolKey.build_key_string(p, h0_hex) for p in fa_prefixes]
        t0 = time.perf_counter()
        try:
            res0 = self.store_service.lookup_exists(probe_keys, exists_fn)
        except Exception as e:
            self._record_kv_connector_operation(
                "lookup_exists", time.perf_counter() - t0, len(probe_keys),
                status="error", num_failed_keys=len(probe_keys),
            )
            logger.error("Remote connection failed in stage-1 lookup: %s", e)
            return MooncakeLookupResult(0)
        failed0 = sum(v < 0 for v in res0)
        self._record_kv_connector_operation(
            "lookup_exists", time.perf_counter() - t0, len(probe_keys),
            status="error" if failed0 else "ok", num_failed_keys=failed0,
        )
        if failed0 or not all(v == 1 for v in res0):
            return MooncakeLookupResult(0)

        # Stage 2a: scan remaining FullAttention blocks [first_block+1 .. max_blocks-1]
        fa_hit_blocks = first_block + 1
        if fa_hit_blocks < max_blocks:
            fa_keys: list[str] = []
            for b in range(fa_hit_blocks, max_blocks):
                h_hex = block_hashes[(b + 1) * fa_bs // self.hash_block_size - 1].hex()
                for p in fa_prefixes:
                    fa_keys.append(PoolKey.build_key_string(p, h_hex))
            t1 = time.perf_counter()
            res_fa = self.store_service.lookup_exists(fa_keys, exists_fn)
            failed_fa = sum(v < 0 for v in res_fa)
            self._record_kv_connector_operation(
                "lookup_exists", time.perf_counter() - t1, len(fa_keys),
                status="error" if failed_fa else "ok", num_failed_keys=failed_fa,
            )
            if failed_fa:
                return MooncakeLookupResult(0)
            p_cnt = len(fa_prefixes)
            pos = 0
            for b in range(fa_hit_blocks, max_blocks):
                if all(res_fa[pos + j] == 1 for j in range(p_cnt)):
                    fa_hit_blocks = b + 1
                else:
                    break
                pos += p_cnt

        fa_hit_tokens = fa_hit_blocks * fa_bs
        exists_set: set[tuple[int, bytes]] = set()
        for b in range(fa_hit_blocks):
            h_bytes = bytes(block_hashes[(b + 1) * fa_bs // self.hash_block_size - 1])
            exists_set.add((fa_g, h_bytes))

        # Stage 2b: probe non-FA groups (SWA & Draft SWA) at the exact tail ending at fa_hit_tokens first
        other_groups = [
            g_idx for g_idx, g in enumerate(self._kv_cache_groups)
            if g.prefix_cacheable and g_idx != fa_g
        ]
        tail_keys: list[str] = []
        tail_meta: list[tuple[int, bytes, int]] = []
        group_ranges: dict[int, tuple[int, int, int]] = {}
        for g_idx in other_groups:
            g = self._kv_cache_groups[g_idx]
            g_bs = g.block_size
            g_end = fa_hit_tokens // g_bs
            params = g.manager_config.params
            if isinstance(params, SlidingWindowManager.Params):
                win_toks = params.sliding_window + (params.extra_retained_tokens or 0)
                win_blks = cdiv(win_toks, g_bs) + 2
                g_start = max(0, g_end - win_blks)
                min_start = max(0, (min_hit_tokens // g_bs) - win_blks)
            else:
                g_start = 0
                min_start = 0
            group_ranges[g_idx] = (min_start, g_start, g_end)
            g_prefixes = self._lookup_key_prefixes[g_idx]
            for b in range(g_start, g_end):
                h = block_hashes[(b + 1) * g_bs // self.hash_block_size - 1]
                h_hex = h.hex()
                for p in g_prefixes:
                    tail_keys.append(PoolKey.build_key_string(p, h_hex))
                tail_meta.append((g_idx, bytes(h), len(g_prefixes)))

        all_tail_present = True
        if tail_keys:
            t2 = time.perf_counter()
            res_tail = self.store_service.lookup_exists(tail_keys, exists_fn)
            failed_t = sum(v < 0 for v in res_tail)
            self._record_kv_connector_operation(
                "lookup_exists", time.perf_counter() - t2, len(tail_keys),
                status="error" if failed_t else "ok", num_failed_keys=failed_t,
            )
            if failed_t:
                return MooncakeLookupResult(0)
            pos = 0
            for g_idx, h_bytes, p_cnt in tail_meta:
                if all(res_tail[pos + j] == 1 for j in range(p_cnt)):
                    exists_set.add((g_idx, h_bytes))
                else:
                    all_tail_present = False
                pos += p_cnt

        # Rare fallback: if any tail block at fa_hit_tokens was missing, also probe earlier blocks
        # down to min_start so _longest_hit can find an earlier turn boundary > min_hit_tokens.
        if not all_tail_present:
            extra_keys: list[str] = []
            extra_meta: list[tuple[int, bytes, int]] = []
            for g_idx, (min_start, g_start, _) in group_ranges.items():
                if min_start >= g_start:
                    continue
                g_bs = self._kv_cache_groups[g_idx].block_size
                g_prefixes = self._lookup_key_prefixes[g_idx]
                for b in range(min_start, g_start):
                    h = block_hashes[(b + 1) * g_bs // self.hash_block_size - 1]
                    h_hex = h.hex()
                    for p in g_prefixes:
                        extra_keys.append(PoolKey.build_key_string(p, h_hex))
                    extra_meta.append((g_idx, bytes(h), len(g_prefixes)))
            if extra_keys:
                t3 = time.perf_counter()
                res_ex = self.store_service.lookup_exists(extra_keys, exists_fn)
                failed_e = sum(v < 0 for v in res_ex)
                self._record_kv_connector_operation(
                    "lookup_exists", time.perf_counter() - t3, len(extra_keys),
                    status="error" if failed_e else "ok", num_failed_keys=failed_e,
                )
                if not failed_e:
                    pos = 0
                    for g_idx, h_bytes, p_cnt in extra_meta:
                        if all(res_ex[pos + j] == 1 for j in range(p_cnt)):
                            exists_set.add((g_idx, h_bytes))
                        pos += p_cnt

        hit, load_masks = self._longest_hit(
            num_tokens, fa_hit_tokens, block_hashes, exists_set
        )
        if self._selective_lease is None:
            return hit
        return self._selective_lease.lease_hit(
            block_hashes,
            hit,
            load_masks,
            exists_set,
            functools.partial(self._longest_hit, num_tokens, fa_hit_tokens, block_hashes),
        )

    def lookup(
        self,
        num_tokens: int,
        block_hashes: Sequence[BlockHash],
        min_hit_tokens: int = 0,
    ) -> MooncakeLookupResult | None:'''
assert old2_lkp in txt2, "worker.py lookup signature target not found"
txt2 = txt2.replace(old2_lkp, new2_lkp, 1)

old2_lkp_body = '''        # Build per-(group, hash) candidate keys expanded across rank namespaces.
        # candidate_meta stores (group, hash_bytes, end_token) for each key slice.
        candidate_keys: list[str] = []'''
new2_lkp_body = '''        if not self.coord.enable_partial_hash_hits:
            exists_fn_fast = (
                self.store.batch_is_exist
                if self._selective_lease is None
                else self._selective_lease.probe
            )
            fast_res = self._fast_hybrid_lookup(
                num_tokens, token_len, block_hashes, min_hit_tokens, exists_fn_fast
            )
            if fast_res is not None:
                return fast_res

        # Build per-(group, hash) candidate keys expanded across rank namespaces.
        # candidate_meta stores (group, hash_bytes, end_token) for each key slice.
        candidate_keys: list[str] = []'''
assert old2_lkp_body in txt2, "worker.py lookup body target not found"
txt2 = txt2.replace(old2_lkp_body, new2_lkp_body, 1)

# Wire min_hit_tokens through LookupKeyServer & LookupKeyClient
old2_srv = '''                if msg_type == LOOKUP_MSG:
                    num_tokens = int.from_bytes(all_frames[1], byteorder="big")
                    hash_len = int.from_bytes(all_frames[2], byteorder="big")
                    blob = all_frames[3].buffer
                    block_hashes = BlobBlockHashes(blob, hash_len)
                    try:
                        result = self.store_worker.lookup(num_tokens, block_hashes)'''
new2_srv = '''                if msg_type == LOOKUP_MSG:
                    num_tokens = int.from_bytes(all_frames[1], byteorder="big")
                    hash_len = int.from_bytes(all_frames[2], byteorder="big")
                    blob = all_frames[3].buffer
                    min_hit_tokens = (
                        int.from_bytes(all_frames[4], byteorder="big")
                        if len(all_frames) >= 5
                        else 0
                    )
                    block_hashes = BlobBlockHashes(blob, hash_len)
                    try:
                        result = self.store_worker.lookup(
                            num_tokens, block_hashes, min_hit_tokens=min_hit_tokens
                        )'''
assert old2_srv in txt2, "worker.py LookupKeyServer target not found"
txt2 = txt2.replace(old2_srv, new2_srv, 1)

old2_sig = '''def _lookup_signature(
    num_tokens: int, block_hashes: list[BlockHash]
) -> tuple[int, int, bytes]:
    # Block hashes form a cumulative chain; its last hash identifies it.
    return (
        num_tokens,
        len(block_hashes),
        bytes(block_hashes[-1]) if block_hashes else b"",
    )'''
new2_sig = '''def _lookup_signature(
    num_tokens: int, block_hashes: list[BlockHash], min_hit_tokens: int = 0
) -> tuple[int, int, bytes, int]:
    # Block hashes form a cumulative chain; its last hash identifies it.
    return (
        num_tokens,
        len(block_hashes),
        bytes(block_hashes[-1]) if block_hashes else b"",
        min_hit_tokens,
    )'''
assert old2_sig in txt2, "worker.py _lookup_signature target not found"
txt2 = txt2.replace(old2_sig, new2_sig, 1)

old2_cli = '''    def _lookup(
        self, num_tokens: int, block_hashes: list[BlockHash], deadline: float
    ) -> MooncakeLookupResult:
        if time.monotonic() >= deadline:
            raise self._LookupExpired("Mooncake lookup expired while queued")
        hash_len = len(block_hashes[0]) if block_hashes else 0
        all_frames = (
            LOOKUP_MSG,
            num_tokens.to_bytes(4, byteorder="big"),
            hash_len.to_bytes(2, byteorder="big"),
            b"".join(block_hashes),
        )
        return decode_lookup_response(self._request(all_frames, deadline))

    def lookup(
        self,
        req_id: str,
        num_tokens: int,
        block_hashes: list[BlockHash],
        non_block: bool = False,
    ) -> MooncakeLookupResult | None:
        """If non_block is True, will return None until the result is ready,
        then cache it until expiry or discard()."""
        now = time.monotonic()
        signature = _lookup_signature(num_tokens, block_hashes)
        state = self._lookups.get(req_id)
        if state is not None and (
            state.signature != signature
            or (
                state.completed_at is not None
                and now - state.completed_at > self._lookup_ttl_s
            )
        ):
            self.discard(req_id)
            state = None
        if state is None:
            # Only new lookups are gated; pending ones are bounded by deadline.
            if not self.circuit_breaker.allow():
                return MooncakeLookupResult(0)
            deadline = now + self._lookup_timeout_s
            state = LookupState(
                future=self.executor.submit(
                    self._lookup, num_tokens, list(block_hashes), deadline
                ),
                signature=signature,
                deadline=deadline,
            )'''
new2_cli = '''    def _lookup(
        self,
        num_tokens: int,
        block_hashes: list[BlockHash],
        deadline: float,
        min_hit_tokens: int = 0,
    ) -> MooncakeLookupResult:
        if time.monotonic() >= deadline:
            raise self._LookupExpired("Mooncake lookup expired while queued")
        hash_len = len(block_hashes[0]) if block_hashes else 0
        all_frames = (
            LOOKUP_MSG,
            num_tokens.to_bytes(4, byteorder="big"),
            hash_len.to_bytes(2, byteorder="big"),
            b"".join(block_hashes),
            min_hit_tokens.to_bytes(4, byteorder="big"),
        )
        return decode_lookup_response(self._request(all_frames, deadline))

    def lookup(
        self,
        req_id: str,
        num_tokens: int,
        block_hashes: list[BlockHash],
        non_block: bool = False,
        min_hit_tokens: int = 0,
    ) -> MooncakeLookupResult | None:
        """If non_block is True, will return None until the result is ready,
        then cache it until expiry or discard()."""
        now = time.monotonic()
        signature = _lookup_signature(num_tokens, block_hashes, min_hit_tokens)
        state = self._lookups.get(req_id)
        if state is not None and (
            state.signature != signature
            or (
                state.completed_at is not None
                and now - state.completed_at > self._lookup_ttl_s
            )
        ):
            self.discard(req_id)
            state = None
        if state is None:
            # Only new lookups are gated; pending ones are bounded by deadline.
            if not self.circuit_breaker.allow():
                return MooncakeLookupResult(0)
            deadline = now + self._lookup_timeout_s
            state = LookupState(
                future=self.executor.submit(
                    self._lookup,
                    num_tokens,
                    list(block_hashes),
                    deadline,
                    min_hit_tokens,
                ),
                signature=signature,
                deadline=deadline,
            )'''
assert old2_cli in txt2, "worker.py LookupKeyClient target not found"
txt2 = txt2.replace(old2_cli, new2_cli, 1)

# Also update LookupState signature type annotation (harmless, keeps typing clean)
txt2 = txt2.replace("signature: tuple[int, int, bytes]", "signature: tuple[int, int, bytes, int]")
p2.write_text(txt2)
print("Patched", p2)
