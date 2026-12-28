"""Seam increment 1: a standalone push all-reduce of a [T, 8192] bf16 TP
partial, T <= 256, over sentinel peer words (mono `common.sync`: a word that
is all ones is "not arrived"; its one reader polls it off SENT and re-arms it).

Two-shot, 16-byte sentinel quads:
  1. every rank pushes each quad of its partial to the quad's column owner
     (rank col // 1024), slot [src rank] of the owner's RS region;
  2. the owner sums the 8 partials in fp32 in rank order, re-arms its RS
     quads, drains, and pushes the bf16 sum to every rank's AG region;
  3. every rank polls its AG region, re-arms it, and stores the output.

Regions are double-buffered by launch parity (a per-CTA launch counter; every
rank runs the same launches, so all counters agree): a slot is written again
two launches later, after its reader's launch that re-armed it ended, so the
re-arm needs no drain before the owner's push.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64

from vllm.models.ergo.amd.mono.common.precompile import run_compiled
from vllm.models.ergo.amd.mono.common.sync import SENT, SENT_NAN, _spin
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    CM_SYS,
    bf2_f32,
    ld,
    ld_ptr64,
    pack_bf16,
    st,
    traced,
    memrealtime,
    uniform,
)

H = 8192
TP = 8
WORDS = H // 2  # bf16 pairs a row
QUADS = WORDS // 4  # 16-byte quads a row (1024)
OWN_WORDS = WORDS // TP  # 512 words a rank owns per row
OWN_QUADS = OWN_WORDS // 4  # 128
MAX_ROWS = 256
BLOCKS = 256
THREADS = 512
NT = BLOCKS * THREADS

# two copies of each region, by launch parity: a slot is written again two
# launches later, after its reader's launch that re-armed it ended
RS_BYTES = TP * MAX_ROWS * OWN_WORDS * 4  # [src TP][MAX_ROWS][OWN_WORDS] i32
AG_BYTES = MAX_ROWS * WORDS * 4  # [MAX_ROWS][WORDS] i32
RS_OFF = 0
AG_OFF = 2 * RS_BYTES
CNT_OFF = AG_OFF + 2 * AG_BYTES  # [BLOCKS] i32 launch counters (local only)
PEER_BYTES = CNT_OFF + BLOCKS * 4

_STREAM = fx.Stream(None)
_BUILT: dict = {}


def _sent(w):
    w = fx.Int32(w)
    return (w == fx.Int32(SENT)).select(fx.Int32(SENT_NAN), w)


def _quad(ws):
    return fx.Vector.from_elements([_sent(w) for w in ws], fx.Int32)


def _poll(addrs, lives):
    """Quads at (base, word) of this rank's memory once none of the live ones
    has a SENT word, in one wait; returns the flat words (a dead quad's are
    whatever it held)."""

    def load_all():
        words = []
        for base, w in addrs:
            q = ld(base, w, fx.Int32, 4, cm=CM_SYS)
            words += [q[e] for e in range(4)]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = None
        for i in range_constexpr(len(addrs)):
            b = None
            for e in range_constexpr(4):
                x = v[4 * i + e] == fx.Int32(SENT)
                b = x if b is None else b | x
            b = b & lives[i]
            bad = b if bad is None else bad | b
        return bad

    v = _spin(load_all, pending)
    return [v[e] for e in range(4 * len(addrs))]


@traced
def _probe(base, w, live, nap):
    """Wait, one word a lane and `nap` x 64 clocks between loads, until word `w`
    at `base` is off SENT (a dead lane does not wait). A cheap first wait
    before a full `_poll`: polling every quad of a wide wait keeps the CU's
    vector memory path busy, starving the loads of the waves that work."""
    v = ld(base, w, fx.Int32, 1, cm=CM_SYS)
    while (v == fx.Int32(SENT)) & live:
        rocdl.s_sleep(nap)
        v = ld(base, w, fx.Int32, 1, cm=CM_SYS)


def _pick(bases, i):
    """bases[i] for a traced (wave-uniform) i."""
    v = bases[0]
    for q in range(1, len(bases)):
        v = (i == q).select(bases[q], v)
    return v


@traced
def _stamp(tr, bid, wave, lane, k):
    if lane == 0:
        now = memrealtime()
        lo = fx.Int32(now & fx.Int64(0xFFFFFFFF))
        hi = fx.Int32(now >> fx.Int64(32))
        w = ((fx.Int32(bid) * 8 + wave) * 8 + k) * 2
        st(tr, w, fx.Vector.from_elements([lo, hi], fx.Int32))


def build(rows: int, trace: bool = False, roles=(3, 1, 4)):
    """`roles`: waves a CTA (of 8) that push (phase 1), own (phase 2) and gather
    (phase 3). A wave never loads after its remote stores: on gfx950 loads and
    stores share the in-order vmcnt, so such a load waits for the stores' xGMI
    acks. Each role issues every load / poll first and its stores last.

    `trace`: lane 0 of each wave stores the 100 MHz clock to `tr`
    [BLOCKS][WAVES][6] int64 (0 start, 1 pushes issued, 2 owner poll done,
    3 owner done, 4 gather poll done, 5 end)."""
    key = (rows, trace, tuple(roles))
    if key in _BUILT:
        return _BUILT[key]
    assert 1 <= rows <= MAX_ROWS
    P, O, G = roles
    assert P + O + G == THREADS // 64 and min(roles) >= 1
    c1 = -(-rows * QUADS // 64)  # wave chunks of phases 1 and 3
    c2 = -(-rows * OWN_QUADS // 64)  # of phase 2
    k1 = -(-c1 // (P * BLOCKS))
    k2 = -(-c2 // (O * BLOCKS))
    k3 = -(-c1 // (G * BLOCKS))
    n1, n2 = rows * QUADS, rows * OWN_QUADS

    name = f"seam_push_ar_t{rows}_r{P}{O}{G}" + ("_tr" if trace else "")

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kar(inp: Int64, out: Int64, peers: Int64, rank: Int32, tr: Int64):
        tid = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)
        wave = uniform(fx.Int32(tid) // 64)
        lane = fx.Int32(tid) % 64
        bases = [ld_ptr64(peers, p) for p in range(TP)]
        me = _pick(bases, rank)
        cnt = me + fx.Int64(CNT_OFF)
        ep = uniform(ld(cnt, bid, fx.Int32, cm=CM_DEV))
        par = fx.Int64(ep & 1)
        rs_off = fx.Int64(RS_OFF) + par * RS_BYTES
        ag_off = fx.Int64(AG_OFF) + par * AG_BYTES
        rs_me = me + rs_off
        ag_me = me + ag_off
        armed = fx.Vector.filled(4, SENT, fx.Int32)

        if fx.const_expr(trace):
            _stamp(tr, bid, wave, lane, 0)

        # 1. pushers: every input quad, then each to its column owner
        if wave < P:
            r = wave * BLOCKS + bid
            us = [(r + i * (P * BLOCKS)) * 64 + lane for i in range(k1)]
            vs = [ld(inp, fx.Int32((u < n1).select(u, n1 - 1)) * 4, fx.Int32, 4) for u in us]
            for i in range_constexpr(k1):
                u = us[i]
                if u < n1:
                    t = u // QUADS
                    q = u % QUADS
                    dst = _pick(bases, uniform(q // OWN_QUADS)) + rs_off
                    at = (rank * MAX_ROWS + t) * OWN_WORDS + (q % OWN_QUADS) * 4
                    st(dst, at, _quad([vs[i][e] for e in range(4)]), cm=CM_SYS)
            if fx.const_expr(trace):
                _stamp(tr, bid, wave, lane, 1)

        # 2. owners: poll every unit's 8 quads, then sum in rank order,
        #    re-arm, push the bf16 sum to every rank
        if (wave >= P) & (wave < P + O):
            r = (wave - P) * BLOCKS + bid
            us = [(r + i * (O * BLOCKS)) * 64 + lane for i in range(k2)]
            lives = [u < n2 for u in us]
            uc = [fx.Int32(lv.select(u, 0)) for u, lv in zip(us, lives)]
            slots = []
            for u in uc:
                t = u // OWN_QUADS
                j = u % OWN_QUADS
                slots += [(rs_me, (src * MAX_ROWS + t) * OWN_WORDS + j * 4) for src in range(TP)]
            ws = _poll(slots, [lv for lv in lives for _ in range(TP)])
            if fx.const_expr(trace):
                _stamp(tr, bid, wave, lane, 2)
            for i in range_constexpr(k2):
                if lives[i]:
                    out_w = []
                    for e in range_constexpr(4):
                        base = i * TP * 4
                        lo, hi = bf2_f32(ws[base + e])
                        for src in range_constexpr(1, TP):
                            a, b = bf2_f32(ws[base + src * 4 + e])
                            lo = lo + a
                            hi = hi + b
                        out_w.append(pack_bf16(lo, hi))
                    for src in range_constexpr(TP):
                        sb, sw = slots[i * TP + src]
                        st(sb, sw, armed, cm=CM_SYS)
                    quad = _quad(out_w)
                    u = uc[i]
                    at = (u // OWN_QUADS) * WORDS + rank * OWN_WORDS + (u % OWN_QUADS) * 4
                    for p in range_constexpr(TP):
                        st(bases[p] + ag_off, at, quad, cm=CM_SYS)
            if fx.const_expr(trace):
                _stamp(tr, bid, wave, lane, 3)

        # 3. gatherers: poll every output quad, then re-arm and store
        if wave >= P + O:
            r = (wave - P - O) * BLOCKS + bid
            us = [(r + i * (G * BLOCKS)) * 64 + lane for i in range(k3)]
            lives = [u < n1 for u in us]
            ws_at = [fx.Int32(lv.select(u, 0)) * 4 for u, lv in zip(us, lives)]
            ws = _poll([(ag_me, w) for w in ws_at], lives)
            if fx.const_expr(trace):
                _stamp(tr, bid, wave, lane, 4)
            for i in range_constexpr(k3):
                if lives[i]:
                    st(ag_me, ws_at[i], armed, cm=CM_SYS)
                    st(out, ws_at[i], fx.Vector.from_elements(ws[4 * i : 4 * i + 4], fx.Int32))

        if fx.const_expr(trace):
            _stamp(tr, bid, wave, lane, 5)
        # every wave read the counter: move it on
        gpu.barrier()
        if tid == 0:
            st(cnt, bid, ep + 1, cm=CM_DEV)

    @flyc.jit
    def launch(inp: Int64, out: Int64, peers: Int64, rank: Int32, tr: Int64, stream: fx.Stream = _STREAM):
        kar(inp, out, peers, rank, tr).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _BUILT[key] = launch
    return launch


class PushAllReduce:
    """Collective construction over the TP group (`cpu_group`: gloo)."""

    def __init__(self, cpu_group, rank: int, device, roles=(3, 1, 4)):
        self.roles = tuple(roles)
        from vllm.models.ergo.amd.mono.common.peer import PeerBuffer

        self.rank = rank
        self.buf = PeerBuffer(PEER_BYTES, cpu_group, rank, TP, device)
        self.buf.bytes[:CNT_OFF].fill_(0xFF)  # every word armed (SENT)
        self.buf.bytes[CNT_OFF:].zero_()  # launch counters
        torch.cuda.synchronize()
        torch.distributed.barrier(group=cpu_group)

    def __call__(self, x: torch.Tensor, out: torch.Tensor | None = None, tr: torch.Tensor | None = None) -> torch.Tensor:
        rows = x.shape[0]
        assert x.dtype == torch.bfloat16 and x.shape[1] == H and x.is_contiguous()
        if out is None:
            out = torch.empty_like(x)
        run_compiled(
            build(rows, tr is not None, self.roles),
            x.data_ptr(),
            out.data_ptr(),
            self.buf.addresses.data_ptr(),
            self.rank,
            0 if tr is None else tr.data_ptr(),
            torch.cuda.current_stream(),
        )
        return out
