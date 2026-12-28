"""Seam-B: one persistent launch per Ergo MoE layer from the attention core
output `a` [T, 1024] bf16 (this rank's 8 heads, before wo) to Ergo's
post-attention outputs, T <= 256 rows, TP8:

    p     = a @ wo_rank.T                         (this rank's O-projection partial)
    h     = bf16(sum over ranks of p)             (all-reduce, fp32 sum in rank order)
    rstd1 = rsqrt(sum(h^2) / H + eps)
    res   = wa * (h * rstd1) + rc * residual      (fp32 -> residual_out; wa = bc * pw)
    x     = bf16(res * rsqrt(sum(res^2) / H + eps) * fw)

256 CTAs x 8 waves, all resident. Waves 2..7 compute the CTA's 32 output
columns of p (wo strip staged in LDS), waves 0..1 push each finished 16-row tile
to the columns' owner rank (reduce-scatter by push), owner waves sum the 8
partials and push the bf16 sum to every rank (all-gather), and the gather waves
of CTA t do row t's two norms. With `oproj=False` the input is the partial p
itself. Transport: `push_ar` (sentinel words, double-buffered by launch parity).
"""



import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64

from seam.push_ar import (
    AG_BYTES,
    AG_OFF,
    BLOCKS,
    CNT_OFF,
    MAX_ROWS,
    OWN_QUADS,
    OWN_WORDS,
    PEER_BYTES,
    QUADS,
    RS_BYTES,
    RS_OFF,
    SENT,
    THREADS,
    TP,
    WORDS,
    _pick,
    _poll,
    _probe,
    _sent,
    _quad,
    _stamp,
)
from vllm.models.ergo.amd.mono.common.ops import fresh, lane_gather
from vllm.models.ergo.amd.mono.common.precompile import run_compiled
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    CM_NT,
    CM_SYS,
    bf2_f32,
    hw_rsq,
    ld,
    ld_ptr64,
    mfma_bf16,
    lds_addr,
    lds_signal,
    lds_wait_ge,
    lds_read_now,
    lds_write,
    traced,
    lds_ld,
    lds_st,
    pack_bf16,
    sched_barrier,
    st,
    uniform,
    wave_sum,
)

H = 8192
CORE = 1024  # attention core width a rank (8 heads x 128)
EPS = 1e-12
ROW_K = QUADS // 64  # 16 quads a lane
_STREAM = fx.Stream(None)
_BUILT: dict = {}


@traced
def _row_sums(lred, ctr, gw, lane, parts, g):
    """The sums over the G gather waves of their wave sums `parts` (up to 4),
    each in wave order. Lane 0 posts the partials and counts them in; every
    wave then waits for all G and adds them."""
    n = len(parts)
    if lane == 0:
        lds_st(lred + gw * 4, fx.Vector.from_elements(list(parts) + [fx.Float32(0.0)] * (4 - n), fx.Float32))
        lds_signal(ctr)
    lds_wait_ge(ctr, g)
    tot = lds_ld(lred, 4, fx.Float32)
    tots = [tot[j] for j in range(n)]
    for i in range_constexpr(1, g):
        v = lds_ld(lred + i * 4, 4, fx.Float32)
        tots = [tots[j] + v[j] for j in range(n)]
    return tots


GK = 16  # 32-K blocks a pipeline step of the O projection
NAP = 4  # s_sleep (x 64 clocks) between the cheap probes of a wait


@traced
def _lds_wait_nap(addr, target):
    """`lds_wait_ge` with a nap between reads (the spinning wave would take
    issue slots from the MFMA waves of its SIMD)."""
    v = lds_read_now(addr)
    while v < target:
        rocdl.s_sleep(2)
        v = lds_read_now(addr)


@traced
def _oproj_gemm(a, wo, lo, rdy, lw, wctr, bid, gw, lane, rows, ng):
    """GEMM wave `gw` of `ng`: this CTA's 32 output columns (2 tiles of 16,
    all one owner's) of a @ wo.T for its 16-token row tiles gw, gw + ng, ...
    -> LDS `lo` [token][4 quads] (bf16), then the tile's ready count `rdy`.
    The CTA's 64 KB wo strip is staged once in LDS `lw` by the `ng` waves
    together (counter `wctr`), so a CU reads A once and the strip once. The K
    loop is software-pipelined (step s + 1's A loads issued before s's MFMAs). Global loads only: a remote store would make later loads wait.

    MFMA 16x16x32, A = wo tile (output columns), B = token tile: lane l reads
    wo row nt*16 + l%16 and token rt*16 + l%16 at K kb*32 + 8 (l//16); it gets
    columns nt*16 + 4 (l//16) + i, i < 4, of token rt*16 + l%16."""
    n_rt = (rows + 15) // 16
    krt = (n_rt + ng - 1) // ng
    g = lane // 16
    r = lane % 16
    nt0 = bid * 2
    rts = [gw + ng * i for i in range(krt)]
    # A is loaded memory-friendly (4 consecutive lanes = one token's 64 B of a
    # 32-K block, lane l: token l // 4, K group l % 4) and permuted into the
    # MFMA layout (lane L: token L % 16, K group L // 16) with ds_bpermute: in
    # the MFMA layout, adjacent lanes are 2 KB apart and an instruction
    # touches 4x the cache lines
    toks = [fx.min(fx.Int32(rt * 16 + lane // 4), fx.Int32(rows - 1)) for rt in rts]
    src = (lane % 16) * 4 + lane // 16
    nkb = CORE // 32

    strip = nt0 * nkb * 256  # the two tiles are adjacent in the packed layout
    nq = 2 * nkb * 64  # 16 B quads of the strip
    per = (nq + ng * 64 - 1) // (ng * 64)  # a lane stages
    qs_ = [gw * 64 + i * (ng * 64) + lane for i in range(per)]
    vs_ = [ld(wo, strip + fx.min(qi, nq - 1) * 4, fx.Int32, 4) for qi in qs_]
    for i in range_constexpr(per):
        if qs_[i] < nq:
            lds_st(lw + qs_[i] * 4, vs_[i])
    if lane == 0:
        lds_signal(wctr)
    _lds_wait_nap(wctr, ng)

    # K blocks in a per-CTA rotated order: every CTA reads all of A, and in
    # lockstep they would hit the same L2 lines (and channels) at once
    rot = bid % nkb

    # one row tile at a time (a small A working set that stays in L1, and the
    # first tiles go out while the later ones compute): steps (tile, K group),
    # flattened and software-pipelined, step s + 1's loads issued before s's MFMAs
    ng_k = nkb // GK
    steps = [(i, gi) for i in range(krt) for gi in range(ng_k)]

    def loads_at(st_):
        i, gi = st_
        kbs = [(rot + kb) % nkb for kb in range(gi * GK, gi * GK + GK)]
        return [
            (kb, ld(a, (toks[i] * CORE + kb * 32 + (lane % 4) * 8) // 2, fx.Int32, 4))
            for kb in kbs
        ]

    acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    cur = loads_at(steps[0])
    for si in range_constexpr(len(steps)):
        i, gi = steps[si]
        nxt = loads_at(steps[si + 1]) if si + 1 < len(steps) else None
        sched_barrier()
        for kb, af_f in cur:
            af = fx.Vector.from_elements([lane_gather(af_f[e], src) for e in range(4)], fx.Int32)
            # wo from LDS just in time (only the global A loads are prefetched)
            wf = [lds_ld(lw + ((j * nkb + kb) * 256 + lane * 4), 4, fx.Int32) for j in range(2)]
            for j in range_constexpr(2):
                acc[j] = mfma_bf16(wf[j].bitcast(fx.BFloat16), af.bitcast(fx.BFloat16), acc[j])
        sched_barrier()
        cur = nxt
        if fx.const_expr(gi == ng_k - 1):
            rt = rts[i]
            if rt < n_rt:
                for j in range_constexpr(2):
                    word = ((rt * 16 + r) * 4 + (j * 2 + g // 2)) * 4 + 2 * (g % 2)
                    lds_st(lo + word, fx.Vector.from_elements(
                        [pack_bf16(acc[j][0], acc[j][1]), pack_bf16(acc[j][2], acc[j][3])], fx.Int32))
                if lane == 0:
                    lds_signal(rdy + rt * 4)
            acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]


@traced
def _oproj_push(lout, rdy, dst, rank, bid, pw_, lane, rows, npw):
    """Push wave `pw_` of `npw`: each finished row tile (pw_, pw_ + npw, ...)
    of the CTA's 32 columns from LDS to the owner's RS inbox, a 16 B quad a
    lane (16 tokens x 4 quads = 1 KB a store). LDS reads only, so no store
    of this wave holds up a load."""
    n_rt = (rows + 15) // 16
    kp = (n_rt + npw - 1) // npw
    ti = lane // 4
    cq = lane % 4
    col_w = ((bid * 32) % (H // TP)) // 2
    for i in range_constexpr(kp):
        rt = pw_ + npw * i
        if rt < n_rt:
            _lds_wait_nap(rdy + rt * 4, 1)
            v = lds_ld(lout + ((rt * 16 + ti) * 4 + cq) * 4, 4, fx.Int32)
            tok = rt * 16 + ti
            if tok < rows:
                at = (rank * MAX_ROWS + tok) * OWN_WORDS + col_w + cq * 4
                st(dst, at, _quad([v[e] for e in range(4)]), cm=CM_SYS)


def build(rows: int, trace: bool = False, roles=(2, 2, 4), oproj: bool = True):
    key = (rows, trace, tuple(roles), oproj)
    if key in _BUILT:
        return _BUILT[key]
    assert 1 <= rows <= min(MAX_ROWS, BLOCKS)
    P, O, G = roles
    assert P + O + G == THREADS // 64 and min(roles) >= 1
    assert ROW_K % G == 0
    KW = ROW_K // G  # quads a lane of a gather wave
    c1 = -(-rows * QUADS // 64)
    c2 = -(-rows * OWN_QUADS // 64)
    k1 = -(-c1 // (P * BLOCKS))
    k2 = -(-c2 // (O * BLOCKS))
    n1, n2 = rows * QUADS, rows * OWN_QUADS

    @fx.struct
    class Smem:  # the gather wave's row, lane-major slots ((k * 64 + lane) * 8)
        res: fx.Array[fx.Float32, H, 16]  # c = rc * residual
        wl: fx.Array[fx.Int32, 2 * CORE * 16 // 2, 16]  # the CTA's wo strip (2 packed tiles)
        red: fx.Array[fx.Float32, 32, 16]  # the gather waves' row-sum partials [G][4]
        ctr: fx.Array[fx.Int32, 4, 16]  # [0] the gather waves' arrivals, [1] wo strip staged
        oo: fx.Array[fx.Int32, MAX_ROWS * 16, 16]  # O-proj output [token][32 cols] bf16
        rdy: fx.Array[fx.Int32, 16, 16]  # finished O-proj row tiles

    name = ("seam_b_oarnorm" if oproj else "seam_b_arnorm") + f"_t{rows}_r{P}{O}{G}" + ("_tr" if trace else "")

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kseam(
        part: Int64,  # oproj: the attention core [T, 1024] bf16; else this rank's [T, 8192] partial
        wo: Int64,  # oproj: this rank's wo shard [8192, 1024] bf16 in `pack_weight`'s layout
        residual: Int64,  # [T, 8192] fp32
        wa: Int64,  # branch coef * post_attention_norm [8192] fp32
        rc: Int64,  # residual coef [8192] fp32
        fw: Int64,  # ffn_norm [8192] fp32
        res_out: Int64,  # [T, 8192] fp32
        x_out: Int64,  # [T, 8192] bf16
        peers: Int64,
        rank: Int32,
        tr: Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)
        lds = fx.SharedAllocator().allocate(Smem).peek()
        lres = lds.res.ptr
        lred, ctr = lds.red.ptr, lds_addr(lds.ctr.ptr)
        lout, rdy = lds.oo.ptr, lds_addr(lds.rdy.ptr)
        if tid < 4:
            lds_write(ctr + fx.Int32(tid) * 4, 0)
        if tid < 16:
            lds_write(rdy + fx.Int32(tid) * 4, 0)
        gpu.barrier()  # every wave is here: the counter is zero before any arrival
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

        # 1. pushers
        if fx.const_expr(oproj):
            # the gather waves run the O projection (they wait for the AR
            # anyway) into LDS; the push waves stream finished tiles out
            # the GEMM waves: owners and gather waves (both only wait until later)
            if wave >= P:
                _oproj_gemm(part, wo, lout, rdy, lds.wl.ptr, ctr + 4, bid, wave - P, lane, rows, O + G)
                if fx.const_expr(trace):
                    _stamp(tr, bid, wave, lane, 6)
            if wave < P:
                dst = _pick(bases, uniform(bid // (BLOCKS // TP))) + rs_off
                _oproj_push(lout, rdy, dst, rank, bid, wave, lane, rows, P)
                if fx.const_expr(trace):
                    _stamp(tr, bid, wave, lane, 1)
        elif wave < P:
            r = wave * BLOCKS + bid
            us = [(r + i * (P * BLOCKS)) * 64 + lane for i in range(k1)]
            vs = [ld(part, fx.Int32((u < n1).select(u, n1 - 1)) * 4, fx.Int32, 4) for u in us]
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

        # 2. owners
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
            for i in range_constexpr(k2):
                sb_, sw_ = slots[i * TP + TP - 1]
                _probe(sb_, sw_, lives[i], NAP)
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

        # 3. the row's G gather waves (CTA `bid` owns row `bid`): stage the
        #    residual row and the weights in LDS while the all-reduce is in
        #    flight, then the two norms from LDS. The row sums combine across
        #    the G waves through LDS (partials + a counter, summed in wave
        #    order: the same bits on every rank), not a CTA barrier, which the
        #    other roles would have to join. No global load after the first
        #    global store: a load after a store waits for the store's ack.
        if (wave >= P + O) & (bid < rows):
            t = bid
            gw = wave - (P + O)
            q0 = gw * (64 * KW)
            scc = fx.Float32(0.0)  # sum (rc * residual)^2, before the data lands
            wav, fwv = [], []  # wa, ffn_norm of the lane's columns, in registers
            for k in range_constexpr(KW):
                q = q0 + k * 64 + lane
                for half in range_constexpr(2):
                    o = q * 8 + 4 * half
                    xv = ld(residual, t * H + o, fx.Float32, 4)
                    rv = ld(rc, o, fx.Float32, 4)
                    cv = [rv[e] * xv[e] for e in range(4)]
                    for e in range_constexpr(4):
                        scc = scc + cv[e] * cv[e]
                    lds_st(lres + o, fx.Vector.from_elements(cv, fx.Float32))  # c = rc * residual
                    wav.append(ld(wa, o, fx.Float32, 4))
                    fwv.append(ld(fw, o, fx.Float32, 4))
                if fx.const_expr(k % 2 == 1):
                    sched_barrier()
            qa = [(q0 + k * 64 + lane) * 4 for k in range(KW)]
            _probe(ag_me, t * WORDS + qa[KW - 1], fx.Int32(1) == fx.Int32(1), NAP)
            ws = _poll([(ag_me, t * WORDS + w) for w in qa], [fx.Int32(1) == fx.Int32(1)] * KW)
            if fx.const_expr(trace):
                _stamp(tr, bid, wave, lane, 4)
            # the passes' lane math from an opaque copy: LLVM would otherwise
            # keep the staging loop's offsets live across the poll (spilled,
            # and a scratch reload after a store waits for the store's ack)
            ln = fresh(lane)
            # one pass of sums, a = wa * h, c = rc * residual:
            #   sum h^2 -> r1;  sum res^2 = r1^2 sum a^2 + 2 r1 sum a c + sum c^2 -> r2
            shh = fx.Float32(0.0)
            saa = fx.Float32(0.0)
            sac = fx.Float32(0.0)
            for k in range_constexpr(KW):
                q = q0 + k * 64 + ln
                hv = []
                for e in range_constexpr(4):
                    lo, hi = bf2_f32(ws[4 * k + e])
                    hv += [lo, hi]
                for half in range_constexpr(2):
                    o = q * 8 + 4 * half
                    cv = lds_ld(lres + o, 4, fx.Float32)
                    av = wav[2 * k + half]
                    for e in range_constexpr(4):
                        h_ = hv[4 * half + e]
                        a_ = av[e] * h_
                        shh = shh + h_ * h_
                        saa = saa + a_ * a_
                        sac = sac + a_ * cv[e]
                if fx.const_expr(k % 4 == 3):
                    sched_barrier()
            tots = _row_sums(lred, ctr, gw, lane,
                             [wave_sum(shh), wave_sum(saa), wave_sum(sac), wave_sum(scc)], G)
            r1 = hw_rsq(tots[0] * (1.0 / H) + EPS)
            srr = r1 * r1 * tots[1] + 2.0 * r1 * tots[2] + tots[3]
            r2 = hw_rsq(srr * (1.0 / H) + EPS)
            # last pass: LDS reads and global stores only
            for k in range_constexpr(KW):
                q = q0 + k * 64 + ln
                hv = []
                for e in range_constexpr(4):
                    lo, hi = bf2_f32(ws[4 * k + e])
                    hv += [lo, hi]
                xs = []
                for half in range_constexpr(2):
                    o = q * 8 + 4 * half
                    cv = lds_ld(lres + o, 4, fx.Float32)
                    av = wav[2 * k + half]
                    fv = fwv[2 * k + half]
                    rs = [av[e] * hv[4 * half + e] * r1 + cv[e] for e in range(4)]
                    st(res_out, t * H + o, fx.Vector.from_elements(rs, fx.Float32))
                    xs += [rs[e] * r2 * fv[e] for e in range(4)]
                st(x_out, t * WORDS + q * 4,
                   fx.Vector.from_elements([pack_bf16(xs[2 * e], xs[2 * e + 1]) for e in range(4)], fx.Int32))
                if fx.const_expr(k % 4 == 3):
                    sched_barrier()
            for w in qa:
                st(ag_me, t * WORDS + w, armed, cm=CM_SYS)

        if fx.const_expr(trace):
            _stamp(tr, bid, wave, lane, 5)
        gpu.barrier()
        if tid == 0:
            st(cnt, bid, ep + 1, cm=CM_DEV)

    @flyc.jit
    def launch(part: Int64, wo: Int64, residual: Int64, wa: Int64, rc: Int64, fw: Int64,
               res_out: Int64, x_out: Int64, peers: Int64, rank: Int32, tr: Int64,
               stream: fx.Stream = _STREAM):
        kseam(part, wo, residual, wa, rc, fw, res_out, x_out, peers, rank, tr).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _BUILT[key] = launch
    return launch


class SeamB:
    """Collective construction over the TP group (`cpu_group`: gloo); `w`: a
    `reference.LayerWeights`."""

    def __init__(self, cpu_group, rank: int, device, roles=(2, 2, 4)):
        from vllm.models.ergo.amd.mono.common.peer import PeerBuffer

        self.rank, self.roles = rank, tuple(roles)
        self._wa_cache = {}
        self._wo_cache = {}
        self.buf = PeerBuffer(PEER_BYTES, cpu_group, rank, TP, device)
        self.buf.bytes[:CNT_OFF].fill_(0xFF)
        self.buf.bytes[CNT_OFF:].zero_()
        torch.cuda.synchronize()
        torch.distributed.barrier(group=cpu_group)

    def _wa(self, w):
        """bc * post_attention_norm, cached a layer (fp32 product: rounds once
        where the production kernel rounds h * rstd * pw then bc * that)."""
        key = id(w)
        if key not in self._wa_cache:
            self._wa_cache[key] = (w.branch_coef * w.post_attention_norm).contiguous()
        return self._wa_cache[key]

    def _wo(self, w):
        key = id(w)
        if key not in self._wo_cache:
            from vllm.models.ergo.amd.mono.stages.gemv import pack_weight

            self._wo_cache[key] = pack_weight(w.wo).contiguous()
        return self._wo_cache[key]

    def __call__(self, part, residual, w, res_out=None, x_out=None, tr=None, oproj=True):
        """`part`: the attention core [T, 1024] (oproj) or the O-projection
        partial [T, 8192], bf16."""
        rows = part.shape[0]
        assert part.dtype == torch.bfloat16 and part.shape[1] == (CORE if oproj else H) and part.is_contiguous()
        assert residual.dtype == torch.float32 and residual.is_contiguous()
        if res_out is None:
            res_out = torch.empty_like(residual)
        if x_out is None:
            x_out = torch.empty(rows, H, dtype=torch.bfloat16, device=part.device)
        run_compiled(
            build(rows, tr is not None, self.roles, oproj),
            part.data_ptr(), self._wo(w).data_ptr() if oproj else 0, residual.data_ptr(),
            self._wa(w).data_ptr(), w.residual_coef.data_ptr(), w.ffn_norm.data_ptr(),
            res_out.data_ptr(), x_out.data_ptr(),
            self.buf.addresses.data_ptr(), self.rank,
            0 if tr is None else tr.data_ptr(),
            torch.cuda.current_stream(),
        )
        return res_out, x_out
