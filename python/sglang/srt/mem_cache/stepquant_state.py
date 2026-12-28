"""STEPQuant packed GDN recurrent state for this fork (installed as sglang/srt/mem_cache/stepquant_state.py).

Off unless STEPQUANT_PLAN (calibrated plan .pt) or STEPQUANT_STATE_FORMAT is set; off = no behavior change.

Hot/cold slots. MambaPool.temporal becomes a HybridTemporal: slots 1..n_hot keep the fork's dense fp32 rows
(same kernels, same speed as stock), slots n_hot+1..size are STEPQuant pages (one pool per GDN layer).
The slot allocator hands out hot slots first, so under light load every request decodes at fp32 speed and
only the overflow pays for the packed format. n_hot = STEPQUANT_HOT_FRACTION of the slots (0 = all packed).
A request keeps its slot for life; nothing migrates. State ops route each row with device-side masks (rows
of the other kind go to the dummy row/page 0, which no kernel reads), so there is no host sync and decode
stays graph-capturable. HybridTemporal answers the tensor ops the pool already does (clear, slot copy, CPU
round trip, per-layer index), so those call sites stay untouched.

Decode: while no cold slot is allocated (light load) the batch runs the fork's fp32 kernel alone, exactly as
stock; each decode CUDA graph is captured twice (all-hot and mixed) and replay picks by the allocator's
cold-in-use count. Mixed batches run the fork's kernel on hot rows (cold rows passed as -1, which it skips)
and STEPQuant's step on cold rows (hot rows passed as page 0, which its kernels skip), outputs merged. Cold writeback is asynchronous
(STEPQuant's background stream, joined into each captured decode graph); STEPQUANT_ASYNC_WRITEBACK=0 = sync.
Extend: gather the active states to fp32, run FlashQLA/Triton, scatter back (hot: copy, cold: requantize).
Prefix checkpoints stay in the fork's int8 store (hot slots exactly as stock; cold ones go through fp32).

Slot allocation (HotColdSlotAllocator): the free list stays sorted on device, hot ids first, so hot slots
come from the front and cold ones from the back without reading slot values on the host; frees are counted
when their async device->host copy lands. No host sync in the decode loop, so the overlap scheduler and
extra_buffer (the prod default) keep working. Under extra_buffer a request holds its slot plus two ping-pong
track slots; all of them get one kind (picked when the request is admitted), so decode tracking copies
hot->hot on the fp32 rows (stock kernel) and cold->cold as page bytes. A request that could not get one kind
is never put in the prefix cache. Rough sizing: hot requests ~= n_hot / 3 under extra_buffer (n_hot / 1
under no_buffer).

Not supported (rejected at startup by validate()): extra_buffer_lazy, speculative decoding, ReplaySSM,
unified memory, page-major layout, HiCache, PD disaggregation, PP>1, DP attention, DASC.
"""

import contextlib
import math
import os

import torch

_ACTIVE = []  # HybridTemporal objects built on this process (checkpoint store and allocator read them)
# (max decode batch, background SMs, writeback chunk): sweep of bench_decode.py on a 132-SM card.
# The stepquant6 defaults are tuned on A100 (24 SMs at batch 64 was 1.5x slower here).
_WRITEBACK = [(64, 64, 256), (128, 64, 128), (1 << 30, 0, 256)]


def enabled() -> bool:
    return bool(os.environ.get("STEPQUANT_PLAN") or os.environ.get("STEPQUANT_STATE_FORMAT"))


def _runtime():
    os.environ.setdefault("STEPQUANT_ARCHITECTURE", "gdn")
    from stepquant.sglang import runtime

    return runtime


def _async() -> bool:
    return os.environ.get("STEPQUANT_ASYNC_WRITEBACK", "1") == "1" and _runtime().state_format().kind == "stepquant"


def _writeback_for(bs):
    sms, chunk = next((s, c) for top, s, c in _WRITEBACK if bs <= top)
    return int(os.environ.get("STEPQUANT_WRITEBACK_SMS", sms)), int(os.environ.get("STEPQUANT_WRITEBACK_CHUNK", chunk))


def _scratch_rows(size):
    # Writeback scratch is indexed by batch position: size it to the largest decode batch
    # (no_buffer runs at most size // 3 requests), not to every slot.
    return size // 3 + 1


def _scratch_bytes_per_row(plans, values):
    # PackedStatePool._init_workspace: 3 x [H,K] + partial [H,K,V/row_tile] fp32 per layer,
    # plus one shared coefficient buffer [3,H,V/group,K].
    p = plans[0]
    heads, keys = p.bits.shape
    row_tile = min(32, values, p.value_group_size)
    per_layer = (3 * heads * keys + heads * keys * (values // row_tile)) * 4
    return len(plans) * per_layer + 3 * heads * (values // p.value_group_size) * keys * 4


def _hot_fraction():
    f = float(os.environ.get("STEPQUANT_HOT_FRACTION", "0.15"))
    if not 0 <= f < 1:
        raise ValueError("STEPQUANT_HOT_FRACTION must be in [0, 1)")
    return f


_MODE = None  # "mixed" / "hot" while capturing a decode graph variant; None = decide from the allocator
_ALLOC = []  # the active pool's slot allocator (counts cold slots in use)
_ROUTE = []  # decode routing computed at the first GDN layer, reused by the others
_HOTIDX = []  # all-hot decode: indices with any cold slot masked to -1 (skipped by the fp32 kernel)
_SIDE = []  # side stream for async device->host copies of freed slot ids


def set_mode(mode):
    global _MODE
    _MODE = mode


def _hotcold_cls():
    from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator

    class HotColdSlotAllocator(MambaSlotAllocator):
        """Free list sorted on device (hot ids first): hot slots come from the front, cold from the back.
        Host counters are exact on alloc; a free is counted once its async device->host copy lands, so
        until then cold_in_use() over-counts, which only picks the slower mixed path. No host sync."""

        def __init__(self, size, device, n_hot):
            self.n_hot, self.n_cold = n_hot, size - n_hot
            super().__init__(size, device)

        def clear(self):
            super().clear()
            self.free_hot, self.free_cold, self.pending, self.last_kind = self.n_hot, self.n_cold, [], None

        def _drain(self, block=False):
            keep = []
            for ev, cpu in self.pending:
                if block:
                    ev.synchronize()
                if block or ev.query():
                    hot = int((cpu <= self.n_hot).sum())
                    self.free_hot += hot
                    self.free_cold += cpu.numel() - hot
                else:
                    keep.append((ev, cpu))
            self.pending = keep

        def cold_in_use(self):
            self._drain()
            return self.n_cold - self.free_cold

        def alloc(self, need_size, kind=None):
            return super().alloc(need_size) if kind is None else self._do_alloc(need_size, kind)

        def _do_alloc(self, need_size, kind=None):
            if need_size > len(self.free_slots):
                return None
            self._drain()
            if kind is None:
                kind = "hot" if self.free_hot >= need_size else "cold" if self.free_cold >= need_size else None
            if kind is None:  # counts lag behind frees, or both kinds are needed
                self._drain(block=True)
                kind = "hot" if self.free_hot >= need_size else "cold" if self.free_cold >= need_size else "mixed"
            n = len(self.free_slots)
            if kind == "hot":
                if self.free_hot < need_size:
                    return None
                sel, self.free_slots = self.free_slots[:need_size], self.free_slots[need_size:]
                self.free_hot -= need_size
            elif kind == "cold":
                if self.free_cold < need_size:
                    return None
                sel, self.free_slots = self.free_slots[n - need_size:], self.free_slots[: n - need_size]
                self.free_cold -= need_size
            else:  # counts are exact after the blocking drain: all free hot slots, then cold ones
                sel, self.free_slots = self.free_slots[:need_size], self.free_slots[need_size:]
                hot = min(need_size, self.free_hot)
                self.free_hot -= hot
                self.free_cold -= need_size - hot
            self.last_kind = kind
            return sel

        def free(self, free_index, *, owned=False):
            if free_index.numel() == 0:
                return
            free_index = free_index.to(self.free_slots.dtype)
            self.free_slots = torch.sort(torch.cat((self.free_slots, free_index))).values
            if free_index.device.type != "cuda":
                hot = int((free_index <= self.n_hot).sum())
                self.free_hot += hot
                self.free_cold += free_index.numel() - hot
                return
            if not _SIDE:
                _SIDE.append(torch.cuda.Stream(device=free_index.device))
            cpu = torch.empty(free_index.shape, dtype=free_index.dtype, pin_memory=True)
            _SIDE[0].wait_stream(torch.cuda.current_stream(free_index.device))
            with torch.cuda.stream(_SIDE[0]):
                cpu.copy_(free_index, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
            free_index.record_stream(_SIDE[0])
            self.pending.append((ev, cpu))

    return HotColdSlotAllocator


def wrap_allocator(allocator):
    """HybridReqToTokenPool's slot allocator -> HotColdSlotAllocator when both slot kinds exist."""
    if not hybrid():
        return allocator
    new = _hotcold_cls()(allocator.size, allocator.device, _ACTIVE[-1].n_hot)
    _ALLOC[:] = [new]
    return new


def _hotcold(al):
    return hasattr(al, "cold_in_use")


def alloc_active(al, need_total):
    """A new request's own slot, of the kind that still has room for all need_total slots it will hold."""
    if not _hotcold(al):
        return al.alloc(1)
    al._drain()
    kind = "hot" if al.free_hot >= need_total else "cold" if al.free_cold >= need_total else None
    return al.alloc(1, kind=kind)


hotcold = _hotcold  # public name for StateStorage (sglang >= 2026-11 slot storage)


def alloc_active_batch(al, count, need_total):
    """count new requests' own slots, each picked like alloc_active; None (nothing kept) if any fails.
    Upstream now takes every own slot of a batch before any tracking slot, so each pick reserves the
    need_total - 1 tracking slots of its kind for later; the old per-request order did that implicitly."""
    if not _hotcold(al):
        return al.alloc(count)
    got, res_hot, res_cold = [], 0, 0
    for _ in range(count):
        al._drain()
        hot_left, cold_left = al.free_hot - res_hot, al.free_cold - res_cold
        kind = "hot" if hot_left >= need_total else "cold" if cold_left >= need_total else None
        mid = al.alloc(1, kind=kind)
        if mid is None:
            if got:
                al.free(torch.cat(got))
            return None
        got.append(mid)
        if kind == "hot":
            res_hot += need_total - 1
        elif kind == "cold":
            res_cold += need_total - 1
    return torch.cat(got)


def alloc_acquire(al, needing, untracked, per_request, need_total):
    """StateStorage.acquire's single allocation under hot/cold: [own slots of `needing`...,
    per_request tracking slots for each of `untracked`...], each tracking group of the kind of
    its request's own slot. None (nothing kept) if any part fails."""
    got = []
    own = {}
    if needing:
        mids = alloc_active_batch(al, len(needing), need_total)
        if mids is None:
            return None
        got.append(mids)
        own = {id(req): mid for req, mid in zip(needing, mids)}
    for req in untracked:
        mid = own.get(id(req), req.kv.mamba_pool_idx)
        kind = "hot" if int(mid) <= al.n_hot else "cold"
        slots = al.alloc(per_request, kind=kind)
        if slots is None:
            slots = al._do_alloc(per_request)
            if slots is None:
                if got:
                    al.free(torch.cat(got))
                return None
            if al.last_kind != kind:
                req._sq_mixed = True
        got.append(slots)
    return torch.cat(got) if got else None


def take_state_slot_like(storage, sub_pool, req=None):
    """One state slot for req from a KV storage, same kind as its own slot under STEPQuant."""
    al = getattr(getattr(storage, "_allocator", None), "state_slots", None)
    if al is not None and _hotcold(al):
        return alloc_like(al, 1, req)
    return storage.take_state_slots(sub_pool, 1)


def alloc_like(al, n, req=None):
    """n more slots for req (ping-pong track slots, donation), of the same kind as its own slot. If that
    kind ran out, take any and mark the request so it is never put in the prefix cache."""
    if req is None or not _hotcold(al):
        return al.alloc(n)
    kind = "hot" if int(req.kv.mamba_pool_idx) <= al.n_hot else "cold"  # prefill-time only, like stock .item()s
    slots = al.alloc(n, kind=kind)
    if slots is None:
        slots = al._do_alloc(n)
        if slots is not None and al.last_kind != kind:
            req._sq_mixed = True
    return slots


def uncacheable(req):
    return getattr(req, "_sq_mixed", False)


def hybrid():
    """Both kinds of slot exist, so decode graphs need an all-hot and a mixed variant."""
    t = _ACTIVE[-1] if enabled() and _ACTIVE else None
    return bool(t) and t.n_hot > 0 and t.n_cold > 0


def all_hot():
    """No cold slot is allocated anywhere, so every batch can take the plain fp32 path."""
    if _MODE is not None:
        return _MODE == "hot"
    return bool(_ALLOC) and _ALLOC[0].cold_in_use() == 0


def graph_key(shape_key, graphs):
    key = (shape_key, "sqhot")
    return key if key in graphs and all_hot() else shape_key


def is_packed(x) -> bool:
    return isinstance(x, LayerState)


def _long(idx):
    if isinstance(idx, torch.Tensor):
        return idx.to(torch.long)
    return torch.as_tensor(idx, dtype=torch.long)


class _Route:
    """Per-row routing of real slot ids: hot rows -> fp32 row = slot, cold rows -> page = slot - n_hot.
    Rows of the other kind point at the dummy row/page 0."""

    def __init__(self, slots, n_hot, device):
        s = _long(slots).to(device)
        self.hot = s <= n_hot
        self.hot_row = torch.where(self.hot, s.clamp(min=0), 0)
        self.cold_page = torch.where(self.hot, 0, s - n_hot)


class LayerState:
    """One GDN layer's state as the attention backend sees it (ssm_states)."""

    dtype = torch.float32

    def __init__(self, hot, page, n_hot, layer=0):
        self.hot, self.page, self.n_hot, self.layer = hot, page, n_hot, layer  # hot: [n_hot + 1, HV, V, K] fp32

    def __getitem__(self, slots):  # extend-time tracking reads, fork layout [n, HV, V, K]
        return self.decode(slots).transpose(-1, -2)

    def __setitem__(self, slots, value):  # extend-time tracking writes, fork layout
        self.encode(value.transpose(-1, -2), slots)

    def _fast(self):  # eager extend with no cold slot allocated: plain fp32 rows
        return self.hot is not None and _MODE is None and all_hot()

    def decode(self, slots):
        """-> [n, H, K, V] fp32 (STEPQuant layout)."""
        if self._fast():
            return self.hot[_long(slots).to(self.hot.device)].transpose(-1, -2)
        r = _Route(slots, self.n_hot, self.page.device)
        out = self.page.decode(r.cold_page)
        if self.hot is not None:
            out = torch.where(r.hot[:, None, None, None], self.hot[r.hot_row].transpose(-1, -2), out)
        return out

    def encode(self, state, slots):
        """state [n, H, K, V]: hot rows copied, cold rows requantized."""
        if self._fast():
            self.hot[_long(slots).to(self.hot.device)] = state.transpose(-1, -2)
            return
        r = _Route(slots, self.n_hot, self.page.device)
        self.page.encode(state, r.cold_page)
        if self.hot is not None:
            self.hot[r.hot_row] = state.transpose(-1, -2)


def extend_begin(st, cache_indices):
    """Extend input state: (ssm_states, cache_indices, slots to encode back or None).
    No cold slot allocated: the fp32 rows themselves, updated in place exactly as stock."""
    if st._fast():
        return st.hot, cache_indices, None
    slots = cache_indices.to(torch.int64)
    active = st.decode(slots).transpose(-1, -2).contiguous()
    return active, torch.arange(slots.numel(), device=slots.device, dtype=cache_indices.dtype), slots


def decode_step(kernel, st, mixed_qkv, a, b, cache_indices, *, A_log, dt_bias, scale, num_v_heads, head_v_dim):
    """One decode token for a mixed hot/cold batch; padded rows carry index -1."""
    fp32 = dict(A_log=A_log, dt_bias=dt_bias, scale=scale, num_v_heads=num_v_heads, head_v_dim=head_v_dim)
    if st.hot is not None and all_hot():
        if st.layer == 0 or not _HOTIDX:  # a cold slot can never index the hot rows, even if the count lags
            _HOTIDX[:] = [torch.where(cache_indices <= st.n_hot, cache_indices, -1)]
        return kernel.packed_decode(mixed_qkv, a, b, ssm_states=st.hot, cache_indices=_HOTIDX[0], **fp32)
    if st.layer == 0 or not _ROUTE:  # same indices for every layer of this forward
        hot = cache_indices <= st.n_hot
        _ROUTE[:] = [hot, torch.where(hot, 0, cache_indices - st.n_hot), torch.where(hot, cache_indices, -1)]
    hot, cold_idx, hot_idx = _ROUTE
    vdim = num_v_heads * head_v_dim
    kdim = (mixed_qkv.shape[-1] - vdim) // 2
    q, k, v = mixed_qkv.split([kdim, kdim, vdim], -1)
    out = st.page.step(q, k, v, a, b, cold_idx, normalize=True, scale=scale, a_log=A_log,
                       dt_bias=dt_bias).unsqueeze(0)
    if st.hot is None:
        return out
    hot_out = kernel.packed_decode(mixed_qkv, a, b, ssm_states=st.hot, cache_indices=hot_idx, **fp32)
    return torch.where(hot.view(1, -1, 1, 1), hot_out, out)


def track_decode(backend, forward_batch, cache_indices, layer_id):
    """extra_buffer decode tracking, inside the decode graph: once, at the last GDN layer, copy this step's
    state of the rows due for a checkpoint into their track slots. Same kind only: hot->hot through the
    stock fused kernel on the fp32 rows, cold->cold as page bytes (requests whose slots differ in kind are
    never cached, so skipping them is safe)."""
    pool = backend.req_to_token_pool
    if layer_id is not None and pool.mamba_map.get(layer_id) != max(pool.mamba_map.values()):
        return
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import track_mamba_states_all_layers

    cache = pool.mamba_pool.mamba_cache
    T, n = cache.temporal, cache.temporal.n_hot
    src, dst = cache_indices, backend.forward_metadata.mamba_track_indices
    mask, bs = forward_batch.mamba_track_mask, forward_batch.batch_size
    if T.hot is not None:
        both_hot = mask & (src >= 0) & (src <= n) & (dst <= n)
        track_mamba_states_all_layers(cache.conv[0], T.hot, src, both_hot, dst, bs, check_freed_slots=False)
        if all_hot():
            return
    cold = mask & (src > n) & (dst > n)
    s, d = torch.where(cold, src, 0), torch.where(cold, dst, 0)
    for c in cache.conv:
        c[:, d] = c[:, s]
    for stream in {p.writeback_stream for p in T.pages if getattr(p, "writeback_stream", None) is not None}:
        torch.cuda.current_stream().wait_stream(stream)  # this step's cold writeback lands first
    sp, dp = torch.where(cold, src - n, 0), torch.where(cold, dst - n, 0)
    for p in T.pages:
        p.wait()
        p.data[dp] = p.data[sp]


class HybridTemporal:
    """MambaPool.temporal. temporal[:, slots] yields fp32 [L, n, HV, V, K] and assigning one writes it back
    (hot rows copied, cold rows requantized), so the fork's clear / copy / CPU round trip and its int8
    checkpoint store work unchanged. With no cold slot allocated these are plain ops on the fp32 rows."""

    dtype = torch.float32

    def __init__(self, hot, pages, n_hot):
        self.hot, self.pages, self.n_hot = hot, pages, n_hot
        self.n_cold = pages[0].data.shape[0] - 1
        self.device = pages[0].data.device

    def __len__(self):
        return len(self.pages)

    def _fast(self):  # no cold slot allocated: every op touches fp32 rows only
        return self.hot is not None and _MODE is None and all_hot()

    def __getitem__(self, key):
        if isinstance(key, int):
            return LayerState(None if self.hot is None else self.hot[key], self.pages[key], self.n_hot, key)
        if isinstance(key, tuple) and len(key) == 2 and key[0] == slice(None):
            if self._fast():
                return self.hot[:, _long(key[1]).to(self.device)]
            return torch.stack([self[l].decode(key[1]).transpose(-1, -2) for l in range(len(self))])
        raise NotImplementedError(f"STEPQuant packed state: unsupported index {type(key)}")

    def __setitem__(self, key, value):
        if not (isinstance(key, tuple) and len(key) == 2 and key[0] == slice(None)):
            raise NotImplementedError("STEPQuant packed state: only temporal[:, slots] = ... is supported")
        clear = (isinstance(value, (int, float)) and value == 0) or (
            isinstance(value, torch.Tensor) and value.untyped_storage().nbytes() == value.element_size()
        )  # clear_slots: scalar 0 or a zeros(1).expand(...) view (one backing element)
        if not clear and not (isinstance(value, torch.Tensor) and value.dim() == 5):
            raise NotImplementedError("STEPQuant packed state: unsupported assignment")
        if self._fast():
            self.hot[:, _long(key[1]).to(self.device)] = 0 if clear else value.to(self.device, non_blocking=True)
        elif clear:
            r = _Route(key[1], self.n_hot, self.device)
            for p in self.pages:
                p.clear(r.cold_page)
            if self.hot is not None:
                self.hot[:, r.hot_row] = 0
        else:
            for l in range(len(self)):
                self[l].encode(value[l].to(self.device, non_blocking=True).transpose(-1, -2), key[1])

    def numel(self):  # in float32 units, for prod(shape) * itemsize memory accounting
        hot = 0 if self.hot is None else self.hot.numel() * self.hot.element_size()
        return -(-(hot + sum(p.data.numel() for p in self.pages)) // 4)

    def element_size(self):
        return 4

    @property
    def shape(self):
        return (self.numel(),)


def build_temporal(size, mamba_layer_ids, temporal_state_shape, device):
    rt = _runtime()
    from stepquant.kernels.format_pool import FormatStatePool
    from stepquant.kernels.pool import PackedStatePool

    heads, values, keys = temporal_state_shape  # fork layout [HV, V, K]
    spec = rt.state_format()
    plans = rt.local_plans(list(mamba_layer_ids), heads, device, keys)
    n_hot = int(_hot_fraction() * size)
    cold = size - n_hot
    if spec.kind == "stepquant" and _async():
        from stepquant.kernels.resources import writeback_resources

        rows = _scratch_rows(size)

        class _Pool(PackedStatePool):
            def _init_workspace(self, slots, *a, **k):
                super()._init_workspace(min(slots, rows), *a, **k)

        sms, chunk = _writeback_for(64)
        stream = writeback_resources(device, sms).stream
        workspace = {}
        pages = [_Pool(p, cold + 1, values, writeback_stream=stream, writeback_workspace=workspace,
                       writeback_chunk=chunk) for p in plans]
    elif spec.kind == "stepquant":
        pages = [PackedStatePool(p, cold + 1, values) for p in plans]
    else:
        pages = [FormatStatePool(p, cold + 1, values, spec) for p in plans]
    hot = torch.zeros((len(plans), n_hot + 1, heads, values, keys), dtype=torch.float32, device=device) if n_hot else None
    out = HybridTemporal(hot, pages, n_hot)
    _ACTIVE.append(out)
    import logging

    dense = len(plans) * (size + 1) * heads * values * keys * 4
    logging.getLogger(__name__).warning(
        "STEPQuant %s state pool: %.2f GB (fp32 would be %.2f GB), %d layers, %d slots = %d hot fp32 + %d packed",
        spec.name, out.numel() * out.element_size() / 2**30, dense / 2**30, len(plans), size, n_hot, cold,
    )
    return out


def per_slot_bytes(cache_params) -> int:
    """Bytes per mamba slot for pool sizing: conv + the hot/cold mix of fp32 rows and packed pages.
    Max over TP ranks so every rank exposes the same slot count without a collective (calibrated plans
    give per-rank page sizes)."""
    rt = _runtime()
    from stepquant.kernels.format_pool import format_layout
    from stepquant.kernels.pool import packed_layout
    from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_world_size

    heads, values, keys = cache_params.shape.temporal
    conv = sum(math.prod(s) for s in cache_params.shape.conv) * cache_params.dtype.conv.itemsize
    conv *= len(cache_params.layers)
    spec = rt.state_format()
    world = get_tensor_model_parallel_world_size()
    best = 0
    for rank in range(world):
        plans = _plans_for_rank(rt, list(cache_params.layers), heads, keys, rank, world)
        layout = (lambda p: packed_layout(p, values)[-1]) if spec.kind == "stepquant" else (
            lambda p: format_layout(p, values, spec)[-1])
        page = sum(layout(p) for p in plans)
        if spec.kind == "stepquant" and _async():
            page += _scratch_bytes_per_row(plans, values) // 3 + 1  # amortized over size // 3 rows
        best = max(best, page)
    f = _hot_fraction()
    dense = len(cache_params.layers) * heads * values * keys * 4
    return int(conv + f * dense + (1 - f) * best)


def _plans_for_rank(rt, layer_ids, heads, keys, rank, world):
    import re

    import torch as _t
    from stepquant.formats import FormatPlan
    from stepquant.quantization import QuantizationPlan

    spec = rt.state_format()
    if not spec.calibrated:
        arch = os.environ["STEPQUANT_ARCHITECTURE"]
        return [FormatPlan(arch, _t.full((heads, keys), spec.bits, dtype=_t.long), _t.ones(heads, keys)) for _ in layer_ids]
    cls = QuantizationPlan if spec.kind == "stepquant" else FormatPlan
    mapping = {int(re.search(r"\.layers\.(\d+)\.", n)[1]): e for n, e in rt.artifact()["plans"].items()}
    out = []
    for layer in layer_ids:
        p = cls(**{k: v for k, v in mapping[layer].items() if k in ("architecture", "bits", "impact", "value_group_size")})
        sl = slice(rank * heads, (rank + 1) * heads)
        out.append(cls(p.architecture, p.bits[sl].contiguous(), p.impact[sl].contiguous(), p.value_group_size))
    return out


def async_pools():
    return [p for t in _ACTIVE for p in t.pages if getattr(p, "writeback_stream", None) is not None]


def configure(pools, bs):
    """Before capturing decode batch bs: pick its background SM budget and chunk (not while capturing)."""
    from stepquant.kernels.resources import writeback_resources

    sms, chunk = _writeback_for(bs)
    stream = writeback_resources(pools[0].device, sms).stream
    for p in pools:
        p.configure_writeback(stream, chunk)


@contextlib.contextmanager
def defer(pools):
    """Around one graph capture: collect the decode writebacks and join them into the graph."""
    if not pools:
        yield []
        return
    from stepquant.kernels.writeback import attention_window, defer_writeback

    with defer_writeback(pools, attention_windows=True, joined=True) as tasks:
        attention_window()  # GDN releases every chunk at append; one window satisfies the capture check
        yield tasks


def wrap_graph(graph, tasks):
    # Every CUDA graph capture calls this; only stepquant runs (tasks from defer) need the package.
    if not tasks:
        return graph
    from stepquant.kernels.writeback import WritebackGraph

    return WritebackGraph(graph, tasks, joined=True)


def validate(server_args):
    """Reject configurations whose code paths touch the dense temporal tensor directly."""
    if not enabled():
        return
    g = lambda name, default=None: getattr(server_args, name, default)
    bad = []
    # Resolved values live in the config bags, not on the raw ServerArgs.
    from sglang.srt.runtime_context import get_exec, get_parallel

    if get_exec().mamba.enable_mamba_extra_buffer_lazy:
        bad.append("extra_buffer_lazy mamba radix strategy (use extra_buffer or no_buffer)")
    if g("speculative_algorithm"):
        bad.append("speculative decoding")
    if g("enable_linear_replayssm") or g("enable_linear_replayssm_spec"):
        bad.append("ReplaySSM")
    if g("enable_unified_memory"):
        bad.append("--enable-unified-memory")
    if g("enable_page_major_kv_layout"):
        bad.append("--enable-page-major-kv-layout")
    if g("enable_hierarchical_cache"):
        bad.append("HiCache")
    if g("disaggregation_mode", "null") not in ("null", None):
        bad.append("PD disaggregation")
    if (g("pp_size", 1) or 1) > 1:
        bad.append("pipeline parallel")
    if get_parallel().attn_dp_size > 1:
        bad.append("DP attention")
    if int(g("dasc_wmax", 0) or 0) > 0:
        bad.append("DASC (--dasc-wmax)")
    if bad:
        raise ValueError("STEPQuant packed state does not support: " + "; ".join(bad))
