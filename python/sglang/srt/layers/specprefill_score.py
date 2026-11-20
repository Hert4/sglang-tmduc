"""Phía DRAFT: chấm điểm token cho speculative prefill, chạy trong forward của sglang.

Bật bằng env SPECPREFILL_SCORE=1 trên server draft (Qwen3.5 lai). Chỉ chấm cho request
có rid dạng "sp-<uuid>-<tổng số token prompt>" (server target đặt).

- Prefill: ở chunk CUỐI (prefix + extend == tổng), lấy Q của nq token cuối (câu hỏi) nhân
  K toàn chuỗi. K phần prefix đọc từ KV pool, K chunk hiện tại lấy thẳng từ tensor k.
- Decode (lookahead, khi target xin max_new_tokens > 1): mỗi token draft tự sinh cũng
  thành một hàng query, K lấy từ KV pool, chỉ giữ phần vị trí thuộc prompt.
Mỗi hàng: softmax, max theo head, max dồn qua các lớp full attention. Điểm = trung bình
mọi hàng (câu hỏi + lookahead), ghi lại ra SPECPREFILL_DIR/<rid>.pt sau mỗi lượt forward.

Server draft phải chạy --disable-cuda-graph (graph replay bỏ qua hook Python, cả prefill
lẫn decode) và --disable-radix-cache (trúng radix trọn prefix thì chunk cuối chỉ còn 1
token làm query).
"""
import collections
import os

import torch

ENABLED = os.environ.get("SPECPREFILL_SCORE") == "1"
NQ = int(os.environ.get("SPECPREFILL_NQ", "128"))
OUT = os.environ.get("SPECPREFILL_DIR", "/dev/shm/specprefill")
RID_PREFIX = "sp-"
_acc = {}                                  # rid -> [nq, S] max qua cac lop trong 1 luot forward
_sum = collections.OrderedDict()           # rid -> [tong diem (S), so hang]
_MAX_LIVE = 512
# Chi cham bang cac head chon san: "lop:head,lop:head" (head tinh theo q-head toan cuc). Trong = moi head.
HEADS = {}
for _x in os.environ.get("SPECPREFILL_HEADS", "").split(","):
    if _x:
        _l, _h = _x.split(":")
        HEADS.setdefault(int(_l), []).append(int(_h))
# Hieu chinh: ghi them diem trung binh theo tung head [H, S] cua moi lop full attention ra <rid>.heads.pt
DUMP = os.environ.get("SPECPREFILL_DUMP_HEADS") == "1"
_dump = {}

if ENABLED:
    os.makedirs(OUT, exist_ok=True)


def _full_layers(config):
    types = getattr(config, "layer_types", None)
    if types:
        ids = [i for i, t in enumerate(types) if t == "full_attention"]
    else:
        itv = config.full_attention_interval
        ids = [i for i in range(config.num_hidden_layers) if (i + 1) % itv == 0]
    return ids[0], ids[-1]


def _pools():
    # Ban sglang nay de pool trong forward_context (attn_backend), khong nam tren ForwardBatch.
    from sglang.srt.model_executor.forward_context import get_attn_backend

    be = get_attn_backend()
    r2t = getattr(be, "req_to_token_pool", None)
    r2t = r2t.req_to_token if r2t is not None else be.full_attn_backend.req_to_token
    return r2t, be.token_to_kv_pool


def make_rid(uid: str, total: int) -> str:
    return f"{RID_PREFIX}{uid}-{total}"


def _prompt_len(rid):
    return int(rid.rsplit("-", 1)[1])


def _rows(qi, kall, S_keys, nq, num_heads, num_kv_heads, scaling, keep, heads=None, dump=None):
    """qi [nq,H,hd] nhan kall [S_keys,KV,hd]; hang cuoi o vi tri S_keys-1. Tra [nq, keep] (max qua cac head
    trong `heads`, None = moi head). dump: list nhan [rep, keep] trung binh theo hang cua tung head."""
    rep = num_heads // num_kv_heads
    qpos = torch.arange(S_keys - nq, S_keys, device=qi.device)[:, None]
    mask = torch.arange(S_keys, device=qi.device)[None, :] > qpos
    m = None
    for g in range(num_kv_heads):
        sel = [h - g * rep for h in heads if g * rep <= h < (g + 1) * rep] if heads is not None else list(range(rep))
        if not sel and dump is None:
            continue
        qq = qi[:, g * rep:(g + 1) * rep, :].transpose(0, 1).float()     # rep,nq,hd
        lg = torch.matmul(qq, kall[:, g, :].float().T) * scaling          # rep,nq,S
        lg.masked_fill_(mask, float("-inf"))
        pr = lg.softmax(-1)[..., :keep]                                     # rep,nq,keep
        if dump is not None:
            dump.append(pr.mean(1).half())
        if sel:
            p = pr[sel].amax(0)                                             # nq,keep
            m = p if m is None else torch.maximum(m, p)
        del lg, pr
    return m


def _gather_k(layer_id, req_pool_idx, n, kc_dtype, num_kv_heads, head_dim, k_scale):
    r2t, kv = _pools()
    idx = r2t[req_pool_idx, :n]
    k = kv.get_key_buffer(layer_id)[idx].to(kc_dtype)
    if k_scale is not None:
        k = k * k_scale
    return k.view(n, num_kv_heads, head_dim)


def _flush(rid, m):
    """Cuoi luot forward (lop full attention cuoi): cong cac hang vao tong, ghi file."""
    s = m.sum(0)
    if rid in _sum:
        _sum[rid][0] += s
        _sum[rid][1] += m.shape[0]
        _sum.move_to_end(rid)
    else:
        _sum[rid] = [s, m.shape[0]]
        while len(_sum) > _MAX_LIVE:
            _sum.popitem(last=False)
    tot, cnt = _sum[rid]
    tmp = f"{OUT}/{rid}.tmp"
    torch.save((tot / cnt).cpu(), tmp)
    os.replace(tmp, f"{OUT}/{rid}.pt")


@torch.no_grad()
def capture(layer_id, config, q, k, forward_batch, num_heads, num_kv_heads, head_dim, scaling,
            k_scale=None):
    fm = forward_batch.forward_mode
    if torch.cuda.is_current_stream_capturing() or fm.is_target_verify():
        return
    rids = forward_batch.rids or []
    if not any(r and r.startswith(RID_PREFIX) for r in rids):
        return
    # Gemma4 goi hook o moi lop; lop sliding doc KV tu be SWA bang chi so be full -> vuot bien. Chi cham lop full.
    types = getattr(config, "layer_types", None)
    if types and types[layer_id] != "full_attention":
        return
    first, last = _full_layers(config)
    if layer_id == first:
        _acc.clear()

    if fm.is_extend():
        lens = forward_batch.extend_seq_lens_cpu
        pres = forward_batch.extend_prefix_lens_cpu
        start = 0
        for i, (L, P) in enumerate(zip(lens, pres)):
            rid = rids[i] if i < len(rids) else None
            if rid and rid.startswith(RID_PREFIX) and P + L == _prompt_len(rid):
                S, nq = P + L, min(NQ, L)
                qi = q[start + L - nq:start + L].view(nq, num_heads, head_dim)
                kc = k[start:start + L].view(L, num_kv_heads, head_dim)
                if P > 0:
                    kp = _gather_k(layer_id, forward_batch.req_pool_indices[i], P, kc.dtype,
                                   num_kv_heads, head_dim, k_scale)
                    kall = torch.cat([kp, kc], dim=0)
                else:
                    kall = kc
                if not HEADS or layer_id in HEADS or DUMP:
                    dl = [] if DUMP else None
                    m = _rows(qi, kall, S, nq, num_heads, num_kv_heads, scaling, S,
                              HEADS.get(layer_id, []) if HEADS else None, dl)
                    if DUMP:
                        _dump.setdefault(rid, {})[layer_id] = torch.cat(dl).cpu()
                    if m is not None:
                        _acc[rid] = m if rid not in _acc else torch.maximum(_acc[rid], m)
                if layer_id == last:
                    if DUMP:
                        torch.save(_dump.pop(rid, {}), f"{OUT}/{rid}.heads.pt")
                    _flush(rid, _acc.pop(rid))
            start += L
    elif fm.is_decode():
        seq = forward_batch.seq_lens_cpu.tolist()
        for i, rid in enumerate(rids):
            if not (rid and rid.startswith(RID_PREFIX) and rid in _sum):
                continue
            S_keys, keep = seq[i], _prompt_len(rid)
            qi = q[i:i + 1].view(1, num_heads, head_dim)
            kall = _gather_k(layer_id, forward_batch.req_pool_indices[i], S_keys, q.dtype,
                             num_kv_heads, head_dim, k_scale)
            if not HEADS or layer_id in HEADS:
                m = _rows(qi, kall, S_keys, 1, num_heads, num_kv_heads, scaling, keep, HEADS.get(layer_id) if HEADS else None)
                if m is not None:
                    _acc[rid] = m if rid not in _acc else torch.maximum(_acc[rid], m)
            if layer_id == last and rid in _acc:
                _flush(rid, _acc.pop(rid))
