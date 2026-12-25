"""Phía TARGET: nén prompt dài bằng điểm của draft trước khi đưa vào generate.

Bật bằng env SPECPREFILL_DRAFT_URL (vd http://127.0.0.1:30001) trên server target.
Chỉ áp cho request thuần text (không ảnh) có prompt >= SPECPREFILL_MIN_LEN token.
Giữ nguyên HEAD token đầu và TAIL token cuối (câu hỏi + tiền tố assistant), chỉ nén
phần giữa theo top-K chunk.

Tỉ lệ giữ theo độ dài: SPECPREFILL_KEEP_SCHEDULE="32768:0.4,65536:0.3,inf:0.2" nghĩa là
prompt < 32768 giữ 0.4, < 65536 giữ 0.3, còn lại 0.2. Không đặt thì dùng SPECPREFILL_KEEP.
Lookahead: SPECPREFILL_LA = số token draft tự sinh, attention của chúng cũng dùng để chấm.

Hội thoại nhiều lượt (SPECPREFILL_STICKY = số lượt nhớ, 0 = tắt): nếu prompt mới trùng hơn nửa
với prompt đã nén trước đó thì giữ nguyên phần đã nén và nối thẳng phần mới vào, để target trúng
prefix cache thay vì nén lại từ đầu (nén lại thì bản nén khác đi, mất cache, còn chậm hơn không nén).
Lượt sau vẫn hỏi draft (draft bật radix nên chỉ đọc phần mới): chunk nằm trong top-KEEP theo câu hỏi mới
mà lượt trước đã bỏ thì chèn lại vào đầu tin nhắn user cuối, tối đa SPECPREFILL_RECALL chunk.

Tuỳ chỉnh theo request qua chat_template_kwargs: {"specprefill": false} để tắt,
{"specprefill_keep": 0.15}, {"specprefill_la": 48}, {"specprefill_sticky": false}.
"""
import asyncio
import collections
import logging
import math
import os
import time
import uuid

import aiohttp
import numpy as np
import torch
import torch.nn.functional as F

from sglang.srt.layers.specprefill_score import OUT, make_rid

logger = logging.getLogger(__name__)
URL = os.environ.get("SPECPREFILL_DRAFT_URL")
MIN_LEN = int(os.environ.get("SPECPREFILL_MIN_LEN", "32768"))
KEEP = float(os.environ.get("SPECPREFILL_KEEP", "0.3"))
LA = int(os.environ.get("SPECPREFILL_LA", "0"))
# Draft khong tra loi thi bo nen, di duong day du (do 02/10: draft cham nhat 15 s, thinh thoang treo vinh vien).
DRAFT_TIMEOUT = float(os.environ.get("SPECPREFILL_DRAFT_TIMEOUT", "60"))
CHUNK = int(os.environ.get("SPECPREFILL_CHUNK", "256"))
HEAD = int(os.environ.get("SPECPREFILL_HEAD", "256"))
TAIL = int(os.environ.get("SPECPREFILL_TAIL", "1024"))
SCHEDULE = [(float(a), float(b)) for a, b in
            (x.split(":") for x in os.environ.get("SPECPREFILL_KEEP_SCHEDULE", "").split(",") if x)]
STICKY = int(os.environ.get("SPECPREFILL_STICKY", "64"))
RECALL = int(os.environ.get("SPECPREFILL_RECALL", "16"))
# Luot sau cua hoi thoai (target va draft) duoc xep truoc luot 1 cua hoi thoai khac; can --enable-priority-scheduling
# --default-priority-value 0 o ca 2 server, khong bat thi sglang bo qua truong priority.
FOLLOWUP_PRIO = int(os.environ.get("SPECPREFILL_FOLLOWUP_PRIORITY", "1"))  # so chunk toi da duoc goi lai moi luot sau; 0 = sticky thuan
_session = None
_hist = collections.OrderedDict()  # id -> (ids goc np.int32, ids da nen, vi tri goc cua tung token nen)


def _keep_for(n):
    for upto, keep in SCHEDULE:
        if n < upto:
            return keep
    return KEEP


def _select(sc, n_mid, keep):
    cs = _chunk_scores(sc, n_mid)
    k = max(1, math.ceil(keep * len(cs)))
    return sorted(cs.argsort(descending=True)[:k].tolist())


async def _draft_scores(ids, la, priority=None):
    global _session
    if _session is None:
        _session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=DRAFT_TIMEOUT))
    rid = make_rid(uuid.uuid4().hex, len(ids))
    t0 = time.time()
    try:
        async with _session.post(URL + "/generate", json={
                "rid": rid, "input_ids": ids, "priority": priority,
                "sampling_params": {"max_new_tokens": max(1, la), "temperature": 0}}) as r:
            r.raise_for_status()
            await r.read()
    except BaseException as ex:  # ghi rid de doi chieu voi log [draft]
        logger.warning("specprefill: draft loi rid=%s len=%d sau %.1fs: %r", rid, len(ids), time.time() - t0, ex)
        raise
    path = f"{OUT}/{rid}.pt"
    for _ in range(50):
        if os.path.exists(path):
            break
        await asyncio.sleep(0.01)
    sc = torch.load(path)
    os.remove(path)
    return sc


def _chunk_scores(sc, n):
    sc = F.avg_pool1d(sc[None, None].float(), 13, 1, 6)[0, 0][:n]
    return torch.stack([sc[i * CHUNK:(i + 1) * CHUNK].mean() for i in range(math.ceil(n / CHUNK))])


def _reuse(arr):
    best, key = 0, None
    for k, (old, _, _) in _hist.items():
        m = min(len(old), len(arr))
        d = np.flatnonzero(old[:m] != arr[:m])
        l = int(d[0]) if len(d) else m
        if l > best:
            best, key = l, k
    return best, key


USER_MARK, RECALL_HEAD = None, None


def _init_markers(tok):
    global USER_MARK, RECALL_HEAD
    if USER_MARK is None:
        USER_MARK = tok.encode("<|im_start|>user\n", add_special_tokens=False)
        RECALL_HEAD = tok.encode("[Trích thêm từ tài liệu ở trên]\n", add_special_tokens=False)


def _last_user(new):
    # vi tri ngay sau "<|im_start|>user\n" cuoi cung trong phan moi; khong thay thi khong goi lai
    m = len(USER_MARK)
    for i in range(len(new) - m, -1, -1):
        if new[i:i + m] == USER_MARK:
            return i + m
    return None


def _remember(arr, out, src):
    _hist[uuid.uuid4().hex] = (arr, out, src)
    while len(_hist) > STICKY:
        _hist.popitem(last=False)


async def maybe_compress(serving, adapted_request, request):
    # serving_chat dua prompt chu thuan vao engine bang input_ids (text=None), nen nhan ca hai.
    ids = adapted_request.input_ids
    co_ids =isinstance(ids, list) and bool(ids) and isinstance(ids[0], int)
    if not URL or adapted_request.image_data or not (co_ids or isinstance(adapted_request.text, str)):
        return
    kw = request.chat_template_kwargs or {}
    if kw.get("specprefill") is False:
        return
    tok = serving.tokenizer_manager.tokenizer
    # Ước lượng rẻ trước khi tokenize: tiếng Việt khoảng >= 2 ký tự/token.
    if not co_ids and len(adapted_request.text) < 2 * MIN_LEN:
        logger.info("specprefill: bo qua rid=%s (%d ky tu, ngan)", adapted_request.rid, len(adapted_request.text))
        return
    t0 = time.time()
    # Tokenize 100K token mất vài trăm ms; chạy trong thread để không chặn event loop.
    if not co_ids:
        ids = await asyncio.to_thread(tok.encode, adapted_request.text, add_special_tokens=False)
    if len(ids) < MIN_LEN or len(ids) <= HEAD + TAIL + CHUNK:
        logger.info("specprefill: bo qua rid=%s (%d token, ngan)", adapted_request.rid, len(ids))
        return
    sep = tok.encode("\n[...]\n", add_special_tokens=False)
    _init_markers(tok)
    arr = np.asarray(ids, dtype=np.int32)
    if STICKY and kw.get("specprefill_sticky") is not False:
        lcp, key = _reuse(arr)
        # ponytail: phan moi dai tu MIN_LEN tro len thi nen lai ca prompt (mat cache 1 luot), chua chon chunk rieng trong phan moi.
        if key is not None and lcp >= len(ids) // 2 and len(ids) - lcp < MIN_LEN:
            _, oout, osrc = _hist.pop(key)
            cut = next((i for i, p in enumerate(osrc) if p >= lcp), len(osrc))
            out, src = oout[:cut], osrc[:cut]
            if src and src[-1] != lcp - 1:
                out, src = out + sep, src + [lcp] * len(sep)
            new, nsrc = ids[lcp:], list(range(lcp, len(ids)))
            recall = int(kw.get("specprefill_recall", RECALL))
            ins = _last_user(new) if recall and len(new) >= 32 else None
            got = []
            if ins is not None:
                try:
                    cs = _chunk_scores(await _draft_scores(ids, 0, FOLLOWUP_PRIO), lcp)
                    kept = set(p for p in src if p < lcp)
                    top = cs.argsort(descending=True)[:max(1, math.ceil(_keep_for(len(ids)) * len(cs)))].tolist()
                    got = sorted(c for c in top if c * CHUNK not in kept)[:recall]
                except Exception as ex:
                    logger.warning("specprefill: bo qua goi lai (%s)", ex)
            if got:  # chen cac chunk goi lai vao dau tin nhan user cuoi, truoc cau hoi moi
                add, asrc = list(RECALL_HEAD), [lcp] * len(RECALL_HEAD)
                for c in got:
                    piece = ids[c * CHUNK:min((c + 1) * CHUNK, lcp)]
                    add, asrc = add + piece + sep, asrc + list(range(c * CHUNK, c * CHUNK + len(piece))) + [lcp] * len(sep)
                new, nsrc = new[:ins] + add + new[ins:], nsrc[:ins] + asrc + nsrc[ins:]
            out, src = out + new, src + nsrc
            _remember(arr, out, src)
            adapted_request.input_ids, adapted_request.text = out, None
            if adapted_request.priority is None:
                adapted_request.priority = FOLLOWUP_PRIO
            logger.info("specprefill: %d -> %d token (noi luot truoc, trung %d, goi lai %d chunk), %.2fs", len(ids), len(out), lcp, len(got), time.time() - t0)
            return
    keep = float(kw.get("specprefill_keep") or _keep_for(len(ids)))
    la = int(kw.get("specprefill_la", LA))
    t_tok = time.time() - t0
    try:
        sc = await _draft_scores(ids, la)
        t_draft = time.time() - t0 - t_tok
    except Exception as ex:  # draft loi thi di duong day du, khong lam hong request
        logger.warning("specprefill: bo qua nen (%s)", ex)
        return
    mid = ids[HEAD:len(ids) - TAIL]
    chosen = _select(sc[HEAD:len(ids) - TAIL], len(mid), keep)
    out, prev = list(ids[:HEAD]), -2
    src = list(range(HEAD))
    for c in chosen:
        p0 = HEAD + c * CHUNK
        if c != prev + 1:
            out += sep
            src += [p0] * len(sep)
        piece = mid[c * CHUNK:(c + 1) * CHUNK]
        out += piece
        src += list(range(p0, p0 + len(piece)))
        prev = c
    out += ids[len(ids) - TAIL:]
    src += list(range(len(ids) - TAIL, len(ids)))
    if STICKY:
        _remember(arr, out, src)
    # Đưa thẳng token id vào engine, khỏi decode ra text rồi tokenize lại.
    adapted_request.input_ids = out
    adapted_request.text = None
    logger.info("specprefill: rid=%s %d -> %d token (keep %.2f, la %d), %.2fs (tok %.2f, draft %.2f)",
                adapted_request.rid, len(ids), len(out), keep, la, time.time() - t0, t_tok, t_draft)
