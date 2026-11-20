"""Jev tach nhanh trong CUNG MOT luot forward (r10 / "cach duong dai"; r11 them nhanh cat giua prompt).

r6: jev.py gui prompt (luot 1), doi ve, roi gui 10 nhanh (luot 2) -> 2 luot model noi tiep.
r8: scheduler tu sinh nhanh sau khi prompt xong -> van 2 luot, va giu goc lai de stream sau
    gay stream 2 lan (sap pod).
r10: nhanh chay CUNG batch voi goc. Nhanh k chi prefill hau to cua no; phan prompt thi hang
    req_to_token cua nhanh tro vao dung slot KV cua goc dang duoc tinh trong chinh luot do.
    Moi lop attention ghi KV cua ca batch TRUOC roi moi tinh attention, nen token hau to cua
    nhanh nhin thay KV prompt cua goc ngay trong lop do (= mat na cay, khong can kernel moi).
    Goc stream nhu thuong, 1 lan, kem customized_info["jev_nhanh"].

Nhanh so huu KV [L, het) (L = do dai prompt goc); [0, L) la muon cua goc, khong bao gio giai
phong, khong vao radix, khong khoa node. Khong du cho (req slot / KV) thi khong tach: goc tra
ve khong co jev_nhanh va jev.py tu chay vong nhanh o ngoai nhu r6.

Chen vao sglang (launch_bcg.py va khi JEV_ENGINE=1):
  scheduler.handle_generate_request      -> ghi(self, recv_req)
  _get_new_batch_prefill_raw, truoc init  -> can_run_list = them(self, can_run_list, adder)
  ngay sau new_batch.prepare_for_extend() -> noi(new_batch)
  process_batch_result_prefill            -> stream_output(loc(batch.reqs), ...)
  mem_cache.common.release_kv_cache       -> tha(req, tree_cache) cho nhanh
"""

from __future__ import annotations

import copy
import logging
from array import array
from typing import Any, Dict, List

import os

import torch

logger = logging.getLogger(__name__)

KHOA = "jev_suffixes"
KQ = "jev_nhanh"

_RECV: Dict[str, Any] = {}  # rid goc -> recv_req, de nhan ban nhanh qua handle_generate_request
_CHUNK_SLACK = int(os.environ.get("JEV_CHUNK_SLACK", "0"))


def _nhanh(req) -> Any:
    """[(input_ids nhanh, L)]: [0, L) muon KV cua goc, [L, het) nhanh tu tinh. None = khong phai jev / sai dang.
    r10 "jev_suffixes": nhanh = prompt goc + hau to, L = het prompt.
    r11 "jev_cuts": nhanh = prompt goc cat o n, chi tinh lai 1 token cuoi (L = n - 1) de lay logprob ngay giua prompt."""
    cp = getattr(req.sampling_params, "custom_params", None)
    if not isinstance(cp, dict):
        return None
    base = list(req.origin_input_ids)
    cuts = cp.get("jev_cuts")
    if cuts is not None:
        if not cuts or not all(isinstance(n, int) and 1 <= n <= len(base) for n in cuts):
            return None
        return [(base[:n], n - 1) for n in cuts]
    suf = cp.get(KHOA)
    if not suf:
        return None
    return [(base + list(x), len(base)) for x in suf]


def ghi(sched, recv_req) -> None:
    cp = getattr(recv_req.sampling_params, "custom_params", None)
    if isinstance(cp, dict) and (KHOA in cp or "jev_cuts" in cp):
        # r26 (10/11): model lai mamba (Qwen3.5, is_hybrid_ssm) thi KHONG tach nhanh. Nhanh chi muon duoc KV attention
        # cua goc, khong muon duoc state mamba o cuoi prompt (dap an sai: x_label_mass 0,1-0,47), va tha() khong tra
        # slot mamba cua nhanh -> ro, check idle strict lam scheduler chet (prod misa-jev9b-api sap 2 lan vi
        # /v1/systemone). Goc tra ve khong co jev_nhanh; systemone / jev.py tu cham tung cau qua radix cache.
        if getattr(sched, "is_hybrid_ssm", False):
            return
        # ponytail: goc bi huy khi con trong hang doi thi khong bao gio duoc pop; bo ban cu nhat.
        if len(_RECV) >= 4096:
            _RECV.pop(next(iter(_RECV)))
        # r21b: khong giu tensor media cua goc (nhanh van dat mm_inputs=None); goc bi huy trong hang doi thi entry ton toi
        # khi bi day ra, giu ca anh vai MB x 4096 la ro RAM host.
        if getattr(recv_req, "mm_inputs", None) is not None:
            recv_req = copy.copy(recv_req)
            recv_req.mm_inputs = None
        _RECV[recv_req.rid] = recv_req


def _tao(sched, req, recv, nhanh) -> List[Any]:
    """Tao cac Req nhanh (chua vao hang doi). [] = khong tao duoc."""
    # port v0.5.23: Req bo prefix_indices/extend_range (prefix gio la prefix_len + hang req_to_token),
    # nen chen nhanh vao batch chua port. Tra [] -> goc khong co jev_nhanh, jev.py chay nhanh o ngoai (r6).
    # ponytail: JEV_ENGINE=1 tam thoi = duong ngoai; port that khi test duoc tren GPU.
    if not hasattr(req, "prefix_indices"):
        _ghi_mot("jev_engine: tach nhanh trong scheduler chua port sang v0.5.23, nhanh chay o ngoai")
        return []
    topk = int(req.sampling_params.custom_params.get("jev_topk", 400))
    dev = sched.req_to_token_pool.req_to_token.device
    p = req.prefix_indices.to(dev)
    con = []
    for k, (ids, L) in enumerate(nhanh):
        # [0, L) cua nhanh la cho giu cho; noi() chep slot that cua goc de len sau khi cap phat.
        tien_to = torch.cat([p[:L], torch.zeros(max(0, L - len(p)), dtype=p.dtype, device=dev)])
        r = copy.copy(recv)
        r.rid = "%s-jevc%d" % (req.rid, k)
        # giu dung kieu cua sglang (array("q")): Req noi origin_input_ids + output_ids (array)
        r.input_ids = array(recv.input_ids.typecode, ids) if isinstance(recv.input_ids, array) else list(ids)
        r.input_text = None
        r.mm_inputs = None  # r19: ids da mo rong + dem anh tu goc; nhanh khong chay lai vision, khong pad lai
        sp = copy.copy(recv.sampling_params)
        sp.max_new_tokens = 1
        sp.custom_params = None
        r.sampling_params = sp
        r.return_logprob = True
        r.top_logprobs_num = topk
        r.token_ids_logprob = None
        r.logprob_start_len = -1
        r.stream = False
        n0 = len(sched.waiting_queue)
        sched.handle_generate_request(r)
        moi = sched.waiting_queue[n0:]
        del sched.waiting_queue[n0:]
        if len(moi) != 1 or moi[0].rid != r.rid or moi[0].finished():
            logger.warning("jev_engine: khong tao duoc nhanh %s, goc tra ve khong tach", r.rid)
            return []
        c = moi[0]
        c._refresh_fill_ids()
        c.prefix_indices = tien_to
        c.set_extend_range(L, len(c.full_untruncated_fill_ids))
        c.kv.cache_protected_len = L  # [0, L) khong phai cua nhanh: SWA evict khong duoc dung vao
        c.kv.swa_evict_floor = L
        c._jev_L = L
        c._jev_cha = req
        c._jev_k = k
        con.append(c)
    return con


def them(sched, can_run_list: List[Any], adder) -> List[Any]:
    """Chen nhanh ngay sau moi goc jev trong batch prefill sap chay."""
    # r21b: nhanh bi retract (tha gan _jev_bo) bi scheduler xep lai thanh request thuong; prefill lai voi token dem media
    # (>= vocab) ma khong co mm_inputs -> embed_tokens loi CUDA, scheduler chet. Bo han, goc nhan None cho nhanh do va
    # jev.py tu chay nhanh o ngoai. Loc TRUOC early-return: luc nay _RECV co the da rong.
    if any(getattr(r, "_jev_bo", False) for r in can_run_list):
        can_run_list = [r for r in can_run_list if not getattr(r, "_jev_bo", False)]
    if not _RECV:
        return can_run_list
    out: List[Any] = []
    them_tok = 0  # khong gan noi: Cython 3.3.0 de them_req = NULL -> segfault (anh cu129-20260927)
    them_req = 0
    for req in can_run_list:
        out.append(req)
        if req.rid not in _RECV:
            continue
        L = len(req.origin_input_ids)
        if req is sched.chunked_req or req.extend_end != L:
            continue  # prompt chua nap xong trong luot nay: doi chunk cuoi
        recv = _RECV.pop(req.rid)
        nhanh = _nhanh(req)
        if (
            not nhanh
            # r11 cat giua prompt: phan prompt lay tu radix cache co the da mat KV sliding-window o vi tri
            # cu (chi cua so cuoi duoc giu). Cache da vuot qua cho cat som nhat thi khong tach, ve duong ngoai.
            # Xay ra khi CUNG hoi thoai gui lai (chuoi r11 da vao radix): request do di 2 luot, van dung; jev.py
            # r12 nho ket qua nen lan gui lai thuong khong toi day. r13 (jev_engine_r13.py) thu chi dua [0, cho cat)
            # vao radix de tranh truong hop nay: dung, nhung qua tai thi nhanh duong ngoai phai tinh lai ca chuoi
            # (128 dong thoi: 50 vs 80 req/s) nen khong dung.
            # KHONG dat skip_radix_cache_insert cho request nao: bi chia chunk thi sglang mat KV chunk truoc (ro KV,
            # server dung). Day moi la nguyen nhan sap 24/09 (r11 dat co nay cho nhanh duong ngoai).
            or req.prefix_len > min(L for _, L in nhanh)
            or req.output_ids
            # r19: goc co anh van tach: nhanh chi tinh hau to (token van ban), phan prompt gom token anh muon KV cua goc
            # r20: tru model M-RoPE (Qwen-VL...): vi tri nhanh khong phai len(goc)+j -> khong tach, jev.py ve duong thuong
            or getattr(req.multimodal_inputs, "mrope_positions", None) is not None
            or req.input_embeds is not None
            or req.finished()
            or getattr(req, "grammar", None) is not None  # nhanh se vao grammar queue chu khong vao waiting_queue
            or getattr(recv, "session_params", None) is not None
        ):
            continue
        # ponytail: moi nhanh giu 1 req slot + (hau to + 1 token decode du cua overlap + 1 trang).
        can = sum(len(ids) - L + 2 + getattr(sched, "page_size", 1) for ids, L in nhanh)
        rem = adder.rem_total_tokens
        if adder.is_hybrid_swa:
            rem = min(rem, adder.rem_swa_tokens)
        if adder.rem_chunk_tokens is not None:  # khong vuot chunked_prefill_size (graph prefill / buffer)
            # JEV_CHUNK_SLACK: nhanh duoc vuot chunk toi da chung nay token (batch vuot co graph thi chay eager,
            # model_runner.can_run_graph). Mac dinh 0 = nhu cu. KV that van chan boi rem_total_tokens o tren.
            rem = min(rem, adder.rem_chunk_tokens + _CHUNK_SLACK)
        if (
            sched.req_to_token_pool.available_size() < len(can_run_list) + them_req + len(nhanh)
            or rem < them_tok + can
        ):
            continue
        con = _tao(sched, req, recv, nhanh)
        if con:
            req._jev_kq = [None] * len(con)
            out += con
            them_tok += can
            them_req += len(con)
    return out


class _L(list):
    def tolist(self):
        return list(self)


def _mo_mis() -> None:
    """r15: muon duong multi-item scoring (MIS) cua logits processor de chi tinh logprob o cac cho cat ("jev_doc")
    thay vi ~140 vi tri (chi phi ~0,05 ms/vi tri, do 25/09). Chi muon PHAN LOGPROB: attention khong doi vi mask MIS
    chi FlashInfer dung khi server bat enable_mis. Monkeypatch 1 lan luc import, trong tien trinh scheduler."""
    from sglang.srt.managers.scheduler_components import logprob_result_processor as lrp
    from sglang.srt.model_executor import forward_batch_info as fbi
    P = lrp.SchedulerLogprobResultProcessor
    if getattr(P, "_jev_mis_va", False):
        return
    goc_pos = P._scoring_positions
    # chi khi init_new DA bat MIS cho batch do (_jev_mis_ok); gan co ma batch khong di MIS -> lech so phan tu, assert chet
    # port v0.5.23: _is_multi_item_scoring -> _scoring_positions (tra chi so cho cat hoac None)
    def _scoring_positions(self, req):
        if (
            getattr(req, "_jev_mis_ok", False)
            and req.is_prefill_only
            and req.token_indices_to_pool is None
            and req.multi_item_delimiter_indices is not None
        ):
            return req.multi_item_delimiter_indices
        return goc_pos(self, req)
    P._scoring_positions = _scoring_positions
    goc_init = fbi.ForwardBatch.init_new.__func__

    def init_new(cls, batch, *a, **k):
        fb = goc_init(cls, batch, *a, **k)
        # chi batch prefill. Overlap scheduler dua req jev (da xong prefill, chua xu ly ket qua) vao batch DECODE ke tiep
        # cung req khac; neu go co o day thi ket qua prefill MIS dang cho bi doc nhu duong thuong -> assert chet (do 25/09)
        if not fb.forward_mode.is_extend():
            return fb
        rs = getattr(batch, "reqs", None) or []
        if any(getattr(r, "_jev_mis", False) for r in rs):
            # MIS chi chay khi CA batch la jev_doc chi-prefill; lan request thuong -> tra ve duong logprob thuong
            if fb.multi_item_delimiter_indices is None and all(getattr(r, "_jev_mis", False) for r in rs) and fb.is_prefill_only:
                fb.multi_item_delimiter_indices = [torch.tensor(r.multi_item_delimiter_indices, dtype=torch.int64) for r in rs]
                for r in rs:
                    r._jev_mis_ok = True
                _ghi_mot("jev MIS bat: %d req, chi so %s" % (len(rs), rs[0].multi_item_delimiter_indices))
            else:
                _ghi_mot("jev MIS KHONG bat: %d req, prefill_only=%s, co san=%s" % (len(rs), fb.is_prefill_only, fb.multi_item_delimiter_indices is not None))
                for r in rs:
                    r._jev_mis = r._jev_mis_ok = False
                    r.multi_item_delimiter_indices = None
        return fb
    fbi.ForwardBatch.init_new = classmethod(init_new)

    # Loi san cua sglang ma r15 lam lo ra: batch co request chi-prefill (max_new_tokens 0) thi logprob "chep CPU muon";
    # req co token_ids_logprob cho tensor, req thuong cho [] -> move_logprobs_to_cpu goi [].tolist() -> scheduler chet
    # (tron tai jev + chat thuong, 25/09). Doi phan tu list thanh _L (list co tolist) truoc khi ham goc chay.
    from sglang.srt.managers.scheduler_components import batch_result_processor as brp
    goc_move = brp.SchedulerBatchResultProcessor.move_logprobs_to_cpu

    def move_logprobs_to_cpu(self, *, batch, logits_output):
        for k in ("next_token_token_ids_logprobs_val", "next_token_top_logprobs_val", "next_token_top_logprobs_idx"):
            v = getattr(logits_output, k, None)
            if v and any(isinstance(x, list) for x in v):
                setattr(logits_output, k, [_L(x) if isinstance(x, list) else x for x in v])
        return goc_move(self, batch=batch, logits_output=logits_output)
    brp.SchedulerBatchResultProcessor.move_logprobs_to_cpu = move_logprobs_to_cpu
    # Cung loi o duong DECODE (_normalize_decode_outputs): overlap dua req jev vao batch decode cung req thuong.
    # Day cung la nghi pham vu token_ids_logprob lam sap pod 17/09.
    goc_norm = brp.SchedulerBatchResultProcessor._normalize_decode_outputs

    def _normalize_decode_outputs(self, *, batch, result, logits_output, next_token_ids):
        for k in ("next_token_token_ids_logprobs_val", "next_token_top_logprobs_val", "next_token_top_logprobs_idx"):
            v = getattr(logits_output, k, None)
            if v and any(isinstance(x, list) for x in v):
                setattr(logits_output, k, [_L(x) if isinstance(x, list) else x for x in v])
        return goc_norm(self, batch=batch, result=result, logits_output=logits_output, next_token_ids=next_token_ids)
    brp.SchedulerBatchResultProcessor._normalize_decode_outputs = _normalize_decode_outputs
    P._jev_mis_va = True


_DA_GHI: Dict[str, int] = {}


def _ghi_mot(msg: str) -> None:  # log vai lan dau moi loai thong diep, khong ngap log
    k = msg.split(":")[0]
    if _DA_GHI.get(k, 0) < 3:
        _DA_GHI[k] = _DA_GHI.get(k, 0) + 1
        logger.info(msg)


def _gan_mis(batch) -> None:
    """r15: request jev_doc chi-prefill -> chi so tuong doi so voi dau phan extend (MIS lay hidden o idx-1)."""
    for r in batch.reqs:
        cp = getattr(r.sampling_params, "custom_params", None)
        if not (isinstance(cp, dict) and "jev_doc" in cp and r.return_logprob and r.is_prefill_only):
            continue
        a, b = r.prefix_len, r.extend_end  # port v0.5.23: extend_range -> [prefix_len, extend_end)
        rel = [x - a for x in cp["jev_doc"]]
        if rel and all(1 <= x < b - a for x in rel):  # bi chia chunk ma cho cat nam ngoai chunk -> duong thuong
            r.multi_item_delimiter_indices = rel
            r._jev_mis = True
            _ghi_mot("jev gan MIS: extend [%d, %d), %d cho cat" % (a, b, len(rel)))
        else:
            _ghi_mot("jev KHONG gan MIS: extend [%d, %d), cho cat %s" % (a, b, cp["jev_doc"][:3]))


def noi(batch) -> None:
    """Sau prepare_for_extend: tro [0, L) cua moi nhanh vao slot KV cua goc (cung luot forward)."""
    if os.environ.get("JEV_MIS", "1") == "1":
        _mo_mis()
        _gan_mis(batch)
    nhom: Dict[int, List[Any]] = {}
    for c in batch.reqs:
        if getattr(c, "_jev_cha", None) is not None and getattr(c, "_jev_L", None) is not None:
            nhom.setdefault(id(c._jev_cha), []).append(c)
    for con in nhom.values():
        rt = batch.req_to_token_pool.req_to_token
        cha = con[0]._jev_cha
        Ls = [c._jev_L for c in con]
        M = max(Ls)
        hang = torch.tensor([c.kv.req_pool_idx for c in con], dtype=torch.int64, device=rt.device)
        goc = rt[cha.kv.req_pool_idx, :M]
        if min(Ls) == M:  # r10: moi nhanh cung L
            rt[hang, :M] = goc
        else:  # r11: moi nhanh cat mot cho; cot >= L cua nhanh la slot rieng cua no, giu nguyen
            L_t = torch.tensor(Ls, dtype=torch.int64, device=rt.device)
            m = torch.arange(M, device=rt.device)[None, :] < L_t[:, None]
            rt[hang, :M] = torch.where(m, goc[None, :].expand(len(con), -1), rt[hang, :M])


def tha(req, tree_cache) -> None:
    """Giai phong nhanh: chi KV cua chinh no [L, het) + req slot. Khong radix, khong unlock."""
    L = req._jev_L
    # r21b: bi retract thi scheduler xep lai nhanh vao hang doi -> danh dau de them() bo han (xem them()).
    req._jev_bo = True
    del req._jev_L
    idx = tree_cache.req_to_token_pool.req_to_token[req.kv.req_pool_idx, L : req.kv.kv_allocated_len]
    tree_cache.token_to_kv_pool_allocator.free(idx)
    tree_cache.req_to_token_pool.free(req)
    req.kv.mark_kv_released()


def _lay(c):
    lp = getattr(c, "logprob", None)
    try:
        return list(lp.output_top_logprobs_val[0]), list(lp.output_top_logprobs_idx[0])
    except (AttributeError, IndexError, TypeError):
        return None  # nhanh bi abort / retract -> jev.py chay lai nhanh do o ngoai


def loc(reqs: List[Any]) -> List[Any]:
    """Truoc stream_output: gom ket qua nhanh vao goc, bo nhanh khoi danh sach stream."""
    for c in reqs:
        cha = getattr(c, "_jev_cha", None)
        if cha is not None and c.finished():
            # overlap cho nhanh them 1 buoc decode du; danh dau da stream de buoc do khong gui no ra
            c.finished_output = True
            if getattr(c, "finished_len", None) is None:
                c.finished_len = len(c.output_ids)
            if getattr(cha, "_jev_kq", None) is not None:
                cha._jev_kq[c._jev_k] = _lay(c)
    out = []
    for r in reqs:
        if hasattr(r, "_jev_cha"):
            continue
        if r.finished():
            _RECV.pop(r.rid, None)
            if getattr(r, "_jev_kq", None) is not None:
                r.customized_info = {KQ: [r._jev_kq]}
                r._jev_kq = None
        out.append(r)
    return out
