"""Jev: parallel constrained decoding cho response_format=json_schema ma MOI field
deu dong tu vung (enum chuoi hoac boolean).

Duong cu (xgrammar): sinh JSON token-by-token, moi field ~1-2 buoc model, TUAN TU.
Duong nay: prefill prompt MOT lan, roi voi MOI field bat model doan DUNG MOT token
tai vi tri  {\\n  "field": "<tien to chung cua cac lua chon>  va chi so logprob
giua cac ung vien. K field = mot batch K request 1-token, dung chung prefix qua
radix cache. JSON ghep bang tay nen luon hop le.

Lam theo core/schema.py + core/engine_torch.py cua harshatheg/Qwen-2.5-1B-RLCD.

Do 17/09/2026 (misa-services/llmops/jev-bench, Qwen3.8-27B + Gemma4-26B, n=154):
  - accuracy TUNG field ngang xgrammar o K=1..9
  - nhanh x1.2-4.3 (qwen), x0.8-2.5 (gemma), tang theo K; K=1 co the cham hon
  - cac field KHONG nhin thay nhau: schema co field suy ra tu field khac
    mau thuan 9-21% (xgrammar 0%). Chi bat cho schema ma cac field doc lap.

Khong du dieu kien, hoac ung vien rot khoi top-k logprob -> tra None, noi goi di
duong xgrammar nhu cu. Luon argmax (khong sample) bat ke temperature.

r5 (23/09): lua chon TRUNG token dau. Ban r4 chi so token dau, nen enum
[hang_moi, hang_cu, khac] thi hai cai dau cung la token "hang", diem bang nhau, cai
dung truoc trong schema LUON thang bat ke noi dung (do tren qwen36: sai 2/4 ca, xgrammar
dung 4/4). Meo "viet san phan chung" chi cuu duoc khi CA enum chung dau, co them "khac"
la hong. Gio moi lua chon giu ca day token; token thang ma con >=2 lua chon dung chung
thi noi token do vao suffix va chay them mot vong cho rieng truong do, lap toi khi con
mot. Truong khong trung van xong o vong 1, cac vong them chay chung batch.

r6 (23/09): chan dau vao cho luot nhanh. Moi jev no thanh 10+ Req; tai cao scheduler
xep hang tram Req, base bi day khoi cache truoc khi nhanh kip dung -> tinh lai, rps tut
duoi dinh (4B 0.25 GPU: 34 -> 23). JEV_MAX_INFLIGHT=N cho toi da N jev o luot nhanh cung
luc, con lai cho o day. Mac dinh 0 = khong gioi han (y het r5).

r7 (23/09): bo vong nap prompt khi phan moi ngan. Vong 0 chi de nap base vao cache cho
10 nhanh dung chung, ton nguyen mot luot model (~20ms tren gemma filter). Phan system
prompt da nam san trong cache thi cho moi nhanh tu tinh phan moi con re hon cho them 1
luot. Scheduler khong hoan nhanh nao (in-batch check chi bat khi prefix cache <= 32 tok).
Uoc phan moi = do dai base tru doan chung voi base cua jev truoc (system prompt giong
nhau giua cac request). JEV_ONEPASS_MAX_NEW = nguong token moi; 0 = tat, y het r6.

r8 (24/09): tach nhanh NGAY TRONG scheduler (managers/jev_engine.py). JEV_ENGINE=1 thi gui MOT
request kem custom_params["jev_suffixes"]; scheduler chay xong prompt thi tu sinh 10 nhanh len
DAU hang doi, gom top-logprob tra ve qua meta_info["jev_nhanh"]. Khong phai quay ve tokenizer
manager roi xep cuoi hang nhu r6. Vong them (enum trung token dau) van chay o ngoai. Mac dinh tat.

r9 (24/09): enum trung dau ton 1 vong cho MOI token chung (ho_tro_rag / ho_tro_nguoi chung
"ho","_","tro","_" -> 5 vong). Token ma moi lua chon con song deu giong nhau thi noi thang vao
hau to, khong hoi model. Ket qua y het r5 (chi bo cac vong chac chan), so vong tb 4.43 -> ~2.
Da thu meo jevfire "nhan 1 token" (A/B/C thay gia tri): gemma sai hon han (66% -> 49%), bo.

r11 (24/09): schema TOAN boolean -> mot chuoi '"f1": false,\n  "f2": false, ...' (dien san false cho field truoc),
scheduler cat nhanh ngay sau moi '"fk":' (custom_params jev_cuts, 1 token/nhanh) -> van 1 luot, it token hon r10
(filter gateway 154 vs 334). Quyet dinh p(true) >= JEV_BOOL_TAU (0.01). Tren Aegis + OpenAI Moderation ngang hoac
hon xgrammar; r10 (dong goi y) gan co bua. Schema co enum giu duong r10. Tat: JEV_SPINE=0.

r12 (24/09): nho ket qua theo bam prompt + schema (JEV_KQ_CACHE), gui lai y het thi tra ngay khong goi model.
    Nhanh duong ngoai KHONG gui co jev_khong_cache nua: jev_engine r11 doi co do thanh skip_radix_cache_insert, request
    bi chia chunk ma co co do thi sglang mat KV chunk truoc (ro KV, server dung o tai cao). Day la nguyen nhan sap 24/09.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import math
import os
import re
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from sglang.srt.managers.io_struct import GenerateReqInput

logger = logging.getLogger(__name__)

# ponytail: top-k thay vi token_ids_logprob. token_ids_logprob la duong "cat
# logit" dung nghia, nhung tren build nay tra HTTP 500 va pod restart ngay sau
# (17/09). Nang cap khi da xac minh no khong sap scheduler.
#
# 20 QUA IT. Do 18/09 tren Qwen3.5-4B, 9 field x 8 prompt: khong co goi y thi
# ung vien te nhat cua "an_toan" rot khoi top-400 o 7/8 luot; co goi y (xem
# compile_plan) thi 0/8 rot, hang te nhat con 243. 400 de du bien.
TOP_K = 400
MAX_FIELDS = 64
MAX_ROUNDS = 16
MAX_INFLIGHT = int(os.environ.get("JEV_MAX_INFLIGHT", "0"))
ONEPASS_MAX_NEW = int(os.environ.get("JEV_ONEPASS_MAX_NEW", "0"))
# r25: model noncausal (sgl_noncausal, SGL_NONCAUSAL=1): prefix nhin ca hau to, nen nhanh dung chung KV goc (engine) va
# chuoi r11 deu sai; moi field mot request day du (r6). Model chi sinh 1 token nen cung khong ve xgrammar duoc.
NONCAUSAL = os.environ.get("SGL_NONCAUSAL") == "1"
ENGINE = os.environ.get("JEV_ENGINE", "0") == "1" and not NONCAUSAL  # r8: tach nhanh trong scheduler (can jev_engine.py)
# r11: schema TOAN boolean -> mot chuoi '"f1": false,\n "f2": false, ...' thay cho 10 hau to co goi y; true neu
# p(true) >= TAU. Do 24/09 (llmops/jev-bench/KETQUA_CHUAN.md): goi y "phai la mot trong: true|false" lam model
# gan co bua; dien san false cho field truoc thi xep hang hon xgrammar tren Aegis + OpenAI Moderation.
# TAU 0.01 = ngang xgrammar tren ca hai bo; nen hieu chinh theo du lieu co nhan cua minh.
SPINE = os.environ.get("JEV_SPINE", "1") == "1"
# r14: khong co engine (model lai mamba nhu Qwen3.5 phai JEV_ENGINE=0) van di spine: MOT request prompt + chuoi,
# doc logprob [true, false] cua token DAU VAO tai moi cho cat (khuon sgl.select, khong tach nhanh nen khong dung
# trang thai mamba). jev_engine.loc chi giu dung cac cho cat ("jev_doc") -> khong khuan ~140 vi tri qua stream.
# Do 25/09 Qwen3.5-4B: 1,81x -> ~1,0x TTFT; Aegis F1 0,663 -> 0,731 (xgrammar 0,705) o TAU 0,15. Tat: JEV_DOC=0.
DOC = os.environ.get("JEV_DOC", "1") == "1"
TAU = float(os.environ.get("JEV_BOOL_TAU", "0.01"))
# r12: nho ket qua. Jev luon argmax (hoac nguong co dinh) nen cung prompt + schema -> cung JSON; gui lai y het
# (bam thu lai, test chay lap) thi tra luon, khong goi model. 0 = tat. Moi dong ~200 byte (khoa la bam 16 byte).
KQ_CACHE = int(os.environ.get("JEV_KQ_CACHE", "4096"))
_kq: "OrderedDict[bytes, Tuple[str, Dict[str, Any]]]" = OrderedDict()


def _khoa(base: List[int], p: Plan, song: bool, lora: Any) -> bytes:
    """Bam moi thu quyet dinh ket qua: token prompt, schema, cach cham (r11 + nguong), LoRA."""
    return hashlib.blake2b(json.dumps([base, p, getattr(p, "mo_ta", {}), getattr(p, "tieu_chi", {}), song, TAU if song else None, lora]).encode(), digest_size=16).digest()
_sem: Optional[asyncio.Semaphore] = None
_last_base: List[int] = []


def phan_moi(base: List[int]) -> int:
    """So token cua base KHONG trung dau voi base cua jev lien truoc (uoc phan chua cache).
    ponytail: chi nho 1 base, nhieu system prompt xen ke thi uoc cao -> ve 2 luot, an toan."""
    global _last_base
    prev, n = _last_base, 0
    m = min(len(prev), len(base))
    while n < m and prev[n] == base[n]:
        n += 1
    _last_base = base
    return len(base) - n


def _cua() -> Optional[asyncio.Semaphore]:
    """Semaphore cho luot nhanh, tao lan dau trong event loop cua server. 0 = tat."""
    global _sem
    if MAX_INFLIGHT <= 0:
        return None
    if _sem is None:
        _sem = asyncio.Semaphore(MAX_INFLIGHT)
    return _sem
   # vong them toi da cho mot truong co lua chon trung dau; qua thi ve xgrammar
_SAFE = re.compile(r'^[^"\\\x00-\x1f]+$')  # khong escape JSON -> cam nhay/backslash

# [(ten, loai, lua_chon)]  loai = "enum" | "bool"
Plan = List[Tuple[str, str, List[str]]]


class KeHoach(list):
    """r18: Plan + cau hoi rieng tung field, giong "questions" cua typesafe:
      mo_ta   {ten: description cua field}                        = instructions
      tieu_chi {ten: {nhan: description}} tu oneOf/anyOf [{const, description}] = criteria
    Moi field thanh MOT khoi "cau hoi" noi vao CUOI luot user, chi nam trong nhanh cua chinh field do (run/tach_luot_user):
    state (system + user) prefill mot lan, cac cau hoi khong thay nhau."""
    mo_ta: Dict[str, str] = {}
    tieu_chi: Dict[str, Dict[str, str]] = {}

    def co_cau_hoi(self) -> bool:
        return bool(self.mo_ta or self.tieu_chi)


def plan(schema: Any) -> Optional[Plan]:
    """Schema object PHANG, moi property la enum chuoi hoac boolean. Khac -> None."""
    if not isinstance(schema, dict) or schema.get("type", "object") != "object":
        return None
    props = schema.get("properties")
    if not isinstance(props, dict) or not props or len(props) > MAX_FIELDS:
        return None
    out = KeHoach()
    out.mo_ta, out.tieu_chi = {}, {}
    for name, p in props.items():
        if not isinstance(name, str) or not _SAFE.match(name) or not isinstance(p, dict):
            return None
        if isinstance(p.get("description"), str) and p["description"].strip():
            out.mo_ta[name] = p["description"].strip()
        if p.get("type") == "boolean" and "enum" not in p:
            out.append((name, "bool", ["true", "false"]))
            continue
        mot = p.get("oneOf") or p.get("anyOf")
        if isinstance(mot, list) and "enum" not in p:  # r18: [{"const": nhan, "description": tieu chi}] = enum co giai nghia
            if not mot or not all(isinstance(x, dict) and isinstance(x.get("const"), str) for x in mot):
                return None
            p = dict(p, enum=[x["const"] for x in mot])
            tc = {x["const"]: x["description"].strip() for x in mot if isinstance(x.get("description"), str) and x["description"].strip()}
            if tc:
                out.tieu_chi[name] = tc
        enum = p.get("enum")
        if (
            isinstance(enum, list)
            and 0 < len(enum) <= 255
            and all(isinstance(c, str) and _SAFE.match(c) for c in enum)
            and len(set(enum)) == len(enum)  # sau kiem tra str: enum chua dict/list thi set() no, request 500
            and p.get("type", "string") == "string"
        ):
            out.append((name, "enum", list(enum)))
            continue
        return None
    return out


def compile_plan(p: Plan, tokenizer) -> List[Tuple[List[int], Dict[str, List[int]]]]:
    """Moi field -> (suffix_ids, {lua_chon: DAY token cua phan con lai}).

    r5: giu ca day token chu khong chi token dau, de khi hai lua chon trung token
    dau thi con so tiep token thu hai (xem pick). Enum them dau nhay dong o cuoi
    de "ab" va "abc" van tach duoc: ["ab", '"'] vs ["ab", "c", '"'].

    Theo schema.py goc: enum ghep san tien to chung vao suffix (TIER_1/2/3 ->
    suffix chua TIER_, ung vien con 1/2/3, khu dung do mien phi); r22: tien to
    chung tinh theo token, khong theo ky tu. Boolean khong co dau nhay. Phan con
    lai rong (lua chon trung tien to chung) -> token '"'.
    """
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
    quote = enc('"')[0]
    out = []
    for name, kind, choices in p:
        # jev.py KHONG dua schema vao prompt, nen model khong he biet field nay
        # chi duoc nhan nhung gia tri nao -> no doan mo va ung vien rot khoi
        # top-k. Chen danh sach ngay tren dong bi ep. Do 18/09 tren Qwen3.5-4B:
        # hang te nhat cua 9 field tu {162..396, 7/8 vuot 400} ve {1..243, 0/8
        # vuot}. Doan nay chi dieu kien hoa, khong bao gio ra client.
        hint = "  // %s phai la mot trong: %s\n" % (name, "|".join(choices))

        if kind == "bool":
            # KHONG ket thuc bang dau cach tran: sau '"x": ' Qwen3.5 doan chu so
            # (top-20 khong co 'true'). Trong JSON that BPE gop ' true' lam MOT
            # token, nen suffix dung o ':' va ung vien mang dau cach dan dau.
            # Do 18/09 tren 3 pod: moi schema co boolean deu rot ve xgrammar.
            suffix_ids = enc(hint + '  "%s":' % name)
            cands = {c: enc(" " + c) for c in choices}
        else:
            # r22: cat tien to chung theo TOKEN cua chuoi da ma hoa tron, khong theo ky tu. Cat theo ky tu lam vo tu
            # giua token: Tuyen dung co "recrutment_skill_view_cv" (go sai) -> tien to "recru", Gemma4 bi ep
            # 'rec'+'ru' roi cham 'it'+'ment' thay vi 'ruitment' tu nhien -> 46% (tat jev 98,7%). Do 06/10.
            dau = hint + '  "%s": "' % name
            full = {c: enc(dau + c) for c in choices}
            n = min(len(s) for s in full.values())
            k = 0
            while k < n and len({s[k] for s in full.values()}) == 1:
                k += 1
            suffix_ids = next(iter(full.values()))[:k]
            cands = {c: s[k:] + [quote] for c, s in full.items()}
        out.append((suffix_ids, cands))
    return out


def chung(alive: List[str], seqs: Dict[str, List[int]], depth: int) -> List[int]:
    """r9: doan token chung cua moi lua chon con song, tinh tu vi tri depth. Khong bao gio nuot
    het mot lua chon: dau nhay dong o cuoi (compile_plan) lam "ab" va "abc" tach nhau."""
    out = []
    while all(depth + len(out) < len(seqs[c]) for c in alive):
        t = {seqs[c][depth + len(out)] for c in alive}
        if len(t) != 1:
            break
        out.append(t.pop())
    return out


def xuong_song(p: Plan, tokenizer) -> Tuple[List[int], List[int]]:
    """r11: '  "f1": false,\n  "f2": false,\n ...  "fK":' ghep tung manh (moi manh encode rieng de biet
    chinh xac cho cat). cuts[k] = do dai toi het '"fk":' = cho doc logprob cua field k."""
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
    sai, phay = enc(" false"), enc(",\n")
    ids: List[int] = []
    cuts: List[int] = []
    for name, _, _ in p:
        ids += enc('  "%s":' % name)
        cuts.append(len(ids))
        ids += sai + phay
    return ids[: cuts[-1]], cuts


def doc_ra(mi: Dict[str, Any], cuts: List[int], tf: List[int]) -> Optional[List[Dict[str, Any]]]:
    """[lp true, lp false] tai moi cho cat -> dang ket qua vong nhanh. Doc thang input/output_token_ids_logprobs:
    MIS (r15) tra dung cac cho cat; duong thuong phan tu j = token o vi tri len(base)+j. ("jev_doc" o meta_info la
    hook r14 da bo: khong nhanh hon, lai lam mat logprob khi max_new_tokens 0.)"""
    v = (mi.get("jev_doc") or [None])[0]
    if v is None:
        vao = list(mi.get("input_token_ids_logprobs") or [])
        L = vao + list(mi.get("output_token_ids_logprobs") or [])
        if len(vao) == len(cuts):  # r15 MIS: scheduler chi tinh dung cac cho cat
            hang = vao
        elif len(vao) == cuts[-1] + 1:  # r15 duong thuong (batch tron): input da du, bo token sinh du (max_new_tokens 0 van sinh 1)
            hang = [vao[c] for c in cuts]
        elif len(L) == cuts[-1] + 1:  # r14 max_new_tokens 1: cho cat cuoi nam o token sinh ra
            hang = [L[c] for c in cuts]
        else:
            return None
        try:
            v = [[{x[1]: x[0] for x in h}[t] for t in tf] for h in hang]
        except (KeyError, TypeError, IndexError):
            return None
    if len(v) != len(cuts):
        return None
    return [{"meta_info": {"output_top_logprobs": [[(a, tf[0]), (b, tf[1])]]}} for a, b in v]


def chon_bool_p(seen: Dict[int, float], t: int, f: int) -> float:
    """p(true) giua 2 ung vien; ung vien rot khoi top-k coi nhu -1e4."""
    a, b = seen.get(t, -1e4), seen.get(f, -1e4)
    return 1.0 / (1.0 + math.exp(min(60.0, b - a)))


def chon_bool(seen: Dict[int, float], t: int, f: int) -> Optional[bool]:
    """r11: true neu p(true) >= TAU, p tinh giua 2 ung vien. Ca hai rot khoi top-k -> None (ve xgrammar)."""
    a, b = seen.get(t), seen.get(f)
    if a is None and b is None:
        return None
    a = -1e4 if a is None else a
    b = -1e4 if b is None else b
    return 1.0 / (1.0 + math.exp(min(60.0, b - a))) >= TAU


def pick(alive: List[str], seqs: Dict[str, List[int]], depth: int, seen: Dict[int, float]):
    """Mot vong chon cho mot truong. Tra (token_thang, lua_chon_con_song).

    So logprob cua token thu `depth` cua moi lua chon con song, lay token cao nhat
    (hoa -> lua chon dung truoc trong schema, nhu r4). Con song = moi lua chon ma
    token thu `depth` chinh la token thang. Con 1 la xong; con >=2 thi phai noi
    token thang vao suffix va chay them vong. Khong lua chon nao trong top-k -> (None, []).
    """
    best = None
    for c in alive:
        s = seqs[c]
        if depth < len(s):
            lp = seen.get(s[depth])
            if lp is not None and (best is None or lp > best[0]):
                best = (lp, s[depth])
    if best is None:
        return None, []
    tok = best[1]
    return tok, [c for c in alive if depth < len(seqs[c]) and seqs[c][depth] == tok]


def _mm(adapted) -> Optional[Dict[str, Any]]:
    """r20: media di kem goc (tokenizer manager mo rong token). None = chi co chu."""
    d = {k: getattr(adapted, k, None) for k in ("image_data", "video_data", "audio_data")}
    d = {k: v for k, v in d.items() if v}
    if not d:
        return None
    d["modalities"] = getattr(adapted, "modalities", None)
    return d


def _che_do_tool(request) -> Optional[str]:
    """"" = khong co tools / tool_choice none (jev binh thuong); "auto" = phai xem token dau; None = bat buoc goi tool."""
    if request is None or not getattr(request, "tools", None):
        return ""
    tc = getattr(request, "tool_choice", None)
    if tc == "none":
        return ""
    if tc in (None, "auto"):
        return "auto"
    return None


_TOOL_ID: Dict[Any, Optional[int]] = {}


def _ma_tool(serving, tok) -> Optional[int]:
    """Token dau cua chuoi mo tool call (bot_token / tool_call_start_token) theo --tool-call-parser. None = khong biet."""
    ten = getattr(serving, "tool_call_parser", None)
    if ten not in _TOOL_ID:
        v = None
        try:
            from sglang.srt.function_call.function_call_parser import FunctionCallParser

            det = FunctionCallParser.ToolCallParserEnum[ten]()
            mo = getattr(det, "bot_token", "") or getattr(det, "tool_call_start_token", "")
            ids = tok.encode(mo, add_special_tokens=False) if mo else []
            v = ids[0] if ids else None
        except Exception as e:  # parser la / khong co: khong doan, de request di duong thuong
            logger.info("jev: khong lay duoc token mo tool call cua %r: %r", ten, e)
        _TOOL_ID[ten] = v
    return _TOOL_ID[ten]


def eligible(serving, adapted: GenerateReqInput, request) -> Optional[Plan]:
    """None = di duong xgrammar. Chi nhan text-only, non-stream, khong tool, n=1."""
    # r4 (18/09): chen goi y enum truoc field + TOP_K 20->400.
    # r3: --enable-jev chi la MAC DINH; body "jev": true/false ghi de ca hai chieu.
    # (r2: co server la cong cung, body chi tat duoc.) Gateway OpenAIProvider forward
    # body tho nen field "jev" di qua duoc.
    if TOK_DOAN:
        try:
            cai_tok(serving)
        except Exception as e:  # khong bao gio lam hong request vi toi uu tokenize
            logger.warning("jev: khong cai duoc tokenize theo doan: %r", e)
            globals()["TOK_DOAN"] = False
    want = getattr(request, "jev", None)
    if want is None:
        want = bool(getattr(serving.tokenizer_manager.server_args, "enable_jev", False))
    if not want:
        return None
    rf = request.response_format
    if rf is None or getattr(rf, "type", None) != "json_schema":
        return None
    js = getattr(rf, "json_schema", None)
    schema = getattr(js, "schema_", None) if js is not None else getattr(rf, "schema_", None)
    if not schema:
        return None
    # r20: stream / logprobs / n>1 deu nhan (dong goi lai o thanh_stream / _tra). tools: tool_choice none -> jev thuong,
    # auto -> run() xem token dau cau tra loi, la token mo tool call thi tra None de model goi tool; required / ten ham
    # -> bat buoc goi tool nen khong phai viec cua jev.
    if request.tools and _che_do_tool(request) is None:
        return None
    if getattr(request, "_web_tools", None) is not None:  # upstream web-search loop owns these
        return None
    # r21: anh/video/audio nhan cho MOI model (khuon upstream /v1/decisions: moi cau hoi = prompt + media, radix cache dung
    # chung prefix). Engine tach duoc nhanh (model position 1D) thi 1 luot; khong thi vong nhanh o ngoai gui lai text + media.
    # Model text-only: prompt da tokenize (input_ids). Model multimodal (Qwen3.5/3.8,
    # Gemma4 deu la ...ForConditionalGeneration): serving_chat de prompt dang TEXT
    # cho MM processor, input_ids=None -> phai nhan ca hai, khong thi khong bao gio vao.
    ids = adapted.input_ids
    has_ids = isinstance(ids, list) and ids and isinstance(ids[0], int)
    has_text = isinstance(adapted.text, str) and adapted.text
    if not (has_ids or has_text):
        return None
    if serving.tokenizer_manager.tokenizer is None:
        return None
    return plan(schema)


# r16: tokenize ~1.900 token mat ~4,7 ms (do 25/09), bang dung khoang r15 con thua TTFT. Tokenizer HF tach added/special
# token RA TRUOC roi ma hoa tung doan doc lap -> ma hoa theo doan, nho doan (system prompt bo loc giong het moi request).
# Tu kiem: JEV_TOK_KIEM request dau so voi encode day du, lech 1 lan la tat vinh vien. Tat han: JEV_TOK_DOAN=0.
TOK_DOAN = os.environ.get("JEV_TOK_DOAN", "1") == "1"
_TD: Dict[str, Any] = {"tach": None, "nho": OrderedDict(), "kiem": int(os.environ.get("JEV_TOK_KIEM", "32"))}


def ma_hoa(text: str, tok, enc=None, k=None) -> List[int]:
    """enc: encode GOC (khi tokenizer.encode da bi boc); k: kwargs cua loi goi goc, dung cho tu kiem."""
    global TOK_DOAN
    enc = enc or tok.encode
    k = {"add_special_tokens": False} if k is None else k
    if _TD["tach"] is None:
        them = dict(getattr(tok, "added_tokens_encoder", {}) or {})
        _TD["them"] = them
        _TD["tach"] = re.compile("(" + "|".join(map(re.escape, sorted(them, key=len, reverse=True))) + ")") if them else None
        if _TD["tach"] is None:
            TOK_DOAN = False
            return enc(text, **k)
    them, nho, out = _TD["them"], _TD["nho"], []
    for doan in _TD["tach"].split(text):
        if not doan:
            continue
        if doan in them:
            out.append(them[doan])
        elif doan in nho:
            nho.move_to_end(doan)
            out += nho[doan]
        else:
            v = enc(doan, add_special_tokens=False)
            if len(doan) > 200:  # ponytail: chi nho doan dai (system prompt); LRU 64 doan
                nho[doan] = v
                if len(nho) > 64:
                    nho.popitem(last=False)
            out += v
    if _TD["kiem"] > 0:
        _TD["kiem"] -= 1
        du = enc(text, **k)
        if du != out:
            TOK_DOAN = False
            logger.warning("jev: ma hoa theo doan LECH encode day du (%d vs %d token), tat JEV_TOK_DOAN", len(out), len(du))
            return du
    return out


_DOAN_CTX: "contextvars.ContextVar[bool]" = contextvars.ContextVar("jev_doan", default=False)


def cai_tok(serving) -> None:
    """r16: serving_chat tokenize prompt (render roi tokenizer.encode) TRUOC khi goi jev, nen phai boc o do. Chi request
    co response_format json_schema moi ma hoa theo doan (contextvar, tach theo task async); con lai goi encode goc.
    Cai o request jev dau tien (serving_chat import jev truoc khi dinh nghia lop nen khong cai luc import)."""
    cls = type(serving)
    if getattr(cls, "_jev_tok_va", False) or not hasattr(cls, "_apply_jinja_template"):
        return
    tok = serving.tokenizer_manager.tokenizer
    goc_enc = tok.encode

    def encode(text, *a, **k):
        if _DOAN_CTX.get() and TOK_DOAN and isinstance(text, str) and not a:
            return ma_hoa(text, tok, goc_enc, k)
        return goc_enc(text, *a, **k)
    tok.encode = encode
    goc_ap = cls._apply_jinja_template

    def apply(self, request, *a, **k):
        rf = getattr(request, "response_format", None)
        dau = _DOAN_CTX.set(getattr(rf, "type", None) == "json_schema")
        try:
            return goc_ap(self, request, *a, **k)
        finally:
            _DOAN_CTX.reset(dau)
    cls._apply_jinja_template = apply
    cls._jev_tok_va = True


def base_ids(adapted: GenerateReqInput, tok) -> List[int]:
    """Prompt da qua chat template -> token. Text da chua san <bos>/<think> cua
    template nen encode KHONG them special token (tranh double BOS voi gemma)."""
    ids = adapted.input_ids
    if isinstance(ids, list) and ids and isinstance(ids[0], int):
        return list(ids)
    if TOK_DOAN:
        return ma_hoa(adapted.text, tok)
    return tok.encode(adapted.text, add_special_tokens=False)


_BD: "OrderedDict[str, Any]" = OrderedDict()


def cau_hoi(p: Plan, k: int) -> str:
    """r18: khoi cau hoi cua field k, noi vao cuoi luot user trong nhanh k (instructions + criteria nhu typesafe)."""
    name, kind, choices = p[k]
    tc = getattr(p, "tieu_chi", {}).get(name, {})
    dong = ["", "", "### Câu hỏi `%s`" % name]
    mo = getattr(p, "mo_ta", {}).get(name)
    if mo:
        dong.append(mo)
    if kind == "bool":
        dong.append("Trả lời true hoặc false.")
    else:
        dong.append("Chọn đúng một nhãn:")
        dong += ["- %s: %s" % (c, tc[c]) if c in tc else "- %s" % c for c in choices]
    dong.append('Chỉ trả lời JSON {"%s": ...}.' % name)
    return "\n".join(dong)


def tach_luot_user(request, adapted: GenerateReqInput, tok, media=()) -> Optional[Tuple[List[int], List[int], str]]:
    """r18: prompt da render -> (P, T): P = toi het noi dung luot user cuoi (state chung), T = phan template con lai
    (ket thuc luot + mo dau assistant). Nhanh k = P + cau_hoi_k + T + '{' ... Khong tach duoc -> None (ve xgrammar)."""
    msgs = getattr(request, "messages", None) or []
    if not msgs:
        return None
    last = msgs[-1]
    get = (lambda m, k: m.get(k)) if isinstance(last, dict) else getattr
    if get(last, "role") != "user":
        return None
    c = get(last, "content")
    if isinstance(c, list):
        c = "".join((x.get("text") if isinstance(x, dict) else getattr(x, "text", None)) or "" for x in c)
    duoi = (c or "").strip()[-200:]
    r = adapted.text if isinstance(adapted.text, str) and adapted.text else tok.decode(adapted.input_ids)
    i = r.rfind(duoi) if duoi else -1
    if i < 0:
        return None
    cat = i + len(duoi)
    # r21b: content [text, image_url] -> placeholder media nam SAU doan text cuoi; cat o text thi goc mat anh (processor bo
    # im lang) -> doi diem cat qua placeholder media cuoi cung de goc giu du media.
    for m in media:
        j = r.rfind(m)
        if j >= cat:
            cat = j + len(m)
    enc = (lambda x: ma_hoa(x, tok)) if TOK_DOAN else (lambda x: tok.encode(x, add_special_tokens=False))
    return enc(r[:cat]), enc(r[cat:]), r[:cat]


def bien_dich(p: Plan, tok) -> Tuple[Any, List[int], List[int], Optional[List[List[int]]]]:
    """r15: compile_plan + xuong_song goi ~40 lan tokenizer.encode moi request (vai ms); schema lap lai -> nho theo schema.
    ponytail: LRU 256 schema, chung mot tokenizer moi tien trinh."""
    k = json.dumps([p, getattr(p, "mo_ta", {}), getattr(p, "tieu_chi", {})])
    if k in _BD:
        _BD.move_to_end(k)
        return _BD[k]
    qs = [tok.encode(cau_hoi(p, k), add_special_tokens=False) for k in range(len(p))] if getattr(p, "co_cau_hoi", lambda: False)() else None
    v = (compile_plan(p, tok), *xuong_song(p, tok), qs)
    _BD[k] = v
    if len(_BD) > 256:
        _BD.popitem(last=False)
    return v


async def run(serving, adapted: GenerateReqInput, request, raw_request, p: Plan):
    """r20: loi dau vao (anh hong, modality model khong co, prompt qua dai sau khi mo rong media) -> None, de duong
    thuong tra dung 400 thay vi 500 tu hook."""
    try:
        return await _run(serving, adapted, request, raw_request, p)
    except ValueError as e:
        logger.info("jev: %r, ve duong thuong", e)
        return None


async def _run(serving, adapted: GenerateReqInput, request, raw_request, p: Plan):
    """1 prefill + K request 1-token. Tra ChatCompletionResponse, hoac None de fallback."""
    tm = serving.tokenizer_manager
    tok = tm.tokenizer
    compiled, xs_bd, cuts_bd, qs = bien_dich(p, tok)
    mo = tok.encode("{\n", add_special_tokens=False)
    n_goc = None
    # r19: anh -> goc gui TEXT + anh de tokenizer manager mo rong token anh; nhanh = hau to token noi sau prompt da mo
    # rong (jev_engine doc origin_input_ids). Text goc cat dung cho ban text-only cat, nen token y het duong text.
    anh = _mm(adapted)  # r20: anh/video/audio
    goc_text = adapted.text
    if anh is not None and not (isinstance(goc_text, str) and goc_text):
        return None
    # r20: tool_choice auto -> goc phai dung o dau cau tra loi de doc token dau (cung luot, khong ton them prefill)
    tool_auto = _che_do_tool(request) == "auto"
    ma_tool = _ma_tool(serving, tok) if tool_auto else None
    if tool_auto and ma_tool is None:
        return None
    if qs is not None:  # r18: goc = state (toi het luot user); nhanh k = cau hoi k + phan template con lai + '{'
        mmt = getattr(getattr(tm, "mm_processor", None), "mm_tokens", None)
        media = [x for x in (getattr(mmt, k, None) for k in ("image_token", "video_token", "audio_token")) if isinstance(x, str) and x] if anh is not None else []
        pt = tach_luot_user(request, adapted, tok, media)
        if pt is None:
            logger.info("jev: khong tach duoc luot user cuoi, ve xgrammar")
            return None
        base, duoi, goc_text = pt
        if tool_auto and not duoi:  # nhanh kiem token dau can it nhat 1 token hau to
            return None
        n_goc = len(base) + len(duoi) + len(mo)
        compiled = [(q + duoi + mo + suf, cands) for q, (suf, cands) in zip(qs, compiled)]
    elif anh is not None or tool_auto:  # '{\n' vao hau to: goc giu nguyen nhu request thuong (dung o dau cau tra loi)
        base = [] if anh is not None else base_ids(adapted, tok)
        compiled = [(mo + suf, cands) for suf, cands in compiled]
    else:
        base = base_ids(adapted, tok) + mo
    # r17: co description thi khong di xuong song r11 (nhanh k nam trong chuoi chua field 1..k-1 -> thay huong dan cua
    # nhau); ve duong r10: moi nhanh = base + huong dan rieng + '"fk":'
    # ponytail: anh khong di r11 (jev_cuts la vi tri tuyet doi, lech sau khi mo rong anh); can thi cho jev_cuts nhan so am.
    song = (ENGINE or DOC) and SPINE and not NONCAUSAL and all(kind == "bool" for _, kind, _ in p) and qs is None and anh is None and not tool_auto
    if song:  # r11: nhanh k = base + chuoi toi het field k; scheduler cat tu chinh request goc
        xs, cuts = xs_bd, cuts_bd
        compiled = [(xs[:c], cands) for c, (_, cands) in zip(cuts, compiled)]
    rid = adapted.rid or uuid.uuid4().hex
    khoa = _khoa(base, p, song, adapted.lora_path) if KQ_CACHE > 0 and anh is None else None
    if khoa is not None and khoa in _kq:
        _kq.move_to_end(khoa)
        text, mi = _kq[khoa]
        return _tra(serving, request, {"text": text, "output_ids": [], "meta_info": dict(mi, id=rid)})
    common = dict(
        lora_path=adapted.lora_path,
        priority=adapted.priority,
        routing_key=adapted.routing_key,
        custom_labels=adapted.custom_labels,
    )
    greedy = {"max_new_tokens": 1, "temperature": 0}

    # r6: chan tu TRUOC vong 0. Neu chi chan luot nhanh thi request dang cho van nap prompt
    # vao cache roi bi request moi hon day ra, toi luot phai tinh lai (do C=64: 29 -> 24 rps).
    sem = _cua()
    if sem is not None:
        await sem.acquire()
    try:
        # Pha 1: nap prefix chung vao radix cache TRUOC, deterministic (khong dua vao
        # heuristic in-batch prefix caching cua scheduler), va lay meta_info that.
        # r7: phan moi ngan thi bo han, cac nhanh tu tinh phan moi trong cung 1 luot.
        r0 = None
        vong1 = None  # r8: ket qua vong nhanh dau do scheduler tu chay (JEV_ENGINE=1)
        kiem = False  # r21: con phai doc token dau cau tra loi qua nhanh "duoi" o vong ngoai (tools auto + r18)
        if ENGINE:
            kiem = tool_auto and qs is not None  # r20: goc r18 dung o het luot user -> them nhanh "duoi" doc token dau
            cp = ({"jev_cuts": [len(base) + c for c in cuts]} if song else
                  {"jev_suffixes": ([duoi] if kiem else []) + [c[0] for c in compiled]})
            vao = dict(text=goc_text, **anh) if anh is not None else dict(input_ids=base + xs if song else base)
            r0 = await tm.generate_request(
                GenerateReqInput(
                    **vao,
                    sampling_params=dict(greedy, custom_params=dict(cp, jev_topk=TOP_K)),
                    rid=rid + "-jev0",
                    **common,
                ),
                raw_request,
            ).__anext__()
            if song:
                r0 = dict(r0, meta_info=dict(r0["meta_info"], prompt_tokens=len(base)))
            kq = (r0["meta_info"].get("jev_nhanh") or [None])[0]
            du = bool(kq) and len(kq) == len(compiled) + int(kiem) and all(x is not None for x in kq)
            if tool_auto and not kiem:
                dau = (r0.get("output_ids") or [None])[0]
                if dau is None or dau == ma_tool:
                    logger.info("jev: tools auto, model muon goi tool (token dau %s), ve duong thuong", dau)
                    return None
            elif kiem and du:
                v, i = kq[0]
                if not v or i[max(range(len(v)), key=v.__getitem__)] == ma_tool:
                    logger.info("jev: tools auto, model muon goi tool, ve duong thuong")
                    return None
                kq, kiem = kq[1:], False
            if du:
                vong1 = [{"meta_info": {"output_top_logprobs": [list(zip(v, i))]}} for v, i in kq]
            else:
                logger.info("jev: scheduler khong tra du nhanh (%s), chay vong nhanh o ngoai", None if not kq else len(kq))
        elif song:  # r14: khong engine -> 1 request, doc logprob token dau vao tai cho cat
            tf = [compiled[0][1]["true"][0], compiled[0][1]["false"][0]]
            # r15: max_new_tokens 0 (chi prefill) + them 1 token sau cho cat cuoi de no nam trong input -> scheduler
            # di duong MIS chi tinh logprob o cho cat (jev_engine._gan_mis)
            r0 = await tm.generate_request(
                GenerateReqInput(
                    input_ids=base + xs + [tf[1]],
                    sampling_params={"max_new_tokens": 0, "temperature": 0, "custom_params": {"jev_doc": [len(base) + c for c in cuts]}},
                    return_logprob=True,
                    logprob_start_len=len(base),
                    token_ids_logprob=tf,
                    rid=rid + "-jev0",
                    **common,
                ),
                raw_request,
            ).__anext__()
            vong1 = doc_ra(r0["meta_info"], cuts, tf)
            r0 = dict(r0, meta_info=dict(r0["meta_info"], prompt_tokens=len(base)))
            if vong1 is None:
                _mi = r0["meta_info"]
                logger.info("jev: doc logprob dau vao khong du cho cat (input %s, output %s, can %d hoac %d), chay vong nhanh o ngoai",
                            len(_mi.get("input_token_ids_logprobs") or []), len(_mi.get("output_token_ids_logprobs") or []),
                            len(cuts), cuts[-1] + 1)
        # r23: MOT field thi vong 0 chi ton them mot luot: nhanh duy nhat tu prefill prompt. Model lai (Qwen3.5/3.8 GDN)
        # con te hon: radix khong giu trang thai mamba o cuoi prompt nen nhanh tinh lai ca prompt (2836 tok, cached 0)
        # -> Qwen3.8 p50 91 ms vs 48 ms cua /v1/decisions. Do 06/10.
        elif anh is not None or tool_auto or not (len(p) == 1 or (0 < ONEPASS_MAX_NEW and phan_moi(base) <= ONEPASS_MAX_NEW)):
            vao = dict(text=goc_text, **anh) if anh is not None else dict(input_ids=base)
            r0 = await tm.generate_request(
                GenerateReqInput(**vao, sampling_params=greedy, rid=rid + "-jev0", **common),
                raw_request,
            ).__anext__()
            kiem = tool_auto and qs is not None  # r21: goc r18 dung o het luot user -> nhanh "duoi" o vong 1 doc token dau
            if tool_auto and not kiem and (r0.get("output_ids") or [None])[0] in (None, ma_tool):  # goc dung o dau cau tra loi
                logger.info("jev: tools auto, model muon goi tool, ve duong thuong")
                return None
        if anh is not None:  # prompt_tokens that = do dai sau khi mo rong media
            n_goc = r0["meta_info"]["prompt_tokens"] + (n_goc - len(base) if n_goc is not None else len(mo))

        # Pha 2: moi field mot request 1-token, cung MOT batch. Vong 1 chay het cac field;
        # vong sau chi chay field con >=2 lua chon trung token (r5), suffix noi them token
        # vua thang. Field khong trung xong ngay vong 1 nen truong hop thuong van 2 luot.
        alive = [list(choices) for _, _, choices in p]
        # r20: logprob tung lua chon (cho logprobs/top_logprobs): tong logprob token da chon cac vong truoc + token cua no
        lp_lc: List[Dict[str, float]] = [{} for _ in p]
        lp_don = [0.0 for _ in p]
        extra: List[List[int]] = [[] for _ in p]
        pending = list(range(len(p)))
        for rnd in range(1, MAX_ROUNDS + 1):
            if rnd == 1 and vong1 is not None:
                rets = vong1
            else:
                hau = ([duoi] if rnd == 1 and kiem else []) + [compiled[k][0] + extra[k] for k in pending]
                if anh is not None:  # r21: moi nhanh = text goc + hau to (giai ma) kem lai media; radix cache dung chung prefix
                    vao = _nhanh_mm(tok, goc_text, hau, anh)
                    if vao is None:
                        logger.info("jev: hau to khong giai ma/ma hoa lai duoc y het, ve duong thuong")
                        return None
                else:
                    vao = dict(input_ids=[base + h for h in hau])
                rets = await tm.generate_request(
                    GenerateReqInput(
                        **vao,
                        sampling_params=greedy,
                        return_logprob=True,
                        top_logprobs_num=TOP_K,
                        rid="%s-jev%d" % (rid, rnd),
                        **common,
                    ),
                    raw_request,
                ).__anext__()
            if not isinstance(rets, list):
                rets = [rets]
            if rnd == 1 and kiem:  # nhanh kiem token dau cau tra loi (tools auto + r18)
                top0 = (rets[0]["meta_info"].get("output_top_logprobs") or [[]])[0]
                if not top0 or max(top0, key=lambda row: row[0])[1] == ma_tool:
                    logger.info("jev: tools auto, model muon goi tool, ve duong thuong")
                    return None
                rets = rets[1:]
            if r0 is None:  # r7: khong co vong 0 thi muon meta_info cua nhanh dau
                r0 = dict(rets[0], meta_info=dict(rets[0]["meta_info"], prompt_tokens=len(base)))
            still = []
            for k, r in zip(pending, rets):
                top = (r["meta_info"].get("output_top_logprobs") or [[]])[0]
                seen = {row[1]: row[0] for row in top}
                for c in alive[k]:
                    ids_c, d = compiled[k][1][c], len(extra[k])
                    lp_lc[k][c] = lp_don[k] + (seen.get(ids_c[d], -math.inf) if d < len(ids_c) else 0.0)
                if song:
                    ch = chon_bool(seen, compiled[k][1]["true"][0], compiled[k][1]["false"][0])
                    if ch is None:
                        logger.info("jev: field %r khong co true/false trong top-%d, ve xgrammar", p[k][0], TOP_K)
                        return None
                    # r25: chuoi dien san false cho moi field truoc. Chi khi model cung viet false o moi field (argmax)
                    # thi chuoi do moi la cau tra loi that; field nao nghieng ve true thi cac field sau da doc tren tien
                    # to sai (cua mo: is_open true -> is_closed doc sau '"is_open": false' cung ra true). Ve xgrammar.
                    if chon_bool_p(seen, compiled[k][1]["true"][0], compiled[k][1]["false"][0]) >= 0.5:
                        logger.info("jev: field %r nghieng ve true, chuoi false dien san khong con dung, ve xgrammar", p[k][0])
                        return None
                    # Cung quy tac voi buoc kiem tren: cau tra loi bang dung chuoi da doc (TAU khong con dung o day).
                    alive[k] = ["false"]
                    continue
                # r24: ten rieng, KHONG dung "tok": r21-r23 de mat tokenizer -> vong 2 co anh goi _nhanh_mm(tok=int) -> 500 (prod 06/10)
                thang, alive[k] = pick(alive[k], compiled[k][1], len(extra[k]), seen)
                if thang is None:
                    logger.info("jev: field %r khong co ung vien trong top-%d o vong %d, ve xgrammar", p[k][0], TOP_K, rnd)
                    return None
                if len(alive[k]) > 1:
                    lp_don[k] += seen.get(thang, 0.0)
                    extra[k].append(thang)
                    # r9: token tiep theo ma MOI lua chon con song deu giong nhau thi noi luon, khoi hoi model
                    extra[k] += chung(alive[k], compiled[k][1], len(extra[k]))
                    still.append(k)
            pending = still
            if not pending:
                break
        else:
            logger.info("jev: qua %d vong van chua tach duoc lua chon, ve xgrammar", MAX_ROUNDS)
            return None
    finally:
        if sem is not None:
            sem.release()

    obj: Dict[str, Any] = {}
    for (name, kind, _), a in zip(p, alive):
        obj[name] = (a[0] == "true") if kind == "bool" else a[0]

    # Ghep thanh mot ket qua generate "nhu that" de dung lai _build_chat_response.
    item = dict(r0)
    item["text"] = json.dumps(obj, ensure_ascii=False)
    item["output_ids"] = []
    mi = dict(r0["meta_info"])
    if n_goc is not None:  # r18: goc chi nap state, usage bao do dai prompt that
        mi["prompt_tokens"] = n_goc
    mi["completion_tokens"] = 0
    mi["finish_reason"] = {"type": "stop"}
    for k in ("output_token_logprobs", "output_top_logprobs", "input_token_logprobs", "input_top_logprobs",
              "input_token_ids_logprobs", "output_token_ids_logprobs", "jev_doc", "jev_nhanh"):
        mi.pop(k, None)
    san = lambda x: x if math.isfinite(x) else -9999.0  # JSON khong co -inf
    mi["_jev_lp"] = [(a[0], san(lp_lc[k].get(a[0], 0.0)), sorted(((c, san(v)) for c, v in lp_lc[k].items()), key=lambda t: -t[1]))
                     for k, a in enumerate(alive)]
    item["meta_info"] = mi
    if khoa is not None:
        _kq[khoa] = (item["text"], mi)
        if len(_kq) > KQ_CACHE:
            _kq.popitem(last=False)
    return _tra(serving, request, item)


def _nhanh_mm(tok, goc_text: str, hau: List[List[int]], mm: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """r21: nhanh co media o duong ngoai = text goc + hau to giai ma, media lap lai cho tung nhanh (tokenizer manager mo rong
    token media y het goc -> radix cache khop prefix, vi tri ke ca M-RoPE do processor tinh). Hau to giai ma roi ma hoa lai
    phai ra dung token cu, khong thi None (ve duong thuong)."""
    txt = []
    for h in hau:
        t = tok.decode(h)
        if tok.encode(t, add_special_tokens=False) != list(h):
            return None
        txt.append(goc_text + t)
    n = len(hau)
    vao: Dict[str, Any] = {"text": txt}
    for k in ("image_data", "video_data", "audio_data"):
        if mm.get(k):
            vao[k] = [mm[k]] * n
    return vao


def _tra(serving, request, item):
    """r20: logprobs = moi field mot "token" (nhan da chon, theo thu tu schema), top_logprobs = cac nhan khac; n>1 =
    n choice giong nhau (jev luon argmax)."""
    mi = dict(item["meta_info"])
    lp = mi.pop("_jev_lp", None)
    if lp and getattr(request, "logprobs", False):
        k = int(getattr(request, "top_logprobs", 0) or 0)
        mi["output_token_logprobs"] = [(v, None, txt) for txt, v, _ in lp]
        mi["output_top_logprobs"] = [[(v, None, c) for c, v in top[:k]] for _, _, top in lp] if k else None
    n = max(1, int(getattr(request, "n", 1) or 1))
    return serving._build_chat_response(request, [dict(item, meta_info=mi) for _ in range(n)], int(time.time()))


def thanh_stream(request, resp):
    """r20: stream=true -> jev da co ca JSON, tra SSE chuan OpenAI: chunk role+content (+logprobs), chunk finish_reason,
    chunk usage neu stream_options.include_usage, [DONE]. Loi (khong phai ChatCompletionResponse) tra nguyen."""
    from fastapi.responses import StreamingResponse

    from sglang.srt.entrypoints.openai.protocol import (
        ChatCompletionResponse,
        ChatCompletionResponseStreamChoice,
        ChatCompletionStreamResponse,
        DeltaMessage,
    )

    if not isinstance(resp, ChatCompletionResponse):
        return resp

    def chunk(choices, usage=None):
        return "data: %s\n\n" % ChatCompletionStreamResponse(
            id=resp.id, created=resp.created, model=resp.model, choices=choices, usage=usage).model_dump_json()

    def gen():
        for c in resp.choices:
            yield chunk([ChatCompletionResponseStreamChoice(
                index=c.index, delta=DeltaMessage(role="assistant", content=c.message.content), logprobs=c.logprobs)])
            yield chunk([ChatCompletionResponseStreamChoice(index=c.index, delta=DeltaMessage(), finish_reason=c.finish_reason or "stop")])
        so = getattr(request, "stream_options", None)
        if so is not None and getattr(so, "include_usage", False):
            yield chunk([], resp.usage)
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
