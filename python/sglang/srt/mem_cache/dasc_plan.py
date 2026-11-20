"""DASC (Decay-Aware State Compression, arXiv 2608.30386) — ke hoach chon head.

Chi tinh mot lan luc khoi dong, tu TRONG SO, khong can prompt hieu chinh:

    g   = -exp(A_log) * softplus(a + dt_bias)     (log-decay tinh, a = -0.3)
    H_s = ln(eps) / g                              (so token de suy giam toi eps)
    giu head neu H_s > W_max, con lai bo khoi checkpoint (dasc-nr: nap lai = 0)

a = -0.3 va eps = 1e-3 lay dung theo bai (Fig. 4). a am hon 0 lam suy giam cham
hon -> horizon dai hon -> co y giu NHIEU head hon, thien ve an toan.

Do tren Qwen3.8-27B (48 lop GDN x 48 head): median H_s 339 token, IQR [65, 3673];
W_max=256 bo 46% head (nen 1.85x), W_max=1024 bo 62% (2.60x).

Head duoc shard theo TP tren truc 0 (sharded_weight_loader(0) cho A_log/dt_bias),
nen rank r giu head [r*H_local, (r+1)*H_local). Ke hoach tra ve chi so head
CUC BO cua rank nay, dung thang voi bo dem [L, slot, H_local, d_v, d_k].
"""
from __future__ import annotations

import json
import logging
import math
import os
from typing import List, Optional

import torch

logger = logging.getLogger(__name__)

DASC_A = -0.3
DASC_EPS = 1e-3


def _doc_decay(model_path: str, layer_ids: List[int]):
    """Doc A_log / dt_bias cua tung lop GDN tu safetensors, khong nap model."""
    from safetensors import safe_open

    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        wmap = json.load(open(idx_path))["weight_map"]
    else:
        one = os.path.join(model_path, "model.safetensors")
        wmap = None
    ten_a = {}
    ten_b = {}
    for L in layer_ids:
        # khop ca 'model.language_model.layers.N' (Qwen3.5 VL) lan 'model.layers.N'
        for pre in ("model.language_model.layers.%d." % L, "model.layers.%d." % L):
            ka, kb = pre + "linear_attn.A_log", pre + "linear_attn.dt_bias"
            if wmap is None or (ka in wmap and kb in wmap):
                ten_a[L], ten_b[L] = ka, kb
                break
        else:
            raise KeyError("DASC: khong thay A_log/dt_bias cho lop %d trong %s" % (L, model_path))
    by_file = {}
    for L in layer_ids:
        f = wmap[ten_a[L]] if wmap else "model.safetensors"
        by_file.setdefault(f, []).append(L)
        f2 = wmap[ten_b[L]] if wmap else "model.safetensors"
        if f2 != f:
            by_file.setdefault(f2, []).append(L)
    A, B = {}, {}
    for f, Ls in by_file.items():
        with safe_open(os.path.join(model_path, f), "pt") as sf:
            keys = set(sf.keys())
            for L in Ls:
                if ten_a[L] in keys:
                    A[L] = sf.get_tensor(ten_a[L]).float()
                if ten_b[L] in keys:
                    B[L] = sf.get_tensor(ten_b[L]).float()
    return [A[L] for L in layer_ids], [B[L] for L in layer_ids]


def horizons(A_log: torch.Tensor, dt_bias: torch.Tensor, a: float = DASC_A,
             eps: float = DASC_EPS) -> torch.Tensor:
    g = -torch.exp(A_log) * torch.nn.functional.softplus(torch.tensor(a) + dt_bias)
    return math.log(eps) / g          # > 0, don vi token


def build_keep_lists(
    model_path: str,
    layer_ids: List[int],
    heads_local: int,
    tp_rank: int,
    wmax: int,
    device: str = "cpu",
) -> List[torch.Tensor]:
    """Tra ve, cho moi lop trong `layer_ids`, LongTensor chi so head cuc bo GIU LAI."""
    A, B = _doc_decay(model_path, layer_ids)
    keep = []
    tong = giu = 0
    for L, a_, b_ in zip(layer_ids, A, B):
        H = a_.numel()
        lo, hi = tp_rank * heads_local, (tp_rank + 1) * heads_local
        assert hi <= H, "DASC: rank %d can head [%d,%d) nhung lop %d chi co %d" % (tp_rank, lo, hi, L, H)
        hs = horizons(a_[lo:hi], b_[lo:hi])
        k = torch.nonzero(hs > wmax, as_tuple=False).flatten().to(torch.long)
        keep.append(k.to(device))
        tong += heads_local
        giu += k.numel()
    logger.info(
        "DASC plan: W_max=%d | rank %d | giu %d/%d head (%.1f%%) -> nen tam thoi %.2fx",
        wmax, tp_rank, giu, tong, 100.0 * giu / max(tong, 1), tong / max(giu, 1),
    )
    return keep


def tong_don_vi(keep: Optional[List[torch.Tensor]], num_layers: int, num_heads: int) -> int:
    """So don vi (head) thuc su luu: ragged neu co ke hoach, day du neu khong."""
    if keep is None:
        return num_layers * num_heads
    assert len(keep) == num_layers
    return int(sum(k.numel() for k in keep))
