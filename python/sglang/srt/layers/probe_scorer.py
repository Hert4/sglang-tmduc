"""Probe guard (SingProbe), scheduler side: linear probe tren residual stream, cham theo tung token trong forward.

Moi head (.npz): w [len(taps) * hidden], b, tau, taps. Pre-hook o moi layer tap cong RMSNorm_khong_trong_so(h) @ w_L
vao buffer GPU co dinh -> chay duoc trong CUDA graph. Request xin hidden states thi LogitsProcessor tra buffer nay
([token, so head]) thay cho vector hidden; phia HTTP (entrypoints/openai/probe_guard.py) cong don thanh diem chay.
"""
import numpy as np
import torch

BUF = None  # [token, so head] diem probe cua forward hien tai; None = tat


def maybe_install(model, *, spec_algorithm) -> None:
    """Cai probe guard khi co --probe-guard-heads (goi tu ModelRunner sau khi load model)."""
    from sglang.srt.model_executor.forward_batch_info import (
        get_server_return_hidden_states_mode,
    )
    from sglang.srt.runtime_context import get_serving

    heads = get_serving().probe_guard_heads
    if not heads:
        return
    assert spec_algorithm.is_none(), "probe guard khong chay cung speculative decoding"
    assert (
        get_server_return_hidden_states_mode().is_full()
    ), "probe guard can --enable-return-hidden-states"
    install(model, heads)


def install(model, paths):
    global BUF
    heads = [np.load(p) for p in paths.split(",")]
    taps = [int(x) for x in heads[0]["taps"]]
    assert all([int(x) for x in h["taps"]] == taps for h in heads), "probe heads phai chung layer tap"
    lm = model
    for name in ("language_model", "model"):
        while hasattr(lm, name) and not hasattr(lm, "layers"):
            lm = getattr(lm, name)
    w = torch.tensor(np.stack([h["w"] for h in heads], 1), dtype=torch.float32, device="cuda")
    d = w.shape[0] // len(taps)
    BUF = torch.zeros(1 << 17, len(heads), dtype=torch.float32, device="cuda")  # ponytail: chunk prefill <= 131072 token

    for k, layer in enumerate(taps):
        def pre(module, args, kwargs, wl=w[k * d:(k + 1) * d].contiguous(), dau=k == 0):
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[1]
            x = h.float()
            s = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)) @ wl
            if dau:
                BUF[: s.shape[0]].copy_(s)
            else:
                BUF[: s.shape[0]].add_(s)

        lm.layers[layer].register_forward_pre_hook(pre, with_kwargs=True)
    print("[probe_scorer] layer", taps, "hidden", d, "heads", len(heads), flush=True)
