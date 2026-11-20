"""Backend decode chia theo LOP cho Gemma4, giong vLLM: lop sliding-window (head 256)
chay FA3, lop full (head 512) chay Triton. Bat bang SGLANG_LAYERSPLIT_DECODE=1: ham tao
backend "triton" tra ve lop nay thay cho TritonAttnBackend thuan (xem va_layersplit.py).

Ly do (10/10): decode thuan sglang triton cham hon vLLM 15-46% khi batch lon; vLLM chay
FA4 cho 50 lop SWA va chi Triton cho 10 lop head 512. FA3 cua sglang chay duoc head 256.

Moi ham khoi tao metadata goi CA HAI backend con (moi cai giu metadata rieng cho cung
mot lo); forward chon theo lop.
"""

from __future__ import annotations

from typing import Optional

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend, SharedReadEnds


class LayerSplitBackend(AttentionBackend):
    def __init__(self, model_runner, swa_backend: AttentionBackend, full_backend: AttentionBackend):
        self.model_runner = model_runner
        self.swa_backend = swa_backend
        self.full_backend = full_backend
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.data_type = full_backend.data_type
        self.needs_cpu_seq_lens = swa_backend.needs_cpu_seq_lens or full_backend.needs_cpu_seq_lens
        self.extend_dummy_seqs_capped_by_req_pool = (
            swa_backend.extend_dummy_seqs_capped_by_req_pool
            or full_backend.extend_dummy_seqs_capped_by_req_pool
        )
        self._ctx = model_runner.model_config.context_len

    # forward_metadata / kv_index_translator la thuoc tinh lop o base -> phai tro ro.
    @property
    def forward_metadata(self):
        return self.full_backend.forward_metadata

    @forward_metadata.setter
    def forward_metadata(self, v):
        # cap (swa, full) tu init_forward_metadata_for_breakable_cuda_graph_capture; None = xoa ca hai
        if isinstance(v, tuple) and len(v) == 2:
            self.swa_backend.forward_metadata, self.full_backend.forward_metadata = v
        elif v is None:
            self.swa_backend.forward_metadata = self.full_backend.forward_metadata = None
        else:
            self.full_backend.forward_metadata = v

    @property
    def kv_index_translator(self):
        return self.full_backend.kv_index_translator

    @property
    def supports_ragged_verify_graph(self) -> bool:
        return self.swa_backend.supports_ragged_verify_graph and self.full_backend.supports_ragged_verify_graph

    @property
    def use_captured_forward_metadata_for_breakable_cuda_graph(self) -> bool:
        return self.full_backend.use_captured_forward_metadata_for_breakable_cuda_graph

    def _b(self, layer) -> AttentionBackend:
        sw = getattr(layer, "sliding_window_size", None)
        return self.swa_backend if sw is not None and 0 < sw < self._ctx else self.full_backend

    def _both(self):
        return (self.swa_backend, self.full_backend)

    # ---- metadata: ca hai ----
    def init_forward_metadata(self, forward_batch):
        for b in self._both():
            b.init_forward_metadata(forward_batch)

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        for b in self._both():
            b.init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)

    def init_forward_metadata_in_graph(self, forward_batch):
        for b in self._both():
            b.init_forward_metadata_in_graph(forward_batch)

    def draft_extend_metadata_captured_in_graph(self) -> bool:
        return all(b.draft_extend_metadata_captured_in_graph() for b in self._both())

    def shared_read_ends(self, fm):
        return SharedReadEnds.max_of([b.shared_read_ends(fm) for b in self._both()])

    def prepare_prefill_shared_read_snapshot(self, forward_batch, *, num_qo_tokens: int):
        for b in self._both():
            b.prepare_prefill_shared_read_snapshot(forward_batch, num_qo_tokens=num_qo_tokens)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        for b in self._both():
            b.init_cuda_graph_state(max_bs, max_num_tokens)

    def init_forward_metadata_for_breakable_cuda_graph_capture(self, forward_batch):
        return tuple(b.init_forward_metadata_for_breakable_cuda_graph_capture(forward_batch) for b in self._both())

    def prepare_forward_metadata_for_breakable_cuda_graph_replay(
        self, capture_metadata, forward_batch, *, static_forward_batch=None
    ):
        for b, m in zip(self._both(), capture_metadata):
            b.prepare_forward_metadata_for_breakable_cuda_graph_replay(
                m, forward_batch, static_forward_batch=static_forward_batch
            )

    def get_cuda_graph_seq_len_fill_value(self):
        v = {b.get_cuda_graph_seq_len_fill_value() for b in self._both()}
        assert len(v) == 1, f"fill value lech giua 2 backend: {v}"
        return v.pop()

    def on_after_cuda_graph_warmup(self):
        for b in self._both():
            b.on_after_cuda_graph_warmup()

    @property
    def verify_mask(self):
        return self.full_backend.verify_mask

    def update_verify_buffers_to_fill_after_draft(self, spec_info, cuda_graph_bs: Optional[int]):
        for b in self._both():
            try:
                b.update_verify_buffers_to_fill_after_draft(spec_info, cuda_graph_bs)
            except NotImplementedError:
                pass

    # ---- tinh toan: chon theo lop ----
    def forward(self, q=None, k=None, v=None, layer=None, forward_batch=None, save_kv_cache=True, **kwargs):
        return self._b(layer).forward(q, k, v, layer, forward_batch, save_kv_cache, **kwargs)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._b(layer).forward_decode(q, k, v, layer, forward_batch, save_kv_cache, **kwargs)

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._b(layer).forward_extend(q, k, v, layer, forward_batch, save_kv_cache, **kwargs)

    def get_indexer_metadata(self, layer_id, forward_batch):
        return self.full_backend.get_indexer_metadata(layer_id, forward_batch)

    def support_triton(self):
        return self.full_backend.support_triton()
