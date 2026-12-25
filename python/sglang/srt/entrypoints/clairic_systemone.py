"""Clairic System One tren SGLang: thay TransformersEngine bang sglang.Engine (in-process), giu nguyen clairic_runtime.

python3 -m sglang.srt.entrypoints.clairic_systemone --model /path/clairic --port 8080 [--pool 32] [--api-key-file f] [sglang args ...]
POST /v1/systemone   body = request System One (state, images, fields, options) -> response nhu systemone()
GET  /health
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse


def _transformers_alias() -> None:
    # math.py import ten cu (transformers 5.10); ban moi doi ten. Chi dung cho TransformersEngine.install, khong anh huong ReadoutMath.
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    if not hasattr(m, "torch_causal_conv1d_update") and hasattr(m, "causal_conv1d_update"):
        m.torch_causal_conv1d_update = m.causal_conv1d_update


class SGLangEngine:
    """Cung giao dien TransformersEngine ma clairic_runtime goi: async_generate, read_typed, begin/end_request, head."""

    def __init__(self, path: Path, tokenizer: Any, sgl_kwargs: dict[str, Any]) -> None:
        import sglang as sgl
        from safetensors import safe_open
        from clairic_runtime.readout import load_head

        self.llm = sgl.Engine(model_path=str(path), enable_return_hidden_states=True,
                              skip_tokenizer_init=False, **sgl_kwargs)
        self.tokenizer = tokenizer
        self.device, self.dtype = torch.device("cuda"), torch.bfloat16
        # Head doc hidden state cuoi + ma tran lm_head (doc slot), giong native._read_typed.
        self.head = load_head(path, match_bfloat16=True).to(self.device).float().eval()
        idx = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        key = next(k for k in idx if k.endswith("lm_head.weight"))
        with safe_open(str(path / idx[key]), "pt", device="cuda") as f:
            self.output_weight = f.get_tensor(key).to(self.dtype)
        self.batch_size = self.text_batch_size = 64
        self.eos = tokenizer.convert_tokens_to_ids("<|im_end|>")

    # vision cache cua TransformersEngine; SGLang tu quan ly cache anh
    def begin_request(self) -> None:
        pass

    async def end_request(self) -> None:
        pass

    def shutdown(self) -> None:
        self.llm.shutdown()

    @staticmethod
    def _media(item: Any) -> Any:
        # clair_media_digest la khoa cache rieng cua runtime, SGLang khong biet
        if isinstance(item, list):
            return [SGLangEngine._media(x) for x in item]
        if isinstance(item, dict):
            return {k: v for k, v in item.items() if k != "clair_media_digest"}
        return item

    @staticmethod
    def _params(p: dict[str, Any]) -> dict[str, Any]:
        p = dict(p)
        if isinstance(p.get("json_schema"), (dict, list)):
            p["json_schema"] = json.dumps(p["json_schema"])
        p.setdefault("temperature", 0)
        return p

    async def async_generate(self, **kw: Any) -> Any:
        if "image_data" in kw:
            kw["image_data"] = self._media(kw["image_data"])
        sp = kw["sampling_params"]
        kw["sampling_params"] = [self._params(x) for x in sp] if isinstance(sp, list) else self._params(sp)
        out = await self.llm.async_generate(**kw)
        for r in (out if isinstance(out, list) else [out]):
            if "output_ids" not in r:
                r["output_ids"] = [t for (_, t, _) in r["meta_info"]["output_token_logprobs"]]
        return out

    async def read_typed(self, item: Any, media: Any = None) -> dict[str, dict[str, Any]]:
        from clairic_runtime import model as cm
        from clairic_runtime.math import ReadoutMath
        from clairic_runtime.readout import read_record

        r = await self.llm.async_generate(input_ids=list(item.input_ids), image_data=self._media(media),
                                          sampling_params={"max_new_tokens": 1, "temperature": 0},
                                          return_hidden_states=True,
                                          # salt rieng: khong trung prefix cache, SGLang tra hidden state cho DU prompt
                                          cache_salt="typed-" + os.urandom(8).hex())
        hs = r["meta_info"]["hidden_states"][0]          # prefill: [so token prompt, hidden]
        states = torch.as_tensor(hs, dtype=self.dtype, device=self.device)
        if states.shape[0] != len(item.input_ids):
            raise RuntimeError(f"hidden states {tuple(states.shape)} != prompt {len(item.input_ids)}")
        with ReadoutMath():
            values = read_record(self.head, states, item, self.output_weight)
        values = cm.expand_output(cm.compact_output(values).cpu(), item, bins=self.head.bins.out_features,
                                  estimate_lexical=self.head.estimate_lexical, span_trim=self.head.span_trim,
                                  number_groups=self.head.number_groups, number_pointer=self.head.number_pointer)
        return cm.decode_record(values, item, self.tokenizer)


class Pool:
    """N runtime (moi cai max_concurrency=1 nhu ban goc) dung chung 1 engine."""

    def __init__(self, path: Path, n: int, sgl_kwargs: dict[str, Any]) -> None:
        from transformers import AutoProcessor, AutoTokenizer
        from clairic_runtime import model as cm
        from clairic_runtime.backend import ClairicFlashModel, validate_eos
        from clairic_runtime.settings import RuntimeSettings

        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        validate_eos(path, tok)
        proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        proc.tokenizer = tok
        cm.configure_image_processor(proc, 1600000)
        if getattr(proc, "image_token_id", None) is None:
            proc.image_token_id = tok.convert_tokens_to_ids(proc.image_token)
        self.engine = SGLangEngine(path, tok, sgl_kwargs)
        head_cfg = json.loads((path / "clair_head_config.json").read_text())
        settings = RuntimeSettings(model_path=str(path), model_id="clairic-flash", max_concurrency=1, version="1")
        self.free: asyncio.Queue = asyncio.Queue()
        for _ in range(n):
            self.free.put_nowait(ClairicFlashModel(self.engine, tok, proc, settings, head_cfg))

    async def predict(self, body: dict[str, Any], public: str) -> dict[str, Any]:
        sys.path.insert(0, str(Path(__file__).parent))
        from clairic_model import _request
        from clairic_runtime.api import serialize_response

        req = _request(body)
        rt = await self.free.get()
        try:
            out = await rt.predict_async(req)
        finally:
            self.free.put_nowait(rt)
        return serialize_response(req, out, public)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--pool", type=int, default=32)
    ap.add_argument("--name", default="clairic-flash")
    ap.add_argument("--api-key-file")
    ap.add_argument("--mem-fraction-static", type=float, default=0.8)
    ap.add_argument("--context-length", type=int, default=16384)
    a, extra = ap.parse_known_args()
    path = Path(a.model)
    sys.path.insert(0, str(path))
    _transformers_alias()                      # clairic_runtime + clairic_model nam trong thu muc model
    sgl_kwargs: dict[str, Any] = {"mem_fraction_static": a.mem_fraction_static, "context_length": a.context_length}
    for i in range(0, len(extra), 2):                  # --attention-backend fa3 -> attention_backend="fa3"
        k, v = extra[i].lstrip("-").replace("-", "_"), extra[i + 1] if i + 1 < len(extra) else "true"
        sgl_kwargs[k] = {"true": True, "false": False}.get(v, v)
    key = open(a.api_key_file).read().strip() if a.api_key_file else os.environ.get("CLAIRIC_API_KEY", "")

    import uvicorn
    from clairic_runtime.errors import ClairInferenceError, ClairQueueFull, ClairRequestError

    app = FastAPI()
    state: dict[str, Pool] = {}

    @app.on_event("startup")
    async def _start() -> None:
        state["pool"] = Pool(path, a.pool, sgl_kwargs)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": "pool" in state}

    @app.post("/v1/systemone")
    async def systemone(req: Request) -> Any:
        if key and req.headers.get("authorization", "") != "Bearer " + key:
            raise HTTPException(401, "bad key")
        try:
            return await state["pool"].predict(await req.json(), a.name)
        except ClairRequestError as e:
            return JSONResponse({"error": str(e)}, 400)
        except ClairQueueFull as e:
            return JSONResponse({"error": str(e)}, 429)
        except ClairInferenceError as e:
            import traceback
            print("".join(traceback.format_exception(e)), file=sys.stderr, flush=True)
            return JSONResponse({"error": str(e)}, 500)

    # Ingress Run:AI giu nguyen tien to /<project>/<workload> trong duong dan
    prefix = os.environ.get("RUNAI_PATH_PREFIX", "").rstrip("/")

    async def strip(scope: dict, receive: Any, send: Any) -> None:
        if prefix and scope.get("type") == "http" and scope["path"].startswith(prefix):
            scope = dict(scope, path=scope["path"][len(prefix):] or "/")
        await app(scope, receive, send)

    uvicorn.run(strip, host="0.0.0.0", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
