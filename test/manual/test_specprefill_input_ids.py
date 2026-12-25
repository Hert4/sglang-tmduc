"""CPU self-check: specprefill compresses prompts that reach it as input_ids.

serving_chat hands text-only prompts to the engine as input_ids (text=None), so a hook
that only reads `text` never compresses. Fake tokenizer + fake draft, no GPU or server.

    PYTHONPATH=python python test/manual/test_specprefill_input_ids.py
"""
import asyncio
import os
from types import SimpleNamespace

import torch

for k in [k for k in os.environ if k.startswith("SPECPREFILL_")]:
    del os.environ[k]

from sglang.srt.entrypoints.openai import specprefill as sp


class FakeTok:
    def __init__(self):
        self.encoded = []

    def encode(self, text, add_special_tokens=False):
        self.encoded.append(text)
        return [ord(c) for c in text]


def run(ids=None, text=None, kw=None, image=None):
    tok = FakeTok()
    serving = SimpleNamespace(tokenizer_manager=SimpleNamespace(tokenizer=tok))
    req = SimpleNamespace(input_ids=ids, text=text, image_data=image, rid="r", priority=None)
    asyncio.run(sp.maybe_compress(serving, req, SimpleNamespace(chat_template_kwargs=kw)))
    return req, tok


draft_calls = []


async def fake_draft(ids, la, priority=None):
    draft_calls.append(list(ids))
    return torch.arange(len(ids), dtype=torch.float32)  # later chunks score higher


def main():
    ids = list(range(1000, 1200))

    # No SPECPREFILL_* env: no-op, draft never called.
    assert sp.URL is None
    sp._draft_scores = fake_draft
    req, _ = run(ids=list(ids))
    assert req.input_ids == ids and req.text is None and not draft_calls

    sp.URL, sp.MIN_LEN, sp.HEAD, sp.TAIL, sp.CHUNK, sp.STICKY = "http://fake", 64, 8, 16, 8, 0

    # input_ids path: compressed, draft sees the original ids, prompt never re-tokenized.
    req, tok = run(ids=list(ids))
    out = req.input_ids
    assert draft_calls == [ids], draft_calls
    assert len(out) < len(ids), len(out)
    assert out[:8] == ids[:8] and out[-16:] == ids[-16:]
    assert req.text is None
    assert all(len(t) < sp.MIN_LEN for t in tok.encoded), tok.encoded  # only sep/markers
    first = out

    # Short input_ids, per-request opt-out, images: untouched.
    for kwargs in (dict(ids=ids[:40]), dict(ids=list(ids), kw={"specprefill": False}),
                   dict(ids=list(ids), image=["x"])):
        draft_calls.clear()
        req, _ = run(**kwargs)
        assert req.input_ids == kwargs["ids"] and not draft_calls, kwargs

    # Text path still works and gives the same result as the ids path.
    draft_calls.clear()
    text = "".join(map(chr, ids))
    req, tok = run(text=text)
    assert req.input_ids == first and req.text is None and text in tok.encoded

    # Sticky follow-up turn on input_ids: old compressed prefix kept, new tokens appended.
    sp.STICKY = 64
    sp._hist.clear()
    req, _ = run(ids=list(ids))
    extra = list(range(2000, 2040))
    req2, _ = run(ids=ids + extra)
    assert req2.input_ids == req.input_ids + extra, len(req2.input_ids)
    assert req2.priority == sp.FOLLOWUP_PRIO
    print("ok")


if __name__ == "__main__":
    main()
