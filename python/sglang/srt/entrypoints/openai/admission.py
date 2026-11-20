"""Admission control for the OpenAI-compatible API.

Rejects a request with 429 when the scheduler queue has stayed non-empty for
MIN_QUEUED_S and the predicted wait in it is above a limit. Prediction:
(uncached prefill tokens waiting + est. uncached tokens admitted after the
snapshot) / prefill throughput measured over the last _RATE_WINDOW_S. Inputs come from the LoadSnapshot the scheduler
already publishes to /dev/shm (same source as /v1/loads), so the scheduler and
the GPU path are untouched.

Env (default off; off means no behavior change):
  SGLANG_ADMISSION_MODE         off | shadow | enforce
  SGLANG_ADMISSION_MAX_WAIT_S   wait limit in seconds (default 2.0)
  SGLANG_ADMISSION_LOG_DIR      dir for JSONL logs, one file per host+pid (optional)
  SGLANG_ADMISSION_LOG_MAX_MB   rotate a log file past this size, keeps one .1 (default 256)
  SGLANG_ADMISSION_MIN_QUEUED_S queue must stay non-empty this long before any reject (default 2.0)
  SGLANG_ADMISSION_PREFILL_TOK_S offline prefill tok/s for this model+GPU (optional): measured rate
                                is clamped to [0.5x, 2x] of it and it replaces a missing or stale rate

shadow admits everything and logs prediction + real TTFT (or e2e) per request,
so the limit can be checked against real traffic before switching to enforce.
Fail-open: no snapshot, no throughput sample, stale snapshot or any error means admit.
A burst arriving all at once is admitted: rejects start only after the queue
has stayed non-empty for MIN_QUEUED_S (sustained overload, not spikes).
Assumes scheduler and tokenizer share one host (SHM snapshots, one wall clock).

Covered: everything through OpenAIServingBase.handle_request with a
GenerateReqInput (chat, completions). Not covered: native /generate,
/v1/responses, Jev sub-requests (counted only through the scheduler queue).
Batch requests (n>1, list prompts) are predicted once and logged by finish()
only when non-streaming. Only stdlib imports: tokenizer_manager imports this module.
"""

import json
import logging
import math
import os
import queue
import socket
import threading
import time
from collections import deque

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "")
    try:
        return float(raw) if raw.strip() else default
    except ValueError:
        logger.warning("%s=%r is not a number, using %s", name, raw, default)
        return default


MODE = os.environ.get("SGLANG_ADMISSION_MODE", "off").strip().lower()
if MODE not in ("off", "shadow", "enforce"):
    logger.warning("SGLANG_ADMISSION_MODE=%r unknown, admission off", MODE)
    MODE = "off"
MAX_WAIT_S = _env_float("SGLANG_ADMISSION_MAX_WAIT_S", 2.0)
LOG_DIR = os.environ.get("SGLANG_ADMISSION_LOG_DIR", "").strip()
LOG_MAX_MB = _env_float("SGLANG_ADMISSION_LOG_MAX_MB", 256.0)
MIN_QUEUED_S = _env_float("SGLANG_ADMISSION_MIN_QUEUED_S", 2.0)
PRIOR_TOK_S = _env_float("SGLANG_ADMISSION_PREFILL_TOK_S", 0.0)

_RATE_WINDOW_S = 30.0
_SAMPLE_EVERY_S = 1.0
_STALE_S = 5.0
_MIN_RATE_TOKENS = 4096  # fewer new tokens in the window = mostly per-step overhead, rate reads far too low
_MAX_CACHE_HIT = 0.95
# ponytail: admission -> waiting queue takes tokenize + mm preprocessing (100s of ms with images);
# a pending request stays counted this long past the snapshot. Set from logged lag once measured.
_QUEUE_LAG_S = 0.5
_MAX_RETRY_AFTER_S = 30
_ATTR = "_sgl_adm"


class JsonlWriter:
    """Writes JSONL on a daemon thread. put() never blocks: drops when full.
    Rotates to <path>.1 past max_bytes, so one process uses at most 2x max_bytes."""

    def __init__(self, path: str, max_bytes: int, maxsize: int = 50000):
        self.path = path
        self.max_bytes = max_bytes
        self.dropped = 0  # ponytail: += / -= across two threads may undercount by a few; fine for a counter
        self._n = 0
        self._q = queue.Queue(maxsize=maxsize)
        self._warned = False
        self._f = open(path, "a", buffering=1 << 16)
        threading.Thread(target=self._run, name="admission-log", daemon=True).start()

    def put(self, rec: dict) -> None:
        try:
            self._q.put_nowait(rec)
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while True:
            rec = self._q.get()
            try:
                n = self.dropped
                if n:
                    rec["dropped"] = n
                    self.dropped -= n
                line = json.dumps(rec, separators=(",", ":")) + "\n"
                self._f.write(line)
                self._n += len(line)
                if self._q.empty():
                    self._f.flush()
                if self._n > self.max_bytes:
                    self._rotate()
            except Exception as e:
                if not self._warned:
                    logger.warning("admission log write failed (%s): %s", self.path, e)
                    self._warned = True

    def _rotate(self) -> None:
        self._n = 0
        try:
            self._f.close()
            os.replace(self.path, self.path + ".1")
        except Exception as e:
            logger.warning("admission log rotate failed, keep appending: %s", e)
        self._f = open(self.path, "a", buffering=1 << 16)


def _est_tokens(req) -> int:
    ids = getattr(req, "input_ids", None)
    if isinstance(ids, list) and ids and isinstance(ids[0], int):
        return len(ids)
    text = getattr(req, "text", None)
    # ponytail: chars/4 and images ignored; fine as a burst correction, tokenize if it matters
    return len(text) // 4 if isinstance(text, str) else 0


class Admission:
    def __init__(self, reader, mode: str, max_wait_s: float, writer=None):
        self.reader = reader
        self.mode = mode
        self.max_wait_s = max_wait_s
        self.writer = writer
        self._samples = {}  # dp_rank -> deque[(t, prefill_tokens, prefill_busy_us)]
        self._rate = {}  # dp_rank -> (prefill tokens/s, monotonic time measured)
        self._pending = deque(maxlen=100000)  # (wall t, tokens) admitted here, maybe not queued yet
        self._queued_since = None  # snapshot time the waiting queue was first seen non-empty

    def add_pending(self, tokens: int) -> None:
        now = time.time()
        self._pending.append((now, tokens))
        self._prune(now - _STALE_S)

    def _prune(self, before: float) -> None:
        while self._pending and self._pending[0][0] <= before:
            self._pending.popleft()

    def pending_tokens(self, snap_ts: float) -> int:
        """Tokens admitted too recently to be in the snapshot's waiting queue."""
        self._prune(max(snap_ts - _QUEUE_LAG_S, time.time() - _STALE_S))
        return sum(t for _, t in self._pending)

    def _prefill_rate(self, snap, now: float):
        dq = self._samples.setdefault(snap.dp_rank, deque())
        if not dq or now - dq[-1][0] >= _SAMPLE_EVERY_S:
            dq.append(
                (now, snap.total_prefill_uncached_tokens, snap.total_prefill_busy_us)
            )
            while len(dq) > 1 and now - dq[0][0] > _RATE_WINDOW_S:
                dq.popleft()
        _, tok0, busy0 = dq[0]
        d_tok = snap.total_prefill_uncached_tokens - tok0
        d_busy = snap.total_prefill_busy_us - busy0
        if d_tok >= _MIN_RATE_TOKENS and d_busy > 0:
            rate = d_tok / d_busy * 1e6
            if PRIOR_TOK_S > 0:
                rate = min(max(rate, 0.5 * PRIOR_TOK_S), 2.0 * PRIOR_TOK_S)
            self._rate[snap.dp_rank] = (rate, now)
        r = self._rate.get(snap.dp_rank)
        if r is not None and now - r[1] <= _RATE_WINDOW_S:
            return r[0], r[1], "measured"
        return (PRIOR_TOK_S, now, "prior") if PRIOR_TOK_S > 0 else None

    def predict(self):
        """Returns (wait_s or None, info). None = cannot predict, admit."""
        now = time.monotonic()
        snaps = self.reader.read_all() if self.reader is not None else []
        snaps = [s for s in snaps if s.timestamp > 0]  # 0 = rank not published yet
        if not snaps:
            return None, {"why": "no_snapshot"}
        snap_ts = max(s.timestamp for s in snaps)
        hit = sum(s.cache_hit_rate for s in snaps) / len(snaps)
        # ponytail: min over dp ranks keeps a request one rank already shows; tiny overcount with dp>1
        pending = int(self.pending_tokens(min(s.timestamp for s in snaps)) * (1 - min(hit, _MAX_CACHE_HIT)))
        waiting_reqs = sum(s.num_waiting_reqs for s in snaps)
        if waiting_reqs == 0:
            self._queued_since = None
        elif self._queued_since is None:
            self._queued_since = snap_ts
        # wall clock, not snap_ts: a scheduler stuck in a long step still counts as queued (until stale)        # ponytail: only sampled when requests arrive, so a queue that emptied between two arrivals
        # counts as one stretch; a scheduler-side oldest-wait field would be exact
        info = {
            "waiting_tokens": sum(s.num_waiting_uncached_tokens for s in snaps),
            "pending_tokens": pending,
            "waiting_reqs": waiting_reqs,
            "queued_s": 0.0 if self._queued_since is None else round(time.time() - self._queued_since, 3),
            "running_reqs": sum(s.num_running_reqs for s in snaps),
            "max_running_reqs": sum(s.max_running_requests for s in snaps),
            "token_usage": max(s.token_usage for s in snaps),
            "cache_hit_rate": round(hit, 3),
            "snap_age": round(time.time() - snap_ts, 3),
        }
        # wall clocks of scheduler and tokenizer: same host in SHM mode
        if info["snap_age"] > _STALE_S and info["waiting_tokens"] > 0:
            info["why"] = "stale"
            return None, info
        share = pending / len(snaps)
        waits, ranks = [], []
        for s in snaps:
            r = self._prefill_rate(s, now)
            if r is None:
                continue
            rate, t_rate, src = r
            waits.append((s.num_waiting_uncached_tokens + share) / rate)
            ranks.append((s.dp_rank, s.num_waiting_uncached_tokens, round(rate, 1), round(now - t_rate, 1)))
        if not waits:
            info["why"] = "no_rate"
            return None, info
        info["prefill_tok_s"] = round(sum(r[2] for r in ranks) / len(ranks), 1)
        info["rate_age"] = max(r[3] for r in ranks)
        info["rate_src"] = src
        if len(snaps) > 1:
            info["per_rank"] = ranks
        # ponytail: mean over dp ranks fits round_robin dispatch; use the chosen rank if dp balancing becomes load-aware
        return sum(waits) / len(waits), info


_instance = None


def _get(tokenizer_manager):
    global _instance
    if _instance is None:
        reader = getattr(tokenizer_manager, "load_snapshot_reader", None)
        if reader is None:
            logger.warning("admission: no load_snapshot_reader, every request admitted")
        writer = None
        if LOG_DIR:
            try:
                os.makedirs(LOG_DIR, exist_ok=True)
                path = os.path.join(
                    LOG_DIR, f"admission-{socket.gethostname()}-{os.getpid()}.jsonl"
                )
                writer = JsonlWriter(path, int(max(LOG_MAX_MB, 1.0) * 1024 * 1024))
                logger.info("admission log: %s", path)
            except Exception as e:
                logger.warning("admission log disabled: %s", e)
        if MODE == "shadow" and writer is None:
            logger.warning("admission shadow without SGLANG_ADMISSION_LOG_DIR records nothing")
        _instance = Admission(reader, MODE, MAX_WAIT_S, writer)
        logger.info("admission mode=%s max_wait_s=%s prior_tok_s=%s", MODE, MAX_WAIT_S, PRIOR_TOK_S)
        if MODE == "enforce" and PRIOR_TOK_S <= 0:
            logger.warning("admission enforce without SGLANG_ADMISSION_PREFILL_TOK_S: measured rate reads "
                           "low on cache-heavy traffic, predicted waits run high")
    return _instance


def check(serving, req):
    """Called before a GenerateReqInput is served. Returns an error response
    to send instead, or None to admit."""
    try:
        adm = _get(serving.tokenizer_manager)
        wait, info = adm.predict()
    except Exception as e:
        logger.warning("admission predict failed, admitting: %s", e)
        return None
    over = wait is not None and wait > adm.max_wait_s and info.get("queued_s", 0.0) >= MIN_QUEUED_S
    rid = getattr(req, "rid", None)
    rec = {
        "t": round(time.time(), 3),
        "rid": rid if isinstance(rid, str) else None,
        "mode": adm.mode,
        "pred_wait": None if wait is None else round(wait, 3),
        "limit": adm.max_wait_s,
        "over": over,
        **info,
    }
    if over and adm.mode == "enforce":
        retry_after = min(_MAX_RETRY_AFTER_S, max(1, math.ceil(wait - adm.max_wait_s)))
        if adm.writer is not None:
            adm.writer.put({**rec, "decision": "reject"})
        resp = serving.create_error_response(
            message=(
                f"Server overloaded: predicted queue wait {wait:.1f}s "
                f"exceeds {adm.max_wait_s:g}s. Retry after {retry_after}s."
            ),
            err_type="ServerOverloaded",
            status_code=429,
        )
        resp.headers["Retry-After"] = str(retry_after)
        return resp
    est = _est_tokens(req)
    rec["est_tokens"] = est  # vs real prompt_tokens in observe(): calibrates the chars/4 guess
    adm.add_pending(est)
    if adm.writer is not None:
        # completed with the real TTFT in observe() or e2e in finish(); plain dict keeps req picklable
        setattr(req, _ATTR, rec)
    return None


def observe(state, meta_info) -> None:
    """Called once per request at its first output. Never raises."""
    try:
        rec = getattr(state.obj, _ATTR, None)
        if rec is None or _instance is None or _instance.writer is None:
            return
        _instance.writer.put(
            {
                **rec,
                "decision": "admit",
                "ttft": round(state.time_stats.get_first_token_latency(), 4),
                "prompt_tokens": meta_info.get("prompt_tokens"),
                "cached_tokens": meta_info.get("cached_tokens"),
            }
        )
        setattr(state.obj, _ATTR, None)
    except Exception:
        pass


def finish(req) -> None:
    """Request fully answered without observe() firing on it (Jev fans out into
    new sub-requests; non-streaming batches). Logs e2e instead of TTFT. Never raises."""
    try:
        rec = getattr(req, _ATTR, None)
        if rec is None or _instance is None or _instance.writer is None:
            return
        e2e = time.perf_counter() - req.received_time  # same clock as received_time
        _instance.writer.put({**rec, "decision": "admit", "ttft": None, "e2e": round(e2e, 4)})
        setattr(req, _ATTR, None)
    except Exception:
        pass
