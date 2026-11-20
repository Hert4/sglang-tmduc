"""ParaTempo: parallel reasoning driven by temporal confidence.

Reference: arXiv:2608.16425. One incoming request is fanned out into K internal
branches. Every ``probe_interval`` generated tokens each live branch is probed
for a tentative answer distribution by appending an answer-forcing suffix to its
current prefix. The recent probes are averaged over a sliding window and the
exponentiated negative entropy of that aggregate is the branch's temporal
confidence, which drives every control decision: pruning, early retirement,
forking into freed slots, and the global confidence-weighted stop.

The caller sees a single ordinary completion. While the branches run, the anchor
branch's reasoning is streamed so bytes keep flowing to the client; the content
that follows is the voted answer, which may come from a different branch.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.runtime_context import get_serving

logger = logging.getLogger(__name__)

# A branch that has not yet accumulated this many probes of its own is never
# pruned and never used as a fork donor. Without it a freshly forked branch is
# judged on a window it has barely filled.
MIN_PROBE_HISTORY = 3


@dataclass
class ParaTempoConfig:
    branches: int = 16
    probe_interval: int = 64
    window: int = 7
    retire_streak: int = 9
    warmup_probes: int = 15
    prune_quantile: float = 0.50
    retire_threshold: float = 0.90
    stop_threshold: float = 0.50
    top_l: int = 8
    answer_suffix: str = "\n</think>\n\nFinal answer:"
    finalize_tokens: int = 512
    anchor_branch: bool = True

    @classmethod
    def from_bags(cls) -> "ParaTempoConfig":
        """Resolved config lives in the serving bag, never on the seed."""
        serving = get_serving()
        return cls(
            branches=serving.pr_branches,
            probe_interval=serving.pr_probe_interval,
            window=serving.pr_window,
            retire_streak=serving.pr_retire_streak,
            warmup_probes=serving.pr_warmup_probes,
            prune_quantile=serving.pr_prune_quantile,
            retire_threshold=serving.pr_retire_threshold,
            stop_threshold=serving.pr_stop_threshold,
            top_l=serving.pr_top_l,
            answer_suffix=serving.pr_answer_suffix,
            finalize_tokens=serving.pr_finalize_tokens,
            anchor_branch=serving.pr_anchor_branch,
        )


@dataclass
class Branch:
    idx: int
    rid: str
    obj: GenerateReqInput
    is_anchor: bool = False
    status: str = "active"  # active | retired | pruned | done
    text: str = ""
    output_ids: List[int] = field(default_factory=list)
    completion_tokens: int = 0
    last_probe_at: int = 0
    probes: deque = field(default_factory=deque)
    dominant_streak: deque = field(default_factory=deque)
    confidence: float = 0.0
    dominant: Optional[str] = None
    dominant_mass: float = 0.0
    n_probes: int = 0
    last_chunk: Optional[Dict[str, Any]] = None
    finished_naturally: bool = False

    @property
    def votes(self) -> bool:
        """Pruned branches lose their vote; retired ones keep it."""
        return self.status in ("active", "retired", "done") and self.dominant is not None


def _entropy(dist: Dict[str, float]) -> float:
    return -sum(p * math.log(p) for p in dist.values() if p > 0.0)


def _quantile(values: List[float], q: float) -> float:
    """Linear-interpolated quantile; ``q`` is the fraction below the result."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    low = int(math.floor(pos))
    high = min(low + 1, len(ordered) - 1)
    frac = pos - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


class ParaTempoOrchestrator:
    """Runs one request as K temporally-controlled branches.

    Lives above the scheduler and talks to it only through
    ``TokenizerManager.generate_request`` and ``TokenizerManager.abort_request``,
    so it does not need to track scheduler internals across upstream rebases.
    """

    def __init__(self, tokenizer_manager, config: ParaTempoConfig):
        self.tm = tokenizer_manager
        self.cfg = config
        self.branches: List[Branch] = []
        self.prompt_ids: List[int] = []
        self.suffix_ids: List[int] = []
        self.prune_threshold: Optional[float] = None
        self.warmup_samples: List[float] = []
        self.total_completion_tokens = 0
        self.probe_count = 0
        self.wake = asyncio.Event()
        self.parent_rid = ""
        self.stopped = False

    # ------------------------------------------------------------------ setup

    def _resolve_prompt_ids(self, obj: GenerateReqInput) -> List[int]:
        if obj.input_ids is not None:
            return list(obj.input_ids)
        if obj.text is None:
            raise ValueError("ParaTempo requires either text or input_ids")
        return self.tm.tokenizer.encode(obj.text)

    def _make_branch(self, idx: int, prefix_ids: List[int]) -> Branch:
        # Built fresh rather than copied: the incoming object has already been
        # through normalize_batch_and_arguments, and generate_request normalizes
        # whatever it is handed a second time.
        params = dict(self.sampling_params)
        # Branches must diverge; a shared seed would make forking pointless.
        params.pop("n", None)
        params.pop("seed", None)
        sub = GenerateReqInput(
            rid=f"{self.parent_rid}::b{idx:03d}",
            input_ids=list(prefix_ids),
            sampling_params=params,
            stream=True,
            lora_path=self.obj_template.lora_path,
            priority=self.obj_template.priority,
            custom_labels=self.obj_template.custom_labels,
            log_metrics=False,
        )
        return Branch(
            idx=idx,
            rid=sub.rid,
            obj=sub,
            is_anchor=(idx == 0 and self.cfg.anchor_branch),
        )

    # -------------------------------------------------------------- branch io

    def _apply_chunk(self, br: Branch, out: Dict[str, Any]) -> None:
        text = out.get("text")
        ids = out.get("output_ids")
        if self.tm.incremental_streaming_output:
            if text:
                br.text += text
            if ids:
                br.output_ids.extend(ids)
        else:
            if text is not None:
                br.text = text
            if ids is not None:
                br.output_ids = list(ids)
        meta = out.get("meta_info") or {}
        if meta.get("completion_tokens") is not None:
            br.completion_tokens = meta["completion_tokens"]
        else:
            br.completion_tokens = len(br.output_ids)
        br.last_chunk = out

    async def _run_branch(self, br: Branch) -> None:
        try:
            async for out in self.tm.generate_request(br.obj, None):
                self._apply_chunk(br, out)
                self.wake.set()
            if br.status == "active":
                br.status = "done"
                br.finished_naturally = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a dead branch must not kill the request
            logger.warning("ParaTempo branch %s failed: %s", br.rid, exc)
            if br.status == "active":
                br.status = "pruned"
        finally:
            self.wake.set()

    # ----------------------------------------------------------------- probes

    async def _probe(self, br: Branch) -> None:
        """Ask a mid-flight branch what it would answer right now."""
        probe_obj = GenerateReqInput(
            rid=f"{self.parent_rid}::p{uuid.uuid4().hex[:8]}",
            input_ids=self.prompt_ids + br.output_ids + self.suffix_ids,
            sampling_params={"max_new_tokens": 1, "temperature": 0.0},
            return_logprob=True,
            top_logprobs_num=self.cfg.top_l,
            return_text_in_logprobs=True,
            stream=False,
            log_metrics=False,
        )
        dist: Dict[str, float] = {}
        try:
            async for out in self.tm.generate_request(probe_obj, None):
                dist = self._distribution_from(out)
        except Exception as exc:
            logger.warning("ParaTempo probe failed on %s: %s", br.rid, exc)
            return

        if not dist:
            return

        self.probe_count += 1
        br.n_probes += 1
        br.last_probe_at = br.completion_tokens
        br.probes.append(dist)
        while len(br.probes) > self.cfg.window:
            br.probes.popleft()

        self._update_confidence(br)

    def _distribution_from(self, out: Dict[str, Any]) -> Dict[str, float]:
        meta = out.get("meta_info") or {}
        top = meta.get("output_top_logprobs")
        if not top:
            return {}
        # One decode step was requested, so position 0 carries the answer head.
        entries = top[0] or []
        raw: Dict[str, float] = {}
        for entry in entries:
            logprob = entry[0]
            token_text = entry[2] if len(entry) > 2 and entry[2] is not None else None
            if token_text is None:
                token_text = str(entry[1])
            bucket = token_text.strip()
            if not bucket:
                continue
            raw[bucket] = raw.get(bucket, 0.0) + math.exp(logprob)
        total = sum(raw.values())
        if total <= 0.0:
            return {}
        return {k: v / total for k, v in raw.items()}

    def _update_confidence(self, br: Branch) -> None:
        support = set()
        for dist in br.probes:
            support.update(dist.keys())
        n = len(br.probes)
        aggregate = {
            key: sum(dist.get(key, 0.0) for dist in br.probes) / n for key in support
        }
        br.confidence = math.exp(-_entropy(aggregate))
        br.dominant = max(aggregate, key=aggregate.get)
        br.dominant_mass = aggregate[br.dominant]

        br.dominant_streak.append((br.dominant, br.dominant_mass))
        while len(br.dominant_streak) > self.cfg.retire_streak:
            br.dominant_streak.popleft()

        if self.prune_threshold is None:
            self.warmup_samples.append(br.confidence)

    # ---------------------------------------------------------------- control

    def _calibrate_if_ready(self) -> None:
        if self.prune_threshold is not None:
            return
        if self.probe_count < self.cfg.warmup_probes:
            return
        self.prune_threshold = _quantile(
            self.warmup_samples, 1.0 - self.cfg.prune_quantile
        )
        logger.debug(
            "ParaTempo %s calibrated prune threshold %.4f from %d probes",
            self.parent_rid,
            self.prune_threshold,
            len(self.warmup_samples),
        )

    def _should_retire(self, br: Branch) -> bool:
        if len(br.dominant_streak) < self.cfg.retire_streak:
            return False
        answers = {a for a, _ in br.dominant_streak}
        if len(answers) != 1:
            return False
        return min(m for _, m in br.dominant_streak) >= self.cfg.retire_threshold

    def _should_prune(self, br: Branch) -> bool:
        if br.is_anchor or self.prune_threshold is None:
            return False
        if br.n_probes < MIN_PROBE_HISTORY:
            return False
        return br.confidence < self.prune_threshold

    def _pick_donor(self) -> Optional[Branch]:
        eligible = [
            b
            for b in self.branches
            if b.status == "active"
            and b.n_probes >= MIN_PROBE_HISTORY
            and b.output_ids
        ]
        if not eligible:
            return None
        return max(eligible, key=lambda b: b.confidence)

    def _retire(self, br: Branch) -> None:
        br.status = "retired"
        self.tm.abort_request(rid=br.rid)

    def _prune(self, br: Branch) -> None:
        br.status = "pruned"
        self.tm.abort_request(rid=br.rid)

    def _fork_from(self, donor: Branch, tasks: List[asyncio.Task]) -> None:
        idx = len(self.branches)
        child = self._make_branch(idx, self.prompt_ids + donor.output_ids)
        self.branches.append(child)
        tasks.append(asyncio.create_task(self._run_branch(child)))

    # ------------------------------------------------------------------- vote

    def _vote(self) -> Dict[str, float]:
        tally: Dict[str, float] = {}
        for br in self.branches:
            if not br.votes:
                continue
            tally[br.dominant] = tally.get(br.dominant, 0.0) + br.dominant_mass
        return tally

    def _voter_count(self) -> int:
        return sum(1 for br in self.branches if br.votes)

    def _consensus_reached(self) -> bool:
        # Before calibration the evidence is one or two probes deep, and a lone
        # branch whose first probe happens to be sharp would satisfy the vote
        # against a denominator of one. Wait for the warmup to finish and for
        # every surviving branch to have spoken at least once.
        if self.prune_threshold is None:
            return False
        live = [br for br in self.branches if br.status in ("active", "retired", "done")]
        if not live or any(br.dominant is None for br in live):
            return False
        voters = self._voter_count()
        if voters == 0:
            return False
        tally = self._vote()
        if not tally:
            return False
        return max(tally.values()) >= self.cfg.stop_threshold * voters

    # --------------------------------------------------------------- finalize

    async def _finalize(self, winner: Optional[str]) -> str:
        """Turn the winning vote back into readable prose."""
        candidates = [
            br
            for br in self.branches
            if br.dominant == winner and br.dominant is not None
        ]
        if not candidates:
            candidates = [br for br in self.branches if br.output_ids]
        if not candidates:
            return ""
        best = max(candidates, key=lambda b: b.dominant_mass)

        if best.finished_naturally and best.text:
            tail = best.text.split("</think>")
            return tail[-1].strip() if len(tail) > 1 else best.text.strip()

        final_obj = GenerateReqInput(
            rid=f"{self.parent_rid}::f{uuid.uuid4().hex[:8]}",
            input_ids=self.prompt_ids + best.output_ids + self.suffix_ids,
            sampling_params={
                "max_new_tokens": self.cfg.finalize_tokens,
                "temperature": 0.0,
            },
            stream=False,
            log_metrics=False,
        )
        text = ""
        try:
            async for out in self.tm.generate_request(final_obj, None):
                text = out.get("text") or text
                meta = out.get("meta_info") or {}
                if meta.get("completion_tokens"):
                    self.total_completion_tokens += meta["completion_tokens"]
        except Exception as exc:
            logger.warning("ParaTempo finalize failed: %s", exc)
            return best.text.strip()
        return text.strip()

    # -------------------------------------------------------------- streaming

    def _anchor(self) -> Optional[Branch]:
        for br in self.branches:
            if br.is_anchor:
                return br
        return self.branches[0] if self.branches else None

    @staticmethod
    def _reasoning_prefix(text: str) -> str:
        """Everything the anchor produced before it closed its thinking block."""
        head, sep, _ = text.partition("</think>")
        return head if sep else text

    def _emit(
        self,
        cumulative: str,
        sent_len: int,
        finish_reason: Optional[Any],
    ) -> Optional[Dict[str, Any]]:
        anchor = self._anchor()
        template = (anchor.last_chunk if anchor else None) or {
            "text": "",
            "meta_info": {
                "id": self.parent_rid,
                "prompt_tokens": len(self.prompt_ids),
                "completion_tokens": 0,
                "cached_tokens": 0,
            },
        }
        chunk = copy.deepcopy(template)
        chunk["meta_info"]["id"] = self.parent_rid
        chunk["meta_info"]["completion_tokens"] = self.total_completion_tokens
        chunk["meta_info"]["finish_reason"] = finish_reason
        chunk.pop("output_ids", None)
        if self.tm.incremental_streaming_output:
            delta = cumulative[sent_len:]
            if not delta and finish_reason is None:
                return None
            chunk["text"] = delta
        else:
            chunk["text"] = cumulative
        return chunk

    # -------------------------------------------------------------------- run

    async def run(self, obj: GenerateReqInput, request=None):
        self.obj_template = obj
        self.parent_rid = obj.rid or uuid.uuid4().hex
        self.sampling_params = dict(obj.sampling_params or {})
        self.prompt_ids = self._resolve_prompt_ids(obj)
        self.suffix_ids = self.tm.tokenizer.encode(
            self.cfg.answer_suffix, add_special_tokens=False
        )
        is_stream = bool(getattr(obj, "stream", False))

        self.branches = [
            self._make_branch(i, self.prompt_ids) for i in range(self.cfg.branches)
        ]
        tasks = [asyncio.create_task(self._run_branch(br)) for br in self.branches]

        sent_len = 0
        winner: Optional[str] = None
        try:
            while True:
                try:
                    await asyncio.wait_for(self.wake.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
                self.wake.clear()

                if request is not None and await request.is_disconnected():
                    raise ValueError(
                        f"Request is disconnected from the client side. "
                        f"Abort request {self.parent_rid}"
                    )

                due = [
                    br
                    for br in self.branches
                    if br.status == "active"
                    and br.completion_tokens - br.last_probe_at
                    >= self.cfg.probe_interval
                ]
                if due:
                    await asyncio.gather(*(self._probe(br) for br in due))
                    self._calibrate_if_ready()

                    for br in due:
                        if br.status != "active":
                            continue
                        if self._should_retire(br):
                            self._retire(br)
                        elif self._should_prune(br):
                            self._prune(br)
                            donor = self._pick_donor()
                            if donor is not None:
                                self._fork_from(donor, tasks)

                if is_stream:
                    anchor = self._anchor()
                    if anchor is not None:
                        cumulative = self._reasoning_prefix(anchor.text)
                        chunk = self._emit(cumulative, sent_len, None)
                        if chunk is not None:
                            sent_len = len(cumulative)
                            yield chunk

                if self._consensus_reached():
                    tally = self._vote()
                    winner = max(tally, key=tally.get)
                    break

                if all(br.status in ("pruned", "retired", "done") for br in self.branches):
                    tally = self._vote()
                    winner = max(tally, key=tally.get) if tally else None
                    break
        finally:
            self.stopped = True
            # Abort each branch by its own rid: abort_request drops a rid it
            # does not know, so a prefix that is not itself a live request
            # would be silently ignored.
            for br in self.branches:
                if br.status in ("active", "retired"):
                    self.tm.abort_request(rid=br.rid)
            for task in tasks:
                task.cancel()
            # Not awaited here. This block also runs on GeneratorExit when the
            # client goes away, and awaiting inside an async generator's
            # teardown is what raises "async generator ignored GeneratorExit".
            asyncio.ensure_future(
                asyncio.gather(*tasks, return_exceptions=True)
            )

        self.total_completion_tokens = sum(
            br.completion_tokens for br in self.branches
        )
        answer = await self._finalize(winner)

        anchor = self._anchor()
        reasoning = self._reasoning_prefix(anchor.text) if anchor else ""
        full = f"{reasoning}</think>\n\n{answer}" if reasoning else answer

        if is_stream:
            chunk = self._emit(full, sent_len, "stop")
            if chunk is not None:
                yield chunk
        else:
            final = self._emit(full, 0, "stop")
            final["text"] = full
            yield final
