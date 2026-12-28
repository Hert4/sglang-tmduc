"""--enable-mamba-tail-replay on the v0.5.23 port (CPU).

    PYTHONPATH=python python3.11 -m pytest -q test/manual/test_mamba_tail_replay.py
"""

import functools
import unittest
from array import array
from unittest import mock

from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.components.base import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig

CFG = CacheConfig(
    page_size=1,
    components=(ComponentType.FULL, ComponentType.MAMBA),
    kv_size=4096,
    max_context_len=4096,
)
TAIL = dict(
    enable_mamba_tail_replay=True,
    mamba_tail_replay_ratio=0.25,
    mamba_tail_replay_min_tokens=4,
)


def build(**args):
    with mock.patch.object(fixtures, "get_device", return_value="cpu"), mock.patch.object(
        fixtures, "ServerArgs", functools.partial(ServerArgs, **args)
    ):
        return fixtures.build_fixture(CFG)


def insert(cache, allocator, pool, tokens):
    req = Req(
        rid="r",
        origin_input_text="",
        origin_input_ids=array("q"),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )
    acquire_rows(pool, pool.state, [req])
    value = allocator.alloc(len(tokens))
    cache.insert(
        InsertParams(
            key=RadixKey(array("q", tokens)),
            value=value[: len(tokens)],
            mamba_value=req.kv.mamba_pool_idx.unsqueeze(0),
        )
    )


class TestMambaTailReplay(unittest.TestCase):
    def _cache_with_state_at_1024(self, **args):
        cache, allocator, pool = build(**args)
        # Mamba state only at the end of a 1024-token prompt.
        insert(cache, allocator, pool, list(range(1024)))
        return cache

    def test_python_tree_core_is_selected(self):
        cache = self._cache_with_state_at_1024(**TAIL)
        self.assertIsInstance(cache.tree_core, UnifiedTreeCore)
        self.assertTrue(cache.tree_core.enable_mamba_tail_replay)

    def test_off_reuses_nothing_past_the_state(self):
        cache = self._cache_with_state_at_1024()
        # Diverges at 640: the only mamba state (depth 1024) is not on this path.
        m = fixtures.match_prefix(cache, list(range(640)) + [999] * 8)
        self.assertEqual(m.device_prefix_len, 0)

    def test_on_reuses_kv_up_to_the_replayed_tail(self):
        cache = self._cache_with_state_at_1024(**TAIL)
        m = fixtures.match_prefix(cache, list(range(640)) + [999] * 8)
        align = cache.tree_core.mamba_tail_replay_align
        want = ((640 - max(160, 4)) // align) * align  # ratio 0.25 of 640 = 160
        self.assertGreater(want, 0)
        self.assertEqual(m.device_prefix_len, want)
        # The anchor carries no mamba state: the request replays from zero.
        self.assertIsNone(
            cache.tree_core.get_component_device_value(
                m.last_device_node, ComponentType.MAMBA
            )
        )
        cache.sanity_check()

    def test_full_hit_keeps_the_checkpoint(self):
        cache = self._cache_with_state_at_1024(**TAIL)
        m = fixtures.match_prefix(cache, list(range(1024)) + [999])
        self.assertEqual(m.device_prefix_len, 1024)
        self.assertIsNotNone(
            cache.tree_core.get_component_device_value(
                m.last_device_node, ComponentType.MAMBA
            )
        )

    def test_hook_validates(self):
        from sglang.srt.arg_groups.mamba_hook import handle_mamba_backend

        for bad in (dict(mamba_tail_replay_ratio=1.5), dict(mamba_tail_replay_min_tokens=-1)):
            with self.subTest(**bad), self.assertRaises(ValueError):
                handle_mamba_backend(ServerArgs(model_path="dummy", **{**TAIL, **bad}))


if __name__ == "__main__":
    unittest.main()
