"""jev_engine.ghi skips branching on hybrid mamba schedulers (r26): branches cannot borrow the root's mamba state and
their mamba slots leak, which the strict idle leak check turns into a scheduler crash."""
import importlib.util
import sys
from types import SimpleNamespace as NS

spec = importlib.util.spec_from_file_location("jev_engine", "python/sglang/srt/managers/jev_engine.py")
je = importlib.util.module_from_spec(spec)
spec.loader.exec_module(je)


def req(rid, cp):
    return NS(rid=rid, sampling_params=NS(custom_params=cp), mm_inputs=None)


def test_hybrid_ssm_not_branched():
    je._RECV.clear()
    je.ghi(NS(is_hybrid_ssm=True), req("a", {"jev_suffixes": [[1, 2]]}))
    je.ghi(NS(is_hybrid_ssm=True), req("b", {"jev_cuts": [3]}))
    assert je._RECV == {}


def test_attention_model_still_branched():
    je._RECV.clear()
    je.ghi(NS(is_hybrid_ssm=False), req("a", {"jev_suffixes": [[1, 2]]}))
    je.ghi(NS(), req("b", {"jev_suffixes": [[3]]}))
    je.ghi(NS(is_hybrid_ssm=False), req("c", None))
    assert list(je._RECV) == ["a", "b"]


if __name__ == "__main__":
    test_hybrid_ssm_not_branched(); test_attention_model_still_branched(); print("ok")
