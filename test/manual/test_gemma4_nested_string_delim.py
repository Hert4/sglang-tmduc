"""CPU self-check: Gemma4 nested arrays skip <|"|>...<|"|> strings (sglang #42792).

A "]" inside a string in a nested array used to close the array early.

    PYTHONPATH=python python test/manual/test_gemma4_nested_string_delim.py
"""
import signal
import sys

from sglang.srt.function_call.gemma4_detector import (
    _parse_gemma4_args,
    _parse_gemma4_array,
)


def main():
    signal.signal(signal.SIGALRM, lambda *a: sys.exit("HANG: parser loops"))
    signal.alarm(10)
    # #42792 wanted ["a"] / []; upstream #56534 keeps a stray "]" inside the bare
    # element instead. What matters here is that it terminates.
    assert _parse_gemma4_array("a]") == ["a]"]
    assert _parse_gemma4_array("]") == ["]"]
    assert _parse_gemma4_array('[<|"|>x]y<|"|>], z') == [["x]y"], "z"]
    assert _parse_gemma4_args('path:<|"|>/x<|"|>,edits:[[<|"|>a]b<|"|>]]') == {
        "path": "/x",
        "edits": [["a]b"]],
    }
    assert _parse_gemma4_args('city:<|"|>Hà Nội<|"|>,days:3') == {
        "city": "Hà Nội",
        "days": 3,
    }
    # Lone closing delimiter (missing opening one) inside a nested array, as #56534 allows one level up.
    assert _parse_gemma4_args('refs:[[see [1]<|"|>]]') == {"refs": [["see [1]"]]}
    signal.alarm(0)
    print("ok")


if __name__ == "__main__":
    main()
