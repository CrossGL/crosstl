"""A multi-kernel file must retain each entry's buffer layout when skipping a failed GLSL pass."""

from contextlib import nullcontext

import pytest

import crosstl
from crosstl import _crosstl as translator
from crosstl.translator.codegen.pointer_reinterpret import PointerReinterpretationError
from crosstl.translator.semantics.memory_pointers import WORD_VIEWS

_RECORD = """struct Pair { int left; int right; };
__device__ void write_left(const Pair* pairs, int* outp) {
    int i = threadIdx.x;
    outp[i] = pairs[i].left;
}
"""
_LOCAL = """
extern "C" __global__ void right(const void* src, int* outp) {
    int i = threadIdx.x;
    const Pair* pairs = reinterpret_cast<const Pair*>(src);
    outp[i] = pairs[i].right;
}
"""
_CALL = """
extern "C" __global__ void left(const void* src, int* outp) {
    write_left(reinterpret_cast<const Pair*>(src), outp);
}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_all_record_entries_take_words_once(tmp_path, monkeypatch, suffix):
    path = tmp_path / f"pairs.{suffix}"
    path.write_text(_RECORD + _CALL + _LOCAL)
    seen = []
    generate = translator._generate_for_target

    def count(target, name, program):
        seen.append((name, program.annotations.get(WORD_VIEWS)))
        return generate(target, name, program)

    monkeypatch.setattr(translator, "_generate_for_target", count)

    def translate():
        return [
            (artifact.entry_point, artifact.code)
            for artifact in crosstl.translate_artifacts(
                path, backend="glsl", format_output=False
            )
        ]

    fast = translate()
    assert seen == [("left", True), ("right", True)]
    assert "i * 2" in fast[0][1] and "(i * 2) + 1" in fast[1][1]
    seen.clear()
    monkeypatch.setattr(translator, "needs_word_views", lambda *_: False)
    assert translate() == fast
    assert seen == [("left", False), ("left", True), ("right", False), ("right", True)]


@pytest.mark.parametrize(
    "other, error",
    [
        ("outp[0] = 1;", None),
        ("if (false) { write_left(reinterpret_cast<const Pair*>(src), outp); }", None),
        (
            "{ const int* src = outp; const Pair* p = reinterpret_cast<const Pair*>(src); outp[0] = p[0].left; }",
            PointerReinterpretationError,
        ),
    ],
)
def test_a_mixed_file_keeps_the_ordinary_form(tmp_path, monkeypatch, other, error):
    path = tmp_path / "mixed.cu"
    path.write_text(
        _RECORD
        + _CALL
        + 'extern "C" __global__ void second(const void* src, int* outp) {'
        + other
        + "}"
    )
    choose = translator.needs_word_views
    seen = []

    def check(program, target):
        selected = choose(program, target)
        seen.append(selected)
        return selected

    monkeypatch.setattr(translator, "needs_word_views", check)
    # An invalid sibling must retain the original typed pointer diagnostic.
    with pytest.raises(error) if error else nullcontext():
        crosstl.translate(path, backend="glsl", entry_point="left", format_output=False)
    assert seen == [False]
