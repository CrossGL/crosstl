"""A multi-kernel file must retain each entry's buffer layout when skipping a failed typed pass."""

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


def _offset_records():
    def offset(source, byte):
        return source.replace("int* outp)", "int* outp, int row)").replace(
            "Pair*>(src)", f"Pair*>(reinterpret_cast<const {byte}*>(src) + row * 8)"
        )

    return _RECORD + offset(_CALL, "char") + offset(_LOCAL, "unsigned char")


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("backend", ["glsl", "hlsl"])
def test_byte_offsets_into_untyped_record_buffers_skip_the_typed_pass(
    tmp_path, monkeypatch, backend, suffix
):
    path = tmp_path / f"offset.{suffix}"
    header = "#include <hip/hip_runtime.h>\n" if suffix == "hip" else ""
    path.write_text(header + _offset_records())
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
                path, backend=backend, format_output=False
            )
        ]

    fast = translate()
    names = ["left", "right"] if backend == "glsl" else [None]
    assert seen == [(name, True) for name in names]
    assert all(" * 8" in code for _, code in fast)
    assert "+ 4" in fast[-1][1]
    seen.clear()
    monkeypatch.setattr(translator, "needs_word_views", lambda *_: False)
    assert translate() == fast
    assert seen == [(name, mode) for name in names for mode in (False, True)]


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


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_hlsl_record_entries_share_one_lowering(tmp_path, monkeypatch, suffix):
    path = tmp_path / f"pairs.{suffix}"
    path.write_text(_RECORD + _CALL + _LOCAL)
    seen = []
    generate = translator._generate_for_target

    def count(target, name, program):
        seen.append(program.annotations.get(WORD_VIEWS))
        return generate(target, name, program)

    monkeypatch.setattr(translator, "_generate_for_target", count)

    def translate():
        return [
            artifact.code
            for artifact in crosstl.translate_artifacts(
                path, backend="hlsl", format_output=False
            )
        ]

    fast = translate()
    assert seen == [True]
    assert len(fast) == 1 and fast[0].count("[numthreads(") == 2
    assert "i * 2" in fast[0] and "(i * 2) + 1" in fast[0]
    seen.clear()
    monkeypatch.setattr(translator, "needs_word_views", lambda *_: False)
    assert translate() == fast
    assert seen == [False, True]


@pytest.mark.parametrize(
    "other",
    [
        _LOCAL.replace("void* src", "int* src"),
        _LOCAL.replace("void* src", "int* src").replace(
            "Pair*>(src)", "Pair*>(reinterpret_cast<const char*>(src) + 8)"
        ),
        _LOCAL.replace(
            "Pair*>(src)", "Pair*>(reinterpret_cast<const short*>(src) + 4)"
        ),
        _LOCAL.replace(
            "const Pair* pairs", "const int* local = outp; const Pair* pairs"
        ).replace("Pair*>(src)", "Pair*>(local)"),
        _LOCAL.replace("    const Pair*", "    if (false) { const Pair*").replace(
            ".right;", ".right; }"
        ),
    ],
)
def test_hlsl_uses_only_each_entrys_own_storage_argument(tmp_path, monkeypatch, other):
    path = tmp_path / "mixed.cu"
    path.write_text(_RECORD + _CALL + other)
    choose = translator.needs_word_views

    class Inspected(Exception):
        pass

    def check(program, target, *entries):
        assert target == "directx"
        assert not choose(program, target, *entries)
        raise Inspected

    monkeypatch.setattr(translator, "needs_word_views", check)
    with pytest.raises(Inspected):
        crosstl.translate(path, backend="hlsl", format_output=False)


_ALIASED = "{ const int* src = outp; const Pair* p = reinterpret_cast<const Pair*>(src); outp[0] = p[0].left; }"


@pytest.mark.parametrize(
    "other",
    [
        "outp[0] = 1;",
        "if (false) { const Pair* p = reinterpret_cast<const Pair*>("
        "reinterpret_cast<const char*>(src) + 8); outp[0] = p[0].right; }",
        "if (false) { write_left(reinterpret_cast<const Pair*>(src), outp); }",
        _ALIASED,
    ],
)
def test_a_mixed_file_keeps_the_ordinary_form(tmp_path, monkeypatch, other):
    path = _mixed_file(tmp_path, other)
    choose = translator.needs_word_views
    seen = []

    def check(program, target, *entries):
        selected = choose(program, target, *entries)
        seen.append(selected)
        return selected

    monkeypatch.setattr(translator, "needs_word_views", check)
    crosstl.translate(path, backend="glsl", entry_point="left", format_output=False)
    assert seen == [False]


def test_a_local_that_hides_a_buffer_points_at_its_own_memory(tmp_path):
    path = _mixed_file(tmp_path, _ALIASED)
    code = crosstl.translate(
        path, backend="glsl", entry_point="second", format_output=False
    )
    assert "outp[0u] = outp[0u];" in code


def test_an_invalid_kernel_keeps_its_typed_pointer_diagnostic(tmp_path):
    # The distance between two buffers.
    path = _mixed_file(
        tmp_path, "outp[0] = int(reinterpret_cast<const int*>(src) - outp);"
    )
    with pytest.raises(PointerReinterpretationError):
        crosstl.translate(
            path, backend="glsl", entry_point="second", format_output=False
        )


def _mixed_file(tmp_path, other):
    path = tmp_path / "mixed.cu"
    path.write_text(
        _RECORD
        + _CALL
        + 'extern "C" __global__ void second(const void* src, int* outp) {'
        + other
        + "}"
    )
    return path
