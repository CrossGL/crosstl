"""MAX's named barriers and asynchronous copy groups retain their operands."""

import pytest

import crosstl
from crosstl.backend.import_refusals import MojoImportRefused
from crosstl.translator.refusals import MojoRefusal, MojoSyntaxError
from crosstl.translator.semantics.declared_functions import UndeclaredFunctionError


def _import(tmp_path, calls):
    path = tmp_path / "example.mojo"
    path.write_text(
        "from max.gpu import global_idx\n"
        "from max.gpu.sync import *\n"
        "def example(outp: UnsafePointer[Int32, MutAnyOrigin]):\n"
        "    var i: Int = global_idx.x\n"
        "    var b: Int32 = outp[i]\n"
        + "".join(f"    {call}\n" for call in calls.splitlines())
        + "    outp[i] = 1\n",
        encoding="utf-8",
    )
    return crosstl.translate(str(path), "cgl", format_output=False)


def _emit(tmp_path, source, target="mojo"):
    path = tmp_path / "example.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize(
    "source,crossgl,rendered",
    [
        (
            "named_barrier[32]()",
            "named_barrier(32, 0)",
            "named_barrier[num_threads=32](0)",
        ),
        (
            "named_barrier_arrive[num_threads=64](id=15)",
            "named_barrier_arrive(64, 15)",
            "named_barrier_arrive[num_threads=64](15)",
        ),
        (
            "named_barrier[64](b)",
            "named_barrier(64, b)",
            "named_barrier[num_threads=64](Int32(b))",
        ),
        (
            "cp_async_bulk_commit_group()",
            "cp_async_bulk_commit_group()",
            "cp_async_bulk_commit_group()",
        ),
        (
            "cp_async_bulk_wait_group[0]()",
            "cp_async_bulk_wait_group(0, true)",
            "cp_async_bulk_wait_group[n=0, read=True]()",
        ),
        (
            "cp_async_bulk_wait_group[n=2, read=False]()",
            "cp_async_bulk_wait_group(2, false)",
            "cp_async_bulk_wait_group[n=2, read=False]()",
        ),
    ],
)
def test_sync_round_trip(tmp_path, source, crossgl, rendered):
    imported = _import(tmp_path, source)
    assert crossgl + ";" in imported
    emitted = _emit(tmp_path, imported)
    assert rendered in emitted
    name = crossgl.partition("(")[0]
    assert f"from max.gpu.sync import {name}\n" in emitted
    with pytest.raises(UndeclaredFunctionError, match=name):
        _emit(tmp_path, imported, "glsl")


@pytest.mark.parametrize(
    "call",
    [
        "named_barrier()",
        "named_barrier[0]()",
        "named_barrier[63]()",
        "named_barrier_arrive[1056]()",
        "named_barrier[32](16)",
        "named_barrier[32](1.5)",
        "named_barrier[32](True)",
        "named_barrier[32](1, id=2)",
        "named_barrier[32](bad=b)",
        "cp_async_bulk_commit_group[1]()",
        "cp_async_bulk_commit_group(b)",
        "cp_async_bulk_wait_group()",
        "cp_async_bulk_wait_group[b]()",
        "cp_async_bulk_wait_group[-1]()",
        "cp_async_bulk_wait_group[1, read=b]()",
        "cp_async_bulk_wait_group[1, extra=b]()",
        "cp_async_bulk_wait_group[1](b)",
    ],
)
def test_import_does_not_ignore_arguments(tmp_path, call):
    with pytest.raises(
        MojoImportRefused, match=call.partition("[")[0].partition("(")[0]
    ):
        _import(tmp_path, call)


@pytest.mark.parametrize(
    "call",
    [
        "named_barrier(0)",
        "named_barrier(33)",
        "named_barrier(2048)",
        "named_barrier(32, -1)",
        "named_barrier(32, 16)",
        "named_barrier(32, 0.5)",
        "named_barrier_arrive(32, 1, 2)",
        "named_barrier(b)",
        "cp_async_bulk_commit_group(1)",
        "cp_async_bulk_wait_group()",
        "cp_async_bulk_wait_group(-1)",
        "cp_async_bulk_wait_group(true)",
        "cp_async_bulk_wait_group(b, false)",
        "cp_async_bulk_wait_group(1, 0)",
        "cp_async_bulk_wait_group(1, b == 0)",
    ],
)
def test_target_requires_valid_counts_and_modes(tmp_path, call):
    with pytest.raises(MojoRefusal, match=call.partition("(")[0]):
        _emit(
            tmp_path,
            f"shader Test {{ compute {{ void main() {{ int b = 32; {call}; }} }} }}",
        )


@pytest.mark.parametrize(
    "call",
    [
        "named_barrier[32](id=1, id=3)",
        "named_barrier[num_threads=64, num_threads=32]()",
        "cp_async_bulk_wait_group[n=1, n=2]()",
    ],
)
def test_duplicate_arguments_are_refused(tmp_path, call):
    with pytest.raises(MojoSyntaxError, match="Repeated Mojo keyword argument"):
        _import(tmp_path, call)


def test_user_function_wins_over_sync_name(tmp_path):
    emitted = _emit(
        tmp_path,
        """shader Test {
    int named_barrier(int n) { return n + 1; }
    compute { buffer int* outp; void main() { outp[0] = named_barrier(3); } }
}""",
    )
    assert "from max.gpu.sync" not in emitted
    assert "named_barrier(3)" in emitted
