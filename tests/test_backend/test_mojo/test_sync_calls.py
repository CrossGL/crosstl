"""MAX's named barriers and asynchronous copy groups retain their operands."""

import pytest

import crosstl
from crosstl.backend.import_refusals import MojoImportRefused
from crosstl.translator.refusals import MojoRefusal, MojoSyntaxError
from crosstl.translator.semantics.declared_functions import UndeclaredFunctionError


def _import(tmp_path, calls, target="cgl"):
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
    return crosstl.translate(str(path), target, format_output=False)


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


@pytest.mark.parametrize(
    "source,crossgl,rendered",
    [
        ("s_waitcnt()", "s_waitcnt()", "s_waitcnt()"),
        (
            "s_waitcnt[vmcnt=0]()",
            "s_waitcnt(0, 7, 15)",
            "s_waitcnt[vmcnt=0, expcnt=7, lgkmcnt=15]()",
        ),
        (
            "s_waitcnt_barrier[lgkmcnt=0, expcnt=2]()",
            "s_waitcnt_barrier(63, 2, 0)",
            "s_waitcnt_barrier[vmcnt=63, expcnt=2, lgkmcnt=0]()",
        ),
        ("schedule_barrier()", "schedule_barrier()", "schedule_barrier()"),
        (
            "schedule_barrier(mask=AMDScheduleBarrierMask.TRANS)",
            "schedule_barrier(1024)",
            "schedule_barrier(AMDScheduleBarrierMask.TRANS)",
        ),
        (
            "schedule_barrier(AMDScheduleBarrierMask(3))",
            "schedule_barrier(3)",
            "schedule_barrier(AMDScheduleBarrierMask(3))",
        ),
        (
            "schedule_group_barrier(AMDScheduleBarrierMask.ALL_ALU, sync_id=0, size=2)",
            "schedule_group_barrier(1, 2, 0)",
            "schedule_group_barrier(AMDScheduleBarrierMask.ALL_ALU, 2, 0)",
        ),
    ],
)
def test_amd_counts_and_hints_reach_native_mojo(tmp_path, source, crossgl, rendered):
    native = _import(tmp_path, source, target="mojo")
    assert rendered in native
    assert "threadfence()" not in native
    text = f"shader Test {{ compute {{ void main() {{ {crossgl}; }} }} }}"
    assert rendered in _emit(tmp_path, text)
    with pytest.raises(UndeclaredFunctionError, match=crossgl.split("(")[0]):
        _emit(tmp_path, text, "glsl")


@pytest.mark.parametrize("operand", ["Mask.TRANS", "Mask(1024)"])
def test_amd_mask_respects_the_imported_type(tmp_path, operand):
    path = tmp_path / "masked.mojo"
    source = (
        "from max.gpu import global_idx\n"
        "from max.gpu.sync import schedule_barrier\n"
        "from max.gpu.sync import AMDScheduleBarrierMask as Mask\n"
        "def example(outp: UnsafePointer[Int32, MutAnyOrigin]):\n"
        f"    schedule_barrier({operand})\n"
        "    outp[global_idx.x] = 1\n"
    )
    path.write_text(source, encoding="utf-8")
    generated = crosstl.translate(str(path), "mojo", format_output=False)
    assert "schedule_barrier(AMDScheduleBarrierMask.TRANS)" in generated
    path.write_text(
        source.replace("max.gpu.sync import AMD", "other import AMD"), encoding="utf-8"
    )
    with pytest.raises(MojoImportRefused, match="schedule_barrier"):
        crosstl.translate(str(path), "mojo", format_output=False)


def test_default_amd_count_never_adds_a_device_fence(tmp_path):
    source = "s_waitcnt()\nschedule_barrier()\ns_waitcnt[lgkmcnt=15]()"
    portable = _import(tmp_path, source)
    assert "memoryBarrier" not in portable
    assert "threadfence" not in _emit(tmp_path, portable)
    assert "memoryBarrier();" in _import(tmp_path, "s_waitcnt[vmcnt=0]()")


@pytest.mark.parametrize(
    "call",
    [
        "s_waitcnt[0]()",
        "s_waitcnt[vmcnt=64]()",
        "s_waitcnt[lgkmcnt=16]()",
        "s_waitcnt_barrier[expcnt=8]()",
        "s_waitcnt_barrier[vmcnt=b]()",
        "s_waitcnt[latency=0]()",
        "s_waitcnt(1)",
        "schedule_barrier(b)",
        "schedule_barrier(AMDScheduleBarrierMask.UNKNOWN)",
        "schedule_group_barrier(1, 0, 1)",
        "schedule_group_barrier(1, 2, b)",
        "schedule_group_barrier(1, 2)",
        "schedule_group_barrier(1, 2, size=3)",
    ],
)
def test_amd_import_refuses_unencodable_arguments(tmp_path, call):
    with pytest.raises(
        MojoImportRefused, match=call.partition("[")[0].partition("(")[0]
    ):
        _import(tmp_path, call, target="mojo")


@pytest.mark.parametrize(
    "call",
    [
        "s_waitcnt(0)",
        "s_waitcnt(63, 7, 16)",
        "s_waitcnt(true, 0, 0)",
        "s_waitcnt_barrier(-1, 0, 0)",
        "schedule_barrier(2048)",
        "schedule_barrier(1, 2)",
        "schedule_group_barrier(1, b, 0)",
        "schedule_group_barrier(1, 1, -1)",
        "schedule_group_barrier(1, 2147483648, 0)",
        "schedule_group_barrier(0, 2)",
    ],
)
def test_amd_target_requires_encodable_constants(tmp_path, call):
    text = f"shader Test {{ compute {{ void main() {{ int b = 1; {call}; }} }} }}"
    with pytest.raises(MojoRefusal, match=call.partition("(")[0]):
        _emit(tmp_path, text)
