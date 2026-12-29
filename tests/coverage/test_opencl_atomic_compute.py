"""Each PoCL work-item owns its signed atomic slot and any separate readback."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from tools.coverage import execution, features, opencl_atomics
from tools.coverage import opencl_compute as host
from tools.coverage import runner
from tools.coverage.model import Feature, Result, Type

CALL = "    atom_add(&outp[i], a1);\n"
SOURCE = """__kernel __attribute__((reqd_work_group_size(1, 1, 1))) void probe(__global int* iin, __global int* outp) {
    uint i = get_global_id(0);
    int a1 = iin[i + 0u];
    atom_add(&outp[i], a1);
}
"""


def row(native=SOURCE, translation=SOURCE, name="atom_add", group="atomic"):
    feature = Feature("opencl", "function", name, None, group=group)
    return Result(feature, "output", "supported", sources=(native, translation))


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("1, 1, 1", "2, 1, 1"),
        SOURCE.replace("outp[i]", "outp[0]"),
        SOURCE.replace("outp[i]", "outp[i + 1u]"),
        SOURCE.replace("int* outp", "uint* outp"),
        SOURCE.replace("int* iin", "int2* iin"),
        SOURCE.replace("iin[i + 0u]", "iin[i + 2u]"),
        SOURCE.replace(CALL, "    ++i;\n" + CALL),
        SOURCE.replace(CALL, "    barrier(CLK_LOCAL_MEM_FENCE);\n" + CALL),
        SOURCE.replace(CALL, CALL + CALL),
        SOURCE.replace(CALL, "    helper(&outp[i]);\n"),
    ],
)
def test_unproved_atomic_storage_and_execution_stay_unmeasured(source):
    assert not execution.executable(row(native=source))
    assert not execution.executable(row(translation=source))


def test_require_one_native_update_but_still_measure_a_dropped_translation():
    dropped = SOURCE.replace(CALL, "")
    assert not execution.executable(row(native=dropped))
    assert execution.executable(row(translation=dropped))
    assert not execution.executable(row(native=SOURCE.replace("atom_add", "atom_sub")))


@pytest.mark.parametrize(
    "name",
    [
        "atomic_flag_clear",
        "atomic_compare_exchange_weak",
        "atomic_load",
        "atomic_work_item_fence",
    ],
)
def test_only_operations_with_observable_deterministic_updates(name):
    source = SOURCE.replace("atom_add", name).replace("int* outp", "atomic_int* outp")
    assert not execution.executable(row(source, source, name, "c11-atomic"))


def test_counterpart_requires_identical_reads_and_signed_word_storage():
    feature = Feature(
        "opencl", "function", "atomic_fetch_add", None, group="c11-atomic"
    )
    native = ("int", f"-> atomic {Type('int', opaque='atomic_int')!r}")
    stored = ("int", f"-> atomic {Type('int')!r}")
    assert opencl_atomics.same_storage(feature, native, stored)
    assert not opencl_atomics.same_storage(feature, native, ("float", stored[1]))
    assert not opencl_atomics.same_storage(
        feature, native, ("int", f"-> atomic {Type('uint')!r}")
    )
    assert not opencl_atomics.same_storage(
        feature, native, ("int", f"-> {Type('int')!r}")
    )
    assert not opencl_atomics.same_storage(
        feature, ("int", f"-> atomic {Type('int', opaque='atomic_flag')!r}"), stored
    )


def test_every_atomic_operation_has_an_observable_distinct_output():
    outputs = set()
    operations = {
        op for group in opencl_atomics.OPERATIONS.values() for op in group.values()
    }
    for operation in operations:
        initial = np.zeros(execution.THREADS, np.uint32)
        inputs, expected = opencl_atomics.prepare(operation, initial)
        assert bool(inputs) == (operation not in ("inc", "dec", "load"))
        if operation == "load":
            assert np.array_equal(initial, expected)
            assert not np.shares_memory(initial, expected)
        else:
            assert not np.array_equal(initial, expected)
        assert expected.dtype == np.uint32
        if operation == "cmpxchg":
            assert np.any(initial == expected)
        outputs.add(expected.tobytes())
    assert len(outputs) == len(operations)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires Clang and PoCL"
)
def test_atomic_rows_require_a_host_checked_reference_before_credit():
    changed = SOURCE.replace("atom_add", "atom_sub")
    missing = SOURCE.replace(CALL, "")
    no_update = SOURCE.replace(", a1);", ", 0);")
    bad_reference = SOURCE.replace(", a1);", ", 1);")
    cases = [
        row(),
        row(translation=changed),
        row(translation=missing),
        row(no_update, no_update),
        row(bad_reference, bad_reference),
    ]
    assert all(map(execution.executable, cases))
    checked, used = execution.run(cases, runtimes=host.RUNTIME, workers=1)
    assert used == [host.RUNTIME] and checked[0].runtime == host.RUNTIME
    for result in checked[1:3]:
        assert result.outcome == "wrong" and execution.DIVERGED in result.detail
    for result in checked[3:]:
        assert not result.runtime and "native atomic update" in result.unrun


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires Clang and PoCL"
)
def test_imported_and_emitted_signed_atomics_on_pocl():
    names = {
        "atom_dec",
        "atomic_sub",
        "atomic_fetch_and_explicit",
        "atomic_compare_exchange_strong",
    }
    cases = [
        run(feature, "opencl")
        for feature in features.load("opencl", offline=True)
        if feature.name in names
        for run in (runner.run_output, runner.run_input)
    ]
    assert len(cases) == 2 * len(names)
    checked, used = execution.run(cases, runtimes=host.RUNTIME, workers=1)
    assert used == [host.RUNTIME]
    for result in checked:
        assert result.outcome == "supported" and result.runtime == host.RUNTIME, result


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL"
)
def test_unverified_device_layout_never_starts_a_translation(monkeypatch):
    cl = pytest.importorskip("pyopencl")

    def unavailable(_context):
        raise cl.RuntimeError("incompatible word size")

    monkeypatch.setattr(opencl_atomics, "check_layout", unavailable)
    case = row()
    verdict = host._compare(
        SimpleNamespace(context=None),
        "atom_add",
        "atomic",
        case.sources,
        lambda: pytest.fail("unexpected dispatch"),
    )
    result = host._judge(case, verdict)
    assert (
        not result.runtime and "cannot verify the signed atomic layout" in result.unrun
    )
