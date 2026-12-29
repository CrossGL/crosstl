"""A legacy compare-and-swap returns the old word on both success and failure."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution
from tools.coverage import opencl_compute as host
from tools.coverage import probes, runner
from tools.coverage.model import Feature, Param, Result, Signature, Type


@pytest.fixture(params=("atom_cmpxchg", "atomic_cmpxchg"))
def swap(request):
    word = Type("int")
    return Feature(
        "opencl",
        "function",
        request.param,
        Signature(word, (Param(word, "inout"), Param(word), Param(word))),
        group="atomic",
        crossgl="atomicCompSwap",
    )


def test_pocl_checks_the_complete_helper_and_only_its_own_cell(swap):
    native = probes.build(swap, "opencl").source
    hub = probes.build(swap, "crossgl")
    assert f"int original = {swap.name}(&outp[i], a1, a2);" in native
    assert "int original = atomicCompSwap(outp[i], a1, a2);" in hub.source
    generated = runner.translate(hub.source, hub.suffix, "opencl", "cgl")
    row = Result(swap, "output", "supported", sources=(native, generated))
    assert execution.executable(row)
    assert execution.executable(replace(row, sources=(native, native)))
    header, entry = generated.split("__kernel ")
    assert "atomic_compare_exchange_strong_explicit" in header
    for changed in (
        generated.replace("volatile __global", "volatile __local"),
        generated.replace("atomic_int", "atomic_uint"),
        generated.replace("memory_scope_device", "memory_scope_work_group"),
        generated.replace("strong_explicit", "weak_explicit"),
        generated.replace("object, &expected", "object + 1, &expected"),
        generated.replace("return expected;", "return object[1];"),
        generated.replace("&outp[i]", "&outp[i + 1u]"),
        header + generated,
        "__kernel " + entry,
    ):
        assert changed != generated
        assert not execution.executable(replace(row, sources=(native, changed)))
    unrelated = replace(swap, name="atom_add")
    assert not execution.executable(replace(row, feature=unrelated))


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires Clang and PoCL"
)
def test_compare_swap_uses_the_helper_body_for_both_outcomes(swap):
    cases = []
    for translate in (runner.run_input, runner.run_output):
        row = translate(swap, "opencl")
        native, generated = row.sources
        cases.append(row)
        for changed in (
            generated.replace("return expected;", "return desired;"),
            generated.replace("&expected, desired,", "&expected, expected,"),
            generated.replace("a1, a2);", "a2, a1);"),
        ):
            assert changed != generated
            cases.append(replace(row, sources=(native, changed)))
    assert all(map(execution.executable, cases))
    checked, used = execution.run(cases, runtimes=host.RUNTIME, workers=1)
    assert used == [host.RUNTIME] and len(checked) == len(cases)
    for i in range(0, len(checked), 4):
        good, prior, kept, swapped = checked[i : i + 4]
        assert good.runtime == host.RUNTIME and good.outcome == "supported"
        for failure in (prior, kept, swapped):
            assert failure.outcome == "wrong" and failure.runtime == host.RUNTIME
        assert f"word {execution.THREADS}," in prior.detail
        assert "word 0," in kept.detail and "word 0," in swapped.detail
