"""Exercise signed OpenCL conversions outside binary32's exact integer range."""

import os
import re
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    opencl_compute,
    opencl_int_to_float,
    probes,
    runner,
)
from tools.coverage.features import opencl
from tools.coverage.model import Param, Result, Signature, Type

_NAMES = ["convert_float" + mode for mode in ("", "_rte", "_rtn", "_rtp", "_rtz")]
_HEADER = "// OpenCL v1.1/1.2/2.0 s6.2.3 - Explicit conversions\n" + "".join(
    f"float __ovld __cnfn {name}(int);\n" for name in _NAMES
)
_CATALOG = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(_HEADER)}


@pytest.mark.parametrize("name", _NAMES)
def test_exact_widening_reveals_the_adjacent_binary32_values(name):
    (values,), words = opencl_int_to_float.prepare(
        name, execution.THREADS + execution.SPAN
    )
    selected = set(map(int, values[: execution.THREADS]))
    assert selected.issuperset(range(16))
    assert {-(1 << 31), (1 << 31) - 1}.issubset(selected)
    assert values.dtype == np.int32 and words.dtype == np.uint32
    assert execution._UNWRITTEN not in words
    for exponent in range(24, 31):
        half = 1 << (exponent - 24)
        for multiple in (1, 3):
            tie = (1 << exponent) + multiple * half
            assert {tie, -tie}.issubset(selected)
    # Cross-check the integer oracle by adjusting a nearest conversion by
    # one representable float in the requested direction.
    nearest = values.astype(np.float32)
    back = nearest.astype(np.int64)
    expected = nearest.copy()
    if name.endswith(("_rtn", "_rtz")):
        down = (back > values) & ((values > 0) if name.endswith("_rtz") else True)
        expected[down] = np.nextafter(nearest[down], np.float32(-np.inf))
    if name.endswith(("_rtp", "_rtz")):
        up = (back < values) & ((values < 0) if name.endswith("_rtz") else True)
        expected[up] = np.nextafter(nearest[up], np.float32(np.inf))
    np.testing.assert_array_equal(words, expected.view(np.uint32))


@pytest.mark.parametrize("name", _NAMES)
def test_only_the_scalar_signed_overload_and_pure_helpers_run(name):
    f = _CATALOG[name]
    native = probes.build(f, "opencl").source
    hub = runner.translate(native, ".cl", "cgl", "opencl")
    generated = runner.translate(hub, ".cgl", "opencl", "cgl")
    row = Result(f, "input", "supported", sources=(native, generated))
    assert opencl_compute.accepts(row)
    for bad in (
        {"signature": Signature(Type("float"), (Param(Type("uint")),))},
        {"stage": "vertex"},
        {"spelling": "other"},
        {"crossgl": "wrong"},
        {"extension": "cl_khr_fp64"},
    ):
        assert not opencl_compute.accepts(replace(row, feature=replace(f, **bad)))
    assert not opencl_compute.accepts(
        replace(row, sources=(native.replace("int* iin", "uint* uin"), generated))
    )
    if name.endswith(("_rtn", "_rtp", "_rtz")):
        for expression in (
            "unknown(x)",
            "iin[0]",
            "*p",
            "x /* hidden */",
            "barrier(0)",
        ):
            changed = generated.replace("return rounded;", f"return {expression};")
            assert changed != generated
            assert not opencl_compute.accepts(replace(row, sources=(native, changed)))


def _wrong_mode(source, name):
    mode = "rtp" if name in ("convert_float", "convert_float_rte") else "rte"
    changed, replacements = re.subn(
        r"float r = .*;", f"float r = convert_float_{mode}(a0);", source
    )
    assert replacements == 1 and changed != source
    return changed


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_native_rounding_must_match_the_host_before_judging_either_direction():
    cases = []
    for name in _NAMES:
        for build in (runner.run_input, runner.run_output):
            row = build(_CATALOG[name], "opencl")
            assert row.outcome == "supported" and execution.executable(row)
            native, translated = row.sources
            bad = _wrong_mode(translated, name)
            cases.extend(
                (
                    row,
                    replace(row, sources=(native, bad)),
                    replace(row, sources=(_wrong_mode(native, name), bad)),
                )
            )
    rows, used = execution.run(cases, opencl_compute.RUNTIME, workers=1)
    assert used == [opencl_compute.RUNTIME] and len(rows) == len(cases)
    for ok, wrong, missing in zip(rows[::3], rows[1::3], rows[2::3]):
        assert ok.runtime == wrong.runtime == opencl_compute.RUNTIME
        assert ok.outcome == "supported" and wrong.outcome == "wrong"
        assert execution.DIVERGED in wrong.detail
        assert missing.outcome == "supported" and not missing.runtime
        assert opencl_int_to_float.MISMATCH in missing.unrun
