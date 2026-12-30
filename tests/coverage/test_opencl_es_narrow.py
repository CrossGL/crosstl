"""OpenCL's small integer operands promote before multiplication."""

import ctypes
import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution
from tools.coverage import gles_from_opencl as host
from tools.coverage import gles_opencl_squares as narrow
from tools.coverage import opencl_from_gles, pairs, probes, validators
from tools.coverage.model import DirectCompute, Feature, Result

_TYPES = {
    "int8": ("char", ctypes.c_int8),
    "uint8": ("uchar", ctypes.c_uint8),
    "int16": ("short", ctypes.c_int16),
    "uint16": ("ushort", ctypes.c_uint16),
    "integer-promotion": ("char", ctypes.c_int8),
}


def _members(name):
    if name == "integer-promotion":
        cl = Feature("opencl", "operator", name, None, "OpSConvert OpIMul")
    else:
        width = ctypes.sizeof(_TYPES[name][1]) * 8
        cl = Feature("opencl", "type", name, None, f"Capability.Int{width}")
    return cl, replace(cl, language="gles")


@pytest.mark.parametrize("name", _TYPES)
def test_promoted_product_and_explicit_truncation(name):
    cl, es = _members(name)
    assert host.matches(cl, es)
    assert not opencl_from_gles.matches(es, cl)
    for bad in (
        {"group": ""},
        {"category": "function"},
        {"target": "vulkan"},
        {"stage": "vertex"},
    ):
        assert not host.matches(replace(cl, **bad), es)
        assert not host.matches(cl, replace(es, **bad))
    src = probes.build(cl, "opencl").source
    row = Result(
        cl,
        "pair",
        "supported",
        into="gles",
        direct=DirectCompute(cl, src),
        sources=(src, "generated"),
    )
    assert host.accepts(row)
    assert not host.accepts(replace(row, storage_offset=1))
    for operand in ("iin[i+1u]", "iin[i]++", "(*&iin[i])"):
        changed = src.replace("iin[i]", operand)
        assert changed != src
        assert not host.accepts(replace(row, sources=(changed, row.sources[1])))
    kind = _TYPES[name][1]
    data, words = narrow.samples(name)
    values = data[: execution.THREADS].tolist()
    assert len(values) == len(words) == 64
    assert all(kind(x).value == x and x * x <= 2**31 - 1 for x in values)
    products = [x * x for x in values]
    converted = [kind(x).value for x in products]
    assert converted[0] != products[0] and converted[1] == products[1]
    if name == "uint16":
        assert max(values) == 46340
    exact = products if name == "integer-promotion" else converted
    np.testing.assert_array_equal(words, np.asarray(exact, np.float32).view(np.uint32))
    assert host._expected(cl, words)
    for k in (0, 63):
        broken = words.copy()
        broken[k] ^= 1
        assert not host._expected(cl, broken)


def _mutations(row):
    name = row.feature.name
    src, out = row.sources
    kind = _TYPES[name][0]
    if name == "integer-promotion":
        wrong = "float(bitfieldExtract(v * v, 0, 8))"
        faulty = src.replace("(float)(v * v)", "(float)((char)(v * v))")
    else:
        wrong = "float(v * v)"
        faulty = src.replace(f"(float)(({kind})(v * v))", "(float)(v * v)")
    store = next(line for line in out.splitlines() if "outp[i] = " in line)
    wrong = out.replace(store, f"    outp[i] = {wrong};")
    assert wrong != out and faulty != src
    for changed, expected in (
        (wrong, "Word 0:"),
        (out.replace(store, ""), "Word 0:"),
        (
            out.replace(store, store + " iin[i]++;"),
            execution._BROKEN["memory-corruption"],
        ),
        (out.replace("binding = 1", "binding = 3"), execution.REBOUND),
        (out.replace("iin[i]", "iin[i+1u]"), "unverified"),
    ):
        assert changed != out
        yield replace(row, sources=(src, changed)), expected
    yield (
        replace(
            row, direct=replace(row.direct, source=faulty), sources=(faulty, wrong)
        ),
        "native probe diverged",
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_integer_width_on_pocl_and_mesa_es():
    cases = []
    for name in _TYPES:
        cl, es = _members(name)
        raw = probes.build(cl, "opencl")
        assert validators.validate("opencl", raw.source, "compute", raw.entry).accepted
        row = pairs.run_pair(cl, "opencl", "gles", es)
        assert execution.executable(row) and row.sources[0] == raw.source, row
        cases.append((row, ""))
        cases.extend(_mutations(row))
    results, used = execution.run([row for row, _ in cases], ",".join(host.DEVICES))
    assert set(used) == set(host.DEVICES)
    assert len(results) == len(cases)
    for (_, expected), result in zip(cases, results):
        if expected in {"native probe diverged", "unverified"}:
            assert not result.runtime and expected in result.unrun, result
            if expected == "native probe diverged":
                assert "Word 0:" in result.unrun
        else:
            assert result.runtime == host.RUNTIME, result
            assert result.outcome == ("wrong" if expected else "supported"), result
            assert expected in result.detail, result
