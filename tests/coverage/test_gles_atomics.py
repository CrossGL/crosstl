"""Run deterministic unsigned storage updates in the OpenGL ES driver."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, gles_atomics, gles_compute, probes, runner
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _row(name="atomicAdd"):
    word = Type("uint")
    inputs = 2 if name == "atomicCompSwap" else 1
    signature = Signature(word, (Param(word, "inout"),) + (Param(word),) * inputs)
    feature = Feature("gles", "function", name, signature, crossgl=name)
    native = probes.build(feature, "gles").source
    return Result(feature, "output", "supported", sources=(native, native))


def _run(cases):
    pytest.importorskip("moderngl")
    from tests.coverage.test_linking import _context

    if not _context("opengles"):
        pytest.skip("EGL cannot make an OpenGL ES context here")
    results, used = execution.run(cases, gles_compute.RUNTIME, workers=1)
    assert used == [gles_compute.RUNTIME]
    return results


def test_only_known_unsigned_operations_in_private_slots_are_dispatched():
    case = _row()
    assert execution.executable(case)
    source = case.sources[0]
    for before, after in (
        ("binding = 0", "binding = 1"),
        ("local_size_x = 1", "local_size_x = 2"),
        ("uint uin", "int uin"),
        ("uint outp", "int outp"),
        ("outp[i]", "outp[0]"),
        ("outp[i]", "outp[i + 1u]"),
        ("outp[i]", "uin[i]"),
        ("i + 0u", "i + 80u"),
        ("atomicAdd", "atomicMin"),
        ("atomicAdd(outp[i], a1);", ""),
        ("atomicAdd(", "barrier(); atomicAdd("),
        ("void main", "shared int cell; void main"),
        ("void main", "buffer Spare {uint other[];}; void main"),
        ("void main", "#define atomicAdd atomicOr\nvoid main"),
    ):
        bad = source.replace(before, after)
        assert bad != source
        assert not execution.executable(replace(case, sources=(bad, bad)))


def test_unsigned_wraparound_ordering_and_conditional_updates():
    high = 0xFFFFFFFF
    old = np.array([high, 1, 2], np.uint32)
    data = np.array([high, high, 2, 3], np.uint32)
    for name, expected in (
        ("atomicAdd", [high - 1, 0, 4]),
        ("atomicMin", [high, 1, 2]),
        ("atomicMax", [high, high, 2]),
        ("atomicCompSwap", [high, 1, 3]),
    ):
        result = gles_atomics.expected(name, data, old)
        assert result.dtype == np.uint32
        assert result.tolist() == expected


def test_generated_atomic_updates_in_both_directions():
    cases = []
    for name in sorted(gles_atomics.OPERATIONS):
        case = _row(name)
        native = probes.build(case.feature, "gles")
        crossgl = probes.build(case.feature, "crossgl")
        imported = runner.translate(
            native.source, native.suffix, "cgl", runner.INPUT_BACKENDS["gles"]
        )
        for direction, program in (("input", imported), ("output", crossgl.source)):
            emitted = runner.translate(program, ".cgl", "gles", "cgl")
            cases.append(
                replace(case, direction=direction, sources=(native.source, emitted))
            )
    for result in _run(cases):
        assert (
            result.runtime == gles_compute.RUNTIME and result.outcome == "supported"
        ), result


def test_invalid_reference_cannot_confirm_a_translation_and_dropped_updates_diverge():
    case = _row("atomicCompSwap")
    native = case.sources[0]
    swapped = native.replace(", a1, a2);", ", a2, a1);")
    missing = native.replace("atomicCompSwap(outp[i], a1, a2);", "")
    shifted = native.replace("i + 0u", "i + 1u")
    results = _run(
        [
            replace(case, sources=(native, swapped)),
            replace(case, sources=(native, missing)),
            replace(case, sources=(shifted, shifted)),
        ]
    )
    first, second, invalid = results
    for wrong in (first, second):
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
    assert not invalid.runtime and "native atomic update" in invalid.unrun
