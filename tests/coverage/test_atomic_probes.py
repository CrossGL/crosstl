"""Atomic probes: inputs that show swapped arguments and signs, and constructs that use the value a call returns."""

import numpy as np
import pytest

from tools.coverage import constructs, execution, probes, templates
from tools.coverage.model import Feature, Param, Signature, Type
from tools.coverage.templates import atomics

from .construct_grammar import GRAMMAR, construct_feature

FILL = np.uint32(execution._UNWRITTEN)


def _arguments(buffer, count):
    """The arguments the invocations of a probe pass: consecutive elements of its input from the invocation's own."""
    data = execution.inputs(buffer, atomic=True)
    return [data[k : k + execution.THREADS] for k in range(count)]


def test_only_atomic_inputs_hold_the_words_an_atomic_operation_needs():
    for buffer in ("fin", "iin", "uin"):
        plain = execution.inputs(buffer).view(np.uint32)
        atomic = execution.inputs(buffer, atomic=True).view(np.uint32)
        assert FILL not in plain
        assert (atomic[::8] == FILL).all()
        assert (plain == atomic).mean() >= 5 / 8, buffer
    assert np.isfinite(execution.inputs("fin", atomic=True)).all()


@pytest.mark.parametrize("buffer", ["fin", "iin", "uin"])
def test_a_compare_exchange_with_swapped_arguments_writes_other_words(buffer):
    expected, desired = (a.view(np.uint32) for a in _arguments(buffer, 2))
    right = np.where(expected == FILL, desired, FILL)
    swapped = np.where(desired == FILL, expected, FILL)
    assert (right != FILL).any() and (right == FILL).any()
    assert execution.difference(right, swapped)
    # With the inputs of the other probes neither finds the output's fill word, and both leave it.
    small = execution.inputs(buffer).view(np.uint32)
    assert FILL not in small


def test_atomic_minimum_and_maximum_keep_their_argument_in_some_invocations():
    signed, unsigned = _arguments("iin", 1)[0], _arguments("uin", 1)[0]
    fill = FILL.view(np.int32)
    for argument, element in ((signed, fill), (unsigned, FILL)):
        for keep in (np.minimum, np.maximum):
            kept = keep(argument, element)
            assert (kept != element).any() and (kept == element).any()


@pytest.mark.parametrize(
    "direction, atomic", [("inout", True), ("atomic", True), ("out", False)]
)
def test_a_signature_is_atomic_when_a_probe_works_on_the_output_element(
    direction, atomic
):
    integer = Type("int")
    signature = Signature(integer, (Param(integer, direction), Param(integer)))
    assert signature.atomic is atomic


@pytest.mark.parametrize("operands, atomic", [("inout", True), ("in", False)])
def test_a_run_gives_an_atomic_probe_the_atomic_inputs(monkeypatch, operands, atomic):
    integer = Type("int")
    feature = Feature(
        "metal",
        "function",
        "f",
        Signature(integer, (Param(integer, operands), Param(integer))),
    )
    asked = []

    class Asked(Exception):
        pass

    def inputs(buffer, atomic=False):
        asked.append((buffer, atomic))
        raise Asked

    monkeypatch.setattr(execution, "inputs", inputs)
    source = "kernel void probe(device int* iin [[buffer(0)]]) { iin[i]; }"
    result = execution.Result(feature, "output", "supported", sources=(source, source))
    with pytest.raises(Asked):
        execution._execute("metal", [(0, result)], {}, None, False)
    assert asked == [("iin", atomic)]


def test_every_language_with_workgroup_memory_has_the_atomic_constructs():
    listing = {
        name: {
            language
            for language in templates.TEMPLATES
            if name in {f.name for f in constructs.features(language, GRAMMAR)}
        }
        for name in atomics.NAMES
    }
    compute = set(templates.TEMPLATES) - {"webgl"}
    assert listing.pop("atomic-exchange") == compute - {"mojo"}
    assert all(languages == compute for languages in listing.values())


@pytest.mark.parametrize(
    "language, call",
    [
        ("glsl", "int a = atomicCompSwap(cell, 3, 20);"),
        ("hlsl", "InterlockedCompareExchange(cell, 3, 20, a);"),
        ("wgsl", "let a = atomicCompareExchangeWeak(&cell, 3, 20).old_value;"),
        ("cuda", "int a = atomicCAS(&cell, 3, 20);"),
        ("opencl", "int a = atomic_cmpxchg(&cell, 3, 20);"),
        # spirv-std takes the new value before the comparator.
        ("rust", "{ Semantics::NONE.bits() }>(cell, 20, 3) };"),
        ("mojo", "failure_ordering=Ordering.RELAXED](cell, a, 20)"),
        ("crossgl", "int a = atomicCompareExchange(cell, 3, 20);"),
    ],
)
def test_the_compare_exchange_probe_orders_its_arguments_as_the_language_does(
    language, call
):
    owner = "glsl" if language == "crossgl" else language
    feature = construct_feature(owner, "atomic-compare-exchange")
    assert call in probes.build(feature, language).source


def test_metal_reads_the_value_before_from_the_expected_one():
    feature = construct_feature("metal", "atomic-compare-exchange")
    source = probes.build(feature, "metal").source
    assert (
        "int a = 3;\n    atomic_compare_exchange_weak_explicit(&cell, &a, 20, "
        in source
    )


def test_the_atomic_constructs_tell_the_value_before_from_the_value_after():
    n = execution.inputs("iin")[: execution.THREADS]
    before, after = n * 100 + n + 5, (n + 5) * 100 + n + 5
    assert (before != after).all()

    start = n & 3
    stored = np.where(start == 3, 20, start)
    swapped = np.where(start == 20, 3, start)
    right = start * 100 + stored
    assert (right != start * 100 + swapped).any() and (stored != start).any()
    assert (right != stored * 100 + stored).any()

    start = n - 8
    signed = np.maximum(start, -3)
    word = np.uint32(2**32 - 3)
    unsigned = np.maximum(start.view(np.uint32), word).view(np.int32)
    assert (signed != unsigned).any() and (signed != start).any()
