"""Both sides of each comparison and the ties must be observable."""

from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runner
from tools.coverage import execution, lowering, probes, scalar_operators, validators
from tools.coverage.model import Result, Signature, Type

from .construct_grammar import construct_feature


@pytest.fixture(scope="module")
def healthy_controls():
    # A feature can have several mutations of the same original program.
    # Keep only a successful original-vs-original result, local to this worker.
    return {}


def _flags(name, samples):
    s = samples - 8
    if name == "signed-comparison":
        return s < 3, s >= -2, s == 4, s != 0
    if name == "unsigned-comparison":
        u = s.astype(np.uint32)
        return u < 4, u >= 0x80000000, u > 5, u <= 2
    f = s.astype(np.float32) * 0.5
    return f < 0.5, f >= 1.0, f == 1.5, f != -2.0


@pytest.mark.parametrize(
    "name,thresholds",
    [
        ("signed-comparison", (3, -2, 4, 0)),
        ("unsigned-comparison", (4, -(1 << 31), 5, 2)),
        ("float-comparison", (1, 2, 3, -4)),
    ],
)
def test_every_threshold_is_hit_without_changing_any_expected_mask(name, thresholds):
    feature = construct_feature("hlsl", name)
    data = execution.probe_inputs(feature, "iin")
    count = execution.THREADS
    before = execution.inputs("iin")[:count]
    samples = data[:count]
    assert set(thresholds).issubset(samples.astype(np.int64) - 8)
    flags = np.asarray(_flags(name, samples))
    assert np.all(flags.any(axis=1)) and np.all((~flags).any(axis=1))
    np.testing.assert_array_equal(flags, _flags(name, before))
    if name == "float-comparison":
        np.testing.assert_array_equal(flags[0], (before - 8) * 0.5 < 0.25)
    words, operation, active, _ = scalar_operators.reference(
        name, data, count, execution.WORDS, execution._UNWRITTEN
    )
    assert operation == name and active == count
    expected = np.dot([1, 2, 4, 8], flags).astype(np.float32)
    np.testing.assert_array_equal(words[:count], expected.view(np.uint32))
    assert len(words) == count * execution.WORDS
    assert np.all(words[count:] == execution._UNWRITTEN)


def test_no_input_changes_for_other_resources_or_nonmatching_probes():
    feature = construct_feature("glsl", "unsigned-comparison")
    for buffer in ("fin", "uin"):
        np.testing.assert_array_equal(
            execution.probe_inputs(feature, buffer), execution.inputs(buffer)
        )
    for changes in (
        dict(category="function"),
        dict(stage="fragment"),
        dict(signature=Signature(Type("bool"), ())),
        dict(target="vulkan"),
        dict(name="integer-division"),
    ):
        altered = replace(feature, **changes)
        assert not scalar_operators.accepts(altered)
        np.testing.assert_array_equal(
            execution.probe_inputs(altered, "iin"), execution.inputs("iin")
        )


def test_reference_fingerprint_requires_the_same_shader_inputs_and_expected_words(
    monkeypatch,
):
    data = execution.inputs("iin")

    def rule(source="source", module="module", inputs=data):
        return scalar_operators.reference(
            "signed-comparison",
            inputs,
            execution.THREADS,
            execution.WORDS,
            execution._UNWRITTEN,
            native=(source, module),
        )[-1]

    original = rule()
    assert rule() == original
    assert rule("changed") != original
    assert rule(module="changed") != original
    assert rule("sourcem", "odule") != original
    # An unused word changes the upload but not the expected predicates.
    changed = data.copy()
    changed[-1] += 1
    assert rule(inputs=changed) != original
    expected = scalar_operators.expected("signed-comparison", data, execution.THREADS)
    expected[-1] ^= 1
    monkeypatch.setattr(scalar_operators, "expected", lambda *_: expected)
    assert rule() != original


@pytest.mark.parametrize("language", ["glsl", "hlsl", "rust", "mojo", "wgsl"])
def test_comparison_constant_is_reachable_in_both_directions(language):
    feature = construct_feature(language, "float-comparison")
    for dialect in (language, "crossgl"):
        source = probes.build(feature, dialect).source
        assert "f < 0.5" in source


@pytest.mark.parametrize(
    "name,old,new",
    [
        ("signed-comparison", "a < 3", "a <= 3"),
        # Bit one of masked was invisible after OR with the XOR result.
        ("bitwise-logic", "a & 6", "a & 4"),
        ("bitwise-logic", "a ^ 5", "(a ^ 5) & 255"),
        ("bitwise-logic", "~a", "~(a & 255)"),
        ("bitwise-logic", "masked | flipped", "masked ^ flipped"),
        # Neither a middle bit of c nor a common error in b and d affects
        # the original unsigned-negation summary.
        ("unsigned-negation", "-(a + 1u) + 5u", "(-(a + 1u) + 5u) ^ 16u"),
        ("unsigned-negation", "uint d = ~a + 1u", "b ^= 16u; uint d = (~a + 1u) ^ 16u"),
        ("unsigned-negation", "~a + 1u", "(~a + 1u) ^ 16u"),
        ("unsigned-comparison", "a >= 2147483648u", "a > 2147483648u"),
        ("float-comparison", "f < 0.5", "f <= 0.5"),
        ("unsigned-division", "a / 3u", "uint(int(a) / 3)"),
        ("unsigned-division", "a % 5u", "uint(int(a) % 5)"),
        ("unsigned-division", "a / 3u", "((a / 3u) & 0x3fffffffu)"),
        ("unsigned-division", "uint(iin[i])", "(uint(iin[i]) & 255u)"),
        ("unsigned-shift", "a >> 28u", "8u"),
        ("unsigned-shift", "a >> 28u", "(a & 0xbfffffffu) >> 28u"),
        ("unsigned-shift", "uint(iin[i]) <<", "(uint(iin[i]) & 0xfffffu) <<"),
        ("integer-to-float", "float(uint(iin[i]))", "float(iin[i])"),
        (
            "integer-to-float",
            "float(uint(iin[i]))",
            "float(uint(iin[i]) & 0x7fffffffu)",
        ),
        ("integer-to-float", "float(a)", "float(uint(a))"),
        # Change only the low mantissa bit of the first upper-range result.
        (
            "integer-to-float",
            "float(uint(iin[i]))",
            "float(uint(iin[i]) - (iin[i] == -512 ? 256u : 0u))",
        ),
    ],
)
def test_hlsl_wrong_operator_requires_a_good_reference(
    monkeypatch, healthy_controls, name, old, new
):
    if not validators.available("spirv") or not lowering.can_lower("hlsl"):
        pytest.skip("requires DXC and SPIR-V tools")
    device = "vulkan-lavapipe"
    if not runner.select_runtimes(device, ["spirv"])["spirv"][0][1].available:
        pytest.skip("requires the software Vulkan device")
    monkeypatch.delenv(execution.executed.EXECUTIONS, raising=False)
    feature = construct_feature("hlsl", name)
    original = probes.build(feature, "hlsl").source
    altered = original.replace(old, new)
    assert original != altered
    cases = [
        Result(feature, "input", "supported", sources=(native, translated))
        for native in (original, altered)
        for translated in (original, altered)
    ]
    key = (device, feature, original)
    good = healthy_controls.get(key)
    # Always compile and dispatch every pair containing an altered shader.
    results, used = execution.run(
        cases if good is None else cases[1:], device, workers=1
    )
    assert used == [device]
    if good is not None:
        results = [good, *results]
    good, wrong, bad_reference, both_wrong = results
    assert good.runtime == wrong.runtime == device
    assert good.outcome == "supported" and wrong.outcome == "wrong"
    healthy_controls[key] = good
    for broken in (bad_reference, both_wrong):
        assert broken.outcome == "supported" and not broken.runtime
        assert "its native probe diverged from the expected output" in broken.unrun
        rule = {
            "bitwise-logic": "bitwise intermediates",
            "unsigned-negation": "unsigned negations",
            "unsigned-division": "unsigned quotient and remainder",
            "unsigned-shift": "unsigned shifts",
            "integer-to-float": "signed and unsigned integer conversions",
        }.get(name, "comparison mask")
        assert name in broken.unrun and rule in broken.unrun
        if name == "unsigned-division":
            assert "word 3," in broken.unrun
