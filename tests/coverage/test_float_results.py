"""Readbacks for both results of trigonometric and decomposition functions."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    features,
    float_results,
    gles_compute,
    lowering,
    probes,
    spirv_input,
)
from tools.coverage.model import VOID, Feature, Param, Result, Signature, Type
from tools.coverage.upstream import UpstreamError


def _row(language):
    pair = Type("float", (2,))
    feature = Feature(
        language,
        "function",
        "sincos",
        Signature(VOID, (Param(pair), Param(pair, "out"), Param(pair, "out"))),
        group="hlsl" if language == "slang" else "intrinsics",
        crossgl="sincos",
    )
    return Result(feature, "input", "supported")


@pytest.mark.parametrize("language", ["slang", "hlsl"])
def test_both_results_present_in_native_and_crossgl_buffers(language):
    f = _row(language).feature
    for target, kind in ((language, "float4"), ("crossgl", "vec4")):
        src = probes.build(f, target).source
        assert src.count("sincos(a0, a1, a2);") == 1
        assert f"outp[i] = {kind}(a1, a2);" in src
        baseline = probes.build(f, target, baseline=True).source
        assert "sincos" not in baseline
        assert f"outp[i] = {kind}(a0, a0);" in baseline


def test_only_the_native_pair_overload_and_single_float_input_have_a_reference():
    row = _row("hlsl")
    source = execution.inputs("fin")

    def prepare(r=row, device="vulkan-lavapipe", values=source):
        return float_results.prepare(r, device, ("fin",), (values,), execution.THREADS)

    expected = prepare()
    assert expected.name == "sincos"
    for other in (prepare(device="d3d12-warp"), prepare(_row("slang"))):
        assert expected.name == other.name
        np.testing.assert_array_equal(expected.vectors, other.vectors)
    assert prepare(_row("slang"), "d3d12-warp") is None
    assert prepare(replace(row, reference="hlsl")) is None
    assert prepare(replace(row, into="spirv"), "d3d12-warp") is None
    assert prepare(values=source.view(np.uint32)) is None
    assert prepare(values=source[: execution.THREADS]) is None
    for change in (
        {"language": "metal"},
        {"group": "other"},
        {"category": "operator"},
        {"stage": "vertex"},
        {"signature": None},
        {"counterpart": row.feature.signature},
    ):
        assert not float_results.accepts(replace(row.feature, **change))


def test_each_lane_is_finite_checked_and_followed_by_the_original_guard():
    row = _row("slang")
    source = execution.inputs("fin")
    source[:3] = [0.0, np.pi / 2, -np.pi / 2]
    expected = float_results.prepare(
        row, "vulkan-lavapipe", ("fin",), (source,), execution.THREADS
    )
    terms = expected.vectors.ravel()
    np.testing.assert_allclose(terms[:8], [0, 1, 1, 0, 1, -1, 0, 0], atol=1e-7)
    count = execution.THREADS * execution.WORDS
    guard = execution._UNWRITTEN
    values = np.full(count, guard, np.uint32)
    values[: len(terms)] = terms.astype(np.float32).view(np.uint32)

    def check(output):
        return float_results.check_native(
            expected, output, count, guard, execution._ROUNDING * execution._LARGEST_DOT
        )

    assert check(values) == (True, {})
    for output in (values[:-1], values.view(np.float32)):
        assert not check(output)[0]
    for lane in (0, 1, 2, 3, len(terms) - 1):
        for word in (guard, 0x7FC00000, 0x7F800000, 0x40000000):
            changed = values.copy()
            changed[lane] = word
            ok, reason = check(changed)
            assert not ok and f"word {lane}," in reason["reason"]
    values[-1] = 0
    assert not check(values)[0]


@pytest.mark.parametrize("language", ["hlsl", "slang"])
def test_swapping_or_losing_either_sincos_result_is_detected(language, monkeypatch):
    if not lowering.can_lower(language):
        pytest.skip("requires the source compiler and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    row = _row(language)
    source = probes.build(row.feature, language).source
    cases = [replace(row, sources=(source, source))]
    for pair in ("a2, a1", "a1, a1", "a2, a2"):
        changed = source.replace("float4(a1, a2)", f"float4({pair})")
        assert changed != source
        cases.extend(
            replace(row, sources=both)
            for both in ((source, changed), (changed, changed))
        )
    runtime = "vulkan-lavapipe"
    rows, used = execution.run(cases, runtime, workers=1)
    if not used:
        pytest.skip("no software device")
    assert used == [runtime] and len(rows) == 7
    assert rows[0].outcome == "supported" and rows[0].runtime == runtime
    for wrong, invalid in zip(rows[1::2], rows[2::2]):
        assert wrong.outcome == "wrong" and wrong.runtime == runtime
        assert invalid.outcome == "supported" and not invalid.runtime
        assert "native sincos wrote" in invalid.unrun


def _split(language, name):
    f3 = Type("float", (3,))
    second = Type("int", (3,)) if name == "frexp" else f3
    signature = Signature(f3, (Param(f3), Param(second, "out")))
    if language == "wgsl":
        return Feature(
            language,
            "function",
            name,
            Signature(Type.other(f"__{name}_result_vec3_f32"), (Param(f3),)),
            group="builtin functions",
            crossgl=name,
            counterpart=signature,
        )
    if language == "spirv":
        return Feature(
            language,
            "function",
            name.capitalize(),
            signature,
            group="glsl-std-450",
            crossgl=name,
        )
    return Feature(
        language, "function", name, signature, group="common-functions", crossgl=name
    )


@pytest.mark.parametrize("language", ["glsl", "gles", "wgsl", "spirv"])
def test_only_pinned_three_lane_decompositions_have_a_paired_output(language):
    try:
        catalog = {f.name: f for f in features.load(language, offline=True)}
    except UpstreamError:
        pytest.skip(f"the {language} feature sources are not cached")
    for name in ("frexp", "modf"):
        f = _split(language, name)
        assert catalog[f.name] == f
        assert float_results.accepts(f)
        for change in (
            {"stage": "fragment"},
            {"target": "vulkan"},
            {"spelling": "different"},
            {"name": "FrexpStruct"},
            {
                "signature": (
                    _split(language, "modf" if name == "frexp" else "frexp").signature
                )
            },
        ):
            assert not float_results.accepts(replace(f, **change))
        if language == "wgsl":
            assert not float_results.accepts(replace(f, counterpart=None))


@pytest.mark.parametrize("name", ["frexp", "modf"])
def test_both_parts_use_the_same_addresses_in_the_semantic_baseline(name):
    for language in ("glsl", "gles", "spirv", "wgsl"):
        feature = _split(language, name)
        native = (
            replace(feature, language="glsl", spelling=name)
            if language == "spirv"
            else feature
        )
        for f, target in ((native, native.language), (feature, "crossgl")):
            text = probes.build(f, target).source
            assert text.count(f"{name}(") == 1
            first, second = "r", "vec3(a1)" if name == "frexp" else "a1"
            if target == "wgsl":
                first = "pair.fract"
                second = "vec3<f32>(pair.exp)" if name == "frexp" else "pair.whole"
            assert f"outp[2u * i] = {first};" in text
            assert f"outp[2u * i + 1u] = {second};" in text
            baseline = probes.build(f, target, baseline=True).source
            assert f"{name}(" not in baseline
            assert "outp[2u * i] = a0;" in baseline
            assert "outp[2u * i + 1u] = a0;" in baseline


@pytest.mark.parametrize(
    "name,first,second",
    [
        ("frexp", [-0.875, 0.5, 0.5, 0.96875], [2, -2, 2, 3]),
        ("modf", [-0.5, 0.125, 0, 0.75], [-3, 0, 2, 7]),
    ],
)
def test_each_decomposition_lane_and_padding_word_is_checked_exactly(
    name, first, second
):
    values = np.array([-3.5, 0.125, 2, 7.75], dtype=np.float32)
    expected = float_results.parts(name, values, 2)
    assert expected.name == name
    np.testing.assert_array_equal(
        expected.vectors, [first[:3], second[:3], first[1:], second[1:]]
    )
    assert float_results.parts(name, values[:3], 2) is None
    assert float_results.parts(name, values.view(np.uint32), 2) is None
    sentinel = execution._UNWRITTEN
    words = np.full(18, sentinel, np.uint32)
    words[:16].reshape(-1, 4)[:, :3] = expected.vectors.astype(np.float32).view(
        np.uint32
    )

    def check(readback):
        return float_results.check_native(expected, readback, len(words), sentinel, 1.0)

    assert check(words) == (True, {})
    for index in range(len(words)):
        changed = words.copy()
        changed[index] ^= np.uint32(1)
        assert not check(changed)[0]


def test_decomposition_does_not_extend_the_es_host_to_other_interfaces():
    feature = _split("gles", "modf")
    source = probes.build(feature, "gles").source
    row = Result(feature, "input", "supported", sources=(source, source))
    assert gles_compute.accepts(row)
    for original, changed in (("vec3 outp", "vec4 outp"), ("float fin", "int fin")):
        mutated = source.replace(original, changed)
        assert source != mutated
        assert not gles_compute.accepts(replace(row, sources=(mutated, mutated)))
    assert not gles_compute.accepts(replace(row, into="glsl"))
    assert not gles_compute.accepts(replace(row, reference="gles"))


@pytest.mark.parametrize("language", ["glsl", "gles", "wgsl", "spirv"])
def test_a_lost_second_vector_is_detected_for_both_decompositions(
    language, monkeypatch
):
    if language == "gles":
        pytest.importorskip("moderngl")
        from tests.coverage.test_linking import _context

        if not _context("opengles"):
            pytest.skip("no OpenGL ES context")
    elif not lowering.can_lower("wgsl" if language == "wgsl" else "glsl"):
        pytest.skip("requires the source compiler and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    cases = []
    for name in ("frexp", "modf"):
        f = _split(language, name)
        if language == "spirv":
            text = spirv_input.build(f).source
            # Drop only the last output store. Keep the out-pointer call.
            before, store = text.rsplit("OpStore", 1)
            changed = before + store.split("\n", 1)[1]
        else:
            text = probes.build(f, language).source
            changed = (
                "\n".join(
                    line
                    for line in text.splitlines()
                    if "outp[2u * i + 1u]" not in line
                )
                + "\n"
            )
            assert "outp[2u * i + 1u]" in text
        assert text != changed
        cases.extend(
            Result(f, "input", "supported", sources=pair)
            for pair in ((text, text), (text, changed), (changed, changed))
        )
    device = {"glsl": "opengl-llvmpipe", "gles": "opengles-llvmpipe"}.get(
        language, "vulkan-lavapipe"
    )
    rows, used = execution.run(cases, device, workers=1)
    if not used:
        pytest.skip("no software device")
    assert used == [device] and len(rows) == 6
    for good, wrong, reference in zip(rows[::3], rows[1::3], rows[2::3]):
        assert good.outcome == "supported" and good.runtime == device
        assert wrong.outcome == "wrong" and wrong.runtime == device
        assert reference.outcome == "supported" and not reference.runtime
        assert f"native {good.feature.crossgl} wrote" in reference.unrun


def _two(language, name):
    pair = Type("float", (2,))
    second = Type("int", (2,)) if language == "slang" and name == "frexp" else pair
    return replace(
        _row(language).feature,
        name=name,
        crossgl=name,
        signature=Signature(pair, (Param(pair), Param(second, "out"))),
    )


@pytest.mark.parametrize("language", ["slang", "hlsl"])
def test_two_lane_decomposition_parameters_match_the_pinned_overloads(language):
    try:
        catalog = {f.name: f for f in features.load(language, offline=True)}
    except UpstreamError:
        pytest.skip(f"the {language} feature sources are not cached")
    for name in ("frexp", "modf"):
        f = _two(language, name)
        assert catalog[name] == f and float_results.accepts(f)
        for target, kind in ((language, "float"), ("crossgl", "vec")):
            source = probes.build(f, target).source
            second = "a1"
            if language == "slang" and name == "frexp":
                second = "(float2)a1" if target == "slang" else "vec2(a1)"
            assert f"outp[i] = {kind}4(r, {second});" in source
            assert source.count(f"{name}(") == 1
            base = probes.build(f, target, baseline=True).source
            assert f"{name}(" not in base and f"{kind}4(a0, a0)" in base
        if name == "frexp":
            other = "hlsl" if language == "slang" else "slang"
            assert not float_results.accepts(
                replace(f, signature=_two(other, name).signature)
            )


def test_only_dxil_can_drop_the_mantissa_sign_and_never_the_exponent_sign():
    f = _two("hlsl", "frexp")
    row = Result(f, "input", "supported")
    values = execution.inputs("fin")

    def prepare(runtime):
        return float_results.prepare(
            row, runtime, ("fin",), (values,), execution.THREADS
        )

    dxil = prepare("d3d12-warp")
    vk = prepare("vulkan-lavapipe")
    source = probes.build(f, "hlsl").source
    exact = execution.exact_words(f, "hlsl", source)
    assert execution.exact_words(f, "spirv", source) is None
    signed = exact.view(np.float32).reshape(-1, 4)
    np.testing.assert_array_equal(signed, dxil.vectors)
    np.testing.assert_array_equal(signed, vk.vectors)
    assert (signed[:, 2:] < 0).any()
    magnitude = signed.copy()
    magnitude[:, :2] = np.abs(magnitude[:, :2])

    def check(reference, words):
        bits = words.ravel().view(np.uint32)
        return float_results.check_native(
            reference, bits, len(bits), execution._UNWRITTEN
        )[0]

    assert check(dxil, magnitude) and check(dxil, signed)
    assert check(vk, signed) and not check(vk, magnitude)
    assert (
        execution.difference(magnitude.ravel().view(np.uint32), exact, exact=exact)
        == ""
    )
    mixed = signed.copy()
    row, column = np.argwhere(signed[:, :2] < 0)[0]
    mixed[row, column] *= -1
    assert not check(dxil, mixed)
    for lane in range(4):
        broken = signed.copy()
        broken[-1, lane] += 1
        assert not check(dxil, broken)
        assert execution.difference(
            magnitude.ravel().view(np.uint32),
            broken.ravel().view(np.uint32),
            exact=exact,
        )


@pytest.mark.parametrize("language", ["slang", "hlsl"])
def test_second_vector_must_come_from_the_call_on_vulkan(language, monkeypatch):
    if not lowering.can_lower(language):
        pytest.skip("requires the source compiler and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    cases = []
    for name in ("frexp", "modf"):
        f = _two(language, name)
        source = probes.build(f, language).source
        second = "(float2)a1" if language == "slang" and name == "frexp" else "a1"
        changed = source.replace(f"float4(r, {second})", "float4(r, r)")
        assert source != changed
        cases.extend(
            Result(f, "input", "supported", sources=pair)
            for pair in ((source, source), (source, changed), (changed, changed))
        )
    rows, used = execution.run(cases, "vulkan-lavapipe", workers=1)
    if not used:
        pytest.skip("no software device")
    assert used == ["vulkan-lavapipe"] and len(rows) == 6
    for good, wrong, broken in zip(rows[::3], rows[1::3], rows[2::3]):
        assert (
            good.runtime == wrong.runtime == "vulkan-lavapipe"
            and good.outcome == "supported"
        )
        assert wrong.outcome == "wrong"
        assert broken.outcome == "supported" and not broken.runtime
        assert f"native {good.feature.name} wrote" in broken.unrun
