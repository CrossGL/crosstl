"""A cast must carry the exponent and sign as well as the low bits."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import bit_queries, execution, gles_compute, lowering, probes
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _cast(language, name):
    scalar = "uint" if name == "uintBitsToFloat" else "int"
    group, shape, spelling = "common-functions", (3,), ""
    if name == "asfloat":
        group, shape = "hlsl", (2,)
    if name == "bit_cast":
        group, shape, spelling = "core", (), "bit_cast<int>"
    output = "int" if name == "bit_cast" else "float"
    signature = Signature(Type(output, shape), (Param(Type(scalar, shape)),))
    feature = Feature(
        language, "function", name, signature, group=group, spelling=spelling
    )
    return Result(feature, "input", "supported")


def _words(result, name, data):
    return bit_queries.prepare(
        result,
        "vulkan-lavapipe",
        (name,),
        (data,),
        execution.THREADS,
        execution.WORDS,
        execution._UNWRITTEN,
    )


@pytest.mark.parametrize(
    "language,name,buffer,width",
    [
        ("glsl", "intBitsToFloat", "iin", 3),
        ("glsl", "uintBitsToFloat", "uin", 3),
        ("slang", "asfloat", "iin", 2),
        ("slang", "bit_cast", "iin", 1),
    ],
)
def test_each_cast_lane_carries_the_original_word(language, name, buffer, width):
    result = _cast(language, name)
    data = execution.inputs(buffer)
    expected = _words(result, buffer, data)
    source = data.view(np.uint32)[: execution.THREADS + width - 1]
    if name == "bit_cast":
        assert {0x80000000, 0xFFFFFFFF} <= set(source)
    else:
        floats = source.view(np.float32)
        assert np.isfinite(floats).all()
        assert (np.abs(floats[floats != 0]) >= np.finfo(np.float32).tiny).all()
        words = set(source[: execution.THREADS])
        assert {0, 0x00800000, 0xFF7FFFFF, 0x41234567} <= words
        assert all(0x41234567 ^ (1 << i) in words for i in range(32))
    stride = 4 if width == 3 else width
    reference = np.full_like(expected, execution._UNWRITTEN)
    for lane in range(execution.THREADS):
        reference[lane * stride : lane * stride + width] = source[lane : lane + width]
    np.testing.assert_array_equal(expected, reference)


def test_unrelated_overloads_and_incompatible_buffers_keep_their_inputs():
    signed = _cast("glsl", "intBitsToFloat")
    unsigned = _cast("glsl", "uintBitsToFloat")
    slang = _cast("slang", "bit_cast")
    data = execution.inputs("iin")
    assert _words(unsigned, "iin", data) is None
    assert _words(unsigned, "uin", data) is None
    assert _words(signed, "uin", data) is None
    for other in (
        replace(signed.feature, signature=unsigned.feature.signature),
        replace(slang.feature, spelling="bit_cast<float>"),
        replace(_cast("slang", "asfloat").feature, language="hlsl", group="intrinsics"),
    ):
        assert _words(replace(signed, feature=other), "iin", data) is None
    np.testing.assert_array_equal(data, execution.inputs("iin"))


@pytest.mark.parametrize(
    "language,name,buffer,runtime",
    [
        ("glsl", "intBitsToFloat", "iin", "opengl-llvmpipe"),
        ("gles", "uintBitsToFloat", "uin", gles_compute.RUNTIME),
        ("slang", "asfloat", "iin", "vulkan-lavapipe"),
    ],
)
def test_clearing_the_sign_bit_is_visible(language, name, buffer, runtime, monkeypatch):
    if language == "gles":
        pytest.importorskip("moderngl")
        from tests.coverage.test_linking import _context

        if not _context("opengles"):
            pytest.skip("requires an OpenGL ES context")
    elif not lowering.can_lower(language):
        pytest.skip("requires the compiler and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    result = _cast(language, name)
    src = probes.build(result.feature, language).source
    read = f"{buffer}[i + 0u]"
    mask = "2147483647u" if buffer == "uin" else "2147483647"
    changed = src.replace(read, f"({read} & {mask})")
    assert changed != src
    cases = [
        replace(result, sources=pair)
        for pair in ((src, src), (src, changed), (changed, changed))
    ]
    (good, wrong, invalid), used = execution.run(cases, runtime, workers=1)
    if not used and language != "gles":
        pytest.skip("requires a software device")
    assert good.runtime == wrong.runtime == runtime
    assert good.outcome == "supported" and wrong.outcome == "wrong"
    assert execution.failure(wrong.detail) == execution.DIVERGED
    assert invalid.outcome == "supported" and not invalid.runtime
    assert "native bit query wrote" in invalid.unrun


def test_translated_arithmetic_cannot_make_a_cast_approximate(monkeypatch):
    if not all(lowering.can_lower(lang) for lang in ("slang", "glsl")):
        pytest.skip("requires Slang, glslang and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    result = replace(_cast("slang", "asfloat"), direction="pair", into="glsl")
    source = probes.build(result.feature, "slang").source
    target = replace(
        _cast("glsl", "intBitsToFloat").feature, signature=result.feature.signature
    )
    translated = probes.build(target, "glsl").source
    # The translated Sin instruction would allow the normal numerical tolerance.
    wrong = translated.replace(
        "outp[i] = r;", "outp[i] = r + vec2(sin(float(i) + 1.0) * 1e-7, 0.0);"
    )
    assert wrong != translated
    cases = [replace(result, sources=(source, code)) for code in (translated, wrong)]
    (good, bad), used = execution.run(cases, "vulkan-lavapipe", workers=1)
    if not used:
        pytest.skip("requires lavapipe")
    assert good.outcome == "supported" and good.runtime == "vulkan-lavapipe"
    assert bad.outcome == "wrong" and bad.runtime == good.runtime
    assert execution.failure(bad.detail) == execution.DIVERGED
