"""Exercise high bits and signed inputs that small integers alone cannot distinguish."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import bit_queries, execution, lowering, probes
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _result(language, name):
    width = 2 if language in ("hlsl", "slang") else 3
    group = {
        "glsl": "integer-functions",
        "gles": "integer-functions",
        "wgsl": "builtin functions",
        "hlsl": "intrinsics",
        "slang": "hlsl",
    }[language]
    signed = Type("int", (width,))
    unsigned = name in ("countbits", "firstbithigh", "firstbitlow")
    signature = Signature(
        Type("uint", (width,)) if unsigned else signed, (Param(signed),)
    )
    return Result(
        Feature(language, "function", name, signature, group=group, crossgl=name),
        "input",
        "supported",
    )


def _prepare(result, source, runtime="vulkan-lavapipe", names=("iin",)):
    return bit_queries.prepare(
        result,
        runtime,
        names,
        (source,),
        execution.THREADS,
        execution.WORDS,
        execution._UNWRITTEN,
    )


@pytest.mark.parametrize(
    "language,name,expected",
    [
        ("glsl", "findMSB", (-1, -1, 30, 30, 24)),
        ("hlsl", "firstbithigh", (-1, -1, 30, 30, 24)),
        ("wgsl", "firstLeadingBit", (-1, -1, 30, 30, 24)),
        ("glsl", "findLSB", (-1, 0, 31, 0, 0)),
        ("slang", "firstbitlow", (-1, 0, 31, 0, 0)),
        ("wgsl", "firstTrailingBit", (-1, 0, 31, 0, 0)),
        ("wgsl", "countTrailingZeros", (32, 0, 31, 0, 0)),
        ("wgsl", "countLeadingZeros", (32, 0, 0, 1, 7)),
        ("glsl", "bitCount", (0, 32, 1, 31, 12)),
        ("hlsl", "countbits", (0, 32, 1, 31, 12)),
        ("wgsl", "countOneBits", (0, 32, 1, 31, 12)),
        ("glsl", "bitfieldReverse", (0, -1, 1, 0xFFFFFFFE, 0xE6A2C480)),
        ("slang", "reversebits", (0, -1, 1, 0xFFFFFFFE, 0xE6A2C480)),
        ("wgsl", "reverseBits", (0, -1, 1, 0xFFFFFFFE, 0xE6A2C480)),
    ],
)
def test_zero_sign_and_mixed_bits_are_checked_in_each_lane(language, name, expected):
    result = _result(language, name)
    source = execution.inputs("iin")
    words = _prepare(result, source)
    width = result.feature.signature.result.shape[0]
    stride = 2 if width == 2 else 4
    active = source.view(np.uint32)[: execution.THREADS]
    assert {1 << i for i in range(32)} <= set(active)
    first = dict(zip((0, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 0x01234567), expected))
    assert set(first) <= set(active)
    for i, value in enumerate(active):
        if value in first:
            assert words[i * stride] == first[value] & 0xFFFFFFFF
        for lane in range(1, width):
            if i >= lane:
                assert words[(i - lane) * stride + lane] == words[i * stride]
    if width == 3:
        assert np.all(words[3 : execution.THREADS * stride : 4] == execution._UNWRITTEN)
    assert np.all(words[execution.THREADS * stride :] == execution._UNWRITTEN)


def test_only_direct_compatible_probes_receive_new_inputs():
    result = _result("hlsl", "firstbithigh")
    feature = result.feature
    data = execution.inputs("iin")
    for other in (
        replace(result, reference="hlsl"),
        replace(result, feature=replace(feature, stage="fragment")),
        replace(result, feature=replace(feature, signature=None)),
        replace(result, feature=replace(feature, group="unrelated")),
        replace(result, feature=replace(feature, spelling="another")),
    ):
        assert _prepare(other, data) is None
    for runtime in ("d3d12-warp", "opengl-llvmpipe", "webgpu-vulkan", ""):
        assert _prepare(result, data, runtime) is None
    assert _prepare(result, data, names=("iin", "uin")) is None
    assert _prepare(result, data.view(np.uint32)) is None
    assert _prepare(result, data[: execution.THREADS]) is None
    np.testing.assert_array_equal(data, execution.inputs("iin"))


def test_es_uses_the_vulkan_reference_only_for_pairs():
    result = _result("gles", "bitCount")
    data = execution.inputs("iin")
    assert _prepare(result, data) is None
    pair = replace(result, direction="pair", into="glsl")
    assert _prepare(pair, data, "opengles-llvmpipe") is None
    assert _prepare(pair, data) is not None


def test_es_rows_require_the_signed_vector_probe():
    result = _result("gles", "findMSB")
    feature = result.feature
    src = probes.build(feature, "gles").source
    result = replace(result, sources=(src, src))
    assert execution.executable(result)
    for other in (
        replace(result, reference="gles"),
        replace(result, feature=replace(feature, signature=None)),
        replace(result, feature=replace(feature, group="other")),
        replace(result, feature=replace(feature, counterpart=feature.signature)),
        replace(result, feature=replace(feature, target="vulkan")),
        replace(result, sources=(src.replace("int iin", "uint iin"), src)),
        replace(result, sources=(src.replace("ivec3 outp", "ivec2 outp"), src)),
    ):
        assert not execution.executable(other)
    data = execution.inputs("iin")
    words = bit_queries.es_words(
        feature.name, data, execution.THREADS, execution._UNWRITTEN
    )
    pair = replace(result, into="glsl", direction="pair")
    source = execution.inputs("iin")
    expected = _prepare(pair, source)
    np.testing.assert_array_equal(source, data)
    np.testing.assert_array_equal(words, expected[: execution.THREADS * 4])


def test_es_host_checks_each_signed_query_before_comparing(monkeypatch):
    pytest.importorskip("moderngl")
    from tests.coverage.test_linking import _context
    from tools.coverage import gles_compute

    if not _context("opengles"):
        pytest.skip("EGL cannot make an OpenGL ES context here")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    cases = []
    for name in ("bitCount", "bitfieldReverse", "findLSB", "findMSB"):
        result = _result("gles", name)
        src = probes.build(result.feature, "gles").source
        masked = src.replace("iin[i + 0u]", "(iin[i + 0u] & 15)")
        assert masked != src
        cases.extend(
            replace(result, sources=pair)
            for pair in ((src, src), (src, masked), (masked, masked))
        )
    device = gles_compute.RUNTIME
    rows, used = execution.run(cases, device, workers=1)
    assert used == [device]
    assert len(rows) == 12 and all(row.linked == device for row in rows)
    for original, wrong, invalid in zip(rows[::3], rows[1::3], rows[2::3]):
        assert original.outcome == "supported" and original.runtime == device
        assert wrong.outcome == "wrong" and wrong.runtime == device
        assert "Output word" in wrong.detail
        assert invalid.outcome == "supported" and not invalid.runtime
        assert "native bit query wrote" in invalid.unrun


def test_native_words_and_their_padding_require_a_complete_readback():
    words = _prepare(
        _result("glsl", "bitCount"), execution.inputs("iin"), "opengl-llvmpipe"
    )
    assert bit_queries.check_native(words, words.copy()) == (True, {})
    for wrong in (words[:-1], words.view(np.int32)):
        ok, detail = bit_queries.check_native(words, wrong)
        assert not ok and "incomplete" in detail["reason"]
    for index in (0, 2, 3, len(words) - 1):
        wrong = words.copy()
        wrong[index] ^= np.uint32(1)
        ok, detail = bit_queries.check_native(words, wrong)
        assert not ok and f"word {index}," in detail["reason"]


@pytest.mark.parametrize(
    "language,name",
    [
        ("glsl", "findMSB"),
        ("hlsl", "countbits"),
        ("slang", "firstbitlow"),
        ("wgsl", "reverseBits"),
    ],
)
def test_dropping_the_upper_bits_no_longer_passes(language, name, monkeypatch):
    if not lowering.can_lower(language):
        pytest.skip("requires the source compiler and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    result = _result(language, name)
    src = probes.build(result.feature, language).source
    masked = src.replace("iin[i + 0u]", "(iin[i + 0u] & 15)")
    assert masked != src
    cases = [
        replace(result, sources=pair)
        for pair in ((src, src), (src, masked), (masked, src))
    ]
    runtime = "opengl-llvmpipe" if language == "glsl" else "vulkan-lavapipe"
    (good, wrong, reference), used = execution.run(cases, runtime, workers=1)
    if not used:
        pytest.skip("no software device")
    assert good.runtime == runtime and good.outcome == "supported"
    assert wrong.runtime == runtime and wrong.outcome == "wrong"
    assert "output words differ" in wrong.detail
    assert reference.outcome == "supported" and not reference.runtime
    assert "native bit query wrote" in reference.unrun
