"""Bit-field probes distinguish the value, offset and count in every checked layout."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import bit_queries, execution, features, lowering, probes
from tools.coverage.model import Feature, Param, Result, Signature, Type
from tools.coverage.upstream import UpstreamError


def _feature(language, insert=False, unsigned=False):
    value = Type("uint" if unsigned else "int", () if language == "slang" else (3,))
    params = (Param(value),) * (2 if insert else 1)
    crossgl = "bitfieldInsert" if insert else "bitfieldExtract"
    if language in ("slang", "wgsl"):
        params += (Param(Type("uint")),) * 2
    else:
        params += (Param(Type("int"), "const"), Param(Type("int")))
    if language == "spirv":
        group = "core-bit"
        extract = "OpBitFieldUExtract" if unsigned else "OpBitFieldSExtract"
        name = "OpBitFieldInsert" if insert else extract
    elif language == "wgsl":
        group, name = "builtin functions", "insertBits" if insert else "extractBits"
    else:
        group, name = "core" if language == "slang" else "integer-functions", crossgl
    return Feature(
        language,
        "function",
        name,
        Signature(value, params),
        group=group,
        crossgl=crossgl,
        spelling=crossgl if language == "spirv" else "",
    )


@pytest.mark.parametrize("language", ["glsl", "gles", "spirv", "wgsl", "slang"])
def test_signatures_match_the_pinned_operations(language):
    try:
        catalog = {f.name: f for f in features.load(language, offline=True)}
    except UpstreamError:
        pytest.skip(f"the {language} feature sources are not cached")
    cases = [_feature(language), _feature(language, True)]
    if language == "spirv":
        cases.append(_feature(language, unsigned=True))
    for f in cases:
        assert catalog[f.name] == f


def _prepare(result, names, data, runtime="vulkan-lavapipe"):
    return bit_queries.prepare(
        result,
        runtime,
        names,
        data,
        execution.THREADS,
        execution.WORDS,
        execution._UNWRITTEN,
    )


@pytest.mark.parametrize("language", ["glsl", "gles", "spirv"])
@pytest.mark.parametrize("insert", [False, True])
def test_zero_offset_preserves_signed_fields_and_padding(language, insert):
    feature = _feature(language, insert)
    row = Result(feature, "input", "supported")
    result = replace(row, direction="pair", into="slang") if language == "gles" else row
    data = execution.inputs("iin")
    words = _prepare(result, ("iin",), (data,))
    start = 6 if insert else 3
    counts = data[start : start + execution.THREADS]
    assert list(counts[:4]) == [32, 31, 1, 0]
    assert np.all((0 <= counts) & (counts <= 32))
    if insert:
        assert list(words[:3]) == [0x01234567, 0xFEDCBA98, 0x55555555]
        assert words[4] == 0x7EDCBA98
        assert words[12] == data[3]
    else:
        assert list(words[:3]) == [0x80000000, 0x7FFFFFFF, 0x89ABCDEF]
        assert list(words[4:13:4]) == [0xFFFFFFFF, 0xFFFFFFFF, 0]
    end = execution.THREADS * 4
    assert np.all(words[3:end:4] == execution._UNWRITTEN)
    assert np.all(words[end:] == execution._UNWRITTEN)
    if language == "gles":
        assert bit_queries.es_row(row)
        native = execution.inputs("iin")
        direct = bit_queries.es_words(
            feature.name, native, execution.THREADS, execution._UNWRITTEN
        )
        np.testing.assert_array_equal(data, native)
        np.testing.assert_array_equal(words[:end], direct)


def test_unsigned_spirv_has_separate_value_and_count_buffers():
    row = Result(_feature("spirv", unsigned=True), "output", "supported")
    names = ("iin", "uin")
    counts, values = map(execution.inputs, names)
    words = _prepare(row, names, (counts, values))
    assert values[0] == 0x80000000
    assert list(counts[:4]) == [32, 31, 1, 0]
    assert list(words[:13:4]) == [0x80000000, 0x7FFFFFFF, 1, 0]


@pytest.mark.parametrize("language", ["wgsl", "slang"])
@pytest.mark.parametrize("insert", [False, True])
def test_dynamic_fields_use_defined_ranges_and_include_both_word_edges(
    language, insert
):
    row = Result(_feature(language, insert), "output", "supported")
    names = ("iin", "uin")
    source, fields = map(execution.inputs, names)
    words = _prepare(row, names, (source, fields))
    size = execution.THREADS
    width, stride = (1, 1) if language == "slang" else (3, 4)
    offsets, counts = fields[:size], fields[1 : size + 1]
    assert np.all(offsets < 32)
    assert np.all(offsets + counts <= 32)
    assert {(31, 1), (1, 31), (0, 32), (1, 0)} <= set(zip(offsets, counts))
    assert words[0] == (0x80000000 if insert else 0xFFFFFFFF)
    assert words[stride] == (0x7FFFFFFF if insert else 0)
    inserted = 0x89AB4567 if width == 1 else 0x89AB5555
    assert words[2 * stride] == (inserted if insert else 0xFFFFCDEF)
    full = source.view(np.uint32)[size - 1 + (width if insert else 0) :]
    np.testing.assert_array_equal(words[(size - 1) * stride :][:width], full[:width])


def test_only_original_layouts_and_devices_receive_bit_field_inputs():
    f = _feature("wgsl")
    row = Result(f, "output", "supported")
    names = ("iin", "uin")
    data = tuple(map(execution.inputs, names))
    expected = tuple(a.copy() for a in data)
    for change in (
        {"category": "operator"},
        {"group": "other"},
        {"target": "spirv"},
        {"signature": _feature("glsl").signature},
        {"counterpart": f.signature},
        {"crossgl": "bitfieldInsert"},
        {"stage": "fragment"},
    ):
        assert _prepare(replace(row, feature=replace(f, **change)), names, data) is None
    assert _prepare(replace(row, reference="wgsl"), names, data) is None
    assert _prepare(row, names, data, "opengl-llvmpipe") is None
    assert _prepare(row, names[::-1], data) is None
    assert _prepare(row, names, data[::-1]) is None
    assert _prepare(row, names, (data[0], data[1][: execution.THREADS])) is None
    for actual, original in zip(data, expected):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize("language", ["glsl", "wgsl", "slang"])
def test_truncation_is_wrong_only_with_a_checked_native_result(language, monkeypatch):
    if not lowering.can_lower(language):
        pytest.skip("requires the source compiler and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    cases = []
    for insert in (False, True):
        feature = _feature(language, insert)
        src = probes.build(feature, language).source
        masked = src.replace("iin[i + 0u]", "(iin[i + 0u] & 15)")
        assert src != masked
        cases.extend(
            Result(feature, "input", "supported", sources=pair)
            for pair in ((src, src), (src, masked), (masked, masked))
        )
    device = "opengl-llvmpipe" if language == "glsl" else "vulkan-lavapipe"
    rows, used = execution.run(cases, device, workers=1)
    if not used:
        pytest.skip("no software device")
    assert used == [device] and len(rows) == 6
    for good, wrong, invalid in zip(rows[::3], rows[1::3], rows[2::3]):
        assert good.outcome == "supported" and good.runtime == device
        assert wrong.outcome == "wrong" and wrong.runtime == device
        assert invalid.outcome == "supported" and not invalid.runtime
        assert "native bit query wrote" in invalid.unrun
