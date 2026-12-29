"""Check the high and low halves independently, including all six visible words."""

import re
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    bit_queries,
    execution,
    extended_arithmetic,
    features,
    lowering,
    probes,
    semantic,
    spirv_input,
)
from tools.coverage.model import VOID, Feature, Param, Result, Signature, Type
from tools.coverage.upstream import UpstreamError

_OPCODES = {
    "imulExtended": "OpSMulExtended",
    "umulExtended": "OpUMulExtended",
    "uaddCarry": "OpIAddCarry",
    "usubBorrow": "OpISubBorrow",
}


def _feature(language, name):
    kind = Type("int" if name == "imulExtended" else "uint", (3,))
    product = name.endswith("Extended")
    signature = Signature(
        VOID if product else kind,
        (Param(kind), Param(kind), Param(kind, "out"))
        + ((Param(kind, "out"),) if product else ()),
    )
    if language == "spirv":
        return Feature(
            language,
            "function",
            _OPCODES[name],
            signature,
            group="core-arithmetic",
            crossgl=name,
            spelling=name,
        )
    return Feature(
        language, "function", name, signature, group="integer-functions", crossgl=name
    )


@pytest.mark.parametrize("language", ["glsl", "gles", "spirv"])
def test_extended_arithmetic_matches_the_pinned_signatures(language):
    try:
        catalog = {f.name: f for f in features.load(language, offline=True)}
    except UpstreamError:
        pytest.skip(f"the {language} feature sources are not cached")
    for name in _OPCODES:
        f = _feature(language, name)
        assert catalog[f.name] == f
        assert extended_arithmetic.accepts(f)


@pytest.mark.parametrize("name", sorted(_OPCODES))
def test_both_stores_survive_without_inventing_an_index_operation(name):
    for language in ("glsl", "gles", "spirv"):
        feature = _feature(language, name)
        native = replace(feature, language="glsl") if language == "spirv" else feature
        for f, target in ((native, native.language), (feature, "crossgl")):
            src = probes.build(f, target).source
            low = "a3" if name.endswith("Extended") else "r"
            assert f"outp[2u * i] = {low};" in src
            assert "outp[2u * i + 1u] = a2;" in src
            assert src.count(f"{name}(") == 1
            base = probes.build(f, target, baseline=True).source
            assert "outp[2u * i] = a0;" in base
            assert "outp[2u * i + 1u] = a1;" in base
            assert f"{name}(" not in base


@pytest.mark.parametrize(
    "name,low,high",
    [
        (
            "imulExtended",
            (0xFFFFFFFE, 0, 0xFFFFFFFF),
            (0xFFFFFFFF, 0x40000000, 0xC0000000),
        ),
        ("umulExtended", (0xFFFFFFFE, 0, 0xFFFFFFFF), (1, 0x40000000, 0x3FFFFFFF)),
        ("uaddCarry", (1, 0, 0), (1, 1, 1)),
        ("usubBorrow", (0xFFFFFFFD, 0, 0xFFFFFFFE), (0, 0, 1)),
    ],
)
def test_two_vectors_are_checked_before_comparison(name, low, high):
    sentinel = execution._UNWRITTEN
    buffer = "iin" if name == "imulExtended" else "uin"
    for language in ("glsl", "gles", "spirv"):
        f = _feature(language, name)
        row = Result(f, "input", "supported")
        values = execution.inputs(buffer)
        if language == "gles":
            assert bit_queries.es_row(row)
            words = bit_queries.es_words(name, values, execution.THREADS, sentinel)
        else:
            words = bit_queries.prepare(
                row,
                "vulkan-lavapipe",
                (buffer,),
                (values,),
                execution.THREADS,
                execution.WORDS,
                sentinel,
            )
        assert tuple(words[:3]) == low and tuple(words[4:7]) == high
        assert np.all(words[3::4] == sentinel)
        assert np.all(words[8 * execution.THREADS :] == sentinel)
        for index in (0, 2, 4, 6, 8 * execution.THREADS - 2):
            altered = words.copy()
            altered[index] ^= np.uint32(1)
            assert not bit_queries.check_native(words, altered)[0]
        if not name.endswith("Extended"):
            assert set(words[4 : 8 * execution.THREADS : 8]) == {0, 1}


def test_observation_is_limited_to_original_types_and_buffers():
    f = _feature("glsl", "umulExtended")
    wrong = _feature("glsl", "imulExtended").signature
    row = Result(f, "input", "supported")
    data = execution.inputs("uin")
    original = data.copy()
    for other in (
        replace(f, signature=wrong),
        replace(f, group="other"),
        replace(f, target="vulkan"),
        replace(f, counterpart=f.signature),
        replace(f, category="operator"),
        replace(f, stage="fragment"),
        replace(f, language="wgsl"),
    ):
        assert not extended_arithmetic.accepts(other)
    for result, names, values in (
        (row, ("iin",), data),
        (row, ("uin",), data.view(np.int32)),
        (row, ("uin",), data[: execution.THREADS]),
        (replace(row, reference="glsl"), ("uin",), data),
    ):
        assert (
            bit_queries.prepare(
                result,
                "vulkan-lavapipe",
                names,
                (values,),
                execution.THREADS,
                execution.WORDS,
                execution._UNWRITTEN,
            )
            is None
        )
    np.testing.assert_array_equal(data, original)


def test_address_arithmetic_does_not_change_the_semantic_ids():
    if not lowering.can_lower("glsl"):
        pytest.skip("requires glslang and SPIR-V tools")
    for name, expected in _OPCODES.items():
        for language in ("glsl", "spirv"):
            assert semantic.lower(_feature(language, name)) == (expected, "")


@pytest.mark.parametrize("language", ["glsl", "gles", "spirv"])
def test_reversing_both_outputs_fails_only_with_a_checked_reference(
    language, monkeypatch
):
    if language == "gles":
        pytest.importorskip("moderngl")
        from tests.coverage.test_linking import _context

        if not _context("opengles"):
            pytest.skip("no OpenGL ES context")
    elif not lowering.can_lower("glsl"):
        pytest.skip("requires glslang and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    cases = []
    for name in _OPCODES:
        f = _feature(language, name)
        if language == "spirv":
            src = spirv_input.build(f).source
            wrong, changed = re.subn(
                r"(OpCompositeExtract %v3u?int %\w+ )([01])$",
                lambda m: m[1] + str(1 - int(m[2])),
                src,
                flags=re.M,
            )
            assert changed == 2
        else:
            src = probes.build(f, language).source
            wrong = re.sub(
                r"outp\[2u \* i( \+ 1u)?\]",
                lambda m: "outp[2u * i]" if m[1] else "outp[2u * i + 1u]",
                src,
            )
        assert wrong != src
        cases.extend(
            Result(f, "input", "supported", sources=pair)
            for pair in ((src, src), (src, wrong), (wrong, wrong))
        )
    device = {
        "glsl": "opengl-llvmpipe",
        "gles": "opengles-llvmpipe",
        "spirv": "vulkan-lavapipe",
    }[language]
    rows, used = execution.run(cases, device, workers=1)
    if not used:
        pytest.skip("no software device")
    assert used == [device] and len(rows) == 12
    for good, wrong, reference in zip(rows[::3], rows[1::3], rows[2::3]):
        assert good.outcome == "supported" and good.runtime == device
        assert wrong.outcome == "wrong" and wrong.runtime == device
        assert reference.outcome == "supported" and not reference.runtime
        assert "native bit query wrote" in reference.unrun
