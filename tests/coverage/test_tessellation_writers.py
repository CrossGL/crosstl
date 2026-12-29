"""Patch writes have one owner while all invocations write their own control point."""

import re

import pytest

from tools.coverage import probes

from .construct_grammar import construct_feature


@pytest.mark.parametrize(
    "language,name",
    [
        (language, name)
        for language in ("glsl", "gles")
        for name in (
            "tessellation-control",
            "tessellation-patch-vertices",
            "tessellation-patch-output",
        )
    ]
    # The other CrossGL controls use a separate patch-constant function.
    + [("crossgl", "tessellation-patch-vertices")],
)
def test_glsl_patch_writes_belong_to_invocation_zero(language, name):
    feature = construct_feature("glsl" if language == "crossgl" else language, name)
    source = probes.build(feature, language).source
    before, guard, rest = source.partition("if (gl_InvocationID == 0) {")
    assert guard and "outPosition[gl_InvocationID] =" in before
    writes = rest.split("}", 1)[0]
    targets = [f"gl_TessLevelOuter[{i}]" for i in range(3)] + ["gl_TessLevelInner[0]"]
    if name == "tessellation-patch-output":
        targets.append("extra")
    for target in targets:
        assert source.count(target + " =") == writes.count(target + " =") == 1


@pytest.mark.parametrize(
    "name",
    [
        "tessellation-control",
        "tessellation-patch-vertices",
        "tessellation-control-spacing-fractional-odd",
        "tessellation-control-spacing-fractional-even",
        "tessellation-control-winding-ccw",
        "tessellation-control-point-mode",
    ],
)
def test_rust_patch_writes_belong_to_invocation_zero(name):
    source = probes.build(construct_feature("rust", name), "rust").source
    before, guard, rest = source.partition("if id == 0 {")
    assert guard and "out_position[id as usize] =" in before
    writes = rest.split("}", 1)[0]
    targets = re.compile(r"(?:outer|inner)\[\d+\] =")
    assert (
        targets.findall(source)
        == targets.findall(writes)
        == [
            "outer[0] =",
            "outer[1] =",
            "outer[2] =",
            "inner[0] =",
        ]
    )
