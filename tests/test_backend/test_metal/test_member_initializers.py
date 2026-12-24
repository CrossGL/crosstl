"""Members with default initializers start with their value in every way a structure is constructed."""

import re

import pytest

import crosstl
from crosstl.backend.Metal.crossgl_codegen.support import MetalConstructorContractError

SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Range {{ uint count = 7u; float2 span = float2(1.0, 2.0); }};
struct Light {{ uint kind = 3u; float power; Range range; }};
struct Lamp {{ Light light; float height; }};
struct Curve {{ float weights[3] = {{1.0, 2.0}}; int order = 2; }};
struct Plain {{ float x; float y; }};
{declarations}
kernel void k(device float* out [[buffer(0)]], device Light* lights [[buffer(1)]]) {{
    {statements}
}}
"""

RANGE = "Range(7u, vec2(1.0, 2.0))"


def body(statements, tmp_path, declarations="", target="cgl"):
    path = tmp_path / "source.metal"
    path.write_text(SOURCE.format(statements=statements, declarations=declarations))
    output = crosstl.translate(str(path), target, format_output=False)
    return re.sub(r"\s+", " ", output)


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("Light a;", f"Light a = Light(3u, 0.0, {RANGE});"),
        ("Light a = {};", f"Light a = Light(3u, 0.0, {RANGE});"),
        ("Light a{};", f"Light a = Light(3u, 0.0, {RANGE});"),
        ("const Light a = Light();", f"const Light a = Light(3u, 0.0, {RANGE});"),
        ("Light a = {5u};", f"Light a = Light(5u, 0.0, {RANGE});"),
        (
            "Light a = {5u, 1.0, {6u}};",
            "Light a = Light(5u, 1.0, Range(6u, vec2(1.0, 2.0)));",
        ),
        ("Light a = {.power = 2.0};", f"Light a = Light(3u, 2.0, {RANGE});"),
        (
            "lights[1] = Light{6u};",
            f"buffer_store(lights, 1, Light(6u, 0.0, {RANGE}));",
        ),
        # A structure that holds one, and the elements of an array.
        ("Lamp a;", f"Lamp a = Lamp(Light(3u, 0.0, {RANGE}), 0.0);"),
        ("Light a[2];", f"= Light(3u, 0.0, {RANGE}); }}"),
        # A copy constructs nothing.
        ("Light a = lights[0];", "Light a = buffer_load(lights, 0);"),
        ("Plain a; Plain b = {1.0};", "Plain a; Plain b = Plain(1.0);"),
        ("Curve a = {{1.0, 2.0, 3.0}, 4};", "Curve a = Curve({1.0, 2.0, 3.0}, 4);"),
    ],
)
def test_omitted_values_are_the_defaults(statement, expected, tmp_path):
    assert expected in body(statement, tmp_path)


def test_a_member_array_keeps_its_values(tmp_path):
    output = body("Curve a; out[0] = a.weights[1];", tmp_path)
    assert "Curve a = crosstl_ctor_Curve_1();" in output
    assert "crosstl_ctor_value.weights[1] = 2.0;" in output
    assert "crosstl_ctor_value.order = 2;" in output


def test_a_list_that_skips_a_default_after_an_array_is_refused(tmp_path):
    with pytest.raises(MetalConstructorContractError, match="leaves out members"):
        body("Curve a = {{1.0, 2.0, 3.0}};", tmp_path)


def test_global_constants(tmp_path):
    output = body(
        "out[0] = first.power + table[2].power;",
        tmp_path,
        "constant Light first = {9u}; constant Light table[3] = {{1u}, {2u, 3.0}};",
    )
    assert f"constant Light first = Light(9u, 0.0, {RANGE});" in output
    assert (
        f"table = {{Light(1u, 0.0, {RANGE}), Light(2u, 3.0, {RANGE}), Light(3u, 0.0, {RANGE})}};"
        in output
    )


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "metal"])
def test_targets_receive_the_defaults(target, tmp_path):
    output = body("Light a; out[0] = float(a.range.count);", tmp_path, "", target)
    assert re.search(r"\b7u?\b", output)
