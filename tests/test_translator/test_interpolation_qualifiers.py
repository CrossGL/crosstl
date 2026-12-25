"""Interpolation qualifiers keep their meaning whichever way the source writes them."""

import pytest

import crosstl
from tests.spirv_friendly_names import translate_spirv

PARAMETERS = """[shader("fragment")]
float4 main(centroid float2 uv : TEXCOORD0, nointerpolation float2 a : TEXCOORD1, sample float b : TEXCOORD2,
            noperspective float c : TEXCOORD3) : SV_Target {
    return float4(uv, a.x + b, c);
}
"""
MEMBERS = """struct Input {
    centroid float2 uv : TEXCOORD0;
    nointerpolation float2 a : TEXCOORD1;
    sample float b : TEXCOORD2;
    noperspective float c : TEXCOORD3;
};
[shader("fragment")]
float4 main(Input i) : SV_Target { return float4(i.uv, i.a.x + i.b, i.c); }
"""


@pytest.mark.parametrize("source", [PARAMETERS, MEMBERS], ids=["parameters", "members"])
@pytest.mark.parametrize(
    "target, expected",
    [
        (
            "vulkan",
            [
                "uv Location 5",
                "uv Centroid",
                "a Location 6",
                "a Flat",
                "b Location 7",
                "b Sample",
                "c Location 8",
                "c NoPerspective",
            ],
        ),
        (
            "wgsl",
            [
                "@location(5) @interpolate(perspective, centroid) uv",
                "@location(6) @interpolate(flat) a",
                "@location(7) @interpolate(perspective, sample) b",
                "@location(8) @interpolate(linear) c",
            ],
        ),
        (
            "opengl",
            [
                "layout(location = 5) centroid in vec2 uv;",
                "layout(location = 6) flat in vec2 a;",
                "layout(location = 7) sample in float b;",
                "layout(location = 8) noperspective in float c;",
            ],
        ),
    ],
)
def test_slang_interpolation_reaches_every_target(tmp_path, source, target, expected):
    path = tmp_path / "input.slang"
    path.write_text(source, encoding="utf-8")
    if target == "vulkan":
        output = translate_spirv(path)
    else:
        output = crosstl.translate(str(path), backend=target, format_output=False)
    for text in expected:
        assert text in output


def test_rust_refuses_an_interpolation_it_cannot_declare(tmp_path):
    path = tmp_path / "input.slang"
    path.write_text(PARAMETERS, encoding="utf-8")
    with pytest.raises(Exception, match="centroid interpolation"):
        crosstl.translate(str(path), backend="rust")
