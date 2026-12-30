"""The parameter that holds a constant buffer in Metal has a name of its own beside the locals of a function."""

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """cbuffer Color : register(b0) { float4 m; float s; };
cbuffer Frame : register(b1) { float4 k; };
RWStructuredBuffer<float> o : register(u2);
float tint(float x) { float color = x * s; { float frame = k.x; color += frame * k.y; } return color + m.y; }
float plain(float x) { return x + s; }
[numthreads(1, 1, 1)] void main() {
    float color = m.x;
    for (int frame = 0; frame < 2; frame++) color += k[frame] * s;
    o[0] = color + tint(2) + plain(color);
}
"""


@pytest.mark.parametrize("formatted", [False, True])
def test_a_local_may_be_called_like_a_block(tmp_path, formatted):
    path = tmp_path / "names.hlsl"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), "metal", format_output=formatted)
    # clang-format attaches the reference to the name instead of the type.
    text = " ".join(code.replace("&", " & ").split())
    assert "constant Color & color1 [[buffer(0)]]" in text
    assert "constant Frame & frame1 [[buffer(1)]]" in text
    assert "float color = float4(color1.m).x;" in text
    assert "color += frame1.k[frame] * color1.s;" in text
    assert "color += frame * frame1.k.y;" in text
    # A function without such a local keeps the plain name.
    assert (
        "float plain(float x, constant Color & color) { return x + color.s; }" in text
    )
    assert "tint(2, color1, frame1) + plain(color, color1);" in text
    if validators.available("metal"):
        verdict = validators.validate("metal", code, "compute")
        assert verdict.accepted, verdict.log
