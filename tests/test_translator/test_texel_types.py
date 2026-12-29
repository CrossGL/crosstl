"""Types of texels: integers that an expression reads, floating-point exchanges, normalized texel buffers, cube arrays."""

import re

import pytest

import crosstl
from tools.coverage import validators

LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "slang": "slang",
    "vulkan": "spirv",
    "wgsl": "wgsl",
}


def _translate(tmp_path, source, target, suffix=".hlsl", *, format_output=True):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=format_output)
    if target in LANGUAGES and validators.available(LANGUAGES[target]):
        verdict = validators.validate(LANGUAGES[target], code, "compute")
        assert verdict.accepted, verdict.log
    return " ".join(code.split())


NEGATED = """Texture2D<uint4> a : register(t0);
Texture2D<int> b : register(t1);
Buffer<uint> c : register(t2);
RWTexture2D<uint> g : register(u4);
RWStructuredBuffer<uint4> o : register(u0);
[numthreads(1,1,1)] void main(uint3 id : SV_DispatchThreadID) {
  o[0] = -a[id.xy]; o[1] = -b.Load(int3(id.xy, 0)); o[2] = -c[id.x]; o[3] = -g[id.xy];
  float x = -a[id.xy].x; o[4].x = asuint(x); o[4].y = 3 / -b[id.xy];
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan"])
def test_negated_integer_texels_keep_their_type(tmp_path, target):
    code = _translate(tmp_path, NEGATED, target)
    if target == "directx":
        # DXC converts "-uint" to float as if it were signed, so an unsigned texel needs the helper.
        assert "x = __crossgl_uint_to_float1(-a.Load(int3(id.xy, 0)).x);" in code
        assert "3 / int((0u - uint(b.Load(int3(id.xy, 0)).x)))" in code


EXCHANGE = """RWTexture2D<float> t : register(u0);
RWStructuredBuffer<float> o : register(u1);
[numthreads(1,1,1)] void main(uint3 id : SV_DispatchThreadID) {
  float x; InterlockedExchange(t[id.xy], 1.5, x); o[0] = x;
}
"""


@pytest.mark.parametrize(
    "target, expected",
    [
        ("directx", "InterlockedExchange("),
        ("opengl", "imageAtomicExchange(t, ivec2(gl_GlobalInvocationID.xy), 1.5)"),
    ],
)
def test_floating_point_texels_are_exchanged(tmp_path, target, expected):
    assert expected in _translate(tmp_path, EXCHANGE, target)


@pytest.mark.parametrize("format_output", [False, True])
def test_spirv_exchanges_the_float_at_the_image_texel(tmp_path, format_output):
    code = _translate(tmp_path, EXCHANGE, "vulkan", format_output=format_output)
    # spirv-dis may replace the generator's numeric IDs with names.
    exchange = re.search(r"\bOpAtomicExchange (%\w+) (%\w+) %\w+ %\w+ (%\w+)", code)
    assert exchange
    scalar, pointer, value = exchange.groups()
    assert f"{scalar} = OpTypeFloat 32 " in code
    assert f"{pointer} = OpImageTexelPointer " in code
    assert f"{value} = OpConstant {scalar} 1.5 " in code


@pytest.mark.parametrize("target", ["metal", "slang", "wgsl"])
def test_floating_point_exchanges_are_refused_without_such_an_operation(
    tmp_path, target
):
    with pytest.raises(ValueError, match="imageAtomicExchange"):
        _translate(tmp_path, EXCHANGE, target)


NORMALIZED = """RWBuffer<unorm float> u : register(u0);
RWBuffer<snorm float4> s : register(u1);
RWStructuredBuffer<float> o : register(u2);
[numthreads(1,1,1)] void main(uint3 id : SV_DispatchThreadID) {
  o[0] = u[id.x] + s[id.x].y; u[1] = 0.5; s[2] = float4(1, 0, -1, 0.5);
}
"""


def test_normalized_texel_buffers_keep_their_elements(tmp_path):
    code = _translate(tmp_path, NORMALIZED, "directx")
    assert "RWBuffer<unorm float> u" in code
    assert "RWBuffer<snorm float4> s" in code


CUBES = """shader S {
    layout(rgba32f) imageCubeArray cubes @ binding(0);
    cbuffer Unused { float scale; };
    compute {
        @ numthreads(1, 1, 1)
        void main(uvec3 id @ gl_GlobalInvocationID) {
            ivec3 p = ivec3(id.xy, 7);
            vec4 texel = imageLoad(cubes, p);
            imageStore(cubes, ivec3(p.xy, 8), texel * 2.0);
        }
    }
}
"""


def test_a_texel_of_a_cube_array_has_three_coordinates_in_spirv(tmp_path):
    code = _translate(tmp_path, CUBES, "vulkan", ".cgl")
    assert "OpImageRead" in code and "OpImageWrite" in code
    assert "%v4int" not in code


RESIDENT = """Buffer<float4> b : register(t0);
RWStructuredBuffer<float> o : register(u0);
[numthreads(1,1,1)] void main(uint3 id : SV_DispatchThreadID) {
  uint status; float4 v = b.Load(id.x, status); o[0] = CheckAccessFullyMapped(status) ? v.x : 0;
}
"""


def test_opengl_refuses_the_residency_of_a_texel_buffer(tmp_path):
    with pytest.raises(ValueError, match="textures and texel buffers"):
        _translate(tmp_path, RESIDENT, "opengl")
