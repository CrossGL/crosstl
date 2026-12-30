"""The dot product of integers is an integer in CrossGL, HLSL and OpenCL C, and a ``float`` in GLSL.

That of byte and 16-bit vectors has 32 bits in CrossGL and OpenCL C, and 16 bits in HLSL.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, run_code

CROSSGL = """shader Dots { compute {
    buffer readonly uint* a; buffer uint* o;
    layout(local_size_x = 1) in;
    void main() {
        uint x = a[0]; uint y = a[1];
        u8vec4 xu = u8vec4(x, x >> 8u, x >> 16u, x >> 24u); i8vec4 xs = i8vec4(xu);
        u8vec4 yu = u8vec4(y, y >> 8u, y >> 16u, y >> 24u); i8vec4 ys = i8vec4(yu);
        i16vec2 h = i16vec2(int(x & 0x7fffu), -300); u16vec3 v = u16vec3(y & 0xffffu, 60000u, 3u);
        o[0] = uint(dot(xu, yu)); o[1] = uint(dot(xs, ys)); o[2] = uint(dot(h, h));
        o[3] = uint(dot(v, v)); o[4] = uint(dot(xu, yu) * 2); o[5] = uint(dot(xs.xy, ys.xy));
    }
} }
"""
HLSL = """StructuredBuffer<uint> a : register(t0); RWStructuredBuffer<uint> o : register(u1);
[numthreads(1, 1, 1)] void main() {
    uint16_t3 v = uint16_t3(a[1], 60000, 3); int16_t2 h = int16_t2(a[0] & 0x7fff, -300);
    o[0] = dot(v, v); o[1] = dot(h, h);
}
"""
WORDS = [0x80FF7FFE, 0xFFEE7F03]


def _values():
    x, y = ([word >> 8 * lane & 255 for lane in range(4)] for word in WORDS)
    products = [((a ^ 128) - 128) * ((b ^ 128) - 128) for a, b in zip(x, y)]
    unsigned = sum(a * b for a, b in zip(x, y))
    low, high = WORDS[0] & 0x7FFF, WORDS[1] & 0xFFFF
    values = [unsigned, sum(products), low**2 + 300**2, high**2 + 60000**2 + 9]
    values += [2 * unsigned, sum(products[:2])]
    return [value & 0xFFFFFFFF for value in values]


def _run(tmp_path, source, suffix, target, count):
    path = tmp_path / f"dots{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    buffers = [("I", WORDS), ("I", [0] * count)]
    layout = target == "directx"
    results = run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 1, layout)
    return [value & 0xFFFFFFFF for value in results[1]]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_crossgl_products_have_32_bits(tmp_path, target):
    assert _run(tmp_path, CROSSGL, ".cgl", target, 6) == _values()


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_hlsl_products_keep_16_bits(tmp_path, target):
    wide = _values()
    unsigned, signed = wide[3] & 0xFFFF, wide[2] & 0xFFFF
    signed = ((signed ^ 0x8000) - 0x8000) & 0xFFFFFFFF
    assert _run(tmp_path, HLSL, ".hlsl", target, 2) == [unsigned, signed]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_crossgl_products_keep_every_bit(tmp_path, target):
    source = """shader Dots { compute {
        buffer readonly uint* a; buffer uint* o;
        layout(local_size_x = 1) in;
        void main() {
            ivec2 v = ivec2(int(a[0] & 0x7fffu), 3); uvec2 u = uvec2(a[1] & 0xffffu, 5u);
            o[0] = uint(dot(v, v)); o[1] = dot(u, u); o[2] = uint(dot(v, ivec2(u)));
        }
    } }
    """
    v, u = (WORDS[0] & 0x7FFF, 3), (WORDS[1] & 0xFFFF, 5)
    products = [sum(a * b for a, b in zip(*pair)) for pair in ((v, v), (u, u), (v, u))]
    assert _run(tmp_path, source, ".cgl", target, 3) == products


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_glsl_products_are_floats(tmp_path, target):
    # 60000 * 60000 + 3 * 3 does not fit an ``int``.
    source = """#version 450
        layout(local_size_x = 1) in;
        layout(std430, binding = 0) buffer A { uint a[]; };
        layout(std430, binding = 1) buffer O { uint o[]; };
        void main() {
            ivec2 v = ivec2(60000 + int(a[0] & 0u), 3);
            o[0] = uint(dot(v, v) / 1000.0); o[1] = uint(dot(uvec2(v), uvec2(2)) + 0.5);
        }
    """
    assert _run(tmp_path, source, ".comp", target, 2) == [3600000, 120006]


def test_opencl_keeps_its_own_product_of_bytes(tmp_path):
    path = tmp_path / "dots.cgl"
    path.write_text(CROSSGL, encoding="utf-8")
    code = " ".join(crosstl.translate(str(path), "opencl").split())
    assert "o[0] = cgl_dot_uu(xu, yu);" in code
    assert "o[1] = ((uint)(cgl_dot_ss(xs, ys)));" in code
