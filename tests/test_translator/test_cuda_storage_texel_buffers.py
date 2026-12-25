"""Writable texel buffers and storage image parameters in CUDA and HIP output.

An ``imageBuffer``, ``iimageBuffer`` or ``uimageBuffer`` (``RWBuffer<T>``, Metal's writable ``texture_buffer``) is
linear memory and a size. Loads, stores and atomic operations convert each texel by the declared format; an access
past the end reads zero and writes nothing. A function parameter of a storage image type takes the format of the
images passed to it, since CUDA and HIP memory does not convert texels itself.
"""

import re

import pytest

import crosstl
from crosstl.translator.codegen.lowering_refusals import LoweringRefused
from tools.coverage import validators

BACKENDS = ["cuda", "hip"]

OPERATIONS = """#version 450
#extension GL_EXT_shader_image_load_formatted : enable
layout(local_size_x = 1) in;
layout(binding = 0, r32i) uniform iimageBuffer c;
layout(binding = 1, rgba8) uniform imageBuffer u;
layout(binding = 2, r32f) uniform imageBuffer f;
layout(binding = 3) buffer O { float o[]; };
float get(imageBuffer q, int i) { return imageLoad(q, i).x; }
int size(imageBuffer q) { return imageSize(q); }
void main() {
    o[0] = float(imageAtomicAdd(c, 0, 5));
    o[1] = float(imageAtomicCompSwap(c, 0, -2, 9));
    o[2] = imageAtomicExchange(f, 2, 4.0);
    imageStore(u, 1, vec4(0.5, 1, 0, 1));
    o[3] = get(u, 1);
    o[4] = get(f, 2);
    o[5] = float(size(u) + imageSize(c));
}
"""

IMAGE_PARAMETERS = """#version 450
#extension GL_EXT_shader_image_load_formatted : enable
layout(local_size_x = 4) in;
layout(binding = 0, r32f) uniform image2D a;
layout(binding = 1, rgba8) uniform image2D b[2];
layout(binding = 3) buffer O { vec4 o[]; };
vec4 get(image2D q, ivec2 i) { return imageLoad(q, i); }
vec4 both(image2D p, image2D q, ivec2 i) { return get(p, i) + get(q, i); }
void main() {
    ivec2 i = ivec2(gl_GlobalInvocationID.xy);
    o[i.x] = both(a, b[1], i) + get(b[0], i) + both(b[0], a, i);
}
"""

TYPED_PARAMETERS = """
RWTexture2D<float2> d : register(u1);
RWBuffer<int> c : register(u5);
RWStructuredBuffer<float4> o : register(u2);
float2 twice(RWTexture2D<float2> q, uint2 i) { q[i] *= 2.0; return q[i]; }
int inc(RWBuffer<int> b, uint i) { int old; InterlockedAdd(b[i], 1, old); return old; }
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { o[id.x] = float4(twice(d, id.xy), inc(c, id.x), 0); }
"""

METAL_UNFORMATTED = """
#include <metal_stdlib>
using namespace metal;
kernel void f(texture_buffer<uint, access::read_write> u [[texture(0)]],
              device float4* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    o[i] = float4(u.read(i));
    u.write(uint4(1), i);
}
"""

UNSUPPORTED_FORMAT = """#version 450
layout(local_size_x = 1) in;
layout(binding = 0, rgba8) uniform imageBuffer u;
void main() { imageAtomicExchange(u, 0, 1.0); }
"""


def translate(tmp_path, source, suffix, backend):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def check_compiles(code, backend):
    if validators.available(backend):
        verdict = validators.validate(backend, code)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("backend", BACKENDS)
def test_operations_convert_texels_by_the_declared_format(tmp_path, backend):
    code = translate(tmp_path, OPERATIONS, ".comp", backend)
    assert "cgl_image_buffer_atomic_add<int>(c, 0, 5)" in code
    assert "cgl_image_buffer_atomic_compare_exchange<int>(c, 0, -2, 9)" in code
    assert "cgl_image_buffer_atomic_exchange<float>(f, 2, 4.0f)" in code
    assert "cgl_image_buffer_write<uchar4>(u, 1, cgl_rgba8_element(" in code
    assert "((int)c.width)" in code
    # One copy of the function for each format it is called with, and no size parameter: the descriptor holds it.
    assert re.search(
        r"float get\w*\(cgl_image_buffer q, int i\)\s*\{\s*return cgl_rgba8", code
    )
    assert re.search(
        r"float get\w*\(cgl_image_buffer q, int i\)\s*\{\s*return cgl_r32f", code
    )
    assert "u_metadata" not in code
    check_compiles(code, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_access_past_the_end_is_checked(tmp_path, backend):
    code = translate(tmp_path, OPERATIONS, ".comp", backend)
    helpers = re.findall(
        r"inline \w+ (cgl_image_buffer_\w+)\(.*?\)\s*\{(.*?)\n\}", code, re.S
    )
    assert len(helpers) == 5
    assert all("image.width" in body for _name, body in helpers), helpers


@pytest.mark.parametrize("backend", BACKENDS)
def test_functions_are_written_for_each_combination_of_formats(tmp_path, backend):
    code = translate(tmp_path, IMAGE_PARAMETERS, ".comp", backend)
    bodies = dict(re.findall(r"float4 (\w+)\([^)]*\)\s*\{\s*return ([^\n]*)\n\}", code))
    by_format = {
        "r32f" if "cgl_r32f_texel" in body else "rgba8": name
        for name, body in bodies.items()
        if name.startswith("get")
    }
    assert set(by_format) == {"r32f", "rgba8"}
    read_a, read_b = by_format["r32f"], by_format["rgba8"]
    order = {
        name: re.findall(r"(get\w*)\(", body)
        for name, body in bodies.items()
        if name.startswith("both")
    }
    first = re.search(r"(both\w*)\(a, b\[1\], i\)", code)[1]
    second = re.search(r"(both\w*)\(b\[0\], a, i\)", code)[1]
    assert order[first] == [read_a, read_b]
    assert order[second] == [read_b, read_a]
    assert f"{read_b}(b[0], i)" in code
    check_compiles(code, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_parameters_take_the_texel_type_of_hlsl_resources(tmp_path, backend):
    code = translate(tmp_path, TYPED_PARAMETERS, ".hlsl", backend)
    body = re.search(r"float2 twice\(.*?\n\}", code, re.S)[0]
    assert "surf2Dread<float2>" in body or "surf2Dread(&" in body, body
    assert "float4>(q" not in body
    assert "sizeof(float4)" not in body
    assert "cgl_image_buffer_atomic_add<int>(b, i, 1)" in code
    check_compiles(code, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_texels_without_a_format_have_four_components(tmp_path, backend):
    code = translate(tmp_path, METAL_UNFORMATTED, ".metal", backend)
    assert "cgl_image_buffer_read<uint4>" in code
    assert "splat(cgl_image_buffer_read" not in code
    check_compiles(code, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_atomic_operation_on_a_packed_format_is_refused(tmp_path, backend):
    with pytest.raises(LoweringRefused, match="one 32-bit channel"):
        translate(tmp_path, UNSUPPORTED_FORMAT, ".comp", backend)
