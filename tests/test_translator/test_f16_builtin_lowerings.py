"""``f32tof16``, ``f16tof32`` and ``infinity()`` in Metal, WGSL, CUDA, HIP, Rust and Mojo output.

CrossGL declares the three as built-in functions, but none of these languages defines them, so the generators
refused the calls as built-ins of another shading language. GLSL output lowers them with ``packHalf2x16`` and
``unpackHalf2x16`` (see :mod:`crosstl.translator.codegen.glsl_half_conversions`); each generator here lowers them
through its own binary16 form:

- Metal converts through the ``half`` type: ``uint(as_type<ushort>(half(x)))`` and
  ``float(as_type<half>(ushort(u)))``, one helper per vector width, and ``infinity()`` is the ``INFINITY`` macro;
- WGSL already packed and unpacked with ``pack2x16float``/``unpack2x16float``; ``infinity()`` is the binary32
  infinity bit pattern made at run time, as ``asfloat(0x7f800000u)`` is;
- CUDA and HIP convert with the ``cuda_fp16.h``/``hip_fp16.h`` intrinsics ``__float2half_rn``/``__half_as_ushort``
  and ``__ushort_as_half``/``__half2float``, one ``__device__`` helper per vector shape, and ``infinity()`` is the
  ``INFINITY`` macro;
- Rust packs and unpacks one lane at a time with spirv-std's ``vec2_to_f16x2``/``f16x2_to_vec2``, the lane padded
  with ``+0.0``, and ``infinity()`` was already ``f32::INFINITY``;
- Mojo casts to ``Float16`` and reinterprets the bits with ``memory.bitcast``, scalar or whole vector at once, and
  ``infinity()`` is a bit cast of its binary32 encoding, as the ``INFINITY`` constant is written.
"""

from __future__ import annotations

import pytest

import crosstl

# The reproducer of the issue: a vector round trip through binary16 plus infinity.
REPRO = """shader Repro {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer vec3* data;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            vec3 v = data[i];
            data[i] = f16tof32(f32tof16(v)) + vec3(infinity());
        }
    }
}
"""

COMPUTE = """RWStructuredBuffer<uint> words : register(u0);
RWStructuredBuffer<float4> values : register(u1);

float4 load(uint i) { return values[i]; }

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int k = int(id.x) - 3;
    words[0] = f32tof16(values[0].x);
    words[1] = f32tof16(k);
    uint3 packed = f32tof16(load(id.x).xyz);
    words[2] = packed.z;
    values[1].x = f16tof32(words[3]);
    values[1].y = f16tof32(k);
    values[2] = f16tof32(uint4(words[4], words[5], words[6], words[7]));
    values[3].xyz = f16tof32(f32tof16(values[3].xyz)) + float3(infinity());
    values[3].w = infinity();
}
"""

USER_FUNCTIONS = """RWStructuredBuffer<uint> words : register(u0);

uint f32tof16(float x) { return asuint(x) >> 16; }
float infinity() { return 42.0; }

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    words[id.x] = f32tof16(float(id.x)) + uint(infinity());
}
"""

BACKENDS = ["metal", "wgsl", "cuda", "hip", "rust", "mojo"]


def _translate(tmp_path, source, backend, name="probe.hlsl"):
    path = tmp_path / name
    path.write_text(source)
    # Unformatted, so the spellings asserted below do not depend on which formatters are installed.
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _collapsed(code):
    return " ".join(code.split())


@pytest.mark.parametrize("backend", BACKENDS)
def test_issue_reproducer_lowers(tmp_path, backend):
    code = _translate(tmp_path, REPRO, backend, name="repro.cgl")
    # No call is left with a name the target does not define.
    assert "f32tof16(v)" not in code
    assert "f16tof32(" not in code.replace("__crossgl_f16tof32", "").replace(
        "cgl_f16tof32", ""
    )
    assert "infinity()" not in code


def test_metal_converts_through_half(tmp_path):
    metal = _collapsed(_translate(tmp_path, COMPUTE, "metal"))
    assert "words[0] = uint(as_type<ushort>(half(values[0].x)));" in metal
    # An int operand converts to float or uint first, as HLSL converts it.
    assert "words[1] = uint(as_type<ushort>(half(float(k))));" in metal
    assert "values[1].x = float(as_type<half>(ushort(words[3])));" in metal
    assert "values[1].y = float(as_type<half>(ushort(uint(k))));" in metal
    # A vector converts through one helper per width, so its operand, here a call, is evaluated once.
    assert (
        "static inline uint3 __crossgl_f32tof16_float3(float3 v) { return uint3("
        "uint(as_type<ushort>(half(v.x))), uint(as_type<ushort>(half(v.y))), "
        "uint(as_type<ushort>(half(v.z)))); }" in metal
    )
    assert "uint3 packed = __crossgl_f32tof16_float3(load(id.x, values).xyz);" in metal
    assert metal.count("uint3 __crossgl_f32tof16_float3(") == 1
    assert "values[3].w = INFINITY;" in metal


def test_wgsl_infinity_is_the_runtime_bit_pattern(tmp_path):
    wgsl = _collapsed(_translate(tmp_path, COMPUTE, "wgsl"))
    assert "values[3].w = cgl_f32_from_bits(bitcast<u32>(2139095040u));" in wgsl
    assert wgsl.count("fn cgl_f32_from_bits(bits: u32) -> f32") == 1


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_cuda_hip_convert_with_the_fp16_intrinsics(tmp_path, backend):
    code = _collapsed(_translate(tmp_path, COMPUTE, backend))
    assert (
        "words[0] = (unsigned int)__half_as_ushort(__float2half_rn(values[0].x));"
        in code
    )
    assert (
        "words[1] = (unsigned int)__half_as_ushort(__float2half_rn((float)(k)));"
        in code
    )
    assert (
        "values[1].x = __half2float(__ushort_as_half((unsigned short)(words[3])));"
        in code
    )
    assert (
        "values[1].y = __half2float(__ushort_as_half((unsigned short)((unsigned int)(k))));"
        in code
    )
    assert "__device__ inline uint3 cgl_f32tof16_float3(float3 value)" in code
    assert code.count("uint3 cgl_f32tof16_float3(") == 1
    assert "values[3].w = INFINITY;" in code


def test_rust_packs_one_lane_at_a_time(tmp_path):
    rust = _collapsed(_translate(tmp_path, COMPUTE, "rust"))
    assert (
        "words[0] = spirv_std::float::vec2_to_f16x2(Vec2::new(values[0].x, 0.0));"
        in rust
    )
    assert (
        "words[1] = spirv_std::float::vec2_to_f16x2(Vec2::new((k as f32), 0.0));"
        in rust
    )
    assert "values[1].x = spirv_std::float::f16x2_to_vec2(words[3]).x;" in rust
    assert "values[1].y = spirv_std::float::f16x2_to_vec2((k as u32)).x;" in rust
    assert "values[3].w = f32::INFINITY;" in rust


def test_mojo_casts_and_reinterprets_the_bits(tmp_path):
    mojo = _collapsed(_translate(tmp_path, COMPUTE, "mojo"))
    assert (
        "words[0] = bitcast[DType.uint16]((values[0][0]).cast[DType.float16]())"
        ".cast[DType.uint32]()" in mojo
    )
    assert (
        "words[1] = bitcast[DType.uint16]((k).cast[DType.float32]().cast[DType.float16]())"
        ".cast[DType.uint32]()" in mojo
    )
    assert (
        "values[1][0] = bitcast[DType.float16]((words[3]).cast[DType.uint16]())"
        ".cast[DType.float32]()" in mojo
    )
    assert "from std.memory import bitcast" in mojo
    assert "values[3][3] = bitcast[DType.float32](UInt32(0x7F800000))" in mojo


@pytest.mark.parametrize("backend", BACKENDS)
def test_user_functions_of_the_same_name_are_called(tmp_path, backend):
    code = _translate(tmp_path, USER_FUNCTIONS, backend)
    assert "f32tof16(" in code
    assert "infinity()" in code


@pytest.mark.parametrize("backend", BACKENDS)
def test_infinity_with_an_argument_is_refused(tmp_path, backend):
    source = COMPUTE.replace(
        "values[3].w = infinity();", "values[3].w = infinity(1.0);"
    )
    with pytest.raises(Exception, match="infinity"):
        _translate(tmp_path, source, backend)
