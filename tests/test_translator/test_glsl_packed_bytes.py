"""GLSL output converts the results of HLSL's 8-bit packing intrinsics, and writes CrossGL ``infinity()``.

HLSL converts ``unpack_u8u32``, ``pack_s8`` and ``dot4add_u8packed`` results implicitly to a variable of the other
signedness; GLSL needs the conversion spelled, which the generator writes once it knows the HLSL result type
(issue #3083). CrossGL ``infinity()`` has no GLSL function, so it is written as the binary32 infinity bits
(issue #4407).
"""

import shutil
import subprocess

import pytest

import crosstl

PACKED_RESULTS = """
RWStructuredBuffer<uint> iin;
RWStructuredBuffer<int> outp;
RWStructuredBuffer<uint> outu;
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    uint p = iin[i];
    int4 v = unpack_u8u32(p);
    uint4 c = unpack_s8s32(p);
    int a = dot4add_u8packed(p, p, 0u);
    uint b = dot4add_i8packed(p, p, 1);
    int d = pack_s8(int4(-1, 2, -3, 4));
    int e = pack_clamp_u8(int4(300, 2, 3, 4));
    int f;
    f = pack_u8(uint4(1, 2, 3, 4));
    outp[i] = v.x + a + d + e + f;
    outu[i] = b + c.x + unpack_s8s32(p).w;
}
"""

INFINITY = """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer vec3* data;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            vec3 v = data[i];
            float m = min(v.x, infinity());
            data[i] = v + vec3(infinity()) * 0.0 + vec3(m);
        }
    }
}
"""


def _translate(tmp_path, name, source, target="opengl"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target)


def _validate(tmp_path, code):
    glslang = shutil.which("glslangValidator")
    if glslang is None:
        pytest.skip("glslangValidator is not installed")
    shader = tmp_path / "probe.comp"
    shader.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [glslang, str(shader)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_packed_byte_results_convert_to_the_declared_signedness(tmp_path):
    code = _translate(tmp_path, "probe.hlsl", PACKED_RESULTS)

    unpacked = "((uvec4(uint(p)) >> uvec4(0u, 8u, 16u, 24u)) & uvec4(255u))"
    assert f"ivec4 v = ivec4({unpacked});" in code
    assert (
        "uvec4 c = uvec4(((ivec4(int(p)) << ivec4(24, 16, 8, 0)) >> ivec4(24)));"
        in code
    )
    assert "int a = int((" in code
    assert "uint b = uint(" in code
    assert "int d = int(" in code and "int e = int(packUnorm4x8(" in code
    assert "f = int(packUnorm4x8(" in code
    _validate(tmp_path, code)


def test_infinity_is_the_binary32_infinity_encoding(tmp_path):
    code = _translate(tmp_path, "probe.cgl", INFINITY)

    assert "infinity(" not in code
    assert "float m = min(v.x, uintBitsToFloat(0x7f800000u));" in code
    assert "vec3(uintBitsToFloat(0x7f800000u))" in code
    _validate(tmp_path, code)


def test_a_declared_infinity_function_is_called_as_written(tmp_path):
    source = INFINITY.replace(
        "        void main() {",
        "        float infinity() { return 1.0e30; }\n        void main() {",
    )
    code = _translate(tmp_path, "probe.cgl", source)

    assert "min(v.x, infinity())" in code
    assert "0x7f800000u" not in code
    _validate(tmp_path, code)
