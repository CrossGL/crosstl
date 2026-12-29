"""Metal buffers in the natural MSL layout keep it on HLSL, OpenGL and SPIR-V.

MSL sizes and aligns ``float3`` like ``float4``, so ``device float3*`` has a 16-byte stride where an HLSL structured
buffer of ``float3`` has 12, and ``struct { float3 a; float b; }`` takes 32 bytes where HLSL structured buffers and
std430 take 16. The Metal importer marks such buffers ``@buffer_layout(metal)``; the Metal generator keeps the
natural layout, HLSL declares its padding, and the other targets address the buffer in 32-bit words where their rules
differ. Execution is
covered by the ``m_float3_stride``, ``m_float3_struct`` and ``m_float3x3_stride`` conformance cases.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tests.spirv_friendly_names import friendly_spirv

PRELUDE = "#include <metal_stdlib>\nusing namespace metal;\n"

NATURAL = PRELUDE + """
struct T { float3 a; float b; float2 c; };
struct I { float4x4 m; float3 c; float3x2 n; };
kernel void k(device const float3* v [[buffer(0)]], device T* t [[buffer(1)]], device I* s [[buffer(2)]],
              device float* o [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    o[i] = v[i].y + t[i].c.x + s[i].m[2].w + s[i].n[2].y;
    t[i].a = v[i];
    t[i].c.y += 1.0;
    s[i].m[1] = float4(v[i], 1.0);
    T u = t[i + 1u];
    t[i] = u;
}
"""


def _translate(tmp_path, backend, source, suffix="metal", format_output=False):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source, encoding="utf-8")
    if backend == "vulkan" and format_output:
        return friendly_spirv(
            crosstl.translate(str(path), backend=backend, format_output=False)
        )
    return crosstl.translate(str(path), backend=backend, format_output=format_output)


def _flat(code):
    return re.sub(r"\s+", " ", code)


def _run(command):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def _kernel(element, prelude=""):
    return (
        PRELUDE
        + prelude
        + f"kernel void k(device {element}* b [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ b[i + 1u] = b[i]; }}\n"
    )


@pytest.mark.parametrize(
    ("element", "prelude", "layout"),
    (
        # 16 bytes against HLSL's 12.
        ("float3", "", "metal"),
        ("int3", "", "metal"),
        # half3 is 8 bytes against HLSL's 6.
        ("half3", "", "metal"),
        ("float2", "", None),
        ("float4", "", None),
        # b at 16 and 32 bytes, against b at 12 and 16 bytes.
        ("T", "struct T { float3 a; float b; };", "metal"),
        # 16 bytes against HLSL's 12.
        ("U", "struct U { float2 a; float b; };", "metal"),
        ("S", "struct S { float a; float4 b; };", "metal"),
        ("W", "struct W { float a; float b; };", None),
        # Three 16-byte columns against HLSL's 36 bytes; std430 has the MSL layout.
        ("float3x3", "", "metal"),
        ("float4x4", "", None),
        ("float2x2", "", None),
        # MSL bool is one byte; the host binding contract reports that storage.
        ("bool", "", None),
    ),
)
def test_import_marks_elements_whose_natural_layout_differs(
    tmp_path, element, prelude, layout
):
    code = _flat(_translate(tmp_path, "cgl", _kernel(element, prelude)))
    marks = re.findall(r"@buffer_layout\((\w+)\) RWStructuredBuffer", code)
    assert marks == ([layout] if layout else [])


def test_metal_keeps_the_natural_layout(tmp_path):
    code = _flat(_translate(tmp_path, "metal", NATURAL))
    assert "const device float3* v [[buffer(0)]]" in code
    assert "device T* t [[buffer(1)]]" in code
    assert "struct T { float3 a; float b; float2 c; };" in code
    assert "buffer_layout" not in code and "packed_" not in code


def test_hlsl_declares_the_padding_of_natural_buffers(tmp_path):
    code = _flat(_translate(tmp_path, "directx", NATURAL))
    # float3: 16 bytes per element; T: a at 0, b at 16, c at 24, 32 bytes; I: m 0-63, c 64-75, n 80-103, 112 bytes.
    for declaration in (
        "struct vec3_stride16 { float3 value; uint padding0; };",
        "struct T_layout { float3 a; uint padding0; float b; uint padding1; float2 c; };",
        "struct I_layout { float4x4 m; float3 c; uint padding0; float2x3 n; uint padding1[2]; };",
        "StructuredBuffer<vec3_stride16> v",
        "RWStructuredBuffer<T_layout> t",
        "RWStructuredBuffer<I_layout> s",
    ):
        assert declaration in code
    assert "v[i].value.y" in code
    assert "t[i].a = v[i].value;" in code
    # Padding is never written.
    assert "{ t[i].a = u.a; t[i].b = u.b; t[i].c = u.c; }" in code


def test_opengl_keeps_layouts_std430_shares_and_lowers_the_others(tmp_path):
    code = _flat(_translate(tmp_path, "opengl", NATURAL))
    # std430 gives vec3 a 16-byte stride and lays I out as MSL does.
    assert re.search(r"buffer \w+ { vec3 v\[\]; }", code)
    assert re.search(r"buffer \w+ { I s\[\]; }", code)
    assert re.search(r"buffer \w+ { uint t\[\]; }", code)
    assert "uintBitsToFloat(t[((uint(i) * 8u) + 6u)])" in code
    if not shutil.which("glslangValidator"):
        pytest.skip("glslangValidator is not on PATH")
    path = tmp_path / "shader.comp"
    path.write_text(_translate(tmp_path, "opengl", NATURAL), encoding="utf-8")
    _run(["glslangValidator", "-S", "comp", str(path)])


def test_spirv_lays_out_matrix_buffers_and_lowers_the_others(tmp_path):
    source = NATURAL.replace(
        "device float* o [[buffer(3)]]",
        "device float* o [[buffer(3)]], device const float3x3* r [[buffer(4)]]",
    ).replace("o[i] = v[i].y", "o[i] = r[i][1].z + v[i].y")
    assembly = _translate(tmp_path, "vulkan", source, format_output=True)
    assert "OpTypeRuntimeArray %uint" in assembly
    assert re.search(r"OpMemberDecorate %\w+ 0 ColMajor", assembly)
    assert re.search(r"OpMemberDecorate %\w+ 0 MatrixStride 16", assembly)
    if not (shutil.which("spirv-as") and shutil.which("spirv-val")):
        pytest.skip("SPIRV-Tools are not on PATH")
    path = tmp_path / "shader.spvasm"
    path.write_text(assembly, encoding="utf-8")
    binary = tmp_path / "shader.spv"
    _run(["spirv-as", "--target-env", "vulkan1.1", str(path), "-o", str(binary)])
    _run(["spirv-val", "--target-env", "vulkan1.1", str(binary)])


def test_hlsl_reads_natural_layouts_it_cannot_declare_from_words(tmp_path):
    # Three 8-byte columns of 16-bit values, against HLSL's 18 bytes: a matrix with gaps between its columns.
    source = _kernel("half3x3")
    assert "RWStructuredBuffer<uint> b" in _translate(tmp_path, "directx", source)
    words = [
        struct.unpack("<2I", struct.pack("<4e", *range(k, k + 4))) for k in range(9)
    ]
    words = [word for pair in words for word in pair]
    (written,) = kernel_values(tmp_path, source, "directx", [("I", words)], 1)
    before, after = struct.pack("<18I", *words), struct.pack("<18I", *written)
    for column in range(3):
        assert after[24 + 8 * column :][:6] == before[8 * column :][:6]
    assert after[:24] == before[:24] and after[48:] == before[48:]


@pytest.mark.parametrize("target", ("vulkan", "directx", "opengl", "wgsl", "rust"))
def test_a_local_pointer_reads_padded_elements(tmp_path, target):
    source = (
        PRELUDE
        + "kernel void k(device const float3* v [[buffer(0)]], device float* o [[buffer(1)]], "
        + "uint i [[thread_position_in_grid]]) { device const float3* w = v + 1u; o[i] = w[i].y; }\n"
    )
    values = [float(value) for value in range(12)]
    _, written = kernel_values(
        tmp_path, source, target, [("f", values), ("f", [0.0] * 2)], 2
    )
    assert list(written) == [5.0, 9.0]


GLOBAL = """
shader main {
    struct T { vec3 a; float b; }
    @buffer_layout(metal) RWStructuredBuffer<T> t;
    compute {
        @ stage_entry
        void k(uint id @gl_GlobalInvocationID) {
            T u = t[id + 1u];
            t[id] = u;
            t[id].b += 1.0;
        }
    }
}
"""


@pytest.mark.parametrize("backend", ("directx", "opengl", "vulkan"))
def test_global_natural_buffers_use_helpers(tmp_path, backend):
    code = _flat(
        _translate(tmp_path, backend, GLOBAL, suffix="cgl", format_output=True)
    )
    if backend == "vulkan":
        assert "OpTypeRuntimeArray %uint" in code
        return
    if backend == "directx":
        assert "T u = __cgl_load_T_layout(t[(id + 1u)]);" in code
        assert "t[id].a = u.a; t[id].b = u.b;" in code
        return
    # GLSL reserves the double underscore, so the OpenGL generator renames the helpers.
    assert re.search(r"cgl_t_load_T\(\(?uint\(\(?id \+ 1u\)?\) \* 8u\)?\)", code)
    assert "cgl_t_store_T" in code
    assert "(uint(id) * 8u) + 4u" in code
