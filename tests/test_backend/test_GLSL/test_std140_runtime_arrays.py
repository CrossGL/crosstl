"""GLSL input keeps the std140 element stride of a storage block holding one runtime array.

A block whose only member is a runtime array imports as a CrossGL structured buffer, which every generator lays
out with std430 strides. std140 rounds an array's stride up to 16 bytes (GLSL 4.60 section 7.6.2.2, rule 4), so
``layout(std140) buffer Old { float olds[]; }`` imported as ``RWStructuredBuffer<float>`` read every element at
the wrong offset. A std140 element whose stride differs keeps the block form; one whose stride is the same
(``vec4``, ``mat4``, ``dvec2``) still imports as a structured buffer.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.GLSL.std140_element_strides import std140_stride_is_std430_stride

SOURCE = """#version 460
layout(local_size_x = 64) in;
{default}
layout({layout}binding = 2) buffer Old {{ {element} olds[]; }} o;
void main() {{ o.olds[gl_GlobalInvocationID.x] = {element}(1.0); }}
"""


def _translate(tmp_path, backend, element, layout="std140, ", default=""):
    path = tmp_path / "shader.comp"
    path.write_text(
        SOURCE.format(element=element, layout=layout, default=default),
        encoding="utf-8",
    )
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("element", ["float", "int", "vec2", "uvec2", "double", "mat2"])
def test_std140_element_with_a_rounded_stride_keeps_the_block(tmp_path, element):
    crossgl = _translate(tmp_path, "cgl", element)
    assert "RWStructuredBuffer" not in crossgl
    assert "@glsl_buffer_block(std140)" in crossgl
    assert f"{element} olds[];" in crossgl


def test_default_std140_buffer_layout_keeps_the_block(tmp_path):
    crossgl = _translate(
        tmp_path, "cgl", "float", layout="", default="layout(std140) buffer;"
    )
    assert "RWStructuredBuffer" not in crossgl
    assert "@glsl_buffer_block(std140)" in crossgl


@pytest.mark.parametrize("element", ["vec4", "ivec4", "vec3", "mat4", "dvec2"])
def test_std140_element_with_the_std430_stride_is_a_structured_buffer(
    tmp_path, element
):
    crossgl = _translate(tmp_path, "cgl", element)
    assert f"RWStructuredBuffer<{element}> o" in crossgl


def test_std430_scalar_runtime_array_is_a_structured_buffer(tmp_path):
    crossgl = _translate(tmp_path, "cgl", "float", layout="std430, ")
    assert "RWStructuredBuffer<float> o" in crossgl


def test_std140_float_elements_are_16_bytes_apart_in_every_target(tmp_path):
    assert "ArrayStride 16" in _translate(tmp_path, "vulkan", "float")
    assert "* 16" in _translate(tmp_path, "directx", "float")
    assert "* 16" in _translate(tmp_path, "metal", "float")
    assert "layout(std140, binding = 2) buffer Old" in _translate(
        tmp_path, "opengl", "float"
    )


def test_std140_float_elements_validate_as_spirv(tmp_path):
    if not (shutil.which("spirv-as") and shutil.which("spirv-val")):
        pytest.skip("SPIRV-Tools are not on PATH")
    assembly = tmp_path / "shader.spvasm"
    assembly.write_text(_translate(tmp_path, "vulkan", "float"), encoding="utf-8")
    binary = tmp_path / "shader.spv"
    for command in (
        ["spirv-as", "--target-env", "vulkan1.1", str(assembly), "-o", str(binary)],
        ["spirv-val", "--target-env", "vulkan1.1", str(binary)],
    ):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "type_name, same",
    [
        ("float", False),
        ("bool", False),
        ("vec2", False),
        ("f16vec4", False),
        ("i8vec4", False),
        ("vec3", True),
        ("vec4", True),
        ("bvec4", True),
        ("u64vec2", True),
        ("dvec2", True),
        ("double", False),
        ("mat2", False),
        ("mat3x2", False),
        ("mat2x3", True),
        ("mat4", True),
        ("dmat2", True),
        ("f16mat4", False),
        ("Particle", False),
    ],
)
def test_std140_stride_comparison(type_name, same):
    assert std140_stride_is_std430_stride(type_name) is same
