"""GLSL for SPIR-V cannot assign an aggregate containing a specialization-sized array."""

import shutil
import struct
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import vulkan_environment
from tests.test_translator.test_memory_pointers import _vulkan_runtime

VERTEX = """
shader Test {
    struct Inputs {
        float4 tint[COUNT];
        float4 base;
    }
    const int COUNT @constant_id(16) = 3;
    vertex {
        float4 colors[COUNT] @input @location(0);
        float4 data @input @location(8);
        float4 color @output @location(0);
        void main() {
            int cglArrayIndex = 1;
            Inputs input;
            input = Inputs(colors, data);
            color = input.tint[cglArrayIndex] + input.base;
        }
    }
}
"""

COMPUTE = """
shader Verify {
  const int COUNT @constant_id(0) = 3;
  struct Samples { uint data[COUNT]; uint base; };
  compute {
    layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
    buffer uint* results;
    void main() {
      uint values[COUNT];
      uint bias = 71u;
      for (int index = 0; index < COUNT; index++) {
        values[index] = 3u * uint(index) + 19u;
      }
      Samples temp = Samples(values, bias);
      Samples clone;
      clone = temp;
      for (int index = 0; index < COUNT; index++) {
        results[index] = clone.data[index] + clone.base;
      }
    }
  }
}
"""


def _glsl(tmp_path, source):
    path = tmp_path / "input.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend="opengl", format_output=False)


def _compile(tmp_path, code, stage, mode):
    if not shutil.which("glslangValidator"):
        pytest.skip("needs glslangValidator")
    shader = tmp_path / f"output.{stage}"
    shader.write_text(code)
    binary = tmp_path / "shader.spv"
    command = ["glslangValidator", mode, str(shader), "-o", str(binary)]
    compiled = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    if shutil.which("spirv-val"):
        subprocess.run(["spirv-val", str(binary)], check=True, timeout=60)
    return binary


def test_whole_assignment_copies_fields_without_shadowing_the_index(tmp_path):
    code = _glsl(tmp_path, VERTEX)
    assert "input_ = Inputs(" not in code
    assert "input_.tint.length()" in code
    assert "input_.base = data;" in code
    assert "for (int cglArrayIndex =" not in code
    assert "input_.tint[cglArrayIndex]" in code


def test_ordinary_array_keeps_a_single_constructor(tmp_path):
    fixed = VERTEX.replace("[COUNT]", "[3]")
    assert "input_ = Inputs(colors, data);" in _glsl(tmp_path, fixed)


@pytest.mark.parametrize("mode", ["-G", "-V"])
def test_specialized_vertex_input_compiles_for_spirv(tmp_path, mode):
    _compile(tmp_path, _glsl(tmp_path, VERTEX), "vert", mode)


def test_derived_size_uses_the_same_specialized_copy(tmp_path):
    source = COMPUTE.replace(
        "COUNT @constant_id(0) = 3;",
        "SIZE @constant_id(0) = 1; const int DIM = SIZE * 2; const int COUNT = DIM + 1;",
    )
    code = _glsl(tmp_path, source)
    assert "temp.data.length()" in code and "clone.data.length()" in code
    _compile(tmp_path, code, "comp", "-V")


def test_two_dimensions_keep_the_outer_specialization_and_inner_stride(tmp_path):
    rows = (
        COMPUTE.replace("data[COUNT]", "data[COUNT][2]")
        .replace("values[COUNT]", "values[COUNT][2]")
        .replace("values[index] =", "values[index][0] = 1u; values[index][1] =")
        .replace("clone.data[index] +", "clone.data[index][0] + clone.data[index][1] +")
    )
    _compile(tmp_path, _glsl(tmp_path, rows), "comp", "-V")


def test_local_initialization_and_copy_follow_the_chosen_length(tmp_path):
    code = _glsl(tmp_path, COMPUTE)
    assert "temp.data.length()" in code and "clone.data.length()" in code
    binary = _compile(tmp_path, code, "comp", "-V")
    env = _vulkan_runtime()
    if not env:
        pytest.skip("needs a Vulkan compute runner")
    output = tmp_path / "values.bin"
    for count in (1, 3, 7):
        output.write_bytes(struct.pack("<8I", *([888] * 8)))
        ran = subprocess.run(
            [
                env["CROSSTL_CONFORMANCE_VKRUN"],
                str(binary),
                "main",
                "1",
                "1",
                "1",
                f"0:inout:{output}",
                f"spec0:{count:08x}",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            env=vulkan_environment(env),
        )
        assert ran.returncode == 0 and ran.stdout.startswith("ok"), (
            ran.stdout + ran.stderr
        )
        assert list(struct.unpack("<8I", output.read_bytes())) == [
            *(90 + 3 * index for index in range(count)),
            *([888] * (8 - count)),
        ]
