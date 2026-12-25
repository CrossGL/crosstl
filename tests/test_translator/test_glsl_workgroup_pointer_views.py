"""GLSL output of pointer views of a ``shared`` array (#4823).

``threadgroup float* words = (threadgroup float*)tile;`` over ``threadgroup float tile[128]`` views the array with
its own element type, so it is the array itself plus an offset. GLSL output refused every such view with "without a
concrete shared-array backing object" because the pointer binding did not look through the view. A view of another
type reads the 32-bit words of the array instead (see ``test_glsl_groupshared_word_views.py``).
"""

import shutil
import struct
import subprocess

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

SOURCE = """
shader main {
    compute {
        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
        buffer float* inp;
        buffer float* out_;
        void main() {
            uint lane = gl_LocalInvocationIndex;
            threadgroup %(element)s[128] tile;
            tile[lane] = %(element)s(inp[lane]);
            workgroupBarrier();
            threadgroup float* upper = (threadgroup float*)(tile + 64);
            threadgroup const float* view =
                (threadgroup const float*)((threadgroup float*)&tile[32]);
            float value = 0.0;
            if (lane < 64) { value = upper[lane] + view[lane]; }
            workgroupBarrier();
            out_[lane] = value;
        }
    }
}
"""

METAL_SOURCE = """
#include <metal_stdlib>
using namespace metal;
kernel void tg_pun_float(device const float* input [[buffer(0)]],
                         device float* output [[buffer(1)]],
                         uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float tile[128];
  tile[lane] = input[lane];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float value = tile[lane];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* words = reinterpret_cast<threadgroup float*>(tile);
  if (lane < 64) { words[lane] = value; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  output[lane] = value + words[lane & 63];
}
"""


def _translate(tmp_path, source, suffix=".cgl"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="opengl", format_output=False)


def _glslang(tmp_path, code, *defines):
    if shutil.which("glslangValidator") is None:
        return
    version, body = code.split("\n", 1)
    path = tmp_path / "out.comp"
    path.write_text(
        "\n".join([version, *(f"#define {d}" for d in defines), body]),
        encoding="utf-8",
    )
    result = subprocess.run(
        ["glslangValidator", "-S", "comp", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_same_type_views_index_the_shared_array(tmp_path):
    glsl = _translate(tmp_path, SOURCE % {"element": "float"})

    assert "shared float main_tile[128];" in glsl
    assert "int upper_offset = int(64);" in glsl
    assert "int view_offset = int(32);" in glsl
    assert "main_tile[(upper_offset + int(lane))]" in glsl
    assert "main_tile[(view_offset + int(lane))]" in glsl
    _glslang(tmp_path, glsl)


def test_metal_reinterpret_cast_to_its_own_element_type(tmp_path):
    glsl = _translate(tmp_path, METAL_SOURCE, ".metal")

    assert "int words_offset = int(0);" in glsl
    assert (
        "tg_pun_float_tile[(words_offset + int(gl_LocalInvocationIndex))] = value;" in (
            glsl
        )
    )
    _glslang(
        tmp_path,
        glsl,
        "CROSSGL_WORKGROUP_SIZE_X 128",
        "CROSSGL_WORKGROUP_SIZE_Y 1",
        "CROSSGL_WORKGROUP_SIZE_Z 1",
    )


@pytest.mark.parametrize("target", ["opengl", "directx"])
@pytest.mark.parametrize("element", ["uint", "int"])
def test_views_of_another_type_read_the_bits_of_the_shared_array(
    tmp_path, target, element
):
    bits = [0x3F800000 + 1024 * lane for lane in range(128)]
    given = list(struct.unpack("<128I", struct.pack("<128f", *bits)))
    source = SOURCE % {"element": element}
    _inp, out = _results(tmp_path, target, source, ".cgl", [given, [7] * 128])
    held = struct.unpack("<128f", struct.pack("<128I", *bits))
    sums = [held[64 + lane] + held[32 + lane] for lane in range(64)] + [0.0] * 64
    assert out == list(struct.unpack("<128I", struct.pack("<128f", *sums)))
