"""HLSL stores a groupshared bfloat16 array in 16 bits per element, so that 32 KiB hold as many as in Metal."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen

METAL = """#include <metal_stdlib>
using namespace metal;
struct Reader {
  const threadgroup bfloat* src;
  bfloat read(uint offset) const { return src[offset]; }
};
[[kernel, max_total_threads_per_threadgroup(64)]]
void wide(device const bfloat* input [[buffer(0)]],
          device float* output [[buffer(1)]],
          uint index [[thread_index_in_threadgroup]]) {
  threadgroup bfloat tiles[12288];
  tiles[index] = input[index];
  tiles[index + 64] = bfloat(1.5f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Reader reader{tiles};
  output[index] = float(reader.read(index)) + float(tiles[index + 64]);
}
"""
CROSSGL = """
shader Shared {
    groupshared bfloat16 tiles[12288];
    RWStructuredBuffer<float> result;
    compute {
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_LocalInvocationIndex;
            tiles[i] = bfloat16(2.5);
            result[i] = float(tiles[i]);
        }
    }
}
"""


def compile_hlsl(tmp_path, code):
    if shutil.which("dxc") is None:
        pytest.skip("dxc is not installed")
    path = tmp_path / "out.hlsl"
    path.write_text(code)
    sizes = [f"-DCROSSGL_WORKGROUP_SIZE_{axis}=1" for axis in "XYZ"]
    result = subprocess.run(
        ["dxc", "-T", "cs_6_2", "-enable-16bit-types", "-HV", "2021", *sizes]
        + ["-E", "CSMain", str(path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_aggregate_pointer_to_threadgroup_bfloat_keeps_16_bit_elements(tmp_path):
    path = tmp_path / "wide.metal"
    path.write_text(METAL)
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "groupshared uint16_t crosstl_workgroup_tiles[12288];" in code
    assert "groupshared uint crosstl_workgroup_tiles" not in code
    compile_hlsl(tmp_path, code)


def test_program_scope_bfloat_array_keeps_16_bit_elements(tmp_path):
    path = tmp_path / "shared.cgl"
    path.write_text(CROSSGL)
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "groupshared uint16_t tiles[12288];" in code
    assert "tiles[i] = uint16_t(" in code
    compile_hlsl(tmp_path, code)


def test_profiles_without_16_bit_types_keep_a_word_per_element():
    code = HLSLCodeGen(target_profile="dx11").generate(
        crosstl.translator.parse(CROSSGL)
    )
    assert "groupshared uint tiles[12288];" in code
