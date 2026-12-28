"""Threadgroup memory arguments of Metal kernels, whose size the host sets (#5495)."""

from __future__ import annotations

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from tests.test_translator.test_memory_views import (
    _assembly,
    _run,
    _vulkan_runtime,
    lowering,
)

KERNEL = """#include <metal_stdlib>
using namespace metal;
void keep(threadgroup int* cells, int value, uint at) { cells[at] = value; }
kernel void sort(device int* data [[buffer(0)]], threadgroup int* scratch [[threadgroup(0)]],
                 threadgroup short* order [[threadgroup(1)]],
                 ushort3 place [[thread_position_in_threadgroup]],
                 uint i [[thread_position_in_grid]]) {
    keep(scratch, data[i], place.x);
    order[place.x] = short(i + 5);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    data[i + 1] = scratch[place.x] * 10 + int(order[place.x]);
}
"""
DECLARED = {
    "directx": (
        r"static const int sort_scratch_bytes = 8192;",
        r"groupshared int sort_scratch\[\(?sort_scratch_bytes / 4\)?\]",
    ),
    "slang": (
        r"constant_id\((\d+)\)\] const int sort_scratch_bytes = 8192;",
        r"groupshared int scratch\[\(?sort_scratch_bytes / 4\)?\]",
    ),
    "vulkan": (r"OpDecorate %\d+ SpecId (\d+)", r"OpVariable %\d+ Workgroup"),
    "wgsl": (
        r"override sort_scratch_bytes: i32 = 8192;",
        r"var<workgroup> scratch: array<i32, \(?sort_scratch_bytes / 4\)?>;",
    ),
}


def _dxc(tmp_path, code, group, *arguments):
    source = tmp_path / "out.hlsl"
    source.write_text(code, encoding="utf-8")
    command = ["dxc", "-T", "cs_6_2", "-enable-16bit-types", "-E", "CSMain"]
    command += [f"-DCROSSGL_WORKGROUP_SIZE_{axis}={group}" for axis in "XYZ"]
    return subprocess.run(
        [*command, str(source), *arguments], capture_output=True, text=True
    )


def _dxc_assembly(tmp_path, code):
    ran = _dxc(tmp_path, code, 1, "-spirv", "-fspv-target-env=vulkan1.1")
    assert ran.returncode == 0, ran.stderr + code
    return ran.stdout


@pytest.fixture(name="code")
def _code(tmp_path, request):
    path = tmp_path / "kernel.metal"
    path.write_text(KERNEL, encoding="utf-8")
    return crosstl.translate(str(path), request.param, format_output=False)


@pytest.mark.parametrize(
    ("target", "code"), [(target, target) for target in DECLARED], indirect=["code"]
)
def test_the_host_sizes_the_memory(tmp_path, target, code):
    for pattern in DECLARED[target]:
        assert re.search(pattern, code), code
    ids = re.findall(DECLARED["vulkan"][0], code) if target == "vulkan" else []
    assert len(ids) == len(set(ids))
    if target == "wgsl":
        # naga writes no SPIR-V for a module with pipeline overrides, which the host fixes.
        if shutil.which("naga") is None:
            pytest.skip("naga is not installed")
        module = tmp_path / "out.wgsl"
        module.write_text(code, encoding="utf-8")
        ran = subprocess.run(["naga", str(module)], capture_output=True, text=True)
        assert ran.returncode == 0, ran.stdout + ran.stderr + code
        return
    if not shutil.which("spirv-as") or not (
        target == "vulkan"
        or lowering.can_lower(target)
        or (target == "directx" and shutil.which("dxc"))
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    if target == "directx":
        assembly = _dxc_assembly(tmp_path, code)
    else:
        assembly = _assembly(target, code)
    data = (7).to_bytes(4, "little") + bytes(4)
    (out,) = _run(tmp_path, env, assembly, [data])
    assert int.from_bytes(out[4:], "little") == 75


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not installed")
@pytest.mark.parametrize("code", ["directx"], indirect=True)
def test_a_variant_of_hlsl_sizes_the_memory(tmp_path, code):
    """The host rewrites the constant and compiles the variant; the arrays follow it."""
    assert "groupshared int sort_scratch[(sort_scratch_bytes / 4)];" in code
    for size, compiles in (("64", True), ("65536", False)):
        variant = code.replace(
            "sort_scratch_bytes = 8192", f"sort_scratch_bytes = {size}"
        )
        ran = _dxc(tmp_path, variant, 4)
        # Direct3D gives a thread group 32,768 bytes.
        assert (ran.returncode == 0) == compiles, ran.stderr
        assert compiles or "32768" in ran.stderr


def test_an_array_in_a_function_names_its_specialization_constant(tmp_path):
    path = tmp_path / "shader.cgl"
    path.write_text("""shader main {
    @constant_id(0) const int N = 16;
    void add(threadgroup float* s, uint i) { s[i] += 1; }
    compute {
        layout(local_size_x = 4) in;
        void main(RWStructuredBuffer<float> o @buffer(0), uint i @gl_LocalInvocationIndex) {
            threadgroup float s[N / 4]; s[i] = 1; add(s, i); o[i] = s[i];
        }
    }
}""")
    code = crosstl.translate(str(path), "directx", format_output=False)
    assert "static const int N = 16;" in code
    assert "groupshared float main_s[(N / 4)];" in code


VIEWED = """#include <metal_stdlib>
using namespace metal;
struct Args { int offset; };
void add(constant Args& args, device const char* mask, device char* dst, threadgroup half* scratch, uint lane) {
    threadgroup float* sums = (threadgroup float*) (scratch + args.offset);
    threadgroup float4* rows = (threadgroup float4*) (scratch + args.offset);
    threadgroup half2* pairs = (threadgroup half2*) (scratch + args.offset + 32);
    device const half* read = (device const half*) (mask + 4);
    rows[lane] = float4(read[lane], 1, 2, 3);
    pairs[lane] = half2(read[lane], lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* out = (device float*) dst + lane;
    *out = sums[4 * (3 - lane)] * 10 + sums[4 * lane + 2] + pairs[3 - lane].y * 100;
}
kernel void run(constant Args& args [[buffer(0)]], device const char* mask [[buffer(1)]], device char* dst [[buffer(2)]],
                threadgroup half* scratch [[threadgroup(0)]], uint lane [[thread_index_in_threadgroup]]) {
    add(args, mask, dst, scratch, lane);
}
"""


def test_glsl_reads_the_memory_as_other_types(tmp_path):
    """The kernel reads its argument of halves as vectors, floats and pairs, which a GLSL array cannot be."""
    path = tmp_path / "kernel.metal"
    path.write_text(VIEWED, encoding="utf-8")
    code = crosstl.translate(str(path), "opengl", format_output=False)
    macro = "CROSSGL_THREADGROUP_RUN_SCRATCH_EXTENT"
    # The macro counts halves, as it does for a kernel that reads halves alone.
    assert f"shared uint scratch[((({macro} * 2) + 3) / 4)];" in code
    assert code.index(f"#ifndef {macro}\n#error") < code.index("shared uint scratch")
    version, rest = code.split("\n", 1)
    code = f"{version}\n#define {macro} 64\n{rest}"
    code = code.replace("local_size_x = 1,", "local_size_x = 4,")
    if not shutil.which("spirv-as") or not lowering.can_lower("glsl"):
        pytest.skip("glslang or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    halves = struct.pack("<4x4e", 5, 6, 7, 8)
    _args, _mask, out = _run(
        tmp_path, env, _assembly("glsl", code), [bytes(16), halves, bytes(16)]
    )
    # Ten times the row of the opposite lane, the third component of the lane's own, and the opposite pair.
    assert struct.unpack("<4f", out) == (382.0, 272.0, 162.0, 52.0)


def test_each_glsl_kernel_asks_for_its_own_memory(tmp_path):
    """The program of one kernel does not make the host size the memory of the others."""
    path = tmp_path / "kernels.metal"
    head, kernel = VIEWED.split("kernel void run(", 1)
    kernels = [f"kernel void {name}({kernel}" for name in ("first", "second")]
    path.write_text(head + "\n".join(kernels), encoding="utf-8")
    programs = crosstl.translate_artifacts(str(path), "opengl", format_output=False)
    asked = [re.findall(r"#ifndef (CROSSGL_THREADGROUP_\w+)", p.code) for p in programs]
    assert sorted(asked) == [
        ["CROSSGL_THREADGROUP_FIRST_SCRATCH_EXTENT"],
        ["CROSSGL_THREADGROUP_SECOND_SCRATCH_EXTENT"],
    ]
