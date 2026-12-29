"""CUDA and HIP kernels that write to a compute built-in parameter write to a local copy of it.

HLSL and Metal pass a system value such as ``uint3 id : SV_DispatchThreadID`` by value, so the entry point may change
it. CUDA and HIP output replaces the parameter with an expression of ``blockIdx`` and ``threadIdx``, which cannot be
assigned: ``(blockIdx.x * blockDim.x + threadIdx.x) += 1``. The kernel is compiled and run here as host C++, and nvcc
and hipcc compile the whole translation when they are installed.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl

WRITTEN = """
RWStructuredBuffer<uint> outp : register(u0);

void bump(inout uint3 v) { v.x += 2; }

[numthreads(4, 2, 2)]
void CSMain(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID,
            uint3 local : SV_GroupThreadID, uint index : SV_GroupIndex) {
    id.xy++;
    ++id.z;
    id.x += 10;
    id[1] *= 3;
    bump(id);
    group = group + id;
    index *= 2;
    outp[0] = id.x;
    outp[1] = id.y;
    outp[2] = id.z;
    outp[3] = group.x;
    outp[4] = index;
    outp[5] = local.y;
}
"""

# The parameter is named like the function that builds its value. The first kernel only passes it to a function that has
# an overload with an inout parameter.
CONSTRUCTOR_NAMES = {
    "overload": (
        """
RWStructuredBuffer<uint> outp : register(u0);
uint readit(uint3 v) { return v.x; }
uint readit(inout float v) { v += 1; return (uint)v; }

[numthreads(4, 2, 2)]
void CSMain(uint3 make_uint3 : SV_DispatchThreadID) {
    outp[0] = readit(make_uint3);
}
"""
    ),
    "make_uint3": (
        """
RWStructuredBuffer<uint> outp : register(u0);

[numthreads(4, 2, 2)]
void CSMain(uint3 make_uint3 : SV_DispatchThreadID) {
    make_uint3.y += 2;
    outp[0] = make_uint3.y;
}
"""
    ),
    "make_uint2": (
        """
RWStructuredBuffer<uint> outp : register(u0);

[numthreads(4, 2, 2)]
void CSMain(uint2 make_uint2 : SV_DispatchThreadID) {
    make_uint2.y += 2;
    outp[0] = make_uint2.y;
}
"""
    ),
}

# blockIdx (1, 2, 3), threadIdx (3, 1, 1) and blockDim (4, 2, 2): id starts as (7, 5, 7) and index as 15.
RUN = """
#include <cstdio>
#define __device__
#define __global__
#define __launch_bounds__(count)
typedef unsigned int uint;
struct uint2 { unsigned int x, y; };
struct uint3 { unsigned int x, y, z; };
uint2 make_uint2(unsigned int x, unsigned int y) { return {x, y}; }
uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { return {x, y, z}; }
uint3 blockIdx{1, 2, 3}, threadIdx{3, 1, 1}, blockDim{4, 2, 2}, gridDim{8, 8, 8};
%s
int main() {
    unsigned int values[6] = {};
    outp = values;
    CSMain();
    for (unsigned int value : values) std::printf("%%u ", value);
}
"""


def _translate(tmp_path, source, backend, suffix="hlsl"):
    path = tmp_path / f"probe.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_a_written_builtin_is_copied_to_a_local(tmp_path, backend):
    code = _translate(tmp_path, WRITTEN, backend)

    assert (
        "    uint3 id = make_uint3((blockIdx.x * blockDim.x + threadIdx.x), "
        "(blockIdx.y * blockDim.y + threadIdx.y), (blockIdx.z * blockDim.z + threadIdx.z));"
    ) in code
    assert "uint3 group = make_uint3(blockIdx.x, blockIdx.y, blockIdx.z);" in code
    assert "    id.x += 10;" in code
    assert "    id.y *= 3;" in code
    assert "    bump(id);" in code
    # A built-in that is only read stays the expression.
    assert "uint3 local" not in code
    assert "outp[5] = threadIdx.y;" in code


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize(
    "declared, copy",
    [
        ("uint2", "uint2 id = make_uint2((blockIdx.x * blockDim.x + threadIdx.x), "),
        ("uint", " id = (blockIdx.x * blockDim.x + threadIdx.x);"),
    ],
)
def test_a_narrower_dispatch_id_is_copied_at_its_width(
    tmp_path, backend, declared, copy
):
    source = f"""
    RWStructuredBuffer<uint> outp : register(u0);
    [numthreads(4, 1, 1)]
    void CSMain({declared} id : SV_DispatchThreadID) {{ id /= 2; outp[0] = id.x; }}
    """

    assert copy in _translate(tmp_path, source, backend)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_a_written_parameter_named_like_a_builtin_keeps_its_writes(tmp_path, backend):
    source = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void probe(device uint* outp [[buffer(0)]],
                      uint3 gl_GlobalInvocationID [[thread_position_in_grid]]) {
        gl_GlobalInvocationID.x += 1;
        outp[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.y;
    }
    """
    code = _translate(tmp_path, source, backend, "metal")

    assert "gl_GlobalInvocationID.x += 1;" in code
    assert "outp[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.y;" in code


def _run_on_host(tmp_path, source, backend):
    """The six values the kernel stores, compiled as host C++."""
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no host C++ compiler is installed")
    code = "\n".join(
        line
        for line in _translate(tmp_path, source, backend).splitlines()
        if not line.startswith("#")
    )
    program = tmp_path / "kernel.cpp"
    program.write_text(RUN % code, encoding="utf-8")
    binary = tmp_path / "kernel"
    subprocess.run(
        [compiler, "-std=c++17", str(program), "-o", str(binary)],
        check=True,
        timeout=120,
    )
    result = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=True, timeout=60
    )

    return result.stdout.split()


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_the_kernel_reads_what_it_wrote(tmp_path, backend):
    values = _run_on_host(tmp_path, WRITTEN, backend)

    assert values == ["20", "18", "8", "21", "30", "1"]


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("name", CONSTRUCTOR_NAMES)
def test_a_copy_does_not_hide_the_function_that_builds_it(tmp_path, backend, name):
    code = _translate(tmp_path, CONSTRUCTOR_NAMES[name], backend)

    function = "make_uint2" if name == "make_uint2" else "make_uint3"
    width = function[-1]
    assert f"uint{width} {function}_ = {function}((blockIdx.x" in code


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("name", CONSTRUCTOR_NAMES)
def test_a_parameter_named_like_a_constructor_keeps_its_value(tmp_path, backend, name):
    assert _run_on_host(tmp_path, CONSTRUCTOR_NAMES[name], backend)[0] == "7"


@pytest.mark.parametrize(
    "kernel",
    [WRITTEN, *CONSTRUCTOR_NAMES.values()],
    ids=["written", *CONSTRUCTOR_NAMES],
)
@pytest.mark.parametrize(
    "backend, tool, flags",
    [
        ("cuda", "nvcc", ["-std=c++17", "-c"]),
        ("hip", "hipcc", ["--offload-arch=gfx1100", "-std=c++17", "-c"]),
    ],
)
def test_the_reference_compiler_accepts_the_translation(
    tmp_path, backend, tool, flags, kernel
):
    compiler = shutil.which(tool)
    if compiler is None:
        pytest.skip(f"{tool} is not installed")
    source = tmp_path / ("probe.cu" if backend == "cuda" else "probe.hip")
    source.write_text(_translate(tmp_path, kernel, backend), encoding="utf-8")
    result = subprocess.run(
        [compiler, *flags, str(source), "-o", str(tmp_path / "probe.o")],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
