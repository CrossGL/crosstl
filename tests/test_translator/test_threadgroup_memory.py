"""Metal's threadgroup arguments and variables are workgroup memory on every target.

CUDA, HIP and Rust output declared ``threadgroup int total;`` in a kernel's body as a local of each invocation, so
the threads of a group never saw each other's values, with no diagnostic; Mojo refused a single value. A threadgroup
reference argument was an entry parameter that HLSL and SPIR-V cannot have and a private copy in CUDA and HIP.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.semantics import threadgroup_memory
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

METAL = """
#include <metal_stdlib>
using namespace metal;
struct Tally { int count; float scale[3]; };
kernel void k(device int *out [[buffer(0)]], threadgroup int &total [[threadgroup(0)]],
              threadgroup Tally &tally [[threadgroup(1)]], uint i [[thread_position_in_grid]]) {
    threadgroup int tile[4];
    threadgroup int first;
    total = 1;
    tally.scale[1] = 2.0f;
    tile[i % 4] = int(i);
    first = tile[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = total + int(tally.scale[1]) + tile[1] + first;
}
"""

# Four invocations share a group; only the first of them writes, and all of them read.
SHARED = """
shader Shared {
    struct Tally { int count; float scale[3]; };
    int twice(int value) { return value * 2; }
    compute {
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        void main(inout threadgroup int total @threadgroup(0), inout threadgroup Tally tally @threadgroup(1),
                  RWStructuredBuffer<int> out_ @buffer(0), uint lane @gl_LocalInvocationID,
                  uint i @gl_GlobalInvocationID, uint group @gl_WorkGroupID) {
            threadgroup int tile[4];
            tile[lane] = int(i) + 1;
            if (lane == 0u) {
                int first = 5;
                total = int(group) * 100 + first;
                tally.scale[2] = 7.0;
            } else {
                threadgroup int first;
                if (lane == 1u) { first = 3; }
            }
            barrier();
            out_[i] = twice(total) + int(tally.scale[2]) + tile[3u - lane];
        }
    }
}
"""


def translate(tmp_path, source, extension, backend):
    path = tmp_path / f"kernel.{extension}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize(
    "target", ["vulkan", "opengl", "directx", "wgsl", "cuda", "hip"]
)
def test_local_references_need_no_program_name_scan(monkeypatch, target):
    program = parse(SHARED)
    entry = next(iter(program.stages.values())).entry_point

    def unexpected(_program):
        pytest.fail("A declaration that stays in the entry needs no global name")

    monkeypatch.setattr(threadgroup_memory, "_ProgramNames", unexpected)
    threadgroup_memory.place_threadgroup_memory(program, target)
    total, tally = entry.body.statements[:2]
    assert (total.name, tally.name) == ("total", "tally")
    qualifier = "shared" if target in ("cuda", "hip") else "threadgroup"
    assert total.qualifiers == tally.qualifiers == [qualifier]
    assert not {"total", "tally"}.intersection(p.name for p in entry.parameters)


def test_one_name_scan_retains_declarations_and_free_identifiers(monkeypatch):
    program = parse("""shader K {
        int twice(int tile) { return tile * 2; }
        compute {
            void main() {
                shared int tile;
                int tile_1 = 4;
                tile = tile_2;
                int observed = tile;
            }
        }
    }""")
    entry = next(iter(program.stages.values())).entry_point
    walk = threadgroup_memory._walk
    scans = []

    def record(node):
        if node is program:
            scans.append(node)
        return walk(node)

    monkeypatch.setattr(threadgroup_memory, "_walk", record)
    threadgroup_memory.name_group_memory_apart(program, "wgsl")
    assert len(scans) == 1
    tile, local, _, observed = entry.body.statements
    assert tile.name == observed.initial_value.name == "tile_3"
    assert local.name == "tile_1"
    assert program.functions[0].parameters[0].name == "tile"


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_cuda_and_hip_declare_shared_memory(tmp_path, target):
    code = translate(tmp_path, METAL, "metal", target)
    for declaration in ("int total", "Tally tally", "int tile[4]", "int first"):
        assert f"__shared__ {declaration};" in code
    parameters = re.search(r"\bk\(([^)]*)\)", code).group(1)
    assert "total" not in parameters and "tally" not in parameters


def test_mojo_allocates_one_element_for_a_value(tmp_path):
    code = translate(tmp_path, METAL, "metal", "mojo")
    shared = "address_space=AddressSpace.SHARED]()"
    assert f"var total = stack_allocation[1, Int32, {shared}" in code
    assert f"var tally = stack_allocation[1, Tally, {shared}" in code
    assert f"var tile = stack_allocation[4, Int32, {shared}" in code
    assert "total[0] = 1" in code and "tally[0].scale[1] = " in code


def test_rust_takes_workgroup_references(tmp_path):
    code = translate(tmp_path, METAL, "metal", "rust")
    for parameter in ("total: &mut i32", "tally: &mut Tally", "tile: &mut [i32; 4]"):
        assert f"#[spirv(workgroup)] {parameter}" in code


def test_metal_keeps_the_arguments(tmp_path):
    code = translate(tmp_path, METAL, "metal", "metal")
    assert re.search(r"threadgroup int ?& ?total \[\[threadgroup\(0\)\]\]", code)
    assert re.search(r"threadgroup Tally ?& ?tally \[\[threadgroup\(1\)\]\]", code)


@pytest.mark.parametrize("target", ["glsl", "hlsl", "slang", "wgsl", "spirv", "rust"])
def test_the_threads_of_a_group_share_the_memory(tmp_path, target):
    code = translate(tmp_path, SHARED, "cgl", target)
    if not (
        validators.available(target)
        and validators.command("spirv-as")
        and validators.command("spirv-dis")
    ):
        pytest.skip(f"no {target} compiler is installed")
    assembly = execution.as_spirv(target, code)
    assert assembly, code
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(assembly, encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    # One group per element of the buffer; the invocations past its end write nothing.
    (out,) = run_compute(tmp_path, binary, [("i", [0] * 8)])
    assert out == [
        2 * (group * 100 + 5) + 7 + group * 4 + 4 - lane
        for group in range(2)
        for lane in range(4)
    ]
