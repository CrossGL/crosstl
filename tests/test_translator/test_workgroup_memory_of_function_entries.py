"""Workgroup memory in programs whose compute entry is a function outside every stage.

OpenCL C, Rust and Mojo have no workgroup variable outside a kernel: the kernel declares it and hands it to the helper
functions that use it. That covers variables the program declares and those a semantic pass adds for a collective.
"""

import re

import pytest

import crosstl

SUM = """
shader S {
  @compute @workgroup_size(4, 1, 1)
  void run(RWStructuredBuffer<float> o @binding(0), uvec3 id @ gl_GlobalInvocationID) {
    o[id.x] = workgroupAdd(float(id.x));
  }
}
"""

STAGE_SUM = """
shader S {
  compute {
    RWStructuredBuffer<float> o @binding(0);
    layout(local_size_x = 4) in;
    void main() { o[gl_GlobalInvocationID.x] = workgroupAdd(float(gl_GlobalInvocationID.x)); }
  }
}
"""

SCALAR = """
shader S {
  groupshared float total;
  float share(uint i, float v) {
    if (i == 0u) { total = v; }
    workgroupBarrier();
    return total;
  }
  @compute @workgroup_size(4, 1, 1)
  void run(RWStructuredBuffer<float> o @binding(0), uvec3 id @ gl_GlobalInvocationID,
           uint i @ gl_LocalInvocationIndex) {
    o[id.x] = share(i, float(id.x));
  }
  @compute @workgroup_size(4, 1, 1)
  void plain(RWStructuredBuffer<float> o @binding(0), uvec3 id @ gl_GlobalInvocationID) { o[id.x] = 2.0; }
}
"""

DECLARATION = {
    "opencl": r"__local float {}\[4\];",
    "rust": r"#\[spirv\(workgroup\)\] {}: &mut \[f32; 4\]",
    "mojo": (
        r"var {} = stack_allocation\[4, Float32, address_space=AddressSpace.SHARED\]\(\)"
    ),
}


def translate(tmp_path, source, target):
    path = tmp_path / "program.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", sorted(DECLARATION))
@pytest.mark.parametrize("source", [SUM, STAGE_SUM], ids=["function", "stage"])
def test_a_collective_reaches_the_memory_of_its_helper(tmp_path, source, target):
    output = translate(tmp_path, source, target)
    name = "cgl_rule_wgc_float"
    assert len(re.findall(DECLARATION[target].format(name), output)) == 1
    calls = [
        line
        for line in output.splitlines()
        if "cgl_rule_wgc_workgroupAdd_float(" in line and " = " in line
    ]
    assert len(calls) == 1
    assert re.search(rf"\b{name}\)", calls[0])


def test_mojo_allocates_a_shared_value_in_the_kernels_that_use_it(tmp_path):
    output = translate(tmp_path, SCALAR, "mojo")
    kernel, other = output.split("def run(")[1].split("def plain(")
    allocation = (
        "var total = stack_allocation[1, Float32, address_space=AddressSpace.SHARED]()"
    )
    assert allocation in kernel
    assert allocation not in other
    assert "total[0] = v" in output
    assert "return total[0]" in output


@pytest.mark.parametrize("target", ["opencl", "rust"])
def test_a_shared_value_is_declared_by_the_kernel_that_uses_it(tmp_path, target):
    output = translate(tmp_path, SCALAR, target)
    declaration = {
        "opencl": "__local float total;",
        "rust": "#[spirv(workgroup)] total: &mut f32",
    }[target]
    assert output.count(declaration) == 1
