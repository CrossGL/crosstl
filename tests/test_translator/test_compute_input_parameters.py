"""Built-in inputs of compute entries grouped in a structure, or declared with another type than the built-in's own.

GLSL output read an undeclared ``input`` for ``void CSMain(CSInput input)``, Metal output wrote a parameter no
compiler accepts, CUDA, HIP and Mojo output made it a kernel argument, and several targets refused ``int3 id :
SV_DispatchThreadID``. The entries now read the built-in variables into a local of the parameter's name.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics import ComputeInputParameterError

NESTED = """struct Ids { uint3 group : SV_GroupID; uint2 local : SV_GroupThreadID; };
struct CSInput { uint3 id : SV_DispatchThreadID; uint index : SV_GroupIndex; Ids ids; };
RWStructuredBuffer<uint> o;
uint weigh(CSInput i) { return i.ids.group.x * 100 + i.ids.local.x * 10 + i.index; }
[numthreads(4, 2, 1)] void CSMain(CSInput input) {
    uint slot = input.id.x;
    input.id.x += 5;
    o[slot] = weigh(input) + input.id.x * 1000;
}
"""

SIGNED = """RWStructuredBuffer<uint> o;
[numthreads(4, 1, 1)]
void CSMain(int2 id : SV_DispatchThreadID, int g : SV_GroupThreadID, int index : SV_GroupIndex) {
    o[id.x] = id.y + g * 10 - index;
}
"""

FLAT_WGSL = """struct ComputeInput {
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
}
@group(0) @binding(0) var<storage, read_write> o: array<u32>;
@compute @workgroup_size(4) fn main(input: ComputeInput) { o[input.id.x] = input.groups.x; }
"""


def translate(tmp_path, source, backend, suffix=".hlsl"):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def compiles(tmp_path, code, name, *command):
    """Compile ``code`` with ``command``, where the tool is installed."""
    if shutil.which(command[0]) is None:
        return
    path = tmp_path / name
    path.write_text(code)
    result = subprocess.run(
        [*command, str(path)], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr + code


def test_glsl_sets_the_structure_from_the_built_in_variables(tmp_path):
    code = translate(tmp_path, NESTED, "opengl")
    body = code[code.index("void main()") :]
    local = re.search(r"CSInput (\w+);", body)[1]
    for line in (
        f"{local}.id = gl_GlobalInvocationID;",
        f"{local}.index = gl_LocalInvocationIndex;",
        f"{local}.ids.group = gl_WorkGroupID;",
        f"{local}.ids.local = gl_LocalInvocationID.xy;",
        f"uint slot = {local}.id.x;",
    ):
        assert line in body, code
    compiles(tmp_path, code, "a.comp", "glslangValidator", "--target-env", "opengl")


def test_metal_passes_each_built_in_as_a_kernel_parameter(tmp_path):
    code = translate(tmp_path, NESTED, "metal")
    kernel = code[code.index("kernel void") :]
    assert "CSInput input;" in kernel
    assert not re.search(r"\(\s*CSInput input", kernel)
    assert "input.ids.local = thread_position_in_threadgroup.xy;" in kernel
    structures = code[: code.index("kernel void")]
    assert "[[" not in structures, code


@pytest.mark.parametrize(
    "backend, parameter, read",
    [
        ("cuda", r"CSMain\(\)", "input.index = (threadIdx.z * blockDim.y"),
        ("hip", r"CSMain\(\)", "input.index = (threadIdx.z * blockDim.y"),
        ("mojo", r"CSMain\(o: \w+", "input.index = local_invocation_index"),
        ("opencl", r"CSMain\(__global uint\* o\)", "get_local_linear_id()"),
    ],
)
def test_kernel_has_no_structure_argument(tmp_path, backend, parameter, read):
    code = translate(tmp_path, NESTED, backend)
    assert re.search(parameter, code), code
    assert read in code


def test_rust_reads_the_built_in_arguments(tmp_path):
    code = translate(tmp_path, NESTED, "rust")
    assert re.search(r"let mut input: CSInput = ", code), code
    assert "input.id = gl_GlobalInvocationID;" in code


@pytest.mark.parametrize("backend", ["wgsl", "vulkan"])
def test_nested_structure_is_flattened_where_built_ins_are_members_of_one(
    tmp_path, backend
):
    code = translate(tmp_path, NESTED, backend)
    if backend == "wgsl":
        structures = code[: code.index("fn weigh")]
        assert "@builtin" not in structures, code
        compiles(tmp_path, code, "a.wgsl", "naga")
    elif shutil.which("spirv-as") and shutil.which("spirv-val"):
        (tmp_path / "a.spvasm").write_text(code)
        for command in (["spirv-as", "a.spvasm", "-o", "a.spv"], ["spirv-val"]):
            command += [] if len(command) > 1 else ["a.spv"]
            result = subprocess.run(
                command, cwd=tmp_path, capture_output=True, text=True
            )
            assert result.returncode == 0, result.stderr


def test_structure_a_target_places_stays_a_parameter(tmp_path):
    code = translate(tmp_path, FLAT_WGSL, "wgsl", ".wgsl")
    assert re.search(r"fn \w+\(\w+: ComputeInput\)", code), code
    for backend in ("directx", "slang"):
        assert "CSMain(CSInput input)" in translate(tmp_path, NESTED, backend)


@pytest.mark.parametrize("backend", ["directx", "slang"])
def test_group_count_without_a_system_value_is_read_from_the_built_in(
    tmp_path, backend
):
    code = translate(tmp_path, FLAT_WGSL, backend, ".wgsl")
    assert not re.search(r"\(\s*ComputeInput \w+", code), code
    assert re.search(r"\w+\.groups = \w+", code), code
    if backend == "directx":
        entry = re.search(r"void (\w+)\([^)]*SV_", code)[1]
        compiles(tmp_path, code, "a.hlsl", "dxc", "-T", "cs_6_0", "-E", entry)


@pytest.mark.parametrize(
    "backend, lines",
    [
        (
            "opengl",
            ["int g = int(gl_LocalInvocationID.x);"],
        ),
        (
            "directx",
            ["int2 id = int2(", "int g = int(", "int index = int("],
        ),
        ("metal", ["int2 id = int2(", "int index = int("]),
        ("cuda", ["int g = int(threadIdx.x);"]),
        ("rust", ["let g: i32 = (gl_LocalInvocationID.x as i32);"]),
        ("slang", ["int2 id = int2(", "int index = int("]),
        ("opencl", ["int2 id = ", "int g = "]),
    ],
)
def test_signed_input_converts_the_unsigned_built_in(tmp_path, backend, lines):
    code = translate(tmp_path, SIGNED, backend)
    for line in lines:
        assert line in code, code
    if backend == "directx":
        compiles(tmp_path, code, "a.hlsl", "dxc", "-T", "cs_6_0", "-E", "CSMain")
    elif backend == "opengl":
        compiles(tmp_path, code, "a.comp", "glslangValidator", "-S", "comp")


@pytest.mark.parametrize(
    "source, suffix, size",
    [
        (NESTED, ".hlsl", "4, 2, 1"),
        (FLAT_WGSL, ".wgsl", "4, 1, 1"),
    ],
)
def test_opencl_kernel_has_the_workgroup_size_of_the_entry(
    tmp_path, source, suffix, size
):
    code = translate(tmp_path, source, "opencl", suffix)
    assert f"reqd_work_group_size({size})" in code


def test_unread_input_is_dropped(tmp_path):
    source = NESTED.replace("uint slot = input.id.x;", "uint slot = 0;")
    source = re.sub(r"input\.id\.x \+= 5;\s*o\[slot\].*", "o[slot] = 1;", source)
    code = translate(tmp_path, source, "cuda")
    assert "CSInput input" not in code
    assert "CSMain()" in code


@pytest.mark.parametrize(
    "member, reason",
    [
        ("float w : WEIGHT;", "member w is not a built-in input of a compute stage"),
        (
            "uint2 w : SV_GroupIndex;",
            "member w declares gl_LocalInvocationIndex with a type",
        ),
    ],
)
@pytest.mark.parametrize("backend", ["opengl", "metal", "cuda", "wgsl"])
def test_structure_with_another_member_is_refused(tmp_path, backend, member, reason):
    source = f"""struct CSInput {{ uint3 id : SV_DispatchThreadID; {member} }};
RWStructuredBuffer<uint> o;
[numthreads(1, 1, 1)] void CSMain(CSInput input) {{ o[input.id.x] = 1; }}
"""
    with pytest.raises(ComputeInputParameterError, match=reason):
        translate(tmp_path, source, backend)
