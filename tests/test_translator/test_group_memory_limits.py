"""HLSL entry points that need more group memory than every Direct3D device has state it for Shader Model 6.10."""

import re
import textwrap

import pytest

import crosstl
from crosstl.project.directx_toolchain import (
    directx_target_profiles_for_source,
    dxc_host_workgroup_size_check_arguments,
    dxc_profile_for_source,
)
from tools.coverage import validators

LIMIT = re.compile(
    r"\[GroupSharedLimit\((\d+)\)\]\s*\[numthreads\([^)]*\)\][^{]*?(\w+)\("
)

METAL = """
#include <metal_stdlib>
using namespace metal;
struct Entry { float3 a; int b; half c; };
static void fill(threadgroup Entry* table, uint i) { table[i * 100].b = int(i); }
kernel void large(device float* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
  threadgroup float a[10000];
  a[i * 100] = i;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  o[i] = a[(i ^ 1) * 100];
}
kernel void small(device float* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
  threadgroup float a[8192];
  a[i * 100] = i;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  o[i] = a[(i ^ 1) * 100];
}
kernel void records(device float* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
  threadgroup Entry table[2000];
  fill(table, i);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  o[i] = table[(i ^ 1) * 100].b;
}
"""

HLSL = """
static const uint COUNT = {count};
groupshared float a[COUNT];
RWStructuredBuffer<float> o : register(u0);
[GroupSharedLimit(65536)]
[numthreads(4, 1, 1)]
void main(uint i : SV_GroupIndex) {{
  a[i * 100] = i;
  GroupMemoryBarrierWithGroupSync();
  o[i] = a[(i ^ 1) * 100];
}}
"""

MESH = """
struct Vertex { float4 position : SV_Position; };
groupshared float a[7500];
[numthreads(4, 1, 1)]
[outputtopology("triangle")]
void main(uint i : SV_GroupIndex, out vertices Vertex v[4], out indices uint3 t[2]) {
  a[i * 100] = i;
  GroupMemoryBarrierWithGroupSync();
  SetMeshOutputCounts(4, 2);
  v[i].position = a[(i ^ 1) * 100];
  if (i < 2) t[i] = uint3(0, 1, 2);
}
"""


def _translate(tmp_path, suffix, source, target, **options):
    path = tmp_path / f"program{suffix}"
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False, **options)


def _stated(code):
    return {name: int(limit) for limit, name in LIMIT.findall(code)}


def test_only_the_kernels_over_the_limit_state_their_memory(tmp_path):
    code = _translate(tmp_path, ".metal", METAL, "directx")
    stated = _stated(code)
    assert len(stated) == 2 and code.count("GroupSharedLimit") == 2
    first, second = stated.values()
    assert first == 40000
    # The largest form of an entry: three floats, an int and a half in 4 bytes. Its padding does not count.
    assert 2000 * 18 <= second <= 2000 * 24


def test_a_stated_limit_is_counted_again(tmp_path):
    assert _stated(
        _translate(tmp_path, ".hlsl", HLSL.format(count=10000), "directx")
    ) == {"CSMain": 40000}
    code = _translate(tmp_path, ".hlsl", HLSL.format(count=1000), "directx")
    assert "GroupSharedLimit" not in code


def test_a_mesh_shader_has_a_lower_limit(tmp_path):
    code = _translate(tmp_path, ".hlsl", MESH, "directx")
    assert "[GroupSharedLimit(30000)]" in code


@pytest.mark.parametrize("target", ["opengl", "vulkan", "wgsl", "slang", "metal"])
def test_targets_with_a_limit_of_the_device_leave_it_out(tmp_path, target):
    code = _translate(tmp_path, ".hlsl", HLSL.format(count=10000), target)
    assert "GroupSharedLimit" not in code


def test_direct3d_11_has_no_such_attribute(tmp_path):
    from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
    from crosstl.translator.lexer import Lexer
    from crosstl.translator.parser import Parser

    source = HLSL.format(count=10000).replace("[GroupSharedLimit(65536)]\n", "")
    source = _translate(tmp_path, ".hlsl", source, "cgl")
    program = Parser(Lexer(source).tokens).parse()
    assert "GroupSharedLimit" in HLSLCodeGen().generate(program)
    program = Parser(Lexer(source).tokens).parse()
    generator = HLSLCodeGen(target_profile="dx11")
    assert "GroupSharedLimit" not in generator.generate(program)


def test_the_attribute_needs_shader_model_6_10(tmp_path):
    code = _translate(tmp_path, ".hlsl", HLSL.format(count=10000), "directx")
    assert dxc_profile_for_source("cs_6_0", code) == "cs_6_10"
    assert directx_target_profiles_for_source(code) == ("directx-12",)
    assert dxc_profile_for_source("cs_6_0", f"// {code!r}") == "cs_6_0"


@pytest.mark.parametrize("name", ["metal", "hlsl"])
def test_the_preview_compiler_accepts_the_programs(tmp_path, name):
    if not validators.available("hlsl", validators.HLSL_PREVIEW):
        pytest.skip("needs DXC's preview")
    source = {"metal": METAL, "hlsl": HLSL.format(count=10000)}[name]
    code = _translate(tmp_path, f".{name}", source, "directx")
    sizes = dxc_host_workgroup_size_check_arguments(code)[1::2]
    macros = "".join(f"#define {size.replace('=', ' ')}\n" for size in sizes)
    verdict = validators.validate(
        "hlsl", macros + code, "compute", target=validators.HLSL_PREVIEW
    )
    assert verdict.accepted, verdict.log
