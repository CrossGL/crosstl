"""The slots of entry-point resources in Slang output (:mod:`crosstl.translator.codegen.slang_entry_bindings`).

Slang numbers the parameters of an entry point in declaration order and ignores a binding written on one, so a Metal
kernel that lists ``out [[buffer(1)]]`` before ``a [[buffer(0)]]`` read its output as its input. Resources bound by
number are declared at module scope instead.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

METAL = "#include <metal_stdlib>\nusing namespace metal;\n"
RESOURCES = METAL + """
struct U { float4x4 mvp; float k; };
kernel void k(device float* o [[buffer(1)]], const device float* a [[buffer(0)]], constant U& u [[buffer(3)]],
              texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]],
              texture2d<float, access::write> img [[texture(1)]], uint i [[thread_position_in_grid]]) {
    o[i] = a[i] * u.k + tex.sample(s, float2(0), level(0)).x;
    img.write(float4(1), uint2(i, 0));
}
"""


def _translate(tmp_path, source, suffix="metal", backend="slang"):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _slots(code):
    """``{name: (binding, register)}`` of the resources declared at module scope."""
    found = re.findall(
        r"^\[\[vk::binding\((\d+), 0\)\]\] "
        r"(?:(?:globallycoherent|volatile|restrict|readonly|writeonly) )*"
        r"[\w<>]+ (\w+)(?:\[\d+\])? : register\((\w+)\);",
        code,
        re.MULTILINE,
    )
    return {name: (int(binding), register) for binding, name, register in found}


def _compiled_slots(tmp_path, code):
    """The bindings in slangc's SPIR-V, or ``None`` when the tools are missing."""
    if not (shutil.which("slangc") and shutil.which("spirv-dis")):
        return None
    source, binary = tmp_path / "out.slang", tmp_path / "out.spv"
    source.write_text(code, encoding="utf-8")
    for command in (
        ["slangc", str(source), "-target", "spirv", "-o", str(binary)],
        ["spirv-dis", "--no-color", str(binary)],
    ):
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
    return {
        name: int(slot)
        for name, slot in re.findall(r"OpDecorate %(\w+) Binding (\d+)", result.stdout)
    }


def test_metal_indices_are_the_bindings(tmp_path):
    code = _translate(tmp_path, RESOURCES)
    slots = _slots(code)
    assert "writeonly RWTexture2D<float4> img : register(u2);" in code
    # Buffers, then textures, then samplers: each keeps its index, or takes the next free binding.
    assert slots == {
        "o": (1, "u1"),
        "a": (0, "t0"),
        "u": (3, "b3"),
        "tex": (2, "t1"),
        "s": (5, "s0"),
        "img": (4, "u2"),
    }
    compiled = _compiled_slots(tmp_path, code)
    assert compiled is None or compiled == {n: slot for n, (slot, _r) in slots.items()}


def test_the_bindings_are_those_of_the_spirv_output(tmp_path):
    spirv = _translate(tmp_path, RESOURCES, backend="vulkan")
    names = dict(re.findall(r'OpName %(\w+) "(\w+)"', spirv))
    expected = {
        names[number].replace("uUniform", "u"): int(slot)
        for number, slot in re.findall(r"OpDecorate %(\w+) Binding (\d+)", spirv)
    }
    slots = _slots(_translate(tmp_path, RESOURCES))
    assert {name: slot for name, (slot, _register) in slots.items()} == expected


def test_a_resource_without_a_number_takes_the_next_binding(tmp_path):
    source = METAL + """
kernel void k(device float* o, const device float* a [[buffer(0)]], array<texture2d<float>, 3> t [[texture(1)]],
              texture2d<float> last, uint i [[thread_position_in_grid]]) {
    o[i] = a[i] + t[1].read(uint2(0)).x + last.read(uint2(0)).x;
}
"""
    code = _translate(tmp_path, source)
    slots = _slots(code)
    assert {name: slot for name, (slot, _register) in slots.items()} == {
        "a": 0,
        "o": 1,
        "t": 2,
        "last": 3,
    }
    _compiled_slots(tmp_path, code)


def test_the_stages_of_a_pipeline_share_its_bindings(tmp_path):
    source = METAL + """
struct V { float4 pos [[position]]; };
vertex V vmain(const device float4* data [[buffer(0)]], uint id [[vertex_id]]) { V o; o.pos = data[id]; return o; }
fragment float4 fmain(V in [[stage_in]], constant float4& data [[buffer(0)]]) { return data; }
"""
    code = _translate(tmp_path, source)
    assert _slots(code) == {"data": (0, "t0"), "fmain_data": (1, "b0")}
    assert re.search(r"fmain\(V in_\) : SV_Target\s*\{\s*return fmain_data;", code)
    _compiled_slots(tmp_path, code)


def test_two_entry_points_called_main_bind_their_own_parameters(tmp_path):
    source = """
shader S {
    compute {
        @numthreads(1, 1, 1)
        void main(uvec3 id @ gl_GlobalInvocationID, StructuredBuffer<float> a @binding(0),
                  RWStructuredBuffer<float> o @binding(1)) { o[id.x] = a[id.x]; }
    }
    compute {
        @numthreads(1, 1, 1)
        void main(uvec3 id @ gl_GlobalInvocationID, RWStructuredBuffer<float> o @binding(0),
                  StructuredBuffer<float> a @binding(1)) { o[id.x] = a[id.x] * 2.0; }
    }
}
"""
    code = _translate(tmp_path, source, "cgl")
    slots = {name: slot for name, (slot, _register) in _slots(code).items()}
    assert slots == {"a": 0, "o": 1, "main_o": 0, "main_a": 1}
    assert "main_o[id.x] = main_a[id.x] * 2.0;" in code
    compiled = _compiled_slots(tmp_path, code)
    assert compiled is None or compiled == slots


def test_a_function_named_like_a_resource_is_renamed(tmp_path):
    source = METAL + """
float scale(float x) { return x * 2.0; }
kernel void first(const device float* a [[buffer(1)]], device float* o [[buffer(0)]]) { o[0] = scale(a[0]); }
kernel void second(const device float* scale [[buffer(1)]], device float* o [[buffer(0)]]) { o[0] = scale[0]; }
"""
    code = _translate(tmp_path, source)
    slots = {name: slot for name, (slot, _register) in _slots(code).items()}
    # The host finds the buffer by its own name.
    assert slots == {"a": 1, "o": 0, "scale": 1}
    assert "= scale_fn(a.Load(0))" in code and "= scale.Load(0)" in code
    _compiled_slots(tmp_path, code)


def test_parameters_without_numbers_stay_parameters(tmp_path):
    source = """
@compute @workgroup_size(1, 1, 1)
fn k(StructuredBuffer<float> a, RWStructuredBuffer<float> o) { o[0] = a[0]; }
"""
    code = _translate(tmp_path, source, "cgl")
    assert not _slots(code)
    assert re.search(
        r"k\(StructuredBuffer<float> a,\s*RWStructuredBuffer<float> o\)", code
    )


@pytest.mark.parametrize("backend", ["slang", "wgsl"])
def test_translating_a_program_leaves_its_tree_alone(backend):
    from crosstl.translator.codegen import registry
    from crosstl.translator.lexer import Lexer
    from crosstl.translator.parser import Parser

    source = """
shader S {
    compute { void main(StructuredBuffer<float> a @binding(0), RWStructuredBuffer<float> o @binding(1)) { o[0] = a[0]; } }
    compute { void main(RWStructuredBuffer<float> o @binding(0), StructuredBuffer<float> a @binding(1)) { o[0] = a[0]; } }
}
"""
    tree = Parser(Lexer(source).tokens).parse()
    names = [
        [parameter.name for parameter in stage.entry_point.parameters]
        for stage in tree.stages.values()
    ]
    first = registry.get_codegen(backend).generate(tree)
    assert first == registry.get_codegen(backend).generate(tree)
    assert (
        names
        == [["a", "o"], ["o", "a"]]
        == [
            [parameter.name for parameter in stage.entry_point.parameters]
            for stage in tree.stages.values()
        ]
    )
