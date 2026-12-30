"""The signs of the indices that a stage reads: GLSL types them ``int``, Direct3D, Metal and WGSL ``uint``.

Each program divides an index, and the compiler of the target tells which division the translation asks for.
"""

import re

import pytest

import crosstl
from tools.coverage import lowering, validators

LANGUAGES = {
    "vulkan": "spirv",
    "directx": "hlsl",
    "opengl": "glsl",
    "slang": "slang",
    "wgsl": "wgsl",
}


def _translate(tmp_path, source, suffix, target):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), target, format_output=False)


def _assembly(code, target, stage):
    """The SPIR-V of the generated shader, or ``None`` without the target's compiler."""
    language = LANGUAGES[target]
    if not validators.available(language):
        return None
    result = validators.validate(language, code, stage)
    assert result.accepted, result.log + code
    if language != "spirv":
        entry = "main"
        if language == "hlsl":
            entry = validators.hlsl_entry(code, stage)
        elif language == "slang":
            entry = validators.slang_entry(code, stage)
        code, log = lowering.lower(
            language, code, entry, stage, auto_locations=language == "glsl"
        )
        assert code, log
    return code


def _divisions(code, target, stage):
    """``S`` and ``U`` for the signed and unsigned divisions of ``code``, or ``None`` without the target's compiler."""
    code = _assembly(code, target, stage)
    if code is None:
        return None
    return set(re.findall(r"\bOp([SU])Div\b", code))


def _check(tmp_path, source, suffix, target, stage, sign):
    code = _translate(tmp_path, source, suffix, target)
    assert _divisions(code, target, stage) in ({sign}, None), code
    return code


VERTEX = """#version 460
{extension}
layout(location = 0) out vec2 o;
void main() {{ gl_Position = vec4(0); o = vec2(({name} - 3) / 2, {name} / -2); }}
"""
FRAGMENT = """#version 460
{extension}
layout(location = 0) out vec4 o;
void main() {{ o.xy = vec2(({name} - 3) / 2, {name} / -2); }}
"""


def _glsl(template, name):
    multiview = "#extension GL_EXT_multiview : enable" if "ViewIndex" in name else ""
    return template.format(extension=multiview, name=name)


@pytest.mark.parametrize("target", ["vulkan", "directx", "slang", "wgsl", "opengl"])
@pytest.mark.parametrize(
    "name",
    ["gl_VertexIndex", "gl_InstanceIndex", "gl_VertexID", "gl_InstanceID"]
    + ["gl_ViewIndex"],
)
def test_vertex_indices_of_glsl_are_signed(tmp_path, name, target):
    _check(tmp_path, _glsl(VERTEX, name), ".vert", target, "vertex", "S")


@pytest.mark.parametrize("name", ["gl_BaseInstance", "gl_DrawID"])
def test_draw_parameters_of_glsl_are_signed_in_slang(tmp_path, name):
    _check(tmp_path, _glsl(VERTEX, name), ".vert", "slang", "vertex", "S")


@pytest.mark.parametrize("target", ["vulkan", "directx", "slang"])
@pytest.mark.parametrize("name", ["gl_SampleID", "gl_PrimitiveID", "gl_ViewIndex"])
def test_fragment_indices_of_glsl_are_signed(tmp_path, name, target):
    _check(tmp_path, _glsl(FRAGMENT, name), ".frag", target, "fragment", "S")


@pytest.mark.parametrize("name", ["gl_VertexIndex", "gl_InstanceIndex", "gl_ViewIndex"])
def test_metal_reads_vertex_indices_as_int(tmp_path, name):
    code = _translate(tmp_path, _glsl(VERTEX, name), ".vert", "metal")
    parameter = re.search(r"uint (_crossgl\w+) \[\[\w+_id\]\]", code).group(1)
    assert f"int({parameter}) / -2" in code
    if validators.available("metal"):
        result = validators.validate("metal", code, "vertex")
        assert result.accepted, result.log


@pytest.mark.parametrize("target", ["directx", "metal", "slang"])
def test_a_subscript_needs_no_conversion(tmp_path, target):
    source = """#version 450
vec2 positions[3] = vec2[](vec2(0.0, -0.5), vec2(0.5, 0.5), vec2(-0.5, 0.5));
void main() { gl_Position = vec4(positions[gl_VertexIndex], 0.0, 1.0); }
"""
    code = _translate(tmp_path, source, ".vert", target)
    assert not re.search(r"positions\[int\(", code)
    if target != "metal":
        assert _divisions(code, target, "vertex") in (set(), None)


SLANG_MEMBERS = """struct Input {{ float4 position : SV_Position; {type} index : {semantic}; }};
int half(Input i) {{ return i.index / -2; }}
[shader("pixel")]
float4 main(Input i) : SV_Target {{
  Input copy = i;
  copy.index /= 2;
  return float4((i.index - 3) / 2, half(copy), 0, 0);
}}
"""


@pytest.mark.parametrize("target", ["directx", "vulkan", "opengl", "slang", "wgsl"])
@pytest.mark.parametrize(
    "semantic", ["SV_PrimitiveID", "SV_SampleIndex", "SV_Coverage"]
)
def test_int_members_of_slang_stay_signed(tmp_path, semantic, target):
    source = SLANG_MEMBERS.format(type="int", semantic=semantic)
    _check(tmp_path, source, ".slang", target, "fragment", "S")


CHANGED_INPUT = """struct Input { float4 position : SV_Position; int index : SV_Coverage; };
[shader("pixel")]
float4 main(Input i) : SV_Target {
    Input t[2];
    t[0] = i;
    t[0].index = i.index - 20;
    int a = t[0].index++ / 2;
    int b = ++t[0].index / 2;
    int c = (t[0].index -= 4) / 2;
    int k = 0;
    t[k++].index /= 2;
    int p = 0;
    t[p++].index >>= 1;
    return float4(a, b, c, 100 * k + 10 * p + t[0].index);
}
"""


@pytest.mark.parametrize("target", ["wgsl", "directx", "slang"])
def test_a_change_of_a_signed_input_member_yields_a_signed_value(tmp_path, target):
    """A covered pixel with mask 1 returns (-9, -8, -10, 105). Each subscript advances only once."""
    code = _translate(tmp_path, CHANGED_INPUT, ".slang", target)
    for variable in ("k", "p"):
        assert len(re.findall(rf"\b{variable}\s*(?:\+\+|\+=\s*1)", code)) == 1, code
    assembly = _assembly(code, target, "fragment")
    if assembly is not None:
        assert "OpSDiv" in assembly and "OpUDiv" not in assembly, code
        assert "OpShiftRightArithmetic" in assembly, code


@pytest.mark.parametrize("target", ["wgsl", "directx", "slang"])
def test_a_signed_compound_store_keeps_each_index_call_once(tmp_path, target):
    """For mask 1 the stores produce -9, -5, -2. Only the last index call has visible side effects."""
    source = """struct Input { float4 position : SV_Position; int index : SV_Coverage; };
int choose(int x) { return x < 0 ? 1 : 0; }
int slot(int x) { int s = 0; if (x < 0) s = 1; return s; }
int advance(inout int k) { return k++; }
[shader("pixel")]
float4 main(Input i) : SV_Target {
    Input t[2];
    t[0] = i;
    t[1] = i;
    t[0].index = i.index - 20;
    t[choose(i.index)].index /= 2;
    int a = t[0].index;
    t[slot(i.index)].index >>= 1;
    int b = t[0].index;
    int k = 0;
    t[advance(k)].index %= 3;
    return float4(a, b, t[0].index, k);
}
"""
    code = _translate(tmp_path, source, ".slang", target)
    for name in ("choose", "slot", "advance"):
        assert len(re.findall(rf"=\s*{name}\(", code)) == 1, code
    assembly = _assembly(code, target, "fragment")
    if assembly is not None:
        assert "OpSDiv" in assembly and "OpUDiv" not in assembly, code
        assert "OpShiftRightArithmetic" in assembly, code


@pytest.mark.parametrize("target", ["wgsl", "directx", "slang"])
@pytest.mark.parametrize("suffix", [".slang", ".hlsl"])
def test_a_signed_store_reads_the_member_after_an_aliased_call(
    tmp_path, target, suffix
):
    """For mask 1, adjust changes -19 to -21 before the division. The other index stays unsigned."""
    source = """struct Other { uint index; };
struct Input { float4 position : SV_Position; int index : SV_Coverage; };
int adjust(inout int x) { x -= 2; return 2; }
int choose(int x) { return x < 0 ? 1 : 0; }
[shader("pixel")]
float4 main(Input i) : SV_Target {
    Input t[2];
    t[0] = i;
    t[1] = i;
    t[0].index = i.index - 20;
    Other u[2];
    u[0].index = uint(i.index) + 20u;
    u[1].index = 7u;
    u[choose(i.index)].index /= 2u;
    t[choose(i.index)].index /= adjust(t[0].index);
    return float4(t[0].index, t[1].index, u[0].index, 0);
}
"""
    if suffix == ".hlsl":
        source = source.replace('[shader("pixel")]', "")
    code = _translate(tmp_path, source, suffix, target)
    assert "u[choose(" in code and "].index /= 2u" in code, code
    stored = re.search(r"\b(\w+)(?:: i32)? = adjust\(", code)
    assert stored and f"/ {stored[1]}" in code[stored.end() :], code
    assert _divisions(code, target, "fragment") in ({"S", "U"}, None), code


@pytest.mark.parametrize("target", ["wgsl", "directx", "slang"])
def test_a_changed_unsigned_mask_stays_unsigned(tmp_path, target):
    source = """struct Input { float4 position : SV_Position; uint mask : SV_Coverage; };
[shader("pixel")]
float4 main(Input i) : SV_Target {
    Input t = i;
    uint old = t.mask++ / 2u;
    return float4(old, t.mask >> 1, 0, 0);
}
"""
    _check(tmp_path, source, ".slang", target, "fragment", "U")


UNSIGNED_VIEW = {
    "parameter": (
        """[shader("pixel")]
float4 main(uint view : SV_ViewID) : SV_Target { return float4((view - 3) / 2, 0, 0, 0); }
"""
    ),
    "member": (
        """struct Input { float4 position : SV_Position; uint view : SV_ViewID; };
[shader("pixel")]
float4 main(Input i) : SV_Target { return float4((i.view - 3) / 2, 0, 0, 0); }
"""
    ),
}


@pytest.mark.parametrize("form", UNSIGNED_VIEW)
def test_a_view_index_of_hlsl_stays_unsigned_in_opengl(tmp_path, form):
    _check(tmp_path, UNSIGNED_VIEW[form], ".hlsl", "opengl", "fragment", "U")


COVERAGE_OUTPUT = """struct Output { float4 color : SV_Target; int mask : SV_Coverage; };
void bump(inout int x) { x -= 5; }
Output make(int mask) { Output o = { float4(1), mask }; return o; }
[shader("pixel")]
Output main(int covered : SV_Coverage) {
  Output o = make(covered >> 1);
  o.mask |= 2;
  o.mask /= 3;
  bump(o.mask);
  return o;
}
"""


@pytest.mark.parametrize("target", ["wgsl", "directx", "slang"])
def test_int_sample_masks_are_written_as_uint(tmp_path, target):
    code = _check(tmp_path, COVERAGE_OUTPUT, ".slang", target, "fragment", "S")
    assert re.search(r"mask: u32" if target == "wgsl" else r"uint mask", code)


@pytest.mark.parametrize(
    "attribute", ["vertex_id", "instance_id", "base_vertex", "base_instance"]
)
def test_16_bit_draw_indices_of_metal_arrive_as_32_bits_in_hlsl(tmp_path, attribute):
    source = f"""#include <metal_stdlib>
using namespace metal;
struct Output {{ float4 position [[position]]; float value; }};
vertex Output main_vertex(ushort index [[{attribute}]]) {{
  Output o;
  o.position = float4(0);
  o.value = (index - 3) / 2;
  return o;
}}
"""
    code = _check(tmp_path, source, ".metal", "directx", "vertex", "S")
    kind = "int" if attribute == "base_vertex" else "uint"
    assert re.search(rf"\b{kind} index_bits : SV_", code)
