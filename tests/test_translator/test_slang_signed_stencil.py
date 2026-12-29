"""DXIL requires an unsigned stencil word even when GLSL computes a signed result."""

import re
import shutil

import pytest

from .test_stencil_execution_mode import generate, run

SIGNED = "struct Out { int value @ gl_FragStencilRefEXT; vec4 color @ gl_FragColor; };"
BRANCH = SIGNED + """
    Out adjust(int x) {
        Out o;
        o.value = x;
        o.value /= 2;
        o.color = vec4(float(o.value));
        return o;
    }
    fragment {
        Out main(vec4 p @ gl_FragCoord) {
            if (p.x < 1.0) { return adjust(-7); }
            return adjust(-9);
        }
    }
"""
PARAMETER = """
    fragment {
        void main(vec4 p @ gl_FragCoord, out int s @ gl_FragStencilRefEXT) {
            int cglStencil_s = -7;
            s = cglStencil_s;
            if (p.x < 1.0) { s /= 2; return; }
            s = -9;
        }
    }
"""
NESTED = SIGNED + """
    struct Nested { Out inner; };
    fragment {
        void main(out Nested result) {
            result.inner.value = -2;
            result.inner.color = vec4(float(result.inner.value));
        }
    }
"""
DIRECT = "fragment { int main() @ SV_StencilRef0 { return -7; } }"


def test_stencil_converts_only_the_final_value_of_each_return():
    code = generate("slang", BRANCH)
    assert "struct Out\n{\n    int value : SV_StencilRef;" in code
    assert "Out adjust(int x)" in code and "o.value /= 2;" in code
    assert "struct CGLStencilOut\n{\n    uint value : SV_StencilRef;" in code
    assert code.count("[[vk::location(0)]] float4 color : SV_Target;") == 2
    assert "return { uint(source.value), source.color };" in code
    for value in ("-7", "-9"):
        assert code.count(f"adjust({value})") == 1
        assert f"return cglPackStencilOut(adjust({value}));" in code


def test_stencil_parameters_write_back_on_early_return_without_name_collisions():
    code = generate("slang", PARAMETER)
    assert "out uint cglStencil_s_1 : SV_StencilRef" in code
    assert "int s;" in code and "s /= 2;" in code
    assert "defer cglStencil_s_1 = uint(s);" in code
    nested = generate("slang", NESTED)
    assert "out CGLStencilNested cglStencil_result" in nested
    assert "defer cglStencil_result = cglPackStencilNested(result);" in nested
    assert "return { cglPackStencilOut(source.inner) };" in nested


def test_explicit_zero_and_native_unsigned_output_signatures():
    code = generate("slang", DIRECT)
    assert "uint main() : SV_StencilRef0" in code
    assert "return uint(-7);" in code
    native = generate("slang", BRANCH.replace("int value", "uint value"))
    assert "Out main(" in native
    assert "CGLStencil" not in native and "cglPackStencil" not in native


def test_multiple_stencil_entries_do_not_redefine_an_output_or_helper():
    stage = (
        "fragment { Out main() { Out o; o.value = -7; o.color = vec4(1); return o; } }"
    )
    code = generate("slang", SIGNED + stage + stage)
    assert "CGLStencilOut PSMain()" in code
    assert "CGLStencilOut_1 PSMain_1()" in code
    assert code.count("struct CGLStencilOut\n") == 1
    assert "return cglPackStencilOut_1(o);" in code


@pytest.mark.parametrize("source", [BRANCH, PARAMETER, NESTED, DIRECT])
def test_stencil_output_matches_both_compiler_interfaces(tmp_path, source):
    tools = ("slangc", "dxc", "spirv-dis", "spirv-val")
    if not all(shutil.which(tool) for tool in tools):
        pytest.skip("Slang, DXC and SPIR-V tools are required")
    shader = tmp_path / "stencil.slang"
    shader.write_text(generate("slang", source), encoding="utf-8")
    flags = ("slangc", shader, "-entry", "main", "-stage", "fragment")
    binary = tmp_path / "stencil.spv"
    run(*flags, "-target", "spirv", "-profile", "glsl_460", "-o", binary)
    run("spirv-val", "--target-env", "vulkan1.2", binary)
    assembly = run("spirv-dis", "--raw-id", binary)
    stencil = re.search(r"OpDecorate (%\S+) BuiltIn FragStencilRefEXT", assembly)
    assert stencil and "StencilRefReplacingEXT" in assembly
    pointer = re.search(rf"{stencil[1]} = OpVariable (%\d+) Output", assembly)
    assert pointer
    scalar = re.search(rf"{pointer[1]} = OpTypePointer Output (%\d+)", assembly)
    assert scalar and f"{scalar[1]} = OpTypeInt 32 1" in assembly
    hlsl = tmp_path / "stencil.hlsl"
    run(*flags, "-target", "hlsl", "-profile", "sm_6_6", "-o", hlsl)
    dxil = tmp_path / "stencil.dxil"
    run("dxc", "-T", "ps_6_6", "-E", "main", "-Fo", dxil, hlsl)
    assert dxil.read_bytes().startswith(b"DXBC")
