"""Slang classes, ``spirv_asm`` blocks, options of an unscoped enumeration and printed strings."""

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused
from tests.test_translator.test_memory_views import _results

PROGRAM = """[UnscopedEnum] enum Flag { Alpha = 1234, Beta = 5678, }
enum G { X1 }
class Counter { int n; float2 v = float2(1, 2); __init(int s) { n = s * 2; } int get() { return n; } }
class Box { int v; }
void bump(Counter c, int k) { c.n += k; }
Counter make(int k) { Counter c = new Counter(k); return c; }
float f(float x) { return spirv_asm { %tmp : $$float = OpFMul $x $x; result:$$float = OpExtInst glsl450 Sqrt %tmp }; }
int doubled(int x) { return spirv_asm { OpIMul $$int result $x $x }; }
float2 vv(float2 x, float k) { return spirv_asm { %a = OpVectorTimesScalar $$float2 $x $k; %b:$$float = OpCompositeExtract %a 1; result:$$float2 = OpCompositeConstruct %b $(x.x + 1.0); }; }
RWStructuredBuffer<int> o;
[shader("compute")][numthreads(1,1,1)] void main(uint3 t : SV_DispatchThreadID) {
  Counter c = new Counter(4 + int(t.x)); bump(c, 3); o[0] = c.get(); o[1] = make(5).n; Box b = new Box(); b.v = 21; o[2] = b.v; Counter d = make(6); o[3] = d.n + int(c.v.y);
  o[4] = int(Alpha); o[5] = Beta; o[6] = int(f(3.0) * 2); o[7] = doubled(6); o[8] = int(vv(float2(2, 3), 4).x); o[9] = spirv_asm { result:$$int = OpBitcast $(f(1.5)) }; Flag g = Beta; switch (g) { case Alpha: o[10] = 1; break; case Beta: o[10] = 2; break; }
}
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "opengl", "directx", "slang"])
def test_classes_and_assembly_blocks_compute_their_values(tmp_path, target):
    words, *_ = _results(tmp_path, target, PROGRAM, ".slang", [[0] * 16])
    assert words[:9] == [11, 10, 21, 14, 1234, 5678, 6, 36, 12]
    assert words[9:11] == [0x3FC00000, 2]


def translated(tmp_path, source, target="cgl"):
    path = tmp_path / "program.slang"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    "body, reason",
    [
        ("Box a = new Box(); Box b = a; b.v = 2; o[0] = a.v;", "second reference"),
        ("spirv_asm { OpExecutionMode __entryPoint Xfb; };", "OpExecutionMode"),
        ("o[0] = spirv_asm { result:$$int = OpSMod $(o[1]) $(o[2]) };", "OpSMod"),
    ],
)
def test_forms_without_a_translation_are_refused(tmp_path, body, reason):
    source = (
        "class Box { int v; } RWStructuredBuffer<int> o;\n"
        f"[numthreads(1,1,1)] void main() {{ {body} }}\n"
    )
    with pytest.raises(SlangImportRefused, match=reason):
        translated(tmp_path, source)


def test_a_printed_string_becomes_a_part_of_the_format(tmp_path):
    source = (
        "#define STR(x) #x\n[numthreads(1,1,1)] void main(uint3 t : SV_DispatchThreadID) {\n"
        r'printf("%s %d%% %s\n", "x\x48i 5%", t.x, STR(NAME) "b" R"q(a\n"b)q"); printf("a" "b"); }'
    )
    code = translated(tmp_path, source, "vulkan")
    assert r'OpString "xHi 5%% %d%% NAMEba\\n\"b' in code
    assert 'OpString "ab"' in code
