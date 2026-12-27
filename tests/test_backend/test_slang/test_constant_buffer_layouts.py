"""The layout argument of Slang's ``ConstantBuffer<T, L>``."""

import re

import crosstl

SOURCE = """
struct Params { float a; float3 b; }
ConstantBuffer<Params> plain;
ConstantBuffer<Params, Std430DataLayout> wide;
ConstantBuffer<Params, ScalarDataLayout> packed;
RWStructuredBuffer<float> o;
[shader("compute")] [numthreads(1, 1, 1)]
void main() { o[0] = plain.b.y + wide.b.z + packed.b.x; }
"""


def test_a_constant_buffer_keeps_the_layout_it_names(tmp_path):
    path = tmp_path / "layouts.slang"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert re.search(r"ConstantBuffer<Params> \w+ .*@buffer_layout\(std430\)", code)
    assert re.search(r"ConstantBuffer<Params> \w+ .*@buffer_layout\(scalar\)", code)
    assert code.count("@buffer_layout") == 2

    assembly = crosstl.translate(str(path), backend="vulkan", format_output=False)
    offsets = re.findall(r"OpMemberDecorate %\w+ 1 Offset (\d+)", assembly)
    assert sorted(map(int, offsets)) == [4, 16, 16]
