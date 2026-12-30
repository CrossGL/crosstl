"""``a < b && c > (d)`` is a pair of comparisons, not a call of a template ``a`` with the argument ``b && c``."""

import pytest

from crosstl.backend.DirectX.DirectxLexer import HLSLLexer
from crosstl.backend.DirectX.DirectxParser import HLSLParser
from tests.kernel_value_helpers import kernel_values

EXPRESSIONS = {
    "a < b && c > (a + 1)": 1,
    "a < b || c > (d)": 1,
    "a < b ? c > (d) : false": 0,
    "!(a < b && c > (a) * 2)": 0,
    "a < b == c > (d)": 0,
    "(a < b ? 1 : 0) > (a)": 0,
    "(a < b) != (c > (d))": 1,
}
INPUTS = [1, 2, 3, 4]
NAMES = "int a = i[0]; int b = i[1]; int c = i[2]; int d = i[3];"
BODY = NAMES + "".join(
    f" o[{index}] = ({expression}) ? 1 : 0;"
    for index, expression in enumerate(EXPRESSIONS)
)
BUFFERS = (
    "StructuredBuffer<int> i : register(t0); RWStructuredBuffer<int> o : register(u1);"
)
SOURCES = {
    ".comp": (
        f"""#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer I {{ int i[]; }};
layout(std430, binding = 1) buffer O {{ int o[]; }};
void main() {{ {BODY} }}
"""
    ),
    ".hlsl": f"{BUFFERS}\n[numthreads(1, 1, 1)] void main() {{ {BODY} }}\n",
    ".slang": (
        f'{BUFFERS}\n[shader("compute")] [numthreads(1, 1, 1)] void main() {{ {BODY} }}\n'
    ),
    ".metal": (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"kernel void run(device int* i [[buffer(0)]], device int* o [[buffer(1)]]) {{ {BODY} }}\n"
    ),
    ".cgl": """shader comparisons {
  RWStructuredBuffer<int> i @binding(0);
  RWStructuredBuffer<int> o @binding(1);
  compute { layout(local_size_x = 1) in; void main() { %s } }
}
""" % BODY,
}


@pytest.mark.parametrize("target", ["opengl", "directx"])
@pytest.mark.parametrize("suffix", sorted(SOURCES))
def test_comparisons_beside_parentheses_are_no_templates(tmp_path, suffix, target):
    buffers = [("i", INPUTS), ("i", [9] * len(EXPRESSIONS))]
    result = kernel_values(
        tmp_path,
        SOURCES[suffix],
        target,
        buffers,
        1,
        suffix=suffix,
        dx_layout=target == "directx",
    )[1]
    assert result == list(EXPRESSIONS.values())


def test_a_declared_template_takes_such_arguments():
    code = "template<bool B> int pick(int x) { return x; } int f(int x) { return pick<1 == 2 || true>(x); }"
    functions = HLSLParser(HLSLLexer(code).tokenize()).parse().functions
    call = functions[-1].body[0].value
    assert call.name.replace(" ", "") == "pick<1==2||true>"
