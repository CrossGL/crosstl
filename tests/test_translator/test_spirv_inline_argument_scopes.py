"""Only the constants visible in an inlined helper can decide which parameters it reads."""

import pytest

from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.codegen.spirv_values import UnsupportedSPIRVFeatureError
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from tests.kernel_value_helpers import kernel_values

METAL = """
#include <metal_stdlib>
using namespace metal;

int fetch(device const int* p, int gate, int addend) {
    if (gate) { return p[0] + addend; }
    return 5;
}
kernel void run(device const int* p [[buffer(0)]], device const int* actual [[buffer(1)]],
                device int* result [[buffer(2)]]) {
    const int gate = 0;
    int addend = 31;
    result[0] = fetch(actual, 1, 37);
    result[1] = fetch(actual, 0, 17);
    result[2] = p[0] + addend + gate;
}
"""

HLSL = """
StructuredBuffer<int> p : register(t0);
StructuredBuffer<int> actual : register(t1);
RWStructuredBuffer<int> result : register(u2);
int fetch(StructuredBuffer<int> p, int gate, int addend) {
    if (gate) { return p[0] + addend; }
    return 5;
}
[numthreads(1,1,1)]
void main() {
    const int gate = 0;
    int addend = 31;
    int tick = 0;
    result[0] = fetch(actual, 1, 37 + tick++);
    result[1] = fetch(actual, 0, 17 + tick++);
    result[2] = p[0] + addend + gate + 3 * tick;
}
"""


@pytest.mark.parametrize(
    "source, suffix, expected",
    [(METAL, ".metal", [44, 5, 50]), (HLSL, ".hlsl", [44, 5, 56])],
)
def test_the_helper_reads_its_own_buffer_and_scalar(tmp_path, source, suffix, expected):
    buffers = [("i", [19]), ("i", [7]), ("i", [0] * 3)]
    written = kernel_values(tmp_path, source, "vulkan", buffers, 1, suffix=suffix)[2]
    assert written == expected


def _optional(before, after="", parameters="", arguments=""):
    program = f"""
    shader Optional {{
        const int gate = 0;
        compute {{
            layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
            layout(set=0, binding=0) buffer int* result;
            int fetch(threadgroup int* p{parameters}) {{
                {before}
                if (gate) {{ return p[0]; }}
                {after}
                return 7;
            }}
            void main() {{
                threadgroup int[1] scratch;
                const int gate = 1;
                result[0] = fetch(true ? nullptr : scratch{arguments});
            }}
        }}
    }}
    """
    return VulkanSPIRVCodeGen().generate(Parser(Lexer(program).tokens).parse())


@pytest.mark.parametrize(
    "before, after",
    [
        ("", ""),
        ("{ const int gate = 1; }", ""),
        ("", "const int gate = 1;"),
        ("const int gate = 0;", ""),
    ],
)
def test_the_helper_cannot_read_the_null_argument(before, after):
    code = _optional(before, after)
    assert "OpStore" in code
    assert "nullptr" not in code


@pytest.mark.parametrize(
    "before, after, parameters, arguments",
    [
        ("const int gate = 1;", "", "", ""),
        ("for (int gate = 1; gate > 0; --gate) {", "}", "", ""),
        ("", "", ", int gate", ", 1"),
    ],
)
def test_a_shadow_in_the_helper_can_enable_a_read(before, after, parameters, arguments):
    with pytest.raises(UnsupportedSPIRVFeatureError) as error:
        _optional(before, after, parameters, arguments)
    assert error.value.feature == "null-pointer-argument"


def test_one_condition_seen_before_and_after_a_local_shadows_the_module():
    source = """
    shader Twice {
        int fetch(int* p) {
            if (gate) { return p[0]; }
            const int gate = 1;
            return 7;
        }
    }
    """
    helper = Parser(Lexer(source).tokens).parse().functions[0]
    body = helper.body.statements
    generator = VulkanSPIRVCodeGen()
    generator.literal_int_constants = {"gate": 0}
    assert not generator.function_parameter_has_reachable_use(helper, "p")
    helper._generic_substitutions = {"gate": 1}
    assert generator.function_parameter_has_reachable_use(helper, "p")
    helper._generic_substitutions = {}
    body.insert(2, body[0])
    assert generator.function_parameter_has_reachable_use(helper, "p")
    assert generator.literal_int_constants == {"gate": 0}
