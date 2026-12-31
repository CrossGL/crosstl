"""Constants whose values are computed from enumerators have the values that C++ gives them."""

import pytest

from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.codegen.spirv_refusals import SpirvLoweringRefused
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [target for target in VALUE_TARGETS if target != "rust"]

CUDA = """
enum { K = 7, F };
enum class U : int { E = 3 };
constexpr int L = (K - 8);
constexpr float G = K * 0.5f;
const int A[3] = {K, K + 1, -F};
constexpr int B = (int)U::E << 2;
const int C = K > 3 ? F : 1;
constexpr unsigned D = ~K;
__global__ void k(float* o) {
  o[0] = L; o[1] = G; o[2] = A[2] + A[1] + A[0]; o[3] = B; o[4] = C; o[5] = D & 15;
}
"""

METAL = """
#include <metal_stdlib>
using namespace metal;
enum { K = 7, F };
enum class U : int { E = 3 };
constant int L = (K - 8);
constant float G = K * 0.5f;
constant int A[3] = {K, K + 1, -F};
constant int B = (int)U::E << 2;
constant int C = K > 3 ? F : 1;
constant uint D = ~K;
kernel void k(device float* o [[buffer(0)]]) {
  o[0] = L; o[1] = G; o[2] = A[2] + A[1] + A[0]; o[3] = B; o[4] = C; o[5] = D & 15;
}
"""

HLSL = """
enum { K = 7, F };
enum class U : int { E = 3 };
static const int L = (K - 8);
static const float G = K * 0.5f;
static const int A[3] = {K, K + 1, -F};
static const int B = (int)U::E << 2;
static const int C = K > 3 ? F : 1;
static const uint D = ~K;
RWStructuredBuffer<float> o : register(u0);
[numthreads(1, 1, 1)]
void main() {
  o[0] = L; o[1] = G; o[2] = A[2] + A[1] + A[0]; o[3] = B; o[4] = C; o[5] = D & 15;
}
"""

SOURCES = {".cu": CUDA, ".hip": CUDA, ".metal": METAL, ".hlsl": HLSL}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("suffix", SOURCES)
def test_constants_computed_from_enumerators(tmp_path, suffix, target):
    options = {}
    if suffix != ".hlsl":
        options["source_options"] = {"threadgroup_size": [1, 1, 1]}
    (values,) = kernel_values(
        tmp_path,
        SOURCES[suffix],
        target,
        [("f", [0.0] * 6)],
        1,
        suffix=suffix,
        **options,
    )
    assert values == [-1.0, 3.5, 7.0, 12.0, 8.0, 8.0]


def _spirv(value):
    """What the generator alone writes for a global variable; ``translate`` stores such values in the entry point."""
    program = Parser(Lexer("""shader S {
      static float a = 1.0;
      static float b = VALUE;
      compute { layout(local_size_x = 1) in; void main() { a = b; } }
    }""".replace("VALUE", value)).tokens).parse()
    return VulkanSPIRVCodeGen().generate(program)


def test_spirv_computes_a_global_value_at_the_start_of_the_entry():
    lines = [line for line in _spirv("a + 1.0").splitlines() if "%" in line]
    entry = "\n".join(lines[-12:])
    assert entry.index("OpFAdd") < entry.index("OpStore") < entry.rindex("OpStore")


def test_spirv_refuses_a_global_value_that_does_not_exist():
    with pytest.raises(SpirvLoweringRefused, match="b has an initializer that is not"):
        _spirv("float(1 / 0)")
