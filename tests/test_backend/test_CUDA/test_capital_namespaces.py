"""Namespaces of CUDA programs whose names look like macros."""

import re

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

KERNEL = 'extern "C" __global__ void k(int* o)'
# Programs with a namespace ``NS``, and what the kernel stores.
PROGRAMS = {
    "a function": (
        "namespace NS { constexpr int f(int x) { return x + 7; } }",
        "NS::f(1)",
        8,
    ),
    "a constant": ("namespace NS { constexpr int K = 3; }", "NS::K", 3),
    "a structure": (
        "namespace NS { struct P { int v; __device__ int next() const { return v + 1; } }; }",
        "NS::P{4}.next()",
        5,
    ),
    "enumerations": (
        "namespace NS { enum E { A = 4 }; enum class F { B = 5 }; }",
        "NS::A + (int)NS::F::B",
        9,
    ),
    "a template": (
        "namespace NS { template <class T> __device__ T f(T x) { return x + 7; } }",
        "NS::f<int>(1)",
        8,
    ),
    "an alias": ("namespace NS { using I = unsigned char; }", "(NS::I)257", 1),
    "a table": (
        "namespace NS { __constant__ int t[2] = {1, 2}; }",
        "NS::t[1]",
        2,
    ),
    "a namespace in it": (
        "namespace NS { namespace AB_2 { constexpr int K = 3; } constexpr int L = 1; }",
        "NS::AB_2::K + NS::L",
        4,
    ),
    "a namespace around it": (
        "namespace outer { namespace NS { constexpr int K = 3; } }",
        "outer::NS::K",
        3,
    ),
    "an inline namespace": (
        "inline namespace NS { constexpr int K = 3; }",
        "NS::K",
        3,
    ),
    "two parts": (
        "namespace NS { constexpr int K = 3; } namespace NS { constexpr int L = 4; }",
        "NS::K + NS::L",
        7,
    ),
    "a directive": (
        "namespace NS { constexpr int K = 3; } using namespace NS;",
        "K",
        3,
    ),
    "another name": (
        "namespace NS { constexpr int K = 3; } namespace Other = NS;",
        "Other::K",
        3,
    ),
    "a macro with a block in it": (
        "namespace NS { SECTION(a, b) { int x = 1; } constexpr int K = 3; }",
        "NS::K",
        3,
    ),
}


def translate(tmp_path, source, target="cuda"):
    path = tmp_path / "program.cu"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("name", ["NS", "MATH_V2", "A"])
@pytest.mark.parametrize("program", PROGRAMS)
def test_a_namespace_in_capitals_keeps_its_members(tmp_path, program, name):
    declarations, value, expected = PROGRAMS[program]
    source = f"{declarations} {KERNEL} {{ o[0] = {value}; }}"
    named = re.sub(r"\bNS\b", name, source)
    if name == "A" and program == "enumerations":
        named = named.replace("A = 4", "Z = 4").replace("A::A", "A::Z")
    code = translate(tmp_path, named)
    code += "\nfloat* o;\nvoid compute_main() { int v; k(&v); o[0] = v; }\n"
    code = "#define __constant__ static\n" + code
    assert run_on_host(tmp_path, code, {"o": [-1]})["o"] == [expected]


@pytest.mark.parametrize("target", ["cuda", "metal", "opengl"])
def test_a_kernel_in_such_a_namespace_is_translated(tmp_path, target):
    source = f"namespace NS {{ {KERNEL} {{ o[0] = 5; }} }}"
    assert "o[0] = 5" in translate(tmp_path, source, target).replace("o_", "o")


def test_a_member_does_not_become_the_global_with_its_name(tmp_path):
    source = "constexpr int K = 9; namespace NS { constexpr int K = 3; } "
    code = translate(tmp_path, source + KERNEL + " { o[0] = NS::K * 10 + K; }")
    code = "#define __constant__ static\n" + code
    code += "\nfloat* o;\nvoid compute_main() { int v; k(&v); o[0] = v; }\n"
    assert run_on_host(tmp_path, code, {"o": [-1]})["o"] == [39]


def test_a_macro_with_a_block_is_still_skipped(tmp_path):
    source = "SECTION { int x = 1; } SECTION(a, b) { int y = 1; } "
    code = translate(tmp_path, source + KERNEL + " { o[0] = 1; }")
    assert "o[0] = 1" in code and "y" not in re.sub(r"#.*|//.*", "", code).split()
