"""Overloads that differ by an enumeration stay apart in targets that write its values as numbers."""

import pytest

import crosstl
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.overloaded_functions import (
    OverloadedCallAmbiguousError,
    rename_enum_overloads,
)
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
OVERLOADS = """enum Mode { Sum, Max };
enum class Kind : uint { A, B };
int f(Mode m) { return 1; }
int f(int m) { return 2; }
int f(Kind m) { return 3; }
int f(float m) { return 4; }
"""
CALLS = {
    "an unscoped enumerator": ("f(Max)", 1),
    "an enumerator with its name": ("f(Mode::Sum)", 1),
    "a scoped enumerator": ("f(Kind::B)", 3),
    "a variable": ("f(mode)", 1),
    "a scoped variable": ("f(kind)", 3),
    "a conversion": ("f(Mode(at)) * 10 + f(Kind(at))", 13),
    "a number of an enumerator": ("f(int(Max)) * 10 + f(float(Max))", 24),
    "arithmetic": ("f(Max + 1) * 10 + f(at)", 22),
    "unary promotions": ("f(+Max) * 100 + f(-mode) * 10 + f(~mode)", 222),
    "shift with unsigned count": ("f(mode >> i)", 2),
    "mixed integer choice": ("f(at > 0 ? Max : 1)", 2),
    "mixed float choice": ("f(at > 0 ? mode : 1.0f)", 4),
    "nested arithmetic": ("f(~mode + 1)", 2),
    "promoted template argument": ("g(-mode) * 10 + g(~Max)", 22),
    "shifted template argument": ("g(mode << i)", 2),
    "template argument alternatives": (
        "g(i ? Max : Sum) * 10 + g(i ? mode : 1.0f)",
        14,
    ),
    "a choice": ("f(at > 0 ? Max : Sum)", 1),
    "a member": ("f(both.mode) * 10 + f(both.kind)", 13),
    "a template": ("g(Max) * 1000 + g(Kind::A) * 100 + g(at) * 10 + g(1.5f)", 1324),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_call_takes_the_overload_of_its_enumeration(tmp_path, target):
    calls = "\n".join(
        f"    o[{index}] = {call};" for index, (call, _) in enumerate(CALLS.values())
    )
    source = f"""{HEADER}{OVERLOADS}
struct Both {{ Mode mode; Kind kind; }};
template <typename T> int g(T value) {{ return f(value); }}
kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
    Mode mode = i == 0 ? Max : Sum;
    Kind kind = Kind::A;
    Both both = {{ mode, kind }};
    int at = int(i);
{calls}
}}
"""
    expected = [value for _, value in CALLS.values()]
    buffers = [("i", [0] * len(expected))]
    assert kernel_values(tmp_path, source, target, buffers, 1)[0] == expected


SOURCES = {
    ".cgl": (
        """shader main {
    enum Mode { Sum, Max }
    enum Kind { A, B }
    int f(Mode m) { return 1; }
    int f(int m) { return 2; }
    int f(Kind m) { return 3; }
    generic<T> int g(T v) { return f(v); }
    compute {
        layout(local_size_x = 1) in;
        void main(RWStructuredBuffer<int> o @buffer(0)) {
            Mode a = Mode::Max;
            o[0] = f(Mode::Max) * 1000 + f(a) * 100 + f(Kind::B) * 10 + f(3);
            o[1] = g(a) * 1000 + g(Mode::Sum) * 100 + g(Kind::B) * 10 + g(3);
            o[2] = g(-a) * 100 + g(~a) * 10 + g(a << 1u);
        }
    }
}
"""
    ),
    ".hlsl": (
        """enum Mode { Sum, Max };
enum class Kind : uint { A, B };
RWStructuredBuffer<int> o : register(u0);
int f(Mode m) { return 1; }
int f(int m) { return 2; }
int f(Kind m) { return 3; }
template <typename T> int g(T v) { return f(v); }
[numthreads(1, 1, 1)]
void main() {
    Mode a = Max;
    o[0] = f(Max) * 1000 + f(a) * 100 + f(Kind::B) * 10 + f(3);
    o[1] = g(a) * 1000 + g(a) * 100 + g(Kind::B) * 10 + g(3);
    o[2] = g(-a) * 100 + g(~a) * 10 + g(a << 1u);
}
"""
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", SOURCES)
def test_other_languages_keep_their_overloads(tmp_path, suffix, target):
    buffers = [("i", [0, 0, 0, 963])]
    source = SOURCES[suffix]
    written = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert written[0] == [1132, 1132, 222, 963]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "declaration",
    ["enum Bits : uint { Flag, Other };", "enum Bits { Flag = 0x80000000u, Other };"],
)
def test_unscoped_enumerations_follow_their_arithmetic_promotions(
    tmp_path, target, declaration
):
    source = HEADER + declaration + """
enum Small : uchar { Tiny };
int f(int m) { return 1; }
int f(uint m) { return 2; }
int f(Bits m) { return 3; }
int f(Small m) { return 4; }
template <typename T> int g(T v) { return f(v); }
kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Bits bits = Flag;
    Small small = Tiny;
    o[0] = f(+Flag) * 1000 + f(-bits) * 100 + f(~small) * 10 + f(+Tiny);
    o[1] = g(+bits) * 1000 + g(Tiny) * 100 + g(~bits) * 10 + g(-small);
    o[2] = f(bits >> 1) * 100 + f(small << 1u) * 10 + f(i ? small : 1u);
}
"""
    written = kernel_values(tmp_path, source, target, [("i", [-1, -1, -1, 963])], 1)
    assert written[0] == [2211, 2421, 212, 963]


@pytest.mark.parametrize("target", ("metal", "hip", "opencl", "mojo"))
def test_no_function_is_declared_twice(tmp_path, target):
    path = tmp_path / "overloads.cgl"
    path.write_text(SOURCES[".cgl"])
    output = crosstl.translate(str(path), backend=target, format_output=False)
    written = output.replace("def f", "int f").replace("fn f", "int f")
    assert all(f"int {name}(" in written for name in ("f", "f_2", "f_3"))


def test_overloads_of_other_numbers_keep_their_names(tmp_path):
    source = f"""{HEADER}enum Mode {{ Sum, Max }};
int f(Mode m) {{ return 1; }}
int f(float2 m) {{ return 2; }}
kernel void k(device int* o [[buffer(0)]]) {{ o[0] = f(Max) + f(float2(1.0f)); }}
"""
    path = tmp_path / "kernel.metal"
    path.write_text(source)
    assert "f_2" not in crosstl.translate(str(path), backend="metal")


def test_a_call_whose_overload_depends_on_a_type_parameter_is_refused():
    # Its instances call different overloads, so each needs its own function (typed_template_calls) before this.
    program = Parser(Lexer(SOURCES[".cgl"]).tokens).parse()
    with pytest.raises(OverloadedCallAmbiguousError):
        rename_enum_overloads(program, "directx")


def test_a_template_that_nothing_calls_is_no_reason_to_refuse():
    source = "\n".join(
        line for line in SOURCES[".cgl"].splitlines() if " = g(" not in line
    )
    program = Parser(Lexer(source).tokens).parse()
    assert rename_enum_overloads(program, "directx") == 2
