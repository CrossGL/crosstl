"""Structure assertions retain the declarations visible at the point of the assertion."""

import pytest

import crosstl
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import (
    StaticAssertionFailedError,
    StaticAssertionUnresolvedError,
    resolve_static_assertions,
)
from crosstl.translator.semantics.local_structs import hoist_local_structs
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values


def _check(members, after=""):
    source = f"""shader Tiles {{
        const int N = 4;
        const int GLOBAL = N + 2;
        struct Tile {{ {members} }};
        {after}
    }}"""
    program = Parser(Lexer(source).get_tokens()).parse()
    return resolve_static_assertions(program, "metal")


def test_member_hides_program_constant_even_if_the_program_value_would_pass():
    with pytest.raises(StaticAssertionFailedError, match="tile width"):
        _check('static const int N = 3; static_assert(N == 4, "tile width");')


def test_member_initializer_and_assertion_each_see_their_own_scope():
    assert (
        _check(
            """
        static_assert(N == 4);
        static const int before = N;
        static const int N = 3;
        static constant uint8 after = N + 256;
        static_assert(before == 4 && after == 3 && N == 3);
        static_assert(GLOBAL == 6);
        """,
            """
        struct Second {
            static const int N = 9;
            static_assert(N == 9);
        };
        static_assert(N == 4 && GLOBAL == 6);
        """,
        )
        == 5
    )


@pytest.mark.parametrize(
    "declaration",
    [
        "int N;",
        "static int N = 4;",
        "static const int N;",
        "static const float N = 4.0;",
        "static const int N = N;",
        "static const int N = later; static const int later = 4;",
    ],
)
def test_an_unknown_or_nonconstant_member_cannot_fall_back_to_a_global(declaration):
    with pytest.raises(StaticAssertionUnresolvedError):
        _check(declaration + " static_assert(N == 4);")


def test_reused_member_initializers_are_evaluated_once_per_declaration(monkeypatch):
    from crosstl.translator.semantics import static_assertions

    calls = []
    convert = static_assertions.convert_to_integer_type

    def measured(value, kind):
        calls.append(value)
        return convert(value, kind)

    monkeypatch.setattr(static_assertions, "convert_to_integer_type", measured)
    members = ["static const int k0 = 1;"]
    for i in range(9):
        members.append(f"static const int k{i+1} = k{i} + k{i};")
    members.extend(["static_assert(k9 == 512);", "static_assert(k8 == 256);"])
    after = "struct Other { static const int k0 = 5; static_assert(k0 == 5); };"
    assert _check(" ".join(members), after) == 3
    assert calls == [1 << i for i in range(10)] + [5]


def test_member_access_does_not_read_a_same_named_static_constant():
    with pytest.raises(StaticAssertionUnresolvedError):
        _check("static const int x = 4; int2 pair; static_assert(pair.x == 4);")


def test_an_unrelated_structure_cannot_supply_a_constant():
    with pytest.raises(StaticAssertionUnresolvedError, match="lanes"):
        _check(
            "static const int lanes = 4;",
            "struct Other { static_assert(lanes == 4); };",
        )


def test_a_hoisted_structure_keeps_its_own_assertion():
    source = """shader Tiles {
        struct Tile { static const int N = 2; static_assert(N == 2); };
        int size() {
            struct Tile { static const int N = 3; static_assert(N == 3); };
            return 1;
        }
    }"""
    program = Parser(Lexer(source).get_tokens()).parse()
    assert hoist_local_structs(program, "metal") == 1
    assert resolve_static_assertions(program, "metal") == 2


METAL = """#include <metal_stdlib>
using namespace metal;
struct Fragment {
    static constant constexpr short height = 16;
    static constant constexpr short width = 16;
    static constant constexpr short elements = height * width / 32;
    static constant constexpr short rows = 2;
    static constant constexpr short columns = 4;
    static_assert(rows * columns == elements, "fragment size");
    float value;
};
kernel void gather(device float* output [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Fragment f;
    f.value = float(i);
    output[i] = f.value;
}
"""


def test_metal_structure_checks_earlier_short_constants_and_keeps_the_assertion_in_crossgl(
    tmp_path,
):
    path = tmp_path / "fragment.metal"
    path.write_text(METAL)
    crossgl = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert 'static_assert(rows * columns == elements, "fragment size");' in crossgl
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "static_assert" not in output
    path.write_text(METAL.replace("columns = 4", "columns = 3"))
    with pytest.raises(StaticAssertionFailedError, match="fragment size"):
        crosstl.translate(str(path), backend="metal", format_output=False)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_metal_fragment_after_checking_the_constant_members(tmp_path, target):
    (values,) = kernel_values(tmp_path, METAL, target, [("f", [55.0] * 6)], 4)
    assert values == [0.0, 1.0, 2.0, 3.0, 55.0, 55.0]
