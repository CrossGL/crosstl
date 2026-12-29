"""CUDA and HIP union initializers need names only when they create a helper."""

import pytest

import crosstl
from crosstl.backend import common_ast as A
from crosstl.backend import union_initializers as unions
from tests.kernel_value_helpers import kernel_values


def _initializer(member, value):
    return A.InitializerListNode(
        [A.DesignatedInitializerNode([("field", member)], value)]
    )


@pytest.mark.parametrize("unused_union", [False, True])
def test_no_name_scans_when_no_constant_moves_or_helper_is_needed(
    monkeypatch, unused_union
):
    class OrdinaryList(A.InitializerListNode):
        def __deepcopy__(self, memo):
            pytest.fail("a program without unions needs no trial copies")

    def unexpected(*args):
        pytest.fail("no helper to name or constant to find")

    pair = A.StructNode("Pair", [A.VariableNode("unsigned", "a")])
    declarations = [pair]
    if unused_union:
        word = A.StructNode("Word", [A.VariableNode("float", "f")])
        word.is_union = True
        declarations.append(word)
    list_type = A.InitializerListNode if unused_union else OrdinaryList
    constant = A.VariableNode("const Pair", "first", list_type(["5u"]))
    local = A.VariableNode("Pair", "second", _initializer("a", "9u"))
    functions = [A.FunctionNode("void", "run", [], [local])]
    variables = [constant]
    monkeypatch.setattr(unions, "_strings", unexpected)
    assert (
        unions.construct_unions(
            declarations, functions, unexpected, variables=variables
        )
        == []
    )
    assert variables == [constant]
    assert isinstance(local.value, A.CastNode)
    assert local.value.expression.elements[0].value == "9u"


def test_member_helpers_share_a_single_source_name_scan():
    word = A.StructNode(
        "Word", [A.VariableNode("unsigned", "u"), A.VariableNode("float", "f")]
    )
    word.is_union = True
    declarations = [word, A.TypeAliasNode("Word", "Alias")]
    first = A.VariableNode("Alias", "a", _initializer("u", "1u"))
    second = A.VariableNode("Word", "b", _initializer("f", "1.0f"))
    functions = [A.FunctionNode("void", "run", [], [first, second])]
    scans = []

    def taken():
        scans.append(True)
        return {"cgl_Word_from_u", "cgl_Word_from_f"}

    helpers = unions.construct_unions(declarations, functions, taken)
    assert scans == [True]
    assert [helper.name for helper in helpers] == [
        "cgl_Word_from_u_",
        "cgl_Word_from_f_",
    ]
    assert first.value.constructed_union is second.value.constructed_union is word


SOURCE = """
union Word { unsigned u; float f; };
struct Pair { unsigned a; unsigned b; };
using Alias = Word;
static constexpr Word first = {.u = 5u};
static constexpr Word second = {.u = 7u};
extern "C" __global__ void run(unsigned* out) {
    unsigned cgl_Word_from_u = 13u;
    Alias x = {.u = 9u};
    Word y = {.f = 1.5f};
    Pair z = {.a = 11u, .b = 17u};
    out[0] = x.u + cgl_Word_from_u + z.b;
    out[1] = (unsigned)y.f;
    out[2] = first.u + second.u;
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_constant_union_helpers_avoid_names_in_the_function(tmp_path, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), "cgl", format_output=False)
    for value in (5, 7, 9):
        assert f"cgl_Word_from_u_({value}u)" in code
    assert "cgl_Word_from_f(1.5f)" in code


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_local_and_moved_union_initializers_reach_the_buffer(tmp_path, suffix):
    guard = 0x55667788
    (output,) = kernel_values(
        tmp_path,
        SOURCE,
        "vulkan",
        [("I", [guard] * 4)],
        1,
        suffix=suffix,
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert output == [39, 1, 12, guard]
